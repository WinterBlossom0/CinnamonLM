"""Mamba-3's state recurrence with its output gate as Triton kernels (arXiv:2603.15569, Prop. 4 and App. C).

The kernels keep the state in the rotating frame, g_t = Rot(-phi_t) h_t, so no phase is summed over the sequence:
    g_t = alpha_t Rot(-dt_t theta_t) (g_{t-1} + (1 - lam_t) dt_t B'_{t-1} x_{t-1}^T) + lam_t dt_t B'_t x_t^T
    out_t = (C'_t^T g_t + D x_t) SiLU(z_t)
A program runs some sequences with all heads, one token after the other. The forward stores g_t (64 values per token and
head), which the backward reads while its adjoint runs from the last token to the first.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from triton_kernels.common import INTERPRET, device_capability, is_power_of_two, precise_exp, precise_sigmoid

STATE = 16  # N, the state size; pairs (2i, 2i + 1) rotate together
EXTRA = 36  # z (16), dt (4), a (4), lambda (4), theta (8) per token
BC_NORM_EPS = 1e-5
PARAMETERS = 168  # b and c weight (16 each), b and c bias (64 each), D and dt_bias (4 each)
# (sequences per program, warps); DEFAULT for other GPUs and CPU.
DEFAULT = {"forward": (1, 1), "backward": (1, 1)}
CONFIGS: dict[tuple[int, int], dict[str, tuple[int, int]]] = {
    (7, 5): {"forward": (4, 1), "backward": (2, 1)},  # Kaggle T4, measured by speed.py
}


def config(tensor: torch.Tensor, direction: str) -> tuple[int, int]:
    if tensor.device.type != "cuda":
        return DEFAULT[direction]
    return CONFIGS.get(device_capability(tensor.device.index), DEFAULT)[direction]


# The interpreter has no libdevice.
if INTERPRET:
    @triton.jit
    def _softplus(values):
        return tl.maximum(values, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(values)))

    @triton.jit
    def _tanh(values):
        return 2.0 * tl.sigmoid(2.0 * values) - 1.0

    @triton.jit
    def _cos_sin(values):
        return tl.cos(values), tl.sin(values)
else:
    @triton.jit
    def _softplus(values):
        return tl.maximum(values, 0.0) + libdevice.log1p(libdevice.exp(-tl.abs(values)))

    @triton.jit
    def _tanh(values):
        return libdevice.tanh(values)

    @triton.jit
    def _cos_sin(values):
        return libdevice.cos(values), libdevice.sin(values)


@triton.jit
def _state_columns(T: tl.constexpr, odd: tl.constexpr):
    """Offsets of the even (or odd) state features in one token of a (batch, 4, T, 4) tensor, feature = 4 slab + j."""
    feature = 2 * tl.arange(0, 8) + odd
    return (feature // 4) * T * 4 + feature % 4


@triton.jit
def _normed(ptr, position, row_mask, weight_ptr, bias_ptr, heads, eps, T: tl.constexpr):
    """B' or C' of one token per row: (even, odd, hat even, hat odd, 1 / rms); weight RMSNorm(raw) + bias."""
    even_columns = _state_columns(T, 0)
    odd_columns = _state_columns(T, 1)
    even = tl.load(ptr + position[:, None] + even_columns[None, :], mask=row_mask[:, None], other=0.0)
    odd = tl.load(ptr + position[:, None] + odd_columns[None, :], mask=row_mask[:, None], other=0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(even * even + odd * odd, 1) / 16.0 + eps)
    even = even * rstd[:, None]
    odd = odd * rstd[:, None]
    pairs = tl.arange(0, 8)
    bias = bias_ptr + heads[:, None] * 16 + 2 * pairs[None, :]
    return (even * tl.load(weight_ptr + 2 * pairs)[None, :] + tl.load(bias),
            odd * tl.load(weight_ptr + 2 * pairs + 1)[None, :] + tl.load(bias + 1), even, odd, rstd)


@triton.jit
def _normed_backward(grad_even, grad_odd, hat_even, hat_odd, rstd, weight_ptr):
    """Gradient of the raw tile from the gradient of its normed tile."""
    pairs = tl.arange(0, 8)
    grad_even = grad_even * tl.load(weight_ptr + 2 * pairs)[None, :]
    grad_odd = grad_odd * tl.load(weight_ptr + 2 * pairs + 1)[None, :]
    inner = tl.sum(grad_even * hat_even + grad_odd * hat_odd, 1) / 16.0
    return (rstd[:, None] * (grad_even - hat_even * inner[:, None]),
            rstd[:, None] * (grad_odd - hat_odd * inner[:, None]))


@triton.jit
def _dynamics(extra_ptr, token, heads, row_mask, dt_bias_ptr):
    """dt, its raw input, a, its raw input, lam and tanh(theta) of one token per row."""
    base = extra_ptr + token * 36
    raw_dt = tl.load(base + 16 + heads, mask=row_mask, other=0.0) + tl.load(dt_bias_ptr + heads)
    raw_a = tl.load(base + 20 + heads, mask=row_mask, other=0.0)
    lam = precise_sigmoid(tl.load(base + 24 + heads, mask=row_mask, other=0.0))
    pairs = tl.arange(0, 8)
    tanh = _tanh(tl.load(base[:, None] + 28 + pairs[None, :], mask=row_mask[:, None], other=0.0))
    return _softplus(raw_dt), raw_dt, tl.minimum(-_softplus(raw_a), -1e-4), raw_a, lam, tanh


@triton.jit
def _forward_kernel(c_ptr, b_ptr, x_ptr, extra_ptr, b_weight_ptr, c_weight_ptr, b_bias_ptr, c_bias_ptr, skip_ptr,
                    dt_bias_ptr, out_ptr, state_ptr, batch, eps, T: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.arange(0, BLOCK * 4)
    sequence = tl.program_id(0) * BLOCK + rows // 4
    heads = rows % 4
    row_mask = sequence < batch
    state_even, state_odd, x_old = (), (), ()
    zero = tl.zeros((BLOCK * 4, 8), tl.float32)
    zero_vector = tl.zeros((BLOCK * 4,), tl.float32)
    for index in tl.static_range(4):
        state_even = state_even + (zero,)
        state_odd = state_odd + (zero,)
        x_old = x_old + (zero_vector,)
    b_even_old, b_odd_old = zero, zero
    pairs = tl.arange(0, 8)
    skip = tl.load(skip_ptr + heads)
    for t in range(T):
        token = sequence * T + t
        shared = sequence * (16 * T) + t * 4
        own = shared + heads * (4 * T)
        c_even, c_odd, unused_even, unused_odd, unused_rstd = _normed(c_ptr, shared, row_mask, c_weight_ptr, c_bias_ptr,
                                                                      heads, eps, T)
        b_even, b_odd, unused_even, unused_odd, unused_rstd = _normed(b_ptr, shared, row_mask, b_weight_ptr, b_bias_ptr,
                                                                      heads, eps, T)
        dt, unused_dt, decay, unused_a, lam, tanh = _dynamics(extra_ptr, token, heads, row_mask, dt_bias_ptr)
        alpha = precise_exp(dt * decay)
        late = (1.0 - lam) * dt
        gamma = lam * dt
        cos, sin = _cos_sin(3.141592653589793 * dt[:, None] * tanh)
        cos = cos * alpha[:, None]
        sin = sin * alpha[:, None]
        new_even, new_odd, new_x = (), (), ()
        for p in tl.static_range(4):
            x = tl.load(x_ptr + own + p, mask=row_mask, other=0.0)
            old = (late * x_old[p])[:, None]
            even = state_even[p] + old * b_even_old
            odd = state_odd[p] + old * b_odd_old
            fresh = (gamma * x)[:, None]
            next_even = cos * even + sin * odd + fresh * b_even
            next_odd = cos * odd - sin * even + fresh * b_odd
            new_even = new_even + (next_even,)
            new_odd = new_odd + (next_odd,)
            new_x = new_x + (x,)
            base = state_ptr + token[:, None] * 256 + heads[:, None] * 64 + p * 16 + pairs[None, :]
            tl.store(base, next_even, mask=row_mask[:, None])
            tl.store(base + 8, next_odd, mask=row_mask[:, None])
            y = tl.sum(c_even * next_even + c_odd * next_odd, 1) + skip * x
            z = tl.load(extra_ptr + token * 36 + heads * 4 + p, mask=row_mask, other=0.0)
            tl.store(out_ptr + own + p, y * z * precise_sigmoid(z), mask=row_mask)
        state_even, state_odd, x_old = new_even, new_odd, new_x
        b_even_old, b_odd_old = b_even, b_odd


@triton.jit
def _load_state(state_ptr, token, heads, row_mask):
    pairs = tl.arange(0, 8)
    even, odd = (), ()
    for p in tl.static_range(4):
        base = state_ptr + token[:, None] * 256 + heads[:, None] * 64 + p * 16 + pairs[None, :]
        even = even + (tl.load(base, mask=row_mask[:, None], other=0.0),)
        odd = odd + (tl.load(base + 8, mask=row_mask[:, None], other=0.0),)
    return even, odd


@triton.jit
def _load_x(x_ptr, own, row_mask):
    values = ()
    for p in tl.static_range(4):
        values = values + (tl.load(x_ptr + own + p, mask=row_mask, other=0.0),)
    return values


@triton.jit
def _store_state_grad(ptr, position, even, odd, sequence_mask, T: tl.constexpr, BLOCK: tl.constexpr):
    """Sums the head rows of a raw gradient and stores it for each sequence."""
    even = tl.sum(tl.reshape(even, (BLOCK, 4, 8)), 1)
    odd = tl.sum(tl.reshape(odd, (BLOCK, 4, 8)), 1)
    tl.store(ptr + position[:, None] + _state_columns(T, 0)[None, :], even, mask=sequence_mask[:, None])
    tl.store(ptr + position[:, None] + _state_columns(T, 1)[None, :], odd, mask=sequence_mask[:, None])


@triton.jit
def _backward_kernel(c_ptr, b_ptr, x_ptr, extra_ptr, b_weight_ptr, c_weight_ptr, b_bias_ptr, c_bias_ptr, skip_ptr,
                     dt_bias_ptr, state_ptr, grad_out_ptr, grad_c_ptr, grad_b_ptr, grad_x_ptr, grad_extra_ptr,
                     partial_ptr, batch, eps, T: tl.constexpr, BLOCK: tl.constexpr):
    rows = tl.arange(0, BLOCK * 4)
    blocks = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    sequence = tl.program_id(0) * BLOCK + rows // 4
    heads = rows % 4
    row_mask = sequence < batch
    sequence_mask = blocks < batch
    pairs = tl.arange(0, 8)
    zero = tl.zeros((BLOCK * 4, 8), tl.float32)
    zero_vector = tl.zeros((BLOCK * 4,), tl.float32)
    skip = tl.load(skip_ptr + heads)
    later_even, later_odd, x_grad_later = (), (), ()  # gradient of s_{t+1}, and its part of the x_t gradient
    for index in tl.static_range(4):
        later_even = later_even + (zero,)
        later_odd = later_odd + (zero,)
        x_grad_later = x_grad_later + (zero_vector,)
    b_grad_even_later, b_grad_odd_later = zero, zero
    acc_b_bias_even, acc_b_bias_odd, acc_c_bias_even, acc_c_bias_odd = zero, zero, zero, zero
    acc_b_weight_even = tl.zeros((8,), tl.float32)
    acc_b_weight_odd = tl.zeros((8,), tl.float32)
    acc_c_weight_even = tl.zeros((8,), tl.float32)
    acc_c_weight_odd = tl.zeros((8,), tl.float32)
    acc_skip, acc_dt_bias = zero_vector, zero_vector
    last = sequence * T + T - 1
    last_shared = sequence * (16 * T) + (T - 1) * 4
    state_even, state_odd = _load_state(state_ptr, last, heads, row_mask)
    b_even, b_odd, b_hat_even, b_hat_odd, b_rstd = _normed(b_ptr, last_shared, row_mask, b_weight_ptr, b_bias_ptr,
                                                            heads, eps, T)
    x_now = _load_x(x_ptr, last_shared + heads * (4 * T), row_mask)
    for step in range(T):
        t = T - 1 - step
        token = sequence * T + t
        shared = sequence * (16 * T) + t * 4
        own = shared + heads * (4 * T)
        has_before = row_mask & (t > 0)
        before_even, before_odd = _load_state(state_ptr, token - 1, heads, has_before)
        (b_even_before, b_odd_before, b_hat_even_before, b_hat_odd_before,
         b_rstd_before) = _normed(b_ptr, shared - 4, has_before, b_weight_ptr, b_bias_ptr, heads, eps, T)
        x_before = _load_x(x_ptr, own - 4, has_before)
        c_even, c_odd, c_hat_even, c_hat_odd, c_rstd = _normed(c_ptr, shared, row_mask, c_weight_ptr, c_bias_ptr,
                                                               heads, eps, T)
        dt, raw_dt, decay, raw_a, lam, tanh = _dynamics(extra_ptr, token, heads, row_mask, dt_bias_ptr)
        alpha = precise_exp(dt * decay)
        late = (1.0 - lam) * dt
        gamma = lam * dt
        cos, sin = _cos_sin(3.141592653589793 * dt[:, None] * tanh)
        cos = cos * alpha[:, None]
        sin = sin * alpha[:, None]
        grad_angle = zero
        grad_log_alpha, grad_late, grad_gamma = zero_vector, zero_vector, zero_vector
        c_grad_even, c_grad_odd = zero, zero
        b_grad_even, b_grad_odd = b_grad_even_later, b_grad_odd_later
        b_grad_even_before, b_grad_odd_before = zero, zero
        new_later_even, new_later_odd, new_x_grad = (), (), ()
        for p in tl.static_range(4):
            z = tl.load(extra_ptr + token * 36 + heads * 4 + p, mask=row_mask, other=0.0)
            sigmoid = precise_sigmoid(z)
            grad_out = tl.load(grad_out_ptr + own + p, mask=row_mask, other=0.0)
            y = tl.sum(c_even * state_even[p] + c_odd * state_odd[p], 1) + skip * x_now[p]
            tl.store(grad_extra_ptr + token * 36 + heads * 4 + p,
                     grad_out * y * sigmoid * (1.0 + z * (1.0 - sigmoid)), mask=row_mask)
            grad_y = grad_out * z * sigmoid
            acc_skip += grad_y * x_now[p]
            c_grad_even += grad_y[:, None] * state_even[p]
            c_grad_odd += grad_y[:, None] * state_odd[p]
            grad_even = grad_y[:, None] * c_even + later_even[p]
            grad_odd = grad_y[:, None] * c_odd + later_odd[p]
            b_dot = tl.sum(grad_even * b_even + grad_odd * b_odd, 1)
            grad_gamma += b_dot * x_now[p]
            b_grad_even += (gamma * x_now[p])[:, None] * grad_even
            b_grad_odd += (gamma * x_now[p])[:, None] * grad_odd
            tl.store(grad_x_ptr + own + p, gamma * b_dot + skip * grad_y + x_grad_later[p], mask=row_mask)
            # s = g_{t-1} + late B'_{t-1} x_{t-1}, u = alpha Rot s; cos and sin hold alpha.
            even = before_even[p] + (late * x_before[p])[:, None] * b_even_before
            odd = before_odd[p] + (late * x_before[p])[:, None] * b_odd_before
            turned_even = cos * even + sin * odd
            turned_odd = cos * odd - sin * even
            grad_log_alpha += tl.sum(grad_even * turned_even + grad_odd * turned_odd, 1)
            grad_angle += grad_even * turned_odd - grad_odd * turned_even
            source_even = cos * grad_even - sin * grad_odd
            source_odd = sin * grad_even + cos * grad_odd
            b_dot_before = tl.sum(source_even * b_even_before + source_odd * b_odd_before, 1)
            grad_late += b_dot_before * x_before[p]
            b_grad_even_before += (late * x_before[p])[:, None] * source_even
            b_grad_odd_before += (late * x_before[p])[:, None] * source_odd
            new_x_grad = new_x_grad + (late * b_dot_before,)
            new_later_even = new_later_even + (source_even,)
            new_later_odd = new_later_odd + (source_odd,)
        later_even, later_odd, x_grad_later = new_later_even, new_later_odd, new_x_grad

        grad_dt = (lam * grad_gamma + (1.0 - lam) * grad_late + decay * grad_log_alpha
                   + 3.141592653589793 * tl.sum(grad_angle * tanh, 1)) * precise_sigmoid(raw_dt)
        acc_dt_bias += grad_dt
        tl.store(grad_extra_ptr + token * 36 + 16 + heads, grad_dt, mask=row_mask)
        soft = _softplus(raw_a)
        grad_a = tl.where(soft >= 1e-4, -dt * grad_log_alpha * precise_sigmoid(raw_a), 0.0)
        tl.store(grad_extra_ptr + token * 36 + 20 + heads, grad_a, mask=row_mask)
        tl.store(grad_extra_ptr + token * 36 + 24 + heads, dt * (grad_gamma - grad_late) * lam * (1.0 - lam),
                 mask=row_mask)
        grad_theta = 3.141592653589793 * dt[:, None] * grad_angle * (1.0 - tanh * tanh)
        grad_theta = tl.sum(tl.reshape(grad_theta, (BLOCK, 4, 8)), 1)
        tl.store(grad_extra_ptr + (blocks * T + t)[:, None] * 36 + 28 + pairs[None, :], grad_theta,
                 mask=sequence_mask[:, None])

        acc_b_bias_even += b_grad_even
        acc_b_bias_odd += b_grad_odd
        acc_c_bias_even += c_grad_even
        acc_c_bias_odd += c_grad_odd
        acc_b_weight_even += tl.sum(b_grad_even * b_hat_even, 0)
        acc_b_weight_odd += tl.sum(b_grad_odd * b_hat_odd, 0)
        acc_c_weight_even += tl.sum(c_grad_even * c_hat_even, 0)
        acc_c_weight_odd += tl.sum(c_grad_odd * c_hat_odd, 0)
        shared_block = blocks * (16 * T) + t * 4
        raw_even, raw_odd = _normed_backward(b_grad_even, b_grad_odd, b_hat_even, b_hat_odd, b_rstd, b_weight_ptr)
        _store_state_grad(grad_b_ptr, shared_block, raw_even, raw_odd, sequence_mask, T, BLOCK)
        raw_even, raw_odd = _normed_backward(c_grad_even, c_grad_odd, c_hat_even, c_hat_odd, c_rstd, c_weight_ptr)
        _store_state_grad(grad_c_ptr, shared_block, raw_even, raw_odd, sequence_mask, T, BLOCK)

        b_grad_even_later, b_grad_odd_later = b_grad_even_before, b_grad_odd_before
        state_even, state_odd, x_now = before_even, before_odd, x_before
        b_even, b_odd, b_hat_even, b_hat_odd, b_rstd = (b_even_before, b_odd_before, b_hat_even_before,
                                                        b_hat_odd_before, b_rstd_before)
    base = partial_ptr + tl.program_id(0) * 168
    tl.store(base + 2 * pairs, acc_b_weight_even)
    tl.store(base + 2 * pairs + 1, acc_b_weight_odd)
    tl.store(base + 16 + 2 * pairs, acc_c_weight_even)
    tl.store(base + 17 + 2 * pairs, acc_c_weight_odd)
    head_rows = tl.arange(0, 4)
    bias_columns = head_rows[:, None] * 16 + 2 * pairs[None, :]
    tl.store(base + 32 + bias_columns, tl.sum(tl.reshape(acc_b_bias_even, (BLOCK, 4, 8)), 0))
    tl.store(base + 33 + bias_columns, tl.sum(tl.reshape(acc_b_bias_odd, (BLOCK, 4, 8)), 0))
    tl.store(base + 96 + bias_columns, tl.sum(tl.reshape(acc_c_bias_even, (BLOCK, 4, 8)), 0))
    tl.store(base + 97 + bias_columns, tl.sum(tl.reshape(acc_c_bias_odd, (BLOCK, 4, 8)), 0))
    tl.store(base + 160 + head_rows, tl.sum(tl.reshape(acc_skip, (BLOCK, 4)), 0))
    tl.store(base + 164 + head_rows, tl.sum(tl.reshape(acc_dt_bias, (BLOCK, 4)), 0))


def _check_inputs(c_raw: torch.Tensor, b_raw: torch.Tensor, x: torch.Tensor, extra: torch.Tensor) -> None:
    batch, heads, length, head_dim = c_raw.shape
    if not (c_raw.shape == b_raw.shape == x.shape) or (heads, head_dim) != (4, 4) or not is_power_of_two(length):
        raise ValueError(f"the Mamba-3 scan takes (batch, 4, T, 4) tensors with a power of two T, got {c_raw.shape}")
    if extra.shape != (batch * length, EXTRA):
        raise ValueError(f"the Mamba-3 scan takes ({batch * length}, {EXTRA}) extra inputs, got {tuple(extra.shape)}")


@torch.library.custom_op("recursion_comparison::mamba_scan_saving", mutates_args=())
def mamba_scan_saving(c_raw: torch.Tensor, b_raw: torch.Tensor, x: torch.Tensor, extra: torch.Tensor,
                      b_weight: torch.Tensor, c_weight: torch.Tensor, b_bias: torch.Tensor, c_bias: torch.Tensor,
                      skip: torch.Tensor, dt_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """mamba_scan and its states g (tokens x 4 heads x 4 values x 16)."""
    _check_inputs(c_raw, b_raw, x, extra)
    batch, _, length, _ = x.shape
    out = x.new_empty(x.shape)
    states = x.new_empty(batch * length * 256)
    block, warps = config(x, "forward")
    _forward_kernel[(triton.cdiv(batch, block),)](
        c_raw.contiguous(), b_raw.contiguous(), x.contiguous(), extra.contiguous(), b_weight.contiguous(),
        c_weight.contiguous(), b_bias.contiguous(), c_bias.contiguous(), skip.contiguous(), dt_bias.contiguous(), out,
        states, batch, BC_NORM_EPS, T=length, BLOCK=block, num_warps=warps)
    return out, states


@mamba_scan_saving.register_fake
def _(c_raw, b_raw, x, extra, b_weight, c_weight, b_bias, c_bias, skip, dt_bias):
    return x.new_empty(x.shape), x.new_empty(x.shape[0] * x.shape[2] * 256)


@torch.library.custom_op("recursion_comparison::mamba_scan_backward", mutates_args=())
def mamba_scan_backward(c_raw: torch.Tensor, b_raw: torch.Tensor, x: torch.Tensor, extra: torch.Tensor,
                        b_weight: torch.Tensor, c_weight: torch.Tensor, b_bias: torch.Tensor, c_bias: torch.Tensor,
                        skip: torch.Tensor, dt_bias: torch.Tensor, states: torch.Tensor, grad_out: torch.Tensor
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of c_raw, b_raw, x and extra, and of the parameters as one flat vector."""
    batch, _, length, _ = x.shape
    grads = [x.new_empty(x.shape) for _ in range(3)]
    grad_extra = torch.empty_like(extra)
    block, warps = config(x, "backward")
    programs = triton.cdiv(batch, block)
    partial = x.new_empty(programs, PARAMETERS)
    _backward_kernel[(programs,)](
        c_raw.contiguous(), b_raw.contiguous(), x.contiguous(), extra.contiguous(), b_weight.contiguous(),
        c_weight.contiguous(), b_bias.contiguous(), c_bias.contiguous(), skip.contiguous(), dt_bias.contiguous(),
        states, grad_out.contiguous(), *grads, grad_extra, partial, batch, BC_NORM_EPS, T=length, BLOCK=block,
        num_warps=warps)
    return grads[0], grads[1], grads[2], grad_extra, partial.sum(0)


@mamba_scan_backward.register_fake
def _(c_raw, b_raw, x, extra, b_weight, c_weight, b_bias, c_bias, skip, dt_bias, states, grad_out):
    return (x.new_empty(x.shape), x.new_empty(x.shape), x.new_empty(x.shape), torch.empty_like(extra),
            x.new_empty(PARAMETERS))


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs, output[1])


def _backward(ctx, grad_out, grad_states):
    """Ignores the gradient of the states: no loss reads them."""
    *inputs, states = ctx.saved_tensors
    grad_c, grad_b, grad_x, grad_extra, flat = mamba_scan_backward(*inputs, states, grad_out)
    b_weight, c_weight, b_bias, c_bias, skip, dt_bias = flat.split([16, 16, 64, 64, 4, 4])
    return (grad_c, grad_b, grad_x, grad_extra, b_weight, c_weight, b_bias.view(inputs[6].shape),
            c_bias.view(inputs[7].shape), skip, dt_bias)


mamba_scan_saving.register_autograd(_backward, setup_context=_setup_context)


def mamba_scan(c_raw: torch.Tensor, b_raw: torch.Tensor, x: torch.Tensor, extra: torch.Tensor, b_weight: torch.Tensor,
               c_weight: torch.Tensor, b_bias: torch.Tensor, c_bias: torch.Tensor, skip: torch.Tensor,
               dt_bias: torch.Tensor) -> torch.Tensor:
    """(C^T h + D x) SiLU(z), shape (batch, 4, T, 4); c_raw and b_raw hold the 16 state features as 4 slabs of 4."""
    return mamba_scan_saving(c_raw, b_raw, x, extra, b_weight, c_weight, b_bias, c_bias, skip, dt_bias)[0]
