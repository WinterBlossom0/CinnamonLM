"""Read side of a Hyperloop hyper-connection (Zeitoun et al. 2026, arXiv:2604.21254, Sec. 3) as Triton kernels.

For n streams of width C and the 3n rows of W (pre, post, res): z = RMSNorm(y) * norm_weight and the connection weights
s = sigmoid(gate_scale * (z W^T) + bias) give mixed = sum_k s_pre[k] y_k, write = s_post = H_post / 2, keep = s_res.
One forward and one backward kernel replace about 12 compiled kernels per pass: y is read 2 and 3 times, not about 10.
Parameter gradients are per-program partial sums that torch adds, so the result is deterministic.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from triton_kernels.common import is_dot_size

# Fastest on a T4 in both speed.py sweeps (81,920 rows).
BLOCK_M = 32
WARPS = 1


@triton.jit
def _stream(flat_ptr, rows, row_mask, stream_index, N: tl.constexpr, C: tl.constexpr):
    columns = tl.arange(0, C)
    return tl.load(flat_ptr + rows[:, None] * (N * C) + stream_index * C + columns[None, :], mask=row_mask[:, None],
                   other=0.0)


@triton.jit
def _weight_t(weight_ptr, stream_index, N: tl.constexpr, C: tl.constexpr, R: tl.constexpr):
    """W[:, kC:(k+1)C]^T as (C, R), zero in the rows past 3n."""
    weight_rows = tl.arange(0, R)
    columns = tl.arange(0, C)
    return tl.load(weight_ptr + weight_rows[None, :] * (N * C) + stream_index * C + columns[:, None],
                   mask=weight_rows[None, :] < 3 * N, other=0.0)


@triton.jit
def _connection_column(connections, weight_rows, index):
    return tl.sum(tl.where(weight_rows[None, :] == index, connections, 0.0), 1)


@triton.jit
def _compute_connections(flat_ptr, weight_ptr, gate_scale_ptr, bias_ptr, norm_weight_ptr, rows, row_mask, eps,
                         N: tl.constexpr, C: tl.constexpr, R: tl.constexpr, BLOCK_M: tl.constexpr):
    """rstd, raw = (y * norm_weight) W^T, logits = rstd * raw, and the connection weights s."""
    weight_rows = tl.arange(0, R)
    columns = tl.arange(0, C)
    sum_squares = tl.zeros((BLOCK_M,), tl.float32)
    raw = tl.zeros((BLOCK_M, R), tl.float32)
    for stream_index in tl.static_range(N):
        stream = _stream(flat_ptr, rows, row_mask, stream_index, N, C)
        sum_squares += tl.sum(stream * stream, 1)
        norm_weight = tl.load(norm_weight_ptr + stream_index * C + columns)
        # IEEE fp32 tl.dot, as the cuBLAS matmul of the unfused model.
        raw += tl.dot(stream * norm_weight[None, :], _weight_t(weight_ptr, stream_index, N, C, R),
                      input_precision="ieee")
    # rstd is a per-row factor of z, so it scales after the matmul and y is read once.
    rstd = tl.rsqrt(sum_squares / (N * C) + eps)
    logits = raw * rstd[:, None]
    gate_scale = tl.load(gate_scale_ptr + weight_rows, mask=weight_rows < 3 * N, other=0.0)
    bias = tl.load(bias_ptr + weight_rows, mask=weight_rows < 3 * N, other=0.0)
    return rstd, raw, logits, tl.sigmoid(logits * gate_scale[None, :] + bias[None, :])


@triton.jit
def _forward_kernel(flat_ptr, weight_ptr, gate_scale_ptr, bias_ptr, norm_weight_ptr, mixed_ptr, write_ptr, keep_ptr, M,
                    eps, N: tl.constexpr, C: tl.constexpr, R: tl.constexpr, BLOCK_M: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    weight_rows = tl.arange(0, R)
    columns = tl.arange(0, C)
    _, _, _, connections = _compute_connections(flat_ptr, weight_ptr, gate_scale_ptr, bias_ptr, norm_weight_ptr, rows,
                                                row_mask, eps, N, C, R, BLOCK_M)
    mixed = tl.zeros((BLOCK_M, C), tl.float32)
    for stream_index in tl.static_range(N):
        mixed += (_connection_column(connections, weight_rows, stream_index)[:, None]
                  * _stream(flat_ptr, rows, row_mask, stream_index, N, C))
    tl.store(mixed_ptr + rows[:, None] * C + columns[None, :], mixed, mask=row_mask[:, None])
    is_write = (weight_rows[None, :] >= N) & (weight_rows[None, :] < 2 * N)
    is_keep = (weight_rows[None, :] >= 2 * N) & (weight_rows[None, :] < 3 * N)
    tl.store(write_ptr + rows[:, None] * N + (weight_rows[None, :] - N), connections, mask=row_mask[:, None] & is_write)
    tl.store(keep_ptr + rows[:, None] * N + (weight_rows[None, :] - 2 * N), connections,
             mask=row_mask[:, None] & is_keep)


@triton.jit
def _backward_kernel(flat_ptr, weight_ptr, gate_scale_ptr, bias_ptr, norm_weight_ptr, grad_mixed_ptr, grad_write_ptr,
                     grad_keep_ptr, grad_flat_ptr, grad_weight_ptr, grad_gate_scale_ptr, grad_bias_ptr,
                     grad_norm_weight_ptr, M, eps, N: tl.constexpr, C: tl.constexpr, R: tl.constexpr,
                     BLOCK_M: tl.constexpr):
    program = tl.program_id(0)
    rows = program * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    weight_rows = tl.arange(0, R)
    columns = tl.arange(0, C)
    rstd, raw, logits, connections = _compute_connections(flat_ptr, weight_ptr, gate_scale_ptr, bias_ptr,
                                                          norm_weight_ptr, rows, row_mask, eps, N, C, R, BLOCK_M)
    grad_mixed = tl.load(grad_mixed_ptr + rows[:, None] * C + columns[None, :], mask=row_mask[:, None], other=0.0)
    is_write = (weight_rows[None, :] >= N) & (weight_rows[None, :] < 2 * N)
    is_keep = (weight_rows[None, :] >= 2 * N) & (weight_rows[None, :] < 3 * N)
    grad_connections = tl.load(grad_write_ptr + rows[:, None] * N + (weight_rows[None, :] - N),
                               mask=row_mask[:, None] & is_write, other=0.0)
    grad_connections += tl.load(grad_keep_ptr + rows[:, None] * N + (weight_rows[None, :] - 2 * N),
                                mask=row_mask[:, None] & is_keep, other=0.0)
    for stream_index in tl.static_range(N):
        grad_read = tl.sum(grad_mixed * _stream(flat_ptr, rows, row_mask, stream_index, N, C), 1)
        grad_connections += tl.where(weight_rows[None, :] == stream_index, grad_read[:, None], 0.0)
    grad_pre_sigmoid = grad_connections * connections * (1.0 - connections)
    tl.store(grad_bias_ptr + program * R + weight_rows, tl.sum(grad_pre_sigmoid, 0))
    tl.store(grad_gate_scale_ptr + program * R + weight_rows, tl.sum(grad_pre_sigmoid * logits, 0))
    gate_scale = tl.load(gate_scale_ptr + weight_rows, mask=weight_rows < 3 * N, other=0.0)
    grad_logits = grad_pre_sigmoid * gate_scale[None, :]
    # logits = rstd * raw, and d rstd / d y = -rstd^3 y / (nC).
    grad_raw = grad_logits * rstd[:, None]
    grad_rstd_coeff = -tl.sum(grad_logits * raw, 1) * rstd * rstd * rstd / (N * C)
    for stream_index in tl.static_range(N):
        stream = _stream(flat_ptr, rows, row_mask, stream_index, N, C)
        norm_weight = tl.load(norm_weight_ptr + stream_index * C + columns)
        weight_t = _weight_t(weight_ptr, stream_index, N, C, R)
        grad_weight_t = tl.dot(tl.trans(stream * norm_weight[None, :]), grad_raw, input_precision="ieee")
        tl.store(grad_weight_ptr + ((program * N + stream_index) * C + columns[:, None]) * R + weight_rows[None, :],
                 grad_weight_t)
        grad_scaled = tl.dot(grad_raw, tl.trans(weight_t), input_precision="ieee")
        tl.store(grad_norm_weight_ptr + program * (N * C) + stream_index * C + columns, tl.sum(grad_scaled * stream, 0))
        grad_stream = (grad_scaled * norm_weight[None, :] + grad_rstd_coeff[:, None] * stream
                       + _connection_column(connections, weight_rows, stream_index)[:, None] * grad_mixed)
        tl.store(grad_flat_ptr + rows[:, None] * (N * C) + stream_index * C + columns[None, :], grad_stream,
                 mask=row_mask[:, None])


def _padded_rows(streams: int) -> int:
    # tl.dot needs each dimension >= 16 and a power of 2.
    return max(16, triton.next_power_of_2(3 * streams))


def _check_shapes(flat: torch.Tensor, weight: torch.Tensor, streams: int) -> None:
    width = flat.shape[1]
    if flat.dtype != torch.float32 or not flat.is_cuda:
        raise ValueError("the Hyperloop kernels take fp32 CUDA tensors")
    if width % streams != 0 or not is_dot_size(width // streams):
        raise ValueError(f"stream width {width}/{streams} must be a power of 2 >= 16 (tl.dot)")
    if weight.shape != (3 * streams, width):
        raise ValueError(f"weight {tuple(weight.shape)}, expected {(3 * streams, width)}")


@torch.library.custom_op("recursion_comparison::hyperloop_read", mutates_args=())
def hyperloop_read(flat: torch.Tensor, weight: torch.Tensor, gate_scale: torch.Tensor, bias: torch.Tensor,
                   norm_weight: torch.Tensor, streams: int,
                   eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """flat (M, n*C), weight (3n, n*C), gate_scale, bias (3n,), norm_weight (n*C,): mixed (M, C), write, keep (M, n)."""
    _check_shapes(flat, weight, streams)
    flat = flat.contiguous()
    rows, width = flat.shape
    mixed = flat.new_empty(rows, width // streams)
    write, keep = flat.new_empty(rows, streams), flat.new_empty(rows, streams)
    _forward_kernel[(triton.cdiv(rows, BLOCK_M),)](flat, weight.contiguous(), gate_scale, bias, norm_weight, mixed,
                                                   write, keep, rows, eps, N=streams, C=width // streams,
                                                   R=_padded_rows(streams), BLOCK_M=BLOCK_M, num_warps=WARPS)
    return mixed, write, keep


@hyperloop_read.register_fake
def _(flat, weight, gate_scale, bias, norm_weight, streams, eps):
    rows, width = flat.shape
    return flat.new_empty(rows, width // streams), flat.new_empty(rows, streams), flat.new_empty(rows, streams)


@torch.library.custom_op("recursion_comparison::hyperloop_read_backward", mutates_args=())
def hyperloop_read_backward(flat: torch.Tensor, weight: torch.Tensor, gate_scale: torch.Tensor, bias: torch.Tensor,
                            norm_weight: torch.Tensor, grad_mixed: torch.Tensor, grad_write: torch.Tensor,
                            grad_keep: torch.Tensor, streams: int, eps: float
                            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = flat.contiguous()
    rows, width = flat.shape
    stream_width, padded = width // streams, _padded_rows(streams)
    programs = triton.cdiv(rows, BLOCK_M)
    grad_flat = torch.empty_like(flat)
    grad_weight_t = flat.new_empty(programs, streams, stream_width, padded)
    grad_gate_scale, grad_bias = flat.new_empty(programs, padded), flat.new_empty(programs, padded)
    grad_norm_weight = flat.new_empty(programs, width)
    _backward_kernel[(programs,)](flat, weight.contiguous(), gate_scale, bias, norm_weight, grad_mixed.contiguous(),
                                  grad_write.contiguous(), grad_keep.contiguous(), grad_flat, grad_weight_t,
                                  grad_gate_scale, grad_bias, grad_norm_weight, rows, eps, N=streams, C=stream_width,
                                  R=padded, BLOCK_M=BLOCK_M, num_warps=WARPS)
    weight_rows = 3 * streams
    # (stream, c, j) -> W[j, stream * C + c]
    grad_weight = grad_weight_t.sum(0)[..., :weight_rows].permute(2, 0, 1).reshape(weight_rows, width).contiguous()
    return (grad_flat, grad_weight, grad_gate_scale.sum(0)[:weight_rows], grad_bias.sum(0)[:weight_rows],
            grad_norm_weight.sum(0))


@hyperloop_read_backward.register_fake
def _(flat, weight, gate_scale, bias, norm_weight, grad_mixed, grad_write, grad_keep, streams, eps):
    return (torch.empty_like(flat), torch.empty_like(weight), torch.empty_like(gate_scale), torch.empty_like(bias),
            torch.empty_like(norm_weight))


def _setup_context(ctx, inputs, output):
    flat, weight, gate_scale, bias, norm_weight, streams, eps = inputs
    ctx.save_for_backward(flat, weight, gate_scale, bias, norm_weight)
    ctx.streams, ctx.eps = streams, eps


def _backward(ctx, grad_mixed, grad_write, grad_keep):
    flat = ctx.saved_tensors[0]
    rows, width = flat.shape
    sizes = (width // ctx.streams, ctx.streams, ctx.streams)
    output_grads = [torch.zeros(rows, size, device=flat.device) if grad is None else grad
                    for grad, size in zip((grad_mixed, grad_write, grad_keep), sizes)]
    grads = hyperloop_read_backward(*ctx.saved_tensors, *output_grads, ctx.streams, ctx.eps)
    return (*grads, None, None)


hyperloop_read.register_autograd(_backward, setup_context=_setup_context)
