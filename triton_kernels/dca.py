"""GRN-v3 reads of DeepCrossAttention (Heddes et al. 2025, arXiv:2502.06785, Fig. 3) as Triton kernels.

Read o over the entries G_t is sum_t relu(b_ot + w_o . (LN(G_t) gain_o + shift_o)) G_t. Every read of one call uses the
same entries, so an entry is loaded and normalized once. Parameter gradients are per-program partial sums that torch
adds, so the result is deterministic.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from triton_kernels.common import device_capability, is_dot_size, layer_norm_backward, load_tile, store_tile

# (BLOCK_M, warps) forward and (BLOCK_M, warps, programs) backward; DEFAULT for other GPUs and CPU.
DEFAULT = {"forward": (16, 2), "backward": (16, 1, 480)}
CONFIGS: dict[tuple[int, int], dict[str, tuple[int, ...]]] = {
    (7, 5): {"forward": (16, 1), "backward": (16, 1, 960)},  # Kaggle T4, measured by speed.py
}


def config(tensor: torch.Tensor, direction: str) -> tuple[int, ...]:
    if not tensor.is_cuda:
        return DEFAULT[direction]
    return CONFIGS.get(device_capability(tensor.device.index), DEFAULT)[direction]


@triton.jit
def _normalize(entry, eps, C: tl.constexpr):
    centered = entry - (tl.sum(entry, 1) / C)[:, None]
    rstd = tl.rsqrt(tl.sum(centered * centered, 1) / C + eps)
    return centered * rstd[:, None], rstd


@triton.jit
def _read_parameters(weight_ptr, gain_ptr, shift_ptr, read, C: tl.constexpr):
    """w_o * gain_o (C,) and the constant w_o . shift_o: the score is hat . (w gain) + w . shift."""
    columns = read * C + tl.arange(0, C)
    weight = tl.load(weight_ptr + columns)
    return weight * tl.load(gain_ptr + columns), tl.sum(weight * tl.load(shift_ptr + columns), 0)


@triton.jit
def _forward_kernel(entry_ptrs, bias_ptr, weight_ptr, gain_ptr, shift_ptr, output_ptrs, M, eps, N: tl.constexpr,
                    READS: tl.constexpr, C: tl.constexpr, BLOCK_M: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    columns = tl.arange(0, C)
    outputs = ()
    for _ in tl.static_range(READS):
        outputs = outputs + (tl.zeros((BLOCK_M, C), tl.float32),)
    for index in tl.static_range(N):
        entry = load_tile(entry_ptrs[index], rows, row_mask, C)
        hat, _ = _normalize(entry, eps, C)
        updated = ()
        for read in tl.static_range(READS):
            scaled, constant = _read_parameters(weight_ptr, gain_ptr, shift_ptr, read, C)
            score = tl.sum(hat * scaled[None, :], 1) + constant
            bias = tl.load(bias_ptr + (read * N + index) * C + columns)
            updated = updated + (outputs[read] + tl.maximum(score[:, None] + bias[None, :], 0.0) * entry,)
        outputs = updated
    for read in tl.static_range(READS):
        store_tile(output_ptrs[read], rows, row_mask, outputs[read], C)


@triton.jit
def _backward_kernel(entry_ptrs, bias_ptr, weight_ptr, gain_ptr, shift_ptr, grad_output_ptrs, grad_entry_ptrs,
                     partial_ptr, M, eps, N: tl.constexpr, READS: tl.constexpr, C: tl.constexpr, P: tl.constexpr,
                     BLOCK_M: tl.constexpr):
    program = tl.program_id(0)
    columns = tl.arange(0, C)
    bias_sums = ()
    for _ in tl.static_range(N * READS):
        bias_sums = bias_sums + (tl.zeros((C,), tl.float32),)
    hat_sums = ()
    score_sums = ()
    for _ in tl.static_range(READS):
        hat_sums = hat_sums + (tl.zeros((C,), tl.float32),)
        score_sums = score_sums + (tl.zeros((C,), tl.float32),)
    for block in range(program, tl.cdiv(M, BLOCK_M), tl.num_programs(0)):
        rows = block * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        new_bias_sums = ()
        for index in tl.static_range(N):
            entry = load_tile(entry_ptrs[index], rows, row_mask, C)
            hat, rstd = _normalize(entry, eps, C)
            grad_entry = tl.zeros((BLOCK_M, C), tl.float32)
            grad_hat = tl.zeros((BLOCK_M, C), tl.float32)
            new_hat_sums = ()
            new_score_sums = ()
            for read in tl.static_range(READS):
                scaled, constant = _read_parameters(weight_ptr, gain_ptr, shift_ptr, read, C)
                score = tl.sum(hat * scaled[None, :], 1) + constant
                raw = score[:, None] + tl.load(bias_ptr + (read * N + index) * C + columns)[None, :]
                grad_output = load_tile(grad_output_ptrs[read], rows, row_mask, C)
                grad_entry += tl.maximum(raw, 0.0) * grad_output
                grad_raw = tl.where(raw > 0.0, grad_output * entry, 0.0)
                grad_score = tl.sum(grad_raw, 1)
                grad_hat += grad_score[:, None] * scaled[None, :]
                new_bias_sums = new_bias_sums + (bias_sums[index * READS + read] + tl.sum(grad_raw, 0),)
                new_hat_sums = new_hat_sums + (hat_sums[read] + tl.sum(grad_score[:, None] * hat, 0),)
                new_score_sums = new_score_sums + (score_sums[read] + tl.sum(grad_score, 0),)
            hat_sums = new_hat_sums
            score_sums = new_score_sums
            store_tile(grad_entry_ptrs[index], rows, row_mask, grad_entry + layer_norm_backward(grad_hat, hat, rstd, C),
                       C)
        bias_sums = new_bias_sums
    base = partial_ptr + program * P
    for index in tl.static_range(N):
        for read in tl.static_range(READS):
            tl.store(base + (read * N + index) * C + columns, bias_sums[index * READS + read])
    for read in tl.static_range(READS):
        tl.store(base + (N * READS + read) * C + columns, hat_sums[read])
        tl.store(base + (N * READS + READS + read) * C + columns, score_sums[read])


def _check_inputs(entries: list[torch.Tensor], bias: torch.Tensor, weight: torch.Tensor, gain: torch.Tensor,
                  shift: torch.Tensor) -> None:
    rows, width = entries[0].shape
    reads = weight.shape[0]
    if not is_dot_size(width):
        raise ValueError(f"DCA: width {width} must be a power of 2 >= 16")
    if any(entry.shape != (rows, width) or entry.dtype != torch.float32 for entry in entries):
        raise ValueError("DCA: every entry must be an fp32 (M, C) tensor")
    if bias.shape != (reads, len(entries), width) or any(value.shape != (reads, width) for value in (weight, gain,
                                                                                                    shift)):
        raise ValueError(f"DCA: bias {tuple(bias.shape)}, expected ({reads}, {len(entries)}, {width}); weight, gain "
                         f"and shift ({reads}, {width})")


@torch.library.custom_op("recursion_comparison::grn_read", mutates_args=())
def grn_read(entries: list[torch.Tensor], bias: torch.Tensor, weight: torch.Tensor, gain: torch.Tensor,
             shift: torch.Tensor, eps: float) -> list[torch.Tensor]:
    """The reads (M, C) of entries (M, C): bias (reads, entries, C), and weight, gain and shift (reads, C)."""
    _check_inputs(entries, bias, weight, gain, shift)
    rows, width = entries[0].shape
    outputs = [torch.empty_like(entries[0]) for _ in range(weight.shape[0])]
    block_m, warps = config(entries[0], "forward")
    _forward_kernel[(triton.cdiv(rows, block_m),)](
        tuple(entry.contiguous() for entry in entries), bias.contiguous(), weight.contiguous(), gain.contiguous(),
        shift.contiguous(), tuple(outputs), rows, eps, N=len(entries), READS=weight.shape[0], C=width, BLOCK_M=block_m,
        num_warps=warps)
    return outputs


@grn_read.register_fake
def _(entries, bias, weight, gain, shift, eps):
    return [torch.empty_like(entries[0]) for _ in range(weight.shape[0])]


@torch.library.custom_op("recursion_comparison::grn_read_backward", mutates_args=())
def grn_read_backward(entries: list[torch.Tensor], bias: torch.Tensor, weight: torch.Tensor, gain: torch.Tensor,
                      shift: torch.Tensor, grad_outputs: list[torch.Tensor], eps: float) -> list[torch.Tensor]:
    """Gradients of bias, weight, gain and shift, then of every entry."""
    rows, width = entries[0].shape
    count, reads = len(entries), weight.shape[0]
    block_m, warps, limit = config(entries[0], "backward")
    programs = min(limit, triton.cdiv(rows, block_m))
    size = (count * reads + 2 * reads) * width
    partial = entries[0].new_empty(programs, size)
    grad_entries = [torch.empty_like(entry) for entry in entries]
    _backward_kernel[(programs,)](
        tuple(entry.contiguous() for entry in entries), bias.contiguous(), weight.contiguous(), gain.contiguous(),
        shift.contiguous(), tuple(grad.contiguous() for grad in grad_outputs), tuple(grad_entries), partial, rows, eps,
        N=count, READS=reads, C=width, P=size, BLOCK_M=block_m, num_warps=warps)
    total = partial.sum(0)
    grad_bias = total[:count * reads * width].view(reads, count, width)
    hat_sum, score_sum = total[count * reads * width:].view(2, reads, width)
    # The score is hat . (w gain) + w . shift; score_sum repeats the summed score gradient in every column.
    return [grad_bias, hat_sum * gain + score_sum * shift, hat_sum * weight, score_sum * weight, *grad_entries]


@grn_read_backward.register_fake
def _(entries, bias, weight, gain, shift, grad_outputs, eps):
    return [torch.empty_like(bias), torch.empty_like(weight), torch.empty_like(gain), torch.empty_like(shift),
            *[torch.empty_like(entry) for entry in entries]]


def _setup_context(ctx, inputs, output):
    entries, bias, weight, gain, shift, eps = inputs
    ctx.save_for_backward(bias, weight, gain, shift, *entries)
    ctx.eps = eps


def _backward(ctx, grad_outputs):
    bias, weight, gain, shift, *entries = ctx.saved_tensors
    grad_bias, grad_weight, grad_gain, grad_shift, *grad_entries = grn_read_backward(
        entries, bias, weight, gain, shift, list(grad_outputs), ctx.eps)
    return grad_entries, grad_bias, grad_weight, grad_gain, grad_shift, None


grn_read.register_autograd(_backward, setup_context=_setup_context)


def grn_read_by_torch(entries: list[torch.Tensor], bias: torch.Tensor, weight: torch.Tensor, gain: torch.Tensor,
                      shift: torch.Tensor, eps: float) -> list[torch.Tensor]:
    """grn_read in torch ops, for entries (..., C)."""
    stacked = torch.stack(entries, dim=-2).unsqueeze(-3)
    hat = torch.nn.functional.layer_norm(stacked, (stacked.shape[-1],), eps=eps)
    score = ((hat * gain.unsqueeze(-2) + shift.unsqueeze(-2)) * weight.unsqueeze(-2)).sum(-1, keepdim=True)
    return list((torch.relu(score + bias) * stacked).sum(-2).unbind(-2))
