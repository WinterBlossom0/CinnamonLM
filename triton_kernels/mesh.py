"""One MeSH step after its layers (Yu et al. 2026, arXiv:2510.07739, Sec. 3.2) as Triton kernels. With embeddings e,
kept outputs y_i with write weights w_i (i <= s) and the read weights r of step s, over B slots:

    x = r_0 e + sum_i <r, w_i> y_i,   w' = softmax(W_write x + b_write),   r' = softmax(W_read x + b_read)

x equals the slot-buffer read sum_b r_b m_b without the buffer. tl.dot runs in IEEE fp32, as cuBLAS does; parameter
gradients are per-program partial sums, so they are deterministic.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from triton_kernels.common import is_dot_size, load_tile, store_tile

# Slot weights are padded to this many columns in registers, as tl.dot needs each dimension >= 16.
SLOTS_PAD = 16
# T4 (speed.py, 9 steps, 2 sweeps): 32 / 1 and 64 / 4 warps differ within noise (8.5-10.4 ms).
BLOCK_M = 32
WARPS = 1


@triton.jit
def _slots(ptr, rows, row_mask, SLOTS: tl.constexpr, PADDED_SLOTS: tl.constexpr):
    """(BLOCK_M, PADDED_SLOTS) slot weights stored with SLOTS columns, zero past SLOTS."""
    slot = tl.arange(0, PADDED_SLOTS)
    return tl.load(ptr + rows[:, None] * SLOTS + slot[None, :], mask=row_mask[:, None] & (slot[None, :] < SLOTS),
                   other=0.0)


@triton.jit
def _store_slots(ptr, rows, row_mask, values, SLOTS: tl.constexpr, PADDED_SLOTS: tl.constexpr):
    slot = tl.arange(0, PADDED_SLOTS)
    tl.store(ptr + rows[:, None] * SLOTS + slot[None, :], values, mask=row_mask[:, None] & (slot[None, :] < SLOTS))


@triton.jit
def _router_weight(router_weight_ptr, first_row, SLOTS: tl.constexpr, C: tl.constexpr, PADDED_SLOTS: tl.constexpr):
    """SLOTS rows of the (2B, C) router weight from first_row, as (PADDED_SLOTS, C) with zero rows past SLOTS."""
    slot = tl.arange(0, PADDED_SLOTS)
    columns = tl.arange(0, C)
    return tl.load(router_weight_ptr + (first_row + slot[:, None]) * C + columns[None, :], mask=slot[:, None] < SLOTS,
                   other=0.0)


@triton.jit
def _softmax_slots(logits, SLOTS: tl.constexpr, PADDED_SLOTS: tl.constexpr):
    slot = tl.arange(0, PADDED_SLOTS)
    logits = tl.where(slot[None, :] < SLOTS, logits, float("-inf"))
    exp = tl.exp(logits - tl.max(logits, 1)[:, None])
    return exp / tl.sum(exp, 1)[:, None]


@triton.jit
def _read_state(embeddings_ptr, kept_ptrs, writes_ptrs, read, rows, row_mask, N: tl.constexpr, SLOTS: tl.constexpr,
                C: tl.constexpr, PADDED_SLOTS: tl.constexpr):
    slot = tl.arange(0, PADDED_SLOTS)
    state = tl.sum(tl.where(slot[None, :] == 0, read, 0.0), 1)[:, None] * load_tile(embeddings_ptr, rows, row_mask, C)
    for kept_index in tl.static_range(N):
        weight = tl.sum(read * _slots(writes_ptrs[kept_index], rows, row_mask, SLOTS, PADDED_SLOTS), 1)
        state += weight[:, None] * load_tile(kept_ptrs[kept_index], rows, row_mask, C)
    return state


@triton.jit
def _forward_kernel(embeddings_ptr, kept_ptrs, writes_ptrs, read_ptr, router_weight_ptr, router_bias_ptr, state_ptr,
                    next_write_ptr, next_read_ptr, M, N: tl.constexpr, SLOTS: tl.constexpr, HAS_NEXT: tl.constexpr,
                    C: tl.constexpr, PADDED_SLOTS: tl.constexpr, BLOCK_M: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    read = _slots(read_ptr, rows, row_mask, SLOTS, PADDED_SLOTS)
    state = _read_state(embeddings_ptr, kept_ptrs, writes_ptrs, read, rows, row_mask, N, SLOTS, C, PADDED_SLOTS)
    store_tile(state_ptr, rows, row_mask, state, C)
    if HAS_NEXT:
        slot = tl.arange(0, PADDED_SLOTS)
        bias_mask = slot < SLOTS
        write_weight = _router_weight(router_weight_ptr, 0, SLOTS, C, PADDED_SLOTS)
        write_logits = tl.dot(state, tl.trans(write_weight), input_precision="ieee")
        write_logits += tl.load(router_bias_ptr + slot, mask=bias_mask, other=0.0)[None, :]
        read_weight = _router_weight(router_weight_ptr, SLOTS, SLOTS, C, PADDED_SLOTS)
        read_logits = tl.dot(state, tl.trans(read_weight), input_precision="ieee")
        read_logits += tl.load(router_bias_ptr + SLOTS + slot, mask=bias_mask, other=0.0)[None, :]
        _store_slots(next_write_ptr, rows, row_mask, _softmax_slots(write_logits, SLOTS, PADDED_SLOTS), SLOTS,
                     PADDED_SLOTS)
        _store_slots(next_read_ptr, rows, row_mask, _softmax_slots(read_logits, SLOTS, PADDED_SLOTS), SLOTS,
                     PADDED_SLOTS)


@triton.jit
def _router_backward(probs_ptr, grad_probs_ptr, state, router_weight_ptr, grad_router_weight_ptr,
                     grad_router_bias_ptr, program, half, rows, row_mask, SLOTS: tl.constexpr, C: tl.constexpr,
                     PADDED_SLOTS: tl.constexpr):
    """Store this block's router weight and bias gradients of one half (0 write, 1 read); return its grad of x."""
    slot = tl.arange(0, PADDED_SLOTS)
    columns = tl.arange(0, C)
    probs = _slots(probs_ptr, rows, row_mask, SLOTS, PADDED_SLOTS)
    grad_probs = _slots(grad_probs_ptr, rows, row_mask, SLOTS, PADDED_SLOTS)
    # The padded columns have probability 0, so their gradient is 0.
    grad_logits = probs * (grad_probs - tl.sum(grad_probs * probs, 1)[:, None])
    offsets = ((program * 2 + half) * PADDED_SLOTS + slot[:, None]) * C + columns[None, :]
    tl.store(grad_router_weight_ptr + offsets, tl.dot(tl.trans(grad_logits), state, input_precision="ieee"))
    tl.store(grad_router_bias_ptr + (program * 2 + half) * PADDED_SLOTS + slot, tl.sum(grad_logits, 0))
    return tl.dot(grad_logits, _router_weight(router_weight_ptr, half * SLOTS, SLOTS, C, PADDED_SLOTS),
                  input_precision="ieee")


@triton.jit
def _backward_kernel(embeddings_ptr, kept_ptrs, writes_ptrs, read_ptr, router_weight_ptr, state_ptr, next_write_ptr,
                     next_read_ptr, grad_state_ptr, grad_next_write_ptr, grad_next_read_ptr, grad_embeddings_ptr,
                     grad_kept_ptrs, grad_writes_ptrs, grad_read_ptr, grad_router_weight_ptr, grad_router_bias_ptr, M,
                     N: tl.constexpr, SLOTS: tl.constexpr, HAS_NEXT: tl.constexpr, C: tl.constexpr,
                     PADDED_SLOTS: tl.constexpr, BLOCK_M: tl.constexpr):
    program = tl.program_id(0)
    rows = program * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    slot = tl.arange(0, PADDED_SLOTS)
    grad_state = load_tile(grad_state_ptr, rows, row_mask, C)
    if HAS_NEXT:
        state = load_tile(state_ptr, rows, row_mask, C)
        grad_state += _router_backward(next_write_ptr, grad_next_write_ptr, state, router_weight_ptr,
                                       grad_router_weight_ptr, grad_router_bias_ptr, program, 0, rows, row_mask, SLOTS,
                                       C, PADDED_SLOTS)
        grad_state += _router_backward(next_read_ptr, grad_next_read_ptr, state, router_weight_ptr,
                                       grad_router_weight_ptr, grad_router_bias_ptr, program, 1, rows, row_mask, SLOTS,
                                       C, PADDED_SLOTS)
    read = _slots(read_ptr, rows, row_mask, SLOTS, PADDED_SLOTS)
    embeddings = load_tile(embeddings_ptr, rows, row_mask, C)
    store_tile(grad_embeddings_ptr, rows, row_mask,
           tl.sum(tl.where(slot[None, :] == 0, read, 0.0), 1)[:, None] * grad_state, C)
    grad_read = tl.where(slot[None, :] == 0, tl.sum(grad_state * embeddings, 1)[:, None], 0.0)
    for kept_index in tl.static_range(N):
        write = _slots(writes_ptrs[kept_index], rows, row_mask, SLOTS, PADDED_SLOTS)
        kept_grad = tl.sum(grad_state * load_tile(kept_ptrs[kept_index], rows, row_mask, C), 1)
        store_tile(grad_kept_ptrs[kept_index], rows, row_mask, tl.sum(read * write, 1)[:, None] * grad_state, C)
        _store_slots(grad_writes_ptrs[kept_index], rows, row_mask, read * kept_grad[:, None], SLOTS, PADDED_SLOTS)
        grad_read += write * kept_grad[:, None]
    _store_slots(grad_read_ptr, rows, row_mask, grad_read, SLOTS, PADDED_SLOTS)


def _check_shapes(embeddings: torch.Tensor, kept: list[torch.Tensor], writes: list[torch.Tensor],
                  read: torch.Tensor, slots: int) -> None:
    rows, width = embeddings.shape
    if embeddings.dtype != torch.float32 or not embeddings.is_cuda:
        raise ValueError("the MeSH kernels take fp32 CUDA tensors")
    if not is_dot_size(width) or not 0 < slots <= SLOTS_PAD:
        raise ValueError(f"width {width} must be a power of 2 >= 16 (tl.dot) and slots {slots} in 1..{SLOTS_PAD}")
    if (len(kept) != len(writes) or any(tensor.shape != (rows, width) for tensor in kept)
            or any(tensor.shape != (rows, slots) for tensor in [*writes, read])):
        raise ValueError("kept outputs (M, C) and slot weights (M, B), one write per kept output")


@torch.library.custom_op("recursion_comparison::mesh_step", mutates_args=())
def mesh_step(embeddings: torch.Tensor, kept: list[torch.Tensor], writes: list[torch.Tensor], read: torch.Tensor,
              router_weight: torch.Tensor, router_bias: torch.Tensor, slots: int,
              has_next: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Next state (M, C) and, if has_next, its write and read weights (M, B); router_weight is (2B, C)."""
    _check_shapes(embeddings, kept, writes, read, slots)
    rows, width = embeddings.shape
    state = torch.empty_like(embeddings)
    next_rows = rows if has_next else 0
    next_write, next_read = embeddings.new_empty(next_rows, slots), embeddings.new_empty(next_rows, slots)
    _forward_kernel[(triton.cdiv(rows, BLOCK_M),)](
        embeddings.contiguous(), tuple(tensor.contiguous() for tensor in kept),
        tuple(tensor.contiguous() for tensor in writes), read.contiguous(), router_weight.contiguous(),
        router_bias.contiguous(), state, next_write, next_read, rows, N=len(kept), SLOTS=slots, HAS_NEXT=has_next,
        C=width, PADDED_SLOTS=SLOTS_PAD, BLOCK_M=BLOCK_M, num_warps=WARPS)
    return state, next_write, next_read


@mesh_step.register_fake
def _(embeddings, kept, writes, read, router_weight, router_bias, slots, has_next):
    rows = embeddings.shape[0] if has_next else 0
    return torch.empty_like(embeddings), embeddings.new_empty(rows, slots), embeddings.new_empty(rows, slots)


@torch.library.custom_op("recursion_comparison::mesh_step_backward", mutates_args=())
def mesh_step_backward(embeddings: torch.Tensor, kept: list[torch.Tensor], writes: list[torch.Tensor],
                       read: torch.Tensor, router_weight: torch.Tensor, state: torch.Tensor, next_write: torch.Tensor,
                       next_read: torch.Tensor, grad_state: torch.Tensor, grad_write: torch.Tensor,
                       grad_read: torch.Tensor, slots: int, has_next: bool) -> list[torch.Tensor]:
    rows, width = embeddings.shape
    programs = triton.cdiv(rows, BLOCK_M)
    grad_embeddings, grad_current_read = torch.empty_like(embeddings), torch.empty_like(read)
    grad_kept = [torch.empty_like(tensor) for tensor in kept]
    grad_writes = [torch.empty_like(tensor) for tensor in writes]
    grad_router_weight_partial = embeddings.new_zeros(programs, 2, SLOTS_PAD, width)
    grad_router_bias_partial = embeddings.new_zeros(programs, 2, SLOTS_PAD)
    _backward_kernel[(programs,)](
        embeddings.contiguous(), tuple(tensor.contiguous() for tensor in kept),
        tuple(tensor.contiguous() for tensor in writes), read.contiguous(), router_weight.contiguous(), state,
        next_write, next_read, grad_state.contiguous(), grad_write.contiguous(), grad_read.contiguous(),
        grad_embeddings, tuple(grad_kept), tuple(grad_writes), grad_current_read, grad_router_weight_partial,
        grad_router_bias_partial, rows, N=len(kept), SLOTS=slots, HAS_NEXT=has_next, C=width,
        PADDED_SLOTS=SLOTS_PAD, BLOCK_M=BLOCK_M, num_warps=WARPS)
    grad_router_weight = grad_router_weight_partial.sum(0)[:, :slots].reshape(2 * slots, width)
    grad_router_bias = grad_router_bias_partial.sum(0)[:, :slots].reshape(2 * slots)
    return [grad_embeddings, grad_current_read, grad_router_weight, grad_router_bias, *grad_kept, *grad_writes]


@mesh_step_backward.register_fake
def _(embeddings, kept, writes, read, router_weight, state, next_write, next_read, grad_state, grad_write, grad_read,
      slots, has_next):
    return [torch.empty_like(embeddings), torch.empty_like(read), torch.empty_like(router_weight),
            router_weight.new_empty(router_weight.shape[0]), *[torch.empty_like(tensor) for tensor in kept],
            *[torch.empty_like(tensor) for tensor in writes]]


def _setup_context(ctx, inputs, output):
    embeddings, kept, writes, read, router_weight, router_bias, slots, has_next = inputs
    state, next_write, next_read = output
    ctx.save_for_backward(embeddings, read, router_weight, state, next_write, next_read, *kept, *writes)
    ctx.kept_count, ctx.slots, ctx.has_next = len(kept), slots, has_next


def _backward(ctx, grad_state, grad_write, grad_read):
    embeddings, read, router_weight, state, next_write, next_read, *rest = ctx.saved_tensors
    kept, writes = rest[:ctx.kept_count], rest[ctx.kept_count:]
    if grad_write is None or not ctx.has_next:
        grad_write = torch.zeros_like(next_write)
    if grad_read is None or not ctx.has_next:
        grad_read = torch.zeros_like(next_read)
    grads = mesh_step_backward(embeddings, kept, writes, read, router_weight, state, next_write, next_read,
                               grad_state, grad_write, grad_read, ctx.slots, ctx.has_next)
    grad_embeddings, grad_current_read, grad_router_weight, grad_router_bias = grads[:4]
    grad_kept, grad_writes = grads[4:4 + ctx.kept_count], grads[4 + ctx.kept_count:]
    if not ctx.has_next:
        grad_router_weight, grad_router_bias = None, None
    return (grad_embeddings, list(grad_kept), list(grad_writes), grad_current_read, grad_router_weight,
            grad_router_bias, None, None)


mesh_step.register_autograd(_backward, setup_context=_setup_context)
