"""Triton kernels for one Ouroboros pass (train.FusedOuroborosLoop): qkv, out and mlp per looped layer, style and
gate per pass.

A target projection is x W^T + b + c sum_k w_k ((x A_k^T) * delta) B_k^T with delta = style H^T, over each token's
K experts (K = 0: one A and B, weight 1). At width 16 torch ops are bound by memory and launches; the kernels keep
intermediates in registers. Backward programs write per-program weight-gradient partials that torch sums, so the
result is deterministic. RTX 5080 Laptop GPU, compiled step at batch 640: torch ops 58.0-60.7 -> kernels 35.4-35.6 ms;
rank 4 as per-rank columns instead of padded to 16: 34.4 -> 30.5 ms (real_18: 26.5-26.8 ms); mixture with tokens
grouped by expert pair instead of all 8 experts dense: 59.2-59.6 -> 39.3-39.4 ms.

Launch settings: speed.py picks the fastest BLOCK_M (16/32/64), warps (1/2/4/8) and programs (240-1920) at 81,920
tokens. On sm_75 the style forward stays at BLOCK_M 32: BLOCK_M 64 with 1 warp spills 2.8 KB per thread.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from triton_kernels.common import (
    INTERPRET,
    device_capability,
    gelu,
    gelu_and_grad,
    is_dot_size,
    layer_norm_backward,
    load_tile,
    mm,
    precise_expm1,
    precise_sigmoid,
    sigmoid_pair,
    store_tile,
)

# (BLOCK_M, warps) per forward and (BLOCK_M, warps, programs) per backward kernel; DEFAULT for other GPUs and CPU.
DEFAULT = {
    "qkv": {"forward": (64, 1), "backward": (16, 2, 240)},
    "out": {"forward": (64, 1), "backward": (16, 1, 480)},
    "mlp": {"forward": (32, 4), "backward": (16, 2, 480), "backward_fc": (16, 2, 240)},
    "style": {"forward": (32, 1), "backward": (16, 1, 480)},
    "gate": {"forward": (64, 1), "backward": (32, 1, 480)},
    # The mixed kernels: MixtureOuroborosLoop's 8 experts of rank 4, 2 per token, BLOCK_M = GROUP_BLOCK.
    "qkv mixed": {"forward": (16, 1), "backward": (16, 4, 240)},
    "qkv mixed split": {"forward": (16, 1), "backward": (16, 2, 240)},  # q, k and v from separate inputs
    "qkv mixed extra": {"forward": (16, 1), "backward": (16, 2, 240)},  # split, with the extra outputs
    "out mixed": {"forward": (16, 1), "backward": (16, 1, 480)},
    "mlp mixed": {"forward": (16, 2), "backward": (16, 4, 240), "backward_fc": (16, 2, 480)},
}
CONFIGS: dict[tuple[int, int], dict[str, dict[str, tuple[int, ...]]]] = {
    # Kaggle T4, measured by speed.py.
    (7, 5): {
        "qkv": {"forward": (64, 2), "backward": (16, 2, 240)},
        "out": {"forward": (64, 1), "backward": (16, 1, 240)},
        "mlp": {"forward": (32, 4), "backward": (16, 4, 240), "backward_fc": (16, 8, 480)},
        "style": {"forward": (32, 1), "backward": (16, 1, 240)},
        "gate": {"forward": (64, 1), "backward": (32, 1, 240)},
        "qkv mixed": {"forward": (16, 4), "backward": (16, 8, 240)},
        "qkv mixed split": {"forward": (16, 4), "backward": (16, 2, 240)},
        "qkv mixed extra": {"forward": (16, 4), "backward": (16, 2, 240)},
        "out mixed": {"forward": (16, 1), "backward": (16, 1, 240)},
        "mlp mixed": {"forward": (16, 2), "backward": (16, 8, 240), "backward_fc": (16, 8, 240)},
    },
}
# No pipelining: mlp backward needs 116 KB shared memory (max 99) at BLOCK_M 32 on sm_120; sm_75 has no async copy.
STAGES = 1
DOT_SIZE = tl.constexpr(16)  # tl.dot needs each dimension >= 16; a smaller rank takes the per-rank-column path


def config(tensor: torch.Tensor, kernel: str, direction: str, slots: torch.Tensor | None = None,
           inputs: int = 1, extra: bool = False) -> tuple[int, ...]:
    """The launch settings of kernel; with experts (group_tokens slots) the mixed entries, with 3 inputs the split (with
    extra outputs the extra) entry."""
    name = kernel if slots is None else f"{kernel} mixed"
    if inputs == 3 and slots is not None:
        name += " extra" if extra else " split"
    if not tensor.is_cuda:
        return DEFAULT[name][direction]
    return CONFIGS.get(device_capability(tensor.device.index), DEFAULT)[name][direction]


@triton.jit
def _head_offsets(rows, length, C: tl.constexpr, D: tl.constexpr):
    """Offsets of the (rows, C) token tile in a contiguous (batch, C // D, length, D) tensor."""
    columns = tl.arange(0, C)
    sequence = rows // length
    position = rows - sequence * length
    return (sequence[:, None] * (length * C) + (columns[None, :] // D) * (length * D) + position[:, None] * D
            + columns[None, :] % D)


@triton.jit
def _matrix(ptr, ROWS: tl.constexpr, COLS: tl.constexpr, STRIDE: tl.constexpr):
    """A (ROWS, COLS) block of a row-major matrix with STRIDE elements per row."""
    row = tl.arange(0, ROWS)
    column = tl.arange(0, COLS)
    return tl.load(ptr + row[:, None] * STRIDE + column[None, :])


@triton.jit
def _matrix_t(ptr, ROWS: tl.constexpr, COLS: tl.constexpr, STRIDE: tl.constexpr):
    """The (COLS, ROWS) transpose of that block."""
    row = tl.arange(0, ROWS)
    column = tl.arange(0, COLS)
    return tl.load(ptr + row[None, :] * STRIDE + column[:, None])


@triton.jit
def _vector(ptr, WIDTH: tl.constexpr):
    return tl.load(ptr + tl.arange(0, WIDTH))


@triton.jit
def _store_matrix(ptr, values, ROWS: tl.constexpr, COLS: tl.constexpr):
    row = tl.arange(0, ROWS)
    column = tl.arange(0, COLS)
    tl.store(ptr + row[:, None] * COLS + column[None, :], values)


@triton.jit
def _store_vector(ptr, values, WIDTH: tl.constexpr):
    tl.store(ptr + tl.arange(0, WIDTH), values)


@triton.jit
def _layer_norm(values, weight_ptr, bias_ptr, eps, C: tl.constexpr):
    centered = values - (tl.sum(values, 1) / C)[:, None]
    rstd = tl.rsqrt(tl.sum(centered * centered, 1) / C + eps)
    hat = centered * rstd[:, None]
    return hat * _vector(weight_ptr, C)[None, :] + _vector(bias_ptr, C)[None, :], hat, rstd


@triton.jit
def _column(ptr, ROWS: tl.constexpr, STRIDE: tl.constexpr):
    """One column of a row-major (ROWS, STRIDE) matrix."""
    return tl.load(ptr + tl.arange(0, ROWS) * STRIDE)


# With experts, group_tokens puts tokens of one expert pair into the same block, so a block loads its 2 experts' A and
# B once. Per-token gathers were slower than all 8 experts dense (MLP backward 1.18 vs 1.04 ms).
@triton.jit
def _block_rows(block, slots_ptr, M, K: tl.constexpr, BLOCK_M: tl.constexpr):
    """The token rows of one block and their mask: consecutive tokens, or with experts the block's slots (-1 empty)."""
    index = block * BLOCK_M + tl.arange(0, BLOCK_M)
    if K == 0:
        return index, index < M
    else:
        rows = tl.load(slots_ptr + index)
        return tl.where(rows >= 0, rows, 0), rows >= 0


@triton.jit
def _pair_experts(pair, K: tl.constexpr, E: tl.constexpr):
    """The experts (e_0, e_1) of pair = e_0 E + e_1; () without experts."""
    tl.static_assert(K == 0 or K == 2, "experts come in pairs")
    if K == 0:
        return ()
    else:
        return pair // E, pair % E


@triton.jit
def _block_experts(block_pairs_ptr, block, K: tl.constexpr, E: tl.constexpr):
    """The experts of one block; () without experts."""
    if K == 0:
        return ()
    else:
        return _pair_experts(tl.load(block_pairs_ptr + block), K, E)


@triton.jit
def _first_pair(block_pairs_ptr, first, NB, K: tl.constexpr):
    """The expert pair of a program's first block (0 without experts or without blocks)."""
    if K == 0:
        return 0
    else:
        return tl.load(block_pairs_ptr + tl.minimum(first, NB - 1))


@triton.jit
def _block_weights(weights_ptr, rows, row_mask, K: tl.constexpr):
    """Each token's weights of its block's K experts, (BLOCK_M,) each."""
    weights = ()
    for slot in tl.static_range(K):
        weights = weights + (tl.load(weights_ptr + rows * K + slot, mask=row_mask, other=0.0),)
    return weights


@triton.jit
def _program_blocks(M, NB, K: tl.constexpr, BLOCK_M: tl.constexpr):
    """This program's blocks as (first, end, step): every num_programs-th block, or with experts one contiguous run,
    so the program meets few expert pairs."""
    if K == 0:
        return tl.program_id(0), tl.cdiv(M, BLOCK_M), tl.num_programs(0)
    else:
        chunk = tl.cdiv(NB, tl.num_programs(0))
        first = tl.program_id(0) * chunk
        return first, tl.minimum(first + chunk, NB), 1


# Each rank is computed as (BLOCK_M,) vectors and outer products, because rank 4 padded to tl.dot's 16 does 4x the work.
# With experts, A is (E R, IN) and B comes as B^T (E R, OUT), so an expert's column of B is one contiguous row.
# lows is indexed [rank][slot]: inside a runtime if, Triton 3.7 turns rank * K + slot into a tensor.
@triton.jit
def _target_parts(inputs, style, experts, down_ptr, heads_ptr, IN: tl.constexpr, R: tl.constexpr, S: tl.constexpr,
                  K: tl.constexpr):
    """x A^T of each rank (and expert slot) and delta of each rank, (BLOCK_M,) each."""
    deltas = ()
    lows = ()
    for rank in tl.static_range(R):
        deltas = deltas + (tl.sum(style * _vector(heads_ptr + rank * S, S)[None, :], 1),)
        if K == 0:
            lows = lows + (tl.sum(inputs * _vector(down_ptr + rank * IN, IN)[None, :], 1),)
        else:
            per_slot = ()
            for slot in tl.static_range(K):
                row = down_ptr + (experts[slot] * R + rank) * IN
                per_slot = per_slot + (tl.sum(inputs * _vector(row, IN)[None, :], 1),)
            lows = lows + (per_slot,)
    return lows, deltas


@triton.jit
def _target_output(inputs, parts, experts, weights, weight_ptr, up_ptr, scale, IN: tl.constexpr, OUT: tl.constexpr,
                   R: tl.constexpr, K: tl.constexpr, E: tl.constexpr):
    """x W^T + the low-rank term, without the bias."""
    lows, deltas = parts
    output = mm(inputs, _matrix_t(weight_ptr, OUT, IN, IN))
    for rank in tl.static_range(R):
        if K == 0:
            output += (scale * lows[rank] * deltas[rank])[:, None] * _column(up_ptr + rank, OUT, R)[None, :]
        else:
            for slot in tl.static_range(K):
                change = scale * weights[slot] * lows[rank][slot] * deltas[rank]
                output += change[:, None] * _vector(up_ptr + (experts[slot] * R + rank) * OUT, OUT)[None, :]
    return output


@triton.jit
def _expert_sum(WIDTH: tl.constexpr, R: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr):
    """A zero (16, WIDTH) accumulator of one expert pair's A or B^T gradient; row rank * K + slot is one base column,
    the rows past R * K stay 0."""
    tl.static_assert(R * K <= DOT_SIZE, "an expert pair has at most 16 base columns")
    # tl.dot accumulation instead of per-token rows avoids register spills: backward qkv 0.41 -> 0.29 ms, out 0.095 ->
    # 0.063 ms, mlp 0.874 -> 0.659 ms at 81,920 tokens.
    return tl.zeros((DOT_SIZE, WIDTH), tl.float32)


@triton.jit
def _expert_sum_add(sums, coefficients, values, R: tl.constexpr, K: tl.constexpr):
    """Adds the sum over tokens of coefficients[rank][slot] * values to row rank * K + slot, as one tl.dot."""
    lanes = tl.arange(0, DOT_SIZE)[None, :]
    tile = tl.zeros((values.shape[0], DOT_SIZE), tl.float32)
    for rank in tl.static_range(R):
        for slot in tl.static_range(K):
            tile = tl.where(lanes == rank * K + slot, coefficients[rank][slot][:, None], tile)
    return sums + mm(tl.trans(tile), values)


@triton.jit
def _expert_sum_flush(ptr, sums, experts, WIDTH: tl.constexpr, R: tl.constexpr, K: tl.constexpr):
    """Adds the accumulator to its 2 experts' rows of the program's partial (E R, WIDTH) at ptr; returns it at zero."""
    tl.static_assert(K == 2, "experts come in pairs")
    lane = tl.arange(0, DOT_SIZE)
    expert = tl.where(lane % K == 0, experts[0], experts[1])
    real = (lane < R * K)[:, None]
    rows = ptr + (expert * R + lane // K)[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :]
    # Other threads of this program wrote these rows in earlier flushes.
    tl.debug_barrier()
    tl.store(rows, tl.load(rows, mask=real, other=0.0) + sums, mask=real)
    return tl.zeros_like(sums)


@triton.jit
def _target_sums(IN: tl.constexpr, OUT: tl.constexpr, R: tl.constexpr, S: tl.constexpr, K: tl.constexpr,
                 BLOCK_M: tl.constexpr):
    """Zero gradient accumulators of W, A, B and H. H, and A and B without experts, keep one row per token and are
    summed over tokens once at the end; with experts, A and B^T use _expert_sum."""
    # Summing over the block's tokens at every block was 1.4-2.3x slower.
    heads = ()
    for _ in tl.static_range(R):
        heads = heads + (tl.zeros((BLOCK_M, S), tl.float32),)
    if K == 0:
        down = ()
        up = ()
        for _ in tl.static_range(R):
            down = down + (tl.zeros((BLOCK_M, IN), tl.float32),)
            up = up + (tl.zeros((BLOCK_M, OUT), tl.float32),)
        return tl.zeros((OUT, IN), tl.float32), down, up, heads
    else:
        return tl.zeros((OUT, IN), tl.float32), _expert_sum(IN, R, K, BLOCK_M), _expert_sum(OUT, R, K, BLOCK_M), heads


@triton.jit
def _column_backward(grad_out, low, delta, weight, up_column, scale):
    """Backward of one base column at token weight `weight`: c (grad_out . B column), the gradients of delta and of
    x A^T, and the token's change c w (x A^T) delta (the coefficient of the B gradient)."""
    grad_scaled = scale * tl.sum(grad_out * up_column[None, :], 1)
    weighted = grad_scaled * weight
    return grad_scaled, weighted * low, weighted * delta, scale * weight * low * delta


@triton.jit
def _target_backward(grad_out, inputs, style, parts, experts, weights, weight_ptr, down_ptr, up_ptr, heads_ptr, scale,
                     sums, IN: tl.constexpr, OUT: tl.constexpr, R: tl.constexpr, S: tl.constexpr, K: tl.constexpr,
                     E: tl.constexpr):
    """Gradients of x, style and the expert weights (BLOCK_M, K; 0 without experts), and the accumulators with this
    block added."""
    lows, deltas = parts
    weight_sum, down_sum, up_sum, heads_sum = sums
    grad_inputs = mm(grad_out, _matrix(weight_ptr, OUT, IN, IN))
    weight_sum += mm(tl.trans(grad_out), inputs)
    grad_style = tl.zeros_like(style)
    grad_weights = 0.0
    new_down = ()
    new_up = ()
    new_heads = ()
    grad_lows = ()
    changes = ()
    for rank in tl.static_range(R):
        if K == 0:
            _, grad_delta, grad_low, change = _column_backward(grad_out, lows[rank], deltas[rank], 1.0,
                                                               _column(up_ptr + rank, OUT, R), scale)
            grad_inputs += grad_low[:, None] * _vector(down_ptr + rank * IN, IN)[None, :]
            new_down = new_down + (down_sum[rank] + grad_low[:, None] * inputs,)
            new_up = new_up + (up_sum[rank] + grad_out * change[:, None],)
        else:
            slots = tl.arange(0, K)[None, :]
            grad_delta = tl.zeros((inputs.shape[0],), tl.float32)
            grad_low_slots = ()
            change_slots = ()
            for slot in tl.static_range(K):
                column = experts[slot] * R + rank
                grad_scaled, delta_part, grad_low, change = _column_backward(
                    grad_out, lows[rank][slot], deltas[rank], weights[slot], _vector(up_ptr + column * OUT, OUT),
                    scale)
                grad_delta += delta_part
                grad_inputs += grad_low[:, None] * _vector(down_ptr + column * IN, IN)[None, :]
                grad_weights += tl.where(slots == slot, (grad_scaled * lows[rank][slot] * deltas[rank])[:, None], 0.0)
                grad_low_slots = grad_low_slots + (grad_low,)
                change_slots = change_slots + (change,)
            grad_lows = grad_lows + (grad_low_slots,)
            changes = changes + (change_slots,)
        grad_style += grad_delta[:, None] * _vector(heads_ptr + rank * S, S)[None, :]
        new_heads = new_heads + (heads_sum[rank] + grad_delta[:, None] * style,)
    if K > 0:
        new_down = _expert_sum_add(down_sum, grad_lows, inputs, R, K)
        new_up = _expert_sum_add(up_sum, changes, grad_out, R, K)
    return grad_inputs, grad_style, grad_weights, (weight_sum, new_down, new_up, new_heads)


@triton.jit
def _flush_target(base, sums, pair, IN: tl.constexpr, OUT: tl.constexpr, R: tl.constexpr, K: tl.constexpr,
                  E: tl.constexpr):
    """Adds the pair's A and B^T accumulators to the program's partial at base and returns them at zero."""
    weight_sum, down_sum, up_sum, heads_sum = sums
    experts = _pair_experts(pair, K, E)
    down_base = base + OUT * IN
    return (weight_sum, _expert_sum_flush(down_base, down_sum, experts, IN, R, K),
            _expert_sum_flush(down_base + E * R * IN, up_sum, experts, OUT, R, K), heads_sum)


@triton.jit
def _store_target(base, sums, IN: tl.constexpr, OUT: tl.constexpr, R: tl.constexpr, S: tl.constexpr,
                  K: tl.constexpr, E: tl.constexpr):
    """Stores the accumulators at base as W (OUT, IN), A, B, H (R, S); with experts, _flush_target stored A and B^T."""
    weight_sum, down_sum, up_sum, heads_sum = sums
    _store_matrix(base, weight_sum, OUT, IN)
    base += OUT * IN
    if K == 0:
        for rank in tl.static_range(R):
            _store_vector(base + rank * IN, tl.sum(down_sum[rank], 0), IN)
            tl.store(base + R * IN + tl.arange(0, OUT) * R + rank, tl.sum(up_sum[rank], 0))
    base += E * R * IN + OUT * E * R
    for rank in tl.static_range(R):
        _store_vector(base + rank * S, tl.sum(heads_sum[rank], 0), S)


@triton.jit
def _silu_and_grad(pre):
    positive, negative = sigmoid_pair(pre)
    return pre * positive, positive * (1.0 + pre * negative)


@triton.jit
def _layer_norm_input_grad(grad_normed, hat, rstd, weight_ptr, C: tl.constexpr):
    return layer_norm_backward(grad_normed * _vector(weight_ptr, C)[None, :], hat, rstd, C)


# qkv: q, k, v = the changed projections of LN_1(h); with N = 3 inputs, each has its own input and LayerNorm (the (3C,)
# weight and bias).
# The extra outputs: 16 columns, then the other X - 16 in a masked 32-wide tile (tl.dot takes powers of 2).
@triton.jit
def _extra_weight(ptr, FIRST: tl.constexpr, SPAN: tl.constexpr, X: tl.constexpr, C: tl.constexpr):
    """Rows FIRST to FIRST + SPAN - 1 of the (X, C) weight, 0 past X."""
    row = FIRST + tl.arange(0, SPAN)
    return tl.load(ptr + row[:, None] * C + tl.arange(0, C)[None, :], mask=(row < X)[:, None], other=0.0)


@triton.jit
def _extra_tile(ptr, rows, row_mask, FIRST: tl.constexpr, SPAN: tl.constexpr, X: tl.constexpr):
    column = FIRST + tl.arange(0, SPAN)
    return tl.load(ptr + rows[:, None] * X + column[None, :], mask=row_mask[:, None] & (column < X)[None, :], other=0.0)


@triton.jit
def _extra_forward(normed, weight_ptr, out_ptr, rows, row_mask, X: tl.constexpr, C: tl.constexpr):
    """Stores normed W^T, the (rows, X) extra outputs."""
    first = tl.arange(0, 16)
    tl.store(out_ptr + rows[:, None] * X + first[None, :],
             mm(normed, tl.trans(_extra_weight(weight_ptr, 0, 16, X, C))), mask=row_mask[:, None])
    second = 16 + tl.arange(0, 32)
    tl.store(out_ptr + rows[:, None] * X + second[None, :],
             mm(normed, tl.trans(_extra_weight(weight_ptr, 16, 32, X, C))),
             mask=row_mask[:, None] & (second < X)[None, :])


@triton.jit
def _qkv_forward_kernel(hidden_ptr, key_hidden_ptr, value_hidden_ptr, style_ptr, ln_weight_ptr, ln_bias_ptr,
                        query_weight_ptr, key_weight_ptr, value_weight_ptr, query_down_ptr, key_down_ptr,
                        value_down_ptr, query_up_ptr, key_up_ptr, value_up_ptr, heads_ptr, slots_ptr,
                        block_pairs_ptr, weights_ptr, extra_weight_ptr, q_ptr, k_ptr, v_ptr, extra_ptr, M, length,
                        eps, scale, C: tl.constexpr, R: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
                        K: tl.constexpr, E: tl.constexpr, N: tl.constexpr, X: tl.constexpr, BLOCK_M: tl.constexpr):
    block = tl.program_id(0)
    rows, row_mask = _block_rows(block, slots_ptr, M, K, BLOCK_M)
    experts = _block_experts(block_pairs_ptr, block, K, E)
    weights = _block_weights(weights_ptr, rows, row_mask, K)
    normed, _, _ = _layer_norm(load_tile(hidden_ptr, rows, row_mask, C), ln_weight_ptr, ln_bias_ptr, eps, C)
    style = load_tile(style_ptr, rows, row_mask, S)
    offsets = _head_offsets(rows, length, C, D)
    if X > 0:
        _extra_forward(normed, extra_weight_ptr, extra_ptr, rows, row_mask, X, C)
    parts = _target_parts(normed, style, experts, query_down_ptr, heads_ptr, C, R, S, K)
    tl.store(q_ptr + offsets, _target_output(normed, parts, experts, weights, query_weight_ptr, query_up_ptr, scale,
                                             C, C, R, K, E), mask=row_mask[:, None])
    if N == 3:
        normed, _, _ = _layer_norm(load_tile(key_hidden_ptr, rows, row_mask, C), ln_weight_ptr + C, ln_bias_ptr + C,
                                   eps, C)
    parts = _target_parts(normed, style, experts, key_down_ptr, heads_ptr + R * S, C, R, S, K)
    tl.store(k_ptr + offsets, _target_output(normed, parts, experts, weights, key_weight_ptr, key_up_ptr, scale, C, C,
                                             R, K, E), mask=row_mask[:, None])
    if N == 3:
        normed, _, _ = _layer_norm(load_tile(value_hidden_ptr, rows, row_mask, C), ln_weight_ptr + 2 * C,
                                   ln_bias_ptr + 2 * C, eps, C)
    parts = _target_parts(normed, style, experts, value_down_ptr, heads_ptr + 2 * R * S, C, R, S, K)
    tl.store(v_ptr + offsets, _target_output(normed, parts, experts, weights, value_weight_ptr, value_up_ptr, scale,
                                             C, C, R, K, E), mask=row_mask[:, None])


@triton.jit
def _qkv_backward_kernel(hidden_ptr, key_hidden_ptr, value_hidden_ptr, style_ptr, ln_weight_ptr, ln_bias_ptr,
                         query_weight_ptr, key_weight_ptr, value_weight_ptr, query_down_ptr, key_down_ptr,
                         value_down_ptr, query_up_ptr, key_up_ptr, value_up_ptr, heads_ptr, slots_ptr,
                         block_pairs_ptr, weights_ptr, extra_weight_ptr, grad_q_ptr, grad_k_ptr, grad_v_ptr,
                         grad_extra_ptr, grad_hidden_ptr, grad_key_hidden_ptr, grad_value_hidden_ptr, grad_style_ptr,
                         grad_weights_ptr, partial_ptr, M, NB, length, eps, scale, C: tl.constexpr, R: tl.constexpr,
                         S: tl.constexpr, D: tl.constexpr, P: tl.constexpr, K: tl.constexpr, E: tl.constexpr,
                         N: tl.constexpr, X: tl.constexpr, BLOCK_M: tl.constexpr):
    base = partial_ptr + tl.program_id(0) * P
    target_size = C * C + 2 * E * R * C + R * S
    acc_ln_weight = tl.zeros((C,), tl.float32)
    acc_ln_bias = tl.zeros((C,), tl.float32)
    acc_key_ln_weight = tl.zeros((C,), tl.float32)
    acc_key_ln_bias = tl.zeros((C,), tl.float32)
    acc_value_ln_weight = tl.zeros((C,), tl.float32)
    acc_value_ln_bias = tl.zeros((C,), tl.float32)
    targets = base + 2 * N * C
    query_sums = _target_sums(C, C, R, S, K, BLOCK_M)
    key_sums = _target_sums(C, C, R, S, K, BLOCK_M)
    value_sums = _target_sums(C, C, R, S, K, BLOCK_M)
    if X > 0:
        acc_extra_first = tl.zeros((16, C), tl.float32)
        acc_extra_second = tl.zeros((32, C), tl.float32)
    first, end, step = _program_blocks(M, NB, K, BLOCK_M)
    current = _first_pair(block_pairs_ptr, first, NB, K)
    for block in range(first, end, step):
        rows, row_mask = _block_rows(block, slots_ptr, M, K, BLOCK_M)
        if K > 0:
            pair = tl.load(block_pairs_ptr + block)
            if pair != current:
                query_sums = _flush_target(targets, query_sums, current, C, C, R, K, E)
                key_sums = _flush_target(targets + target_size, key_sums, current, C, C, R, K, E)
                value_sums = _flush_target(targets + 2 * target_size, value_sums, current, C, C, R, K, E)
                current = pair
        experts = _pair_experts(current, K, E)
        weights = _block_weights(weights_ptr, rows, row_mask, K)
        normed, hat, rstd = _layer_norm(load_tile(hidden_ptr, rows, row_mask, C), ln_weight_ptr, ln_bias_ptr, eps, C)
        style = load_tile(style_ptr, rows, row_mask, S)
        offsets = _head_offsets(rows, length, C, D)

        parts = _target_parts(normed, style, experts, query_down_ptr, heads_ptr, C, R, S, K)
        grad = tl.load(grad_q_ptr + offsets, mask=row_mask[:, None], other=0.0)
        grad_normed, grad_style, grad_weights, query_sums = _target_backward(
            grad, normed, style, parts, experts, weights, query_weight_ptr, query_down_ptr, query_up_ptr, heads_ptr,
            scale, query_sums, C, C, R, S, K, E)
        if X > 0:
            grad_first = _extra_tile(grad_extra_ptr, rows, row_mask, 0, 16, X)
            grad_second = _extra_tile(grad_extra_ptr, rows, row_mask, 16, 32, X)
            grad_normed += mm(grad_first, _extra_weight(extra_weight_ptr, 0, 16, X, C))
            grad_normed += mm(grad_second, _extra_weight(extra_weight_ptr, 16, 32, X, C))
            acc_extra_first += mm(tl.trans(grad_first), normed)
            acc_extra_second += mm(tl.trans(grad_second), normed)

        if N == 3:
            grad_hidden = _layer_norm_input_grad(grad_normed, hat, rstd, ln_weight_ptr, C)
            store_tile(grad_hidden_ptr, rows, row_mask, grad_hidden, C)
            acc_ln_weight += tl.sum(grad_normed * hat, 0)
            acc_ln_bias += tl.sum(grad_normed, 0)
            normed, hat, rstd = _layer_norm(load_tile(key_hidden_ptr, rows, row_mask, C), ln_weight_ptr + C,
                                            ln_bias_ptr + C, eps, C)
        parts = _target_parts(normed, style, experts, key_down_ptr, heads_ptr + R * S, C, R, S, K)
        grad = tl.load(grad_k_ptr + offsets, mask=row_mask[:, None], other=0.0)
        grad_normed_k, grad_style_k, grad_weights_k, key_sums = _target_backward(
            grad, normed, style, parts, experts, weights, key_weight_ptr, key_down_ptr, key_up_ptr, heads_ptr + R * S,
            scale, key_sums, C, C, R, S, K, E)
        if N == 3:
            grad_hidden = _layer_norm_input_grad(grad_normed_k, hat, rstd, ln_weight_ptr + C, C)
            store_tile(grad_key_hidden_ptr, rows, row_mask, grad_hidden, C)
            acc_key_ln_weight += tl.sum(grad_normed_k * hat, 0)
            acc_key_ln_bias += tl.sum(grad_normed_k, 0)
            normed, hat, rstd = _layer_norm(load_tile(value_hidden_ptr, rows, row_mask, C), ln_weight_ptr + 2 * C,
                                            ln_bias_ptr + 2 * C, eps, C)
        else:
            grad_normed += grad_normed_k
        grad_style += grad_style_k
        grad_weights += grad_weights_k

        parts = _target_parts(normed, style, experts, value_down_ptr, heads_ptr + 2 * R * S, C, R, S, K)
        grad = tl.load(grad_v_ptr + offsets, mask=row_mask[:, None], other=0.0)
        grad_normed_v, grad_style_v, grad_weights_v, value_sums = _target_backward(
            grad, normed, style, parts, experts, weights, value_weight_ptr, value_down_ptr, value_up_ptr,
            heads_ptr + 2 * R * S, scale, value_sums, C, C, R, S, K, E)
        grad_style += grad_style_v
        grad_weights += grad_weights_v
        if N == 3:
            grad_hidden = _layer_norm_input_grad(grad_normed_v, hat, rstd, ln_weight_ptr + 2 * C, C)
            store_tile(grad_value_hidden_ptr, rows, row_mask, grad_hidden, C)
            acc_value_ln_weight += tl.sum(grad_normed_v * hat, 0)
            acc_value_ln_bias += tl.sum(grad_normed_v, 0)
        else:
            grad_normed += grad_normed_v
            acc_ln_weight += tl.sum(grad_normed * hat, 0)
            acc_ln_bias += tl.sum(grad_normed, 0)
            grad_hidden = layer_norm_backward(grad_normed * _vector(ln_weight_ptr, C)[None, :], hat, rstd, C)
            store_tile(grad_hidden_ptr, rows, row_mask, grad_hidden, C)
        store_tile(grad_style_ptr, rows, row_mask, grad_style, S)
        if K > 0:
            store_tile(grad_weights_ptr, rows, row_mask, grad_weights, K)
    if K > 0:
        query_sums = _flush_target(targets, query_sums, current, C, C, R, K, E)
        key_sums = _flush_target(targets + target_size, key_sums, current, C, C, R, K, E)
        value_sums = _flush_target(targets + 2 * target_size, value_sums, current, C, C, R, K, E)
    _store_vector(base, acc_ln_weight, C)
    _store_vector(base + N * C, acc_ln_bias, C)
    if N == 3:
        _store_vector(base + C, acc_key_ln_weight, C)
        _store_vector(base + 2 * C, acc_value_ln_weight, C)
        _store_vector(base + 4 * C, acc_key_ln_bias, C)
        _store_vector(base + 5 * C, acc_value_ln_bias, C)
    _store_target(targets, query_sums, C, C, R, S, K, E)
    _store_target(targets + target_size, key_sums, C, C, R, S, K, E)
    _store_target(targets + 2 * target_size, value_sums, C, C, R, S, K, E)
    if X > 0:
        extra_base = targets + 3 * target_size
        _store_matrix(extra_base, acc_extra_first, 16, C)
        row = 16 + tl.arange(0, 32)
        tl.store(extra_base + row[:, None] * C + tl.arange(0, C)[None, :], acc_extra_second, mask=(row < X)[:, None])


# out: h + N_attn(changed out_proj of the attention output).
@triton.jit
def _out_forward_kernel(attn_ptr, hidden_ptr, style_ptr, weight_ptr, bias_ptr, down_ptr, up_ptr, heads_ptr,
                        slots_ptr, block_pairs_ptr, weights_ptr, norm_weight_ptr, norm_bias_ptr, new_ptr, M, length,
                        eps, scale, C: tl.constexpr, R: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
                        K: tl.constexpr, E: tl.constexpr, BLOCK_M: tl.constexpr):
    block = tl.program_id(0)
    rows, row_mask = _block_rows(block, slots_ptr, M, K, BLOCK_M)
    experts = _block_experts(block_pairs_ptr, block, K, E)
    weights = _block_weights(weights_ptr, rows, row_mask, K)
    attn = tl.load(attn_ptr + _head_offsets(rows, length, C, D), mask=row_mask[:, None], other=0.0)
    style = load_tile(style_ptr, rows, row_mask, S)
    parts = _target_parts(attn, style, experts, down_ptr, heads_ptr, C, R, S, K)
    projected = (_target_output(attn, parts, experts, weights, weight_ptr, up_ptr, scale, C, C, R, K, E)
                 + _vector(bias_ptr, C)[None, :])
    normed, _, _ = _layer_norm(projected, norm_weight_ptr, norm_bias_ptr, eps, C)
    store_tile(new_ptr, rows, row_mask, load_tile(hidden_ptr, rows, row_mask, C) + normed, C)


@triton.jit
def _out_backward_kernel(attn_ptr, style_ptr, weight_ptr, bias_ptr, down_ptr, up_ptr, heads_ptr, slots_ptr,
                         block_pairs_ptr, weights_ptr, norm_weight_ptr, norm_bias_ptr, grad_new_ptr, grad_attn_ptr,
                         grad_style_ptr, grad_weights_ptr, partial_ptr, M, NB, length, eps, scale, C: tl.constexpr,
                         R: tl.constexpr, S: tl.constexpr, D: tl.constexpr, P: tl.constexpr, K: tl.constexpr,
                         E: tl.constexpr, BLOCK_M: tl.constexpr):
    base = partial_ptr + tl.program_id(0) * P
    sums = _target_sums(C, C, R, S, K, BLOCK_M)
    acc_bias = tl.zeros((C,), tl.float32)
    acc_norm_weight = tl.zeros((C,), tl.float32)
    acc_norm_bias = tl.zeros((C,), tl.float32)
    first, end, step = _program_blocks(M, NB, K, BLOCK_M)
    current = _first_pair(block_pairs_ptr, first, NB, K)
    for block in range(first, end, step):
        rows, row_mask = _block_rows(block, slots_ptr, M, K, BLOCK_M)
        if K > 0:
            pair = tl.load(block_pairs_ptr + block)
            if pair != current:
                sums = _flush_target(base, sums, current, C, C, R, K, E)
                current = pair
        experts = _pair_experts(current, K, E)
        weights = _block_weights(weights_ptr, rows, row_mask, K)
        offsets = _head_offsets(rows, length, C, D)
        attn = tl.load(attn_ptr + offsets, mask=row_mask[:, None], other=0.0)
        style = load_tile(style_ptr, rows, row_mask, S)
        parts = _target_parts(attn, style, experts, down_ptr, heads_ptr, C, R, S, K)
        projected = (_target_output(attn, parts, experts, weights, weight_ptr, up_ptr, scale, C, C, R, K, E)
                     + _vector(bias_ptr, C)[None, :])
        _, hat, rstd = _layer_norm(projected, norm_weight_ptr, norm_bias_ptr, eps, C)
        grad_new = load_tile(grad_new_ptr, rows, row_mask, C)
        acc_norm_weight += tl.sum(grad_new * hat, 0)
        acc_norm_bias += tl.sum(grad_new, 0)
        grad_projected = layer_norm_backward(grad_new * _vector(norm_weight_ptr, C)[None, :], hat, rstd, C)
        acc_bias += tl.sum(grad_projected, 0)
        grad_attn, grad_style, grad_weights, sums = _target_backward(
            grad_projected, attn, style, parts, experts, weights, weight_ptr, down_ptr, up_ptr, heads_ptr, scale, sums,
            C, C, R, S, K, E)
        tl.store(grad_attn_ptr + offsets, grad_attn, mask=row_mask[:, None])
        store_tile(grad_style_ptr, rows, row_mask, grad_style, S)
        if K > 0:
            store_tile(grad_weights_ptr, rows, row_mask, grad_weights, K)
    if K > 0:
        sums = _flush_target(base, sums, current, C, C, R, K, E)
    _store_target(base, sums, C, C, R, S, K, E)
    base += C * C + 2 * E * R * C + R * S
    _store_vector(base, acc_bias, C)
    _store_vector(base + C, acc_norm_weight, C)
    _store_vector(base + 2 * C, acc_norm_bias, C)


# mlp: h + N_mlp(changed c_proj of gelu_new(changed c_fc of LN_2(h))).
@triton.jit
def _xielu_parts(pre, alphas_ptr):
    """max(x, 0), min(x, 0), e^min(x, 0) - 1, alpha_p and alpha_n."""
    negative = tl.minimum(pre, 0.0)
    return tl.maximum(pre, 0.0), negative, precise_expm1(negative), tl.load(alphas_ptr), tl.load(alphas_ptr + 1)


@triton.jit
def _activation(pre, alphas_ptr, XIELU: tl.constexpr):
    if XIELU:
        positive, negative, grown, alpha_p, alpha_n = _xielu_parts(pre, alphas_ptr)
        result = alpha_p * positive * positive + 0.5 * positive + alpha_n * (grown - negative) + 0.5 * negative
    else:
        result = gelu(pre)
    return result


@triton.jit
def _xielu_grads(pre, alphas_ptr):
    """Derivatives of xIELU by its input, alpha_p and alpha_n."""
    positive, negative, grown, alpha_p, alpha_n = _xielu_parts(pre, alphas_ptr)
    return 0.5 + 2.0 * alpha_p * positive + alpha_n * grown, positive * positive, grown - negative


@triton.jit
def _mlp_inputs(hidden_ptr, style_ptr, ln_weight_ptr, ln_bias_ptr, rows, row_mask, eps, C: tl.constexpr,
                S: tl.constexpr):
    hidden = load_tile(hidden_ptr, rows, row_mask, C)
    normed, hat, rstd = _layer_norm(hidden, ln_weight_ptr, ln_bias_ptr, eps, C)
    return hidden, normed, hat, rstd, load_tile(style_ptr, rows, row_mask, S)


@triton.jit
def _mlp_forward_kernel(hidden_ptr, style_ptr, ln_weight_ptr, ln_bias_ptr, fc_weight_ptr, fc_bias_ptr, fc_down_ptr,
                        fc_up_ptr, fc_heads_ptr, proj_weight_ptr, proj_bias_ptr, proj_down_ptr, proj_up_ptr,
                        proj_heads_ptr, slots_ptr, block_pairs_ptr, weights_ptr, norm_weight_ptr, norm_bias_ptr,
                        new_ptr, pre_ptr, projected_ptr, alphas_ptr, M, eps, norm_eps, scale, C: tl.constexpr,
                        F: tl.constexpr, R: tl.constexpr, S: tl.constexpr, K: tl.constexpr, E: tl.constexpr,
                        XIELU: tl.constexpr, BLOCK_M: tl.constexpr):
    """Also stores pre and projected: mlp backward 0.578 -> 0.423 ms, forward 0.123 -> 0.181 ms at 81,920 tokens."""
    block = tl.program_id(0)
    rows, row_mask = _block_rows(block, slots_ptr, M, K, BLOCK_M)
    experts = _block_experts(block_pairs_ptr, block, K, E)
    weights = _block_weights(weights_ptr, rows, row_mask, K)
    hidden, normed, _, _, style = _mlp_inputs(hidden_ptr, style_ptr, ln_weight_ptr, ln_bias_ptr, rows, row_mask, eps,
                                              C, S)
    parts = _target_parts(normed, style, experts, fc_down_ptr, fc_heads_ptr, C, R, S, K)
    pre = (_target_output(normed, parts, experts, weights, fc_weight_ptr, fc_up_ptr, scale, C, F, R, K, E)
           + _vector(fc_bias_ptr, F)[None, :])
    store_tile(pre_ptr, rows, row_mask, pre, F)
    activated = _activation(pre, alphas_ptr, XIELU)
    parts = _target_parts(activated, style, experts, proj_down_ptr, proj_heads_ptr, F, R, S, K)
    projected = (_target_output(activated, parts, experts, weights, proj_weight_ptr, proj_up_ptr, scale, F, C, R, K,
                                E) + _vector(proj_bias_ptr, C)[None, :])
    store_tile(projected_ptr, rows, row_mask, projected, C)
    output_normed, _, _ = _layer_norm(projected, norm_weight_ptr, norm_bias_ptr, norm_eps, C)
    store_tile(new_ptr, rows, row_mask, hidden + output_normed, C)


@triton.jit
def _mlp_proj_backward_kernel(pre_ptr, projected_ptr, style_ptr, proj_weight_ptr, proj_down_ptr, proj_up_ptr,
                              proj_heads_ptr, slots_ptr, block_pairs_ptr, weights_ptr, norm_weight_ptr, norm_bias_ptr,
                              alphas_ptr, grad_new_ptr, grad_pre_ptr, grad_style_ptr, grad_weights_ptr, partial_ptr, M,
                              NB, norm_eps, scale, C: tl.constexpr, F: tl.constexpr, R: tl.constexpr, S: tl.constexpr,
                              P: tl.constexpr, K: tl.constexpr, E: tl.constexpr, XIELU: tl.constexpr,
                              BLOCK_M: tl.constexpr):
    """Output norm, c_proj and activation backward from the stored pre and projected; stores grad pre for fc."""
    base = partial_ptr + tl.program_id(0) * P
    sums = _target_sums(F, C, R, S, K, BLOCK_M)
    acc_proj_bias = tl.zeros((C,), tl.float32)
    acc_norm_weight = tl.zeros((C,), tl.float32)
    acc_norm_bias = tl.zeros((C,), tl.float32)
    acc_alpha_p, acc_alpha_n = 0.0, 0.0
    first, end, step = _program_blocks(M, NB, K, BLOCK_M)
    current = _first_pair(block_pairs_ptr, first, NB, K)
    for block in range(first, end, step):
        rows, row_mask = _block_rows(block, slots_ptr, M, K, BLOCK_M)
        if K > 0:
            pair = tl.load(block_pairs_ptr + block)
            if pair != current:
                sums = _flush_target(base, sums, current, F, C, R, K, E)
                current = pair
        experts = _pair_experts(current, K, E)
        weights = _block_weights(weights_ptr, rows, row_mask, K)
        style = load_tile(style_ptr, rows, row_mask, S)
        pre = load_tile(pre_ptr, rows, row_mask, F)
        activated = _activation(pre, alphas_ptr, XIELU)
        parts = _target_parts(activated, style, experts, proj_down_ptr, proj_heads_ptr, F, R, S, K)
        _, output_hat, output_rstd = _layer_norm(load_tile(projected_ptr, rows, row_mask, C), norm_weight_ptr,
                                                 norm_bias_ptr, norm_eps, C)
        grad_new = load_tile(grad_new_ptr, rows, row_mask, C)
        acc_norm_weight += tl.sum(grad_new * output_hat, 0)
        acc_norm_bias += tl.sum(grad_new, 0)
        grad_projected = layer_norm_backward(grad_new * _vector(norm_weight_ptr, C)[None, :], output_hat,
                                              output_rstd, C)
        acc_proj_bias += tl.sum(grad_projected, 0)
        grad_activated, grad_style, grad_weights, sums = _target_backward(
            grad_projected, activated, style, parts, experts, weights, proj_weight_ptr, proj_down_ptr, proj_up_ptr,
            proj_heads_ptr, scale, sums, F, C, R, S, K, E)
        if XIELU:
            slope, per_alpha_p, per_alpha_n = _xielu_grads(pre, alphas_ptr)
            store_tile(grad_pre_ptr, rows, row_mask, grad_activated * slope, F)
            acc_alpha_p += tl.sum(tl.sum(grad_activated * per_alpha_p, 1), 0)
            acc_alpha_n += tl.sum(tl.sum(grad_activated * per_alpha_n, 1), 0)
        else:
            store_tile(grad_pre_ptr, rows, row_mask, grad_activated * gelu_and_grad(pre)[1], F)
        store_tile(grad_style_ptr, rows, row_mask, grad_style, S)
        if K > 0:
            store_tile(grad_weights_ptr, rows, row_mask, grad_weights, K)
    if K > 0:
        sums = _flush_target(base, sums, current, F, C, R, K, E)
    _store_target(base, sums, F, C, R, S, K, E)
    base += C * F + E * R * F + C * E * R + R * S
    _store_vector(base, acc_proj_bias, C)
    _store_vector(base + C, acc_norm_weight, C)
    _store_vector(base + 2 * C, acc_norm_bias, C)
    if XIELU:
        tl.store(base + 3 * C, acc_alpha_p)
        tl.store(base + 3 * C + 1, acc_alpha_n)


@triton.jit
def _mlp_fc_backward_kernel(hidden_ptr, style_ptr, ln_weight_ptr, ln_bias_ptr, fc_weight_ptr, fc_down_ptr, fc_up_ptr,
                            fc_heads_ptr, slots_ptr, block_pairs_ptr, weights_ptr, grad_new_ptr, grad_pre_ptr,
                            grad_style_ptr, grad_weights_ptr, grad_hidden_ptr, partial_ptr, M, NB, eps, scale,
                            C: tl.constexpr, F: tl.constexpr, R: tl.constexpr, S: tl.constexpr, P: tl.constexpr,
                            K: tl.constexpr, E: tl.constexpr, BLOCK_M: tl.constexpr):
    """c_fc and LN_2 backward from the stored grad pre; adds its part of grad style (and of the expert weights) in
    place."""
    base = partial_ptr + tl.program_id(0) * P
    acc_ln_weight = tl.zeros((C,), tl.float32)
    acc_ln_bias = tl.zeros((C,), tl.float32)
    sums = _target_sums(C, F, R, S, K, BLOCK_M)
    acc_fc_bias = tl.zeros((F,), tl.float32)
    first, end, step = _program_blocks(M, NB, K, BLOCK_M)
    current = _first_pair(block_pairs_ptr, first, NB, K)
    for block in range(first, end, step):
        rows, row_mask = _block_rows(block, slots_ptr, M, K, BLOCK_M)
        if K > 0:
            pair = tl.load(block_pairs_ptr + block)
            if pair != current:
                sums = _flush_target(base + 2 * C, sums, current, C, F, R, K, E)
                current = pair
        experts = _pair_experts(current, K, E)
        weights = _block_weights(weights_ptr, rows, row_mask, K)
        _, normed, hat, rstd, style = _mlp_inputs(hidden_ptr, style_ptr, ln_weight_ptr, ln_bias_ptr, rows, row_mask,
                                                  eps, C, S)
        parts = _target_parts(normed, style, experts, fc_down_ptr, fc_heads_ptr, C, R, S, K)
        grad_pre = load_tile(grad_pre_ptr, rows, row_mask, F)
        acc_fc_bias += tl.sum(grad_pre, 0)
        grad_normed, grad_style, grad_weights, sums = _target_backward(
            grad_pre, normed, style, parts, experts, weights, fc_weight_ptr, fc_down_ptr, fc_up_ptr, fc_heads_ptr,
            scale, sums, C, F, R, S, K, E)
        acc_ln_weight += tl.sum(grad_normed * hat, 0)
        acc_ln_bias += tl.sum(grad_normed, 0)
        grad_hidden = (load_tile(grad_new_ptr, rows, row_mask, C)
                       + layer_norm_backward(grad_normed * _vector(ln_weight_ptr, C)[None, :], hat, rstd, C))
        store_tile(grad_hidden_ptr, rows, row_mask, grad_hidden, C)
        store_tile(grad_style_ptr, rows, row_mask, load_tile(grad_style_ptr, rows, row_mask, S) + grad_style, S)
        if K > 0:
            store_tile(grad_weights_ptr, rows, row_mask,
                       load_tile(grad_weights_ptr, rows, row_mask, K) + grad_weights, K)
    if K > 0:
        sums = _flush_target(base + 2 * C, sums, current, C, F, R, K, E)
    _store_vector(base, acc_ln_weight, C)
    _store_vector(base + C, acc_ln_bias, C)
    _store_target(base + 2 * C, sums, C, F, R, S, K, E)
    _store_vector(base + 2 * C + F * C + E * R * C + F * E * R + R * S, acc_fc_bias, F)


# style: SiLU(W_2 SiLU(W_1a SiLU(P h_bar + p) + step) + b_2), with step = W_1b e_t + b_1 the same for every token.
@triton.jit
def _style_forward_values(pooled, proj_weight_ptr, proj_bias_ptr, hidden_weight_ptr, step_term_ptr, out_weight_ptr,
                          out_bias_ptr, C: tl.constexpr, S: tl.constexpr, S2: tl.constexpr):
    pre_projected = mm(pooled, _matrix_t(proj_weight_ptr, S2, C, C)) + _vector(proj_bias_ptr, S2)[None, :]
    projected = pre_projected * precise_sigmoid(pre_projected)
    pre_hidden = mm(projected, _matrix_t(hidden_weight_ptr, S2, S2, S2)) + _vector(step_term_ptr, S2)[None, :]
    hidden = pre_hidden * precise_sigmoid(pre_hidden)
    pre_style = mm(hidden, _matrix_t(out_weight_ptr, S, S2, S2)) + _vector(out_bias_ptr, S)[None, :]
    return pre_projected, projected, pre_hidden, hidden, pre_style


@triton.jit
def _style_forward_kernel(pooled_ptr, proj_weight_ptr, proj_bias_ptr, hidden_weight_ptr, step_term_ptr,
                          out_weight_ptr, out_bias_ptr, style_ptr, pre_projected_ptr, pre_hidden_ptr, pre_style_ptr, M,
                          C: tl.constexpr, S: tl.constexpr, S2: tl.constexpr, BLOCK_M: tl.constexpr):
    """Also stores the pre-activations: style backward 0.236 -> 0.105 ms, forward 0.043 -> 0.070 ms."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    pre_projected, _, pre_hidden, _, pre_style = _style_forward_values(
        load_tile(pooled_ptr, rows, row_mask, C), proj_weight_ptr, proj_bias_ptr, hidden_weight_ptr, step_term_ptr,
        out_weight_ptr, out_bias_ptr, C, S, S2)
    store_tile(pre_projected_ptr, rows, row_mask, pre_projected, S2)
    store_tile(pre_hidden_ptr, rows, row_mask, pre_hidden, S2)
    store_tile(pre_style_ptr, rows, row_mask, pre_style, S)
    store_tile(style_ptr, rows, row_mask, pre_style * precise_sigmoid(pre_style), S)


@triton.jit
def _style_backward_kernel(pooled_ptr, pre_projected_ptr, pre_hidden_ptr, pre_style_ptr, proj_weight_ptr,
                           hidden_weight_ptr, out_weight_ptr, grad_style_ptr, grad_pooled_ptr, partial_ptr, M,
                           C: tl.constexpr, S: tl.constexpr, S2: tl.constexpr, P: tl.constexpr,
                           BLOCK_M: tl.constexpr):
    program = tl.program_id(0)
    acc_proj_weight = tl.zeros((S2, C), tl.float32)
    acc_proj_bias = tl.zeros((S2,), tl.float32)
    acc_hidden_weight = tl.zeros((S2, S2), tl.float32)
    acc_step_term = tl.zeros((S2,), tl.float32)
    acc_out_weight = tl.zeros((S, S2), tl.float32)
    acc_out_bias = tl.zeros((S,), tl.float32)
    for block in range(program, tl.cdiv(M, BLOCK_M), tl.num_programs(0)):
        rows = block * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        pooled = load_tile(pooled_ptr, rows, row_mask, C)
        pre_projected = load_tile(pre_projected_ptr, rows, row_mask, S2)
        pre_hidden = load_tile(pre_hidden_ptr, rows, row_mask, S2)
        pre_style = load_tile(pre_style_ptr, rows, row_mask, S)
        projected, projected_grad = _silu_and_grad(pre_projected)
        hidden, hidden_grad = _silu_and_grad(pre_hidden)
        _, style_grad = _silu_and_grad(pre_style)
        grad_pre_style = load_tile(grad_style_ptr, rows, row_mask, S) * style_grad
        acc_out_weight += mm(tl.trans(grad_pre_style), hidden)
        acc_out_bias += tl.sum(grad_pre_style, 0)
        grad_pre_hidden = mm(grad_pre_style, _matrix(out_weight_ptr, S, S2, S2)) * hidden_grad
        acc_hidden_weight += mm(tl.trans(grad_pre_hidden), projected)
        acc_step_term += tl.sum(grad_pre_hidden, 0)
        grad_pre_projected = mm(grad_pre_hidden, _matrix(hidden_weight_ptr, S2, S2, S2)) * projected_grad
        acc_proj_weight += mm(tl.trans(grad_pre_projected), pooled)
        acc_proj_bias += tl.sum(grad_pre_projected, 0)
        store_tile(grad_pooled_ptr, rows, row_mask, mm(grad_pre_projected, _matrix(proj_weight_ptr, S2, C, C)), C)
    base = partial_ptr + program * P
    _store_matrix(base, acc_proj_weight, S2, C)
    _store_vector(base + S2 * C, acc_proj_bias, S2)
    base += S2 * C + S2
    _store_matrix(base, acc_hidden_weight, S2, S2)
    _store_vector(base + S2 * S2, acc_step_term, S2)
    base += S2 * S2 + S2
    _store_matrix(base, acc_out_weight, S, S2)
    _store_vector(base + S * S2, acc_out_bias, S)


# gate: n = RMSNorm(o) * gamma,  g = sigmoid(W_g [n; h] + b_g),  h <- g n + (1 - g) h.
@triton.jit
def _gate_values(output, state, gamma_ptr, weight_ptr, bias_ptr, eps, C: tl.constexpr):
    rstd = tl.rsqrt(tl.sum(output * output, 1) / C + eps)
    hat = output * rstd[:, None]
    normed = hat * _vector(gamma_ptr, C)[None, :]
    logit = (mm(normed, _matrix_t(weight_ptr, C, C, 2 * C)) + mm(state, _matrix_t(weight_ptr + C, C, C, 2 * C))
             + _vector(bias_ptr, C)[None, :])
    # 1 - g as sigmoid(-x), which does not cancel when g is close to 1.
    gate, keep = sigmoid_pair(logit)
    return rstd, hat, normed, gate, keep


@triton.jit
def _gate_forward_kernel(output_ptr, state_ptr, gamma_ptr, weight_ptr, bias_ptr, new_ptr, M, eps, C: tl.constexpr,
                         BLOCK_M: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    state = load_tile(state_ptr, rows, row_mask, C)
    _, _, normed, gate, complement = _gate_values(load_tile(output_ptr, rows, row_mask, C), state, gamma_ptr,
                                                  weight_ptr, bias_ptr, eps, C)
    store_tile(new_ptr, rows, row_mask, gate * normed + complement * state, C)


@triton.jit
def _gate_backward_kernel(output_ptr, state_ptr, gamma_ptr, weight_ptr, bias_ptr, grad_new_ptr, grad_output_ptr,
                          grad_state_ptr, partial_ptr, M, eps, C: tl.constexpr, P: tl.constexpr,
                          BLOCK_M: tl.constexpr):
    program = tl.program_id(0)
    acc_gamma = tl.zeros((C,), tl.float32)
    acc_weight_normed = tl.zeros((C, C), tl.float32)
    acc_weight_state = tl.zeros((C, C), tl.float32)
    acc_bias = tl.zeros((C,), tl.float32)
    for block in range(program, tl.cdiv(M, BLOCK_M), tl.num_programs(0)):
        rows = block * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        state = load_tile(state_ptr, rows, row_mask, C)
        rstd, hat, normed, gate, complement = _gate_values(load_tile(output_ptr, rows, row_mask, C), state, gamma_ptr,
                                                           weight_ptr, bias_ptr, eps, C)
        grad_new = load_tile(grad_new_ptr, rows, row_mask, C)
        grad_logit = grad_new * (normed - state) * gate * complement
        acc_bias += tl.sum(grad_logit, 0)
        acc_weight_normed += mm(tl.trans(grad_logit), normed)
        acc_weight_state += mm(tl.trans(grad_logit), state)
        grad_normed = grad_new * gate + mm(grad_logit, _matrix(weight_ptr, C, C, 2 * C))
        grad_state = grad_new * complement + mm(grad_logit, _matrix(weight_ptr + C, C, C, 2 * C))
        acc_gamma += tl.sum(grad_normed * hat, 0)
        grad_hat = grad_normed * _vector(gamma_ptr, C)[None, :]
        grad_output = rstd[:, None] * (grad_hat - hat * (tl.sum(grad_hat * hat, 1) / C)[:, None])
        store_tile(grad_output_ptr, rows, row_mask, grad_output, C)
        store_tile(grad_state_ptr, rows, row_mask, grad_state, C)
    base = partial_ptr + program * P
    _store_vector(base, acc_gamma, C)
    # W_g is (C, 2C): its two (C, C) halves act on n and on h.
    index = tl.arange(0, C)
    tl.store(base + C + index[:, None] * (2 * C) + index[None, :], acc_weight_normed)
    tl.store(base + C + index[:, None] * (2 * C) + C + index[None, :], acc_weight_state)
    _store_vector(base + C + 2 * C * C, acc_bias, C)


def _check_inputs(name: str, token_tiles: list[torch.Tensor], matrices: list[torch.Tensor]) -> None:
    """Check that the tile widths and matrix sizes are tl.dot sizes of fp32 CUDA tensors."""
    for tensor in token_tiles + matrices:
        if tensor.dtype != torch.float32 or not (tensor.is_cuda or INTERPRET):
            raise ValueError(f"the Ouroboros {name} kernels take fp32 CUDA tensors")
    sizes = [tile.shape[1] for tile in token_tiles] + [size for matrix in matrices for size in matrix.shape]
    if any(not is_dot_size(size) for size in sizes):
        raise ValueError(f"Ouroboros {name}: sizes {sizes} must be powers of 2 >= 16 (tl.dot)")


def _check_heads(rows: int, width: int, length: int, num_heads: int) -> None:
    if rows % length != 0 or width % num_heads != 0:
        raise ValueError(f"{rows} tokens do not split into sequences of {length}, or width {width} into "
                         f"{num_heads} heads")


GROUP_BLOCK = 16  # tokens per block of one expert pair; the BLOCK_M of every kernel with experts
Grouping = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def group_tokens(experts: torch.Tensor, weights: torch.Tensor, expert_count: int) -> Grouping:
    """Sorts the tokens (experts and weights (M, 2)) into blocks of GROUP_BLOCK tokens that share one expert pair.

    Returns slots (blocks * GROUP_BLOCK,) int32 token rows, -1 where empty; block_pairs (blocks,) int32 pair
    e_0 E + e_1 with e_0 <= e_1; and the weights (M, 2) in each pair's order. The sizes depend only on M and E, so
    torch.compile keeps one graph."""
    rows = experts.shape[0]
    if experts.shape != (rows, 2) or weights.shape != (rows, 2):
        raise ValueError(f"group_tokens: experts {tuple(experts.shape)}, weights {tuple(weights.shape)}, "
                         f"expected (M, 2)")
    swap = experts[:, 0] > experts[:, 1]
    pair_weights = torch.where(swap[:, None], weights.flip(-1), weights)
    pairs = expert_count * expert_count
    pair = experts.min(-1).values.long() * expert_count + experts.max(-1).values.long()
    order = torch.argsort(pair, stable=True)
    counts = torch.zeros(pairs, dtype=torch.long, device=experts.device).scatter_add_(0, pair, torch.ones_like(pair))
    blocks = (counts + GROUP_BLOCK - 1) // GROUP_BLOCK
    block_ends = blocks.cumsum(0)
    sorted_pair = pair[order]
    within = torch.arange(rows, device=experts.device) - (counts.cumsum(0) - counts)[sorted_pair]
    # At most one part-filled block per pair with e_0 <= e_1.
    capacity = triton.cdiv(rows, GROUP_BLOCK) + expert_count * (expert_count + 1) // 2
    slots = torch.full((capacity * GROUP_BLOCK,), -1, dtype=torch.int32, device=experts.device)
    slots[(block_ends - blocks)[sorted_pair] * GROUP_BLOCK + within] = order.int()
    # Blocks past the last used one hold no tokens; they keep the last pair, so a program flushes no extra pair.
    block_pairs = torch.searchsorted(block_ends, torch.arange(capacity, device=experts.device), right=True)
    return slots, torch.minimum(block_pairs, sorted_pair[-1]).int(), pair_weights


def _grouping(name: str, slots: torch.Tensor | None, block_pairs: torch.Tensor | None, weights: torch.Tensor | None,
              rows: int, columns: int, rank: int, placeholder: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """The kernel arguments (slots, block_pairs, weights, K, E, blocks): K = 2 of E = columns / rank experts per token;
    without experts, placeholders that the kernels never read, K = 0, E = 1 and blocks = 0."""
    if not 0 < rank < DOT_SIZE.value:
        raise ValueError(f"Ouroboros {name}: rank {rank} must be in 1..{DOT_SIZE.value - 1} (the per-rank-column path)")
    if slots is None:
        if block_pairs is not None or weights is not None or columns != rank:
            raise ValueError(f"Ouroboros {name}: {columns} base columns of rank {rank} without experts")
        return placeholder, placeholder, placeholder, 0, 1, 0
    blocks = block_pairs.shape[0]
    if (slots.shape != (blocks * GROUP_BLOCK,) or slots.dtype != torch.int32 or block_pairs.dtype != torch.int32
            or weights is None or weights.shape != (rows, 2) or weights.dtype != torch.float32
            or blocks * GROUP_BLOCK < rows):
        raise ValueError(f"Ouroboros {name}: slots {tuple(slots.shape)} {slots.dtype}, block_pairs "
                         f"{tuple(block_pairs.shape)} {block_pairs.dtype} and weights "
                         f"{None if weights is None else (tuple(weights.shape), weights.dtype)} are not group_tokens "
                         f"output for {rows} tokens")
    if columns % rank != 0 or columns // rank < 2:
        raise ValueError(f"Ouroboros {name}: {columns} base columns of rank {rank} hold fewer than 2 experts")
    return slots.contiguous(), block_pairs.contiguous(), weights.contiguous(), 2, columns // rank, blocks


def _check_up(name: str, ups: list[torch.Tensor], fan_outs: list[int], columns: int,
              slots: torch.Tensor | None) -> None:
    """B is (OUT, columns); with experts the kernels take B^T (columns, OUT), so an expert column is one row."""
    for up, fan_out in zip(ups, fan_outs):
        expected = (fan_out, columns) if slots is None else (columns, fan_out)
        if up.shape != expected:
            raise ValueError(f"Ouroboros {name}: B {tuple(up.shape)}, expected {expected}")


def _block_size(setting: tuple[int, ...], slots: torch.Tensor | None) -> int:
    """BLOCK_M of a launch setting; with experts it must be GROUP_BLOCK."""
    if slots is not None and setting[0] != GROUP_BLOCK:
        raise ValueError(f"launch setting {setting}: with experts BLOCK_M must be GROUP_BLOCK = {GROUP_BLOCK}")
    return setting[0]


def _partial(like: torch.Tensor, programs: int, size: int, slots: torch.Tensor | None) -> torch.Tensor:
    """Per-program gradient sums; with experts zeroed, since a program adds each expert pair it meets into it."""
    return like.new_empty(programs, size) if slots is None else like.new_zeros(programs, size)


def _weights_gradient(weights: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    """The buffer for the gradient of the expert weights; an empty tensor without experts (custom ops return
    tensors)."""
    return like.new_empty(0) if weights is None else torch.empty_like(weights)


def _programs(rows: int, block_m: int, limit: int) -> int:
    return max(1, min(limit, triton.cdiv(rows, block_m)))


def _flat_size(shapes: list[tuple[int, ...]]) -> int:
    return sum(math.prod(shape) for shape in shapes)


def _split(flat: torch.Tensor, shapes: list[tuple[int, ...]]) -> list[torch.Tensor]:
    sizes = [math.prod(shape) for shape in shapes]
    return [part.view(shape) for part, shape in zip(flat.split(sizes), shapes)]


def _input_gradient(value: torch.Tensor | None, like: torch.Tensor) -> torch.Tensor:
    """The buffer for the gradient of an optional input; an empty tensor without it (custom ops return tensors)."""
    return like.new_empty(0) if value is None else torch.empty_like(value)


def _target_shapes(fan_in: int, fan_out: int, columns: int, rank: int, style: int,
                   experts: bool) -> list[tuple[int, ...]]:
    """W, A (all experts), B (with experts B^T, all experts) and H of one target."""
    up = (columns, fan_out) if experts else (fan_out, columns)
    return [(fan_out, fan_in), (columns, fan_in), up, (rank, style)]


def _qkv_shapes(width: int, columns: int, rank: int, style: int, experts: bool, inputs: int,
                extra_weight: torch.Tensor | None) -> list[tuple[int, ...]]:
    return ([(inputs * width,), (inputs * width,)] + _target_shapes(width, width, columns, rank, style, experts) * 3
            + ([] if extra_weight is None else [(extra_weight.shape[0], width)]))


def _extra_outputs(extra_weight: torch.Tensor | None, rows: int, like: torch.Tensor) -> torch.Tensor:
    """The (rows, X) extra outputs, empty without an extra weight; X in 17..48 (the kernels' two tiles)."""
    if extra_weight is None:
        return like.new_empty(0)
    if extra_weight.dim() != 2 or extra_weight.shape[1] != like.shape[1] or not 16 < extra_weight.shape[0] <= 48:
        raise ValueError(f"Ouroboros qkv: extra weight {tuple(extra_weight.shape)}, expected (17 to 48, C)")
    return like.new_empty(rows, extra_weight.shape[0])


def _qkv_inputs(hidden: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor,
                key_hidden: torch.Tensor | None, value_hidden: torch.Tensor | None
                ) -> tuple[int, torch.Tensor, torch.Tensor]:
    """The number of separate inputs (1 or 3) and the key and value inputs; with 1, placeholders never read."""
    width = hidden.shape[1]
    if key_hidden is None and value_hidden is None:
        if ln_weight.shape != (width,) or ln_bias.shape != (width,):
            raise ValueError(f"Ouroboros qkv: LayerNorm weight {tuple(ln_weight.shape)}, expected ({width},)")
        return 1, hidden, hidden
    if (key_hidden is None or value_hidden is None or key_hidden.shape != hidden.shape
            or value_hidden.shape != hidden.shape or ln_weight.shape != (3 * width,)
            or ln_bias.shape != (3 * width,)):
        raise ValueError("Ouroboros qkv: key and value inputs must match hidden, with (3C,) LayerNorm weight and bias")
    return 3, key_hidden.contiguous(), value_hidden.contiguous()


@torch.library.custom_op("recursion_comparison::ouroboros_qkv_extra", mutates_args=())
def ouroboros_qkv_extra(hidden: torch.Tensor, style: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor,
                        query_weight: torch.Tensor, key_weight: torch.Tensor, value_weight: torch.Tensor,
                        query_down: torch.Tensor, key_down: torch.Tensor, value_down: torch.Tensor,
                        query_up: torch.Tensor, key_up: torch.Tensor, value_up: torch.Tensor,
                        controller_heads: torch.Tensor, length: int, num_heads: int, eps: float, scale: float,
                        slots: torch.Tensor | None = None, block_pairs: torch.Tensor | None = None,
                        weights: torch.Tensor | None = None, key_hidden: torch.Tensor | None = None,
                        value_hidden: torch.Tensor | None = None, extra_weight: torch.Tensor | None = None
                        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """q, k, v as (M / length, num_heads, length, C / num_heads); controller_heads (3r, S) holds their rows of H;
    with experts, slots, block_pairs and weights from group_tokens, and B as B^T (_check_up). With key_hidden and
    value_hidden, hidden is the query input and ln_weight and ln_bias hold the three inputs' LayerNorms (3C,). Last,
    LN(hidden) extra_weight^T, empty without extra_weight (X, C)."""
    _check_inputs("qkv", [hidden, style], [query_weight])
    rows, width = hidden.shape
    rank = controller_heads.shape[0] // 3
    _check_heads(rows, width, length, num_heads)
    if controller_heads.shape != (3 * rank, style.shape[1]):
        raise ValueError(f"Ouroboros qkv: controller_heads {tuple(controller_heads.shape)}, expected 3r x "
                         f"{style.shape[1]}")
    slot_rows, pairs, pair_weights, top_k, expert_count, blocks = _grouping(
        "qkv", slots, block_pairs, weights, rows, query_down.shape[0], rank, style)
    _check_up("qkv", [query_up, key_up, value_up], [width] * 3, query_down.shape[0], slots)
    inputs, key_input, value_input = _qkv_inputs(hidden, ln_weight, ln_bias, key_hidden, value_hidden)
    shape = (rows // length, num_heads, length, width // num_heads)
    query, key, value = (hidden.new_empty(shape) for _ in range(3))
    extra = _extra_outputs(extra_weight, rows, hidden)
    setting = config(hidden, "qkv", "forward", slots, inputs, extra_weight is not None)
    block_m, warps = _block_size(setting, slots), setting[1]
    grid = triton.cdiv(rows, block_m) if slots is None else blocks
    _qkv_forward_kernel[(grid,)](
        hidden.contiguous(), key_input, value_input, style.contiguous(), ln_weight, ln_bias,
        query_weight.contiguous(), key_weight.contiguous(), value_weight.contiguous(), query_down.contiguous(),
        key_down.contiguous(), value_down.contiguous(), query_up.contiguous(), key_up.contiguous(),
        value_up.contiguous(), controller_heads.contiguous(), slot_rows, pairs, pair_weights,
        ln_weight if extra_weight is None else extra_weight.contiguous(), query, key, value,
        query if extra_weight is None else extra, rows, length, eps, scale, C=width, R=rank, S=style.shape[1],
        D=width // num_heads, K=top_k, E=expert_count, N=inputs,
        X=0 if extra_weight is None else extra_weight.shape[0], BLOCK_M=block_m, num_warps=warps, num_stages=STAGES)
    return query, key, value, extra


@ouroboros_qkv_extra.register_fake
def _(hidden, style, ln_weight, ln_bias, query_weight, key_weight, value_weight, query_down, key_down, value_down,
      query_up, key_up, value_up, controller_heads, length, num_heads, eps, scale, slots=None, block_pairs=None,
      weights=None, key_hidden=None, value_hidden=None, extra_weight=None):
    rows, width = hidden.shape
    shape = (rows // length, num_heads, length, width // num_heads)
    return (hidden.new_empty(shape), hidden.new_empty(shape), hidden.new_empty(shape),
            _extra_outputs(extra_weight, rows, hidden))


@torch.library.custom_op("recursion_comparison::ouroboros_qkv_backward", mutates_args=())
def ouroboros_qkv_backward(hidden: torch.Tensor, style: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor,
                           query_weight: torch.Tensor, key_weight: torch.Tensor, value_weight: torch.Tensor,
                           query_down: torch.Tensor, key_down: torch.Tensor, value_down: torch.Tensor,
                           query_up: torch.Tensor, key_up: torch.Tensor, value_up: torch.Tensor,
                           controller_heads: torch.Tensor, grad_q: torch.Tensor, grad_k: torch.Tensor,
                           grad_v: torch.Tensor, length: int, eps: float, scale: float,
                           slots: torch.Tensor | None = None, block_pairs: torch.Tensor | None = None,
                           weights: torch.Tensor | None = None, key_hidden: torch.Tensor | None = None,
                           value_hidden: torch.Tensor | None = None, extra_weight: torch.Tensor | None = None,
                           grad_extra: torch.Tensor | None = None
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
                                      torch.Tensor]:
    """Gradients of hidden, style and the expert weights, of the parameters as one flat vector in _qkv_shapes order, and
    of the key and value inputs (empty without them)."""
    rows, width = hidden.shape
    inputs, key_input, value_input = _qkv_inputs(hidden, ln_weight, ln_bias, key_hidden, value_hidden)
    rank, style_dim, columns = controller_heads.shape[0] // 3, style.shape[1], query_down.shape[0]
    slot_rows, pairs, pair_weights, top_k, expert_count, blocks = _grouping(
        "qkv", slots, block_pairs, weights, rows, columns, rank, style)
    size = _flat_size(_qkv_shapes(width, columns, rank, style_dim, slots is not None, inputs, extra_weight))
    setting = config(hidden, "qkv", "backward", slots, inputs, extra_weight is not None)
    block_m, warps = _block_size(setting, slots), setting[1]
    programs = _programs(rows if slots is None else blocks * block_m, block_m, setting[2])
    grad_hidden, grad_style = torch.empty_like(hidden), torch.empty_like(style)
    grad_weights = _weights_gradient(weights, hidden)
    partial = _partial(hidden, programs, size, slots)
    grad_key_hidden, grad_value_hidden = (_input_gradient(value, hidden) for value in (key_hidden, value_hidden))
    _qkv_backward_kernel[(programs,)](
        hidden.contiguous(), key_input, value_input, style.contiguous(), ln_weight, ln_bias,
        query_weight.contiguous(), key_weight.contiguous(), value_weight.contiguous(), query_down.contiguous(),
        key_down.contiguous(), value_down.contiguous(), query_up.contiguous(), key_up.contiguous(),
        value_up.contiguous(), controller_heads.contiguous(), slot_rows, pairs, pair_weights,
        ln_weight if extra_weight is None else extra_weight.contiguous(), grad_q.contiguous(), grad_k.contiguous(),
        grad_v.contiguous(), grad_q if extra_weight is None else grad_extra.contiguous(), grad_hidden,
        grad_key_hidden if inputs == 3 else grad_hidden, grad_value_hidden if inputs == 3 else grad_hidden, grad_style,
        grad_weights if weights is not None else grad_style, partial, rows, blocks, length, eps, scale, C=width,
        R=rank, S=style_dim, D=width // grad_q.shape[1], P=size, K=top_k, E=expert_count, N=inputs,
        X=0 if extra_weight is None else extra_weight.shape[0], BLOCK_M=block_m, num_warps=warps, num_stages=STAGES)
    return grad_hidden, grad_style, partial.sum(0), grad_weights, grad_key_hidden, grad_value_hidden


@ouroboros_qkv_backward.register_fake
def _(hidden, style, ln_weight, ln_bias, query_weight, key_weight, value_weight, query_down, key_down, value_down,
      query_up, key_up, value_up, controller_heads, grad_q, grad_k, grad_v, length, eps, scale, slots=None,
      block_pairs=None, weights=None, key_hidden=None, value_hidden=None, extra_weight=None, grad_extra=None):
    size = _flat_size(_qkv_shapes(hidden.shape[1], query_down.shape[0], controller_heads.shape[0] // 3,
                                  style.shape[1], slots is not None, 1 if key_hidden is None else 3, extra_weight))
    return (torch.empty_like(hidden), torch.empty_like(style), hidden.new_empty(size),
            _weights_gradient(weights, hidden), _input_gradient(key_hidden, hidden),
            _input_gradient(value_hidden, hidden))


def _qkv_setup_context(ctx, inputs, output):
    (*tensors, length, num_heads, eps, scale, slots, block_pairs, weights, key_hidden, value_hidden,
     extra_weight) = inputs
    ctx.save_for_backward(*tensors, slots, block_pairs, weights, key_hidden, value_hidden, extra_weight)
    ctx.length, ctx.eps, ctx.scale = length, eps, scale


def _qkv_backward(ctx, grad_q, grad_k, grad_v, grad_extra):
    hidden, style, *parameters, slots, block_pairs, weights, key_hidden, value_hidden, extra_weight = ctx.saved_tensors
    grad_hidden, grad_style, flat, grad_weights, grad_key_hidden, grad_value_hidden = ouroboros_qkv_backward(
        hidden, style, *parameters, grad_q, grad_k, grad_v, ctx.length, ctx.eps, ctx.scale, slots, block_pairs,
        weights, key_hidden, value_hidden, extra_weight, None if extra_weight is None else grad_extra)
    query_down, controller_heads = parameters[5], parameters[11]
    grad_ln_weight, grad_ln_bias, *grad_targets = _split(flat, _qkv_shapes(
        hidden.shape[1], query_down.shape[0], controller_heads.shape[0] // 3, style.shape[1], slots is not None,
        1 if key_hidden is None else 3, extra_weight))
    grad_extra_weight = None if extra_weight is None else grad_targets.pop()
    # The flat vector holds W, A, B, H per target; the op takes all W, all A, all B, then the stacked H.
    grad_projections, grad_downs, grad_ups = grad_targets[0::4], grad_targets[1::4], grad_targets[2::4]
    grad_controller_heads = torch.cat(grad_targets[3::4])
    return (grad_hidden, grad_style, grad_ln_weight, grad_ln_bias, *grad_projections, *grad_downs, *grad_ups,
            grad_controller_heads, None, None, None, None, None, None, None if weights is None else grad_weights,
            None if key_hidden is None else grad_key_hidden, None if value_hidden is None else grad_value_hidden,
            grad_extra_weight)


ouroboros_qkv_extra.register_autograd(_qkv_backward, setup_context=_qkv_setup_context)


def ouroboros_qkv(*args, **kwargs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ouroboros_qkv_extra without an extra weight: q, k and v."""
    return ouroboros_qkv_extra(*args, **kwargs)[:3]


def _out_shapes(width: int, columns: int, rank: int, style: int, experts: bool) -> list[tuple[int, ...]]:
    return _target_shapes(width, width, columns, rank, style, experts) + [(width,), (width,), (width,)]


@torch.library.custom_op("recursion_comparison::ouroboros_out", mutates_args=())
def ouroboros_out(attn: torch.Tensor, hidden: torch.Tensor, style: torch.Tensor, weight: torch.Tensor,
                  bias: torch.Tensor, down: torch.Tensor, up: torch.Tensor, controller_heads: torch.Tensor,
                  norm_weight: torch.Tensor, norm_bias: torch.Tensor, eps: float, scale: float,
                  slots: torch.Tensor | None = None, block_pairs: torch.Tensor | None = None,
                  weights: torch.Tensor | None = None) -> torch.Tensor:
    """hidden + N(changed out_proj(attn)), attn contiguous (batch, num_heads, T, head_dim), hidden (M, C)."""
    _check_inputs("out", [hidden, style], [weight])
    rows, width = hidden.shape
    batch, num_heads, length, head_dim = attn.shape
    _check_heads(rows, width, length, num_heads)
    if attn.shape != (rows // length, num_heads, length, width // num_heads):
        raise ValueError(f"Ouroboros out: attention output {tuple(attn.shape)} does not hold {rows} tokens of {width}")
    rank = controller_heads.shape[0]
    slot_rows, pairs, pair_weights, top_k, expert_count, blocks = _grouping(
        "out", slots, block_pairs, weights, rows, down.shape[0], rank, style)
    _check_up("out", [up], [width], down.shape[0], slots)
    new = torch.empty_like(hidden)
    setting = config(hidden, "out", "forward", slots)
    block_m, warps = _block_size(setting, slots), setting[1]
    grid = triton.cdiv(rows, block_m) if slots is None else blocks
    _out_forward_kernel[(grid,)](
        attn.contiguous(), hidden.contiguous(), style.contiguous(), weight.contiguous(), bias, down.contiguous(),
        up.contiguous(), controller_heads.contiguous(), slot_rows, pairs, pair_weights, norm_weight, norm_bias, new,
        rows, length, eps, scale, C=width, R=rank, S=style.shape[1], D=head_dim, K=top_k, E=expert_count,
        BLOCK_M=block_m, num_warps=warps, num_stages=STAGES)
    return new


@ouroboros_out.register_fake
def _(attn, hidden, style, weight, bias, down, up, controller_heads, norm_weight, norm_bias, eps, scale, slots=None,
      block_pairs=None, weights=None):
    return torch.empty_like(hidden)


@torch.library.custom_op("recursion_comparison::ouroboros_out_backward", mutates_args=())
def ouroboros_out_backward(attn: torch.Tensor, style: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                           down: torch.Tensor, up: torch.Tensor, controller_heads: torch.Tensor,
                           norm_weight: torch.Tensor, norm_bias: torch.Tensor, grad_new: torch.Tensor, eps: float,
                           scale: float, slots: torch.Tensor | None = None, block_pairs: torch.Tensor | None = None,
                           weights: torch.Tensor | None = None
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of attn, style and the expert weights, and of the parameters as one flat vector in _out_shapes
    order."""
    rows, width = grad_new.shape
    rank, style_dim, columns = controller_heads.shape[0], style.shape[1], down.shape[0]
    slot_rows, pairs, pair_weights, top_k, expert_count, blocks = _grouping(
        "out", slots, block_pairs, weights, rows, columns, rank, style)
    size = _flat_size(_out_shapes(width, columns, rank, style_dim, slots is not None))
    setting = config(grad_new, "out", "backward", slots)
    block_m, warps = _block_size(setting, slots), setting[1]
    programs = _programs(rows if slots is None else blocks * block_m, block_m, setting[2])
    grad_attn, grad_style = torch.empty_like(attn, memory_format=torch.contiguous_format), torch.empty_like(style)
    grad_weights = _weights_gradient(weights, style)
    partial = _partial(grad_new, programs, size, slots)
    _out_backward_kernel[(programs,)](
        attn.contiguous(), style.contiguous(), weight.contiguous(), bias, down.contiguous(), up.contiguous(),
        controller_heads.contiguous(), slot_rows, pairs, pair_weights, norm_weight, norm_bias, grad_new.contiguous(),
        grad_attn, grad_style, grad_weights if weights is not None else grad_style, partial, rows, blocks,
        attn.shape[2], eps, scale, C=width, R=rank, S=style_dim, D=attn.shape[3], P=size, K=top_k, E=expert_count,
        BLOCK_M=block_m, num_warps=warps, num_stages=STAGES)
    return grad_attn, grad_style, partial.sum(0), grad_weights


@ouroboros_out_backward.register_fake
def _(attn, style, weight, bias, down, up, controller_heads, norm_weight, norm_bias, grad_new, eps, scale,
      slots=None, block_pairs=None, weights=None):
    size = _flat_size(_out_shapes(grad_new.shape[1], down.shape[0], controller_heads.shape[0], style.shape[1],
                                  slots is not None))
    return (torch.empty_like(attn, memory_format=torch.contiguous_format), torch.empty_like(style),
            grad_new.new_empty(size), _weights_gradient(weights, style))


def _out_setup_context(ctx, inputs, output):
    attn, hidden, style, *parameters, eps, scale, slots, block_pairs, weights = inputs
    # The residual branch does not read hidden.
    ctx.save_for_backward(attn, style, *parameters, slots, block_pairs, weights)
    ctx.eps, ctx.scale = eps, scale


def _out_backward(ctx, grad_new):
    attn, style, *parameters, slots, block_pairs, weights = ctx.saved_tensors
    grad_attn, grad_style, flat, grad_weights = ouroboros_out_backward(
        attn, style, *parameters, grad_new, ctx.eps, ctx.scale, slots, block_pairs, weights)
    down, controller_heads = parameters[2], parameters[4]
    grad_weight, grad_down, grad_up, grad_controller_heads, grad_bias, grad_norm_weight, grad_norm_bias = _split(
        flat, _out_shapes(grad_new.shape[1], down.shape[0], controller_heads.shape[0], style.shape[1],
                          slots is not None))
    # The residual passes grad_new to hidden unchanged.
    return (grad_attn, grad_new, grad_style, grad_weight, grad_bias, grad_down, grad_up, grad_controller_heads,
            grad_norm_weight, grad_norm_bias, None, None, None, None, None if weights is None else grad_weights)


ouroboros_out.register_autograd(_out_backward, setup_context=_out_setup_context)


def _mlp_shapes(width: int, inner: int, columns: int, rank: int, style: int,
                experts: bool, xielu: bool) -> list[tuple[int, ...]]:
    """LN_2, c_fc (W, A, B, H, bias), then c_proj (W, A, B, H, bias), the output norm and the xIELU alphas."""
    return ([(width,), (width,)] + _target_shapes(width, inner, columns, rank, style, experts) + [(inner,)]
            + _target_shapes(inner, width, columns, rank, style, experts) + [(width,), (width,), (width,)]
            + [(2,)] * xielu)


@torch.library.custom_op("recursion_comparison::ouroboros_mlp_saving", mutates_args=())
def ouroboros_mlp_saving(hidden: torch.Tensor, style: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor,
                         fc_weight: torch.Tensor, fc_bias: torch.Tensor, fc_down: torch.Tensor, fc_up: torch.Tensor,
                         fc_heads: torch.Tensor, proj_weight: torch.Tensor, proj_bias: torch.Tensor,
                         proj_down: torch.Tensor, proj_up: torch.Tensor, proj_heads: torch.Tensor,
                         norm_weight: torch.Tensor, norm_bias: torch.Tensor, eps: float, norm_eps: float,
                         scale: float, slots: torch.Tensor | None = None, block_pairs: torch.Tensor | None = None,
                         weights: torch.Tensor | None = None, alphas: torch.Tensor | None = None
                         ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ouroboros_mlp, and the c_fc output (M, F) and the c_proj output (M, C) that its backward reads."""
    _check_inputs("mlp", [hidden, style], [fc_weight, proj_weight])
    rows, width = hidden.shape
    rank = fc_heads.shape[0]
    slot_rows, pairs, pair_weights, top_k, expert_count, blocks = _grouping(
        "mlp", slots, block_pairs, weights, rows, fc_down.shape[0], rank, style)
    _check_up("mlp", [fc_up, proj_up], [fc_weight.shape[0], width], fc_down.shape[0], slots)
    new, projected = torch.empty_like(hidden), torch.empty_like(hidden)
    pre = hidden.new_empty(rows, fc_weight.shape[0])
    setting = config(hidden, "mlp", "forward", slots)
    block_m, warps = _block_size(setting, slots), setting[1]
    grid = triton.cdiv(rows, block_m) if slots is None else blocks
    _mlp_forward_kernel[(grid,)](
        hidden.contiguous(), style.contiguous(), ln_weight, ln_bias, fc_weight.contiguous(), fc_bias,
        fc_down.contiguous(), fc_up.contiguous(), fc_heads.contiguous(), proj_weight.contiguous(), proj_bias,
        proj_down.contiguous(), proj_up.contiguous(), proj_heads.contiguous(), slot_rows, pairs, pair_weights,
        norm_weight, norm_bias, new, pre, projected, norm_bias if alphas is None else alphas, rows, eps, norm_eps,
        scale, C=width, F=fc_weight.shape[0], R=rank, S=style.shape[1], K=top_k, E=expert_count,
        XIELU=alphas is not None, BLOCK_M=block_m, num_warps=warps, num_stages=STAGES)
    return new, pre, projected


@ouroboros_mlp_saving.register_fake
def _(hidden, style, ln_weight, ln_bias, fc_weight, fc_bias, fc_down, fc_up, fc_heads, proj_weight, proj_bias,
      proj_down, proj_up, proj_heads, norm_weight, norm_bias, eps, norm_eps, scale, slots=None, block_pairs=None,
      weights=None, alphas=None):
    return torch.empty_like(hidden), hidden.new_empty(hidden.shape[0], fc_weight.shape[0]), torch.empty_like(hidden)


def ouroboros_mlp(hidden: torch.Tensor, style: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor,
                  fc_weight: torch.Tensor, fc_bias: torch.Tensor, fc_down: torch.Tensor, fc_up: torch.Tensor,
                  fc_heads: torch.Tensor, proj_weight: torch.Tensor, proj_bias: torch.Tensor, proj_down: torch.Tensor,
                  proj_up: torch.Tensor, proj_heads: torch.Tensor, norm_weight: torch.Tensor, norm_bias: torch.Tensor,
                  eps: float, norm_eps: float, scale: float, slots: torch.Tensor | None = None,
                  block_pairs: torch.Tensor | None = None, weights: torch.Tensor | None = None,
                  alphas: torch.Tensor | None = None) -> torch.Tensor:
    """hidden + N(changed MLP(LN_2(hidden))); eps is LN_2's, norm_eps the output LayerNorm's. The activation is xIELU
    with alphas (alpha_p, alpha_n), else gelu_new."""
    return ouroboros_mlp_saving(hidden, style, ln_weight, ln_bias, fc_weight, fc_bias, fc_down, fc_up, fc_heads,
                                proj_weight, proj_bias, proj_down, proj_up, proj_heads, norm_weight, norm_bias, eps,
                                norm_eps, scale, slots, block_pairs, weights, alphas)[0]


@torch.library.custom_op("recursion_comparison::ouroboros_mlp_backward", mutates_args=())
def ouroboros_mlp_backward(hidden: torch.Tensor, style: torch.Tensor, ln_weight: torch.Tensor, ln_bias: torch.Tensor,
                           fc_weight: torch.Tensor, fc_bias: torch.Tensor, fc_down: torch.Tensor,
                           fc_up: torch.Tensor, fc_heads: torch.Tensor, proj_weight: torch.Tensor,
                           proj_bias: torch.Tensor, proj_down: torch.Tensor, proj_up: torch.Tensor,
                           proj_heads: torch.Tensor, norm_weight: torch.Tensor, norm_bias: torch.Tensor,
                           pre: torch.Tensor, projected: torch.Tensor, grad_new: torch.Tensor, eps: float,
                           norm_eps: float, scale: float, slots: torch.Tensor | None = None,
                           block_pairs: torch.Tensor | None = None, weights: torch.Tensor | None = None,
                           alphas: torch.Tensor | None = None
                           ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of hidden, style and the expert weights, and of the parameters as one flat vector in _mlp_shapes
    order."""
    rows, width = hidden.shape
    inner, rank, style_dim, columns = fc_weight.shape[0], fc_heads.shape[0], style.shape[1], fc_down.shape[0]
    slot_rows, pairs, pair_weights, top_k, expert_count, blocks = _grouping(
        "mlp", slots, block_pairs, weights, rows, columns, rank, style)
    shapes = _mlp_shapes(width, inner, columns, rank, style_dim, slots is not None, alphas is not None)
    # The first 7 shapes (LN_2 and c_fc) come from the fc kernel, the others from the proj kernel.
    fc_size, proj_size = _flat_size(shapes[:7]), _flat_size(shapes[7:])
    grad_pre = hidden.new_empty(rows, inner)
    grad_hidden, grad_style = torch.empty_like(hidden), torch.empty_like(style)
    grad_weights = _weights_gradient(weights, hidden)
    style, grad_new = style.contiguous(), grad_new.contiguous()
    grad_weights_argument = grad_weights if weights is not None else grad_style
    # Two kernels, joined by grad_pre: one kernel needs more registers than a thread has.
    setting = config(hidden, "mlp", "backward", slots)
    block_m, warps = _block_size(setting, slots), setting[1]
    programs = _programs(rows if slots is None else blocks * block_m, block_m, setting[2])
    proj_partial = _partial(hidden, programs, proj_size, slots)
    _mlp_proj_backward_kernel[(programs,)](
        pre.contiguous(), projected.contiguous(), style, proj_weight.contiguous(), proj_down.contiguous(),
        proj_up.contiguous(), proj_heads.contiguous(), slot_rows, pairs, pair_weights, norm_weight, norm_bias,
        norm_bias if alphas is None else alphas, grad_new, grad_pre, grad_style, grad_weights_argument, proj_partial,
        rows, blocks, norm_eps, scale, C=width, F=inner, R=rank, S=style_dim, P=proj_size, K=top_k, E=expert_count,
        XIELU=alphas is not None, BLOCK_M=block_m, num_warps=warps, num_stages=STAGES)
    setting = config(hidden, "mlp", "backward_fc", slots)
    block_m, warps = _block_size(setting, slots), setting[1]
    programs = _programs(rows if slots is None else blocks * block_m, block_m, setting[2])
    fc_partial = _partial(hidden, programs, fc_size, slots)
    _mlp_fc_backward_kernel[(programs,)](
        hidden.contiguous(), style, ln_weight, ln_bias, fc_weight.contiguous(), fc_down.contiguous(),
        fc_up.contiguous(), fc_heads.contiguous(), slot_rows, pairs, pair_weights, grad_new, grad_pre, grad_style,
        grad_weights_argument, grad_hidden, fc_partial, rows, blocks, eps, scale, C=width, F=inner, R=rank,
        S=style_dim, P=fc_size, K=top_k, E=expert_count, BLOCK_M=block_m, num_warps=warps, num_stages=STAGES)
    return grad_hidden, grad_style, torch.cat([fc_partial.sum(0), proj_partial.sum(0)]), grad_weights


@ouroboros_mlp_backward.register_fake
def _(hidden, style, ln_weight, ln_bias, fc_weight, fc_bias, fc_down, fc_up, fc_heads, proj_weight, proj_bias,
      proj_down, proj_up, proj_heads, norm_weight, norm_bias, pre, projected, grad_new, eps, norm_eps, scale,
      slots=None, block_pairs=None, weights=None, alphas=None):
    size = _flat_size(_mlp_shapes(hidden.shape[1], fc_weight.shape[0], fc_down.shape[0], fc_heads.shape[0],
                                  style.shape[1], slots is not None, alphas is not None))
    return (torch.empty_like(hidden), torch.empty_like(style), hidden.new_empty(size),
            _weights_gradient(weights, hidden))


def _mlp_setup_context(ctx, inputs, output):
    *tensors, eps, norm_eps, scale, slots, block_pairs, weights, alphas = inputs
    _, pre, projected = output
    ctx.save_for_backward(*tensors, pre, projected, slots, block_pairs, weights, alphas)
    ctx.eps, ctx.norm_eps, ctx.scale = eps, norm_eps, scale


def _mlp_backward(ctx, grad_new, grad_pre, grad_projected):
    """Ignores the gradients of pre and projected: no loss reads these saved values."""
    hidden, style, *parameters, pre, projected, slots, block_pairs, weights, alphas = ctx.saved_tensors
    grad_hidden, grad_style, flat, grad_weights = ouroboros_mlp_backward(
        hidden, style, *parameters, pre, projected, grad_new, ctx.eps, ctx.norm_eps, ctx.scale, slots, block_pairs,
        weights, alphas)
    fc_weight, fc_down, fc_heads = parameters[2], parameters[4], parameters[6]
    (grad_ln_weight, grad_ln_bias, grad_fc_weight, grad_fc_down, grad_fc_up, grad_fc_heads, grad_fc_bias,
     grad_proj_weight, grad_proj_down, grad_proj_up, grad_proj_heads, grad_proj_bias, grad_norm_weight,
     grad_norm_bias, *grad_alphas) = _split(flat, _mlp_shapes(
         hidden.shape[1], fc_weight.shape[0], fc_down.shape[0], fc_heads.shape[0], style.shape[1], slots is not None,
         alphas is not None))
    return (grad_hidden, grad_style, grad_ln_weight, grad_ln_bias, grad_fc_weight, grad_fc_bias, grad_fc_down,
            grad_fc_up, grad_fc_heads, grad_proj_weight, grad_proj_bias, grad_proj_down, grad_proj_up,
            grad_proj_heads, grad_norm_weight, grad_norm_bias, None, None, None, None, None,
            None if weights is None else grad_weights, grad_alphas[0] if len(grad_alphas) > 0 else None)


ouroboros_mlp_saving.register_autograd(_mlp_backward, setup_context=_mlp_setup_context)


def _style_shapes(width: int, style: int) -> list[tuple[int, ...]]:
    return [(2 * style, width), (2 * style,), (2 * style, 2 * style), (2 * style,), (style, 2 * style), (style,)]


@torch.library.custom_op("recursion_comparison::ouroboros_style_saving", mutates_args=())
def ouroboros_style_saving(pooled: torch.Tensor, proj_weight: torch.Tensor, proj_bias: torch.Tensor,
                           hidden_weight: torch.Tensor, step_term: torch.Tensor, out_weight: torch.Tensor,
                           out_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """ouroboros_style, and the pre-activations (M, 2s), (M, 2s), (M, s) that its backward reads."""
    _check_inputs("style", [pooled], [proj_weight, hidden_weight, out_weight])
    rows, width = pooled.shape
    style_dim, hidden_dim = out_weight.shape
    style, pre_style = pooled.new_empty(rows, style_dim), pooled.new_empty(rows, style_dim)
    pre_projected, pre_hidden = pooled.new_empty(rows, hidden_dim), pooled.new_empty(rows, hidden_dim)
    block_m, warps = config(pooled, "style", "forward")
    _style_forward_kernel[(triton.cdiv(rows, block_m),)](
        pooled.contiguous(), proj_weight.contiguous(), proj_bias, hidden_weight.contiguous(), step_term,
        out_weight.contiguous(), out_bias, style, pre_projected, pre_hidden, pre_style, rows, C=width, S=style_dim,
        S2=hidden_dim, BLOCK_M=block_m, num_warps=warps, num_stages=STAGES)
    return style, pre_projected, pre_hidden, pre_style


@ouroboros_style_saving.register_fake
def _(pooled, proj_weight, proj_bias, hidden_weight, step_term, out_weight, out_bias):
    rows, (style_dim, hidden_dim) = pooled.shape[0], out_weight.shape
    return (pooled.new_empty(rows, style_dim), pooled.new_empty(rows, hidden_dim), pooled.new_empty(rows, hidden_dim),
            pooled.new_empty(rows, style_dim))


def ouroboros_style(pooled: torch.Tensor, proj_weight: torch.Tensor, proj_bias: torch.Tensor,
                    hidden_weight: torch.Tensor, step_term: torch.Tensor, out_weight: torch.Tensor,
                    out_bias: torch.Tensor) -> torch.Tensor:
    """Style (M, s); hidden_weight is W_1a (2s, 2s), the columns of W_1 on Proj; step_term (2s,) = W_1b e_t + b_1."""
    return ouroboros_style_saving(pooled, proj_weight, proj_bias, hidden_weight, step_term, out_weight, out_bias)[0]


@torch.library.custom_op("recursion_comparison::ouroboros_style_backward", mutates_args=())
def ouroboros_style_backward(pooled: torch.Tensor, proj_weight: torch.Tensor, proj_bias: torch.Tensor,
                             hidden_weight: torch.Tensor, step_term: torch.Tensor, out_weight: torch.Tensor,
                             out_bias: torch.Tensor, pre_projected: torch.Tensor, pre_hidden: torch.Tensor,
                             pre_style: torch.Tensor, grad_style: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradient of pooled, and of the parameters as one flat vector in _style_shapes order."""
    rows, width = pooled.shape
    style_dim = out_weight.shape[0]
    size = _flat_size(_style_shapes(width, style_dim))
    block_m, warps, limit = config(pooled, "style", "backward")
    programs = _programs(rows, block_m, limit)
    grad_pooled = torch.empty_like(pooled)
    partial = pooled.new_empty(programs, size)
    _style_backward_kernel[(programs,)](
        pooled.contiguous(), pre_projected.contiguous(), pre_hidden.contiguous(), pre_style.contiguous(),
        proj_weight.contiguous(), hidden_weight.contiguous(), out_weight.contiguous(), grad_style.contiguous(),
        grad_pooled, partial, rows, C=width, S=style_dim, S2=2 * style_dim, P=size, BLOCK_M=block_m, num_warps=warps,
        num_stages=STAGES)
    return grad_pooled, partial.sum(0)


@ouroboros_style_backward.register_fake
def _(pooled, proj_weight, proj_bias, hidden_weight, step_term, out_weight, out_bias, pre_projected, pre_hidden,
      pre_style, grad_style):
    size = _flat_size(_style_shapes(pooled.shape[1], out_weight.shape[0]))
    return torch.empty_like(pooled), pooled.new_empty(size)


def _style_setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs, *output[1:])


def _style_backward(ctx, grad_style, grad_pre_projected, grad_pre_hidden, grad_pre_style):
    """Ignores the gradients of the pre-activations: no loss reads these saved values."""
    pooled, *parameters, pre_projected, pre_hidden, pre_style = ctx.saved_tensors
    grad_pooled, flat = ouroboros_style_backward(pooled, *parameters, pre_projected, pre_hidden, pre_style,
                                                 grad_style)
    out_weight = parameters[4]
    return (grad_pooled, *_split(flat, _style_shapes(pooled.shape[1], out_weight.shape[0])))


ouroboros_style_saving.register_autograd(_style_backward, setup_context=_style_setup_context)


def _gate_shapes(width: int) -> list[tuple[int, ...]]:
    return [(width,), (width, 2 * width), (width,)]


@torch.library.custom_op("recursion_comparison::ouroboros_gate", mutates_args=())
def ouroboros_gate(output: torch.Tensor, state: torch.Tensor, gamma: torch.Tensor, weight: torch.Tensor,
                   bias: torch.Tensor, eps: float) -> torch.Tensor:
    """g n + (1 - g) state for output and state (M, C), gamma (C,), W_g (C, 2C), b_g (C,)."""
    _check_inputs("gate", [output, state], [weight[:, :output.shape[1]]])
    rows, width = output.shape
    new = torch.empty_like(state)
    block_m, warps = config(output, "gate", "forward")
    _gate_forward_kernel[(triton.cdiv(rows, block_m),)](
        output.contiguous(), state.contiguous(), gamma, weight.contiguous(), bias, new, rows, eps, C=width,
        BLOCK_M=block_m, num_warps=warps, num_stages=STAGES)
    return new


@ouroboros_gate.register_fake
def _(output, state, gamma, weight, bias, eps):
    return torch.empty_like(state)


@torch.library.custom_op("recursion_comparison::ouroboros_gate_backward", mutates_args=())
def ouroboros_gate_backward(output: torch.Tensor, state: torch.Tensor, gamma: torch.Tensor, weight: torch.Tensor,
                            bias: torch.Tensor, grad_new: torch.Tensor,
                            eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of output and state, and of gamma, W_g and b_g as one flat vector in _gate_shapes order."""
    rows, width = output.shape
    size = _flat_size(_gate_shapes(width))
    block_m, warps, limit = config(output, "gate", "backward")
    programs = _programs(rows, block_m, limit)
    grad_output, grad_state = torch.empty_like(output), torch.empty_like(state)
    partial = output.new_empty(programs, size)
    _gate_backward_kernel[(programs,)](
        output.contiguous(), state.contiguous(), gamma, weight.contiguous(), bias, grad_new.contiguous(), grad_output,
        grad_state, partial, rows, eps, C=width, P=size, BLOCK_M=block_m, num_warps=warps, num_stages=STAGES)
    return grad_output, grad_state, partial.sum(0)


@ouroboros_gate_backward.register_fake
def _(output, state, gamma, weight, bias, grad_new, eps):
    size = _flat_size(_gate_shapes(output.shape[1]))
    return torch.empty_like(output), torch.empty_like(state), output.new_empty(size)


def _gate_setup_context(ctx, inputs, output):
    *tensors, eps = inputs
    ctx.save_for_backward(*tensors)
    ctx.eps = eps


def _gate_backward(ctx, grad_new):
    output, *other_inputs = ctx.saved_tensors
    grad_output, grad_state, flat = ouroboros_gate_backward(output, *other_inputs, grad_new, ctx.eps)
    return (grad_output, grad_state, *_split(flat, _gate_shapes(output.shape[1])), None)


ouroboros_gate.register_autograd(_gate_backward, setup_context=_gate_setup_context)
