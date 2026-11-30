"""LOOM's MoE MLP (train.RoutedExperts) as Triton kernels: the router (loom_route) and the experts (loom_experts).

The router takes the TOP_K experts with the largest sigmoid(x R^T) + b (a tie picks the lower index), weighted by their
scores over the sum. Each token has SLOTS expert slots (routed and shared), sorted by expert; program (e, s) loads the
weights of expert e once and runs every SPLITS-th block of its slots. No atomics, so the result is deterministic. The
dense form (every expert on every token, check.StockRoutedExperts) does experts / slots times the matmul work.

DEFAULT launch settings: the fastest of BLOCK_M 16-128, 1/2/4 warps and 16-256 splits (240-960 programs) on an RTX 5080
Laptop GPU at 81,920 tokens.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from triton_kernels.common import INTERPRET, device_capability, gelu_and_grad, is_power_of_two, mm, sigmoid_pair

# experts: (BLOCK_M, warps, SPLITS); route: (BLOCK_M, warps, unused); route_backward: (BLOCK_M, warps, programs).
DEFAULT = {"forward": (128, 2, 256), "backward": (32, 1, 256), "route": (128, 4, 0), "route_backward": (32, 1, 480)}
CONFIGS: dict[tuple[int, int], dict[str, tuple[int, int, int]]] = {}
# Floor of the sum of the chosen scores that divides the routing weights.
SCORE_SUM_FLOOR = tl.constexpr(1e-9)


def config(tensor: torch.Tensor, direction: str) -> tuple[int, int, int]:
    if not tensor.is_cuda:
        return DEFAULT[direction]
    return CONFIGS.get(device_capability(tensor.device.index), DEFAULT)[direction]


@triton.jit
def _expert_weights(fc_weight_ptr, fc_bias_ptr, proj_weight_ptr, proj_bias_ptr, expert, C: tl.constexpr,
                    W: tl.constexpr, WP: tl.constexpr, EW: tl.constexpr):
    """c_fc W^T (C, WP) and b (WP,), c_proj W^T (WP, C) and b (C,) of one expert; hidden units W to WP - 1 are 0."""
    columns = tl.arange(0, C)
    hidden_columns = tl.arange(0, WP)
    real = hidden_columns < W
    fc_weight_t = tl.load(fc_weight_ptr + (expert * W + hidden_columns[None, :]) * C + columns[:, None],
                          mask=real[None, :], other=0.0)
    fc_bias = tl.load(fc_bias_ptr + expert * W + hidden_columns, mask=real, other=0.0)
    proj_weight_t = tl.load(proj_weight_ptr + columns[None, :] * EW + expert * W + hidden_columns[:, None],
                            mask=real[:, None], other=0.0)
    proj_bias = tl.load(proj_bias_ptr + expert * C + columns)
    return fc_weight_t, fc_bias, proj_weight_t, proj_bias


@triton.jit
def _slot_rows(order_ptr, offsets_ptr, counts_ptr, expert, block, BLOCK_M: tl.constexpr):
    """The slot indices of one block of an expert's sorted slots, and their mask."""
    start = tl.load(offsets_ptr + expert)
    count = tl.load(counts_ptr + expert)
    index = block * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = index < count
    return tl.load(order_ptr + start + index, mask=mask, other=0), mask


@triton.jit
def _forward_kernel(tokens_ptr, order_ptr, offsets_ptr, counts_ptr, weight_ptr, fc_weight_ptr, fc_bias_ptr,
                    proj_weight_ptr, proj_bias_ptr, out_ptr, SLOTS: tl.constexpr, C: tl.constexpr, W: tl.constexpr,
                    WP: tl.constexpr, EW: tl.constexpr, BLOCK_M: tl.constexpr):
    expert = tl.program_id(0)
    fc_weight_t, fc_bias, proj_weight_t, proj_bias = _expert_weights(fc_weight_ptr, fc_bias_ptr, proj_weight_ptr,
                                                                     proj_bias_ptr, expert, C, W, WP, EW)
    blocks = tl.cdiv(tl.load(counts_ptr + expert), BLOCK_M)
    columns = tl.arange(0, C)
    for block in range(tl.program_id(1), blocks, tl.num_programs(1)):
        slot, mask = _slot_rows(order_ptr, offsets_ptr, counts_ptr, expert, block, BLOCK_M)
        token_index = slot // SLOTS
        tokens = tl.load(tokens_ptr + token_index[:, None] * C + columns[None, :], mask=mask[:, None], other=0.0)
        hidden, _ = gelu_and_grad(mm(tokens, fc_weight_t) + fc_bias[None, :])
        output = mm(hidden, proj_weight_t) + proj_bias[None, :]
        weight = tl.load(weight_ptr + slot, mask=mask, other=0.0)
        tl.store(out_ptr + slot[:, None] * C + columns[None, :], output * weight[:, None], mask=mask[:, None])


@triton.jit
def _backward_kernel(tokens_ptr, order_ptr, offsets_ptr, counts_ptr, weight_ptr, fc_weight_ptr, fc_bias_ptr,
                     proj_weight_ptr, proj_bias_ptr, grad_out_ptr, grad_tokens_ptr, grad_weight_ptr, partial_ptr,
                     SLOTS: tl.constexpr, C: tl.constexpr, W: tl.constexpr, WP: tl.constexpr, EW: tl.constexpr,
                     P: tl.constexpr, BLOCK_M: tl.constexpr):
    expert = tl.program_id(0)
    split = tl.program_id(1)
    fc_weight_t, fc_bias, proj_weight_t, proj_bias = _expert_weights(fc_weight_ptr, fc_bias_ptr, proj_weight_ptr,
                                                                     proj_bias_ptr, expert, C, W, WP, EW)
    acc_fc_weight = tl.zeros((WP, C), tl.float32)
    acc_fc_bias = tl.zeros((WP,), tl.float32)
    acc_proj_weight = tl.zeros((C, WP), tl.float32)
    acc_proj_bias = tl.zeros((C,), tl.float32)
    blocks = tl.cdiv(tl.load(counts_ptr + expert), BLOCK_M)
    columns = tl.arange(0, C)
    for block in range(split, blocks, tl.num_programs(1)):
        slot, mask = _slot_rows(order_ptr, offsets_ptr, counts_ptr, expert, block, BLOCK_M)
        token_index = slot // SLOTS
        tokens = tl.load(tokens_ptr + token_index[:, None] * C + columns[None, :], mask=mask[:, None], other=0.0)
        hidden, gelu_grad = gelu_and_grad(mm(tokens, fc_weight_t) + fc_bias[None, :])
        output = mm(hidden, proj_weight_t) + proj_bias[None, :]
        weight = tl.load(weight_ptr + slot, mask=mask, other=0.0)
        grad = tl.load(grad_out_ptr + token_index[:, None] * C + columns[None, :], mask=mask[:, None], other=0.0)
        tl.store(grad_weight_ptr + slot, tl.sum(grad * output, 1), mask=mask)
        grad_output = grad * weight[:, None]
        acc_proj_weight += mm(tl.trans(grad_output), hidden)
        acc_proj_bias += tl.sum(grad_output, 0)
        grad_pre = mm(grad_output, tl.trans(proj_weight_t)) * gelu_grad
        acc_fc_weight += mm(tl.trans(grad_pre), tokens)
        acc_fc_bias += tl.sum(grad_pre, 0)
        tl.store(grad_tokens_ptr + slot[:, None] * C + columns[None, :], mm(grad_pre, tl.trans(fc_weight_t)),
                 mask=mask[:, None])
    base = partial_ptr + (expert * tl.num_programs(1) + split) * P
    hidden_columns = tl.arange(0, WP)
    real = hidden_columns < W
    tl.store(base + hidden_columns[:, None] * C + columns[None, :], acc_fc_weight, mask=real[:, None])
    tl.store(base + W * C + hidden_columns, acc_fc_bias, mask=real)
    tl.store(base + W * C + W + columns[:, None] * W + hidden_columns[None, :], acc_proj_weight, mask=real[None, :])
    tl.store(base + 2 * W * C + W + columns, acc_proj_bias)


@triton.jit
def _route_scores(tokens, router_ptr, E: tl.constexpr, EP: tl.constexpr, C: tl.constexpr):
    """sigmoid(x R^T) and sigmoid(-x R^T) over EP >= E columns; the padding columns have router rows 0."""
    expert_ids = tl.arange(0, EP)
    columns = tl.arange(0, C)
    router_t = tl.load(router_ptr + expert_ids[None, :] * C + columns[:, None], mask=expert_ids[None, :] < E,
                       other=0.0)
    return sigmoid_pair(mm(tokens, router_t))


@triton.jit
def _take_best(candidates, expert_ids):
    """The row argmax of candidates, its one-hot mask, and candidates with it removed."""
    best = tl.argmax(candidates, 1)
    hit = expert_ids[None, :] == best[:, None]
    return best, hit, tl.where(hit, float("-inf"), candidates)


@triton.jit
def _route_forward_kernel(tokens_ptr, router_ptr, bias_ptr, expert_ptr, weight_ptr, count_ptr, M, E: tl.constexpr,
                          EP: tl.constexpr, C: tl.constexpr, TOP_K: tl.constexpr, BLOCK_M: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < M
    columns = tl.arange(0, C)
    expert_ids = tl.arange(0, EP)
    tokens = tl.load(tokens_ptr + rows[:, None] * C + columns[None, :], mask=row_mask[:, None], other=0.0)
    scores, _ = _route_scores(tokens, router_ptr, E, EP, C)
    bias = tl.load(bias_ptr + expert_ids, mask=expert_ids < E, other=0.0)
    all_candidates = tl.where(expert_ids[None, :] < E, scores + bias[None, :], float("-inf"))
    candidates = all_candidates
    chosen = tl.zeros((BLOCK_M, EP), tl.int1)
    total = tl.zeros((BLOCK_M,), tl.float32)
    for choice in tl.static_range(TOP_K):
        best, hit, candidates = _take_best(candidates, expert_ids)
        chosen = chosen | hit
        tl.store(expert_ptr + rows * TOP_K + choice, best.to(tl.int32), mask=row_mask)
        total += tl.sum(tl.where(hit, scores, 0.0), 1)
    total = tl.maximum(total, SCORE_SUM_FLOOR)
    # A second pass in the same order gives each slot its own score over the total.
    candidates = all_candidates
    for choice in tl.static_range(TOP_K):
        _, hit, candidates = _take_best(candidates, expert_ids)
        tl.store(weight_ptr + rows * TOP_K + choice, tl.sum(tl.where(hit, scores, 0.0), 1) / total, mask=row_mask)
    counts = tl.sum(tl.where(chosen & row_mask[:, None], 1.0, 0.0), 0)
    tl.store(count_ptr + tl.program_id(0) * EP + expert_ids, counts)


@triton.jit
def _route_backward_kernel(tokens_ptr, router_ptr, expert_ptr, grad_weight_ptr, grad_tokens_ptr, partial_ptr, M,
                           E: tl.constexpr, EP: tl.constexpr, C: tl.constexpr, TOP_K: tl.constexpr,
                           BLOCK_M: tl.constexpr):
    """w_k = s_k / S', S' = max(S, 1e-9), S = sum of chosen s: ds_k = g_k / S' - [S > 1e-9] sum_j g_j s_j / S'^2."""
    program = tl.program_id(0)
    columns = tl.arange(0, C)
    expert_ids = tl.arange(0, EP)
    router = tl.load(router_ptr + expert_ids[:, None] * C + columns[None, :], mask=expert_ids[:, None] < E, other=0.0)
    acc = tl.zeros((EP, C), tl.float32)
    for block in range(program, tl.cdiv(M, BLOCK_M), tl.num_programs(0)):
        rows = block * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = rows < M
        tokens = tl.load(tokens_ptr + rows[:, None] * C + columns[None, :], mask=row_mask[:, None], other=0.0)
        scores, complement = _route_scores(tokens, router_ptr, E, EP, C)
        total = tl.zeros((BLOCK_M,), tl.float32)
        weighted = tl.zeros((BLOCK_M,), tl.float32)
        grad_scores = tl.zeros((BLOCK_M, EP), tl.float32)
        chosen = tl.zeros((BLOCK_M, EP), tl.int1)
        for choice in tl.static_range(TOP_K):
            expert = tl.load(expert_ptr + rows * TOP_K + choice, mask=row_mask, other=0)
            grad = tl.load(grad_weight_ptr + rows * TOP_K + choice, mask=row_mask, other=0.0)
            hit = expert_ids[None, :] == expert[:, None]
            chosen = chosen | hit
            score = tl.sum(tl.where(hit, scores, 0.0), 1)
            total += score
            weighted += grad * score
            grad_scores += tl.where(hit, grad[:, None], 0.0)
        clamped = tl.maximum(total, SCORE_SUM_FLOOR)
        shift = tl.where(total > SCORE_SUM_FLOOR, weighted / (clamped * clamped), 0.0)
        grad_logits = tl.where(chosen & row_mask[:, None],
                               (grad_scores / clamped[:, None] - shift[:, None]) * scores * complement, 0.0)
        tl.store(grad_tokens_ptr + rows[:, None] * C + columns[None, :], mm(grad_logits, router),
                 mask=row_mask[:, None])
        acc += mm(tl.trans(grad_logits), tokens)
    tl.store(partial_ptr + program * EP * C + expert_ids[:, None] * C + columns[None, :], acc)


def _expert_padding(experts: int) -> int:
    return max(16, triton.next_power_of_2(experts))


def _dot_width(expert_width: int) -> int:
    """The expert width padded to the tl.dot minimum; the zero hidden units add nothing to outputs or gradients."""
    return max(16, expert_width)


def _check_fp32(name: str, tensors: tuple[torch.Tensor, ...]) -> None:
    for tensor in tensors:
        if tensor.dtype != torch.float32 or not (tensor.is_cuda or INTERPRET):
            raise ValueError(f"the LOOM {name} kernels take fp32 CUDA tensors")


def _check_experts(tokens: torch.Tensor, slot_expert: torch.Tensor, slot_weight: torch.Tensor, fc_weight: torch.Tensor,
                   fc_bias: torch.Tensor, proj_weight: torch.Tensor, proj_bias: torch.Tensor) -> None:
    _check_fp32("expert", (tokens, slot_weight, fc_weight, fc_bias, proj_weight, proj_bias))
    experts, width = proj_bias.shape
    expert_width = fc_weight.shape[0] // experts
    if not (is_power_of_two(width) and is_power_of_two(expert_width)):
        raise ValueError(f"LOOM experts: width {width} and expert width {expert_width} must be powers of 2")
    if slot_expert.shape != slot_weight.shape or tokens.shape[0] != slot_expert.shape[0]:
        raise ValueError(f"LOOM experts: slot shapes {tuple(slot_expert.shape)} / {tuple(slot_weight.shape)} for "
                         f"{tokens.shape[0]} tokens")


def _sort_slots(slot_expert: torch.Tensor, experts: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The slot indices sorted stably by expert, and each expert's start and number of slots."""
    sorted_keys, order = torch.sort(slot_expert.reshape(-1), stable=True)
    # Binary search in the sorted keys, not a scatter-add of 655k ones into 32 bins (0.18 ms of atomics per call).
    bounds = torch.searchsorted(sorted_keys, torch.arange(experts + 1, dtype=sorted_keys.dtype,
                                                          device=sorted_keys.device))
    return order.to(torch.int32), bounds[:-1].to(torch.int32), (bounds[1:] - bounds[:-1]).to(torch.int32)


def _expert_flat_size(width: int, expert_width: int) -> int:
    return 2 * expert_width * width + expert_width + width


@torch.library.custom_op("recursion_comparison::loom_route", mutates_args=())
def loom_route(tokens: torch.Tensor, router: torch.Tensor, bias: torch.Tensor,
               top_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each token's top_k experts (M, top_k) int32 and weights (M, top_k), and the tokens per expert (E,) as float."""
    _check_fp32("router", (tokens, router, bias))
    rows, width = tokens.shape
    experts = router.shape[0]
    padded = _expert_padding(experts)
    if not is_power_of_two(width) or top_k > experts:
        raise ValueError(f"LOOM router: width {width} must be a power of 2 and top_k {top_k} <= {experts}")
    block_m, warps, _ = config(tokens, "route")
    programs = triton.cdiv(rows, block_m)
    chosen = tokens.new_empty(rows, top_k, dtype=torch.int32)
    weights = tokens.new_empty(rows, top_k)
    counts = tokens.new_empty(programs, padded)
    _route_forward_kernel[(programs,)](tokens.contiguous(), router.contiguous(), bias.contiguous(), chosen, weights,
                                       counts, rows, E=experts, EP=padded, C=width, TOP_K=top_k, BLOCK_M=block_m,
                                       num_warps=warps, num_stages=1)
    return chosen, weights, counts.sum(0)[:experts]


@loom_route.register_fake
def _(tokens, router, bias, top_k):
    return (tokens.new_empty(tokens.shape[0], top_k, dtype=torch.int32), tokens.new_empty(tokens.shape[0], top_k),
            tokens.new_empty(router.shape[0]))


@torch.library.custom_op("recursion_comparison::loom_route_backward", mutates_args=())
def loom_route_backward(tokens: torch.Tensor, router: torch.Tensor, chosen: torch.Tensor,
                        grad_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of tokens and of the router."""
    rows, width = tokens.shape
    experts, top_k = router.shape[0], chosen.shape[1]
    padded = _expert_padding(experts)
    block_m, warps, limit = config(tokens, "route_backward")
    programs = max(1, min(limit, triton.cdiv(rows, block_m)))
    grad_tokens = torch.empty_like(tokens)
    partial = tokens.new_empty(programs, padded, width)
    _route_backward_kernel[(programs,)](tokens.contiguous(), router.contiguous(), chosen, grad_weights.contiguous(),
                                        grad_tokens, partial, rows, E=experts, EP=padded, C=width, TOP_K=top_k,
                                        BLOCK_M=block_m, num_warps=warps, num_stages=1)
    return grad_tokens, partial.sum(0)[:experts]


@loom_route_backward.register_fake
def _(tokens, router, chosen, grad_weights):
    return torch.empty_like(tokens), torch.empty_like(router)


def _route_setup_context(ctx, inputs, output):
    tokens, router, _, _ = inputs
    ctx.save_for_backward(tokens, router, output[0])


def _route_backward(ctx, grad_chosen, grad_weights, grad_counts):
    """The chosen experts and counts are integer-valued, and the bias only selects: none of them gets a gradient."""
    tokens, router, chosen = ctx.saved_tensors
    grad_tokens, grad_router = loom_route_backward(tokens, router, chosen, grad_weights)
    return grad_tokens, grad_router, None, None


loom_route.register_autograd(_route_backward, setup_context=_route_setup_context)


@torch.library.custom_op("recursion_comparison::loom_experts_saving", mutates_args=())
def loom_experts_saving(tokens: torch.Tensor, slot_expert: torch.Tensor, slot_weight: torch.Tensor,
                        fc_weight: torch.Tensor, fc_bias: torch.Tensor, proj_weight: torch.Tensor,
                        proj_bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """loom_experts, and the sorted slots (order, offsets, counts) that its backward reads."""
    _check_experts(tokens, slot_expert, slot_weight, fc_weight, fc_bias, proj_weight, proj_bias)
    rows, width = tokens.shape
    slots = slot_expert.shape[1]
    experts = proj_bias.shape[0]
    order, offsets, counts = _sort_slots(slot_expert, experts)
    # Each slot writes its own row and torch sums the rows of a token, so no atomics are needed.
    slot_out = tokens.new_empty(rows * slots, width)
    block_m, warps, splits = config(tokens, "forward")
    _forward_kernel[(experts, splits)](
        tokens.contiguous(), order, offsets, counts, slot_weight.contiguous(), fc_weight.contiguous(), fc_bias,
        proj_weight.contiguous(), proj_bias.contiguous(), slot_out, SLOTS=slots, C=width,
        W=fc_weight.shape[0] // experts, WP=_dot_width(fc_weight.shape[0] // experts), EW=fc_weight.shape[0],
        BLOCK_M=block_m, num_warps=warps, num_stages=1)
    return slot_out.view(rows, slots, width).sum(1), order, offsets, counts


@loom_experts_saving.register_fake
def _(tokens, slot_expert, slot_weight, fc_weight, fc_bias, proj_weight, proj_bias):
    experts = proj_bias.shape[0]
    return (torch.empty_like(tokens), slot_expert.new_empty(slot_expert.numel()), slot_expert.new_empty(experts),
            slot_expert.new_empty(experts))


def loom_experts(tokens: torch.Tensor, slot_expert: torch.Tensor, slot_weight: torch.Tensor, fc_weight: torch.Tensor,
                 fc_bias: torch.Tensor, proj_weight: torch.Tensor, proj_bias: torch.Tensor) -> torch.Tensor:
    """Sum over slots of slot_weight * expert(tokens); expert e owns c_fc rows and c_proj columns e*w to e*w + w - 1."""
    return loom_experts_saving(tokens, slot_expert, slot_weight, fc_weight, fc_bias, proj_weight, proj_bias)[0]


@torch.library.custom_op("recursion_comparison::loom_experts_backward", mutates_args=())
def loom_experts_backward(tokens: torch.Tensor, slot_expert: torch.Tensor, slot_weight: torch.Tensor,
                          fc_weight: torch.Tensor, fc_bias: torch.Tensor, proj_weight: torch.Tensor,
                          proj_bias: torch.Tensor, order: torch.Tensor, offsets: torch.Tensor, counts: torch.Tensor,
                          grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradients of tokens and slot_weight, and per expert (E, P): c_fc W (w, C), b (w,), c_proj W (C, w), b (C,)."""
    rows, width = tokens.shape
    slots = slot_expert.shape[1]
    experts = proj_bias.shape[0]
    expert_width = fc_weight.shape[0] // experts
    size = _expert_flat_size(width, expert_width)
    block_m, warps, splits = config(tokens, "backward")
    grad_tokens = tokens.new_empty(rows * slots, width)
    grad_weight = tokens.new_empty(rows * slots)
    partial = tokens.new_empty(experts, splits, size)
    _backward_kernel[(experts, splits)](
        tokens.contiguous(), order, offsets, counts, slot_weight.contiguous(), fc_weight.contiguous(), fc_bias,
        proj_weight.contiguous(), proj_bias.contiguous(), grad_out.contiguous(), grad_tokens, grad_weight, partial,
        SLOTS=slots, C=width, W=expert_width, WP=_dot_width(expert_width), EW=fc_weight.shape[0], P=size,
        BLOCK_M=block_m, num_warps=warps, num_stages=1)
    return grad_tokens.view(rows, slots, width).sum(1), grad_weight.view(rows, slots), partial.sum(1)


@loom_experts_backward.register_fake
def _(tokens, slot_expert, slot_weight, fc_weight, fc_bias, proj_weight, proj_bias, order, offsets, counts, grad_out):
    experts = proj_bias.shape[0]
    size = _expert_flat_size(tokens.shape[1], fc_weight.shape[0] // experts)
    return torch.empty_like(tokens), torch.empty_like(slot_weight), tokens.new_empty(experts, size)


def _setup_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs, *output[1:])


def _backward(ctx, grad_out, grad_order, grad_offsets, grad_counts):
    """order, offsets and counts are integer values saved for this backward; they have no gradient."""
    (tokens, slot_expert, slot_weight, fc_weight, fc_bias, proj_weight, proj_bias, order, offsets,
     counts) = ctx.saved_tensors
    grad_tokens, grad_weight, flat = loom_experts_backward(tokens, slot_expert, slot_weight, fc_weight, fc_bias,
                                                           proj_weight, proj_bias, order, offsets, counts, grad_out)
    experts, width = proj_bias.shape
    expert_width = fc_weight.shape[0] // experts
    sizes = [expert_width * width, expert_width, width * expert_width, width]
    grad_fc_weight_parts, grad_fc_bias_parts, grad_proj_weight_parts, grad_proj_bias = flat.split(sizes, dim=1)
    grad_fc_weight = grad_fc_weight_parts.reshape(experts * expert_width, width)
    grad_fc_bias = grad_fc_bias_parts.reshape(experts * expert_width)
    # c_proj of expert e is the column block e of proj_weight; the kernel stores it as (C, w).
    grad_proj_weight = grad_proj_weight_parts.reshape(experts, width, expert_width).permute(1, 0, 2).reshape(width, -1)
    return grad_tokens, None, grad_weight, grad_fc_weight, grad_fc_bias, grad_proj_weight, grad_proj_bias


loom_experts_saving.register_autograd(_backward, setup_context=_setup_context)
