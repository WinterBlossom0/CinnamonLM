"""Correctness checks of the arms on real tokens: `python check.py [arm ...]` (all arms when none is given).

Per arm: parameter counts, inits, weight-decay groups, layer order and weight sharing; the model against its stock
GPT-Neo blocks unrolled by hand with each loop method's paper equations; fused kernels and chunked gradients against
the stock model; compiled against eager; gradient error against fp64 GPT-Neo; causality; Parcae and GRT noise; graph
breaks. Each named arm (recursive_x2 and real_18 when none is given) also gets a short run_seed run, a comparison with
an independent training loop, and the half-batch gradient split. Exits non-zero at the first failure.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import importlib.util
import itertools
import json
import math
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers.activations import NewGELUActivation
from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoBlock, GPTNeoSelfAttention

import muon
import push
import train
import triton_kernels.attention as attention_kernel
from triton_kernels import (
    dca as dca_kernel,
)
from triton_kernels import (
    loom as loom_kernel,
)
from triton_kernels import (
    mamba as mamba_kernel,
)
from triton_kernels import (
    ouroboros as ouroboros_kernel,
)

Gradients = dict[str, Tensor]
Projection = Callable[[str, Tensor, nn.Module], Tensor]

DEVICE = torch.device("cuda")
VOCAB_SIZE = 512
# Stock GPT-Neo layer at hidden 16: two LayerNorms, q/k/v, out_proj with bias, the 16 -> 64 -> 16 MLP.
PARAMS_PER_LAYER = 2 * 2 * 16 + 3 * 16 * 16 + (16 * 16 + 16) + (16 * 64 + 64) + (64 * 16 + 16)
FOUR_LAYER_PARAMS = 23200
RELATIVE_TOLERANCE = 1e-5
ROUNDING_DRAWS = 4
HALF_ULP = 2.0 ** -24  # relative size of one fp32 rounding
SHORT_RUN_STEPS = 60
TRAINING_LOOP_STEPS = 20
TRAINING_LOOP_TOLERANCE = 1e-4
CAUSALITY_POSITIONS = (1, 15, 16, 64, 127)

# The constants below repeat train.py on purpose, so that a changed train constant fails a check.
GPT_NEO_LAYER_NORM_EPS = 1e-5  # GPTNeoConfig.layer_norm_epsilon
INIT_STD = 0.02  # GPTNeoConfig.initializer_range
GRT_GATE_BIAS, GRT_NOISE_STD = 4.0, 0.1  # arXiv:2608.15062, Sec. 4, and its official code
HYPERLOOP_STREAMS, HYPERLOOP_GATE = 4, 0.01  # arXiv:2604.21254, Sec. 4; arXiv:2512.24880, Table 5
PARCAE_INIT_DECAY = 0.2 ** 0.5  # github.com/sandyresearch/parcae, init.py
# Parameters each loop method trains without weight decay, from its source.
NO_DECAY = {
    "plain": set(),
    "reinject": {"transformer.h.1.mix_logit"},  # arXiv:2610.00673, App. F.4: zero except projections and LoRA
    "hyperloop": set(),  # arXiv:2604.21254, App. A: weight decay 0.1, no exemption; no public code
    # parcae_lm _no_weight_decay; input norm: recpre/optim/muon_adamw.py:107,121, optim/__init__.py:24, Tables 20-21
    "parcae": {f"transformer.h.1.{name}" for name in ("log_A", "dt_bias", "B", "C", "input_norm.weight",
                                                      "input_norm.bias")},
    # GRT model.py configure_optimizers: every parameter with fewer than 2 dimensions
    "grt": {f"transformer.h.1.{name}" for name in ("state_norm.weight", "input_norm.weight", "joint_norm.weight",
                                                   "gate_out.bias")},
    "mesh": {"transformer.h.0.router_bias"},  # Hugging Face Trainer default: biases exempt
    "ouroboros": set(),  # Ouroboros scripts/train_v2.py:45-48: one AdamW group with weight decay
    "loom": set(),  # LOOM pretrain.py:491: one AdamW group with weight decay; expert_bias is a buffer
    # HyperFormer third_party/trainers/t5_trainer.py:121: names with "bias" or "LayerNorm.weight" are exempt
    "hypernet": {"transformer.h.1.generator.bias"},
    # b holds Ouroboros's A and B, which its code decays; HyperFormer decays H.
    "ouroboros_hypernet": set(),
    # As ouroboros_hypernet; LOOM decays its router (pretrain.py:491), and its selection bias is a buffer.
    "ouroboros_mixture": set(),
    "ouroboros_mixture_dca": set(),  # arXiv:2502.06785, Sec. 5: weight decay 0.1, no exemption; no public code
}
# Ouroboros: arXiv:2604.02051 and its official code.
MIXTURE_LOOPS = ("ouroboros_mixture", "ouroboros_mixture_dca")
OUROBOROS_LOOPS = ("ouroboros", "ouroboros_hypernet", *MIXTURE_LOOPS)  # loops that run the Ouroboros kernels
OUROBOROS_RANK = 4  # r / d = 1/4; the code's 32 would be full rank at d = 16
OUROBOROS_ALPHA = 16.0  # paper Sec. 3.3; scripts/train_v2.py:36
OUROBOROS_SCALING = 16.0 / 4  # alpha / rank, ouroboros_v2.py:174
OUROBOROS_STYLE_DIM = 16  # min(code s = 128, d = 16)
OUROBOROS_GATE_BIAS = -2.0  # paper Sec. 3.4
OUROBOROS_STEP_NORM_EPS = 1e-6  # ouroboros_v2.py:55
# GPT-Neo q_proj, k_proj, v_proj, out_proj, c_fc and c_proj: the paper's Q, K, V, O, up and down.
LOW_RANK_TARGETS = ("q", "k", "v", "out", "fc", "proj")
# LOOM: 2 shared experts as github.com/hed-ucas/LOOM T_moe_L10.yaml; 8 x 8 hidden units = the dense MLP's 64.
LOOM_ROUTED_EXPERTS = 6
LOOM_SHARED_EXPERTS = 2
LOOM_ROUTED_TOP_K = 2
LOOM_EXPERT_WIDTH = 8
LOOM_BIAS_LR = 2e-3
HYPERNET_EMBEDDING_DIM = 4
HYPERNET_RANK = 4
HYPERNET_SCALING = 16.0 / 4  # alpha / r with the Ouroboros alpha
# Mixture of hypernetworks (ouroboros_mixture_periln_x8): experts, and the experts each token uses.
MIXTURE_EXPERTS = 8
MIXTURE_TOP_K = 2
# Mamba-3 (arXiv:2603.15569) and its reference code, mamba_ssm 2.3.2 modules/mamba3.py; xIELU (arXiv:2411.13010).
MAMBA_STATE, MAMBA_A_FLOOR, MAMBA_BC_NORM_EPS = 16, 1e-4, 1e-5
MAMBA_DT_MIN, MAMBA_DT_MAX = 1e-3, 1e-1
XIELU_ALPHA_INIT, XIELU_BETA_N = 0.8, 0.5
# Muon: the official code's defaults (github.com/KellerJordan/Muon, muon.py), no weight decay.
MUON_LR, MUON_MOMENTUM, MUON_STEPS = 0.02, 0.95, 5
MUON_COEFFICIENTS, MUON_NORM_EPS = (3.4445, -4.7750, 2.0315), 1e-7
# LCP-32: research/lcp32/design.md; model.py there is the reference.
LCP_WIDTH, LCP_HEADS, LCP_MLP_HIDDEN, LCP_CANON_KERNEL, LCP_LOOPS = 32, 4, 80, 4, 4
LCP_ROPE_BASE, LCP_LOGIT_CAP, LCP_NORM_EPS = 10000.0, 30.0, 1e-6
LCP_REFERENCE = Path(__file__).parent / "research" / "lcp32" / "model.py"


def require(condition: bool, message: str) -> None:
    if not condition:
        print(f"FAIL: {message}")
        sys.exit(1)


def require_constants(arm: str, method: str, actual: tuple, expected: tuple) -> None:
    require(actual == expected, f"{arm}: {method} constants {actual}, expected {expected}")


def relative_error(actual: Tensor, expected: Tensor) -> float:
    actual, expected = actual.detach().double(), expected.detach().double()
    # A NaN fails every comparison and max() skips it, so it must stop the check here.
    require(bool(actual.isfinite().all()) and bool(expected.isfinite().all()), "a compared value is not finite")
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-30))


def rms_relative_error(grads: Gradients, exact: Gradients) -> float:
    """RMS over parameters of each gradient's relative error."""
    return math.sqrt(sum(relative_error(grad, exact[name]) ** 2 for name, grad in grads.items()) / len(grads))


def std_bound(count: int) -> float:
    """Four standard errors of the relative std of count normal draws."""
    return 4 * math.sqrt(1 / (2 * count))


def mean_bound(std: float, count: int) -> float:
    """Four standard errors of the mean of count N(0, std) draws."""
    return 4 * std / math.sqrt(count)


def init_label(off_init: bool) -> str:
    return "off init" if off_init else "init"


def causal_mask(length: int) -> Tensor:
    """Additive causal attention mask of shape (1, 1, length, length)."""
    return torch.full((length, length), torch.finfo(torch.float32).min, device=DEVICE).triu(1)[None, None]


def gradients(model: nn.Module) -> Gradients:
    return {name: parameter.grad.clone() for name, parameter in model.named_parameters()}


def zero_gradient_names(grads: Gradients) -> set[str]:
    return {name for name, grad in grads.items() if not bool(grad.abs().max() > 0)}


def expected_no_decay(spec: train.Arm) -> set[str]:
    """NO_DECAY of the arm's loop plus the Peri-LN output norms of each looped layer and Mamba-3's dt_bias and D."""
    if spec.mamba3:
        layers = ["transformer.h.0", *(f"transformer.h.1.blocks.{index}" for index in range(spec.unique_layers - 2)),
                  "transformer.h.2"]
        mixers = {f"{layer}.attn.attention.{name}" for layer in layers for name in ("dt_bias", "d_skip")}
        return expected_no_decay(dataclasses.replace(spec, mamba3=False)) | mixers
    if spec.loop == "lcp":
        return lcp_no_decay()
    if not spec.peri_ln:
        return NO_DECAY[spec.loop]
    # Megatron-LM (Kim et al. 2025) exempts biases and 1-D parameters: megatron/core/optimizer/__init__.py:92-94.
    looped = range(spec.unique_layers - 2)
    in_place = spec.loop == "plain"
    layers = ([f"transformer.h.{index + 1}" for index in looped] if in_place
              else [f"transformer.h.1.blocks.{index}" for index in looped])
    output_norms = {f"{layer}.{norm}.{kind}" for layer in layers for norm in ("attn_out_norm", "mlp_out_norm")
                    for kind in ("weight", "bias")}
    return NO_DECAY[spec.loop] | output_norms


class StockHyperLoop(train.HyperLoop):
    """HyperLoop with its hyper-connection read in torch ops."""

    def read(self, streams: Tensor, pass_index: int) -> tuple[Tensor, Tensor, Tensor]:
        flat = F.rms_norm(streams.flatten(-2), (streams.shape[-2] * streams.shape[-1],), self.norm_weight[pass_index],
                          eps=train.RMS_NORM_EPS)
        logits = torch.einsum("...f,knf->...kn", flat, self.weight[pass_index])
        logits = self.gate[pass_index, :, None] * logits + self.bias[pass_index]
        read, write, keep = torch.sigmoid(logits).unbind(-2)
        return (read.unsqueeze(-1) * streams).sum(-2), write, keep


class StockGRTLoop(train.GRTLoop):
    """GRTLoop with its gated update in torch ops."""

    def update(self, state: Tensor, output: Tensor, normed_input: Tensor, gate_noise: Tensor | None) -> Tensor:
        joint = self.joint_norm(torch.cat([self.state_norm(state), normed_input], dim=-1))
        logit = self.gate_out(F.silu(F.linear(joint, self.gate_hidden.weight)))
        if gate_noise is not None:
            logit = logit + gate_noise.unsqueeze(-1)
        gate = torch.sigmoid(logit)
        return gate * state + (1 - gate) * output


class StockOuroborosLoop(train.OuroborosLoop):
    linear = staticmethod(F.linear)


def route_by_torch(loop: nn.Module, tokens: Tensor) -> tuple[Tensor, Tensor]:
    """MixtureOuroborosLoop.route in torch ops (mixture_weights_by_hand): experts (M, K) int32 and weights, with the
    load LOOM's balancing reads."""
    chosen, weights = mixture_route_by_hand(loop, tokens)
    if loop.training:
        loop.router.expert_load.add_(torch.bincount(chosen.flatten(), minlength=MIXTURE_EXPERTS).to(weights.dtype))
    return chosen.int(), weights


@contextlib.contextmanager
def fp64_routing() -> Iterator[None]:
    """Routes the kernel model as its stock and fp64 copies do, so a sub-ulp tie cannot flip one copy's experts."""
    # A flipped token moves the heads gradient by about 1e-3; check_loom_kernels shows the router kernel differs
    # from fp64 top-k only at sub-ulp ties, and the run_seed checks keep the router kernel.
    with mock.patch.object(train.MixtureOuroborosLoop, "route", route_by_torch):
        yield


class StockMixtureOuroborosLoop(train.MixtureOuroborosLoop):
    linear = staticmethod(F.linear)
    forward = train.OuroborosLoop.forward
    route = route_by_torch


class StockDCAMixtureLoop(train.DCAMixtureLoop):
    linear = staticmethod(F.linear)
    forward = train.OuroborosLoop.forward
    route = route_by_torch


class StockGRNRead(train.GRNRead):
    def forward(self, entries: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        return tuple(dca_kernel.grn_read_by_torch(list(entries), self.bias, self.weight, self.norm_gain,
                                                  self.norm_bias, train.LAYER_NORM_EPS))


class StockHyperOuroborosLoop(train.HyperOuroborosLoop):
    linear = staticmethod(F.linear)
    forward = train.OuroborosLoop.forward


class StockOuroborosBlock(train.OuroborosBlock):
    linear = staticmethod(F.linear)

    def attend(self, query: Tensor, key: Tensor, value: Tensor, query_input: Tensor, attention_mask: Tensor) -> Tensor:
        attention = self.attn.attention
        if isinstance(attention, train.Mamba3Attention):
            return attention.mix(query, key, value, F.linear(self.ln_1(query_input), attention.extra_proj.weight))
        return attention._attn(query, key, value, attention_mask)[0]


class StockDCABlock(train.DCABlock):
    linear = staticmethod(F.linear)
    attend = StockOuroborosBlock.attend


def mamba_inputs(attention: nn.Module, c_raw: Tensor, b_raw: Tensor, extra: Tensor) -> tuple[Tensor, ...]:
    """dt, a, lam (batch, T, heads), theta (batch, T, heads, pairs), B' and C' (batch, T, heads, N) and z from the raw
    projections, all (batch, T, width)."""
    heads = train.NUM_HEADS
    z, dt, a, lam, theta = extra.split([train.HIDDEN_SIZE, heads, heads, heads, MAMBA_STATE // 2], dim=-1)
    dt = F.softplus(dt + attention.dt_bias)
    a = (-F.softplus(a)).clamp(max=-MAMBA_A_FLOOR)

    def normed(raw: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        hat = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + MAMBA_BC_NORM_EPS)
        return (hat * weight).unsqueeze(-2) + bias.view(heads, MAMBA_STATE)

    return (dt, a, torch.sigmoid(lam), math.pi * torch.tanh(theta).unsqueeze(-2) * dt.unsqueeze(-1),
            normed(b_raw, attention.b_norm_weight, attention.b_bias),
            normed(c_raw, attention.c_norm_weight, attention.c_bias), z)


def rotate_pairs(values: Tensor, phase: Tensor) -> Tensor:
    """Each pair (2i, 2i + 1) of values turned by +phase[..., i]."""
    even, odd = values[..., 0::2], values[..., 1::2]
    return torch.stack([even * phase.cos() - odd * phase.sin(), even * phase.sin() + odd * phase.cos()],
                       dim=-1).flatten(-2)


def mamba_by_hand(attention: nn.Module, c_raw: Tensor, b_raw: Tensor, x: Tensor, extra: Tensor) -> Tensor:
    """Prop. 4 of arXiv:2603.15569 as a token loop with the summed phase, then D x and the output gate; every input and
    the result (batch, T, width)."""
    batch, length, width = x.shape
    heads = train.NUM_HEADS
    dt, a, lam, angle, b_prime, c_prime, z = mamba_inputs(attention, c_raw, b_raw, extra)
    phase = angle.cumsum(1)
    b_bar, c_bar = rotate_pairs(b_prime, phase), rotate_pairs(c_prime, phase)
    values = x.view(batch, length, heads, -1)
    state = torch.zeros(batch, heads, MAMBA_STATE, width // heads, device=x.device, dtype=x.dtype)
    outputs = []
    for t in range(length):
        alpha = torch.exp(dt[:, t] * a[:, t])[..., None, None]
        new = (lam[:, t] * dt[:, t])[..., None, None] * b_bar[:, t, :, :, None] * values[:, t, :, None]
        state = alpha * state + new
        if t > 0:
            beta = ((1 - lam[:, t]) * dt[:, t])[..., None, None] * alpha
            state = state + beta * b_bar[:, t - 1, :, :, None] * values[:, t - 1, :, None]
        outputs.append((c_bar[:, t, :, :, None] * state).sum(2) + attention.d_skip[:, None] * values[:, t])
    return torch.stack(outputs, 1).reshape(batch, length, width) * F.silu(z)


class StockMamba3Attention(train.Mamba3Attention):
    """Mamba3Attention with the scan in the paper's parallel form, eq. (7): y = (L * C B^T) x, the phase in fp64."""

    linear = staticmethod(F.linear)

    def mix(self, query: Tensor, key: Tensor, value: Tensor, extra: Tensor) -> Tensor:
        batch, heads, length, _ = value.shape
        merged = [self._merge_heads(tile, heads, self.head_dim) for tile in (query, key)]
        dt, a, lam, angle, b_prime, c_prime, z = mamba_inputs(self, *merged, extra.view(batch, length, -1))
        phase = torch.remainder(angle.double().cumsum(1), 2 * math.pi).to(dt.dtype)
        b_bar, c_bar = (rotate_pairs(tile, phase).transpose(1, 2) for tile in (b_prime, c_prime))
        dt, a, lam = (tile.transpose(1, 2) for tile in (dt, a, lam))
        total = (dt * a).cumsum(-1)
        keep = torch.ones(length, length, dtype=torch.bool, device=dt.device).tril(-1)
        decay = torch.exp((total.unsqueeze(-1) - total.unsqueeze(-2)).masked_fill(~keep, -math.inf))
        # (1 - lam_{s+1}) dt_{s+1} writes token s one step late.
        late = F.pad(((1 - lam) * dt)[..., 1:], (0, 1))
        mixed = ((c_bar @ b_bar.transpose(-1, -2)) * decay) @ (value * (lam * dt + late).unsqueeze(-1))
        diagonal = (c_bar * b_bar).sum(-1) * lam * dt + self.d_skip.unsqueeze(-1)
        gate = F.silu(self._split_heads(z, heads, self.head_dim))
        return (mixed + diagonal.unsqueeze(-1) * value) * gate


class StockHyperLoRABlock(train.HyperLoRABlock):
    linear = staticmethod(F.linear)

    def attend(self, query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor) -> Tensor:
        return self.attn.attention._attn(query, key, value, attention_mask)[0]


class StockRoutedExperts(train.RoutedExperts):
    """RoutedExperts in dense torch ops: every expert runs on every token, and an unselected one gets weight 0."""

    def route(self, inputs: Tensor, pass_index: int) -> tuple[Tensor, Tensor]:
        scores = torch.sigmoid(F.linear(inputs, self.routers[pass_index]))
        selected = torch.topk(scores + self.expert_bias, LOOM_ROUTED_TOP_K, dim=-1).indices
        weights = torch.gather(scores, -1, selected)
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-9)
        if self.training:
            self.expert_load.add_(torch.zeros_like(scores).scatter_(-1, selected, 1.0).flatten(0, -2).sum(0))
        return selected, weights

    def forward(self, inputs: Tensor, pass_index: int) -> Tensor:
        selected, weights = self.route(inputs, pass_index)
        gates = inputs.new_zeros(*inputs.shape[:-1], LOOM_ROUTED_EXPERTS).scatter(-1, selected, weights)
        gates = torch.cat([gates, gates.new_ones(*gates.shape[:-1], LOOM_SHARED_EXPERTS)], dim=-1)
        hidden = NewGELUActivation()(F.linear(inputs, self.fc_weight, self.fc_bias))
        hidden = (hidden.unflatten(-1, (gates.shape[-1], LOOM_EXPERT_WIDTH)) * gates.unsqueeze(-1)).flatten(-2)
        return F.linear(hidden, self.proj_weight) + gates @ self.proj_bias


class StockMeSHLoop(train.MeSHLoop):
    """MeSHLoop with each step's read and routers in torch ops."""

    def forward(self, hidden_states: Tensor, **kwargs) -> tuple[Tensor]:
        embeddings = state = hidden_states
        write, read = self.route(embeddings, 0)
        writes, outputs = [], []
        for step in range(self.passes + 1):
            if step == 0:
                output = self.first(state, **kwargs)[0]
            else:
                output = state
                for block in self.blocks:
                    output = block(output, **kwargs)[0]
            writes.append(write)
            outputs.append(output)
            state = read[..., :1] * embeddings
            for slot_weights, kept in zip(writes, outputs):
                state = state + (read * slot_weights).sum(-1, keepdim=True) * kept
            if step < self.passes:
                write, read = self.route(state, step + 1)
        return (state,)


# First match wins, so the order decides the stock class of a module that subclasses several listed classes.
STOCK_CLASSES = (
    (train.GPTNeoFusedAttention, GPTNeoSelfAttention),
    (train.Mamba3Attention, StockMamba3Attention),
    (train.ChunkedGradLinear, nn.Linear),
    (train.HyperLoop, StockHyperLoop),
    (train.GRTLoop, StockGRTLoop),
    (train.MeSHLoop, StockMeSHLoop),
    (train.DCAMixtureLoop, StockDCAMixtureLoop),
    (train.MixtureOuroborosLoop, StockMixtureOuroborosLoop),
    (train.HyperOuroborosLoop, StockHyperOuroborosLoop),
    (train.OuroborosLoop, StockOuroborosLoop),
    (train.DCABlock, StockDCABlock),
    (train.OuroborosBlock, StockOuroborosBlock),
    (train.GRNRead, StockGRNRead),
    (train.RoutedExperts, StockRoutedExperts),
    (train.HyperLoRABlock, StockHyperLoRABlock),
)
LOOP_MODULES = (train.ReinjectedLoop, train.HyperLoop, train.ParcaeLoop, train.GRTLoop, train.OuroborosLoop,
                train.RoutedLoop, train.HyperLoRALoop)


def stock_copy(model: nn.Module, keep: tuple[type, ...] = ()) -> nn.Module:
    """The same weights with Hugging Face eager attention, nn.Linear and every fused step in torch ops, except keep."""
    stock = copy.deepcopy(model)
    for module in stock.modules():
        match = next(((fused, stock_type) for fused, stock_type in STOCK_CLASSES if isinstance(module, fused)), None)
        if match is not None and match[0] not in keep:
            module.__class__ = match[1]
    return stock


def build(arm: str, batch_size: int) -> nn.Module:
    """The arm's model on the GPU, with the Parcae start state and the GRT noise fixed for batch_size sequences."""
    torch.manual_seed(0)
    model = train.build_model(train.ARMS[arm], VOCAB_SIZE).to(DEVICE)
    like = torch.empty(batch_size, train.CONTEXT_LENGTH, train.HIDDEN_SIZE, device=DEVICE)
    # noise_offset lets a check that splits a batch give each part its own rows of the fixed noise.
    for module in model.modules():
        if isinstance(module, train.ParcaeLoop):
            module.fixed_noise = module.initial_state(like)
            module.noise_offset = 0
            module.initial_state = lambda batch_like, loop=module: loop.fixed_noise[
                loop.noise_offset:loop.noise_offset + batch_like.shape[0]].to(batch_like.dtype)
        elif isinstance(module, train.GRTLoop):
            # GRTLoop.noise still calls draw_noise only in training mode.
            module.fixed_noise = module.draw_noise(like)
            module.noise_offset = 0
            module.draw_noise = lambda batch_like, loop=module: tuple(
                part[:, loop.noise_offset:loop.noise_offset + batch_like.shape[0]].to(batch_like.dtype)
                for part in loop.fixed_noise)
    return model


def loss_and_grads(model: nn.Module, batch: Tensor, forward: nn.Module | None = None) -> tuple[Tensor, Gradients]:
    """Loss and parameter gradients of model, run through forward (e.g. a compiled wrapper) when given."""
    model.zero_grad(set_to_none=True)
    runner = model if forward is None else forward
    loss = runner(input_ids=batch, labels=batch).loss
    loss.backward()
    return loss.detach(), gradients(model)


def next_token_grads(network: nn.Module, batch: Tensor) -> Gradients:
    """Gradients of the mean next-token loss in the network's own dtype."""
    # GPT-Neo's own loss casts the logits to fp32, which would hide an fp64 network's precision.
    network.zero_grad(set_to_none=True)
    logits = network(input_ids=batch).logits
    F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), batch[:, 1:].reshape(-1)).backward()
    return gradients(network)


def applied_blocks(model: nn.Module) -> list[nn.Module]:
    """The blocks in the order the forward applies them, with each loop module expanded into its passes."""
    blocks = []
    for module in model.transformer.h:
        if isinstance(module, train.MeSHLoop):
            blocks.extend([module.first] + list(module.blocks) * module.passes)
        elif isinstance(module, LOOP_MODULES):
            blocks.extend(list(module.blocks) * module.passes)
        else:
            blocks.append(module)
    return blocks


def mixture_params(spec: train.Arm) -> int:
    """MIXTURE_EXPERTS hypernetworks (b_k and H_k each), e_t, and the router (experts x C, no bias)."""
    return (ouroboros_params(spec) + (MIXTURE_EXPERTS - 1) * ouroboros_bases(spec)
            + HYPERNET_EMBEDDING_DIM * (MIXTURE_EXPERTS * ouroboros_bases(spec) + spec.passes)
            + MIXTURE_EXPERTS * train.HIDDEN_SIZE)


def dca_params(spec: train.Arm) -> int:
    """Per read b (count x C), w (C) and a LayerNorm (2C): 3 reads per looped layer and pass over 1 + pass + layer
    entries, 1 output read over 1 + passes entries; and 2 more input LayerNorms per looped layer."""
    width, looped = train.HIDDEN_SIZE, spec.unique_layers - 2
    counts = [1 + step + layer for step in range(spec.passes) for layer in range(looped)]
    reads = 3 * sum((count + 3) * width for count in counts) + (1 + spec.passes + 3) * width
    return reads + looped * 2 * 2 * width


def mamba3_xielu_params(spec: train.Arm) -> int:
    """The change of the parameter count by Mamba-3 (per layer C, B, x, z and out of C x C or C x N, dt, A, lambda and
    theta, two RMSNorm weights, two biases per head, D and dt_bias; no position embedding) and by xIELU (2 alphas)."""
    width, heads, state, layers = train.HIDDEN_SIZE, train.NUM_HEADS, MAMBA_STATE, spec.unique_layers
    extra = width + 3 * heads + state // 2
    mamba = (width * (2 * state + width + extra) + width * width + 2 * state + 2 * heads * state + 2 * heads)
    attention = 3 * width * width + width * width + width
    count = layers * (mamba - attention) - train.CONTEXT_LENGTH * width if spec.mamba3 else 0
    return count + (2 * layers if spec.xielu else 0)


def loop_parameter_count(spec: train.Arm) -> int:
    """Parameters that the arm's loop method adds to the stock layers."""
    streams, width, passes = train.HYPERLOOP_STREAMS, train.HIDDEN_SIZE, spec.passes
    return {
        "plain": 0,
        "reinject": 1,  # the mixing logit a
        # per pass: W (3 x n x nC), b (3 x n), alpha (3), the RMSNorm weight (nC) and e_l (C)
        "hyperloop": passes * (3 * streams * streams * width + 3 * streams + 3 + streams * width + width),
        # the input LayerNorm (2C), log A and dt (C each), B and C (C x C each)
        "parcae": 2 * width + 2 * width + 2 * width * width,
        # W_proj (C x 2C), gains of the two C-wide and the 2C-wide LayerNorm, the gate MLP 2C -> C (no bias) -> C
        "grt": 2 * width * width + 4 * width + 2 * width * width + (width * width + width),
        # per step (the first layer and each pass) a write and a read router C -> B with bias, B = passes + 3
        "mesh": (passes + 1) * 2 * (width * (passes + 3) + (passes + 3)),
        "ouroboros": ouroboros_params(spec),
        "loom": loom_params(spec),
        "hypernet": hypernet_params(spec),
        # Ouroboros with its bases as the generator's bias b, plus H (E x bases) and e_t (E per pass)
        "ouroboros_hypernet": ouroboros_params(spec) + HYPERNET_EMBEDDING_DIM * (ouroboros_bases(spec) + spec.passes),
        "ouroboros_mixture": mixture_params(spec),
        "ouroboros_mixture_dca": mixture_params(spec) + dca_params(spec),
    }[spec.loop]


def ouroboros_params(spec: train.Arm) -> int:
    width, style, rank, passes = train.HIDDEN_SIZE, OUROBOROS_STYLE_DIM, OUROBOROS_RANK, spec.passes
    looped = spec.unique_layers - 2
    projection = width * 2 * style + 2 * style  # Proj: d -> 2s with bias
    step_embeddings = passes * style  # e_t
    style_net = (3 * style * 2 * style + 2 * style) + (2 * style * style + style)  # 3s -> 2s -> s with biases
    heads = looped * len(LOW_RANK_TARGETS) * rank * style  # W_lk: r x s per target per looped layer
    gate = 2 * width * width + width  # 2d -> d with bias
    step_norms = passes * width  # gamma_t
    return projection + step_embeddings + style_net + heads + gate + step_norms + ouroboros_bases(spec)


def ouroboros_bases(spec: train.Arm) -> int:
    """A (r x in) and B (out x r) per target: q, k, v, out_proj d -> d, c_fc d -> 4d, c_proj 4d -> d."""
    width = train.HIDDEN_SIZE
    return (spec.unique_layers - 2) * OUROBOROS_RANK * (4 * (width + width) + (width + 4 * width) + (4 * width + width))


def loom_params(spec: train.Arm) -> int:
    """Per looped layer: routed and shared experts in place of the dense 4d MLP, and a router per pass."""
    width, expert_width, looped = train.HIDDEN_SIZE, LOOM_EXPERT_WIDTH, spec.unique_layers - 2
    experts = (LOOM_ROUTED_EXPERTS + LOOM_SHARED_EXPERTS) * (2 * width * expert_width + expert_width + width)
    dense_mlp = (width * 4 * width + 4 * width) + (4 * width * width + width)
    routers = spec.passes * LOOM_ROUTED_EXPERTS * width  # no bias
    return looped * (experts - dense_mlp + routers)


def hypernet_target_shapes() -> list[tuple[int, int]]:
    """(in, out) of q, k, v, out_proj, c_fc and c_proj of a GPT-Neo layer."""
    width = train.HIDDEN_SIZE
    return [(width, width)] * 4 + [(width, 4 * width), (4 * width, width)]


def hypernet_params(spec: train.Arm) -> int:
    """e_t (E per pass) and the generator E -> factors with bias, A (r x in) and B (out x r) per target and layer."""
    factors = (spec.unique_layers - 2) * sum(HYPERNET_RANK * (fan_in + fan_out)
                                             for fan_in, fan_out in hypernet_target_shapes())
    return spec.passes * HYPERNET_EMBEDDING_DIM + (HYPERNET_EMBEDDING_DIM + 1) * factors


def hypernet_slices(values: Tensor, layer_count: int,
                    rank: int = HYPERNET_RANK) -> tuple[list[dict[str, tuple[Tensor, Tensor]]], int]:
    """Rows of values for (A_t, B_t) of each target, in the order layer, target, A before B; and the rows used."""
    layers, offset = [], 0
    for _ in range(layer_count):
        targets = {}
        for target, (fan_in, fan_out) in zip(LOW_RANK_TARGETS, hypernet_target_shapes()):
            down = values[offset:offset + rank * fan_in]
            offset += rank * fan_in
            up = values[offset:offset + fan_out * rank]
            offset += fan_out * rank
            targets[target] = (down, up)
        layers.append(targets)
    return layers, offset


def hypernet_factors(loop: nn.Module, pass_index: int,
                     rank: int = HYPERNET_RANK) -> list[dict[str, tuple[Tensor, Tensor]]]:
    """(A_t, B_t) per target per looped layer for pass t, sliced from H e_t + b without the loop's code."""
    flat = loop.generator.weight @ loop.pass_embedding[pass_index] + loop.generator.bias
    layers, used = hypernet_slices(flat, len(loop.blocks), rank)
    require(used == flat.numel(), f"hypernet factors cover {used} of {flat.numel()} generator outputs")
    return [{target: (down.view(rank, -1), up.view(-1, rank)) for target, (down, up) in layer.items()}
            for layer in layers]


def check_hypernet_init(arm: str, loop: nn.Module) -> None:
    """Pass: the constants, e_t N(0, 1), b = 0, B_t = 0 (LoRA's B), and A_t rows N(0, 1 / (3 in E))."""
    require_constants(arm, "hypernetwork", (train.HYPERNET_EMBEDDING_DIM, train.HYPERNET_RANK, train.HYPERNET_SCALING),
                      (HYPERNET_EMBEDDING_DIM, HYPERNET_RANK, HYPERNET_SCALING))
    require(loop.pass_embedding.shape == (loop.passes, HYPERNET_EMBEDDING_DIM),
            f"{arm}: pass embedding shape {tuple(loop.pass_embedding.shape)}")
    spread = loop.pass_embedding.detach().double().std().item()
    require(0.5 < spread < 1.5, f"{arm}: pass embedding std {spread:.3f}, expected about 1")
    require(bool((loop.generator.bias == 0).all()), f"{arm}: generator bias not 0 at init")
    rows = loop.generator.weight.detach().double()
    layers, used = hypernet_slices(rows, len(loop.blocks))
    for layer in layers:
        for target, (fan_in, _) in zip(LOW_RANK_TARGETS, hypernet_target_shapes()):
            down_rows, up_rows = layer[target]
            require(bool((up_rows == 0).all()), f"{arm}: generator rows of B_{target} not 0 at init")
            # Variance 1 / (3 in E) gives A_t the variance 1 / (3 in) of peft's U(+-1/sqrt(in)) LoRA A.
            std = 1 / math.sqrt(3 * fan_in * HYPERNET_EMBEDDING_DIM)
            values = down_rows.reshape(-1)
            require(abs(values.std().item() / std - 1) < std_bound(values.numel())
                    and abs(values.mean().item()) < mean_bound(std, values.numel()),
                    f"{arm}: generator rows of A_{target} std {values.std().item():.4f}, "
                    f"mean {values.mean().item():.1e}, expected N(0, {std:.4f})")
    require(used == rows.shape[0], f"{arm}: generator has {rows.shape[0]} rows, the factors need {used}")
    # Given e_t, an entry of A_t is N(0, |e_t|^2 / (3 in E)); dividing by |e_t| / sqrt(E) removes the draw of e_t.
    embedding_scales = [loop.pass_embedding[pass_index].detach().double().norm() / math.sqrt(HYPERNET_EMBEDDING_DIM)
                        for pass_index in range(loop.passes)]
    downs = torch.cat([down.detach().reshape(-1).double() * math.sqrt(3 * down.shape[1]) / embedding_scales[pass_index]
                       for pass_index in range(loop.passes) for layer in hypernet_factors(loop, pass_index)
                       for down, _ in layer.values()])
    normalized_std = downs.std().item()
    require(abs(normalized_std - 1) < 0.1, f"{arm}: A_t std x sqrt(3 in E) / |e_t| {normalized_std:.3f}, expected 1")
    print(f"{arm}: hypernetwork E {HYPERNET_EMBEDDING_DIM}, r {HYPERNET_RANK}, scale {HYPERNET_SCALING}; B_t = 0, A_t "
          f"std x sqrt(3 in E) / |e_t| {normalized_std:.3f}, e_t std {spread:.3f}")


def check_loom_init(arm: str, loop: nn.Module) -> None:
    """Pass: the constants, R_t copies of R_0 (models/moe.py:611-623), N(0, INIT_STD) weights, zero biases, no MLP."""
    require_constants(arm, "LOOM", (train.LOOM_ROUTED_EXPERTS, train.LOOM_SHARED_EXPERTS, train.LOOM_ROUTED_TOP_K,
                                    train.LOOM_EXPERT_WIDTH, train.LOOM_BIAS_LR),
                      (LOOM_ROUTED_EXPERTS, LOOM_SHARED_EXPERTS, LOOM_ROUTED_TOP_K, LOOM_EXPERT_WIDTH, LOOM_BIAS_LR))
    experts = LOOM_ROUTED_EXPERTS + LOOM_SHARED_EXPERTS
    for index, block in enumerate(loop.blocks):
        mlp = block.mlp
        require(type(mlp) is train.RoutedExperts and not hasattr(mlp, "c_fc"),
                f"{arm}: looped layer {index} MLP is {type(mlp).__name__}")
        require(mlp.routers.shape == (loop.passes, LOOM_ROUTED_EXPERTS, train.HIDDEN_SIZE)
                and mlp.fc_weight.shape == (experts * LOOM_EXPERT_WIDTH, train.HIDDEN_SIZE)
                and mlp.proj_weight.shape == (train.HIDDEN_SIZE, experts * LOOM_EXPERT_WIDTH)
                and mlp.proj_bias.shape == (experts, train.HIDDEN_SIZE),
                f"{arm}: looped layer {index} expert or router shapes")
        require(all(torch.equal(mlp.routers[pass_index], mlp.routers[0]) for pass_index in range(loop.passes)),
                f"{arm}: looped layer {index} routers do not start as copies of the first")
        require(bool((mlp.fc_bias == 0).all()) and bool((mlp.proj_bias == 0).all())
                and bool((mlp.expert_bias == 0).all()) and bool((mlp.expert_load == 0).all()),
                f"{arm}: looped layer {index} biases or load not 0 at init")
        for name, values in (("router", mlp.routers[0]), ("c_fc", mlp.fc_weight), ("c_proj", mlp.proj_weight)):
            values = values.detach().double().reshape(-1)
            require(abs(values.std().item() / train.INIT_STD - 1) < std_bound(values.numel()),
                    f"{arm}: looped layer {index} {name} std {values.std().item():.4f}, expected {train.INIT_STD}")
    print(f"{arm}: LOOM {LOOM_ROUTED_EXPERTS} routed + {LOOM_SHARED_EXPERTS} shared experts of width "
          f"{LOOM_EXPERT_WIDTH}, top {LOOM_ROUTED_TOP_K} routed, {loop.passes} routers per layer (copies at init)")


def check_ouroboros_controller_init(arm: str, loop: nn.Module, columns: int = OUROBOROS_RANK) -> None:
    """Pass: the constants and the controller inits of the paper and code; each looped layer has columns base
    columns."""
    require_constants(arm, "Ouroboros", (train.OUROBOROS_RANK, train.OUROBOROS_ALPHA,
                                         train.OUROBOROS_STYLE_DIM, train.OUROBOROS_GATE_BIAS,
                                         train.OUROBOROS_STEP_NORM_EPS, train.LOW_RANK_TARGETS),
                      (OUROBOROS_RANK, OUROBOROS_ALPHA, OUROBOROS_STYLE_DIM, OUROBOROS_GATE_BIAS,
                       OUROBOROS_STEP_NORM_EPS, LOW_RANK_TARGETS))
    rank, scale = OUROBOROS_RANK, OUROBOROS_SCALING
    require(loop.rank == rank and all(block.rank == columns and block.scaling == scale for block in loop.blocks),
            f"{arm}: Ouroboros rank {loop.rank} / columns {[block.rank for block in loop.blocks]} / scales "
            f"{[block.scaling for block in loop.blocks]}, expected {rank} / {columns} / {scale}")
    require(bool((loop.heads == 0).all()) and bool((loop.gate.weight == 0).all())
            and bool((loop.gate.bias == OUROBOROS_GATE_BIAS).all()) and bool((loop.step_norm_weight == 1).all()),
            f"{arm}: Ouroboros heads, gate or step norm not at their init (0, 0 and -2, 1)")
    require(loop.step_embedding.num_embeddings == loop.passes and loop.step_norm_weight.shape[0] == loop.passes,
            f"{arm}: Ouroboros step rows {loop.step_embedding.num_embeddings} / {loop.step_norm_weight.shape[0]}")
    spread = loop.step_embedding.weight.double().std().item()
    require(0.7 < spread < 1.3, f"{arm}: Ouroboros step embedding std {spread:.3f}, expected about 1")
    # PyTorch's default init is U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
    for linear in (loop.state_proj, loop.style_hidden, loop.style_out):
        bound = 1 / math.sqrt(linear.in_features)
        largest = linear.weight.abs().max().item()
        require(0.5 * bound < largest <= bound, f"{arm}: Ouroboros {linear} max |w| {largest:.4f}, bound {bound:.4f}")


def check_ouroboros_bases(arm: str, loop: nn.Module, bases: list[tuple[dict, dict]]) -> tuple[float, float]:
    """Pass: per looped layer and target, A (r x in) has orthonormal rows and B (out x r) is N(0, INIT_STD)
    (A = V_r^T, ouroboros_v2.py:189-190); returns the worst |A A^T - I| and the std of B."""
    rank = OUROBOROS_RANK
    downs, ups = [], []
    for block, (block_downs, block_ups) in zip(loop.blocks, bases):
        attention = block.attn.attention
        linears = (attention.q_proj, attention.k_proj, attention.v_proj, attention.out_proj, block.mlp.c_fc,
                   block.mlp.c_proj)
        for target, linear in zip(LOW_RANK_TARGETS, linears):
            down, up = block_downs[target], block_ups[target]
            require(down.shape == (rank, linear.in_features) and up.shape == (linear.out_features, rank),
                    f"{arm}: Ouroboros bases of {target}: {tuple(down.shape)}, {tuple(up.shape)}")
            downs.append(down)
            ups.append(up)
    require(len(downs) == len(loop.blocks) * len(LOW_RANK_TARGETS), f"{arm}: {len(downs)} Ouroboros bases")
    identity = torch.eye(rank, dtype=torch.float64)
    worst_gram = max((down.detach().double() @ down.detach().double().T - identity).abs().max().item()
                     for down in downs)
    require(worst_gram < 1e-5, f"{arm}: Ouroboros A rows are not orthonormal, max |A A^T - I| {worst_gram:.1e}")
    values = torch.cat([up.detach().reshape(-1) for up in ups]).double()
    up_mean, up_std = values.mean().item(), values.std().item()
    require(abs(up_mean) < mean_bound(train.INIT_STD, values.numel())
            and abs(up_std / train.INIT_STD - 1) < std_bound(values.numel()),
            f"{arm}: Ouroboros B mean {up_mean:.1e}, std {up_std:.4f}, expected N(0, {train.INIT_STD})")
    return worst_gram, up_std


def check_ouroboros_init(arm: str, loop: nn.Module) -> None:
    """Pass: the controller and the bases at the paper's and code's inits, each base its own parameter."""
    check_ouroboros_controller_init(arm, loop)
    bases = [(block.lora_down, block.lora_up) for block in loop.blocks]
    parameters = [base for downs, ups in bases for base in (*downs.values(), *ups.values())]
    require(len({id(base) for base in parameters}) == len(parameters) == 2 * 2 * len(LOW_RANK_TARGETS),
            f"{arm}: Ouroboros bases are shared or missing")
    worst_gram, up_std = check_ouroboros_bases(arm, loop, bases)
    print(f"{arm}: Ouroboros r {OUROBOROS_RANK}, alpha {OUROBOROS_ALPHA}, scale {OUROBOROS_SCALING}, s "
          f"{OUROBOROS_STYLE_DIM}; heads 0, gate 0 / {OUROBOROS_GATE_BIAS}, gamma 1, {len(parameters)} distinct bases: "
          f"A max |A A^T - I| {worst_gram:.1e}, B std {up_std:.4f}")


def check_ouroboros_mixture_init(arm: str, loop: nn.Module) -> None:
    """Pass: the Ouroboros controller, e_t N(0, 1), H = 0, each expert's b_k at its own Ouroboros init, the router
    N(0, INIT_STD) with selection bias 0, and every looped layer at rank MIXTURE_EXPERTS r."""
    check_ouroboros_controller_init(arm, loop, MIXTURE_EXPERTS * OUROBOROS_RANK)
    require(all(not hasattr(block, "lora_down") for block in loop.blocks),
            f"{arm}: looped layers keep Ouroboros bases besides the generator")
    require(loop.pass_embedding.shape == (loop.passes, HYPERNET_EMBEDDING_DIM)
            and bool((loop.generator.weight == 0).all()), f"{arm}: pass embedding shape or H not 0 at init")
    flat = loop.generator.bias.detach()
    worst, stds = 0.0, []
    for expert in flat.chunk(MIXTURE_EXPERTS):
        layers, used = hypernet_slices(expert, len(loop.blocks), OUROBOROS_RANK)
        require(used == expert.numel(), f"{arm}: expert factors cover {used} of {expert.numel()} values")
        bases = [({target: down.view(OUROBOROS_RANK, -1) for target, (down, _) in layer.items()},
                  {target: up.view(-1, OUROBOROS_RANK) for target, (_, up) in layer.items()}) for layer in layers]
        gram, std = check_ouroboros_bases(arm, loop, bases)
        worst, stds = max(worst, gram), stds + [std]
    require(len({tuple(expert[:8].tolist()) for expert in flat.chunk(MIXTURE_EXPERTS)}) == MIXTURE_EXPERTS,
            f"{arm}: experts share their initial bases")
    router = loop.router.weight.detach().double()
    require(router.shape == (MIXTURE_EXPERTS, train.HIDDEN_SIZE) and loop.router.top_k == MIXTURE_TOP_K
            and abs(router.std().item() / train.INIT_STD - 1) < std_bound(router.numel())
            and bool((loop.router.expert_bias == 0).all()), f"{arm}: router shape, top_k, init or selection bias")
    print(f"{arm}: {MIXTURE_EXPERTS} hypernetworks, top {MIXTURE_TOP_K}; H 0, bases from b_k: worst |A A^T - I| "
          f"{worst:.1e}, B std {min(stds):.4f}-{max(stds):.4f}; router std {router.std().item():.4f}")


def check_dca_init(arm: str, loop: nn.Module) -> None:
    """Pass: the mixture's init; each read has b 1, w 0 and an initial LayerNorm over the right entries, and the key and
    value input LayerNorms are initial, so that the arm starts as the mixture."""
    check_ouroboros_mixture_init(arm, loop)
    counts = [1 + step + layer for step in range(loop.passes) for layer in range(len(loop.blocks))]
    reads = [(read, (3, count)) for read, count in zip(loop.reads, counts, strict=True)]
    for read, (outputs, count) in [*reads, (loop.output_read, (1, 1 + loop.passes))]:
        require(read.bias.shape == (outputs, count, train.HIDDEN_SIZE) and bool((read.bias == 1).all())
                and bool((read.weight == 0).all()) and bool((read.norm_gain == 1).all())
                and bool((read.norm_bias == 0).all()) and read.weight.shape == (outputs, train.HIDDEN_SIZE),
                f"{arm}: DCA read of {outputs} x {count} entries not at its init (b 1, w 0, gain 1, shift 0)")
    require(all(is_initial_output_norm(norm) for block in loop.blocks for norm in (block.ln_key, block.ln_value)),
            f"{arm}: DCA key and value input norms are not initial LayerNorms")
    print(f"{arm}: DCA reads over {counts[0]}-{counts[-1]} entries, output read over {1 + loop.passes}; b 1, w 0")


def check_ouroboros_hypernet_init(arm: str, loop: nn.Module) -> None:
    """Pass: the Ouroboros controller, e_t N(0, 1), H = 0 and b = Ouroboros's initial A and B, so every pass
    starts with the same bases; the blocks hold no bases of their own."""
    check_ouroboros_controller_init(arm, loop)
    require(all(not hasattr(block, "lora_down") and not hasattr(block, "lora_up") for block in loop.blocks),
            f"{arm}: looped layers keep Ouroboros bases besides the generator")
    require(loop.pass_embedding.shape == (loop.passes, HYPERNET_EMBEDDING_DIM),
            f"{arm}: pass embedding shape {tuple(loop.pass_embedding.shape)}")
    spread = loop.pass_embedding.detach().double().std().item()
    require(0.5 < spread < 1.5, f"{arm}: pass embedding std {spread:.3f}, expected about 1")
    require(bool((loop.generator.weight == 0).all()), f"{arm}: generator weight H not 0 at init")
    first = hypernet_factors(loop, 0, OUROBOROS_RANK)
    bases = [({target: down for target, (down, _) in layer.items()}, {target: up for target, (_, up) in layer.items()})
             for layer in first]
    worst_gram, up_std = check_ouroboros_bases(arm, loop, bases)
    print(f"{arm}: Ouroboros r {OUROBOROS_RANK}, scale {OUROBOROS_SCALING}; hypernetwork E {HYPERNET_EMBEDDING_DIM}, "
          f"H 0, e_t std {spread:.3f}; bases from b: A max |A A^T - I| {worst_gram:.1e}, B std {up_std:.4f}")


def check_parcae_init(arm: str, loop: nn.Module) -> None:
    """Pass: every singular value of C equals the official init's gain INIT_STD * sqrt(width), B is I, A is 1 and every
    channel keeps PARCAE_INIT_DECAY."""
    keep = torch.exp(-F.softplus(loop.dt_bias.detach().double()) * torch.exp(loop.log_A.detach().double()))
    require(bool((loop.log_A == 0).all()) and bool((loop.B == torch.eye(train.HIDDEN_SIZE)).all()),
            f"{arm}: Parcae A or B not at their init")
    require(bool(((keep - PARCAE_INIT_DECAY).abs() < 1e-6).all()), f"{arm}: Parcae keep factor {keep.tolist()}")
    gain = INIT_STD * math.sqrt(train.HIDDEN_SIZE)
    singular = torch.linalg.svdvals(loop.C.detach().double())
    require(bool(((singular / gain - 1).abs() < 1e-5).all()),
            f"{arm}: Parcae C singular values {singular.min():.4f}-{singular.max():.4f}, expected all {gain:.4f}")


def check_reinject_init(arm: str, loop: nn.Module) -> None:
    mix = torch.sigmoid(loop.mix_logit).item()
    require(abs(mix - 0.99) < 1e-3, f"{arm}: initial mixing weight {mix:.4f}, expected 0.99 (arXiv:2610.00673)")


def require_normal_init(arm: str, name: str, values: Tensor) -> None:
    std = values.detach().double().std().item()
    require(abs(std / INIT_STD - 1) < std_bound(values.numel()), f"{arm}: {name} std {std:.4f}, expected {INIT_STD}")


def check_grt_init(arm: str, loop: nn.Module) -> None:
    """Pass: projections N(0, INIT_STD), norm gains 1, gate bias GRT_GATE_BIAS and noise std GRT_NOISE_STD."""
    for name in ("project", "gate_hidden", "gate_out"):
        require_normal_init(arm, name, getattr(loop, name).weight)
    gains = (loop.state_norm.weight, loop.input_norm.weight, loop.joint_norm.weight)
    require(all(bool((gain == 1).all()) for gain in gains), f"{arm}: GRT norm gains not 1")
    require(bool((loop.gate_out.bias == GRT_GATE_BIAS).all()), f"{arm}: GRT gate bias {loop.gate_out.bias.tolist()}")
    require_constants(arm, "GRT", (train.GRT_NOISE_STD,), (GRT_NOISE_STD,))


def check_hyperloop_init(arm: str, loop: nn.Module) -> None:
    """Pass: weights and loop embedding N(0, INIT_STD), biases 0, gates HYPERLOOP_GATE, norm gains 1, n streams."""
    require_normal_init(arm, "Hyperloop weight", loop.weight)
    require_normal_init(arm, "Hyperloop loop embedding", loop.loop_embedding)
    require(bool((loop.bias == 0).all()) and bool((loop.norm_weight == 1).all()), f"{arm}: Hyperloop bias or norm init")
    require(bool((loop.gate == torch.tensor(HYPERLOOP_GATE)).all()) and loop.streams == HYPERLOOP_STREAMS,
            f"{arm}: Hyperloop gate {loop.gate.flatten().tolist()[:3]}, {loop.streams} streams")


def check_mesh_init(arm: str, loop: nn.Module) -> None:
    """Pass: routers N(0, INIT_STD) with bias 0 over passes + 3 slots."""
    require_normal_init(arm, "MeSH router weight", loop.router_weight)
    require(bool((loop.router_bias == 0).all()) and loop.slots == loop.passes + 3, f"{arm}: MeSH bias or slots")


def check_protocol() -> None:
    """Pass: train.py has the training protocol of the reported runs."""
    actual = (train.LR, train.WEIGHT_DECAY, train.WARMUP_STEPS, train.BATCH_SIZE, train.GRAD_CLIP_NORM, train.EPOCHS,
              train.CONTEXT_LENGTH, train.HIDDEN_SIZE, train.NUM_HEADS, train.WINDOW_SIZE, train.INIT_STD)
    expected = (1e-2, 0.01, 500, 640, 1.0, 3, 128, 16, 4, 16, INIT_STD)
    require(actual == expected, f"protocol {actual}, expected {expected}")


INIT_CHECKS = {
    "parcae": check_parcae_init, "grt": check_grt_init, "hyperloop": check_hyperloop_init,
    "ouroboros": check_ouroboros_init, "loom": check_loom_init, "hypernet": check_hypernet_init,
    "reinject": check_reinject_init, "ouroboros_hypernet": check_ouroboros_hypernet_init,
    "ouroboros_mixture": check_ouroboros_mixture_init, "ouroboros_mixture_dca": check_dca_init,
}


def check_structure(arm: str) -> None:
    """Pass: parameter count, weight-decay exemptions, inits, branches, layer order, types and sharing as specified."""
    spec = train.ARMS[arm]
    unique_layers, width = spec.unique_layers, train.HIDDEN_SIZE
    model = train.build_model(spec, VOCAB_SIZE)
    order = train.layer_order(unique_layers, spec.passes)
    blocks = applied_blocks(model)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    peri_ln_params = (unique_layers - 2) * 2 * 2 * width if spec.peri_ln else 0  # 2 output LayerNorms per looped layer
    expected = (FOUR_LAYER_PARAMS + (unique_layers - 4) * PARAMS_PER_LAYER + loop_parameter_count(spec)
                + peri_ln_params + mamba3_xielu_params(spec))
    require(parameter_count == expected, f"{arm}: {parameter_count} params, expected {expected}")
    no_decay = {name for name, parameter in model.named_parameters() if getattr(parameter, "_no_weight_decay", False)}
    require(no_decay == expected_no_decay(spec), f"{arm}: weight-decay exemptions {sorted(no_decay)}, expected "
            f"{sorted(expected_no_decay(spec))}")
    loop = model.transformer.h[1]
    if spec.loop == "mesh":
        check_mesh_init(arm, model.transformer.h[0])
    if spec.loop in INIT_CHECKS:
        INIT_CHECKS[spec.loop](arm, loop)
    check_branches(arm, blocks)
    require(len(blocks) == len(order), f"{arm}: {len(blocks)} layer positions, expected {len(order)}")
    types = [block.attn.attention.attention_type for block in blocks]
    alternating = ["global" if position % 2 == 0 else "local" for position in range(len(order))]
    expected_types = ["mamba3"] * len(order) if spec.mamba3 else alternating
    require(types == expected_types, f"{arm}: layer types {types}, expected {expected_types}")
    if spec.mamba3:
        check_mamba3_init(arm, model)
    if spec.xielu:
        check_xielu_init(arm, model)
    distinct = {id(block) for block in blocks}
    require(len(distinct) == unique_layers, f"{arm}: {len(distinct)} distinct layers, expected {unique_layers}")
    for position, index in enumerate(order):
        require(blocks[position] is blocks[order.index(index)], f"{arm}: position {position} is not layer {index}")
    require(model.config.use_cache is False, f"{arm}: the key/value cache must be off")
    print(f"{arm}: {parameter_count} params, {unique_layers} unique layers, effective depth {len(order)}, order "
          f"{order}")


def check_mamba3_init(arm: str, model: nn.Module) -> None:
    """Pass: no position embedding; projections N(0, INIT_STD), B and C norms and biases and D at 1, dt_bias the
    inverse softplus of dt in [MAMBA_DT_MIN, MAMBA_DT_MAX] in every layer."""
    require(isinstance(model.transformer.wpe, train.NoPositions), f"{arm}: Mamba-3 with a position embedding")
    mixers = [module for module in model.modules() if isinstance(module, train.Mamba3Attention)]
    require(len(mixers) == train.ARMS[arm].unique_layers, f"{arm}: {len(mixers)} Mamba-3 layers")
    for mixer in mixers:
        for linear in (mixer.q_proj, mixer.k_proj, mixer.v_proj, mixer.extra_proj, mixer.out_proj):
            values = linear.weight.detach().double()
            require(linear.bias is None and abs(values.std().item() / train.INIT_STD - 1) < std_bound(values.numel()),
                    f"{arm}: Mamba-3 projection std {values.std().item():.4f} or a bias")
        ones = (mixer.b_norm_weight, mixer.c_norm_weight, mixer.b_bias, mixer.c_bias, mixer.d_skip)
        require(all(bool((value == 1).all()) for value in ones), f"{arm}: Mamba-3 norms, biases or D not 1 at init")
        dt = F.softplus(mixer.dt_bias.detach().double())
        require(bool((dt > 0.99 * MAMBA_DT_MIN).all() and (dt < 1.01 * MAMBA_DT_MAX).all()),
                f"{arm}: Mamba-3 initial dt {dt.tolist()}")
    print(f"{arm}: Mamba-3 in {len(mixers)} layers, projections std {train.INIT_STD}, biases and D 1, dt in "
          f"[{MAMBA_DT_MIN}, {MAMBA_DT_MAX}], no position embedding")


def check_xielu_init(arm: str, model: nn.Module) -> None:
    """Pass: an XIELU with alpha_p = alpha_n = XIELU_ALPHA_INIT in every MLP, and its values by hand."""
    acts = [module for module in model.modules() if isinstance(module, train.XIELU)]
    require(len(acts) == train.ARMS[arm].unique_layers, f"{arm}: {len(acts)} xIELU modules")
    values = torch.linspace(-8, 8, 4001, dtype=torch.float64)
    for act in acts:
        require(bool((act.alphas() - XIELU_ALPHA_INIT).abs().max() < 1e-6), f"{arm}: xIELU alphas {act.alphas()}")
        error = relative_error(act.double()(values), xielu_by_hand(act, values))
        require(error < 1e-12, f"{arm}: xIELU vs its equation, rel err {error:.1e}")
        act.float()
    print(f"{arm}: xIELU in {len(acts)} MLPs, alphas {XIELU_ALPHA_INIT}")


def is_initial_output_norm(norm: nn.Module) -> bool:
    return (isinstance(norm, nn.LayerNorm) and norm.normalized_shape == (train.HIDDEN_SIZE,)
            and norm.eps == GPT_NEO_LAYER_NORM_EPS and norm.weight is not None and norm.bias is not None
            and bool((norm.weight == 1).all()) and bool((norm.bias == 0).all()))


def check_branches(arm: str, blocks: list[nn.Module]) -> None:
    """Pass: only looped layers change their branches: scale 1/passes or 1, initial Peri-LN output norms or none."""
    spec = train.ARMS[arm]
    changed = spec.residual_scale or spec.peri_ln
    expected_scale = 1.0 / spec.passes if spec.residual_scale else 1.0
    for position, block in enumerate(blocks):
        looped = 0 < position < len(blocks) - 1
        require(isinstance(block, train.LoopedBlock) == (changed and looped),
                f"{arm}: layer position {position} is {type(block).__name__}")
        if not isinstance(block, train.LoopedBlock):
            continue
        require(block.branch_scale == expected_scale,
                f"{arm}: position {position} residual branch scale {block.branch_scale}, expected {expected_scale}")
        for norm in (block.attn_out_norm, block.mlp_out_norm):
            if spec.peri_ln:
                require(is_initial_output_norm(norm),
                        f"{arm}: position {position} output norm {norm} is not a LayerNorm with gain 1 and bias 0")
            else:
                require(isinstance(norm, nn.Identity), f"{arm}: position {position} has an output norm")


def move_off_init(model: nn.Module) -> None:
    """Moves the parameters away from the init, where some terms of a formula vanish (B = I, alpha = 0.01, gain 1)."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, train.ReinjectedLoop):
                module.mix_logit.fill_(0.0)  # w = 0.5, so both terms of the mix carry weight
            elif isinstance(module, train.HyperLoop):
                module.gate.fill_(1.0)
                module.bias.normal_(0.0, 0.5)
                module.norm_weight.add_(torch.randn_like(module.norm_weight) * 0.3)
            elif isinstance(module, train.ParcaeLoop):
                for parameter in (module.log_A, module.dt_bias, module.B, module.input_norm.weight,
                                  module.input_norm.bias):
                    parameter.add_(torch.randn_like(parameter) * 0.3)
            elif isinstance(module, train.MeSHLoop):
                module.router_weight.normal_(0.0, 0.5)
                module.router_bias.normal_(0.0, 0.5)
            elif isinstance(module, train.OuroborosLoop):
                module.heads.normal_(0.0, 0.5)
                module.gate.weight.normal_(0.0, 0.3)
                module.gate.bias.normal_(0.0, 1.0)
                module.step_norm_weight.add_(torch.randn_like(module.step_norm_weight) * 0.3)
                if isinstance(module, train.DCAMixtureLoop):
                    for read in (*module.reads, module.output_read):
                        for parameter in (read.bias, read.norm_gain, read.norm_bias):
                            parameter.add_(torch.randn_like(parameter) * 0.3)
                        read.weight.normal_(0.0, 0.1)
                    for block in module.blocks:
                        for norm in (block.ln_key, block.ln_value):
                            norm.weight.add_(torch.randn_like(norm.weight) * 0.3)
                            norm.bias.normal_(0.0, 0.3)
                if isinstance(module, train.MixtureOuroborosLoop):
                    module.router.weight.normal_(0.0, 0.5)
                    module.router.expert_bias.normal_(0.0, 0.05)
                if isinstance(module, train.HyperOuroborosLoop):
                    module.generator.bias.normal_(0.0, 0.1)
                    # |e_t| is about 2, so H e_t moves each base entry by about 0.1 and every pass differs.
                    module.generator.weight.normal_(0.0, 0.05)
                    continue
                for block in module.blocks:
                    for base in (*block.lora_down.values(), *block.lora_up.values()):
                        base.normal_(0.0, 0.1)  # makes the delta the size of the base weights
            elif isinstance(module, train.HyperLoRALoop):
                # Factor entries about 0.07 make c B_t A_t about 0.04, the size of the base weights.
                module.generator.weight.normal_(0.0, 0.03)
                module.generator.bias.normal_(0.0, 0.03)
            elif isinstance(module, train.RoutedExperts):
                module.routers.normal_(0.0, 0.5)
                module.expert_bias.normal_(0.0, 0.05)
                module.fc_bias.normal_(0.0, 0.1)
                module.proj_bias.normal_(0.0, 0.1)
            elif isinstance(module, train.Mamba3Attention):
                for parameter in (module.b_norm_weight, module.c_norm_weight, module.b_bias, module.c_bias,
                                  module.d_skip, module.dt_bias):
                    parameter.add_(torch.randn_like(parameter) * 0.1)
                # z, dt, A, lambda and theta differ per token; std 0.2 grows fp32 rounding 20x in every fp32 model.
                module.extra_proj.weight.normal_(0.0, 0.05)
            elif isinstance(module, train.XIELU):
                for parameter in (module.raw_alpha_p, module.raw_alpha_n):
                    parameter.add_(torch.randn_like(parameter) * 0.1)
            elif isinstance(module, train.GainNorm):
                module.gain.add_(torch.randn_like(module.gain) * 0.3)
            elif isinstance(module, train.GRTLoop):
                for linear in (module.project, module.gate_hidden, module.gate_out):
                    linear.weight.normal_(0.0, 0.3)
                module.gate_out.bias.normal_(0.0, 1.0)
                for norm in (module.state_norm, module.input_norm, module.joint_norm):
                    norm.weight.add_(torch.randn_like(norm.weight) * 0.3)
            elif isinstance(module, train.LoopedBlock) and isinstance(module.attn_out_norm, nn.LayerNorm):
                for norm in (module.attn_out_norm, module.mlp_out_norm):
                    norm.weight.add_(torch.randn_like(norm.weight) * 0.3)
                    norm.bias.normal_(0.0, 0.3)


def layer_norm_by_hand(norm: nn.Module, values: Tensor) -> Tensor:
    centered = values - values.mean(-1, keepdim=True)
    normed = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + GPT_NEO_LAYER_NORM_EPS)
    return normed * norm.weight + norm.bias


def gain_layer_norm_by_hand(values: Tensor, gain: Tensor) -> Tensor:
    centered = values - values.mean(-1, keepdim=True)
    return centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + train.LAYER_NORM_EPS) * gain


def xielu_by_hand(act: nn.Module, values: Tensor) -> Tensor:
    """arXiv:2411.13010: alpha_p x^2 + 0.5 x for x > 0, else alpha_n (e^x - 1 - x) + 0.5 x."""
    alpha_p = F.softplus(act.raw_alpha_p)
    alpha_n = XIELU_BETA_N + F.softplus(act.raw_alpha_n)
    below = values.clamp(max=0.0)
    return torch.where(values > 0, alpha_p * values ** 2, alpha_n * (torch.expm1(below) - below)) + 0.5 * values


def activation_by_hand(act: nn.Module, values: Tensor) -> Tensor:
    return xielu_by_hand(act, values) if isinstance(act, train.XIELU) else gelu_new_by_hand(values)


def gelu_new_by_hand(values: Tensor) -> Tensor:
    return 0.5 * values * (1 + torch.tanh(math.sqrt(2 / math.pi) * (values + 0.044715 * values ** 3)))


def block_by_hand(block: nn.Module, hidden: Tensor, mask: Tensor, scale: float, peri_ln: bool) -> Tensor:
    """x + s Norm(Branch(LN(x))): s = 1/N (arXiv:2606.18524v3, Table 3), Peri-LN Norm (arXiv:2502.02732v3, Eq. 3)."""
    def out_norm(norm: nn.Module, values: Tensor) -> Tensor:
        return layer_norm_by_hand(norm, values) if peri_ln else values

    attn_output = block.attn(block.ln_1(hidden), attention_mask=mask)[0]
    hidden = hidden + scale * out_norm(block.attn_out_norm, attn_output)
    return hidden + scale * out_norm(block.mlp_out_norm, block.mlp(block.ln_2(hidden)))


def projected_layer_by_hand(block: nn.Module, hidden: Tensor, mask: Tensor, project: Projection) -> Tensor:
    """One Peri-LN GPT-Neo layer with each linear applied as project(target, inputs, linear)."""
    attention = block.attn.attention
    normed = block.ln_1(hidden)
    query, key, value = (attention._split_heads(project(name, normed, getattr(attention, f"{name}_proj")),
                                                attention.num_heads, attention.head_dim) for name in "qkv")
    merged = attention._merge_heads(attention._attn(query, key, value, mask)[0], attention.num_heads,
                                    attention.head_dim)
    hidden = hidden + layer_norm_by_hand(block.attn_out_norm, project("out", merged, attention.out_proj))
    feed_forward = block.mlp.act(project("fc", block.ln_2(hidden), block.mlp.c_fc))
    return hidden + layer_norm_by_hand(block.mlp_out_norm, project("proj", feed_forward, block.mlp.c_proj))


def check_unrolled(arm: str, batch: Tensor) -> None:
    """Pass: off init, the looped model's logits equal its unique stock blocks applied by hand in the looped order."""
    spec = train.ARMS[arm]
    model = stock_copy(build(arm, batch.shape[0]))
    move_off_init(model)
    unique_layers, passes = spec.unique_layers, spec.passes
    order = train.layer_order(unique_layers, passes)
    blocks = applied_blocks(model)
    unique = [blocks[order.index(index)] for index in range(unique_layers)]
    looped = unique[1:-1]
    loop = model.transformer.h[0 if spec.loop == "mesh" else 1]
    changed_branches = spec.residual_scale or spec.peri_ln
    scale = 1.0 / passes if spec.residual_scale else 1.0
    mask = causal_mask(batch.shape[1])

    def layer(index: int, hidden: Tensor) -> Tensor:
        if changed_branches and 0 < index < unique_layers - 1:
            return block_by_hand(unique[index], hidden, mask, scale, spec.peri_ln)
        return unique[index](hidden, attention_mask=mask)[0]

    def middle(hidden: Tensor) -> Tensor:
        for index in range(1, unique_layers - 1):
            hidden = layer(index, hidden)
        return hidden

    with torch.no_grad():
        logits = model(input_ids=batch).logits
        embeddings = model.transformer.wte(batch) + model.transformer.wpe(torch.arange(batch.shape[1], device=DEVICE))
        if spec.loop == "mesh":
            hidden = mesh_by_hand(loop, lambda values: layer(0, values), middle, embeddings)
        else:
            hidden = loop_by_hand(spec, loop, looped, middle, layer(0, embeddings), mask)
        manual = model.lm_head(model.transformer.ln_f(layer(unique_layers - 1, hidden)))
    error = relative_error(logits, manual)
    require(error < RELATIVE_TOLERANCE, f"{arm}: looped model vs hand-unrolled blocks, rel err {error:.1e}")
    print(f"{arm}: looped model = stock blocks unrolled by hand, logits rel err {error:.1e}")


def loop_by_hand(spec: train.Arm, loop: nn.Module, looped: list[nn.Module], middle: Callable[[Tensor], Tensor],
                 loop_input: Tensor, mask: Tensor) -> Tensor:
    """The output of every loop module except MeSH, written from its paper."""
    if spec.loop == "plain":
        hidden = loop_input
        for _ in range(spec.passes):
            hidden = middle(hidden)
        return hidden
    if spec.loop in LOOPS_OVER_MIDDLE:
        return LOOPS_OVER_MIDDLE[spec.loop](loop, middle, loop_input)
    return LOOPS_OVER_BLOCKS[spec.loop](loop, looped, loop_input, mask)


def reinject_by_hand(loop: nn.Module, middle: Callable[[Tensor], Tensor], loop_input: Tensor) -> Tensor:
    """Marchenko et al. 2026, Eq. 1: z_t = w e + (1 - w) h_{t-1} for every pass after the first."""
    mix, hidden = torch.sigmoid(loop.mix_logit), loop_input
    for pass_index in range(loop.passes):
        if pass_index > 0:
            hidden = mix * loop_input + (1 - mix) * hidden
        hidden = middle(hidden)
    return hidden


def hyperloop_by_hand(loop: nn.Module, middle: Callable[[Tensor], Tensor], loop_input: Tensor) -> Tensor:
    """Zeitoun et al. 2026 (arXiv:2604.21254), Sec. 3, one stream and one pass at a time."""
    stream_count = loop.streams
    streams = [loop_input.clone() for _ in range(stream_count)]
    for pass_index in range(loop.passes):
        flat = torch.cat(streams, dim=-1)
        flat = flat * torch.rsqrt(flat.square().mean(-1, keepdim=True) + torch.finfo(flat.dtype).eps)
        flat = flat * loop.norm_weight[pass_index]
        gates = []
        for kind in range(3):  # pre, post, res
            raw = flat @ loop.weight[pass_index, kind].T
            gates.append(torch.sigmoid(loop.gate[pass_index, kind] * raw + loop.bias[pass_index, kind]))
        read, write, keep = gates
        output = middle(sum(read[..., stream:stream + 1] * streams[stream] for stream in range(stream_count)))
        output = output + loop.loop_embedding[pass_index]
        streams = [keep[..., stream:stream + 1] * streams[stream] + 2 * write[..., stream:stream + 1] * output
                   for stream in range(stream_count)]
    return sum(streams) / stream_count


def parcae_by_hand(loop: nn.Module, middle: Callable[[Tensor], Tensor], loop_input: Tensor) -> Tensor:
    """Prairie et al. 2026 (arXiv:2604.12946): x <- A_bar x + B_bar e, x <- F(x), output C x, in matrix form."""
    norm = loop.input_norm
    injected = F.layer_norm(loop_input, (loop_input.shape[-1],), norm.weight, norm.bias, train.LAYER_NORM_EPS)
    step = F.softplus(loop.dt_bias)
    a_bar = torch.diag(torch.exp(step * -torch.exp(loop.log_A)))
    b_bar = torch.diag(step) @ loop.B
    state = loop.initial_state(loop_input)
    for _ in range(loop.passes):
        state = middle(state @ a_bar.T + injected @ b_bar.T)
    return state @ loop.C.T


def mesh_by_hand(loop: nn.Module, first: Callable[[Tensor], Tensor], middle: Callable[[Tensor], Tensor],
                 embeddings: Tensor) -> Tensor:
    """Yu et al. 2026 (arXiv:2510.07739), Eqs. 2-5 with an explicit slot buffer, as the official code runs them."""
    slots = loop.slots
    memory = [embeddings] + [torch.zeros_like(embeddings) for _ in range(slots - 1)]
    state = embeddings
    for step in range(loop.passes + 1):
        output = first(state) if step == 0 else middle(state)
        weight, bias = loop.router_weight[step], loop.router_bias[step]
        write = torch.softmax(state @ weight[:slots].T + bias[:slots], dim=-1)
        read = torch.softmax(state @ weight[slots:].T + bias[slots:], dim=-1)
        memory = [memory[slot] + output * write[..., slot:slot + 1] for slot in range(slots)]
        state = sum(memory[slot] * read[..., slot:slot + 1] for slot in range(slots))
    return state


def per_token_projection(experts: list[dict[str, tuple[Tensor, Tensor]]], weights: Tensor | None, style: Tensor,
                         heads: Tensor) -> Projection:
    """Applies W + c sum_k w_k B_k diag(delta) A_k built per token, with delta = W_lk style and (A_k, B_k) =
    experts[k][target]; one expert with weight 1 when weights is None."""
    def project(target: str, inputs: Tensor, linear: nn.Module) -> Tensor:
        delta = style @ heads[LOW_RANK_TARGETS.index(target)].T
        change = torch.zeros(*inputs.shape[:-1], *linear.weight.shape, dtype=inputs.dtype, device=inputs.device)
        for index, bases in enumerate(experts):
            down, up = bases[target]
            scaled = delta if weights is None else delta * weights[..., index:index + 1]
            change = change + torch.einsum("or,btr,ri->btoi", up, scaled, down)
        # alpha / set rank, as in the code; the paper's 16 / 32 = 0.5 assumes rank 32.
        weight = linear.weight + OUROBOROS_SCALING * change
        output = torch.einsum("btoi,bti->bto", weight, inputs)
        return output if linear.bias is None else output + linear.bias

    return project


def ouroboros_bases_by_hand(loop: nn.Module, blocks: list[nn.Module],
                            pass_index: int) -> list[list[dict[str, tuple[Tensor, Tensor]]]]:
    """Per looped layer, (A, B) per target of each expert: the layer's own; H e_t + b of a generator; or, with a
    router, H_k e_t + b_k of each of MIXTURE_EXPERTS generators stacked in one."""
    if hasattr(loop, "router"):
        flat = loop.generator.weight @ loop.pass_embedding[pass_index] + loop.generator.bias
        experts = []
        for part in flat.chunk(MIXTURE_EXPERTS):
            layers, used = hypernet_slices(part, len(blocks), OUROBOROS_RANK)
            require(used == part.numel(), f"mixture expert factors cover {used} of {part.numel()} values")
            experts.append([{target: (down.view(OUROBOROS_RANK, -1), up.view(-1, OUROBOROS_RANK))
                             for target, (down, up) in layer.items()} for layer in layers])
        return [[expert[layer] for expert in experts] for layer in range(len(blocks))]
    if hasattr(loop, "generator"):
        return [[layer] for layer in hypernet_factors(loop, pass_index, OUROBOROS_RANK)]
    return [[{target: (block.lora_down[target], block.lora_up[target]) for target in LOW_RANK_TARGETS}]
            for block in blocks]


def mixture_route_by_hand(loop: nn.Module, tokens: Tensor) -> tuple[Tensor, Tensor]:
    """He et al. 2026 (arXiv:2610.01153, models/moe.py) routing: each token's top MIXTURE_TOP_K experts of
    sigmoid(x R^T) + b, weighted by their sigmoid scores over the sum. The choice uses fp64 scores in every dtype, so
    fp32 and fp64 copies choose the same experts."""
    router = loop.router
    scores = torch.sigmoid(tokens @ router.weight.T)
    keys = torch.sigmoid(tokens.double() @ router.weight.double().T) + router.expert_bias.double()
    chosen = keys.topk(MIXTURE_TOP_K, dim=-1).indices
    picked = torch.gather(scores, -1, chosen)
    return chosen, picked / picked.sum(-1, keepdim=True)


def mixture_weights_by_hand(loop: nn.Module, loop_input: Tensor) -> Tensor | None:
    """The routing weight of every expert per token (0 for the others); None without a router."""
    if not hasattr(loop, "router"):
        return None
    chosen, weights = mixture_route_by_hand(loop, loop_input)
    return weights.new_zeros(*weights.shape[:-1], MIXTURE_EXPERTS).scatter(-1, chosen, weights)


def grn_by_hand(read: nn.Module, entries: list[Tensor]) -> list[Tensor]:
    """GRN-v3 (arXiv:2502.06785, Fig. 3): norm, matmul with w, add b, ReLU, weighted sum, one read and entry at once."""
    outputs = []
    for output in range(read.weight.shape[0]):
        total = torch.zeros_like(entries[0])
        for index, entry in enumerate(entries):
            centered = entry - entry.mean(-1, keepdim=True)
            normed = centered * torch.rsqrt(centered.square().mean(-1, keepdim=True) + train.LAYER_NORM_EPS)
            normed = normed * read.norm_gain[output] + read.norm_bias[output]
            total = total + torch.relu((normed @ read.weight[output]).unsqueeze(-1) + read.bias[output, index]) * entry
        outputs.append(total)
    return outputs


def dca_layer_by_hand(block: nn.Module, inputs: list[Tensor], mask: Tensor, project: Projection) -> Tensor:
    """One Peri-LN layer with separate q, k and v inputs and the q input as the residual (arXiv:2502.06785, Fig. 4)."""
    attention = block.attn.attention
    projected = [project(target, layer_norm_by_hand(norm, values), linear) for target, linear, norm, values in zip(
        "qkv", (attention.q_proj, attention.k_proj, attention.v_proj), (block.ln_1, block.ln_key, block.ln_value),
        inputs)]
    if isinstance(attention, train.Mamba3Attention):
        extra = layer_norm_by_hand(block.ln_1, inputs[0]) @ attention.extra_proj.weight.T
        attended = mamba_by_hand(attention, *projected, extra)
    else:
        query, key, value = (attention._split_heads(tile, attention.num_heads, attention.head_dim)
                             for tile in projected)
        attended = attention._merge_heads(attention._attn(query, key, value, mask)[0], attention.num_heads,
                                          attention.head_dim)
    hidden = inputs[0] + layer_norm_by_hand(block.attn_out_norm, project("out", attended, attention.out_proj))
    feed_forward = activation_by_hand(block.mlp.act,
                                      project("fc", layer_norm_by_hand(block.ln_2, hidden), block.mlp.c_fc))
    return hidden + layer_norm_by_hand(block.mlp_out_norm, project("proj", feed_forward, block.mlp.c_proj))


def ouroboros_by_hand(loop: nn.Module, blocks: list[nn.Module], loop_input: Tensor, mask: Tensor) -> Tensor:
    """Jaber and Jaber 2026 (arXiv:2604.02051), Alg. 1, Eqs. 2-5 as ouroboros_v2.py runs a step; no Ouroboros code."""
    batch, length, _ = loop_input.shape
    heads = loop.heads.view(len(blocks), len(LOW_RANK_TARGETS), -1, OUROBOROS_STYLE_DIM)
    weights = mixture_weights_by_hand(loop, loop_input)
    state = loop_input
    changes = [loop_input]
    for step in range(loop.passes):
        # h_bar: the causal form of the code's mean over positions.
        pooled = torch.stack([state[:, :position + 1].mean(1) for position in range(length)], dim=1)
        projected = F.silu(pooled @ loop.state_proj.weight.T + loop.state_proj.bias)
        step_embedding = loop.step_embedding.weight[step].expand(batch, length, OUROBOROS_STYLE_DIM)
        hidden = F.silu(torch.cat([projected, step_embedding], -1) @ loop.style_hidden.weight.T
                        + loop.style_hidden.bias)
        style = F.silu(hidden @ loop.style_out.weight.T + loop.style_out.bias)
        values, entries = state, list(changes)
        for layer, (block, experts) in enumerate(zip(blocks, ouroboros_bases_by_hand(loop, blocks, step))):
            project = per_token_projection(experts, weights, style, heads[layer])
            if hasattr(loop, "reads"):
                inputs = grn_by_hand(loop.reads[step * len(blocks) + layer], entries)
                entries.append(dca_layer_by_hand(block, inputs, mask, project) - inputs[0])
                values = values + entries[-1]
            else:
                values = projected_layer_by_hand(block, values, mask, project)
        new = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + OUROBOROS_STEP_NORM_EPS) \
            * loop.step_norm_weight[step]
        gate = torch.sigmoid(torch.cat([new, state], -1) @ loop.gate.weight.T + loop.gate.bias)
        changes.append(gate * new + (1 - gate) * state - state)
        state = gate * new + (1 - gate) * state
    return grn_by_hand(loop.output_read, changes)[0] if hasattr(loop, "reads") else state


def loom_expert_by_hand(mlp: nn.Module, inputs: Tensor, expert: int) -> Tensor:
    """One GPT-Neo MLP expert sliced from the stacked weights."""
    rows = slice(expert * LOOM_EXPERT_WIDTH, (expert + 1) * LOOM_EXPERT_WIDTH)
    hidden = gelu_new_by_hand(inputs @ mlp.fc_weight[rows].T + mlp.fc_bias[rows])
    return hidden @ mlp.proj_weight[:, rows].T + mlp.proj_bias[expert]


def loom_by_hand(loop: nn.Module, blocks: list[nn.Module], loop_input: Tensor, mask: Tensor) -> Tensor:
    """He et al. 2026 (arXiv:2610.01153), the MoE layer as models/moe.py routes it; no RoutedExperts code."""
    hidden = loop_input
    for pass_index in range(loop.passes):
        for block in blocks:
            mlp = block.mlp
            attn_output = block.attn(block.ln_1(hidden), attention_mask=mask)[0]
            hidden = hidden + layer_norm_by_hand(block.attn_out_norm, attn_output)
            inputs = block.ln_2(hidden)
            scores = torch.sigmoid(inputs @ mlp.routers[pass_index].T)
            chosen = torch.topk(scores + mlp.expert_bias, LOOM_ROUTED_TOP_K, dim=-1).indices
            weights = torch.gather(scores, -1, chosen)
            weights = weights / weights.sum(-1, keepdim=True)
            outputs = torch.stack([loom_expert_by_hand(mlp, inputs, expert)
                                   for expert in range(LOOM_ROUTED_EXPERTS + LOOM_SHARED_EXPERTS)], dim=-2)
            picked = torch.gather(outputs, -2, chosen.unsqueeze(-1).expand(*chosen.shape, outputs.shape[-1]))
            feed_forward = (weights.unsqueeze(-1) * picked).sum(-2) + outputs[..., LOOM_ROUTED_EXPERTS:, :].sum(-2)
            hidden = hidden + layer_norm_by_hand(block.mlp_out_norm, feed_forward)
    return hidden


def factored_projection(factors: dict[str, tuple[Tensor, Tensor]]) -> Projection:
    """Applies W + c B_t A_t for each target."""
    def project(target: str, inputs: Tensor, linear: nn.Module) -> Tensor:
        down, up = factors[target]
        output = inputs @ (linear.weight + (HYPERNET_SCALING * up) @ down).T
        return output if linear.bias is None else output + linear.bias

    return project


def hypernet_by_hand(loop: nn.Module, blocks: list[nn.Module], loop_input: Tensor, mask: Tensor) -> Tensor:
    """Per pass and looped layer, each weight W + c B_t A_t from hypernet_factors, without HyperLoRALoop code."""
    hidden = loop_input
    for pass_index in range(loop.passes):
        for block, factors in zip(blocks, hypernet_factors(loop, pass_index)):
            hidden = projected_layer_by_hand(block, hidden, mask, factored_projection(factors))
    return hidden


def grt_by_hand(loop: nn.Module, middle: Callable[[Tensor], Tensor], loop_input: Tensor) -> Tensor:
    """Hegazy et al. 2026 (arXiv:2608.15062), Eqs. 2-5 as the official model.py runs a step (gains only, tau = 1)."""
    noise = loop.noise(loop_input)
    state = loop_input
    for pass_index in range(loop.passes):
        state_noise = 0.0 if noise is None else noise[0][pass_index]
        gate_noise = 0.0 if noise is None else noise[1][pass_index].unsqueeze(-1)
        output = middle(torch.cat([state + state_noise, loop_input], dim=-1) @ loop.project.weight.T)
        joint = gain_layer_norm_by_hand(torch.cat([gain_layer_norm_by_hand(state, loop.state_norm.weight),
                                                   gain_layer_norm_by_hand(loop_input, loop.input_norm.weight)],
                                                  dim=-1), loop.joint_norm.weight)
        hidden = F.silu(joint @ loop.gate_hidden.weight.T)
        gate = torch.sigmoid(hidden @ loop.gate_out.weight.T + loop.gate_out.bias + gate_noise)
        state = gate * state + (1 - gate) * output
    return state


# Loops that apply the stock middle layers as a whole, and loops that change the layers' insides.
LOOPS_OVER_MIDDLE = {"reinject": reinject_by_hand, "hyperloop": hyperloop_by_hand, "parcae": parcae_by_hand,
                     "grt": grt_by_hand}
LOOPS_OVER_BLOCKS = {"ouroboros": ouroboros_by_hand, "loom": loom_by_hand, "hypernet": hypernet_by_hand,
                     "ouroboros_hypernet": ouroboros_by_hand, "ouroboros_mixture": ouroboros_by_hand,
                     "ouroboros_mixture_dca": ouroboros_by_hand}


def zero_grads_at_init(arm: str, names: Iterable[str]) -> set[str]:
    """Parameters whose gradient is exactly 0 at init."""
    loop = train.ARMS[arm].loop
    if loop == "hypernet":
        # B_t = 0 stops the gradient into A_t, and the zero B rows of the generator stop the rest into e_t.
        return {name for name in names if name.endswith(".pass_embedding")}
    if loop not in OUROBOROS_LOOPS:
        return set()
    # W_lk = 0 stops every gradient into the controller and delta = 0 into A and B (arXiv:2604.02051, Sec. 3.3),
    # so also into a generator of A and B, its pass embedding, and a router that weights the experts.
    blocked = (".lora_down.", ".lora_up.", ".state_proj.", ".step_embedding.", ".style_hidden.", ".style_out.",
               ".generator.", ".pass_embedding", ".router.",
               # w = 0 stops every gradient into the LayerNorm of a DCA read.
               ".norm_gain", ".norm_bias")
    return {name for name in names if any(part in name for part in blocked)}


def ouroboros_model_by_hand(stock: nn.Module, batch: Tensor) -> tuple[Tensor, Tensor]:
    """Logits and mean next-token loss of a stock copy with the loop as ouroboros_by_hand, in the copy's dtype."""
    mask = causal_mask(batch.shape[1])
    transformer = stock.transformer
    first, loop, last = transformer.h
    hidden = transformer.wte(batch) + transformer.wpe(torch.arange(batch.shape[1], device=DEVICE))
    hidden = last(ouroboros_by_hand(loop, list(loop.blocks), first(hidden, attention_mask=mask)[0], mask),
                  attention_mask=mask)[0]
    logits = stock.lm_head(transformer.ln_f(hidden))
    return logits, F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), batch[:, 1:].reshape(-1))


def ouroboros_by_hand_grads(exact: nn.Module, batch: Tensor) -> Gradients:
    exact.zero_grad(set_to_none=True)
    ouroboros_model_by_hand(exact, batch)[1].backward()
    return gradients(exact)


def check_ouroboros_reference(arm: str, batches: list[Tensor]) -> None:
    """Pass: at init and off init, the arm matches ouroboros_by_hand on a stock copy in loss, logits and gradients."""
    batch = batches[0]
    for off_init in (False, True):
        model = build(arm, batch.shape[0])
        if off_init:
            move_off_init(model)
        stock = stock_copy(model)
        if train.ARMS[arm].mamba3:
            # fp64 separates a wrong equation from the fp32 rounding that the Mamba-3 passes grow.
            exact = float64_copy(model)
            with torch.no_grad():
                exact_error = relative_error(exact(input_ids=batch).logits, ouroboros_model_by_hand(exact, batch)[0])
            require(exact_error < 1e-10, f"{arm} ({init_label(off_init)}): fp64 logits vs the equations by hand, rel "
                    f"err {exact_error:.1e}")
        model.zero_grad(set_to_none=True)
        output = model(input_ids=batch, labels=batch)
        output.loss.backward()
        grads = gradients(model)
        logits, loss = ouroboros_model_by_hand(stock, batch)
        loss.backward()
        reference = gradients(stock)
        logits_error = relative_error(output.logits, logits)
        loss_error = abs(output.loss.item() - loss.item()) / loss.item()
        errors = {name: relative_error(grads[name], reference[name]) for name in grads
                  if not shift_only(name, grads, reference)}
        worst_name = max(errors, key=errors.get)
        state = init_label(off_init)
        require(logits_error < RELATIVE_TOLERANCE and loss_error < RELATIVE_TOLERANCE,
                f"{arm} ({state}): vs the paper's equations by hand, logits rel err {logits_error:.1e}, loss "
                f"{loss_error:.1e}")
        failing = [name for name, error in errors.items() if error >= RELATIVE_TOLERANCE]
        ours, spread = rounding_bounds(model, batches, failing, ouroboros_by_hand_grads)
        for name in failing:
            require(ours[name] <= 2 * max(spread[name], RELATIVE_TOLERANCE),
                    f"{arm} ({state}): grad {name} vs the paper's equations by hand rel err {errors[name]:.1e}; vs "
                    f"fp64 by hand over {len(batches)} batches ours {ours[name]:.1e}, stock fp32 rounding range "
                    f"{spread[name]:.1e}")
            print(f"{arm} ({state}): grad {name} vs hand-written fp32 rel err {errors[name]:.1e} >= "
                  f"{RELATIVE_TOLERANCE:.0e}; vs hand-written fp64 over {len(batches)} batches {ours[name]:.1e} <= 2 x "
                  f"max(stock rounding range {spread[name]:.1e}, {RELATIVE_TOLERANCE:.0e})")
        zero = zero_gradient_names(grads)
        expected = set() if off_init else zero_grads_at_init(arm, grads)
        require(zero == expected, f"{arm} ({state}): zero gradients {sorted(zero)}, expected {sorted(expected)}")
        print(f"{arm} ({state}): = the paper's equations by hand (per-token weights built), logits rel err "
              f"{logits_error:.1e}, loss {loss_error:.1e}, worst grad rel err {errors[worst_name]:.1e} ({worst_name}); "
              f"{len(zero)} gradients exactly 0, as expected")


def require_one_graph(arm: str, model: nn.Module, batch: Tensor) -> None:
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(model)(input_ids=batch, labels=batch)
    require(explanation.graph_break_count == 0,
            f"{arm}: the compiled training forward has {explanation.graph_break_count} graph breaks "
            f"{[str(reason.reason) for reason in explanation.break_reasons]}")


def check_graph_breaks(arm: str, batch: Tensor) -> None:
    torch.manual_seed(0)
    model = train.build_model(train.ARMS[arm], VOCAB_SIZE).to(DEVICE)
    require_one_graph(arm, model, batch)
    print(f"{arm}: compiled training forward is one graph")


def low_rank_by_torch(inputs: Tensor, style: Tensor, weight: Tensor, bias: Tensor | None, down: Tensor, up: Tensor,
                      heads: Tensor, scale: float, mix: Tensor | None = None) -> Tensor:
    """x W^T + b + c ((x A^T) * (style H^T) * mix) B^T, mix 1 when None."""
    delta = style @ heads.T if mix is None else (style @ heads.T) * mix
    projected = inputs @ weight.T + scale * (((inputs @ down.T) * delta) @ up.T)
    return projected if bias is None else projected + bias


def qkv_by_torch(hidden: Tensor, style: Tensor, ln_weight: Tensor, ln_bias: Tensor, query_weight: Tensor,
                 key_weight: Tensor, value_weight: Tensor, query_down: Tensor, key_down: Tensor, value_down: Tensor,
                 query_up: Tensor, key_up: Tensor, value_up: Tensor, heads: Tensor, length: int, num_heads: int,
                 eps: float, scale: float, mix: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
    width, rank = hidden.shape[1], query_down.shape[0]
    normed = F.layer_norm(hidden, (width,), ln_weight, ln_bias, eps)
    outputs = []
    targets = ((query_weight, query_down, query_up), (key_weight, key_down, key_up),
               (value_weight, value_down, value_up))
    for index, (weight, down, up) in enumerate(targets):
        projected = low_rank_by_torch(normed, style, weight, None, down, up, heads[index * rank:(index + 1) * rank],
                                      scale, mix)
        outputs.append(projected.view(-1, length, num_heads, width // num_heads).transpose(1, 2))
    return tuple(outputs)


def out_by_torch(attention: Tensor, hidden: Tensor, style: Tensor, weight: Tensor, bias: Tensor, down: Tensor,
                 up: Tensor, heads: Tensor, norm_weight: Tensor, norm_bias: Tensor, eps: float, scale: float,
                 mix: Tensor | None = None) -> Tensor:
    merged = attention.transpose(1, 2).reshape(hidden.shape)
    branch = low_rank_by_torch(merged, style, weight, bias, down, up, heads, scale, mix)
    return hidden + F.layer_norm(branch, (hidden.shape[1],), norm_weight, norm_bias, eps)


def mlp_by_torch(hidden: Tensor, style: Tensor, ln_weight: Tensor, ln_bias: Tensor, fc_weight: Tensor,
                 fc_bias: Tensor, fc_down: Tensor, fc_up: Tensor, fc_heads: Tensor, proj_weight: Tensor,
                 proj_bias: Tensor, proj_down: Tensor, proj_up: Tensor, proj_heads: Tensor, norm_weight: Tensor,
                 norm_bias: Tensor, eps: float, norm_eps: float, scale: float, mix: Tensor | None = None,
                 alphas: Tensor | None = None) -> Tensor:
    width = hidden.shape[1]
    normed = F.layer_norm(hidden, (width,), ln_weight, ln_bias, eps)
    pre = low_rank_by_torch(normed, style, fc_weight, fc_bias, fc_down, fc_up, fc_heads, scale, mix)
    if alphas is None:
        activated = NewGELUActivation()(pre)
    else:
        below = pre.clamp(max=0.0)
        activated = (torch.where(pre > 0, alphas[0] * pre ** 2, alphas[1] * (torch.expm1(below) - below)) + 0.5 * pre)
    branch = low_rank_by_torch(activated, style, proj_weight, proj_bias, proj_down, proj_up, proj_heads, scale, mix)
    return hidden + F.layer_norm(branch, (width,), norm_weight, norm_bias, norm_eps)


def style_by_torch(pooled: Tensor, proj_weight: Tensor, proj_bias: Tensor, hidden_weight: Tensor, step_term: Tensor,
                   out_weight: Tensor, out_bias: Tensor) -> Tensor:
    return F.silu(F.silu(F.silu(pooled @ proj_weight.T + proj_bias) @ hidden_weight.T + step_term) @ out_weight.T
                  + out_bias)


def gate_by_torch(output: Tensor, state: Tensor, gamma: Tensor, weight: Tensor, bias: Tensor, eps: float) -> Tensor:
    normed = F.rms_norm(output, (output.shape[1],), gamma, eps)
    gate = torch.sigmoid(torch.cat([normed, state], -1) @ weight.T + bias)
    return gate * normed + (1 - gate) * state


def expert_inputs(rows: int, generator: torch.Generator, device: torch.device) -> tuple[Tensor, Tensor]:
    """Per token, MIXTURE_TOP_K distinct experts of MIXTURE_EXPERTS (int32) and weights summing to 1."""
    top = torch.rand(rows, MIXTURE_EXPERTS, generator=generator).topk(MIXTURE_TOP_K, -1)
    return top.indices.int().to(device), (top.values / top.values.sum(-1, keepdim=True)).to(device)


def dense_mix(experts: Tensor, weights: Tensor) -> Tensor:
    """The (M, MIXTURE_EXPERTS r) column weights of a routing: w_k on expert k's r columns, 0 elsewhere."""
    per_expert = weights.new_zeros(weights.shape[0], MIXTURE_EXPERTS).scatter(-1, experts.long(), weights)
    return per_expert.repeat_interleave(OUROBOROS_RANK, -1)


def expert_heads(heads: Tensor) -> Tensor:
    """H rows (targets r, S) as (targets MIXTURE_EXPERTS r, S): each target's r rows once per expert."""
    targets = heads.shape[0] // OUROBOROS_RANK
    return heads.view(targets, 1, OUROBOROS_RANK, -1).expand(-1, MIXTURE_EXPERTS, -1, -1).reshape(-1, heads.shape[1])


# The positions of B among each kernel's tensor inputs.
UP_POSITIONS = {"qkv": (10, 11, 12), "out": (6,), "mlp": (7, 12)}


def expert_kernel_inputs(name: str, tensors: list[Tensor]) -> list[Tensor]:
    """The tensor inputs of kernel name as the kernels take them with experts: each B as B^T."""
    return [tensor.t() if index in UP_POSITIONS[name] else tensor for index, tensor in enumerate(tensors)]


def with_experts(function: Callable, others: list, name: str) -> Callable:
    """The kernel op with its other inputs fixed, called with its tensors, then the expert weights, then the experts
    (grouped by ouroboros_kernel.group_tokens, which the check covers too)."""
    def call(*values: Tensor) -> Tensor:
        slots, block_pairs, weights = ouroboros_kernel.group_tokens(values[-1], values[-2], MIXTURE_EXPERTS)
        return function(*expert_kernel_inputs(name, list(values[:-2])), *others, slots=slots,
                        block_pairs=block_pairs, weights=weights)
    return call


def dense_with_experts(function: Callable, others: list, heads_at: tuple[int, ...]) -> Callable:
    """The torch form on one dense term of rank MIXTURE_EXPERTS r, called as with_experts: the H rows at heads_at
    repeated per expert, and the expert weights as column weights."""
    def call(*values: Tensor) -> Tensor:
        tensors = [expert_heads(tensor) if index in heads_at else tensor for index, tensor in enumerate(values[:-2])]
        return function(*tensors, *others, mix=dense_mix(values[-1], values[-2]))
    return call


def ouroboros_kernel_cases(device: torch.device, sequences: int, length: int, off_init: bool,
                           generator: torch.Generator, mixed: bool = False,
                           rank: int = OUROBOROS_RANK) -> list[tuple[str, Callable, Callable, list[Tensor], list]]:
    """(name, op, torch form, tensor inputs, other inputs) per Ouroboros kernel, at train.py's inits or off them, with
    bases of rank columns; mixed: the qkv, out and mlp kernels with MIXTURE_EXPERTS experts of rank columns each,
    MIXTURE_TOP_K of them per token (the expert weights the last tensor input, the experts the other input)."""
    width, style_dim, inner, heads = (train.HIDDEN_SIZE, OUROBOROS_STYLE_DIM, 4 * train.HIDDEN_SIZE, train.NUM_HEADS)
    columns = MIXTURE_EXPERTS * rank if mixed else rank
    rows = sequences * length

    def normal(*shape: int, std: float = 1.0) -> Tensor:
        return (torch.randn(*shape, generator=generator) * std).to(device)

    def gain(size: int) -> Tensor:
        return normal(size, std=0.3) + 1 if off_init else torch.ones(size, device=device)

    def bias(size: int, std: float = 0.3) -> Tensor:
        return normal(size, std=std) if off_init else torch.zeros(size, device=device)

    def linear(out_features: int, in_features: int) -> Tensor:
        bound = 1 / math.sqrt(in_features)
        return ((torch.rand(out_features, in_features, generator=generator) * 2 - 1) * bound).to(device)

    def bases(in_features: int, out_features: int) -> tuple[Tensor, Tensor]:
        if off_init:
            return normal(columns, in_features, std=0.3), normal(out_features, columns, std=0.3)
        down = nn.init.orthogonal_(torch.empty(columns, in_features), gain=1.0, generator=generator).to(device)
        return down, normal(out_features, columns, std=train.INIT_STD)

    def head_rows(targets: int) -> Tensor:
        if off_init:
            return normal(targets * rank, style_dim, std=0.5)
        return torch.zeros(targets * rank, style_dim, device=device)

    scale, eps = OUROBOROS_SCALING, GPT_NEO_LAYER_NORM_EPS
    hidden, style = normal(rows, width), F.silu(normal(rows, style_dim))
    qkv_bases = [bases(width, width) for _ in range(3)]
    qkv = [hidden, style, gain(width), bias(width), *[linear(width, width) for _ in range(3)],
           *[down for down, _ in qkv_bases], *[up for _, up in qkv_bases], head_rows(3)]
    attention = normal(sequences, heads, length, width // heads)
    out = [attention, hidden, style, linear(width, width), bias(width, 0.1), *bases(width, width), head_rows(1),
           gain(width), bias(width)]
    mlp = [hidden, style, gain(width), bias(width), linear(inner, width), bias(inner, 0.1), *bases(width, inner),
           head_rows(1), linear(width, inner), bias(width, 0.1), *bases(inner, width), head_rows(1), gain(width),
           bias(width)]
    style_inputs = [normal(rows, width), linear(2 * style_dim, width), normal(2 * style_dim, std=0.2),
                    linear(2 * style_dim, 2 * style_dim), normal(2 * style_dim), linear(style_dim, 2 * style_dim),
                    normal(style_dim, std=0.2)]
    gate_weight = normal(width, 2 * width, std=0.3) if off_init else torch.zeros(width, 2 * width, device=device)
    gate_bias = normal(width) if off_init else torch.full((width,), OUROBOROS_GATE_BIAS, device=device)
    gate = [normal(rows, width), hidden, gain(width), gate_weight, gate_bias]
    if mixed:
        experts, weights = expert_inputs(rows, generator, device)
        # The positions of the H rows among each kernel's tensor inputs.
        cases = [("qkv", ouroboros_kernel.ouroboros_qkv, qkv_by_torch, qkv, [length, heads, eps, scale], (13,)),
                 ("out", ouroboros_kernel.ouroboros_out, out_by_torch, out, [eps, scale], (7,)),
                 ("mlp", ouroboros_kernel.ouroboros_mlp, mlp_by_torch, mlp, [eps, eps, scale], (8, 13))]
        alphas = torch.tensor([0.9, 0.7], device=device)
        return [(f"{name} mixed", with_experts(op, others, name), dense_with_experts(by_torch, others, heads_at),
                 tensors + [weights], [experts]) for name, op, by_torch, tensors, others, heads_at in cases] + [
            ("mlp mixed xIELU", lambda *values: with_experts(
                lambda *inner, **routing: ouroboros_kernel.ouroboros_mlp(*inner, alphas=values[-3], **routing),
                [eps, eps, scale], "mlp")(*values[:-3], *values[-2:]),
             lambda *values: dense_with_experts(
                 lambda *inner, **mixing: mlp_by_torch(*inner, alphas=values[-3], **mixing),
                 [eps, eps, scale], (8, 13))(*values[:-3], *values[-2:]), mlp + [alphas, weights], [experts])]
    return [
        ("qkv", ouroboros_kernel.ouroboros_qkv, qkv_by_torch, qkv, [length, heads, eps, scale]),
        ("out", ouroboros_kernel.ouroboros_out, out_by_torch, out, [eps, scale]),
        ("mlp", ouroboros_kernel.ouroboros_mlp, mlp_by_torch, mlp, [eps, eps, scale]),
        ("mlp xIELU", lambda *values: ouroboros_kernel.ouroboros_mlp(*values[:-1], eps, eps, scale, alphas=values[-1]),
         lambda *values: mlp_by_torch(*values[:-1], eps, eps, scale, alphas=values[-1]),
         mlp + [torch.tensor([0.9, 0.7], device=device)], []),
        ("style", ouroboros_kernel.ouroboros_style, style_by_torch, style_inputs, []),
        ("gate", ouroboros_kernel.ouroboros_gate, gate_by_torch, gate, [OUROBOROS_STEP_NORM_EPS]),
    ]


def outputs_and_grads(function: Callable, tensors: list[Tensor], others: list,
                      cotangents: list[Tensor] | None) -> tuple[list[Tensor], list[Tensor]]:
    """Outputs and the gradients of all tensor inputs for the output cotangents (drawn at random when None)."""
    leaves = [tensor.detach().clone().requires_grad_(True) for tensor in tensors]
    outputs = function(*leaves, *others)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    if cotangents is None:
        cotangents = [torch.randn_like(output) for output in outputs]
    torch.autograd.backward(outputs, [cotangent.to(output.dtype) for output, cotangent in zip(outputs, cotangents)])
    return [output.detach() for output in outputs] + [leaf.grad for leaf in leaves], cotangents


def kernel_config_table(device: torch.device) -> dict:
    """The table that ouroboros_kernel.config reads for tensors on device."""
    if device.type != "cuda":
        return ouroboros_kernel.DEFAULT
    return ouroboros_kernel.CONFIGS.get(torch.cuda.get_device_capability(device), ouroboros_kernel.DEFAULT)


def set_backward_programs(table: dict, programs: int) -> None:
    for directions in table.values():
        for direction, setting in directions.items():
            if direction.startswith("backward"):
                directions[direction] = (*setting[:2], programs)


def check_ouroboros_kernel_case(case: tuple, state: str, programs: int | str) -> None:
    """Pass: each output and input gradient matches the torch form, or is within 2x of its fp32 error vs fp64."""
    name, op, by_torch, tensors, others = case
    ours, cotangents = outputs_and_grads(op, tensors, others, None)
    reference, _ = outputs_and_grads(by_torch, tensors, others, cotangents)
    errors = [relative_error(value, expected) for value, expected in zip(ours, reference)]
    failing = [index for index, error in enumerate(errors) if error >= RELATIVE_TOLERANCE]
    exact = []
    if len(failing) > 0:
        exact, _ = outputs_and_grads(by_torch, [tensor.double() for tensor in tensors], others, cotangents)
    for index in failing:
        mine, torch_error = relative_error(ours[index], exact[index]), relative_error(reference[index], exact[index])
        require(mine <= 2 * max(torch_error, RELATIVE_TOLERANCE),
                f"Ouroboros {name} kernel ({state}, programs {programs}): value {index} rel err {errors[index]:.1e} "
                f"vs torch; vs fp64 kernel {mine:.1e}, torch fp32 {torch_error:.1e}")
    fallback = f", {len(failing)} within 2x of torch fp32 vs fp64" if len(failing) > 0 else ""
    print(f"Ouroboros {name} kernel ({state}, backward programs {programs}): {len(ours)} outputs and gradients vs "
          f"torch, worst rel err {max(errors):.1e}{fallback}")


def check_ouroboros_kernels(device: torch.device, sequences: int = 5, length: int = 40) -> None:
    """Each Ouroboros kernel case at init and off init, with the configured and with 3 backward programs."""
    # 200 tokens leave a partial last block for every BLOCK_M; 3 programs make each program visit several blocks.
    table = kernel_config_table(device)
    saved = copy.deepcopy(table)
    generator = torch.Generator().manual_seed(0)
    try:
        for programs in (None, 3):
            if programs is not None:
                set_backward_programs(table, programs)
            programs_label = "configured" if programs is None else programs
            shapes = ((False, OUROBOROS_RANK), (True, OUROBOROS_RANK))
            for off_init, (mixed, rank) in itertools.product((False, True), shapes):
                for case in ouroboros_kernel_cases(device, sequences, length, off_init, generator, mixed, rank):
                    check_ouroboros_kernel_case(case, f"{init_label(off_init)}, rank {rank}", programs_label)
    finally:
        table.clear()
        table.update(saved)


def require_near_fp64(label: str, ours: list[Tensor], fp32: list[Tensor], exact: list[Tensor]) -> None:
    """Pass: each of ours is within 2 max(torch fp32 error, tolerance) of fp64."""
    for index, (mine, base, truth) in enumerate(zip(ours, fp32, exact)):
        error, reference = relative_error(mine, truth), relative_error(base, truth)
        require(error <= 2 * max(reference, RELATIVE_TOLERANCE),
                f"{label}: value {index} vs fp64 {error:.1e}, torch fp32 {reference:.1e}")


def attention_by_torch(query: Tensor, key: Tensor, value: Tensor, window: int) -> Tensor:
    """GPT-Neo's causal softmax(q k^T) v (no scale) over the window most recent keys."""
    length = query.shape[-2]
    positions = torch.arange(length, device=query.device)
    keep = (positions[None, :] <= positions[:, None]) & (positions[:, None] - positions[None, :] < window)
    scores = torch.where(keep, query @ key.transpose(-1, -2), torch.finfo(query.dtype).min)
    return torch.softmax(scores, dim=-1) @ value


def check_attention_kernel(device: torch.device) -> None:
    """Pass: for each layer type and head size with settings, the attention output and dq, dk, dv are within 2x of
    torch fp32 vs fp64, peaked and near uniform."""
    generator = torch.Generator().manual_seed(0)
    for kind, head_dim in attention_kernel.CONFIGS:
        window = train.CONTEXT_LENGTH if kind == "global" else train.WINDOW_SIZE
        shape = (8, train.NUM_HEADS, train.CONTEXT_LENGTH, head_dim)
        # Scale 0.05 gives |q k| < 0.1, the near-uniform attention of an untrained layer, where dq cancels most.
        for scale in (1.0, 0.05):
            query, key = ((torch.randn(shape, generator=generator) * scale).to(device) for _ in range(2))
            value = torch.randn(shape, generator=generator).to(device)
            values, cotangents = outputs_and_grads(train.gpt_neo_attention, [query, key, value], [window], None)
            fp32, _ = outputs_and_grads(attention_by_torch, [query, key, value], [window], cotangents)
            exact, _ = outputs_and_grads(attention_by_torch, [tensor.double() for tensor in (query, key, value)],
                                         [window], cotangents)
            require_near_fp64(f"attention kernel (window {window}, head size {head_dim}, q and k scale {scale})",
                              values, fp32, exact)
    print(f"attention kernel {sorted(attention_kernel.CONFIGS)}: output, dq, dk and dv within 2x of torch fp32 vs "
          f"fp64, peaked and near-uniform")


def values_and_grads(function: Callable, inputs: list[Tensor], cotangent: Tensor, dtype: torch.dtype) -> list[Tensor]:
    return outputs_and_grads(function, [tensor.to(dtype) for tensor in inputs], [], [cotangent])[0]


def check_router_kernel_at(tokens: Tensor, experts: int, top_k: int, draw: Callable[..., Tensor],
                           device: torch.device, label: str) -> tuple[Tensor, Tensor, int]:
    """Pass: loom_route picks torch.topk's experts up to sub-ulp ties, counts match, weights and grads near fp64.
    Returns the chosen experts, their weights and the number of tokens with a sub-ulp tie."""
    rows, width = tokens.shape
    router, bias = draw(experts, width, scale=0.5), draw(experts, scale=0.05)
    chosen, weights, counts = loom_kernel.loom_route(tokens, router, bias, top_k)
    # A token may choose other experts than torch.topk only where the k-th and next keys are within an fp32 ulp in fp64.
    keys = torch.sigmoid(tokens.double() @ router.double().T) + bias.double()
    top = keys.topk(top_k + 1, -1)
    differ = (chosen.long().sort(-1).values != top.indices[:, :-1].sort(-1).values).any(-1)
    gaps = top.values[:, -2] - top.values[:, -1]
    largest_gap = gaps[differ].max().item() if bool(differ.any()) else 0
    require(bool((gaps[differ] < 2.0 ** -23).all()), f"{label}: {int(differ.sum())} "
            f"tokens chose other experts, fp64 gaps up to {largest_gap:.1e}")
    expected = torch.zeros(experts, device=device).index_add_(
        0, chosen.long().reshape(-1), torch.ones(chosen.numel(), device=device))
    require(torch.equal(counts, expected), f"{label}: counts differ from the choices")
    order = chosen.long()

    def gathered(inputs: Tensor, router_weight: Tensor) -> Tensor:
        scores = torch.gather(torch.sigmoid(inputs @ router_weight.T), -1, order)
        return scores / scores.sum(-1, keepdim=True).clamp_min(1e-9)

    router_cotangent = draw(rows, top_k)
    router_inputs = [tokens, router]
    kernel_values = values_and_grads(
        lambda values, router_weight: loom_kernel.loom_route(values, router_weight, bias, top_k)[1],
        router_inputs, router_cotangent, torch.float32)
    require_near_fp64(label, kernel_values,
                      values_and_grads(gathered, router_inputs, router_cotangent, torch.float32),
                      values_and_grads(gathered, router_inputs, router_cotangent, torch.float64))
    return chosen, weights, int(differ.sum())


def check_loom_kernels_at(rows: int, draw: Callable[..., Tensor], device: torch.device) -> None:
    experts, width, expert_width = LOOM_ROUTED_EXPERTS + LOOM_SHARED_EXPERTS, train.HIDDEN_SIZE, LOOM_EXPERT_WIDTH
    label = f"({rows} tokens)"
    tokens = draw(rows, width)
    chosen, weights, ties = check_router_kernel_at(tokens, LOOM_ROUTED_EXPERTS, LOOM_ROUTED_TOP_K, draw, device,
                                                   f"LOOM router kernel {label}")

    shared = torch.arange(LOOM_ROUTED_EXPERTS, experts, device=device, dtype=torch.int32).expand(rows, -1)
    slot_expert = torch.cat([chosen, shared], -1)
    slot_weight = torch.cat([weights, torch.ones(rows, LOOM_SHARED_EXPERTS, device=device)], -1)
    parameters = [draw(experts * expert_width, width, scale=0.3), draw(experts * expert_width, scale=0.3),
                  draw(width, experts * expert_width, scale=0.3), draw(experts, width, scale=0.3)]

    def dense(inputs: Tensor, weights_per_slot: Tensor, fc_weight: Tensor, fc_bias: Tensor, proj_weight: Tensor,
              proj_bias: Tensor) -> Tensor:
        gates = inputs.new_zeros(rows, experts).scatter_add(-1, slot_expert.long(), weights_per_slot)
        hidden = NewGELUActivation()(F.linear(inputs, fc_weight, fc_bias))
        hidden = (hidden.unflatten(-1, (experts, expert_width)) * gates.unsqueeze(-1)).flatten(-2)
        return F.linear(hidden, proj_weight) + gates @ proj_bias

    expert_cotangent = draw(rows, width)
    expert_inputs = [tokens, slot_weight, *parameters]
    kernel_values = values_and_grads(
        lambda values, weights_per_slot, *expert_parameters: loom_kernel.loom_experts(
            values, slot_expert, weights_per_slot, *expert_parameters), expert_inputs, expert_cotangent, torch.float32)
    require_near_fp64(f"LOOM expert kernel {label}", kernel_values,
                      values_and_grads(dense, expert_inputs, expert_cotangent, torch.float32),
                      values_and_grads(dense, expert_inputs, expert_cotangent, torch.float64))
    print(f"LOOM router and expert kernels {label}: outputs and gradients within 2x of torch fp32 vs "
          f"fp64; {ties} tokens with a sub-ulp tie at the last chosen expert")


def check_loom_kernels(device: torch.device, tokens: int = 200) -> None:
    """Pass: off init, LOOM routes as torch.topk up to sub-ulp ties, counts match, all values pass require_near_fp64."""
    generator = torch.Generator().manual_seed(0)

    def draw(*shape: int, scale: float = 1.0) -> Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(device)

    for rows in (tokens, train.BATCH_SIZE * train.CONTEXT_LENGTH):
        check_loom_kernels_at(rows, draw, device)


def check_mixture_router_kernel(device: torch.device, tokens: int = 200) -> None:
    """Pass: off init, the mixture's router (MIXTURE_EXPERTS, top MIXTURE_TOP_K) passes check_router_kernel_at."""
    generator = torch.Generator().manual_seed(0)

    def draw(*shape: int, scale: float = 1.0) -> Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(device)

    for rows in (tokens, train.BATCH_SIZE * train.CONTEXT_LENGTH):
        label = f"mixture router kernel ({rows} tokens)"
        _, _, ties = check_router_kernel_at(draw(rows, train.HIDDEN_SIZE), MIXTURE_EXPERTS, MIXTURE_TOP_K, draw,
                                            device, label)
        print(f"{label}: outputs and gradients within 2x of torch fp32 vs fp64; {ties} tokens with a sub-ulp tie")
    check_expert_router(draw, device)


def check_expert_router(draw: Callable[..., Tensor], device: torch.device, tokens: int = 4096) -> None:
    """Pass: ExpertRouter.forward picks and weights the experts as mixture_route_by_hand with a nonzero expert_bias,
    and adds each expert's token count to expert_load in training mode only."""
    router = train.ExpertRouter(train.HIDDEN_SIZE, MIXTURE_EXPERTS, MIXTURE_TOP_K).to(device)
    with torch.no_grad():
        router.weight.copy_(draw(MIXTURE_EXPERTS, train.HIDDEN_SIZE))
        router.expert_bias.copy_(draw(MIXTURE_EXPERTS, scale=0.1))
    inputs = draw(tokens, train.HIDDEN_SIZE)
    chosen, picked = mixture_route_by_hand(SimpleNamespace(router=router), inputs)
    unbiased = (inputs @ router.weight.T).topk(MIXTURE_TOP_K, dim=-1).indices.sort(-1).values
    require(not torch.equal(chosen.sort(-1).values, unbiased), "expert router: the bias changes no choice")
    selected, weights = router(inputs)
    dense, expected = (weights.new_zeros(tokens, MIXTURE_EXPERTS).scatter(-1, index.long(), values)
                       for index, values in ((selected, weights), (chosen, picked)))
    error = relative_error(dense, expected)
    require(error < RELATIVE_TOLERANCE, f"expert router: weights vs by hand rel err {error:.1e}")
    counts = torch.bincount(chosen.flatten(), minlength=MIXTURE_EXPERTS).to(router.expert_load.dtype)
    require(torch.equal(router.expert_load, counts), f"expert router: load {router.expert_load.tolist()}")
    router.eval()
    router(inputs)
    require(torch.equal(router.expert_load, counts), "expert router: eval mode changes the load")
    print(f"expert router: choice with bias, weights (rel err {error:.1e}) and load as by hand")


def check_dca_kernels(device: torch.device) -> None:
    """Pass: grn_read and ouroboros_qkv with separate inputs match torch within 2x of its fp32 error against fp64."""
    generator = torch.Generator().manual_seed(0)

    def draw(*shape: int, scale: float = 1.0) -> Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(device)

    def results(function: Callable, inputs: list[Tensor], cotangents: list[Tensor], dtype: torch.dtype) -> list[Tensor]:
        return outputs_and_grads(function, [tensor.to(dtype) for tensor in inputs], [], cotangents)[0]

    width = train.HIDDEN_SIZE
    for rows, count, reads in itertools.product((200, train.BATCH_SIZE * train.CONTEXT_LENGTH), (1, 2, 9), (1, 3)):
        entries = [draw(rows, width, scale=2.0) for _ in range(count)]
        parameters = [1 + draw(reads, count, width, scale=0.5), draw(reads, width, scale=0.3),
                      1 + draw(reads, width, scale=0.3), draw(reads, width, scale=0.3)]
        stacked = torch.stack(entries, -2).double().unsqueeze(-3)
        hat = F.layer_norm(stacked, (width,), eps=train.LAYER_NORM_EPS)
        bias, weight, gain, shift = (parameter.double() for parameter in parameters)
        raw = ((hat * gain.unsqueeze(-2) + shift.unsqueeze(-2)) * weight.unsqueeze(-2)).sum(-1, keepdim=True) + bias
        # fp32 and fp64 can take different sides of the ReLU kink at |raw| near 1e-7; such tokens get no gradient.
        far = (raw.abs().amin((1, 2, 3)) > 1e-5).unsqueeze(-1)
        require(far.float().mean().item() > 0.5 and bool((raw < 0).any()), f"DCA reads {rows}: no test of both sides")
        cotangents = [draw(rows, width) * far for _ in range(reads)]

        def read(function: Callable) -> Callable:
            return lambda *values: tuple(function(list(values[:count]), *values[count:], train.LAYER_NORM_EPS))

        inputs = [*entries, *parameters]
        require_near_fp64(f"DCA read kernel ({rows} tokens, {count} entries, {reads} reads)",
                          results(read(dca_kernel.grn_read), inputs, cotangents, torch.float32),
                          results(read(dca_kernel.grn_read_by_torch), inputs, cotangents, torch.float32),
                          results(read(dca_kernel.grn_read_by_torch), inputs, cotangents, torch.float64))
    print("DCA read kernel: outputs and gradients within 2x of torch fp32 vs fp64")
    for length, rows in ((8, 200), (train.CONTEXT_LENGTH, train.BATCH_SIZE * train.CONTEXT_LENGTH)):
        for extra in (False, True):
            check_split_qkv_kernel(rows, length, draw, results, extra)
    print("Ouroboros qkv kernel with separate q, k and v inputs: within 2x of torch fp32 vs fp64")


def check_mamba_kernel(device: torch.device) -> None:
    """Pass: the scan kernels match Prop. 4 as a token loop within 2x of its fp32 error against fp64, outputs and
    gradients, on 1, 5 and BATCH_SIZE sequences and at several program blocks."""
    generator = torch.Generator().manual_seed(0)
    settings = mamba_kernel.CONFIGS.get(torch.cuda.get_device_capability(device), mamba_kernel.DEFAULT)

    class Parts:
        pass

    def by_torch(*values: Tensor) -> Tensor:
        c_raw, b_raw, x, extra, *parameters = values
        parts = Parts()
        parts.b_norm_weight, parts.c_norm_weight, parts.b_bias, parts.c_bias, parts.d_skip, parts.dt_bias = parameters
        batch, heads, length, head_dim = x.shape
        merge = train.Mamba3Attention._merge_heads
        out = mamba_by_hand(parts, *(merge(tile, heads, head_dim) for tile in (c_raw, b_raw, x)),
                            extra.view(batch, length, -1))
        return train.Mamba3Attention._split_heads(out, heads, head_dim)

    def draw(*shape: int, scale: float = 1.0) -> Tensor:
        return (torch.randn(*shape, generator=generator) * scale).to(device)

    def results(function: Callable, inputs: list[Tensor], dtype: torch.dtype) -> list[Tensor]:
        return outputs_and_grads(function, [tensor.to(dtype) for tensor in inputs], [], cotangents)[0]

    saved = dict(settings)
    blocks = (settings["forward"][0], settings["backward"][0])
    try:
        for (batch, length), block in itertools.product(((1, 32), (5, 128), (train.BATCH_SIZE, 128)), {*blocks, 1, 4}):
            settings["forward"], settings["backward"] = (block, 1), (block, 1)
            shape = (batch, train.NUM_HEADS, length, train.HIDDEN_SIZE // train.NUM_HEADS)
            inputs = [draw(*shape), draw(*shape), draw(*shape), draw(batch * length, mamba_kernel.EXTRA),
                      1 + draw(16, scale=0.2), 1 + draw(16, scale=0.2), 1 + draw(4, 1, 16, scale=0.2),
                      1 + draw(4, 1, 16, scale=0.2), 1 + draw(4, scale=0.2), -2 + draw(4)]
            cotangents = [draw(*shape)]
            require_near_fp64(f"Mamba-3 scan kernel ({batch} x {length}, {block} sequences per program)",
                              results(mamba_kernel.mamba_scan, inputs, torch.float32),
                              results(by_torch, inputs, torch.float32), results(by_torch, inputs, torch.float64))
    finally:
        settings.update(saved)
    print("Mamba-3 scan kernel: outputs and gradients within 2x of the fp32 token loop vs fp64")


def check_split_qkv_kernel(rows: int, length: int, draw: Callable[..., Tensor], results: Callable,
                           extra: bool = False) -> None:
    width, heads, rank = train.HIDDEN_SIZE, train.NUM_HEADS, OUROBOROS_RANK
    columns = MIXTURE_EXPERTS * rank
    inputs = [*(draw(rows, width) for _ in range(3)), draw(rows, OUROBOROS_STYLE_DIM), 1 + draw(3 * width, scale=0.3),
              draw(3 * width, scale=0.3), *(draw(width, width, scale=0.3) for _ in range(3)),
              *(draw(columns, width, scale=0.3) for _ in range(6)),
              draw(3 * rank, OUROBOROS_STYLE_DIM, scale=0.3), draw(rows, MIXTURE_TOP_K).abs()]
    if extra:
        inputs.append(draw(mamba_kernel.EXTRA, width, scale=0.3))
    experts = torch.stack([torch.randperm(MIXTURE_EXPERTS)[:MIXTURE_TOP_K] for _ in range(rows)]).to(inputs[0].device)
    cotangents = [draw(rows // length, heads, length, width // heads) for _ in range(3)]
    if extra:
        cotangents.append(draw(rows, mamba_kernel.EXTRA))

    def kernel(*tensors: Tensor) -> tuple[Tensor, ...]:
        query_input, key_input, value_input, style, ln_weight, ln_bias, *rest = tensors
        extra_weight = rest.pop() if extra else None
        *projections, head_rows, weights = rest
        outputs = ouroboros_kernel.ouroboros_qkv_extra(
            query_input, style, ln_weight, ln_bias, *projections, head_rows, length, heads, GPT_NEO_LAYER_NORM_EPS,
            OUROBOROS_SCALING, *ouroboros_kernel.group_tokens(experts.int(), weights, MIXTURE_EXPERTS), key_input,
            value_input, extra_weight)
        return outputs if extra else outputs[:3]

    def by_torch(*tensors: Tensor) -> tuple[Tensor, ...]:
        style, ln_weight, ln_bias, *rest = tensors[3:]
        extra_weight = rest.pop() if extra else None
        *projections, head_rows, weights = rest
        per_expert = weights.new_zeros(rows, MIXTURE_EXPERTS).scatter(-1, experts, weights)
        outputs = []
        for target, values in enumerate(tensors[:3]):
            span = slice(target * width, (target + 1) * width)
            normed = F.layer_norm(values, (width,), ln_weight[span], ln_bias[span], GPT_NEO_LAYER_NORM_EPS)
            delta = style @ head_rows[target * rank:(target + 1) * rank].T
            mix = per_expert.repeat_interleave(rank, -1) * delta.repeat(1, MIXTURE_EXPERTS)
            output = (normed @ projections[target].T
                      + OUROBOROS_SCALING * ((normed @ projections[3 + target].T) * mix) @ projections[6 + target])
            outputs.append(output.view(rows // length, length, heads, -1).transpose(1, 2))
        if extra:
            outputs.append(F.layer_norm(tensors[0], (width,), ln_weight[:width], ln_bias[:width],
                                        GPT_NEO_LAYER_NORM_EPS) @ extra_weight.T)
        return tuple(outputs)

    require_near_fp64(f"Ouroboros split qkv kernel ({rows} tokens)",
                      results(kernel, inputs, cotangents, torch.float32),
                      results(by_torch, inputs, cotangents, torch.float32),
                      results(by_torch, inputs, cotangents, torch.float64))


def rounding_spread(stock: nn.Module, batch: Tensor, exact: Gradients,
                    names: list[str]) -> tuple[dict[str, float], float]:
    """Largest distance from exact (fp64) of the stock gradients under half-ulp block-output noise: per name and RMS."""
    # One rounding moves an amplifying gradient (q, k of the global layer after an Ouroboros loop, ~300x) by ~2e-5.
    generator = torch.Generator(device=batch.device).manual_seed(0)

    def perturb(module: nn.Module, inputs: tuple, output: Tensor | tuple) -> Tensor | tuple:
        hidden = output[0] if isinstance(output, tuple) else output
        noisy = hidden * (1 + HALF_ULP * torch.randn(hidden.shape, device=hidden.device, generator=generator))
        return (noisy, *output[1:]) if isinstance(output, tuple) else noisy

    handles = [module.register_forward_hook(perturb) for module in stock.modules() if isinstance(module, GPTNeoBlock)]
    spread, rms = dict.fromkeys(names, 0.0), 0.0
    try:
        for _ in range(ROUNDING_DRAWS):
            grads = next_token_grads(stock, batch)
            for name in names:
                spread[name] = max(spread[name], relative_error(grads[name], exact[name]))
            rms = max(rms, rms_relative_error(grads, exact))
    finally:
        for handle in handles:
            handle.remove()
    return spread, rms


def rounding_bounds(model: nn.Module, batches: list[Tensor], names: list[str],
                    exact_grads: Callable[[nn.Module, Tensor], Gradients]) -> tuple[dict[str, float], dict[str, float]]:
    """Per named gradient, the means over batches of the model's distance from fp64 and of the stock rounding range."""
    # An amplifying gradient's distance varies 4x between batches, so only a mean separates rounding from a fault.
    if len(names) == 0:
        return {}, {}
    exact_model = float64_copy(model)
    stock = stock_copy(model)
    # The attention kernel's dq rounds up to 2x eager's (check_attention_kernel); in near-uniform attention the
    # passes compound that, so the range also takes the stock model with that kernel. Other kernels stay under test.
    stock_with_attention_kernel = stock_copy(model, keep=(train.GPTNeoFusedAttention,))
    ours, spread = dict.fromkeys(names, 0.0), dict.fromkeys(names, 0.0)
    for batch in batches:
        exact = exact_grads(exact_model, batch)
        grads = next_token_grads(model, batch)
        kernel_attention = next_token_grads(stock_with_attention_kernel, batch)
        ranges, _ = rounding_spread(stock, batch, exact, names)
        for name in names:
            ours[name] += relative_error(grads[name], exact[name]) / len(batches)
            kernel_attention_error = relative_error(kernel_attention[name], exact[name])
            spread[name] += max(ranges[name], kernel_attention_error) / len(batches)
    return ours, spread


def shift_only(name: str, *grads: Gradients) -> bool:
    """Whether a gradient is rounding noise: a shift of every key cancels in softmax(q k^T), at init exactly."""
    if not name.endswith(".ln_key.bias"):
        return False
    sibling = name.replace(".ln_key.", ".ln_value.")
    return all(grad[name].norm() < 1e-6 * grad[sibling].norm() for grad in grads)


def check_against_stock(arm: str, batches: list[Tensor], off_init: bool) -> None:
    """Pass: kernels match the stock model, compiled matches eager; a gradient over tolerance passes by fp64 bounds."""
    batch = batches[0]
    model = build(arm, batch.shape[0])
    if off_init:
        move_off_init(model)
    stock = stock_copy(model)
    loss, grads = loss_and_grads(model, batch)
    stock_loss, stock_grads = loss_and_grads(stock, batch)
    require(grads.keys() == stock_grads.keys(), f"{arm}: parameter names differ from the stock model")
    errors = {name: relative_error(grads[name], stock_grads[name]) for name in grads
              if not shift_only(name, grads, stock_grads)}
    worst_name = max(errors, key=errors.get)
    loss_error = abs(loss.item() - stock_loss.item()) / stock_loss.item()
    require(loss_error < RELATIVE_TOLERANCE, f"{arm}: vs stock GPT-Neo, loss rel err {loss_error:.1e}")
    failing = [name for name, error in errors.items() if error >= RELATIVE_TOLERANCE]
    ours, spread = rounding_bounds(model, batches, failing, next_token_grads)
    for name in failing:
        require(ours[name] <= 2 * max(spread[name], RELATIVE_TOLERANCE),
                f"{arm}: vs stock GPT-Neo, grad {name} rel err {errors[name]:.1e}; vs fp64 over {len(batches)} "
                f"batches ours {ours[name]:.1e}, stock fp32 rounding range {spread[name]:.1e}")
        print(f"{arm}: grad {name} vs stock rel err {errors[name]:.1e} >= {RELATIVE_TOLERANCE:.0e}; vs fp64 over "
              f"{len(batches)} batches {ours[name]:.1e} <= 2 x max(stock fp32 rounding range {spread[name]:.1e}, "
              f"{RELATIVE_TOLERANCE:.0e})")
    zero = zero_gradient_names(grads)
    expected_zero = set() if off_init else zero_grads_at_init(arm, grads)
    require(zero == expected_zero, f"{arm}: zero gradients {sorted(zero)}, expected {sorted(expected_zero)}")
    compiled_loss_error, compiled_worst = check_compiled(arm, model, batches, loss, grads)
    print(f"{arm} ({init_label(off_init)}): vs stock loss rel err {loss_error:.1e}, worst grad rel err "
          f"{errors[worst_name]:.1e} ({worst_name}); compiled vs eager {compiled_loss_error:.1e} / "
          f"{compiled_worst:.1e}")


def check_compiled(arm: str, model: nn.Module, batches: list[Tensor], loss: Tensor,
                   grads: Gradients) -> tuple[float, float]:
    """Pass: on batches[0], the compiled model matches eager in loss and gradients in training mode and in loss in eval
    mode; returns the training-mode loss and worst gradient errors."""
    batch = batches[0]
    torch._dynamo.reset()
    compiled = torch.compile(model)
    compiled_loss, compiled_grads = loss_and_grads(model, batch, compiled)
    compiled_errors = {name: relative_error(compiled_grads[name], grads[name]) for name in grads
                       if not shift_only(name, grads, compiled_grads)}
    compiled_loss_error = abs(compiled_loss.item() - loss.item()) / loss.item()
    require(compiled_loss_error < RELATIVE_TOLERANCE,
            f"{arm}: compiled vs eager, loss rel err {compiled_loss_error:.1e}")
    # run_seed reports the eval loss of the compiled model in eval mode, a graph the training-mode checks never run.
    model.eval()
    try:
        with torch.no_grad():
            eager_eval = model(input_ids=batch, labels=batch).loss.item()
            compiled_eval = compiled(input_ids=batch, labels=batch).loss.item()
    finally:
        model.train()
    eval_loss_error = abs(compiled_eval - eager_eval) / eager_eval
    require(eval_loss_error < RELATIVE_TOLERANCE,
            f"{arm}: compiled vs eager in eval mode, loss rel err {eval_loss_error:.1e}")
    # Cancellation (the 0-dim re-injection logit) makes an fp32 error near the tolerance vary 30x between batches.
    # Either model can be the worse one on a batch; a 10x error is about 9 from fp64, so 2x of eager catches it.
    # A top-k flip (LOOM) moves a gradient by rounding alone, so the bound also takes the stock rounding range.
    failing = [name for name, error in compiled_errors.items() if error >= RELATIVE_TOLERANCE]
    compiled_vs_exact, eager_vs_exact = fp64_distances(model, compiled, batches, failing)
    _, spread = rounding_bounds(model, batches, failing, next_token_grads)
    for name in failing:
        bound = 2 * max(eager_vs_exact[name], spread[name], RELATIVE_TOLERANCE)
        require(compiled_vs_exact[name] <= bound,
                f"{arm}: compiled vs eager, grad {name} rel err {compiled_errors[name]:.1e}; vs fp64 over "
                f"{len(batches)} batches compiled {compiled_vs_exact[name]:.1e}, eager {eager_vs_exact[name]:.1e}, "
                f"stock fp32 rounding range {spread[name]:.1e}")
        print(f"{arm}: compiled vs eager grad {name} rel err {compiled_errors[name]:.1e} >= {RELATIVE_TOLERANCE:.0e}; "
              f"vs fp64 over {len(batches)} batches compiled {compiled_vs_exact[name]:.1e} <= 2 x max(eager "
              f"{eager_vs_exact[name]:.1e}, stock rounding range {spread[name]:.1e}, {RELATIVE_TOLERANCE:.0e})")
    return compiled_loss_error, max(compiled_errors.values())


def fp64_distances(model: nn.Module, compiled: nn.Module, batches: list[Tensor],
                   names: list[str]) -> tuple[dict[str, float], dict[str, float]]:
    """Means over batches of the relative distance from fp64 GPT-Neo of the compiled and the eager named gradients."""
    if len(names) == 0:
        return {}, {}
    exact_model = float64_copy(model)
    compiled_mean, eager_mean = dict.fromkeys(names, 0.0), dict.fromkeys(names, 0.0)
    for batch in batches:
        exact = next_token_grads(exact_model, batch)
        _, eager = loss_and_grads(model, batch)
        _, compiled_grads = loss_and_grads(model, batch, compiled)
        for name in names:
            compiled_mean[name] += relative_error(compiled_grads[name], exact[name]) / len(batches)
            eager_mean[name] += relative_error(eager[name], exact[name]) / len(batches)
    return compiled_mean, eager_mean


class Float64Attention(GPTNeoSelfAttention):
    """GPTNeoSelfAttention._attn without its cast of q and k to fp32, so an fp64 copy stays fp64."""

    def _attn(self, query: Tensor, key: Tensor, value: Tensor,
              attention_mask: Tensor | None = None) -> tuple[Tensor, None]:
        length = query.shape[-2]
        scores = query @ key.transpose(-1, -2)
        scores = torch.where(self.bias[:, :, :length, :length], scores, torch.finfo(scores.dtype).min)
        if attention_mask is not None:
            scores = scores + attention_mask.to(scores.dtype)
        return torch.softmax(scores, dim=-1) @ value, None


def float64_copy(model: nn.Module) -> nn.Module:
    """The stock model in fp64, attention included."""
    exact = stock_copy(model).double()
    for module in exact.modules():
        if isinstance(module, GPTNeoSelfAttention):
            module.__class__ = Float64Attention
    return exact


def check_precision(arm: str, batches: list[Tensor]) -> None:
    """Pass: off init, the RMS gradient error vs fp64 is at most 2x the stock fp32 model's or its rounding range."""
    # A systematic loss (TF32, bf16) fails the 2x margin; one tensor of n = 56-238 must get sqrt(3n + 1) = 13-27x worse.
    model = build(arm, batches[0].shape[0])
    move_off_init(model)
    stock = stock_copy(model)
    exact = float64_copy(model)
    ours, baseline = 0.0, 0.0
    for batch in batches:
        exact_grads = next_token_grads(exact, batch)
        ours += rms_relative_error(next_token_grads(model, batch), exact_grads) / len(batches)
        stock_error = rms_relative_error(next_token_grads(stock, batch), exact_grads)
        # The rounding range covers one amplifying gradient that dominates the RMS.
        baseline += max(stock_error, rounding_spread(stock, batch, exact_grads, [])[1]) / len(batches)
    require(ours <= 2 * baseline, f"{arm}: gradient error vs fp64 {ours:.1e}, stock fp32 model {baseline:.1e}")
    print(f"{arm}: gradient error vs fp64 GPT-Neo {ours:.1e} (stock fp32 model {baseline:.1e}; RMS over parameters, "
          f"mean over {len(batches)} batches)")


def check_causality(arm: str, batch: Tensor) -> None:
    """Pass: a changed token leaves earlier logits bitwise equal and moves later ones, at init and off init."""
    # Off init too, because a zero-init path (the Ouroboros heads) hides a leak at init.
    sequence = batch[:1]
    for off_init in (False, True):
        model = build(arm, 1)
        if off_init:
            move_off_init(model)
        with torch.no_grad():
            logits = model(input_ids=sequence).logits
            for position in CAUSALITY_POSITIONS:
                changed = sequence.clone()
                changed[0, position] = (changed[0, position] + 1) % VOCAB_SIZE
                new_logits = model(input_ids=changed).logits
                before = (new_logits[0, :position] - logits[0, :position]).abs().max().item()
                after = (new_logits[0, position:] - logits[0, position:]).abs().max().item()
                require(before == 0.0 and after > 0.0, f"{arm} ({init_label(off_init)}): token "
                        f"{position} changed, earlier logits moved {before}")
    print(f"{arm}: outputs before a changed token are bitwise unchanged at t0 in {{1, 15, 16, 64, 127}}, at init and "
          f"off init")


def check_parcae_noise() -> None:
    """Pass: the start state, eager and compiled, has the bound, mean and std of N(0, INIT_STD) truncated at 3 std."""
    std = train.INIT_STD
    density, mass = math.exp(-4.5) / math.sqrt(2 * math.pi), math.erf(3 / math.sqrt(2))
    truncated_std = std * math.sqrt(1 - 2 * 3 * density / mass)
    like = torch.empty(1000, 1000, device=DEVICE)
    torch._dynamo.reset()
    draws = (("eager", train.ParcaeLoop.initial_state), ("compiled", torch.compile(train.ParcaeLoop.initial_state)))
    for name, draw in draws:
        noise = draw(like).double()
        bound, mean, spread = noise.abs().max().item(), noise.mean().item(), noise.std().item()
        require(bound <= 3 * std and abs(mean) < 1e-4 and abs(spread / truncated_std - 1) < 1e-2,
                f"Parcae noise ({name}): max |x| {bound:.4f}, mean {mean:.1e}, std {spread:.5f} vs {truncated_std:.5f}")
        print(f"Parcae noise ({name}): max |x| {bound:.4f} <= {3 * std}, mean {mean:.1e}, std {spread:.5f} "
              f"(truncated normal {truncated_std:.5f})")


def check_grt_noise(arm: str, batch: Tensor) -> None:
    """Pass: no GRT noise in eval mode; N(0, GRT_NOISE_STD^2) noise of the right shapes in training mode; one graph."""
    torch.manual_seed(0)
    model = train.build_model(train.ARMS[arm], VOCAB_SIZE).to(DEVICE)
    loop = next(module for module in model.modules() if isinstance(module, train.GRTLoop))
    like = torch.empty(256, train.CONTEXT_LENGTH, train.HIDDEN_SIZE, device=DEVICE)
    model.eval()
    with torch.no_grad():
        first, second = (model(input_ids=batch).logits for _ in range(2))
    require(loop.noise(like) is None and torch.equal(first, second), f"{arm}: GRT noise is drawn in eval mode")
    torch._dynamo.reset()
    compiled = torch.compile(model)
    with torch.no_grad():
        compiled_first, compiled_second = (compiled(input_ids=batch, labels=batch) for _ in range(2))
    require(torch.equal(compiled_first.logits, compiled_second.logits)
            and torch.equal(compiled_first.loss, compiled_second.loss)
            and relative_error(compiled_first.logits, first) < RELATIVE_TOLERANCE,
            f"{arm}: the compiled eval forward draws GRT noise or differs from the eager eval forward")
    model.train()
    with torch.no_grad():
        compiled_train = compiled(input_ids=batch, labels=batch).logits
    require(not torch.equal(compiled_train, compiled_first.logits),
            f"{arm}: the compiled training forward draws no GRT noise")
    with torch.no_grad():
        first, second = (model(input_ids=batch).logits for _ in range(2))
    require(not torch.equal(first, second), f"{arm}: two training-mode forwards are equal, so no GRT noise is drawn")
    std = GRT_NOISE_STD
    torch._dynamo.reset()
    for name, draw in (("eager", loop.noise), ("compiled", torch.compile(loop.noise, fullgraph=True))):
        state_noise, gate_noise = draw(like)
        require(state_noise.shape == (loop.passes, *like.shape) and gate_noise.shape == (loop.passes, *like.shape[:-1]),
                f"GRT noise ({name}): shapes {tuple(state_noise.shape)} / {tuple(gate_noise.shape)}")
        for kind, noise in (("eps_x", state_noise), ("eps_g", gate_noise)):
            mean, spread = noise.double().mean().item(), noise.double().std().item()
            require(abs(mean) < 2e-3 and abs(spread / std - 1) < 1e-2,
                    f"GRT noise ({name}) {kind}: mean {mean:.1e}, std {spread:.5f} vs {std}")
            print(f"GRT noise ({name}) {kind}: shape {tuple(noise.shape)}, mean {mean:.1e}, std {spread:.5f} "
                  f"(expected {std})")
    require_one_graph(arm, model, batch)
    print(f"{arm}: GRT noise off in eval mode (bitwise equal eager and compiled forwards), on in training mode; "
          f"compiled training forward is one graph")


def expected_muon(spec: train.Arm) -> dict[str, list[int]]:
    """The matmul weights of a Mamba-3 DCA mixture by name, with the row count of each separate linear map in them:
    reference Mamba-3 has one Linear per input (z, dt, A, lambda, theta), Ouroboros one head per layer and target, the
    mixture one generator per expert."""
    if not spec.muon:
        return {}
    require(spec.loop == "ouroboros_mixture_dca" and spec.mamba3, f"no Muon weight list for {spec}")
    width, rank = train.HIDDEN_SIZE, OUROBOROS_RANK
    layers = ["transformer.h.0", "transformer.h.1.blocks.0", "transformer.h.1.blocks.1", "transformer.h.2"]
    per_layer = {"attn.attention.q_proj": [MAMBA_STATE], "attn.attention.k_proj": [MAMBA_STATE],
                 "attn.attention.v_proj": [width], "attn.attention.extra_proj": [width, 4, 4, 4, MAMBA_STATE // 2],
                 "attn.attention.out_proj": [width], "mlp.c_fc": [4 * width], "mlp.c_proj": [width]}
    weights = {f"{layer}.{name}.weight": rows for layer in layers for name, rows in per_layer.items()}
    # q, k, v, out, fc, proj of fan-in 16, 16, 16, 16, 16, 64 and fan-out 16, 16, 16, 16, 64, 16, for 2 layers.
    generated = 2 * rank * (5 * width + 4 * width + 5 * width + 4 * width)
    loop = {"heads": 2 * len(LOW_RANK_TARGETS) * [rank], "state_proj.weight": [2 * OUROBOROS_STYLE_DIM],
            "style_hidden.weight": [2 * OUROBOROS_STYLE_DIM], "style_out.weight": [OUROBOROS_STYLE_DIM],
            "gate.weight": [width], "generator.weight": MIXTURE_EXPERTS * [generated],
            "router.weight": [MIXTURE_EXPERTS]}
    return weights | {f"transformer.h.1.{name}": rows for name, rows in loop.items()}


def muon_by_svd(direction: Tensor) -> Tensor:
    """One matrix's Newton-Schulz as a polynomial on its singular values, times sqrt(max(1, rows / columns))."""
    left, values, right = torch.linalg.svd(direction, full_matrices=False)
    values = values / (direction.norm() + MUON_NORM_EPS)
    linear, cubic, quintic = MUON_COEFFICIENTS
    for _ in range(MUON_STEPS):
        values = linear * values + cubic * values ** 3 + quintic * values ** 5
    return left @ torch.diag(values) @ right * max(1.0, direction.shape[0] / direction.shape[1]) ** 0.5


def muon_by_loop(direction: Tensor) -> Tensor:
    """The official zeropower_via_newtonschulz5 of one matrix, in the matrix's own dtype, with the same scale."""
    linear, cubic, quintic = MUON_COEFFICIENTS
    tall = direction.shape[0] > direction.shape[1]
    values = direction.mT if tall else direction
    values = values / (values.norm() + MUON_NORM_EPS)
    for _ in range(MUON_STEPS):
        gram = values @ values.mT
        values = linear * values + (cubic * gram + quintic * gram @ gram) @ values
    return (values.mT if tall else values) * max(1.0, direction.shape[0] / direction.shape[1]) ** 0.5


def check_muon(arm: str) -> None:
    """Pass: the optimizers hold the expected weights, rates and groups, and 4 Muon steps with random, rank-1, tiny and
    zero gradients match the SVD form of Newton-Schulz within 2x of the official fp32 loop's error."""
    spec, steps = train.ARMS[arm], 4
    model = train.build_model(spec, VOCAB_SIZE).to(DEVICE)
    named = dict(model.named_parameters())
    expected = expected_muon(spec)
    adamw, optimizer = train.make_optimizers(model, spec)
    names = {parameter: name for name, parameter in named.items()}
    taken = {names[parameter] for parameter in optimizer.param_groups[0]["params"]}
    require(taken == set(expected), f"{arm}: Muon weights differ: {sorted(taken ^ set(expected))}")
    for name, rows in expected.items():
        marked = list(getattr(named[name], "_muon_rows", named[name].shape[:1]))
        require(marked == rows and sum(rows) == named[name].shape[0], f"{arm}: {name} maps {marked}, expected {rows}")
    group = optimizer.param_groups[0]
    require((group["lr"], group["momentum"]) == (MUON_LR, MUON_MOMENTUM), f"{arm}: Muon settings {group['lr']}")
    exempt = expected_no_decay(spec)
    rest = [({names[parameter] for parameter in group["params"]}, group["lr"], group["weight_decay"])
            for group in adamw.param_groups]
    decayed = set(named) - set(expected) - exempt
    require(rest == [(decayed, train.LR, train.WEIGHT_DECAY), (exempt, train.LR, 0.0)],
            f"{arm}: AdamW groups {[(len(group), *settings) for group, *settings in rest]}")
    generator = torch.Generator().manual_seed(0)
    starts = {name: named[name].detach().clone() for name in expected}
    momenta = {name: torch.zeros_like(start, dtype=torch.float64) for name, start in starts.items()}
    ours, loops, exact = [], [], []
    for step in range(steps):
        for index, name in enumerate(expected):
            shape = named[name].shape
            grad = torch.randn(shape, generator=generator) * 10.0 ** (-(index + step) % 5)
            if index % 5 == 1:
                grad = torch.randn(shape[0], 1, generator=generator) @ torch.randn(1, shape[1], generator=generator)
            if index % 5 == 2 and step < 2:
                grad = torch.zeros(shape)
            named[name].grad = grad.to(DEVICE)
            named[name].data.zero_()
        optimizer.step()
        for name, rows in expected.items():
            grad = named[name].grad.double()
            momenta[name] = MUON_MOMENTUM * momenta[name] + (1 - MUON_MOMENTUM) * grad
            direction = (1 - MUON_MOMENTUM) * grad + MUON_MOMENTUM * momenta[name]
            for update, part in zip(named[name].detach().split(rows), direction.split(rows)):
                ours.append(update / -MUON_LR)
                loops.append(muon_by_loop(part.float()))
                exact.append(muon_by_svd(part))
    worst = [max(relative_error(values, target) for values, target in zip(side, exact) if target.norm() > 0)
             for side in (ours, loops)]
    zeros = [bool((update == 0).all()) for update, target in zip(ours, exact) if target.norm() == 0]
    require(all(zeros), f"{arm}: Muon moves a weight with a zero gradient")
    ratio = max(relative_error(update, target) / max(relative_error(loop, target), RELATIVE_TOLERANCE)
                for update, loop, target in zip(ours, loops, exact) if target.norm() > 0)
    require(ratio <= 2, f"{arm}: Muon update error {ratio:.1f}x the official loop's, worst {worst[0]:.1e} vs "
            f"{worst[1]:.1e}")
    print(f"{arm}: Muon on {len(expected)} weights ({len(ours) // steps} maps, {len(zeros)} zero updates), worst rel "
          f"err vs fp64 SVD {worst[0]:.1e} (official fp32 loop {worst[1]:.1e}); AdamW on the other "
          f"{len(named) - len(expected)}")


def check_short_run(arm: str, eval_blocks: Tensor) -> None:
    """Pass: run_seed saves matching provenance and final weights, and its eval loss is finite and below 6.0."""
    # The validation blocks stand in for the train split: the check needs real tokens, not the 3.3 GB train cache.
    train_blocks = eval_blocks[:SHORT_RUN_STEPS * train.BATCH_SIZE]
    with tempfile.TemporaryDirectory() as out_dir:
        result, trained = train.run_seed(arm, 0, 1, DEVICE, VOCAB_SIZE, 0, train_blocks,
                                         eval_blocks[-4 * train.BATCH_SIZE:], Path(out_dir))
        metrics = json.loads((Path(out_dir) / "metrics.json").read_text())
        saved = torch.load(Path(out_dir) / "model.pt", map_location=DEVICE)
    require(metrics["code_sha256"] == train.CODE_SHA256 and metrics["steps"] == SHORT_RUN_STEPS,
            f"{arm}: metrics.json provenance {metrics['code_sha256'][:12]} / {metrics['steps']} steps")
    state = trained.state_dict()
    require(saved.keys() == state.keys() and all(torch.equal(saved[name], state[name]) for name in state),
            f"{arm}: model.pt is not the final state_dict")
    loss = result["final_eval_loss"]
    require(math.isfinite(loss) and loss < 6.0, f"{arm}: eval loss {loss} after {SHORT_RUN_STEPS} steps (ln 512 = 6.24 "
            f"at uniform)")
    print(f"{arm}: {SHORT_RUN_STEPS} real steps through run_seed, eval loss {loss:.4f}")


@contextlib.contextmanager
def deterministic_algorithms() -> Iterator[None]:
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def check_training_loop(arm: str, eval_blocks: Tensor) -> None:
    """Pass: after TRAINING_LOOP_STEPS, run_seed's parameters and LOOM selection biases match reference_training."""
    spec = train.ARMS[arm]
    warmup, steps, seed = 5, TRAINING_LOOP_STEPS, 1  # a short warmup, so both parts of the schedule run
    train_blocks = eval_blocks[:steps * train.BATCH_SIZE]
    # Both loops get the same fixed Parcae start state and GRT noise, so the result does not depend on generator order.
    like = torch.empty(train.BATCH_SIZE, train.CONTEXT_LENGTH, train.HIDDEN_SIZE, device=DEVICE)
    noise = train.ParcaeLoop.initial_state(like)
    grt_noise = tuple(part * train.GRT_NOISE_STD for part in (torch.randn(spec.passes, *like.shape, device=DEVICE),
                                                             torch.randn(spec.passes, *like.shape[:-1], device=DEVICE)))
    fixed_parcae = staticmethod(lambda batch_like: noise[:batch_like.shape[0]].to(batch_like.dtype))

    def fixed_grt(self: nn.Module, batch_like: Tensor) -> tuple[Tensor, ...]:
        return tuple(part[:, :batch_like.shape[0]].to(batch_like.dtype) for part in grt_noise)

    # Compiled embedding backward uses atomic adds in random order; recursive_x8 increases that 1e-8 noise to 3e-3.
    with (mock.patch.object(train.ParcaeLoop, "initial_state", fixed_parcae),
          mock.patch.object(train.GRTLoop, "draw_noise", fixed_grt), deterministic_algorithms()):
        with mock.patch.object(train, "WARMUP_STEPS", warmup), tempfile.TemporaryDirectory() as out_dir:
            _, trained = train.run_seed(arm, seed, 1, DEVICE, VOCAB_SIZE, 0, train_blocks,
                                        eval_blocks[:train.BATCH_SIZE], Path(out_dir))
        reference = reference_training(spec, seed, warmup, steps, train_blocks)
    # LOOM's load-balancing state (expert_bias) is a buffer, so it is compared too.
    trained_values = {**dict(trained.named_parameters()), **dict(trained.named_buffers())}
    reference_values = {**dict(reference.named_parameters()), **{
        name: value for name, value in reference.named_buffers() if name.endswith("expert_bias")}}
    worst_name = max(reference_values,
                     key=lambda name: relative_error(trained_values[name], reference_values[name]))
    worst = relative_error(trained_values[worst_name], reference_values[worst_name])
    require(worst < TRAINING_LOOP_TOLERANCE, f"{arm}: run_seed vs reference loop after {steps} steps, worst param rel "
            f"err {worst:.1e} ({worst_name})")
    print(f"{arm}: run_seed = independent training loop after {steps} steps, worst param rel err {worst:.1e}")


def reference_training(spec: train.Arm, seed: int, warmup: int, steps: int, train_blocks: Tensor) -> nn.Module:
    """run_seed's protocol written anew: AdamW (and Muon), warmup, cosine, clipping, batch order, LOOM bias update."""
    torch.manual_seed(seed)
    reference = train.build_model(spec, VOCAB_SIZE).to(DEVICE)
    torch._dynamo.reset()
    # Same compiled model and fused AdamW as run_seed: Adam magnifies compiled-vs-eager differences in tiny gradients.
    compiled = torch.compile(reference)
    named = dict(reference.named_parameters())
    no_decay, matmul = expected_no_decay(spec), expected_muon(spec)
    exempt = [named[name] for name in sorted(no_decay)]
    decayed = [parameter for name, parameter in named.items() if name not in no_decay and name not in matmul]
    groups = [{"params": decayed}] + ([{"params": exempt, "weight_decay": 0.0}] if len(exempt) > 0 else [])
    optimizers = {torch.optim.AdamW(groups, lr=train.LR, fused=True): train.LR}
    if spec.muon:
        # check_muon compares this class with the official loop, so both loops can use it.
        weights = [parameter for name, parameter in named.items() if name in matmul]
        optimizers[muon.Muon(weights, lr=MUON_LR)] = MUON_LR

    def schedule(step: int) -> float:
        if step < warmup:
            return step / warmup
        return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / (steps - warmup)))

    shuffle = torch.Generator(device=DEVICE)
    shuffle.manual_seed(seed)
    order = torch.randperm(train_blocks.shape[0], device=DEVICE, generator=shuffle)
    for step in range(steps):
        for optimizer, base in optimizers.items():
            for group in optimizer.param_groups:
                group["lr"] = base * schedule(step)
        batch = train_blocks[order[step * train.BATCH_SIZE:(step + 1) * train.BATCH_SIZE]].long()
        compiled(input_ids=batch, labels=batch).loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        for optimizer in optimizers:
            optimizer.step()
        # LOOM load balancing after the optimizer step (models/moe.py:688-693): b += lr sign(mean(load) - load).
        with torch.no_grad():
            for module in reference.modules():
                if isinstance(module, (train.RoutedExperts, train.ExpertRouter)):
                    module.expert_bias += LOOM_BIAS_LR * torch.sign(module.expert_load.mean() - module.expert_load)
                    module.expert_load.zero_()
        reference.zero_grad(set_to_none=True)
    return reference


def check_data_parallel(arm: str, batch: Tensor) -> None:
    """Pass: the mean of the two half-batch gradients, each half with its own rows of the fixed noise, equals the
    full-batch gradient. run_seed's all-reduce, row split and per-rank seeding are not run here: they need 2 GPUs."""
    model = build(arm, batch.shape[0])
    noisy = [module for module in model.modules() if hasattr(module, "noise_offset")]
    half = batch.shape[0] // 2
    _, full = loss_and_grads(model, batch)
    _, first = loss_and_grads(model, batch[:half])
    for loop in noisy:
        loop.noise_offset = half
    _, second = loss_and_grads(model, batch[half:])
    halves = {name: (first[name] + second[name]) / 2 for name in full}
    errors = {name: relative_error(halves[name], full[name]) for name in full
              if not shift_only(name, first, second, full)}
    failing = [name for name, error in errors.items() if error >= RELATIVE_TOLERANCE]
    if len(failing) > 0:
        # Rounding alone moves both; with Parcae's or GRT's fixed noise no fp64 copy exists.
        require(len(noisy) == 0, f"{arm}: half-batch gradients vs full batch, {max(errors.values()):.1e}")
        with fp64_routing():
            exact = next_token_grads(float64_copy(model), batch)
            full = loss_and_grads(model, batch)[1]
            halves = {name: (one + two) / 2 for (name, one), two in zip(
                loss_and_grads(model, batch[:half])[1].items(), loss_and_grads(model, batch[half:])[1].values())}
            _, spread = rounding_bounds(model, [batch], failing, next_token_grads)
        for name in failing:
            ours, base = relative_error(halves[name], exact[name]), relative_error(full[name], exact[name])
            require(ours <= 2 * max(base, spread[name], RELATIVE_TOLERANCE),
                    f"{arm}: half-batch gradient {name} vs full batch {errors[name]:.1e}; vs fp64 halves {ours:.1e}, "
                    f"full {base:.1e}, stock rounding range {spread[name]:.1e}")
            print(f"{arm}: half-batch grad {name} vs full batch rel err {errors[name]:.1e}; vs fp64 halves {ours:.1e} "
                  f"<= 2 x max(full {base:.1e}, stock rounding range {spread[name]:.1e})")
    print(f"{arm}: mean of the two half-batch gradients = full-batch gradient, worst rel err "
          f"{max(errors.values()):.1e}")


def lcp_no_decay() -> set[str]:
    """Every RMSNorm gain (design.md, Weight-decay exemption)."""
    blocks = ("prelude", "shared_group.0", "shared_group.1", "coda")
    names = {"embedding_norm.gain", "final_norm.gain"}
    names |= {f"{block}.{norm}.gain" for block in blocks for norm in ("q_norm", "k_norm")}
    names |= {f"application_norms.{index}.{norm}.gain" for index in range(2 + 2 * LCP_LOOPS)
              for norm in ("attn_in", "attn_out", "mlp_in", "mlp_out")}
    return names


def lcp_params() -> int:
    """design.md, Parameter count: tied embedding and its gain, 4 blocks, 4 gains per application, final gain."""
    width, head_dim, hidden, kernel = LCP_WIDTH, LCP_WIDTH // LCP_HEADS, LCP_MLP_HIDDEN, LCP_CANON_KERNEL
    block = (width * 3 * width + kernel * (width + 3 * width + width) + 2 * head_dim + width * LCP_HEADS
             + width * width + width * 2 * hidden + hidden * width)
    return VOCAB_SIZE * width + width + 4 * block + (2 + 2 * LCP_LOOPS) * 4 * width + width


def check_lcp_structure(arm: str) -> None:
    """Pass: design.md's constants, parameter count, exemptions, application schedule and initialization."""
    model = train.build_model(train.ARMS[arm], VOCAB_SIZE)
    require_constants(arm, "LCP", (train.LCP_WIDTH, train.LCP_HEADS, train.LCP_MLP_HIDDEN, train.LCP_CANON_KERNEL,
                                   train.LCP_LOOPS, train.LCP_ROPE_BASE, train.LCP_LOGIT_CAP, train.LCP_NORM_EPS),
                      (LCP_WIDTH, LCP_HEADS, LCP_MLP_HIDDEN, LCP_CANON_KERNEL, LCP_LOOPS, LCP_ROPE_BASE,
                       LCP_LOGIT_CAP, LCP_NORM_EPS))
    count = sum(parameter.numel() for parameter in model.parameters())
    require(count == lcp_params(), f"{arm}: {count} params, expected {lcp_params()}")
    no_decay = {name for name, parameter in model.named_parameters() if getattr(parameter, "_no_weight_decay", False)}
    require(no_decay == lcp_no_decay(), f"{arm}: weight-decay exemptions {sorted(no_decay ^ lcp_no_decay())} differ")
    expected_order = [model.prelude] + [*model.shared_group] * LCP_LOOPS + [model.coda]
    require([id(block) for block in model.schedule()] == [id(block) for block in expected_order]
            and len({id(norms) for norms in model.application_norms}) == len(expected_order),
            f"{arm}: block schedule or per-application norms differ from P, (S1, S2) x {LCP_LOOPS}, C")
    embedding = model.token_embedding.weight.detach().double().reshape(-1)
    std = LCP_WIDTH ** -0.5
    require(abs(embedding.std().item() / std - 1) < std_bound(embedding.numel())
            and abs(embedding.mean().item()) < mean_bound(std, embedding.numel()),
            f"{arm}: embedding std {embedding.std().item():.4f}, expected N(0, {std:.4f})")
    # nn.Linear's default init is U(-1/sqrt(fan_in), 1/sqrt(fan_in)); a Canon weight is U(-1/sqrt(4), 1/sqrt(4)).
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            bound, values = 1 / math.sqrt(module.in_features), module.weight
        elif isinstance(module, train.Canon):
            bound, values = 1 / math.sqrt(LCP_CANON_KERNEL), module.weight
        else:
            continue
        largest = values.abs().max().item()
        require(0.5 * bound < largest <= bound, f"{arm}: {name} max |w| {largest:.4f}, bound {bound:.4f}")
    require(all(bool((model.get_parameter(name) == 1).all()) for name in lcp_no_decay()),
            f"{arm}: RMSNorm gains not 1 at init")
    print(f"{arm}: LCP-32 {count} params, {len(no_decay)} gains exempt, schedule P (S1 S2) x {LCP_LOOPS} C, inits as "
          f"design.md")


def lcp_reference(model: nn.Module, dtype: torch.dtype) -> nn.Module:
    """The design's reference model.py (not train.py) with the weights of model, in dtype."""
    spec = importlib.util.spec_from_file_location("lcp_reference", LCP_REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = module.build_model().to(DEVICE)
    reference.load_state_dict(model.state_dict())
    return reference.to(dtype)


def lcp_reference_grads(reference: nn.Module, batch: Tensor) -> tuple[Tensor, Tensor, Gradients]:
    """Logits, next-token loss and gradients of the reference model, in its own dtype."""
    reference.zero_grad(set_to_none=True)
    logits = reference(batch)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), batch[:, 1:].reshape(-1))
    loss.backward()
    return logits.detach(), loss.detach(), gradients(reference)


def check_lcp_reference(arm: str, batches: list[Tensor]) -> None:
    """Pass: at init and off init, train.py's LCP-32, eager and compiled, matches the reference model.py in logits and
    loss; a gradient over tolerance passes if its distance from fp64 is at most 2x the reference fp32's, and the RMS
    gradient error over parameters meets the same bound."""
    batch = batches[0]
    for off_init in (False, True):
        state = init_label(off_init)
        model = build(arm, batch.shape[0])
        if off_init:
            move_off_init(model)
        reference, exact = lcp_reference(model, torch.float32), lcp_reference(model, torch.float64)
        torch._dynamo.reset()
        compiled = torch.compile(model)
        ours_mean, compiled_mean, reference_mean = {}, {}, {}
        for index, values in enumerate(batches):
            model.zero_grad(set_to_none=True)
            output = model(input_ids=values, labels=values)
            output.loss.backward()
            ours = gradients(model)
            compiled_loss, compiled_grads = loss_and_grads(model, values, compiled)
            logits, loss, theirs = lcp_reference_grads(reference, values)
            _, _, truth = lcp_reference_grads(exact, values)
            if index == 0:
                logits_error = relative_error(output.logits, logits)
                loss_errors = [abs(value.item() - loss.item()) / loss.item() for value in (output.loss, compiled_loss)]
                require(logits_error < RELATIVE_TOLERANCE and max(loss_errors) < RELATIVE_TOLERANCE,
                        f"{arm} ({state}): vs the reference model.py, logits rel err {logits_error:.1e}, loss eager / "
                        f"compiled {loss_errors[0]:.1e} / {loss_errors[1]:.1e}")
                require(zero_gradient_names(ours) == set(), f"{arm} ({state}): zero gradients "
                        f"{sorted(zero_gradient_names(ours))}")
            for name in ours:
                ours_mean[name] = ours_mean.get(name, 0.0) + relative_error(ours[name], truth[name]) / len(batches)
                compiled_mean[name] = (compiled_mean.get(name, 0.0)
                                       + relative_error(compiled_grads[name], truth[name]) / len(batches))
                reference_mean[name] = (reference_mean.get(name, 0.0)
                                        + relative_error(theirs[name], truth[name]) / len(batches))
        for label, distances in (("eager", ours_mean), ("compiled", compiled_mean)):
            worst = max(distances, key=lambda name: distances[name] / max(reference_mean[name], RELATIVE_TOLERANCE))
            bound = 2 * max(reference_mean[worst], RELATIVE_TOLERANCE)
            require(distances[worst] <= bound, f"{arm} ({state}): {label} grad {worst} vs fp64 {distances[worst]:.1e}, "
                    f"the reference's fp32 model {reference_mean[worst]:.1e}")
            rms = math.sqrt(sum(value ** 2 for value in distances.values()) / len(distances))
            reference_rms = math.sqrt(sum(value ** 2 for value in reference_mean.values()) / len(reference_mean))
            require(rms <= 2 * max(reference_rms, RELATIVE_TOLERANCE),
                    f"{arm} ({state}): {label} RMS gradient error vs fp64 {rms:.1e}, the reference's fp32 model "
                    f"{reference_rms:.1e}")
            print(f"{arm} ({state}): {label} = the reference model.py, logits rel err {logits_error:.1e}; gradients "
                  f"vs fp64 over {len(batches)} batches RMS {rms:.1e} (reference fp32 {reference_rms:.1e}), worst "
                  f"{worst} {distances[worst]:.1e} <= {bound:.1e}")


def check_push_arms() -> None:
    """Pass: push.py builds a Kaggle kernel for each arm of train.ARMS and for no other arm."""
    require(set(push.ARMS) == set(train.ARMS),
            f"push.ARMS {sorted(push.ARMS)} differ from train.ARMS {sorted(train.ARMS)}")
    print(f"push.ARMS = train.ARMS ({len(train.ARMS)} arms)")


def main() -> None:
    named_arms = sys.argv[1:]
    arms = named_arms if len(named_arms) > 0 else list(train.ARMS)
    unknown = [arm for arm in arms if arm not in train.ARMS]
    require(len(unknown) == 0, f"unknown arms {unknown}")
    check_push_arms()
    check_protocol()
    loops = {train.ARMS[arm].loop for arm in arms}
    check_attention_kernel(DEVICE)
    eval_blocks = train.to_blocks(train.load_packed("validation")).to(DEVICE)
    batches = [eval_blocks[start:start + 32].long() for start in range(0, 128, 32)]
    batch = batches[0]
    if any(loop in OUROBOROS_LOOPS for loop in loops):
        check_ouroboros_kernels(DEVICE)
    if "loom" in loops:
        check_loom_kernels(DEVICE)
    if any(loop in MIXTURE_LOOPS for loop in loops):
        check_mixture_router_kernel(DEVICE)
    if "ouroboros_mixture_dca" in loops:
        check_dca_kernels(DEVICE)
    if any(train.ARMS[arm].mamba3 for arm in arms):
        check_mamba_kernel(DEVICE)
    for arm in arms:
        spec = train.ARMS[arm]
        if spec.loop == "lcp":
            check_lcp_structure(arm)
            check_lcp_reference(arm, batches)
            check_causality(arm, batch)
            check_graph_breaks(arm, batch)
            continue
        check_structure(arm)
        if spec.muon:
            check_muon(arm)
        check_unrolled(arm, batch)
        with fp64_routing() if spec.loop in MIXTURE_LOOPS else contextlib.nullcontext():
            check_against_stock(arm, batches, off_init=False)
            check_against_stock(arm, batches, off_init=True)
            check_precision(arm, batches)
            if spec.loop in OUROBOROS_LOOPS:
                check_ouroboros_reference(arm, batches)
        check_causality(arm, batch)
        if spec.loop in (*OUROBOROS_LOOPS, "hypernet"):
            check_graph_breaks(arm, batch)
    if "parcae" in loops:
        check_parcae_noise()
    for arm in arms:
        if train.ARMS[arm].loop == "grt":
            check_grt_noise(arm, batch)
    run_arms = named_arms if len(named_arms) > 0 else ["recursive_x2", "real_18"]
    for arm in run_arms:
        check_short_run(arm, eval_blocks)
        check_training_loop(arm, eval_blocks)
        check_data_parallel(arm, batch)
    print("recursion check: PASS")


if __name__ == "__main__":
    main()
