"""Train GPT-Neo on TinyStories with its middle layers looped (weight-shared), against GPT-Neo models whose layers are
all unique at the same effective depth. Each run writes results/<arm>/seed_<seed>/metrics.json and model.pt; a smoke
run (--max-steps-per-epoch) writes to results_smoke/ instead.

How each method follows its paper: research/recursion_methods.md."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import transformers
import triton
from torch import nn
from transformers import GPTNeoConfig, GPTNeoForCausalLM, PreTrainedTokenizerFast, get_cosine_schedule_with_warmup
from transformers.activations import NewGELUActivation
from transformers.modeling_outputs import CausalLMOutput
from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoBlock, GPTNeoSelfAttention

from muon import Muon, mark_maps
from prepare_data import DATA_SHA256, token_sha256
from provenance import code_sha256
from triton_kernels.attention import gpt_neo_attention
from triton_kernels.dca import grn_read
from triton_kernels.grt import grt_update
from triton_kernels.hyperloop import hyperloop_read
from triton_kernels.loom import loom_experts, loom_route
from triton_kernels.mamba import STATE, mamba_scan
from triton_kernels.mesh import mesh_step
from triton_kernels.ouroboros import (
    Grouping,
    group_tokens,
    ouroboros_gate,
    ouroboros_mlp,
    ouroboros_out,
    ouroboros_qkv_extra,
    ouroboros_style,
)

ROOT = Path(__file__).parent
TOKENIZER_DIR = ROOT / "tokenizer"
PACKED_DIR = ROOT / "packed_cache"
RESULTS_DIR = ROOT / "results"
SMOKE_RESULTS_DIR = ROOT / "results_smoke"

VRAM_CAP_GB = 15
CONTEXT_LENGTH = 128
HIDDEN_SIZE = 16
NUM_HEADS = 4    # TinyStories-1M's head_dim=4 (64/16), not its raw head count (would give head_dim=1 here)
WINDOW_SIZE = 16  # TinyStories-1M's window/context ratio (256/2048), scaled to this context_length
BATCH_SIZE = 640
LR = 1e-2
MUON_LR = 0.02  # the official code's default
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 500
GRAD_CLIP_NORM = 1.0
EPOCHS = 3
LOG_EVERY_STEPS = 500
# cuBLAS sums 81,920 tokens on few threads; 256 bmm partial sums: 18-layer step 38.6 -> 29.0 ms, RTX 5080 Laptop.
WEIGHT_GRAD_CHUNKS = 256


@dataclass(frozen=True)
class Arm:
    """One model: the first and the last layer run once, the middle layers run passes times in order."""
    unique_layers: int
    passes: int
    loop: str = "plain"  # "plain", "mesh" or a loop of build_loop
    residual_scale: bool = False  # LoopedBlock, s = 1/passes
    peri_ln: bool = False  # LoopedBlock, output LayerNorms
    mamba3: bool = False  # Mamba3Attention in every layer, no position embedding
    xielu: bool = False  # XIELU in every MLP
    muon: bool = False  # Muon for the matmul weights, AdamW for the rest
    epochs: int = EPOCHS
    steps: int | None = None  # total training steps, if training stops inside its last epoch


ARMS = {
    "recursive_x2": Arm(4, 2),
    "real_6": Arm(6, 1),
    "recursive_x4": Arm(4, 4),
    "real_10": Arm(10, 1),
    "recursive_x8": Arm(4, 8),
    "real_18": Arm(18, 1),
    "reinject_x8": Arm(4, 8, "reinject"),
    "hyperloop_x8": Arm(4, 8, "hyperloop"),
    "parcae_x8": Arm(4, 8, "parcae"),
    "grt_x8": Arm(4, 8, "grt"),
    "mesh_x8": Arm(4, 8, "mesh"),
    "scaled_x8": Arm(4, 8, residual_scale=True),
    "periln_x8": Arm(4, 8, peri_ln=True),
    "loom_periln_x8": Arm(4, 8, "loom", peri_ln=True),
    "hypernet_periln_x8": Arm(4, 8, "hypernet", peri_ln=True),
    # Equal training compute: 1.52x real_18's FLOPs per token, so 2 epochs give 1.015x real_18's 3 epochs.
    "ouroboros_periln_x8": Arm(4, 8, "ouroboros", peri_ln=True, epochs=2),
    "ouroboros_hypernet_periln_x8": Arm(4, 8, "ouroboros_hypernet", peri_ln=True, epochs=2),
    # 1.736x real_18's training FLOPs per token (0.900 M vs 0.518 M, causal attention counted), so 30,114 / 1.736 steps.
    "ouroboros_mixture_periln_x8": Arm(4, 8, "ouroboros_mixture", peri_ln=True, epochs=2, steps=17_344),
    # 1.8285x real_18's training FLOPs per token (0.948 M: the mixture, and w . LN(G) and the weighting per entry read).
    "mixture_dca_periln_x8": Arm(4, 8, "ouroboros_mixture_dca", peri_ln=True, epochs=2, steps=16_469),
    # 1.9500x real_18's training FLOPs per token (1.011 M): the DCA mixture with Mamba-3's projections and scan (1,280
    # MACs per token and layer: state turn, two rank-1 updates, readout) in place of the attention.
    "mamba3_xielu_periln_x8": Arm(4, 8, "ouroboros_mixture_dca", peri_ln=True, mamba3=True, xielu=True, epochs=2,
                                  steps=15_443),
    # The same model and steps: the project's compute excludes the optimizer (Muon: 0.05% of a step's MACs).
    "mamba3_xielu_muon_periln_x8": Arm(4, 8, "ouroboros_mixture_dca", peri_ln=True, mamba3=True, xielu=True, muon=True,
                                       epochs=2, steps=15_443),
    # Not GPT-Neo: LCPModel, 4 unique blocks, LCP_LOOPS passes of the middle 2.
    # 2.119x real_18's training FLOPs per token (1.099 M: matmuls, causal attention and the Canon convolutions).
    "lcp32_x4": Arm(4, 4, "lcp", epochs=2, steps=14_210),
}
LAYER_NORM_EPS = 1e-5  # GPTNeoConfig's layer_norm_epsilon, for the norms these methods add
INIT_STD = 0.02  # GPTNeoConfig's default initializer_range
RMS_NORM_EPS = torch.finfo(torch.float32).eps  # F.rms_norm's default for fp32, the training dtype
# Keep factor exp(-dt A) at init in every channel (github.com/sandyresearch/parcae, parcae_lm/models/parcae/init.py).
PARCAE_INIT_DECAY = 0.2 ** 0.5
PARCAE_NOISE_BOUND = math.erf(3 / math.sqrt(2))  # uniform bound of trunc_normal_ for a cut at 3 std
GRT_GATE_BIAS_INIT = 4.0  # g = sigmoid(4) = 0.98 at the start (official GRT code, model.py, gate_init_bias)
GRT_NOISE_STD = 0.1  # sigma_x = sigma_g (arXiv:2608.15062, Sec. 4; official code config/_common.py, noise_std)
HYPERLOOP_STREAMS = 4  # n, the paper's setting (Zeitoun et al. 2026, Sec. 4)
HYPERLOOP_GATE_INIT = 0.01  # alpha_pre, alpha_post, alpha_res: mHC, Xie et al. 2025, arXiv:2512.24880, Table 5
REINJECT_INIT_LOGIT = 4.6  # w = sigmoid(4.6) = 0.99 (Marchenko et al. 2026, arXiv:2610.00673, App. F.2)
LOW_RANK_TARGETS = ("q", "k", "v", "out", "fc", "proj")  # Ouroboros' Q, K, V, O, up, down (no gate in GPT-Neo)
# (A per target, B per target) of one looped layer: A is (rank, in), B is (out, rank).
Bases = tuple[Mapping[str, torch.Tensor], Mapping[str, torch.Tensor]]
OUROBOROS_RANK = 4  # r / d = 1/4; the code's r = 32 (scripts/train_v2.py:26) would be full rank at d = 16
OUROBOROS_ALPHA = 16.0  # scripts/train_v2.py:36
OUROBOROS_SCALING = OUROBOROS_ALPHA / OUROBOROS_RANK  # the code's alpha / rank (ouroboros_v2.py:174)
OUROBOROS_STYLE_DIM = min(128, HIDDEN_SIZE)  # the code's s = 128 (scripts/train_v2.py:38); s <= d and s >= r
OUROBOROS_GATE_BIAS = -2.0  # sigmoid(-2) = 0.12, so the gate keeps 88% of h at init (paper Sec. 3.4)
OUROBOROS_STEP_NORM_EPS = 1e-6  # PerStepLayerNorm default (ouroboros_v2.py:55)
# LOOM's 2 shared experts (github.com/hed-ucas/LOOM, a2ee5a7, T_moe_L10.yaml) at the dense MLP's parameter count:
# 8 experts x width 8 = 64 hidden units = the MLP's 4 x HIDDEN_SIZE, so the routers are the only added parameters.
LOOM_ROUTED_EXPERTS = 6
LOOM_SHARED_EXPERTS = 2
LOOM_ROUTED_TOP_K = 2
LOOM_EXPERT_WIDTH = 8
LOOM_BIAS_LR = 2e-3
HYPERNET_EMBEDDING_DIM = 4
HYPERNET_RANK = 4
MIXTURE_EXPERTS = 8
MIXTURE_TOP_K = 2  # the hypernetworks each token uses, chosen once for all passes
HYPERNET_SCALING = OUROBOROS_ALPHA / HYPERNET_RANK  # LoRA's alpha / r (arXiv:2106.09685, Sec. 4.1)
# LCP-32: research/lcp32/design.md.
LCP_WIDTH = 32
LCP_HEADS = 4
LCP_MLP_HIDDEN = 80
LCP_CANON_KERNEL = 4  # the current token and the 3 before it
LCP_LOOPS = 4
LCP_ROPE_BASE = 10000.0
LCP_LOGIT_CAP = 30.0
LCP_NORM_EPS = 1e-6
# Mamba-3: dt log-uniform in [DT_MIN, DT_MAX] with a floor (mamba_ssm 2.3.2, modules/mamba3.py).
MAMBA_DT_MIN, MAMBA_DT_MAX, MAMBA_DT_INIT_FLOOR = 1e-3, 1e-1, 1e-4
XIELU_BETA_N = 0.5
XIELU_ALPHA_INIT = 0.8  # alpha_p and alpha_n at init


def apply_vram_cap(device: torch.device, gb: float = VRAM_CAP_GB) -> None:
    """Limits this process's CUDA allocations on device to gb GiB."""
    if device.type != "cuda":
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    total = torch.cuda.get_device_properties(index).total_memory
    fraction = min(1.0, gb * (1 << 30) / total)  # smaller GPUs: use it all instead of crashing
    torch.cuda.set_per_process_memory_fraction(fraction, index)


def exempt_from_weight_decay(*parameters: nn.Parameter) -> None:
    """Marks parameters that run_seed trains with weight_decay 0."""
    for parameter in parameters:
        parameter._no_weight_decay = True


def layer_order(unique_layers: int, passes: int) -> list[int]:
    return [0] + list(range(1, unique_layers - 1)) * passes + [unique_layers - 1]


def effective_depth(arm: str) -> int:
    return len(layer_order(ARMS[arm].unique_layers, ARMS[arm].passes))


def assign_jobs(jobs: list[tuple[str, int]], gpus: int) -> list[list[tuple[str, int]]]:
    """Longest job first onto the least-loaded GPU."""
    # A job's cost is its effective depth: T4 step 45, 72 and 126 ms at depth 6, 10 and 18.
    loads = [0] * gpus
    groups: list[list[tuple[str, int]]] = [[] for _ in range(gpus)]
    for arm, seed in sorted(jobs, key=lambda job: -effective_depth(job[0])):
        index = loads.index(min(loads))
        groups[index].append((arm, seed))
        loads[index] += effective_depth(arm)
    return groups


def attention_window(attention: GPTNeoSelfAttention, length: int) -> int:
    """The number of positions each query of attention sees: the local window, or length in a global layer."""
    return attention.config.window_size if attention.attention_type == "local" else length


def windowed_attention(attention: GPTNeoSelfAttention, query: torch.Tensor, key: torch.Tensor,
                       value: torch.Tensor) -> torch.Tensor:
    """GPT-Neo's causal softmax(q k^T) v in the window of attention; the kernel applies the mask."""
    return gpt_neo_attention(query, key, value, attention_window(attention, query.shape[-2]))


class _ChunkedWeightGradLinear(torch.autograd.Function):
    """F.linear whose weight gradient is a sum of WEIGHT_GRAD_CHUNKS partial sums from one bmm."""

    @staticmethod
    def forward(ctx, inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        ctx.save_for_backward(inputs, weight)
        ctx.has_bias = bias is not None
        return F.linear(inputs, weight, bias)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        inputs, weight = ctx.saved_tensors
        flat_inputs = inputs.reshape(-1, inputs.shape[-1])
        flat_grad = grad_output.reshape(-1, grad_output.shape[-1])
        chunks = math.gcd(flat_inputs.shape[0], WEIGHT_GRAD_CHUNKS)
        partial = torch.bmm(flat_grad.reshape(chunks, -1, flat_grad.shape[-1]).transpose(1, 2),
                            flat_inputs.reshape(chunks, -1, flat_inputs.shape[-1]))
        grad_bias = flat_grad.sum(0) if ctx.has_bias else None
        return grad_output @ weight, partial.sum(0), grad_bias


class ChunkedGradLinear(nn.Linear):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return _ChunkedWeightGradLinear.apply(inputs, self.weight, self.bias)


class ReinjectedLoop(nn.Module):
    """The middle-layer passes; pass t > 1 starts from w e + (1 - w) h_{t-1}, e the loop input, w a learned scalar.
    Source: Marchenko et al. 2026, arXiv:2610.00673, Sec. 4.1, Eq. 1."""

    def __init__(self, blocks: list[nn.Module], passes: int):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.passes = passes
        self.mix_logit = nn.Parameter(torch.tensor(REINJECT_INIT_LOGIT))
        exempt_from_weight_decay(self.mix_logit)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        loop_input = hidden_states
        mix = torch.sigmoid(self.mix_logit)
        for pass_index in range(self.passes):
            if pass_index > 0:
                hidden_states = mix * loop_input + (1 - mix) * hidden_states
            for block in self.blocks:
                hidden_states = block(hidden_states, **kwargs)[0]
        return (hidden_states,)


class HyperLoop(nn.Module):
    """The middle-layer passes over n streams, mixed by a per-pass hyper-connection; streams averaged at the end.
    Source: Zeitoun, Torroba-Hennigen, Kim 2026, arXiv:2604.21254, Sec. 3 (no public code)."""

    def __init__(self, blocks: list[nn.Module], passes: int, width: int, streams: int = HYPERLOOP_STREAMS):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.passes, self.streams = passes, streams
        flat = streams * width
        # Dim 1 holds the rows pre, post, res of a pass.
        self.weight = nn.Parameter(torch.empty(passes, 3, streams, flat).normal_(0.0, INIT_STD))
        self.bias = nn.Parameter(torch.zeros(passes, 3, streams))
        self.gate = nn.Parameter(torch.full((passes, 3), HYPERLOOP_GATE_INIT))
        self.norm_weight = nn.Parameter(torch.ones(passes, flat))
        self.loop_embedding = nn.Parameter(torch.empty(passes, width).normal_(0.0, INIT_STD))

    def read(self, streams: torch.Tensor, pass_index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """mixed = sum_k H_pre[k] y_k, H_post / 2 and diag(H_res) of one pass, from the fused kernels."""
        lead, flat_width = streams.shape[:-2], streams.shape[-2] * streams.shape[-1]
        mixed, write, keep = hyperloop_read(
            streams.reshape(-1, flat_width), self.weight[pass_index].flatten(0, 1),
            self.gate[pass_index].repeat_interleave(self.streams), self.bias[pass_index].flatten(),
            self.norm_weight[pass_index], self.streams, RMS_NORM_EPS)
        return mixed.view(*lead, -1), write.view(*lead, -1), keep.view(*lead, -1)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        streams = hidden_states.unsqueeze(-2).expand(*hidden_states.shape[:-1], self.streams, -1)
        for pass_index in range(self.passes):
            mixed, write, keep = self.read(streams, pass_index)
            for block in self.blocks:
                mixed = block(mixed, **kwargs)[0]
            output = mixed + self.loop_embedding[pass_index]
            streams = keep.unsqueeze(-1) * streams + (2.0 * write).unsqueeze(-1) * output.unsqueeze(-2)
        return (streams.mean(-2),)


class ParcaeLoop(nn.Module):
    """The middle-layer passes on a state x <- exp(-dt A) x + dt B LN(loop input), x <- F(x); C maps the last x out.
    Source: Prairie et al. 2026, arXiv:2604.12946 (official code: github.com/sandyresearch/parcae)."""

    def __init__(self, blocks: list[nn.Module], passes: int, width: int):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.passes = passes
        self.input_norm = nn.LayerNorm(width, eps=LAYER_NORM_EPS)
        self.log_A = nn.Parameter(torch.zeros(width))
        dt = -math.log(PARCAE_INIT_DECAY)
        self.dt_bias = nn.Parameter(torch.full((width,), dt + math.log(-math.expm1(-dt))))  # inverse softplus
        self.B = nn.Parameter(torch.eye(width))
        self.C = nn.Parameter(nn.init.orthogonal_(torch.empty(width, width), gain=INIT_STD * math.sqrt(width)))
        exempt_from_weight_decay(self.log_A, self.dt_bias, self.B, self.C, self.input_norm.weight,
                                 self.input_norm.bias)

    @staticmethod
    def initial_state(like: torch.Tensor) -> torch.Tensor:
        """N(0, INIT_STD) noise cut at 3 std, drawn as trunc_normal_ draws it."""
        # Inline because trunc_normal_'s .item() calls break the compiled graph.
        uniform = (2 * torch.rand_like(like) - 1) * PARCAE_NOISE_BOUND
        return (torch.erfinv(uniform) * (INIT_STD * math.sqrt(2))).clamp(-3 * INIT_STD, 3 * INIT_STD)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        injected = F.linear(self.input_norm(hidden_states), self.B)
        dt = F.softplus(self.dt_bias)
        keep = torch.exp(-dt * torch.exp(self.log_A))
        state = self.initial_state(hidden_states)
        for _ in range(self.passes):
            state = keep * state + dt * injected
            for block in self.blocks:
                state = block(state, **kwargs)[0]
        return (F.linear(state, self.C),)


class MeSHLoop(nn.Module):
    """The first layer and the middle-layer passes, each step reading its input from a routed memory buffer.
    Source: Yu et al. 2026, arXiv:2510.07739, Sec. 3.2, App. C (official code: github.com/LivingFutureLab/MeSH)."""

    linear = staticmethod(_ChunkedWeightGradLinear.apply)

    def __init__(self, first: nn.Module, blocks: list[nn.Module], passes: int, width: int):
        super().__init__()
        self.first = first
        self.blocks = nn.ModuleList(blocks)
        self.passes = passes
        self.slots = passes + 3  # the paper's B = N_loop + 3 (App. E.2)
        # Step 0 is the first layer, step p + 1 is pass p; rows are the write logits, then the read logits.
        self.router_weight = nn.Parameter(torch.empty(passes + 1, 2 * self.slots, width).normal_(0.0, INIT_STD))
        self.router_bias = nn.Parameter(torch.zeros(passes + 1, 2 * self.slots))
        exempt_from_weight_decay(self.router_bias)

    def route(self, state: torch.Tensor, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The write and the read weights over the slots of one step."""
        logits = self.linear(state, self.router_weight[step], self.router_bias[step])
        # Not one softmax over unflatten(-1, (2, B)): TorchInductor 2.13.0 gets its gradient 25-36% wrong (check.py).
        return torch.softmax(logits[..., :self.slots], dim=-1), torch.softmax(logits[..., self.slots:], dim=-1)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        # The buffer is never stored: sum_b r_b m_b = r_0 e + sum_i <r, w_i> y_i over the kept outputs y_i.
        lead, width = hidden_states.shape[:-1], hidden_states.shape[-1]
        embeddings = hidden_states.reshape(-1, width)
        write, read = self.route(embeddings, 0)
        state, writes, kept = hidden_states, [], []
        for step in range(self.passes + 1):
            if step == 0:
                output = self.first(state, **kwargs)[0]
            else:
                output = state
                for block in self.blocks:
                    output = block(output, **kwargs)[0]
            writes.append(write)
            kept.append(output.reshape(-1, width))
            has_next = step < self.passes
            # The kernels ignore the router after the last pass.
            router = step + 1 if has_next else step
            flat, write, read = mesh_step(embeddings, kept, writes, read, self.router_weight[router],
                                          self.router_bias[router], self.slots, has_next)
            state = flat.view(*lead, width)
        return (state,)


class GRTLoop(nn.Module):
    """The middle-layer passes with a noisy gated update h <- g h + (1 - g) F(W_proj [h + eps_x; h_pre]).
    Source: Hegazy et al. 2026, arXiv:2608.15062, Sec. 3 (code: github.com/Amr-Hegazy1/gated-recurrent-transformer)."""

    linear = staticmethod(_ChunkedWeightGradLinear.apply)

    def __init__(self, blocks: list[nn.Module], passes: int, width: int):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)
        self.passes = passes
        self.project = nn.Linear(2 * width, width, bias=False)
        self.state_norm = nn.LayerNorm(width, eps=LAYER_NORM_EPS, bias=False)
        self.input_norm = nn.LayerNorm(width, eps=LAYER_NORM_EPS, bias=False)
        self.joint_norm = nn.LayerNorm(2 * width, eps=LAYER_NORM_EPS, bias=False)
        self.gate_hidden = nn.Linear(2 * width, width, bias=False)
        self.gate_out = nn.Linear(width, width)
        for linear in (self.project, self.gate_hidden, self.gate_out):
            nn.init.normal_(linear.weight, 0.0, INIT_STD)
        nn.init.constant_(self.gate_out.bias, GRT_GATE_BIAS_INIT)
        exempt_from_weight_decay(self.state_norm.weight, self.input_norm.weight, self.joint_norm.weight,
                                 self.gate_out.bias)

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        # W_proj [h; h_pre] = W_h h + W_pre h_pre, and the h_pre half is the same on every pass.
        loop_input = hidden_states
        width = loop_input.shape[-1]
        project = self.project.weight
        injected = self.linear(loop_input, project[:, width:], None)
        normed_input = self.input_norm(loop_input)
        noise = self.noise(loop_input)
        state = loop_input
        for pass_index in range(self.passes):
            projected = state if noise is None else state + noise[0][pass_index]
            output = self.linear(projected, project[:, :width], None) + injected
            for block in self.blocks:
                output = block(output, **kwargs)[0]
            gate_noise = None if noise is None else noise[1][pass_index]
            state = self.update(state, output, normed_input, gate_noise)
        return (state,)

    def noise(self, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        """eps_x and eps_g of every pass in training mode, None in eval mode."""
        if not self.training:
            return None
        return self.draw_noise(like)

    def draw_noise(self, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """eps_x (passes, *like.shape) and eps_g (passes, *like.shape[:-1]): one gate noise per token."""
        state_noise = torch.randn(self.passes, *like.shape, device=like.device, dtype=like.dtype)
        gate_noise = torch.randn(self.passes, *like.shape[:-1], device=like.device, dtype=like.dtype)
        return state_noise * GRT_NOISE_STD, gate_noise * GRT_NOISE_STD

    def update(self, state: torch.Tensor, output: torch.Tensor, normed_input: torch.Tensor,
               gate_noise: torch.Tensor | None) -> torch.Tensor:
        """g h + (1 - g) o from the fused kernels."""
        width = state.shape[-1]
        return grt_update(state.reshape(-1, width), output.reshape(-1, width), normed_input.reshape(-1, width),
                          self.state_norm.weight, self.joint_norm.weight, self.gate_hidden.weight,
                          self.gate_out.weight, self.gate_out.bias, self.state_norm.eps,
                          None if gate_noise is None else gate_noise.reshape(-1)).view_as(state)


class LoopedBlock(GPTNeoBlock):
    """A looped GPT-Neo block with residual branches h <- h + s N_out(f(LN(h))).
    Source: Wang et al. 2026, arXiv:2606.18524v3, Table 1 (s = 1/N); Kim et al. 2025, arXiv:2502.02732v3, Eq. 3."""

    def forward(self, hidden_states: torch.Tensor, layer_past=None, attention_mask: torch.Tensor | None = None,
                use_cache: bool = False, output_attentions: bool = False, **kwargs) -> tuple[torch.Tensor, None]:
        attn_output = self.attn(self.ln_1(hidden_states), layer_past=layer_past, attention_mask=attention_mask,
                                use_cache=use_cache, output_attentions=output_attentions)[0]
        hidden_states = hidden_states + self.branch_scale * self.attn_out_norm(attn_output)
        feed_forward = self.mlp(self.ln_2(hidden_states))
        return hidden_states + self.branch_scale * self.mlp_out_norm(feed_forward), None


def make_looped_block(block: GPTNeoBlock, branch_scale: float, peri_ln: bool) -> None:
    """Makes block a LoopedBlock with s = branch_scale and, if peri_ln, output LayerNorms as N_out."""
    block.__class__ = LoopedBlock
    block.branch_scale = branch_scale
    for name in ("attn_out_norm", "mlp_out_norm"):
        if not peri_ln:
            setattr(block, name, nn.Identity())
            continue
        norm = nn.LayerNorm(HIDDEN_SIZE, eps=LAYER_NORM_EPS)
        # Megatron-LM, the paper's framework, does not decay biases and norm gains by default.
        exempt_from_weight_decay(norm.weight, norm.bias)
        setattr(block, name, norm)


def require_looped_block(block: nn.Module, loop_name: str) -> None:
    if not isinstance(block, LoopedBlock):
        raise ValueError(f"the {loop_name} loop needs LoopedBlock layers")


class GPTNeoFusedAttention(GPTNeoSelfAttention):
    """GPTNeoSelfAttention with one 16 -> 48 q, k, v projection and Triton kernels for softmax(q k^T) v (no scale)."""

    linear = staticmethod(_ChunkedWeightGradLinear.apply)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, layer_past=None,
                use_cache: bool = False, output_attentions: bool = False, **kwargs) -> tuple[torch.Tensor, None]:
        # The model passes only its causal mask (no padding), and the kernels apply it with the local window.
        if layer_past is not None or output_attentions:
            raise ValueError("the fused attention has no key/value cache and returns no attention weights")
        weight = torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight])
        qkv = self.linear(hidden_states, weight, None)
        query, key, value = (self._split_heads(part, self.num_heads, self.head_dim)
                             for part in qkv.split(self.embed_dim, dim=-1))
        attn_output = self._merge_heads(windowed_attention(self, query, key, value), self.num_heads, self.head_dim)
        return self.resid_dropout(self.out_proj(attn_output)), None


class Mamba3Attention(nn.Module):
    """The Mamba-3 SISO layer (Lahoti et al. 2026, arXiv:2603.15569), in the place of
    GPT-Neo's attention. As y = (L * C B^T) x, its C, B and x are the query, key and value, so q_proj, k_proj and v_proj
    give them; every other input (z, dt, A, lambda, theta) comes from extra_proj."""

    num_heads, head_dim, attention_type = NUM_HEADS, HIDDEN_SIZE // NUM_HEADS, "mamba3"
    linear = staticmethod(_ChunkedWeightGradLinear.apply)

    def __init__(self, width: int):
        super().__init__()
        self.embed_dim = width
        self.q_proj = nn.Linear(width, STATE, bias=False)
        self.k_proj = nn.Linear(width, STATE, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)
        # Rows: z (width), dt, A and lambda (one per head each), theta (STATE / 2).
        self.extra_proj = nn.Linear(width, width + 3 * self.num_heads + STATE // 2, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        for linear in (self.q_proj, self.k_proj, self.v_proj, self.extra_proj, self.out_proj):
            nn.init.normal_(linear.weight, 0.0, INIT_STD)
        mark_maps(self.extra_proj.weight, (width, self.num_heads, self.num_heads, self.num_heads, STATE // 2))
        self.resid_dropout = nn.Dropout(0.0)
        self.b_norm_weight = nn.Parameter(torch.ones(STATE))
        self.c_norm_weight = nn.Parameter(torch.ones(STATE))
        self.b_bias = nn.Parameter(torch.ones(self.num_heads, 1, STATE))
        self.c_bias = nn.Parameter(torch.ones(self.num_heads, 1, STATE))
        self.d_skip = nn.Parameter(torch.ones(self.num_heads))
        dt = torch.exp(torch.rand(self.num_heads) * math.log(MAMBA_DT_MAX / MAMBA_DT_MIN) + math.log(MAMBA_DT_MIN))
        dt = dt.clamp(min=MAMBA_DT_INIT_FLOOR)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))  # inverse softplus
        # mamba_ssm modules/mamba3.py exempts dt_bias and D.
        exempt_from_weight_decay(self.dt_bias, self.d_skip)
        # ouroboros_out adds a bias; Mamba-3 has none.
        self.register_buffer("no_bias", torch.zeros(width), persistent=False)

    @staticmethod
    def _split_heads(values: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
        return values.view(*values.shape[:-1], num_heads, head_dim).transpose(1, 2)

    @staticmethod
    def _merge_heads(values: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
        return values.transpose(1, 2).reshape(values.shape[0], -1, num_heads * head_dim)

    def mix(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        """The gated scan of C, B and x (batch, heads, T, head_dim) with extra inputs of any leading shape."""
        return mamba_scan(query, key, value, extra.reshape(-1, extra.shape[-1]), self.b_norm_weight,
                          self.c_norm_weight, self.b_bias, self.c_bias, self.d_skip, self.dt_bias)

    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs
                ) -> tuple[torch.Tensor, None]:
        weight = torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight, self.extra_proj.weight])
        projected = self.linear(hidden_states, weight, None)
        *tiles, extra = projected.split([STATE, STATE, self.embed_dim, self.extra_proj.out_features], dim=-1)
        query, key, value = (self._split_heads(tile, self.num_heads, self.head_dim) for tile in tiles)
        merged = self._merge_heads(self.mix(query, key, value, extra), self.num_heads, self.head_dim)
        return self.linear(merged, self.out_proj.weight, None), None


class NoPositions(nn.Module):
    """GPT-Neo's wpe without positions: Mamba-3 carries them in its recurrence."""

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=position_ids.device)


class XIELU(nn.Module):
    """alpha_p x^2 + 0.5 x for x > 0, else alpha_n (e^x - 1 - x) + 0.5 x, with trained alpha_p and alpha_n > 0.5
    (Huang and Schlag 2024, arXiv:2411.13010)."""

    def __init__(self):
        super().__init__()
        self.raw_alpha_p = nn.Parameter(torch.tensor(math.log(math.expm1(XIELU_ALPHA_INIT))))
        self.raw_alpha_n = nn.Parameter(torch.tensor(math.log(math.expm1(XIELU_ALPHA_INIT - XIELU_BETA_N))))

    def alphas(self) -> torch.Tensor:
        """(alpha_p, alpha_n)."""
        return torch.stack([F.softplus(self.raw_alpha_p), XIELU_BETA_N + F.softplus(self.raw_alpha_n)])

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        alpha_p, alpha_n = self.alphas().unbind()
        # Both branches run, so each gets only its own inputs: expm1 of a large positive one gives NaN gradients.
        positive, negative = values.clamp(min=0.0), values.clamp(max=0.0)
        return (alpha_p * positive.square() + 0.5 * positive
                + alpha_n * (torch.expm1(negative) - negative) + 0.5 * negative)


def low_rank_shapes(width: int) -> list[tuple[int, int]]:
    """(in, out) of each of LOW_RANK_TARGETS: four width x width projections, c_fc width -> 4 width, c_proj back."""
    return [(width, width)] * 4 + [(width, 4 * width), (4 * width, width)]


def split_factors(factors: torch.Tensor, shapes: list[tuple[int, int]],
                  rank: int) -> list[dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Per layer and target, A (passes, rank, in) and B (passes, out, rank) from (passes, layers x factors) rows
    ordered layer, target, A before B."""
    passes = factors.shape[0]
    sizes = [rank * (fan_in + fan_out) for fan_in, fan_out in shapes]
    layers = []
    for layer_factors in factors.split(sum(sizes), dim=-1):
        targets = {}
        for target, (fan_in, fan_out), target_factors in zip(LOW_RANK_TARGETS, shapes,
                                                               layer_factors.split(sizes, dim=-1)):
            down, up = target_factors.split([rank * fan_in, rank * fan_out], dim=-1)
            targets[target] = (down.view(passes, rank, fan_in), up.view(passes, fan_out, rank))
        layers.append(targets)
    return layers


class OuroborosBlock(LoopedBlock):
    """A LoopedBlock whose target projections are x W^T + b + c ((x A^T) * delta) B^T, delta given per token."""

    linear = staticmethod(_ChunkedWeightGradLinear.apply)

    def forward(self, hidden_states: torch.Tensor, delta: torch.Tensor, bases: Bases,
                attention_mask: torch.Tensor | None = None, **kwargs) -> tuple[torch.Tensor, None]:
        attention, mlp, rank = self.attn.attention, self.mlp, self.rank
        query_input = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
        query_delta, out_delta, fc_delta, proj_delta = delta.split([3 * rank, rank, rank, rank], dim=-1)
        down, up = bases
        query, key, value = (attention._split_heads(part, attention.num_heads, attention.head_dim)
                             for part in self.project(hidden_states, query_delta, down, up))
        hidden_states = query_input
        attn_output = attention._merge_heads(self.attend(query, key, value, query_input, attention_mask),
                                             attention.num_heads, attention.head_dim)
        attn_output = attention.resid_dropout(self.low_rank(attn_output, attention.out_proj, down["out"], up["out"],
                                                            out_delta))
        hidden_states = hidden_states + self.branch_scale * self.attn_out_norm(attn_output)
        feed_forward = mlp.act(self.low_rank(self.ln_2(hidden_states), mlp.c_fc, down["fc"], up["fc"], fc_delta))
        feed_forward = mlp.dropout(self.low_rank(feed_forward, mlp.c_proj, down["proj"], up["proj"], proj_delta))
        return hidden_states + self.branch_scale * self.mlp_out_norm(feed_forward), None

    def project(self, hidden_states: torch.Tensor, delta: torch.Tensor, down: Mapping[str, torch.Tensor],
                up: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        """q, k and v before the head split."""
        attention, rank, width = self.attn.attention, self.rank, hidden_states.shape[-1]
        # x A^T of q, k and v comes from the matmul of x W^T, so x is read once.
        weight = torch.cat([attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight,
                            down["q"], down["k"], down["v"]])
        qkv, low = self.linear(self.ln_1(hidden_states), weight, None).split([3 * width, 3 * rank], dim=-1)
        qkv = qkv + self.scaling * self.linear(low * delta, torch.block_diag(up["q"], up["k"], up["v"]), None)
        return qkv.split(width, dim=-1)

    def low_rank(self, inputs: torch.Tensor, linear: nn.Linear, down: torch.Tensor, up: torch.Tensor,
                 delta: torch.Tensor) -> torch.Tensor:
        """The changed projection of one target; x A^T comes from the matmul of x W^T."""
        out_features = linear.out_features
        weight = torch.cat([linear.weight, down])
        bias = None if linear.bias is None else torch.cat([linear.bias, linear.bias.new_zeros(self.rank)])
        base, low = self.linear(inputs, weight, bias).split([out_features, self.rank], dim=-1)
        return base + self.scaling * self.linear(low * delta, up, None)

    def attend(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, query_input: torch.Tensor,
               attention_mask: torch.Tensor | None) -> torch.Tensor:
        attention = self.attn.attention
        if isinstance(attention, Mamba3Attention):
            # The inputs besides C, B and x come from the query input and get no low-rank change.
            return attention.mix(query, key, value, self.linear(self.ln_1(query_input), attention.extra_proj.weight,
                                                                None))
        return windowed_attention(attention, query, key, value)


class DCABlock(OuroborosBlock):
    """An OuroborosBlock whose q, k and v read separate inputs (hidden_states, a triple) through separate LayerNorms,
    with the query input as the residual (DCA, Heddes et al. 2025, arXiv:2502.06785, Fig. 4)."""

    def project(self, hidden_states: tuple[torch.Tensor, ...], delta: torch.Tensor, down: Mapping[str, torch.Tensor],
                up: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        attention, rank, outputs = self.attn.attention, self.rank, []
        for target, linear, norm, inputs, target_delta in zip(
                "qkv", (attention.q_proj, attention.k_proj, attention.v_proj),
                (self.ln_1, self.ln_key, self.ln_value), hidden_states, delta.split(rank, dim=-1)):
            base, low = self.linear(norm(inputs), torch.cat([linear.weight, down[target]]), None).split(
                [linear.out_features, rank], dim=-1)
            outputs.append(base + self.scaling * self.linear(low * target_delta, up[target], None))
        return tuple(outputs)


def orthonormal_rows(rank: int, fan_in: int) -> torch.Tensor:
    """An Ouroboros A at init: rank orthonormal rows (A = V_r^T, ouroboros_v2.py:189-190)."""
    return nn.init.orthogonal_(torch.empty(rank, fan_in), gain=1.0)


def initial_up(fan_out: int, rank: int) -> torch.Tensor:
    return torch.empty(fan_out, rank).normal_(0.0, INIT_STD)


def make_ouroboros_block(block: GPTNeoBlock, rank: int, scaling: float) -> None:
    if not isinstance(block, LoopedBlock):
        make_looped_block(block, 1.0, peri_ln=False)
    block.__class__ = OuroborosBlock
    block.rank, block.scaling = rank, scaling
    attention = block.attn.attention
    linears = dict(zip(LOW_RANK_TARGETS, (attention.q_proj, attention.k_proj, attention.v_proj, attention.out_proj,
                                           block.mlp.c_fc, block.mlp.c_proj)))
    block.lora_down = nn.ParameterDict({target: nn.Parameter(orthonormal_rows(rank, linear.in_features))
                                        for target, linear in linears.items()})
    block.lora_up = nn.ParameterDict({target: nn.Parameter(initial_up(linear.out_features, rank))
                                      for target, linear in linears.items()})


class OuroborosLoop(nn.Module):
    """The middle-layer passes with per-token low-rank weight changes from a controller and a gated state update.
    Source: Jaber and Jaber 2026, arXiv:2604.02051, Sec. 3 (code: github.com/RightNow-AI/ouroboros, f2326cc)."""

    linear = staticmethod(_ChunkedWeightGradLinear.apply)

    def __init__(self, blocks: list[nn.Module], passes: int, width: int):
        super().__init__()
        self.rank = OUROBOROS_RANK
        for block in blocks:
            make_ouroboros_block(block, self.rank, OUROBOROS_SCALING)
        self.blocks = nn.ModuleList(blocks)
        self.passes = passes
        style = OUROBOROS_STYLE_DIM
        self.state_proj = nn.Linear(width, 2 * style)
        self.step_embedding = nn.Embedding(passes, style)
        self.style_hidden = nn.Linear(3 * style, 2 * style)
        self.style_out = nn.Linear(2 * style, style)
        # Rows (layer, target, r): the W_lk of all targets of all looped layers; one row block per layer.
        self.heads = nn.Parameter(torch.zeros(len(blocks) * len(LOW_RANK_TARGETS) * self.rank, style))
        mark_maps(self.heads, [self.rank] * (len(blocks) * len(LOW_RANK_TARGETS)))
        self.gate = nn.Linear(2 * width, width)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, OUROBOROS_GATE_BIAS)
        self.step_norm_weight = nn.Parameter(torch.ones(passes, width))

    def style(self, pooled: torch.Tensor, pass_index: int) -> torch.Tensor:
        """The controller up to the heads: SiLU(W_2 SiLU(W_1 [SiLU(P h_bar + p); e_t] + b_1) + b_2), (..., s)."""
        style_dim = self.step_embedding.embedding_dim
        projected = F.silu(self.linear(pooled, self.state_proj.weight, self.state_proj.bias))
        weight = self.style_hidden.weight
        step_term = self.step_term(pass_index)
        hidden = F.silu(self.linear(projected, weight[:, :2 * style_dim], None) + step_term)
        return F.silu(self.linear(hidden, self.style_out.weight, self.style_out.bias))

    def step_term(self, pass_index: int) -> torch.Tensor:
        """W_1[:, 2s:] e_t + b_1, the e_t part of W_1 [Proj(h_bar); e_t] + b_1."""
        # e_t is the same for all tokens, so this part is computed once per pass, not per token.
        style_dim = self.step_embedding.embedding_dim
        return F.linear(self.step_embedding.weight[pass_index], self.style_hidden.weight[:, 2 * style_dim:],
                        self.style_hidden.bias)

    def pass_bases(self) -> list[list[Bases]]:
        """(A, B) of each target as [pass][layer]; Ouroboros uses the same bases on every pass."""
        shared = [(block.lora_down, block.lora_up) for block in self.blocks]
        return [shared] * self.passes

    expert_count = 1

    def initial_changes(self, state: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The entries that layers read besides the running output: the loop input, then each pass's change; () without
        DCA."""
        return ()

    def advance(self, run: Callable, output: torch.Tensor, entries: tuple[torch.Tensor, ...], pass_index: int,
                index: int) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        """The running output after one layer and the entries the next layer reads; run maps inputs to its output."""
        return run(output), entries

    def extend_changes(self, changes: tuple[torch.Tensor, ...], old: torch.Tensor,
                       new: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return changes

    def read_out(self, state: torch.Tensor, changes: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return state

    def route(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Each token's experts (M, K) int32 and their weights (M, K) for tokens (M, width); None: no experts."""
        return None

    def token_mix(self, loop_input: torch.Tensor) -> torch.Tensor | None:
        """Per-token weights of the base columns, (..., columns); None: every column has weight 1."""
        return None

    def expand_heads(self, heads: torch.Tensor) -> torch.Tensor:
        """The W_lk rows of one layer, one row per base column."""
        return heads

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        state = hidden_states
        counts = torch.arange(1, state.shape[-2] + 1, device=state.device, dtype=state.dtype).unsqueeze(-1)
        per_layer = len(LOW_RANK_TARGETS) * self.rank
        mix = self.token_mix(hidden_states)
        changes = self.initial_changes(state)
        for pass_index, layer_bases in enumerate(self.pass_bases()):
            style = self.style(state.cumsum(-2) / counts, pass_index)
            output, entries = state, changes
            for index, (block, bases) in enumerate(zip(self.blocks, layer_bases)):
                # One heads matmul per layer: no backward through a slice of one (tokens, layers * targets * r) delta.
                heads = self.expand_heads(self.heads[index * per_layer:(index + 1) * per_layer])
                delta = self.linear(style, heads, None)
                if mix is not None:
                    delta = delta * mix.repeat(*[1] * (mix.dim() - 1), len(LOW_RANK_TARGETS))
                output, entries = self.advance(
                    lambda inputs, block=block, delta=delta, bases=bases: block(inputs, delta, bases, **kwargs)[0],
                    output, entries, pass_index, index)
            output = F.rms_norm(output, (output.shape[-1],), self.step_norm_weight[pass_index],
                                OUROBOROS_STEP_NORM_EPS)
            gate = torch.sigmoid(self.linear(torch.cat([output, state], dim=-1), self.gate.weight, self.gate.bias))
            new_state = gate * output + (1 - gate) * state
            changes = self.extend_changes(changes, state, new_state)
            state = new_state
        return (self.read_out(state, changes),)


class FusedOuroborosLoop(OuroborosLoop):
    """OuroborosLoop, the same math and parameters, with the Triton kernels of triton_kernels/ouroboros.py."""

    def __init__(self, blocks: list[nn.Module], passes: int, width: int):
        super().__init__(blocks, passes, width)
        for block in self.blocks:
            supported = (isinstance(block.attn_out_norm, nn.LayerNorm) and isinstance(block.mlp_out_norm, nn.LayerNorm)
                         and block.branch_scale == 1.0 and isinstance(block.mlp.act, (NewGELUActivation, XIELU))
                         and block.attn.attention.resid_dropout.p == 0 and block.mlp.dropout.p == 0)
            if not supported:
                raise ValueError("the fused Ouroboros kernels need Peri-LN looped layers with branch scale 1, "
                                 "gelu_new or xIELU and no dropout")

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        lead, width = hidden_states.shape[:-1], hidden_states.shape[-1]
        length = hidden_states.shape[-2]
        counts = torch.arange(1, length + 1, device=hidden_states.device, dtype=hidden_states.dtype).unsqueeze(-1)
        per_layer = len(LOW_RANK_TARGETS) * self.rank
        style_dim = self.step_embedding.embedding_dim
        hidden_weight = self.style_hidden.weight
        state = hidden_states.reshape(-1, width)
        routing = self.route(state)
        # Routing is fixed for all passes, so the tokens are grouped by expert pair once.
        grouping = None if routing is None else group_tokens(*routing, self.expert_count)
        changes = self.initial_changes(state)
        for pass_index, layer_bases in enumerate(self.pass_bases()):
            pooled = (state.view(*lead, width).cumsum(-2) / counts).reshape(-1, width)
            step_term = self.step_term(pass_index)
            style = ouroboros_style(pooled, self.state_proj.weight, self.state_proj.bias,
                                    hidden_weight[:, :2 * style_dim], step_term, self.style_out.weight,
                                    self.style_out.bias)
            output, entries = state, changes
            for index, (block, bases) in enumerate(zip(self.blocks, layer_bases)):
                heads = self.heads[index * per_layer:(index + 1) * per_layer]
                output, entries = self.advance(
                    lambda inputs, block=block, heads=heads, bases=bases: self.layer(
                        block, inputs, style, heads, bases, length, self.rank, grouping),
                    output, entries, pass_index, index)
            new_state = ouroboros_gate(output, state, self.step_norm_weight[pass_index], self.gate.weight,
                                       self.gate.bias, OUROBOROS_STEP_NORM_EPS)
            changes = self.extend_changes(changes, state, new_state)
            state = new_state
        return (self.read_out(state, changes).view(*lead, width),)

    @staticmethod
    def layer(block: nn.Module, hidden: torch.Tensor | tuple[torch.Tensor, ...], style: torch.Tensor,
              heads: torch.Tensor, bases: Bases, length: int, rank: int, grouping: Grouping | None) -> torch.Tensor:
        """One looped layer on (tokens, width) rows; heads holds its W_lk rows (rank per target) in LOW_RANK_TARGETS
        order; with a grouping (group_tokens), the bases hold every expert's rank columns and each token uses its
        2 experts'. A DCABlock takes its (q, k, v) inputs as hidden."""
        attention, mlp = block.attn.attention, block.mlp
        slots, block_pairs, weights = (None, None, None) if grouping is None else grouping
        down, up = bases
        if grouping is not None:
            # The kernels take B^T with experts, so each expert column of B is one contiguous row.
            up = {target: value.t() for target, value in up.items()}
        key_hidden = value_hidden = None
        ln_weight, ln_bias = block.ln_1.weight, block.ln_1.bias
        if isinstance(hidden, tuple):
            hidden, key_hidden, value_hidden = hidden
            ln_weight = torch.cat([ln_weight, block.ln_key.weight, block.ln_value.weight])
            ln_bias = torch.cat([ln_bias, block.ln_key.bias, block.ln_value.bias])
        mamba = isinstance(attention, Mamba3Attention)
        query, key, value, extra = ouroboros_qkv_extra(
            hidden, style, ln_weight, ln_bias, attention.q_proj.weight, attention.k_proj.weight,
            attention.v_proj.weight, down["q"], down["k"], down["v"], up["q"], up["k"], up["v"],
            heads[:3 * rank], length, attention.num_heads, block.ln_1.eps, block.scaling, slots, block_pairs,
            weights, key_hidden, value_hidden, attention.extra_proj.weight if mamba else None)
        if mamba:
            mixed, out_bias = attention.mix(query, key, value, extra), attention.no_bias
        else:
            mixed = gpt_neo_attention(query, key, value, attention_window(attention, length))
            out_bias = attention.out_proj.bias
        hidden = ouroboros_out(
            mixed, hidden, style, attention.out_proj.weight, out_bias, down["out"], up["out"], heads[3 * rank:4 * rank],
            block.attn_out_norm.weight, block.attn_out_norm.bias, block.attn_out_norm.eps, block.scaling, slots,
            block_pairs, weights)
        return ouroboros_mlp(
            hidden, style, block.ln_2.weight, block.ln_2.bias, mlp.c_fc.weight, mlp.c_fc.bias, down["fc"], up["fc"],
            heads[4 * rank:5 * rank], mlp.c_proj.weight, mlp.c_proj.bias, down["proj"], up["proj"],
            heads[5 * rank:6 * rank], block.mlp_out_norm.weight, block.mlp_out_norm.bias,
            block.ln_2.eps, block.mlp_out_norm.eps, block.scaling, slots, block_pairs, weights,
            mlp.act.alphas() if isinstance(mlp.act, XIELU) else None)


class HyperOuroborosLoop(FusedOuroborosLoop):
    """FusedOuroborosLoop whose bases come per pass from a hypernetwork: [A_t, B_t] = H e_t + b.
    Sources: Jaber and Jaber 2026, arXiv:2604.02051; generator as HyperLoRALoop (arXiv:2106.04489, Sec. 2.2)."""

    def __init__(self, blocks: list[nn.Module], passes: int, width: int):
        super().__init__(blocks, passes, width)
        self.shapes = low_rank_shapes(width)
        initial = []
        for block in self.blocks:
            for target in LOW_RANK_TARGETS:
                initial += [block.lora_down[target].detach().reshape(-1), block.lora_up[target].detach().reshape(-1)]
            del block.lora_down, block.lora_up
        self.pass_embedding = nn.Parameter(torch.randn(passes, HYPERNET_EMBEDDING_DIM))
        self.generator = nn.Linear(HYPERNET_EMBEDDING_DIM, sum(value.numel() for value in initial))
        with torch.no_grad():
            # b holds Ouroboros's initial A and B and H = 0, so every pass starts with the same bases.
            self.generator.weight.zero_()
            self.generator.bias.copy_(torch.cat(initial))

    def pass_bases(self) -> list[list[Bases]]:
        factors = F.linear(self.pass_embedding, self.generator.weight, self.generator.bias)
        layers = split_factors(factors, self.shapes, self.rank)
        return [[({target: down[pass_index] for target, (down, _) in layer.items()},
                  {target: up[pass_index] for target, (_, up) in layer.items()}) for layer in layers]
                for pass_index in range(self.passes)]


class RoutedExperts(nn.Module):
    """LOOM's MoE MLP: a sigmoid router per pass picks LOOM_ROUTED_TOP_K routed experts, plus the shared experts.
    Source: He et al. 2026, arXiv:2610.01153, Sec. 3 (official code: github.com/hed-ucas/LOOM, a2ee5a7, moe.py)."""

    def __init__(self, width: int, passes: int):
        super().__init__()
        experts, expert_width = LOOM_ROUTED_EXPERTS + LOOM_SHARED_EXPERTS, LOOM_EXPERT_WIDTH
        # Expert e (shared experts last): fc_weight rows and proj_weight columns from e * expert_width, proj_bias row e.
        self.fc_weight = nn.Parameter(torch.empty(experts * expert_width, width).normal_(0.0, INIT_STD))
        self.fc_bias = nn.Parameter(torch.zeros(experts * expert_width))
        self.proj_weight = nn.Parameter(torch.empty(width, experts * expert_width).normal_(0.0, INIT_STD))
        self.proj_bias = nn.Parameter(torch.zeros(experts, width))
        router = torch.empty(LOOM_ROUTED_EXPERTS, width).normal_(0.0, INIT_STD)
        self.routers = nn.Parameter(router.expand(passes, -1, -1).clone())  # R_t = R_0 at init (moe.py:611-623)
        self.register_buffer("expert_bias", torch.zeros(LOOM_ROUTED_EXPERTS))
        self.register_buffer("expert_load", torch.zeros(LOOM_ROUTED_EXPERTS), persistent=False)

    def route(self, inputs: torch.Tensor, pass_index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """The routed experts of each token (int32) and their weights, (..., LOOM_ROUTED_TOP_K) each."""
        flat = inputs.reshape(-1, inputs.shape[-1])
        selected, weights, counts = loom_route(flat, self.routers[pass_index], self.expert_bias, LOOM_ROUTED_TOP_K)
        if self.training:
            # torch.compile writes in-place buffer updates back after the graph; detach keeps them out of autograd.
            self.expert_load.add_(counts.detach())
        shape = (*inputs.shape[:-1], LOOM_ROUTED_TOP_K)
        return selected.view(shape), weights.view(shape)

    def forward(self, inputs: torch.Tensor, pass_index: int) -> torch.Tensor:
        selected, weights = self.route(inputs, pass_index)
        shared = torch.arange(LOOM_ROUTED_EXPERTS, LOOM_ROUTED_EXPERTS + LOOM_SHARED_EXPERTS, device=inputs.device)
        slots = LOOM_ROUTED_TOP_K + LOOM_SHARED_EXPERTS
        slot_expert = torch.cat([selected, shared.to(torch.int32).expand(*selected.shape[:-1], -1)], -1)
        slot_weight = torch.cat([weights, weights.new_ones(*weights.shape[:-1], LOOM_SHARED_EXPERTS)], -1)
        output = loom_experts(inputs.reshape(-1, inputs.shape[-1]), slot_expert.reshape(-1, slots),
                              slot_weight.reshape(-1, slots), self.fc_weight, self.fc_bias, self.proj_weight,
                              self.proj_bias)
        return output.view_as(inputs)

    def update_bias(self, world_size: int) -> None:
        balance_expert_bias(self, world_size)


class RoutedBlock(LoopedBlock):
    """A LoopedBlock with RoutedExperts in place of the MLP."""

    def forward(self, hidden_states: torch.Tensor, pass_index: int, attention_mask: torch.Tensor | None = None,
                **kwargs) -> tuple[torch.Tensor, None]:
        attn_output = self.attn(self.ln_1(hidden_states), attention_mask=attention_mask)[0]
        hidden_states = hidden_states + self.branch_scale * self.attn_out_norm(attn_output)
        feed_forward = self.mlp(self.ln_2(hidden_states), pass_index)
        return hidden_states + self.branch_scale * self.mlp_out_norm(feed_forward), None


class RoutedLoop(nn.Module):
    """The middle-layer passes with LOOM's MoE MLP: each pass routes over the same experts with its own router."""

    def __init__(self, blocks: list[nn.Module], passes: int, width: int):
        super().__init__()
        for block in blocks:
            require_looped_block(block, "LOOM")
            block.__class__ = RoutedBlock
            block.mlp = RoutedExperts(width, passes)
        self.blocks = nn.ModuleList(blocks)
        self.passes = passes

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        for pass_index in range(self.passes):
            for block in self.blocks:
                hidden_states = block(hidden_states, pass_index, **kwargs)[0]
        return (hidden_states,)


@torch.no_grad()
def balance_expert_bias(module: nn.Module, world_size: int) -> None:
    """LOOM's load-balancing step: b += lr sign(mean(load) - load) over the load of all processes."""
    if world_size > 1:
        dist.all_reduce(module.expert_load)
    module.expert_bias.add_(LOOM_BIAS_LR * torch.sign(module.expert_load.mean() - module.expert_load))
    module.expert_load.zero_()


def update_expert_biases(model: nn.Module, world_size: int) -> None:
    """LOOM's load-balancing step for every router of the model; no-op for other arms."""
    for module in model.modules():
        if isinstance(module, (RoutedExperts, ExpertRouter)):
            module.update_bias(world_size)


class ExpertRouter(nn.Module):
    """LOOM's router (He et al. 2026, arXiv:2610.01153, models/moe.py): each token's top_k experts by
    sigmoid(x R^T) + b, weighted by their sigmoid scores over the sum; b only selects (LOOM's load balancing)."""

    def __init__(self, width: int, experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.weight = nn.Parameter(torch.empty(experts, width).normal_(0.0, INIT_STD))
        mark_maps(self.weight, [experts])
        self.register_buffer("expert_bias", torch.zeros(experts))
        self.register_buffer("expert_load", torch.zeros(experts), persistent=False)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The chosen experts (M, top_k) int32 and their weights of tokens (M, width)."""
        selected, weights, counts = loom_route(tokens, self.weight, self.expert_bias, self.top_k)
        if self.training:
            # torch.compile writes in-place buffer updates back after the graph; detach keeps them out of autograd.
            self.expert_load.add_(counts.detach())
        return selected, weights

    def update_bias(self, world_size: int) -> None:
        balance_expert_bias(self, world_size)


class MixtureOuroborosLoop(HyperOuroborosLoop):
    """HyperOuroborosLoop with MIXTURE_EXPERTS hypernetworks [A_kt, B_kt] = H_k e_t + b_k. A router on the loop input
    picks each token's MIXTURE_TOP_K of them once for all passes: W + c sum_k w_k B_kt diag(delta) A_kt. The kernels
    read only each token's experts; OuroborosLoop.forward runs it as one term of rank MIXTURE_EXPERTS r whose column
    weights are the token's w_k (0 for the other experts)."""

    def __init__(self, blocks: list[nn.Module], passes: int, width: int):
        super().__init__(blocks, passes, width)
        first = self.generator.bias.detach()
        others = []
        for _ in range(MIXTURE_EXPERTS - 1):
            for _ in self.blocks:
                for fan_in, fan_out in self.shapes:
                    others += [orthonormal_rows(self.rank, fan_in).reshape(-1),
                               initial_up(fan_out, self.rank).reshape(-1)]
        self.generator = nn.Linear(HYPERNET_EMBEDDING_DIM, MIXTURE_EXPERTS * first.numel())
        mark_maps(self.generator.weight, [first.numel()] * MIXTURE_EXPERTS)
        with torch.no_grad():
            # Each b_k holds its own Ouroboros init and H = 0, so every pass starts with the same bases per expert.
            self.generator.weight.zero_()
            self.generator.bias.copy_(torch.cat([first, *others]))
        self.router = ExpertRouter(width, MIXTURE_EXPERTS, MIXTURE_TOP_K)
        self.expert_count = MIXTURE_EXPERTS
        for block in self.blocks:
            block.rank = MIXTURE_EXPERTS * self.rank

    def pass_bases(self) -> list[list[Bases]]:
        factors = F.linear(self.pass_embedding, self.generator.weight, self.generator.bias)
        experts = [split_factors(part, self.shapes, self.rank) for part in factors.chunk(MIXTURE_EXPERTS, dim=-1)]
        # Expert k owns base columns k r to k r + r - 1: its A rows and B columns, for every pass at once.
        layers = [({target: torch.cat([expert[layer][target][0] for expert in experts], dim=1)
                    for target in LOW_RANK_TARGETS},
                   {target: torch.cat([expert[layer][target][1] for expert in experts], dim=2)
                    for target in LOW_RANK_TARGETS}) for layer in range(len(self.blocks))]
        return [[({target: down[pass_index] for target, down in downs.items()},
                  {target: up[pass_index] for target, up in ups.items()}) for downs, ups in layers]
                for pass_index in range(self.passes)]

    def route(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.router(tokens)

    def token_mix(self, loop_input: torch.Tensor) -> torch.Tensor:
        """w_k of the token's chosen experts on their r columns, 0 elsewhere: (..., MIXTURE_EXPERTS r); the dense form
        of route for OuroborosLoop.forward."""
        flat = loop_input.reshape(-1, loop_input.shape[-1])
        selected, weights = self.route(flat)
        per_expert = flat.new_zeros(flat.shape[0], MIXTURE_EXPERTS).scatter(-1, selected.long(), weights)
        return per_expert.repeat_interleave(self.rank, dim=-1).view(*loop_input.shape[:-1], -1)

    def expand_heads(self, heads: torch.Tensor) -> torch.Tensor:
        """Each W_lk row once per expert: every expert's bases are scaled by the same controller delta."""
        targets = len(LOW_RANK_TARGETS)
        return heads.view(targets, 1, self.rank, -1).expand(-1, MIXTURE_EXPERTS, -1, -1).reshape(
            targets * MIXTURE_EXPERTS * self.rank, -1)


class GRNRead(nn.Module):
    """reads weighted sums of count entries, GRN-v3: sum_t relu(b_t + w . LN(G_t)) G_t (arXiv:2502.06785, Fig. 3 and
    App. H; the ReLU of Sec. 3.1's equation is only on w . G, which would have zero gradient at its init w = 0)."""

    def __init__(self, width: int, count: int, reads: int):
        super().__init__()
        self.bias = nn.Parameter(torch.ones(reads, count, width))
        self.weight = nn.Parameter(torch.zeros(reads, width))
        self.norm_gain = nn.Parameter(torch.ones(reads, width))
        self.norm_bias = nn.Parameter(torch.zeros(reads, width))

    def forward(self, entries: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return tuple(grn_read(list(entries), self.bias, self.weight, self.norm_gain, self.norm_bias, LAYER_NORM_EPS))


class DCAMixtureLoop(MixtureOuroborosLoop):
    """MixtureOuroborosLoop whose looped layers build their q, k and v inputs by DCA (Heddes et al. 2025,
    arXiv:2502.06785) from the loop input, the change of every earlier pass and the earlier layers of this pass, which
    sum to the running state; every layer application has its own reads, and one read gives the loop output."""

    def __init__(self, blocks: list[nn.Module], passes: int, width: int):
        super().__init__(blocks, passes, width)
        for block in self.blocks:
            block.__class__ = DCABlock
            block.ln_key = nn.LayerNorm(width, eps=block.ln_1.eps)
            block.ln_value = nn.LayerNorm(width, eps=block.ln_1.eps)
        self.reads = nn.ModuleList([GRNRead(width, 1 + pass_index + index, 3)
                                    for pass_index in range(passes) for index in range(len(self.blocks))])
        self.output_read = GRNRead(width, 1 + passes, 1)

    def initial_changes(self, state: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (state,)

    def advance(self, run: Callable, output: torch.Tensor, entries: tuple[torch.Tensor, ...], pass_index: int,
                index: int) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        inputs = self.reads[pass_index * len(self.blocks) + index](entries)
        change = run(inputs) - inputs[0]
        return output + change, (*entries, change)

    def extend_changes(self, changes: tuple[torch.Tensor, ...], old: torch.Tensor,
                       new: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (*changes, new - old)

    def read_out(self, state: torch.Tensor, changes: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return self.output_read(changes)[0]


class HyperLoRABlock(LoopedBlock):
    """A LoopedBlock whose target projections use weights[target], the pass's W + c B_t A_t."""

    linear = staticmethod(_ChunkedWeightGradLinear.apply)

    def forward(self, hidden_states: torch.Tensor, weights: dict[str, torch.Tensor],
                attention_mask: torch.Tensor | None = None, **kwargs) -> tuple[torch.Tensor, None]:
        attention, mlp, width = self.attn.attention, self.mlp, hidden_states.shape[-1]
        qkv = self.linear(self.ln_1(hidden_states), torch.cat([weights["q"], weights["k"], weights["v"]]), None)
        # T4 attention kernels: 57 ms per step on q, k, v with row stride 3 * width, 33 ms contiguous; the copy ~2 ms.
        query, key, value = (attention._split_heads(part, attention.num_heads, attention.head_dim).contiguous()
                             for part in qkv.split(width, dim=-1))
        attn_output = attention._merge_heads(self.attend(query, key, value, attention_mask), attention.num_heads,
                                             attention.head_dim)
        attn_output = attention.resid_dropout(self.linear(attn_output, weights["out"], attention.out_proj.bias))
        hidden_states = hidden_states + self.branch_scale * self.attn_out_norm(attn_output)
        feed_forward = mlp.act(self.linear(self.ln_2(hidden_states), weights["fc"], mlp.c_fc.bias))
        feed_forward = mlp.dropout(self.linear(feed_forward, weights["proj"], mlp.c_proj.bias))
        return hidden_states + self.branch_scale * self.mlp_out_norm(feed_forward), None

    def attend(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
               attention_mask: torch.Tensor | None) -> torch.Tensor:
        return windowed_attention(self.attn.attention, query, key, value)


class HyperLoRALoop(nn.Module):
    """The middle-layer passes with per-pass LoRA factors [A_t, B_t] = H e_t + b from a learned pass embedding.
    Source: Karimi Mahabadi et al. 2021, arXiv:2106.04489, Sec. 2.2; Cho et al. 2025, arXiv:2510.09561, Sec. 3."""

    def __init__(self, blocks: list[nn.Module], passes: int, width: int):
        super().__init__()
        for block in blocks:
            require_looped_block(block, "hypernetwork")
            block.__class__ = HyperLoRABlock
        self.blocks = nn.ModuleList(blocks)
        self.passes = passes
        rank, embedding_dim = HYPERNET_RANK, HYPERNET_EMBEDDING_DIM
        self.shapes = low_rank_shapes(width)
        per_layer = sum(self.factor_sizes())
        self.pass_embedding = nn.Parameter(torch.randn(passes, embedding_dim))
        self.generator = nn.Linear(embedding_dim, len(blocks) * per_layer)
        nn.init.zeros_(self.generator.weight)
        nn.init.zeros_(self.generator.bias)
        with torch.no_grad():
            for layer_rows in self.generator.weight.split(per_layer):
                for (fan_in, _), rows in zip(self.shapes, layer_rows.split(self.factor_sizes())):
                    # B rows stay 0 (LoRA); A rows give each A_t the variance of peft's U(-1/sqrt(in), 1/sqrt(in)).
                    rows[:rank * fan_in].normal_(0.0, 1.0 / math.sqrt(3 * fan_in * embedding_dim))
        exempt_from_weight_decay(self.generator.bias)

    def factor_sizes(self) -> list[int]:
        """The number of generated values (A, then B) of each target of one layer."""
        return [HYPERNET_RANK * (fan_in + fan_out) for fan_in, fan_out in self.shapes]

    def pass_weights(self) -> list[list[dict[str, torch.Tensor]]]:
        """W + c B_t A_t of each target, as [pass][layer][target]."""
        factors = F.linear(self.pass_embedding, self.generator.weight, self.generator.bias)
        weights_per_pass = [[] for _ in range(self.passes)]
        for block, layer in zip(self.blocks, split_factors(factors, self.shapes, HYPERNET_RANK)):
            attention, mlp = block.attn.attention, block.mlp
            bases = (attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight,
                     attention.out_proj.weight, mlp.c_fc.weight, mlp.c_proj.weight)
            merged = {}
            for (target, (down, up)), (fan_in, fan_out), base in zip(layer.items(), self.shapes, bases):
                merged[target] = torch.baddbmm(base.expand(self.passes, fan_out, fan_in), up, down,
                                               alpha=HYPERNET_SCALING).unbind(0)
            for pass_index in range(self.passes):
                weights_per_pass[pass_index].append({target: weights[pass_index] for target, weights in merged.items()})
        return weights_per_pass

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor]:
        for layer_weights in self.pass_weights():
            for block, weights in zip(self.blocks, layer_weights):
                hidden_states = block(hidden_states, weights, **kwargs)[0]
        return (hidden_states,)


class GainNorm(nn.Module):
    """RMSNorm with a learned gain, exempt from weight decay (design.md: nanoGPT configure_optimizers)."""

    def __init__(self, width: int):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))
        exempt_from_weight_decay(self.gain)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(values, (values.shape[-1],), self.gain, LCP_NORM_EPS)


class Canon(nn.Module):
    """Residual causal depthwise convolution over time: y_t = x_t + sum_i w[:, i] x_{t-i}, zero before the block.
    Source: Allen-Zhu 2025, arXiv:2512.17351 (official code: github.com/facebookresearch/PhysicsLM4)."""

    def __init__(self, channels: int):
        super().__init__()
        bound = 1.0 / math.sqrt(LCP_CANON_KERNEL)  # nn.Conv1d's default init at fan_in = kernel
        self.weight = nn.Parameter(torch.empty(channels, LCP_CANON_KERNEL).uniform_(-bound, bound))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        length = values.shape[1]
        padded = F.pad(values, (0, 0, LCP_CANON_KERNEL - 1, 0))
        mixed = values * self.weight[:, 0]
        for shift in range(1, LCP_CANON_KERNEL):
            start = LCP_CANON_KERNEL - 1 - shift
            mixed = mixed + padded[:, start:start + length] * self.weight[:, shift]
        return values + mixed


class ApplicationNorms(nn.Module):
    """The Peri-LN gains of one block application; each loop step of a shared block owns its own."""

    def __init__(self, width: int):
        super().__init__()
        self.attn_in, self.attn_out = GainNorm(width), GainNorm(width)
        self.mlp_in, self.mlp_out = GainNorm(width), GainNorm(width)


def rope_tables(length: int, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of t * base^(-2j / head_dim), half-split pairing; angles in fp64 so t up to 127 keeps precision."""
    inverse_frequency = LCP_ROPE_BASE ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = torch.outer(torch.arange(length, dtype=torch.float64), inverse_frequency)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos().float(), angles.sin().float()


def apply_rope(values: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = values.shape[-1] // 2
    return values * cos + torch.cat([-values[..., half:], values[..., :half]], dim=-1) * sin


class LCPBlock(nn.Module):
    """design.md, Specification: Canon-A, QKV with Canon-B, per-head QK RMSNorm and RoPE, causal attention, a
    head-wise sigmoid gate (Qiu et al. 2025, arXiv:2505.06708, G1), Canon-C and SwiGLU, each sublayer in Peri-LN."""

    def __init__(self):
        super().__init__()
        width, head_dim = LCP_WIDTH, LCP_WIDTH // LCP_HEADS
        self.canon_a = Canon(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.canon_b = Canon(3 * width)
        self.q_norm, self.k_norm = GainNorm(head_dim), GainNorm(head_dim)
        self.gate = nn.Linear(width, LCP_HEADS, bias=False)
        self.attn_proj = nn.Linear(width, width, bias=False)
        self.canon_c = Canon(width)
        self.mlp_in = nn.Linear(width, 2 * LCP_MLP_HIDDEN, bias=False)
        self.mlp_out = nn.Linear(LCP_MLP_HIDDEN, width, bias=False)

    def forward(self, hidden: torch.Tensor, norms: ApplicationNorms, cos: torch.Tensor,
                sin: torch.Tensor) -> torch.Tensor:
        batch, length, width = hidden.shape
        attn_input = self.canon_a(norms.attn_in(hidden))
        qkv = self.canon_b(self.qkv(attn_input))
        query, key, value = qkv.view(batch, length, 3, LCP_HEADS, width // LCP_HEADS).permute(2, 0, 3, 1, 4)
        # QK norm after Canon-B bounds |q k| / sqrt(8) by construction (design.md, Numerical stability, item 5).
        query, key = apply_rope(self.q_norm(query), cos, sin), apply_rope(self.k_norm(key), cos, sin)
        # The kernel has no 1/sqrt(head_dim) (GPT-Neo's), so q carries it; contiguous heads are faster on a T4.
        # RTX 5080 Laptop, batch 640: forward + backward 2.09 ms against 2.54 ms for fp32 SDPA (mem-efficient).
        query = query * (width // LCP_HEADS) ** -0.5
        attended = gpt_neo_attention(query.contiguous(), key.contiguous(), value.contiguous(), length)
        head_gate = torch.sigmoid(self.gate(attn_input)).transpose(1, 2).unsqueeze(-1)
        attended = (attended * head_gate).transpose(1, 2).reshape(batch, length, width)
        hidden = hidden + norms.attn_out(self.attn_proj(attended))
        gate_branch, value_branch = self.mlp_in(self.canon_c(norms.mlp_in(hidden))).chunk(2, dim=-1)
        return hidden + norms.mlp_out(self.mlp_out(F.silu(gate_branch) * value_branch))


class LCPModel(nn.Module):
    """LCP-32 (design.md): a prelude block, a shared group of 2 blocks run LCP_LOOPS times, a coda block; tied
    embeddings, embedding RMSNorm and a tanh soft-cap on the logits. The forward has GPT-Neo's interface."""

    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, LCP_WIDTH)
        nn.init.normal_(self.token_embedding.weight, 0.0, LCP_WIDTH ** -0.5)
        self.embedding_norm = GainNorm(LCP_WIDTH)
        self.prelude = LCPBlock()
        self.shared_group = nn.ModuleList([LCPBlock(), LCPBlock()])
        self.coda = LCPBlock()
        applications = 2 + LCP_LOOPS * len(self.shared_group)
        self.application_norms = nn.ModuleList([ApplicationNorms(LCP_WIDTH) for _ in range(applications)])
        self.final_norm = GainNorm(LCP_WIDTH)
        cos, sin = rope_tables(CONTEXT_LENGTH, LCP_WIDTH // LCP_HEADS)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def schedule(self) -> list[LCPBlock]:
        return [self.prelude, *list(self.shared_group) * LCP_LOOPS, self.coda]

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, **kwargs) -> CausalLMOutput:
        length = input_ids.shape[1]
        cos, sin = self.rope_cos[:length], self.rope_sin[:length]
        hidden = self.embedding_norm(self.token_embedding(input_ids))
        for block, norms in zip(self.schedule(), self.application_norms, strict=True):
            hidden = block(hidden, norms, cos, sin)
        logits = F.linear(self.final_norm(hidden), self.token_embedding.weight)
        logits = LCP_LOGIT_CAP * torch.tanh(logits / LCP_LOGIT_CAP)
        if labels is None:
            return CausalLMOutput(logits=logits)
        # GPT-Neo's loss: next-token cross-entropy, mean over the shifted positions.
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))
        return CausalLMOutput(loss=loss, logits=logits)


def load_tokenizer() -> PreTrainedTokenizerFast:
    return PreTrainedTokenizerFast(
        tokenizer_file=str(TOKENIZER_DIR / "tokenizer.json"),
        bos_token="<|endoftext|>", eos_token="<|endoftext|>", pad_token="<|endoftext|>",
    )


def build_loop(loop: str, middle: list[nn.Module], passes: int) -> nn.Module:
    match loop:
        case "reinject":
            return ReinjectedLoop(middle, passes)
        case "hyperloop":
            return HyperLoop(middle, passes, HIDDEN_SIZE)
        case "parcae":
            return ParcaeLoop(middle, passes, HIDDEN_SIZE)
        case "grt":
            return GRTLoop(middle, passes, HIDDEN_SIZE)
        case "ouroboros":
            return FusedOuroborosLoop(middle, passes, HIDDEN_SIZE)
        case "ouroboros_hypernet":
            return HyperOuroborosLoop(middle, passes, HIDDEN_SIZE)
        case "ouroboros_mixture":
            return MixtureOuroborosLoop(middle, passes, HIDDEN_SIZE)
        case "ouroboros_mixture_dca":
            return DCAMixtureLoop(middle, passes, HIDDEN_SIZE)
        case "loom":
            return RoutedLoop(middle, passes, HIDDEN_SIZE)
        case "hypernet":
            return HyperLoRALoop(middle, passes, HIDDEN_SIZE)
    raise ValueError(f"unknown loop {loop!r}")


def build_model(arm: Arm, vocab_size: int, eos_token_id: int = 0) -> nn.Module:
    unique_layers, passes = arm.unique_layers, arm.passes
    if arm.loop == "lcp":
        if (unique_layers, passes) != (4, LCP_LOOPS) or arm.residual_scale or arm.peri_ln:
            raise ValueError(f"LCP-32 has 4 unique blocks and {LCP_LOOPS} loops and no GPT-Neo options")
        return LCPModel(vocab_size)
    config = GPTNeoConfig(
        vocab_size=vocab_size,
        hidden_size=HIDDEN_SIZE,
        num_layers=unique_layers,
        num_heads=NUM_HEADS,
        attention_types=[[["global", "local"], unique_layers // 2]],
        window_size=WINDOW_SIZE,
        max_position_embeddings=CONTEXT_LENGTH,
        activation_function="gelu_new",
        attention_dropout=0, embed_dropout=0, resid_dropout=0,
        tie_word_embeddings=True,
        # A looped layer has one cache slot, so a cache would feed the keys of its earlier pass into its later pass.
        use_cache=False,
        bos_token_id=eos_token_id, eos_token_id=eos_token_id, pad_token_id=eos_token_id,
    )
    model = GPTNeoForCausalLM(config)
    blocks = model.transformer.h
    if arm.mamba3:
        model.transformer.wpe = NoPositions()
        for block in blocks:
            block.attn.attention = Mamba3Attention(HIDDEN_SIZE)
    if arm.xielu:
        for block in blocks:
            block.mlp.act = XIELU()
    if arm.residual_scale or arm.peri_ln:
        looped_layer_loops = ("ouroboros", "ouroboros_hypernet", "ouroboros_mixture", "ouroboros_mixture_dca", "loom",
                              "hypernet")
        supported = arm.loop == "plain" or (arm.loop in looped_layer_loops and not arm.residual_scale)
        if not supported:
            raise ValueError(f"residual_scale and peri_ln are checked only with the plain loop and peri_ln also with "
                             f"the loops {looped_layer_loops}, not {arm.loop!r}")
        for block in blocks[1:-1]:
            make_looped_block(block, 1.0 / passes if arm.residual_scale else 1.0, arm.peri_ln)
    middle = list(blocks[1:-1])
    if arm.loop == "mesh":
        layers = [MeSHLoop(blocks[0], middle, passes, HIDDEN_SIZE), blocks[-1]]
    elif arm.loop != "plain":
        layers = [blocks[0], build_loop(arm.loop, middle, passes), blocks[-1]]
    else:
        # A module at several positions shares one set of weights; parameters() gives each tensor once.
        layers = [blocks[index] for index in layer_order(unique_layers, passes)]
    model.transformer.h = nn.ModuleList(layers)
    for block in blocks:
        if not arm.mamba3:
            block.attn.attention.__class__ = GPTNeoFusedAttention
    for module in model.modules():
        if type(module) is nn.Linear:
            module.__class__ = ChunkedGradLinear
    return model


def load_packed(split: str) -> torch.Tensor:
    """The packed token stream of a split from prepare_data.py; it must be the stream every reported run used."""
    ids = torch.load(PACKED_DIR / f"{split}.pt")
    digest = token_sha256(ids)
    if digest != DATA_SHA256[split]:
        raise RuntimeError(f"{PACKED_DIR / split}.pt: token SHA-256 {digest}, expected {DATA_SHA256[split]}")
    return ids


# Hashed at import, when Python and Triton load the code, so a file edit during a long run cannot change it.
CODE_SHA256 = code_sha256()


def to_blocks(ids: torch.Tensor) -> torch.Tensor:
    block_count = ids.shape[0] // CONTEXT_LENGTH
    return ids[:block_count * CONTEXT_LENGTH].view(block_count, CONTEXT_LENGTH)


def _all_reduce_mean(tensors: list[torch.Tensor], world_size: int) -> None:
    """Averages tensors over the processes in place, through one flat buffer (one collective per step)."""
    flat = torch.cat([tensor.reshape(-1) for tensor in tensors])
    dist.all_reduce(flat)
    flat /= world_size
    offset = 0
    for tensor in tensors:
        tensor.copy_(flat[offset:offset + tensor.numel()].view_as(tensor))
        offset += tensor.numel()


def muon_parameters(model: nn.Module) -> list[nn.Parameter]:
    """The 2-D matmul weights of the hidden layers: every Linear weight and every fused tensor of mark_maps."""
    # The tied output head is a Linear whose weight is the token embedding.
    embedding = model.get_input_embeddings().weight
    linear = {module.weight for module in model.modules() if isinstance(module, nn.Linear)}
    return [parameter for parameter in model.parameters()
            if parameter is not embedding and (parameter in linear or hasattr(parameter, "_muon_rows"))]


def make_optimizers(model: nn.Module, arm: Arm) -> list[torch.optim.Optimizer]:
    """AdamW on every parameter, or Muon on the matmul weights and AdamW on the rest."""
    muon = muon_parameters(model) if arm.muon else []
    taken = set(muon)
    others = [parameter for parameter in model.parameters() if parameter not in taken]
    no_decay = [parameter for parameter in others if getattr(parameter, "_no_weight_decay", False)]
    decay = [parameter for parameter in others if not getattr(parameter, "_no_weight_decay", False)]
    groups = [{"params": decay}]
    if len(no_decay) > 0:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    optimizers = [torch.optim.AdamW(groups, lr=LR, weight_decay=WEIGHT_DECAY, fused=others[0].is_cuda)]
    if len(muon) > 0:
        optimizers.append(Muon(muon, lr=MUON_LR))
    return optimizers


def evaluate(model: nn.Module, compiled: nn.Module, eval_blocks: torch.Tensor, rank: int, world_size: int) -> float:
    """The mean next-token loss over eval_blocks, shared over the processes."""
    # Token-weighted: the last eval batch is ragged, so a mean of batch means would count its tokens about twice.
    model.eval()
    sums = torch.zeros(2, dtype=torch.float64, device=eval_blocks.device)
    with torch.no_grad():
        for index, start in enumerate(range(0, eval_blocks.shape[0], BATCH_SIZE)):
            if index % world_size != rank:
                continue
            batch = eval_blocks[start:start + BATCH_SIZE].long()
            token_count = batch.shape[0] * (batch.shape[1] - 1)  # shifted labels
            sums[0] += compiled(input_ids=batch, labels=batch).loss.double() * token_count
            sums[1] += token_count
    if world_size > 1:
        dist.all_reduce(sums)
    model.train()
    return (sums[0] / sums[1]).item()


def provenance_record() -> dict:
    return {"code_sha256": CODE_SHA256, "data_sha256": DATA_SHA256,
            "versions": {"torch": torch.__version__, "triton": triton.__version__,
                         "transformers": transformers.__version__}}


def save_run(out_dir: Path, result: dict, model: nn.Module) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    torch.save(model.state_dict(), out_dir / "model.pt")


def run_seed(arm: str, seed: int, epochs: int, device: torch.device, vocab_size: int, eos_token_id: int,
             train_blocks: torch.Tensor, eval_blocks: torch.Tensor, out_dir: Path, rank: int = 0,
             world_size: int = 1, max_steps_per_epoch: int | None = None) -> tuple[dict, nn.Module]:
    """One training run; with world_size > 1, this process's share of each global batch of BATCH_SIZE sequences."""
    torch.manual_seed(seed)
    model = build_model(ARMS[arm], vocab_size, eos_token_id).to(device)
    if rank > 0:
        # The weights are the same in every process, but forward draws (Parcae start state, GRT noise) must differ.
        torch.cuda.manual_seed(seed + 1_000_003 * rank)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    unique_layers = ARMS[arm].unique_layers
    if BATCH_SIZE % world_size != 0:
        raise ValueError(f"batch {BATCH_SIZE} does not split over {world_size} processes")
    local_batch = BATCH_SIZE // world_size

    steps_per_epoch = train_blocks.shape[0] // BATCH_SIZE
    if max_steps_per_epoch is not None:
        steps_per_epoch = min(steps_per_epoch, max_steps_per_epoch)
    total_steps = steps_per_epoch * epochs
    if ARMS[arm].steps is not None:
        total_steps = min(total_steps, ARMS[arm].steps)
    shuffle = torch.Generator(device=device)
    shuffle.manual_seed(seed)

    # Else the previous seed's graphs count toward dynamo's recompile limit (8), above which it silently runs eagerly.
    torch._dynamo.reset()
    # 18-layer step 54.1 -> 29.0 ms on an RTX 5080 Laptop GPU (fewer launches, fused elementwise ops).
    compiled = torch.compile(model)
    optimizers = make_optimizers(model, ARMS[arm])
    schedulers = [get_cosine_schedule_with_warmup(optimizer, WARMUP_STEPS, total_steps) for optimizer in optimizers]

    history = []
    step = 0
    start_time = time.time()
    for epoch in range(epochs):
        order = torch.randperm(train_blocks.shape[0], device=device, generator=shuffle)
        for batch_index in range(steps_per_epoch):
            first_row = batch_index * BATCH_SIZE + rank * local_batch
            batch = train_blocks[order[first_row:first_row + local_batch]].long()
            loss = compiled(input_ids=batch, labels=batch).loss
            loss.backward()
            if world_size > 1:
                # Every sequence has CONTEXT_LENGTH tokens, so this mean is the one-process global-mean gradient.
                _all_reduce_mean([parameter.grad for parameter in model.parameters()], world_size)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            for optimizer in optimizers:
                optimizer.step()
            update_expert_biases(model, world_size)
            for scheduler in schedulers:
                scheduler.step()
            model.zero_grad(set_to_none=True)
            step += 1
            if step % LOG_EVERY_STEPS == 0 and rank == 0:
                print(f"  {arm} seed {seed} step {step}/{total_steps} loss {loss.item():.4f} "
                      f"({time.time() - start_time:.0f}s)", flush=True)
            if step == total_steps:
                break
        eval_loss = evaluate(model, compiled, eval_blocks, rank, world_size)
        history.append({"epoch": epoch + 1, "eval_loss": eval_loss})
        if rank == 0:
            print(f"  {arm} seed {seed} epoch {epoch + 1}/{epochs} eval_loss {eval_loss:.4f}", flush=True)
        if step == total_steps:
            break

    result = {
        "arm": arm, "seed": seed, "n_params": parameter_count,
        "unique_layers": unique_layers, "effective_depth": effective_depth(arm),
        "history": history, "final_eval_loss": history[-1]["eval_loss"],
        "wall_time_s": time.time() - start_time,
        "steps": total_steps, "processes": world_size,
        "gpus": [torch.cuda.get_device_name(device)] * world_size, **provenance_record(),
    }
    if rank == 0:
        save_run(out_dir, result, model)
    return result, model


def _launch(jobs_per_process: list[list[tuple[str, int]]], args: argparse.Namespace, world_size: int = 1) -> None:
    """One child process per entry of jobs_per_process, child i on cuda:i; waits for all of them."""
    port = str(29500 + os.getpid() % 1000)
    processes = []
    for index, group in enumerate(jobs_per_process):
        command = [sys.executable, __file__, "--device", f"cuda:{index}",
                   "--jobs", *[f"{arm}:{seed}" for arm, seed in group]]
        if args.epochs is not None:
            command += ["--epochs", str(args.epochs)]
        if args.max_steps_per_epoch is not None:
            command += ["--max-steps-per-epoch", str(args.max_steps_per_epoch)]
        if world_size > 1:
            command += ["--rank", str(index), "--world-size", str(world_size), "--master-port", port]
        processes.append(subprocess.Popen(command))
    exit_codes = [process.wait() for process in processes]
    if any(code != 0 for code in exit_codes):
        raise RuntimeError(f"training processes exited with {exit_codes}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs="+", choices=list(ARMS), default=[])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=None, help="default: the arm's epochs")
    parser.add_argument("--device", default="cuda")
    # arm:seed pairs; the parent process gives each GPU process its share of the jobs this way.
    parser.add_argument("--jobs", nargs="+", default=[])
    parser.add_argument("--max-steps-per-epoch", type=int, default=None, help="smoke runs only")
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--master-port", default="29500")
    args = parser.parse_args()
    jobs = [(arm, seed) for arm in args.arm for seed in args.seeds]
    for job in args.jobs:
        arm, seed = job.split(":")
        if arm not in ARMS:
            parser.error(f"unknown arm {arm!r} in --jobs")
        jobs.append((arm, int(seed)))
    if len(jobs) == 0:
        parser.error("give --arm or --jobs")

    results_dir = RESULTS_DIR if args.max_steps_per_epoch is None else SMOKE_RESULTS_DIR
    finished = [f"{arm}:{seed}" for arm, seed in jobs
                if results_dir == RESULTS_DIR and (RESULTS_DIR / arm / f"seed_{seed}" / "metrics.json").exists()]
    if len(finished) > 0:
        parser.error(f"results exist for {finished}; move them first")

    gpus = torch.cuda.device_count() if args.device == "cuda" else 1
    if gpus > 1 and args.world_size == 1 and len(args.jobs) == 0:
        # Whole runs go to the GPUs in rounds; one leftover run (3 seeds on Kaggle's 2x T4) is split over all GPUs.
        round_jobs = len(jobs) // gpus * gpus
        if round_jobs > 0:
            _launch([group for group in assign_jobs(jobs[:round_jobs], gpus) if len(group) > 0], args)
        leftover = jobs[round_jobs:]
        if len(leftover) == 1 and BATCH_SIZE % gpus == 0:
            _launch([leftover] * gpus, args, world_size=gpus)
        elif len(leftover) > 0:
            _launch([[job] for job in leftover], args)
        return

    device = torch.device(args.device)
    if device.type == "cuda" and device.index is not None:
        # Kernels launch on the current device, so a process given cuda:1 must make it current.
        torch.cuda.set_device(device)
    if args.world_size > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ["MASTER_PORT"] = args.master_port
        dist.init_process_group("nccl", rank=args.rank, world_size=args.world_size, device_id=device)
    apply_vram_cap(device)
    tokenizer = load_tokenizer()
    # On the GPU (3.3 GB at int32), a batch is one gather instead of 640 host-side reads.
    train_blocks = to_blocks(load_packed("train")).to(device)
    eval_blocks = to_blocks(load_packed("validation")).to(device)
    for arm, seed in jobs:
        if args.rank == 0:
            print(f"=== arm={arm} seed={seed} processes={args.world_size} ===", flush=True)
        epochs = ARMS[arm].epochs if args.epochs is None else args.epochs
        run_seed(arm, seed, epochs, device, len(tokenizer), tokenizer.eos_token_id, train_blocks, eval_blocks,
                 results_dir / arm / f"seed_{seed}", args.rank, args.world_size, args.max_steps_per_epoch)
    if args.world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
