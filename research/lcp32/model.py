"""Looped Canon-Peri Transformer: a prelude block, a shared 2-block group looped 4 times, and a coda block."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 512
MAX_LENGTH = 128
WIDTH = 32
NUM_HEADS = 4
HEAD_DIM = WIDTH // NUM_HEADS
MLP_HIDDEN = 80
CANON_KERNEL = 4
LOOP_COUNT = 4
ROPE_BASE = 10000.0
LOGIT_SOFTCAP = 30.0
NORM_EPS = 1e-6


def rms_norm(x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + NORM_EPS) * gain


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.gain)


class Canon(nn.Module):
    """Residual causal depthwise conv over time: y_t = x_t + sum_i w[:, i] * x_{t-i}, i in [0, kernel)."""

    def __init__(self, channels: int, kernel: int = CANON_KERNEL):
        super().__init__()
        self.kernel = kernel
        # Same distribution as nn.Conv1d default init with fan_in = kernel (official Canon code keeps it).
        bound = 1.0 / math.sqrt(kernel)
        self.weight = nn.Parameter(torch.empty(channels, kernel).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        padded = F.pad(x, (0, 0, self.kernel - 1, 0))
        mixed = x * self.weight[:, 0]
        for shift in range(1, self.kernel):
            start = self.kernel - 1 - shift
            mixed = mixed + padded[:, start:start + length] * self.weight[:, shift]
        return x + mixed


class ApplicationNorms(nn.Module):
    """Peri-LN gains owned by one application of a block; shared blocks get one set per loop step."""

    def __init__(self, width: int):
        super().__init__()
        self.attn_in = RMSNorm(width)
        self.attn_out = RMSNorm(width)
        self.mlp_in = RMSNorm(width)
        self.mlp_out = RMSNorm(width)


def rope_tables(length: int, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    angles = torch.outer(torch.arange(length, dtype=torch.float64), inv_freq)
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos().float(), angles.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.canon_a = Canon(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.canon_b = Canon(3 * WIDTH)
        self.q_norm = RMSNorm(HEAD_DIM)
        self.k_norm = RMSNorm(HEAD_DIM)
        self.gate = nn.Linear(WIDTH, NUM_HEADS, bias=False)
        self.attn_proj = nn.Linear(WIDTH, WIDTH, bias=False)
        self.canon_c = Canon(WIDTH)
        self.mlp_in = nn.Linear(WIDTH, 2 * MLP_HIDDEN, bias=False)
        self.mlp_out = nn.Linear(MLP_HIDDEN, WIDTH, bias=False)

    def forward(self, x: torch.Tensor, norms: ApplicationNorms, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape

        attn_input = self.canon_a(norms.attn_in(x))
        qkv = self.canon_b(self.qkv(attn_input))
        qkv = qkv.view(batch, length, 3, NUM_HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
        query = apply_rope(self.q_norm(qkv[0]), cos, sin)
        key = apply_rope(self.k_norm(qkv[1]), cos, sin)
        attended = F.scaled_dot_product_attention(query, key, qkv[2], is_causal=True)
        head_gate = torch.sigmoid(self.gate(attn_input)).transpose(1, 2).unsqueeze(-1)
        attended = (attended * head_gate).transpose(1, 2).reshape(batch, length, WIDTH)
        x = x + norms.attn_out(self.attn_proj(attended))

        mlp_input = self.canon_c(norms.mlp_in(x))
        gate_branch, value_branch = self.mlp_in(mlp_input).chunk(2, dim=-1)
        x = x + norms.mlp_out(self.mlp_out(F.silu(gate_branch) * value_branch))
        return x


class LoopedCanonPeriLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(VOCAB_SIZE, WIDTH)
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=WIDTH ** -0.5)
        self.embedding_norm = RMSNorm(WIDTH)
        self.prelude = Block()
        self.shared_group = nn.ModuleList([Block(), Block()])
        self.coda = Block()
        application_count = 2 + LOOP_COUNT * len(self.shared_group)
        self.application_norms = nn.ModuleList([ApplicationNorms(WIDTH) for _ in range(application_count)])
        self.final_norm = RMSNorm(WIDTH)
        cos, sin = rope_tables(MAX_LENGTH, HEAD_DIM, ROPE_BASE)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def block_schedule(self) -> list[Block]:
        schedule = [self.prelude]
        for _ in range(LOOP_COUNT):
            schedule.extend(self.shared_group)
        schedule.append(self.coda)
        return schedule

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        length = input_ids.shape[1]
        if length > MAX_LENGTH:
            raise ValueError(f"sequence length {length} exceeds {MAX_LENGTH}")
        cos = self.rope_cos[:length]
        sin = self.rope_sin[:length]
        x = self.embedding_norm(self.token_embedding(input_ids))
        for block, norms in zip(self.block_schedule(), self.application_norms, strict=True):
            x = block(x, norms, cos, sin)
        logits = F.linear(self.final_norm(x), self.token_embedding.weight)
        return LOGIT_SOFTCAP * torch.tanh(logits / LOGIT_SOFTCAP)

    def no_weight_decay_param_names(self) -> set[str]:
        """RMSNorm gains; exempt as in nanoGPT configure_optimizers (biases and layernorm weights get no decay)."""
        return {name for name, _ in self.named_parameters() if name.endswith(".gain")}


def build_model() -> nn.Module:
    return LoopedCanonPeriLM()


def count_parameters(model: nn.Module) -> int:
    unique = {id(p): p for p in model.parameters() if p.requires_grad}
    return sum(p.numel() for p in unique.values())


if __name__ == "__main__":
    model = build_model()
    total = count_parameters(model)
    exempt = model.no_weight_decay_param_names()
    exempt_count = sum(p.numel() for name, p in model.named_parameters() if name in exempt)
    print(f"trainable parameters: {total}")
    print(f"of which exempt from weight decay (RMSNorm gains): {exempt_count}")
