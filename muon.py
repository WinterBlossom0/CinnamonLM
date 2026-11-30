"""Muon (Jordan et al. 2024, https://kellerjordan.github.io/posts/muon/; code: github.com/KellerJordan/Muon, muon.py):
SGD momentum whose update Newton-Schulz makes near-orthogonal, for the 2-D matmul weights of the hidden layers."""
from __future__ import annotations

from collections.abc import Iterable

import torch

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
NS_STEPS = 5
NS_NORM_EPS = 1e-7
PADDED_SHAPE = (32, 64)


def mark_maps(parameter: torch.nn.Parameter, rows: Iterable[int]) -> None:
    """Tells Muon that the rows of one fused tensor hold several linear maps, of these row counts."""
    parameter._muon_rows = tuple(rows)


def newton_schulz(matrices: torch.Tensor) -> torch.Tensor:
    """The quintic Newton-Schulz iteration on matrices (N, short, long), in fp32 (the reference uses bf16)."""
    linear, cubic, quintic = NS_COEFFICIENTS
    values = matrices / (torch.linalg.vector_norm(matrices, dim=(-2, -1), keepdim=True) + NS_NORM_EPS)
    for _ in range(NS_STEPS):
        gram = torch.bmm(values, values.mT)
        polynomial = torch.baddbmm(gram, gram, gram, beta=cubic, alpha=quintic)
        values = torch.baddbmm(values, polynomial, values, beta=linear)
    return values


class Muon(torch.optim.Optimizer):
    """Muon without weight decay; every parameter needs a gradient in each step.

    All parameters share one flat momentum buffer and a few batched Newton-Schulz calls: a matrix padded with zeros
    gives the same update, so matrices of different shapes fit into one batch."""

    def __init__(self, params: Iterable[torch.nn.Parameter], lr: float, momentum: float = 0.95):
        super().__init__(list(params), {"lr": lr, "momentum": momentum})
        if len(self.param_groups) != 1:
            raise ValueError("Muon takes one parameter group")
        self.matrices = self.param_groups[0]["params"]
        self.sizes = [parameter.numel() for parameter in self.matrices]
        total, device = sum(self.sizes), self.matrices[0].device
        batches: dict[tuple[int, int], list[tuple[torch.Tensor, float]]] = {}
        offset = 0
        for parameter in self.matrices:
            if parameter.ndim != 2:
                raise ValueError(f"Muon takes 2-D parameters, not {tuple(parameter.shape)}")
            positions = torch.arange(offset, offset + parameter.numel()).view(parameter.shape)
            offset += parameter.numel()
            for part in positions.split(list(getattr(parameter, "_muon_rows", parameter.shape[:1]))):
                rows, columns = part.shape
                part = part.mT if rows > columns else part
                padded = part.shape[0] <= PADDED_SHAPE[0] and part.shape[1] <= PADDED_SHAPE[1]
                batches.setdefault(PADDED_SHAPE if padded else tuple(part.shape), []).append(
                    (part, max(1.0, rows / columns) ** 0.5))
        # Positions of each batch entry in the flat gradient (total: the zero of the padding), and back.
        gathers, scales, self.shapes = [], [], []
        back, taken = torch.empty(total, dtype=torch.long), 0
        for (short, long), parts in batches.items():
            gather = torch.full((len(parts), short, long), total)
            entries = torch.arange(taken, taken + gather.numel()).view(gather.shape)
            for index, (part, _) in enumerate(parts):
                gather[index, :part.shape[0], :part.shape[1]] = part
                back[part] = entries[index, :part.shape[0], :part.shape[1]]
            taken += gather.numel()
            gathers.append(gather.view(-1))
            scales.append(torch.tensor([scale for _, scale in parts]).view(-1, 1, 1).to(device))
            self.shapes.append(tuple(gather.shape))
        self.gather, self.back, self.scales = torch.cat(gathers).to(device), back.to(device), scales
        self.batch_sizes = [gather.numel() for gather in gathers]
        self.momentum_buffer = torch.zeros(total, device=device)
        self.direction = torch.zeros(total + 1, device=device)

    @torch.no_grad()
    def step(self, closure: None = None) -> None:
        group = self.param_groups[0]
        grads = torch.cat([parameter.grad.reshape(-1) for parameter in self.matrices])
        self.momentum_buffer.lerp_(grads, 1.0 - group["momentum"])
        torch.lerp(grads, self.momentum_buffer, group["momentum"], out=self.direction[:-1])  # Nesterov
        batches = self.direction[self.gather].split(self.batch_sizes)
        updates = [(newton_schulz(batch.view(shape)) * scale).view(-1)
                   for batch, shape, scale in zip(batches, self.shapes, self.scales)]
        parts = torch.cat(updates)[self.back].split(self.sizes)
        torch._foreach_add_(self.matrices, [part.view_as(parameter) for part, parameter in zip(parts, self.matrices)],
                            alpha=-group["lr"])
