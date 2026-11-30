"""Helpers that several Triton kernel files share: size tests, the CUDA capability lookup, tile loads and stores,
tl.dot in IEEE fp32, and the libdevice exp with the sigmoid and gelu_new built on it.
"""
from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def is_power_of_two(size: int) -> bool:
    return size > 0 and (size & (size - 1)) == 0


def is_dot_size(size: int) -> bool:
    """tl.dot needs each dimension to be a power of 2 >= 16."""
    return size >= 16 and is_power_of_two(size)


@functools.lru_cache(maxsize=None)
def device_capability(index: int) -> tuple[int, int]:
    return torch.cuda.get_device_capability(index)


# libdevice exp, not the fast exp of tl.sigmoid: the Ouroboros gradient error vs fp64 fell from 4.6e-6 to 4.0e-6.
if INTERPRET:
    # The interpreter has no libdevice; its numpy exp is accurate.
    @triton.jit
    def precise_sigmoid(values):
        return tl.sigmoid(values)

    @triton.jit
    def precise_exp(values):
        return tl.exp(values)

    @triton.jit
    def precise_expm1(values):
        return tl.exp(values) - 1.0
else:
    @triton.jit
    def precise_sigmoid(values):
        return 1.0 / (1.0 + libdevice.exp(-values))

    @triton.jit
    def precise_exp(values):
        return libdevice.exp(values)

    @triton.jit
    def precise_expm1(values):
        return libdevice.expm1(values)


@triton.jit
def sigmoid_pair(values):
    """sigmoid(x) and sigmoid(-x) from one exp and one division; exp(-|x|) <= 1, so neither overflows nor cancels."""
    small = precise_exp(-tl.abs(values))
    near_one = 1.0 / (1.0 + small)
    near_zero = small * near_one
    positive = values >= 0
    return tl.where(positive, near_one, near_zero), tl.where(positive, near_zero, near_one)


# Literal constants: the interpreter fails on a constexpr global times a tensor.
@triton.jit
def gelu(pre):
    """gelu_new (transformers NewGELUActivation): x sigmoid(2 z), z = sqrt(2 / pi) (x + 0.044715 x^3)."""
    return pre * precise_sigmoid(2.0 * 0.7978845608028654 * (pre + 0.044715 * pre * pre * pre))


@triton.jit
def gelu_and_grad(pre):
    """gelu_new and its derivative; sigmoid(-2z) instead of 1 - sigmoid(2z), which cancels for large z."""
    positive, negative = sigmoid_pair(2.0 * 0.7978845608028654 * (pre + 0.044715 * pre * pre * pre))
    return pre * positive, positive * (1.0 + pre * negative * 2.0 * 0.7978845608028654
                                       * (1.0 + 3.0 * 0.044715 * pre * pre))


# tl.dot with IEEE precision: the tl.sum form compiled to TF32 (rel err 7e-4); with tl.fma it spilled (15-50x slower).
@triton.jit
def mm(left, right):
    return tl.dot(left, right, input_precision="ieee")


@triton.jit
def load_tile(ptr, rows, row_mask, WIDTH: tl.constexpr):
    columns = tl.arange(0, WIDTH)
    return tl.load(ptr + rows[:, None] * WIDTH + columns[None, :], mask=row_mask[:, None], other=0.0)


@triton.jit
def store_tile(ptr, rows, row_mask, values, WIDTH: tl.constexpr):
    columns = tl.arange(0, WIDTH)
    tl.store(ptr + rows[:, None] * WIDTH + columns[None, :], values, mask=row_mask[:, None])


@triton.jit
def layer_norm_backward(grad_hat, hat, rstd, WIDTH: tl.constexpr):
    """Input gradient of hat = (x - mean) * rstd over WIDTH features: rstd (g - mean(g) - hat mean(g hat))."""
    return rstd[:, None] * (grad_hat - (tl.sum(grad_hat, 1) / WIDTH)[:, None]
                            - hat * (tl.sum(grad_hat * hat, 1) / WIDTH)[:, None])
