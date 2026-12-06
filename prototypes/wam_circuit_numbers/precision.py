# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Storage-precision emulation for phase components."""

from __future__ import annotations

import numpy as np

PRECISIONS = ("fp32", "fp16", "bf16", "int8")


def _round_bf16_bits(x: np.ndarray) -> np.ndarray:
    """Round float32 bit patterns to bf16 (upper 16 bits), ties to even.

    bf16 keeps the sign+exponent+7 mantissa bits of IEEE float32. Rounding
    looks at the lower 16 bits: round-up when truncated bits > 0x8000, or
    when == 0x8000 and the kept LSB is 1 (ties to even).
    """
    bits = x.astype(np.float32).view(np.uint32)
    lower = bits & np.uint32(0xFFFF)
    upper = bits & np.uint32(0xFFFF0000)
    half = np.uint32(0x8000)
    # Round up when lower > 0x8000, or tie and kept bit 16 is set.
    round_up = (lower > half) | ((lower == half) & ((bits & np.uint32(0x10000)) != 0))
    rounded = upper + (round_up.astype(np.uint32) * np.uint32(0x10000))
    return rounded.view(np.float32)


def store(components: np.ndarray, precision: str) -> np.ndarray:
    """Cast/quantize phase components after a rotation.

    Parameters
    ----------
    components:
        Array of cos/sin values (any shape), treated as float32 working values.
    precision:
        One of fp32, fp16, bf16, int8.
    """
    x = np.asarray(components, dtype=np.float32)
    if precision == "fp32":
        return x
    if precision == "fp16":
        return x.astype(np.float16).astype(np.float32)
    if precision == "bf16":
        return _round_bf16_bits(x)
    if precision == "int8":
        q = np.rint(127.0 * x)
        q = np.clip(q, -127.0, 127.0)
        return (q / 127.0).astype(np.float32)
    raise ValueError(f"unknown precision: {precision!r}")
