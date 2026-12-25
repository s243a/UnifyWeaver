# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Sense targets built by turning a word vector toward a concept anchor.

docs/proposals/MASKED_CONTEXT_SENSE_MAPPING.md §1. For a base word vector
E[w] and an anchor vector E[a_c], with u = E[w]/|E[w]| and v = E[a_c]/|E[a_c]|:

    alpha = arccos(clip(u.v)),   p = unit(v - (u.v) u)
    t(theta) = cos(theta) u + sin(theta) p

Fixed halfway: theta = alpha/2, so t = (u + v)/|u + v|. Learned: one signed
theta per concept in [-pi/2, pi/2]. Fraction (ablation): theta = f * alpha,
f in [0, 1]. Endpoint controls: theta = 0 (the word) and theta = alpha (the
anchor).

Every target comes with a reason. Only "rotated" is a real rotation; every
other reason returns the base direction (or refuses), so a caller can tell
a fallback from a midpoint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EPS = 1e-9            # zero norm
PARALLEL_TOL = 1e-6   # alpha below this: no plane, identity fallback
ANTIPODAL_TOL = 1e-6  # pi - alpha below this: no unique shorter arc
THETA_MAX = math.pi / 2


class Refused(ValueError):
    """An input the construction does not cover (zero or nonfinite base)."""


def unit(x, what="vector"):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise Refused(f"{what} is not a vector")
    if not np.all(np.isfinite(x)):
        raise Refused(f"{what} is not finite")
    n = float(np.linalg.norm(x))
    if n < EPS:
        raise Refused(f"{what} has zero norm")
    return x / n


@dataclass(frozen=True)
class Plane:
    """The rotation plane of a base word and its anchor.

    status: "ok" (a real plane), "no_anchor", "self_anchor", "near_parallel",
    "antipodal" or "invalid_anchor". Only "ok" has a usable p; every other
    status turns into the base direction with that status as the reason.
    "antipodal" is flagged: the identity fallback there is not a midpoint.
    """
    u: np.ndarray
    v: np.ndarray | None
    p: np.ndarray | None
    alpha: float
    status: str
    norm: float  # |E[w]|, for a norm-preserving output

    @property
    def ok(self):
        return self.status == "ok"


def plane(base, anchor=None, *, same_word=False):
    """Plane of base and anchor. Refuses a zero or nonfinite base."""
    u = unit(base, "base vector")
    norm = float(np.linalg.norm(np.asarray(base, dtype=np.float64)))
    if anchor is None:
        return Plane(u, None, None, 0.0, "no_anchor", norm)
    if same_word:
        return Plane(u, u, None, 0.0, "self_anchor", norm)
    try:
        v = unit(anchor, "anchor vector")
    except Refused:
        return Plane(u, None, None, 0.0, "invalid_anchor", norm)
    c = float(np.clip(u @ v, -1.0, 1.0))
    alpha = math.acos(c)
    if alpha < PARALLEL_TOL:
        return Plane(u, v, None, alpha, "near_parallel", norm)
    if math.pi - alpha < ANTIPODAL_TOL:
        return Plane(u, v, None, alpha, "antipodal", norm)
    r = v - c * u
    p = r / float(np.linalg.norm(r))
    return Plane(u, v, p, alpha, "ok", norm)


def rotate(pl: Plane, theta: float):
    """cos(theta) u + sin(theta) p on a real plane."""
    if not pl.ok:
        raise Refused(f"no rotation plane ({pl.status})")
    if not math.isfinite(theta):
        raise Refused("theta is not finite")
    return math.cos(theta) * pl.u + math.sin(theta) * pl.p


def d_rotate(pl: Plane, theta: float):
    """d t / d theta = -sin(theta) u + cos(theta) p."""
    return -math.sin(theta) * pl.u + math.cos(theta) * pl.p


MODES = ("word", "halfway", "learned", "fraction", "anchor")


def target(pl: Plane, mode: str, *, theta=None, frac=None):
    """-> (unit vector, reason). reason "rotated" only for a real rotation.

    word: theta = 0. anchor: theta = alpha (the anchor itself). halfway:
    alpha/2. learned: the given theta, |theta| <= pi/2. fraction: f * alpha,
    f in [0, 1]."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "word":
        return pl.u, "word"
    if not pl.ok:
        return pl.u, pl.status
    if mode == "anchor":
        return pl.v, "anchor"
    if mode == "halfway":
        s = pl.u + pl.v
        return s / float(np.linalg.norm(s)), "rotated"
    if mode == "learned":
        if theta is None or not math.isfinite(theta) or abs(theta) > THETA_MAX + 1e-12:
            raise Refused(f"learned theta {theta!r} outside [-pi/2, pi/2]")
        return rotate(pl, theta), "rotated"
    if frac is None or not math.isfinite(frac) or not (0.0 <= frac <= 1.0):
        raise Refused(f"fraction {frac!r} outside [0, 1]")
    return rotate(pl, frac * pl.alpha), "rotated"


def angle(a, b):
    return math.acos(float(np.clip(unit(a) @ unit(b), -1.0, 1.0)))


def pair_ceiling(k1, k2, tau):
    """Largest logit gap any unit query reaches between unit keys k1, k2,
    and the binary softmax confidence it allows: 2 sin(phi/2)/tau.

    For more than two senses this bounds each pair; it is an upper bound,
    not an attainable multiclass confidence."""
    if not (tau > 0 and math.isfinite(tau)):
        raise Refused("temperature must be positive and finite")
    phi = angle(k1, k2)
    gap = 2.0 * math.sin(phi / 2.0) / tau
    return {"phi_deg": math.degrees(phi), "max_gap": gap,
            "max_binary_conf": 1.0 / (1.0 + math.exp(-gap))}
