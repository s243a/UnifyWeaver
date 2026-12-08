# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""1-hidden-layer ReLU soft cleanup for phase pairs (slice 2).

WAM-as-initialization: hand-built weights approximate the hard snap used by
the exact rotating-counter cleanup. A short optional NumPy SGD fine-tune can
nudge those weights against quantized noisy inputs.

Layout rules (PR #4418 / WAM_CIRCUIT_NUMBERS_PROPOSAL.md):
- Residue moduli: independent per-pair angular + radial soft snap.
- Digit phases: coupled / conditioned soft snap (never independent b-bin
  angular snapping on slower hands). Fastest hand snaps angularly; slower
  hands are conditioned on decoded lower digits, then soft-snapped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .layouts import TWOPI, Layout, _pair_to_angle, _wrap_to_pi

# Softmax-like sharpness for hand init. Large kappa ≈ hard nearest-bin snap.
DEFAULT_KAPPA = 48.0
FINE_TUNE_SEED = 20261206


@dataclass
class SoftSnapMLP:
    """One-hidden-layer ReLU map R^2 -> R^2 that soft-snaps a phase pair."""

    levels: int
    W1: np.ndarray  # (H, 2)
    b1: np.ndarray  # (H,)
    W2: np.ndarray  # (2, H)
    b2: np.ndarray  # (2,)
    kappa: float = DEFAULT_KAPPA
    name: str = "soft_snap"

    def forward(self, pair: np.ndarray) -> np.ndarray:
        """Apply soft snap + radial unit-circle projection.

        Parameters
        ----------
        pair:
            Array ending in axis size 2 (cos, sin). Any leading batch shape OK.
        """
        x = np.asarray(pair, dtype=np.float32)
        flat = x.reshape(-1, 2)
        h = _relu(flat @ self.W1.T + self.b1)
        y = h @ self.W2.T + self.b2
        y = _unitize(y)
        # If every hidden unit is dead, fall back to radial cleanup of the input.
        dead = h.sum(axis=-1, keepdims=True) < 1e-8
        if np.any(dead):
            y = np.where(dead, _unitize(flat), y)
        return y.reshape(x.shape).astype(np.float32)

    def copy(self) -> "SoftSnapMLP":
        return SoftSnapMLP(
            levels=self.levels,
            W1=self.W1.copy(),
            b1=self.b1.copy(),
            W2=self.W2.copy(),
            b2=self.b2.copy(),
            kappa=self.kappa,
            name=self.name,
        )


@dataclass
class LayoutMLPCleanup:
    """Per-layout bundle of soft-snap MLPs (one module per discrete alphabet)."""

    layout_name: str
    kind: str  # "residue" | "digit"
    # Residue / independent pair modules keyed by pair index.
    pair_mlps: tuple[SoftSnapMLP, ...]
    # Digit: angular soft-snap alphabet for each digit level (= base).
    digit_mlp: Optional[SoftSnapMLP] = None
    # Optional ones-replica soft snap (same alphabet as ones).
    replica_mlp: Optional[SoftSnapMLP] = None
    # Optional order-hint soft snap.
    order_mlp: Optional[SoftSnapMLP] = None
    # When True, slower digit hands only get radial cleanup (no angular snap).
    radial_only_slow: bool = False
    base: int = 10
    digit_periods: tuple[int, ...] = ()
    ones_replica_offset: float = 0.0

    def cleanup(self, pairs: np.ndarray) -> np.ndarray:
        if self.kind == "residue":
            return self._cleanup_residue(pairs)
        return self._cleanup_digit(pairs)

    def _cleanup_residue(self, pairs: np.ndarray) -> np.ndarray:
        out = np.empty_like(pairs)
        for i, mlp in enumerate(self.pair_mlps):
            out[..., i, :] = mlp.forward(pairs[..., i, :])
        return out

    def _cleanup_digit(self, pairs: np.ndarray) -> np.ndarray:
        """Conditioned soft snap: ones angular; slower hands conditioned."""
        assert self.digit_mlp is not None
        base = self.base
        out = np.empty_like(pairs)

        ones_out = self.digit_mlp.forward(pairs[..., 0, :])
        out[..., 0, :] = ones_out
        d_lower = _digit_index(ones_out, base)
        offset_so_far = d_lower.astype(np.float64)

        for level, period in enumerate(self.digit_periods):
            if level == 0:
                continue
            raw = pairs[..., level, :]
            raw_angle = _pair_to_angle(raw)
            remove = TWOPI * offset_so_far / period
            conditioned = _wrap_to_pi(raw_angle - remove)
            if self.radial_only_slow:
                # Keep the lower-digit offset; only repair radius on this hand.
                out[..., level, :] = _unitize(raw.reshape(-1, 2)).reshape(raw.shape)
                step = TWOPI / base
                idx = (np.rint(conditioned / step) % base).astype(np.int64)
            else:
                cond_pair = np.stack(
                    [np.cos(conditioned), np.sin(conditioned)], axis=-1
                ).astype(np.float32)
                snapped = self.digit_mlp.forward(cond_pair)
                snapped_angle = _pair_to_angle(snapped)
                restored = snapped_angle + remove
                out[..., level, :] = np.stack(
                    [np.cos(restored), np.sin(restored)], axis=-1
                ).astype(np.float32)
                idx = _digit_index(snapped, base)
            offset_so_far = offset_so_far + idx.astype(np.float64) * (base**level)

        next_i = len(self.digit_periods)
        if self.replica_mlp is not None:
            offset = float(self.ones_replica_offset)
            raw_ang = _pair_to_angle(pairs[..., next_i, :])
            conditioned = _wrap_to_pi(raw_ang - offset)
            cond_pair = np.stack(
                [np.cos(conditioned), np.sin(conditioned)], axis=-1
            ).astype(np.float32)
            snapped = self.replica_mlp.forward(cond_pair)
            rest = _pair_to_angle(snapped) + offset
            out[..., next_i, :] = np.stack(
                [np.cos(rest), np.sin(rest)], axis=-1
            ).astype(np.float32)
            next_i += 1

        if self.order_mlp is not None:
            # The half-turn hint uses alphabet 2N (not a small soft-snap target).
            # Match the hand-written hard snap so order/overflow decisions stay
            # comparable to baseline; soft ReLU cleanup applies to digit hands.
            out[..., next_i, :] = hard_snap_pair(
                pairs[..., next_i, :], self.order_mlp.levels
            )
        return out


def hand_init_soft_snap(
    levels: int,
    kappa: float = DEFAULT_KAPPA,
    name: str = "hand_init",
) -> SoftSnapMLP:
    """Build a soft-snap MLP whose large-kappa limit is the hard nearest bin.

    Hidden unit *j* fires when the input is near angle ``2π j / levels``.
    Output reconstructs a non-negative combination of the target unit
    vectors, then projects to the unit circle (radial cleanup).
    """
    if levels < 1:
        raise ValueError("levels must be >= 1")
    thetas = TWOPI * np.arange(levels, dtype=np.float64) / levels
    targets = np.stack([np.cos(thetas), np.sin(thetas)], axis=1).astype(np.float32)
    # Affinity: kappa * (x · t_j). Bias pushes units outside the half-bin off.
    half = float(np.cos(np.pi / levels)) if levels > 1 else -1.0
    W1 = (kappa * targets).astype(np.float32)
    b1 = (-kappa * half * np.ones(levels, dtype=np.float32)).astype(np.float32)
    W2 = targets.T.astype(np.float32)
    b2 = np.zeros(2, dtype=np.float32)
    return SoftSnapMLP(
        levels=levels, W1=W1, b1=b1, W2=W2, b2=b2, kappa=kappa, name=name
    )


def build_layout_mlp(
    layout: Layout,
    *,
    kappa: float = DEFAULT_KAPPA,
    radial_only_slow: bool = False,
    name: str = "hand_init",
) -> LayoutMLPCleanup:
    """Hand-initialize a cleanup network matching ``layout``'s alphabets."""
    if layout.kind == "residue":
        mods = layout.moduli + layout.check_moduli
        pair_mlps = tuple(
            hand_init_soft_snap(int(m), kappa=kappa, name=f"{name}:mod{m}")
            for m in mods
        )
        return LayoutMLPCleanup(
            layout_name=layout.name,
            kind="residue",
            pair_mlps=pair_mlps,
        )

    digit_mlp = hand_init_soft_snap(layout.base, kappa=kappa, name=f"{name}:digit")
    replica_mlp = None
    order_mlp = None
    if layout.ones_replica_offset != 0.0:
        replica_mlp = hand_init_soft_snap(
            layout.base, kappa=kappa, name=f"{name}:replica"
        )
    if layout.has_order_hint:
        order_mlp = hand_init_soft_snap(
            int(layout.order_period), kappa=kappa, name=f"{name}:order"
        )
    return LayoutMLPCleanup(
        layout_name=layout.name,
        kind="digit",
        pair_mlps=(),
        digit_mlp=digit_mlp,
        replica_mlp=replica_mlp,
        order_mlp=order_mlp,
        radial_only_slow=radial_only_slow,
        base=layout.base,
        digit_periods=layout.digit_periods,
        ones_replica_offset=float(layout.ones_replica_offset),
    )


def fine_tune_soft_snap(
    mlp: SoftSnapMLP,
    *,
    steps: int = 400,
    lr: float = 5e-3,
    noise_std: float = 0.06,
    seed: int = FINE_TUNE_SEED,
    batch: int = 64,
) -> SoftSnapMLP:
    """Light NumPy SGD so soft snap better matches hard snap under noise.

    Targets are the hard nearest-bin unit vectors. Loss is MSE on the
    pre-normalized linear output (avoids backprop through ``unitize``).
    """
    out = mlp.copy()
    out.name = f"finetuned:{mlp.name}"
    rng = np.random.default_rng(seed)
    levels = out.levels
    thetas = TWOPI * np.arange(levels, dtype=np.float64) / levels
    targets_all = np.stack([np.cos(thetas), np.sin(thetas)], axis=1).astype(np.float32)

    for _ in range(steps):
        idx = rng.integers(0, levels, size=batch)
        clean = targets_all[idx]
        noise = rng.normal(0.0, noise_std, size=clean.shape).astype(np.float32)
        # Mild radial + angular jitter; keep roughly on/near the circle.
        noisy = clean + noise
        # Hard-snap target of the noisy input (teacher).
        ang = np.arctan2(noisy[:, 1], noisy[:, 0])
        step = TWOPI / levels
        hard_idx = (np.rint(ang / step) % levels).astype(np.int64)
        target = targets_all[hard_idx]

        # Forward (pre-normalize)
        h_pre = noisy @ out.W1.T + out.b1
        h = _relu(h_pre)
        y = h @ out.W2.T + out.b2
        err = y - target  # (B, 2)
        # dL/dy = 2/B * err
        scale = (2.0 / batch)
        dy = scale * err
        dW2 = dy.T @ h  # (2, H)
        db2 = dy.sum(axis=0)
        dh = dy @ out.W2  # (B, H)
        dh_pre = dh * (h_pre > 0).astype(np.float32)
        dW1 = dh_pre.T @ noisy  # (H, 2)
        db1 = dh_pre.sum(axis=0)

        out.W2 = (out.W2 - lr * dW2).astype(np.float32)
        out.b2 = (out.b2 - lr * db2).astype(np.float32)
        out.W1 = (out.W1 - lr * dW1).astype(np.float32)
        out.b1 = (out.b1 - lr * db1).astype(np.float32)
    return out


def fine_tune_layout_mlp(
    bundle: LayoutMLPCleanup,
    *,
    steps: int = 400,
    lr: float = 5e-3,
    noise_std: float = 0.06,
    seed: int = FINE_TUNE_SEED,
) -> LayoutMLPCleanup:
    """Fine-tune every SoftSnapMLP in a layout bundle (independent teachers)."""
    rng_root = seed
    pair_mlps = tuple(
        fine_tune_soft_snap(
            m, steps=steps, lr=lr, noise_std=noise_std, seed=rng_root + i
        )
        for i, m in enumerate(bundle.pair_mlps)
    )
    digit_mlp = (
        fine_tune_soft_snap(
            bundle.digit_mlp, steps=steps, lr=lr, noise_std=noise_std, seed=rng_root + 17
        )
        if bundle.digit_mlp is not None
        else None
    )
    replica_mlp = (
        fine_tune_soft_snap(
            bundle.replica_mlp,
            steps=steps,
            lr=lr,
            noise_std=noise_std,
            seed=rng_root + 29,
        )
        if bundle.replica_mlp is not None
        else None
    )
    # Order-hint alphabets are huge (2N for range N); light fine-tune does not
    # pay off and dominates runtime, so keep the hand-init weights there.
    if bundle.order_mlp is not None and bundle.order_mlp.levels <= 64:
        order_mlp = fine_tune_soft_snap(
            bundle.order_mlp,
            steps=steps,
            lr=lr,
            noise_std=noise_std,
            seed=rng_root + 41,
        )
    else:
        order_mlp = bundle.order_mlp.copy() if bundle.order_mlp is not None else None
    return LayoutMLPCleanup(
        layout_name=bundle.layout_name,
        kind=bundle.kind,
        pair_mlps=pair_mlps,
        digit_mlp=digit_mlp,
        replica_mlp=replica_mlp,
        order_mlp=order_mlp,
        radial_only_slow=bundle.radial_only_slow,
        base=bundle.base,
        digit_periods=bundle.digit_periods,
        ones_replica_offset=bundle.ones_replica_offset,
    )


def hard_snap_pair(pair: np.ndarray, levels: int) -> np.ndarray:
    """Reference hard snap used as the fine-tune teacher / test oracle."""
    angle = _pair_to_angle(pair)
    step = TWOPI / levels
    idx = np.rint(angle / step) % levels
    snapped = idx * step
    return np.stack([np.cos(snapped), np.sin(snapped)], axis=-1).astype(np.float32)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _unitize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def _digit_index(pair: np.ndarray, base: int) -> np.ndarray:
    angle = _pair_to_angle(pair)
    step = TWOPI / base
    return (np.rint(angle / step) % base).astype(np.int64)
