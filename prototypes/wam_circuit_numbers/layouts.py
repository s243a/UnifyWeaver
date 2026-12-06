# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Phase layouts for the rotating-counter benchmark (range 0–999)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

RANGE_N = 1000  # declared range 0..999
TWOPI = 2.0 * np.pi


def _angle_to_pair(angle: np.ndarray) -> np.ndarray:
    """Map angle (radians) -> (..., 2) cos/sin pairs."""
    return np.stack([np.cos(angle), np.sin(angle)], axis=-1).astype(np.float32)


def _pair_to_angle(pair: np.ndarray) -> np.ndarray:
    """Map (..., 2) cos/sin pairs -> atan2 angle in (-pi, pi]."""
    return np.arctan2(pair[..., 1], pair[..., 0])


def _wrap_to_pi(angle: np.ndarray) -> np.ndarray:
    """Wrap angle to (-pi, pi]."""
    return (angle + np.pi) % TWOPI - np.pi


def _snap_independent(pair: np.ndarray, levels: int) -> np.ndarray:
    """Snap a phase pair to the nearest of `levels` equally spaced angles."""
    angle = _pair_to_angle(pair)
    step = TWOPI / levels
    idx = np.rint(angle / step) % levels
    return _angle_to_pair(idx * step)


def _crt_moduli(residues: np.ndarray, moduli: tuple[int, ...]) -> np.ndarray:
    """Chinese Remainder Theorem for pairwise-coprime moduli.

    residues: (..., len(moduli)) integer residues
    returns: (...,) values in 0..M-1
    """
    moduli_arr = np.asarray(moduli, dtype=np.int64)
    M = int(np.prod(moduli_arr))
    result = np.zeros(residues.shape[:-1], dtype=np.int64)
    for i, m in enumerate(moduli):
        Mi = M // m
        inv = pow(int(Mi), -1, m)
        result += residues[..., i].astype(np.int64) * Mi * inv
    return result % M


@dataclass(frozen=True)
class DecodeResult:
    value: Optional[int]
    overflow: bool = False
    fallback: bool = False
    ambiguous: bool = False
    # "phase" = overflow/trap detected from the phase code; "host" = exact
    # host-side range check enforced the trap (phases alone would alias).
    trap_source: Optional[str] = None


@dataclass(frozen=True)
class Layout:
    name: str
    kind: str  # "residue" | "digit"
    n_pairs: int
    periods: tuple[float, ...]  # advance angle = 2pi / period per +1
    # residue
    moduli: tuple[int, ...] = ()
    check_moduli: tuple[int, ...] = ()
    # digit
    base: int = 10
    digit_periods: tuple[int, ...] = ()  # e.g. (10, 100, 1000)
    ones_replica_offset: float = 0.0  # radians; 0 means no replica
    has_order_hint: bool = False
    order_period: float = 0.0  # 2N for half-turn over N values

    def encode(self, values: np.ndarray) -> np.ndarray:
        """Encode integer values -> (..., n_pairs, 2) phase pairs."""
        v = np.asarray(values, dtype=np.float64)
        pairs = []
        if self.kind == "residue":
            all_mods = self.moduli + self.check_moduli
            for m in all_mods:
                # Continuous form ω·x so +1 is a pure rotation.
                angle = TWOPI * v / m
                pairs.append(_angle_to_pair(angle))
        else:
            for p in self.digit_periods:
                angle = TWOPI * v / p
                pairs.append(_angle_to_pair(angle))
            if self.ones_replica_offset != 0.0:
                # Replica of ones digit (period = base) with fixed offset.
                angle = TWOPI * v / self.base + self.ones_replica_offset
                pairs.append(_angle_to_pair(angle))
            if self.has_order_hint:
                angle = TWOPI * v / self.order_period
                pairs.append(_angle_to_pair(angle))
        # Stack on axis -2: (..., n_pairs, 2)
        return np.stack(pairs, axis=-2).astype(np.float32)

    def rotate_plus_one(self, pairs: np.ndarray) -> np.ndarray:
        """Apply +1 rotation to every component."""
        deltas = np.asarray([TWOPI / p for p in self.periods], dtype=np.float32)
        # pairs: (batch, n_pairs, 2); deltas: (n_pairs,)
        c = np.cos(deltas).astype(np.float32)
        s = np.sin(deltas).astype(np.float32)
        x = pairs[..., 0]
        y = pairs[..., 1]
        # broadcast deltas over batch
        shape = [1] * (x.ndim - 1) + [len(deltas)]
        c = c.reshape(shape)
        s = s.reshape(shape)
        out = np.stack([x * c - y * s, x * s + y * c], axis=-1)
        return out.astype(np.float32)

    def cleanup(self, pairs: np.ndarray) -> np.ndarray:
        """Hand-written cleanup: independent residue snap, conditioned digit snap."""
        if self.kind == "residue":
            return self._cleanup_residue(pairs)
        return self._cleanup_digit(pairs)

    def _cleanup_residue(self, pairs: np.ndarray) -> np.ndarray:
        all_mods = self.moduli + self.check_moduli
        out = np.empty_like(pairs)
        for i, m in enumerate(all_mods):
            out[..., i, :] = _snap_independent(pairs[..., i, :], m)
        return out

    def _cleanup_digit(self, pairs: np.ndarray) -> np.ndarray:
        """Conditioned snap: decode lower digits, remove offset, snap, restore."""
        out = np.empty_like(pairs)
        base = self.base
        # Pair index 0 = ones (fastest)
        ones_pair = pairs[..., 0, :]
        ones_snapped = _snap_independent(ones_pair, base)
        out[..., 0, :] = ones_snapped
        d_lower = self._digit_from_pair(ones_snapped, base)  # 0..base-1

        # Optional ones replica: independent snap (same alphabet)
        pair_idx = 1
        digit_pair_count = len(self.digit_periods)
        # We already wrote pair 0. Remaining digit periods start at index 1.
        offset_so_far = d_lower.astype(np.float64)  # contribution to slower hands
        power = 1  # base^0 consumed

        for level, period in enumerate(self.digit_periods):
            if level == 0:
                continue  # ones already done
            # Condition: remove lower-digit offset from this hand.
            # true angle = 2π x / period; lower contribution = 2π * (x mod base^level) / period
            # After removing, snap to `base` bins of width 2π/base, then add offset back.
            raw_angle = _pair_to_angle(pairs[..., level, :])
            lower_mod = offset_so_far  # x mod base^level
            remove = TWOPI * lower_mod / period
            conditioned = _wrap_to_pi(raw_angle - remove)
            step = TWOPI / base
            idx = np.rint(conditioned / step) % base
            snapped_cond = idx * step
            restored = snapped_cond + remove
            out[..., level, :] = _angle_to_pair(restored)
            # Update running lower digits: offset_so_far += digit * base^level
            power = base**level
            offset_so_far = offset_so_far + idx.astype(np.float64) * power
            pair_idx = level + 1

        # Replica of ones (if present): sits after digit pairs
        next_i = digit_pair_count
        if self.ones_replica_offset != 0.0:
            # Independent snap in the offset frame: subtract offset, snap, restore.
            raw = _pair_to_angle(pairs[..., next_i, :])
            conditioned = _wrap_to_pi(raw - self.ones_replica_offset)
            step = TWOPI / base
            idx = np.rint(conditioned / step) % base
            restored = idx * step + self.ones_replica_offset
            out[..., next_i, :] = _angle_to_pair(restored)
            next_i += 1

        if self.has_order_hint:
            # Snap to nearest of RANGE_N half-turn levels (period 2N).
            out[..., next_i, :] = _snap_independent(pairs[..., next_i, :], int(self.order_period))
        return out

    @staticmethod
    def _digit_from_pair(pair: np.ndarray, base: int) -> np.ndarray:
        angle = _pair_to_angle(pair)
        step = TWOPI / base
        return (np.rint(angle / step) % base).astype(np.int64)

    def decode(self, pairs: np.ndarray, overflow_policy: str = "trap") -> list[DecodeResult]:
        """Decode a batch of phase states to DecodeResult list (one per batch row)."""
        if pairs.ndim == 2:
            pairs = pairs[None, ...]
        if self.kind == "residue":
            return self._decode_residue(pairs, overflow_policy)
        return self._decode_digit(pairs, overflow_policy)

    def decode_one(self, pairs: np.ndarray, overflow_policy: str = "trap") -> DecodeResult:
        return self.decode(pairs, overflow_policy)[0]

    def _decode_residue(self, pairs: np.ndarray, overflow_policy: str) -> list[DecodeResult]:
        primary = self.moduli
        n_primary = len(primary)
        # Snap residues from current pairs (decode-time hard snap).
        residues = []
        all_mods = primary + self.check_moduli
        for i, m in enumerate(all_mods):
            angle = _pair_to_angle(pairs[..., i, :])
            step = TWOPI / m
            r = np.rint(angle / step) % m
            residues.append(r.astype(np.int64))
        res_arr = np.stack(residues, axis=-1)  # (batch, n_mods)
        primary_res = res_arr[..., :n_primary]
        values = _crt_moduli(primary_res, primary)  # 0..product-1

        results: list[DecodeResult] = []
        product = int(np.prod(primary))
        for b in range(values.shape[0]):
            v = int(values[b])
            fallback = False
            overflow = False
            # Check moduli validation
            for j, cm in enumerate(self.check_moduli):
                expected = v % cm
                got = int(res_arr[b, n_primary + j])
                if expected != got:
                    fallback = True
                    break
            # Also verify primary residues reconstruct consistently within range
            # when no check modulus: values in 0..product-1; declared range is
            # 0..RANGE_N-1. Value == product is impossible after % product.
            if not fallback and v >= RANGE_N:
                if overflow_policy == "trap":
                    results.append(
                        DecodeResult(value=None, overflow=True, trap_source="phase")
                    )
                    continue
                # wrap at declared modulus RANGE_N
                v = v % RANGE_N
            if fallback:
                results.append(DecodeResult(value=None, fallback=True))
            else:
                results.append(DecodeResult(value=v, overflow=overflow))
        return results

    def _decode_digit(self, pairs: np.ndarray, overflow_policy: str) -> list[DecodeResult]:
        base = self.base
        batch = pairs.shape[0]
        # Fine-to-coarse conditioned decode
        digits = []
        ones = self._digit_from_pair(pairs[..., 0, :], base)
        digits.append(ones)
        offset = ones.astype(np.float64)
        ambiguous = np.zeros(batch, dtype=bool)

        # Replica disagreement → fallback signal
        replica_idx = None
        order_idx = None
        idx = 1
        for level, period in enumerate(self.digit_periods):
            if level == 0:
                continue
            raw_angle = _pair_to_angle(pairs[..., level, :])
            remove = TWOPI * offset / period
            conditioned = _wrap_to_pi(raw_angle - remove)
            step = TWOPI / base
            # Ambiguity: near a sector boundary
            dist = np.abs(conditioned / step - np.rint(conditioned / step))
            ambiguous |= dist > 0.45  # near half-bin is ambiguous; keep loose
            d = (np.rint(conditioned / step) % base).astype(np.int64)
            digits.append(d)
            offset = offset + d.astype(np.float64) * (base**level)
            idx = level + 1

        next_i = len(self.digit_periods)
        if self.ones_replica_offset != 0.0:
            replica_idx = next_i
            raw = _pair_to_angle(pairs[..., next_i, :])
            conditioned = _wrap_to_pi(raw - self.ones_replica_offset)
            step = TWOPI / base
            d_rep = (np.rint(conditioned / step) % base).astype(np.int64)
            ambiguous |= d_rep != ones
            next_i += 1
        if self.has_order_hint:
            order_idx = next_i

        values = np.zeros(batch, dtype=np.int64)
        for level, d in enumerate(digits):
            values += d * (base**level)

        results: list[DecodeResult] = []
        for b in range(batch):
            v = int(values[b])
            if ambiguous[b]:
                results.append(DecodeResult(value=None, fallback=True, ambiguous=True))
                continue
            overflow = False
            if self.has_order_hint:
                # Half-turn order hint: in-range angles in [0, pi). Past that → overflow.
                oangle = float(_pair_to_angle(pairs[b, order_idx, :]))
                # Map to [0, 2pi)
                o_pos = oangle if oangle >= 0 else oangle + TWOPI
                # Expected for v: pi * v / RANGE_N, in [0, pi)
                if o_pos >= np.pi + (np.pi / RANGE_N) * 0.5:
                    overflow = True
                else:
                    # Nearest level on half-turn
                    step = TWOPI / self.order_period  # = pi / RANGE_N
                    nearest = int(np.rint(o_pos / step)) % int(self.order_period)
                    # order_period = 2N levels around full circle; in-range uses 0..N-1
                    if nearest >= RANGE_N:
                        overflow = True
            if overflow:
                if overflow_policy == "trap":
                    results.append(
                        DecodeResult(value=None, overflow=True, trap_source="phase")
                    )
                    continue
                v = v % RANGE_N
            if overflow_policy == "wrap":
                v = v % RANGE_N
            # Under trap, a pure digit code that has wrapped aliases into range.
            # Overflow is not visible from digits alone; callers handling 999+1
            # must supply previous context (see decide_overflow_step).
            results.append(
                DecodeResult(
                    value=v % (base ** len(self.digit_periods)),
                    overflow=False,
                )
            )
        return results

    def compare_lt(self, pairs_a: np.ndarray, pairs_b: np.ndarray) -> tuple[str, bool]:
        """Compare a < b using this layout's rule, before the next snap.

        Returns (decision, used_fallback) where decision is 'lt'|'ge'|'fallback'.
        """
        if pairs_a.ndim == 2:
            pairs_a = pairs_a[None, ...]
            pairs_b = pairs_b[None, ...]

        if self.has_order_hint:
            # Half-turn hint with certified intervals: use only when disjoint.
            order_i = self.n_pairs - 1
            aa = float(_pair_to_angle(pairs_a[0, order_i]))
            bb = float(_pair_to_angle(pairs_b[0, order_i]))
            # Map to [0, 2pi)
            if aa < 0:
                aa += TWOPI
            if bb < 0:
                bb += TWOPI
            step = TWOPI / self.order_period
            # Quantization / storage uncertainty ~ half an int8 step in angle.
            # Certified interval: angle ± margin. For int8 collisions the intervals
            # overlap; then fall back to decoded integers.
            margin = step * 0.5
            a_lo, a_hi = aa - margin, aa + margin
            b_lo, b_hi = bb - margin, bb + margin
            # Only trust the hint inside the in-range half-turn [0, pi).
            if a_hi < b_lo and a_hi < np.pi and b_hi <= np.pi + margin:
                return "lt", False
            if b_hi < a_lo and b_hi < np.pi and a_hi <= np.pi + margin:
                return "ge", False
            # Overlap or unreliable → decode fallback

        da = self.decode_one(pairs_a[0], overflow_policy="trap")
        db = self.decode_one(pairs_b[0], overflow_policy="trap")
        if da.fallback or db.fallback or da.value is None or db.value is None:
            return "fallback", True
        if da.value < db.value:
            return "lt", False
        return "ge", False


def _make_residue(name: str, moduli: tuple[int, ...], check: tuple[int, ...] = ()) -> Layout:
    periods = tuple(float(m) for m in moduli + check)
    return Layout(
        name=name,
        kind="residue",
        n_pairs=len(periods),
        periods=periods,
        moduli=moduli,
        check_moduli=check,
    )


def _make_digit(
    name: str,
    *,
    replica: bool = False,
    order: bool = False,
) -> Layout:
    digit_periods = (10, 100, 1000)
    periods: list[float] = [float(p) for p in digit_periods]
    offset = 0.0
    if replica:
        offset = TWOPI / 2.0  # 180° for C=2 replica of ones
        periods.append(10.0)
    order_period = 0.0
    if order:
        order_period = float(2 * RANGE_N)
        periods.append(order_period)
    return Layout(
        name=name,
        kind="digit",
        n_pairs=len(periods),
        periods=tuple(periods),
        base=10,
        digit_periods=digit_periods,
        ones_replica_offset=offset,
        has_order_hint=order,
        order_period=order_period,
    )


LAYOUTS: dict[str, Layout] = {
    "residue_7_11_13_17": _make_residue("residue_7_11_13_17", (7, 11, 13), (17,)),
    "digit_ones_replica": _make_digit("digit_ones_replica", replica=True),
    "digit_order_hint": _make_digit("digit_order_hint", order=True),
    "residue_7_11_13": _make_residue("residue_7_11_13", (7, 11, 13)),
    "digit_base10": _make_digit("digit_base10"),
}


def decide_overflow_step(
    layout: Layout,
    value: int,
    precision: str,
    overflow_policy: str,
    store_fn,
) -> DecodeResult:
    """Encode value, rotate +1 once (store), decode under overflow policy.

    Residue layouts can surface 999+1 as CRT value 1000 (out of range). Digit
    layouts alias 1000 to 0; under trap the step must report overflow rather
    than return the aliased 0 (proposal: never alias 0). Wrap uses modulus
    RANGE_N.
    """
    pairs = layout.encode(np.asarray([value], dtype=np.int64))
    pairs = store_fn(pairs, precision)
    after = layout.rotate_plus_one(pairs)
    after = store_fn(after, precision)
    decoded = layout.decode_one(after[0], overflow_policy=overflow_policy)
    next_exact = value + 1

    if overflow_policy == "wrap":
        expected = next_exact % RANGE_N
        if decoded.fallback:
            return decoded
        if decoded.overflow:
            return DecodeResult(value=expected, overflow=False)
        if decoded.value is None:
            return DecodeResult(value=expected)
        return DecodeResult(value=int(decoded.value) % RANGE_N)

    # trap
    if next_exact >= RANGE_N:
        if decoded.overflow:
            # Prefer an explicit phase tag when decode already trapped.
            src = decoded.trap_source or "phase"
            return DecodeResult(value=None, overflow=True, trap_source=src)
        if (
            layout.kind == "residue"
            and decoded.value is not None
            and decoded.value >= RANGE_N
        ):
            return DecodeResult(value=None, overflow=True, trap_source="phase")
        # Digit codes (and aliased residues) are indistinguishable from an
        # in-range wrap in phase space; the exact host range check traps.
        return DecodeResult(value=None, overflow=True, trap_source="host")
    return decoded
