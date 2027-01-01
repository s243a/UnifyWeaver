# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The test's interval and rule, and a simulation of how often they are right.

One number per kind of sentence and set of people. The mean's variance is the variance
of the kinds' means over the number of kinds, plus the same for the sets of people, and
the 95% interval uses Student's t with (kinds - 1) degrees of freedom.

    python3 examples/sentence_shape_transfer/interval.py [OUT.json]
"""

from __future__ import annotations

import json
import sys
from math import sqrt

import numpy as np

T975 = {3: 3.18245, 4: 2.77645, 5: 2.57058, 6: 2.44691, 7: 2.36462}      # Student's t, by degrees of freedom


def interval(x):
    """x: (kinds, sets of people) -> mean, low, high."""
    x = np.asarray(x, dtype=float)
    k, p = x.shape
    if k - 1 not in T975 or p < 2 or not np.isfinite(x).all():
        raise ValueError(f"no interval for {k} kinds and {p} sets")
    half = T975[k - 1] * sqrt(x.mean(1).var(ddof=1) / k + x.mean(0).var(ddof=1) / p)
    return float(x.mean()), float(x.mean() - half), float(x.mean() + half)


def crossed_bootstrap(x, draws=10000, seed=0):
    """Kinds and sets of people drawn again, both with replacement. Reported, not decisive."""
    x, g = np.asarray(x, dtype=float), np.random.default_rng(seed)
    k, p = x.shape
    wk = g.multinomial(k, np.full(k, 1 / k), draws) / k
    wp = g.multinomial(p, np.full(p, 1 / p), draws) / p
    return tuple(float(q) for q in np.percentile(np.einsum("dk,kp,dp->d", wk, x, wp), [2.5, 97.5]))


def holds(gain, high):
    """The fixed rule: the gain above 0 and the high layers above one half, each by its interval."""
    return interval(gain)[1] > 0 and interval(high)[1] > 0.5


def kinds_of(shape, g, size):
    """Deviations of the kinds with mean 0 and SD 1."""
    if shape == "normal":
        return g.normal(size=size)
    if shape == "skewed":                     # most kinds a little low, a few far up
        return g.exponential(size=size) - 1
    if shape == "two sorts":                  # a kind either does it or doesn't
        return g.choice([-1.0, 1.0], size=size)
    raise ValueError(shape)


def simulate(kinds, sets, gain, sd, shape="normal", high=None, sd_sets=0.05, sd_both=0.10, runs=4000, seed=0):
    """-> shares of runs: the interval covers the truth, part 1 holds, both hold, and the bootstrap covers."""
    g = np.random.default_rng(seed)
    got = np.zeros(4)
    for _ in range(runs):
        def draw(mean):
            return mean + sd * kinds_of(shape, g, (kinds, 1)) + sd_sets * g.normal(size=(1, sets)) + sd_both * g.normal(size=(kinds, sets))
        x = draw(gain)
        _, lo, hi = interval(x)
        b = crossed_bootstrap(x, 300, int(g.integers(1 << 31)))
        got += lo <= gain <= hi, lo > 0, lo > 0 and (high is None or interval(draw(high))[1] > 0.5), b[0] <= gain <= b[1]
    return dict(zip(("covers", "part 1", "both parts", "bootstrap covers"), (round(float(v / runs), 3) for v in got)))


def study(runs=4000):
    out = {}
    for shape in ("normal", "skewed", "two sorts"):
        for sd in (0.05, 0.25):
            out[f"no gain, {shape}, SD {sd}"] = simulate(6, 24, 0.0, sd, shape, runs=runs)
    out["no gain, people and kinds interact strongly"] = simulate(6, 24, 0.0, 0.15, sd_both=0.30, runs=runs)
    out["no spread between kinds at all"] = simulate(6, 24, 0.0, 0.0, runs=runs)
    out["a gain of 0.25, but only up to one half"] = simulate(6, 24, 0.25, 0.15, high=0.5, runs=runs)
    for kinds in (6, 8):
        for gain, sd in ((0.2, 0.15), (0.2, 0.25), (0.4, 0.25)):
            out[f"{kinds} kinds, gain {gain}, SD {sd}, high 0.85"] = simulate(kinds, 24, gain, sd, high=0.85, runs=runs)
    return out


def main(args):
    got = study()
    for k, v in got.items():
        print(f"{k:48s}", v)
    if args:
        with open(args[0], "w", encoding="utf-8") as fh:
            json.dump(got, fh, indent=1)
            fh.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
