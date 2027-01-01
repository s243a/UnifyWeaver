# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The test's interval and rule, and a simulation of how often they are right.

One number per kind of sentence and set of people. The mean's variance is the variance
of the kinds' means over the number of kinds, plus the same for the sets of people, and
the 95% interval uses Student's t with (kinds - 1) degrees of freedom.

The rule is for the panel of kinds at hand. It is no 95% test for all kinds of sentence:
where a few kinds do far worse than the rest, five or six kinds often miss them (see study()).
The intervals are nominal 95% t intervals.

    python3 examples/sentence_shape_transfer/interval.py [OUT.json]             # five kinds, results/interval_v2.json
    python3 examples/sentence_shape_transfer/interval.py OUT.json 6 8            # the first plan's six, interval_v1.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

T975 = {3: 3.18245, 4: 2.77645, 5: 2.57058, 6: 2.44691, 7: 2.36462}      # Student's t, by degrees of freedom
GAIN = 0.10                                                              # the smallest mean gain that counts
SETS, ASKED = 24, 16                                                     # sets of people, and questions behind each number


def interval(x):
    """x: (..., kinds, sets of people) -> mean, low, high."""
    x = np.asarray(x, dtype=float)
    k, p = x.shape[-2:]
    if k - 1 not in T975 or p < 2 or not np.isfinite(x).all():
        raise ValueError(f"no interval for {k} kinds and {p} sets")
    mean = x.mean((-2, -1))
    half = T975[k - 1] * np.sqrt(x.mean(-1).var(-1, ddof=1) / k + x.mean(-2).var(-1, ddof=1) / p)
    return mean, mean - half, mean + half


def parts(low, high):
    """The fixed rule's two parts, from the share right at the low and at the high layers."""
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    gain, above, _ = interval(high - low)
    return (above > 0) & (gain >= GAIN), interval(high)[1] > 0.5


def crossed_bootstrap(x, draws=10000, seed=0):
    """Kinds and sets of people drawn again, both with replacement. Reported, not decisive."""
    x, g = np.asarray(x, dtype=float), np.random.default_rng(seed)
    k, p = x.shape
    wk = g.multinomial(k, np.full(k, 1 / k), draws) / k
    wp = g.multinomial(p, np.full(p, 1 / p), draws) / p
    return tuple(float(q) for q in np.percentile(np.einsum("dk,kp,dp->d", wk, x, wp), [2.5, 97.5]))


# ---- made-up gains: normal noise, and kinds that differ in one of five ways ----

SPREAD = {"normal": lambda g, n: g.normal(size=n),
          "a few kinds far above": lambda g, n: g.exponential(size=n) - 1,
          "a few kinds far below": lambda g, n: 1 - g.exponential(size=n),
          "two sorts": lambda g, n: g.choice([-1.0, 1.0], size=n),
          "one kind in ten far below": lambda g, n: np.where(g.random(n) < 0.1, -3.0, 1 / 3)}


def gains(kinds, mean, sd, spread, runs=20000, sd_sets=0.05, sd_both=0.10, seed=0):
    """The interval alone: how often it covers the truth, and how often a true mean of 0 is called a gain."""
    g = np.random.default_rng(seed)
    x = mean + sd * SPREAD[spread](g, (runs, kinds, 1)) + sd_sets * g.normal(size=(runs, 1, SETS)) + sd_both * g.normal(size=(runs, kinds, SETS))
    m, lo, hi = interval(x)
    share = lambda v: round(float(np.mean(v)), 3)  # noqa: E731
    return {"covers": share((lo <= mean) & (mean <= hi)), "above 0": share(lo > 0), "and at least 0.10": share((lo > 0) & (m >= GAIN))}


# ---- made-up shares right: between 0 and 1, low and high layers drawn together ----

def _sigmoid(v):
    return 1 / (1 + np.exp(-v))


def _centre(mean, sd):
    """The middle of a normal spread on the log-odds scale that gives this mean share."""
    z = np.linspace(-6, 6, 4001)
    w = np.exp(-z * z / 2)
    w /= w.sum()
    lo, hi = -40.0, 40.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (w * _sigmoid(mid + sd * z)).sum() < mean else (lo, mid)
    return lo


def shares(kinds, low, high, sd_low, sd_high, together, runs=10000, sd_sets=0.3, seed=0):
    """Both parts on shares right. `together` is how alike a kind's low and high layers are."""
    g = np.random.default_rng(seed)
    z, people = g.normal(size=(runs, kinds, 1)), sd_sets * g.normal(size=(runs, 1, SETS))

    def draw(mean, sd):
        own = sd * (together * z + np.sqrt(1 - together ** 2) * g.normal(size=(runs, kinds, 1)))
        return g.binomial(ASKED, _sigmoid(_centre(mean, np.hypot(sd, sd_sets)) + own + people), size=(runs, kinds, SETS)) / ASKED
    one, two = parts(draw(low, sd_low), draw(high, sd_high))
    return {"part 1": round(float(one.mean()), 3), "part 2": round(float(two.mean()), 3), "both": round(float((one & two).mean()), 3)}


NO_GAIN = {"both 0.75": (.75, .75, 1.5, 1.5), "both 0.90": (.9, .9, 1.5, 1.5), "both 0.75, low layers much more uneven": (.75, .75, 3, .3),
           "both 0.75, high layers much more uneven": (.75, .75, .3, 3), "both 0.90, high layers much more uneven": (.9, .9, .3, 3)}
NOT_ABOVE = {"0.25 to 0.50": (.25, .5, 1.5, 1.5), "0.10 to 0.50, high very uneven": (.1, .5, 1, 3), "0.30 to 0.50, even": (.3, .5, .5, .5)}
TRUE = {"0.60 to 0.80": (.6, .8, 1, 1), "0.55 to 0.90": (.55, .9, 1.5, 1.5), "0.60 to 0.95": (.6, .95, 2, 1)}


def study(kinds=6, beside=8):
    """Everything for `kinds` kinds, and real effects once more for `beside` kinds."""
    out = {"interval, no true gain": {}, "interval, a true gain of 0.20": {}, "rule": {}}
    for name, mean in (("interval, no true gain", 0.0), ("interval, a true gain of 0.20", 0.2)):
        for spread in SPREAD:
            for sd in (0.05, 0.15, 0.25):
                out[name][f"{spread}, SD {sd}"] = gains(kinds, mean, sd, spread)
    for name, cases in (("no gain", NO_GAIN), ("high layers only at one half", NOT_ABOVE), ("both true", TRUE)):
        for k, v in cases.items():
            for together in (0.0, 0.8):
                out["rule"][f"{name}: {k}, alike {together}"] = shares(kinds, *v, together)
            if name == "both true":
                out["rule"][f"{name}: {k}, alike 0.8, {beside} kinds"] = shares(beside, *v, 0.8)
    return out


def main(args):
    got = study(*map(int, args[1:] or (5, 6)))
    for part, rows in got.items():
        print(f"\n{part}")
        for k, v in rows.items():
            print(f"  {k:66s}", v)
    if args:
        with open(args[0], "w", encoding="utf-8", newline="\n") as fh:
            json.dump(got, fh, indent=1)
            fh.write("\n")


if __name__ == "__main__":
    main(sys.argv[1:])
