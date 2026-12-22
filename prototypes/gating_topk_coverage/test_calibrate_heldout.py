#!/usr/bin/env python3
"""Tests for calibrate_heldout.py on a made-up export (no model weights, no real data)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import calibrate_heldout as ch  # noqa: E402
import topk_coverage as tc  # noqa: E402
from test_topk_coverage import RDF, page, tree, write_fixture  # noqa: E402

WORDS = ["optics", "lenses", "bread", "baking", "physics", "garden", "roses", "jazz",
         "piano", "chess", "openings", "rust", "compiler", "prolog", "logic"]


def big_fixture(tmp_path, n_folders=12, n_pages=240, seed=7):
    rng = random.Random(seed)
    body = []
    topics = []
    for f in range(n_folders):
        words = rng.sample(WORDS, 2)
        topics.append(words)
        body.append(tree(f"t:{f}", " ".join(words)))
    for i in range(n_pages):
        f = rng.randrange(n_folders)
        words = topics[f] + rng.sample(WORDS, 2)
        url = f"https://example.org/{i % 200}"  # 40 URLs filed twice
        body.append(page(i, " ".join(words), f"t:{f}", url))
    p = tmp_path / "big.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    return p


def test_mass_above_matches_numeric_integration():
    for hits, n in [(0, 0), (3, 4), (40, 50), (75, 100), (90, 100), (5, 30)]:
        xs = np.linspace(0, 1, 200001)
        dens = xs**hits * (1 - xs)**(n - hits)
        dens /= np.trapezoid(dens, xs) if hasattr(np, "trapezoid") else np.trapz(dens, xs)
        tail = xs > ch.CUTOFF
        integ = np.trapezoid(dens[tail], xs[tail]) if hasattr(np, "trapezoid") \
            else np.trapz(dens[tail], xs[tail])
        assert abs(ch.mass_above(hits, n) - integ) < 1e-3


def test_soft_verdict_thresholds():
    assert ch.soft_verdict(0, 0)[0] == "unknown"
    assert ch.soft_verdict(90, 100)[0] == "likely"
    assert ch.soft_verdict(76, 100)[0] == "unknown"
    assert ch.soft_verdict(5, 100)[0] == "unlikely"


def test_split_keeps_every_copy_of_a_url_together(tmp_path):
    folders, bookmarks, _, _ = tc.parse_export(str(big_fixture(tmp_path)))
    titled = [b for b in bookmarks if b[0].strip()]
    for seed in range(5):
        held = ch.split_groups(titled, seed, 0.3)
        side: dict[str, set] = {}
        for (_, _, u), h in zip(titled, held):
            side.setdefault(u, set()).add(bool(h))
        assert all(len(s) == 1 for s in side.values())
        assert 0 < held.sum() < len(titled)
    assert not ch.split_groups(titled, 0, 0.0).any()


def test_weights_zero_and_half_reproduce_folder_reps(tmp_path):
    """With nothing held out, w = 0 is the title ranker and w = 0.5 is
    title_plus_cloud_mask_url from topk_coverage.measure_folder_reps."""
    folders, bookmarks, _, audit = tc.parse_export(str(big_fixture(tmp_path)))
    _, ranks = tc.measure_folder_reps(folders, bookmarks, "fake:64",
                                      url_counts=audit["_url_counts"], return_ranks=True)
    f_ids = sorted(folders)
    f_index = {f: i for i, f in enumerate(f_ids)}
    titled = [b for b in bookmarks if b[0].strip()]
    true_idx = np.array([f_index[f] for _, f, _ in titled])
    enc, _ = tc.load_encoder("fake:64")
    P = enc(["passage: " + folders[f] for f in f_ids], 256)
    Q = enc(["query: " + t for t, _, _ in titled], 256)
    D = enc(["passage: " + t for t, _, _ in titled], 256)
    held = np.zeros(len(titled), dtype=bool)
    # run_split's masking, reached through score_queries directly
    by_url: dict[str, list[int]] = {}
    for i, (_, _, u) in enumerate(titled):
        by_url.setdefault(u, []).append(i)

    def mask(i):
        drop: dict[int, tuple] = {}
        for q in by_url[titled[i][2]]:
            f = int(true_idx[q])
            v, c = drop.get(f, (0.0, 0))
            drop[f] = (v + D[q].astype(np.float64), c + 1)
        return [(f, v, c) for f, (v, c) in drop.items()]

    r, _, _ = ch.score_queries(Q, P, D, true_idx, ~held, np.arange(len(titled)), mask)
    assert np.array_equal(r[:, ch.WEIGHTS.index(0.0)], ranks["title"]["exact"])
    assert np.array_equal(r[:, ch.WEIGHTS.index(0.5)], ranks["title_plus_cloud_mask_url"]["exact"])


def test_heldout_bookmarks_never_enter_a_cloud(tmp_path):
    # one folder holds a single bookmark: if that bookmark is held out, its
    # folder has no training cloud, so the score falls back to the title
    body = [tree("t:a", "garden roses"), tree("t:b", "jazz piano"),
            page(1, "garden roses pruning", "t:a"),
            page(2, "jazz piano chords", "t:b"), page(3, "jazz piano scales", "t:b")]
    p = tmp_path / "tiny.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    folders, bookmarks, _, _ = tc.parse_export(str(p))
    titled = [b for b in bookmarks if b[0].strip()]
    f_ids = sorted(folders)
    true_idx = np.array([f_ids.index(f) for _, f, _ in titled])
    enc, _ = tc.load_encoder("fake:64")
    P = enc(["passage: " + folders[f] for f in f_ids], 8)
    Q = enc(["query: " + t for t, _, _ in titled], 8)
    D = enc(["passage: " + t for t, _, _ in titled], 8)
    held = np.array([True, False, False])
    out = ch.run_split(Q, P, D, true_idx, titled, held, 1, 2, (1,))
    assert out["heldout_placements"] == 1
    assert out["heldout_queries_whose_folder_has_no_training_cloud"] == 1
    assert out["train_placements"] == 2


def test_report_is_counts_only(tmp_path, capsys):
    p = big_fixture(tmp_path)
    ch.main([str(p), "--model", "fake:64", "--seed", "0", "--seed", "1",
             "--out", str(tmp_path / "o.json")])
    text = (tmp_path / "o.json").read_text()
    rep = json.loads(text)
    for w in WORDS + ["example.org", "t:0", "http"]:
        assert w not in text
    res = rep["results"][0]
    assert len(res["splits"]) == 2
    s = res["splits"][0]
    assert s["train_placements"] + s["heldout_placements"] == res["placements"] == 240
    assert set(s["reps"]) == {"title", "cloud", "tuned"}
    for rep_ in s["reps"].values():
        for cal in rep_["calibration"]:
            assert sum(b["fit_n"] for b in cal["bands"]) == s["train_placements"]
            assert sum(b["heldout_n"] for b in cal["bands"]) == s["heldout_placements"]


def test_small_fixture_runs(tmp_path):
    folders, bookmarks, _, _ = tc.parse_export(str(write_fixture(tmp_path)))
    r = ch.measure_heldout(folders, bookmarks, "fake:64", seeds=(0,), test_frac=0.5, bins=2)
    assert r["untitled_placements_skipped"] == 1


def test_summary_pools_likely_claims(tmp_path):
    p = big_fixture(tmp_path)
    ch.main([str(p), "--model", "fake:64", "--seed", "0", "--seed", "1", "--bins", "4",
             "--out", str(tmp_path / "o.json")])
    rep = json.loads((tmp_path / "o.json").read_text())
    rows = {(r["rep"], r["k"]): r for r in rep["summary"]["rows"]}
    assert set(rows) == {(m, k) for m in ("title", "cloud", "tuned") for k in (10, 50)}
    for (m, k), r in rows.items():
        checks = holding = not_eval = 0
        for s in rep["results"][0]["splits"]:
            cal = next(c for c in s["reps"][m]["calibration"] if c["k"] == k)
            checks += cal["likely_bands"] - cal["likely_bands_not_evaluated"]
            holding += cal["likely_bands_holding_on_heldout"]
            not_eval += cal["likely_bands_not_evaluated"]
        assert (r["likely_band_checks"], r["band_checks_at_or_above_cutoff"],
                r["likely_bands_not_evaluated"]) == (checks, holding, not_eval)
    # the --summarize path reads a saved report and gives the same rows
    ch.main([str(tmp_path / "o.json"), "--summarize"])


def test_empty_heldout_band_is_not_evaluated():
    # every training placement lands in the top 1 with a high score, so the
    # top band is likely; no held-out placement scores that high
    fit_r = np.ones(40, dtype=np.int64)
    fit_t = np.linspace(0.5, 0.9, 40)
    held_r = np.ones(3, dtype=np.int64)
    held_t = np.array([0.51, 0.52, 0.53])
    cal = ch.calibrate(fit_r, fit_t, held_r, held_t, k=1, bins=2)
    top = cal["bands"][-1]
    assert top["fit_verdict"] == "likely" and top["heldout_n"] == 0
    assert top["claim_holds_on_heldout"] is None
    assert cal["likely_bands_not_evaluated"] == 1
