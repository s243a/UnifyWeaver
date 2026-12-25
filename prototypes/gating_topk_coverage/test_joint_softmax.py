#!/usr/bin/env python3
"""Tests for joint_softmax.py on a made-up export (no model weights, no real data).

Needs numpy and torch (CPU). The e5 block is replaced by a small stand-in
layer over one-token "hidden states", so the training loop, the scorer and
the reporting run without Hub access.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import calibrate_heldout as ch  # noqa: E402
import joint_softmax as js  # noqa: E402
import topk_coverage as tc  # noqa: E402
from test_topk_coverage import RDF, page, ref, tree  # noqa: E402

WORDS = ["optics", "lenses", "bread", "baking", "physics", "garden", "roses", "jazz",
         "piano", "chess", "openings", "rust", "compiler", "prolog", "logic"]


def fixture(tmp_path, n_folders=14, n_pages=300, seed=3):
    rng = random.Random(seed)
    body, topics = [], []
    for f in range(n_folders):
        words = rng.sample(WORDS, 2)
        topics.append(words)
        body.append(tree(f"t:{f:02d}", " ".join(words)))
        if f:                                   # a tree: parent is an earlier folder
            body.append(ref(f"t:{f:02d}", f"t:{rng.randrange(f):02d}"))
    for i in range(n_pages):
        f = rng.randrange(n_folders - 1)        # the last folder gets no bookmarks
        words = topics[f] + rng.sample(WORDS, 2)
        body.append(page(i, " ".join(words), f"t:{f:02d}", f"https://example.org/{i % 230}"))
    p = tmp_path / "joint.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    return p


def load(tmp_path):
    folders, bookmarks, parent, _ = tc.parse_export(str(fixture(tmp_path)))
    f_ids = sorted(folders)
    f_index = {f: i for i, f in enumerate(f_ids)}
    titled = [b for b in bookmarks if b[0].strip()]
    true_idx = np.array([f_index[f] for _, f, _ in titled])
    enc, _ = tc.load_encoder("fake:64")
    P = enc(["passage: " + folders[f] for f in f_ids], 64)
    Q = enc(["query: " + t for t, _, _ in titled], 64)
    D = enc(["passage: " + t for t, _, _ in titled], 64)
    return f_ids, parent, titled, true_idx, P, Q, D


def test_fit_val_heldout_partition_by_url(tmp_path):
    _, _, titled, *_ = load(tmp_path)
    for seed in range(3):
        held = ch.split_groups(titled, seed, 0.2)
        fit, val = js.split_fit_val(titled, held, seed, 0.25)
        assert (fit.astype(int) + val + held == 1).all()
        assert fit.sum() and val.sum() and held.sum()
        side: dict[str, set] = {}
        for i, (_, _, u) in enumerate(titled):
            side.setdefault(u, set()).add((bool(fit[i]), bool(val[i]), bool(held[i])))
        assert all(len(s) == 1 for s in side.values())
        # the outer split is #4560's exactly
        assert (held == ch.split_groups(titled, seed, 0.2)).all()


def test_initial_scorer_reproduces_the_mix(tmp_path):
    """At init the learned scorer ranks exactly like #4560's mix on fit-only
    clouds, for fit queries (own URL group out) and held-out queries."""
    f_ids, parent, titled, true_idx, P, Q, D = load(tmp_path)
    held = ch.split_groups(titled, 0, 0.2)
    fit, val = js.split_fit_val(titled, held, 0, 0.2)
    clouds = js.Clouds(D, true_idx, fit, titled, len(f_ids))
    sc = js.Scorer(P, clouds, js.neighbour_edges(f_ids, parent), "cpu")
    t_true = torch.as_tensor(true_idx)
    for idx, mask in ((np.flatnonzero(fit), clouds.mask_fn()),
                      (np.flatnonzero(held), lambda _i: [])):
        r_np, _, _ = ch.score_queries(Q, P, D, true_idx, fit, idx, mask)
        for w_i in (0, 3, 7, 10):
            beta = js.init_beta(ch.WEIGHTS[w_i], 50.0)
            lg = sc.logits(torch.as_tensor(Q[idx]), idx, beta)
            r_t = js.true_rank_t(lg, t_true[idx]).numpy()
            assert (r_t == r_np[:, w_i]).all(), ch.WEIGHTS[w_i]


def test_url_removal_empties_a_cloud_and_falls_back_to_title():
    # two folders; folder 1 holds one bookmark whose URL is also in folder 0
    titled = [("a", "f0", "u1"), ("b", "f0", "u2"), ("c", "f1", "u1")]
    true_idx = np.array([0, 0, 1])
    D = np.eye(3, 4, dtype=np.float32)
    fit = np.array([True, True, True])
    clouds = js.Clouds(D, true_idx, fit, titled, 2)
    P = np.array([[0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.float32)
    sc = js.Scorer(P, clouds, (np.array([0, 1]), np.array([1, 0])), "cpu")
    q = torch.tensor([[0.0, 0.0, 0.6, 0.8]])
    feats = sc.features(q, np.array([0]))[0]       # query row 0: URL u1 out of both folders
    t, c, h, nb_c, nb_t, ln = feats.T
    assert h.tolist() == [1.0, 0.0]                # folder 1's only bookmark was u1
    assert c[1] == t[1]                            # empty cloud: c falls back to t
    assert ln.tolist() == [pytest.approx(np.log(2)), 0.0]
    # folder 0's neighbour (folder 1) has no cloud: nb_c is folder 0's own c
    assert nb_c[0] == c[0]
    # folder 1's neighbour folder 0 still has a cloud (bookmark b)
    assert nb_c[1] == c[0]
    assert nb_t.tolist() == [t[1], t[0]]


def test_neighbour_max_ignores_missing_and_isolated_keeps_own():
    sc = js.Scorer.__new__(js.Scorer)
    sc.torch, sc.nf = torch, 4
    sc.src = torch.tensor([0, 1, 1, 2])            # 0-1 and 1-2; folder 3 isolated
    sc.dst = torch.tensor([1, 0, 2, 1])
    vals = torch.tensor([[-0.5, -0.2, 0.3, 0.9]], dtype=torch.float64)
    ok = torch.tensor([[True, True, False, True]])
    out = sc._nb_max(vals, ok, vals)[0].tolist()
    # folder 1's neighbours are 0 (ok, -0.5) and 2 (missing): -0.5, not 0 or 0.3
    assert out == [-0.2, -0.5, -0.2, 0.9]


def test_paired_diff_resamples_whole_groups():
    a = np.array([1, 1, 0, 1, 0, 1], dtype=bool)
    b = np.array([0, 1, 0, 0, 0, 1], dtype=bool)
    g = np.array([0, 0, 1, 2, 2, 3])
    d = js.paired_diff(a, b, g, n_boot=500)
    assert d["mean"] == pytest.approx(2 / 6, abs=1e-5)
    assert d["url_groups"] == 4 and d["placements"] == 6
    assert d["ci95"][0] <= d["mean"] <= d["ci95"][1]


class _Layer(torch.nn.Module):
    """Stand-in for an e5 block: a linear map initialised at the identity."""

    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, d)
        with torch.no_grad():
            self.lin.weight.copy_(torch.eye(d))
            self.lin.bias.zero_()

    def forward(self, hidden, attention_mask=None):
        return (self.lin(hidden),)


def _args(**kw):
    a = dict(test_frac=0.2, val_frac=0.2, historical=True, epochs=3, patience=6,
             batch=32, micro_batch=8, eval_batch=16, lr_encoder=1e-3, lr_beta=0.05,
             weight_decay=0.0, inv_temp=50.0, train_seed=1, empty_cache=False, smoke=0)
    a.update(kw)
    return argparse.Namespace(**a)


def test_arms_run_end_to_end_counts_only(tmp_path):
    f_ids, parent, titled, true_idx, P, Q, D = load(tmp_path)
    cache = js.TokenCache(torch.as_tensor(Q), np.arange(len(Q) + 1))
    tower0 = js.make_query_tower([_Layer(Q.shape[1])])
    run = js.Run(_args(), titled, true_idx, P, D, Q, js.neighbour_edges(f_ids, parent), 0,
                 cache, tower0)
    split = run.baselines()
    assert "A0_historical" in split and "A0m_tuned_hit50" in split
    ranks = {k: run.a0m[int(k[-2:])][1] for k in ("A0m_tuned_hit50", "A0m_tuned_hit10")}
    split["A1"], ranks["A1"] = run.learned(False, "cpu")
    split["A2"], ranks["A2"] = run.learned(True, "cpu")
    # the cached path at init is the frozen query vector, so A1/A2 start at A0m
    assert split["A1"]["init_val_rank_mismatches_vs_A0m10"] == 0
    assert split["A2"]["init_val_rank_mismatches_vs_A0m10"] == 0
    assert split["A1"]["block_changed_in_training"] is False
    assert split["A1"]["block_changed_in_selected_state"] is False
    assert split["A1"]["block_param_change_norm"] == 0
    # A2's block trains; the selected state may still be epoch 0 on this tiny fixture
    assert split["A2"]["block_changed_in_training"] is True
    assert split["A2"]["block_changed_in_selected_state"] == (split["A2"]["best_epoch"] > 0)
    split["paired"] = run.paired(ranks)
    assert set(split["paired"]) >= {"A2-A1@10", "A1-A0m_tuned_hit50@10", "A2-A0m_tuned_hit10@10"}
    n_ho = int(run.held.sum())
    for arm in ("A1", "A2"):
        h = split[arm]["heldout"]
        assert h["n"] == n_ho
        hits = [h["hit_at"][str(k)] for k in tc.KS]
        assert hits == sorted(hits) and hits[-1] <= n_ho
        # any home is at least as easy as the exact folder
        assert all(h["any_home_hit_at"][str(k)] >= h["hit_at"][str(k)] for k in tc.KS)
    a0m = split["A0m_tuned_hit50"]["heldout"]
    assert all(a0m["any_home_hit_at"][str(k)] >= a0m["hit_at"][str(k)] for k in tc.KS)
    # counts only: no title, URL or folder id anywhere in the report
    text = json.dumps(split)
    for t, f, u in titled:
        assert u not in text and f not in text
    for w in WORDS:
        assert w not in text


def test_historical_a0_matches_calibrate_heldout(tmp_path):
    f_ids, parent, titled, true_idx, P, Q, D = load(tmp_path)
    run = js.Run(_args(), titled, true_idx, P, D, Q, js.neighbour_edges(f_ids, parent), 1)
    out = run.baselines()
    held = ch.split_groups(titled, 1, 0.2)
    ref_ = ch.run_split(Q, P, D, true_idx, titled, held, 50, 10, (10, 50))
    assert out["A0_historical"]["heldout_hit_at"] == ref_["reps"]["tuned"]["heldout_hit_at"]


def test_smoke_shows_block_moves_only_in_a2(tmp_path):
    f_ids, parent, titled, true_idx, P, Q, D = load(tmp_path)
    cache = js.TokenCache(torch.as_tensor(Q), np.arange(len(Q) + 1))
    tower0 = js.make_query_tower([_Layer(Q.shape[1])])
    run = js.Run(_args(smoke=2), titled, true_idx, P, D, Q,
                 js.neighbour_edges(f_ids, parent), 0, cache, tower0)
    run.baselines()
    a1 = run.learned(False, "cpu")
    a2 = run.learned(True, "cpu")
    assert a1["smoke_steps"] == a2["smoke_steps"] == 2
    assert a1["block_param_change_norm"] == 0.0 and a1["beta_change_norm"] > 0
    assert a2["block_param_change_norm"] > 0 and a2["beta_change_norm"] > 0


def test_parity_check_stops_on_any_difference(tmp_path):
    ref = {"results": [{"model": "m", "splits": [
        {"seed": 0, "tuned_weight": 0.7, "reps": {"tuned": {"heldout_hit_at": {"10": 5}}}}]}]}
    p = tmp_path / "ref.json"
    p.write_text(json.dumps(ref))
    ok = js.parity_check({"tuned_weight": 0.7, "heldout_hit_at": {"10": 5}}, p, "m", 0)
    assert ok["matches"]
    for bad in ({"tuned_weight": 0.8, "heldout_hit_at": {"10": 5}},
                {"tuned_weight": 0.7, "heldout_hit_at": {"10": 4}}):
        with pytest.raises(SystemExit):
            js.parity_check(bad, p, "m", 0)
    with pytest.raises(SystemExit):
        js.parity_check({"tuned_weight": 0.7, "heldout_hit_at": {}}, p, "m", 3)


def test_ranks_reject_non_finite_scores():
    sc = torch.tensor([[0.1, 0.5, 0.2], [0.3, 0.2, 0.1]], dtype=torch.float64)
    t = torch.tensor([1, 0])
    assert js.true_rank_t(sc, t).tolist() == [1, 1]
    for r, c in ((0, 1), (0, 2)):                      # NaN at the target, then elsewhere
        bad = sc.clone()
        bad[r, c] = float("nan")
        with pytest.raises(SystemExit):
            js.true_rank_t(bad, t)
        with pytest.raises(SystemExit):
            js._dest_ranks_t(bad, [[1], [0]])
    bad = sc.clone()
    bad[1, 2] = float("inf")
    with pytest.raises(SystemExit):
        js.true_rank_t(bad, t)


class _DeadLayer(_Layer):
    """Connected to the loss, but its gradient is exactly zero."""

    def forward(self, hidden, attention_mask=None):
        return (self.lin(hidden) * 0.0 + hidden,)


def test_zero_block_gradient_stops_the_run(tmp_path):
    f_ids, parent, titled, true_idx, P, Q, D = load(tmp_path)
    cache = js.TokenCache(torch.as_tensor(Q), np.arange(len(Q) + 1))
    run = js.Run(_args(smoke=2), titled, true_idx, P, D, Q, js.neighbour_edges(f_ids, parent),
                 0, cache, js.make_query_tower([_DeadLayer(Q.shape[1])]))
    run.baselines()
    with pytest.raises(SystemExit, match="no gradient"):
        run.learned(True, "cpu")
