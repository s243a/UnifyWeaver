#!/usr/bin/env python3
"""Tests for the folder keyword default (made-up data only, no model weights)."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import folder_keywords as fk  # noqa: E402
import topk_coverage as tc  # noqa: E402
from test_topk_coverage import page, ref, tree, write_fixture  # noqa: E402

CORPUS = {
    "bread": ["Sourdough starter guide", "Rye sourdough loaf", "Bread flour and the oven"],
    "fish": ["Grilled salmon fillet", "Salmon with dill", "The oven for fish"],
    "empty": [],
}


def test_words_drop_stop_words_and_short_tokens():
    assert fk.words("How to bake a Sourdough loaf in the oven") == ["bake", "sourdough", "loaf", "oven"]
    assert fk.words("C++ and C# for .NET devs") == ["c++", "net", "devs"]


def test_keywords_are_deterministic_and_expected():
    dfc, ndoc = fk.doc_freq(CORPUS)
    assert ndoc == 2                                  # the empty folder is not a document
    assert dfc["oven"] == 2 and dfc["sourdough"] == 1
    k1 = fk.keywords(CORPUS["bread"], dfc, ndoc)
    k2 = fk.keywords(list(CORPUS["bread"]), Counter(dfc), ndoc)
    assert k1 == k2
    # sourdough is in two of bread's titles and only in bread; oven is in both folders
    assert k1[0] == "sourdough"
    assert k1.index("oven") > k1.index("rye")
    assert set(k1) == {"sourdough", "starter", "guide", "rye", "loaf", "bread", "flour", "oven"}
    assert fk.keywords(CORPUS["fish"], dfc, ndoc)[0] == "salmon"


def test_keywords_tie_break_is_alphabetical_and_capped():
    titles = [" ".join(f"w{i:02d}x" for i in range(20))]
    dfc, ndoc = fk.doc_freq({"a": titles})
    k = fk.keywords(titles, dfc, ndoc)
    assert len(k) == fk.N_KW == 15
    assert k == sorted(k)


def test_empty_folder_falls_back_to_title_and_path():
    folders = {"r": "root", "b": "bread", "e": "empty"}
    parent = {"b": "r", "e": "r"}
    texts, _, _ = fk.folder_texts(["b", "e", "r"], folders, parent,
                                  {"b": CORPUS["bread"], "e": []})
    assert texts[1] == "passage: empty | root"
    assert texts[2] == "passage: root | "
    # bread is the only folder with titles, so every idf is log(2/2) = 0: all tie, alphabetical
    assert texts[0] == "passage: bread | root | bread flour guide loaf oven rye sourdough starter"


def test_path_is_root_first():
    folders = {"r": "root", "a": "a", "b": "b"}
    parent = {"a": "r", "b": "a"}
    assert fk.ancestors("b", parent) == ["r", "a"]
    texts, _, _ = fk.folder_texts(["b"], folders, parent, {})
    assert texts == ["passage: b | root > a"]


def test_extraction_digest_is_stable():
    assert fk.extraction_sha256() == fk.extraction_sha256()
    assert len(fk.extraction_sha256()) == 64


def test_mix_formula():
    c = fk.unit(np.array([1.0, 0.0]))
    t = fk.unit(np.array([0.0, 1.0]))
    assert np.allclose(fk.mix(c, t, 0.25), fk.unit(np.array([1.0, 0.25])))
    assert np.array_equal(fk.mix(None, t, 0.25), t)


def _run(tmp_path, w):
    folders, bookmarks, parent, audit = tc.parse_export(str(write_fixture(tmp_path)))
    return tc.measure_folder_reps(folders, bookmarks, "fake:64", url_counts=audit["_url_counts"],
                                  return_ranks=True, parent=parent, keyword_weight=w)


def test_weight_zero_is_the_old_scorer_exactly(tmp_path):
    folders, bookmarks, parent, audit = tc.parse_export(str(write_fixture(tmp_path)))
    old, old_ranks = tc.measure_folder_reps(folders, bookmarks, "fake:64",
                                            url_counts=audit["_url_counts"], return_ranks=True)
    new, new_ranks = _run(tmp_path, 0.0)
    assert tc.KEYWORD_REP not in new["reps"] and tc.KEYWORD_REP not in new_ranks
    assert old["reps"] == new["reps"]
    for m in tc.FOLDER_REPS:
        for g in ("exact", "title", "home"):
            assert np.array_equal(old_ranks[m][g], new_ranks[m][g])
    assert new["keywords"]["measured"] is False


def test_keyword_rep_leaves_old_reps_alone_and_records_metadata(tmp_path):
    old, old_ranks = _run(tmp_path, 0.0)
    new, new_ranks = _run(tmp_path, 0.25)
    for m in tc.FOLDER_REPS:
        assert old["reps"][m] == new["reps"][m]
    assert tc.KEYWORD_REP in new["reps"]
    meta = new["keywords"]
    assert meta["weight"] == 0.25 and meta["measured"] is True and meta["rep"] == tc.KEYWORD_REP
    assert meta["extraction_version"] == fk.EXTRACTION_VERSION
    assert meta["extraction_sha256"] == fk.extraction_sha256()
    assert meta["n_kw"] == 15 and "encoder_revision" in meta
    # a folder with no cloud still has T, so no answer is unscorable in this rep
    assert (new_ranks[tc.KEYWORD_REP]["exact"] <= len(tc.parse_export(
        str(write_fixture(tmp_path)))[0])).all()


def test_keyword_rep_needs_parent(tmp_path):
    folders, bookmarks, _, audit = tc.parse_export(str(write_fixture(tmp_path)))
    try:
        tc.measure_folder_reps(folders, bookmarks, "fake:64", keyword_weight=0.25)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_own_title_never_reaches_its_folder_keywords(tmp_path, monkeypatch):
    """The ranked bookmark's words are left out of its own folder's T."""
    body = [tree("t:r", "root"), tree("t:a", "alpha"), tree("t:b", "beta"),
            ref("t:a", "t:r"), ref("t:b", "t:r"),
            page(1, "quokka habitat", "t:a", "https://example.org/q"),
            page(2, "other thing", "t:a", "https://example.org/o"),
            page(3, "beta stuff", "t:b", "https://example.org/b")]
    p = tmp_path / "k.rdf"
    p.write_text(__import__("test_topk_coverage").RDF.format(body="\n".join(body)))
    folders, bookmarks, parent, audit = tc.parse_export(str(p))
    seen = []
    real = tc.load_encoder

    def spy(name, revision=None):
        enc, sha = real(name, revision)

        def encode(texts, bs):
            seen.extend(texts)
            return enc(texts, bs)
        return encode, sha
    monkeypatch.setattr(tc, "load_encoder", spy)
    tc.measure_folder_reps(folders, bookmarks, "fake:64", parent=parent, keyword_weight=0.25)
    # one full T for alpha has quokka; the masked T for query 1 in alpha must not
    alpha_ts = [t for t in seen if t.startswith("passage: alpha | root")]
    assert any("quokka" in t for t in alpha_ts)
    assert any("quokka" not in t and "other" in t for t in alpha_ts)


def test_cli_keyword_weight_zero_switches_keywords_off(tmp_path):
    import json
    p = write_fixture(tmp_path)
    out = tmp_path / "cov.json"
    tc.main([str(p), "--model", "fake:64", "--folder-reps", "--keyword-weight", "0", "--out", str(out)])
    rep = json.loads(out.read_text())["folder_reps"][0]
    assert set(rep["reps"]) == set(tc.FOLDER_REPS)
    assert rep["keywords"] == {**rep["keywords"], "weight": 0.0, "measured": False, "rep": None}
