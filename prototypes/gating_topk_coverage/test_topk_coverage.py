#!/usr/bin/env python3
"""Tests for topk_coverage.py on a made-up export (no model weights, no real data)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import topk_coverage as tc  # noqa: E402

RDF = """<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:dcterms="http://purl.org/dc/elements/1.1/"
         xmlns:pt="http://www.pearltrees.com/rdf/0.1/#">
{body}
</rdf:RDF>
"""


def tree(uri, title):
    return f'<pt:Tree rdf:about="{uri}"><dcterms:title>{title}</dcterms:title></pt:Tree>'


def ref(child, parent):
    return (f'<pt:RefPearl rdf:about="{child}#ref"><dcterms:title>x</dcterms:title>'
            f'<rdfs:seeAlso xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#" rdf:resource="{child}"/>'
            f'<pt:parentTree rdf:resource="{parent}"/></pt:RefPearl>')


def page(i, title, parent):
    return (f'<pt:PagePearl rdf:about="p{i}"><dcterms:title>{title}</dcterms:title>'
            f'<pt:parentTree rdf:resource="{parent}"/></pt:PagePearl>')


def write_fixture(tmp_path):
    #   root
    #   ├── science ── physics ── optics
    #   └── cooking ── baking
    body = [
        tree("t:root", "root"), tree("t:sci", "science"), tree("t:phy", "physics"),
        tree("t:opt", "optics lenses"), tree("t:cook", "cooking"), tree("t:bake", "baking bread"),
        tree("t:dup", "Optics  Lenses"),  # same title as t:opt after normalising
        ref("t:sci", "t:root"), ref("t:phy", "t:sci"), ref("t:opt", "t:phy"),
        ref("t:cook", "t:root"), ref("t:bake", "t:cook"),
        page(1, "lenses and optics primer", "t:opt"),
        page(2, "sourdough baking bread", "t:bake"),
        page(3, "physics lecture", "t:phy"),
        page(4, "bread", "t:opt"),        # filed far from where the words point
        page(5, "", "t:cook"),            # untitled: skipped
        page(6, "orphan", "t:missing"),   # unknown folder: dropped
    ]
    p = tmp_path / "export.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    return p


def test_parse_and_hierarchy(tmp_path):
    folders, bookmarks, parent = tc.parse_export(str(write_fixture(tmp_path)))
    assert len(folders) == 7
    assert len(bookmarks) == 5  # orphan dropped, untitled kept until measure()
    assert parent["t:opt"] == "t:phy"
    tree = tc.Tree(sorted(folders), parent)
    assert tree.dist("t:opt", "t:opt") == 0
    assert tree.dist("t:opt", "t:sci") == 2
    assert tree.dist("t:opt", "t:bake") == 5
    assert tree.dist("t:opt", "t:dup") is None  # t:dup has no parent: its own root


def test_measure_counts_only(tmp_path):
    folders, bookmarks, parent = tc.parse_export(str(write_fixture(tmp_path)))
    r = tc.measure(folders, bookmarks, parent, "fake:64")
    assert r["queries"] == 4 and r["untitled_bookmarks_skipped"] == 1
    hits = r["hit_at_exact"]
    assert all(hits[str(a)] <= hits[str(b)] for a, b in zip(tc.KS, tc.KS[1:]))
    assert hits["100"] == 4
    te = r["hit_at_title_equivalent"]
    assert all(te[k] >= hits[k] for k in hits)
    assert sum(r["top1_to_true_hops"].values()) == 4
    assert sum(b["n"] for b in r["by_top1_score_decile"]) == 4


def test_output_has_no_titles(tmp_path, capsys):
    p = write_fixture(tmp_path)
    out = tmp_path / "cov.json"
    tc.main([str(p), "--model", "fake:64", "--out", str(out)])
    text = out.read_text() + capsys.readouterr().out
    for word in ("optics", "lenses", "bread", "physics", "sourdough", "t:opt", "t:bake"):
        assert word not in text.lower()
    json.loads(out.read_text())
