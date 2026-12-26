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


def page(i, title, parent, url=None):
    url = url or f"https://example.org/{i}"
    return (f'<pt:PagePearl rdf:about="p{i}"><dcterms:title>{title}</dcterms:title>'
            f'<dcterms:identifier>{url}</dcterms:identifier>'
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
        page(7, "optics again", "t:phy", "https://example.org/1/"),  # URL of p1, again
    ]
    p = tmp_path / "export.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    return p


def test_parse_and_hierarchy(tmp_path):
    folders, bookmarks, parent, audit = tc.parse_export(str(write_fixture(tmp_path)))
    assert len(folders) == 7
    assert len(bookmarks) == 6  # orphan dropped, untitled kept until measure()
    assert audit["pagepearls"] == 7
    assert audit["excluded_parent_not_in_export"] == 1
    assert audit["unique_urls"] == 5
    assert audit["urls_placed_more_than_once"] == 1
    assert audit["placements_of_repeated_urls"] == 2
    assert audit["repeat_placements_in_same_folder"] == 0
    assert audit["folders_with_conflicting_parents"] == 0
    assert parent["t:opt"] == "t:phy"
    tree = tc.Tree(sorted(folders), parent)
    assert tree.dist("t:opt", "t:opt") == 0
    assert tree.dist("t:opt", "t:sci") == 2
    assert tree.dist("t:opt", "t:bake") == 5
    assert tree.dist("t:opt", "t:dup") is None  # t:dup has no parent: its own root


def test_measure_counts_only(tmp_path):
    folders, bookmarks, parent, audit = tc.parse_export(str(write_fixture(tmp_path)))
    r = tc.measure(folders, bookmarks, parent, "fake:64", doubtful=audit["_doubtful"],
                   url_counts=audit["_url_counts"])
    assert r["placements"] == 5 and r["untitled_placements_skipped"] == 1
    hits = r["hit_at_exact"]
    assert all(hits[str(a)] <= hits[str(b)] for a, b in zip(tc.KS, tc.KS[1:]))
    assert hits["100"] == 5
    te = r["hit_at_title_equivalent_sensitivity"]
    assert all(te[k] >= hits[k] for k in hits)
    assert r["placements_whose_url_occurs_once_in_export"] == 3
    assert r["hit_at_exact_url_once_in_export"]["100"] == 3
    assert sum(r["top1_to_true_hops"].values()) == r["hop_rows"] == 5
    assert r["hop_rows_left_out_unverified_folder"] == 0
    assert sum(b["n"] for b in r["by_top1_score_decile"]) == 5
    assert r["revision"] is None


def test_conflicting_parents_and_cycles():
    folders = {f: f for f in ["r", "a", "b", "c", "d", "e", "x", "y"]}
    refs = [("a", "r"), ("b", "a"),            # clean chain r > a > b
            ("c", "a"), ("c", "r"),            # c has two parents
            ("d", "c"),                        # under a conflicted folder
            ("x", "y"), ("y", "x"),            # a cycle
            ("e", "y"),                        # under the cycle
            ("a", "r"),                        # a repeated, consistent RefPearl
            ("b", "zz"), ("r", "r")]           # outside the export; self parent
    parent, audit = tc.build_hierarchy(folders, refs)
    assert audit["folders_with_conflicting_parents"] == 1
    assert audit["folders_on_parent_cycles"] == 2
    assert audit["refpearls_to_folders_outside_export"] == 1
    assert audit["refpearls_self_parent"] == 1
    assert "c" not in parent and "x" not in parent and "y" not in parent
    tree = tc.Tree(sorted(folders), parent, audit["_doubtful"])
    assert tree.verified["b"] and tree.verified["a"] and tree.verified["r"]
    assert not tree.verified["c"] and not tree.verified["d"]
    assert not tree.verified["x"] and not tree.verified["e"]
    assert tree.dist("b", "r") == 2


def test_unverified_rows_left_out_of_hops(tmp_path):
    body = [tree("t:r", "root"), tree("t:a", "alpha"), tree("t:b", "beta"),
            tree("t:c", "gamma"),
            ref("t:a", "t:r"), ref("t:b", "t:r"),
            ref("t:c", "t:a"), ref("t:c", "t:b"),        # gamma has two parents
            page(1, "alpha", "t:a"), page(2, "gamma", "t:c")]
    p = tmp_path / "e.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    folders, bookmarks, parent, audit = tc.parse_export(str(p))
    r = tc.measure(folders, bookmarks, parent, "fake:64", doubtful=audit["_doubtful"])
    assert r["placements"] == 2
    assert r["hop_rows"] == 1 and r["hop_rows_left_out_unverified_folder"] == 1
    assert r["rows_with_verified_true_folder"] == 1


def test_output_has_no_titles(tmp_path, capsys):
    p = write_fixture(tmp_path)
    out = tmp_path / "cov.json"
    tc.main([str(p), "--model", "fake:64", "--out", str(out)])
    text = out.read_text() + capsys.readouterr().out
    for word in ("optics", "lenses", "bread", "physics", "sourdough", "t:opt", "t:bake",
                 "example.org"):
        assert word not in text.lower()
    json.loads(out.read_text())


def test_url_counts_span_whole_export(tmp_path):
    # the orphan (excluded) shares a URL with an eligible placement
    body = [tree("t:r", "root"), tree("t:a", "alpha"), ref("t:a", "t:r"),
            page(1, "alpha one", "t:a", "https://example.org/x"),
            page(2, "alpha two", "t:missing", "https://example.org/x"),
            page(3, "", "t:a", "https://example.org/y"),
            page(4, "alpha three", "t:a", "https://example.org/y")]
    p = tmp_path / "u.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    folders, bookmarks, parent, audit = tc.parse_export(str(p))
    r = tc.measure(folders, bookmarks, parent, "fake:64", doubtful=audit["_doubtful"],
                   url_counts=audit["_url_counts"])
    assert r["placements"] == 2
    assert r["placements_whose_url_occurs_once_in_export"] == 0


def test_empty_folder_title_gets_exact_credit_only(tmp_path):
    body = [tree("t:r", "root"), tree("t:a", ""), tree("t:b", ""),
            ref("t:a", "t:r"), ref("t:b", "t:r"),
            page(1, "something", "t:a")]
    p = tmp_path / "t.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    folders, bookmarks, parent, audit = tc.parse_export(str(p))
    r = tc.measure(folders, bookmarks, parent, "fake:64", doubtful=audit["_doubtful"])
    assert r["hit_at_title_equivalent_sensitivity"] == r["hit_at_exact"]


def test_folder_reps_title_matches_main_measure(tmp_path):
    folders, bookmarks, parent, audit = tc.parse_export(str(write_fixture(tmp_path)))
    main = tc.measure(folders, bookmarks, parent, "fake:64", doubtful=audit["_doubtful"],
                      url_counts=audit["_url_counts"])
    r = tc.measure_folder_reps(folders, bookmarks, "fake:64", url_counts=audit["_url_counts"])
    assert r["placements"] == main["placements"] == 5
    t = r["reps"]["title"]
    assert t["hit_at_exact"] == main["hit_at_exact"]
    assert t["hit_at_title_equivalent_sensitivity"] == main["hit_at_title_equivalent_sensitivity"]
    assert t["hit_at_exact_url_once_in_export"] == main["hit_at_exact_url_once_in_export"]
    assert r["placements_alone_in_their_folder"] == 1        # sourdough in baking
    assert r["placements_whose_folder_has_no_cloud_after_url_mask"] == 1
    assert r["folders_with_no_titled_bookmark"] == 4          # cooking holds only an untitled one
    for m in tc.FOLDER_REPS:
        rep = r["reps"][m]
        h = rep["hit_at_exact"]
        assert all(h[str(a)] <= h[str(b)] for a, b in zip(tc.KS, tc.KS[1:]))
        assert all(rep["hit_at_any_home_sensitivity"][k] >= h[k] for k in h)


def test_cloud_masks_own_placement_and_same_url(tmp_path):
    body = [tree("t:r", "root"), tree("t:a", "alpha"), tree("t:b", "beta"),
            ref("t:a", "t:r"), ref("t:b", "t:r"),
            page(1, "zeta words", "t:a", "https://example.org/x"),
            page(2, "zeta words", "t:b", "https://example.org/x"),   # same URL, filed twice
            page(3, "zeta", "t:b", "https://example.org/y")]
    p = tmp_path / "leak.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    folders, bookmarks, parent, audit = tc.parse_export(str(p))
    r, ranks = tc.measure_folder_reps(folders, bookmarks, "fake:64",
                                      url_counts=audit["_url_counts"], return_ranks=True)
    nf = len(folders)
    # placement 0 is alone in alpha: no cloud once it is masked, so found last
    assert r["placements_alone_in_their_folder"] == 1
    assert ranks["cloud_mask_own"]["exact"][0] == tc.UNSCORABLE
    # placement 1 (true folder beta): alpha's cloud is its own twin, so the own-placement
    # mask lets it win; the URL mask removes the twin and beta comes first
    assert ranks["cloud_mask_own"]["exact"][1] == 2
    assert ranks["cloud_mask_own"]["home"][1] == 1            # alpha is also a home of the URL
    assert ranks["cloud_mask_url"]["exact"][1] == 1
    # with the URL masked, alpha has nothing left for placement 0 either
    assert r["placements_whose_folder_has_no_cloud_after_url_mask"] == 1
    assert ranks["cloud_mask_url"]["exact"][0] == tc.UNSCORABLE
    # where alpha's cloud is missing, the mixed score falls back to its title,
    # so alpha is still ranked instead of being sent to the last place
    assert ranks["title_plus_cloud_mask_url"]["exact"][0] < nf


def test_folder_reps_output_has_no_titles(tmp_path, capsys):
    p = write_fixture(tmp_path)
    out = tmp_path / "cov.json"
    tc.main([str(p), "--model", "fake:64", "--folder-reps", "--out", str(out)])
    text = out.read_text() + capsys.readouterr().out
    for word in ("optics", "lenses", "bread", "physics", "sourdough", "t:opt", "t:bake",
                 "example.org"):
        assert word not in text.lower()
    rep = json.loads(out.read_text())
    # keywords are on by default (--keyword-weight 0.25)
    assert set(rep["folder_reps"][0]["reps"]) == set(tc.FOLDER_REPS) | {tc.KEYWORD_REP}
    assert rep["folder_reps"][0]["keywords"]["weight"] == tc.KEYWORD_WEIGHT


def test_unscorable_answers_never_hit_even_on_a_tiny_catalog(tmp_path):
    # every folder holds one bookmark, so every masked cloud is empty; with three
    # folders, k = 5..100 covers the whole catalog, yet no cloud row may be a hit
    body = [tree("t:r", "root"), tree("t:a", "alpha"), tree("t:b", "beta"),
            ref("t:a", "t:r"), ref("t:b", "t:r"),
            page(1, "alpha", "t:a"), page(2, "beta", "t:b")]
    p = tmp_path / "tiny.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    folders, bookmarks, parent, audit = tc.parse_export(str(p))
    r = tc.measure_folder_reps(folders, bookmarks, "fake:64", url_counts=audit["_url_counts"])
    assert r["placements_alone_in_their_folder"] == 2
    for m in ("cloud_mask_own", "cloud_mask_url"):
        rep = r["reps"][m]
        for grade in ("hit_at_exact", "hit_at_title_equivalent_sensitivity",
                      "hit_at_any_home_sensitivity"):
            assert all(v == 0 for v in rep[grade].values()), (m, grade)
        assert rep["median_rank_exact"] is None, m   # not the sentinel as a rank
    assert r["reps"]["title"]["hit_at_exact"]["100"] == 2
    assert r["reps"]["title_plus_cloud_mask_url"]["hit_at_exact"]["100"] == 2
    assert r["reps"]["title"]["median_rank_exact"] <= len(folders)


def test_any_home_counts_untitled_placements(tmp_path):
    # the URL is filed titled in alpha and untitled in beta: beta is a genuine home
    body = [tree("t:r", "root"), tree("t:a", "alpha"), tree("t:b", "zeta words"),
            ref("t:a", "t:r"), ref("t:b", "t:r"),
            page(1, "zeta words", "t:a", "https://example.org/x"),
            page(2, "", "t:b", "https://example.org/x"),
            page(3, "omega", "t:a", "https://example.org/y")]
    p = tmp_path / "home.rdf"
    p.write_text(RDF.format(body="\n".join(body)))
    folders, bookmarks, parent, audit = tc.parse_export(str(p))
    r, ranks = tc.measure_folder_reps(folders, bookmarks, "fake:64",
                                      url_counts=audit["_url_counts"], return_ranks=True)
    assert r["placements"] == 2
    # by title, placement 0 matches beta ("zeta words") first; beta is a home of its URL
    assert ranks["title"]["exact"][0] > 1
    assert ranks["title"]["home"][0] == 1
