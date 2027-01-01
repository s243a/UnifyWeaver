#!/usr/bin/env python3
"""Materialize opt-in research packages; no native proof invocation/verdict."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "a9633689793889103aae9739240a1cea9ef0d166"
R = "PrefixFitsAddMulAccLit10Item"
PINS = {
    "tests/fixtures/rattle/horner.rt": "a5782bdf45caff697f675dae5eaf8a0415a0852002c58fa70dee406ce3f19fb7",
    "tests/fixtures/rattle/horner_specs.antt": "8376f888dcf120c95a490ad73c9fde635fc60b1f11633c8eb71e6988548fb3bb",
    "src/unifyweaver/targets/rattle_fold/Fold.antt": "d5f360630b5ea233f99b64dace65117a94b3269ee43ff77795bc52c31555eabe",
    "src/unifyweaver/targets/rattle_fold/Invariants.antt": "df124190b0586d1c935ef32e4f16527a79469108eafd59721024e50c6caac96e",
}
PACKAGES = (
    "horner_partial_20261231", "horner_total_20261231",
    "horner_const_20261231", "horner_goals_20261231",
    "horner_drop_mul_20261231",
)
MEASURE = "  loop-item-measure = λ now. length now.item-iterator;\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(repo, path):
    data = (repo / path).read_bytes()
    if sha(data) != PINS[path]:
        raise ValueError("source/template mismatch: " + path)
    return data.decode("utf-8")


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError("expected one occurrence: " + repr(old))
    return s.replace(old, new)


def remove_between(s, first, last):
    # Refuse silently altered anchors or reverse ordering.
    if s.count(first) != 1 or s.count(last) != 1:
        raise ValueError("missing or duplicate declaration")
    a, b = s.index(first), s.index(last)
    if b <= a:
        raise ValueError("misordered declarations")
    return s[:a] + s[b:]


def render(repo):
    code = pinned(repo, "tests/fixtures/rattle/horner.rt")
    spec = pinned(repo, "tests/fixtures/rattle/horner_specs.antt")
    fold = pinned(repo, "src/unifyweaver/targets/rattle_fold/Fold.antt")
    inv = pinned(repo, "src/unifyweaver/targets/rattle_fold/Invariants.antt")
    inv = inv.replace("@P@", "horner").replace("@R@", R)
    adapter = (HERE / "Adapter.antt").read_bytes().decode("utf-8")
    proof = (HERE / "Lib.antt").read_bytes().decode("utf-8")
    files = {}
    for case in PACKAGES:
        c, s, i, a, p = code, spec, inv, adapter, proof
        if case in PACKAGES[1:4]:
            c = once(c, "#[partial]", "#[total]")
            i = once(i, ";\n}", ";\n" + MEASURE + "}")
        if case == PACKAGES[2]:
            i = once(i, MEASURE, "  loop-item-measure = λ now. 0;\n")
        elif case == PACKAGES[3]:
            p = "-- Native diagnostic: answers omitted.\n"
        elif case == PACKAGES[4]:
            # Weaken only intermediate-product safety, adapting tuple projections
            # and omitting that answer; other obligations retain explicit proofs.
            s = once(s, "\n    × Fits 64 (total *ℤ pos 10)", "")
            a = once(a, "peel a x xs h = h.2", "peel a x xs h = h.1")
            a = remove_between(a, "pub intermediate :", "pub current :")
            p = once(p, "peel, intermediate, current", "peel, current")
            p = once(p, "-- Both the intermediate and post-addition value must fit independently.",
                     "-- Diagnostic: intermediate multiplication left to default tactic.")
            p = once(p, "Fits 64 (a *ℤ pos 10) × Fits 64 (op a x)", "Fits 64 (op a x)")
            p = once(p, "((intermediate a x xs h, current (op a x) xs tail), tail)",
                     "(current (op a x) xs tail, tail)")
            p = remove_between(p, "pub horner-overflow_mul-acc :", "pub horner-overflow_add-acc :")
            p = once(p, "grind_qf (pair.0.1)", "grind_qf (pair.0)")
        members = {
            "BUILD.bazel": 'load("@rattle//bazel:rules.bzl", "rattle_library")\nrattle_library(name = "horner")\n',
            "src/lib.rt": c, "specs/Lib.antt": "pub mod Fold\n" + s + a,
            "specs/Fold.antt": fold, "proofs/Invariants.antt": i, "proofs/Lib.antt": p,
        }
        files.update({f"{case}/{name}": text.encode("utf-8") for name,text in members.items()})
        files[f"minimal/{case}.antt"] = s.encode("utf-8")
    files["cases.json"] = (HERE / "cases.json").read_bytes()
    return files


def emit(repo, dest):
    files = render(repo)
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in sorted(files.items()):
        output = dest / name
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
    manifest = {
        "reference_commit": BASE, "native_status": "not_run", "source_pins": PINS,
        "files": {name: {"sha256": sha(data), "bytes": len(data)} for name, data in sorted(files.items())},
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (dest / "manifest.json").write_bytes(manifest_bytes)
    files["manifest.json"] = manifest_bytes
    (dest / "SHA256SUMS").write_text("".join(f"{sha(data)}  {name}\n" for name, data in sorted(files.items())), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    emit(args.repo.resolve(), args.out)
    print(f"emitted {len(PACKAGES)} research-only packages; native_status=not_run")


if __name__ == "__main__":
    main()
