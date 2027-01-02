#!/usr/bin/env python3
"""Materialize private research candidates; no toolchain invocation or proof verdict."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "84a61d23917affd0afb9849ec99524a82b0a030d"
PINS = {
    "tests/fixtures/rattle/sum_squares.rt": "049e71169608f9de80098f8bbf63db7efbc82acb4b597db98817f70880fe3828",
    "tests/fixtures/rattle/sum_squares_specs.antt": "3784bb3b27a9e77f96f4cf89256435f05c80351de5147e8430a4b28b8aba4d0f",
    "src/unifyweaver/targets/rattle_fold/Fold.antt": "d5f360630b5ea233f99b64dace65117a94b3269ee43ff77795bc52c31555eabe",
    "src/unifyweaver/targets/rattle_fold/Invariants.antt": "df124190b0586d1c935ef32e4f16527a79469108eafd59721024e50c6caac96e",
}
CASES = (
    "sq_candidate", "sq_wrong_projection", "sq_drop_square",
    "sq_wrong_op", "sq_wrong_group", "sq_wrong_seed", "sq_goals",
)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def pinned(repo, path):
    data = (repo / path).read_bytes()
    if digest(data) != PINS[path]:
        raise ValueError(f"unexpected source/template bytes: {path}")
    return data.decode("utf-8")

def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"mutation expected exactly one occurrence: {old!r}")
    return text.replace(old, new)

def render(repo):
    code = pinned(repo, "tests/fixtures/rattle/sum_squares.rt")
    spec = pinned(repo, "tests/fixtures/rattle/sum_squares_specs.antt")
    fold = pinned(repo, "src/unifyweaver/targets/rattle_fold/Fold.antt")
    inv = pinned(repo, "src/unifyweaver/targets/rattle_fold/Invariants.antt")
    inv = inv.replace("@P@", "sum_squares").replace("@R@", "PrefixFitsAddAccMulItemItem")
    proof = (HERE / "Lib.antt").read_text(encoding="utf-8")
    adapter = (HERE / "Adapter.antt").read_text(encoding="utf-8")
    files = {}
    for case in CASES:
        c, s, a, p = code, spec, adapter, proof
        if case == "sq_wrong_projection":
            # The current accumulator's bound is not evidence for the square.
            a = once(a, "square a x xs h = h.1", "square a x xs h = h.0")
        elif case == "sq_drop_square":
            # Intermediate square may overflow even when next accumulator fits.
            s = once(s, "\n    × Fits 64 (x *ℤ x)", "")
            a = once(a, "peel a x xs h = h.2", "peel a x xs h = h.1")
            a = once(a, "square a x xs h = h.1", "square a x xs h = grind_qf")
        elif case == "sq_wrong_op":
            c = once(c, "acc += item * item;", "acc -= item * item;")
        elif case == "sq_wrong_group":
            c = once(c, "acc += item * item;", "acc = (acc + item) * item;")
        elif case == "sq_wrong_seed":
            c = once(c, "let mut acc: i64 = seed;", "let mut acc: i64 = 0;")
        elif case == "sq_goals":
            p = "-- Native diagnostic first: leave all answers open.\n"
        members = {
            "BUILD.bazel": 'load("@rattle//bazel:rules.bzl", "rattle_library")\nrattle_library(name = "sum_squares")\n',
            "src/lib.rt": c,
            "specs/Lib.antt": "pub mod Fold\n" + s + a,
            "specs/Fold.antt": fold,
            "proofs/Invariants.antt": inv,
            "proofs/Lib.antt": p,
        }
        files.update({f"{case}/{name}": content.encode("utf-8") for name, content in members.items()})
        # Bounded checker reads original fragment only (no added proof declarations).
        files[f"minimal/{case}.antt"] = s.encode("utf-8")
    files["cases.json"] = (HERE / "cases.json").read_bytes()
    return files

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="UnifyWeaver checkout")
    parser.add_argument("--out", type=Path, required=True, help="fresh scratch directory (must not exist)")
    args = parser.parse_args()
    files = render(args.repo)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, data in sorted(files.items()):
        dest = args.out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    manifest = {"reference_commit": BASE, "native_status": "not_run",
                "files": {name: {"sha256": digest(data), "bytes": len(data)} for name, data in sorted(files.items())}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"emitted {len(files)} payloads, {len(CASES)} packages; native_status=not_run")

if __name__ == "__main__":
    main()
