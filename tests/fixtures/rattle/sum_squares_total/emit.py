#!/usr/bin/env python3
"""Private research fixture: derive total square fold from pinned partial bytes.

No Rattle execution or production emitter change. The manifest status of
every re-emission is not_run, independent of any external native receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT.parent / "sum_squares_candidate" / "Sum-squares-native-d2a844a9.zip"
ARCHIVE_HASH = "c0261e938f0b5c3d66e1b002f400d50426c4e0c9fab64343e4376be5f7a50ffd"
BASE_HEAD = "d5e7e4c94bffb4942a2ea3d690266fe77ba62955"
BASE_TREE = "fbfe7954584062797c7175ca923554f38e84933c"
PINS = {
    "BUILD.bazel": "3172a67fe37bd694cbec63ff04da952ffa090089a313262ade26605dafaafeb7",
    "src/lib.rt": "049e71169608f9de80098f8bbf63db7efbc82acb4b597db98817f70880fe3828",
    "specs/Lib.antt": "d3333a3650b1e5a145fd3d02c78b3d07a413c4ec9403bcaacdd335bf4abd06bd",
    "specs/Fold.antt": "d5f360630b5ea233f99b64dace65117a94b3269ee43ff77795bc52c31555eabe",
    "proofs/Invariants.antt": "2b59258441fa7eead9495d805c3e620be660c7e62779078847c004b57481bf7b",
    "proofs/Lib.antt": "7b7de383dce6607ebe60dc7c6db910e78d9cfc30f1e996976297305a81b97f94",
}
SOURCE = "src/lib.rt"
INVARIANTS = "proofs/Invariants.antt"
ANSWER = "proofs/Lib.antt"
LENGTH = "  loop-item-measure = λ now. length now.item-iterator;\n".encode()
CONSTANT = "  loop-item-measure = λ now. 0;\n".encode()

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replace_once(data: bytes, old: bytes, new: bytes) -> bytes:
    if data.count(old) != 1:
        raise ValueError("expected exactly one replacement site")
    return data.replace(old, new)


def check_partial(partial: dict[str, bytes]) -> None:
    if {p: sha(b) for p, b in partial.items()} != PINS:
        raise ValueError("partial square package does not match all six reviewed pins")


def load_anchor(archive: Path = ARCHIVE) -> tuple[dict[str, bytes], dict[str, bytes]]:
    if sha(archive.read_bytes()) != ARCHIVE_HASH:
        raise ValueError("historical source archive hash mismatch")
    with zipfile.ZipFile(archive) as z:
        partial = {p: z.read("variants/sq_fixed/" + p) for p in PINS}
        meta = {p: z.read(p) for p in ("MODULE.bazel.lock", "TOOLCHAIN.json")}
    check_partial(partial)
    return partial, meta


def derive(partial: dict[str, bytes]) -> dict[str, dict[str, bytes]]:
    check_partial(partial)
    total = dict(partial)
    total[SOURCE] = replace_once(partial[SOURCE], b"#[partial]", b"#[total]")
    total[INVARIANTS] = replace_once(partial[INVARIANTS], b"\n}\n", b"\n" + LENGTH + b"}\n")
    const = dict(total)
    const[INVARIANTS] = replace_once(total[INVARIANTS], LENGTH, CONSTANT)
    diagnostic = dict(total)
    diagnostic[ANSWER] = b"-- List total obligations before providing answers.\n"
    return {
        "sqtot_partial_anchor_20261230": dict(partial),
        "sqtot_length_20261230": total,
        "sqtot_const_20261230": const,
        "sqtot_goals_20261230": diagnostic,
    }


def check_fresh_partial(directory: Path, partial: dict[str, bytes]) -> None:
    observed = {p.relative_to(directory).as_posix(): p.read_bytes()
                for p in directory.rglob("*") if p.is_file()}
    check_partial(observed)
    if observed != partial:
        raise ValueError("fresh public API output differs from archive anchor")


def emit(out: Path, fresh_partial: Path | None) -> None:
    partial, meta = load_anchor()
    if fresh_partial is not None:
        check_fresh_partial(fresh_partial, partial)
    packages = derive(partial)
    payload = {f"{name}/{path}": data for name, files in packages.items()
               for path, data in files.items()}
    payload.update(meta)
    manifest = {
        "schema": 1,
        "base_head": BASE_HEAD, "base_tree": BASE_TREE,
        "anchor_sha256": ARCHIVE_HASH, "native_status": "not_run",
        "partial_source": "fresh_public_api_and_archive" if fresh_partial else "pinned_archive",
        "files": {p: {"sha256": sha(b), "bytes": len(b)}
                  for p, b in sorted(payload.items())},
        "expected_not_observed": {
            "sqtot_partial_anchor_20261230": "optional: library pass",
            "sqtot_length_20261230": "library pass with total suffix measure",
            "sqtot_const_20261230": "RattleTheorem reject constant measure (loop-item-smaller)",
            "sqtot_goals_20261230": "RattleTheorem diagnostic open total goals",
        },
    }
    payload["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    out.mkdir(parents=True, exist_ok=False)
    for path, data in payload.items():
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (out / "SHA256SUMS").write_text("".join(
        f"{sha(data)}  {p}\n" for p, data in sorted(payload.items())), encoding="ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--fresh-partial", type=Path)
    args = parser.parse_args()
    emit(args.out, args.fresh_partial)


if __name__ == "__main__":
    main()
