#!/usr/bin/env python3
"""Exact-integer bounded model; predictions only, not Rattle/AnTT proof checking."""
import argparse
import collections
import json
from pathlib import Path
from emit import CASES, digest, render

MIN = -(1 << 63)
MAX = (1 << 63) - 1

def fits(value):
    return MIN <= value <= MAX

def admitted(items, seed, require_square):
    a = seed
    for x in items:
        if not fits(a) or (require_square and not fits(x*x)):
            return False
        a += x*x
    return fits(a)

def checked(op, x, y):
    n = {"add": lambda: x+y, "sub": lambda: x-y, "mul": lambda: x*y}[op]()
    if not fits(n):
        raise OverflowError(op)
    return n

def execute(case, items, seed):
    a = 0 if case == "sq_wrong_seed" else seed
    try:
        for x in items:
            if case == "sq_wrong_group":
                a = checked("mul", checked("add", a, x), x)
            else:
                square = checked("mul", x, x)
                a = checked("sub" if case == "sq_wrong_op" else "add", a, square)
        return a, None
    except OverflowError as e:
        return None, e.args[0]

def verdict(case, items, seed):
    if not all(fits(n) for n in [seed, *items]):
        raise ValueError("test input must be representable i64")
    req = admitted(items, seed, case != "sq_drop_square")
    result, overflow = execute(case, items, seed)
    if not req:
        return "refused(panics)" if overflow else "refused(stronger)"
    if overflow:
        return f"held(cex(panic_under_requires,overflow({overflow})))"
    want = seed + sum(x*x for x in items)
    if result != want:
        return f"held(cex(ensures_violated,result({result})))"
    return "held(ok)"

def expected(bundle):
    inputs = json.loads((bundle / "cases.json").read_bytes())
    return [f"{case}|{item['id']}|{verdict(case, item['items'], item['seed'])}"
            for case in CASES for item in inputs]

def verify(repo, bundle):
    # Re-emission is the authority for the known filenames, not the bundle's own paths.
    files = render(repo)
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    from emit import BASE
    if manifest != {"reference_commit": BASE, "native_status": "not_run", "files":
                    {name: {"sha256": digest(data), "bytes": len(data)}
                     for name, data in files.items()}}:
        raise ValueError("manifest differs from deterministic re-emission or status")
    actual_files = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    if actual_files != set(files) | {"manifest.json"}:
        raise ValueError("missing or extra files")
    for name, data in files.items():
        if (bundle / name).read_bytes() != data:
            raise ValueError(f"payload differs: {name}")
    for case in ("sq_candidate", "sq_wrong_projection", "sq_drop_square", "sq_goals"):
        if files[f"{case}/src/lib.rt"] != files["sq_candidate/src/lib.rt"]:
            raise ValueError(f"unexpected source mutation in {case}")
    print(f"Verified {len(files)} payloads by byte-for-byte re-emission; native_status=not_run")

def pins():
    # Separately assert the critical distinguishing witnesses.
    assert 3037000499**2 <= MAX < 3037000500**2
    for x in (3037000500, -3037000500):
        assert fits(MIN + x*x) and not fits(x*x)
        assert verdict("sq_candidate", [x], MIN) == "refused(panics)"
        assert verdict("sq_drop_square", [x], MIN) == "held(cex(panic_under_requires,overflow(mul)))"
    assert verdict("sq_candidate", [1], MAX) == "refused(panics)"
    assert execute("sq_candidate", [1], MAX) == (None, "add")
    assert verdict("sq_candidate", [2, 3], 7) == "held(ok)"
    assert verdict("sq_wrong_op", [2, 3], 7) == "held(cex(ensures_violated,result(-6)))"
    assert verdict("sq_wrong_group", [2], 1) == "held(cex(ensures_violated,result(6)))"
    assert verdict("sq_wrong_seed", [], -7) == "held(cex(ensures_violated,result(0)))"
    print("All independent arithmetic witness pins pass")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--expected-out", type=Path)
    p.add_argument("--observed", type=Path, help="compare actual minimal-spec Maraca rows exactly")
    args = p.parse_args()
    verify(args.repo, args.bundle)
    pins()
    rows = expected(args.bundle)
    if args.expected_out:
        args.expected_out.write_text("\n".join(rows)+"\n", encoding="utf-8")
    if args.observed:
        observed = args.observed.read_text(encoding="utf-8").splitlines()
        if rows != observed:
            import difflib
            raise SystemExit("\n".join(difflib.unified_diff(rows, observed, fromfile="oracle", tofile="Maraca")))
        print(f"Observed independent Maraca rows match all {len(rows)} predictions")
    else:
        print(f"{len(rows)} predicted rows only; actual Maraca not supplied")
    for case in CASES:
        print(case, dict(collections.Counter(row.split("|", 2)[2] for row in rows
                                             if row.startswith(case + "|"))))

if __name__ == "__main__":
    main()
