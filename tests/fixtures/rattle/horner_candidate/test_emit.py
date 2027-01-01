"""Lightweight byte/control checks, not Rattle proof execution."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from emit import HERE, PACKAGES, PINS, MEASURE, emit, render

ROOT = HERE.parents[3]
MIN, MAX = -(1 << 63), (1 << 63) - 1


def model(seed, items):
    # Mathematical fold, separate intermediate and accumulated value bounds.
    first = "ok"
    fit_accumulators = MIN <= seed <= MAX
    a = seed
    for x in items:
        v = a * 10
        if first == "ok" and not MIN <= v <= MAX:
            first = "mul"
        a = v + x
        if not MIN <= a <= MAX:
            fit_accumulators = False
            if first == "ok":
                first = "add"
    drop = "refused" if not fit_accumulators else "cex_mul" if first == "mul" else "ok"
    return a, first, drop


class CandidateTest(unittest.TestCase):
    def test_variants(self):
        files = render(ROOT)
        for case in PACKAGES:
            self.assertEqual(sum(k.startswith(case + "/") for k in files), 6)
        a,b,c,d,e = PACKAGES
        partial = {k.split("/",1)[1]:v for k,v in files.items() if k.startswith(a+"/")}
        total = {k.split("/",1)[1]:v for k,v in files.items() if k.startswith(b+"/")}
        constant = {k.split("/",1)[1]:v for k,v in files.items() if k.startswith(c+"/")}
        goals = {k.split("/",1)[1]:v for k,v in files.items() if k.startswith(d+"/")}
        drop = {k.split("/",1)[1]:v for k,v in files.items() if k.startswith(e+"/")}
        self.assertEqual(partial["src/lib.rt"], (ROOT/"tests/fixtures/rattle/horner.rt").read_bytes())
        self.assertEqual(total["src/lib.rt"], partial["src/lib.rt"].replace(b"#[partial]", b"#[total]"))
        self.assertEqual({k for k in partial if partial[k]!=total[k]}, {"src/lib.rt","proofs/Invariants.antt"})
        self.assertEqual(total["proofs/Invariants.antt"], partial["proofs/Invariants.antt"].replace(b";\n}", b";\n"+MEASURE.encode()+b"}"))
        self.assertEqual({k for k in total if total[k]!=constant[k]}, {"proofs/Invariants.antt"})
        self.assertEqual(constant["proofs/Invariants.antt"], total["proofs/Invariants.antt"].replace(MEASURE.encode(), "  loop-item-measure = λ now. 0;\n".encode()))
        self.assertEqual({k for k in total if total[k]!=goals[k]}, {"proofs/Lib.antt"})
        self.assertEqual({k for k in partial if partial[k]!=drop[k]}, {"proofs/Lib.antt","specs/Lib.antt"})
        original = (ROOT/"tests/fixtures/rattle/horner_specs.antt").read_bytes()
        self.assertEqual(files[f"minimal/{a}.antt"], original)
        self.assertEqual(files[f"minimal/{e}.antt"], original.replace("\n    × Fits 64 (total *ℤ pos 10)".encode(),b""))
        self.assertIn(b"peel a x xs h = h.2", partial["specs/Lib.antt"])
        self.assertIn(b"intermediate a x xs h = h.1", partial["specs/Lib.antt"])
        self.assertNotIn(b"pub horner-overflow_mul-acc",drop["proofs/Lib.antt"])
        self.assertIn(b"pub horner-overflow_add-acc", drop["proofs/Lib.antt"])

    def test_independent_bounds(self):
        rows = json.loads((HERE/"cases.json").read_text())
        self.assertEqual(len(rows), len({r["id"] for r in rows}))
        for row in rows:
            self.assertEqual(model(row["seed"],row["items"]), (row["result"],row["status"],row["drop"]),row["id"])

    def test_manifest_pins_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            out=root/"fresh"
            emit(ROOT,out)
            m=json.loads((out/"manifest.json").read_text())
            self.assertEqual(m["native_status"],"not_run")
            rows=(out/"SHA256SUMS").read_text().splitlines()
            self.assertEqual(len(rows),len(m["files"])+1)
            for row in rows:
                h,name=row.split("  ",1)
                self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(),h)
            for name,desc in m["files"].items():
                b=(out/name).read_bytes()
                self.assertEqual(desc,{"sha256":hashlib.sha256(b).hexdigest(),"bytes":len(b)})
            with self.assertRaises(FileExistsError):
                emit(ROOT,out)
            # Tamper with any single upstream pin. Fail before creating output.
            mirror=root/"mirror"
            for name in PINS:
                p=mirror/name
                p.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(ROOT/name,p)
            for name in PINS:
                p=mirror/name
                old=p.read_bytes()
                p.write_bytes(old+b"\n")
                with self.assertRaises(ValueError):
                    emit(mirror,root/"refused")
                self.assertFalse((root/"refused").exists())
                p.write_bytes(old)

if __name__ == "__main__":
    unittest.main()
