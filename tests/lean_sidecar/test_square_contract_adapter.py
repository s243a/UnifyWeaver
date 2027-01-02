#!/usr/bin/env python3
"""Offline native proof replay of the exact shared-contract adapter output."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

if not __debug__:
    raise SystemExit("Run without Python optimization: assertions are test gates")
if len(sys.argv) != 2:
    raise SystemExit("Usage: test_contract_adapter.py NEW_LOG_DIR")

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1]).resolve()
OUT.mkdir(parents=True, exist_ok=False)
SWI = shutil.which(os.environ.get("SWIPL", "swipl"))
LEAN = shutil.which(os.environ.get("LEAN", "lean"))
assert SWI and LEAN, "Set SWIPL and LEAN to the local pinned toolchains"
SHA = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run(label, argv, cwd, env=None, expect=0):
    p = subprocess.run(argv, cwd=cwd, env=env, capture_output=True, timeout=90)
    (OUT / (label + ".stdout")).write_bytes(p.stdout)
    (OUT / (label + ".stderr")).write_bytes(p.stderr)
    (OUT / (label + ".exit")).write_text(str(p.returncode) + "\n")
    assert p.returncode == expect, (label, p.returncode, p.stderr, p.stdout)
    return p

swi_version = run("swipl-version", [SWI, "-q", "-f", "none", "-g",
    "current_prolog_flag(version_data,V),write_canonical(V),nl", "-t", "halt"], ROOT).stdout.decode().strip()
lean_version = run("lean-version", [LEAN, "--version"], ROOT).stdout.decode().strip()
assert swi_version == "swi(9,2,9,[])", swi_version
assert lean_version == "Lean (version 4.19.0, x86_64-unknown-linux-gnu, commit 6caaee842e94, Release)", lean_version
(OUT / "toolchains.txt").write_text(f"{swi_version}\nInvoked SWI SHA-256 {SHA(SWI)}\n"
                                   f"{lean_version}\nInvoked Lean SHA-256 {SHA(LEAN)}\n")
api = run("api", [SWI, "-q", "-f", "none", "-g",
                  "run_tests(lean_square_contract_adapter,[summary(S)]),write_canonical(S),nl,"
                  "get_dict(total,S,9),get_dict(passed,S,9),get_dict(failed,S,0),"
                  "get_dict(timeout,S,0),get_dict(blocked,S,0),get_dict(fixme,S,0)",
                  "-t", "halt",
                  "tests/lean_sidecar/test_square_contract_adapter.pl"], ROOT)
assert b"ERROR:" not in api.stderr + api.stdout
assert api.stdout.strip() == b"plunit{blocked:0,failed:0,fixme:0,passed:9,timeout:0,total:9}"

# No text supplied by the caller becomes a Prolog goal. The fixtures below
# are read as bytes, and the only variable in the goal string is a fixed
# package-part name selected from the local tuple.
goal = (
    "use_module('src/unifyweaver/targets/lean_contract_adapter'),"
    "use_module(library(readutil),[read_file_to_codes/3]),"
    "read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.pl',S,[type(binary)]),"
    "read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.contract',M,[type(binary)]),"
    "lean_contract_package(sum_squares_to_pilot,sum_squares_to/2,S,M,R),"
    "R=contract_sidecar(v1,_,_,target_mapping(lean,mathematical_nat_only,"
    "model('UW_sum_squares_to.model'),theorem('UW_sum_squares_to.six_model')),"
    "verification(not_checked),package(sum_squares_to/2,sum_squares_to_nat,Files)),"
    "memberchk(file('{part}',Text),Files),"
    "set_stream(user_output,encoding(utf8)),format('~s',[Text])"
)
for part in ("lean-toolchain", "Pilot.lean", "UW_sum_squares_to.lean"):
    r = run("adapter-" + part, [SWI, "-q", "-f", "none", "-g", goal.format(part=part),
                               "-t", "halt"], ROOT)
    assert not r.stderr and r.stdout
    (OUT / part).write_bytes(r.stdout)
    # Cross-check each emitted part against the existing separate profile.
    old_part = {"lean-toolchain": "toolchain", "Pilot.lean": "library",
                "UW_sum_squares_to.lean": "model"}[part]
    old = run("direct-" + part, [SWI, "-q", "-f", "none", "-s",
        "tests/lean_sidecar/emit_cli.pl", "--", "--profile", "sum_squares_to_nat",
        "--source", "tests/source_contracts/fixtures/sum_squares_to.pl", "--part", old_part], ROOT)
    assert not old.stderr and old.stdout == r.stdout
assert (OUT/"lean-toolchain").read_bytes() == b"leanprover/lean4:v4.19.0\n"
assert SHA(OUT/"Pilot.lean") == "06cca51310428070dd43101de92df887d2ef4e4ed9a195ec8d2a2563e5b258fd"

# Independent consumer asks for the exact contracted formula - not merely
# whether some theorem happens to have the named declaration.
(OUT / "ContractConsumer.lean").write_text("""import UW_sum_squares_to
set_option autoImplicit false
set_option warningAsError true

theorem contract_model_base : UW_sum_squares_to.model 0 = 0 :=
  UW_sum_squares_to.model_base

theorem contract_model_step (n : Nat) :
    UW_sum_squares_to.model (n + 1) = (n + 1) * (n + 1) + UW_sum_squares_to.model n :=
  UW_sum_squares_to.model_step n

theorem contract_math (n : Nat) :
    6 * UW_sum_squares_to.model n = n * (n + 1) * (2 * n + 1) :=
  UW_sum_squares_to.six_model n
""", encoding="utf-8")
env = dict(os.environ, LEAN_PATH=str(OUT))
for name in ("Pilot", "UW_sum_squares_to", "ContractConsumer"):
    r = run("kernel-" + name, [LEAN, "-o", name + ".olean", name + ".lean"], OUT, env)
    assert not r.stderr and not r.stdout
    assert (OUT / (name + ".olean")).stat().st_size > 0

names = ["UW_sum_squares_to.model", "UW_sum_squares_to.model_base", "UW_sum_squares_to.model_step",
         "UW_sum_squares_to.six_model", "UW_sum_squares_to.polynomial_step", "contract_model_base", "contract_model_step",
         "contract_math"]
(OUT / "Audit.lean").write_text("import ContractConsumer\n" +
    "".join(f"#print axioms {name}\n" for name in names), encoding="utf-8")
audit = run("axioms", [LEAN, "Audit.lean"], OUT, env)
assert not audit.stderr
expected = [f"'{name}' does not depend on any axioms" for name in names]
assert audit.stdout.decode().splitlines() == expected, audit.stdout.decode()

# Native negative controls are intentionally ill-typed Lean proof consumers;
# they use only the fixed reviewed generated model, never source text as code.
(OUT / "WrongFormula.lean").write_text("""import UW_sum_squares_to
theorem wrong (n : Nat) : 7 * UW_sum_squares_to.model n = n * (n + 1) * (2 * n + 1) :=
  UW_sum_squares_to.six_model n
""", encoding="utf-8")
(OUT / "MissingTheorem.lean").write_text("""import UW_sum_squares_to
#check UW_sum_squares_to.nonexistent_contract
""", encoding="utf-8")
wrong = run("negative-formula", [LEAN, "WrongFormula.lean"], OUT, env, expect=1)
assert b"type mismatch" in (wrong.stdout + wrong.stderr).lower()
missing = run("negative-missing", [LEAN, "MissingTheorem.lean"], OUT, env, expect=1)
assert b"unknown identifier" in (missing.stdout + missing.stderr).lower()

files = ["lean-toolchain", "Pilot.lean", "UW_sum_squares_to.lean", "ContractConsumer.lean",
         "Audit.lean", "WrongFormula.lean", "MissingTheorem.lean",
         "Pilot.olean", "UW_sum_squares_to.olean", "ContractConsumer.olean"]
(OUT / "emitted.sha256").write_text("".join(f"{SHA(OUT/f)}  {f}\n" for f in files))
print("PASS: exact adapter/direct package parity, native model and consumer, "
      "8 axiom-free declarations, 2 kernel rejection controls")
