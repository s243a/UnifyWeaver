#!/usr/bin/env python3
"""Static and finite Prolog/grammar checks only; not an AnTT proof checker."""
from pathlib import Path
import argparse
import subprocess

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / "positive/package"
GOLDEN = HERE.parent / "sum_to/golden"
SOURCE = HERE.parent / "inputs/sum_to.pl"


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def read(path):
    return path.read_bytes()


def replace_only(text, before, after):
    require(text.count(before) == 1, "expected one exact mutation")
    return text.replace(before, after, 1)


def static_checks():
    for rel in ("antt-project.json", "src/Model.antt", "src/Consumer.antt"):
        require(read(PACKAGE / rel) == read(GOLDEN / rel), rel)
    require(read(PACKAGE / "src/Lib.antt") ==
            read(GOLDEN / "src/Lib.antt") +
            b"pub mod ClosedForm\nmod ProofConsumer\n", "module wiring")
    proof = read(PACKAGE / "src/ClosedForm.antt")
    require(read(HERE / "controls/omitted_induction.antt") == replace_only(
        proof, b"(sum_to_twice n)", b"sum_to_base"), "induction control")
    require(read(HERE / "controls/wrong_formula.antt") == replace_only(
        proof, "≡ n * suc n\n".encode(), "≡ n * n\n".encode()), "formula control")
    require(b"unfolding" not in b"\n".join(
        line for line in proof.splitlines() if not line.startswith(b"--")),
        "closed-form theorem must use opaque Model's exported equations")
    print("STATIC: 3 prior golden bytes, Lib wiring, 2 exact mutations, no unfolding directives", flush=True)


def finite_prolog(swipl):
    goal = ("forall((between(0,128,N);member(N,[256,1000])),"
            "(findall(S,sum_to(N,S),L),L=[Actual],2*Actual=:=N*(N+1),"
            "format('oracle ~d ~d~n',[N,Actual]))),"
            "\\+sum_to(-1,_),\\+sum_to(-2,_),halt(0)")
    subprocess.run([swipl, "-q", "-s", str(SOURCE), "-g", goal, "-t", "halt(1)"], check=True)
    print("FINITE SWI: 131 mathematical identity samples, two negative-N refusals", flush=True)


def grammar(swipl, parser):
    files = sorted((PACKAGE / "src").glob("*.antt")) + sorted((HERE / "controls").glob("*.antt"))
    require(len(files) == 7, "expected seven syntax inputs")
    goal = ("current_prolog_flag(argv,Files),"
            "forall(member(F,Files),(read_file_to_string(F,T,[encoding(utf8)]),"
            "antt_syntax:antt_check_text(T,R),format('MARACA ~w ~w~n',[F,R]),R==ok)),halt(0)")
    subprocess.run([swipl, "-q", "-s", str(parser), "-g", goal, "-t", "halt(1)", "--",
                    *map(str, files)], check=True)
    print("MARACA: seven inputs syntax-only; no proof claims", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swipl", default="swipl")
    parser.add_argument("--parser", type=Path, required=True,
                        help="exact pinned maraca-pl/prolog/antt_syntax.pl")
    args = parser.parse_args()
    static_checks()
    finite_prolog(args.swipl)
    grammar(args.swipl, args.parser.resolve())
    print("Native AnTT proof verdict is not established by this test.")


if __name__ == "__main__":
    main()
