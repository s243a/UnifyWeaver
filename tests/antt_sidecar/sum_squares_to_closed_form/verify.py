#!/usr/bin/env python3
"""Static and finite arithmetic/source checks only, not an AnTT proof checker."""
from pathlib import Path
import argparse
import subprocess

HERE = Path(__file__).resolve().parent
PACKAGE = HERE / "positive/package"
SOURCE = HERE / "source.pl"


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def replace_only(text, before, after):
    require(text.count(before) == 1, "expected one exact mutation")
    return text.replace(before, after, 1)


def static_checks():
    model = (PACKAGE / "src/Model.antt").read_text()
    proof = (PACKAGE / "src/ClosedForm.antt").read_text()
    consumer = (PACKAGE / "src/Consumer.antt").read_text()
    require((PACKAGE / "src/Lib.antt").read_text() ==
            "pub mod Model\nmod Consumer\npub mod ClosedForm\nmod ProofConsumer\n",
            "module wiring")
    require(model.count("unfolding sum_squares_to\n") == 2,
            "only local equation proof unfolds Model")
    for f in ("Consumer.antt", "ClosedForm.antt", "ProofConsumer.antt"):
        lines = (PACKAGE / "src" / f).read_text().splitlines()
        require(not any(line.strip().startswith(("unfold", "axiom")) for line in lines),
                "consumer/proof cannot unfold Model or introduce axioms")
    require((HERE / "controls/omitted_induction.antt").read_text() == replace_only(
        proof, "(sum_squares_six n)", "sum_squares_to_base"), "induction mutation")
    require((HERE / "controls/wrong_formula.antt").read_text() == replace_only(
        proof, "≡ n * suc n * suc (two * n)\n",
        "≡ n * suc n * (two * n)\n"), "formula mutation")
    require((HERE / "controls/opaque_consumer.antt").read_text() == replace_only(
        replace_only(consumer, "from std.Path use ◌≡◌",
                     "from std.Path use refl, ◌≡◌"),
        "base_again = sum_squares_to_base", "base_again = refl"), "opacity mutation")
    print("STATIC: module wiring, three exact mutations, no consumer/proof unfolding", flush=True)


def arithmetic():
    total = 0
    for n in range(1001):
        total += n * n
        m, k, a = n + 1, n + 2, 2 * n + 1
        require(a + k == 3 * m, "linear factor")
        require(2 * a + 2 * k == 6 * m, "linear terms")
        require(n * a + 6 * m == k * (2 * m + 1), "quadratic step")
        require(6 * m * m + n * m * a == m * k * (2 * m + 1), "cubic step")
        require(6 * total == n * m * a, "closed-form finite check")
    print("FINITE PYTHON: 1001 arithmetic samples (not AnTT execution)", flush=True)


def finite_prolog(swipl):
    goal = ("forall((between(0,128,N);member(N,[256,1000])),"
            "(findall(S,sum_squares_to(N,S),L),L=[Actual],"
            "6*Actual=:=N*(N+1)*(2*N+1),"
            "format('oracle ~d ~d~n',[N,Actual]))),"
            "sum_squares_to(5,55),\\+sum_squares_to(5,54),"
            "\\+sum_squares_to(-1,_),\\+sum_squares_to(-2,_),halt(0)")
    subprocess.run([swipl, "-q", "-s", str(SOURCE), "-g", goal, "-t", "halt(1)"], check=True)
    print("FINITE SWI: 131 identity samples, known right/wrong outputs, two negative-N refusals",
          flush=True)


def grammar(swipl, parser):
    files = sorted((PACKAGE / "src").glob("*.antt")) + sorted((HERE / "controls").glob("*.antt"))
    require(len(files) == 8, "expected eight syntax inputs")
    goal = ("current_prolog_flag(argv,Files),"
            "forall(member(F,Files),(read_file_to_string(F,T,[encoding(utf8)]),"
            "antt_syntax:antt_check_text(T,R),format('MARACA ~w ~w~n',[F,R]),R==ok)),halt(0)")
    subprocess.run([swipl, "-q", "-s", str(parser), "-g", goal, "-t", "halt(1)", "--",
                    *map(str, files)], check=True)
    print("MARACA: eight inputs syntax-only; no proof claims", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--swipl", default="swipl")
    parser.add_argument("--parser", type=Path,
                        help="exact pinned maraca-pl/prolog/antt_syntax.pl")
    parser.add_argument("--static-only", action="store_true",
                        help="skip unavailable SWI/Maraca (not a complete replay)")
    args = parser.parse_args()
    if not args.static_only and args.parser is None:
        parser.error("--parser required unless --static-only")
    static_checks()
    arithmetic()
    if not args.static_only:
        finite_prolog(args.swipl)
        grammar(args.swipl, args.parser.resolve())
    else:
        print("SWI/Maraca: NOT RUN", flush=True)
    print("Native AnTT proof verdict is not established by this test.")


if __name__ == "__main__":
    main()
