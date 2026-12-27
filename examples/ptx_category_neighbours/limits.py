#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""What the row compiler refused while neighbours.pl was written, as the
compiler says it today: each clause as it was first tried. From the repo root:

    python3 examples/ptx_category_neighbours/limits.py
"""

import run

TRIES = {
    # The score straight from the size, without a column for it.
    "integer division": ("score/3", """
:- mode(score(+, +, -)).
:- ptx_id_inputs(score/3, [1, 2]).
score(X, Y, S) :-
    aggregate_all(sum(V), ( broader(X, P, W, _), broader(Y, Q, _, _), Q =:= P, V is 5040 // W ), S).
"""),
    # Is P a parent of Y? A key of two IDs is a table of N * N cells.
    "a key of two IDs": ("score/3", """
:- mode(score(+, +, -)).
:- ptx_id_inputs(score/3, [1, 2]).
score(X, Y, S) :- aggregate_all(sum(V), ( broader(X, P, _, V), broader(Y, P, _, _) ), S).
"""),
    # Skip a category that is already in the top two.
    "a disjunction": ("two/5", """
:- mode(two(+, -, -, -, -)).
:- ptx_id_inputs(two/5, [1]).
two(X, A, WA, B, WB) :-
    findall(P-W, broader(X, P, W, _), L), foldl(low2, L, t(0, 99999, 0, 99999), t(A, WA, B, WB)).
low2(P-W, t(A, WA, B, WB), t(A1, WA1, B1, WB1)) :-
    (   ( P =:= A ; P =:= B ) -> A1 = A, WA1 = WA, B1 = B, WB1 = WB
    ;   W < WA -> A1 = P, WA1 = W, B1 = A, WB1 = WA
    ;   W < WB -> A1 = A, WA1 = WA, B1 = P, WB1 = W
    ;   A1 = A, WA1 = WA, B1 = B, WB1 = WB
    ).
"""),
    # A sorted top two as one clause per case.
    "a fold step in clauses": ("two/5", """
:- mode(two(+, -, -, -, -)).
:- ptx_id_inputs(two/5, [1]).
two(X, A, WA, B, WB) :-
    findall(P-W, broader(X, P, W, _), L), foldl(low2, L, t(0, 99999, 0, 99999), t(A, WA, B, WB)).
low2(P-W, t(A, WA, _, _), t(P, W, A, WA)) :- W < WA.
low2(P-W, t(A, WA, _, WB), t(A, WA, P, W)) :- W >= WA, W < WB.
low2(_-W, t(A, WA, B, WB), t(A, WA, B, WB)) :- W >= WB.
"""),
    # The same list handed to a helper that scores one candidate.
    "a list passed to a helper": ("best/3", """
:- mode(best(+, -, -)).
:- ptx_id_inputs(best/3, [1]).
best(X, Y, S) :-
    findall(P-V, broader(X, P, _, V), LX), findall(Q, broader(X, Q, _, _), Qs),
    foldl(better(LX), Qs, 0-0, Y-S).
better(LX, Y, Y0-S0, Y1-S1) :-
    aggregate_all(sum(V), ( broader(Y, Q, _, _), member(Q-V, LX) ), S),
    ( S > S0 -> Y1 = Y, S1 = S ; Y1 = Y0, S1 = S0 ).
"""),
    # near3 over every parent's children, not only the closest one's.
    "every parent's children": ("wide3/7", """
:- mode(wide3(+, -, -, -, -, -, -)).
:- ptx_id_inputs(wide3/7, [1]).
wide3(X, A, SA, B, SB, C, SC) :-
    findall(P-V, broader(X, P, _, V), LX),
    findall(Y-S,
            ( member(P1-_, LX), narrower(P1, Y), Y =\\= X,
              aggregate_all(sum(V2), ( broader(Y, Q, _, _), member(Q-V2, LX) ), S) ),
            Scored),
    foldl(top3, Scored, t(0, 0, 0, 0, 0, 0), t(A, SA, B, SB, C, SC)).
"""),
}


def main() -> None:
    for data, preds in (("wide_enwiki", TRIES), ("wide_simplewiki", {"near3 as it is": ("near3/8", "")})):
        g = run.C.load(data)
        facts, text = g.facts(32), g.program(32)
        for what, (pred, clauses) in preds.items():
            try:
                run.R.lower([], pred, facts, program_text=text + clauses)
                said = "compiles now"
            except run.R.Refused as exc:
                said = str(exc)
            print(f"{data}, {what}: {said}", flush=True)


if __name__ == "__main__":
    main()
