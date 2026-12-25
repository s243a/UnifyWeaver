#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A structure filter as one row predicate: does document D state type(agent, theme)?

    python3 prototypes/bounded_grammar_probe/structure_verdict.py

Lowered by today's row compiler and compared with its SWI oracle. R = 1: some
event matches under its only reading. R = 2: the document is covered and no
reading of any event matches. R = 0: unknown, keep the candidate. A word with
one reading here has a complete reading list; the real table must carry that
as a bit (proposal, section 5).
"""
import random, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/unifyweaver/targets"))
from wam_circuit_py import ptx_rows as R

P=r"""
:- ptx_id_domain(40).
:- ptx_table(ev/2, [max_answers(4), ids([2])]).
:- ptx_table(etype/2, [key([1])]).
:- ptx_table(agent/2, [key([1]), ids([2])]).
:- ptx_table(theme/2, [key([1]), ids([2])]).
:- ptx_table(reading/2, [max_answers(3), ids([2])]).
:- ptx_table(covered/1, [key([1])]).
possible(D, V, A, T) :- ev(D, E), etype(E, V), agent(E, X), reading(X, A), theme(E, Y), reading(Y, T).
certain(D, V, A, T) :- ev(D, E), etype(E, V), agent(E, X), only(X, A), theme(E, Y), only(Y, T).
only(X, C) :- reading(X, C), aggregate_all(count, reading(X, _), 1).
:- mode(verdict(+, +, +, +, -)).
:- ptx_id_inputs(verdict/5, [1, 3, 4]).
verdict(D, V, A, T, R) :-
    aggregate_all(count, certain(D, V, A, T), S),
    aggregate_all(count, possible(D, V, A, T), N),
    ( S >= 1 -> R = 1 ; N >= 1 -> R = 0 ; covered(D) -> R = 2 ; R = 0 ).
"""
r=random.Random(5); f=[]; e=0
for d in range(1,11):
    for _ in range(r.randrange(1,4)):
        e+=1
        f+=[f"ev({d},{e}).",f"etype({e},{r.randrange(1,3)}).",f"agent({e},{r.randrange(1,20)}).",f"theme({e},{r.randrange(1,20)})."]
    if r.random()<.6: f.append(f"covered({d}).")
for x in range(1,20):
    for c in r.sample(range(1,5),r.choice([1,1,1,2,3])): f.append(f"reading({x},{c}).")
rows=[[d,v,a,t] for d in range(1,11) for v in(1,2) for a in range(1,5) for t in range(1,5) ]
F='\n'.join(f); ex=R.lower([],'verdict/5',F,program_text=P); rp=R.RowPredicate(ex)
g=rp.run_cpu(rows); w=R.oracle([],'verdict/5',F,rows,program_text=P)
if not len(rows)==len(g)==len(w) or not all(R.same_result(a,b) for a,b in zip(g,w)): raise SystemExit('mismatch with the SWI oracle')
print('rows',len(rows),'ops',len(ex['case']['ops']),'verdicts',dict(Counter(x['outputs'][0] for x in g)))
