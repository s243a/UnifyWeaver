% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% span/2 and closest/2 when links change, and what of it runs on the processor
% and what on the card. Read after span.pl and closest.pl.
% docs/proposals/PTX_CLOSURE_SEARCH_DESIGN.md; ptx_closure_search.pl reads it.

% ---- 1. The counts after a change -----------------------------------------
% gone/2 and come/2: the links that are there on one side only, as sets. A link
% that is there twice and loses one is in neither.
:- dynamic(gone/2).
:- dynamic(come/2).

after(C, P) :- broader(C, P), \+ gone(C, P).
after(C, P) :- come(C, P).

seed(C) :- gone(C, _).
seed(C) :- come(C, _).

% Whose place in somebody's count can change.
:- table affected/1.
affected(D) :- seed(D).
affected(D) :- affected(P), broader(D, P).

% below/2 for those only, before and after.
:- table old/2.
old(P, D) :- broader(D, P), affected(D).
old(P, D) :- broader(C, P), old(C, D).

:- table new/2.
new(P, D) :- after(D, P), affected(D).
new(P, D) :- after(C, P), new(C, D).

lost(P, N) :- aggregate_all(count, ( old(P, D), \+ old(D, P) ), N).
won(P, N) :- aggregate_all(count, ( new(P, D), \+ new(D, P) ), N).

:- mode(span_after(+, -)).
span_after(P, N) :- span(P, N0), lost(P, L), won(P, W), N is N0 - L + W.

% ---- 2. Where each part runs ----------------------------------------------
% run(Build, Predicates, Side, Methods): the first method that fits an update
% is taken, and what isn't named here doesn't happen. search(K) fits up to K
% affected categories. add fits while the changed part is small enough (Live's
% `share`), and recount is span/2 from scratch, where its own line says.
%
% kept(Build, Tables, Owner, Copies): what stays from one update to the next.
% The owner's is the truth.

% Everything on the processor.
run(cpu, [after/2, seed/1], cpu, [rows]).
run(cpu, [affected/1],      cpu, [search]).
run(cpu, [old/2, new/2],    cpu, [search(64), sweep]).
run(cpu, [lost/2, won/2],   cpu, [count]).
run(cpu, [span_after/2],    cpu, [add, recount]).
run(cpu, [span/2],          cpu, [sweep]).
run(cpu, [closest/2],       cpu, [pick]).
kept(cpu, [broader/2, children/2, span/2], cpu, []).

% The counts on the processor and the picks on the card, which has copies of
% the tables and no sweep to do.
run(cpu_counts, [after/2, seed/1], cpu, [rows]).
run(cpu_counts, [affected/1],      cpu, [search]).
run(cpu_counts, [old/2, new/2],    cpu, [search(64), sweep]).
run(cpu_counts, [lost/2, won/2],   cpu, [count]).
run(cpu_counts, [span_after/2],    cpu, [add, recount]).
run(cpu_counts, [span/2],          cpu, [sweep]).
run(cpu_counts, [closest/2],       gpu, [pick]).
kept(cpu_counts, [broader/2, children/2, span/2], cpu, [gpu]).

% The sweeps and the picks on the card, as in PTX_SWEEP_DIFFS_DESIGN.md.
run(cpu_gpu, [after/2, seed/1], cpu, [rows]).
run(cpu_gpu, [affected/1],      cpu, [search]).
run(cpu_gpu, [old/2, new/2],    gpu, [sweep]).
run(cpu_gpu, [lost/2, won/2],   gpu, [count]).
run(cpu_gpu, [span_after/2],    cpu, [add, recount]).
run(cpu_gpu, [span/2],          gpu, [sweep]).
run(cpu_gpu, [closest/2],       gpu, [pick]).
kept(cpu_gpu, [broader/2, children/2, span/2], cpu, [gpu]).
