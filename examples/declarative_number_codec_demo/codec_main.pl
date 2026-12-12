% codec_main.pl - SWI-Prolog side of the number codec demo.
%
%   swipl codec_main.pl generate SEED OUTDIR
%       Loads codec_spec.pl, writes OUTDIR/codec.py (generated from the
%       declaration by declarative_number_codec.pl) and
%       OUTDIR/reference.json (SWI's results for every check).
%
% Any error exits with status 1.

% demo_data is loaded first: its lambdas share variables with their
% clause only when they are not expanded at compile time, and loading
% library(yall) before it makes SWI expand (and copy) them.
:- use_module('../declarative_model_demo/demo_data').
:- use_module('../../src/unifyweaver/targets/wam_circuit_ancestry',
              [anc_forest_info/4, anc_parent/3]).
:- use_module(library(main)).
:- use_module(library(http/json)).
:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module(library(yall)).
:- use_module('../../src/unifyweaver/targets/declarative_number_codec').

:- initialization(main, main).

:- prolog_load_context(directory, Dir), assertz(demo_dir(Dir)).

spec_module(dnc_demo_spec).

load_spec(M) :-
    spec_module(M),
    demo_dir(Dir),
    directory_file_path(Dir, 'codec_spec.pl', F),
    load_files(M:F, []).

main(['generate', SeedA, OutDir]) :- !,
    atom_number(SeedA, Seed),
    load_spec(M),
    dnc_generate_python(M, dist, Py),
    make_directory_path(OutDir),
    directory_file_path(OutDir, 'codec.py', PyFile),
    write_file(PyFile, Py),
    reference(M, Seed, Ref),
    directory_file_path(OutDir, 'reference.json', JFile),
    write_json(JFile, Ref).
main(Args) :-
    format(user_error, "usage: generate SEED OUTDIR~n got ~q~n", [Args]),
    halt(2).

reference(M, Seed, Ref) :-
    dnc_resolved_layout(M, dist, residue(Ms, Cs)),
    M:number_class(dist, grid(Lo, Hi)),
    findall(Rows, ( between(Lo, Hi, X), dnc_encode(M, dist, X, Ps),
                    maplist([C-S, [C, S]]>>true, Ps, Rows) ), Table),
    (   forall(between(Lo, Hi, X),
               ( dnc_encode(M, dist, X, P), dnc_decode(M, dist, P, value(X)) ))
    ->  RoundTrip = true ; RoundTrip = false
    ),
    substitutions(M, SubTotal, SubRefused, SubReasons),
    counterexample(M, Counter),
    findall(_{case: Name, result: R},
            ( refusal_case(Name, M, Pairs), decode_text(M, Pairs, R) ),
            Refusals),
    findall(_{x: X, result: R},
            ( member(X, [-1, 1000]), encode_text(M, X, R) ), Overflow),
    tree_pairs(M, Seed, Parents, Tree),
    Ref = _{ layout: _{moduli: Ms, check_moduli: Cs, lo: Lo, hi: Hi},
             encode_table: Table,
             round_trip: RoundTrip,
             substitutions: _{total: SubTotal, refused: SubRefused,
                              reasons: SubReasons},
             counterexample: Counter,
             refusals: Refusals,
             overflow: Overflow,
             parents: Parents,
             tree: Tree }.

% Every single-residue substitution: one component moved to another of
% its levels.
substitutions(M, Total, Refused, Reasons) :-
    dnc_resolved_layout(M, dist, residue(Ms, Cs)),
    append(Ms, Cs, Periods),
    M:number_class(dist, grid(Lo, Hi)),
    findall(Kind,
            ( between(Lo, Hi, X), dnc_encode(M, dist, X, P0),
              nth1(I, Periods, P), P1 is P - 1, between(0, P1, R),
              R =\= (X - Lo) mod P,
              level_pair(P, R, NewPair),
              replace_nth1(I, P0, NewPair, P2),
              dnc_decode(M, dist, P2, Res),
              result_kind(Res, Kind) ),
            Kinds),
    length(Kinds, Total),
    include(\=(value), Kinds, RefusedKinds),
    length(RefusedKinds, Refused),
    msort(Kinds, Sorted),
    clumped(Sorted, Clumps),
    maplist([K-N, _{kind: K, count: N}]>>true, Clumps, Reasons).

result_kind(value(_), value).
result_kind(refused(Why), K) :- functor(Why, K, _).

% 0 with its mod-13 and mod-17 residues replaced by 77's.
counterexample(M, _{result: R}) :-
    dnc_encode(M, dist, 0, [A7, A11, _, _]),
    R13 is 77 mod 13, R17 is 77 mod 17,
    level_pair(13, R13, P13), level_pair(17, R17, P17),
    decode_text(M, [A7, A11, P13, P17], R).

level_pair(P, R, C-S) :- A is 2 * pi * R / P, C is cos(A), S is sin(A).

replace_nth1(I, L0, E, L) :- nth1(I, L0, _, Rest), nth1(I, L, E, Rest).

% The refusal cases, and the stable-norm regressions. run_demo.py builds
% the same inputs by name.
refusal_case(empty, _, []).
refusal_case(three_pairs, M, T) :- dnc_encode(M, dist, 5, [_ | T]).
refusal_case(five_pairs, M, P) :-
    dnc_encode(M, dist, 5, P0), append(P0, [1.0-0.0], P).
refusal_case(nan_component, M, [N-0.0 | T]) :-
    dnc_encode(M, dist, 5, [_ | T]), N is nan.
refusal_case(zero_pair, M, [0.0-0.0 | T]) :- dnc_encode(M, dist, 5, [_ | T]).
refusal_case(half_bin_tie, M, [C-S | T]) :-
    dnc_encode(M, dist, 5, [_ | T]),
    A is 2 * pi * 0.5 / 7, C is cos(A), S is sin(A).
refusal_case(huge_finite, M, [1.0e308-1.0e308 | T]) :-
    dnc_encode(M, dist, 5, [_ | T]).
refusal_case(huge_finite_scaled, M, [C-S | T]) :-
    dnc_encode(M, dist, 5, [C0-S0 | T]), C is C0 * 1.5e308, S is S0 * 1.5e308.

decode_text(M, Pairs, Text) :-
    dnc_decode(M, dist, Pairs, R),
    format(string(Text), "~q", [R]).

encode_text(M, X, Text) :-
    catch(( dnc_encode(M, dist, X, _), Text = "encoded" ),
          error(E, _),
          format(string(Text), "~q", [E])).

% Every (true home, candidate) pair of the seeded #4452 forest: the exact
% distance, and the teacher's distance decoded from its code, clean and
% with one residue corrupted.
tree_pairs(M, Seed, Parents, Tree) :-
    dm_demo_build(Seed, []),
    dm_demo_forest(F),
    anc_forest_info(F, N, _, _),
    findall(P, ( between(1, N, V), anc_parent(F, V, P) ), Parents),
    findall(_{query: Q, home: G, candidate: C, dist: D,
              clean: Clean, corrupted: Corrupt, corrupted_decode: CText},
            ( dm_demo_data:true_folder(Q, G),
              between(1, N, C),
              dm_demo_data:tree_dist(C, G, D),
              dnc_encode(M, dist, D, Code),
              teacher_dist_from_code(M, C, G, Code, Clean),
              corrupt(Code, Bad),
              decode_text(M, Bad, CText),
              teacher_dist_from_code(M, C, G, Bad, Corrupt) ),
            Tree).

% The teacher's distance from its code, or from the exact counting spec
% when the code is refused. Never a guess.
teacher_dist_from_code(M, C, G, Pairs, D) :-
    dnc_decode(M, dist, Pairs, R),
    (   R = value(D) -> true
    ;   dm_demo_data:tree_dist(C, G, D)
    ).

% Move the mod-7 pair forward by one level.
corrupt([C-S | T], [C1-S1 | T]) :-
    A is atan2(S, C) + 2 * pi / 7, C1 is cos(A), S1 is sin(A).

write_file(File, Text) :-
    setup_call_cleanup(open(File, write, S), write(S, Text), close(S)).

write_json(File, Dict) :-
    setup_call_cleanup(open(File, write, S),
                       json_write_dict(S, Dict, [width(0)]),
                       close(S)).
