:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% CPU spike. A phase pair is represented as Real-Imaginary.
:- module(tree_distance_phases, [
    prepare_tree/2, distance_code/4, distance_integer/4, decode_distance/2,
    distance_batch/4, decode_single/2
]).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module('../../src/unifyweaver/targets/declarative_number_codec').
:- use_module('../../src/unifyweaver/targets/wam_circuit_ancestry',
              [anc_forest_from_parents/2, anc_forest_info/4]).

% Use the same declaration as the existing encode/decode demo, not a new layout.
:- include('../declarative_number_codec_demo/codec_spec.pl').

% Immutable lookup tables: each row is a root-first path and both depth codes.
% Parents must be topologically numbered and describe one rooted tree.
prepare_tree(Parents, tree(N, Rows)) :-
    anc_forest_from_parents(Parents, Forest),
    ( Parents = [0|Rest], \+ memberchk(0, Rest) -> true
    ; domain_error(single_rooted_tree, Parents)
    ),
    anc_forest_info(Forest, N, MaxDepth, _),
    number_class(dist, grid(0, Limit)),
    ( 2 * MaxDepth =< Limit -> true
    ; domain_error(tree_distance_range, MaxDepth)
    ),
    % Encode each distinct depth once, before scoring any node pair.
    findall(Code, (between(0, MaxDepth, D), encode_depth(D, Code)), Codes),
    compound_name_arguments(DepthCodes, depth_codes, Codes),
    functor(Rows, rows, N),
    build_rows(Parents, 1, Rows, DepthCodes).

encode_depth(D, codes(Code, Single)) :-
    dnc_encode(tree_distance_phases, dist, D, Code),
    % Unchecked period-1001 control, local to this example.
    Angle is 2 * pi * D / 1001,
    C is cos(Angle), S is sin(Angle),
    Single = [C-S].

build_rows([], _, _, _).
build_rows([Parent|Ps], Node, Rows, DepthCodes) :-
    ( Parent =:= 0 -> Path = [Node], Depth = 0
    ; arg(Parent, Rows, row(Prefix, ParentDepth, _, _)),
      append(Prefix, [Node], Path),
      Depth is ParentDepth + 1
    ),
    I is Depth + 1,
    arg(I, DepthCodes, codes(Code, Single)),
    arg(Node, Rows, row(Path, Depth, Code, Single)),
    Next is Node + 1,
    build_rows(Ps, Next, Rows, DepthCodes).

% Resolve known, in-range IDs to rows and compute LCA structurally.
node_pair(tree(N, Rows), A, B, RA, RB, RLCA) :-
    node_row(A, N, Rows, RA),
    node_row(B, N, Rows, RB),
    RA = row(PA, _, _, _), RB = row(PB, _, _, _),
    common_prefix(PA, PB, 0, LCA),
    arg(LCA, Rows, RLCA).

node_row(Node, N, Rows, Row) :-
    must_be(integer, Node),
    ( between(1, N, Node) -> arg(Node, Rows, Row)
    ; existence_error(tree_node, Node)
    ).

common_prefix([A|As], [B|Bs], Last, LCA) :-
    !,
    ( A =:= B -> common_prefix(As, Bs, A, LCA) ; LCA = Last ).
common_prefix(_, _, LCA, LCA).

% Exact-integer control: same ID checks, paths, and LCA as the phase path.
distance_integer(Tree, A, B, Distance) :-
    node_pair(Tree, A, B, row(_, DA, _, _), row(_, DB, _, _), row(_, DL, _, _)),
    Distance is DA + DB - 2 * DL.

% No scalar distance, angle extraction or decode inside this step.
distance_code(Tree, A, B, Code) :-
    node_pair(Tree, A, B, row(_, _, CA, _), row(_, _, CB, _), row(_, _, CL, _)),
    maplist(distance_component, CA, CB, CL, Code).

single_code(Tree, A, B, Code) :-
    node_pair(Tree, A, B, row(_, _, _, CA), row(_, _, _, CB), row(_, _, _, CL)),
    maplist(distance_component, CA, CB, CL, Code).

distance_component(A, B, C-S, Distance) :-
    complex_mul(A, B, Sum),
    NegS is -S,
    Conjugate = C-NegS,
    complex_mul(Conjugate, Conjugate, TwiceNegative),
    complex_mul(Sum, TwiceNegative, Distance).

complex_mul(A-B, C-D, X-Y) :-
    X is A*C - B*D,
    Y is A*D + B*C.

decode_distance(Code, Result) :-
    dnc_decode(tree_distance_phases, dist, Code, Result).

% The declared codec requires redundancy. For this test control only,
% reuse its internal per-component snap without changing layout validation.
decode_single(Code, Result) :-
    (   is_list(Code), Code = [Pair]
    ->  decode_policy(dist, Policy),
        memberchk(snap_margin(Margin), Policy),
        memberchk(min_radius(R0), Policy),
        declarative_number_codec:snap(Margin, R0, 1001, Pair, Snap),
        (   Snap = refused(Reason) -> Result = refused(Reason)
        ;   Snap = level(1000) -> Result = refused(out_of_grid(1000))
        ;   Snap = level(D), Result = value(D)
        )
    ;   Result = refused(pair_count(1))
    ).

%% distance_batch(+Tree, +Mode, +Pairs, -Results) is det.
%  Pairs are A-B in input order. Keep missing IDs local to their slot.
%  Bad argument types and preparation errors remain exceptions.
distance_batch(Tree, Mode, Pairs, Results) :-
    must_be(oneof([integer, single_phase, single_decoded, phase, decoded]), Mode),
    maplist(batch_pair(Tree, Mode), Pairs, Results).

batch_pair(Tree, Mode, A-B, Result) :-
    catch(pair_result(Mode, Tree, A, B, Result),
          error(existence_error(tree_node, Id), _),
          Result = error(existence_error(tree_node, Id))).

pair_result(integer, Tree, A, B, Distance) :-
    distance_integer(Tree, A, B, Distance).
pair_result(single_phase, Tree, A, B, Code) :-
    single_code(Tree, A, B, Code).
pair_result(single_decoded, Tree, A, B, Result) :-
    single_code(Tree, A, B, Code),
    decode_single(Code, Result).
pair_result(phase, Tree, A, B, Code) :-
    distance_code(Tree, A, B, Code).
pair_result(decoded, Tree, A, B, Result) :-
    distance_code(Tree, A, B, Code),
    decode_distance(Code, Result).
