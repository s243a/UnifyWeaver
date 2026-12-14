:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% CPU spike. A phase pair is represented as Real-Imaginary.
:- module(tree_distance_phases, [
    prepare_tree/2, distance_code/4, distance_integer/4, decode_distance/2
]).
:- use_module(library(apply)).
:- use_module(library(error)).
:- use_module('../../src/unifyweaver/targets/declarative_number_codec').
:- use_module('../../src/unifyweaver/targets/wam_circuit_ancestry',
              [anc_forest_from_parents/2, anc_forest_info/4]).

% Use the same declaration as the existing encode/decode demo, not a new layout.
:- include('../declarative_number_codec_demo/codec_spec.pl').

% Immutable lookup tables: each row is a root-first path and its depth code.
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

encode_depth(D, Code) :-
    dnc_encode(tree_distance_phases, dist, D, Code).

build_rows([], _, _, _).
build_rows([Parent|Ps], Node, Rows, DepthCodes) :-
    ( Parent =:= 0 -> Path = [Node], Depth = 0
    ; arg(Parent, Rows, row(Prefix, ParentDepth, _)),
      append(Prefix, [Node], Path),
      Depth is ParentDepth + 1
    ),
    I is Depth + 1,
    arg(I, DepthCodes, Code),
    arg(Node, Rows, row(Path, Depth, Code)),
    Next is Node + 1,
    build_rows(Ps, Next, Rows, DepthCodes).

% Resolve known, in-range IDs to rows and compute LCA structurally.
node_pair(tree(N, Rows), A, B, RA, RB, RLCA) :-
    node_row(A, N, Rows, RA),
    node_row(B, N, Rows, RB),
    RA = row(PA, _, _), RB = row(PB, _, _),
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
    node_pair(Tree, A, B, row(_, DA, _), row(_, DB, _), row(_, DL, _)),
    Distance is DA + DB - 2 * DL.

% No scalar distance, angle extraction or decode inside this step.
distance_code(Tree, A, B, Code) :-
    node_pair(Tree, A, B, row(_, _, CA), row(_, _, CB), row(_, _, CL)),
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
