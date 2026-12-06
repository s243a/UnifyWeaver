:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (@s243a)
%
% Tests for the wam_circuit target (registration step): compiling real
% WAM compiler output to Circuit IR, registry dispatch, rejection of
% unsupported instructions, and answer parity with Prolog itself.
%
% Usage:
%   swipl -q -g run_tests -t halt tests/test_wam_circuit_target.pl

:- use_module('../src/unifyweaver/targets/wam_circuit_target').
:- use_module('../src/unifyweaver/targets/wam_circuit_ir').
:- use_module('../src/unifyweaver/core/target_registry').
:- use_module(library(plunit)).
:- use_module(library(lists)).

% Fixture predicates (module user, the WAM compiler's default).
:- dynamic user:wct_color/1, user:wct_pair/2, user:wct_num/1,
           user:wct_same_value/2, user:wct_same/2, user:wct_colors/1,
           user:wct_mk/1, user:wct_q/2,
           user:wct_qatom/1, user:wct_qstr/1, user:wct_nilatom/1,
           user:wct_nil/1, user:wct_upper/1, user:wct_numatom/1.
% Constants whose types the WAM text must keep apart (see
% wam_target:quote_wam_constant/2): the atom '"hi"' vs the string "hi",
% the atom '[]' vs the empty list [], the atom 'A', the atom '42' vs 42.
user:wct_qatom('"hi"').
user:wct_qstr("hi").
user:wct_nilatom('[]').
user:wct_nil([]).
user:wct_upper('A').
user:wct_numatom('42').
user:wct_color(red).
user:wct_pair(a, b).
user:wct_same_value(a, a).
user:wct_num(42).
user:wct_same(X, X).
user:wct_colors(red).
user:wct_colors(green).
user:wct_mk(X) :- wct_q(X, X).
user:wct_q(_, _).

:- begin_tests(wam_circuit_target).

% ---------------------------------------------------------------------
% Registration
% ---------------------------------------------------------------------

test(registered_in_target_registry) :-
    target_exists(wam_circuit),
    target_family(wam_circuit, circuit),
    target_module(wam_circuit, wam_circuit_target),
    once(target_has_capability(wam_circuit, wam)).

test(registry_dispatch_compiles) :-
    compile_to_target(wam_circuit, wct_color/1, [], C),
    C.pred == wct_color/1,
    C.ops \== [].

% ---------------------------------------------------------------------
% Compilation of real WAM output
% ---------------------------------------------------------------------

test(fact_compiles_to_get_constant) :-
    compile_predicate_to_circuit(wct_color/1, [], C),
    C.instructions == [get_constant("red", "A1"), proceed],
    C.constants == [red-1],
    C.config.reg_size =:= 1.

test(two_constants_share_one_table) :-
    compile_predicate_to_circuit(wct_pair/2, [], C),
    C.constants == [a-1, b-2],
    C.config.reg_size =:= 2.

test(numbers_are_constants_distinct_from_atoms) :-
    compile_predicate_to_circuit(wct_num/1, [], C),
    C.constants == [42-1].

test(options_set_sizes) :-
    compile_predicate_to_circuit(wct_color/1, [heap_size(8), deref_k(3)], C),
    C.config.heap_size =:= 8,
    C.config.deref_k =:= 3.

% ---------------------------------------------------------------------
% Unsupported instructions are rejected, not partially compiled
% ---------------------------------------------------------------------

test(same_compiles_in_step_mode) :-
    compile_predicate_to_circuit(wct_same/2, [], C),
    C.mode == step,
    assertion(memberchk(get_variable(_, _), C.instructions)),
    assertion(memberchk(get_value(_, _), C.instructions)).

test(straight_line_rejects_get_variable,
     [throws(error(wam_circuit_unsupported(get_variable(_, _), wct_same/2), _))]) :-
    compile_predicate_to_circuit(wct_same/2, [circuit_mode(straight_line)], _).

test(rejects_choice_points,
     [throws(error(wam_circuit_unsupported(switch_on_constant(_), wct_colors/1), _))]) :-
    compile_predicate_to_circuit(wct_colors/1, [], _).

test(control_flow_compiles_allocate) :-
    compile_predicate_to_circuit(wct_mk/1, [], C),
    assertion(memberchk(allocate, C.instructions)),
    assertion(memberchk((user:wct_q/2)-_, C.entries)).

test(y_registers_encode_in_operands) :-
    compile_wam_items_to_circuit(p/1,
        [label("p/1"), allocate, get_constant("a", "Y1"), deallocate, proceed],
        [max_env(2)], C),
    cir_reg_y_base(YBase),
    nth0(1, C.code_a2, Enc),
    Enc =:= YBase + 0.

test(rejects_proceed_before_end_straight_line,
     [throws(error(wam_circuit_unsupported(proceed_not_last, p/1), _))]) :-
    compile_wam_items_to_circuit(p/1,
        [get_constant("a", "A1"), proceed, get_constant("b", "A1")],
        [circuit_mode(straight_line)], _).

% ---------------------------------------------------------------------
% Running: answers match Prolog
% ---------------------------------------------------------------------

test(run_ground_match_ok) :-
    compile_predicate_to_circuit(wct_color/1, [], C),
    wam_circuit_run(C, [red], ok, [red]).

test(run_ground_mismatch_fails) :-
    compile_predicate_to_circuit(wct_color/1, [], C),
    wam_circuit_run(C, [blue], fail, _).

test(run_binds_variable) :-
    compile_predicate_to_circuit(wct_color/1, [], C),
    wam_circuit_run(C, [_], ok, [X]),
    X == red.

test(run_number_constant) :-
    compile_predicate_to_circuit(wct_num/1, [], C),
    wam_circuit_run(C, [42], ok, _),
    wam_circuit_run(C, ['42'], fail, _).

% M2c: compound query args are supported. A structure does not match a
% constant fact, so the run fails (rather than rejecting at load time).
test(run_compound_argument_mismatch_fails) :-
    compile_predicate_to_circuit(wct_color/1, [], C),
    wam_circuit_run(C, [f(a)], fail, _).

test(run_minimal_heap) :-
    % heap_size 1 holds the argument cell only; a fact needs no more.
    compile_predicate_to_circuit(wct_color/1, [heap_size(1)], C),
    wam_circuit_run(C, [_], ok, [red]).

test(run_heap_smaller_than_arity,
     [throws(error(domain_error(heap_size_at_least(2), 1), _))]) :-
    compile_predicate_to_circuit(wct_pair/2, [heap_size(1)], C),
    wam_circuit_run(C, [a, b], _, _).

% ---------------------------------------------------------------------
% A variable repeated in the query shares one heap cell
% ---------------------------------------------------------------------

test(repeated_variable_must_fail_on_distinct_constants) :-
    compile_predicate_to_circuit(wct_pair/2, [], C),
    wam_circuit_run(C, [X, X], fail, _),
    var(X).

test(repeated_variable_binds_when_constants_agree) :-
    compile_predicate_to_circuit(wct_same_value/2, [], C),
    wam_circuit_run(C, [X, X], ok, [A, B]),
    A == a, B == a.

test(distinct_variables_control) :-
    compile_predicate_to_circuit(wct_pair/2, [], C),
    wam_circuit_run(C, [_, _], ok, [A, B]),
    A == a, B == b.

% ---------------------------------------------------------------------
% Constant types survive the compiler handoff
% ---------------------------------------------------------------------

test(compiler_tokens_distinguish_types) :-
    compile_predicate_to_circuit(wct_qatom/1, [], CA),
    compile_predicate_to_circuit(wct_qstr/1, [], CS),
    compile_predicate_to_circuit(wct_nilatom/1, [], CNA),
    compile_predicate_to_circuit(wct_nil/1, [], CN),
    CA.instructions  == [get_constant("'\"hi\"'", "A1"), proceed],
    CS.instructions  == [get_constant("\"hi\"", "A1"), proceed],
    CNA.instructions == [get_constant("'[]'", "A1"), proceed],
    CN.instructions  == [get_constant("[]", "A1"), proceed].

test(atom_with_quotes_vs_string) :-
    compile_predicate_to_circuit(wct_qatom/1, [], CA),
    compile_predicate_to_circuit(wct_qstr/1, [], CS),
    % exact constant matches, the other type fails
    wam_circuit_run(CA, ['"hi"'], ok, _),
    wam_circuit_run(CA, ["hi"], fail, _),
    wam_circuit_run(CS, ["hi"], ok, _),
    wam_circuit_run(CS, ['"hi"'], fail, _),
    % a variable query returns the original type
    wam_circuit_run(CA, [_], ok, [A]), atom(A), A == '"hi"',
    wam_circuit_run(CS, [_], ok, [S]), string(S), S == "hi".

test(nil_atom_vs_empty_list) :-
    compile_predicate_to_circuit(wct_nilatom/1, [], CNA),
    compile_predicate_to_circuit(wct_nil/1, [], CN),
    wam_circuit_run(CNA, ['[]'], ok, _),
    wam_circuit_run(CNA, [[]], fail, _),
    wam_circuit_run(CN, [[]], ok, _),
    wam_circuit_run(CN, ['[]'], fail, _),
    wam_circuit_run(CNA, [_], ok, [A]), A == '[]',
    wam_circuit_run(CN, [_], ok, [L]), L == [].

test(bare_uppercase_atom_is_an_atom) :-
    compile_predicate_to_circuit(wct_upper/1, [], C),
    wam_circuit_run(C, [_], ok, [A]), A == 'A'.

% ---------------------------------------------------------------------
% Parity with Prolog
% ---------------------------------------------------------------------

%% Every argument pattern drawn from a small constant pool plus two
%% variables v1 and v2. A token used in several positions is the same
%% variable, so patterns like [X, X] and [X, Y] are both covered.
test(parity_with_prolog) :-
    Pool = [a, b, red, blue, 42, '42', '"hi"', "hi", '[]', [], 'A', '(red)', v1, v2],
    forall(member(PI, [wct_color/1, wct_pair/2, wct_num/1, wct_same_value/2,
                       wct_qatom/1, wct_qstr/1, wct_nilatom/1, wct_nil/1,
                       wct_upper/1, wct_numatom/1]),
           parity_for(PI, Pool)).

parity_for(Name/Arity, Pool) :-
    compile_predicate_to_circuit(Name/Arity, [], C),
    forall(arg_pattern(Arity, Pool, Args),
           parity_case(Name, C, Args)).

arg_pattern(N, Pool, Args) :-
    length(Tokens, N),
    maplist([T]>>member(T, Pool), Tokens),
    maplist(token_arg(_V1, _V2), Tokens, Args).

token_arg(V1, _, v1, V1) :- !.
token_arg(_, V2, v2, V2) :- !.
token_arg(_, _, C, C).

parity_case(Name, C, Args) :-
    Goal =.. [Name|Args],
    copy_term(Args-Goal, Expected-ExpGoal),
    (   call(user:ExpGoal)
    ->  wam_circuit_run(C, Args, Status, Answer),
        assertion(Status == ok),
        assertion(Answer =@= Expected)
    ;   wam_circuit_run(C, Args, Status, _),
        assertion(Status == fail)
    ).

% ---------------------------------------------------------------------
% Atoms whose bare text would parse as another term (dot's review of
% #4413): the decoder must take bare tokens verbatim, not parse them.
% ---------------------------------------------------------------------

tricky_atoms(['(red)', 'foo(x)', '-', 'a+b', 'it''s', '\\', 'x,y',
              '1e5', 'inf', '0x1F', '[a]', '{}', '"', 'A b', '']).

%% One single-clause fact per atom, compiled by the real WAM compiler.
tricky_fact(I, Atom, Name) :-
    tricky_atoms(Atoms),
    nth1(I, Atoms, Atom),
    format(atom(Name), 'wct_tricky_~w', [I]),
    Head =.. [Name, Atom],
    retractall(user:Head),
    functor(Head, Name, 1),
    dynamic(user:Name/1),
    assertz(user:Head).

test(tricky_atoms_match_mismatch_and_bind) :-
    forall(tricky_fact(_, Atom, Name),
           ( compile_predicate_to_circuit(Name/1, [], C),
             assertion(wam_circuit_run(C, [Atom], ok, _)),
             assertion(wam_circuit_run(C, [red], fail, _)),
             wam_circuit_run(C, [_], St, [B]),
             assertion(St == ok),
             assertion(B == Atom)
           )).

test(tricky_atoms_parity_with_prolog) :-
    tricky_atoms(Atoms),
    append(Atoms, [red, "hi", 42, [], v1], Pool),
    forall(tricky_fact(_, _, Name),
           ( compile_predicate_to_circuit(Name/1, [], C),
             forall(arg_pattern(1, Pool, Args), parity_case(Name, C, Args)) )).

:- end_tests(wam_circuit_target).
