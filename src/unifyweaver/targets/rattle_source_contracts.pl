:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% An explicit research-only bridge, not a target emitter or proof importer.
:- module(rattle_source_contracts, [rattle_source_contract/6]).

:- use_module('../proof/source_contracts', [validate_source_contract/5]).
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).

%% rattle_source_contract(+Module, +PI, +SourceBytes, +MetadataBytes,
%%                        +Args, -Descriptor)
% Revalidate the shared contract's raw bytes on every call. No caller-supplied
% candidate or theorem is accepted. Args describes the prospective call
% [N, Slot]; neither Slot nor any source clause is executed or bound.
%
% This descriptor is restricted to the *proposed* signed-i64 decrement/add and decrement/square/add
% recurrences, not the Rattle compiler's existing factorial/fold hooks.
% Compute mathematical upper bounds for intermediate additions and squares using exact
% unbounded Prolog integers (O(1), not an execution of N recursive calls).
% A fitting bound is not evidence that emitted Rattle code has those
% operations, checks the domain, obeys the source contract, or terminates.
rattle_source_contract(Module, PI, SourceBytes, MetadataBytes, Args, Descriptor) :-
    require(fresh_plain(Descriptor), output_must_be_fresh_plain),
    require((nonvar(Args), Args = [N|Tail], nonvar(Tail),
             Tail = [Slot|End], End == []), unsupported_call_arity),
    require((integer(N), N >= 0), unsupported_call_input),
    require((fresh_plain(Slot), Slot \== Descriptor), unsupported_call_output),
    require(current_prolog_flag(bounded, false), unbounded_host_integers_required),
    validate_source_contract(Module, PI, SourceBytes, MetadataBytes, Record),
    require(ground(Record), unsupported_rattle_contract_candidate),
    require(contract_profile(Record, Profile), unsupported_rattle_contract_candidate),
    sha_hash(MetadataBytes, MetaDigest, [algorithm(sha256), encoding(octet)]),
    hash_atom(MetaDigest, MetaHash),
    describe(Profile, Record, N, MetaHash, Descriptor).

% A closed branch per profile.  No arbitrary model record can select a profile.
contract_profile(Record, triangular) :-
    % Independently constrain the particular model and status this bridge
    % describes, even if the shared validator later supports other contracts.
    Record = contract_candidate(v1,
                 source(logical_module(sum_to_pilot), sum_to/2, sha256(_)),
                 mode([in(ground,nat),out(fresh,nat)]),
                 requested_scope(one_answer),
                 ensures(eq(mul(2,output(2)),mul(input(1),add(input(1),1)))),
                 model(sum_to_nat_v1), evidence(exact_clause_shape),
                 status(source_proof(not_proved), lowering_proof(not_proved),
                        target_safety(not_checked), admission(not_admitted))).

contract_profile(
    contract_candidate(v1,
        source(logical_module(sum_squares_to_pilot), sum_squares_to/2,
               sha256(b5f7f23f1991a9ce068e22a4a95884558979e01a0a5a48d1c9a198f128df9349)),
        mode([in(ground,nat),out(fresh,nat)]), requested_scope(one_answer),
        ensures(eq(mul(6,output(2)),
                   mul(mul(input(1),add(input(1),1)),add(mul(2,input(1)),1)))),
        model(sum_squares_to_nat_v1), evidence(exact_clause_shape),
        status(source_proof(not_proved),lowering_proof(not_proved),
               target_safety(not_checked),admission(not_admitted))), squares).

describe(triangular, Record, N, MetaHash, Descriptor) :-
    max_i64(Max),
    max_recurrence_input(RecMax),
    require(N =< RecMax, outside_proposed_i64_domain),
    % The mathematical formula may itself overflow i64 even if all
    % additions in the recurrence fit. It is never machine-evaluated here.
    Product is N * (N+1),
    Sum is Product // 2,
    require(Sum =< Max, outside_proposed_i64_domain),
    ( Product =< Max -> FormulaRange = fits ; FormulaRange = exceeds ),
    Descriptor = rattle_contract_candidate(v1,
        target(rattle), profile(sum_to_i64_research_v1),
        source_contract(Record), metadata_sha256(MetaHash),
        proposed_input_domain(i64, 0, RecMax),
        model_input(N), mathematical_model_output(Sum),
        assumed_operations([base_zero, positive_guard,
                            guarded_decrement_one, add_recursive_result]),
        arithmetic_bounds(model_only,
            input_range(0,N), guarded_decrement_range(0,N),
            recursive_result_and_addition_range(0,Sum)),
        direct_formula_i64_range(FormulaRange),
        obligations([enforce_input_domain, establish_source_semantics,
                     establish_lowering_fidelity, check_guarded_decrement,
                     check_every_intermediate_addition, check_result_representation,
                     prove_mathematical_postcondition, establish_termination,
                     check_resource_and_abi_limits, authenticate_native_verifier]),
        status(research_only, source_proof(not_proved), lowering_proof(not_proved),
               target_safety(not_checked), native_verifier(not_run),
               admission(not_admitted))).

% For k in 0..N every square k*k and prefix S(k) is nonnegative and
% monotone. With the guard k>0, k-1 also fits i64. The mathematical formula
% is calculated using unbounded host integers, not Rattle operations.
describe(squares, Record, N, MetaHash, Descriptor) :-
    max_i64(Max),
    square_sum_max_input(RecMax),
    require(N =< RecMax, outside_proposed_i64_domain),
    Square is N*N,
    Product is N*(N+1)*(2*N+1),
    Sum is Product // 6,
    require((Square =< Max, Sum =< Max), outside_proposed_i64_domain),
    ( Product =< Max -> FormulaRange = fits ; FormulaRange = exceeds ),
    Descriptor = rattle_contract_candidate(v1,
        target(rattle), profile(sum_squares_to_i64_research_v1),
        source_contract(Record), metadata_sha256(MetaHash),
        proposed_input_domain(i64,0,RecMax),
        model_input(N), mathematical_model_output(Sum),
        assumed_operations([base_zero, positive_guard, guarded_decrement_one,
                            square_input, add_recursive_result]),
        arithmetic_bounds(model_only,
            input_range(0,N), guarded_decrement_range(0,N),
            square_range(0,Square), recursive_result_and_addition_range(0,Sum)),
        direct_formula_i64_range(FormulaRange),
        obligations([enforce_input_domain, establish_source_semantics,
                     establish_lowering_fidelity, check_guarded_decrement,
                     check_every_intermediate_square, check_every_intermediate_addition,
                     check_result_representation, prove_mathematical_postcondition,
                     establish_termination, check_resource_and_abi_limits,
                     authenticate_native_verifier]),
        status(research_only, source_proof(not_proved), lowering_proof(not_proved),
               target_safety(not_checked), native_verifier(not_run),
               admission(not_admitted))).

require(Goal, Reason) :-
    ( once(Goal) -> true ; throw(refused(Reason)) ).

fresh_plain(Var) :- var(Var), \+ attvar(Var).

max_i64(9223372036854775807).
% T(n) <= 2^63-1 through n=2^32-1, T(2^32)>2^63-1.
% T(k) is nonnegative and monotone, so all preceding T(k) have that bound.
max_recurrence_input(4294967295).

% S(n)<=MAX through 3024616; S(3024617)>MAX. Raw formula 6*S<=MAX
% only through 1664510, as pinned by independent boundary tests.
square_sum_max_input(3024616).
