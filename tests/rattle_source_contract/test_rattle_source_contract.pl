:- encoding(utf8).
:- use_module('../../src/unifyweaver/targets/rattle_source_contracts').
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).
:- use_module(library(plunit)).
:- use_module(library(readutil), [read_file_to_codes/3]).
:- use_module(library(lists), [append/3, member/2, numlist/3, sum_list/2]).

:- multifile user:attr_unify_hook/2.
user:attr_unify_hook(rattle_contract_marker, _) :-
    nb_setval(rattle_contract_callback_ran, true).
user:rattle_contract_marker :-
    nb_setval(rattle_contract_callback_ran, true).
:- multifile source_contracts:term_expansion/2.
source_contracts:term_expansion((:- user:rattle_contract_marker), []) :-
    user:rattle_contract_marker.

:- begin_tests(rattle_source_contract).

fixture(S, M) :-
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.pl', S,
                       [type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract', M,
                       [type(binary)]).

bridge(S, M, Args, R) :-
    rattle_source_contract(sum_to_pilot, sum_to/2, S, M, Args, R).

result(N, R) :-
    fixture(S,M), bridge(S,M,[N,Slot],R), assertion(var(Slot)).

exact_record(N, Sum, Range, MetaHash, R) :-
    R = rattle_contract_candidate(v1,
        target(rattle), profile(sum_to_i64_research_v1),
        source_contract(contract_candidate(v1,
            source(logical_module(sum_to_pilot), sum_to/2,
                   sha256(c83a5ddfabf11516977020fc2902ceda85182bf6378920388cc2090d845d583b)),
            mode([in(ground,nat),out(fresh,nat)]),
            requested_scope(one_answer),
            ensures(eq(mul(2,output(2)),mul(input(1),add(input(1),1)))),
            model(sum_to_nat_v1), evidence(exact_clause_shape),
            status(source_proof(not_proved), lowering_proof(not_proved),
                   target_safety(not_checked), admission(not_admitted)))),
        metadata_sha256(MetaHash), proposed_input_domain(i64,0,4294967295),
        model_input(N), mathematical_model_output(Sum),
        assumed_operations([base_zero,positive_guard,guarded_decrement_one,
                            add_recursive_result]),
        arithmetic_bounds(model_only,input_range(0,N),guarded_decrement_range(0,N),
                          recursive_result_and_addition_range(0,Sum)),
        direct_formula_i64_range(Range),
        obligations([enforce_input_domain,establish_source_semantics,
                     establish_lowering_fidelity,check_guarded_decrement,
                     check_every_intermediate_addition,check_result_representation,
                     prove_mathematical_postcondition,establish_termination,
                     check_resource_and_abi_limits,authenticate_native_verifier]),
        status(research_only,source_proof(not_proved),lowering_proof(not_proved),
               target_safety(not_checked),native_verifier(not_run),
               admission(not_admitted))).

digest(Bytes, Hash) :-
    sha_hash(Bytes, D, [algorithm(sha256), encoding(octet)]), hash_atom(D, Hash).
refused_as(Goal, Reason) :-
    catch((once(Goal), Outcome = accepted), refused(R), Outcome = refused(R)),
    assertion(Outcome == refused(Reason)).
change(Bytes, Old, New, Changed) :-
    string_codes(Text, Bytes), once(sub_string(Text, B, L, A, Old)),
    sub_string(Text, 0, B, _, Prefix), Start is B+L,
    sub_string(Text, Start, A, 0, Suffix),
    string_concat(Prefix, New, Tmp), string_concat(Tmp, Suffix, Final),
    string_codes(Final, Changed).
rebind(Source, Meta, Bound) :-
    digest(Source, Hash), atom_string(Hash, NewHash),
    change(Meta,
           "c83a5ddfabf11516977020fc2902ceda85182bf6378920388cc2090d845d583b",
           NewHash, Bound).

test(exact_descriptor) :-
    fixture(S,M), digest(M,MH),
    exact_record(5,15,fits,MH,Expected),
    findall(R, bridge(S,M,[5,_],R), Rs),
    assertion(Rs == [Expected]), assertion(ground(Expected)).

test(zero_and_i64_boundaries, [forall(member(N-Sum-Range, [
        0-0-fits, 1-1-fits, 3037000499-4611686016981624750-fits,
        3037000500-4611686020018625250-exceeds,
        4294967295-9223372034707292160-exceeds]))]) :-
    fixture(_,M), digest(M,MH), result(N,R),
    exact_record(N,Sum,Range,MH,E), assertion(R == E).

% Independent finite oracle: explicitly sum the mathematical prefixes
% rather than repeat the adapter's formula. Check all additions and each
% proposed triangular equality within this finite test range.
test(finite_prefix_arithmetic) :-
    fixture(S,M),
    forall(between(0,256,N),
        ( numlist(0,N,Items), sum_list(Items,Sum),
          bridge(S,M,[N,Slot],R),
          assertion(var(Slot)),
          digest(M,MH), exact_record(N,Sum,fits,MH,E),
          assertion(R == E),
          forall(between(0,N,K),
              ( numlist(0,K,Prefix), sum_list(Prefix,Acc),
                assertion(0 =< Acc), assertion(Acc =< Sum),
                assertion(2*Acc =:= K*(K+1)) )) )).

% Compare boundary exact integers, including the stricter direct-formula
% bound. This is not a test of an actual Rattle program.
test(arithmetic_counterexamples) :-
    BigMax = 9223372036854775807,
    assertion(4294967295*(4294967295+1)//2 =< BigMax),
    assertion(4294967296*(4294967296+1)//2 > BigMax),
    assertion(3037000499*(3037000499+1) =< BigMax),
    assertion(3037000500*(3037000500+1) > BigMax).

test(outside_proposed_input, [forall(member(N,[4294967296,9223372036854775807,
                                             9223372036854775808]))]) :-
    fixture(S,M), refused_as(bridge(S,M,[N,Slot],R),outside_proposed_i64_domain),
    assertion(var(Slot)), assertion(var(R)).
test(invalid_input, [forall(member(N,[-1,0.0,1.0,foo,n(1),_]))]) :-
    fixture(S,M), refused_as(bridge(S,M,[N,Slot],R),unsupported_call_input),
    assertion(var(Slot)), assertion(var(R)).
test(invalid_arity, [forall(member(Args,[[],[1],[1,_,_],[1|_],[1,_|_],_]))]) :-
    fixture(S,M), refused_as(bridge(S,M,Args,R),unsupported_call_arity),
    assertion(var(R)).
test(cyclic_call) :-
    fixture(S,M), Args = [1,_|Args],
    refused_as(bridge(S,M,Args,R),unsupported_call_arity), assertion(var(R)).
test(bound_slot) :-
    fixture(S,M), refused_as(bridge(S,M,[1,1],R),unsupported_call_output),
    assertion(var(R)).
test(alias_descriptor_slot) :-
    fixture(S,M), refused_as(bridge(S,M,[1,R],R),unsupported_call_output),
    assertion(var(R)).
test(nonfresh_descriptor) :-
    fixture(S,M), refused_as(bridge(S,M,[1,_],already_bound),
                             output_must_be_fresh_plain).
test(attributed_slot_and_output) :-
    fixture(S,M), nb_setval(rattle_contract_callback_ran,false),
    put_attr(Slot,user,rattle_contract_marker),
    refused_as(bridge(S,M,[1,Slot],R),unsupported_call_output), assertion(var(R)),
    put_attr(D,user,rattle_contract_marker),
    refused_as(bridge(S,M,[1,_],D),output_must_be_fresh_plain),
    nb_getval(rattle_contract_callback_ran,V), assertion(V == false),
    assertion(attvar(Slot)), assertion(attvar(D)).

test(stale_source_hash) :-
    fixture(S,M), append(S,[32],Changed),
    refused_as(bridge(Changed,M,[1,_],R),source_hash_mismatch),
    assertion(var(R)).
test(rebound_source_hash) :-
    fixture(S,M), append(S,[32],Changed), rebind(Changed,M,Bound),
    digest(Changed,Actual), digest(Bound,MetaHash), bridge(Changed,Bound,[1,_],R),
    R = rattle_contract_candidate(v1,target(rattle),profile(sum_to_i64_research_v1),
          source_contract(contract_candidate(v1,source(_,sum_to/2,sha256(H)),
              _,_,_,_,_,_)),metadata_sha256(MH),_,_,_,_,_,_,_,_),
    assertion(H == Actual), assertion(MH == MetaHash).
test(metadata_bytes_pinned) :-
    fixture(S,M), append(M,[32],Changed), digest(Changed,MH),
    bridge(S,Changed,[1,_],R), exact_record(1,1,fits,MH,E), assertion(R == E).

test(wrong_logical_identity) :-
    fixture(S,M),
    refused_as(rattle_source_contract(other,sum_to/2,S,M,[1,_],R),
               unsupported_logical_module), assertion(var(R)),
    refused_as(rattle_source_contract(sum_to_pilot,sum_to_alias/2,S,M,[1,_],R),
               unsupported_predicate), assertion(var(R)).
test(changed_metadata, [forall(member(Old-New-Reason, [
    "sum_to/2"-"sum_to/3"-metadata_predicate_mismatch,
    "logical_module(sum_to_pilot)"-"logical_module(other)"-metadata_module_mismatch,
    "in(ground,nat)"-"in(ground,i64)"-unsupported_mode,
    "one_answer"-"all_answers"-unsupported_requested_scope,
    "mul(2,output(2))"-"mul(3,output(2))"-unsupported_postcondition,
    "output(2)"-"output(1)"-unsupported_proposition]))]) :-
    fixture(S,M), change(M,Old,New,Changed),
    refused_as(bridge(S,Changed,[1,_],R),Reason), assertion(var(R)).
test(rebound_wrong_operation, [forall(member(Old-New, [
    "N + S1"-"N * S1", "N - 1"-"N - 2",
    "sum_to(0, 0)"-"sum_to(0, 1)", "N > 0"-"N >= 0"]))]) :-
    fixture(S,M), change(S,Old,New,Changed), rebind(Changed,M,Bound),
    refused_as(bridge(Changed,Bound,[1,_],R),unsupported_sum_to_shape),
    assertion(var(R)).
test(source_directive_not_run) :-
    fixture(S,M), nb_setval(rattle_contract_callback_ran,false),
    string_codes(":- user:rattle_contract_marker.\n", Prefix),
    append(Prefix,S,Changed), rebind(Changed,M,Bound),
    refused_as(bridge(Changed,Bound,[1,_],R),extra_term(source)),
    assertion(var(R)), nb_getval(rattle_contract_callback_ran,V), assertion(V == false).
test(raw_bytes_required) :-
    fixture(S,M),
    source_contracts:validate_source_contract(sum_to_pilot,sum_to/2,S,M,Candidate),
    refused_as(bridge(Candidate,M,[1,_],R),bytes_must_be_ground_list(source)),
    assertion(var(R)),
    refused_as(bridge(S,Candidate,[1,_],R),bytes_must_be_ground_list(metadata)),
    assertion(var(R)).
test(literal_eof_refusals) :-
    fixture(S,M), string_codes("end_of_file.\n", Tail),
    append(S,Tail,ChangedS), rebind(ChangedS,M,Bound),
    refused_as(bridge(ChangedS,Bound,[1,_],R),literal_eof_term(source)),
    assertion(var(R)),
    append(M,Tail,ChangedM),
    refused_as(bridge(S,ChangedM,[1,_],R),literal_eof_term(metadata)),
    assertion(var(R)).
test(refuse_cyclic_and_open_bytes) :-
    fixture(S,M), Cyclic = [32|Cyclic],
    refused_as(bridge(Cyclic,M,[1,_],R),bytes_too_large_or_cyclic(source)),
    assertion(var(R)),
    append(S,OpenTail,OpenSource),
    refused_as(bridge(OpenSource,M,[1,_],R),bytes_must_be_ground_list(source)),
    assertion(var(OpenTail)), assertion(var(R)).
test(no_live_source_promotion) :-
    result(1,_),
    assertion(\+ current_predicate(rattle_source_contracts:sum_to/2)),
    assertion(\+ current_predicate(source_contracts:sum_to/2)),
    assertion(\+ current_predicate(sum_to_pilot:sum_to/2)).

:- end_tests(rattle_source_contract).
