:- encoding(utf8).
:- use_module('../../src/unifyweaver/targets/rattle_source_contracts').
:- use_module(library(plunit)).
:- use_module(library(readutil), [read_file_to_codes/3]).
:- use_module(library(sha), [sha_hash/3,hash_atom/2]).
:- use_module(library(lists), [numlist/3,sum_list/2,append/3]).

:- begin_tests(rattle_square_contract).
fixture(S,M) :-
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.pl', S, [type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.contract', M, [type(binary)]).
bridge(S,M,Args,D) :-
    rattle_source_contract(sum_squares_to_pilot,sum_squares_to/2,S,M,Args,D).
sha(B,H) :- sha_hash(B,D,[algorithm(sha256),encoding(octet)]), hash_atom(D,H).
refused_as(Goal, Reason) :-
    catch((once(Goal), Outcome = accepted), refused(R), Outcome = refused(R)),
    assertion(Outcome == refused(Reason)).

expected(N,Sum,Square,Range,MH,D) :-
    D = rattle_contract_candidate(v1,
       target(rattle), profile(sum_squares_to_i64_research_v1),
       source_contract(contract_candidate(v1,
          source(logical_module(sum_squares_to_pilot),sum_squares_to/2,
                 sha256(b5f7f23f1991a9ce068e22a4a95884558979e01a0a5a48d1c9a198f128df9349)),
          mode([in(ground,nat),out(fresh,nat)]),requested_scope(one_answer),
          ensures(eq(mul(6,output(2)),mul(mul(input(1),add(input(1),1)),add(mul(2,input(1)),1)))),
          model(sum_squares_to_nat_v1), evidence(exact_clause_shape),
          status(source_proof(not_proved),lowering_proof(not_proved),
                 target_safety(not_checked),admission(not_admitted)))),
       metadata_sha256(MH), proposed_input_domain(i64,0,3024616),
       model_input(N), mathematical_model_output(Sum),
       assumed_operations([base_zero,positive_guard,guarded_decrement_one,square_input,add_recursive_result]),
       arithmetic_bounds(model_only,input_range(0,N),guarded_decrement_range(0,N),
                         square_range(0,Square),recursive_result_and_addition_range(0,Sum)),
       direct_formula_i64_range(Range),
       obligations([enforce_input_domain,establish_source_semantics,establish_lowering_fidelity,
                    check_guarded_decrement,check_every_intermediate_square,
                    check_every_intermediate_addition,check_result_representation,
                    prove_mathematical_postcondition,establish_termination,
                    check_resource_and_abi_limits,authenticate_native_verifier]),
       status(research_only,source_proof(not_proved),lowering_proof(not_proved),
              target_safety(not_checked),native_verifier(not_run),admission(not_admitted))).

test(finite_oracle) :-
    fixture(S,M), sha(M,MH),
    forall(between(0,256,N),
       ( numlist(0,N,Ks),
         findall(Q,(member(K,Ks),Q is K*K), Qs),
         sum_list(Qs,V), Square is N*N,
         bridge(S,M,[N,Slot],D), assertion(var(Slot)),
         expected(N,V,Square,fits,MH,E), assertion(D==E),
         assertion(6*V=:=N*(N+1)*(2*N+1)) )).

test(boundaries,[forall(member(N-Sum-Square-Range,[
     0-0-0-fits, 1-1-1-fits,1664510-1537228269774331135-2770593540100-fits,
     1664511-1537231040371200256-2770596869121-exceeds,
     3024616-9223371388520336796-9148301947456-exceeds]))]) :-
    fixture(S,M), sha(M,MH), bridge(S,M,[N,Slot],D),
    assertion(var(Slot)), expected(N,Sum,Square,Range,MH,E), assertion(D==E).

test(independent_exact_bounds) :-
    Max=9223372036854775807,
    assertion(55340228331122020776//6 =< Max),
    assertion(55340283220970000910//6 > Max),
    assertion(3024616*3024616 =< Max),
    assertion(9223369618645986810 =< Max),
    assertion(9223386242227201536 > Max),
    assertion(1664510*(1664510+1)*(2*1664510+1) =:= 9223369618645986810),
    assertion(1664511*(1664511+1)*(2*1664511+1) =:= 9223386242227201536),
    assertion(3024616*(3024616+1)*(2*3024616+1) =:= 55340228331122020776),
    assertion(3024617*(3024617+1)*(2*3024617+1) =:= 55340283220970000910).

test(boundary_plus_one,[forall(member(N,[3024617,9223372036854775807,9223372036854775808]))]) :-
    fixture(S,M), refused_as(bridge(S,M,[N,Slot],D),outside_proposed_i64_domain),
    assertion(var(Slot)), assertion(var(D)).
test(aliased_output) :-
    fixture(S,M), refused_as(bridge(S,M,[1,D],D),unsupported_call_output), assertion(var(D)).
test(bad_input,[forall(member(N,[-1,1.0,foo,_]))]) :-
    fixture(S,M), refused_as(bridge(S,M,[N,Slot],D),unsupported_call_input),
    assertion(var(D)), assertion(var(Slot)).
test(cross_model) :-
    fixture(S,M),
    refused_as(rattle_source_contract(sum_to_pilot,sum_to/2,S,M,[1,_],D),metadata_module_mismatch),
    assertion(var(D)).
test(stale_bytes) :-
    fixture(S,M), append(S,[32],X), refused_as(bridge(X,M,[1,_],D),source_hash_mismatch),
    assertion(var(D)).
test(rebound_noncanonical_bytes) :-
    fixture(S,M), append(S,[32],X), sha(X,NewHash),
    string_codes(MText,M), atom_string(NewHash,NewHashText),
    OldHash="b5f7f23f1991a9ce068e22a4a95884558979e01a0a5a48d1c9a198f128df9349",
    once(sub_string(MText,B,L,A,OldHash)), Start is B+L,
    sub_string(MText,0,B,_,P), sub_string(MText,Start,A,0,Q),
    string_concat(P,NewHashText,T), string_concat(T,Q,Result), string_codes(Result,NewMeta),
    refused_as(bridge(X,NewMeta,[1,_],D),unsupported_rattle_contract_candidate),
    assertion(var(D)).
test(raw_contract_record_not_authority) :-
    fixture(S,M),
    source_contracts:validate_source_contract(sum_squares_to_pilot,sum_squares_to/2,S,M,Candidate),
    refused_as(bridge(Candidate,M,[1,_],D),bytes_must_be_ground_list(source)),
    assertion(var(D)).
test(no_source_promotion) :-
    fixture(S,M), bridge(S,M,[1,_],_),
    assertion(\+ current_predicate(rattle_source_contracts:sum_squares_to/2)),
    assertion(\+ current_predicate(source_contracts:sum_squares_to/2)),
    assertion(\+ current_predicate(sum_squares_to_pilot:sum_squares_to/2)).

:- end_tests(rattle_square_contract).
