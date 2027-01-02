:- encoding(utf8).
:- use_module('../../src/unifyweaver/targets/lean_contract_adapter').
:- use_module('../../src/unifyweaver/targets/lean_sidecars').
:- use_module('../../src/unifyweaver/proof/source_contracts').
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).
:- use_module(library(readutil), [read_file_to_codes/3]).
:- use_module(library(plunit)).

:- begin_tests(lean_square_contract_adapter).
fixture(S, M) :-
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.pl', S, [type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.contract', M, [type(binary)]).
triangular(S,M) :-
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.pl', S, [type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract', M, [type(binary)]).
digest(B,H) :- sha_hash(B,D,[algorithm(sha256),encoding(octet)]),hash_atom(D,H).
adapter(S,M,R) :- lean_contract_package(sum_squares_to_pilot,sum_squares_to/2,S,M,R).
change(B,Old,New,C) :-
    string_codes(Text,B), once(sub_string(Text,Before,Len,After,Old)),
    sub_string(Text,0,Before,_,Prefix), Start is Before+Len,
    sub_string(Text,Start,After,0,Suffix), string_concat(Prefix,New,P),
    string_concat(P,Suffix,Result), string_codes(Result,C).
refused_as(Goal, Reason) :-
    catch((once(Goal) -> Outcome = accepted ; Outcome = failed),refused(R),Outcome=refused(R)),
    assertion(Outcome == refused(Reason)).
test(exact_candidate_and_package) :-
    fixture(S,M), digest(S,H),digest(M,MH), string_codes(T,S),
    lean_sidecar_package(sum_squares_to_nat,T,P),
    C=contract_candidate(v1,source(logical_module(sum_squares_to_pilot),sum_squares_to/2,sha256(H)),
        mode([in(ground,nat),out(fresh,nat)]),requested_scope(one_answer),
        ensures(eq(mul(6,output(2)),mul(mul(input(1),add(input(1),1)),add(mul(2,input(1)),1)))),
        model(sum_squares_to_nat_v1),evidence(exact_clause_shape),
        status(source_proof(not_proved),lowering_proof(not_proved),target_safety(not_checked),admission(not_admitted))),
    E=contract_sidecar(v1,C,metadata_hash(sha256(MH)),
        target_mapping(lean,mathematical_nat_only,model('UW_sum_squares_to.model'),
            theorem('UW_sum_squares_to.six_model')),verification(not_checked),P),
    findall(R,adapter(S,M,R),Results), assertion(Results == [E]).
test(cross_model_identity_refused) :-
    fixture(S,M), refused_as(lean_contract_package(sum_to_pilot,sum_to/2,S,M,R),metadata_module_mismatch),
    assertion(var(R)).
test(cross_model_source_refused) :-
    fixture(_,M), triangular(S,_), refused_as(adapter(S,M,R),source_hash_mismatch), assertion(var(R)).
test(cross_model_metadata_refused) :-
    fixture(S,_), triangular(_,M), refused_as(adapter(S,M,R),metadata_module_mismatch), assertion(var(R)).
test(prebound_output) :-
    fixture(S,M), adapter(S,M,R), refused_as(adapter(S,M,R),output_must_be_fresh_plain).
test(caller_candidate_refused) :-
    fixture(S,M), validate_source_contract(sum_squares_to_pilot,sum_squares_to/2,S,M,C),
    refused_as(adapter(S,C,R),bytes_must_be_ground_list(metadata)), assertion(var(R)).
test(formula_multiplier_refused) :-
    fixture(S,M), change(M,"mul(6,output(2))","mul(2,output(2))",MC),
    refused_as(adapter(S,MC,R),unsupported_postcondition), assertion(var(R)).
test(stale_hash_refused) :-
    fixture(S,M), change(S,"N * N + S1","N + S1",SC),
    refused_as(adapter(SC,M,R),source_hash_mismatch), assertion(var(R)).
test(not_loaded) :-
    fixture(S,M), adapter(S,M,_),
    assertion(\+current_predicate(source_contracts:sum_squares_to/2)),
    assertion(\+current_predicate(lean_contract_adapter:sum_squares_to/2)).
:- end_tests(lean_square_contract_adapter).
