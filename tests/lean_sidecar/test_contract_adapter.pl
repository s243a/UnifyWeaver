:- encoding(utf8).
:- use_module('../../src/unifyweaver/targets/lean_contract_adapter').
:- use_module('../../src/unifyweaver/targets/lean_sidecars').
:- use_module('../../src/unifyweaver/proof/source_contracts').
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).
:- use_module(library(readutil), [read_file_to_codes/3]).
:- use_module(library(plunit)).

% Harmless live marker to distinguish non-execution from a test which
% would never notice accidental source consultation or attribute binding.
:- multifile user:attr_unify_hook/2.
user:attr_unify_hook(lean_contract_test_marker, _) :-
    nb_setval(lean_contract_marker_ran, true).
user:lean_contract_marker :-
    nb_setval(lean_contract_marker_ran, true).
:- multifile source_contracts:term_expansion/2.
source_contracts:term_expansion((:- user:lean_contract_marker), []) :-
    user:lean_contract_marker.

:- begin_tests(lean_contract_adapter).

fixture(Source, Metadata) :-
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.pl', Source,
                       [type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract', Metadata,
                       [type(binary)]).

digest(Bytes, Hash) :-
    sha_hash(Bytes, D, [algorithm(sha256),encoding(octet)]),
    hash_atom(D, Hash).

adapter(S, M, Result) :-
    lean_contract_package(sum_to_pilot, sum_to/2, S, M, Result).

parts(Result, Candidate, MetadataHash, Package) :-
    Result = contract_sidecar(v1, Candidate,
        metadata_hash(sha256(MetadataHash)),
        target_mapping(lean, mathematical_nat_only,
                       model('UW_sum_to.model'), theorem('UW_sum_to.twice_model')),
        verification(not_checked), Package).

change(Bytes, Old, New, Changed) :-
    string_codes(Text, Bytes),
    once(sub_string(Text, Before, Len, After, Old)),
    sub_string(Text, 0, Before, _, Prefix),
    Start is Before + Len,
    sub_string(Text, Start, After, 0, Suffix),
    string_concat(Prefix, New, P),
    string_concat(P, Suffix, Result),
    string_codes(Result, Changed).

suffix(Bytes, Text, New) :-
    string_codes(Text, Tail), append(Bytes, Tail, New).

rebind(Source, ChangedSource, Metadata, NewMetadata) :-
    digest(Source, OldHash), atom_string(OldHash, Old),
    digest(ChangedSource, NewHash), atom_string(NewHash, New),
    change(Metadata, Old, New, NewMetadata).

refused_as(Goal, Reason) :-
    catch((once(Goal) -> Outcome = accepted ; Outcome = failed),
          refused(R), Outcome = refused(R)),
    assertion(Outcome == refused(Reason)).

test(exact_record_single_answer_and_byte_identical_package) :-
    fixture(S,M),
    digest(S, SourceHash),
    assertion(SourceHash == c83a5ddfabf11516977020fc2902ceda85182bf6378920388cc2090d845d583b),
    digest(M, MetadataHash),
    validate_source_contract(sum_to_pilot, sum_to/2, S, M, Candidate),
    string_codes(Text,S), lean_sidecar_package(sum_to_nat, Text, Expected),
    parts(ExpectedResult, Candidate, MetadataHash, Expected),
    findall(R, adapter(S,M,R), Records),
    assertion(Records == [ExpectedResult]),
    assertion(ground(ExpectedResult)),
    assertion(Candidate = contract_candidate(v1,
        source(logical_module(sum_to_pilot),sum_to/2,sha256(SourceHash)),
        mode([in(ground,nat),out(fresh,nat)]), requested_scope(one_answer),
        ensures(eq(mul(2,output(2)),mul(input(1),add(input(1),1)))),
        model(sum_to_nat_v1), evidence(exact_clause_shape),
        status(source_proof(not_proved),lowering_proof(not_proved),
               target_safety(not_checked),admission(not_admitted)))),
    Expected = package(sum_to/2,sum_to_nat,
        [file('lean-toolchain',T),file('Pilot.lean',_),file('UW_sum_to.lean',Model)]),
    % Match the concrete named theorem and Nat binder without inferring a
    % machine representation or treating generated text as checked proof.
    assertion(T == "leanprover/lean4:v4.19.0\n"),
    assertion(sub_string(Model, _, _, _, "def model : Nat → Nat")),
    assertion(sub_string(Model, _, _, _,
        "theorem twice_model (n : Nat) : 2 * model n = n * (n + 1)")).

test(metadata_byte_identity_preserved) :-
    fixture(S,M), suffix(M, "% formatting only\n", Changed),
    adapter(S,M,R1), adapter(S,Changed,R2),
    parts(R1,C,H1,P), parts(R2,C2,H2,P2),
    assertion(C == C2), assertion(P == P2),
    digest(M,H1), digest(Changed,H2), assertion(H1 \== H2).

test(rebound_alpha_variant_same_math_different_source_claim) :-
    fixture(S,M),
    change(S, "sum_to(N, S) :- N > 0, N1 is N - 1, sum_to(N1, S1), S is N + S1.",
        "sum_to(K, T) :- K > 0, J is K - 1, sum_to(J, U), T is K + U.", Changed),
    refused_as(adapter(Changed,M,R0), source_hash_mismatch), assertion(var(R0)),
    rebind(S,Changed,M,Bound),
    adapter(S,M,R1), adapter(Changed,Bound,R2),
    parts(R1,C1,_,P1), parts(R2,C2,_,P2),
    assertion(C1 \== C2), assertion(P1 == P2),
    digest(Changed, H),
    assertion(C2 = contract_candidate(v1,
        source(logical_module(sum_to_pilot),sum_to/2,sha256(H)),_,_,_,_,_,_)).

test(crlf_bytes_need_rebind) :-
    fixture(S,M), string_codes(Text,S),
    split_string(Text,"\n","",Lines), atomics_to_string(Lines,"\r\n",CRLF),
    string_codes(CRLF,Changed),
    refused_as(adapter(Changed,M,R), source_hash_mismatch), assertion(var(R)),
    rebind(S,Changed,M,Bound), adapter(Changed,Bound,C),
    adapter(S,M,Original), parts(C,_,_,P), parts(Original,_,_,P0),
    assertion(P == P0).

test(wrong_module) :-
    fixture(S,M), refused_as(lean_contract_package(other,sum_to/2,S,M,R),
                               unsupported_logical_module), assertion(var(R)).
test(wrong_pi) :-
    fixture(S,M), refused_as(lean_contract_package(sum_to_pilot,sum_to/3,S,M,R),
                               unsupported_predicate), assertion(var(R)).
test(unbound_identity_stays_unbound) :-
    fixture(S,M), refused_as(lean_contract_package(Mod,sum_to/2,S,M,R),
                               unsupported_logical_module),
    assertion(var(Mod)), assertion(var(R)).
test(prebound_output) :-
    fixture(S,M), adapter(S,M,Existing),
    refused_as(adapter(S,M,Existing),output_must_be_fresh_plain).
test(attributed_output_no_hook) :-
    fixture(S,M), nb_setval(lean_contract_marker_ran,false),
    put_attr(R,user,lean_contract_test_marker),
    refused_as(adapter(S,M,R),output_must_be_fresh_plain),
    assertion(attvar(R)), assertion(get_attr(R,user,lean_contract_test_marker)),
    assertion(nb_getval(lean_contract_marker_ran,false)).
test(open_source_no_binding) :-
    fixture(S,M), append(S,T,Open),
    refused_as(adapter(Open,M,R),bytes_must_be_ground_list(source)),
    assertion(var(T)), assertion(var(R)).
test(unbound_metadata_no_binding) :-
    fixture(S,_), refused_as(adapter(S,M,R),bytes_must_be_ground_list(metadata)),
    assertion(var(M)), assertion(var(R)).
test(forged_candidate_is_not_metadata) :-
    fixture(S,M), validate_source_contract(sum_to_pilot,sum_to/2,S,M,C),
    refused_as(adapter(S,C,R),bytes_must_be_ground_list(metadata)), assertion(var(R)).

metadata_mutation("proof_contract(v1","proof_contract(v2",unsupported_metadata_schema).
metadata_mutation("logical_module(sum_to_pilot)","logical_module(other)",metadata_module_mismatch).
metadata_mutation("sum_to/2","sum_to_alias/2",metadata_predicate_mismatch).
metadata_mutation("in(ground,nat)","in(ground,int)",unsupported_mode).
metadata_mutation("out(fresh,nat)","out(ground,nat)",unsupported_mode).
metadata_mutation("scope(one_answer)","scope(total)",unsupported_requested_scope).
metadata_mutation("scope(one_answer)","scope(X)",metadata_must_be_ground).
metadata_mutation("mul(2,output(2))","mul(3,output(2))",unsupported_postcondition).
metadata_mutation("mul(2,output(2))","mul(output(2),2)",unsupported_postcondition).
metadata_mutation("input(1)","input(2)",unsupported_proposition).
metadata_mutation("input(1)","invoke(user:lean_contract_marker)",unsupported_proposition).
test(metadata_refusals, [forall(metadata_mutation(Old,New,Reason))]) :-
    fixture(S,M), change(M,Old,New,Changed),
    refused_as(adapter(S,Changed,R),Reason), assertion(var(R)).

source_mutation("sum_to(0, 0)","sum_to(0, 1)").
source_mutation("N > 0","N >= 0").
source_mutation("N - 1","N - 2").
source_mutation("N + S1","S1 + N").
source_mutation("N + S1","N * N + S1").
source_mutation("sum_to(N1, S1)","sum_to(N1, S)").
source_mutation("sum_to(N1, S1)","sum_to(N, S1)").
test(rebound_source_shape_refusals, [forall(source_mutation(Old,New))]) :-
    fixture(S,M), change(S,Old,New,Changed), rebind(S,Changed,M,Bound),
    refused_as(adapter(Changed,Bound,R),unsupported_sum_to_shape),
    assertion(var(R)).

test(duplicate_metadata) :-
    fixture(S,M), append(M,M,Changed),
    refused_as(adapter(S,Changed,R),extra_term(metadata)), assertion(var(R)).
test(literal_eof_metadata_refused) :-
    fixture(S,M), suffix(M,"end_of_file.",Changed),
    refused_as(adapter(S,Changed,R),literal_eof_term(metadata)), assertion(var(R)).
test(literal_eof_source_even_if_rebound_refused) :-
    fixture(S,M), suffix(S,"end_of_file.",Changed), rebind(S,Changed,M,Bound),
    refused_as(adapter(Changed,Bound,R),literal_eof_term(source)), assertion(var(R)).
test(additional_directive_not_executed) :-
    fixture(S,M), nb_setval(lean_contract_marker_ran,false),
    user:lean_contract_marker, assertion(nb_getval(lean_contract_marker_ran,true)),
    nb_setval(lean_contract_marker_ran,false),
    suffix(S,":- user:lean_contract_marker.\n",Changed), rebind(S,Changed,M,Bound),
    refused_as(adapter(Changed,Bound,R),extra_term(source)),
    assertion(var(R)),
    assertion(nb_getval(lean_contract_marker_ran,false)).
test(not_loaded_source_or_metadata) :-
    fixture(S,M), adapter(S,M,_),
    assertion(\+ current_predicate(source_contracts:sum_to/2)),
    assertion(\+ current_predicate(lean_contract_adapter:sum_to/2)),
    assertion(\+ current_predicate(lean_sidecars:sum_to/2)),
    assertion(\+ current_predicate(sum_to_pilot:sum_to/2)),
    assertion(\+ current_predicate(lean_contract_adapter:proof_contract/5)).

:- end_tests(lean_contract_adapter).
