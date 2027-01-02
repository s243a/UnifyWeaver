:- encoding(utf8).
:- use_module('../../src/unifyweaver/proof/source_contracts').
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).
:- use_module(library(quasi_quotations)).
:- use_module(library(plunit)).

% These markers deliberately exist only in the test environment. They
% would flip the flag if metadata/source were expanded, consulted, invoked,
% or could trigger attribute/quasiquotation handlers.
:- multifile user:attr_unify_hook/2.
user:attr_unify_hook(source_contract_marker, _) :-
    nb_setval(source_contract_callback_ran, true).
user:source_contract_marker :-
    nb_setval(source_contract_callback_ran, true).
:- multifile source_contracts:term_expansion/2.
source_contracts:term_expansion((:- user:source_contract_marker), []) :-
    user:source_contract_marker.
:- source_contracts:quasi_quotation_syntax(source_contract_marker).
source_contracts:source_contract_marker(_, _, _, replaced) :-
    user:source_contract_marker.

:- begin_tests(source_contracts).

source_path('tests/source_contracts/fixtures/sum_to.pl').
fixture(Source, Metadata) :-
    source_path(Path),
    read_file_to_codes(Path, Source, [type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract',
                       Metadata, [type(binary)]).
canonical_hash(c83a5ddfabf11516977020fc2902ceda85182bf6378920388cc2090d845d583b).
digest(Bytes, Hash) :-
    sha_hash(Bytes, D, [algorithm(sha256),encoding(octet)]),
    hash_atom(D, Hash).
validate(Source, Metadata, Record) :-
    validate_source_contract(sum_to_pilot, sum_to/2, Source, Metadata, Record).

% Refusal helper uses a trusted test goal, not source or metadata text.
refused_as(Goal, Reason) :-
    catch((once(Goal), Outcome = accepted), refused(R), Outcome = refused(R)),
    assertion(Outcome == refused(Reason)).

change(Bytes, Old, New, Changed) :-
    string_codes(Text, Bytes),
    once(sub_string(Text, Before, Len, After, Old)),
    sub_string(Text, 0, Before, _, Prefix),
    Start is Before + Len,
    sub_string(Text, Start, After, 0, Suffix),
    string_concat(Prefix, New, Tmp),
    string_concat(Tmp, Suffix, Result),
    string_codes(Result, Changed).

suffix(Bytes, Text, New) :- string_codes(Text, Tail), append(Bytes, Tail, New).
prefix(Bytes, Text, New) :- string_codes(Text, Head), append(Head, Bytes, New).

% Recompute the metadata binding when testing shape/parse refusals so an
% earlier hash mismatch cannot mask an unsafe acceptance of changed clauses.
rebind(Source, Metadata, Rebound) :-
    digest(Source, Hash), canonical_hash(OldHash),
    atom_string(OldHash, Old), atom_string(Hash, New),
    change(Metadata, Old, New, Rebound).

assert_source_refused(Old, New, Reason) :-
    fixture(S,M), change(S,Old,New,Changed), rebind(Changed,M,Bound),
    refused_as(validate(Changed,Bound,R), Reason), assertion(var(R)).

assert_metadata_refused(Old, New, Reason) :-
    fixture(S,M), change(M,Old,New,Changed),
    refused_as(validate(S,Changed,R), Reason), assertion(var(R)).

expected_record(Hash, contract_candidate(v1,
    source(logical_module(sum_to_pilot),sum_to/2,sha256(Hash)),
    mode([in(ground,nat),out(fresh,nat)]),requested_scope(one_answer),
    ensures(eq(mul(2,output(2)),mul(input(1),add(input(1),1)))),
    model(sum_to_nat_v1), evidence(exact_clause_shape),
    status(source_proof(not_proved),lowering_proof(not_proved),
           target_safety(not_checked),admission(not_admitted)))).

test(exact_candidate_record_and_one_validator_answer) :-
    fixture(S,M), canonical_hash(Hash),
    digest(S, Actual), assertion(Hash == Actual),
    expected_record(Hash, Expected),
    findall(R, validate(S,M,R), Records),
    assertion(Records == [Expected]), assertion(ground(Expected)).

test(no_source_or_metadata_predicate_installed) :-
    fixture(S,M), validate(S,M,_),
    assertion(\+ current_predicate(source_contracts:sum_to/2)),
    assertion(\+ current_predicate(source_contracts:proof_contract/5)),
    assertion(\+ current_predicate(sum_to_pilot:sum_to/2)).

test(hash_changes_with_whitespace) :-
    fixture(S,M), suffix(S, "% new comment\n", Changed),
    refused_as(validate(Changed,M,R), source_hash_mismatch), assertion(var(R)),
    rebind(Changed,M,Bound), digest(Changed,H),
    validate(Changed,Bound,New), expected_record(H,Expected),
    assertion(New == Expected), canonical_hash(Old), assertion(H \== Old).

test(alpha_renamed_source_with_new_hash) :-
    fixture(S,M), change(S,
        "sum_to(N, S) :- N > 0, N1 is N - 1, sum_to(N1, S1), S is N + S1.",
        "sum_to(K, Total) :- K > 0, Next is K - 1, sum_to(Next, Prev), Total is K + Prev.",
        Changed),
    rebind(Changed,M,Bound), digest(Changed,H),
    validate(Changed,Bound,R), expected_record(H,Expected), assertion(R == Expected).

test(caller_wrong_module) :-
    fixture(S,M), refused_as(validate_source_contract(other,sum_to/2,S,M,R),
                          unsupported_logical_module), assertion(var(R)).
test(caller_wrong_pi) :-
    fixture(S,M), refused_as(validate_source_contract(sum_to_pilot,sum_to/3,S,M,R),
                          unsupported_predicate), assertion(var(R)).
test(caller_unbound_identity_no_binding) :-
    fixture(S,M), refused_as(validate_source_contract(Mod,sum_to/2,S,M,R),
                          unsupported_logical_module),
    assertion(var(Mod)), assertion(var(R)).
test(metadata_wrong_module) :-
    assert_metadata_refused("logical_module(sum_to_pilot)",
                            "logical_module(other)",metadata_module_mismatch).
test(metadata_wrong_predicate) :-
    assert_metadata_refused("sum_to/2","sum_to_alias/2",metadata_predicate_mismatch).
test(metadata_wrong_hash) :-
    canonical_hash(H), atom_string(H,Old),
    assert_metadata_refused(Old,
        "0000000000000000000000000000000000000000000000000000000000000000",
        source_hash_mismatch).
test(metadata_malformed_hash) :-
    canonical_hash(H), atom_string(H,Old),
    assert_metadata_refused(Old,"not_a_hash",malformed_source_hash).
test(metadata_ungrounded) :-
    assert_metadata_refused("scope(one_answer)","scope(X)",metadata_must_be_ground).
test(metadata_wrong_version) :-
    assert_metadata_refused("proof_contract(v1","proof_contract(v2",
                            unsupported_metadata_schema).
test(metadata_missing) :-
    fixture(S,_), refused_as(validate(S,[],R),missing_term(metadata)),assertion(var(R)).
test(metadata_duplicate) :-
    fixture(S,M), append(M,M,Duplicate),
    refused_as(validate(S,Duplicate,R),extra_term(metadata)),assertion(var(R)).
test(metadata_conflict) :-
    fixture(S,M), change(M,"scope(one_answer)","scope(total)",Other),
    append(M,Other,Conflict),
    refused_as(validate(S,Conflict,R),extra_term(metadata)),assertion(var(R)).
test(policy_or_recursive_inference_refused) :-
    fixture(S,M), suffix(M,"proof_policy(sum_to/2,recursive_search(on)).\n",Extra),
    refused_as(validate(S,Extra,R),extra_term(metadata)),assertion(var(R)).
test(metadata_literal_eof) :-
    fixture(S,M), suffix(M,"end_of_file.",Extra),
    refused_as(validate(S,Extra,R),literal_eof_term(metadata)),assertion(var(R)).
% Even if a SWI reader exhausts the stream on a literal token, its
% source span remains within the original bytes. Positional guard must
% refuse that independently of end_of_stream status.
native_eof_position(Text, Position) :-
    setup_call_cleanup(open_string(Text, Stream),
        ( read_term(Stream, a, []),
          read_term(Stream, End, [subterm_positions(Position)]),
          assertion(End == end_of_file) ),
        close(Stream)).
test(synthetic_eof_span_discriminator) :-
    forall(member(Text, ["a.", "a.\n", "a.\r\n\t", "a. % comment",
                         "a. /* end_of_file. */\n"]),
        ( string_length(Text, Length), native_eof_position(Text, Position),
          assertion(source_contracts:synthetic_eof_position(Position, Length)) )),
    forall(member(Text, ["a. end_of_file.", "a. end_of_file.\n",
                         "a. end_of_file.\r\n\t", "a. 'end_of_file'.\n",
                         "a. (end_of_file).\n"]),
        ( string_length(Text, Length), native_eof_position(Text, Position),
          assertion(\+ source_contracts:synthetic_eof_position(Position, Length)) )),
    assertion(\+ source_contracts:synthetic_eof_position(unknown, 2)),
    assertion(\+ source_contracts:synthetic_eof_position(1-100, 2)),
    assertion(\+ source_contracts:synthetic_eof_position(-1-10, 2)),
    assertion(\+ source_contracts:synthetic_eof_position(1-2, 2)).

eof_tokens(["end_of_file.\n", "end_of_file.\r\n\t ",
            "end_of_file. % trailing comment", "end_of_file. /* comment */\n",
            "'end_of_file'.\n", "(end_of_file).\n"]).
eof_layouts(["", "\n", "\r\n\t ", " % end_of_file.",
             " /* end_of_file. */\n", " % trailing comment\n\t"]).

% Strip the fixture's last LF to exercise genuine EOF directly after the
% delimiter as well as EOF after CRLF, comments and ordinary whitespace.
test(metadata_genuine_eof_layouts) :-
    fixture(S,M), once(append(WithoutLF,[10],M)),
    eof_layouts(Layouts),
    forall(member(Layout,Layouts),
        ( suffix(WithoutLF,Layout,Input), validate(S,Input,Record),
          canonical_hash(H), expected_record(H,Expected),
          assertion(Record == Expected) )).
test(metadata_literal_eof_trailing_layout_refused) :-
    fixture(S,M), eof_tokens(Tokens),
    forall(member(Token,Tokens),
        ( suffix(M,Token,Extra),
          refused_as(validate(S,Extra,R),literal_eof_term(metadata)),
          assertion(var(R)) )).
test(metadata_hidden_term_after_quoted_eof) :-
    fixture(S,M), suffix(M,"'end_of_file'.\nproof_policy(sum_to/2,total).",Extra),
    refused_as(validate(S,Extra,R),literal_eof_term(metadata)),assertion(var(R)).
test(metadata_bad_syntax) :-
    fixture(S,_), string_codes("proof_contract(v1,).",M),
    refused_as(validate(S,M,R),syntax_error(metadata)),assertion(var(R)).
test(metadata_wrong_mode) :-
    assert_metadata_refused("in(ground,nat)","in(ground,i64)",unsupported_mode).
test(metadata_nonfresh_output_mode) :-
    assert_metadata_refused("out(fresh,nat)","out(ground,nat)",unsupported_mode).
test(metadata_reordered_mode) :-
    assert_metadata_refused("in(ground,nat), out(fresh,nat)",
                            "out(fresh,nat), in(ground,nat)",unsupported_mode).
test(metadata_wrong_scope) :-
    assert_metadata_refused("scope(one_answer)","scope(total)",unsupported_requested_scope).
test(unknown_operator) :-
    assert_metadata_refused("mul(2,output(2))","div(2,output(2))",unsupported_proposition).
test(wrong_input_position) :-
    assert_metadata_refused("input(1)","input(2)",unsupported_proposition).
test(wrong_output_position) :-
    assert_metadata_refused("output(2)","output(1)",unsupported_proposition).
test(negative_literal) :-
    assert_metadata_refused("mul(2,output(2))","mul(-2,output(2))",unsupported_proposition).
test(float_literal) :-
    assert_metadata_refused("mul(2,output(2))","mul(2.0,output(2))",unsupported_proposition).
test(wrong_prop_root) :-
    assert_metadata_refused("ensures(eq(","ensures(is(",unsupported_proposition).
test(nested_prop_not_nat) :-
    assert_metadata_refused("output(2)","eq(1,1)",unsupported_proposition).
test(bounded_type_walk_for_deep_expression) :-
    assert_metadata_refused("output(2)",
        "add(1,add(1,add(1,add(1,add(1,add(1,add(1,add(1,output(2)))))))))",
        unsupported_proposition).
test(typed_but_false_claim) :-
    assert_metadata_refused("mul(2,output(2))","mul(3,output(2))",unsupported_postcondition).
test(typed_but_reversed_claim_not_inferred) :-
    assert_metadata_refused("mul(2,output(2))","mul(output(2),2)",unsupported_postcondition).
test(source_wrong_base_with_rebound_hash) :-
    assert_source_refused("sum_to(0, 0)","sum_to(0, 1)",unsupported_sum_to_shape).
test(source_wrong_guard_with_rebound_hash) :-
    assert_source_refused("N > 0","N >= 0",unsupported_sum_to_shape).
test(source_wrong_decrement_with_rebound_hash) :-
    assert_source_refused("N - 1","N - 2",unsupported_sum_to_shape).
test(source_wrong_recursive_name_with_rebound_hash) :-
    assert_source_refused("sum_to(N1, S1)","other(N1, S1)",unsupported_sum_to_shape).
test(source_wrong_predicate_with_rebound_hash) :-
    assert_source_refused("sum_to(0, 0)","sum_to_alias(0, 0)",unsupported_sum_to_shape).
test(source_alias_with_rebound_hash) :-
    assert_source_refused("sum_to(N1, S1)","sum_to(N1, S)",unsupported_sum_to_shape).
test(source_wrong_combine_with_rebound_hash) :-
    assert_source_refused("N + S1","N * S1",unsupported_sum_to_shape).
test(source_swapped_operands_with_rebound_hash) :-
    assert_source_refused("N + S1","S1 + N",unsupported_sum_to_shape).
test(source_extra_clause_with_rebound_hash) :-
    fixture(S,M), suffix(S,"sum_to(1,1).\n",Extra), rebind(Extra,M,Bound),
    refused_as(validate(Extra,Bound,R),extra_term(source)),assertion(var(R)).
test(source_missing_recursive_clause) :-
    fixture(_,M), string_codes("sum_to(0,0).\n",S), rebind(S,M,Bound),
    refused_as(validate(S,Bound,R),missing_term(source)),assertion(var(R)).
test(source_literal_eof_with_rebound_hash) :-
    fixture(S,M), suffix(S,"end_of_file.",Extra), rebind(Extra,M,Bound),
    refused_as(validate(Extra,Bound,R),literal_eof_term(source)),assertion(var(R)).
test(source_genuine_eof_layouts) :-
    fixture(S,M), once(append(WithoutLF,[10],S)), eof_layouts(Layouts),
    forall(member(Layout,Layouts),
        ( suffix(WithoutLF,Layout,Input), rebind(Input,M,Bound),
          digest(Input,H), validate(Input,Bound,Record),
          expected_record(H,Expected), assertion(Record == Expected) )).
test(source_literal_eof_trailing_layout_refused) :-
    fixture(S,M), eof_tokens(Tokens),
    forall(member(Token,Tokens),
        ( suffix(S,Token,Extra), rebind(Extra,M,Bound),
          refused_as(validate(Extra,Bound,R),literal_eof_term(source)),
          assertion(var(R)) )).
test(source_module_declaration_not_loaded) :-
    fixture(S,M), prefix(S,":- module(sum_to_pilot,[sum_to/2]).\n",Extra),
    rebind(Extra,M,Bound), refused_as(validate(Extra,Bound,R),extra_term(source)),
    assertion(var(R)), assertion(\+ current_predicate(sum_to_pilot:sum_to/2)).
test(source_hidden_goal_after_eof_with_rebound_hash) :-
    nb_setval(source_contract_callback_ran,false),
    fixture(S,M), suffix(S,"end_of_file.\n:- user:source_contract_marker.\n",Extra),
    rebind(Extra,M,Bound), refused_as(validate(Extra,Bound,R),literal_eof_term(source)),
    assertion(var(R)), assertion(nb_getval(source_contract_callback_ran,false)).
% Positive controls: directly run the trusted marker mechanisms (including
% a fixed quasiquotation without collection) to establish discrimination.
test(marker_controls_can_fire) :-
    nb_setval(source_contract_callback_ran,false),
    user:source_contract_marker,
    assertion(nb_getval(source_contract_callback_ran,true)),
    nb_setval(source_contract_callback_ran,false),
    put_attr(A,user,source_contract_marker), A = value,
    assertion(nb_getval(source_contract_callback_ran,true)),
    nb_setval(source_contract_callback_ran,false),
    source_contracts:term_expansion((:- user:source_contract_marker), []),
    assertion(nb_getval(source_contract_callback_ran,true)),
    nb_setval(source_contract_callback_ran,false),
    setup_call_cleanup(open_string("{|source_contract_marker||text|}.",Stream),
        read_term(Stream,Term,[module(source_contracts)]),close(Stream)),
    assertion(Term == replaced),
    assertion(nb_getval(source_contract_callback_ran,true)).
test(source_directive_and_expansion_not_executed) :-
    nb_setval(source_contract_callback_ran,false),
    fixture(S,M), suffix(S,":- user:source_contract_marker.\n",Extra),
    rebind(Extra,M,Bound), refused_as(validate(Extra,Bound,R),extra_term(source)),
    assertion(var(R)), assertion(nb_getval(source_contract_callback_ran,false)).
test(source_extra_body_goal_not_executed) :-
    nb_setval(source_contract_callback_ran,false),
    assert_source_refused("S is N + S1.","S is N + S1, user:source_contract_marker.",
                          unsupported_sum_to_shape),
    assertion(nb_getval(source_contract_callback_ran,false)).
test(metadata_directive_and_expansion_not_executed) :-
    nb_setval(source_contract_callback_ran,false),
    fixture(S,M), suffix(M,":- user:source_contract_marker.\n",Extra),
    refused_as(validate(S,Extra,R),extra_term(metadata)),assertion(var(R)),
    assertion(nb_getval(source_contract_callback_ran,false)).
test(metadata_goal_not_evaluated) :-
    nb_setval(source_contract_callback_ran,false),
    assert_metadata_refused("output(2)","user:source_contract_marker",unsupported_proposition),
    assertion(nb_getval(source_contract_callback_ran,false)).
test(source_quasiquotation_not_executed) :-
    nb_setval(source_contract_callback_ran,false),
    fixture(S,M), suffix(S,"{|source_contract_marker||text|}.\n",Extra),
    rebind(Extra,M,Bound), refused_as(validate(Extra,Bound,R),quasi_quotation(source)),
    assertion(var(R)), assertion(nb_getval(source_contract_callback_ran,false)).
test(metadata_quasiquotation_not_executed) :-
    nb_setval(source_contract_callback_ran,false),
    fixture(S,M), suffix(M,"{|source_contract_marker||text|}.\n",Extra),
    refused_as(validate(S,Extra,R),quasi_quotation(metadata)), assertion(var(R)),
    assertion(nb_getval(source_contract_callback_ran,false)).
test(cyclic_source_refused) :-
    fixture(_,M), S = [32|S],
    refused_as(validate(S,M,R),bytes_too_large_or_cyclic(source)),assertion(var(R)).
test(cyclic_metadata_refused) :-
    fixture(S,_), M = [32|M],
    refused_as(validate(S,M,R),bytes_too_large_or_cyclic(metadata)),assertion(var(R)).
test(unground_source_refused_without_binding) :-
    fixture(_,M), S = [X],
    refused_as(validate(S,M,R),bytes_must_be_ground_list(source)),
    assertion(var(X)), assertion(var(R)).
test(attributed_metadata_byte_no_callback) :-
    nb_setval(source_contract_callback_ran,false),
    fixture(S,_), put_attr(X,user,source_contract_marker),
    refused_as(validate(S,[X],R),bytes_must_be_ground_list(metadata)),
    assertion(attvar(X)), assertion(var(R)),
    assertion(nb_getval(source_contract_callback_ran,false)).
test(improper_source_list) :-
    fixture(_,M), refused_as(validate([32|tail],M,R),bytes_must_be_ground_list(source)),
    assertion(var(R)).
test(source_not_byte_list) :-
    fixture(_,M), refused_as(validate("text",M,R),bytes_must_be_ground_list(source)),
    assertion(var(R)).
test(non_ascii_source_byte) :-
    fixture(_,M), refused_as(validate([195,169],M,R),unsupported_text_byte(source)),
    assertion(var(R)).
test(open_source_tail_no_binding) :-
    fixture(_,M), S = [32|Tail],
    refused_as(validate(S,M,R),bytes_must_be_ground_list(source)),
    assertion(var(Tail)),assertion(var(R)).
test(non_integer_metadata_byte) :-
    fixture(S,_), refused_as(validate(S,[32.0],R),unsupported_text_byte(metadata)),
    assertion(var(R)).
test(source_byte_budget) :-
    fixture(_,M), length(S,16385), maplist(=(32),S),
    refused_as(validate(S,M,R),bytes_too_large_or_cyclic(source)),assertion(var(R)).
test(metadata_byte_budget) :-
    fixture(S,_), length(M,16385), maplist(=(32),M),
    refused_as(validate(S,M,R),bytes_too_large_or_cyclic(metadata)),assertion(var(R)).
test(prebound_record_refused) :-
    fixture(S,M), refused_as(validate(S,M,existing),output_must_be_fresh_plain).
test(attributed_record_refused_without_callback) :-
    nb_setval(source_contract_callback_ran,false),fixture(S,M),
    put_attr(R,user,source_contract_marker),
    refused_as(validate(S,M,R),output_must_be_fresh_plain),
    assertion(attvar(R)),assertion(nb_getval(source_contract_callback_ran,false)).

sample(Args, Evidence) :-
    fixture(S,M), sample_contract_model(sum_to_pilot,sum_to/2,S,M,Args,Evidence).
test(sample_leaves_call_slot_unbound) :-
    canonical_hash(H),
    findall(E, sample([5,_],E), Results),
    Expected = contract_model_sample(source_hash(sha256(H)),input(5),model_output(15),
                                     proposition_holds(true),evidence(finite_model_only),
                                     source_proof(not_proved)),
    assertion(Results == [Expected]),
    sample([5,Slot],E), assertion(var(Slot)), assertion(E == Expected).
test(sample_revalidates_source_hash) :-
    fixture(S,M), suffix(S," % changed\n",Changed),
    refused_as(sample_contract_model(sum_to_pilot,sum_to/2,Changed,M,[5,Slot],E),
               source_hash_mismatch), assertion(var(Slot)), assertion(var(E)).
test(sample_wrong_arity) :-
    refused_as(sample([5],E),unsupported_call_arity),assertion(var(E)).
test(sample_cyclic_args) :-
    Args = [5|Args], refused_as(sample(Args,E),unsupported_call_arity),assertion(var(E)).
test(sample_open_tail_without_binding) :-
    Args = [5,Slot|Tail], refused_as(sample(Args,E),unsupported_call_arity),
    assertion(var(Slot)),assertion(var(Tail)),assertion(var(E)).
test(sample_unbound_input) :-
    refused_as(sample([N,Slot],E),unsupported_call_input),
    assertion(var(N)),assertion(var(Slot)),assertion(var(E)).
test(sample_negative_input) :-
    refused_as(sample([-1,Slot],E),unsupported_call_input),
    assertion(var(Slot)),assertion(var(E)).
test(sample_float_input) :-
    refused_as(sample([1.0,Slot],E),unsupported_call_input),
    assertion(var(Slot)),assertion(var(E)).
test(sample_expression_input_not_called) :-
    nb_setval(source_contract_callback_ran,false),
    refused_as(sample([user:source_contract_marker,Slot],E),unsupported_call_input),
    assertion(var(Slot)),assertion(var(E)),
    assertion(nb_getval(source_contract_callback_ran,false)).
test(sample_prebound_call_output) :-
    refused_as(sample([5,15],E),unsupported_call_output),assertion(var(E)).
test(sample_attributed_call_output_no_callback) :-
    nb_setval(source_contract_callback_ran,false),put_attr(Slot,user,source_contract_marker),
    refused_as(sample([5,Slot],E),unsupported_call_output),
    assertion(attvar(Slot)),assertion(var(E)),
    assertion(nb_getval(source_contract_callback_ran,false)).
test(sample_alias_call_slot_and_evidence) :-
    refused_as(sample([5,Both],Both),unsupported_call_output),assertion(var(Both)).
test(sample_attributed_evidence_no_callback) :-
    nb_setval(source_contract_callback_ran,false),put_attr(E,user,source_contract_marker),
    refused_as(sample([5,Slot],E),output_must_be_fresh_plain),
    assertion(var(Slot)),assertion(attvar(E)),
    assertion(nb_getval(source_contract_callback_ran,false)).
test(sample_budget_exhaustion) :-
    refused_as(sample([257,Slot],E),model_sample_budget),
    assertion(var(Slot)),assertion(var(E)).

% Only the byte-pinned checked-in fixture is executed, in a test-only module.
% User-supplied and refusal text is never installed. Enumerate all solutions
% for 0..256 to obtain finite evidence of one answer for each sampled mode.
test(finite_pinned_oracle_all_257_inputs) :-
    fixture(S,M), canonical_hash(H), digest(S, Actual), assertion(Actual == H),
    source_path(Path),
    setup_call_cleanup(
        source_contract_oracle:load_files(Path,[silent(true)]),
        forall(between(0,256,N),
            ( sample_contract_model(sum_to_pilot,sum_to/2,S,M,[N,Slot],E),
              assertion(var(Slot)),
              E = contract_model_sample(source_hash(sha256(H)),input(N),
                      model_output(V),proposition_holds(true),evidence(finite_model_only),
                      source_proof(not_proved)),
              findall(Answer,source_contract_oracle:sum_to(N,Answer),Answers),
              assertion(Answers == [V]),
              Closed is N*(N+1)//2, assertion(V == Closed) )),
        unload_file(Path)).


% The second closed case deliberately uses the same parser and sampler
% boundary, but a different exact logical identity, formula and model.
square_fixture(S,M) :-
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.pl',S,[type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.contract',M,[type(binary)]).
square_hash(b5f7f23f1991a9ce068e22a4a95884558979e01a0a5a48d1c9a198f128df9349).
square_validate(S,M,R) :-
    validate_source_contract(sum_squares_to_pilot,sum_squares_to/2,S,M,R).
square_sample(S,M,Args,E) :-
    sample_contract_model(sum_squares_to_pilot,sum_squares_to/2,S,M,Args,E).
square_prop(eq(mul(6,output(2)),mul(mul(input(1),add(input(1),1)),add(mul(2,input(1)),1)))).
square_record(H,contract_candidate(v1,
    source(logical_module(sum_squares_to_pilot),sum_squares_to/2,sha256(H)),
    mode([in(ground,nat),out(fresh,nat)]),requested_scope(one_answer),
    ensures(P),model(sum_squares_to_nat_v1),evidence(exact_clause_shape),
    status(source_proof(not_proved),lowering_proof(not_proved),
           target_safety(not_checked),admission(not_admitted)))) :-
    square_prop(P).
square_rebind(S,M,Bound) :-
    digest(S,H), square_hash(Old), atom_string(Old,A), atom_string(H,B),
    change(M,A,B,Bound).

test(square_candidate_exact_and_canonical_fixture_parity) :-
    square_fixture(S,M), square_hash(H), digest(S,Actual), assertion(H == Actual),
    read_file_to_codes('tests/lean_sidecar/inputs/sum_squares_to.pl',Lean,[type(binary)]),
    assertion(S == Lean),
    square_record(H,Expected), findall(R,square_validate(S,M,R),Rs),
    assertion(Rs == [Expected]).
test(square_no_source_loaded) :-
    square_fixture(S,M), square_validate(S,M,_),
    assertion(\+ current_predicate(source_contracts:sum_squares_to/2)),
    assertion(\+ current_predicate(sum_squares_to_pilot:sum_squares_to/2)).
test(square_identity_not_bound) :-
    square_fixture(S,M),
    refused_as(validate_source_contract(Mod,sum_squares_to/2,S,M,R),unsupported_logical_module),
    assertion(var(Mod)), assertion(var(R)),
    refused_as(validate_source_contract(sum_squares_to_pilot,PI,S,M,R),unsupported_predicate),
    assertion(var(PI)), assertion(var(R)).
test(cross_model_identity_refused) :-
    fixture(S0,M0), square_fixture(S,M),
    refused_as(validate_source_contract(sum_to_pilot,sum_squares_to/2,S,M,R),unsupported_predicate),
    refused_as(validate_source_contract(sum_squares_to_pilot,sum_to/2,S0,M0,R),unsupported_predicate),
    refused_as(square_validate(S0,M0,R),metadata_module_mismatch),
    refused_as(validate(S,M,R),metadata_module_mismatch), assertion(var(R)).
test(square_changed_source_requires_rebinding) :-
    square_fixture(S,M), suffix(S,"%layout\n",Changed),
    refused_as(square_validate(Changed,M,R),source_hash_mismatch), assertion(var(R)),
    square_rebind(Changed,M,Bound), digest(Changed,H),square_record(H,Expected),
    square_validate(Changed,Bound,R), assertion(R == Expected).
test(square_rebound_wrong_recurrence_refused) :-
    square_fixture(S,M),
    forall(member(Other,["N + S1","N * N * N + S1","S1 + N * N"]),
      (change(S,"N * N + S1",Other,Changed),square_rebind(Changed,M,Bound),
       refused_as(square_validate(Changed,Bound,R),unsupported_sum_squares_to_shape),
       assertion(var(R)))).
test(square_formula_must_match_exact_tree) :-
    square_fixture(S,M),
    forall(member(Old-New,["mul(6,output(2))"-"mul(2,output(2))",
                          "mul(mul(input(1),add(input(1),1)),add(mul(2,input(1)),1))"-
                          "mul(input(1),mul(add(input(1),1),add(mul(2,input(1)),1)))"]),
      (change(M,Old,New,Changed), refused_as(square_validate(S,Changed,R),unsupported_postcondition),
       assertion(var(R)))).
test(square_mode_and_scope_refusal) :-
    square_fixture(S,M),
    change(M,"out(fresh,nat)","out(ground,nat)",BadMode),
    refused_as(square_validate(S,BadMode,R),unsupported_mode),
    change(M,"one_answer","total",BadScope),
    refused_as(square_validate(S,BadScope,R),unsupported_requested_scope),
    assertion(var(R)).
test(square_no_extra_terms_or_literal_eof) :-
    square_fixture(S,M), suffix(S,"end_of_file.\n",Extra), square_rebind(Extra,M,Bound),
    refused_as(square_validate(Extra,Bound,R),literal_eof_term(source)),
    suffix(M,"end_of_file.\n",ExtraM),
    refused_as(square_validate(S,ExtraM,R),literal_eof_term(metadata)), assertion(var(R)).
test(square_sampler_requires_plain_fresh_slot_and_bound) :-
    square_fixture(S,M),
    refused_as(square_sample(S,M,[5,R],R),unsupported_call_output), assertion(var(R)),
    refused_as(square_sample(S,M,[257,Slot],R),model_sample_budget),
    assertion(var(Slot)), assertion(var(R)).
test(square_finite_pinned_oracle_all_257_inputs) :-
    square_fixture(S,M), square_hash(H), digest(S,Actual), assertion(H == Actual),
    Path = 'tests/source_contracts/fixtures/sum_squares_to.pl',
    setup_call_cleanup(
      source_contract_square_oracle:load_files(Path,[silent(true)]),
      forall(between(0,256,N),
        (square_sample(S,M,[N,Slot],E), assertion(var(Slot)),
         E = contract_model_sample(source_hash(sha256(H)),input(N),model_output(V),
                   proposition_holds(true),evidence(finite_model_only),source_proof(not_proved)),
         findall(Answer,source_contract_square_oracle:sum_squares_to(N,Answer),As),
         assertion(As == [V]), Closed is N*(N+1)*(2*N+1)//6, assertion(V == Closed))),
      unload_file(Path)).

:- end_tests(source_contracts).
