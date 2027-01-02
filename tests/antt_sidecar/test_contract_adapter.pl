:- encoding(utf8).
:- use_module('../../src/unifyweaver/targets/antt_sidecars').
:- use_module('../../src/unifyweaver/targets/antt_contract_adapter').
:- use_module('../../src/unifyweaver/proof/source_contracts').
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).
:- use_module(library(readutil), [read_file_to_codes/3,read_file_to_string/3]).
:- use_module(library(plunit)).
:- use_module(library(debug), [assertion/1]).
:- use_module(library(lists), [member/2,append/3]).
:- multifile user:attr_unify_hook/2.
user:attr_unify_hook(antt_contract_marker, _) :-
    nb_setval(antt_contract_callback, true).

:- begin_tests(antt_contract_adapter).

fixture(S,M) :-
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.pl',S,[type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract',M,[type(binary)]).
adapt(S,M,R) :- antt_contract_package(sum_to_pilot,sum_to/2,S,M,R).
digest(Data,Enc,Hash) :-
    sha_hash(Data,D,[algorithm(sha256),encoding(Enc)]), hash_atom(D,Hash).
canon_hash(c83a5ddfabf11516977020fc2902ceda85182bf6378920388cc2090d845d583b).
refuse(Goal, Reason) :-
    catch((once(Goal) -> Outcome=accepted ; Outcome=failed),
          refused(R),Outcome=refused(R)),
    assertion(Outcome == refused(Reason)).
replace(Bytes,Old,New,Changed) :-
    string_codes(Text,Bytes),
    once(sub_string(Text,Before,Len,After,Old)),
    sub_string(Text,0,Before,_,Prefix),
    Start is Before+Len,
    sub_string(Text,Start,After,0,Suffix),
    atomics_to_string([Prefix,New,Suffix],Out),
    string_codes(Out,Changed).
append_text(Bytes,Text,Changed) :-
    string_codes(Text,Tail), append(Bytes,Tail,Changed).
rebind(Source,Meta,Bound) :-
    canon_hash(Old), digest(Source,octet,New),
    atom_string(Old,OldS), atom_string(New,NewS),
    replace(Meta,OldS,NewS,Bound).

expected_mapping(target_mapping(antt,mathematical_nat_only,
    model('uwsumto.Model.sum_to'),theorem('uwsumto.ClosedForm.sum_to_twice'))).
golden_bundle(Files) :-
    findall(Rel,member(file(Rel,_),Files),Paths),
    assertion(Paths == ['antt-project.json','src/Lib.antt','src/Model.antt',
                        'src/Consumer.antt','src/ClosedForm.antt','src/ProofConsumer.antt']),
    forall(member(file(Rel,Text),Files),
        ( atom_concat('tests/antt_sidecar/sum_to_closed_form/positive/package/',Rel,Path),
          read_file_to_codes(Path,ExpectedBytes,[type(binary)]),
          digest(ExpectedBytes,octet,H),
          digest(Text,utf8,Actual),
          assertion(Actual == H),
          read_file_to_string(Path,Expected,[encoding(utf8)]),
          assertion(Text == Expected)
        )).

test(exact_one_ground_record_and_reviewed_six_files) :-
    fixture(S,M),
    validate_source_contract(sum_to_pilot,sum_to/2,S,M,Candidate),
    digest(M,octet,MetaHash), expected_mapping(Mapping),
    findall(R,adapt(S,M,R),Rows), assertion(length(Rows,1)),
    Rows=[R], assertion(ground(R)),
    R=contract_sidecar(v1,C,metadata_hash(sha256(H)),Mapping,
          verification(not_checked,research_only),package(sum_to/2,sum_to_contract_nat,Files)),
    assertion(C == Candidate), assertion(H == MetaHash),
    golden_bundle(Files).

test(rebound_source_and_metadata_have_distinct_identity_but_same_model) :-
    fixture(S,M), adapt(S,M,A),
    replace(S,"N1 is N - 1","Next is N - 1",S1),
    replace(S1,"sum_to(N1, S1)","sum_to(Next, S1)",S2),
    append_text(S2,"% changed layout\n",S3),
    refuse(adapt(S3,M,R),source_hash_mismatch), assertion(var(R)),
    rebind(S3,M,NewMeta), digest(S3,octet,NewHash),
    adapt(S3,NewMeta,B),
    A=contract_sidecar(v1,C0,metadata_hash(sha256(M0)),Map,V,P),
    B=contract_sidecar(v1,C1,metadata_hash(sha256(M1)),Map,V,P),
    assertion(C0 \== C1), assertion(M0 \== M1),
    C1=contract_candidate(v1,source(_,_,sha256(NewHash)),_,_,_,_,_,_),
    digest(NewMeta,octet,M1).

test(exact_metadata_bytes_even_if_ast_same) :-
    fixture(S,M), append_text(M,"% extra metadata layout\n",M2),
    adapt(S,M,A), adapt(S,M2,B),
    A=contract_sidecar(v1,C,metadata_hash(sha256(H1)),Map,V,P),
    B=contract_sidecar(v1,C,metadata_hash(sha256(H2)),Map,V,P),
    assertion(H1 \== H2), digest(M2,octet,H2).

test(unknown_identity_and_unbound_inputs) :-
    fixture(S,M),
    refuse(antt_contract_package(other,sum_to/2,S,M,R1),unsupported_logical_module),
    refuse(antt_contract_package(sum_to_pilot,sum_to/3,S,M,R2),unsupported_predicate),
    refuse(antt_contract_package(Mod,sum_to/2,S,M,R3),unsupported_logical_module),
    assertion(var(Mod)), assertion(var(R1)), assertion(var(R2)), assertion(var(R3)).

test(ground_record_is_not_a_capability) :-
    fixture(S,M), adapt(S,M,Out),
    refuse(adapt(S,M,Out),output_must_be_fresh_plain),
    Out=contract_sidecar(v1,Record,_,_,_,_),
    refuse(adapt(Record,M,R),bytes_must_be_ground_list(source)), assertion(var(R)),
    refuse(adapt(S,Record,R),bytes_must_be_ground_list(metadata)), assertion(var(R)).

test(attributed_output_refuses_without_unifying) :-
    fixture(S,M), nb_setval(antt_contract_callback,false),
    put_attr(R,user,antt_contract_marker),
    refuse(adapt(S,M,R),output_must_be_fresh_plain),
    assertion(get_attr(R,user,antt_contract_marker)),
    assertion(nb_getval(antt_contract_callback,false)),
    del_attr(R,user).

test(changed_contract_parts_rejected,
     [forall(member(Old-New-Reason,
       ["logical_module(sum_to_pilot)"-"logical_module(other)"-metadata_module_mismatch,
        "sum_to/2"-"sum_to/3"-metadata_predicate_mismatch,
        "in(ground,nat)"-"in(ground,int)"-unsupported_mode,
        "scope(one_answer)"-"scope(many_answers)"-unsupported_requested_scope,
        "input(1)"-"input(2)"-unsupported_proposition,
        "mul(2,output(2))"-"mul(3,output(2))"-unsupported_postcondition,
        "mul(2,output(2))"-"mul(output(2),2)"-unsupported_postcondition,
        "proof_contract(v1,"-"proof_contract(v2,"-unsupported_metadata_schema]))]) :-
    fixture(S,M), replace(M,Old,New,Bad),
    refuse(adapt(S,Bad,R),Reason), assertion(var(R)).

test(rebound_wrong_recurrence_rejected) :-
    fixture(S,M), replace(S,"N + S1","N * S1",Bad), rebind(Bad,M,Bound),
    refuse(adapt(Bad,Bound,R),unsupported_sum_to_shape), assertion(var(R)).

test(rebound_extra_source_and_literal_eof_rejected) :-
    fixture(S,M), append_text(S,"sum_to(1,2).\n",Bad), rebind(Bad,M,B1),
    refuse(adapt(Bad,B1,R),extra_term(source)), assertion(var(R)),
    append_text(S,"end_of_file.\n",Bad2), rebind(Bad2,M,B2),
    refuse(adapt(Bad2,B2,R),literal_eof_term(source)), assertion(var(R)),
    append_text(M,"end_of_file.\n",Bad3),
    refuse(adapt(S,Bad3,R),literal_eof_term(metadata)), assertion(var(R)).

test(cyclic_and_open_byte_lists) :-
    fixture(S,M), Cycle=[32|Cycle],
    refuse(adapt(Cycle,M,R),bytes_too_large_or_cyclic(source)), assertion(var(R)),
    refuse(adapt(S,Cycle,R),bytes_too_large_or_cyclic(metadata)), assertion(var(R)),
    refuse(adapt([32|Tail],M,R),bytes_must_be_ground_list(source)),
    assertion(var(Tail)), assertion(var(R)).

test(reviewed_base_mutation_refused) :-
    fixture(S,_), string_codes(Text,S),
    antt_sidecar_package(sum_to_nat,Text,Original),
    Original=package(sum_to/2,sum_to_nat,[F1,F2,file(M,Model),F4]),
    assertion(antt_contract_adapter:reviewed_base(Original,_,_,_)),
    string_concat(Model,"% changed model",Wrong),
    Mutated=package(sum_to/2,sum_to_nat,[F1,F2,file(M,Wrong),F4]),
    assertion(\+ antt_contract_adapter:reviewed_base(Mutated,_,_,_)),
    assertion(\+ antt_contract_adapter:reviewed_base(
        package(sum_to/2,sum_to_nat,[F1,F2,file(M,Model),F4,F4]),_,_,_)).

test(old_sidecar_unchanged_and_no_source_installed) :-
    fixture(S,M), string_codes(Text,S),
    antt_sidecar_package(sum_to_nat,Text,Before),
    adapt(S,M,_),
    antt_sidecar_package(sum_to_nat,Text,After), assertion(Before == After),
    Before=package(sum_to/2,sum_to_nat,Files),
    forall(member(file(Rel,Txt),Files),
      (atom_concat('tests/antt_sidecar/sum_to/golden/',Rel,Path),
       read_file_to_string(Path,E,[encoding(utf8)]), assertion(Txt == E))),
    assertion(\+ current_predicate(sum_to_pilot:sum_to/2)),
    assertion(\+ current_predicate(antt_contract_adapter:sum_to/2)),
    assertion(\+ current_predicate(antt_contract_adapter:proof_contract/5)).

square_fixture(S,M) :-
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.pl',S,[type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.contract',M,[type(binary)]).
square_adapt(S,M,R) :-
    antt_contract_package(sum_squares_to_pilot,sum_squares_to/2,S,M,R).
square_rebind(S0,S,M,NewM) :-
    digest(S0,octet,H0), digest(S,octet,H),
    atom_string(H0,T0), atom_string(H,T),
    replace(M,T0,T,NewM).
square_golden(Files) :-
    findall(Rel,member(file(Rel,_),Files),Paths),
    assertion(Paths == ['antt-project.json','src/Lib.antt','src/Model.antt',
                        'src/Consumer.antt','src/ClosedForm.antt','src/ProofConsumer.antt']),
    forall(member(file(Rel,Text),Files),
      ( atom_concat('tests/antt_sidecar/sum_squares_to_closed_form/positive/package/',Rel,Path),
        read_file_to_codes(Path,ExpectedBytes,[type(binary)]),
        digest(ExpectedBytes,octet,H), digest(Text,utf8,Actual),
        assertion(Actual == H),
        read_file_to_string(Path,Expected,[encoding(utf8)]),
        assertion(Text == Expected))).

test(square_exact_one_candidate_and_reviewed_package) :-
    square_fixture(S,M),
    digest(S,octet,SourceHash), digest(M,octet,MetaHash),
    assertion(SourceHash == 'b5f7f23f1991a9ce068e22a4a95884558979e01a0a5a48d1c9a198f128df9349'),
    assertion(MetaHash == '3dd9f0cd820f6dc1f46c4806f41bdfdf81da99aa21f77fa5bf88bdc4e3b75246'),
    validate_source_contract(sum_squares_to_pilot,sum_squares_to/2,S,M,Candidate),
    findall(R,square_adapt(S,M,R),[R]),
    assertion(ground(R)),
    R=contract_sidecar(v1,Record,metadata_hash(sha256(H)),
        target_mapping(antt,mathematical_nat_only,
          model('uwsumsquares.Model.sum_squares_to'),
          theorem('uwsumsquares.ClosedForm.sum_squares_six')),
        verification(not_checked,research_only),
        package(sum_squares_to/2,sum_squares_to_contract_nat,Files)),
    assertion(Candidate == Record), assertion(H == MetaHash),
    assertion(\+ antt_contract_adapter:mapping_candidate(Record)),
    square_golden(Files).

test(square_cross_contract_refusals) :-
    square_fixture(S,M), fixture(T,TM),
    refuse(adapt(S,M,R1),metadata_module_mismatch),
    refuse(square_adapt(T,TM,R2),metadata_module_mismatch),
    refuse(square_adapt(T,M,R3),source_hash_mismatch),
    refuse(antt_contract_package(sum_squares_to_pilot,sum_to/2,S,M,R4),unsupported_predicate),
    assertion(var(R1)), assertion(var(R2)), assertion(var(R3)), assertion(var(R4)).

test(square_mutated_formula_mode_scope_and_schema,
     [forall(member(Old-New-Reason,
       ["mul(6,output(2))"-"mul(2,output(2))"-unsupported_postcondition,
        "add(mul(2,input(1)),1)"-"add(input(1),1)"-unsupported_postcondition,
        "in(ground,nat)"-"in(ground,int)"-unsupported_mode,
        "scope(one_answer)"-"scope(many_answers)"-unsupported_requested_scope,
        "proof_contract(v1,"-"proof_contract(v2,"-unsupported_metadata_schema]))]) :-
    square_fixture(S,M), replace(M,Old,New,Bad),
    refuse(square_adapt(S,Bad,R),Reason), assertion(var(R)).

test(square_rebound_bad_recurrence_and_directive_rejected) :-
    square_fixture(S,M), replace(S,"N * N + S1","N + S1",Wrong),
    square_rebind(S,Wrong,M,WrongM),
    refuse(square_adapt(Wrong,WrongM,R1),unsupported_sum_squares_to_shape),
    append_text(S,":- halt.\n",Extra),
    square_rebind(S,Extra,M,ExtraM),
    refuse(square_adapt(Extra,ExtraM,R2),extra_term(source)),
    assertion(var(R1)), assertion(var(R2)).

test(square_rebound_variant_and_exact_metadata_identity) :-
    square_fixture(S,M), square_adapt(S,M,A),
    replace(S,"N1 is N - 1","Prev is N - 1",S1),
    replace(S1,"sum_squares_to(N1, S1)","sum_squares_to(Prev, S1)",S2),
    refuse(square_adapt(S2,M,R),source_hash_mismatch), assertion(var(R)),
    square_rebind(S,S2,M,M2), square_adapt(S2,M2,B),
    A=contract_sidecar(v1,C0,metadata_hash(sha256(H0)),Map,V,P),
    B=contract_sidecar(v1,C1,metadata_hash(sha256(H1)),Map,V,P),
    assertion(C0 \== C1), assertion(H0 \== H1), digest(M2,octet,H1).

test(square_output_guards_and_nonexecution) :-
    square_fixture(S,M), square_adapt(S,M,Out),
    refuse(square_adapt(S,M,Out),output_must_be_fresh_plain),
    nb_setval(antt_contract_callback,false),
    put_attr(R,user,antt_contract_marker),
    refuse(square_adapt(S,M,R),output_must_be_fresh_plain),
    assertion(get_attr(R,user,antt_contract_marker)),
    assertion(nb_getval(antt_contract_callback,false)), del_attr(R,user),
    assertion(\+ current_predicate(sum_squares_to_pilot:sum_squares_to/2)),
    assertion(\+ current_predicate(antt_contract_adapter:sum_squares_to/2)),
    assertion(\+ current_predicate(antt_contract_adapter:proof_contract/5)).

:- end_tests(antt_contract_adapter).
