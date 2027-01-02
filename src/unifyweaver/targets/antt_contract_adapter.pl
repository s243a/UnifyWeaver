:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
:- module(antt_contract_adapter, [antt_contract_package/5]).
:- use_module('../proof/source_contracts', [validate_source_contract/5]).
:- use_module(antt_sidecars, [antt_sidecar_package/3]).
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).

%% antt_contract_package(+Module,+PI,+SourceBytes,+MetadataBytes,-Result)
% Standalone, opt-in research-only adapter. Revalidate input bytes; never
% trust a caller's candidate record, consult source, write files, run a
% checker, import a theorem, or modify dispatch/admission.
antt_contract_package(Module, PI, SourceBytes, MetadataBytes, Result) :-
    require((var(Result), \+ attvar(Result)), output_must_be_fresh_plain),
    validate_source_contract(Module, PI, SourceBytes, MetadataBytes, Candidate),
    % This exact mapping is the one closed AST admitted by the shared
    % parser. A later new model, mode, formula or status must not inherit
    % this adapter accidentally.
    require((ground(Candidate), acyclic_term(Candidate),
             mapping_candidate(Candidate)), unsupported_antt_contract),
    digest(MetadataBytes, octet, MetaHash),
    string_codes(Source, SourceBytes),
    antt_sidecar_package(sum_to_nat, Source, BasePackage),
    require(reviewed_base(BasePackage, Project, Model, Consumer),
            unexpected_antt_base_package),
    closed_form_text(ClosedForm),
    proof_consumer_text(ProofConsumer),
    Package = package(sum_to/2, sum_to_contract_nat,
        [file('antt-project.json', Project),
         file('src/Lib.antt', "pub mod Model\nmod Consumer\npub mod ClosedForm\nmod ProofConsumer\n"),
         file('src/Model.antt', Model),
         file('src/Consumer.antt', Consumer),
         file('src/ClosedForm.antt', ClosedForm),
         file('src/ProofConsumer.antt', ProofConsumer)]),
    Result = contract_sidecar(v1, Candidate, metadata_hash(sha256(MetaHash)),
        target_mapping(antt, mathematical_nat_only,
            model('uwsumto.Model.sum_to'),
            theorem('uwsumto.ClosedForm.sum_to_twice')),
        verification(not_checked, research_only), Package).

require(Goal, Reason) :-
    ( once(Goal) -> true ; throw(refused(Reason)) ).

mapping_candidate(contract_candidate(v1,
    source(logical_module(sum_to_pilot),sum_to/2,sha256(_)),
    mode([in(ground,nat),out(fresh,nat)]),requested_scope(one_answer),
    ensures(eq(mul(2,output(2)),mul(input(1),add(input(1),1)))),
    model(sum_to_nat_v1),evidence(exact_clause_shape),
    status(source_proof(not_proved),lowering_proof(not_proved),
           target_safety(not_checked),admission(not_admitted)))).

% The generated package must still be the reviewed opaque-model interface.
% These are UTF-8 byte digests of the four existing sum_to golden members.
% A future change to the project or model/consumer text must be reviewed,
% even if it is still accepted by the legacy opt-in emitter.
reviewed_base(package(sum_to/2,sum_to_nat,
    [file('antt-project.json',Project),file('src/Lib.antt',Lib),
     file('src/Model.antt',Model),file('src/Consumer.antt',Consumer)]),
    Project,Model,Consumer) :-
    reviewed_text(Project,'32f25158160f1d5530ddbfe23d0d6464c5eb025e6c1cdbfe62f0a2391bbbcc42'),
    reviewed_text(Lib,'4251fe7a0cd9946966cce6f8a36819771dcd60603298ea45428d4d630eedfa1c'),
    reviewed_text(Model,'270ce8948006f07c33a1a46aa7942223a7e88c3286884eaf44522f4d750c15fd'),
    reviewed_text(Consumer,'3816fcd9d6740bc15d96cf1eaa8e32be557c28d1b840e31ce27e1030d303f7a5').

reviewed_text(Text, Expected) :-
    string(Text), digest(Text, utf8, Observed), Observed == Expected.

digest(Data, Encoding, Hash) :-
    sha_hash(Data, Digest, [algorithm(sha256),encoding(Encoding)]),
    hash_atom(Digest, Hash).

% Fixed source text from the reviewed triangular fixture, tested
% byte-for-byte against that fixture. No caller text is interpolated.
closed_form_text("from std.Nat use zero, suc, two, ℕ, ◌+◌, ◌*◌, mul-add, two-mul, add_comm, add_assoc, suc-mul
from std.Path use ap, sym, ◌∙◌, ◌≡◌
from uwsumto.Model use sum_to, sum_to_base, sum_to_suc

-- Independent proof from the opaque Model's public equations.
-- Multiplication and addition are standard unary natural arithmetic.
pub sum_to_twice : (n : ℕ) → two * sum_to n ≡ n * suc n
sum_to_twice zero = ap (λ (x : ℕ). two * x) sum_to_base
sum_to_twice (suc n) =
    ap (λ (x : ℕ). two * x) (sum_to_suc n)
    ∙ mul-add two (suc n) (sum_to n)
    ∙ ap (λ (x : ℕ). two * suc n + x) (sum_to_twice n)
    ∙ ap (λ (x : ℕ). x + n * suc n) (two-mul (suc n))
    ∙ add_comm (suc n + suc n) (n * suc n)
    ∙ sym (add_assoc (n * suc n) (suc n) (suc n))
    ∙ ap (λ (x : ℕ). x + suc n) (sym (suc-mul n (suc n)))
").
proof_consumer_text("from std.Nat use suc, two, ℕ, ◌*◌
from std.Path use ◌≡◌
from uwsumto.Model use sum_to
from uwsumto.ClosedForm use sum_to_twice

closed_form_again : (n : ℕ) → two * sum_to n ≡ n * suc n
closed_form_again n = sum_to_twice n
").
