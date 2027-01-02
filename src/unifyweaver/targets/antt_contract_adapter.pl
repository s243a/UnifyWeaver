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
             contract_mapping(Candidate, Profile)), unsupported_antt_contract),
    digest(MetadataBytes, octet, MetaHash),
    adapter_package(Profile, SourceBytes, Mapping, Package),
    Result = contract_sidecar(v1, Candidate, metadata_hash(sha256(MetaHash)),
        Mapping, verification(not_checked, research_only), Package).

contract_mapping(Candidate, sum_to) :- mapping_candidate(Candidate).
contract_mapping(Candidate, sum_squares_to) :- square_mapping_candidate(Candidate).

adapter_package(sum_to, SourceBytes, Mapping, Package) :-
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
    Mapping = target_mapping(antt, mathematical_nat_only,
            model('uwsumto.Model.sum_to'),
            theorem('uwsumto.ClosedForm.sum_to_twice')).

% The square model is a separate reviewed research-only fixture, not
% supported by the legacy emitter. Return fixed opaque fixture text only;
% no caller input is interpolated and no external file is read here.
adapter_package(sum_squares_to, _, Mapping,
        package(sum_squares_to/2, sum_squares_to_contract_nat, Files)) :-
    square_fixture(Files),
    Mapping = target_mapping(antt, mathematical_nat_only,
        model('uwsumsquares.Model.sum_squares_to'),
        theorem('uwsumsquares.ClosedForm.sum_squares_six')).

square_mapping_candidate(contract_candidate(v1,
    source(logical_module(sum_squares_to_pilot),sum_squares_to/2,sha256(_)),
    mode([in(ground,nat),out(fresh,nat)]),requested_scope(one_answer),
    ensures(eq(mul(6,output(2)),mul(mul(input(1),add(input(1),1)),add(mul(2,input(1)),1)))),
    model(sum_squares_to_nat_v1),evidence(exact_clause_shape),
    status(source_proof(not_proved),lowering_proof(not_proved),
           target_safety(not_checked),admission(not_admitted)))).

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

% Fixed six-member prefix-square model, byte for byte with #4742.
square_fixture([
    file('antt-project.json', "{\"name\":\"uwsumsquares\",\"src\":\"src\",\"mounts\":{\"std\":\"../std\"}}
"),
    file('src/Lib.antt', "pub mod Model
mod Consumer
pub mod ClosedForm
mod ProofConsumer
"),
    file('src/Model.antt', "from std.Nat use zero, suc, ℕ, ◌+◌, ◌*◌
from std.Path use refl, ◌≡◌

pub sum_squares_to : ℕ → ℕ
sum_squares_to zero = zero
sum_squares_to (suc n) = suc n * suc n + sum_squares_to n

pub sum_squares_to_base : sum_squares_to zero ≡ zero
unfolding sum_squares_to
sum_squares_to_base = refl

pub sum_squares_to_suc : (n : ℕ) → sum_squares_to (suc n) ≡ suc n * suc n + sum_squares_to n
unfolding sum_squares_to
sum_squares_to_suc n = refl
"),
    file('src/Consumer.antt', "from std.Nat use zero, suc, ℕ, ◌+◌, ◌*◌
from std.Path use ◌≡◌
from uwsumsquares.Model use sum_squares_to, sum_squares_to_base, sum_squares_to_suc

base_again : sum_squares_to zero ≡ zero
base_again = sum_squares_to_base

suc_again : (n : ℕ) → sum_squares_to (suc n) ≡ suc n * suc n + sum_squares_to n
suc_again n = sum_squares_to_suc n
"),
    file('src/ClosedForm.antt', "from std.Nat use zero, suc, two, ℕ, ◌+◌, ◌*◌, suc-add, suc-mul, add_assoc, add_comm, mul_comm, mul_assoc, mul_left_comm, mul-add, add-mul
from std.Path use ap, sym, ◌∙◌, ◌≡◌
from uwsumsquares.Model use sum_squares_to, sum_squares_to_base, sum_squares_to_suc

-- Standard unary Nat arithmetic. No division or unfolding of Model.
abbrev pub six : ℕ
six = two * suc two

-- (2n+1)+(n+2) = 3(n+1).
linear_factor : (n : ℕ) → suc (two * n) + (n + two) ≡ suc two * suc n
linear_factor n =
    ap (λ (x : ℕ). x + two) (suc-add (two * n) n)
    ∙ sym (ap (λ (x : ℕ). x + suc two) (suc-mul two n))

-- 2(2n+1)+(n+2)2 = 6(n+1).
linear_terms : (n : ℕ) → two * suc (two * n) + (n + two) * two ≡ six * suc n
linear_terms n =
    ap (λ (x : ℕ). two * suc (two * n) + x) (mul_comm (n + two) two)
    ∙ sym (mul-add two (suc (two * n)) (n + two))
    ∙ ap (λ (x : ℕ). two * x) (linear_factor n)
    ∙ sym (mul_assoc two (suc two) (suc n))

-- n(2n+1)+6(n+1) = (n+2)(2(n+1)+1).
quadratic_step : (n : ℕ) → n * suc (two * n) + six * suc n ≡ suc (suc n) * suc (two * suc n)
quadratic_step n =
    ap (λ (x : ℕ). n * suc (two * n) + x) (sym (linear_terms n))
    ∙ sym (add_assoc (n * suc (two * n)) (two * suc (two * n)) ((n + two) * two))
    ∙ ap (λ (x : ℕ). x + (n + two) * two) (sym (add-mul n two (suc (two * n))))
    ∙ sym (mul-add (n + two) (suc (two * n)) two)

-- Factor the common (n+1), then use quadratic_step.
cubic_step : (n : ℕ) → six * (suc n * suc n) + n * suc n * suc (two * n) ≡ suc n * suc (suc n) * suc (two * suc n)
cubic_step n =
    ap (λ (x : ℕ). x + n * suc n * suc (two * n)) (mul_left_comm six (suc n) (suc n))
    ∙ ap (λ (x : ℕ). suc n * (six * suc n) + x) (mul_assoc n (suc n) (suc (two * n)))
    ∙ ap (λ (x : ℕ). suc n * (six * suc n) + x) (mul_left_comm n (suc n) (suc (two * n)))
    ∙ add_comm (suc n * (six * suc n)) (suc n * (n * suc (two * n)))
    ∙ sym (mul-add (suc n) (n * suc (two * n)) (six * suc n))
    ∙ ap (λ (x : ℕ). suc n * x) (quadratic_step n)
    ∙ sym (mul_assoc (suc n) (suc (suc n)) (suc (two * suc n)))

-- The proof uses only the opaque Model's public equations.
pub sum_squares_six : (n : ℕ) → six * sum_squares_to n ≡ n * suc n * suc (two * n)
sum_squares_six zero = ap (λ (x : ℕ). six * x) sum_squares_to_base
sum_squares_six (suc n) =
    ap (λ (x : ℕ). six * x) (sum_squares_to_suc n)
    ∙ mul-add six (suc n * suc n) (sum_squares_to n)
    ∙ ap (λ (x : ℕ). six * (suc n * suc n) + x) (sum_squares_six n)
    ∙ cubic_step n
"),
    file('src/ProofConsumer.antt', "from std.Nat use suc, two, ℕ, ◌*◌
from std.Path use ◌≡◌
from uwsumsquares.Model use sum_squares_to
from uwsumsquares.ClosedForm use six, sum_squares_six

closed_form_again : (n : ℕ) → six * sum_squares_to n ≡ n * suc n * suc (two * n)
closed_form_again n = sum_squares_six n
")
]).
