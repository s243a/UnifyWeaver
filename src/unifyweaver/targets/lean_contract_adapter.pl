:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Explicit, mathematical Nat adapter only. No default target integration.
:- module(lean_contract_adapter, [lean_contract_package/5]).
:- use_module('../proof/source_contracts', [validate_source_contract/5]).
:- use_module('lean_sidecars', [lean_sidecar_package/3]).
:- use_module(library(apply), [maplist/2]).
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).

%% lean_contract_package(+Module, +PI, +SourceBytes, +MetadataBytes, -Result)
% Both inputs are bounded ASCII byte lists revalidated on every call.
% The result is data: the candidate, exact metadata digest, fixed Nat
% model/theorem mapping, unchecked artifact status, and the existing package.
% Never executes the supplied clauses, writes files, or invokes Lean.
% In particular a successful return is not a source or lowering proof.
lean_contract_package(Module, PI, SourceBytes, MetadataBytes, Result) :-
    ( var(Result), \+ attvar(Result) -> true
    ; throw(refused(output_must_be_fresh_plain))
    ),
    validate_source_contract(Module, PI, SourceBytes, MetadataBytes, Candidate),
    % Match the entire currently supported candidate after validation. A
    % future expansion of the shared reader must not select this adapter
    % for a different model, mode, logical identity, formula or status.
    ( ground(Candidate),
      Candidate = contract_candidate(v1,
          source(logical_module(sum_to_pilot), sum_to/2, sha256(_)),
          mode([in(ground,nat),out(fresh,nat)]), requested_scope(one_answer),
          ensures(eq(mul(2,output(2)),mul(input(1),add(input(1),1)))),
          model(sum_to_nat_v1), evidence(exact_clause_shape),
          status(source_proof(not_proved),lowering_proof(not_proved),
                 target_safety(not_checked),admission(not_admitted)))
    -> true
    ; throw(refused(unsupported_lean_contract_candidate))
    ),
    sha_hash(MetadataBytes, Digest, [algorithm(sha256), encoding(octet)]),
    hash_atom(Digest, MetadataHash),
    % ASCII was enforced by the shared reader; conversion is lossless.
    % Keep the existing independent sidecar classifier and assets intact.
    string_codes(SourceText, SourceBytes),
    lean_sidecar_package(sum_to_nat, SourceText, Package),
    ( ground(Package),
      Package = package(sum_to/2, sum_to_nat,
          [file('lean-toolchain', Toolchain),file('Pilot.lean', Library),
           file('UW_sum_to.lean', Model)]),
      maplist(string, [Toolchain, Library, Model])
    -> true
    ; throw(refused(unexpected_lean_contract_package))
    ),
    Result = contract_sidecar(v1, Candidate,
        metadata_hash(sha256(MetadataHash)),
        target_mapping(lean, mathematical_nat_only,
                       model('UW_sum_to.model'),
                       theorem('UW_sum_to.twice_model')),
        verification(not_checked), Package).
