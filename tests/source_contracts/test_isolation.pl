:- encoding(utf8).
:- use_module('../../src/unifyweaver/core/target_registry').
:- use_module('../../src/unifyweaver/targets/lean_sidecars').
:- use_module('../../src/unifyweaver/targets/antt_sidecars').
:- initialization(main, main).

% Exercise one real existing target dispatch plus the two opt-in emitters
% before and after the pilot is explicitly loaded and used. This is a
% narrow non-interference smoke, not a compiler-wide regression suite.
main :-
    \+ current_module(source_contracts),
    target_registry:list_targets(BeforeTargets),
    target_registry:compile_to_target(rattle, hello/0, [], BeforeRattle),
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.pl', Source, [type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract', Meta, [type(binary)]),
    string_codes(Text, Source),
    lean_sidecar_package(sum_to_nat, Text, BeforeLean),
    antt_sidecar_package(sum_to_nat, Text, BeforeAntt),
    \+ current_module(source_contracts),
    use_module('src/unifyweaver/proof/source_contracts.pl'),
    validate_source_contract(sum_to_pilot,sum_to/2,Source,Meta,_),
    sample_contract_model(sum_to_pilot,sum_to/2,Source,Meta,[5,Slot],_),
    var(Slot),
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.pl', Squares, [type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.contract', SquareMeta, [type(binary)]),
    validate_source_contract(sum_squares_to_pilot,sum_squares_to/2,Squares,SquareMeta,_),
    sample_contract_model(sum_squares_to_pilot,sum_squares_to/2,Squares,SquareMeta,[5,SquareSlot],_),
    var(SquareSlot),
    target_registry:list_targets(AfterTargets),
    target_registry:compile_to_target(rattle, hello/0, [], AfterRattle),
    lean_sidecar_package(sum_to_nat, Text, AfterLean),
    antt_sidecar_package(sum_to_nat, Text, AfterAntt),
    BeforeTargets == AfterTargets,
    BeforeRattle == AfterRattle,
    BeforeLean == AfterLean,
    BeforeAntt == AfterAntt,
    \+ current_predicate(source_contracts:sum_to/2),
    \+ current_predicate(source_contracts:proof_contract/5),
    \+ current_predicate(sum_to_pilot:sum_to/2),
    \+ current_predicate(source_contracts:sum_squares_to/2),
    \+ current_predicate(sum_squares_to_pilot:sum_squares_to/2),
    length(AfterTargets, Count),
    format('Isolation checks passed: ~d registered targets identical; Rattle default hello and Lean/AnTT sidecar bytes identical.\n',[Count]),
    halt(0).
