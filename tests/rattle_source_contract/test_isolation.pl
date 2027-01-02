:- encoding(utf8).
:- use_module('../../src/unifyweaver/core/target_registry').
:- use_module('../../src/unifyweaver/targets/rattle_fold_sidecars').
:- use_module(library(readutil), [read_file_to_codes/3]).
:- initialization(main, main).

% Only these explicitly authored test predicates are installed. The shared
% source/metadata byte streams are never consulted or asserted.
test_sum([], A, A).
test_sum([H|T], A, S) :- B is A + H, test_sum(T, B, S).
sum_to(0, 0).
sum_to(N, S) :- N > 0, N1 is N - 1, sum_to(N1, S1), S is N + S1.

main :-
    \+ current_module(rattle_source_contracts),
    unchanged_sum_to_refusal,
    target_registry:list_targets(BeforeTargets),
    target_registry:compile_to_target(rattle, hello/0, [], BeforeHello),
    rattle_target:rattle_compile_pattern(test_sum/3,
        [rattle_form(plain)], tail_recursion, BeforeFold),
    rattle_target:rattle_specs(test_sum/3, BeforeSpecs),
    rattle_fold_package(test_sum/3, BeforeFold, BeforeSpecs,
                        BeforePackage),
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.pl', S, [type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_to.contract', M, [type(binary)]),
    use_module('src/unifyweaver/targets/rattle_source_contracts'),
    rattle_source_contract(sum_to_pilot,sum_to/2,S,M,[5,Slot],_),
    var(Slot),
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.pl', Sq, [type(binary)]),
    read_file_to_codes('tests/source_contracts/fixtures/sum_squares_to.contract', SqM, [type(binary)]),
    rattle_source_contract(sum_squares_to_pilot,sum_squares_to/2,Sq,SqM,[5,SqSlot],_),
    var(SqSlot),
    target_registry:list_targets(AfterTargets),
    target_registry:compile_to_target(rattle, hello/0, [], AfterHello),
    rattle_target:rattle_compile_pattern(test_sum/3,
        [rattle_form(plain)], tail_recursion, AfterFold),
    rattle_target:rattle_specs(test_sum/3, AfterSpecs),
    rattle_fold_package(test_sum/3, AfterFold, AfterSpecs,
                        AfterPackage),
    BeforeTargets == AfterTargets,
    BeforeHello == AfterHello,
    BeforeFold == AfterFold,
    BeforeSpecs == AfterSpecs,
    BeforePackage == AfterPackage,
    unchanged_sum_to_refusal,
    \+ current_predicate(sum_to_pilot:sum_to/2),
    \+ current_predicate(sum_squares_to_pilot:sum_squares_to/2),
    \+ rattle_fold_package(sum_to/2, AfterFold, AfterSpecs, _),
    length(AfterTargets, Count),
    format('Isolation checks passed: ~d registered targets, Rattle default hello and reviewed add-fold package unchanged; sum_to/2 still outside fold package.\n',[Count]),
    halt(0).

unchanged_sum_to_refusal :-
    \+ rattle_target:rattle_compile_pattern(sum_to/2,
        [rattle_form(plain)], _, _),
    \+ rattle_target:rattle_compile_pattern(sum_to/2,
        [rattle_form(dialect)], _, _).
