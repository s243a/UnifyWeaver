:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% Shared fixtures for lazy-target tests: temporary copied target trees
% (never rename/delete tracked sources in the live checkout).

:- module(lazy_target_fixtures, [
    with_omitted_targets/2,       % +OmitFiles, :Goal
    with_broken_target/3,         % +TargetFile, +BrokenSource, :Goal
    prepare_targets_copy/2,       % +OmitFiles, -TmpTargetsDir
    cleanup_targets_copy/1,       % +TmpTargetsDir
    module_loaded_from_file/1,
    expected_bash_person/1,
    expected_go_person/1,
    expected_csharp_person/1,
    expected_wat_person/1,
    code_matches_expected/2
]).

:- use_module(library(filesex)).
:- use_module(library(process)).
:- meta_predicate with_omitted_targets(+, 0).
:- meta_predicate with_broken_target(+, +, 0).

module_loaded_from_file(Module) :-
    module_property(Module, file(_)).

%% with_omitted_targets(+OmitFiles, :Goal)
with_omitted_targets(OmitFiles, Goal) :-
    prepare_targets_copy(OmitFiles, TmpDir),
    setup_call_cleanup(
        true,
        target_registry:with_target_modules_dir(TmpDir, Goal),
        cleanup_targets_copy(TmpDir)
    ).

%% with_broken_target(+TargetFile, +BrokenSource, :Goal)
with_broken_target(TargetFile, BrokenSource, Goal) :-
    prepare_targets_copy([], TmpDir),
    atomic_list_concat([TmpDir, '/', TargetFile], Path),
    setup_call_cleanup(
        true,
        (   (exists_file(Path) -> delete_file(Path) ; true),
            setup_call_cleanup(
                (open(Path, write, S), write(S, BrokenSource), close(S)),
                target_registry:with_target_modules_dir(TmpDir, Goal),
                true
            )
        ),
        cleanup_targets_copy(TmpDir)
    ).

%% prepare_targets_copy(+OmitFiles, -TmpDir)
%  Create a hardlink (or full) copy of src/unifyweaver/targets and delete
%  OmitFiles only in the copy.
prepare_targets_copy(OmitFiles, TmpDir) :-
    absolute_file_name('src/unifyweaver/targets', Src,
                       [file_type(directory), access(read)]),
    tmp_file(targets_copy, Marker),
    atom_concat(Marker, '_dir', Parent),
    make_directory(Parent),
    % cp -al Src Parent/targets  → Parent/targets/...
    atomic_list_concat([Parent, '/targets'], Dest),
    (   catch((process_create(path(cp), ['-al', Src, Dest], [process(PID)]),
               process_wait(PID, exit(0))), _, fail)
    ->  true
    ;   process_create(path(cp), ['-a', Src, Dest], [process(PID2)]),
        process_wait(PID2, exit(0))
    ),
    forall(member(Omit, OmitFiles),
           (   atomic_list_concat([Dest, '/', Omit], OmitPath),
               (exists_file(OmitPath) -> delete_file(OmitPath) ; true)
           )),
    TmpDir = Dest,
    % Stash parent for cleanup (delete whole Parent tree)
    asserta(targets_copy_parent(Dest, Parent)).

:- dynamic targets_copy_parent/2.

cleanup_targets_copy(TmpDir) :-
    (   retract(targets_copy_parent(TmpDir, Parent))
    ->  (exists_directory(Parent) -> delete_directory_and_contents(Parent) ; true)
    ;   (exists_directory(TmpDir) -> delete_directory_and_contents(TmpDir) ; true)
    ).

%% Expected content checks (stable fragments for person/1 facts)
expected_bash_person(Code) :-
    atom_string(Code, S),
    once(sub_string(S, _, _, _, "person")),
    (   sub_string(S, _, _, _, "#!/bin/bash")
    ;   sub_string(S, _, _, _, "person[")
    ;   sub_string(S, _, _, _, "declare -A")
    ;   sub_string(S, _, _, _, "echo")
    ), !.

expected_go_person(Code) :-
    atom_string(Code, S),
    once(sub_string(S, _, _, _, "package ")),
    once((sub_string(S, _, _, _, "func ") ; sub_string(S, _, _, _, "person"))), !.

expected_csharp_person(Code) :-
    atom_string(Code, S),
    once((sub_string(S, _, _, _, "class ")
         ; sub_string(S, _, _, _, "namespace ")
         ; sub_string(S, _, _, _, "RelationScan")
         ; sub_string(S, _, _, _, "person"))),
    \+ sub_string(S, _, _, _, "package main"), !.

expected_wat_person(Code) :-
    atom_string(Code, S),
    once((sub_string(S, _, _, _, "(module")
         ; sub_string(S, _, _, _, "func")
         ; sub_string(S, _, _, _, "person"))),
    S \= "", !.

code_matches_expected(bash, Code) :- expected_bash_person(Code).
code_matches_expected(go, Code) :- expected_go_person(Code).
code_matches_expected(csharp, Code) :- expected_csharp_person(Code).
code_matches_expected(wat, Code) :- expected_wat_person(Code).
