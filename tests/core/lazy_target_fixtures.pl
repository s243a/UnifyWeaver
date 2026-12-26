:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% Shared fixtures for lazy-target tests: temporary staged copies of
% src/unifyweaver/{targets,core,bindings,sources} — never rename/delete
% tracked sources in the live checkout.

:- module(lazy_target_fixtures, [
    with_omitted_targets/2,       % +OmitFiles, :Goal  (same process; prefer fresh)
    stage_unifyweaver_tree/3,     % +OmitFiles, +Breaks, -StageRoot
    cleanup_stage/1,              % +StageRoot
    module_loaded_from_file/1,
    normalize_codegen/2,          % +Code, -Normalized
    load_baseline/2,              % +Target, -NormalizedBaseline
    code_matches_baseline/2,      % +Target, +Code
    code_has_marker/2             % +Code, +Marker
]).

:- use_module(library(filesex)).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- meta_predicate with_omitted_targets(+, 0).

module_loaded_from_file(Module) :-
    module_property(Module, file(_)).

%% stage_unifyweaver_tree(+OmitRelPaths, +BreakSpecs, -StageRoot)
%  BreakSpecs = list of break(RelPath, SourceAtom)
%  StageRoot/targets is the targets directory; StageRoot also has core/,
%  bindings/, sources/ so relative ../core imports from staged targets
%  cannot resolve into the live checkout.
stage_unifyweaver_tree(OmitRelPaths, BreakSpecs, StageRoot) :-
    absolute_file_name('src/unifyweaver', UW,
                       [file_type(directory), access(read)]),
    tmp_file(uw_stage, Marker),
    atom_concat(Marker, '_root', StageRoot),
    make_directory(StageRoot),
    forall(member(Sub, [targets, core, bindings, sources]),
           copy_uw_subdir(UW, StageRoot, Sub)),
    forall(member(Omit, OmitRelPaths),
           delete_staged_path(StageRoot, Omit)),
    forall(member(break(Rel, Src), BreakSpecs),
           write_staged_break(StageRoot, Rel, Src)).

copy_uw_subdir(UW, StageRoot, targets) :-
    !,
    atomic_list_concat([UW, '/targets'], Src),
    atomic_list_concat([StageRoot, '/targets'], Dest),
    % Full copy of targets only: tests may mutate/omit files here without
    % touching the live checkout (never hardlink).
    process_create(path(cp), ['-a', Src, Dest], [process(PID)]),
    process_wait(PID, exit(0)).
copy_uw_subdir(UW, StageRoot, Sub) :-
    % core/bindings/sources: symlink to the live tree so relative
    % ../core imports from staged targets resolve to the already-loaded
    % modules (same absolute path) instead of attempting a redefine.
    atomic_list_concat([UW, '/', Sub], Src),
    atomic_list_concat([StageRoot, '/', Sub], Dest),
    (   exists_directory(Src)
    ->  absolute_file_name(Src, AbsSrc, [file_type(directory)]),
        process_create(path(ln), ['-s', AbsSrc, Dest], [process(PID)]),
        process_wait(PID, exit(0))
    ;   true
    ).

delete_staged_path(StageRoot, Rel) :-
    atomic_list_concat([StageRoot, '/targets/', Rel], Path),
    (   exists_file(Path)
    ->  delete_file(Path)
    ;   exists_directory(Path)
    ->  delete_directory_and_contents(Path)
    ;   atom_concat(Path, '.pl', PathPl),
        (exists_file(PathPl) -> delete_file(PathPl) ; true)
    ).

write_staged_break(StageRoot, Rel, Src) :-
    atomic_list_concat([StageRoot, '/targets/', Rel], Path),
    (exists_file(Path) -> delete_file(Path) ; true),
    setup_call_cleanup(
        open(Path, write, S),
        write(S, Src),
        close(S)
    ).

cleanup_stage(StageRoot) :-
    (   exists_directory(StageRoot)
    ->  delete_directory_and_contents(StageRoot)
    ;   true
    ).

%% with_omitted_targets(+OmitFiles, :Goal)
%  Same-process helper using directory override. Prefer fresh-process
%  staged trees for any test that actually loads a target module.
with_omitted_targets(OmitFiles, Goal) :-
    stage_unifyweaver_tree(OmitFiles, [], StageRoot),
    atomic_list_concat([StageRoot, '/targets'], TargetsDir),
    setup_call_cleanup(
        true,
        target_registry:with_target_modules_dir(TargetsDir, Goal),
        cleanup_stage(StageRoot)
    ).

%% normalize_codegen(+Code, -Norm)
%  Collapse whitespace so minor formatting drift does not fail pins.
normalize_codegen(Code, Norm) :-
    atom_string(Code, S0),
    split_string(S0, "\n\r\t ", "\n\r\t ", Parts),
    exclude(=( ""), Parts, Parts1),
    atomics_to_string(Parts1, " ", Norm).

load_baseline(Target, Norm) :-
    format(atom(Path),
           'tests/core/fixtures/lazy_target_baselines/person_~w.txt',
           [Target]),
    read_file_to_string(Path, Raw, []),
    normalize_codegen(Raw, Norm).

code_matches_baseline(Target, Code) :-
    load_baseline(Target, Expected),
    normalize_codegen(Code, Got),
    assertion(Got == Expected).

code_has_marker(Code, Marker) :-
    atom_string(Code, S),
    atom_string(Marker, M),
    assertion(sub_string(S, _, _, _, M)).
