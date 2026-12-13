% SPDX-License-Identifier: MIT OR Apache-2.0
% Runnable tutorial: today's component registry and ordinary Python target.
:- module(centroid_tutorial, [
    type_info/1, validate_config/1, init_component/2,
    invoke_component/4, compile_component/4
]).

% This entry point runs in a fresh SWI process. Read its dependencies as UTF-8
% even when the shell is using an ASCII locale.
:- set_prolog_flag(encoding, utf8).

:- use_module(library(main)).
:- use_module(library(http/json)).
:- use_module(library(error)).
:- use_module(library(apply)).
:- use_module(library(lists)).
:- use_module('../../src/unifyweaver/core/component_registry',
              [define_category/3, register_component_type/4, declare_component/4]).
:- use_module('../../src/unifyweaver/bindings/python_bindings', []).
:- use_module('../../src/unifyweaver/targets/python_target',
              [compile_predicate_to_python/3]).

% This override is loaded only in the demo's fresh SWI process.
:- py_binding(content_centroid/2, 'lookup_centroid', [int], [list], []).
:- initialization(main, main).

% Rule to transpile. SWI can also evaluate it using the component provider.
folder_vector(Folder, Vector) :- content_centroid(Folder, Vector).

content_centroid(Folder, Vector) :-
    component_registry:invoke_component(tutorial_data, folder_centroids,
                                        Folder, Vector).

% The reusable provider. The build below declares one configured instance.
type_info(_{description: "A fixed centroid table indexed by folder ID"}).

validate_config([rows(Rows)]) :-
    Rows = [_|_],
    maplist(valid_row, Rows),
    findall(Id, member([Id, _], Rows), Ids),
    sort(Ids, Unique),
    same_length(Ids, Unique).

valid_row([Id, [X, Y]]) :-
    integer(Id), integer(X), integer(Y).

init_component(_, _).

invoke_component(_, [rows(Rows)], Folder, Vector) :-
    (   memberchk([Folder, Vector], Rows)
    ->  true
    ;   existence_error(folder_centroid, Folder)
    ).

compile_component(_, [rows(Rows)], [], Code) :-
    atom_json_term(Json, Rows, [as(atom), width(0)]),
    format(string(Code),
           '_centroids = dict(~w)~n~ndef lookup_centroid(folder):~n    return list(_centroids[folder])~n',
           [Json]).

main([PythonFile, ReferenceFile]) :-
    % Deliberately unsorted IDs that cannot be used as array offsets.
    Config = [rows([[42, [0, 1]], [7, [1, 0]]])],
    define_category(tutorial_data, "Tutorial data providers", []),
    register_component_type(tutorial_data, centroid_table, centroid_tutorial, []),
    ( validate_config(Config) -> true ; domain_error(centroid_config, Config) ),
    declare_component(tutorial_data, folder_centroids, centroid_table, Config),
    component_registry:compile_component(tutorial_data, folder_centroids, [], Table),
    compile_predicate_to_python(folder_vector/2, [], Python),
    % Assemble explicitly. Importing this module does not run its CLI.
    setup_call_cleanup(open(PythonFile, write, P, [encoding(utf8)]),
                       format(P, '~s~n~s', [Python, Table]), close(P)),
    findall([Id, Vector], (member(Id, [7, 42]), folder_vector(Id, Vector)),
            Reference),
    catch((folder_vector(99, _) -> Unknown = accepted ; Unknown = silent_failure),
          error(existence_error(folder_centroid, 99), _), Unknown = rejected),
    ( Unknown == rejected -> true ; domain_error(unknown_folder_rejection, 99) ),
    Report = _{rows: Reference, rejected_folder: 99},
    setup_call_cleanup(open(ReferenceFile, write, R, [encoding(utf8)]),
                       json_write_dict(R, Report), close(R)).
