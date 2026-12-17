% gen_templates.pl - the template files of the two generators here.
%
% Two systems of the project are used, each for what it is for:
%   .mustache  template_system.pl: placeholders, sections, and literal
%              match/case, so one file can hold a library of named parts.
%   .stache    pattern_stache.pl: a case is a Prolog term pattern, so a
%              file can map the *shape* of a goal to its output text.
%
% As in the targets under src/ (wam_cpp_templates.pl), a template is named
% by an id, the id maps to a file under a root found from this module's
% own location, and nothing else can redirect the loading. A file is read
% and checked once per run.

:- module(gen_templates, [gt_render/3, gt_part/4, gt_stache/3]).

:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module('../../../src/unifyweaver/core/template_system', [render_template/3]).
:- use_module('../../../src/unifyweaver/core/pattern_stache', [load_stache_file/2, render_stache/3]).

gt_path(array_module,      mustache, 'array_module.py.mustache').
gt_path(array_parts,       mustache, 'array_parts.py.mustache').
gt_path(array_read,        stache,   'array_read.py.stache').
gt_path(array_index,       stache,   'array_index.py.stache').
gt_path(array_call,        stache,   'array_call.py.stache').
gt_path(array_control,     stache,   'array_control.py.stache').
gt_path(array_routes,      mustache, 'array_routes.py.mustache').
gt_path(reranker_module,   mustache, 'reranker_module.py.mustache').
gt_path(reranker_parts,    mustache, 'reranker_parts.py.mustache').

:- dynamic loaded/2.

gt_root(Root) :-
    source_file(gt_render(_, _, _), Source),
    file_directory_name(Source, Dir),
    directory_file_path(Dir, templates, Root).

template(Id, Kind, Template) :-
    (   gt_path(Id, Kind, Name) -> true ; existence_error(generator_template, Id) ),
    (   loaded(Id, Template) -> true
    ;   gt_root(Root), directory_file_path(Root, Name, Path),
        (   Kind == stache -> load_stache_file(Path, Template)        % header, case syntax, overlap: checked here
        ;   read_file_to_string(Path, Template, [encoding(utf8)])
        ),
        Template \== "",
        assertz(loaded(Id, Template))
    ).

%% gt_render(+Id, +Dict, -Text): a .mustache file with Key=Value pairs.
gt_render(Id, Dict, Text) :-
    template(Id, mustache, T),
    render_template(T, Dict, Text0),
    text_to_string(Text0, Text),
    complete(Id, Dict, Text).

%% gt_part(+Id, +Part, +Dict, -Text): the case Part of a .mustache library.
gt_part(Id, Part, Dict, Text) :-
    gt_render(Id, [part=Part | Dict], Text),
    (   Text \== "" -> true ; existence_error(template_part, Id/Part) ).

%% gt_stache(+Id, +Dict, -Text): a .stache file; fails closed if no case matches.
gt_stache(Id, Dict, Text) :-
    template(Id, stache, T),
    render_stache(T, Dict, Text0),
    text_to_string(Text0, Text),
    (   Text \== "" -> true ; domain_error(template_case(Id), Dict) ),
    complete(Id, Dict, Text).

% Both systems leave an unknown placeholder in the output as it stands.
% Python never needs "{{", so one left over is a missing key: refuse it.
complete(Id, Dict, Text) :-
    (   sub_string(Text, _, _, _, "{{")
    ->  throw(error(template_placeholder_left(Id, Dict), _))
    ;   true
    ).
