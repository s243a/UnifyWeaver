:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% Quiet CLI entry for the optional packaged UnifyWeaver interface.
% Does not load init.pl (keeps the interactive banner on the interactive path).
% Invoked as: swipl -q -s uw_main.pl -- <command> ...
%
% Template search (CLI only; does not change global template_dir default):
%   --project-dir DIR           / UW_PROJECT_DIR
%   --project-templates REL     / UW_PROJECT_TEMPLATES  (relative to project dir;
%                                 default when project is set: templates)
%   --template-path-order LIST  / UW_TEMPLATE_PATH_ORDER
%                                 comma-separated: project,package
%                                 default with project: project,package
%                                 without project: package only (CWD is never
%                                 treated as an implicit project directory)
% CLI options override the corresponding environment variables.

:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module(library(http/json)).

:- dynamic user:file_search_path/2.
:- dynamic user:library_directory/1.
:- dynamic user:unifyweaver_root/1.
:- dynamic user:uw_cli_template_dirs/1.
:- dynamic user:uw_cli_project_dir/1.
:- dynamic uw_receipt/1.

:- initialization(uw_main, main).

%% uw_main
%  Boot package paths, then dispatch argv (template config applied per command).
uw_main :-
    catch(uw_main_body, Error, uw_fatal_exception(Error)).

uw_main_body :-
    uw_resolve_root(Root),
    uw_setup_paths(Root),
    use_module(unifyweaver(core/template_system)),
    current_prolog_flag(argv, Argv),
    uw_dispatch(Argv).

uw_fatal_exception(Error) :-
    print_message(error, Error),
    halt(1).

%% ----------------------------------------
%% Root + path setup (quiet; no init.pl banner)
%% ----------------------------------------

uw_resolve_root(Root) :-
    (   getenv('UNIFYWEAVER_ROOT', EnvRoot),
        EnvRoot \== ''
    ->  Root0 = EnvRoot
    ;   prolog_load_context(directory, CliDir),
        % .../src/unifyweaver/cli -> package root
        atom_concat(UnifyweaverDir, '/cli', CliDir),
        atom_concat(SrcDir, '/unifyweaver', UnifyweaverDir),
        atom_concat(Root0, '/src', SrcDir)
    ),
    absolute_file_name(Root0, Root, [file_type(directory)]),
    (   uw_looks_like_package(Root)
    ->  true
    ;   format(user_error,
               'error: UNIFYWEAVER_ROOT does not look like a UnifyWeaver package: ~w~n',
               [Root]),
        halt(1)
    ).

uw_looks_like_package(Root) :-
    atomic_list_concat([Root, '/src/unifyweaver'], UW),
    exists_directory(UW),
    atomic_list_concat([Root, '/init.pl'], Init),
    exists_file(Init).

uw_setup_paths(Root) :-
    retractall(user:unifyweaver_root(_)),
    assertz(user:unifyweaver_root(Root)),
    atomic_list_concat([Root, '/src'], SrcDir),
    atomic_list_concat([Root, '/src/unifyweaver'], UnifyweaverDir),
    asserta(user:file_search_path(unifyweaver, UnifyweaverDir)),
    asserta(user:library_directory(SrcDir)).

uw_cli_cache_dir(CacheDir) :-
    (   getenv('UNIFYWEAVER_CACHE_DIR', Explicit), Explicit \== ''
    ->  CacheDir = Explicit
    ;   getenv('XDG_CACHE_HOME', Xdg), Xdg \== ''
    ->  atomic_list_concat([Xdg, '/unifyweaver'], CacheDir)
    ;   getenv('LOCALAPPDATA', La), La \== ''
    ->  atomic_list_concat([La, '/UnifyWeaver/cache'], CacheDir)
    ;   getenv('HOME', Home), Home \== ''
    ->  atomic_list_concat([Home, '/.cache/unifyweaver'], CacheDir)
    ;   CacheDir = '/tmp/unifyweaver-cache'
    ).

%% ----------------------------------------
%% Template path configuration (CLI only)
%% ----------------------------------------

%% uw_apply_template_config(+CommonOpts)
%  Resolve project dir / relative templates / search order and set
%  template_system defaults for this CLI process only.
uw_apply_template_config(CommonOpts) :-
    user:unifyweaver_root(Root),
    uw_resolve_project_dir(CommonOpts, ProjectDir),
    uw_resolve_project_templates_rel(CommonOpts, ProjectDir, Rel),
    uw_resolve_path_order(CommonOpts, ProjectDir, Order),
    uw_build_template_dirs(Root, ProjectDir, Rel, Order, Dirs),
    (   Dirs \= []
    ->  true
    ;   format(user_error,
               'error: template search path is empty (check --project-dir / --template-path-order)~n',
               []),
        halt(1)
    ),
    uw_cli_cache_dir(CacheDir),
    Dirs = [Primary|_],
    retractall(user:uw_cli_template_dirs(_)),
    assertz(user:uw_cli_template_dirs(Dirs)),
    retractall(user:uw_cli_project_dir(_)),
    (   ProjectDir == none
    ->  true
    ;   assertz(user:uw_cli_project_dir(ProjectDir))
    ),
    % Prefer file templates from the resolved search dirs, then built-ins.
    % This is CLI-only; non-CLI callers keep the stock default source_order.
    template_system:set_template_config_default([
        source_order([file, generated]),
        template_dir(Primary),
        template_dirs(Dirs),
        cache_dir(CacheDir),
        template_extension('.tmpl.sh'),
        auto_cache(false)
    ]).

%% Project dir: --project-dir overrides UW_PROJECT_DIR. No implicit CWD.
uw_resolve_project_dir(Opts, none) :-
    Opts.project_dir == none,
    \+ ( getenv('UW_PROJECT_DIR', EnvDir), EnvDir \== '' ),
    !.
uw_resolve_project_dir(Opts, ProjectDir) :-
    (   Opts.project_dir \== none
    ->  Dir0 = Opts.project_dir
    ;   getenv('UW_PROJECT_DIR', EnvDir),
        EnvDir \== '',
        Dir0 = EnvDir
    ),
    (   exists_directory(Dir0)
    ->  absolute_file_name(Dir0, ProjectDir, [file_type(directory)])
    ;   format(user_error, 'error: project directory not found: ~w~n', [Dir0]),
        halt(1)
    ).

%% Relative template location under the project dir.
%% Default when a project is set: "templates". Use "." for the project dir itself.
%% A relative --project-templates / UW_PROJECT_TEMPLATES without a project root
%% is an error (never resolves against CWD).
uw_resolve_project_templates_rel(Opts, none, Rel) :-
    !,
    (   Opts.project_templates \== none
    ->  format(user_error,
               'error: --project-templates requires --project-dir or UW_PROJECT_DIR (refuses to resolve against the working directory)~n',
               []),
        halt(1)
    ;   getenv('UW_PROJECT_TEMPLATES', EnvRel), EnvRel \== ''
    ->  format(user_error,
               'error: UW_PROJECT_TEMPLATES requires --project-dir or UW_PROJECT_DIR (refuses to resolve against the working directory)~n',
               []),
        halt(1)
    ;   Rel = 'templates'
    ).
uw_resolve_project_templates_rel(Opts, _ProjectDir, Rel) :-
    (   Opts.project_templates \== none
    ->  Rel = Opts.project_templates
    ;   getenv('UW_PROJECT_TEMPLATES', EnvRel), EnvRel \== ''
    ->  Rel = EnvRel
    ;   Rel = 'templates'
    ).

%% Path order tokens: project | package
uw_resolve_path_order(Opts, ProjectDir, Order) :-
    (   Opts.template_path_order \== none
    ->  Spec = Opts.template_path_order
    ;   getenv('UW_TEMPLATE_PATH_ORDER', EnvSpec), EnvSpec \== ''
    ->  Spec = EnvSpec
    ;   (   ProjectDir == none
        ->  Spec = package
        ;   Spec = 'project,package'
        )
    ),
    uw_parse_path_order(Spec, Order0),
    (   ProjectDir == none
    ->  exclude(=(project), Order0, Order1),
        (   Order1 == []
        ->  Order = [package]
        ;   Order = Order1
        )
    ;   Order = Order0
    ),
    (   Order \= []
    ->  true
    ;   format(user_error, 'error: invalid --template-path-order / UW_TEMPLATE_PATH_ORDER: ~w~n', [Spec]),
        halt(1)
    ).

uw_parse_path_order(Spec, Order) :-
    atomic_list_concat(Parts0, ',', Spec),
    maplist(uw_normalize_order_token, Parts0, Parts1),
    exclude(=( ''), Parts1, Parts2),
    (   Parts2 == []
    ->  format(user_error,
               'error: --template-path-order / UW_TEMPLATE_PATH_ORDER is empty or comma-only (got: ~w); expected project and/or package~n',
               [Spec]),
        halt(1)
    ;   forall(member(P, Parts2), memberchk(P, [project, package]))
    ->  Order = Parts2
    ;   format(user_error,
               'error: --template-path-order entries must be project and/or package (got: ~w)~n',
               [Spec]),
        halt(1)
    ).

uw_normalize_order_token(Raw, Token) :-
    normalize_space(atom(Trimmed), Raw),
    downcase_atom(Trimmed, Token).

uw_build_template_dirs(Root, ProjectDir, Rel, Order, Dirs) :-
    atomic_list_concat([Root, '/templates'], PackageTemplates),
    (   ProjectDir == none
    ->  ProjectTemplates = none
    ;   uw_join_project_templates(ProjectDir, Rel, ProjectTemplates0),
        % Missing project templates directory = skip (fall back to later dirs,
        % typically package). An existing but unreadable/broken template file
        % is still an error at load time (no silent skip to package).
        (   exists_directory(ProjectTemplates0)
        ->  absolute_file_name(ProjectTemplates0, ProjectTemplates, [file_type(directory)])
        ;   ProjectTemplates = none
        )
    ),
    findall(Dir,
            (   member(Kind, Order),
                (   Kind == package
                ->  Dir = PackageTemplates
                ;   Kind == project,
                    ProjectTemplates \== none
                ->  Dir = ProjectTemplates
                )
            ),
            Dirs0),
    % Preserve order, drop duplicates
    uw_unique_preserve(Dirs0, Dirs).

uw_join_project_templates(ProjectDir, Rel, Joined) :-
    % Parenthesize the disjunction: (;)/2 binds looser than (->)/2, so
    %   ( Rel == '.' ; Rel == '' -> Joined = ProjectDir ; ... )
    % would succeed for Rel == '.' without binding Joined.
    (   ( Rel == '.' ; Rel == '' )
    ->  Joined = ProjectDir
    ;   atomic_list_concat([ProjectDir, '/', Rel], Joined)
    ).

uw_unique_preserve([], []).
uw_unique_preserve([H|T], [H|Rest]) :-
    exclude(=(H), T, T2),
    uw_unique_preserve(T2, Rest).

%% ----------------------------------------
%% Dispatch + shared option parsing
%% ----------------------------------------

uw_dispatch([]) :-
    uw_usage,
    halt(1).
% Internal: uw_compile_checked/1 starts itself again this way.
uw_dispatch(['--internal-child', Receipt|Argv]) :-
    !,
    assertz(uw_receipt(Receipt)),
    set_prolog_flag(argv, Argv),
    uw_dispatch(Argv).
uw_dispatch([Cmd|Rest]) :-
    uw_cmd_atom(Cmd, Command),
    uw_dispatch_cmd(Command, Rest).

uw_cmd_atom(Cmd, Atom) :-
    (   atom(Cmd)
    ->  Atom = Cmd
    ;   atom_string(Atom, Cmd)
    ).

uw_dispatch_cmd(help, _) :-
    !,
    uw_usage,
    halt(0).
uw_dispatch_cmd('--help', _) :-
    !,
    uw_usage,
    halt(0).
uw_dispatch_cmd('-h', _) :-
    !,
    uw_usage,
    halt(0).
uw_dispatch_cmd(doctor, Args0) :-
    !,
    maplist(uw_cmd_atom, Args0, Args),
    uw_parse_common_args(Args, Common, Rest),
    (   Rest == []
    ->  true
    ;   format(user_error, 'error: unexpected arguments for doctor: ~w~n', [Rest]),
        halt(1)
    ),
    uw_apply_template_config(Common),
    uw_doctor,
    halt(0).
uw_dispatch_cmd(targets, Args0) :-
    !,
    maplist(uw_cmd_atom, Args0, Args),
    (   Args == []
    ->  true
    ;   format(user_error, 'error: unexpected arguments for targets: ~w~n', [Args]),
        halt(1)
    ),
    uw_list_packaged_targets,
    halt(0).
uw_dispatch_cmd(compile, Args0) :-
    !,
    maplist(uw_cmd_atom, Args0, Args),
    uw_parse_common_args(Args, Common, Rest),
    uw_apply_template_config(Common),
    uw_compile(Rest).
uw_dispatch_cmd('smoke-check-template', Args0) :-
    !,
    maplist(uw_cmd_atom, Args0, Args),
    uw_parse_common_args(Args, Common, Rest),
    uw_apply_template_config(Common),
    uw_smoke_check_template(Rest).
uw_dispatch_cmd(Other, _) :-
    format(user_error, 'error: unknown command: ~w~n', [Other]),
    uw_usage,
    halt(1).

uw_empty_common_opts(_{
    project_dir:none,
    project_templates:none,
    template_path_order:none
}).

uw_parse_common_args(Args, Opts, Rest) :-
    uw_empty_common_opts(Opts0),
    uw_parse_common_args_(Args, Opts0, Opts, Rest).

uw_parse_common_args_([], Opts, Opts, []) :- !.
uw_parse_common_args_(['--project-dir', Dir|Rest], Opts0, Opts, Pos) :-
    !,
    Opts1 = Opts0.put(project_dir, Dir),
    uw_parse_common_args_(Rest, Opts1, Opts, Pos).
uw_parse_common_args_(['--project-templates', Rel|Rest], Opts0, Opts, Pos) :-
    !,
    Opts1 = Opts0.put(project_templates, Rel),
    uw_parse_common_args_(Rest, Opts1, Opts, Pos).
uw_parse_common_args_(['--template-path-order', Order|Rest], Opts0, Opts, Pos) :-
    !,
    Opts1 = Opts0.put(template_path_order, Order),
    uw_parse_common_args_(Rest, Opts1, Opts, Pos).
uw_parse_common_args_([Arg|Rest], Opts0, Opts, [Arg|Pos]) :-
    uw_parse_common_args_(Rest, Opts0, Opts, Pos).

uw_usage :-
    format(user_error,
"Usage:
  uw compile --target bash [--output DIR] [template options] FILE.pl Pred/Arity
  uw doctor [template options]
  uw targets
  uw help

Template options (CLI only; override env of the same name):
  --project-dir DIR              Project root (env: UW_PROJECT_DIR).
                                 If unset, templates search the package only;
                                 CWD is never an implicit project directory.
  --project-templates REL        Template location relative to the project dir
                                 (env: UW_PROJECT_TEMPLATES; default: templates).
                                 Use '.' for the project directory itself.
                                 Error if set without a project dir (never CWD).
                                 If <project>/<REL> is missing, fall back to the
                                 next search dir (usually package).
  --template-path-order LIST     Comma-separated search order of: project,package
                                 (env: UW_TEMPLATE_PATH_ORDER).
                                 Default with project: project,package
                                 Default without project: package
                                 Missing template file → next dir; existing but
                                 unreadable/broken template → error (no fallback).

Optional packaging smoke helper:
  uw smoke-check-template [template options] TEMPLATE_NAME

Notes:
  - Project input/output paths stay relative to the caller's working directory.
  - Packaged/project template roots are configured only inside this CLI entry;
    the global default template_dir for other callers is unchanged.
  - Caches write outside the install tree (see UNIFYWEAVER_CACHE_DIR).
", []).

%% ----------------------------------------
%% doctor (SWI + package root + archive targets)
%% ----------------------------------------

uw_doctor :-
    user:unifyweaver_root(Root),
    (   getenv('UW_RESOLVED_SWIPL', Swipl), Swipl \== ''
    ->  true
    ;   Swipl = '(unknown)'
    ),
    (   getenv('UW_SWIPL_SOURCE', Source), Source \== ''
    ->  true
    ;   Source = 'unknown'
    ),
    format('UnifyWeaver doctor~n', []),
    format('  package root : ~w~n', [Root]),
    format('  swipl        : ~w  (source=~w)~n', [Swipl, Source]),
    uw_doctor_archive_targets(Root).

%% uw_doctor_archive_targets(+Root)
%  Report packaged compilation targets from archive metadata when present.
%  Compile remains bash-only; this is informational only.
uw_doctor_archive_targets(Root) :-
    uw_archive_metadata(Root, Meta),
    !,
    (   get_dict(mode, Meta, Mode) -> true ; Mode = unknown ),
    (   get_dict(source_commit, Meta, Commit) -> true ; Commit = unknown ),
    (   get_dict(selected_targets, Meta, Selected) -> true ; Selected = [] ),
    length(Selected, N),
    format('  archive mode : ~w~n', [Mode]),
    format('  source commit: ~w~n', [Commit]),
    format('  targets (~w) : ~w~n', [N, Selected]).
uw_doctor_archive_targets(_Root) :-
    format('  archive mode : (no packaging/archive_metadata.json)~n', []).

%% uw_list_packaged_targets
%  List targets recorded in the archive metadata (or say metadata is missing).
uw_list_packaged_targets :-
    user:unifyweaver_root(Root),
    (   uw_archive_metadata(Root, Meta)
    ->  (   get_dict(selected_targets, Meta, Selected) -> true ; Selected = [] ),
        (   get_dict(mode, Meta, Mode) -> true ; Mode = unknown ),
        (   get_dict(omitted_targets, Meta, Omitted) -> true ; Omitted = [] ),
        format('Packaged targets (mode=~w):~n', [Mode]),
        forall(member(T, Selected), format('  ~w~n', [T])),
        (   Omitted == []
        ->  true
        ;   format('Omitted from this archive:~n', []),
            forall(member(T, Omitted), format('  ~w~n', [T]))
        )
    ;   format(user_error,
               'error: no packaging/archive_metadata.json in this package~n',
               []),
        halt(1)
    ).

%% uw_archive_metadata(+Root, -Dict)
uw_archive_metadata(Root, Dict) :-
    atomic_list_concat([Root, '/packaging/archive_metadata.json'], Path),
    exists_file(Path),
    setup_call_cleanup(
        open(Path, read, In),
        json_read_dict(In, Dict),
        close(In)
    ).

%% ----------------------------------------
%% compile
%% ----------------------------------------

uw_compile(Args) :-
    (   uw_parse_compile_args(Args, Target, OutputDir, File, PredAtom)
    ->  true
    ;   format(user_error, 'error: invalid compile arguments~n', []),
        uw_usage,
        halt(1)
    ),
    (   Target == bash
    ->  true
    ;   format(user_error,
               'error: unsupported target ~w (this release supports --target bash)~n',
               [Target]),
        halt(1)
    ),
    (   exists_file(File)
    ->  true
    ;   format(user_error, 'error: input file not found: ~w~n', [File]),
        halt(1)
    ),
    (   uw_parse_predicate(PredAtom, Pred/Arity)
    ->  true
    ;   format(user_error,
               'error: invalid predicate indicator (expected Functor/Arity): ~w~n',
               [PredAtom]),
        halt(1)
    ),
    (   uw_receipt(Receipt)
    ->  uw_compile_child(Receipt, File, Pred/Arity, OutputDir)
    ;   uw_compile_checked(File)
    ).

%% uw_compile_checked(+File)
%  Loading File runs its directives, and one of them may halt (for example
%  :- initialization(main)). So load and compile in a child process that writes
%  a receipt as its last step: exit 0 without a receipt is a failure.
uw_compile_checked(File) :-
    setup_call_cleanup(
        ( tmp_file_stream(text, Receipt, Stream), close(Stream) ),
        (   uw_run_child(Receipt, Status),
            Status == exit(0),
            read_file_to_string(Receipt, "done", [])
        ->  Finished = true
        ;   Finished = false
        ),
        catch(delete_file(Receipt), _, true)
    ),
    (   Finished == true
    ->  halt(0)
    ;   format(user_error, 'error: compile did not finish: ~w~n', [File]),
        halt(1)
    ).

uw_run_child(Receipt, Status) :-
    current_prolog_flag(executable, Swipl),
    current_prolog_flag(argv, Argv),
    user:unifyweaver_root(Root),
    atomic_list_concat([Root, '/src/unifyweaver/cli/uw_main.pl'], Entry),
    process_create(Swipl,
                   ['-q', '-s', Entry, '--', '--internal-child', Receipt|Argv],
                   [process(Pid)]),
    process_wait(Pid, Status).

uw_compile_child(Receipt, File, Pred/Arity, OutputDir) :-
    catch(
        (   uw_consult_input(File),
            use_module(unifyweaver(core/compiler_driver)),
            compiler_driver:compile(Pred/Arity, [output_dir(OutputDir)], Scripts)
        ),
        Error,
        (   print_message(error, Error),
            halt(1)
        )
    ),
    format('Compiled ~w/~w -> ~w~n', [Pred, Arity, Scripts]),
    setup_call_cleanup(open(Receipt, write, Out), write(Out, done), close(Out)),
    halt(0).

%% uw_consult_input(+File)
%  consult/1 prints syntax errors and carries on without the bad clauses.
%  Compiling what is left would report success on wrong output, so stop.
uw_consult_input(File) :-
    statistics(errors, Before),
    consult(File),
    statistics(errors, After),
    (   After =:= Before
    ->  true
    ;   format(user_error, 'error: input file has load errors, nothing compiled: ~w~n', [File]),
        halt(1)
    ).

uw_parse_compile_args(Args, Target, OutputDir, File, Pred) :-
    uw_parse_compile_args_(Args, _{target:none, output:'output'}, Opts, Pos),
    Opts.target \== none,
    Target = Opts.target,
    OutputDir = Opts.output,
    Pos = [File, Pred].

uw_parse_compile_args_([], Opts, Opts, []) :- !.
uw_parse_compile_args_(['--target', T|Rest], Opts0, Opts, Pos) :-
    !,
    Opts1 = Opts0.put(target, T),
    uw_parse_compile_args_(Rest, Opts1, Opts, Pos).
uw_parse_compile_args_(['--output', Dir|Rest], Opts0, Opts, Pos) :-
    !,
    Opts1 = Opts0.put(output, Dir),
    uw_parse_compile_args_(Rest, Opts1, Opts, Pos).
uw_parse_compile_args_(['-o', Dir|Rest], Opts0, Opts, Pos) :-
    !,
    Opts1 = Opts0.put(output, Dir),
    uw_parse_compile_args_(Rest, Opts1, Opts, Pos).
uw_parse_compile_args_([Arg|Rest], Opts0, Opts, [Arg|Pos]) :-
    \+ sub_atom(Arg, 0, _, _, '--'),
    \+ sub_atom(Arg, 0, _, _, '-'),
    !,
    uw_parse_compile_args_(Rest, Opts0, Opts, Pos).
uw_parse_compile_args_([Bad|_], _, _, _) :-
    format(user_error, 'error: unexpected argument: ~w~n', [Bad]),
    fail.

uw_parse_predicate(Atom, Functor/Arity) :-
    atom_codes(Atom, Codes),
    append(FunctorCodes, [0'/|ArityCodes], Codes),
    FunctorCodes \== [],
    ArityCodes \== [],
    atom_codes(Functor, FunctorCodes),
    number_codes(Arity, ArityCodes),
    integer(Arity),
    Arity >= 0.

%% ----------------------------------------
%% Packaging smoke: load a named template via CLI search order
%% ----------------------------------------

uw_smoke_check_template([]) :-
    format(user_error, 'error: smoke-check-template requires TEMPLATE_NAME~n', []),
    halt(1).
uw_smoke_check_template([Name0|Extra]) :-
    (   Extra == []
    ->  true
    ;   format(user_error, 'error: unexpected arguments after template name: ~w~n', [Extra]),
        halt(1)
    ),
    uw_cmd_atom(Name0, Name),
    user:uw_cli_template_dirs(Dirs),
    (   catch(
            template_system:load_template(
                Name,
                [source_order([file]), template_dirs(Dirs)],
                Template
            ),
            Error,
            (   format(user_error,
                       'error: failed to load template ~w (searched: ~w)~n',
                       [Name, Dirs]),
                print_message(error, Error),
                halt(1)
            )
        )
    ->  uw_template_source_dir(Name, Dirs, SourceDir),
        format('ok: loaded template ~w from ~w~n', [Name, SourceDir]),
        format('ok: search_dirs=~w~n', [Dirs]),
        (   sub_string(Template, _, _, _, "FROM_PROJECT")
        ->  format('ok: content=FROM_PROJECT~n', [])
        ;   sub_string(Template, _, _, _, "FROM_PACKAGE")
        ->  format('ok: content=FROM_PACKAGE~n', [])
        ;   sub_string(Template, _, _, _, "FROM_CWD")
        ->  format('ok: content=FROM_CWD~n', [])
        ;   sub_string(Template, _, _, _, "FROM_RELATIVE")
        ->  format('ok: content=FROM_RELATIVE~n', [])
        ;   format('ok: content=OTHER~n', [])
        ),
        halt(0)
    ;   format(user_error,
               'error: template not found: ~w (searched: ~w)~n',
               [Name, Dirs]),
        halt(1)
    ).

uw_template_source_dir(Name, Dirs, SourceDir) :-
    member(Dir, Dirs),
    atomic_list_concat([Dir, '/', Name, '.tmpl.sh'], Path),
    exists_file(Path),
    !,
    SourceDir = Dir.
uw_template_source_dir(_, _, unknown).
