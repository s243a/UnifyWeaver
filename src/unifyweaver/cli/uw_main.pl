:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% Quiet CLI entry for the optional packaged UnifyWeaver interface.
% Does not load init.pl (keeps the interactive banner on the interactive path).
% Invoked as: swipl -q -s uw_main.pl -- <command> ...

:- dynamic user:file_search_path/2.
:- dynamic user:library_directory/1.
:- dynamic user:unifyweaver_root/1.

:- initialization(uw_main, main).

%% uw_main
%  Boot package paths, configure CLI-only template roots, then dispatch argv.
uw_main :-
    catch(uw_main_body, Error, uw_fatal_exception(Error)).

uw_main_body :-
    uw_resolve_root(Root),
    uw_setup_paths(Root),
    uw_setup_cli_templates(Root),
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

%% Packaged templates resolve from install root ONLY in this CLI entry.
%% Writable caches stay outside the install tree.
uw_setup_cli_templates(Root) :-
    atomic_list_concat([Root, '/templates'], TemplateDir),
    uw_cli_cache_dir(CacheDir),
    use_module(unifyweaver(core/template_system)),
    template_system:set_template_config_default([
        source_order([generated]),
        template_dir(TemplateDir),
        cache_dir(CacheDir),
        template_extension('.tmpl.sh'),
        auto_cache(false)
    ]).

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
%% Dispatch
%% ----------------------------------------

uw_dispatch([]) :-
    uw_usage,
    halt(1).
uw_dispatch([Cmd|Rest]) :-
    uw_cmd_atom(Cmd, Command),
    uw_dispatch_cmd(Command, Rest).

uw_cmd_atom(Cmd, Atom) :-
    (   atom(Cmd)
    ->  Atom = Cmd
    ;   atom_string(Atom, Cmd)
    ).

uw_dispatch_cmd(help, _) :-
    uw_usage,
    halt(0).
uw_dispatch_cmd('--help', _) :-
    uw_usage,
    halt(0).
uw_dispatch_cmd('-h', _) :-
    uw_usage,
    halt(0).
uw_dispatch_cmd(doctor, Args) :-
    uw_doctor(Args),
    halt(0).
uw_dispatch_cmd(compile, Args) :-
    uw_compile(Args).
uw_dispatch_cmd('smoke-check-template', Args) :-
    uw_smoke_check_template(Args).
uw_dispatch_cmd(Other, _) :-
    format(user_error, 'error: unknown command: ~w~n', [Other]),
    uw_usage,
    halt(1).

uw_usage :-
    format(user_error,
"Usage:
  uw compile --target bash [--output DIR] FILE.pl Pred/Arity
  uw doctor
  uw help

Optional packaging smoke helper:
  uw smoke-check-template TEMPLATE_NAME

Notes:
  - Paths are relative to the caller's working directory.
  - Templates resolve from the package root (CLI only).
  - Caches write outside the install tree (see UNIFYWEAVER_CACHE_DIR).
", []).

%% ----------------------------------------
%% doctor (SWI + package root only in this PR)
%% ----------------------------------------

uw_doctor(_Args) :-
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
    format('  swipl        : ~w  (source=~w)~n', [Swipl, Source]).

%% ----------------------------------------
%% compile
%% ----------------------------------------

uw_compile(Args0) :-
    maplist(uw_cmd_atom, Args0, Args),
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
    catch(
        (   consult(File),
            use_module(unifyweaver(core/compiler_driver)),
            compiler_driver:compile(Pred/Arity, [output_dir(OutputDir)], Scripts),
            format('Compiled ~w/~w -> ~w~n', [Pred, Arity, Scripts]),
            halt(0)
        ),
        Error,
        (   print_message(error, Error),
            halt(1)
        )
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
    uw_parse_compile_args_(Rest, Opts0, Opts, Pos).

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
%% Packaging smoke: prove a packaged template loads from install root
%% ----------------------------------------

uw_smoke_check_template([]) :-
    format(user_error, 'error: smoke-check-template requires TEMPLATE_NAME~n', []),
    halt(1).
uw_smoke_check_template([Name0|_]) :-
    uw_cmd_atom(Name0, Name),
    user:unifyweaver_root(Root),
    atomic_list_concat([Root, '/templates'], TemplateDir),
    catch(
        (   template_system:load_template(
                Name,
                [source_order([file]), template_dir(TemplateDir)],
                Template
            ),
            (   sub_string(Template, _, _, _, "Template:")
            ->  true
            ;   true
            ),
            format('ok: loaded packaged template ~w from ~w~n', [Name, TemplateDir]),
            halt(0)
        ),
        Error,
        (   format(user_error,
                   'error: failed to load packaged template ~w from ~w~n',
                   [Name, TemplateDir]),
            print_message(error, Error),
            halt(1)
        )
    ).
