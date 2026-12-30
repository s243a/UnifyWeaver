:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
:- module(rattle_fold_sidecars, [rattle_fold_package/4]).

:- use_module(library(readutil), [read_file_to_string/3]).
:- use_module(library(sha), [sha_hash/3, hash_atom/2]).
:- use_module(rattle_target, [rattle_compile_pattern/4, rattle_specs/2,
                             sanitize_rattle_name/2]).

%% rattle_fold_package(+PI, +PlainCode, +OrdinarySpecs, -Files) is semidet.
%  Explicit partial-library opt-in. Return a complete list of relative
%  Path-Text pairs or fail before exposing any files. No proof verdict here.
rattle_fold_package(PI, Code, Specs, Files) :-
    ground(PI), PI = Name/3, atom(Name), string(Code), string(Specs),
    sanitize_rattle_name(Name, Name),
    \+ memberchk(Name, [core, op, length]),
    rattle_compile_pattern(PI, [rattle_form(plain)], tail_recursion, Actual),
    Code == Actual,
    rattle_specs(PI, Generated), Specs == Generated,
    once(ordered_step(Name, Step)),
    binding(Step, Canonical, Residual, Operator, SourceHash, SpecHash),
    % Pin the reviewed source and spec independently of the current emitter.
    % Only the predicate indicator and function identifier may vary.
    format(string(PIText), '~w/3', [Name]),
    format(string(RefPI), '~w/3', [Canonical]),
    format(string(Fn), 'pub fn ~w(', [Name]),
    format(string(RefFn), 'pub fn ~w(', [Canonical]),
    replace(PIText, RefPI, Code, C0),
    replace(Fn, RefFn, C0, C1), digest(C1, SourceHash),
    replace(PIText, RefPI, Specs, S1), digest(S1, SpecHash),
    template('Fold.antt', Fold),
    template('Adapter.antt', Adapter0),
    replace("@OP@", Operator, Adapter0, Adapter1),
    replace("@R@", Residual, Adapter1, Adapter),
    atomics_to_string(["pub mod Fold\n", Specs, Adapter], Lib),
    proof('Invariants.antt', Name, Residual, Inv),
    proof('Lib.antt', Name, Residual, Proof0),
    replace("@ACTION@", Step, Proof0, Proof),
    format(string(Build), 'load("@rattle//bazel:rules.bzl", "rattle_library")\nrattle_library(name = "~w")\n', [Name]),
    Files = ['BUILD.bazel'-Build, 'src/lib.rt'-Code,
             'specs/Lib.antt'-Lib, 'specs/Fold.antt'-Fold,
             'proofs/Invariants.antt'-Inv, 'proofs/Lib.antt'-Proof].

% The ordinary hook normalizes H + A to A + H. Check the original stored
% clauses up to variable renaming, without binding a caller's clause variables.
ordered_step(Name, Step) :-
    functor(Head, Name, 3),
    findall((Head :- Body), clause(user:Head, Body), Clauses),
    Base =.. [Name, [], B, B],
    Rec =.. [Name, [H|T], A, S],
    Call =.. [Name, T, Next, S],
    ( Step = add, Expr = A + H
    ; Step = sub, Expr = A - H
    ; Step = mul, Expr = A * H
    ),
    Clauses =@= [(Base :- true), (Rec :- Next is Expr, Call)].

binding(add, test_sum, 'PrefixSumsFit', '+ℤ',
        '0a55482213565f0388c021f1bbfd6e8128917ef96038cb43e97834cdbaa7b5cd',
        d374c90b500893721f0bfbe141a728f9ddb70324d2d22b146c3d523705b23795).
binding(sub, sub_fold, 'PrefixDifferencesFit', '-ℤ',
        c20510748c4a7fdfde8299b7082eff9b840d5f393dd9ed660a8e935be0788402,
        '5e408113fd497475d0e64f7482e1b0406a43d47940e095058db7143ce0d985a1').
binding(mul, mul_fold, 'PrefixProductsFit', '*ℤ',
        '53693c649bbb7b09626539355780c5bcd3effd27ec97e81d99a98c9c6e08d373',
        '9325a8cb023473bcae9f6f3dbcb9a2bd783a4a6d969a67c8a658a80360cc3573').

digest(Text, Hash) :-
    sha_hash(Text, Bytes, [algorithm(sha256), encoding(utf8)]),
    hash_atom(Bytes, Hash).

template(File, Text) :-
    source_file(rattle_fold_sidecars:template(_, _), Source),
    file_directory_name(Source, Dir),
    directory_file_path(Dir, rattle_fold, Root),
    directory_file_path(Root, File, Path),
    read_file_to_string(Path, Text, [encoding(utf8)]),
    template_hash(File, Hash),
    digest(Text, Hash).

% A modified proof template needs a fresh review before emission.
template_hash('Adapter.antt', '3cc80eddfb015da1f7f28cf972a1a1b6096b2b9bcec2f9aa645f78f02c2b68eb').
template_hash('Fold.antt', 'd5f360630b5ea233f99b64dace65117a94b3269ee43ff77795bc52c31555eabe').
template_hash('Invariants.antt', 'df124190b0586d1c935ef32e4f16527a79469108eafd59721024e50c6caac96e').
template_hash('Lib.antt', '15c82af4e2f29ca2deab455744fb0cabff79dd1235a539e2c1e4a75463da98f7').

proof(File, Name, Residual, Proof) :-
    template(File, Template),
    replace("@P@", Name, Template, Named),
    replace("@R@", Residual, Named, Proof).

replace(From, To, Text, Result) :-
    atom_string(Atom, Text),
    atomic_list_concat(Parts, From, Atom),
    atomics_to_string(Parts, To, Result).
