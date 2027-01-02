:- encoding(utf8).
:- use_module(library(http/json)).
:- use_module(library(readutil)).
% Run after tests/test_rattle_fold_sidecars.pl. Classification and syntax only.
horner_package(horner_partial_20261231, original, partial).
horner_package(horner_total_20261231, original, total).
horner_package(horner_const_20261231, original, total).
horner_package(horner_goals_20261231, original, total).
horner_package(horner_drop_mul_20261231, drop, partial).

horner_read(Dir, Relative, Text) :-
    directory_file_path(Dir, Relative, Path),
    read_file_to_string(Path, Text, [encoding(utf8)]).

horner_read(Dir, Package, Relative, Text) :-
    directory_file_path(Dir, Package, P),
    horner_read(P, Relative, Text).

horner_candidate_replay :-
    getenv('BUNDLE', Dir),
    nb_getval(rattle_maraca, true),
    plain_pair(horner/3, Code, Specs),
    horner_read(Dir, horner_partial_20261231, 'src/lib.rt', Code),
    horner_read(Dir, 'minimal/horner_partial_20261231.antt', Specs),
    \+ rattle_fold_package(horner/3, Code, Specs, _),
    horner_read(Dir, horner_total_20261231, 'src/lib.rt', Total),
    \+ rattle_fold_package(horner/3, Total, Specs, _),
    writeln('Registry bytes match; production sidecar API still refuses Horner and total variant'),
    directory_file_path(Dir, 'cases.json', Input),
    setup_call_cleanup(open(Input, read, Stream, [encoding(utf8)]),
                       json_read_dict(Stream, Cases), close(Stream)),
    forall(horner_package(Pkg, Guard, Mode),
           ( horner_check_syntax(Dir, Pkg),
             horner_classify(Dir, Pkg, Guard, Mode, Cases) )).

horner_check_syntax(Dir, Pkg) :-
    forall(member(Rel, ['src/lib.rt', 'specs/Lib.antt', 'specs/Fold.antt',
                        'proofs/Invariants.antt', 'proofs/Lib.antt']),
           ( horner_read(Dir, Pkg, Rel, Text),
             ( Rel == 'src/lib.rt' -> maraca_syntax:rt_check_text(Text, R)
             ; antt_syntax:antt_check_text(Text, R) ),
             format('syntax|~w|~w|~q~n', [Pkg, Rel, R]),
             R == ok )).

horner_expect(_, total, _, not_in_fragment(attribute(total))) :- !.
horner_expect(original, partial, Case, Expected) :-
    get_dict(status, Case, Status),
    ( Status == "ok" -> Expected = held(ok) ; Expected = refused(panics) ).
horner_expect(drop, partial, Case, Expected) :-
    get_dict(drop, Case, Result),
    ( Result == "ok" -> Expected = held(ok)
    ; Result == "cex_mul" -> Expected = held(cex(panic_under_requires,overflow(mul)))
    ; Result == "refused" -> Expected = refused(panics) ).

horner_classify(Dir, Pkg, Guard, Mode, Cases) :-
    horner_read(Dir, Pkg, 'src/lib.rt', Code),
    horner_read(Dir, Pkg, 'specs/Lib.antt', Full),
    format(atom(Rel), 'minimal/~w.antt', [Pkg]),
    horner_read(Dir, Rel, Specs),
    forall(member(Case, Cases),
           ( get_dict(id, Case, Id), get_dict(items, Case, Items),
             get_dict(seed, Case, Seed), get_dict(result, Case, Math),
             horner(Items, Seed, Math),
             horner_expect(Guard, Mode, Case, Expected),
             classify_input(Code, Specs, step_source(horner), [Items,Seed], Result),
             format('minimal|~w|~s|~q~n', [Pkg,Id,Result]),
             Result == Expected,
             classify_input(Code, Full, step_source(horner), [Items,Seed], Extended),
             format('extended|~w|~s|~q~n', [Pkg,Id,Extended]),
             ( Mode == total -> Extended == not_in_fragment(attribute(total))
             ; Extended == not_in_fragment(specs_declaration) ) )).
