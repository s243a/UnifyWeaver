:- encoding(utf8).
% Test-only CLI; production API returns data and never writes files.
:- use_module('../../src/unifyweaver/targets/lean_sidecars').
:- initialization(main, main).
main :-
    set_stream(user_output, encoding(utf8)), set_stream(user_error, encoding(utf8)),
    current_prolog_flag(argv, Args),
    catch(run(Args), Error, report(Error)).
run(['--profile', Profile, '--source', Path, '--part', Part]) :-
    !,
    setup_call_cleanup(open(Path, read, S, [encoding(utf8)]),
                       read_string(S, 16385, Text), close(S)),
    lean_sidecar_package(Profile, Text, Package),
    Package = package(Name/Arity, Profile,
                      [file('lean-toolchain', Toolchain), file('Pilot.lean', Library), file(ModelFile, Model)]),
    atom_concat('UW_', Name, Module), atom_concat(Module, '.lean', ModelFile),
    ( memberchk(Profile, [factorial_i64, sum_to_nat, sum_squares_to_nat]) -> Arity == 2 ; Arity == 3 ),
    ( Part == model -> Content = Model ; Part == library -> Content = Library ; Part == toolchain -> Content = Toolchain ),
    format('~s', [Content]), halt(0).
run(_) :- throw(refused(usage)).
report(refused(Reason)) :- !,
    format(user_error, 'REFUSED ~w~n', [Reason]), halt(2).
report(Error) :-
    format(user_error, 'ERROR ~q~n', [Error]), halt(3).
