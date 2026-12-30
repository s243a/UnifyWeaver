:- use_module('../../src/unifyweaver/targets/lean_sidecars').
:- initialization(main, main).

expect_refusal(Profile, Text, Reason) :-
    catch((lean_sidecar_package(Profile, Text, _), Outcome = accepted),
          refused(R), Outcome = refused(R)),
    Outcome == refused(Reason).
main :-
    Fact = "fac(0,1). fac(N,F):-N>0,N1 is N-1,fac(N1,F1),F is N*F1.",
    lean_sidecar_package(factorial_i64, Fact, P),
    P = package(fac/2, factorial_i64, [file('lean-toolchain', T),file('Pilot.lean', L),file('UW_fac.lean', M)]),
    T == "leanprover/lean4:v4.19.0\n", string(L), string(M),
    lean_sidecar_package(factorial_i64, Fact, P2), P == P2,
    main_refusals.
% Deliberately attach a harmless hook to the caller's output variable.
% A refusal must happen before binding; the marker stays present and the
% non-backtrackable callback flag remains false.
:- multifile user:attr_unify_hook/2.
user:attr_unify_hook(lean_sidecar_test_marker, _) :-
    nb_setval(lean_sidecar_callback_ran, true),
    writeln(callback_ran).

expect_attributed_output_refusal(Profile, Text) :-
    nb_setval(lean_sidecar_callback_ran, false),
    put_attr(Output, user, lean_sidecar_test_marker),
    catch((lean_sidecar_package(Profile, Text, Output), Outcome = accepted),
          refused(R), Outcome = refused(R)),
    Outcome == refused(output_must_be_variable),
    attvar(Output),
    get_attr(Output, user, lean_sidecar_test_marker),
    nb_getval(lean_sidecar_callback_ran, false).

main_refusals :-
    Fact = "fac(0,1). fac(N,F):-N>0,N1 is N-1,fac(N1,F1),F is N*F1.",
    Fold = "foo([],A,A). foo([H|T],A,R):-B is A+H,foo(T,B,R).",
    catch(lean_sidecar_package(factorial_i64, Fact, existing), refused(R), true),
    R == output_must_be_variable,
    expect_attributed_output_refusal(factorial_i64, Fact),
    Mul = "foo([],A,A). foo([H|T],A,R):-B is A*H,foo(T,B,R).",
    lean_sidecar_package(fold_mul_i64, Mul, MulPackage),
    MulPackage = package(foo/3, fold_mul_i64,
        [file('lean-toolchain', _),file('Pilot.lean', _),file('UW_foo.lean', Model)]),
    sub_string(Model, _, _, _, "def step (a x : Int) : Int := a * x"),
    expect_attributed_output_refusal(fold_mul_i64, Mul),
    Sq = "foo([],A,A). foo([H|T],A,R):-B is A+H*H,foo(T,B,R).",
    lean_sidecar_package(fold_sumsq_i64, Sq, SqPackage),
    SqPackage = package(foo/3, fold_sumsq_i64,
        [file('lean-toolchain', _),file('Pilot.lean', _),file('UW_foo.lean', SqModel)]),
    sub_string(SqModel, _, _, _, "def step (a x : Int) : Int := a + (x * x)"),
    sub_string(SqModel, _, _, _, "def squaresFit"),
    expect_attributed_output_refusal(fold_sumsq_i64, Sq),
    expect_refusal(fold_add_i64, Sq, fold_operand_order),
    expect_refusal(fold_sumsq_i64, Fold, sumsq_operand_shape),
    expect_refusal(fold_mul_i64, Fold, profile_step_mismatch),
    expect_refusal(fold_add_i64, Mul, profile_step_mismatch),
    expect_refusal(_, Fact, unknown_profile),
    expect_refusal(factorial_i64, _, source_must_be_string),
    expect_refusal(factorial_i64, fac/2, source_must_be_string),
    expect_refusal(fold_sub_i64, Fold, profile_step_mismatch),
    expect_refusal(fold_add_i64, "call([],A,A). call([H|T],A,R):-B is A+H,call(T,B,R).", system_predicate_collision),
    writeln('API checks passed'), halt(0).
