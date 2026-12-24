:- encoding(utf8).
% Usage: swipl -g run_tests -t halt tests/test_rattle_target.pl
:- use_module('../src/unifyweaver/targets/rattle_target').
:- use_module('../src/unifyweaver/core/target_registry').
:- use_module(library(readutil)).
:- use_module(library(process)).
:- use_module('../src/unifyweaver/core/binding_registry').
:- use_module('../src/unifyweaver/core/component_registry').

% maraca-pl (submodule at tests/rattle_check/maraca-pl) checks the syntax of
% plain Rattle as Rattle's parser reads it, without a Rattle build. Fetch it
% with: git submodule update --init tests/rattle_check/maraca-pl
% The counter-example search (contract_search.pl) and the rewrite check
% (rewrite_check.pl) live in maraca-pl too, at prolog/; they are loaded from
% the submodule with it. Every check that uses them is gated with the
% maraca-pl checks: skipped when the submodule is missing or older than these
% modules, and failing in CI. When all three files are there but loading them
% reports an error or a warning, or leaves a predicate the checks call
% undefined, the checker is broken: the gated checks fail, also outside CI.
:- dynamic rattle_maraca_load_problem/1.
:- multifile user:message_hook/3.
:- dynamic user:message_hook/3.
:- prolog_load_context(directory, Dir),
   atom_concat(Dir, '/rattle_check/maraca-pl/prolog/', P),
   findall(F, ( member(M, [maraca_syntax, contract_search, rewrite_check]),
                atomic_list_concat([P, M, '.pl'], F) ), Fs),
   (   maplist(exists_file, Fs)
   ->  setup_call_cleanup(
           asserta((user:message_hook(Msg, Kind, _) :-
                        memberchk(Kind, [error, warning]),
                        assertz(rattle_maraca_load_problem(Msg)), fail), Ref),
           forall(member(F, Fs),
                  catch(use_module(F), E, assertz(rattle_maraca_load_problem(E)))),
           erase(Ref)),
       (   \+ rattle_maraca_load_problem(_),
           forall(member(G, [maraca_syntax:rt_check_text(_, _),
                             rattle_contract_search:contract_search(_, _, _, _, _),
                             rattle_contract_search:classify_input(_, _, _, _, _, _),
                             rattle_rewrite_check:rewrite_check(_, _, _, _),
                             rattle_rewrite_check:theorem_samples(_, _, _, _)]),
                  predicate_property(G, defined))
       ->  nb_setval(rattle_maraca, true)
       ;   nb_setval(rattle_maraca, broken)
       )
   ;   nb_setval(rattle_maraca, false)
   ).
% lint.pl loads maraca_syntax too; it comes after the guarded load, so that a
% broken maraca_syntax is caught there and not loaded unwatched.
:- use_module(rattle_check/lint).

:- dynamic test_sum/3.
test_sum([], Acc, Acc).
test_sum([H|T], Acc, S) :- Acc1 is Acc + H, test_sum(T, Acc1, S).

pass(T) :- format('[PASS] ~w~n', [T]).
fail_test(T, R) :- format('[FAIL] ~w: ~w~n', [T, R]), nb_setval(rattle_failed, true).

test_registered :-
    T = 'Rattle: registered',
    (   target_registry:target_module(rattle, rattle_target)
    ->  pass(T) ;   fail_test(T, 'not registered') ).

test_hello :-
    T = 'Rattle: hello-world shape',
    (   rattle_target:compile_predicate(hello/0, [], Code),
        sub_string(Code, _, _, _, "fn main()")
    ->  pass(T) ;   fail_test(T, 'missing main') ).

test_sanitize :-
    T = 'Rattle: reserved-word sanitizer',
    (   sanitize_rattle_name(ghost, 'ghost_'), sanitize_rattle_name(foo, foo)
    ->  pass(T) ;   fail_test(T, 'bad sanitize') ).

test_lint_clean :-
    T = 'Rattle: lint accepts hello-world',
    rattle_target:compile_predicate(hello/0, [], Code),
    (   lint_rattle_source(Code, [form(dialect)], []) -> pass(T) ;   fail_test(T, 'false positive') ).

test_lint_rejects :-
    T = 'Rattle: lint rejects subset violations',
    (   lint_rattle_source("use serde::Serialize;\nuse std::vec::*;\nstatic mut X: i32 = 0;", P),
        memberchk(crate_use("serde"), P),
        memberchk(glob_import("std::vec::*"), P),
        memberchk(forbidden("static mut"), P)
    ->  pass(T) ;   fail_test(T, 'missed violation') ).

test_allowlist :-
    T = 'Rattle: allowlist flags unknown method only',
    (   allowlist_problems("v.push(1); v.not_a_real_method(2);", U),
        U == ["not_a_real_method"]
    ->  pass(T) ;   fail_test(T, 'allowlist mismatch') ).

test_allowlist_trait_methods :-
    T = 'Rattle: allowlist accepts trait methods, flags par_iter',
    (   allowlist_problems("a.clone(); b.unwrap(); c.collect(); d.into_iter(); e.fmt(f);", [])
    ->  true ;   fail_test(T, 'trait method flagged'), fail ),
    % fold was the unknown name here until S2.3 regenerated the allowlist
    % following the third_party links: Rattle's core defines Iterator::fold.
    (   allowlist_problems("v.par_iter();", U), U == ["par_iter"]
    ->  pass(T) ;   fail_test(T, 'par_iter not flagged') ).

test_macro_allowlist_pass :-
    T = 'Rattle: println! and vec! pass the macro allowlist',
    (   lint_rattle_source("#[unconfined]\nfn f() { println!(\"ok\"); let _v = vec![1, 2]; }", []),
        lint_rattle_source("#[unconfined]\nfn f() { println![\"ok\"]; let _v = vec!{1, 2}; }", [])
    ->  pass(T) ;   fail_test(T, 'println! or vec! flagged') ).

test_macro_allowlist_flag :-
    T = 'Rattle: json!, lazy_static!, and eager_args! are flagged',
    (   lint_rattle_source("fn f() { json!({\"a\": 1}); }", P1), memberchk(unknown_macro("json"), P1),
        lint_rattle_source("fn f() { lazy_static! { static ref X: i32 = 1; } }", P2),
        memberchk(unknown_macro("lazy_static"), P2),
        lint_rattle_source("fn f() { eager_args!(\"x\"); }", P3), memberchk(helper_macro("eager_args"), P3)
    ->  pass(T) ;   fail_test(T, 'unknown or helper macro not flagged') ).

test_confinement_ok :-
    T = 'Rattle: unconfined main that prints is accepted',
    (   lint_rattle_source("#[unconfined]\nfn main() {\n    println!(\"hello\");\n}\n", [])
    ->  pass(T) ;   fail_test(T, 'correct unconfined main flagged') ).

test_confinement_missing :-
    T = 'Rattle: main that prints without unconfined is flagged',
    (   lint_rattle_source("fn main() {\n    println!(\"hello\");\n}\n", P),
        memberchk(print_without_unconfined("main"), P)
    ->  pass(T) ;   fail_test(T, 'missing unconfined not flagged') ).

test_confinement_ensures :-
    T = 'Rattle: unconfined fn with ensures or total is flagged',
    (   lint_rattle_source("#[unconfined]\n#[total]\nfn main()\n    ensures { true }\n{\n    println!(\"hello\");\n}\n", P),
        memberchk(unconfined_ensures("main"), P),
        memberchk(unconfined_total("main"), P)
    ->  pass(T) ;   fail_test(T, 'unconfined ensures/total not flagged') ).

test_format_ok :-
    T = 'Rattle: format templates accept literals, automatic holes, and escapes',
    (   lint_rattle_source("#[unconfined]\nfn f() { println!(\"hello\"); println!(\"{} {}\", a, b); println!(\"{:?}\", a); println!(\"{{}}\"); write!(out, \"{}\", x); panic!(\"oops {}\", x); assert!(true, \"oops\"); }", [])
    ->  pass(T) ;   fail_test(T, 'valid format template flagged') ).

test_format_template_not_literal :-
    T = 'Rattle: format template that is not a literal is unchecked',
    (   lint_rattle_source("#[unconfined]\nfn f() { println!(tpl); }", P),
        memberchk(format_unchecked("println"), P)
    ->  pass(T) ;   fail_test(T, 'non-literal template not reported unchecked') ).

test_format_holes_mismatch :-
    T = 'Rattle: positional hole count must match following arguments',
    (   lint_rattle_source("#[unconfined]\nfn f() { println!(\"{} {}\", a); }", P1),
        memberchk(format_holes("println", 2, 1), P1),
        lint_rattle_source("#[unconfined]\nfn f() { println!(\"{}\", a, b); }", P2),
        memberchk(format_holes("println", 1, 2), P2)
    ->  pass(T) ;   fail_test(T, 'hole mismatch not flagged') ).

test_format_concat_part :-
    T = 'Rattle: concat! template is unchecked',
    (   lint_rattle_source("fn f() { format!(concat!(\"a\", b)); }", P),
        memberchk(format_unchecked("format"), P)
    ->  pass(T) ;   fail_test(T, 'concat! template not reported unchecked') ).

test_format_write_template :-
    T = 'Rattle: write! and writeln! templates after the writer are checked',
    (   lint_rattle_source("fn f() { write!(out, tpl, x); }", P1),
        memberchk(format_unchecked("write"), P1),
        lint_rattle_source("fn f() { writeln!(out, \"{}\"); }", P2),
        memberchk(format_holes("writeln", 1, 0), P2)
    ->  pass(T) ;   fail_test(T, 'write!/writeln! template not flagged') ).

test_format_panic_assert_message :-
    T = 'Rattle: panic! and assert! messages that are not literals are unchecked',
    (   lint_rattle_source("fn f() { panic!(msg); }", P1),
        memberchk(format_unchecked("panic"), P1),
        lint_rattle_source("fn f() { assert!(true, msg); }", P2),
        memberchk(format_unchecked("assert"), P2)
    ->  pass(T) ;   fail_test(T, 'panic!/assert! message not reported unchecked') ).

test_lint_maraca_refuses :-
    maraca_check('Rattle: lint reports maraca-pl refusal of a missing brace',
        ( lint_rattle_source("fn main() { println!(\"hello\");", P),
          P = [syntax(refused(_, _))] )).

test_lint_char_literals :-
    T = 'Rattle: lint reads char literals quote, brace, and escaped quote',
    Src = "#[unconfined]\nfn f() {\n    let a = '\"';\n    let b = '{';\n    let c = '\\'';\n    println!(\"ok\");\n}\n",
    (   lint_rattle_source(Src, [])
    ->  pass(T) ;   fail_test(T, 'char literal confused the scanner') ).

test_lint_raw_strings :-
    T = 'Rattle: lint reads raw strings r\"...\" and r#\"...\"#',
    Src = "fn f() {\n    let s = r\"hello { fn }\";\n    let t = r#\"{\"a\": 1}\"#;\n}\n",
    (   lint_rattle_source(Src, [])
    ->  pass(T) ;   fail_test(T, 'raw string confused the scanner') ).

test_lint_trait_decl_no_body :-
    T = 'Rattle: trait method without a body does not take the next fn body',
    Src = "trait T {\n    fn a(&self);\n}\nfn b() {\n    println!(\"ok\");\n}\n",
    (   lint_rattle_source(Src, P),
        memberchk(print_without_unconfined("b"), P),
        \+ memberchk(print_without_unconfined("a"), P)
    ->  pass(T) ;   fail_test(T, 'trait declaration stole the next body') ).

test_lint_fn_pointer_type :-
    T = 'Rattle: fn in a function-pointer type is not an item',
    Src = "type F = fn(i64) -> i64;\nfn g(x: i64) -> i64 { x }\n",
    (   lint_rattle_source(Src, [])
    ->  pass(T) ;   fail_test(T, 'function-pointer type treated as a fn item') ).

test_lint_rust_dialect_comment :-
    T = 'Rattle: a comment that says Rust dialect does not change plain form',
    Src = "// Rust dialect\nfn main() {\n    println!(\"hello\");\n}\n",
    (   lint_rattle_source(Src, P),
        memberchk(print_without_unconfined("main"), P)
    ->  pass(T) ;   fail_test(T, 'comment text skipped the direct-print check') ).

test_lint_doc_unconfined :-
    T = 'Rattle: #[doc = \"unconfined\"] is not #[unconfined]',
    Src = "#[doc = \"unconfined\"]\nfn main() {\n    println!(\"hello\");\n}\n",
    (   lint_rattle_source(Src, P),
        memberchk(print_without_unconfined("main"), P)
    ->  pass(T) ;   fail_test(T, 'doc attribute counted as unconfined') ).

test_lint_ensures_in_comment :-
    T = 'Rattle: ensures in a comment is not a contract',
    Src = "#[unconfined]\nfn main() {\n    // ensures { true }\n    println!(\"hello\");\n}\n",
    (   lint_rattle_source(Src, [])
    ->  pass(T) ;   fail_test(T, 'comment ensures counted as a contract') ).

test_format_unbalanced_brace :-
    T = 'Rattle: format!(\"}\") is flagged for unbalanced braces',
    (   lint_rattle_source("fn f() { format!(\"}\"); }", P),
        memberchk(format_braces("format"), P)
    ->  pass(T) ;   fail_test(T, 'unbalanced format brace not flagged') ).

test_format_unchecked_index :-
    T = 'Rattle: indexed hole {0} is format_unchecked',
    (   lint_rattle_source("#[unconfined]\nfn f() { println!(\"{0}\", a); }", P),
        memberchk(format_unchecked("println"), P)
    ->  pass(T) ;   fail_test(T, 'indexed hole not reported unchecked') ).

test_format_unchecked_named_arg :-
    T = 'Rattle: named argument name = expr is format_unchecked',
    (   lint_rattle_source("#[unconfined]\nfn f() { println!(\"hello\", name = a); }", P),
        memberchk(format_unchecked("println"), P)
    ->  pass(T) ;   fail_test(T, 'named argument not reported unchecked') ).

test_format_unchecked_named_hole :-
    T = 'Rattle: named hole {name} is format_unchecked',
    (   lint_rattle_source("#[unconfined]\nfn f() { println!(\"{name}\"); }", P),
        memberchk(format_unchecked("println"), P)
    ->  pass(T) ;   fail_test(T, 'named hole not reported unchecked') ).

test_format_unchecked_width_index :-
    T = 'Rattle: width from argument {:1$} is format_unchecked',
    (   lint_rattle_source("#[unconfined]\nfn f() { println!(\"{:1$}\", 4, a); }", P),
        memberchk(format_unchecked("println"), P)
    ->  pass(T) ;   fail_test(T, 'width-from-arg hole not reported unchecked') ).

test_format_unchecked_precision_star :-
    T = 'Rattle: precision from argument {:.*} is format_unchecked',
    (   lint_rattle_source("#[unconfined]\nfn f() { println!(\"{:.*}\", 2, a); }", P),
        memberchk(format_unchecked("println"), P)
    ->  pass(T) ;   fail_test(T, 'precision-from-arg hole not reported unchecked') ).

test_format_unchecked_width_name :-
    T = 'Rattle: width from named argument {:w$} is format_unchecked',
    (   lint_rattle_source("#[unconfined]\nfn f() { println!(\"{:w$}\", a); }", P),
        memberchk(format_unchecked("println"), P)
    ->  pass(T) ;   fail_test(T, 'named width hole not reported unchecked') ).

test_format_raw_string_inner_quote :-
    T = 'Rattle: raw string template with an inner quote and a hole passes',
    (   lint_rattle_source("fn f() { format!(r#\"a \"q\" {}\"#, x); }", [])
    ->  pass(T) ;   fail_test(T, 'raw string with inner quote flagged') ).

test_format_raw_string_missing_arg :-
    T = 'Rattle: raw string template with an inner quote still counts its hole',
    (   lint_rattle_source("fn f() { format!(r#\"a \"q\" {}\"#); }", P),
        memberchk(format_holes("format", 1, 0), P)
    ->  pass(T) ;   fail_test(T, 'raw string missing argument not flagged') ).

test_unsupported_refused :-
    T = 'Rattle: unsupported predicate refused',
    (   catch(rattle_target:compile_predicate(foo/2, [], _), error(domain_error(rattle_supported_predicate, foo/2), _), Caught = true),
        Caught == true
    ->  pass(T) ;   fail_test(T, 'foo/2 was not refused') ).

sum_code(Form, Opts, Code) :-
    rattle_target:compile_predicate(test_sum/3, [rattle_form(Form)|Opts], Code).

test_sum_plain_golden :-
    T = 'Rattle: test_sum plain form matches golden file',
    sum_code(plain, [], Code),
    read_file_to_string('tests/fixtures/rattle/test_sum.rt', Golden, [encoding(utf8)]),
    (   Code == Golden -> pass(T) ;   fail_test(T, 'differs from tests/fixtures/rattle/test_sum.rt') ).

test_sum_plain_shape :-
    T = 'Rattle: test_sum plain form has contract, no main, no filter_map/fold',
    sum_code(plain, [], Code),
    (   sub_string(Code, _, _, _, "#[partial]"),
        sub_string(Code, _, _, _, "ensures {"),
        sub_string(Code, _, _, _, "+ℤ"),
        \+ sub_string(Code, _, _, _, "fn main"),
        \+ sub_string(Code, _, _, _, "filter_map"),
        \+ sub_string(Code, _, _, _, ".fold(")
    ->  pass(T) ;   fail_test(T, 'bad shape') ).

test_sum_dialect_lint :-
    T = 'Rattle: test_sum dialect form passes lint and allowlist',
    sum_code(dialect, [seed(7), items([3,-2,5])], Code),
    (   lint_rattle_source(Code, [form(dialect)], []),
        allowlist_problems(Code, [])
    ->  pass(T) ;   fail_test(T, 'lint or allowlist problem') ).

test_unknown_form :-
    T = 'Rattle: unknown rattle_form refused',
    (   catch(sum_code(bogus, [], _), error(domain_error(rattle_form, bogus), _), C = true), C == true
    ->  pass(T) ;   fail_test(T, 'bogus form accepted') ).

test_binding_registered :-
    T = 'Rattle: length/2 binding declared',
    (   binding_registry:binding(rattle, length/2, '.len() as i64', _, _, _)
    ->  pass(T) ;   fail_test(T, 'binding missing') ).

test_component_registered :-
    T = 'Rattle: inline component type registered, emits function',
    (   component_registry:component_type(source, rattle_inline, rattle_inline, _),
        rattle_inline:compile_component(double, [code("input * 2")], [], Code),
        sub_string(Code, _, _, _, "pub fn component_double(input: i64) -> i64")
    ->  pass(T) ;   fail_test(T, 'component missing') ).

% dot's review of #4509: the hook must check the clauses, not just the step op.
% Swap in a wrong test_sum/3, expect the unsupported error, then restore.
refused_shape(Label, Clauses) :-
    T = 'Rattle: wrong test_sum/3 shape refused',
    findall((test_sum(X,Y,Z) :- Bd), clause(test_sum(X,Y,Z), Bd), Saved),
    retractall(test_sum(_,_,_)),
    forall(member(C, Clauses), assertz(C)),
    (   catch(( rattle_target:compile_predicate(test_sum/3, [], _), R = emitted ),
              error(domain_error(rattle_supported_predicate, test_sum/3), _),
              R = refused)
    ->  true
    ;   R = refused
    ),
    retractall(test_sum(_,_,_)),
    forall(member(C, Saved), assertz(C)),
    (   R == refused -> format('[PASS] ~w (~w)~n', [T, Label]) ;   fail_test(T, Label) ).

test_wrong_shapes_refused :-
    refused_shape('a step with no operation',
        [ (test_sum([], Acc, Acc) :- true),
          (test_sum([H|T], _, S) :- Acc1 is H, test_sum(T, Acc1, S)) ]),
    refused_shape('a step that is not only + - *',
        [ (test_sum([], Acc, Acc) :- true),
          (test_sum([H|T], Acc, S) :- Acc1 is Acc + abs(H), test_sum(T, Acc1, S)) ]),
    refused_shape('a step that reads the result',
        [ (test_sum([], Acc, Acc) :- true),
          (test_sum([H|T], Acc, S) :- Acc1 is Acc + H * S, test_sum(T, Acc1, S)) ]),
    refused_shape('base case drops the accumulator',
        [ (test_sum([], _, 0) :- true),
          (test_sum([H|T], Acc, S) :- Acc1 is Acc + H, test_sum(T, Acc1, S)) ]),
    refused_shape('new accumulator not passed on',
        [ (test_sum([], Acc, Acc) :- true),
          (test_sum([H|T], Acc, S) :- _Acc1 is Acc + H, test_sum(T, Acc, S)) ]).

test_sum_plain_experimental :-
    T = 'Rattle: plain form labeled experimental, with prefix-sum requires',
    sum_code(plain, [], Code),
    rattle_target:rattle_specs(test_sum/3, Specs),
    read_file_to_string('tests/fixtures/rattle/test_sum_specs.antt', Golden, [encoding(utf8)]),
    (   sub_string(Code, _, _, _, "EXPERIMENTAL"),
        sub_string(Code, _, _, _, "requires { specs.PrefixSumsFit seed items.now }"),
        sub_string(Specs, _, _, _, "EXPERIMENTAL"),
        Specs == Golden
    ->  pass(T) ;   fail_test(T, 'label, requires or specs golden mismatch') ).

% Check 7: the code the target generates parses as Rattle (maraca-pl), and so
% does the AnTT in it and in the specs file. maraca-pl checks syntax only: not
% AnTT's operators (mixfix resolution), names, types or proofs.
% Skipped when the submodule is missing, except in CI, where it must be there.
% Failing everywhere when it is there but its checker didn't load cleanly.
maraca_check(T, Goal) :-
    (   nb_getval(rattle_maraca, true)
    ->  ( call(Goal) -> pass(T) ; fail_test(T, 'refused by maraca-pl') )
    ;   nb_getval(rattle_maraca, broken)
    ->  fail_test(T, 'maraca-pl checker present but did not load cleanly')
    ;   getenv('CI', _)
    ->  fail_test(T, 'maraca-pl submodule missing or out of date')
    ;   format('[SKIP] ~w: maraca-pl submodule not checked out or out of date~n', [T])
    ).

parses(Code) :-
    maraca_syntax:rt_check_text(Code, R),
    (   R == ok -> true ; format('  maraca-pl: ~w~n', [R]), fail ).

test_maraca_sum_plain :-
    maraca_check('Rattle: generated test_sum .rt parses (maraca-pl)',
        ( sum_code(plain, [], Code), parses(Code) )).

% The .rs form is read with the same grammar; it uses no contract words.
test_maraca_sum_dialect :-
    maraca_check('Rattle: generated test_sum .rs parses (maraca-pl)',
        ( sum_code(dialect, [seed(7), items([3,-2,5])], Code), parses(Code) )).

test_maraca_hello :-
    maraca_check('Rattle: generated hello-world parses (maraca-pl)',
        ( rattle_target:compile_predicate(hello/0, [], Code), parses(Code) )).

test_maraca_component :-
    maraca_check('Rattle: generated inline component parses (maraca-pl)',
        ( rattle_inline:compile_component(double, [code("input * 2")], [], Code), parses(Code) )).

% The specs file emitted beside the plain form (specs/Lib.antt).
test_maraca_specs :-
    maraca_check('Rattle: generated specs/Lib.antt parses as AnTT (maraca-pl)',
        ( rattle_target:rattle_specs(test_sum/3, Specs),
          antt_syntax:antt_check_text(Specs, R),
          ( R == ok -> true ; format('  maraca-pl: ~w~n', [R]), fail ) )).

% Guards that the AnTT checks can fail: a contract and the specs file, each
% with a parenthesis left open.
test_maraca_refuses_broken_contract :-
    maraca_check('Rattle: maraca-pl refuses a generated contract with a parenthesis left open',
        ( sum_code(plain, [], Code),
          once(sub_string(Code, B, _, A, "seed items.now }")),
          sub_string(Code, 0, B, _, Pre), sub_string(Code, _, A, 0, Post),
          atomic_list_concat([Pre, "seed (items.now }", Post], Broken),
          maraca_syntax:rt_check_text(Broken, R), R = antt_layout_error(_, _, _) )).

test_maraca_refuses_broken_specs :-
    maraca_check('Rattle: maraca-pl refuses the generated specs file with a parenthesis left open',
        ( rattle_target:rattle_specs(test_sum/3, Specs),
          string_concat(Specs, "\nbroken : (Type\n", Broken),
          antt_syntax:antt_check_text(Broken, R), R \== ok )).

% A guard that the check can fail: the plain output without its last brace.
test_maraca_refuses_broken :-
    maraca_check('Rattle: maraca-pl refuses generated code with a brace removed',
        ( sum_code(plain, [], Code),
          sub_string(Code, B, 1, A, "}"), A < 3, !,
          sub_string(Code, 0, B, _, Head),
          maraca_syntax:rt_check_text(Head, R), R \== ok )).

% Check 8: counter-example search on the generated contracts
% (maraca-pl's prolog/contract_search.pl). It runs the generated .rt function
% on boundary and random inputs, evaluates its requires and ensures in SWI,
% and compares the result with test_sum/3 above. It uses maraca-pl's AnTT
% lexer, so it is gated like the maraca-pl checks. A search can show that a
% contract is wrong, not that it is right.
source_sum([Items, Seed], S) :- test_sum(Items, Seed, S).

% Off by one for every input: what a source that disagrees with the code gives.
source_sum_off([Items, Seed], S) :- test_sum(Items, Seed, S0), S is S0 + 1.

search(Code, Specs, Source, Report) :-
    contract_search(Code, Specs, Source, [runs(2000), seed(1)], Report).

search_mutant(CodeEdit, SpecsEdit, Report) :-
    search_mutant(CodeEdit, SpecsEdit, [], Report).

search_mutant(CodeEdit, SpecsEdit, Opts, Report) :-
    sum_code(plain, [], Code0),
    rattle_target:rattle_specs(test_sum/3, Specs0),
    edit(CodeEdit, Code0, Code),
    edit(SpecsEdit, Specs0, Specs),
    append(Opts, [runs(2000), seed(1)], Opts1),
    contract_search(Code, Specs, source_sum, Opts1, Report).

edit(none, S, S).
edit(Old-New, S0, S) :-
    once(sub_string(S0, B, _, A, Old)),
    sub_string(S0, 0, B, _, Pre), sub_string(S0, _, A, 0, Post),
    atomics_to_string([Pre, New, Post], S).

test_contract_search :-
    maraca_check('Rattle: no counter-example to the generated test_sum contracts',
        ( sum_code(plain, [], Code),
          rattle_target:rattle_specs(test_sum/3, Specs),
          search(Code, Specs, source_sum, R),
          (   R = report(stats(N, Held, Refused, Stronger), []), Held > 0
          ->  format('  ~d sampled inputs: requires held on ~d, refused ~d (~d of those the code would handle)~n',
                     [N, Held, Refused, Stronger])
          ;   format('  ~q~n', [R]), fail
          ) )).

% Pinned acceptance, so a requires that refuses everything can't pass:
% the running totals of MAX with [-1, 1] all fit, those of MAX with [1, -1]
% don't (MAX + 1 overflows), and the code overflows exactly there.
test_contract_search_pinned :-
    maraca_check('Rattle: requires admits seed MAX with [-1, 1] and refuses seed MAX with [1, -1]',
        ( sum_code(plain, [], Code),
          rattle_target:rattle_specs(test_sum/3, Specs),
          classify_input(Code, Specs, source_sum, [[-1, 1], 9223372036854775807], V1),
          V1 == held(ok),
          classify_input(Code, Specs, source_sum, [[1, -1], 9223372036854775807], V2),
          V2 == refused(panics) )).

% Guards that the search can fail. Each mutant breaks one part of the contract
% or code, and the search must find the counter-example named here.
search_finds(Label, CodeEdit, SpecsEdit, Expected) :-
    maraca_check(Label,
        ( search_mutant(CodeEdit, SpecsEdit, R),
          (   R = report(_, Cexs), memberchk(Expected, Cexs) -> true
          ;   format('  expected ~q, got ~q~n', [Expected, R]), fail
          ) )).

test_contract_search_finds :-
    % The specs comment's own example: checking only the final sum.
    search_finds('Rattle: search finds the overflow when the requires checks only the final sum',
        none, "Fits 64 total × PrefixSumsFit"-"PrefixSumsFit",
        cex(panic_under_requires, [[1, -1], 9223372036854775807], overflow(add))),
    maraca_check('Rattle: search finds the overflow when the requires is dropped',
        ( search_mutant("    requires { specs.PrefixSumsFit seed items.now }\n"-"", none,
              [require([ensures])], R0),
          R0 = report(_, Cexs0),
          memberchk(cex(panic_under_requires, [[1], 9223372036854775807], overflow(add)), Cexs0) )),
    search_finds('Rattle: search finds an ensures that drops the seed',
        "x) seed items.now }"-"x) 0 items.now }", none,
        cex(ensures_violated, [[], 1], result(1))),
    search_finds('Rattle: search finds a body that subtracts',
        "acc += item"-"acc -= item", none,
        cex(ensures_violated, [[1], 0], result(-1))),
    maraca_check('Rattle: search finds a result that differs from the Prolog source',
        ( sum_code(plain, [], Code),
          rattle_target:rattle_specs(test_sum/3, Specs),
          search(Code, Specs, source_sum_off, R),
          R = report(_, Cexs),
          memberchk(cex(source_mismatch, [[], 0], result(0, source(1))), Cexs) )).

% A requires stronger than the code needs is a note, not a counter-example.
test_contract_search_stronger :-
    maraca_check('Rattle: search counts a too-strong requires without reporting it',
        ( search_mutant(none,
              "PrefixSumsFit total [] = Fits 64 total"-"PrefixSumsFit total [] = Fits 32 total", R),
          R = report(stats(_, _, _, Stronger), []), Stronger > 0 )).

% Code outside the fragment is refused, never passed; so is a missing
% contract, and an assignment that Rattle would refuse.
test_contract_search_refuses :-
    maraca_check('Rattle: search refuses code and contracts outside its fragment',
        ( search_mutant("for &item in items {"-"while &item in items {", none, R1),
          R1 = not_in_fragment(_),
          % foldr without its ghost import (the file imports foldl only).
          search_mutant("result ≡ foldl"-"result ≡ foldr", none, R2),
          R2 = not_in_fragment(not_imported(foldr)) )),
    maraca_check('Rattle: search refuses a function without its requires or ensures',
        ( search_mutant("    requires { specs.PrefixSumsFit seed items.now }\n"-"", none, R3),
          R3 == missing_contract(requires),
          search_mutant("    ensures { result ≡ foldl (λ total x. total +ℤ x) seed items.now }\n"-"", none, R4),
          R4 == missing_contract(ensures) )),
    maraca_check('Rattle: search refuses assigning to an accumulator declared without mut',
        ( search_mutant("let mut acc"-"let acc", none, R5),
          R5 == not_in_fragment(assign_to_immutable(acc)),
          search_mutant("acc += item"-"item += acc", none, R6),
          R6 == not_in_fragment(assign_to_immutable(item)) )).

% Stage 2, S2.0: pattern dispatch. compile_predicate/3 asks the advanced
% compiler's detectors in order with target(rattle); a predicate goes through
% only if the Rattle hook of a pattern that recognises it accepts its clauses.
:- dynamic factorial/2, test_fib/2, is_even/1, is_odd/1, count_items/3, list_length/2, rattle_probe_len/2,
   rattle_right_max/2.
factorial(0, 1).
factorial(N, F) :- N > 0, N1 is N - 1, factorial(N1, F1), F is N * F1.
test_fib(0, 0).
test_fib(1, 1).
test_fib(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, test_fib(N1, F1), test_fib(N2, F2), F is F1 + F2.
is_even(0).
is_even(N) :- N > 0, N1 is N - 1, is_odd(N1).
is_odd(N) :- N > 0, N1 is N - 1, is_even(N1).
count_items([], A, A).
count_items([_|T], A, N) :- A1 is A + 1, count_items(T, A1, N).
list_length([], 0).
list_length([_|T], N) :- list_length(T, N0), N is N0 + 1.
rattle_probe_len([], 0).
% abs, not only + - *: the right-fold hook accepts any step of those (G1), and
% the probe must stay a shape only the probe hook takes.
rattle_probe_len([_|T], N) :- rattle_probe_len(T, N0), N is abs(N0) + 1.
% max: a right fold whose step is not only + - *, which the hook refuses.
rattle_right_max([], 0).
rattle_right_max([H|T], R) :- rattle_right_max(T, R1), R is max(H, R1).
:- dynamic rattle_mut_two_a/1, rattle_mut_two_b/1.
rattle_mut_two_a(0).
rattle_mut_two_a(N) :- N > 0, N1 is N - 2, rattle_mut_two_b(N1).
rattle_mut_two_b(N) :- N > 0, N1 is N - 2, rattle_mut_two_a(N1).

% A test-only Rattle hook for linear recursion that accepts rattle_probe_len/2
% alone, to show that dispatch reaches a later pattern and returns its code.
:- multifile linear_recursion:compile_linear_pattern/8.
linear_recursion:compile_linear_pattern(rattle, "rattle_probe_len", 2, _, _, _, _, "// probe").

test_dispatch_order :-
    T = 'Rattle: dispatch asks the detectors in the advanced compiler order',
    (   rattle_pattern_order([tail_recursion, linear_recursion, multicall_linear_recursion,
                              direct_multi_call, tree_recursion, mutual_recursion])
    ->  pass(T) ;   fail_test(T, 'order differs') ).

test_dispatch_test_sum_tail :-
    T = 'Rattle: test_sum/3 is compiled by the tail recursion hook',
    (   rattle_compile_pattern(test_sum/3, [], P, Code), P == tail_recursion,
        sum_code(plain, [], Code)
    ->  pass(T) ;   fail_test(T, 'not compiled as tail recursion') ).

test_dispatch_later_pattern :-
    T = 'Rattle: dispatch reaches the linear recursion hook and returns its code',
    (   rattle_compile_pattern(rattle_probe_len/2, [], P, Code),
        P == linear_recursion, Code == "// probe"
    ->  pass(T) ;   fail_test(T, 'probe hook not reached') ).

% Each of these is recognised by a detector (so the test isn't vacuous) and
% refused, because no Rattle hook accepts its clauses yet. count_items/3 left
% this list in S2.1, which compiles its .rs form (test_steps_dialect), and
% factorial/2 in S2.2 (test_factorial_dialect), and list_length/2 in S2.3
% (test_list_fold_dialect), and test_fib/2 in S2.4 (test_fib_dialect), and
% is_even/1 in S2.5 (test_mutual_dialect), whose place rattle_mut_two_a/1 takes:
% a mutual pair on N - 2, which S2.5 refuses.
recognised(tail_recursion, PI) :- tail_recursion:can_compile_tail_recursion(PI).
recognised(linear_recursion, PI) :- linear_recursion:can_compile_linear_recursion(PI).
recognised(tree_recursion, PI) :- tree_recursion:can_compile_tree_recursion(PI).
recognised(mutual_recursion, PI) :-
    call_graph:predicates_in_group(PI, G), G = [_, _|_],
    mutual_recursion:can_compile_mutual_recursion(G).

test_dispatch_refuses :-
    forall(member(PI-Pattern, [rattle_tree_mul/2-tree_recursion,
                               rattle_mut_two_a/1-mutual_recursion, rattle_right_max/2-linear_recursion]),
        (   format(atom(T), 'Rattle: ~w is recognised as ~w and refused', [PI, Pattern]),
            (   with_output_to(string(_), recognised(Pattern, PI)),
                catch(( rattle_target:compile_predicate(PI, [rattle_form(dialect)], _), R = emitted ),
                      error(domain_error(rattle_supported_predicate, PI), _), R = refused),
                R == refused
            ->  pass(T) ;   fail_test(T, 'not recognised, or not refused') )
        )).

% dot's review of #4534: a renamed predicate with test_sum/3's shape gets
% complete output (code and specs) under its own name; names the target can't
% emit are refused; and a hook's own errors are not taken as "not recognised".
:- dynamic sum_alias/3, rattle_probe_broken/2.
sum_alias([], Acc, Acc).
sum_alias([H|T], Acc, S) :- Acc1 is Acc + H, sum_alias(T, Acc1, S).
rattle_probe_broken([], 0).
% abs, a shape no Rattle hook takes (a right fold's step is + - * only), so
% the probe hook below is reached.
rattle_probe_broken([_|T], N) :- rattle_probe_broken(T, N0), N is abs(N0) + 1.

% A test-only hook whose helper is missing: its existence error must surface.
linear_recursion:compile_linear_pattern(rattle, "rattle_probe_broken", 2, _, _, _, _, Code) :-
    rattle_missing_helper(Code).

source_alias([Items, Seed], S) :- sum_alias(Items, Seed, S).

% Swap "test_sum" for New in Text, every occurrence.
renamed(Text, New, Out) :-
    split_string_all(Text, "test_sum", Parts),
    atomic_list_concat(Parts, New, A), atom_string(A, Out).
split_string_all(Text, Sep, Parts) :-
    (   sub_string(Text, B, _, A, Sep)
    ->  sub_string(Text, 0, B, _, P), sub_string(Text, _, A, 0, Rest),
        split_string_all(Rest, Sep, Ps), Parts = [P|Ps]
    ;   Parts = [Text]
    ).

test_renamed_plain :-
    T = 'Rattle: a renamed test_sum shape gets its own plain code and specs',
    sum_code(plain, [], Code0), rattle_specs(test_sum/3, Specs0),
    rattle_target:compile_predicate(sum_alias/3, [], Code),
    rattle_specs(sum_alias/3, Specs),
    renamed(Code0, "sum_alias", Want), renamed(Specs0, "sum_alias", WantSpecs),
    (   rattle_compile_pattern(sum_alias/3, [], tail_recursion, _),
        Code == Want, Specs == WantSpecs,
        sub_string(Code, _, _, _, "pub fn sum_alias(")
    ->  pass(T) ;   fail_test(T, 'renamed output differs from test_sum with the name changed') ).

test_renamed_dialect :-
    T = 'Rattle: a renamed test_sum shape gets its own dialect code, fixed and args',
    rattle_target:compile_predicate(sum_alias/3, [rattle_form(dialect), seed(7), items([3,-2,5])], Fixed),
    rattle_target:compile_predicate(sum_alias/3, [rattle_form(dialect), input(args), seed(7)], Args),
    (   sub_string(Fixed, _, _, _, "fn sum_alias(items: &[i64], seed: i64) -> i64 {"),
        sub_string(Fixed, _, _, _, "println!(\"{}\", sum_alias(&items, 7));"),
        sub_string(Args, _, _, _, "println!(\"{}\", sum_alias(&driver_input, 7));"),
        \+ sub_string(Fixed, _, _, _, "test_sum"), \+ sub_string(Args, _, _, _, "test_sum"),
        lint_rattle_source(Args, [form(dialect)], [])
    ->  pass(T) ;   fail_test(T, 'renamed dialect code wrong') ).

test_maraca_renamed :-
    maraca_check('Rattle: renamed code and specs parse, and the search finds no counter-example (maraca-pl)',
        ( rattle_target:compile_predicate(sum_alias/3, [], Code), parses(Code),
          rattle_target:compile_predicate(sum_alias/3, [rattle_form(dialect), input(args), seed(7)], Args), parses(Args),
          rattle_specs(sum_alias/3, Specs),
          antt_syntax:antt_check_text(Specs, R0), R0 == ok,
          contract_search(Code, Specs, source_alias, [runs(500), seed(1)], R),
          (   R = report(_, []) -> true ; format('  ~q~n', [R]), fail ) )).

test_renamed_swi :-
    T = 'Rattle: renamed driver build matches SWI',
    (   process_which(rustc)
    ->  rattle_target:compile_predicate(sum_alias/3, [rattle_form(dialect), input(args), seed(7)], Code),
        sum_alias([3,-2,5], 7, Expected),
        with_built(Code, rattle_alias, Bin,
            (   run_bin(Bin, ["3,-2,5"], S, O),
                ( S == exit(0), number_string(Got, O), Got =:= Expected -> pass(T) ; fail_test(T, S-O) ) ), T)
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

% Assert test_sum/3's clauses under Name/3, run Goal, remove them again.
with_sum_shape(Name, Goal) :-
    H1 =.. [Name, [], Acc0, Acc0],
    H2 =.. [Name, [H|T], Acc, S], C2 =.. [Name, T, Acc1, S],
    assertz(H1), assertz((H2 :- Acc1 is Acc + H, C2)),
    functor(G, Name, 3),
    call_cleanup(Goal, retractall(G)).

name_refused(Name, Form) :-
    with_sum_shape(Name,
        catch(( rattle_target:compile_predicate(Name/3, [rattle_form(Form)], _), R = emitted ),
              error(domain_error(rattle_predicate_name, Name), _), R = refused)),
    R == refused.

test_names_refused :-
    forall(member(Name, [main, items, driver_input, loop, 'sum-alias', 'Sum', 'σ']),
        (   format(atom(T), 'Rattle: predicate name ~q refused in both forms and by rattle_specs', [Name]),
            (   name_refused(Name, plain), name_refused(Name, dialect),
                with_sum_shape(Name,
                    catch(( rattle_specs(Name/3, _), R = emitted ),
                          error(domain_error(rattle_predicate_name, Name), _), R = refused)),
                R == refused
            ->  pass(T) ;   fail_test(T, 'name accepted') )
        )).

test_reserved_name_mapped :-
    T = 'Rattle: a Rattle reserved word as name is emitted with a trailing _',
    with_sum_shape(ghost,
        (   rattle_target:compile_predicate(ghost/3, [], Plain),
            rattle_target:compile_predicate(ghost/3, [rattle_form(dialect), input(args)], Dialect),
            rattle_specs(ghost/3, Specs) )),
    (   sub_string(Plain, _, _, _, "pub fn ghost_("),
        sub_string(Dialect, _, _, _, "ghost_(&driver_input, 0)"),
        sub_string(Specs, _, _, _, "specs for ghost/3")
    ->  pass(T) ;   fail_test(T, 'ghost not mapped to ghost_') ).

test_specs_refused :-
    T = 'Rattle: rattle_specs refuses predicates the target does not compile',
    (   forall(member(PI, [rattle_right_max/2, rattle_probe_len/2, nothere/3, hello/0]),
            catch(( rattle_specs(PI, _), fail ), error(domain_error(rattle_supported_predicate, PI), _), true))
    ->  pass(T) ;   fail_test(T, 'specs given for an unsupported predicate') ).

test_hook_error_propagates :-
    T = 'Rattle: a hook that calls a missing helper raises, not refuses',
    catch(( rattle_target:compile_predicate(rattle_probe_broken/2, [], _), R = emitted ),
          E, R = caught(E)),
    (   R = caught(error(existence_error(procedure, PI), _)),
        ( PI = _:rattle_missing_helper/1 -> true ; PI == rattle_missing_helper/1 )
    ->  pass(T) ;   fail_test(T, R) ).

% S2.0: the driver main (rattle_driver_main/4) and vec! forms (rattle_vec/2).
sum_args_code(Seed, Code) :-
    sum_code(dialect, [input(args), seed(Seed)], Code).

% ident/1 behind an i64 driver with the domain 0 to 20.
ident_program(Form, Code) :-
    rattle_driver_main(Form, i64(0, 20), "ident(driver_input)", Main),
    string_concat("fn ident(n: i64) -> i64 {\n    n\n}\n\n", Main, Code).

test_driver_golden :-
    T = 'Rattle: test_sum dialect form with input(args) matches golden file',
    sum_args_code(0, Code),
    read_file_to_string('tests/fixtures/rattle/test_sum_args.rs', Golden, [encoding(utf8)]),
    (   Code == Golden -> pass(T) ;   fail_test(T, 'differs from tests/fixtures/rattle/test_sum_args.rs') ).

test_driver_shape :-
    T = 'Rattle: driver main reads std::env::args, exits 2 on bad input, plain form is unconfined',
    sum_args_code(7, Code),
    ident_program(plain, Plain),
    ident_program(dialect, Dialect),
    (   sub_string(Code, _, _, _, "std::env::args().nth(1)"),
        sub_string(Code, _, _, _, "println!(\"{}\", test_sum(&driver_input, 7));"),
        sub_string(Dialect, _, _, _, "if driver_input < 0 || driver_input > 20 {"),
        sub_string(Dialect, _, _, _, "std::process::exit(2);"),
        sub_string(Plain, _, _, _, "#[unconfined]\nfn main()"),
        \+ sub_string(Dialect, _, _, _, "#[unconfined]"),
        \+ sub_string(Plain, _, _, _, "ensures")
    ->  pass(T) ;   fail_test(T, 'bad shape') ).

test_driver_full_range :-
    T = 'Rattle: driver with the whole i64 range has no domain check',
    rattle_driver_main(dialect, i64(-9223372036854775808, 9223372036854775807), "f(driver_input)", M1),
    rattle_driver_main(dialect, i64(-9223372036854775808, 5), "f(driver_input)", M2),
    (   \+ sub_string(M1, _, _, _, "outside the domain"),
        sub_string(M2, _, _, _, "if driver_input > 5 {"),
        \+ sub_string(M2, _, _, _, "driver_input <")
    ->  pass(T) ;   fail_test(T, 'bound at the i64 limit checked') ).

test_driver_refuses_bad_spec :-
    T = 'Rattle: driver refuses an empty domain, an unknown input kind and an unknown input option',
    (   catch(rattle_driver_main(dialect, i64(5, 1), "f(driver_input)", _), error(domain_error(rattle_i64_domain, _), _), C1 = true), C1 == true,
        catch(rattle_driver_main(dialect, i64(0, 9223372036854775808), "f(driver_input)", _), error(domain_error(rattle_i64_domain, _), _), C2 = true), C2 == true,
        catch(rattle_driver_main(dialect, f64, "f(driver_input)", _), error(domain_error(rattle_driver_input, f64), _), C3 = true), C3 == true,
        catch(sum_code(dialect, [input(stdin)], _), error(domain_error(rattle_input, stdin), _), C4 = true), C4 == true
    ->  pass(T) ;   fail_test(T, 'bad driver spec accepted') ).

test_driver_lint :-
    T = 'Rattle: driver mains pass the lint and allowlist for their form',
    sum_args_code(7, Code),
    ident_program(dialect, Dialect),
    ident_program(plain, Plain),
    (   lint_rattle_source(Code, [form(dialect)], []), allowlist_problems(Code, []),
        lint_rattle_source(Dialect, [form(dialect)], []), allowlist_problems(Dialect, []),
        lint_rattle_source(Plain, []), allowlist_problems(Plain, []),
        % without #[unconfined], the same main fails the plain-form lint
        lint_rattle_source(Dialect, P), memberchk(print_without_unconfined("main"), P)
    ->  pass(T) ;   fail_test(T, 'lint or allowlist problem') ).

test_maraca_driver :-
    maraca_check('Rattle: driver mains parse (maraca-pl)',
        ( sum_args_code(7, Code), parses(Code),
          ident_program(dialect, Dialect), parses(Dialect),
          ident_program(plain, Plain), parses(Plain) )).

vec_program(Code) :-
    rattle_vec(list([]), V1), rattle_vec(list([1, -2, 3]), V2), rattle_vec(repeat(0, n), V3),
    format(string(Code),
"fn f(n: usize) -> usize {
    let a: Vec<i64> = ~s;
    let b: Vec<i64> = ~s;
    let c: Vec<i64> = ~s;
    a.len() + b.len() + c.len()
}

fn main() {
    println!(\"{}\", f(4));
}
", [V1, V2, V3]).

test_vec_forms :-
    T = 'Rattle: vec! forms, and bad counts refused',
    (   rattle_vec(list([]), "vec![]"),
        rattle_vec(list([1, -2, 3]), "vec![1, -2, 3]"),
        rattle_vec(repeat(0, n), "vec![0; n]"),
        rattle_vec(repeat(7, 3), "vec![7; 3]"),
        catch(rattle_vec(repeat(0, -1), _), error(domain_error(rattle_vec_count, -1), _), C1 = true), C1 == true,
        catch(rattle_vec(repeat(0, ghost), _), error(domain_error(rattle_vec_count, ghost), _), C2 = true), C2 == true,
        catch(rattle_vec(repeat(0, 'n + 1'), _), error(domain_error(rattle_vec_count, _), _), C3 = true), C3 == true,
        vec_program(Code), lint_rattle_source(Code, [form(dialect)], []), allowlist_problems(Code, [])
    ->  pass(T) ;   fail_test(T, 'vec! form wrong or bad count accepted') ).

test_maraca_vec :-
    maraca_check('Rattle: vec! forms parse (maraca-pl)',
        ( vec_program(Code), parses(Code) )).

% Build a .rs program with overflow checks; Goal runs on the binary.
with_built(Code, Prefix, Bin, Goal, T) :-
    tmp_file(Prefix, Bin),
    atom_concat(Bin, '.rs', File),
    write_rattle_program(Code, File),
    process_create(path(rustc), ['--edition','2024','-C','overflow-checks=on','-o',Bin,File],
                   [process(P)]),
    process_wait(P, S),
    (   S == exit(0) -> call(Goal) ;   fail_test(T, rustc_failed(S)) ).

% run_bin(+Bin, +Args, -Status, -Stdout)
run_bin(Bin, Args, Status, Out) :-
    process_create(Bin, Args, [stdout(pipe(O)), stderr(null), process(P)]),
    read_string(O, _, Raw), close(O),
    process_wait(P, Status),
    split_string(Raw, "", " \n", [Out]).

driver_list_case("", [], 'empty argument').
driver_list_case("3,-2,5", [3,-2,5], 'mixed list').
driver_list_case(" -4, -6 ,-1", [-4,-6,-1], 'negative list with spaces').

test_driver_swi :-
    T = 'Rattle: test_sum driver build matches SWI',
    (   process_which(rustc)
    ->  sum_args_code(7, Code),
        with_built(Code, rattle_drv, Bin, driver_swi_cases(Bin, T), T)
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

driver_swi_cases(Bin, T) :-
    forall(driver_list_case(Arg, Items, Label),
        (   test_sum(Items, 7, Expected),
            run_bin(Bin, [Arg], S, Out),
            (   S == exit(0), number_string(Got, Out), Got =:= Expected
            ->  format('[PASS] ~w (~w)~n', [T, Label])
            ;   fail_test(T, mismatch(Label, S, Out, Expected))
            )
        )),
    run_bin(Bin, ["1,x"], S1, O1),
    run_bin(Bin, [], S2, O2),
    (   S1 == exit(2), O1 == "", S2 == exit(2), O2 == ""
    ->  format('[PASS] ~w (bad and missing argument exit 2)~n', [T])
    ;   fail_test(T, refusal(S1, S2))
    ).

test_driver_domain :-
    T = 'Rattle: i64 driver accepts its domain and refuses outside it',
    (   process_which(rustc)
    ->  ident_program(dialect, Code),
        with_built(Code, rattle_dom, Bin, driver_domain_cases(Bin, T), T)
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

driver_domain_cases(Bin, T) :-
    findall(Arg-S-O, ( member(Arg, ["0", "20", "21", "-1", "abc"]), run_bin(Bin, [Arg], S, O) ), Rs),
    (   Rs == ["0"-exit(0)-"0", "20"-exit(0)-"20", "21"-exit(2)-"", "-1"-exit(2)-"", "abc"-exit(2)-""]
    ->  pass(T) ;   fail_test(T, Rs) ).

test_vec_rustc :-
    T = 'Rattle: vec! forms build with rustc',
    (   process_which(rustc)
    ->  vec_program(Code),
        with_built(Code, rattle_vec, Bin,
            (   run_bin(Bin, [], S, O),
                ( S == exit(0), O == "7" -> pass(T) ; fail_test(T, S-O) ) ), T)
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

% Stage 2, S2.1: the Acc + 1, Acc - H and Acc * H accumulator steps (the .rs form
% here, the .rt form below), and dot's running-value check in the list driver.
:- dynamic sub_fold/3, mul_fold/3, rattle_shape_probe/3.
sub_fold([], Acc, Acc).
sub_fold([H|T], Acc, S) :- Acc1 is Acc - H, sub_fold(T, Acc1, S).
mul_fold([], Acc, Acc).
mul_fold([H|T], Acc, S) :- Acc1 is Acc * H, mul_fold(T, Acc1, S).

% step_pred(Step, Pred, Loop): a predicate of each new step, and the loop it gets.
step_pred(add_one, count_items, "    for _ in items {\n        acc += 1;\n    }\n").
step_pred(sub, sub_fold, "    for &item in items {\n        acc -= item;\n    }\n").
step_pred(mul, mul_fold, "    for &item in items {\n        acc *= item;\n    }\n").

step_code(Pred, Opts, Code) :-
    rattle_target:compile_predicate(Pred/3, [rattle_form(dialect)|Opts], Code).

test_steps_dialect :-
    forall(step_pred(Step, Pred, Loop),
        (   format(atom(T), 'Rattle: ~w/3 (~w step) gets its .rs form, fixed and args, lint clean', [Pred, Step]),
            format(string(Sig), "fn ~w(items: &[i64], seed: i64) -> i64 {\n    let mut acc: i64 = seed;\n", [Pred]),
            format(string(Fixed), "println!(\"{}\", ~w(&items, 7));", [Pred]),
            format(string(Driven), "println!(\"{}\", ~w(&driver_input, 7));", [Pred]),
            (   rattle_compile_pattern(Pred/3, [rattle_form(dialect)], tail_recursion, _),
                step_code(Pred, [seed(7), items([3, -2, 5])], F),
                step_code(Pred, [input(args), seed(7)], A),
                sub_string(F, _, _, _, Sig), sub_string(F, _, _, _, Loop), sub_string(F, _, _, _, Fixed),
                sub_string(A, _, _, _, Sig), sub_string(A, _, _, _, Loop), sub_string(A, _, _, _, Driven),
                sub_string(A, _, _, _, "let mut driver_total: i64 = 7;"),
                \+ sub_string(F, _, _, _, "requires"), \+ sub_string(F, _, _, _, "test_sum"),
                lint_rattle_source(F, [form(dialect)], []), allowlist_problems(F, []),
                lint_rattle_source(A, [form(dialect)], []), allowlist_problems(A, [])
            ->  pass(T) ;   fail_test(T, 'bad .rs form') )
        )).

% S2.1's plain form: each step's .rt function and specs/Lib.antt, as golden
% files. The specs define the step's prefix-fits rule: every running value
% from the seed, the seed included, fits in i64 (for *, every running product).
step_def(add_one, 'PrefixCountsFit').
step_def(sub, 'PrefixDifferencesFit').
step_def(mul, 'PrefixProductsFit').

plain_step(Pred, Code, Specs) :-
    rattle_target:compile_predicate(Pred/3, [], Code),
    rattle_specs(Pred/3, Specs).

step_golden(Pred, Rt, Antt) :-
    format(atom(RtF), 'tests/fixtures/rattle/~w.rt', [Pred]),
    format(atom(AnttF), 'tests/fixtures/rattle/~w_specs.antt', [Pred]),
    read_file_to_string(RtF, Rt, [encoding(utf8)]),
    read_file_to_string(AnttF, Antt, [encoding(utf8)]).

test_steps_plain :-
    forall(step_pred(Step, Pred, Loop),
        (   format(atom(T), 'Rattle: ~w/3 (~w step) plain form and specs match golden files, lint clean', [Pred, Step]),
            step_def(Step, Def),
            format(string(Req), "requires { specs.~w seed items.now }", [Def]),
            (   rattle_compile_pattern(Pred/3, [], tail_recursion, _),
                plain_step(Pred, Code, Specs),
                step_golden(Pred, Code, Specs),
                sub_string(Code, _, _, _, Loop), sub_string(Code, _, _, _, Req),
                sub_string(Code, _, _, _, "EXPERIMENTAL"), sub_string(Specs, _, _, _, "EXPERIMENTAL"),
                \+ sub_string(Code, _, _, _, "fn main"),
                lint_rattle_source(Code, [], []), allowlist_problems(Code, [])
            ->  pass(T) ;   fail_test(T, 'plain form or specs differ from tests/fixtures/rattle, or lint problem') )
        )).

test_maraca_steps_plain :-
    maraca_check('Rattle: plain forms and specs of the new steps parse (maraca-pl)',
        forall(step_pred(_, Pred, _),
            ( plain_step(Pred, Code, Specs), parses(Code),
              antt_syntax:antt_check_text(Specs, R),
              ( R == ok -> true ; format('  maraca-pl (~w specs): ~w~n', [Pred, R]), fail ) ))).

% The reader's fixities for the new ℤ operators are RattleIntegers.Integer's:
% +ℤ and -ℤ infixl 65, *ℤ infixl 70, application tighter than both.
test_antt_fixities :-
    maraca_check('Rattle: AnTT reader reads -ℤ and *ℤ with RattleIntegers fixities',
        ( antt_term("a -ℤ b -ℤ c", T1), T1 == bin(minus, bin(minus, n(a), n(b)), n(c)),
          antt_term("a +ℤ b *ℤ c", T2), T2 == bin(plus, n(a), bin(times, n(b), n(c))),
          antt_term("a *ℤ b -ℤ c", T3), T3 == bin(minus, bin(times, n(a), n(b)), n(c)),
          antt_term("t +ℤ pos 1", T4), T4 == bin(plus, n(t), app(n(pos), num(1))),
          antt_term("λ t _. t", T5), T5 == lam(t, lam('_', n(t))) )).

% ≤ℤ is infix 50: looser than +ℤ and *ℤ, tighter than ×.
test_antt_le_fixity :-
    maraca_check('Rattle: AnTT reader reads ≤ℤ at 50, between × and +ℤ',
        ( antt_term("pos 0 ≤ℤ n × n ≤ℤ pos 20", T1),
          T1 == bin(both, bin(le, app(n(pos), num(0)), n(n)), bin(le, n(n), app(n(pos), num(20)))),
          antt_term("a +ℤ b ≤ℤ c *ℤ d", T2),
          T2 == bin(le, bin(plus, n(a), n(b)), bin(times, n(c), n(d))) )).

% The search on each step, against the Prolog source, then pinned acceptance
% (an input whose running values all fit, and one where only a running value
% leaves i64), then mutants the search must catch.
step_source(Pred, [Items, Seed], R) :- G =.. [Pred, Items, Seed, R], call(G).

step_search(Pred, CodeEdits, SpecsEdits, Opts, Report) :-
    plain_step(Pred, Code0, Specs0),
    foldl(edit, CodeEdits, Code0, Code),
    foldl(edit, SpecsEdits, Specs0, Specs),
    append(Opts, [runs(2000), seed(1)], Opts1),
    contract_search(Code, Specs, step_source(Pred), Opts1, Report).

test_steps_contract_search :-
    forall(step_pred(Step, Pred, _),
        maraca_check_fmt('Rattle: no counter-example to the ~w/3 (~w step) contracts', [Pred, Step],
            ( step_search(Pred, [], [], [], R),
              (   R = report(stats(N, Held, Refused, Stronger), []), Held > 0
              ->  format('  ~d sampled inputs: requires held on ~d, refused ~d (~d of those the code would handle)~n',
                         [N, Held, Refused, Stronger])
              ;   format('  ~q~n', [R]), fail
              ) ))).

% pinned(Pred, Args, Verdict)
step_pinned(sub_fold, [[-1, 1], -9223372036854775808], held(ok)).
step_pinned(sub_fold, [[1, -1], -9223372036854775808], refused(panics)).
step_pinned(mul_fold, [[-2], 4611686018427387904], held(ok)).
step_pinned(mul_fold, [[2, 0], 4611686018427387904], refused(panics)).
step_pinned(count_items, [[], 9223372036854775807], held(ok)).
step_pinned(count_items, [[5], 9223372036854775807], refused(panics)).
step_pinned(count_items, [[5], 9223372036854775806], held(ok)).

test_steps_contract_pinned :-
    maraca_check('Rattle: step requires admit every running value that fits and refuse one that leaves i64',
        forall(step_pinned(Pred, Args, Want),
            (   plain_step(Pred, Code, Specs),
                classify_input(Code, Specs, step_source(Pred), Args, V),
                ( V == Want -> true ; format('  ~w ~q: expected ~q, got ~q~n', [Pred, Args, Want, V]), fail )
            ))).

step_search_finds(Pred, Label, CodeEdits, SpecsEdits, Opts, Expected) :-
    format(atom(T), 'Rattle: search finds ~w (~w/3)', [Label, Pred]),
    maraca_check(T,
        ( step_search(Pred, CodeEdits, SpecsEdits, Opts, R),
          (   R = report(_, Cexs), memberchk(Expected, Cexs) -> true
          ;   format('  expected ~q, got ~q~n', [Expected, R]), fail
          ) )).

test_steps_contract_finds :-
    step_search_finds(sub_fold, 'the overflow when the requires checks only the final value',
        [], ["Fits 64 total × PrefixDifferencesFit"-"PrefixDifferencesFit"], [],
        cex(panic_under_requires, [[1, -1], -9223372036854775808], overflow(sub))),
    step_search_finds(mul_fold, 'the overflow when the requires checks only the final product',
        [], ["Fits 64 total × PrefixProductsFit"-"PrefixProductsFit"], [],
        cex(panic_under_requires, [[-3, 0], 4611686018427387904], overflow(mul))),
    step_search_finds(count_items, 'the overflow when the requires is dropped',
        ["    requires { specs.PrefixCountsFit seed items.now }\n"-""], [], [require([ensures])],
        cex(panic_under_requires, [[0], 9223372036854775807], overflow(add))),
    step_search_finds(sub_fold, 'an ensures that adds',
        ["total -ℤ x"-"total +ℤ x"], [], [],
        cex(ensures_violated, [[1], 0], result(-1))),
    step_search_finds(mul_fold, 'an ensures that adds',
        ["total *ℤ x"-"total +ℤ x"], [], [],
        cex(ensures_violated, [[1], 0], result(0))),
    step_search_finds(mul_fold, 'a body that adds',
        ["acc *= item"-"acc += item"], [], [],
        cex(ensures_violated, [[1], 0], result(1))),
    step_search_finds(count_items, 'an ensures that counts by two',
        ["+ℤ pos 1"-"+ℤ pos 2"], [], [],
        cex(ensures_violated, [[0], 0], result(1))).

maraca_check_fmt(Fmt, Args, Goal) :- format(atom(T), Fmt, Args), maraca_check(T, Goal).

% The rewrite check on each step: T1 then T3, matched against the ensures,
% the theorems sampled, then mutants it must not pass.
step_rewrite(Pred, CodeEdits, SpecsEdits, Opts, Report) :-
    plain_step(Pred, Code0, Specs0),
    foldl(edit, CodeEdits, Code0, Code),
    foldl(edit, SpecsEdits, Specs0, Specs),
    rewrite_check(Code, Specs, Opts, Report).

step_rewrite_expect(Pred, Label, CodeEdits, SpecsEdits, Opts, Pattern) :-
    format(atom(T), 'Rattle: rewrite ~w (~w/3)', [Label, Pred]),
    maraca_check(T,
        ( step_rewrite(Pred, CodeEdits, SpecsEdits, Opts, R),
          (   subsumes_term(Pattern, R) -> true
          ;   format('  expected ~q,~n  got ~q~n', [Pattern, R]), fail
          ) )).

% step_t3(Pred, T3): the ℤ fold T3 must give.
step_t3(count_items, app(app(app(n(foldl), lam(acc, lam('_', bin(plus, n(acc), app(n(pos), num(1)))))), n(seed)), param(items))).
step_t3(sub_fold, app(app(app(n(foldl), lam(acc, lam(item, bin(minus, n(acc), n(item))))), n(seed)), param(items))).
step_t3(mul_fold, app(app(app(n(foldl), lam(acc, lam(item, bin(times, n(acc), n(item))))), n(seed)), param(items))).

test_steps_rewrite_check :-
    forall(step_t3(Pred, Want),
        (   format(atom(T), 'Rattle: rewrite of ~w/3 by T1 and T3 matches its ensures', [Pred]),
            maraca_check(T,
                ( step_rewrite(Pred, [], [], [], R),
                  R = rewrite(matched, [t1(_), t3(T3)]), T3 == Want,
                  step_golden(Pred, Rt, Sp), rewrite_check(Rt, Sp, [], rewrite(matched, _)) ))
        )).

test_steps_theorem_samples :-
    forall(step_pred(_, Pred, _),
        maraca_check_fmt('Rattle: T1 and T3 agree with the ~w/3 code on sampled inputs', [Pred],
            ( plain_step(Pred, Code, Specs),
              theorem_samples(Code, Specs, [runs(2000), seed(1)], R),
              (   R = samples(stats(N, H), []), H > 0
              ->  format('  ~d sampled inputs, requires held on ~d~n', [N, H])
              ;   format('  ~q~n', [R]), fail
              ) ))),
    % For - and *, the order of the fold shows only in where it panics: from
    % i64::MAX, [1, -1] returns left to right and overflows right to left.
    % (Acc + 1 can't tell the order, so it has no such check.)
    forall(member(Pred, [sub_fold, mul_fold]),
        maraca_check_fmt('Rattle: sampling catches T1 folding ~w/3 from the right', [Pred],
            ( plain_step(Pred, Code, Specs),
              theorem_samples(Code, Specs, [mutate(t1_right_fold)], R),
              R = samples(_, Ms),
              memberchk(mismatch(t1, _, code(_, fold(_))), Ms) ))),
    forall(step_pred(_, Pred, _),
        maraca_check_fmt('Rattle: sampling catches T3 used without its requires (~w/3)', [Pred],
            ( plain_step(Pred, Code, Specs),
              theorem_samples(Code, Specs, [mutate(t3_ignore_requires)], R),
              R = samples(_, Ms),
              memberchk(mismatch(t3, _, code(panic(_), z(_))), Ms) ))).

test_steps_rewrite_mutants :-
    % A requires that checks only the final value: T3 doesn't apply.
    step_rewrite_expect(sub_fold, 'T3 does not apply when the requires checks only the final value',
        [], ["Fits 64 total × PrefixDifferencesFit"-"PrefixDifferencesFit"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    step_rewrite_expect(mul_fold, 'T3 does not apply when the requires checks only the final product',
        [], ["Fits 64 total × PrefixProductsFit"-"PrefixProductsFit"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    % A prefix rule for another step: sums are not products.
    step_rewrite_expect(mul_fold, 'T3 does not apply when the requires bounds running sums',
        [], ["PrefixProductsFit (total *ℤ x)"-"PrefixProductsFit (total +ℤ x)"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    step_rewrite_expect(mul_fold, 'T3 does not apply to a body that adds',
        ["acc *= item"-"acc += item"], [], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    step_rewrite_expect(count_items, 'T3 does not apply when the rule counts by two',
        [], ["PrefixCountsFit (total +ℤ pos 1)"-"PrefixCountsFit (total +ℤ pos 2)"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    step_rewrite_expect(count_items, 'T3 does not apply when the rule names the item it ignores',
        [], ["PrefixCountsFit total (_ ∷ rest)"-"PrefixCountsFit total (x ∷ rest)"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    % Swapped operands: H - Acc is a step the checker reads, but not the rule's.
    step_rewrite_expect(sub_fold, 'T3 does not apply when the body swaps the operands',
        ["acc -= item"-"acc = item - acc"], [], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    step_rewrite_expect(sub_fold, 'does not match an ensures that adds',
        ["total -ℤ x"-"total +ℤ x"], [], [],
        rewrite(not_shown(no_match(_, _)), [t1(_), t3(_)])),
    step_rewrite_expect(mul_fold, 'does not match an ensures with the operands swapped',
        ["total *ℤ x"-"x *ℤ total"], [], [],
        rewrite(not_shown(no_match(_, _)), [t1(_), t3(_)])),
    % A bare 1 is a natural number in AnTT, not the ℤ literal pos 1. The
    % search can't tell them apart (both evaluate to 1); the rewrite can.
    step_rewrite_expect(count_items, 'does not match an ensures with the bare literal 1',
        ["+ℤ pos 1"-"+ℤ 1"], [], [],
        rewrite(not_shown(no_match(_, _)), [t1(_), t3(_)])),
    maraca_check('Rattle: search passes the bare literal 1 that the rewrite check refuses (count_items/3)',
        ( step_search(count_items, ["+ℤ pos 1"-"+ℤ 1"], [], [], R0), R0 = report(_, []) )),
    % Imports of the step's operator, and of pos.
    step_rewrite_expect(sub_fold, 'T3 is unknown when the -ℤ import is missing',
        [], ["use ℤ, ◌-ℤ◌"-"use ℤ"], [],
        rewrite(not_shown(unknown(t3, [operators_resolved])), [t1(_)])),
    step_rewrite_expect(mul_fold, 'T3 does not apply when *ℤ comes from another module',
        [], ["from RattleIntegers.Integer use ℤ, ◌*ℤ◌"-"from RattleIntegers.Integer use ℤ\nfrom Other.Integer use ◌*ℤ◌"], [],
        rewrite(not_shown(does_not_apply(t3, [operators_resolved])), [t1(_)])),
    step_rewrite_expect(count_items, 'T3 is unknown when the pos import is missing',
        [], ["use ℤ, pos, ◌+ℤ◌"-"use ℤ, ◌+ℤ◌"], [],
        rewrite(not_shown(unknown(t3, [operators_resolved])), [t1(_)])),
    % dot's review of f7d5e92: a pattern binder named pos hides the imported
    % pos, so `pos +ℤ pos 1` would only look like the rule; and one named like
    % the definition stands in for its unqualified self-call.
    step_rewrite_expect(count_items, 'T3 does not apply when a rule binder is named pos',
        [], ["PrefixCountsFit total (_ ∷ rest) = Fits 64 total × PrefixCountsFit (total +ℤ pos 1) rest"-
             "PrefixCountsFit pos (_ ∷ rest) = Fits 64 pos × PrefixCountsFit (pos +ℤ pos 1) rest"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    step_rewrite_expect(sub_fold, 'T3 does not apply when a rule binder is named like the definition',
        [], ["PrefixDifferencesFit total (x ∷ rest) = Fits 64 total × PrefixDifferencesFit (total -ℤ x) rest"-
             "PrefixDifferencesFit total (x ∷ PrefixDifferencesFit) = Fits 64 total × PrefixDifferencesFit (total -ℤ x) PrefixDifferencesFit"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    % A parameter named pos hides the prelude's pos in the ensures.
    step_rewrite_expect(count_items, 'does not compare when a parameter hides pos',
        ["seed: i64"-"pos: i64", "= seed;"-"= pos;", "PrefixCountsFit seed"-"PrefixCountsFit pos",
         ") seed items.now }"-") pos items.now }"], [], [],
        rewrite(not_shown(does_not_apply(compare, [prelude_names_unshadowed])), [t1(_), t3(_)])),
    % The reader refuses an item pattern it can't read, rather than guess.
    step_rewrite_expect(count_items, 'is outside the fragment for a body that reads `_`',
        ["acc += 1"-"acc += _"], [], [],
        not_in_fragment(_)).

% Assert Clauses as rattle_shape_probe/3, try its .rs form, then remove them.
probe_shape(Clauses, Result) :-
    retractall(rattle_shape_probe(_, _, _)),
    forall(member(C, Clauses), assertz(C)),
    call_cleanup(
        catch(( rattle_target:compile_predicate(rattle_shape_probe/3, [rattle_form(dialect)], _), Result = emitted ),
              error(domain_error(rattle_supported_predicate, rattle_shape_probe/3), _), Result = refused),
        retractall(rattle_shape_probe(_, _, _))).

probe_rec(StepGoal-Acc-H-Acc1, Clauses) :-
    Clauses = [ (rattle_shape_probe([], A, A) :- true),
                (rattle_shape_probe([H|T], Acc, S) :- StepGoal, rattle_shape_probe(T, Acc1, S)) ].

% Any step of + - * over Acc, H and integer literals (G1), and no other. The
% accepted shapes are tried the same way,
% so a refusal below isn't the probe failing for another reason. SWI stores
% `A1 is 1 + Acc` as `A1 is Acc + 1` (clause/2 reads it back so), so 1 + Acc is
% the same clause and is accepted; the target cannot tell the two apart.
test_step_shapes :-
    T = 'Rattle: accumulator steps of + - * over Acc, H and integers accepted, no others',
    findall(Label-R,
        (   member(Label-Spec, [
                'Acc + 1'-((A1 is Acc + 1)-Acc-_-A1),
                'Acc - H'-((B1 is Bcc - Bh)-Bcc-Bh-B1),
                'Acc * H'-((C1 is Ccc * Ch)-Ccc-Ch-C1),
                'H - Acc'-((D1 is Dh - Dcc)-Dcc-Dh-D1),
                'H * Acc'-((E1 is Eh * Ecc)-Ecc-Eh-E1),
                '1 + Acc'-((F1 is 1 + Fcc)-Fcc-_-F1),
                'Acc + 2'-((G1 is Gcc + 2)-Gcc-_-G1),
                'Acc - 1'-((I1 is Icc - 1)-Icc-_-I1),
                'Acc * Acc'-((J1 is Jcc * Jcc)-Jcc-_-J1),
                'Acc + 1.0'-((K1 is Kcc + 1.0)-Kcc-_-K1),
                'H * H'-((L1 is Lh * Lh)-_-Lh-L1),
                'Acc // H'-((M1 is Mcc // Mh)-Mcc-Mh-M1),
                '-Acc + H'-((N1 is -Ncc + Nh)-Ncc-Nh-N1),
                'Acc + X'-((O1 is Occ + _)-Occ-_-O1),
                'Acc * 2 + 0.5'-((P1 is Pcc * 2 + 0.5)-Pcc-_-P1),
                'H'-((Q1 is Qh)-_-Qh-Q1)]),
            probe_rec(Spec, Clauses),
            probe_shape(Clauses, R)
        ),
        Rs),
    Want = ['Acc + 1'-emitted, 'Acc - H'-emitted, 'Acc * H'-emitted,
            'H - Acc'-emitted, 'H * Acc'-emitted, '1 + Acc'-emitted, 'Acc + 2'-emitted,
            'Acc - 1'-emitted, 'Acc * Acc'-emitted, 'Acc + 1.0'-refused, 'H * H'-emitted,
            'Acc // H'-refused, '-Acc + H'-refused, 'Acc + X'-refused, 'Acc * 2 + 0.5'-refused,
            'H'-refused],
    (   Rs == Want ->  pass(T) ;   fail_test(T, Rs) ),
    T2 = 'Rattle: Acc - H with a base case that drops the accumulator refused',
    probe_shape([ (rattle_shape_probe([], _, 0) :- true),
                  (rattle_shape_probe([H|Tl], Acc0, S) :- Acc1 is Acc0 - H, rattle_shape_probe(Tl, Acc1, S)) ], R2),
    (   R2 == refused -> pass(T2) ;   fail_test(T2, R2) ).

test_maraca_steps :-
    maraca_check('Rattle: .rs forms of the new steps parse (maraca-pl)',
        forall(step_pred(_, Pred, _),
            ( step_code(Pred, [seed(7), items([3, -2, 5])], F), parses(F),
              step_code(Pred, [input(args), seed(7)], A), parses(A) ))).

% Fixed-input builds against SWI, per step.
step_case(7, [], 'empty list with seed').
step_case(7, [3, -2, 5], 'mixed list with seed').
step_case(-3, [-4, 6, -1], 'negative seed').

test_steps_swi :-
    T = 'Rattle: new steps build with rustc and match SWI (fixed main and driver)',
    (   process_which(rustc)
    ->  forall(step_pred(_, Pred, _),
            (   forall(step_case(Seed, Items, Label),
                    (   step_code(Pred, [seed(Seed), items(Items)], Code),
                        G =.. [Pred, Items, Seed, Expected], call(G),
                        with_built(Code, rattle_step, Bin,
                            (   run_bin(Bin, [], S, O),
                                (   S == exit(0), number_string(Got, O), Got =:= Expected
                                ->  format('[PASS] ~w (~w, fixed, ~w)~n', [T, Pred, Label])
                                ;   fail_test(T, mismatch(Pred, Label, S, O, Expected)) ) ), T) )),
                step_code(Pred, [input(args), seed(7)], Args),
                with_built(Args, rattle_stepd, BinD,
                    forall(driver_list_case(Arg, Items, Label),
                        (   G =.. [Pred, Items, 7, Expected], call(G),
                            run_bin(BinD, [Arg], S, O),
                            (   S == exit(0), number_string(Got, O), Got =:= Expected
                            ->  format('[PASS] ~w (~w, driver, ~w)~n', [T, Pred, Label])
                            ;   fail_test(T, mismatch(Pred, Label, S, O, Expected)) ) )), T) ))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

% dot's check: before the call, the driver refuses (exit 2) a list whose running
% values from the seed leave i64, even when the last value fits. Built with
% overflow checks and optimized without them: the check must not depend on them.
% driver_totals_case(Pred, Seed, Arg, Expect), Expect = ok(Value) | refused
driver_totals_case(test_sum, 9223372036854775807, "-1,1", ok(9223372036854775807)).
driver_totals_case(test_sum, 9223372036854775807, "1,-1", refused).
driver_totals_case(sub_fold, -9223372036854775808, "-1,1", ok(-9223372036854775808)).
driver_totals_case(sub_fold, -9223372036854775808, "1,-1", refused).
driver_totals_case(mul_fold, 4611686018427387904, "-2", ok(-9223372036854775808)).
driver_totals_case(mul_fold, 4611686018427387904, "2,0", refused).
driver_totals_case(count_items, 9223372036854775807, "", ok(9223372036854775807)).
driver_totals_case(count_items, 9223372036854775807, "5", refused).
driver_totals_case(count_items, 9223372036854775806, "5", ok(9223372036854775807)).

test_driver_totals :-
    T = 'Rattle: driver refuses running values that leave i64 (overflow checks on and -O)',
    (   process_which(rustc)
    ->  forall(( driver_totals_case(Pred, Seed, Arg, Expect),
                 member(Flags, [['-C', 'overflow-checks=on'], ['-O', '-C', 'overflow-checks=off']]) ),
            (   rattle_target:compile_predicate(Pred/3, [rattle_form(dialect), input(args), seed(Seed)], Code),
                with_built_flags(Code, rattle_tot, Flags, Bin,
                    (   run_bin(Bin, [Arg], S, O),
                        (   Expect = ok(V), S == exit(0), number_string(Got, O), Got =:= V
                        ->  true
                        ;   Expect == refused, S == exit(2), O == ""
                        ),
                        format('[PASS] ~w (~w ~w [~w] ~w)~n', [T, Pred, Seed, Arg, Flags])
                    ->  true
                    ;   fail_test(T, case(Pred, Seed, Arg, Flags, Expect))
                    ), T)
            ))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

test_fixed_totals_refused :-
    T = 'Rattle: fixed main refuses a seed, item or running value outside i64 at generation',
    (   step_code(test_sum, [seed(9223372036854775807), items([-1, 1])], _),
        catch(step_code(test_sum, [seed(9223372036854775807), items([1, -1])], _),
              error(domain_error(rattle_i64_running_values, _), _), C1 = true), C1 == true,
        catch(step_code(mul_fold, [seed(4611686018427387904), items([2, 0])], _),
              error(domain_error(rattle_i64_running_values, _), _), C2 = true), C2 == true,
        catch(step_code(count_items, [seed(9223372036854775808), input(args)], _),
              error(domain_error(rattle_seed, _), _), C3 = true), C3 == true,
        % dot's review of #4537: an item outside i64 is refused even when the
        % running values fit (a product of 0) or the fold ignores it (Acc + 1).
        catch(step_code(mul_fold, [seed(0), items([9223372036854775808])], _),
              error(domain_error(rattle_i64_item, 9223372036854775808), _), C4 = true), C4 == true,
        catch(step_code(count_items, [seed(0), items([3, -9223372036854775809])], _),
              error(domain_error(rattle_i64_item, -9223372036854775809), _), C5 = true), C5 == true,
        step_code(count_items, [seed(0), items([9223372036854775807, -9223372036854775808])], _)
    ->  pass(T) ;   fail_test(T, 'out-of-range seed, item or running value accepted') ).

test_driver_totals_spec :-
    T = 'Rattle: driver totals check refuses an unknown step and an out-of-range seed',
    (   catch(rattle_driver_main(dialect, i64_list_totals(div, 0), "f(&driver_input)", _),
              error(domain_error(rattle_fold_step, div), _), C1 = true), C1 == true,
        catch(rattle_driver_main(dialect, i64_list_totals(_, 0), "f(&driver_input)", _),
              error(domain_error(rattle_fold_step, _), _), C2 = true), C2 == true,
        catch(rattle_driver_main(dialect, i64_list_totals(add, -9223372036854775809), "f(&driver_input)", _),
              error(domain_error(rattle_seed, _), _), C3 = true), C3 == true,
        rattle_driver_main(plain, i64_list_totals(mul, 3), "f(&driver_input)", P),
        sub_string(P, _, _, _, "#[unconfined]\nfn main()"),
        sub_string(P, _, _, _, "driver_total.checked_mul(value)"),
        lint_rattle_source(P, []), allowlist_problems(P, [])
    ->  pass(T) ;   fail_test(T, 'bad totals spec accepted, or plain driver wrong') ).

with_built_flags(Code, Prefix, Flags, Bin, Goal, T) :-
    tmp_file(Prefix, Bin),
    atom_concat(Bin, '.rs', File),
    write_rattle_program(Code, File),
    append(['--edition', '2024'|Flags], ['-o', Bin, File], Argv),
    process_create(path(rustc), Argv, [process(P)]),
    process_wait(P, S),
    (   S == exit(0) -> call(Goal) ;   fail_test(T, rustc_failed(S)) ).

% Stage 2, S2.2: factorial/2, linear recursion on a number, emitted as a loop
% over 1..=n: the .rs form with the domain 0..20 checked by main, and the .rt
% form with the domain as its requires (below).
fact_code(Opts, Code) :-
    rattle_target:compile_predicate(factorial/2, [rattle_form(dialect)|Opts], Code).

test_factorial_max :-
    T = 'Rattle: 20 is the largest n whose n! fits in an i64',
    rattle_target:rattle_factorial_max(Max),
    (   Max == 20, factorial(20, F20), F20 =< 9223372036854775807,
        factorial(21, F21), F21 > 9223372036854775807
    ->  pass(T) ;   fail_test(T, Max) ).

test_factorial_golden :-
    T = 'Rattle: factorial/2 dialect form with input(args) matches golden file',
    fact_code([input(args)], Code),
    read_file_to_string('tests/fixtures/rattle/factorial_args.rs', Golden, [encoding(utf8)]),
    (   Code == Golden -> pass(T) ;   fail_test(T, 'differs from tests/fixtures/rattle/factorial_args.rs') ).

test_factorial_dialect :-
    T = 'Rattle: factorial/2 gets its .rs form through the linear recursion hook, fixed and args, lint clean',
    (   rattle_compile_pattern(factorial/2, [rattle_form(dialect)], linear_recursion, _),
        fact_code([n(5)], F),
        fact_code([], F0),
        fact_code([input(args)], A),
        Loop = "fn factorial(n: i64) -> i64 {\n    let mut acc: i64 = 1;\n    for i in 1..=n {\n        acc *= i;\n    }\n    acc\n}\n",
        sub_string(F, _, _, _, Loop), sub_string(A, _, _, _, Loop),
        sub_string(F, _, _, _, "println!(\"{}\", factorial(5));"),
        sub_string(F0, _, _, _, "println!(\"{}\", factorial(0));"),
        sub_string(A, _, _, _, "if driver_input < 0 || driver_input > 20 {"),
        sub_string(A, _, _, _, "println!(\"{}\", factorial(driver_input));"),
        \+ sub_string(F, _, _, _, "requires"), \+ sub_string(A, _, _, _, "#[unconfined]"),
        lint_rattle_source(F, [form(dialect)], []), allowlist_problems(F, []),
        lint_rattle_source(A, [form(dialect)], []), allowlist_problems(A, [])
    ->  pass(T) ;   fail_test(T, 'bad .rs form') ).

% S2.2's plain form: the library function with its contract, and the specs
% that define FactorialSpec, as golden files.
fact_plain(Code, Specs) :-
    rattle_target:compile_predicate(factorial/2, [], Code),
    rattle_specs(factorial/2, Specs).

test_factorial_plain :-
    T = 'Rattle: factorial/2 plain form and specs match golden files, lint clean',
    (   rattle_compile_pattern(factorial/2, [], linear_recursion, _),
        fact_plain(Code, Specs),
        read_file_to_string('tests/fixtures/rattle/factorial.rt', GoldenRt, [encoding(utf8)]),
        read_file_to_string('tests/fixtures/rattle/factorial_specs.antt', GoldenAntt, [encoding(utf8)]),
        Code == GoldenRt, Specs == GoldenAntt,
        sub_string(Code, _, _, _, "requires { pos 0 ≤ℤ n × n ≤ℤ pos 20 }"),
        sub_string(Code, _, _, _, "ensures { result ≡ specs.FactorialSpec n }"),
        sub_string(Code, _, _, _, "    for i in 1..=n {\n        acc *= i;\n    }\n"),
        sub_string(Code, _, _, _, "EXPERIMENTAL"), sub_string(Specs, _, _, _, "EXPERIMENTAL"),
        \+ sub_string(Code, _, _, _, "fn main"),
        rattle_target:compile_predicate(factorial/2, [rattle_form(plain), input(args)], Code),
        lint_rattle_source(Code, [], []), allowlist_problems(Code, [])
    ->  pass(T) ;   fail_test(T, 'plain form or specs differ from tests/fixtures/rattle, or lint problem') ).

test_maraca_factorial_plain :-
    maraca_check('Rattle: factorial/2 plain form and specs parse (maraca-pl)',
        ( fact_plain(Code, Specs), parses(Code),
          antt_syntax:antt_check_text(Specs, R),
          ( R == ok -> true ; format('  maraca-pl (factorial specs): ~w~n', [R]), fail ) )).

% The search on the factorial contract, against the Prolog source.
fact_source([N], R) :- factorial(N, R).
% A source that differs at n = 3 only, so the search must compare with it.
fact_source_off([N], R) :- factorial(N, R0), ( N =:= 3 -> R is R0 + 1 ; R = R0 ).

fact_search(CodeEdits, SpecsEdits, Opts, Report) :-
    fact_search(fact_source, CodeEdits, SpecsEdits, Opts, Report).
fact_search(Source, CodeEdits, SpecsEdits, Opts, Report) :-
    fact_plain(Code0, Specs0),
    foldl(edit, CodeEdits, Code0, Code),
    foldl(edit, SpecsEdits, Specs0, Specs),
    append(Opts, [runs(2000), seed(1)], Opts1),
    contract_search(Code, Specs, Source, Opts1, Report).

fact_classify(CodeEdits, SpecsEdits, Args, Verdict) :-
    fact_plain(Code0, Specs0),
    foldl(edit, CodeEdits, Code0, Code),
    foldl(edit, SpecsEdits, Specs0, Specs),
    classify_input(Code, Specs, fact_source, Args, Verdict).

test_factorial_contract_search :-
    maraca_check('Rattle: no counter-example to the factorial/2 contracts',
        ( fact_search([], [], [], R),
          (   R = report(stats(N, Held, Refused, Stronger), []), Held > 0
          ->  format('  ~d sampled inputs: requires held on ~d, refused ~d (~d of those the code would handle)~n',
                     [N, Held, Refused, Stronger])
          ;   format('  ~q~n', [R]), fail
          ) )).

% Pinned acceptance at both ends of the domain, and the refusals just outside
% it: 21 overflows; a negative n returns 1 where the Prolog fails, so the
% requires is stronger than the code needs there (a note, not an error).
fact_pinned([N], held(ok)) :- between(0, 20, N).
fact_pinned([21], refused(panics)).
fact_pinned([-1], refused(stronger)).
fact_pinned([9223372036854775807], refused(panics)).
fact_pinned([-9223372036854775808], refused(stronger)).

test_factorial_contract_pinned :-
    maraca_check('Rattle: factorial requires admits every n in 0..20 and refuses 21 and -1',
        forall(fact_pinned(Args, Want),
            (   fact_classify([], [], Args, V),
                ( V == Want -> true ; format('  ~q: expected ~q, got ~q~n', [Args, Want, V]), fail )
            ))).

fact_search_finds(Label, CodeEdits, SpecsEdits, Opts, Expected) :-
    fact_search_finds(Label, fact_source, CodeEdits, SpecsEdits, Opts, Expected).
fact_search_finds(Label, Source, CodeEdits, SpecsEdits, Opts, Expected) :-
    format(atom(T), 'Rattle: search finds ~w (factorial/2)', [Label]),
    maraca_check(T,
        ( fact_search(Source, CodeEdits, SpecsEdits, Opts, R),
          (   R = report(_, Cexs), memberchk(Expected, Cexs) -> true
          ;   format('  expected ~q, got ~q~n', [Expected, R]), fail
          ) )).

% Rule 5's mutants: a requires that checks too little, a dropped requires, an
% ensures that differs from the source, and a wrong body; then a source that
% differs, so the comparison with the Prolog is live.
test_factorial_contract_finds :-
    fact_search_finds('the overflow when the requires admits 21',
        ["pos 20"-"pos 21"], [], [],
        cex(panic_under_requires, [21], overflow(mul))),
    fact_search_finds('the negative n when the requires has no lower bound',
        ["pos 0 ≤ℤ n × "-""], [], [],
        cex(ensures_violated, [-1], result(1))),
    fact_search_finds('the overflow when the requires is dropped',
        ["    requires { pos 0 ≤ℤ n × n ≤ℤ pos 20 }\n"-""], [], [require([ensures])],
        cex(panic_under_requires, [31], overflow(mul))),
    fact_search_finds('a spec that multiplies by k, not suc k',
        [], ["pos (suc k) *ℤ"-"pos k *ℤ"], [],
        cex(ensures_violated, [1], result(1))),
    fact_search_finds('a spec with the base value 0',
        [], ["FactorialNat zero = pos 1"-"FactorialNat zero = pos 0"], [],
        cex(ensures_violated, [0], result(1))),
    fact_search_finds('a body that adds',
        ["acc *= i"-"acc += i"], [], [],
        cex(ensures_violated, [1], result(2))),
    fact_search_finds('a loop from 0',
        ["1..=n"-"0..=n"], [], [],
        cex(ensures_violated, [0], result(0))),
    fact_search_finds('a result that differs from the Prolog source', fact_source_off,
        [], [], [],
        cex(source_mismatch, [3], result(6, source(7)))).

% The search samples behaviour, so a body that computes the same function
% passes: 2..=n skips only the factor 1.
test_factorial_contract_same_function :-
    maraca_check('Rattle: search passes a loop from 2, which computes the same function (factorial/2)',
        ( fact_search(["1..=n"-"2..=n"], [], [], R), R = report(_, []) )).

% A loop that runs past its fuel is inconclusive, not a counter-example (dot's
% review of 42c13cc): under the requires it stops the search, so it can't
% count as a pass either; outside it the input is refused. A contract that
% needs too many definition steps stops the search too.
test_factorial_contract_fuel :-
    maraca_check('Rattle: search stops on a loop or a spec past its fuel, rather than pass or fail it',
        ( fact_classify(["pos 20"-"pos 100000", "acc *= i"-"acc = i"], [], [2000], V1),
          V1 == not_in_fragment(loop_out_of_fuel),
          fact_search([" × n ≤ℤ pos 20"-"", "acc *= i"-"acc = i"], [], [], R1),
          R1 == not_in_fragment(loop_out_of_fuel),
          fact_classify(["pos 20"-"pos 100000", "acc *= i"-"acc = i"], [], [2000000], V2),
          V2 == refused(no_result),
          fact_classify(["pos 20"-"pos 100000", "1..=n"-"1..=1"], [], [20000], V3),
          V3 == not_in_fragment(contract_out_of_fuel) )).

% Code, contracts and specs outside the fragment are refused, never passed.
test_factorial_contract_refuses :-
    maraca_check('Rattle: search refuses factorial code, contracts and specs outside its fragment',
        ( fact_search(["for i in"-"for &i in"], [], [], R1),
          R1 == not_in_fragment(for_pattern(ref_over_range(i))),
          fact_search(["1..=n"-"1..n"], [], [], R2),
          R2 = not_in_fragment(_),
          fact_search(["pos 0 ≤ℤ n × n ≤ℤ pos 20"-"pos 0 ≤ℤ n ≤ℤ pos 20"], [], [], R3),
          R3 == not_in_fragment(non_associative('≤ℤ')),
          fact_search(["result ≡ specs"-"result ≡ suc specs"], [], [], R4),
          R4 == not_in_fragment(not_in_prelude(suc)),
          fact_search([], ["use suc, zero, ℕ"-"use suc, ℕ"], [], R5),
          R5 == not_in_fragment(not_imported(zero)),
          fact_search([], ["use negsuc, pos"-"use pos"], [], R6),
          R6 == not_in_fragment(not_imported(negsuc)),
          % (suc zero) is a pattern since S2.4; a pos under suc is not.
          fact_search([], ["FactorialNat (suc k)"-"FactorialNat (suc (pos k))"], [], R7),
          R7 == not_in_fragment(specs_equation('FactorialNat')),
          % dot's review of 42c13cc: a constructor imported from two modules is
          % ambiguous, so the import that resolves it is checked like any other.
          fact_search([], ["use negsuc, pos"-"use suc, negsuc, pos"], [], R9),
          R9 == not_in_fragment(ambiguous_import(suc)) )),
    maraca_check('Rattle: search refuses a slice loop that binds the item without &',
        ( search_mutant("for &item in items {"-"for item in items {", none, R8),
          R8 == not_in_fragment(for_pattern(bind_over_slice(item))) )).

% The rewrite check (R1) covers accumulator folds only, so it claims nothing
% for factorial's loop; its contract rests on the search alone.
test_factorial_rewrite_claims_nothing :-
    maraca_check('Rattle: rewrite check claims nothing for factorial/2',
        ( fact_plain(Code, Specs), rewrite_check(Code, Specs, [], R),
          R = rewrite(not_shown(_), []) )).

test_factorial_fixed_refused :-
    T = 'Rattle: fixed factorial main refuses n outside 0..20 and an unknown input at generation',
    (   fact_code([n(20)], _),
        catch(fact_code([n(21)], _), error(domain_error(rattle_factorial_n, 21), _), C1 = true), C1 == true,
        catch(fact_code([n(-1)], _), error(domain_error(rattle_factorial_n, -1), _), C2 = true), C2 == true,
        catch(fact_code([n(five)], _), error(type_error(integer, five), _), C3 = true), C3 == true,
        catch(fact_code([input(stdin)], _), error(domain_error(rattle_input, stdin), _), C4 = true), C4 == true
    ->  pass(T) ;   fail_test(T, 'out-of-domain n or unknown input accepted') ).

% Assert Clauses as rattle_fact_probe/2, try its .rs form, its .rt form and its
% specs, then remove them. Result is emitted or refused when all three agree,
% else mixed(Rs).
:- dynamic rattle_fact_probe/2.
probe_fact(Clauses, Result) :-
    retractall(rattle_fact_probe(_, _)),
    forall(member(C, Clauses), assertz(C)),
    call_cleanup(
        findall(R,
            (   member(G, [rattle_target:compile_predicate(rattle_fact_probe/2, [rattle_form(dialect)], _),
                           rattle_target:compile_predicate(rattle_fact_probe/2, [], _),
                           rattle_specs(rattle_fact_probe/2, _)]),
                catch(( G, R = emitted ),
                      error(domain_error(rattle_supported_predicate, rattle_fact_probe/2), _), R = refused)
            ),
            Rs),
        retractall(rattle_fact_probe(_, _))),
    (   Rs = [R0, R0, R0] -> Result = R0 ; Result = mixed(Rs) ).

fact_rec(Body, N, F, (rattle_fact_probe(N, F) :- Body)).
fact_base((rattle_fact_probe(0, 1) :- true)).

% factorial/2 only in its exact shape. The accepted shapes go through the same
% probe, so a refusal below isn't the probe failing for another reason.
test_factorial_shapes :-
    T = 'Rattle: factorial/2 accepted only in its exact shape, in both forms and its specs',
    fact_base(B),
    findall(Label-R,
        (   member(Label-Clauses, [
                'canonical'-[B, (rattle_fact_probe(N, F) :- N > 0, N1 is N - 1, rattle_fact_probe(N1, F1), F is N * F1)],
                'F1 * N'-[B, (rattle_fact_probe(Na, Fa) :- Na > 0, Na1 is Na - 1, rattle_fact_probe(Na1, Fa1), Fa is Fa1 * Na)],
                'N + -1'-[B, (rattle_fact_probe(Nb, Fb) :- Nb > 0, Nb1 is Nb + -1, rattle_fact_probe(Nb1, Fb1), Fb is Nb * Fb1)],
                'base p(0, 2)'-[(rattle_fact_probe(0, 2) :- true),
                    (rattle_fact_probe(Nc, Fc) :- Nc > 0, Nc1 is Nc - 1, rattle_fact_probe(Nc1, Fc1), Fc is Nc * Fc1)],
                'base p(1, 1)'-[(rattle_fact_probe(1, 1) :- true),
                    (rattle_fact_probe(Nd, Fd) :- Nd > 1, Nd1 is Nd - 1, rattle_fact_probe(Nd1, Fd1), Fd is Nd * Fd1)],
                'base p(0, 1.0)'-[(rattle_fact_probe(0, 1.0) :- true),
                    (rattle_fact_probe(Ne, Fe) :- Ne > 0, Ne1 is Ne - 1, rattle_fact_probe(Ne1, Fe1), Fe is Ne * Fe1)],
                'two base clauses'-[B, (rattle_fact_probe(1, 1) :- true),
                    (rattle_fact_probe(Nf, Ff) :- Nf > 0, Nf1 is Nf - 1, rattle_fact_probe(Nf1, Ff1), Ff is Nf * Ff1)],
                'guard N >= 0'-[B, (rattle_fact_probe(Ng, Fg) :- Ng >= 0, Ng1 is Ng - 1, rattle_fact_probe(Ng1, Fg1), Fg is Ng * Fg1)],
                'guard N > 1'-[B, (rattle_fact_probe(Nh, Fh) :- Nh > 1, Nh1 is Nh - 1, rattle_fact_probe(Nh1, Fh1), Fh is Nh * Fh1)],
                'no guard'-[B, (rattle_fact_probe(Ni, Fi) :- Ni1 is Ni - 1, rattle_fact_probe(Ni1, Fi1), Fi is Ni * Fi1)],
                'N - 2'-[B, (rattle_fact_probe(Nj, Fj) :- Nj > 0, Nj1 is Nj - 2, rattle_fact_probe(Nj1, Fj1), Fj is Nj * Fj1)],
                'N + F1'-[B, (rattle_fact_probe(Nk, Fk) :- Nk > 0, Nk1 is Nk - 1, rattle_fact_probe(Nk1, Fk1), Fk is Nk + Fk1)],
                'N * N1'-[B, (rattle_fact_probe(Nl, Fl) :- Nl > 0, Nl1 is Nl - 1, rattle_fact_probe(Nl1, _), Fl is Nl * Nl1)],
                'F1 * F1'-[B, (rattle_fact_probe(Nm, Fm) :- Nm > 0, Nm1 is Nm - 1, rattle_fact_probe(Nm1, Fm1), Fm is Fm1 * Fm1)],
                'extra goal'-[B, (rattle_fact_probe(Nn, Fn) :- Nn > 0, Nn < 100, Nn1 is Nn - 1, rattle_fact_probe(Nn1, Fn1), Fn is Nn * Fn1)],
                'combine before call'-[B, (rattle_fact_probe(No, Fo) :- No > 0, No1 is No - 1, Fo is No * Fo1, rattle_fact_probe(No1, Fo1))],
                'call on N'-[B, (rattle_fact_probe(Np, Fp) :- Np > 0, _ is Np - 1, rattle_fact_probe(Np, Fp1), Fp is Np * Fp1)]]),
            probe_fact(Clauses, R)
        ),
        Rs),
    Want = ['canonical'-emitted, 'F1 * N'-emitted, 'N + -1'-emitted,
            'base p(0, 2)'-refused, 'base p(1, 1)'-refused, 'base p(0, 1.0)'-refused,
            'two base clauses'-refused, 'guard N >= 0'-refused, 'guard N > 1'-refused,
            'no guard'-refused, 'N - 2'-refused, 'N + F1'-refused, 'N * N1'-refused,
            'F1 * F1'-refused, 'extra goal'-refused, 'combine before call'-refused,
            'call on N'-refused],
    (   Rs == Want ->  pass(T) ;   fail_test(T, Rs) ).

% A renamed factorial shape gets its own name; a Rattle reserved word gets a
% trailing _, and a name main uses is refused.
with_fact_shape(Name, Goal) :-
    H1 =.. [Name, 0, 1],
    H2 =.. [Name, N, F], C2 =.. [Name, N1, F1],
    assertz(H1), assertz((H2 :- N > 0, N1 is N - 1, C2, F is N * F1)),
    functor(G, Name, 2),
    call_cleanup(Goal, retractall(G)).

test_factorial_renamed :-
    T = 'Rattle: a renamed factorial shape gets its own name; ghost is mapped, driver_input refused',
    (   with_fact_shape(fact_alias, fact_alias_code(Alias)),
        sub_string(Alias, _, _, _, "fn fact_alias(n: i64) -> i64 {"),
        sub_string(Alias, _, _, _, "println!(\"{}\", fact_alias(driver_input));"),
        \+ sub_string(Alias, _, _, _, "factorial("),
        with_fact_shape(ghost, rattle_target:compile_predicate(ghost/2, [rattle_form(dialect), n(3)], Ghost)),
        sub_string(Ghost, _, _, _, "fn ghost_(n: i64) -> i64 {"),
        sub_string(Ghost, _, _, _, "println!(\"{}\", ghost_(3));"),
        with_fact_shape(driver_input,
            catch(( rattle_target:compile_predicate(driver_input/2, [rattle_form(dialect)], _), R = emitted ),
                  error(domain_error(rattle_predicate_name, driver_input), _), R = refused)),
        R == refused
    ->  pass(T) ;   fail_test(T, 'renamed factorial code wrong') ).

fact_alias_code(Code) :-
    rattle_target:compile_predicate(fact_alias/2, [rattle_form(dialect), input(args)], Code).

test_maraca_factorial :-
    maraca_check('Rattle: factorial/2 .rs forms parse (maraca-pl)',
        ( fact_code([n(5)], F), parses(F), fact_code([input(args)], A), parses(A) )).

% The driver build against SWI on the whole domain, and its refusals, with
% overflow checks on and optimized without them.
test_factorial_swi :-
    T = 'Rattle: factorial driver matches SWI on 0..20 and refuses outside it (overflow checks on and -O)',
    (   process_which(rustc)
    ->  fact_code([input(args)], Code),
        forall(member(Flags, [['-C', 'overflow-checks=on'], ['-O', '-C', 'overflow-checks=off']]),
            with_built_flags(Code, rattle_fact, Flags, Bin, factorial_cases(Bin, Flags, T), T))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

factorial_cases(Bin, Flags, T) :-
    findall(N-Got,
        (   between(0, 20, N), number_string(N, Arg),
            run_bin(Bin, [Arg], S, O),
            factorial(N, Expected),
            \+ ( S == exit(0), number_string(Got0, O), Got0 =:= Expected ),
            Got = S-O
        ),
        Bad),
    findall(Arg-S-O, ( member(Arg, ["21", "-1", "9223372036854775807", "abc", "2.0"]), run_bin(Bin, [Arg], S, O) ), Rs),
    run_bin(Bin, [], SM, OM),
    (   Bad == [],
        forall(member(_-S-O, Rs), ( S == exit(2), O == "" )),
        SM == exit(2), OM == ""
    ->  format('[PASS] ~w (~w)~n', [T, Flags])
    ;   fail_test(T, cases(Flags, Bad, Rs, SM-OM))
    ).

test_factorial_fixed_swi :-
    T = 'Rattle: fixed factorial main builds with rustc and matches SWI',
    (   process_which(rustc)
    ->  forall(member(N, [0, 1, 5, 20]),
            (   fact_code([n(N)], Code), factorial(N, Expected),
                with_built(Code, rattle_factf, Bin,
                    (   run_bin(Bin, [], S, O),
                        (   S == exit(0), number_string(Got, O), Got =:= Expected
                        ->  format('[PASS] ~w (n = ~w)~n', [T, N])
                        ;   fail_test(T, mismatch(N, S, O, Expected)) ) ), T) ))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

% Stage 2, S2.3: linear recursion on a list (list_length/2 and the right folds
% p([], B). p([H|T], R) :- p(T, R1), R is Op(H, R1).), .rs form only. The loop
% walks the list from right to left with the item on the left of the step, so
% both the operand order and every running value match the Prolog.
:- dynamic sum_right/2, sub_right/2, mul_right/2, len_from_max/2, rattle_list_probe/2.
sum_right([], 0).
sum_right([H|T], R) :- sum_right(T, R1), R is H + R1.
sub_right([], 1).
sub_right([H|T], R) :- sub_right(T, R1), R is H - R1.
mul_right([], 1).
mul_right([H|T], R) :- mul_right(T, R1), R is H * R1.
len_from_max([], 9223372036854775807).
len_from_max([_|T], N) :- len_from_max(T, N0), N is N0 + 1.

list_code(PI, Opts, Code) :-
    rattle_target:compile_predicate(PI, [rattle_form(dialect)|Opts], Code).

% Pred-Step-Base-Loop for each step of the right fold.
list_fold_case(list_length, add_one, 0,
    "fn list_length(items: &[i64]) -> i64 {\n    let mut acc: i64 = 0;\n    for _ in items.iter().rev() {\n        acc += 1;\n    }\n    acc\n}\n").
list_fold_case(sum_right, add, 0,
    "fn sum_right(items: &[i64]) -> i64 {\n    let mut acc: i64 = 0;\n    for &item in items.iter().rev() {\n        acc = item + acc;\n    }\n    acc\n}\n").
list_fold_case(sub_right, sub, 1,
    "fn sub_right(items: &[i64]) -> i64 {\n    let mut acc: i64 = 1;\n    for &item in items.iter().rev() {\n        acc = item - acc;\n    }\n    acc\n}\n").
list_fold_case(mul_right, mul, 1,
    "fn mul_right(items: &[i64]) -> i64 {\n    let mut acc: i64 = 1;\n    for &item in items.iter().rev() {\n        acc = item * acc;\n    }\n    acc\n}\n").

test_list_fold_golden :-
    T = 'Rattle: list_length/2 dialect form with input(args) matches golden file',
    list_code(list_length/2, [input(args)], Code),
    read_file_to_string('tests/fixtures/rattle/list_length_args.rs', Golden, [encoding(utf8)]),
    (   Code == Golden -> pass(T) ;   fail_test(T, 'differs from tests/fixtures/rattle/list_length_args.rs') ).

test_list_fold_dialect :-
    forall(list_fold_case(Pred, Step, _Base, Loop),
        (   format(atom(T), 'Rattle: ~w/2 (~w) gets its .rs form through the linear recursion hook, right to left, lint clean', [Pred, Step]),
            (   rattle_compile_pattern(Pred/2, [rattle_form(dialect)], linear_recursion, _),
                list_code(Pred/2, [items([4, 5])], F),
                list_code(Pred/2, [], F0),
                list_code(Pred/2, [input(args)], A),
                sub_string(F, _, _, _, Loop), sub_string(A, _, _, _, Loop),
                format(string(FCall), "println!(\"{}\", ~w(&items));", [Pred]),
                sub_string(F, _, _, _, "let items: [i64; 2] = [4, 5];"), sub_string(F, _, _, _, FCall),
                sub_string(F0, _, _, _, "let items: [i64; 0] = [];"),
                format(string(ACall), "println!(\"{}\", ~w(&driver_input));", [Pred]),
                sub_string(A, _, _, _, ACall),
                sub_string(A, _, _, _, "in driver_input.iter().rev() {"),
                \+ sub_string(F, _, _, _, "requires"), \+ sub_string(A, _, _, _, "#[unconfined]"),
                lint_rattle_source(F, [form(dialect)], []), allowlist_problems(F, []),
                lint_rattle_source(A, [form(dialect)], []), allowlist_problems(A, [])
            ->  pass(T) ;   fail_test(T, 'bad .rs form') ) )).

% rev comes from Rattle's core through the third_party links; the allowlist
% was regenerated following them (stage 2 plan, S2.3).
test_allowlist_rev :-
    T = 'Rattle: the allowlist knows rev (regenerated following the third_party links)',
    (   allowlist_problems("fn f(items: &[i64]) -> usize { items.iter().rev().count() }", [])
    ->  pass(T) ;   fail_test(T, 'rev, iter or count not allowed') ).

% S2.3's plain form: each right fold's .rt function and specs/Lib.antt, as
% golden files. The contract is result ≡ foldr Op (pos B) items.now, and the
% requires the step's right prefix-fits rule: every running value of the right
% fold from the base, the base included, fits in i64.
list_def(add_one, 'RightCountsFit', "λ _ total. total +ℤ pos 1").
list_def(add, 'RightSumsFit', "λ item total. item +ℤ total").
list_def(sub, 'RightDifferencesFit', "λ item total. item -ℤ total").
list_def(mul, 'RightProductsFit', "λ item total. item *ℤ total").

list_plain(Pred, Code, Specs) :-
    rattle_target:compile_predicate(Pred/2, [], Code),
    rattle_specs(Pred/2, Specs).

test_list_fold_plain :-
    forall(list_fold_case(Pred, Step, Base, Loop0),
        (   format(atom(T), 'Rattle: ~w/2 (~w) plain form and specs match golden files, lint clean', [Pred, Step]),
            list_def(Step, Def, Lambda),
            format(string(Req), "requires { specs.~w (pos ~d) items.now }", [Def, Base]),
            format(string(Ens), "ensures { result ≡ foldr (~s) (pos ~d) items.now }", [Lambda, Base]),
            format(string(Head), "fn ~w(items: &[i64]) -> i64 {\n", [Pred]),
            format(string(PHead), "pub fn ~w(items: &[i64]) -> i64\n", [Pred]),
            sub_string(Loop0, _, _, 0, Body0), string_concat(Head, Body0, Loop0),
            (   rattle_compile_pattern(Pred/2, [], linear_recursion, _),
                list_plain(Pred, Code, Specs),
                format(atom(RtF), 'tests/fixtures/rattle/~w.rt', [Pred]),
                format(atom(AnttF), 'tests/fixtures/rattle/~w_specs.antt', [Pred]),
                read_file_to_string(RtF, GoldenRt, [encoding(utf8)]),
                read_file_to_string(AnttF, GoldenAntt, [encoding(utf8)]),
                Code == GoldenRt, Specs == GoldenAntt,
                sub_string(Code, _, _, _, PHead), sub_string(Code, _, _, _, Body0),
                sub_string(Code, _, _, _, Req), sub_string(Code, _, _, _, Ens),
                sub_string(Code, _, _, _, "ghost { from std.List use foldr };"),
                format(string(SDef), "pub ~w : ℤ → List ℤ → Type 0", [Def]),
                sub_string(Specs, _, _, _, SDef),
                sub_string(Specs, _, _, _, "from std.List use List, [], foldr, ◌∷◌"),
                sub_string(Code, _, _, _, "EXPERIMENTAL"), sub_string(Specs, _, _, _, "EXPERIMENTAL"),
                \+ sub_string(Code, _, _, _, "fn main"),
                rattle_target:compile_predicate(Pred/2, [rattle_form(plain), input(args)], Code),
                lint_rattle_source(Code, [], []), allowlist_problems(Code, [])
            ->  pass(T) ;   fail_test(T, 'plain form or specs differ from tests/fixtures/rattle, or lint problem') ) )).

% A negative base has no ℤ literal in the .rt prelude (pos only), so the plain
% form refuses it, and so does rattle_specs/2; the .rs form takes it.
% The allowlist reads Rust method calls, not the AnTT in contract clauses or
% ghost blocks: `specs.RightSumsFit (pos 0)` names a definition.
test_allowlist_skips_contracts :-
    T = 'Rattle: the allowlist skips contract clauses and ghost blocks, not the body',
    (   allowlist_problems("ghost { from std.List use foldr };\nfn f(items: &[i64]) -> i64\n    requires { specs.RightSumsFit (pos 0) items.now }\n    ensures { result ≡ foldr (λ x t. x +ℤ t) (pos 0) items.now }\n{\n    items.par_iter().count()\n}\n", U1),
        U1 == ["par_iter"],
        allowlist_problems("fn f(xrequires: S) -> i64 { xrequires.par_iter() }", U2),
        U2 == ["par_iter"],
        % dot's review of bd0ba3b: a clause word or a brace inside a comment,
        % a string or a char literal neither starts nor ends a skipped block.
        forall(member(Text, [
                   "fn f(x: S) -> i64 {\n    // requires {\n    x.par_iter().count()\n}\n",
                   "fn f(x: S) -> i64 {\n    /* ghost { */ x.par_iter().count()\n}\n",
                   "fn f(x: S) -> i64 {\n    let s = \"requires {\";\n    x.par_iter().count()\n}\n",
                   "fn f(x: S) -> i64 {\n    let s = r#\"ensures {\"#;\n    x.par_iter().count()\n}\n",
                   "fn f(x: S) -> i64\n    requires { a } // }\n{\n    x.par_iter()\n}\n",
                   "fn f(x: S) -> i64\n    requires { a } ensures { b }\n{\n    let c = '{';\n    x.par_iter()\n}\n",
                   "fn f<'a>(x: &'a S) -> i64 { x.par_iter() }"]),
               allowlist_problems(Text, ["par_iter"]))
    ->  pass(T) ;   fail_test(T, 'contract text read as method calls, or a body call missed') ).

% A literal of 2^32 or more is lexed as bignum, without its value; the reader
% takes the value from the text (a base of i64::MAX), and refuses a hex one.
test_antt_bignum :-
    maraca_check('Rattle: AnTT reader reads a literal of 2^32 or more from its text, and refuses a hex one',
        ( antt_term("specs.RightCountsFit (pos 9223372036854775807) items.now", T1),
          T1 == app(app(spec('RightCountsFit'), app(n(pos), num(9223372036854775807))), param(items)),
          antt_term("a ≡ 4_294_967_296", T2), T2 == bin(equiv, n(a), num(4294967296)),
          catch(( antt_term("a ≡ 0x1_0000_0000", _), R3 = read ), rattle_fragment(F), R3 = F),
          R3 == not_in_fragment(bignum_literal(1, 4)) )).

test_list_fold_plain_negative_base :-
    T = 'Rattle: a right fold with a negative base has a .rs form but no .rt form or specs',
    retractall(rattle_list_probe(_, _)),
    assertz(rattle_list_probe([], -5)),
    assertz((rattle_list_probe([H|T0], R) :- rattle_list_probe(T0, R1), R is H - R1)),
    call_cleanup(
        (   catch(( rattle_target:compile_predicate(rattle_list_probe/2, [], _), R1 = emitted ),
                  error(domain_error(rattle_plain_base, -5), _), R1 = refused),
            catch(( rattle_specs(rattle_list_probe/2, _), R2 = emitted ),
                  error(domain_error(rattle_plain_base, -5), _), R2 = refused),
            rattle_target:compile_predicate(rattle_list_probe/2, [rattle_form(dialect)], D),
            ( sub_string(D, _, _, _, "let mut acc: i64 = -5;") -> R3 = emitted ; R3 = missing )
        ),
        retractall(rattle_list_probe(_, _))),
    (   R1-R2-R3 == refused-refused-emitted ->  pass(T) ;   fail_test(T, R1-R2-R3) ).

test_maraca_list_fold_plain :-
    maraca_check('Rattle: right-fold plain forms and specs parse (maraca-pl)',
        forall(list_fold_case(Pred, _, _, _),
            ( list_plain(Pred, Code, Specs), parses(Code),
              antt_syntax:antt_check_text(Specs, R),
              ( R == ok -> true ; format('  maraca-pl (~w specs): ~w~n', [Pred, R]), fail ) ))).

% The search on each right fold, against the Prolog source; then pinned
% acceptance, then rule 5's mutants.
list_source(Pred, [Items], R) :- G =.. [Pred, Items, R], call(G).
% A source that differs on [1] only, so the search must compare with it.
list_source_off([Items], R) :- sub_right(Items, R0), ( Items == [1] -> R is R0 + 1 ; R = R0 ).

list_search(Pred, CodeEdits, SpecsEdits, Opts, Report) :-
    list_search(list_source(Pred), Pred, CodeEdits, SpecsEdits, Opts, Report).
list_search(Source, Pred, CodeEdits, SpecsEdits, Opts, Report) :-
    list_plain(Pred, Code0, Specs0),
    foldl(edit, CodeEdits, Code0, Code),
    foldl(edit, SpecsEdits, Specs0, Specs),
    append(Opts, [runs(2000), seed(1)], Opts1),
    contract_search(Code, Specs, Source, Opts1, Report).

test_list_fold_contract_search :-
    forall(member(Pred, [list_length, sum_right, sub_right, mul_right, len_from_max]),
        maraca_check_fmt('Rattle: no counter-example to the ~w/2 contracts', [Pred],
            ( list_search(Pred, [], [], [], R),
              (   R = report(stats(N, Held, Refused, Stronger), []), Held > 0
              ->  format('  ~d sampled inputs: requires held on ~d, refused ~d (~d of those the code would handle)~n',
                         [N, Held, Refused, Stronger])
              ;   format('  ~q~n', [R]), fail
              ) ))).

% list_pinned(Pred, Args, Verdict). [i64::MAX, 1, -1] fits as a right fold
% (-1, 0, i64::MAX) though it overflows left to right; [-1, i64::MAX, 1] has
% the running sum i64::MAX + 1, though its final sum fits. For - from base 1,
% [-2, i64::MIN] passes i64::MIN - 1 on the way to i64::MAX, and [10, 3] gives
% 10 - (3 - 1) = 8. For * from 1, [0, 2^62, 2] passes 2^63 on the way to 0.
list_pinned(sum_right, [[9223372036854775807, 1, -1]], held(ok)).
list_pinned(sum_right, [[-1, 9223372036854775807, 1]], refused(panics)).
list_pinned(sub_right, [[10, 3]], held(ok)).
list_pinned(sub_right, [[-2, -9223372036854775808]], refused(panics)).
list_pinned(mul_right, [[9223372036854775807, 1, 1]], held(ok)).
list_pinned(mul_right, [[0, 4611686018427387904, 2]], refused(panics)).
list_pinned(len_from_max, [[]], held(ok)).
list_pinned(len_from_max, [[7]], refused(panics)).
list_pinned(list_length, [[1, 2, 3]], held(ok)).

test_list_fold_contract_pinned :-
    maraca_check('Rattle: right-fold requires admit every running value that fits and refuse one that leaves i64',
        forall(list_pinned(Pred, Args, Want),
            (   list_plain(Pred, Code, Specs),
                classify_input(Code, Specs, list_source(Pred), Args, V),
                ( V == Want -> true ; format('  ~w ~q: expected ~q, got ~q~n', [Pred, Args, Want, V]), fail )
            ))).

list_search_finds(Pred, Label, CodeEdits, SpecsEdits, Opts, Expected) :-
    list_search_finds(list_source(Pred), Pred, Label, CodeEdits, SpecsEdits, Opts, Expected).
list_search_finds(Source, Pred, Label, CodeEdits, SpecsEdits, Opts, Expected) :-
    format(atom(T), 'Rattle: search finds ~w (~w/2)', [Label, Pred]),
    maraca_check(T,
        ( list_search(Source, Pred, CodeEdits, SpecsEdits, Opts, R),
          (   R = report(_, Cexs), memberchk(Expected, Cexs) -> true
          ;   format('  expected ~q, got ~q~n', [Expected, R]), fail
          ) )).

test_list_fold_contract_finds :-
    list_search_finds(sum_right, 'the overflow when the requires checks only the final sum',
        [], ["RightSumsFit base (x ∷ rest) = RightSumsFit base rest × Fits 64"-"RightSumsFit base (x ∷ rest) = Fits 64"], [],
        cex(panic_under_requires, _, overflow(add))),
    list_search_finds(mul_right, 'the overflow when the requires checks only the final product',
        [], ["RightProductsFit base (x ∷ rest) = RightProductsFit base rest × Fits 64"-"RightProductsFit base (x ∷ rest) = Fits 64"], [],
        cex(panic_under_requires, _, overflow(mul))),
    list_search_finds(sub_right, 'the overflow when the requires is dropped',
        ["    requires { specs.RightDifferencesFit (pos 1) items.now }\n"-""], [], [require([ensures])],
        cex(panic_under_requires, _, overflow(sub))),
    list_search_finds(len_from_max, 'the overflow when the requires is dropped',
        ["    requires { specs.RightCountsFit (pos 9223372036854775807) items.now }\n"-""], [], [require([ensures])],
        cex(panic_under_requires, [[0]], overflow(add))),
    list_search_finds(sub_right, 'an ensures that folds from the left',
        ["ghost { from std.List use foldr }"-"ghost { from std.List use foldl }",
         "foldr (λ item total. item -ℤ total)"-"foldl (λ total item. item -ℤ total)"], [], [],
        cex(ensures_violated, _, _)),
    list_search_finds(sub_right, 'an ensures with the operands swapped',
        ["ensures { result ≡ foldr (λ item total. item -ℤ total)"-"ensures { result ≡ foldr (λ item total. total -ℤ item)"], [], [],
        cex(ensures_violated, [[0]], result(-1))),
    list_search_finds(sub_right, 'a body that walks the list from left to right',
        ["items.iter().rev()"-"items"], [], [],
        cex(ensures_violated, _, _)),
    list_search_finds(sub_right, 'a body with the operands swapped',
        ["acc = item - acc"-"acc = acc - item"], [], [],
        cex(ensures_violated, [[0]], result(1))),
    list_search_finds(mul_right, 'an ensures that adds',
        ["item *ℤ total) (pos 1) items.now }"-"item +ℤ total) (pos 1) items.now }"], [], [],
        cex(ensures_violated, _, _)),
    list_search_finds(list_length, 'an ensures that counts by two',
        ["total +ℤ pos 1) (pos 0) items.now }"-"total +ℤ pos 2) (pos 0) items.now }"], [], [],
        cex(ensures_violated, [[0]], result(1))),
    list_search_finds(sum_right, 'an ensures with another base',
        ["total) (pos 0) items.now }"-"total) (pos 1) items.now }"], [], [],
        cex(ensures_violated, [[]], result(0))),
    list_search_finds(list_source_off, sub_right, 'a result that differs from the Prolog source',
        [], [], [],
        cex(source_mismatch, [[1]], result(0, source(1)))).

% foldr is read only behind its imports: the ghost import in the .rt file,
% and std.List's in the specs. Without either, the search refuses the files.
test_list_fold_contract_refuses :-
    maraca_check('Rattle: search refuses a right fold whose contract or specs do not import foldr',
        ( list_search(sub_right, ["ghost { from std.List use foldr };\n"-""], [], [], R1),
          R1 == not_in_fragment(not_imported(foldr)),
          list_search(sub_right, [], ["use List, [], foldr, ◌∷◌"-"use List, [], ◌∷◌"], [], R2),
          R2 == not_in_fragment(not_imported(foldr)),
          list_search(sub_right, [], ["from std.List use List, [], foldr, ◌∷◌"-"from std.List use List, [], ◌∷◌\nfrom Other.List use foldr"], [], R3),
          R3 == not_in_fragment(not_imported(foldr)),
          list_search(sub_right, ["items.iter().rev()"-"items.iter()"], [], [], R4),
          R4 = not_in_fragment(_) )).

% The rewrite check on each right fold (slice R2): T2 then T3, matched against
% the ensures, the theorems sampled, then mutants it must not pass.
list_rewrite(Pred, CodeEdits, SpecsEdits, Opts, Report) :-
    list_plain(Pred, Code0, Specs0),
    foldl(edit, CodeEdits, Code0, Code),
    foldl(edit, SpecsEdits, Specs0, Specs),
    rewrite_check(Code, Specs, Opts, Report).

list_rewrite_expect(Pred, Label, CodeEdits, SpecsEdits, Opts, Pattern) :-
    format(atom(T), 'Rattle: rewrite ~w (~w/2)', [Label, Pred]),
    maraca_check(T,
        ( list_rewrite(Pred, CodeEdits, SpecsEdits, Opts, R),
          (   subsumes_term(Pattern, R) -> true
          ;   format('  expected ~q,~n  got ~q~n', [Pattern, R]), fail
          ) )).

% list_t2(Pred, T2, T3): the checked right fold T2 must give, and the ℤ fold
% T3 must give.
list_t2(list_length,
    in_either_panic(app(app(app(n(foldr), lam('_', lam(acc, checked(add, n(acc), num(1))))), num(0)), param(items))),
    app(app(app(n(foldr), lam('_', lam(acc, bin(plus, n(acc), app(n(pos), num(1)))))), app(n(pos), num(0))), param(items))).
list_t2(sum_right,
    in_either_panic(app(app(app(n(foldr), lam(item, lam(acc, checked(add, n(item), n(acc))))), num(0)), param(items))),
    app(app(app(n(foldr), lam(item, lam(acc, bin(plus, n(item), n(acc))))), app(n(pos), num(0))), param(items))).
list_t2(sub_right,
    in_either_panic(app(app(app(n(foldr), lam(item, lam(acc, checked(sub, n(item), n(acc))))), num(1)), param(items))),
    app(app(app(n(foldr), lam(item, lam(acc, bin(minus, n(item), n(acc))))), app(n(pos), num(1))), param(items))).
list_t2(mul_right,
    in_either_panic(app(app(app(n(foldr), lam(item, lam(acc, checked(mul, n(item), n(acc))))), num(1)), param(items))),
    app(app(app(n(foldr), lam(item, lam(acc, bin(times, n(item), n(acc))))), app(n(pos), num(1))), param(items))).

test_list_fold_rewrite_check :-
    forall(list_t2(Pred, Want2, Want3),
        maraca_check_fmt('Rattle: rewrite of ~w/2 by T2 and T3 matches its ensures', [Pred],
            ( list_rewrite(Pred, [], [], [], R),
              R = rewrite(matched, [t2(T2), t3(T3)]), T2 == Want2, T3 == Want3,
              rewrite_claim(R, Claim),
              Claim == "rewrite matched under checker rules; not Rattle-proved",
              format(atom(RtF), 'tests/fixtures/rattle/~w.rt', [Pred]),
              format(atom(AnttF), 'tests/fixtures/rattle/~w_specs.antt', [Pred]),
              read_file_to_string(RtF, Rt, [encoding(utf8)]),
              read_file_to_string(AnttF, Sp, [encoding(utf8)]),
              rewrite_check(Rt, Sp, [], rewrite(matched, _)) ))),
    maraca_check('Rattle: rewrite of len_from_max/2 (base i64::MAX) by T2 and T3 matches its ensures',
        ( list_rewrite(len_from_max, [], [], [], rewrite(matched, [t2(_), t3(_)])) )).

test_list_fold_theorem_samples :-
    forall(member(Pred, [list_length, sum_right, sub_right, mul_right, len_from_max]),
        maraca_check_fmt('Rattle: T2 and T3 agree with the ~w/2 code on sampled inputs', [Pred],
            ( list_plain(Pred, Code, Specs),
              theorem_samples(Code, Specs, [runs(2000), seed(1)], R),
              (   R = samples(stats(N, H), []), H > 0
              ->  format('  ~d sampled inputs, requires held on ~d~n', [N, H])
              ;   format('  ~q~n', [R]), fail
              ) ))),
    % The order of the fold shows in the result for - and in where it panics
    % for + and *. (Acc + 1 can't tell the order, so it has no such check.)
    forall(member(Pred, [sum_right, sub_right, mul_right]),
        maraca_check_fmt('Rattle: sampling catches T2 folding ~w/2 from the left', [Pred],
            ( list_plain(Pred, Code, Specs),
              theorem_samples(Code, Specs, [mutate(t2_left_fold)], R),
              R = samples(_, Ms),
              memberchk(mismatch(t2, _, code(_, fold(_))), Ms) ))),
    maraca_check('Rattle: sampling catches T2 folding sub_right/2 from the left on [1, -1]',
        ( list_plain(sub_right, Code1, Specs1),
          theorem_samples(Code1, Specs1, [mutate(t2_left_fold)], R1),
          R1 = samples(_, Ms1),
          memberchk(mismatch(t2, [[1, -1]], code(returned(3), fold(returned(-1)))), Ms1) )),
    forall(member(Pred, [sum_right, sub_right, mul_right, len_from_max]),
        maraca_check_fmt('Rattle: sampling catches T3 used without its requires (~w/2)', [Pred],
            ( list_plain(Pred, Code, Specs),
              theorem_samples(Code, Specs, [mutate(t3_ignore_requires)], R),
              R = samples(_, Ms),
              memberchk(mismatch(t3, _, code(panic(_), z(_))), Ms) ))).

test_list_fold_rewrite_mutants :-
    list_rewrite_expect(sum_right, 'T2 does not apply when the loop also writes another variable',
        ["acc = item + acc;"-"let mut count: i64 = 0;\n        count += 1;\n        acc = item + acc;"], [], [],
        rewrite(not_shown(does_not_apply(t2, [assigns_only(loop, acc), one_statement_step(loop),
                                              step_reads_allowed(loop), step_arith_only(loop)])), [])),
    list_rewrite_expect(sum_right, 'is unknown when the extractor misses a fact',
        [], [], [drop_facts([no_exit(loop)])],
        rewrite(not_shown(unknown(t2, [no_exit(loop)])), [])),
    list_rewrite_expect(sum_right, 'gives a checker error on a contradictory fact',
        [], [], [extra_facts([known_false(foldr_resolved)])],
        checker_error(conflict(foldr_resolved))),
    list_rewrite_expect(sum_right, 'T3 does not apply when the requires checks only the final sum',
        [], ["RightSumsFit base (x ∷ rest) = RightSumsFit base rest × Fits 64"-"RightSumsFit base (x ∷ rest) = Fits 64"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t2(_)])),
    list_rewrite_expect(sub_right, 'T3 does not apply when the rule folds with another step',
        [], ["foldr (λ item total. item -ℤ total) base rest"-"foldr (λ item total. item +ℤ total) base rest"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t2(_)])),
    list_rewrite_expect(sub_right, 'T3 does not apply when the rule swaps the step operands',
        [], ["Fits 64 (x -ℤ foldr (λ item total. item -ℤ total) base rest)"-"Fits 64 (foldr (λ item total. item -ℤ total) base rest -ℤ x)"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t2(_)])),
    list_rewrite_expect(mul_right, 'T3 does not apply when the rule bounds running sums',
        [], ["Fits 64 (x *ℤ foldr"-"Fits 64 (x +ℤ foldr"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t2(_)])),
    list_rewrite_expect(sum_right, 'T3 does not apply when a rule binder is named foldr',
        [], ["RightSumsFit base (x ∷ rest) = RightSumsFit base rest × Fits 64 (x +ℤ foldr (λ item total. item +ℤ total) base rest)"-
             "RightSumsFit foldr (x ∷ rest) = RightSumsFit foldr rest × Fits 64 (x +ℤ foldr (λ item total. item +ℤ total) foldr rest)"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t2(_)])),
    list_rewrite_expect(sub_right, 'T3 does not apply when the requires names another base',
        ["specs.RightDifferencesFit (pos 1)"-"specs.RightDifferencesFit (pos 2)"], [], [],
        rewrite(not_shown(does_not_apply(t3, [requires_is_fits_fold])), [t2(_)])),
    list_rewrite_expect(sub_right, 'T3 does not apply without a requires',
        ["    requires { specs.RightDifferencesFit (pos 1) items.now }\n"-""], [], [],
        rewrite(not_shown(does_not_apply(t3, [requires_is_fits_fold])), [t2(_)])),
    % Swapped operands in the body: `acc = acc - item` is not the right fold's
    % step, the item on the left.
    list_rewrite_expect(sub_right, 'T3 does not apply when the body swaps the operands',
        ["acc = item - acc"-"acc = acc - item"], [], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t2(_)])),
    % Walking the list from left to right makes it T1's loop, and the right
    % prefix-fits rule is not the left one.
    list_rewrite_expect(sub_right, 'T3 does not apply when the body walks from left to right',
        ["items.iter().rev()"-"items"], [], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    list_rewrite_expect(sum_right, 'T3 does not apply to the left-to-right loop of acc += item',
        ["for &item in items.iter().rev() {\n        acc = item + acc;"-"for &item in items {\n        acc += item;"], [], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    list_rewrite_expect(sub_right, 'does not match an ensures with the operands swapped',
        ["ensures { result ≡ foldr (λ item total. item -ℤ total)"-"ensures { result ≡ foldr (λ item total. total -ℤ item)"], [], [],
        rewrite(not_shown(no_match(_, _)), [t2(_), t3(_)])),
    list_rewrite_expect(sum_right, 'does not match an ensures with the operands swapped (no commutation rule)',
        ["ensures { result ≡ foldr (λ item total. item +ℤ total)"-"ensures { result ≡ foldr (λ item total. total +ℤ item)"], [], [],
        rewrite(not_shown(no_match(_, _)), [t2(_), t3(_)])),
    list_rewrite_expect(sub_right, 'does not match an ensures with another base',
        ["total) (pos 1) items.now }"-"total) (pos 2) items.now }"], [], [],
        rewrite(not_shown(no_match(_, _)), [t2(_), t3(_)])),
    % A bare 1 is a natural number in AnTT, not the ℤ literal pos 1; the search
    % can't tell them apart, the rewrite can.
    list_rewrite_expect(sub_right, 'does not match an ensures with the bare base 1',
        ["total) (pos 1) items.now }"-"total) 1 items.now }"], [], [],
        rewrite(not_shown(no_match(_, _)), [t2(_), t3(_)])),
    maraca_check('Rattle: search passes the bare base 1 that the rewrite check refuses (sub_right/2)',
        ( list_search(sub_right, ["total) (pos 1) items.now }"-"total) 1 items.now }"], [], [], R0),
          R0 = report(_, []) )),
    list_rewrite_expect(sub_right, 'is unknown when the ensures folds from the left',
        ["ghost { from std.List use foldr }"-"ghost { from std.List use foldl }",
         "foldr (λ item total. item -ℤ total)"-"foldl (λ total item. item -ℤ total)"], [], [],
        rewrite(not_shown(unknown(compare, [foldr_resolved])), [t2(_), t3(_)])),
    list_rewrite_expect(sub_right, 'is unknown when the foldr ghost import is commented out',
        ["ghost { from std.List use foldr };"-"// ghost { from std.List use foldr };"], [], [],
        rewrite(not_shown(unknown(compare, [foldr_resolved])), [t2(_), t3(_)])),
    list_rewrite_expect(sub_right, 'is outside the fragment when the specs do not import foldr',
        [], ["use List, [], foldr, ◌∷◌"-"use List, [], ◌∷◌"], [],
        not_in_fragment(not_imported(foldr))),
    list_rewrite_expect(sub_right, 'T3 is unknown when the -ℤ import is missing',
        [], ["use ℤ, ◌-ℤ◌"-"use ℤ"], [],
        rewrite(not_shown(unknown(t3, [operators_resolved])), [t2(_)])),
    list_rewrite_expect(list_length, 'T3 is unknown when the pos import is missing',
        [], ["use ℤ, pos, ◌+ℤ◌"-"use ℤ, ◌+ℤ◌"], [],
        rewrite(not_shown(unknown(t3, [operators_resolved])), [t2(_)])),
    list_rewrite_expect(list_length, 'T3 does not apply when the rule counts by two',
        [], ["base rest +ℤ pos 1)"-"base rest +ℤ pos 2)"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t2(_)])),
    list_rewrite_expect(list_length, 'T3 does not apply when the rule names the item it ignores',
        [], ["RightCountsFit base (_ ∷ rest)"-"RightCountsFit base (x ∷ rest)"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t2(_)])),
    % A parameter named foldr hides std.List's foldr in the ensures.
    list_rewrite_expect(sub_right, 'does not compare when a parameter hides foldr',
        ["items: &[i64]"-"foldr: &[i64]", "in items.iter()"-"in foldr.iter()",
         "(pos 1) items.now }"-"(pos 1) foldr.now }", "(pos 1) items.now }"-"(pos 1) foldr.now }"], [], [],
        rewrite(not_shown(does_not_apply(compare, [prelude_names_unshadowed])), [t2(_), t3(_)])),
    % dot's review of bd0ba3b: a literal outside i64 (which rustc refuses) is
    % not a seed or a step the rewrite claims a fold from, whatever the contract
    % says. The largest i64 base still matches.
    list_rewrite_expect(list_length, 'T2 does not apply to a base outside i64',
        ["acc: i64 = 0;"-"acc: i64 = 9223372036854775808;",
         "(pos 0) items.now }"-"(pos 9223372036854775808) items.now }",
         "(pos 0) items.now }"-"(pos 9223372036854775808) items.now }"], [], [],
        rewrite(not_shown(does_not_apply(t2, [init_pure(acc)])), [])),
    list_rewrite_expect(list_length, 'matches from the base i64::MAX',
        ["acc: i64 = 0;"-"acc: i64 = 9223372036854775807;",
         "(pos 0) items.now }"-"(pos 9223372036854775807) items.now }",
         "(pos 0) items.now }"-"(pos 9223372036854775807) items.now }"], [], [],
        rewrite(matched, [t2(_), t3(_)])),
    list_rewrite_expect(list_length, 'T2 does not apply to a step literal outside i64',
        ["acc += 1"-"acc += 9223372036854775808", "+ℤ pos 1)"-"+ℤ pos 9223372036854775808)"],
        ["+ℤ pos 1)"-"+ℤ pos 9223372036854775808)"], [],
        rewrite(not_shown(does_not_apply(t2, [step_arith_only(loop)])), [])),
    step_rewrite_expect(count_items, 'T1 does not apply to a step literal outside i64',
        ["acc += 1"-"acc += 9223372036854775808", "+ℤ pos 1)"-"+ℤ pos 9223372036854775808)"],
        ["+ℤ pos 1)"-"+ℤ pos 9223372036854775808)"], [],
        rewrite(not_shown(does_not_apply(t1, [step_arith_only(loop)])), [])),
    maraca_check('Rattle: rewrite claims nothing for a right-fold mutant it does not match',
        ( list_rewrite(sub_right, ["acc = item - acc"-"acc = acc - item"], [], [], R),
          rewrite_claim(R, C), C \== "rewrite matched under checker rules; not Rattle-proved" )).

% The fixed main computes the right fold's running values when it is generated.
% [i64::MAX, 1, -1] fits as a right fold (-1, 0, i64::MAX) though it overflows
% left to right; [1, i64::MAX] doesn't (i64::MAX, then 1 + i64::MAX). For -
% from base 1, [-1, i64::MIN + 1] gives i64::MIN, then i64::MAX; [1, i64::MIN + 1]
% leaves i64 at the outer step.
test_list_fold_fixed_refused :-
    T = 'Rattle: fixed right-fold main checks the running values from the right at generation',
    Max = 9223372036854775807, Min is -Max - 1, P62 is 2^62, M62 is -P62,
    (   list_code(sum_right/2, [items([Max, 1, -1])], _),
        catch(list_code(sum_right/2, [items([1, Max])], _),
              error(domain_error(rattle_i64_running_values, 0-[1, Max]), _), C1 = true), C1 == true,
        Min1 is Min + 1,
        list_code(sub_right/2, [items([-1, Min1])], _),
        catch(list_code(sub_right/2, [items([1, Min1])], _),
              error(domain_error(rattle_i64_running_values, 1-[1, Min1]), _), C2 = true), C2 == true,
        list_code(mul_right/2, [items([M62, 2])], _),
        catch(list_code(mul_right/2, [items([P62, 2])], _),
              error(domain_error(rattle_i64_running_values, 1-[P62, 2]), _), C3 = true), C3 == true,
        list_code(len_from_max/2, [items([])], _),
        catch(list_code(len_from_max/2, [items([7])], _),
              error(domain_error(rattle_i64_running_values, Max-[7]), _), C4 = true), C4 == true,
        Big is Max + 1,
        catch(list_code(list_length/2, [items([Big])], _), error(domain_error(rattle_i64_item, Big), _), C5 = true),
        C5 == true,
        catch(list_code(list_length/2, [items([a])], _), error(type_error(_, _), _), C6 = true), C6 == true,
        catch(list_code(list_length/2, [input(stdin)], _), error(domain_error(rattle_input, stdin), _), C7 = true),
        C7 == true
    ->  pass(T) ;   fail_test(T, 'running values not checked from the right') ).

% Assert Clauses as rattle_list_probe/2, try its .rs form, then remove them.
probe_list(Clauses, Result) :-
    retractall(rattle_list_probe(_, _)),
    forall(member(C, Clauses), assertz(C)),
    call_cleanup(
        catch(( rattle_target:compile_predicate(rattle_list_probe/2, [rattle_form(dialect)], _), Result = emitted ),
              error(domain_error(rattle_supported_predicate, rattle_list_probe/2), _), Result = refused),
        retractall(rattle_list_probe(_, _))).

list_rec(Expr, H, R1, R, (rattle_list_probe([H|T], R) :- rattle_list_probe(T, R1), R is Expr)).

% The right folds only in their exact shape, but for the step: any + - * over H,
% R1 and integer literals (G1). The accepted shapes go through the same probe,
% so a refusal below isn't the probe failing for another reason.
test_list_fold_shapes :-
    T = 'Rattle: right folds accepted only in their exact shape, with any step of + - *',
    B = (rattle_list_probe([], 0) :- true),
    list_rec(R1x + 1, _, R1x, _, C1),
    list_rec(1 + R2x, _, R2x, _, C2),
    list_rec(H3 + R3, H3, R3, _, C3),
    list_rec(R4 + H4, H4, R4, _, C4),
    list_rec(H5 - R5, H5, R5, _, C5),
    list_rec(H6 * R6, H6, R6, _, C6),
    list_rec(R7 - H7, H7, R7, _, C7),
    list_rec(R8 * H8, H8, R8, _, C8),
    list_rec(R9 + 2, _, R9, _, C9),
    list_rec(H10 + H10, H10, _, _, C10),
    list_rec(H11 * H11, H11, _, _, C11),
    list_rec(R12 * R12, _, R12, _, C12),
    list_rec(H13 - H13, H13, _, _, C13),
    list_rec(H14 // R14, H14, R14, _, C14),
    list_rec(H15 + 2 * _, H15, _, _, C15),
    list_rec(R16, _, R16, _, C16),
    findall(Label-R,
        (   member(Label-Clauses, [
                'R1 + 1'-[B, C1], '1 + R1'-[B, C2], 'H + R1'-[B, C3], 'R1 + H'-[B, C4],
                'H - R1'-[B, C5], 'H * R1'-[B, C6],
                'base -5'-[(rattle_list_probe([], -5) :- true), C5],
                'R1 - H'-[B, C7], 'R1 * H'-[B, C8], 'R1 + 2'-[B, C9], 'H + H'-[B, C10],
                'H * H'-[B, C11], 'R1 * R1'-[B, C12], 'H - H'-[B, C13],
                'H // R1'-[B, C14], 'H + 2 * X'-[B, C15], 'R1'-[B, C16],
                'base variable'-[(rattle_list_probe([], _) :- true), C3],
                'base 0.0'-[(rattle_list_probe([], 0.0) :- true), C3],
                'base atom'-[(rattle_list_probe([], zero) :- true), C3],
                'two base clauses'-[B, (rattle_list_probe([_], 1) :- true), C3],
                'extra goal'-[B, (rattle_list_probe([Ha|Ta], Ra) :- Ha > 0, rattle_list_probe(Ta, Ra1), Ra is Ha + Ra1)],
                'combine before call'-[B, (rattle_list_probe([Hb|Tb], Rb) :- Rb is Hb + Rb1, rattle_list_probe(Tb, Rb1))],
                'call on the whole list'-[B, (rattle_list_probe([Hc|Tc], Rc) :- rattle_list_probe([Hc|Tc], Rc1), Rc is Hc + Rc1)],
                'result is R1'-[B, (rattle_list_probe([Hd|Td], _Rd) :- rattle_list_probe(Td, Rd1), Rd1 is Hd + Rd1)],
                'base on a non-empty list'-[(rattle_list_probe([0], 0) :- true), C3]]),
            probe_list(Clauses, R)
        ),
        Rs),
    Want = ['R1 + 1'-emitted, '1 + R1'-emitted, 'H + R1'-emitted, 'R1 + H'-emitted,
            'H - R1'-emitted, 'H * R1'-emitted, 'base -5'-emitted,
            'R1 - H'-emitted, 'R1 * H'-emitted, 'R1 + 2'-emitted, 'H + H'-emitted,
            'H * H'-emitted, 'R1 * R1'-emitted, 'H - H'-emitted,
            'H // R1'-refused, 'H + 2 * X'-refused, 'R1'-refused,
            'base variable'-refused, 'base 0.0'-refused, 'base atom'-refused,
            'two base clauses'-refused, 'extra goal'-refused, 'combine before call'-refused,
            'call on the whole list'-refused, 'result is R1'-refused,
            'base on a non-empty list'-refused],
    (   Rs == Want ->  pass(T) ;   fail_test(T, Rs) ).

% A base outside i64 is refused with its own error, since it is emitted as an
% i64 literal.
test_list_fold_base_refused :-
    T = 'Rattle: a right fold whose base is outside i64 is refused',
    Big is 9223372036854775807 + 1,
    retractall(rattle_list_probe(_, _)),
    assertz(rattle_list_probe([], Big)),
    assertz((rattle_list_probe([H|T0], R) :- rattle_list_probe(T0, R1), R is H + R1)),
    call_cleanup(
        catch(( rattle_target:compile_predicate(rattle_list_probe/2, [rattle_form(dialect)], _), Res = emitted ),
              error(domain_error(rattle_base, Big), _), Res = refused),
        retractall(rattle_list_probe(_, _))),
    (   Res == refused ->  pass(T) ;   fail_test(T, Res) ).

% A same-named predicate in another module is not the self-call (dot's reviews
% of #4552): dispatch refuses it, and so does the hook given its clauses directly,
% whether the call or the whole body is qualified.
:- dynamic rattle_other_mod:rattle_list_probe/2.
test_list_fold_other_module :-
    T = 'Rattle: a call to a same-named predicate in another module is not taken for the self-call',
    B = (rattle_list_probe([], 0) :- true),
    Rec = (rattle_list_probe([H|T0], R) :- rattle_other_mod:rattle_list_probe(T0, R1), R is H + R1),
    probe_list([B, Rec], Res),
    Head = rattle_list_probe([H2|T2], R2),
    Body = (rattle_other_mod:rattle_list_probe(T2, R12), R2 is H2 + R12),
    UBody = (user:rattle_list_probe(T2, R12), R2 is H2 + R12),
    WBody = rattle_other_mod:(rattle_list_probe(T2, R12), R2 is H2 + R12),
    UWBody = user:(rattle_list_probe(T2, R12), R2 is H2 + R12),
    BaseC = [clause(rattle_list_probe([], 0), true)],
    b_setval(rattle_hook_options, [rattle_form(dialect)]),
    (   Res == refused,
        \+ linear_recursion:compile_linear_pattern(rattle, "rattle_list_probe", 2, BaseC, [clause(Head, Body)], false, standard, _),
        \+ linear_recursion:compile_linear_pattern(rattle, "rattle_list_probe", 2, BaseC, [clause(Head, WBody)], false, standard, _),
        linear_recursion:compile_linear_pattern(rattle, "rattle_list_probe", 2, BaseC, [clause(Head, UBody)], false, standard, Code),
        sub_string(Code, _, _, _, "acc = item + acc;"),
        linear_recursion:compile_linear_pattern(rattle, "rattle_list_probe", 2, BaseC, [clause(Head, UWBody)], false, standard, _)
    ->  pass(T) ;   fail_test(T, Res) ).

test_list_fold_renamed :-
    T = 'Rattle: a renamed right fold gets its own name; ghost is mapped, driver_input refused',
    (   with_list_shape(ghost, rattle_target:compile_predicate(ghost/2, [rattle_form(dialect), items([2])], Ghost)),
        sub_string(Ghost, _, _, _, "fn ghost_(items: &[i64]) -> i64 {"),
        sub_string(Ghost, _, _, _, "println!(\"{}\", ghost_(&items));"),
        with_list_shape(driver_input,
            catch(( rattle_target:compile_predicate(driver_input/2, [rattle_form(dialect)], _), R = emitted ),
                  error(domain_error(rattle_predicate_name, driver_input), _), R = refused)),
        R == refused
    ->  pass(T) ;   fail_test(T, 'renamed right fold code wrong') ).

with_list_shape(Name, Goal) :-
    H1 =.. [Name, [], 0],
    H2 =.. [Name, [H|T], R], C2 =.. [Name, T, R1],
    assertz(H1), assertz((H2 :- C2, R is H + R1)),
    functor(G, Name, 2),
    call_cleanup(Goal, retractall(G)).

test_maraca_list_fold :-
    maraca_check('Rattle: right-fold .rs forms parse (maraca-pl)',
        forall(list_fold_case(Pred, _, _, _),
            ( list_code(Pred/2, [items([4, 5])], F), parses(F),
              list_code(Pred/2, [input(args)], A), parses(A) ))).

test_driver_right_totals_spec :-
    T = 'Rattle: the right-total driver refuses an unknown step or a base outside i64',
    Big is 9223372036854775807 + 1,
    (   catch(rattle_driver_main(dialect, i64_list_right_totals(div, 0), "f()", _),
              error(domain_error(rattle_fold_step, div), _), C1 = true), C1 == true,
        catch(rattle_driver_main(dialect, i64_list_right_totals(add, Big), "f()", _),
              error(domain_error(rattle_base, Big), _), C2 = true), C2 == true
    ->  pass(T) ;   fail_test(T, 'bad spec accepted') ).

% Pred-Accepted-Refused: lists given as driver arguments. The accepted ones
% must print what SWI gives; the refused ones (a running value of the right fold
% leaves i64, or a part isn't an i64) must exit 2 with no output.
% "9223372036854775807,2,0" is accepted (from the right: 0, 0, 0), though it
% overflows left to right; "0,9223372036854775807,2" is refused, though its
% result is 0, since the running value 9223372036854775807 * 2 leaves i64.
list_fold_driver_cases(list_length, ["", "7", "1,2,3", "-4,0,9223372036854775807,5"], ["x", "1,,2"]).
list_fold_driver_cases(sum_right,
    ["", "3,-2,5", "9223372036854775807,1,-1", "-9223372036854775808,0"],
    ["1,9223372036854775807", "-1,-9223372036854775808", "1.5"]).
list_fold_driver_cases(sub_right,
    ["", "10,3", "5,4,3,2", "-1,-9223372036854775807"],
    ["1,-9223372036854775807", "0,-9223372036854775808", "9223372036854775807,-1"]).
list_fold_driver_cases(mul_right,
    ["", "2,3,4", "-4611686018427387904,2", "9223372036854775807,2,0"],
    ["4611686018427387904,2", "3,3074457345618258603", "0,9223372036854775807,2"]).
list_fold_driver_cases(len_from_max, [""], ["7", "1,2"]).

test_list_fold_swi :-
    T = 'Rattle: right-fold drivers match SWI and refuse running values outside i64 (overflow checks on and -O)',
    (   process_which(rustc)
    ->  forall(list_fold_driver_cases(Pred, Accept, Refuse),
            (   list_code(Pred/2, [input(args)], Code),
                forall(member(Flags, [['-C', 'overflow-checks=on'], ['-O', '-C', 'overflow-checks=off']]),
                    with_built_flags(Code, rattle_list, Flags, Bin,
                        list_fold_cases(Bin, Pred, Accept, Refuse, Flags, T), T)) ))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

list_fold_cases(Bin, Pred, Accept, Refuse, Flags, T) :-
    findall(Arg-Got,
        (   member(Arg, Accept),
            arg_list(Arg, Items),
            Goal =.. [Pred, Items, Expected], call(Goal),
            run_bin(Bin, [Arg], S, O),
            \+ ( S == exit(0), number_string(Got0, O), Got0 =:= Expected ),
            Got = S-O-Expected
        ),
        Bad),
    findall(Arg-S-O, ( member(Arg, Refuse), run_bin(Bin, [Arg], S, O), \+ ( S == exit(2), O == "" ) ), BadRefuse),
    run_bin(Bin, [], SM, OM),
    (   Bad == [], BadRefuse == [], SM == exit(2), OM == ""
    ->  format('[PASS] ~w (~w, ~w)~n', [T, Pred, Flags])
    ;   fail_test(T, cases(Pred, Flags, Bad, BadRefuse, SM-OM))
    ).

arg_list("", []) :- !.
arg_list(Arg, Items) :-
    split_string(Arg, ",", " ", Parts),
    maplist([P, N]>>number_string(N, P), Parts, Items).

% The plan's check for swapped operands and the wrong order: items [10, 3] from
% base 1 give 10 - (3 - 1) = 8; a left fold would give (1 - 10) - 3 = -12 and
% swapped operands (3 - 1) ... give other values.
test_list_fold_sub_order :-
    T = 'Rattle: sub_right on [10, 3] from base 1 gives 10 - (3 - 1) = 8, as SWI does',
    (   process_which(rustc)
    ->  list_code(sub_right/2, [items([10, 3])], Code),
        with_built(Code, rattle_subr, Bin,
            (   run_bin(Bin, [], S, O), sub_right([10, 3], Expected),
                (   Expected =:= 8, S == exit(0), O == "8"
                ->  pass(T) ;   fail_test(T, got(S, O, Expected)) ) ), T)
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

test_list_fold_fixed_swi :-
    T = 'Rattle: fixed right-fold mains build with rustc and match SWI',
    (   process_which(rustc)
    ->  forall(( list_fold_case(Pred, _, _, _), member(Items, [[], [4, 5], [3, -7, 2]]) ),
            (   list_code(Pred/2, [items(Items)], Code),
                Goal =.. [Pred, Items, Expected], call(Goal),
                with_built(Code, rattle_listf, Bin,
                    (   run_bin(Bin, [], S, O),
                        (   S == exit(0), number_string(Got, O), Got =:= Expected
                        ->  format('[PASS] ~w (~w, ~w)~n', [T, Pred, Items])
                        ;   fail_test(T, mismatch(Pred, Items, S, O, Expected)) ) ), T) ))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

% Stage 2, S2.4: test_fib/2 and test_tree_fib/2, two calls on N - 1 and N - 2,
% emitted as a loop over two running values that stops at Fib n: the .rs form
% with the domain 0..92 checked by main, and the plain form with that domain
% as its requires (test_fib_plain and after). test_fib/2 is exponential in SWI, so
% the large cases are checked against fib_iter/2, which is itself checked
% against test_fib/2 on 0..20.
:- dynamic test_tree_fib/2, rattle_tree_mul/2, rattle_fib_probe/2.
test_tree_fib(0, 0).
test_tree_fib(1, 1).
test_tree_fib(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, test_tree_fib(N1, F1), test_tree_fib(N2, F2), F is F1 + F2.
% F1 * F2 + 1: two calls, recognised as tree recursion, refused.
rattle_tree_mul(0, 0).
rattle_tree_mul(1, 1).
rattle_tree_mul(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, rattle_tree_mul(N1, F1), rattle_tree_mul(N2, F2), F is F1 * F2 + 1.

fib_iter(N, F) :- fib_iter(N, 0, 1, F).
fib_iter(0, A, _, A) :- !.
fib_iter(N, A, B, F) :- N > 0, N1 is N - 1, C is A + B, fib_iter(N1, B, C, F).

fib_code(Pred, Opts, Code) :-
    rattle_target:compile_predicate(Pred/2, [rattle_form(dialect)|Opts], Code).

fib_loop(Name, Loop) :-
    format(string(Loop),
        "fn ~w(n: i64) -> i64 {\n    let mut prev: i64 = 1;\n    let mut curr: i64 = 0;\n    for _ in 0..n {\n        let next = prev + curr;\n        prev = curr;\n        curr = next;\n    }\n    curr\n}\n",
        [Name]).

test_fib_max :-
    T = 'Rattle: 92 is the largest n whose Fib n fits in an i64; fib_iter agrees with test_fib on 0..20',
    rattle_target:rattle_fib_max(Max),
    (   Max == 92, fib_iter(92, F92), F92 =< 9223372036854775807,
        fib_iter(93, F93), F93 > 9223372036854775807,
        forall(between(0, 20, N), ( test_fib(N, A), fib_iter(N, B), A =:= B ))
    ->  pass(T) ;   fail_test(T, Max) ).

test_fib_golden :-
    T = 'Rattle: test_fib/2 dialect form with input(args) matches golden file',
    fib_code(test_fib, [input(args)], Code),
    read_file_to_string('tests/fixtures/rattle/test_fib_args.rs', Golden, [encoding(utf8)]),
    (   Code == Golden -> pass(T) ;   fail_test(T, 'differs from tests/fixtures/rattle/test_fib_args.rs') ).

test_fib_dialect :-
    forall(member(Pred, [test_fib, test_tree_fib]),
        (   format(atom(T), 'Rattle: ~w/2 gets its .rs form through the multi-call hook, fixed and args, lint clean', [Pred]),
            fib_loop(Pred, Loop),
            (   rattle_compile_pattern(Pred/2, [rattle_form(dialect)], multicall_linear_recursion, _),
                fib_code(Pred, [n(10)], F),
                fib_code(Pred, [], F0),
                fib_code(Pred, [input(args)], A),
                sub_string(F, _, _, _, Loop), sub_string(A, _, _, _, Loop),
                format(string(FCall), "println!(\"{}\", ~w(10));", [Pred]), sub_string(F, _, _, _, FCall),
                format(string(F0Call), "println!(\"{}\", ~w(0));", [Pred]), sub_string(F0, _, _, _, F0Call),
                sub_string(A, _, _, _, "if driver_input < 0 || driver_input > 92 {"),
                format(string(ACall), "println!(\"{}\", ~w(driver_input));", [Pred]), sub_string(A, _, _, _, ACall),
                \+ sub_string(F, _, _, _, "requires"), \+ sub_string(A, _, _, _, "#[unconfined]"),
                \+ sub_string(A, _, _, _, "HashMap"),
                lint_rattle_source(F, [form(dialect)], []), allowlist_problems(F, []),
                lint_rattle_source(A, [form(dialect)], []), allowlist_problems(A, [])
            ->  pass(T) ;   fail_test(T, 'bad .rs form') ) )).

% S2.4's plain form: the library function with its contract, and the specs
% that define FibSpec, as golden files. test_tree_fib/2 gets the same function
% under its own name, and the same specs, named after the shape.
fib_plain(Code, Specs) :-
    rattle_target:compile_predicate(test_fib/2, [], Code),
    rattle_specs(test_fib/2, Specs).

test_fib_plain :-
    T = 'Rattle: test_fib/2 plain form and specs match golden files, lint clean',
    (   rattle_compile_pattern(test_fib/2, [], multicall_linear_recursion, _),
        fib_plain(Code, Specs),
        read_file_to_string('tests/fixtures/rattle/test_fib.rt', GoldenRt, [encoding(utf8)]),
        read_file_to_string('tests/fixtures/rattle/test_fib_specs.antt', GoldenAntt, [encoding(utf8)]),
        Code == GoldenRt, Specs == GoldenAntt,
        sub_string(Code, _, _, _, "requires { pos 0 ≤ℤ n × n ≤ℤ pos 92 }"),
        sub_string(Code, _, _, _, "ensures { result ≡ specs.FibSpec n }"),
        sub_string(Code, _, _, _, "    for _ in 1..=n {\n        let next: i64 = prev + curr;\n        prev = curr;\n        curr = next;\n    }\n    curr\n"),
        sub_string(Specs, _, _, _, "FibNat (suc (suc k)) = FibNat (suc k) +ℤ FibNat k\n"),
        sub_string(Code, _, _, _, "EXPERIMENTAL"), sub_string(Specs, _, _, _, "EXPERIMENTAL"),
        \+ sub_string(Code, _, _, _, "fn main"),
        rattle_target:compile_predicate(test_fib/2, [rattle_form(plain), input(args)], Code),
        lint_rattle_source(Code, [], []), allowlist_problems(Code, []),
        rattle_target:compile_predicate(test_tree_fib/2, [], Tree),
        sub_string(Tree, _, _, _, "pub fn test_tree_fib(n: i64) -> i64"),
        rattle_specs(test_tree_fib/2, TreeSpecs),
        sub_string(TreeSpecs, _, _, 0, Tail), sub_string(Specs, _, _, 0, Tail),
        sub_string(Specs, B, _, _, "\nfrom Prim"), sub_string(Specs, B, _, 0, Tail)
    ->  pass(T) ;   fail_test(T, 'plain form or specs differ from tests/fixtures/rattle, or lint problem') ).

test_maraca_fib_plain :-
    maraca_check('Rattle: test_fib/2 plain form and specs parse (maraca-pl)',
        ( fib_plain(Code, Specs), parses(Code),
          antt_syntax:antt_check_text(Specs, R),
          ( R == ok -> true ; format('  maraca-pl (Fibonacci specs): ~w~n', [R]), fail ) )).

% The search on the Fibonacci contract, against the Prolog source: test_fib/2
% itself on 0..20, fib_iter/2 above that (test_fib_max checks the two agree).
fib_source([N], F) :- ( N =< 20 -> test_fib(N, F) ; fib_iter(N, F) ).
% A source that differs at n = 7 only, so the search must compare with it.
fib_source_off([N], F) :- fib_source([N], F0), ( N =:= 7 -> F is F0 + 1 ; F = F0 ).

fib_search(Source, CodeEdits, SpecsEdits, Opts, Report) :-
    fib_plain(Code0, Specs0),
    foldl(edit, CodeEdits, Code0, Code),
    foldl(edit, SpecsEdits, Specs0, Specs),
    append(Opts, [runs(2000), seed(1)], Opts1),
    contract_search(Code, Specs, Source, Opts1, Report).

test_fib_contract_search :-
    maraca_check('Rattle: no counter-example to the test_fib/2 contracts',
        ( fib_search(fib_source, [], [], [], R),
          (   R = report(stats(N, Held, Refused, Stronger), []), Held > 0
          ->  format('  ~d sampled inputs: requires held on ~d, refused ~d (~d of those the code would handle)~n',
                     [N, Held, Refused, Stronger])
          ;   format('  ~q~n', [R]), fail
          ) )).

% The domain has 93 inputs, so every one is checked, with the refusals just
% outside it: 93 overflows; a negative n returns 0 where the Prolog fails, so
% the requires is stronger than the code needs there (a note, not an error).
test_fib_contract_pinned :-
    maraca_check('Rattle: test_fib/2 contracts hold on every n in 0..92; 93 and -1 refused',
        ( fib_plain(Code, Specs),
          forall(between(0, 92, N),
                 (   classify_input(Code, Specs, fib_source, [N], V),
                     ( V == held(ok) -> true ; format('  ~w: ~q~n', [N, V]), fail ) )),
          forall(member([N1]-Want, [[93]-refused(panics), [-1]-refused(stronger),
                                    [9223372036854775807]-refused(panics),
                                    [-9223372036854775808]-refused(stronger)]),
                 (   classify_input(Code, Specs, fib_source, [N1], V1),
                     ( V1 == Want -> true ; format('  ~w: expected ~q, got ~q~n', [N1, Want, V1]), fail ) )) )).

fib_search_finds(Label, Source, CodeEdits, SpecsEdits, Opts, Expected) :-
    format(atom(T), 'Rattle: search finds ~w (test_fib/2)', [Label]),
    maraca_check(T,
        ( fib_search(Source, CodeEdits, SpecsEdits, Opts, R),
          (   R = report(_, Cexs), memberchk(Expected, Cexs) -> true
          ;   format('  expected ~q, got ~q~n', [Expected, R]), fail
          ) )).

% Rule 5's mutants: a requires that admits 93, no lower bound, a spec with
% another base or step, a body with another seed or step; then a source that
% differs, so the comparison with the Prolog is live.
test_fib_contract_finds :-
    fib_search_finds('the overflow when the requires admits 93', fib_source,
        ["pos 92"-"pos 93"], [], [],
        cex(panic_under_requires, [93], overflow(add))),
    fib_search_finds('the negative n when the requires has no lower bound', fib_source,
        ["pos 0 ≤ℤ n × "-""], [], [],
        cex(source_mismatch, [-1], result(0, source(failed)))),
    fib_search_finds('a spec with the base value FibNat (suc zero) = pos 2', fib_source,
        [], ["FibNat (suc zero) = pos 1"-"FibNat (suc zero) = pos 2"], [],
        cex(ensures_violated, [1], result(1))),
    fib_search_finds('a spec that adds FibNat (suc k) twice', fib_source,
        [], ["FibNat (suc k) +ℤ FibNat k"-"FibNat (suc k) +ℤ FibNat (suc k)"], [],
        cex(ensures_violated, [2], result(1))),
    fib_search_finds('a body that starts curr at 1', fib_source,
        ["let mut curr: i64 = 0;"-"let mut curr: i64 = 1;"], [], [],
        cex(ensures_violated, [0], result(1))),
    fib_search_finds('a body that adds prev to itself', fib_source,
        ["let next: i64 = prev + curr;"-"let next: i64 = prev + prev;"], [], [],
        cex(ensures_violated, [1], result(2))),
    fib_search_finds('a result that differs from the Prolog source', fib_source_off,
        [], [], [],
        cex(source_mismatch, [7], result(13, source(14)))).

% The rewrite check (R3): T4 turns the loop into the value of the recurrence
% from (0, 1), and the specs' FibNat into the same, for every n the requires
% allows; theorem_samples checks T4 on all of them.
test_fib_rewrite_check :-
    maraca_check('Rattle: rewrite of test_fib/2 by T4 matches its ensures, checked on every n in 0..92',
        ( fib_plain(Code, Specs),
          rewrite_check(Code, Specs, [], R),
          R = rewrite(matched, [t4(_), t4_specs(_)]),
          rewrite_claim(R, "rewrite matched under checker rules; not Rattle-proved"),
          theorem_samples(Code, Specs, [], S),
          S = samples(stats(_, 93), [], checked(every(0, 92), _)) )),
    maraca_check('Rattle: rewrite claims nothing for a Fibonacci mutant (a loop from 0)',
        ( fib_plain(Code2, Specs2),
          foldl(edit, ["for _ in 1..=n"-"for _ in 0..=n"], Code2, Code3),
          rewrite_check(Code3, Specs2, [], R2),
          R2 = rewrite(not_shown(does_not_apply(t4, [two_value_range(loop)])), []) )).

test_fib_fixed_refused :-
    T = 'Rattle: fixed Fibonacci main refuses n outside 0..92 and an unknown input at generation',
    (   fib_code(test_fib, [n(92)], _),
        catch(fib_code(test_fib, [n(93)], _), error(domain_error(rattle_fib_n, 93), _), C1 = true), C1 == true,
        catch(fib_code(test_fib, [n(-1)], _), error(domain_error(rattle_fib_n, -1), _), C2 = true), C2 == true,
        catch(fib_code(test_fib, [n(ten)], _), error(type_error(integer, ten), _), C3 = true), C3 == true,
        catch(fib_code(test_fib, [input(stdin)], _), error(domain_error(rattle_input, stdin), _), C4 = true), C4 == true
    ->  pass(T) ;   fail_test(T, 'out-of-domain n or unknown input accepted') ).

% Assert Clauses as rattle_fib_probe/2, try its .rs form, then remove them.
probe_fib(Clauses, Result) :-
    retractall(rattle_fib_probe(_, _)),
    forall(member(C, Clauses), assertz(C)),
    call_cleanup(
        catch(( rattle_target:compile_predicate(rattle_fib_probe/2, [rattle_form(dialect)], _), Result = emitted ),
              error(domain_error(rattle_supported_predicate, rattle_fib_probe/2), _), Result = refused),
        retractall(rattle_fib_probe(_, _))).

% fib_rec(+N, +F, +Body, -Clause): rattle_fib_probe(N, F) :- Body.
fib_rec(N, F, Body, (rattle_fib_probe(N, F) :- Body)).

% Two calls in their exact shape only: Fibonacci's, and since G2 other base
% values, F1 * F2, F1 - F2, and the steps or calls in another order (test_g2_shapes
% has the rest of G2's). The accepted shapes go through the same
% probe, so a refusal below isn't the probe failing for another reason.
test_fib_shapes :-
    T = 'Rattle: two calls on N - 1 and N - 2 accepted only in their exact shape',
    B0 = (rattle_fib_probe(0, 0) :- true),
    B1 = (rattle_fib_probe(1, 1) :- true),
    fib_rec(Na, Fa, (Na > 1, Na1 is Na - 1, Na2 is Na - 2, rattle_fib_probe(Na1, Fa1), rattle_fib_probe(Na2, Fa2), Fa is Fa1 + Fa2), Ca),
    fib_rec(Nb, Fb, (Nb > 1, Nb1 is Nb - 1, Nb2 is Nb - 2, rattle_fib_probe(Nb1, Fb1), rattle_fib_probe(Nb2, Fb2), Fb is Fb2 + Fb1), Cb),
    fib_rec(Nc, Fc, (Nc > 1, Nc1 is Nc + -1, Nc2 is Nc + -2, rattle_fib_probe(Nc1, Fc1), rattle_fib_probe(Nc2, Fc2), Fc is Fc1 + Fc2), Cc),
    fib_rec(Nd, Fd, (Nd > 0, Nd1 is Nd - 1, Nd2 is Nd - 2, rattle_fib_probe(Nd1, Fd1), rattle_fib_probe(Nd2, Fd2), Fd is Fd1 + Fd2), Cd),
    fib_rec(Ne, Fe, (Ne >= 2, Ne1 is Ne - 1, Ne2 is Ne - 2, rattle_fib_probe(Ne1, Fe1), rattle_fib_probe(Ne2, Fe2), Fe is Fe1 + Fe2), Ce),
    fib_rec(Nf, Ff, (Nf1 is Nf - 1, Nf2 is Nf - 2, rattle_fib_probe(Nf1, Ff1), rattle_fib_probe(Nf2, Ff2), Ff is Ff1 + Ff2), Cf),
    fib_rec(Ng, Fg, (Ng > 1, Ng1 is Ng - 1, Ng2 is Ng - 3, rattle_fib_probe(Ng1, Fg1), rattle_fib_probe(Ng2, Fg2), Fg is Fg1 + Fg2), Cg),
    fib_rec(Nh, Fh, (Nh > 1, Nh1 is Nh - 1, Nh2 is Nh - 2, rattle_fib_probe(Nh2, Fh2), rattle_fib_probe(Nh1, Fh1), Fh is Fh1 + Fh2), Ch),
    fib_rec(Ni, Fi, (Ni > 1, Ni2 is Ni - 2, Ni1 is Ni - 1, rattle_fib_probe(Ni1, Fi1), rattle_fib_probe(Ni2, Fi2), Fi is Fi1 + Fi2), Ci),
    fib_rec(Nj, Fj, (Nj > 1, Nj1 is Nj - 1, Nj2 is Nj - 2, rattle_fib_probe(Nj1, Fj1), rattle_fib_probe(Nj2, Fj2), Fj is Fj1 * Fj2), Cj),
    fib_rec(Nk, Fk, (Nk > 1, Nk1 is Nk - 1, Nk2 is Nk - 2, rattle_fib_probe(Nk1, Fk1), rattle_fib_probe(Nk2, _), Fk is Fk1 + Fk1), Ck),
    fib_rec(Nl, Fl, (Nl > 1, Nl1 is Nl - 1, Nl2 is Nl - 2, rattle_fib_probe(Nl1, Fl1), rattle_fib_probe(Nl2, Fl2), Fl is Fl1 - Fl2), Cl),
    fib_rec(Nm, Fm, (Nm > 1, Nm < 100, Nm1 is Nm - 1, Nm2 is Nm - 2, rattle_fib_probe(Nm1, Fm1), rattle_fib_probe(Nm2, Fm2), Fm is Fm1 + Fm2), Cm),
    fib_rec(No, Fo, (No > 1, No1 is No - 1, No2 is No - 2, rattle_fib_probe(No1, Fo1), rattle_fib_probe(No2, Fo2), Fo is Fo1 + Fo2 + 1), Co),
    fib_rec(Np, Fp, (Np > 1, Np1 is Np - 1, _Np2 is Np - 2, rattle_fib_probe(Np1, Fp1), rattle_fib_probe(Np1, Fp2), Fp is Fp1 + Fp2), Cp),
    fib_rec(Nq, Fq, (Nq > 1, Nq1 is Nq - 1, Nq2 is Nq - 2, rattle_other_mod:rattle_fib_probe(Nq1, Fq1), rattle_fib_probe(Nq2, Fq2), Fq is Fq1 + Fq2), Cq),
    findall(Label-R,
        (   member(Label-Clauses, [
                'canonical'-[B0, B1, Ca],
                'F2 + F1'-[B0, B1, Cb],
                'N + -1, N + -2'-[B0, B1, Cc],
                'base clauses swapped'-[B1, B0, Ca],
                'base p(0, 1)'-[(rattle_fib_probe(0, 1) :- true), B1, Ca],
                'base p(1, 2)'-[B0, (rattle_fib_probe(1, 2) :- true), Ca],
                'base p(1, 1.0)'-[B0, (rattle_fib_probe(1, 1.0) :- true), Ca],
                'one base clause'-[B0, Ca],
                'third base clause'-[B0, B1, (rattle_fib_probe(2, 1) :- true), Ca],
                'guard N > 0'-[B0, B1, Cd],
                'guard N >= 2'-[B0, B1, Ce],
                'no guard'-[B0, B1, Cf],
                'N - 3'-[B0, B1, Cg],
                'calls swapped'-[B0, B1, Ch],
                'steps swapped'-[B0, B1, Ci],
                'F1 * F2'-[B0, B1, Cj],
                'F1 + F1'-[B0, B1, Ck],
                'F1 - F2'-[B0, B1, Cl],
                'extra goal'-[B0, B1, Cm],
                'F1 + F2 + 1'-[B0, B1, Co],
                'both calls on N1'-[B0, B1, Cp],
                'call in another module'-[B0, B1, Cq],
                'two recursive clauses'-[B0, B1, Ca, Cb]]),
            probe_fib(Clauses, R)
        ),
        Rs),
    Want = ['canonical'-emitted, 'F2 + F1'-emitted, 'N + -1, N + -2'-emitted,
            'base clauses swapped'-emitted,
            'base p(0, 1)'-emitted, 'base p(1, 2)'-emitted, 'base p(1, 1.0)'-refused,
            'one base clause'-refused, 'third base clause'-refused,
            'guard N > 0'-refused, 'guard N >= 2'-refused, 'no guard'-refused, 'N - 3'-refused,
            'calls swapped'-emitted, 'steps swapped'-emitted, 'F1 * F2'-emitted,
            'F1 + F1'-refused, 'F1 - F2'-emitted, 'extra goal'-refused, 'F1 + F2 + 1'-refused,
            'both calls on N1'-refused, 'call in another module'-refused,
            'two recursive clauses'-refused],
    (   Rs == Want ->  pass(T) ;   fail_test(T, Rs) ).

% A renamed Fibonacci shape gets its own name; a Rattle reserved word gets a
% trailing _, and a name main uses is refused.
with_fib_shape(Name, Goal) :-
    H0 =.. [Name, 0, 0], H1 =.. [Name, 1, 1],
    H2 =.. [Name, N, F], C1 =.. [Name, N1, F1], C2 =.. [Name, N2, F2],
    assertz(H0), assertz(H1),
    assertz((H2 :- N > 1, N1 is N - 1, N2 is N - 2, C1, C2, F is F1 + F2)),
    functor(G, Name, 2),
    call_cleanup(Goal, retractall(G)).

test_fib_renamed :-
    T = 'Rattle: a renamed Fibonacci shape gets its own name; ghost is mapped, driver_input refused',
    (   with_fib_shape(ghost, rattle_target:compile_predicate(ghost/2, [rattle_form(dialect), n(3)], Ghost)),
        sub_string(Ghost, _, _, _, "fn ghost_(n: i64) -> i64 {"),
        sub_string(Ghost, _, _, _, "println!(\"{}\", ghost_(3));"),
        with_fib_shape(driver_input,
            catch(( rattle_target:compile_predicate(driver_input/2, [rattle_form(dialect)], _), R = emitted ),
                  error(domain_error(rattle_predicate_name, driver_input), _), R = refused)),
        R == refused
    ->  pass(T) ;   fail_test(T, 'renamed Fibonacci code wrong') ).

test_maraca_fib :-
    maraca_check('Rattle: Fibonacci .rs forms parse (maraca-pl)',
        ( fib_code(test_fib, [n(10)], F), parses(F), fib_code(test_fib, [input(args)], A), parses(A) )).

% The driver build on the whole domain, and its refusals, with overflow checks
% on (which would panic if the loop computed Fib 93 for n = 92) and optimized
% without them.
test_fib_swi :-
    T = 'Rattle: Fibonacci driver matches SWI on 0..92 and refuses outside it (overflow checks on and -O)',
    (   process_which(rustc)
    ->  fib_code(test_fib, [input(args)], Code),
        forall(member(Flags, [['-C', 'overflow-checks=on'], ['-O', '-C', 'overflow-checks=off']]),
            with_built_flags(Code, rattle_fib, Flags, Bin, fib_cases(Bin, Flags, T), T))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

fib_cases(Bin, Flags, T) :-
    findall(N-Got,
        (   between(0, 92, N), number_string(N, Arg),
            run_bin(Bin, [Arg], S, O),
            fib_iter(N, Expected),
            \+ ( S == exit(0), number_string(Got0, O), Got0 =:= Expected ),
            Got = S-O
        ),
        Bad),
    findall(Arg-S-O, ( member(Arg, ["93", "-1", "9223372036854775807", "abc", "2.0"]), run_bin(Bin, [Arg], S, O) ), Rs),
    run_bin(Bin, [], SM, OM),
    (   Bad == [],
        forall(member(_-S-O, Rs), ( S == exit(2), O == "" )),
        SM == exit(2), OM == ""
    ->  format('[PASS] ~w (~w)~n', [T, Flags])
    ;   fail_test(T, cases(Flags, Bad, Rs, SM-OM))
    ).

test_fib_fixed_swi :-
    T = 'Rattle: fixed Fibonacci main builds with rustc and matches SWI',
    (   process_which(rustc)
    ->  forall(member(N, [0, 1, 2, 10, 92]),
            (   fib_code(test_fib, [n(N)], Code), fib_iter(N, Expected),
                with_built(Code, rattle_fibf, Bin,
                    (   run_bin(Bin, [], S, O),
                        (   S == exit(0), number_string(Got, O), Got =:= Expected
                        ->  format('[PASS] ~w (n = ~w)~n', [T, N])
                        ;   fail_test(T, mismatch(N, S, O, Expected)) ) ), T) ))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

% Stage 2, S2.5: two mutually recursive predicates on a number (is_even/1 and
% is_odd/1), the .rs form: one bool function per predicate, each a loop that
% alternates between the two while counting n down, and one driver over the
% whole i64 range. The plain form (the usual pair only) is below,
% test_mutual_plain and after.
mutual_code(Pred, Opts, Code) :-
    rattle_target:compile_predicate(Pred/1, [rattle_form(dialect)|Opts], Code).

% The loop of the canonical pair, as the function for Pred starts it.
mutual_loop(Fn, Start, Loop) :-
    format(string(Loop),
"fn ~w(n: i64) -> bool {
    let mut k: i64 = n;
    let mut at_is_even: bool = ~w;
    loop {
        if at_is_even {
            if k == 0 {
                return true;
            }
            if k <= 0 {
                return false;
            }
        } else {
            if k <= 0 {
                return false;
            }
        }
        k = k - 1;
        at_is_even = !at_is_even;
    }
}
", [Fn, Start]).

test_mutual_golden :-
    T = 'Rattle: is_even/1 dialect form with input(args) matches golden file',
    mutual_code(is_even, [input(args)], Code),
    read_file_to_string('tests/fixtures/rattle/is_even_args.rs', Golden, [encoding(utf8)]),
    (   Code == Golden -> pass(T) ;   fail_test(T, 'differs from tests/fixtures/rattle/is_even_args.rs') ).

test_mutual_dialect :-
    T = 'Rattle: is_even/1 and is_odd/1 get their .rs form through the mutual hook, fixed and args, lint clean',
    mutual_loop(is_even, true, EvenLoop),
    mutual_loop(is_odd, false, OddLoop),
    (   rattle_compile_pattern(is_even/1, [rattle_form(dialect)], mutual_recursion, _),
        rattle_compile_pattern(is_odd/1, [rattle_form(dialect)], mutual_recursion, _),
        mutual_code(is_even, [n(7)], F),
        mutual_code(is_even, [], F0),
        mutual_code(is_even, [input(args)], A),
        sub_string(F, _, _, _, EvenLoop), sub_string(F, _, _, _, OddLoop),
        sub_string(A, _, _, _, EvenLoop), sub_string(A, _, _, _, OddLoop),
        sub_string(F, _, _, _, "println!(\"{}\", is_even(7));"),
        sub_string(F0, _, _, _, "println!(\"{}\", is_even(0));"),
        sub_string(A, _, _, _, "println!(\"{}\", is_even(driver_input));"),
        \+ sub_string(A, _, _, _, "outside the domain"),
        % The other predicate's function comes second, and main calls the entry.
        mutual_code(is_odd, [n(4)], O),
        sub_string(O, BOdd, _, _, "fn is_odd("), sub_string(O, BEven, _, _, "fn is_even("), BOdd < BEven,
        sub_string(O, _, _, _, "let mut at_is_odd: bool = true;"),
        sub_string(O, _, _, _, "println!(\"{}\", is_odd(4));"),
        % No function calls another: the alternation is the loop's state.
        \+ sub_string(F, _, _, _, "is_odd(k"), \+ sub_string(F, _, _, _, "is_even(k"),
        \+ sub_string(F, _, _, _, "requires"), \+ sub_string(A, _, _, _, "#[unconfined]"),
        forall(member(C, [F, F0, A, O]),
               ( lint_rattle_source(C, [form(dialect)], []), allowlist_problems(C, []) ))
    ->  pass(T) ;   fail_test(T, 'bad .rs form') ).

% S2.5's plain form: one .rt file for the pair, the predicate with the fact
% first whichever is asked for, and the specs (EvenNat, OddNat, EvenSpec,
% OddSpec), as golden files.
mutual_plain(Code, Specs) :-
    rattle_target:compile_predicate(is_even/1, [], Code),
    rattle_specs(is_even/1, Specs).

test_mutual_plain :-
    T = 'Rattle: is_even/1 and is_odd/1 plain form and specs match golden files, one file for the pair, lint clean',
    (   rattle_compile_pattern(is_even/1, [], mutual_recursion, _),
        mutual_plain(Code, Specs),
        read_file_to_string('tests/fixtures/rattle/is_even.rt', GoldenRt, [encoding(utf8)]),
        read_file_to_string('tests/fixtures/rattle/is_even_specs.antt', GoldenAntt, [encoding(utf8)]),
        Code == GoldenRt, Specs == GoldenAntt,
        rattle_target:compile_predicate(is_odd/1, [rattle_form(plain), input(args)], Code),
        rattle_specs(is_odd/1, Specs),
        sub_string(Code, BEven, _, _, "pub fn is_even(n: i64) -> bool"),
        sub_string(Code, BOdd, _, _, "pub fn is_odd(n: i64) -> bool"), BEven < BOdd,
        sub_string(Code, _, _, _, "ensures { result ≡ specs.EvenSpec n }"),
        sub_string(Code, _, _, _, "ensures { result ≡ specs.OddSpec n }"),
        \+ sub_string(Code, _, _, _, "requires"),
        sub_string(Code, _, _, _, "    for _ in 1..=n {\n        at_is_even = !at_is_even;\n    }\n    0 <= n && at_is_even\n"),
        sub_string(Specs, _, _, _, "mutual\n  pub EvenNat : ℕ → Bool\n"),
        sub_string(Code, _, _, _, "EXPERIMENTAL"), sub_string(Specs, _, _, _, "EXPERIMENTAL"),
        \+ sub_string(Code, _, _, _, "fn main"),
        lint_rattle_source(Code, [], []), allowlist_problems(Code, [])
    ->  pass(T) ;   fail_test(T, 'plain form or specs differ from tests/fixtures/rattle, or lint problem') ).

test_maraca_mutual_plain :-
    maraca_check('Rattle: is_even/1 and is_odd/1 plain form and specs parse (maraca-pl)',
        ( mutual_plain(Code, Specs), parses(Code),
          antt_syntax:antt_check_text(Specs, R),
          ( R == ok -> true ; format('  maraca-pl (mutual specs): ~w~n', [R]), fail ) )).

% Compile rattle_mut_a/1's plain form from Clauses: emitted (with Code),
% refused_plain (a pair only the .rs form takes) or refused.
probe_mutual_plain(Clauses, Result, Code) :-
    mutual_probe_clear,
    forall(member(C, Clauses), assertz(C)),
    call_cleanup(
        catch(( rattle_target:compile_predicate(rattle_mut_a/1, [], Code), Result = emitted ),
              error(domain_error(D, rattle_mut_a/1), _),
              ( D == rattle_plain_mutual -> Result = refused_plain ; Result = refused )),
        mutual_probe_clear).

test_mutual_plain_shapes :-
    T = 'Rattle: the plain form takes guards N > 0 and one fact p(0) only, on either predicate',
    A0 = (rattle_mut_a(0) :- true),
    B0 = (rattle_mut_b(0) :- true),
    mutual_rule(rattle_mut_a(Na), (Na > 0, Na1 is Na - 1, rattle_mut_b(Na1)), Ra),
    mutual_rule(rattle_mut_b(Nb), (Nb > 0, Nb1 is Nb - 1, rattle_mut_a(Nb1)), Rb),
    mutual_rule(rattle_mut_b(Nc), (Nc > 1, Nc1 is Nc - 1, rattle_mut_a(Nc1)), Rb1),
    mutual_rule(rattle_mut_a(Nd), (Nd > 0, Nd1 is Nd + -1, rattle_mut_b(Nd1)), RaPlus),
    findall(Label-R,
        (   member(Label-Clauses, [
                'canonical'-[A0, Ra, Rb],
                'N + -1'-[A0, RaPlus, Rb],
                'fact on the other'-[Ra, B0, Rb],
                'is_odd(1) with N > 1'-[A0, Ra, (rattle_mut_b(1) :- true), Rb1],
                'no facts'-[Ra, Rb],
                'both facts'-[A0, Ra, B0, Rb],
                'fact a(2)'-[(rattle_mut_a(2) :- true), Ra, Rb],
                'guard N > 1 on one'-[A0, Ra, Rb1],
                'guard N > 0.5'-[A0, (rattle_mut_a(Ne) :- Ne > 0.5, Ne1 is Ne - 1, rattle_mut_b(Ne1)), Rb]]),
            probe_mutual_plain(Clauses, R, _)
        ),
        Rs),
    Want = ['canonical'-emitted, 'N + -1'-emitted, 'fact on the other'-emitted,
            'is_odd(1) with N > 1'-refused_plain, 'no facts'-refused_plain, 'both facts'-refused_plain,
            'fact a(2)'-refused_plain, 'guard N > 1 on one'-refused_plain,
            'guard N > 0.5'-refused],
    (   Rs == Want,
        % With the fact on rattle_mut_b, its function comes first and states the even spec.
        probe_mutual_plain([Ra, B0, Rb], emitted, Code),
        sub_string(Code, BB, _, _, "pub fn rattle_mut_b(n: i64) -> bool\n    ensures { result ≡ specs.EvenSpec n }"),
        sub_string(Code, BA, _, _, "pub fn rattle_mut_a(n: i64) -> bool\n    ensures { result ≡ specs.OddSpec n }"),
        BB < BA,
        sub_string(Code, _, _, _, "let mut at_rattle_mut_b: bool = false;")
    ->  pass(T) ;   fail_test(T, Rs) ).

% The search on each function's contract, against the Prolog source. The
% loop runs n times and the search's loop fuel is 1000, so n is sampled at
% most 999 (i64_range); the rewrite check (T5, T6) covers every n.
mutual_source(P, [N], R) :- ( call(P, N) -> R = true ; R = false ).
% A source that differs at n = 3 only, so the search must compare with it.
mutual_source_off(P, [N], R) :- mutual_source(P, [N], R0), ( N =:= 3 -> other_bool(R0, R) ; R = R0 ).
other_bool(true, false).
other_bool(false, true).

mutual_range(i64_range(-9223372036854775808, 999)).

mutual_search(Fn, CodeEdits, SpecsEdits, Opts, Report) :-
    mutual_search(mutual_source(Fn), Fn, CodeEdits, SpecsEdits, Opts, Report).
mutual_search(Source, Fn, CodeEdits, SpecsEdits, Opts, Report) :-
    mutual_plain(Code0, Specs0),
    foldl(edit, CodeEdits, Code0, Code),
    foldl(edit, SpecsEdits, Specs0, Specs),
    mutual_range(Range),
    append(Opts, [function(Fn), require([ensures]), Range, runs(2000), seed(1)], Opts1),
    contract_search(Code, Specs, Source, Opts1, Report).

test_mutual_contract_search :-
    forall(member(Fn, [is_even, is_odd]),
        maraca_check_fmt('Rattle: no counter-example to the ~w/1 contract (n up to 999)', [Fn],
            ( mutual_search(Fn, [], [], [], R),
              (   R = report(stats(N, N, 0, 0), []), N > 2000
              ->  format('  ~d sampled inputs~n', [N])
              ;   format('  ~q~n', [R]), fail
              ) ))).

% Pinned: both ends of the range, the small cases, and is_even(-2) and
% is_odd(0), which fail in Prolog.
test_mutual_contract_pinned :-
    maraca_check('Rattle: is_even/1 and is_odd/1 contracts hold on pinned inputs, -2 and 0 included',
        ( mutual_plain(Code, Specs),
          forall(( member(Fn, [is_even, is_odd]),
                   member(N, [-9223372036854775808, -2, -1, 0, 1, 2, 3, 998, 999]) ),
                 (   classify_input(Code, Specs, mutual_source(Fn), [N], [function(Fn)], V),
                     ( V == held(ok) -> true ; format('  ~w(~w): ~q~n', [Fn, N, V]), fail )
                 )) )).

mutual_search_finds(Fn, Label, CodeEdits, SpecsEdits, Expected) :-
    mutual_search_finds(mutual_source(Fn), Fn, Label, CodeEdits, SpecsEdits, Expected).
mutual_search_finds(Source, Fn, Label, CodeEdits, SpecsEdits, Expected) :-
    format(atom(T), 'Rattle: search finds ~w (~w/1)', [Label, Fn]),
    maraca_check(T,
        ( mutual_search(Source, Fn, CodeEdits, SpecsEdits, [], R),
          (   R = report(_, Cexs), memberchk(Expected, Cexs) -> true
          ;   format('  expected ~q, got ~q~n', [Expected, R]), fail
          ) )).

% Rule 5's mutants: a wrong start state, a loop from 0, a missing guard, a
% spec with the wrong base or sign case; then a source that differs, so the
% comparison with the Prolog is live.
test_mutual_contract_finds :-
    mutual_search_finds(is_even, 'a start state of false',
        ["let mut at_is_even: bool = true;"-"let mut at_is_even: bool = false;"], [],
        cex(ensures_violated, [0], result(false))),
    mutual_search_finds(is_even, 'a loop from 0',
        ["for _ in 1..=n"-"for _ in 0..=n"], [],
        cex(ensures_violated, [0], result(false))),
    mutual_search_finds(is_even, 'the negative n when the guard 0 <= n is dropped',
        ["0 <= n && at_is_even\n}"-"at_is_even\n}"], [],
        cex(ensures_violated, [-1], result(true))),
    mutual_search_finds(is_odd, 'a spec where OddNat zero is true',
        [], ["OddNat zero = false"-"OddNat zero = true"],
        cex(ensures_violated, [0], result(false))),
    mutual_search_finds(is_even, 'a spec that is true for a negative n',
        [], ["EvenSpec (negsuc _) = false"-"EvenSpec (negsuc _) = true"],
        cex(ensures_violated, [-1], result(false))),
    mutual_search_finds(mutual_source_off(is_odd), is_odd, 'a result that differs from the Prolog source',
        [], [],
        cex(source_mismatch, [3], result(true, source(false)))).

% Without the range, the search meets n = i64::MAX, whose loop is past the
% fuel: it stops rather than pass. A file with two functions needs
% function(Name); bool values and i64 values don't mix.
test_mutual_contract_refuses :-
    maraca_check('Rattle: search refuses the mutual .rt outside its fragment or past its fuel',
        ( mutual_plain(Code, Specs),
          contract_search(Code, Specs, mutual_source(is_even), [function(is_even), require([ensures])], R1),
          R1 == not_in_fragment(loop_out_of_fuel),
          contract_search(Code, Specs, mutual_source(is_even), [require([ensures])], R2),
          R2 == not_in_fragment(functions([is_even, is_odd])),
          mutual_search(is_even, ["0 <= n && at_is_even\n}"-"0 + at_is_even\n}"], [], [], R3),
          R3 == not_in_fragment(return_type_mismatch(bool, i64)),
          mutual_search(is_even, ["0 <= n && at_is_even\n}"-"0 <= n && n\n}"], [], [], R4),
          R4 == not_in_fragment(non_bool_operand(and)),
          mutual_search(is_even, ["at_is_even = !at_is_even;"-"at_is_even = !n;"], [], [], R5),
          R5 == not_in_fragment(non_bool_operand(not)),
          mutual_search(is_even, ["at_is_even = !at_is_even;"-"at_is_even = 1;"], [], [], R6),
          R6 == not_in_fragment(type_error(assign(at_is_even))),
          mutual_search(is_even, [], ["from std.Bool use Bool, false, true"-"from std.Bool use Bool, false"], [], R7),
          R7 == not_in_fragment(not_imported(true)),
          mutual_search(is_even, ["0 <= n && at_is_even\n}"-"0 <= n <= 1\n}"], [], [], R8),
          R8 == not_in_fragment(chained_comparison) )).

% The rewrite check (R5): T5 turns the flip loop into a case split on n, T6
% the specs' mutual pair into the same one, for every n, not only the
% sampled ones.
test_mutual_rewrite_check :-
    forall(member(Fn, [is_even, is_odd]),
        maraca_check_fmt('Rattle: rewrite of ~w/1 by T5 and T6 matches its ensures', [Fn],
            ( mutual_plain(Code, Specs),
              rewrite_check(Code, Specs, [function(Fn)], R),
              R = rewrite(matched, [t5(_), t6(_)]),
              rewrite_claim(R, "rewrite matched under checker rules; not Rattle-proved"),
              theorem_samples(Code, Specs, [function(Fn)], S),
              S = samples(stats(N, N), [], sampled(range(-9223372036854775808, 999), _)),
              N > 2000 ))),
    maraca_check('Rattle: rewrite claims nothing for a mutual mutant (a loop from 0)',
        ( mutual_plain(Code, Specs),
          foldl(edit, ["for _ in 1..=n"-"for _ in 0..=n"], Code, Code1),
          rewrite_check(Code1, Specs, [function(is_even)], R),
          R = rewrite(not_shown(does_not_apply(t5, [flip_range(loop)])), []) )).

test_mutual_fixed_refused :-
    T = 'Rattle: a fixed mutual main takes any i64 n, and refuses others',
    (   mutual_code(is_even, [n(-9223372036854775808)], Lo),
        sub_string(Lo, _, _, _, "is_even(-9223372036854775808)"),
        mutual_code(is_even, [n(9223372036854775807)], _),
        catch(mutual_code(is_even, [n(9223372036854775808)], _),
              error(domain_error(rattle_mutual_n, 9223372036854775808), _), C1 = true), C1 == true,
        catch(mutual_code(is_even, [n(ten)], _), error(type_error(integer, ten), _), C2 = true), C2 == true,
        catch(mutual_code(is_even, [input(stdin)], _), error(domain_error(rattle_input, stdin), _), C3 = true), C3 == true
    ->  pass(T) ;   fail_test(T, 'fixed main options not checked') ).

% Assert ClausesA and ClausesB as rattle_mut_a/1 and rattle_mut_b/1, compile
% rattle_mut_a/1's .rs form, then remove them.
:- dynamic rattle_mut_a/1, rattle_mut_b/1, rattle_mut_c/1.
probe_mutual(Clauses, Result) :-
    probe_mutual(Clauses, Result, _).
probe_mutual(Clauses, Result, Code) :-
    mutual_probe_clear,
    forall(member(C, Clauses), assertz(C)),
    call_cleanup(
        catch(( rattle_target:compile_predicate(rattle_mut_a/1, [rattle_form(dialect), input(args)], Code), Result = emitted ),
              error(domain_error(rattle_supported_predicate, rattle_mut_a/1), _), Result = refused),
        mutual_probe_clear).

mutual_probe_clear :-
    retractall(rattle_mut_a(_)), retractall(rattle_mut_b(_)), retractall(rattle_mut_c(_)).

% mutual_rule(+Head, +Body, -Clause)
mutual_rule(Head, Body, (Head :- Body)).

test_mutual_shapes :-
    T = 'Rattle: a mutual pair accepted only in its exact shape',
    A0 = (rattle_mut_a(0) :- true),
    mutual_rule(rattle_mut_a(Na), (Na > 0, Na1 is Na - 1, rattle_mut_b(Na1)), Ra),
    mutual_rule(rattle_mut_b(Nb), (Nb > 0, Nb1 is Nb - 1, rattle_mut_a(Nb1)), Rb),
    B1 = (rattle_mut_b(1) :- true),
    mutual_rule(rattle_mut_b(Nc), (Nc > 1, Nc1 is Nc - 1, rattle_mut_a(Nc1)), Rb1),
    mutual_rule(rattle_mut_a(Nd), (Nd > 0, Nd1 is Nd + -1, rattle_mut_b(Nd1)), RaPlus),
    mutual_rule(rattle_mut_a(Ne), (Ne >= 0, Ne1 is Ne - 1, rattle_mut_b(Ne1)), RaGe),
    mutual_rule(rattle_mut_a(Nf), (0 < Nf, Nf1 is Nf - 1, rattle_mut_b(Nf1)), RaLt),
    mutual_rule(rattle_mut_a(Ng), (Ng1 is Ng - 1, rattle_mut_b(Ng1)), RaNoGuard),
    mutual_rule(rattle_mut_a(Nh), (Nh > 0.5, Nh1 is Nh - 1, rattle_mut_b(Nh1)), RaFloatGuard),
    mutual_rule(rattle_mut_a(Ni), (Ni > 0, Ni1 is Ni - 2, rattle_mut_b(Ni1)), RaTwo),
    mutual_rule(rattle_mut_a(Nj), (Nj > 0, Nj1 is Nj + 1, rattle_mut_b(Nj1)), RaUp),
    mutual_rule(rattle_mut_a(Nk), (Nk1 is Nk - 1, Nk > 0, rattle_mut_b(Nk1)), RaOrder),
    mutual_rule(rattle_mut_a(Nl), (Nl > 0, _Nl1 is Nl - 1, rattle_mut_b(Nl)), RaOnN),
    mutual_rule(rattle_mut_a(Nm), (Nm > 0, Nm < 100, Nm1 is Nm - 1, rattle_mut_b(Nm1)), RaExtra),
    mutual_rule(rattle_mut_a(No), (No > 0, No1 is No - 1, rattle_other_mod:rattle_mut_b(No1)), RaOtherMod),
    mutual_rule(rattle_mut_a(Np), (Np > 1, Np1 is Np - 1, rattle_mut_b(Np1)), Ra2),
    mutual_rule(rattle_mut_b(Nq), (Nq > 0, Nq1 is Nq - 1, rattle_mut_c(Nq1)), RbToC),
    mutual_rule(rattle_mut_c(Nr), (Nr > 0, Nr1 is Nr - 1, rattle_mut_a(Nr1)), RcToA),
    mutual_rule(rattle_mut_a(Nt), (Nt > 9223372036854775808, Nt1 is Nt - 1, rattle_mut_b(Nt1)), RaBigGuard),
    findall(Label-R,
        (   member(Label-Clauses, [
                'canonical'-[A0, Ra, Rb],
                'is_odd(1) with N > 1'-[A0, Ra, B1, Rb1],
                'rules before facts'-[Ra, A0, Rb1, B1],
                'N + -1'-[A0, RaPlus, Rb],
                'no facts'-[Ra, Rb],
                'fact a(1.0)'-[(rattle_mut_a(1.0) :- true), Ra, Rb],
                'fact a(x)'-[(rattle_mut_a(x) :- true), Ra, Rb],
                'fact past i64'-[(rattle_mut_a(9223372036854775808) :- true), Ra, Rb],
                'two facts'-[A0, (rattle_mut_a(2) :- true), Ra, Rb],
                'fact with a body'-[(rattle_mut_a(0) :- 1 > 0), Ra, Rb],
                'two rules'-[A0, Ra, Ra2, Rb],
                'no rule'-[A0, Rb],
                'guard N >= 0'-[A0, RaGe, Rb],
                'guard 0 < N'-[A0, RaLt, Rb],
                'no guard'-[A0, RaNoGuard, Rb],
                'guard N > 0.5'-[A0, RaFloatGuard, Rb],
                'guard past i64'-[A0, RaBigGuard, Rb],
                'N - 2'-[A0, RaTwo, Rb],
                'N + 1'-[A0, RaUp, Rb],
                'step before guard'-[A0, RaOrder, Rb],
                'call on N'-[A0, RaOnN, Rb],
                'extra goal'-[A0, RaExtra, Rb],
                'call in another module'-[A0, RaOtherMod, Rb],
                'three predicates'-[A0, Ra, RbToC, RcToA]]),
            probe_mutual(Clauses, R)
        ),
        Rs),
    Want = ['canonical'-emitted, 'is_odd(1) with N > 1'-emitted, 'rules before facts'-emitted,
            'N + -1'-emitted, 'no facts'-emitted,
            'fact a(1.0)'-refused, 'fact a(x)'-refused, 'fact past i64'-refused,
            'two facts'-refused, 'fact with a body'-refused, 'two rules'-refused, 'no rule'-refused,
            'guard N >= 0'-refused, 'guard 0 < N'-refused, 'no guard'-refused,
            'guard N > 0.5'-refused, 'guard past i64'-refused, 'N - 2'-refused, 'N + 1'-refused,
            'step before guard'-refused, 'call on N'-refused, 'extra goal'-refused,
            'call in another module'-refused, 'three predicates'-refused],
    (   Rs == Want ->  pass(T) ;   fail_test(T, Rs) ).

% The other predicate's name is checked as the entry's is: a Rattle reserved
% word gets a trailing _, and a name main uses is refused.
test_mutual_renamed :-
    T = 'Rattle: a mutual pair takes both names; ghost is mapped, driver_input and a ghost/ghost_ clash refused',
    (   with_mutual_pair(rattle_mut_a, ghost,
            rattle_target:compile_predicate(rattle_mut_a/1, [rattle_form(dialect), n(3)], Code)),
        sub_string(Code, _, _, _, "fn rattle_mut_a(n: i64) -> bool {"),
        sub_string(Code, _, _, _, "fn ghost_(n: i64) -> bool {"),
        sub_string(Code, _, _, _, "let mut at_rattle_mut_a: bool = false;"),
        sub_string(Code, _, _, _, "println!(\"{}\", rattle_mut_a(3));"),
        with_mutual_pair(rattle_mut_a, driver_input,
            catch(( rattle_target:compile_predicate(rattle_mut_a/1, [rattle_form(dialect)], _), R = emitted ),
                  error(domain_error(rattle_predicate_name, driver_input), _), R = refused)),
        R == refused,
        % dot's review of #4568: ghost/1 and ghost_/1 would both be fn ghost_,
        % refused whichever is the entry.
        with_mutual_pair(ghost, ghost_,
            (   catch(( rattle_target:compile_predicate(ghost/1, [rattle_form(dialect)], _), R1 = emitted ),
                      error(domain_error(rattle_predicate_name, ghost_), _), R1 = refused),
                catch(( rattle_target:compile_predicate(ghost_/1, [rattle_form(dialect)], _), R2 = emitted ),
                      error(domain_error(rattle_predicate_name, ghost), _), R2 = refused) )),
        R1 == refused, R2 == refused
    ->  pass(T) ;   fail_test(T, 'renamed mutual code wrong, or a name clash emitted') ).

with_mutual_pair(P, Q, Goal) :-
    F =.. [P, 0], HP =.. [P, N], CQ =.. [Q, N1], HQ =.. [Q, M], CP =.. [P, M1],
    functor(GP, P, 1), functor(GQ, Q, 1),
    dynamic(user:P/1), dynamic(user:Q/1),
    assertz(F),
    assertz((HP :- N > 0, N1 is N - 1, CQ)),
    assertz((HQ :- M > 0, M1 is M - 1, CP)),
    call_cleanup(Goal, ( retractall(GP), retractall(GQ) )).

test_maraca_mutual :-
    maraca_check('Rattle: mutual recursion .rs forms parse (maraca-pl)',
        ( mutual_code(is_even, [n(7)], F), parses(F), mutual_code(is_odd, [input(args)], A), parses(A) )).

% SWI's answer as the driver prints it.
swi_bool(Goal, Text) :- ( call(Goal) -> Text = "true" ; Text = "false" ).

mutual_inputs(Ns) :-
    numlist(-4, 40, Small),
    append(Small, [1000, 1001, 100000, 100001, -9223372036854775808], Ns).

% The driver build for the canonical pair and for others the hook accepts,
% against SWI, with overflow checks on and optimized without them; and its
% refusals. Each probe's clauses stay asserted while its cases run.
test_mutual_swi :-
    T = 'Rattle: mutual drivers match SWI, true and false, and refuse bad input (overflow checks on and -O)',
    (   process_which(rustc)
    ->  mutual_code(is_even, [input(args)], EvenCode),
        mutual_code(is_odd, [input(args)], OddCode),
        forall(member(Flags, [['-C', 'overflow-checks=on'], ['-O', '-C', 'overflow-checks=off']]),
            (   with_built_flags(EvenCode, rattle_even, Flags, BE, mutual_cases(BE, is_even, Flags, T), T),
                with_built_flags(OddCode, rattle_odd, Flags, BO, mutual_cases(BO, is_odd, Flags, T), T) )),
        mutual_rule(rattle_mut_a(Na), (Na > 1, Na1 is Na - 1, rattle_mut_b(Na1)), Ra),
        mutual_rule(rattle_mut_b(Nb), (Nb > -2, Nb1 is Nb - 1, rattle_mut_a(Nb1)), Rb),
        forall(member(Label-Clauses, ['a(3), N > 1; b: N > -2'-[(rattle_mut_a(3) :- true), Ra, Rb],
                                      'b(-1) first; a: N > 1'-[(rattle_mut_b(-1) :- true), Rb, Ra]]),
            (   mutual_probe_clear,
                forall(member(C, Clauses), assertz(C)),
                call_cleanup(
                    (   mutual_code(rattle_mut_a, [input(args)], ProbeCode),
                        with_built_flags(ProbeCode, rattle_mut, ['-C', 'overflow-checks=on'], BP,
                                         mutual_cases(BP, rattle_mut_a, Label, T), T) ),
                    mutual_probe_clear) ))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

mutual_cases(Bin, Pred, Label, T) :-
    mutual_inputs(Ns),
    findall(N-S-O,
        (   member(N, Ns), number_string(N, Arg),
            run_bin(Bin, [Arg], S, O),
            G =.. [Pred, N], swi_bool(G, Want),
            \+ ( S == exit(0), O == Want )
        ),
        Bad),
    findall(Arg-S-O, ( member(Arg, ["9223372036854775808", "abc", "2.0", ""]), run_bin(Bin, [Arg], S, O) ), Rs),
    run_bin(Bin, [], SM, OM),
    (   Bad == [],
        forall(member(_-S-O, Rs), ( S == exit(2), O == "" )),
        SM == exit(2), OM == ""
    ->  format('[PASS] ~w (~w, ~w)~n', [T, Pred, Label])
    ;   fail_test(T, cases(Pred, Label, Bad, Rs, SM-OM))
    ).

test_mutual_fixed_swi :-
    T = 'Rattle: fixed mutual main builds with rustc and matches SWI',
    (   process_which(rustc)
    ->  forall(member(Pred-N, [is_even-0, is_even-7, is_even-(-2), is_odd-0, is_odd-7, is_odd-(-9223372036854775808)]),
            (   mutual_code(Pred, [n(N)], Code), G =.. [Pred, N], swi_bool(G, Want),
                with_built(Code, rattle_mutf, Bin,
                    (   run_bin(Bin, [], S, O),
                        (   S == exit(0), O == Want
                        ->  format('[PASS] ~w (~w(~w))~n', [T, Pred, N])
                        ;   fail_test(T, mismatch(Pred, N, S, O, Want)) ) ), T) ))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

% Check 9: rewrite check, slice R1 of docs/proposals/RATTLE_REWRITE_PROOFS.md
% (maraca-pl's prolog/rewrite_check.pl). T1 turns the loop into a checked
% left fold in Either Panic; T3, under a requires that is the resolved
% prefix-fits definition, turns it into a fold over ℤ; the result must equal
% the ensures. A match is "rewrite matched under checker rules; not
% Rattle-proved": it trusts T1 and T3, which are sampled below. Each side
% condition is read in three values; a missing fact is unknown, a fact and
% its known_false together are a checker error.
rewrite_mutant(CodeEdits, SpecsEdits, Opts, Report) :-
    sum_code(plain, [], Code0),
    rattle_target:rattle_specs(test_sum/3, Specs0),
    foldl(edit, CodeEdits, Code0, Code),
    foldl(edit, SpecsEdits, Specs0, Specs),
    rewrite_check(Code, Specs, Opts, Report).

rewrite_expect(Label, CodeEdits, SpecsEdits, Opts, Pattern) :-
    maraca_check(Label,
        ( rewrite_mutant(CodeEdits, SpecsEdits, Opts, R),
          (   subsumes_term(Pattern, R) -> true
          ;   format('  expected ~q,~n  got ~q~n', [Pattern, R]), fail
          ) )).

test_rewrite_check :-
    maraca_check('Rattle: rewrite of test_sum by T1 and T3 matches its ensures',
        ( rewrite_mutant([], [], [], R),
          R = rewrite(matched, [t1(T1), t3(T3)]),
          T1 = in_either_panic(app(app(app(n(foldl), lam(acc, lam(item, checked(add, n(acc), n(item))))), n(seed)), param(items))),
          T3 = app(app(app(n(foldl), lam(acc, lam(item, bin(plus, n(acc), n(item))))), n(seed)), param(items)),
          rewrite_claim(R, Claim),
          Claim == "rewrite matched under checker rules; not Rattle-proved",
          format('  ~s~n', [Claim]) )),
    maraca_check('Rattle: rewrite check also matches the golden test_sum files',
        ( read_file_to_string('tests/fixtures/rattle/test_sum.rt', Rt, [encoding(utf8)]),
          read_file_to_string('tests/fixtures/rattle/test_sum_specs.antt', Sp, [encoding(utf8)]),
          rewrite_check(Rt, Sp, [], rewrite(matched, _)) )).

% The theorems' statements on sampled inputs: T1's checked fold against the
% code, panics included, and T3's ℤ fold where the requires holds. Two wrong
% theorems show the sampling can fail: T1 folding from the right misses
% MAX with [1, -1] (the code panics at MAX + 1), and T3 used without its
% requires misses MAX with [1].
test_rewrite_theorem_samples :-
    maraca_check('Rattle: T1 and T3 agree with the code on sampled inputs',
        ( sum_code(plain, [], Code),
          rattle_target:rattle_specs(test_sum/3, Specs),
          theorem_samples(Code, Specs, [runs(2000), seed(1)], R),
          (   R = samples(stats(N, H), []), H > 0
          ->  format('  ~d sampled inputs, requires held on ~d~n', [N, H])
          ;   format('  ~q~n', [R]), fail
          ) )),
    maraca_check('Rattle: sampling catches T1 folding from the right',
        ( sum_code(plain, [], Code1),
          rattle_target:rattle_specs(test_sum/3, Specs1),
          theorem_samples(Code1, Specs1, [mutate(t1_right_fold)], R1),
          R1 = samples(_, Ms1),
          memberchk(mismatch(t1, [[1, -1], 9223372036854775807],
                             code(panic(overflow(add)), fold(returned(9223372036854775807)))), Ms1) )),
    maraca_check('Rattle: sampling catches T3 used without its requires',
        ( sum_code(plain, [], Code2),
          rattle_target:rattle_specs(test_sum/3, Specs2),
          theorem_samples(Code2, Specs2, [mutate(t3_ignore_requires)], R2),
          R2 = samples(_, Ms2),
          memberchk(mismatch(t3, [[1], 9223372036854775807],
                             code(panic(overflow(add)), z(9223372036854775808))), Ms2) )).

% Mutants the rewrite check must not pass. The note's four: another
% variable written in the loop (T1 doesn't apply), a requires that checks only
% the final sum (T3 doesn't apply), a fact the extractor misses (unknown), a
% contradictory fact (checker error). Then #4514's mutants and two gaps.
test_rewrite_mutants :-
    rewrite_expect('Rattle: rewrite T1 does not apply when the loop also writes another variable',
        [ "acc += item;"-"let mut count: i64 = 0;\n        count += 1;\n        acc += item;" ], [], [],
        rewrite(not_shown(does_not_apply(t1, [assigns_only(loop, acc), one_statement_step(loop),
                                              step_reads_allowed(loop), step_arith_only(loop)])), [])),
    rewrite_expect('Rattle: rewrite T3 does not apply when the requires checks only the final sum',
        [], ["Fits 64 total × PrefixSumsFit"-"PrefixSumsFit"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    rewrite_expect('Rattle: rewrite is unknown when the extractor misses a fact',
        [], [], [drop_facts([no_exit(loop)])],
        rewrite(not_shown(unknown(t1, [no_exit(loop)])), [])),
    rewrite_expect('Rattle: rewrite gives a checker error on a contradictory fact',
        [], [], [extra_facts([known_false(fits_resolved)])],
        checker_error(conflict(fits_resolved))),
    rewrite_expect('Rattle: rewrite T3 does not apply to a body that subtracts',
        ["acc += item"-"acc -= item"], [], [],
        rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])),
    rewrite_expect('Rattle: rewrite does not match an ensures that drops the seed',
        ["x) seed items.now }"-"x) 0 items.now }"], [], [],
        rewrite(not_shown(no_match(_, _)), [t1(_), t3(_)])),
    rewrite_expect('Rattle: rewrite T3 does not apply when the requires names another seed',
        ["specs.PrefixSumsFit seed"-"specs.PrefixSumsFit 0"], [], [],
        rewrite(not_shown(does_not_apply(t3, [requires_is_fits_fold])), [t1(_)])),
    rewrite_expect('Rattle: rewrite T3 does not apply without a requires',
        ["    requires { specs.PrefixSumsFit seed items.now }\n"-""], [], [],
        rewrite(not_shown(does_not_apply(t3, [requires_is_fits_fold])), [t1(_)])),
    % Three values: without the import, Fits is unresolved (no evidence
    % either way), so T3 is unknown rather than inapplicable.
    rewrite_expect('Rattle: rewrite T3 is unknown when Fits is not imported',
        [], ["from Rattle.core.specs.Numbers.Int use Fits\n"-""], [],
        rewrite(not_shown(unknown(t3, [fits_resolved])), [t1(_)])),
    % A gap, not a bug: no commutation rule in R1, so x +ℤ total is not shown.
    rewrite_expect('Rattle: rewrite reports an ensures with swapped operands as not shown',
        ["λ total x. total +ℤ x"-"λ total x. x +ℤ total"], [], [],
        rewrite(not_shown(no_match(_, _)), [t1(_), t3(_)])),
    % dot's review of 9c3d090: a `let` before the loop can shadow a parameter
    % the contracts name; on ([], 7) this body returns 0, the ensures 7.
    rewrite_expect('Rattle: rewrite T1 does not apply when a let shadows a parameter',
        ["    let mut acc"-"    let seed: i64 = 0;\n    let mut acc"], [], [],
        rewrite(not_shown(does_not_apply(t1, [loop_shape(left_fold)])), [])),
    rewrite_expect('Rattle: rewrite T1 does not apply when the loop variable reuses a parameter name',
        ["for &item in items {\n        acc += item;"-"for &seed in items {\n        acc += seed;"], [], [],
        rewrite(not_shown(does_not_apply(t1, [names_distinct(loop)])), [])),
    % Imports come from the readers' parses, so a commented-out import counts
    % as missing (unknown), and Fits from another module doesn't apply.
    rewrite_expect('Rattle: rewrite is unknown when the foldl ghost import is commented out',
        ["ghost { from std.List use foldl };"-"// ghost { from std.List use foldl };"], [], [],
        rewrite(not_shown(unknown(compare, [foldl_resolved])), [t1(_), t3(_)])),
    rewrite_expect('Rattle: rewrite T3 is unknown when the Fits import is commented out',
        [], ["from Rattle.core.specs.Numbers.Int use Fits"-"-- from Rattle.core.specs.Numbers.Int use Fits"], [],
        rewrite(not_shown(unknown(t3, [fits_resolved])), [t1(_)])),
    rewrite_expect('Rattle: rewrite T3 does not apply when Fits comes from another module',
        [], ["from Rattle.core.specs.Numbers.Int use Fits"-"from Other.Numbers use Fits"], [],
        rewrite(not_shown(does_not_apply(t3, [fits_resolved])), [t1(_)])),
    % dot's review of f7d80bc: +ℤ, ∷, [] and the types are checked against
    % the generated specs' import set and the definition's signature.
    rewrite_expect('Rattle: rewrite T3 is unknown when the ℤ operator import is missing',
        [], ["from RattleIntegers.Integer use ℤ, ◌+ℤ◌\n"-""], [],
        rewrite(not_shown(unknown(t3, [operators_resolved])), [t1(_)])),
    rewrite_expect('Rattle: rewrite T3 does not apply when +ℤ comes from another module',
        [], ["from RattleIntegers.Integer use ℤ, ◌+ℤ◌"-"from Other.Integer use ℤ, ◌+ℤ◌"], [],
        rewrite(not_shown(does_not_apply(t3, [operators_resolved])), [t1(_)])),
    rewrite_expect('Rattle: rewrite T3 does not apply when ∷ comes from another module',
        [], ["from std.List use List, [], ◌∷◌"-"from std.List use List, []\nfrom Other.List use ◌∷◌"], [],
        rewrite(not_shown(does_not_apply(t3, [operators_resolved])), [t1(_)])),
    rewrite_expect('Rattle: rewrite T3 does not apply when the definition has another signature',
        [], ["PrefixSumsFit : ℤ → List ℤ → Type 0"-"PrefixSumsFit : ℤ → ℤ → Type 0"], [],
        rewrite(not_shown(does_not_apply(t3, [def_signature_matches])), [t1(_)])),
    rewrite_expect('Rattle: rewrite T3 is unknown when the definition has no signature',
        [], ["pub PrefixSumsFit : ℤ → List ℤ → Type 0\n"-""], [],
        rewrite(not_shown(unknown(t3, [def_signature_matches])), [t1(_)])),
    maraca_check('Rattle: rewrite claims nothing for a mutant it does not match',
        ( rewrite_mutant(["acc += item"-"acc -= item"], [], [], R),
          rewrite_claim(R, C), C \== "rewrite matched under checker rules; not Rattle-proved" )).

% G1 (stage 5 plan): folds whose step is any expression of + - * over the item,
% the accumulator and integer literals. Four tail folds and three right folds
% have golden files; test_g1_code_trees and test_g1_rewrite_check also run on
% g1_tree/1's steps, built here as clauses.
:- dynamic horner/3, sum_squares/3, neg_affine/3, cancel_pair/3,
           poly_right/2, sub_square_right/2, head_square/2, rattle_g1_left/3, rattle_g1_right/2.
horner([], Acc, Acc).
horner([H|T], Acc, S) :- Acc1 is Acc * 10 + H, horner(T, Acc1, S).
sum_squares([], Acc, Acc).
sum_squares([H|T], Acc, S) :- Acc1 is Acc + H * H, sum_squares(T, Acc1, S).
neg_affine([], Acc, Acc).
neg_affine([H|T], Acc, S) :- Acc1 is Acc * -2 - (H + 1), neg_affine(T, Acc1, S).
% Always 0 after an item, but Acc + H runs twice and can leave i64.
cancel_pair([], Acc, Acc).
cancel_pair([H|T], Acc, S) :- Acc1 is Acc + H - (Acc + H), cancel_pair(T, Acc1, S).
poly_right([], 0).
poly_right([H|T], R) :- poly_right(T, R1), R is H + 10 * R1.
sub_square_right([], 1).
sub_square_right([H|T], R) :- sub_square_right(T, R1), R is H - R1 * R1.
% Ignores R1, but the rest's squares are still computed first.
head_square([], 5).
head_square([H|T], R) :- head_square(T, _), R is H * H.

% g1_case(PI, Pattern, Def, Loop, Lambda)
g1_case(horner/3, tail_recursion, 'PrefixFitsAddMulAccLit10Item',
        "    for &item in items {\n        acc = acc * 10 + item;\n    }\n",
        "foldl (λ total x. total *ℤ pos 10 +ℤ x) seed items.now").
g1_case(sum_squares/3, tail_recursion, 'PrefixFitsAddAccMulItemItem',
        "    for &item in items {\n        acc += item * item;\n    }\n",
        "foldl (λ total x. total +ℤ x *ℤ x) seed items.now").
g1_case(neg_affine/3, tail_recursion, 'PrefixFitsSubMulAccNeg2AddItemLit1',
        "    for &item in items {\n        acc = acc * -2 - (item + 1);\n    }\n",
        "foldl (λ total x. total *ℤ (pos 0 -ℤ pos 2) -ℤ (x +ℤ pos 1)) seed items.now").
g1_case(cancel_pair/3, tail_recursion, 'PrefixFitsSubAddAccItemAddAccItem',
        "    for &item in items {\n        acc = acc + item - (acc + item);\n    }\n",
        "foldl (λ total x. total +ℤ x -ℤ (total +ℤ x)) seed items.now").
g1_case(poly_right/2, linear_recursion, 'RightFitsAddItemMulLit10Acc',
        "    for &item in items.iter().rev() {\n        acc = item + 10 * acc;\n    }\n",
        "foldr (λ item total. item +ℤ pos 10 *ℤ total) (pos 0) items.now").
g1_case(sub_square_right/2, linear_recursion, 'RightFitsSubItemMulAccAcc',
        "    for &item in items.iter().rev() {\n        acc = item - acc * acc;\n    }\n",
        "foldr (λ item total. item -ℤ total *ℤ total) (pos 1) items.now").
g1_case(head_square/2, linear_recursion, 'RightFitsMulItemItem',
        "    for &item in items.iter().rev() {\n        acc = item * item;\n    }\n",
        "foldr (λ item _. item *ℤ item) (pos 5) items.now").

g1_plain(PI, Code, Specs) :-
    rattle_target:compile_predicate(PI, [], Code),
    rattle_specs(PI, Specs).

% The options that make a tail fold start from Seed; a right fold has its base.
g1_start(_/3, Seed, [seed(Seed)]).
g1_start(_/2, _, []).

g1_source(Name/3, [Items, Seed], R) :- G =.. [Name, Items, Seed, R], call(G).
g1_source(Name/2, [Items], R) :- G =.. [Name, Items, R], call(G).

test_g1_plain :-
    forall(g1_case(PI, Pattern, Def, Loop, Fold),
        (   format(atom(T), 'Rattle: ~w plain form and specs match golden files, lint clean', [PI]),
            PI = Name/_,
            format(string(Req), "requires { specs.~w ", [Def]),
            format(string(Ens), "ensures { result ≡ ~s }", [Fold]),
            (   rattle_compile_pattern(PI, [], Pattern, _),
                g1_plain(PI, Code, Specs), step_golden(Name, Code, Specs),
                sub_string(Code, _, _, _, Loop), sub_string(Code, _, _, _, Req),
                sub_string(Code, _, _, _, Ens),
                sub_string(Code, _, _, _, "EXPERIMENTAL"), sub_string(Specs, _, _, _, "EXPERIMENTAL"),
                \+ sub_string(Code, _, _, _, "fn main"),
                lint_rattle_source(Code, [], []), allowlist_problems(Code, [])
            ->  pass(T) ;   fail_test(T, 'plain form or specs differ from tests/fixtures/rattle, or lint problem') )
        )).

test_g1_golden_driver :-
    T = 'Rattle: horner/3 dialect form with input(args) matches golden file',
    rattle_target:compile_predicate(horner/3, [rattle_form(dialect), input(args)], Code),
    read_file_to_string('tests/fixtures/rattle/horner_args.rs', Golden, [encoding(utf8)]),
    (   Code == Golden -> pass(T) ;   fail_test(T, 'differs from tests/fixtures/rattle/horner_args.rs') ).

g1_dialect(PI, Fixed, Args) :-
    g1_start(PI, 7, Start),
    rattle_target:compile_predicate(PI, [rattle_form(dialect), items([3, -2, 5])|Start], Fixed),
    rattle_target:compile_predicate(PI, [rattle_form(dialect), input(args)|Start], Args).

test_g1_dialect :-
    forall(g1_case(PI, _, _, Loop, _),
        (   format(atom(T), 'Rattle: ~w gets its .rs form, fixed and args, lint clean', [PI]),
            (   g1_dialect(PI, F, A),
                sub_string(F, _, _, _, Loop), sub_string(A, _, _, _, Loop),
                % One checked operation in the driver for each of the step's.
                findall(x, sub_string(A, _, _, _, ".checked_"), Cs), length(Cs, NC),
                ( memberchk(PI, [neg_affine/3, cancel_pair/3]) -> NC =:= 3 ; PI == head_square/2 -> NC =:= 1 ; NC =:= 2 ),
                \+ sub_string(F, _, _, _, "requires"),
                lint_rattle_source(F, [form(dialect)], []), allowlist_problems(F, []),
                lint_rattle_source(A, [form(dialect)], []), allowlist_problems(A, [])
            ->  pass(T) ;   fail_test(T, 'bad .rs form') )
        )).

test_maraca_g1 :-
    maraca_check('Rattle: both forms and specs of the G1 folds parse (maraca-pl)',
        forall(g1_case(PI, _, _, _, _),
            ( g1_plain(PI, Code, Specs), parses(Code), antt_syntax:antt_check_text(Specs, ok),
              g1_dialect(PI, F, A), parses(F), parses(A) ))).

% Steps over a (Acc or R1) and h (H): each shape of tree with two operations,
% operands on both sides, and literals of both signs.
g1_tree(E) :-
    member(E, [a - (h + 3), a - h + 3, a + h * 2, (a + h) * 2, 2 * (a + h), a - (h - 1), a - h - 1,
               a * (h * 2), a * h * 2, h - a, h * a, a * a, h * h, a + 2, 3 - a, a * -1, -5 + a * h,
               a - -3 * h, (a - h) * (h - a), a + (h + a), h * h - (a - 4) * -2, (a + h) - h,
               a + 9223372036854775807, h * -9223372036854775808 + a]).

% The clause's expression, with Prolog variables for a and h.
g1_expr(E, Acc, H, X) :-
    (   E == a -> X = Acc ; E == h -> X = H ; integer(E) -> X = E
    ;   E =.. [Op, L0, R0], g1_expr(L0, Acc, H, L), g1_expr(R0, Acc, H, R), X =.. [Op, L, R]
    ).

g1_assert(left, E, rattle_g1_left/3) :-
    retractall(rattle_g1_left(_, _, _)),
    g1_expr(E, Acc, H, X),
    assertz(rattle_g1_left([], A, A)),
    assertz((rattle_g1_left([H|T], Acc, S) :- Acc1 is X, rattle_g1_left(T, Acc1, S))).
g1_assert(right, E, rattle_g1_right/2) :-
    retractall(rattle_g1_right(_, _)),
    g1_expr(E, R1, H, X),
    assertz(rattle_g1_right([], 2)),
    assertz((rattle_g1_right([H|T], R) :- rattle_g1_right(T, R1), R is X)).

% The tree the reader finds in the emitted loop, back as a term over a and h.
g1_read_tree(Code, E) :-
    rt_function(Code, fn(_, _, _, _, [_, Loop, _])),
    ( Loop = for(_, _, [assign(acc, Op, R)]) ; Loop = rev_for(_, _, [assign(acc, Op, R)]) ), !,
    ( Op == set -> E0 = R ; E0 = op(Op, var(acc), R) ),
    g1_tree_of(E0, E).

g1_tree_of(var(acc), a).
g1_tree_of(var(item), h).
g1_tree_of(int(I), I).
g1_tree_of(op(Op, L0, R0), E) :-
    g1_tree_of(L0, L), g1_tree_of(R0, R),
    memberchk(Op-S, [add-(+), sub-(-), mul-(*)]), E =.. [S, L, R].

% The emitted code has the clause's own operation tree. (The search can't see
% this: another grouping can give the same value and overflow elsewhere.) Two
% trees aside: a + -K, which is also how SWI stores a - K, is read as a - K,
% and the one-operation steps keep their S2.1 and S2.3 names and operand order.
test_g1_code_trees :-
    maraca_check('Rattle: the emitted step has the operation tree of the clause',
        forall(( member(Dir, [left, right]), g1_tree(E) ),
            (   g1_assert(Dir, E, PI), g1_plain(PI, Code, _), g1_read_tree(Code, Got),
                (   Got == E -> true
                ;   format('  ~w ~q: got ~q~n', [Dir, E, Got]), fail
                ) ))).

% One name, one definition: the name gives the step, and nothing else does.
test_g1_names :-
    T = 'Rattle: each step gets its own definition name, whatever the predicate',
    findall(Def, ( ( member(E, [a + 2 * 3, a + 23, a + 2 + 3, a * 2 + 3, a * (2 + 3), a - 2, a * -2, a * 2]), Dir = left
                   ; g1_tree(E), member(Dir, [left, right]) ),
                   g1_assert(Dir, E, PI), g1_plain(PI, Code, Specs), g1_def_name(Code, Def),
                   format(string(Sig), "\npub ~s : ℤ → List ℤ → Type 0\n", [Def]),
                   sub_string(Specs, _, _, _, Sig) ), Defs),
    length(Defs, N), sort(Defs, Sorted), length(Sorted, N1),
    (   N =:= 56, N1 =:= N -> pass(T) ;   fail_test(T, N-N1) ).

g1_def_name(Code, Def) :-
    once(sub_string(Code, B, _, _, "{ specs.")), B1 is B + 8,
    sub_string(Code, B1, _, 0, Rest), split_string(Rest, " ", "", [Def|_]).

% SWI stores Acc - 1 as Acc + -1; both are emitted as a subtraction, but
% Acc + -2^63 keeps the +, as 2^63 is no i64 literal.
test_g1_stored_minus :-
    T = 'Rattle: Acc - 1, stored as Acc + -1, is emitted as a subtraction',
    g1_assert(left, a - 1, PI), g1_plain(PI, C1, S1),
    g1_assert(left, a + -1, PI), g1_plain(PI, C2, S2),
    g1_assert(right, h - 1, PR), g1_plain(PR, C3, _),
    g1_assert(left, a + -9223372036854775808, PI), g1_plain(PI, C4, S4),
    (   C1 == C2, S1 == S2, sub_string(C1, _, _, _, "acc -= 1;"),
        sub_string(C1, _, _, _, "(λ total _. total -ℤ pos 1)"),
        sub_string(C3, _, _, _, "acc = item - 1;"), sub_string(C3, _, _, _, "(λ item _. item -ℤ pos 1)"),
        sub_string(C4, _, _, _, "acc += -9223372036854775808;"),
        sub_string(S4, _, _, _, "(total +ℤ (pos 0 -ℤ pos 9223372036854775808))")
    ->  pass(T) ;   fail_test(T, C1-C3-C4) ).

test_g1_refused_literals :-
    T = 'Rattle: a literal or a constant part of a step outside i64 is refused at generation',
    Big = 9223372036854775808,
    (   forall(( member(Dir, [left, right]),
                 member(E-Want, [a * Big - rattle_step_literal, a + h * -9223372036854775809 - rattle_step_literal,
                                 a + 9223372036854775807 * 2 - rattle_step_constant,
                                 h - (4611686018427387904 + 4611686018427387904) * a - rattle_step_constant]),
                 member(Form, [plain, dialect]) ),
               ( g1_assert(Dir, E, PI),
                 catch(( rattle_target:compile_predicate(PI, [rattle_form(Form)], _), R = emitted ),
                       error(domain_error(D, _), _), R = D),
                 R == Want ))
    ->  pass(T) ;   fail_test(T, 'accepted, or another error') ).

g1_search(PI, CodeEdits, SpecsEdits, Opts, Report) :-
    g1_plain(PI, Code0, Specs0),
    foldl(edit, CodeEdits, Code0, Code), foldl(edit, SpecsEdits, Specs0, Specs),
    contract_search(Code, Specs, g1_source(PI), [runs(2000), seed(1)|Opts], Report).

test_g1_contract_search :-
    forall(g1_case(PI, _, _, _, _),
        maraca_check_fmt('Rattle: no counter-example to the ~w contracts', [PI],
            ( g1_search(PI, [], [], [], R),
              (   R = report(stats(N, Held, Refused, Stronger), []), Held > 0
              ->  format('  ~d sampled inputs: requires held on ~d, refused ~d (~d of those the code would handle)~n',
                         [N, Held, Refused, Stronger])
              ;   format('  ~q~n', [R]), fail
              ) ))).

% g1_pinned(PI, Args, Verdict): an input at the edge that holds, and one where
% only an intermediate value leaves i64 while every running value fits.
g1_pinned(horner/3, [[7], 922337203685477580], held(ok)).
g1_pinned(horner/3, [[-8], 922337203685477581], refused(panics)).
g1_pinned(sum_squares/3, [[3037000499], 0], held(ok)).
g1_pinned(sum_squares/3, [[3037000500], -9223372036854775808], refused(panics)).
g1_pinned(neg_affine/3, [[-3], 4611686018427387904], held(ok)).
g1_pinned(neg_affine/3, [[-9223372036854775808], 4611686018427387905], refused(panics)).
g1_pinned(neg_affine/3, [[9223372036854775807], -4611686018427387904], refused(panics)).
% dot's review of 2769646: the exact result is 0, but Acc + H leaves i64; and a
% right fold runs the rest even when the step ignores its value.
g1_pinned(cancel_pair/3, [[0, 1], 9223372036854775807], held(ok)).
g1_pinned(cancel_pair/3, [[1], 9223372036854775807], refused(panics)).
g1_pinned(cancel_pair/3, [[], 9223372036854775807], held(ok)).
g1_pinned(head_square/2, [[3, 3037000499]], held(ok)).
g1_pinned(head_square/2, [[3, 3037000500]], refused(panics)).
g1_pinned(head_square/2, [[]], held(ok)).
g1_pinned(poly_right/2, [[7, 922337203685477580]], held(ok)).
g1_pinned(poly_right/2, [[-8, 922337203685477581]], refused(panics)).
g1_pinned(sub_square_right/2, [[0, 3037000500]], held(ok)).
g1_pinned(sub_square_right/2, [[9223372036854775807, 3037000501]], refused(panics)).

test_g1_contract_pinned :-
    maraca_check('Rattle: G1 requires admit a step at the edge and refuse one whose intermediate value leaves i64',
        forall(g1_pinned(PI, Args, Want),
            (   g1_plain(PI, Code, Specs), classify_input(Code, Specs, g1_source(PI), Args, V),
                ( V == Want -> true ; format('  ~w ~q: expected ~q, got ~q~n', [PI, Args, Want, V]), fail )
            ))).

g1_search_finds(PI, Label, CodeEdits, SpecsEdits, Kind) :-
    format(atom(T), 'Rattle: search finds ~w (~w)', [Label, PI]),
    maraca_check(T,
        ( g1_search(PI, CodeEdits, SpecsEdits, [], R),
          (   R = report(_, Cexs), subsumes_member(Kind, Cexs) -> true
          ;   format('  expected ~q, got ~q~n', [Kind, R]), fail
          ) )).

subsumes_member(Pattern, Xs) :- member(X, Xs), subsumes_term(Pattern, X), !.

% dot's note on T3: a requires that bounds only the running values misses a
% step that leaves i64 on the way to a value that fits.
test_g1_contract_finds :-
    g1_search_finds(horner/3, 'the overflow when the intermediate product is not bounded',
        [], ["\n    × Fits 64 (total *ℤ pos 10)"-""], cex(panic_under_requires, _, overflow(mul))),
    g1_search_finds(neg_affine/3, 'the overflow when the first intermediate is not bounded',
        [], ["\n    × Fits 64 (total *ℤ (pos 0 -ℤ pos 2))"-""], cex(panic_under_requires, _, overflow(mul))),
    g1_search_finds(neg_affine/3, 'the overflow when the second intermediate is not bounded',
        [], ["\n    × Fits 64 (x +ℤ pos 1)"-""], cex(panic_under_requires, _, overflow(add))),
    g1_search_finds(horner/3, 'a step that groups the other way',
        ["acc * 10 + item"-"acc * (10 + item)"], [], cex(ensures_violated, _, _)),
    g1_search_finds(poly_right/2, 'an ensures with another literal',
        ["pos 10 *ℤ total) (pos 0)"-"pos 11 *ℤ total) (pos 0)"], [], cex(ensures_violated, _, _)),
    g1_search_finds(sub_square_right/2, 'a loop from left to right',
        ["items.iter().rev()"-"items"], [], cex(ensures_violated, _, _)),
    % Only an item whose square is past i64 and a seed near i64::MIN together
    % show the missing square, and the sampled inputs miss that pair. The input
    % itself shows it, and the rewrite check refuses the rule whatever the input.
    maraca_check('Rattle: the search misses an unbounded square that one input and the rewrite check show (sum_squares/3)',
        ( Drop = "\n    × Fits 64 (x *ℤ x)"-"",
          g1_search(sum_squares/3, [], [Drop], [], report(_, [])),
          g1_plain(sum_squares/3, Code, Specs0), edit(Drop, Specs0, Specs),
          classify_input(Code, Specs, g1_source(sum_squares/3), [[3037000500], -9223372036854775808],
                         held(cex(panic_under_requires, overflow(mul)))),
          rewrite_check(Code, Specs, [], rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), _)) )).

% The rewrite check matches the golden folds and every g1_tree/1 step; its
% mutants are tested in maraca-pl (tests/test_rewrite.pl, g1_mutants).
test_g1_rewrite_check :-
    forall(g1_case(PI, _, _, _, _),
        maraca_check_fmt('Rattle: rewrite of ~w by its loop theorem and T3 matches its ensures', [PI],
            ( g1_plain(PI, Code, Specs), rewrite_check(Code, Specs, [], rewrite(matched, _)) ))),
    maraca_check('Rattle: rewrite matches the contract of every step tree, left and right',
        forall(( member(Dir, [left, right]), g1_tree(E) ),
            (   g1_assert(Dir, E, PI), g1_plain(PI, Code, Specs),
                parses(Code), antt_syntax:antt_check_text(Specs, ok),
                rewrite_check(Code, Specs, [], R),
                ( R = rewrite(matched, _) -> true ; format('  ~w ~q: ~q~n', [Dir, E, R]), fail )
            ))),
    maraca_check('Rattle: rewrite T3 does not apply when an intermediate value is not bounded (horner/3)',
        ( g1_plain(horner/3, Code, Specs0), edit("\n    × Fits 64 (total *ℤ pos 10)"-"", Specs0, Specs),
          rewrite_check(Code, Specs, [], rewrite(not_shown(does_not_apply(t3, [fits_def_matches_step])), [t1(_)])) )).

test_g1_theorem_samples :-
    forall(g1_case(PI, _, _, _, _),
        maraca_check_fmt('Rattle: the loop theorem and T3 agree with the ~w code on sampled inputs', [PI],
            ( g1_plain(PI, Code, Specs), theorem_samples(Code, Specs, [runs(1000), seed(1)], R),
              (   R = samples(stats(_, H), []), H > 0 -> true ;   format('  ~q~n', [R]), fail ) ))).

test_g1_fixed_refused :-
    T = 'Rattle: fixed main refuses a list on which only an intermediate value leaves i64',
    Max = 9223372036854775807, Min is -Max - 1,
    (   catch(rattle_target:compile_predicate(sum_squares/3, [rattle_form(dialect), seed(Min), items([3037000500])], _),
              error(domain_error(rattle_i64_running_values, _), _), C1 = true), C1 == true,
        catch(rattle_target:compile_predicate(poly_right/2, [rattle_form(dialect), items([-8, 922337203685477581])], _),
              error(domain_error(rattle_i64_running_values, _), _), C2 = true), C2 == true,
        catch(rattle_target:compile_predicate(cancel_pair/3, [rattle_form(dialect), seed(Max), items([1])], _),
              error(domain_error(rattle_i64_running_values, _), _), C3 = true), C3 == true,
        catch(rattle_target:compile_predicate(head_square/2, [rattle_form(dialect), items([3, 3037000500])], _),
              error(domain_error(rattle_i64_running_values, _), _), C4 = true), C4 == true,
        rattle_target:compile_predicate(poly_right/2, [rattle_form(dialect), items([7, 922337203685477580])], _)
    ->  pass(T) ;   fail_test(T, 'intermediate value outside i64 accepted') ).

test_g1_driver_spec :-
    T = 'Rattle: driver totals check takes a step expression and refuses a malformed one',
    (   rattle_driver_main(dialect, i64_list_totals(expr(op(mul, int(-3), acc)), 1), "f(&driver_input)", M),
        sub_string(M, _, _, _, "for _ in &driver_input {"), sub_string(M, _, _, _, "(-3_i64).checked_mul(driver_total)"),
        forall(member(Bad, [expr(_), expr(acc), expr(op(div, acc, item)), expr(op(add, acc, seed)), expr(op(add, acc, 1.5))]),
               ( catch(( rattle_driver_main(dialect, i64_list_right_totals(Bad, 0), "f()", _), C = none ),
                       error(domain_error(rattle_fold_step, _), _), C = refused), C == refused )),
        % dot's review of 2769646: the helper checks the step's literals and
        % constant parts too, not only its shape.
        forall(( member(Bad-Want, [expr(op(add, acc, int(9223372036854775808)))-rattle_step_literal,
                                   expr(op(mul, op(add, int(9223372036854775807), int(1)), int(0)))-rattle_step_constant]),
                 member(In, [i64_list_totals(Bad, 0), i64_list_right_totals(Bad, 0)]) ),
               ( catch(( rattle_driver_main(dialect, In, "f()", _), C2 = none ),
                       error(domain_error(D, _), _), C2 = D), C2 == Want ))
    ->  pass(T) ;   fail_test(T, 'bad step accepted or good one refused') ).

% Drivers built with overflow checks and optimized without them, against SWI:
% g1_driver_case(PI, Arg, Expect), Expect = swi (SWI's value) or refused.
g1_driver_case(horner/3, "1,2,3", swi).
g1_driver_case(horner/3, "", swi).
g1_driver_case(horner/3, "922337203685477580,1,2", refused).
g1_driver_case(sum_squares/3, "3,-2,5", swi).
g1_driver_case(sum_squares/3, "3037000500", refused).
g1_driver_case(neg_affine/3, "3,-2,5", swi).
g1_driver_case(neg_affine/3, "9223372036854775807", refused).
g1_driver_case(cancel_pair/3, "4,-9", swi).
g1_driver_case(cancel_pair/3, "", swi).
g1_driver_case(head_square/2, "3,-4", swi).
g1_driver_case(head_square/2, "", swi).
g1_driver_case(head_square/2, "3,3037000500", refused).
g1_driver_case(poly_right/2, "7,922337203685477580", swi).
g1_driver_case(poly_right/2, "-8,922337203685477581", refused).
g1_driver_case(sub_square_right/2, "4,-3,2", swi).
g1_driver_case(sub_square_right/2, "9223372036854775807,3037000501", refused).

% Steps whose driver has another shape: no item, no accumulator, and a literal
% first. (E, Arg, Expect)
g1_extra_step(-3 * a + 1, "5,5", swi).
g1_extra_step(h * h, "4,-3", swi).
g1_extra_step(h * h, "3037000500,1", refused).
g1_extra_step(2 - a, "1,2,3", swi).

test_g1_swi :-
    T = 'Rattle: G1 drivers match SWI and refuse a value outside i64 (overflow checks on and -O)',
    (   process_which(rustc)
    ->  forall(( g1_case(PI, _, _, _, _), g1_flags(Flags) ),
            ( findall(Arg-Expect, g1_driver_case(PI, Arg, Expect), Cases), g1_swi_cases(PI, Flags, Cases, T) )),
        findall(E, g1_extra_step(E, _, _), Es0), sort(Es0, Es),
        forall(( member(E, Es), member(Dir, [left, right]) ),
            ( g1_assert(Dir, E, PI), findall(Arg-Expect, g1_extra_step(E, Arg, Expect), Cases),
              g1_swi_cases(PI, ['-D', warnings, '-O', '-C', 'overflow-checks=off'], Cases, T-E) ))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

g1_flags(['-D', warnings, '-C', 'overflow-checks=on']).
g1_flags(['-D', warnings, '-O', '-C', 'overflow-checks=off']).

g1_swi_cases(PI, Flags, Cases, T) :-
    g1_start(PI, 0, Start),
    rattle_target:compile_predicate(PI, [rattle_form(dialect), input(args)|Start], Code),
    with_built_flags(Code, rattle_g1, Flags, Bin,
        forall(member(Arg-Expect, Cases),
            (   run_bin(Bin, [Arg], S, O),
                (   Expect == refused -> S == exit(2), O == ""
                ;   ( Arg == "" -> Items = [] ; split_string(Arg, ",", "", Ps), maplist([P, N]>>number_string(N, P), Ps, Items) ),
                    ( PI = _/3 -> Args = [Items, 0] ; Args = [Items] ),
                    g1_source(PI, Args, V), S == exit(0), number_string(Got, O), Got =:= V
                )
            ->  format('[PASS] ~w (~w [~w] ~w)~n', [T, PI, Arg, Flags])
            ;   fail_test(T, case(PI, Arg, Flags, Expect, S, O))
            )), T).

% Stage 5, G2: two calls on earlier numbers combined with F1 op F2, op one of
% + - *, the base cases and the decrements taken from the clauses. Fibonacci's
% own values keep S2.4's loop; these take the window loop.
:- dynamic mul_fib/2, perrin/2, sub_from_one/2, period_six/2, doubling/2, skip_odd/2, min_base/2,
           rattle_g2_probe/2.
mul_fib(0, 1).
mul_fib(1, 2).
mul_fib(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, mul_fib(N1, F1), mul_fib(N2, F2), F is F1 * F2.
perrin(0, 3).
perrin(1, 0).
perrin(2, 2).
perrin(N, F) :- N > 2, N1 is N - 2, N2 is N - 3, perrin(N1, F1), perrin(N2, F2), F is F1 + F2.
sub_from_one(1, -3).
sub_from_one(2, 5).
sub_from_one(N, F) :- N > 2, N1 is N - 1, N2 is N - 2, sub_from_one(N1, F1), sub_from_one(N2, F2), F is F2 - F1.
period_six(0, 0).
period_six(1, 1).
period_six(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, period_six(N1, F1), period_six(N2, F2), F is F1 - F2.
doubling(0, 1).
doubling(N, F) :- N > 0, N1 is N - 1, N2 is N - 1, doubling(N1, F1), doubling(N2, F2), F is F1 + F2.
% dot's review of baf848b. An even n needs only even numbers, all 0, but the loop
% computes n = 5 on the way to 6, so the domain ends at 4 (test_g2_skipped).
skip_odd(0, 0).
skip_odd(1, 9223372036854775807).
skip_odd(2, 0).
skip_odd(3, 9223372036854775807).
skip_odd(N, F) :- N > 3, N1 is N - 2, N2 is N - 4, skip_odd(N1, F1), skip_odd(N2, F2), F is F1 + F2.
% i64::MIN, then 0 for ever; its magnitude, 2^63, is no i64.
min_base(0, -9223372036854775808).
min_base(N, F) :- N > 0, N1 is N - 1, N2 is N - 1, min_base(N1, F1), min_base(N2, F2), F is F1 - F2.

% g2_case(Pred, First, Bases, Combine, Max, Def): the clauses above written out
% by hand, Combine on the values a and b before (v(A) op v(B)); Max the last n
% whose values fit in an i64, or none; Def the specs' name.
g2_case(mul_fib, 0, [1, 2], v(1) * v(2), 10, 'TwoCallMulLag1Lag2At0Lit1Lit2').
g2_case(perrin, 0, [3, 0, 2], v(2) + v(3), 155, 'TwoCallAddLag2Lag3At0Lit3Lit0Lit2').
g2_case(sub_from_one, 1, [-3, 5], v(2) - v(1), 89, 'TwoCallSubLag2Lag1At1Neg3Lit5').
g2_case(period_six, 0, [0, 1], v(1) - v(2), none, 'TwoCallSubLag1Lag2At0Lit0Lit1').
g2_case(doubling, 0, [1], v(1) + v(1), 62, 'TwoCallAddLag1Lag1At0Lit1').
g2_case(skip_odd, 0, [0, 9223372036854775807, 0, 9223372036854775807], v(2) + v(4), 4,
        'TwoCallAddLag2Lag4At0Lit0Lit9223372036854775807Lit0Lit9223372036854775807').
g2_case(min_base, 0, [-9223372036854775808], v(1) - v(1), none, 'TwoCallSubLag1Lag1At0Neg9223372036854775808').

%% g2_value(+Pred, +N, -V): the predicate's value by a table from the bottom
%  up, as the predicates themselves are exponential; test_g2_domain checks the
%  two agree. Fails below the first base case, as they do.
g2_value(Pred, N, V) :-
    g2_case(Pred, L, Bs, E, _, _),
    N >= L,
    reverse(Bs, Newest),
    length(Bs, K), Last is L + K - 1,
    (   N =< Last -> I is N - L, nth0(I, Bs, V)
    ;   Steps is N - Last, g2_steps(Steps, E, Newest, V)
    ).
g2_steps(0, _, [V|_], V) :- !.
g2_steps(S, E, Vs, V) :-
    E =.. [Op, v(A), v(B)], nth1(A, Vs, X), nth1(B, Vs, Y),
    G =.. [Op, X, Y], W is G, S1 is S - 1,
    g2_steps(S1, E, [W|Vs], V).
g2_source(Pred, [N], V) :- g2_value(Pred, N, V).

g2_plain(Pred, Code, Specs) :-
    rattle_target:compile_predicate(Pred/2, [], Code),
    rattle_specs(Pred/2, Specs).
g2_code(Pred, Opts, Code) :-
    rattle_target:compile_predicate(Pred/2, [rattle_form(dialect)|Opts], Code).

test_g2_domain :-
    T = 'Rattle: G2 domains end at the last n whose values fit in an i64, and the table agrees with SWI',
    (   forall(g2_case(Pred, L, _, _, Max, _),
            (   Top is L + 14,
                forall(between(L, Top, N), ( G =.. [Pred, N, V], findall(V, G, [V1]), g2_value(Pred, N, V1) )),
                (   Max == none
                ->  forall(between(0, 400, N), ( g2_value(Pred, N, V2), rattle_target:rattle_in_i64(V2) ))
                ;   Past is Max + 1,
                    forall(between(L, Max, N), ( g2_value(Pred, N, V3), rattle_target:rattle_in_i64(V3) )),
                    g2_value(Pred, Past, V4), \+ rattle_target:rattle_in_i64(V4)
                ) ))
    ->  pass(T) ;   fail_test(T, 'wrong domain in g2_case/6 or table') ).

test_g2_plain :-
    forall(g2_case(Pred, L, _, _, Max, Def),
        (   format(atom(T), 'Rattle: ~w/2 plain form and specs match golden files, lint clean', [Pred]),
            (   rattle_compile_pattern(Pred/2, [], multicall_linear_recursion, _),
                g2_plain(Pred, Code, Specs),
                format(atom(RtFile), 'tests/fixtures/rattle/~w.rt', [Pred]),
                format(atom(AnttFile), 'tests/fixtures/rattle/~w_specs.antt', [Pred]),
                read_file_to_string(RtFile, GoldenRt, [encoding(utf8)]), Code == GoldenRt,
                read_file_to_string(AnttFile, GoldenAntt, [encoding(utf8)]), Specs == GoldenAntt,
                (   Max == none -> format(string(Req), "requires { pos ~d ≤ℤ n }", [L])
                ;   format(string(Req), "requires { pos ~d ≤ℤ n × n ≤ℤ pos ~d }", [L, Max]) ),
                sub_string(Code, _, _, _, Req),
                format(string(Ens), "ensures { result ≡ specs.~wSpec n }", [Def]), sub_string(Code, _, _, _, Ens),
                sub_string(Code, _, _, _, "EXPERIMENTAL"), sub_string(Specs, _, _, _, "EXPERIMENTAL"),
                \+ sub_string(Code, _, _, _, "fn main"),
                lint_rattle_source(Code, [], []), allowlist_problems(Code, [])
            ->  pass(T) ;   fail_test(T, 'plain form or specs differ from tests/fixtures/rattle, or lint problem') ) )).

% The .rs form has the same loop, but for the step let's type.
test_g2_dialect :-
    forall(g2_case(Pred, L, _, _, Max, _),
        (   format(atom(T), 'Rattle: ~w/2 .rs form, fixed and args, has the plain form\'s loop, lint clean', [Pred]),
            (   g2_plain(Pred, Plain, _), g2_code(Pred, [], F), g2_code(Pred, [input(args)], A),
                once(sub_string(Plain, B, _, _, "\n{\n")), B1 is B + 1, sub_string(Plain, B1, _, 0, Block0),
                edit("let next: i64 ="-"let next =", Block0, Block),
                sub_string(F, _, _, _, Block), sub_string(A, _, _, _, Block),
                format(string(Call), "println!(\"{}\", ~w(~d));", [Pred, L]), sub_string(F, _, _, _, Call),
                ( Max == none -> Hi = 9223372036854775807 ; Hi = Max ),
                format(string(ACall), "~w(driver_input)", [Pred]),
                rattle_driver_main(dialect, i64(L, Hi), ACall, Main),
                sub_string(A, _, _, 0, Main),
                \+ sub_string(F, _, _, _, "requires"),
                lint_rattle_source(F, [form(dialect)], []), allowlist_problems(F, []),
                lint_rattle_source(A, [form(dialect)], []), allowlist_problems(A, [])
            ->  pass(T) ;   fail_test(T, 'bad .rs form') ) )),
    T2 = 'Rattle: mul_fib/2 .rs form with input(args) matches golden file',
    g2_code(mul_fib, [input(args)], Args),
    read_file_to_string('tests/fixtures/rattle/mul_fib_args.rs', Golden, [encoding(utf8)]),
    (   Args == Golden -> pass(T2) ;   fail_test(T2, 'differs from tests/fixtures/rattle/mul_fib_args.rs') ).

test_maraca_g2 :-
    forall(g2_case(Pred, _, _, _, _, _),
        maraca_check_fmt('Rattle: ~w/2 forms and specs parse (maraca-pl)', [Pred],
            ( g2_plain(Pred, Code, Specs), parses(Code), antt_syntax:antt_check_text(Specs, ok),
              g2_code(Pred, [], F), parses(F), g2_code(Pred, [input(args)], A), parses(A) ))).

% g2_probe(+Clauses, :Goal): Clauses as rattle_g2_probe/2 while Goal runs.
g2_probe(Clauses, Goal) :-
    retractall(rattle_g2_probe(_, _)),
    forall(member(C, Clauses), assertz(C)),
    call_cleanup(once(Goal), retractall(rattle_g2_probe(_, _))).
g2_result(Clauses, R) :-
    g2_probe(Clauses,
        catch(( rattle_target:compile_predicate(rattle_g2_probe/2, [], _),
                rattle_target:rattle_specs(rattle_g2_probe/2, S), R = specs(S) ),
              error(domain_error(D, _), _), R = refused(D))).
% g2_clauses(+First, +Bases, +A, +B, +Expr, -Clauses): Expr over f1 and f2, the
% values at N - A and N - B.
g2_clauses(L, Bs, A, B, Expr0, Clauses) :-
    findall(rattle_g2_probe(X, V), ( nth0(I, Bs, V), X is L + I ), Facts),
    length(Bs, K), G is L + K - 1,
    g2_expr(Expr0, F1, F2, Expr),
    Rule = (rattle_g2_probe(N, F) :- N > G, N1 is N - A, N2 is N - B,
                rattle_g2_probe(N1, F1), rattle_g2_probe(N2, F2), F is Expr),
    append(Facts, [Rule], Clauses).
g2_expr(f1, F1, _, F1) :- !.
g2_expr(f2, _, F2, F2) :- !.
g2_expr(E0, F1, F2, E) :- compound(E0), !, E0 =.. [Op|As0], maplist({F1, F2}/[A0, A]>>g2_expr(A0, F1, F2, A), As0, As), E =.. [Op|As].
g2_expr(E, _, _, E).

g2_spec_name(Clauses, Def) :-
    g2_result(Clauses, specs(S)),
    once(sub_string(S, B, _, _, "\npub ")), B1 is B + 5, sub_string(S, B1, _, 0, Rest),
    once(sub_string(Rest, E, _, _, "Nat : ")), sub_string(Rest, 0, E, _, Def).

% Every shape gets its own name, and the combine keeps its operands: F1 - F2
% and F2 - F1 differ, while a call written in the other order doesn't count.
test_g2_names :-
    T = 'Rattle: G2 specs names tell the shapes apart, and calls or steps in another order give the same one',
    findall(L-Bs-A-B-E, ( member(E, [f1 + f2, f1 - f2, f2 - f1, f1 * f2]),
                          member(Bs-A-B, [[3, 4]-1-2, [-3, 4]-1-2, [3, 4]-2-2, [34]-1-1, [1, 2, 3]-1-3, [12, 3, 4]-3-2]),
                          member(L, [0, 1, 4]) ), Shapes),
    findall(D, ( member(L-Bs-A-B-E, Shapes), g2_clauses(L, Bs, A, B, E, Cs), g2_spec_name(Cs, D) ), Ds),
    length(Shapes, NS), length(Ds, ND),
    % f1 op f2 and f2 op f1 are one shape when both decrements are the same.
    sort(Ds, Sorted), length(Sorted, NU), Same is 2 * 3,
    B0 = rattle_g2_probe(0, 3), B1 = rattle_g2_probe(1, 4),
    C1 = (rattle_g2_probe(N, F) :- N > 1, N1 is N - 1, N2 is N - 2, rattle_g2_probe(N1, F1), rattle_g2_probe(N2, F2), F is F1 - F2),
    C2 = (rattle_g2_probe(P, G) :- P > 1, P1 is P - 1, P2 is P - 2, rattle_g2_probe(P2, G2), rattle_g2_probe(P1, G1), G is G1 - G2),
    C3 = (rattle_g2_probe(Q, H) :- Q > 1, Q2 is Q + -2, Q1 is Q + -1, rattle_g2_probe(Q1, H1), rattle_g2_probe(Q2, H2), H is H1 - H2),
    findall(D, ( member(C, [C1, C2, C3]), g2_spec_name([B1, B0, C], D) ), Orders),
    (   ND == NS, NU =:= NS - Same,
        Orders == ["TwoCallSubLag1Lag2At0Lit3Lit4", "TwoCallSubLag1Lag2At0Lit3Lit4", "TwoCallSubLag1Lag2At0Lit3Lit4"]
    ->  pass(T) ;   fail_test(T, names(NS, ND, NU, Orders)) ).

% Refused shapes among accepted ones, so that a refusal isn't the probe failing
% for another reason. test_fib_shapes has the refused goals and guards.
test_g2_shapes :-
    T = 'Rattle: G2 accepts F1 op F2 in its exact shape only',
    No = refused(rattle_supported_predicate),
    Cases = [g(0, [1, 2], 1, 2, f1 * f2)-emitted,
             g(6, [1, 2], 1, 2, f1 * f2)-emitted,          % last base case 7
             g(7, [1, 2], 1, 2, f1 * f2)-No,               % and 8
             g(-1, [1, 2], 1, 2, f1 * f2)-No,
             g(0, [1, 2, 3], 1, 2, f1 * f2)-No,            % a base case more than the decrements reach
             g(0, [1, 2], 1, 3, f1 * f2)-No,               % and one less
             g(0, [1, 2, 3], 1, 3, f1 * f2)-emitted,
             g(0, [1, 2], 0, 2, f1 * f2)-No,
             g(0, [1, 2], -1, 2, f1 * f2)-No,
             g(0, [1, 2.0], 1, 2, f1 * f2)-No,
             g(0, [1, 9223372036854775807], 1, 2, f1 * f2)-emitted,
             g(0, [1, 9223372036854775808], 1, 2, f1 * f2)-refused(rattle_base),
             g(0, [-9223372036854775808, 1], 1, 2, f1 + f2)-emitted,
             g(0, [1, 2], 1, 2, f1 // f2)-No,
             g(0, [1, 2], 1, 2, max(f1, f2))-No,
             g(0, [1, 2], 1, 2, f1 * f1)-No,
             g(0, [1, 2], 1, 2, f1 * 2)-No,
             g(0, [1, 2], 1, 2, f1)-No,
             g(0, [1, 2], 1, 2, f1 + f2 * f2)-No],
    findall(G-R, ( member(G-_, Cases), G = g(L, Bs, A, B, E), g2_clauses(L, Bs, A, B, E, Cs),
                   g2_result(Cs, R0), ( R0 = specs(_) -> R = emitted ; R = R0 ) ), Rs),
    (   Rs == Cases -> true ; subtract(Rs, Cases, Diff), fail_test(T, Diff) ),
    % One step variable for both calls, and base cases with a gap or twice.
    Gap = [rattle_g2_probe(0, 1), rattle_g2_probe(2, 1),
           (rattle_g2_probe(N, F) :- N > 2, N1 is N - 1, N2 is N - 2, rattle_g2_probe(N1, F1), rattle_g2_probe(N2, F2), F is F1 * F2)],
    Twice = [rattle_g2_probe(0, 1), rattle_g2_probe(0, 2),
             (rattle_g2_probe(P, G2) :- P > 1, P1 is P - 1, P2 is P - 2, rattle_g2_probe(P1, H1), rattle_g2_probe(P2, H2), G2 is H1 * H2)],
    One = [rattle_g2_probe(0, 1),
           (rattle_g2_probe(Q, K) :- Q > 0, Q1 is Q - 1, rattle_g2_probe(Q1, K1), rattle_g2_probe(Q1, K2), K is K1 + K2)],
    (   forall(member(Cs1, [Gap, Twice, One]), g2_result(Cs1, No))
    ->  ( Rs == Cases -> pass(T) ; true )
    ;   fail_test(T, 'gap, twice or one step variable accepted') ).

% A value past the domain that SWI can give is still refused: the loop would
% leave i64 on the way (dot's review of baf848b).
test_g2_skipped :-
    T = 'Rattle: skip_odd/2 takes n = 4 and refuses 5 and 6, though SWI gives 0 for 6',
    (   skip_odd(4, 0), findall(V, skip_odd(6, V), [0]),
        g2_code(skip_odd, [n(4)], _),
        forall(member(N, [5, 6]),
               ( catch(( g2_code(skip_odd, [n(N)], _), C = none ), error(domain_error(D, N1), _), C = D-N1),
                 C == rattle_two_call_n-N ))
    ->  pass(T) ;   fail_test(T, 'wrong domain') ),
    maraca_check('Rattle: skip_odd/2 contract holds at 4 and refuses 5 and 6, where the code panics',
        ( g2_plain(skip_odd, Code, Specs),
          forall(member(N2-Want, [4-held(ok), 5-refused(panics), 6-refused(panics)]),
                 classify_input(Code, Specs, g2_source(skip_odd), [N2], Want)) )),
    maraca_check('Rattle: min_base/2 contract gives i64::MIN at 0, then 0',
        ( g2_plain(min_base, Code2, Specs2),
          sub_string(Code2, _, _, _, "let mut prev1: i64 = -9223372036854775808;"),
          sub_string(Specs2, _, _, _, "Nat zero = pos 0 -ℤ pos 9223372036854775808\n"),
          rattle_contract_search:rt_function(Code2, Fn),
          forall(member(N3-V3, [0-(-9223372036854775808), 1-0, 2-0]),
                 ( rattle_contract_search:run_function(Fn, [N3], [], returned(V3)),
                   classify_input(Code2, Specs2, g2_source(min_base), [N3], held(ok)) )) )).

% No bound known within the cap: refused, not guessed. No shape the hook takes
% was found that gets there (its base cases end at 7), so the walk is asked
% directly, with a cap too small for perrin/2.
test_g2_undecided :-
    T = 'Rattle: a sequence that neither overflows nor repeats within the cap gets no domain',
    (   rattle_target:list_to_assoc([[3, 0, 2]-true], Seen),
        rattle_target:rattle_two_call_walk(200, 3, [3, 0, 2], op(add, 2, 3), Seen, max(155)),
        \+ rattle_target:rattle_two_call_walk(100, 3, [3, 0, 2], op(add, 2, 3), Seen, _)
    ->  pass(T) ;   fail_test(T, 'wrong walk') ).

% The search on each contract, against the table. A loop that runs n times
% can't be run on any n, so period_six/2, which has no upper bound, is
% searched on a range.
g2_range(Pred, Opts) :- ( g2_case(Pred, _, _, _, none, _) -> Opts = [i64_range(-20, 500)] ; Opts = [] ).

g2_search(Pred, CodeEdits, SpecsEdits, Report) :-
    g2_plain(Pred, Code0, Specs0),
    foldl(edit, CodeEdits, Code0, Code),
    foldl(edit, SpecsEdits, Specs0, Specs),
    g2_range(Pred, Opts),
    contract_search(Code, Specs, g2_source(Pred), [runs(1000), seed(1)|Opts], Report).

test_g2_contract_search :-
    forall(g2_case(Pred, _, _, _, _, _),
        maraca_check_fmt('Rattle: no counter-example to the ~w/2 contracts', [Pred],
            ( g2_search(Pred, [], [], R),
              (   R = report(stats(N, Held, Refused, Stronger), []), Held > 0
              ->  format('  ~d sampled inputs: requires held on ~d, refused ~d (~d of those the code would handle)~n',
                         [N, Held, Refused, Stronger])
              ;   format('  ~q~n', [R]), fail
              ) ))).

test_g2_contract_pinned :-
    forall(g2_case(Pred, L, _, _, Max, _),
        maraca_check_fmt('Rattle: ~w/2 contracts hold on every n in the domain (or 0..100), and refuse its neighbours', [Pred],
            ( g2_plain(Pred, Code, Specs),
              ( Max == none -> Hi = 100 ; Hi = Max ),
              forall(between(L, Hi, N),
                     (   classify_input(Code, Specs, g2_source(Pred), [N], V),
                         ( V == held(ok) -> true ; format('  ~w: ~q~n', [N, V]), fail ) )),
              Below is L - 1,
              classify_input(Code, Specs, g2_source(Pred), [Below], refused(stronger)),
              (   Max == none -> true
              ;   Above is Max + 1, classify_input(Code, Specs, g2_source(Pred), [Above], refused(panics)) ) ))).

g2_search_finds(Pred, Label, CodeEdits, SpecsEdits, Expected) :-
    format(atom(T), 'Rattle: search finds ~w (~w/2)', [Label, Pred]),
    maraca_check(T,
        ( g2_search(Pred, CodeEdits, SpecsEdits, R),
          (   R = report(_, Cexs), subsumes_member(Expected, Cexs) -> true
          ;   format('  expected ~q, got ~q~n', [Expected, R]), fail
          ) )).

test_g2_contract_finds :-
    g2_search_finds(mul_fib, 'the overflow when the requires admits one more n',
        ["pos 10 }"-"pos 11 }"], [], cex(panic_under_requires, [11], overflow(mul))),
    g2_search_finds(sub_from_one, 'the n below the first base case when the requires admits it',
        ["pos 1 ≤ℤ"-"pos 0 ≤ℤ"], [], cex(ensures_violated, [0], _)),
    g2_search_finds(sub_from_one, 'a step with its operands exchanged',
        ["prev2 - prev1"-"prev1 - prev2"], [], cex(ensures_violated, [_], _)),
    g2_search_finds(period_six, 'specs with the operands exchanged',
        [], ["Nat (suc k) -ℤ TwoCallSubLag1Lag2At0Lit0Lit1Nat k"-"Nat k -ℤ TwoCallSubLag1Lag2At0Lit0Lit1Nat (suc k)"],
        cex(ensures_violated, [_], _)),
    g2_search_finds(perrin, 'a tail that returns another base value',
        ["if n == 1 { 0 }"-"if n == 1 { 1 }"], [], cex(ensures_violated, [1], result(1))),
    g2_search_finds(perrin, 'a loop that starts one step early',
        ["for _ in 3..=n"-"for _ in 2..=n"], [], cex(ensures_violated, [_], _)),
    g2_search_finds(doubling, 'specs with another base value',
        [], ["Nat zero = pos 1"-"Nat zero = pos 2"], cex(ensures_violated, [0], result(1))).

% The rewrite check (R6): T7 turns the loop into the recurrence's value and the
% specs into the same; its mutants are tested in maraca-pl (g2 tests there).
test_g2_rewrite_check :-
    forall(g2_case(Pred, L, _, _, Max, _),
        maraca_check_fmt('Rattle: rewrite of ~w/2 by T7 matches its ensures, and T7 agrees with the code', [Pred],
            ( g2_plain(Pred, Code, Specs),
              rewrite_check(Code, Specs, [], rewrite(matched, [t7(_), t7_specs(_)])),
              theorem_samples(Code, Specs, [], S),
              (   Max == none -> S = samples(_, [], sampled(range(L, _), _))
              ;   Held is Max - L + 1, S = samples(stats(_, Held), [], checked(every(L, Max), _)) ) ))),
    maraca_check('Rattle: rewrite matches the contract of every G2 shape tried, and no other domain of it',
        forall(( member(E, [f1 + f2, f1 - f2, f2 - f1, f1 * f2]),
                 member(Bs-A-B, [[3, 4]-1-2, [-3, 4]-2-1, [3, 4]-2-2, [-2]-1-1, [1, -2, 3]-1-3, [2, 0, -1, 5]-3-4]),
                 member(L, [0, 3]) ),
            (   g2_clauses(L, Bs, A, B, E, Cs),
                g2_probe(Cs, g2_plain(rattle_g2_probe, Code, Specs)),
                parses(Code), antt_syntax:antt_check_text(Specs, ok),
                rewrite_check(Code, Specs, [], R),
                ( R = rewrite(matched, _) -> true ; format('  ~q: ~q~n', [L-Bs-A-B-E, R]), fail ),
                (   sub_string(Code, B0, _, _, "n ≤ℤ pos ")
                ->  B1 is B0 + 9, sub_string(Code, B1, _, 0, Rest), split_string(Rest, " ", "", [HS|_]),
                    number_string(H, HS), H1 is H + 1,
                    format(string(Old), "n ≤ℤ pos ~d", [H]), format(string(New), "n ≤ℤ pos ~d", [H1]),
                    edit(Old-New, Code, Code1),
                    rewrite_check(Code1, Specs, [], rewrite(not_shown(does_not_apply(t7, [values_fit(window)])), []))
                ;   true
                ) ))).

test_g2_fixed_refused :-
    T = 'Rattle: fixed G2 main starts at the first base case and refuses n outside the domain',
    (   g2_code(sub_from_one, [n(89)], _), g2_code(period_six, [n(9223372036854775807)], _),
        forall(member(Pred-N, [sub_from_one-0, sub_from_one-90, mul_fib-11, mul_fib-(-1), period_six-(-1), period_six-9223372036854775808]),
               ( catch(( g2_code(Pred, [n(N)], _), C = none ), error(domain_error(D, N1), _), C = D-N1),
                 C == rattle_two_call_n-N )),
        catch(g2_code(mul_fib, [n(ten)], _), error(type_error(integer, ten), _), C2 = true), C2 == true,
        catch(g2_code(mul_fib, [input(stdin)], _), error(domain_error(rattle_input, stdin), _), C3 = true), C3 == true
    ->  pass(T) ;   fail_test(T, 'n outside the domain accepted, or one inside refused') ).

% The drivers on their whole domain (0..200 when it has no end) and just
% outside it, built with overflow checks and optimized without them.
test_g2_swi :-
    T = 'Rattle: G2 drivers match SWI on the domain and refuse outside it (overflow checks on and -O)',
    (   process_which(rustc)
    ->  forall(( g2_case(Pred, _, _, _, _, _), g1_flags(Flags) ),
            ( g2_code(Pred, [input(args)], Code),
              with_built_flags(Code, rattle_g2, Flags, Bin, g2_swi_cases(Pred, Bin, Flags, T), T) ))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

g2_swi_cases(Pred, Bin, Flags, T) :-
    g2_case(Pred, L, _, _, Max, _),
    ( Max == none -> Hi = 200, Outside = [] ; Hi = Max, Above is Max + 1, Above2 is Max + 2, Outside = [Above, Above2, 9223372036854775807] ),
    findall(N-S-O, ( between(L, Hi, N), number_string(N, Arg), run_bin(Bin, [Arg], S, O),
                     g2_value(Pred, N, V), \+ ( S == exit(0), number_string(Got, O), Got =:= V ) ), Bad),
    Below is L - 1,
    findall(N-S-O, ( member(N, [Below, -9223372036854775808|Outside]), number_string(N, Arg), run_bin(Bin, [Arg], S, O),
                     \+ ( S == exit(2), O == "" ) ), Bad2),
    (   Bad == [], Bad2 == [] -> format('[PASS] ~w (~w ~w)~n', [T, Pred, Flags])
    ;   fail_test(T, cases(Pred, Flags, Bad, Bad2)) ).

% Check 4: compile with overflow-checks, run, compare with SWI on nonzero seeds
sum_case(7, [], 'zero-length list with seed').
sum_case(7, [3,-2,5], 'mixed list with seed').
sum_case(0, [-4,-6,-1], 'negative list').

test_sum_swi_comparison :-
    T = 'Rattle: test_sum dialect build matches SWI',
    (   process_which(rustc)
    ->  forall(sum_case(Seed, Items, Label), sum_case_matches(Seed, Items, Label, T))
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

sum_case_matches(Seed, Items, Label, T) :-
    sum_code(dialect, [seed(Seed), items(Items)], Code),
    test_sum(Items, Seed, Expected),
    tmp_file(rattle_sum, Base),
    atom_concat(Base, '.rs', File),
    write_rattle_program(Code, File),
    process_create(path(rustc), ['--edition','2024','-C','overflow-checks=on','-o',Base,File],
                   [process(P1)]),
    process_wait(P1, S1),
    (   S1 == exit(0)
    ->  process_create(Base, [], [stdout(pipe(Out)), process(P2)]),
        read_string(Out, _, Raw), close(Out),
        process_wait(P2, S2),
        (   S2 \== exit(0)
        ->  fail_test(T, run_failed(Label, S2))
        ;   split_string(Raw, "", " \n", [Trim]),
            catch(number_string(Got, Trim), _, fail),
            Got =:= Expected
        ->  format('[PASS] ~w (~w)~n', [T, Label])
        ;   fail_test(T, mismatch(Label, Raw, Expected))
        )
    ;   fail_test(T, rustc_failed(Label, S1))
    ).

% Checks 3-4: rustc, skipped with a message when missing
test_rustc :-
    T = 'Rattle: rustc type-check',
    (   process_which(rustc)
    ->  rattle_target:compile_predicate(hello/0, [], Code),
        tmp_file(rattle_hello, Base),
        atom_concat(Base, '.rs', File),
        write_rattle_program(Code, File),
        process_create(path(rustc), ['--edition','2024','--emit=metadata','-o',Base,File],
                       [process(P)]),
        process_wait(P, Status),
        (   Status == exit(0) -> pass(T) ;   fail_test(T, Status) )
    ;   format('[SKIP] ~w: rustc not found~n', [T])
    ).

process_which(Exe) :- catch(absolute_file_name(path(Exe), _, [access(execute)]), _, fail).

run_tests :-
    nb_setval(rattle_failed, false),
    test_registered, test_hello, test_sanitize, test_lint_clean, test_lint_rejects, test_allowlist, test_allowlist_trait_methods, test_macro_allowlist_pass, test_macro_allowlist_flag, test_confinement_ok, test_confinement_missing, test_confinement_ensures, test_format_ok, test_format_template_not_literal, test_format_holes_mismatch, test_format_concat_part, test_format_write_template, test_format_panic_assert_message, test_lint_maraca_refuses, test_lint_char_literals, test_lint_raw_strings, test_lint_trait_decl_no_body, test_lint_fn_pointer_type, test_lint_rust_dialect_comment, test_lint_doc_unconfined, test_lint_ensures_in_comment, test_format_unbalanced_brace, test_format_unchecked_index, test_format_unchecked_named_arg, test_format_unchecked_named_hole, test_format_unchecked_width_index, test_format_unchecked_precision_star, test_format_unchecked_width_name, test_format_raw_string_inner_quote, test_format_raw_string_missing_arg, test_unsupported_refused, test_sum_plain_golden, test_sum_plain_shape, test_sum_plain_experimental, test_wrong_shapes_refused, test_sum_dialect_lint, test_unknown_form, test_binding_registered, test_component_registered, test_sum_swi_comparison, test_rustc,
    test_maraca_sum_plain, test_maraca_sum_dialect, test_maraca_hello, test_maraca_component, test_maraca_refuses_broken,
    test_maraca_specs, test_maraca_refuses_broken_contract, test_maraca_refuses_broken_specs,
    test_contract_search, test_contract_search_pinned, test_contract_search_finds, test_contract_search_stronger, test_contract_search_refuses,
    test_dispatch_order, test_dispatch_test_sum_tail, test_dispatch_later_pattern, test_dispatch_refuses,
    test_driver_golden, test_driver_shape, test_driver_full_range, test_driver_refuses_bad_spec, test_driver_lint, test_maraca_driver,
    test_vec_forms, test_maraca_vec, test_driver_swi, test_driver_domain, test_vec_rustc,
    test_renamed_plain, test_renamed_dialect, test_maraca_renamed, test_renamed_swi,
    test_names_refused, test_reserved_name_mapped, test_specs_refused, test_hook_error_propagates,
    test_steps_dialect, test_steps_plain, test_step_shapes, test_maraca_steps, test_steps_swi,
    test_maraca_steps_plain, test_antt_fixities, test_steps_contract_search, test_steps_contract_pinned,
    test_steps_contract_finds, test_steps_rewrite_check, test_steps_theorem_samples, test_steps_rewrite_mutants,
    test_driver_totals, test_fixed_totals_refused, test_driver_totals_spec,
    test_factorial_max, test_factorial_golden, test_factorial_dialect, test_factorial_plain,
    test_maraca_factorial_plain, test_antt_le_fixity, test_factorial_contract_search, test_factorial_contract_pinned,
    test_factorial_contract_finds, test_factorial_contract_same_function, test_factorial_contract_fuel,
    test_factorial_contract_refuses, test_factorial_rewrite_claims_nothing,
    test_factorial_fixed_refused, test_factorial_shapes, test_factorial_renamed, test_maraca_factorial,
    test_factorial_swi, test_factorial_fixed_swi,
    test_fib_max, test_fib_golden, test_fib_dialect, test_fib_plain, test_maraca_fib_plain,
    test_fib_contract_search, test_fib_contract_pinned, test_fib_contract_finds, test_fib_rewrite_check,
    test_fib_fixed_refused,
    test_fib_shapes, test_fib_renamed, test_maraca_fib, test_fib_swi, test_fib_fixed_swi,
    test_mutual_golden, test_mutual_dialect, test_mutual_plain, test_maraca_mutual_plain,
    test_mutual_plain_shapes, test_mutual_contract_search, test_mutual_contract_pinned,
    test_mutual_contract_finds, test_mutual_contract_refuses, test_mutual_rewrite_check,
    test_mutual_fixed_refused,
    test_mutual_shapes, test_mutual_renamed, test_maraca_mutual, test_mutual_swi, test_mutual_fixed_swi,
    test_list_fold_golden, test_list_fold_dialect, test_allowlist_rev,
    test_list_fold_plain, test_allowlist_skips_contracts, test_antt_bignum,
    test_list_fold_plain_negative_base, test_maraca_list_fold_plain,
    test_list_fold_contract_search, test_list_fold_contract_pinned, test_list_fold_contract_finds,
    test_list_fold_contract_refuses, test_list_fold_rewrite_check, test_list_fold_theorem_samples,
    test_list_fold_rewrite_mutants,
    test_list_fold_fixed_refused, test_list_fold_shapes, test_list_fold_base_refused, test_list_fold_other_module,
    test_list_fold_renamed,
    test_maraca_list_fold, test_driver_right_totals_spec, test_list_fold_swi, test_list_fold_sub_order,
    test_list_fold_fixed_swi,
    test_rewrite_check, test_rewrite_theorem_samples, test_rewrite_mutants,
    test_g1_plain, test_g1_golden_driver, test_g1_dialect, test_maraca_g1, test_g1_code_trees, test_g1_names,
    test_g1_stored_minus, test_g1_refused_literals, test_g1_contract_search, test_g1_contract_pinned,
    test_g1_contract_finds, test_g1_rewrite_check, test_g1_theorem_samples, test_g1_fixed_refused,
    test_g1_driver_spec, test_g1_swi,
    test_g2_domain, test_g2_plain, test_g2_dialect, test_maraca_g2, test_g2_names, test_g2_shapes,
    test_g2_skipped, test_g2_undecided, test_g2_contract_search, test_g2_contract_pinned, test_g2_contract_finds,
    test_g2_rewrite_check, test_g2_fixed_refused, test_g2_swi,
    (   nb_getval(rattle_failed, true) -> halt(1) ;   true ).
