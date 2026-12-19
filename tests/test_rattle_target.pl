:- encoding(utf8).
% Usage: swipl -g run_tests -t halt tests/test_rattle_target.pl
:- use_module('../src/unifyweaver/targets/rattle_target').
:- use_module('../src/unifyweaver/core/target_registry').
:- use_module(rattle_check/lint).
:- use_module(rattle_check/contract_search).
:- use_module(library(readutil)).
:- use_module(library(process)).
:- use_module('../src/unifyweaver/core/binding_registry').
:- use_module('../src/unifyweaver/core/component_registry').

% maraca-pl (submodule at tests/rattle_check/maraca-pl) checks the syntax of
% plain Rattle as Rattle's parser reads it, without a Rattle build. Fetch it
% with: git submodule update --init tests/rattle_check/maraca-pl
:- prolog_load_context(directory, Dir),
   atom_concat(Dir, '/rattle_check/maraca-pl/prolog/maraca_syntax.pl', F),
   (   exists_file(F)
   ->  use_module(F), nb_setval(rattle_maraca, true)
   ;   nb_setval(rattle_maraca, false)
   ).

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
    T = 'Rattle: allowlist accepts trait methods, flags fold',
    (   allowlist_problems("a.clone(); b.unwrap(); c.collect(); d.into_iter(); e.fmt(f);", [])
    ->  true ;   fail_test(T, 'trait method flagged'), fail ),
    (   allowlist_problems("v.fold(0, f);", U), U == ["fold"]
    ->  pass(T) ;   fail_test(T, 'fold not flagged') ).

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
    T = 'Rattle: lint reports maraca-pl refusal of a missing brace',
    (   lint_rattle_source("fn main() { println!(\"hello\");", P),
        P = [syntax(refused(_, _))]
    ->  pass(T) ;   fail_test(T, 'missing brace not reported as syntax refusal') ).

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
    refused_shape('H + H step',
        [ (test_sum([], Acc, Acc) :- true),
          (test_sum([H|T], _, S) :- Acc1 is H + H, test_sum(T, Acc1, S)) ]),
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
maraca_check(T, Goal) :-
    (   nb_getval(rattle_maraca, true)
    ->  ( call(Goal) -> pass(T) ; fail_test(T, 'refused by maraca-pl') )
    ;   getenv('CI', _)
    ->  fail_test(T, 'maraca-pl submodule missing')
    ;   format('[SKIP] ~w: maraca-pl submodule not checked out~n', [T])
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
% (tests/rattle_check/contract_search.pl). It runs the generated .rt function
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
          search_mutant("result ≡ foldl"-"result ≡ foldr", none, R2),
          R2 = not_in_fragment(unknown_name(foldr)) )),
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
    (   nb_getval(rattle_failed, true) -> halt(1) ;   true ).
