% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2026 John William Creighton (s243a)
%
% test_wam_rust_r5_lowered_cells.pl
%
% (Also the T9 fact tables, which R5 enumerates natively on cells: a fact
% table reached from interpreted and lowered callers, with backtracking into
% its choice point; the interpreted cell runs must bridge nothing.)
%
% R5 of docs/proposals/wam_rust_heap_cell_rewrite_design.md (section 8): the
% lowered tier on the heap-cell machine. The lowered emitter emits every
% lowered function twice, for the `Value` machine and as a cell twin
% (`lowered_<p>_<n>_cells`), and the generated `lowered_call_cells`
% dispatches the twin under `CellWam::lowered_dispatch_cells`.
%
% This harness compiles one program with every lowered shape (deterministic,
% ite_lowered, T4 multi_clause_n, T5 and T6 clause chains, F11 tail loops)
% and runs each query through the generated dispatch on both machines
% (`lowered_call` on a `WamState`, `lowered_call_cells` on a `CellWam`),
% comparing the outcome (declined, failed, or the arguments after success).
% Two queries pin the clause-scope taint: a T4 attempt that leaves a
% member/2 choice point and fails must make the whole call decline on cells
% as it does on the `Value` machine (whose snapshot keeps that choice point
% and whose guard then rolls back), never commit to a later clause. Every
% query is also run interpreted (`vm.run()` from its label) on both
% machines, and that answer is compared with SWI-Prolog's.
%
%   LANG=C.UTF-8 swipl -q -g run_tests -t halt tests/test_wam_rust_r5_lowered_cells.pl

:- use_module(library(plunit)).
:- use_module(library(filesex)).
:- use_module(library(process)).
:- use_module(library(readutil)).
:- use_module('../src/unifyweaver/targets/wam_target').
:- use_module('../src/unifyweaver/targets/wam_rust_target').

:- dynamic user:r5l_edge/2, user:r5l_eall/2, user:r5l_emid/1, user:r5l_ekeys/1,
           user:r5l_top/2, user:r5l_add/3, user:r5l_clamp/2, user:r5l_grade/2, user:r5l_rel/2,
           user:r5l_kind/2, user:r5l_num/2, user:r5l_col/2, user:r5l_len/3,
           user:r5l_sum/3, user:r5l_chain/2, user:r5l_tp/2, user:r5l_tq/2,
           user:r5l_mk/2, user:r5l_ite2/3.

% a T9 fact table and its callers
user:r5l_edge(a, 1).
user:r5l_edge(a, 2).
user:r5l_edge(b, 3).
user:r5l_edge(a, 4).
user:r5l_edge(c, f(x)).
user:r5l_edge(b, 2.5).
user:r5l_edge(d, [p, q]).
user:r5l_edge(7, seven).
user:r5l_edge(e, 1).
user:r5l_edge(a, 9).
user:r5l_eall(K, L) :- findall(X, r5l_edge(K, X), L).
user:r5l_emid(X) :- r5l_edge(a, X), X > 1.
user:r5l_ekeys(L) :- findall(K-X, r5l_edge(K, X), L).
% deterministic
user:r5l_add(X, Y, Z) :- Z is X + Y * 2.
user:r5l_chain(X, Y) :- r5l_add(X, 1, T), r5l_add(T, 2, Y).
user:r5l_mk(X, f(X, [X, b], g(c))).
% an interpreted caller of dispatch-eligible lowered predicates (its own
% body runs interpreted from its label; its calls dispatch the twins)
user:r5l_top(X, Y) :- r5l_chain(X, A), r5l_clamp(A, B), r5l_kind(alpha, K), Y = r(B, K).
% ite_lowered
user:r5l_clamp(X, Y) :- ( X > 50 -> Y is X - 50 ; Y = X ).
user:r5l_ite2(X, Y, Z) :- ( X == a -> Z = Y ; X = b(W) -> Z = W ; Z = none ).
% T4 multi_clause_n
user:r5l_grade(alice, a).
user:r5l_grade(bob, b).
user:r5l_grade(alice, c).
user:r5l_rel(X, one) :- X = p.
user:r5l_rel(X, two) :- X = q.
% T4 whose first attempt leaves a member/2 choice point and fails
user:r5l_tp(X, Y) :- member(Y, [1, 2, 3]), Y > X.
user:r5l_tp(_, none).
user:r5l_tq(X, Y) :- member(Y, [1, 2, 3]), Y > X, Y < 0.
user:r5l_tq(_, none).
% T5 clause chain (atom and integer keys)
user:r5l_kind(alpha, one).
user:r5l_kind(beta, two).
user:r5l_kind(gamma, three).
user:r5l_num(1, uno).
user:r5l_num(2, dos).
user:r5l_num(3, tres).
% T6 (eight or more atom keys)
user:r5l_col(red, 1).
user:r5l_col(green, 2).
user:r5l_col(blue, 3).
user:r5l_col(cyan, 4).
user:r5l_col(magenta, 5).
user:r5l_col(yellow, 6).
user:r5l_col(black, 7).
user:r5l_col(white, 8).
user:r5l_col(grey, 9).
% F11 tail loops
user:r5l_len([], A, A).
user:r5l_len([_|T], A0, A) :- A1 is A0 + 1, r5l_len(T, A1, A).
user:r5l_sum([], A, A).
user:r5l_sum([X|T], A0, A) :- A1 is A0 + X, r5l_sum(T, A1, A).

r5l_preds([user:r5l_edge/2, user:r5l_eall/2, user:r5l_emid/1, user:r5l_ekeys/1,
           user:r5l_top/2, user:r5l_add/3, user:r5l_chain/2, user:r5l_mk/2, user:r5l_clamp/2,
           user:r5l_ite2/3, user:r5l_grade/2, user:r5l_rel/2, user:r5l_tp/2,
           user:r5l_tq/2, user:r5l_kind/2, user:r5l_num/2, user:r5l_col/2,
           user:r5l_len/3, user:r5l_sum/3]).

%% r5l_case(Goal): every query; its free variables are the outputs.
r5l_case(r5l_eall(a, _)).
r5l_case(r5l_eall(b, _)).
r5l_case(r5l_eall(z, _)).
r5l_case(r5l_eall(7, _)).
r5l_case(r5l_eall(_, _)).
r5l_case(r5l_emid(_)).
r5l_case(r5l_ekeys(_)).
r5l_case(r5l_top(60, _)).
r5l_case(r5l_top(1, _)).
r5l_case(r5l_add(3, 4, _)).
r5l_case(r5l_add(3, 4, 11)).
r5l_case(r5l_add(3, 4, 12)).
r5l_case(r5l_chain(1, _)).
r5l_case(r5l_mk(z, _)).
r5l_case(r5l_mk(_, f(q, _, _))).
r5l_case(r5l_clamp(70, _)).
r5l_case(r5l_clamp(20, _)).
r5l_case(r5l_clamp(20, 21)).
r5l_case(r5l_ite2(a, k, _)).
r5l_case(r5l_ite2(b(w), k, _)).
r5l_case(r5l_ite2(c, k, _)).
r5l_case(r5l_grade(alice, a)).
r5l_case(r5l_grade(alice, c)).
r5l_case(r5l_grade(bob, b)).
r5l_case(r5l_grade(bob, c)).
r5l_case(r5l_grade(carol, _)).
r5l_case(r5l_rel(_, one)).
r5l_case(r5l_rel(q, two)).
r5l_case(r5l_rel(p, two)).
r5l_case(r5l_tp(2, _)).
r5l_case(r5l_tp(5, _)).
r5l_case(r5l_tq(0, _)).
r5l_case(r5l_kind(alpha, _)).
r5l_case(r5l_kind(gamma, three)).
r5l_case(r5l_kind(gamma, one)).
r5l_case(r5l_kind(delta, _)).
r5l_case(r5l_kind(_, two)).
r5l_case(r5l_num(2, _)).
r5l_case(r5l_num(4, _)).
r5l_case(r5l_col(cyan, _)).
r5l_case(r5l_col(grey, _)).
r5l_case(r5l_col(pink, _)).
r5l_case(r5l_col(white, 8)).
r5l_case(r5l_len([a, b, c, d], 0, _)).
r5l_case(r5l_len([], 5, _)).
r5l_case(r5l_sum([1, 2, 3.5, 4], 0, _)).
r5l_case(r5l_sum([1, x], 0, _)).

cargo_available :-
    catch(( process_create(path(cargo), ['--version'],
                           [stdout(null), stderr(null), process(Pid)]),
            process_wait(Pid, exit(0)) ), _, fail).

r5l_dir('output/rust_wam_r5_lowered_cells').

:- begin_tests(wam_rust_r5_lowered_cells, [condition(cargo_available), setup(r5l_build)]).

test(every_shape_lowered) :-
    r5l_dir(Dir),
    atomic_list_concat([Dir, '/src/lib.rs'], Lib),
    read_file_to_string(Lib, Src, []),
    forall(member(F, ["lowered_r5l_add_3_cells", "lowered_r5l_clamp_2_cells",
                      "lowered_r5l_grade_2_cells", "lowered_r5l_kind_2_cells",
                      "lowered_r5l_col_2_cells", "lowered_r5l_len_3_cells",
                      "pub fn lowered_call_cells"]),
           assertion(sub_string(Src, _, _, _, F))),
    assertion(sub_string(Src, _, _, _, "T6 first-argument indexing")),
    assertion(sub_string(Src, _, _, _, "F11 self-tail-recursion")),
    assertion(sub_string(Src, _, _, _, "\"r5l_edge/2\" => Some(r5l_edge_2_table())")).

test(twins_agree_with_value_functions) :-
    r5l_run(twins, Lines),
    findall(G, r5l_case(G), Goals),
    length(Goals, N),
    length(Lines, N),
    forall(member(L, Lines),
           ( split_string(L, "\t", "", [Key, V, C]),
             ( V == C -> true ; format(user_error, "~w: value ~w, cells ~w~n", [Key, V, C]), fail ) )),
    % the twins answered (not declined) for most queries
    include([L]>>(split_string(L, "\t", "", [_, _, C]), C \== "decline", C \== "nofn"), Lines, Answered),
    length(Answered, NA),
    assertion(NA >= 25),
    % the taint pins: both machines decline r5l_tp/2 and r5l_tq/2 queries
    forall(( member(L, Lines), sub_string(L, 0, _, _, "r5l_t") ),
           ( split_string(L, "\t", "", [_, V, _]), assertion(V == "decline") )).

test(interpreted_agrees_with_swi) :-
    r5l_run(interp, Lines),
    findall(G, r5l_case(G), Goals),
    r5l_swi_lines(Goals, Swi),
    length(Swi, NS),
    length(Lines, NL),
    assertion(NS == NL),
    forall(nth1(I, Lines, L),
           ( nth1(I, Swi, S),
             split_string(L, "\t", "", [Key, V, C]),
             ( V == S, C == S -> true
             ; format(user_error, "~w: swi ~w, value ~w, cells ~w~n", [Key, S, V, C]), fail ) )).

:- end_tests(wam_rust_r5_lowered_cells).

r5l_build :-
    r5l_dir(Dir),
    ( exists_directory(Dir) -> delete_directory_and_contents(Dir) ; true ),
    r5l_preds(Preds),
    with_output_to(string(_),
        write_wam_rust_project(Preds,
            [module_name(r5lo), wam_fallback(true), emit_mode(functions),
             f11_tail_loop(true), t6_min_clauses(8),
             fact_table_inline(true), t9_min_rows(10)], Dir)),
    atomic_list_concat([Dir, '/src/bin/r5lo_run'], BinDir),
    make_directory_path(BinDir),
    atomic_list_concat([BinDir, '/main.rs'], Main),
    findall(G, r5l_case(G), Goals),
    atomic_list_concat([Dir, '/src/lib.rs'], Lib),
    read_file_to_string(Lib, LibSrc, []),
    r5l_twin_fns(LibSrc, Fns),
    r5l_driver(Goals, Fns, Src),
    setup_call_cleanup(open(Main, write, S, [encoding(utf8)]), write(S, Src), close(S)),
    format(atom(Cmd), 'cd ~w && cargo build --release --bin r5lo_run 2>&1', [Dir]),
    process_create(path(sh), ['-c', Cmd], [stdout(pipe(O)), process(Pid)]),
    read_string(O, _, Out), close(O),
    process_wait(Pid, St),
    ( St == exit(0) -> true ; format(user_error, "~w~n", [Out]), throw(r5l_build_failed(St)) ).

r5l_run(Mode, Lines) :-
    r5l_dir(Dir),
    atomic_list_concat([Dir, '/target/release/r5lo_run'], Bin),
    process_create(Bin, [Mode], [stdout(pipe(O)), stderr(null), process(Pid)]),
    read_string(O, _, Out), close(O),
    process_wait(Pid, exit(0)),
    split_string(Out, "\n", "", L0),
    exclude(==(""), L0, L1),
    partition([L]>>sub_string(L, 0, _, _, "#"), L1, Meta, Lines),
    (   Mode == interp
    ->  % the interpreted callers dispatched lowered cell twins and enumerated
        % the fact table natively; nothing was bridged
        member(M, Meta), split_string(M, "\t", "", ["#lowered_calls", NS]),
        number_string(NC, NS),
        assertion(NC > 0),
        member(M2, Meta), split_string(M2, "\t", "", ["#bridge_calls", BS]),
        assertion(BS == "0"),
        member(M3, Meta), split_string(M3, "\t", "", ["#native_calls", FS]),
        number_string(NF, FS),
        assertion(NF > 0)
    ;   true
    ).

%% SWI's answer line for each goal, in the driver's format: "fail", or the
%  arguments after the first solution, `|`-separated, variables as `_`.
r5l_swi_lines(Goals, Lines) :-
    findall(L, ( member(G, Goals), r5l_swi_line(G, L) ), Lines).

r5l_swi_line(G, L) :-
    copy_term(G, G1),
    (   catch(once(user:G1), _, fail)
    ->  G1 =.. [_|Args],
        maplist(r5l_show, Args, Ss),
        atomic_list_concat(Ss, '|', A),
        atom_string(A, L)
    ;   L = "fail"
    ).

r5l_show(T, S) :-
    copy_term(T, T1),
    term_variables(T1, Vs),
    maplist(=('_'), Vs),
    with_output_to(string(S0), write_term(T1, [ignore_ops(true), quoted(false)])),
    split_string(S0, " ", "", Ps),
    atomic_list_concat(Ps, '', S).

% --------------------------------------------------------------------------
% The Rust driver.
% --------------------------------------------------------------------------

%% r5l_twin_fns(+LibSrc, -Fns): the lowered functions that have a cell twin.
r5l_twin_fns(LibSrc, Fns) :-
    findall(F, ( sub_string(LibSrc, B, _, _, "pub fn lowered_"),
                 B1 is B + 7,
                 sub_string(LibSrc, B1, 80, _, Rest0),
                 sub_string(Rest0, E, _, _, "_cells("),
                 sub_string(Rest0, 0, E, _, F0),
                 \+ sub_string(F0, _, _, _, " "),
                 \+ sub_string(F0, _, _, _, "("),
                 atom_string(F, F0),
                 r5l_fn_key(F, _) ), Fns0),
    sort(Fns0, Fns).

%% r5l_fn_key(+Fn, -Key): lowered_<p>_<n> as "<p>/<n>".
r5l_fn_key(Fn, Key) :-
    atom_concat(lowered_, Rest, Fn),
    atomic_list_concat(Parts, '_', Rest),
    append(PParts, [N], Parts),
    PParts \== [],
    atom_number(N, _),
    atomic_list_concat(PParts, '_', P),
    format(atom(Key), '~w/~w', [P, N]).

r5l_driver(Goals, Fns, Src) :-
    findall(Case, ( member(G, Goals), r5l_case_src(G, Case) ), Cases),
    atomic_list_concat(Cases, '\n', CasesSrc),
    findall(Arm, ( member(F, Fns), r5l_fn_key(F, K),
                   format(string(Arm), '        "~w" => Some((r5lo::~w as fn(&mut WamState) -> bool, r5lo::~w_cells as fn(&mut CellWam) -> bool)),', [K, F, F]) ),
            Arms),
    atomic_list_concat(Arms, '\n', ArmsSrc),
    r5l_driver_template(T),
    format(string(Src), T, [ArmsSrc, CasesSrc]).

r5l_case_src(G, Src) :-
    copy_term(G, G1),
    G1 =.. [F|Args],
    length(Args, N),
    term_variables(G1, Vs),
    r5l_name_vars(Vs, 0),
    maplist(r5l_value, Args, VEs),
    atomic_list_concat(VEs, ', ', VS),
    format(string(Src), '        ("~w/~w", vec![~w]),', [F, N, VS]).

r5l_name_vars([], _).
r5l_name_vars([V|Vs], I) :- format(atom(V), 'Q~w', [I]), I1 is I + 1, r5l_name_vars(Vs, I1).

r5l_value(T, E) :-
    (   atom(T), sub_atom(T, 0, 1, _, 'Q'), atom_length(T, L), L > 1,
        sub_atom(T, 1, _, 0, D), atom_number(D, _)
    ->  format(string(E), 'Value::Unbound("~w".into())', [T])
    ;   T == []
    ->  E = "Value::Atom(\"[]\".into())"
    ;   atom(T)
    ->  format(string(E), 'Value::Atom("~w".into())', [T])
    ;   integer(T)
    ->  format(string(E), 'Value::Integer(~w)', [T])
    ;   float(T)
    ->  format(string(E), 'Value::Float(~w)', [T])
    ;   is_list(T)
    ->  maplist(r5l_value, T, Es), atomic_list_concat(Es, ', ', S),
        format(string(E), 'Value::list(vec![~w])', [S])
    ;   T = [H|Tl]
    ->  r5l_value(H, EH), r5l_value(Tl, ET),
        format(string(E), 'Value::strv("[|]/2".to_string(), vec![~w, ~w])', [EH, ET])
    ;   compound(T)
    ->  T =.. [F|As], length(As, N),
        maplist(r5l_value, As, Es), atomic_list_concat(Es, ', ', S),
        format(string(E), 'Value::strv("~w/~w".to_string(), vec![~w])', [F, N, S])
    ).

r5l_driver_template(
"// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (s243a)
use r5lo::state::WamState;
use r5lo::state::cell_wam::CellWam;
use r5lo::value::Value;
use r5lo::{lowered_call, lowered_call_cells, setup_foreign_predicates, shared_wam_program};

fn vm() -> WamState {
    let (code, labels) = shared_wam_program();
    let mut vm = WamState::new(code, labels);
    setup_foreign_predicates(&mut vm);
    vm
}

/// Variable names differ between the machines: show each as `_`.
fn norm(s: &str) -> String {
    let mut out = String::new();
    let cs: Vec<char> = s.chars().filter(|c| *c != ' ').collect();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        let starts = (c == '_' || c.is_ascii_uppercase()) && (i == 0 || !(cs[i - 1].is_alphanumeric() || cs[i - 1] == '_'));
        if starts {
            let mut j = i + 1;
            while j < cs.len() && (cs[j].is_alphanumeric() || cs[j] == '_') { j += 1; }
            out.push('_');
            i = j;
        } else {
            out.push(c);
            i += 1;
        }
    }
    out.replace(\"/2(\", \"(\").replace(\"/3(\", \"(\").replace(\"/1(\", \"(\")
}

type Twins = (fn(&mut WamState) -> bool, fn(&mut CellWam) -> bool);

fn twins(key: &str) -> Option<Twins> {
    match key {
~w
        _ => None,
    }
}

/// The lowered function itself under the dispatch guard (`lowered_call`
/// offers only the dispatch-eligible classes; T4 is not one of them).
fn value_twin(key: &str, args: &[Value]) -> String {
    let f = match twins(key) { Some((f, _)) => f, None => return \"nofn\".to_string() };
    let mut vm = vm();
    vm.reset_query();
    for (i, a) in args.iter().enumerate() { vm.set_reg(&format!(\"A{}\", i + 1), a.clone()); }
    vm.cp = 0;
    vm.pc = 1;
    let _ = lowered_call;
    match vm.lowered_dispatch(f, 0) {
        None => \"decline\".to_string(),
        Some(false) => \"fail\".to_string(),
        Some(true) => args.iter().map(|a| norm(&vm.deref_heap(a).to_string())).collect::<Vec<_>>().join(\"|\"),
    }
}

fn cell_twin(key: &str, args: &[Value]) -> String {
    let f = match twins(key) { Some((_, f)) => f, None => return \"nofn\".to_string() };
    let mut cw = CellWam::new(vm());
    let cells = cw.load_args(args);
    for (i, &c) in cells.iter().enumerate() { cw.m.set_reg(i, c); }
    cw.m.cp = 0;
    cw.m.pc = 1;
    let _ = lowered_call_cells;
    let r = cw.lowered_dispatch_cells(f, 0);
    assert_eq!(cw.m.scope_depth(), 0);
    match r {
        None => \"decline\".to_string(),
        Some(false) => \"fail\".to_string(),
        Some(true) => cells.iter().map(|&c| norm(&cw.m.to_value(c).to_string())).collect::<Vec<_>>().join(\"|\"),
    }
}

fn value_interp(key: &str, args: &[Value]) -> String {
    let mut vm = vm();
    let target = *vm.labels.get(key).expect(\"label\");
    vm.reset_query();
    for (i, a) in args.iter().enumerate() { vm.set_reg(&format!(\"A{}\", i + 1), a.clone()); }
    vm.cp = 0;
    vm.pc = target;
    if vm.run() {
        args.iter().map(|a| norm(&vm.deref_heap(a).to_string())).collect::<Vec<_>>().join(\"|\")
    } else {
        \"fail\".to_string()
    }
}

fn cell_interp(key: &str, args: &[Value]) -> String {
    let mut cw = CellWam::new(vm());
    let target = *cw.labels.get(key).expect(\"label\");
    let cells = cw.load_args(args);
    for (i, &c) in cells.iter().enumerate() { cw.m.set_reg(i, c); }
    cw.m.cp = 0;
    cw.m.pc = target as u32;
    let ok = cw.run();
    LOWERED.with(|n| n.set(n.get() + cw.bridge_stats.lowered_calls));
    BRIDGED.with(|n| n.set(n.get() + cw.bridge_stats.calls));
    NATIVE.with(|n| n.set(n.get() + cw.bridge_stats.native_calls));
    if ok {
        cells.iter().map(|&c| norm(&cw.m.to_value(c).to_string())).collect::<Vec<_>>().join(\"|\")
    } else {
        \"fail\".to_string()
    }
}

thread_local! {
    static LOWERED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static BRIDGED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static NATIVE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    let cases: Vec<(&str, Vec<Value>)> = vec![
~w
    ];
    for (key, args) in cases {
        let (v, c) = if mode == \"twins\" {
            (value_twin(key, &args), cell_twin(key, &args))
        } else {
            (value_interp(key, &args), cell_interp(key, &args))
        };
        println!(\"{}\\t{}\\t{}\", key, v, c);
    }
    println!(\"#lowered_calls\\t{}\", LOWERED.with(|n| n.get()));
    println!(\"#bridge_calls\\t{}\", BRIDGED.with(|n| n.get()));
    println!(\"#native_calls\\t{}\", NATIVE.with(|n| n.get()));
}
").
