:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% wam_rust_target.pl - WAM-to-Rust Transpilation Target
%
% Transpiles WAM runtime predicates (wam_runtime.pl) to Rust code.
% Phase 2: step_wam/3 → match arms
% Phase 3: helper predicates → Rust functions
%
% See: docs/design/WAM_RUST_TRANSPILATION_IMPLEMENTATION_PLAN.md

:- module(wam_rust_target, [
    compile_step_wam_to_rust/2,          % -MatchArms
    compile_wam_helpers_to_rust/2,       % -HelperFunctions
    compile_wam_runtime_to_rust/2,       % +Options, -RustCode
    compile_wam_predicate_to_rust/4,     % +Pred/Arity, +WamCode, +Options, -RustCode
    write_wam_rust_project/3,            % +Predicates, +Options, +ProjectDir
    graph_analysis/4,                    % +EdgePred, +Inputs, +Stages, +Queries (directive)
    graph_analysis_options/2,            % -Options, -QueryPreds (expand asserted decls)
    graph_analysis_expand/5,             % +EdgePred,+Inputs,+Stages,+Queries,-Options (pure)
    cargo_check_project/2,               % +ProjectDir, -Result
    detect_kernels/2,                    % +Predicates, -DetectedKernels
    generate_setup_foreign_predicates_rust/2, % +DetectedKernels, -RustCode
    escape_rust_string/2,
    wam_line_to_rust_instr/4,            % +Parts, +PI, +Options, -RustExpr (R5: lowered cell twins)
    resolve_lmdb_crate/2,                % +Spec, -Crate  (lmdb_zero|heed|auto -> concrete)
    rust_fact_table_classify/3,          % +Module:Pred/Arity, +Options, -fact_info(Arity,Rows)
    emit_fact_table_rust/4               % +Pred/Arity, +fact_info, +Options, -RustCode
]).

:- use_module(library(lists)).
:- use_module(library(option)).
:- use_module('../core/template_system').
:- use_module('../bindings/rust_wam_bindings').
:- use_module('../targets/wam_target', [compile_predicate_to_wam/3]).
% T7 compile-time parallel-aggregate gate (consumer of the cost machinery).
:- use_module('../core/parallel_gate', [forkable_aggregate/3, goal_parallel_decision/3, parallel_aggregate_transform/5, parallel_aggregate_transform/6, lift_embedded_aggregate/6, aggregate_result/2]).
:- use_module('../core/cost_analysis', [build_cost_model/2, goal_cost_tier/3]).
:- use_module('../targets/wam_text_parser', [
    wam_classify_constant_token/2,
    wam_tokenize_line/2
]).
:- use_module('../targets/wam_rust_reg', [
    rust_reg_literal/2,
    rust_wam_fit_registers/3,
    rust_check_arity/1,
    rust_wam_max_x/2
]).
:- use_module('../targets/wam_rust_lowered_emitter', [
    wam_rust_lowerable/3,
    lower_predicate_to_rust/4,
    rust_lowered_func_name/2,
    rust_lowered_dispatch_profile/4,
    rust_heads_mutually_exclusive/1
]).
:- use_module('../targets/wam_runtime_parser_capability', [
    parser_dependent_body_goal/2,
    wam_target_runtime_parser/3
]).
:- use_module('../core/prolog_term_parser', []).
:- use_module('../core/cpp_runtime_parser_wrappers', []).
:- use_module('../core/recursive_kernel_detection', [
    detect_recursive_kernel/4,
    kernel_metadata/4,
    kernel_config/2,
    kernel_register_layout/2,
    kernel_native_call/2
]).
:- use_module('../core/deterministic_recursion', [
    deterministic_recursion_class/3
]).

rust_safe_function_name(Pred/Arity, FuncName) :-
    !,
    rust_safe_function_name(Pred, BaseName),
    format(atom(FuncName), '~w_~w', [BaseName, Arity]).
rust_safe_function_name(Pred, FuncName) :-
    atom_string(Pred, PredStr),
    string_codes(PredStr, Codes),
    maplist(rust_safe_identifier_code, Codes, SafeCodes),
    string_codes(FuncStr, SafeCodes),
    atom_string(FuncName, FuncStr).

rust_safe_identifier_code(C, C) :-
    (   C >= 0'a, C =< 0'z
    ;   C >= 0'A, C =< 0'Z
    ;   C >= 0'0, C =< 0'9
    ;   C =:= 0'_
    ),
    !.
rust_safe_identifier_code(_, 0'_).

% ============================================================================
% PHASE 2: step_wam/3 → Rust match arms
% ============================================================================

%% compile_step_wam_to_rust(-RustCode)
%  Generates the body of the step() method as a Rust match expression.
%  Each step_wam/3 clause becomes one match arm.
compile_step_wam_to_rust(_Options, RustCode) :-
    findall(Arm, compile_step_arm(Arm), Arms),
    atomic_list_concat(Arms, '\n', ArmsCode),
    format(string(RustCode),
'    pub fn step(&mut self, instr: &Instruction) -> bool {
        match instr {
~w
            _ => false,
        }
    }', [ArmsCode]).

%% compile_step_arm(-ArmCode)
%  Each WAM instruction maps to a match arm.
compile_step_arm(ArmCode) :-
    wam_instruction_arm(InstrPattern, BodyCode),
    format(string(ArmCode),
        '            ~w => {\n~w\n            }', [InstrPattern, BodyCode]).

% --- Head Unification Instructions ---

wam_instruction_arm('Instruction::GetConstant(c, ai)', Body) :-
    Body = '                let val = self.reg_raw_ref_r(*ai).map(|v| self.deref_var(v));
                match val {
                    Some(v) if v == *c => { self.pc += 1; true }
                    // Empty-list aliasing: the [] atom and an empty Value::List
                    // are the same term. A list tail peeled down to its end is
                    // Value::List([]), and a clause head get_constant [] must
                    // match it (e.g. append/3 base case capp([],L,L)).
                    Some(Value::List(ref items)) if items.is_empty()
                        && matches!(c, Value::Atom(s) if s == "[]") => {
                        self.pc += 1; true
                    }
                    Some(Value::Unbound(ref var_name)) => {
                        self.trail_reg(*ai);
                        self.set_reg_r(*ai, c.clone());
                        self.bind_var(var_name, c.clone());
                        self.pc += 1;
                        true
                    }
                    _ => false,
                }'.

wam_instruction_arm('Instruction::GetVariable(xn, ai)', Body) :-
    Body = '                if let Some(raw) = self.reg_raw_ref_r(*ai).map(|__r| self.deref_var(__r)) {
                    let val = raw;
                    self.trail_reg(*xn);
                    self.put_reg_r(*xn, val);
                    self.pc += 1;
                    true
                } else { false }'.

wam_instruction_arm('Instruction::GetValue(xn, ai)', Body) :-
    Body = '                // get_value Xn, Ai is full unification of the two.
                // The old hand-rolled version only did raw equality plus
                // unbound-binding, so it could not unify two bound compound
                // terms or follow a heap Ref — e.g. append/3 binding the
                // accumulated result list against a tail cell. Route through
                // unify(), which derefs (incl. Ref->heap), binds vars, and
                // structurally unifies with cons-cell aliasing.
                let val_a = self.get_reg_raw_r(*ai);
                let val_x = self.get_reg_r(*xn);
                match (val_a, val_x) {
                    (Some(a), Some(x)) => {
                        if self.unify(&a, &x) { self.pc += 1; true } else { false }
                    }
                    _ => false,
                }'.

% arg N, T, D (arg/3 with a literal N): unify D with the N-th argument
% of T, as the arg/3 builtin does. Until this arm existed the
% instruction fell through to NoOp, so D was never bound.
wam_instruction_arm('Instruction::Arg(n, t, d)', Body) :-
    Body = '                // get_reg_r, not get_reg_raw_r: T and D are often Y
                // registers, which live in the environment frame.
                let term = match self.get_reg_r(*t) {
                    Some(v) => self.deref_heap(&self.deref_var(&v)),
                    None => return false,
                };
                let idx = *n - 1;
                let arg = match &term {
                    Value::Str(_, args) => args.get(idx).cloned(),
                    Value::List(items) if *n == 1 && !items.is_empty() =>
                        Some(items[0].clone()),
                    Value::List(items) if *n == 2 && !items.is_empty() =>
                        Some(Value::list(items[1..].to_vec())),
                    _ => None,
                };
                match (arg, self.get_reg_r(*d)) {
                    (Some(a), Some(dv)) => {
                        let mark = self.trail.len();
                        if self.unify(&dv, &a) { self.pc += 1; true }
                        else { self.unwind_trail_to(mark); false }
                    }
                    _ => false,
                }'.

wam_instruction_arm('Instruction::GetStructure(fn_str, ai)', Body) :-
    Body = '                if let Some(raw) = self.reg_raw_ref_r(*ai).map(|__r| self.deref_var(__r)) {
                    // Deref BEFORE the unbound test, for the same reason
                    // GetList does (see below): a variable that is already
                    // bound is still *typed* Unbound, so testing the raw
                    // register sent an already-bound argument down the
                    // write branch, which built a fresh structure over the
                    // top of the incoming value and then reported success.
                    //
                    // A head like `p([tk(X)|_], X)` matched ANY list whose
                    // head was a bound variable, whatever it held -- a
                    // silent wrong answer, not a missed solution. It also
                    // broke multi-clause discrimination on a nested functor
                    // (`[cnum(V)|_]` / `[csym(V)|_]` / ...), because the
                    // first clause always "matched" by construction.
                    let val = raw;
                    if val.is_unbound() {
                        // Write mode
                        let addr = self.heap.len();
                        let arity = fn_str.get_arity;
                        self.heap.push(Value::strv(fn_str.sym(), vec![]));
                        for _ in 0..arity {
                            self.heap.push(Self::struct_arg_atom());
                        }
                        self.trail_reg(*ai);
                        if let Value::Unbound(ref name) = val {
                            self.bind_var(name, Value::Ref(addr));
                        }
                        self.set_reg_r(*ai, Value::Ref(addr));
                        self.smut().push(StackEntry::WriteCtx(addr));
                        self.pc += 1; true
                    } else if let Value::Ref(addr) = &val {
                        // Read mode on heap ref
                        if let Some(Value::Str(s, _)) = self.heap.get(*addr) {
                            if s.as_str() == fn_str.as_str() || s.as_str() == fn_str.str_text.as_str() {
                                let arity = fn_str.get_arity;
                                let args = self.heap_subargs(addr + 1, arity);
                                self.smut().push(StackEntry::UnifyCtx(args));
                                self.pc += 1; true
                            } else { false }
                        } else { false }
                    } else if let Some((f, args)) = val.univ() {
                        // Read mode on a Prolog compound held directly in a
                        // register (as opposed to behind a heap Ref).
                        //
                        // Value::Str carries its functor ALREADY qualified
                        // with the arity -- put_structure builds
                        // Str("s/1", ..) and is_cons_functor matches
                        // "[|]/2" -- so re-appending args.len() here
                        // produced "s/1/1", which never matched and made
                        // get_structure fail against a perfectly good
                        // structure. Accept the qualified form, and keep
                        // the built form for any bare-name Str.
                        let matches_functor =
                            f == fn_str.as_str()
                            || Self::functor_key_eq(f, args.len(), fn_str.as_str());
                        if matches_functor {
                            self.smut().push(StackEntry::UnifyCtx(args.to_vec()));
                            self.pc += 1; true
                        } else { false }
                    } else { false }
                } else { false }'.

wam_instruction_arm('Instruction::GetList(ai)', Body) :-
    Body = '                if let Some(raw) = self.reg_raw_ref_r(*ai).map(|__r| self.deref_var(__r)) {
                    // Deref BEFORE the unbound test: a bound variable is still
                    // typed Unbound, and treating a bound list tail as unbound
                    // would wrongly take the write-mode branch.
                    let val = raw;
                    if val.is_unbound() {
                        let addr = self.heap.len();
                        self.heap.push(Value::strv("./2".to_string(), vec![]));
                        self.heap.push(Self::struct_arg_atom());
                        self.heap.push(Self::struct_arg_atom());
                        self.trail_reg(*ai);
                        if let Value::Unbound(ref name) = val {
                            self.bind_var(name, Value::Ref(addr));
                        }
                        self.set_reg_r(*ai, Value::Ref(addr));
                        self.smut().push(StackEntry::WriteCtx(addr));
                        self.pc += 1; true
                    } else if let Value::List(items) = &val {
                        if let Some(head) = items.first() {
                            // STRUCTURAL SHARING: the tail is the SAME spine
                            // one element along, so peeling an N-element list
                            // costs O(N) rather than N copies of the remaining
                            // list that every choice point then retains.
                            self.smut().push(StackEntry::UnifyCtx(
                                vec![head.clone(), Value::List(items.tail())]));
                            self.pc += 1; true
                        } else { false }
                    } else if let Value::Str(s, args) = &val {
                        // Materialised cons cell, e.g. "[|]/2"/"./2".
                        if self.is_cons_functor(s) && args.len() == 2 {
                            self.smut().push(StackEntry::UnifyCtx(args.to_vec()));
                            self.pc += 1; true
                        } else { false }
                    } else if let Value::Ref(addr) = &val {
                        if let Some(Value::Str(s, _)) = self.heap.get(*addr) {
                            if self.is_cons_functor(s) {
                                let args = self.heap_subargs(addr + 1, 2);
                                self.smut().push(StackEntry::UnifyCtx(args));
                                self.pc += 1; true
                            } else { false }
                        } else { false }
                    } else { false }
                } else { false }'.

wam_instruction_arm('Instruction::UnifyVariable(xn)', Body) :-
    Body = '                if let Some(StackEntry::UnifyCtx(args)) = self.stack.last().cloned() {
                    if let Some(arg) = args.first().cloned() {
                        let rest: Vec<Value> = args[1..].to_vec();
                        self.smut().pop();
                        if !rest.is_empty() {
                            self.smut().push(StackEntry::UnifyCtx(rest));
                        }
                        self.trail_reg(*xn);
                        self.put_reg_r(*xn, arg);
                        self.pc += 1; true
                    } else { false }
                } else if let Some(StackEntry::WriteCtx(_marker)) = self.stack.last().cloned() {
                    let var = Value::Unbound(Self::fresh_var_sym(b''H'', self.var_counter));
                    self.var_counter += 1;
                    self.set_heap_or_list(var.clone());
                    self.put_reg_r(*xn, var);
                    self.pc += 1; true
                } else { false }'.

wam_instruction_arm('Instruction::UnifyValue(xn)', Body) :-
    Body = '                if let Some(StackEntry::UnifyCtx(args)) = self.stack.last().cloned() {
                    if let Some(arg) = args.first().cloned() {
                        // Route through unify() for the same reasons as
                        // GetValue and UnifyConstant. The hand-rolled
                        // version''s last arm -- `(_, a) if a.is_unbound()
                        // => true` -- accepted an unbound HEAP argument
                        // without binding it, so a head with a repeated
                        // variable inside a structure (`p(X,X)`) matched
                        // but left the second slot unbound: the caller''s
                        // term never became p(a,a). unify() binds both
                        // directions and knows the list/cons aliasings.
                        let ok = match self.get_reg_r(*xn) {
                            Some(v) => self.unify(&arg, &v),
                            None => false,
                        };
                        if ok {
                            let rest: Vec<Value> = args[1..].to_vec();
                            self.smut().pop();
                            if !rest.is_empty() {
                                self.smut().push(StackEntry::UnifyCtx(rest));
                            }
                            self.pc += 1; true
                        } else { false }
                    } else { false }
                } else if let Some(StackEntry::WriteCtx(_marker)) = self.stack.last().cloned() {
                    if let Some(val) = self.get_reg_r(*xn) {
                        self.set_heap_or_list(val);
                        self.pc += 1; true
                    } else { false }
                } else { false }'.

wam_instruction_arm('Instruction::UnifyConstant(c)', Body) :-
    Body = '                if let Some(StackEntry::UnifyCtx(args)) = self.stack.last().cloned() {
                    if let Some(arg) = args.first().cloned() {
                        // Route through unify() rather than raw equality
                        // plus an unbound short-circuit, for the same
                        // reasons GetValue does.
                        //
                        // The old test failed both ways on a list tail:
                        //   - `arg == *c` compared Value::List([]) against
                        //     Atom("[]"), which are the same term written
                        //     two ways, so `p(X, [X|[]])` did not match [a];
                        //   - `arg.is_unbound()` succeeded for ANY still
                        //     unbound tail without dereferencing it and
                        //     without binding it, so the same clause also
                        //     matched [a,b].
                        // unify() derefs, knows the []-atom/empty-List
                        // aliasing and the List/cons-Str aliasing, and
                        // binds when the argument really is unbound.
                        if self.unify(&arg, c) {
                            let rest: Vec<Value> = args[1..].to_vec();
                            self.smut().pop();
                            if !rest.is_empty() {
                                self.smut().push(StackEntry::UnifyCtx(rest));
                            }
                            self.pc += 1; true
                        } else { false }
                    } else { false }
                } else if let Some(StackEntry::WriteCtx(_marker)) = self.stack.last().cloned() {
                    self.set_heap_or_list(c.clone());
                    self.pc += 1; true
                } else { false }'.

% --- Body Construction Instructions ---

wam_instruction_arm('Instruction::PutConstant(c, ai)', Body) :-
    Body = '                self.trail_reg(*ai);
                self.set_reg_r(*ai, c.clone());
                self.pc += 1; true'.

wam_instruction_arm('Instruction::PutVariable(xn, ai)', Body) :-
    Body = '                let var = Value::Unbound(Self::fresh_var_sym(b''V'', self.var_counter));
                self.var_counter += 1;
                self.trail_reg(*xn);
                self.trail_reg(*ai);
                self.put_reg_r(*xn, var.clone());
                self.set_reg_r(*ai, var);
                self.pc += 1; true'.

wam_instruction_arm('Instruction::PutValue(xn, ai)', Body) :-
    Body = '                if let Some(val) = self.get_reg_r(*xn) {
                    self.trail_reg(*ai);
                    self.set_reg_r(*ai, val);
                    self.pc += 1; true
                } else { false }'.

wam_instruction_arm('Instruction::PutStructure(fn_str, ai)', Body) :-
    Body = '                // Parse arity from functor string (e.g. "member/2" -> arity=2)
                let arity: usize = fn_str.put_arity;
                // Reserve heap slots for the structure header + args
                let addr = self.heap.len();
                self.heap.push(Value::strv(fn_str.sym(), vec![])); // placeholder
                for _ in 0..arity {
                    self.heap.push(Self::struct_arg_atom());
                }
                // Enter structure-write mode: next N SetValue/SetConstant calls fill args
                self.smut().push(StackEntry::WriteCtx(addr));
                // If this register holds an unbound placeholder (one a prior
                // set_variable embedded into an enclosing term), bind it to the
                // new structure so the embedded copy resolves here. The compiler
                // builds nested terms outer-first — +(+(A,B),C), or a list tail
                // cell — leaving a placeholder a later put_structure must fill.
                //
                // A-REGISTER EXCEPTION (M139/M140 bind-through class): A
                // registers are argument STAGING — their old occupant is an
                // unrelated variable (often a clause-head argument), and
                // binding it to the new cell creates a cyclic term
                // (X = f(X), then deref_heap recurses forever). Top-down
                // chaining placeholders only ever live in X/Y registers
                // (set_variable Xn), so the bind-through is conditioned on
                // the register class — the same design the LLVM target
                // adopted in M140 after the identical bug.
                if !ai.is_a() {
                    if let Some(cur) = self.get_reg_raw_r(*ai) {
                        if let Value::Unbound(name) = self.deref_var(&cur) {
                            self.bind_var(&name, Value::Ref(addr));
                        }
                    }
                }
                self.set_reg_r(*ai, Value::Ref(addr));
                self.pc += 1; true'.

wam_instruction_arm('Instruction::PutList(ai)', Body) :-
    Body = '                // Enter list-write mode. The next two SetValue/SetConstant
                // instructions provide the head and tail of [H|T].
                // We record which register to store the result in, and
                // use the heap as a scratch area: push a sentinel, then
                // collect two values; after the second, build the list.
                let marker = self.heap.len();
                self.heap.push(Self::list_head_atom());
                self.heap.push(Self::list_tail_atom());
                self.set_reg_r(*ai, Value::Integer(marker as i64));
                self.smut().push(StackEntry::WriteCtx(marker));
                self.pc += 1; true'.

wam_instruction_arm('Instruction::SetVariable(xn)', Body) :-
    Body = '                let var = Value::Unbound(Self::fresh_var_sym(b''H'', self.var_counter));
                self.var_counter += 1;
                self.put_reg_r(*xn, var.clone());
                // Write the fresh variable into the current structure/list arg
                // slot, exactly as set_value/set_constant do. Without this the
                // placeholder never lands in the term being built, so any
                // structure/list with a variable argument (nested arithmetic
                // +(+(A,B),C); list tail cells [H|T]) had its args misaligned.
                self.set_heap_or_list(var);
                self.pc += 1; true'.

wam_instruction_arm('Instruction::SetValue(xn)', Body) :-
    Body = '                if let Some(val) = self.get_reg_r(*xn) {
                    self.set_heap_or_list(val);
                    self.pc += 1; true
                } else { false }'.

wam_instruction_arm('Instruction::SetConstant(c)', Body) :-
    Body = '                self.set_heap_or_list(c.clone());
                self.pc += 1; true'.

wam_instruction_arm('Instruction::LoadRegisterConstant(c, reg, skip)', Body) :-
    Body = '                self.trail_reg(*reg);
                self.put_reg_r(*reg, c.clone());
                self.pc += *skip; true'.

wam_instruction_arm('Instruction::Cons(head_reg, tail_reg, out_reg, skip)', Body) :-
    Body = '                if let (Some(head), Some(tail)) = (self.get_reg_r(*head_reg), self.get_reg_r(*tail_reg)) {
                    self.heap.push(head.clone());
                    self.heap.push(tail.clone());
                    let list = match tail {
                        Value::List(items) => Value::List(items.cons(head)),
                        tail_val => Value::list(vec![head, tail_val]),
                    };
                    self.set_reg_r(*out_reg, list);
                    self.pc += *skip; true
                } else { false }'.

wam_instruction_arm('Instruction::NotMember(elem_reg, list_reg, skip)', Body) :-
    Body = '                if let (Some(elem), Some(list_val)) = (self.get_reg_r(*elem_reg), self.get_reg_r(*list_reg)) {
                    let needle = self.deref_var(&elem);
                    let haystack = self.deref_var(&list_val);
                    let found = match &haystack {
                        Value::List(items) => items.iter().any(|item| self.deref_var(item) == needle),
                        _ => false,
                    };
                    if found { false } else { self.pc += *skip; true }
                } else { false }'.

wam_instruction_arm('Instruction::ListLengthLt(list_reg, limit_reg, skip)', Body) :-
    Body = '                if let (Some(list_val), Some(limit_val)) = (self.get_reg_r(*list_reg), self.get_reg_r(*limit_reg)) {
                    let len = match self.deref_var(&list_val) {
                        Value::List(items) => items.len() as i64,
                        direct => match self.deref_heap(&direct) {
                            Value::List(items) => items.len() as i64,
                            _ => return false,
                        }
                    };
                    let limit_ok = match self.deref_var(&limit_val) {
                        Value::Integer(n) => len < n,
                        Value::Float(f) => (len as f64) < f,
                        Value::Atom(s) => match s.parse::<f64>() {
                            Ok(f) => (len as f64) < f,
                            Err(_) => false,
                        },
                        _ => false,
                    };
                    if limit_ok { self.pc += *skip; true } else { false }
                } else { false }'.

wam_instruction_arm('Instruction::BaseCategoryAncestor(cat_reg, target_reg, visited_reg)', Body) :-
    Body = '                let cat = match self.get_reg_r(*cat_reg) {
                    Some(Value::Atom(s)) => s,
                    Some(val) => match self.deref_var(&val) {
                        Value::Atom(s) => s,
                        _ => return false,
                    },
                    None => return false,
                };
                let target = match self.get_reg_r(*target_reg) {
                    Some(val) => self.deref_var(&val),
                    None => return false,
                };
                let target_atom = match &target {
                    Value::Atom(s) => s.clone(),
                    _ => return false,
                };
                let visited = match self.get_reg_r(*visited_reg) {
                    Some(val) => self.deref_var(&val),
                    None => return false,
                };
                let already_visited = match &visited {
                    Value::List(items) => items.iter().any(|item| self.deref_var(item) == target),
                    _ => false,
                };
                if already_visited {
                    return false;
                }
                let parent_matches = self.indexed_atom_fact2
                    .get("category_parent/2")
                    .and_then(|table| table.get(cat.as_str()))
                    .map(|values| values.iter().any(|parent| parent.as_str() == target_atom.as_str()))
                    .unwrap_or(false);
                if !parent_matches {
                    return false;
                }
                if let Some(StackEntry::Env(old_cp, _, old_b0)) = self.smut().pop() {
                    self.cp = old_cp;
                    self.cut_barrier = old_b0;
                    let ret = self.cp;
                    self.cp = 0;
                    self.pc = ret;
                    true
                } else {
                    false
                }'.

wam_instruction_arm('Instruction::BaseCategoryAncestorBind(cat_reg, target_reg, hops_reg, visited_reg)', Body) :-
    Body = '                let cat = match self.get_reg_r(*cat_reg) {
                    Some(Value::Atom(s)) => s,
                    Some(val) => match self.deref_var(&val) {
                        Value::Atom(s) => s,
                        _ => return false,
                    },
                    None => return false,
                };
                let target = match self.get_reg_r(*target_reg) {
                    Some(val) => self.deref_var(&val),
                    None => return false,
                };
                let target_atom = match &target {
                    Value::Atom(s) => s.clone(),
                    _ => return false,
                };
                let visited = match self.get_reg_r(*visited_reg) {
                    Some(val) => self.deref_var(&val),
                    None => return false,
                };
                let already_visited = match &visited {
                    Value::List(items) => items.iter().any(|item| self.deref_var(item) == target),
                    _ => false,
                };
                if already_visited {
                    return false;
                }
                let parent_matches = self.indexed_atom_fact2
                    .get("category_parent/2")
                    .and_then(|table| table.get(cat.as_str()))
                    .map(|values| values.iter().any(|parent| parent.as_str() == target_atom.as_str()))
                    .unwrap_or(false);
                if !parent_matches {
                    return false;
                }
                let hops_val = match self.get_reg_r(*hops_reg) {
                    Some(val) => val,
                    None => return false,
                };
                match hops_val {
                    Value::Unbound(var_name) => self.bind_var(&var_name, Value::Integer(1)),
                    Value::Integer(1) => {},
                    Value::Atom(ref raw) if raw == "1" => {},
                    _ => return false,
                }
                if let Some(StackEntry::Env(old_cp, _, old_b0)) = self.smut().pop() {
                    self.cp = old_cp;
                    self.cut_barrier = old_b0;
                    let ret = self.cp;
                    self.cp = 0;
                    self.pc = ret;
                    true
                } else {
                    false
                }'.

wam_instruction_arm('Instruction::RecurseCategoryAncestor(mid_reg, root_reg, child_hops_reg, visited_reg, pred, skip)', Body) :-
    Body = '                let Some(&target_pc) = self.labels.get(pred) else { return false; };
                let instr = Instruction::RecurseCategoryAncestorPc(
                    mid_reg.clone(),
                    root_reg.clone(),
                    child_hops_reg.clone(),
                    visited_reg.clone(),
                    target_pc,
                    *skip,
                );
                self.step(&instr)'.

wam_instruction_arm('Instruction::RecurseCategoryAncestorPc(mid_reg, root_reg, child_hops_reg, visited_reg, target_pc, skip)', Body) :-
    Body = '                let mid = match self.get_reg_r(*mid_reg) {
                    Some(val) => self.deref_var(&val),
                    None => return false,
                };
                let root = match self.get_reg_r(*root_reg) {
                    Some(val) => self.deref_var(&val),
                    None => return false,
                };
                let visited = match self.get_reg_r(*visited_reg) {
                    Some(val) => self.deref_var(&val),
                    None => return false,
                };
                let child_hops = Value::Unbound(Self::fresh_var_sym(b''V'', self.var_counter));
                self.var_counter += 1;
                let next_visited = match visited {
                    Value::List(items) => Value::List(items.cons(mid.clone())),
                    tail => Value::list(vec![mid.clone(), tail]),
                };
                // R0b: only the child-hops register can be a Y register;
                // A1-A4 are argument staging and are not trailed.
                self.trail_reg(*child_hops_reg);
                self.put_reg_r(*child_hops_reg, child_hops.clone());
                self.set_reg_r(Reg::a(1), mid);
                self.set_reg_r(Reg::a(2), root);
                self.set_reg_r(Reg::a(3), child_hops);
                self.set_reg_r(Reg::a(4), next_visited);
                self.cp = self.pc + *skip;
                self.pc = *target_pc;
                true'.

wam_instruction_arm('Instruction::ReturnAdd1(out_reg, in_reg)', Body) :-
    Body = '                let in_val = match self.get_reg_r(*in_reg) {
                    Some(val) => self.deref_var(&val),
                    None => return false,
                };
                let result = match in_val {
                    Value::Integer(n) => Value::Integer(n + 1),
                    Value::Float(f) => {
                        let next = f + 1.0;
                        if next.fract() == 0.0 {
                            Value::Integer(next.round() as i64)
                        } else {
                            Value::Float(next)
                        }
                    }
                    Value::Atom(s) => match s.parse::<f64>() {
                        Ok(f) => {
                            let next = f + 1.0;
                            if next.fract() == 0.0 {
                                Value::Integer(next.round() as i64)
                            } else {
                                Value::Float(next)
                            }
                        }
                        Err(_) => return false,
                    },
                    _ => return false,
                };
                let out_val = match self.get_reg_r(*out_reg) {
                    Some(val) => val,
                    None => return false,
                };
                match out_val {
                    Value::Unbound(var_name) => self.bind_var(&var_name, result),
                    Value::Integer(n) if result == Value::Integer(n) => {},
                    Value::Float(f) if result == Value::Float(f) => {},
                    Value::Atom(ref raw) if result == Value::Atom(raw.clone().into()) => {},
                    other => {
                        if !self.unify(&other, &result) {
                            return false;
                        }
                    }
                }
                if let Some(StackEntry::Env(old_cp, _, old_b0)) = self.smut().pop() {
                    self.cp = old_cp;
                    self.cut_barrier = old_b0;
                    let ret = self.cp;
                    self.cp = 0;
                    self.pc = ret;
                    true
                } else {
                    false
                }'.

% --- Control Instructions ---

wam_instruction_arm('Instruction::Allocate', Body) :-
    Body = '                // The pending barrier belongs to the clause whose
                // TryMeElse/RetryMeElse parked it, and reaches its Allocate on
                // the VERY NEXT instruction. Without the pc check the value
                // leaked: a fact predicate (try_me_else + head + proceed, no
                // Allocate) left its barrier parked, and the next unrelated
                // Allocate consumed it -- so a `!` in a single-clause callee
                // cut back past a preceding fact predicate''s choice point
                // (`findall(Y, (e(_), p28_h(Y)), L)` collected one solution
                // instead of two).
                let saved_b0 = self.cut_barrier;
                self.cut_barrier = match self.pending_cut_barrier.take() {
                    Some((barrier, at_pc)) if at_pc == self.pc => barrier,
                    _ => self.choice_points.len(),
                };
                let saved_cp = self.cp;
                // D120: slot-indexed Y registers (YRegs), not a String-keyed map.
                // R-1d: the frame keeps the caller''s B0 (saved above, before
                // this clause''s barrier replaced it); Deallocate restores it.
                self.smut().push(StackEntry::Env(saved_cp, YRegs::new(), saved_b0));
                self.pc += 1; true'.

wam_instruction_arm('Instruction::Deallocate', Body) :-
    Body = '                // R-1d: restore the caller''s B0 with its continuation. B0 is
                // a machine register that each Allocate overwrites, so after a
                // call returned, a `!` in the caller cut to the barrier the
                // CALLEE''s clause left (`p :- q, !, r.` kept p''s alternatives
                // whenever q had allocated).
                if let Some(StackEntry::Env(old_cp, _, old_b0)) = self.smut().pop() {
                    self.cp = old_cp;
                    self.cut_barrier = old_b0;
                    self.pc += 1; true
                } else { false }'.

wam_instruction_arm('Instruction::Call(p, _arity)', Body) :-
    Body = '                if let Some(__lo) = crate::lowered_call(self, p, self.pc + 1) {
                    // D55 sound intermediate: this name is a LOWERED predicate
                    // whose first solution is its only solution, so it runs as
                    // a direct Rust function instead of being interpreted.
                    // `None` (fall through) means "not eligible, or declined
                    // at runtime" -- lowered_call has already rolled the
                    // machine back in that case, so the interpreter path below
                    // sees exactly the state it would have seen.
                    __lo
                } else if let Some(&target_pc) = self.labels.get(p) {
                    self.cp = self.pc + 1;
                    self.pc = target_pc;
                    true
                } else if p == "retract/1" {
                    self.dynamic_retract_call(self.pc + 1)
                } else if p == "clause/2" {
                    self.dynamic_clause_call(self.pc + 1)
                } else if p == "current_predicate/1" {
                    self.current_predicate_call(self.pc + 1)
                } else if p == "assert/1" {
                    self.execute_assert_builtin("assert/1")
                } else if p == "read_term/2" {
                    let options = self.get_reg_raw_r(Reg::a(2));
                    self.execute_read_term_builtin(options.as_ref())
                } else if self.foreign_predicates.contains(p) {
                    self.cp = self.pc + 1;
                    if self.execute_foreign_predicate(p, *_arity) {
                        self.pc = self.cp;
                        true
                    } else { false }
                } else if let Some(__ftr) = crate::fact_table_call(self, p, self.pc + 1) {
                    // T9 fact table called as a deterministic-position goal:
                    // continuation is the next instruction; the fact enumerator
                    // sets pc/cp and leaves a choice point for further rows.
                    __ftr
                } else if self.dynamic_call(p, self.pc + 1) {
                    true
                } else if self.execute_builtin(p, *_arity) {
                    // WAM_BACKEND_CONVENTIONS §7 (call half): a predicate the
                    // shared compiler does not know as a builtin
                    // (is_builtin_pred/2) but this runtime DOES implement
                    // reaches us as `call <name>` with no label. Route the
                    // whole class through builtin dispatch rather than naming
                    // individual predicates -- the old arm listed only
                    // atomic/1 plus the three is_iso_meta_builtin names, so
                    // every other runtime builtin silently failed here.
                    // execute_builtin advances pc itself, exactly as the
                    // BuiltinCall arm relies on.
                    true
                } else {
                    // D147: nothing defines `p` -- an unknown procedure raises
                    // existence_error(procedure, PI) (SWI unknown=error);
                    // a known one that failed just fails.
                    self.unresolved_goal("call", p)
                }'.

wam_instruction_arm('Instruction::CallPc(target_pc, _arity)', Body) :-
    Body = '                self.cp = self.pc + 1;
                self.pc = *target_pc;
                true'.

wam_instruction_arm('Instruction::CallForeign(pred, arity)', Body) :-
    Body = '                if self.execute_foreign_predicate(pred, *arity) {
                    self.pc += 1;
                    true
                } else { false }'.

wam_instruction_arm('Instruction::CallIndexedAtomFact2(pred)', Body) :-
    Body = '                let key = match self.get_reg_raw_r(Reg::a(1)).map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(s)) => s,
                    _ => return false,
                };
                let a2 = match self.get_reg_raw_r(Reg::a(2)) {
                    Some(val) => val,
                    None => return false,
                };
                let values = match self.indexed_atom_fact2.get(pred.as_str()).and_then(|table| table.get(key.as_str())) {
                    Some(values) if !values.is_empty() => values.clone(),
                    _ => return false,
                };
                if values.len() > 1 {
                    self.choice_points.push(ChoicePoint {
                        next_pc: self.pc,
                        saved_args: self.save_regs(),
                        cp: self.cp,
                        stack: self.stack.clone(),
                        trail_len: self.trail.len(),
                        heap_len: self.heap.len(),
                        builtin_state: Some(BuiltinState {
                            suspended: None,
                            name: "indexed_atom_fact2".to_string(),
                            args: vec![Value::Atom(pred.clone().into()), Value::Atom(key.clone().into())],
                            data: vec![Value::Integer(1)],
                        }),
                        cut_barrier: self.cut_barrier,
                        levels: Vec::new(),
                    });
                }
                if self.unify(&a2, &Value::Atom(values[0].clone().into())) {
                    self.pc += 1; true
                } else { false }'.

wam_instruction_arm('Instruction::Execute(p)', Body) :-
    Body = '                if let Some(__lo) = crate::lowered_call(self, p, self.cp) {
                    // D55 sound intermediate, tail-call half: the continuation
                    // is the saved cp, i.e. Proceed''s return path.
                    __lo
                } else if let Some(&target_pc) = self.labels.get(p) {
                    self.pc = target_pc;
                    true
                } else if p == "retract/1" {
                    self.dynamic_retract_call(self.cp)
                } else if p == "clause/2" {
                    self.dynamic_clause_call(self.cp)
                } else if p == "current_predicate/1" {
                    self.current_predicate_call(self.cp)
                } else if p == "assert/1" {
                    if self.execute_assert_builtin("assert/1") {
                        self.pc = self.cp;
                        true
                    } else { false }
                } else if p == "read_term/2" {
                    let options = self.get_reg_raw_r(Reg::a(2));
                    if self.execute_read_term_builtin(options.as_ref()) {
                        self.pc = self.cp;
                        true
                    } else { false }
                } else if self.foreign_predicates.contains(p) {
                    self.execute_foreign_predicate(p, 0)
                } else if let Some(__ftr) = crate::fact_table_call(self, p, self.cp) {
                    // T9 fact table in tail position: continuation is the saved
                    // cp (the caller resumes there when the fact pred succeeds).
                    __ftr
                } else if self.dynamic_call(p, self.cp) {
                    true
                } else {
                    // WAM_BACKEND_CONVENTIONS §7: the class fix, the Rust
                    // analogue of Go''s BuiltinExecute instruction. A clause
                    // whose LAST goal is a runtime-implemented builtin outside
                    // is_builtin_pred/2 arrives here as `execute <name>` with
                    // no label. Run the builtin, then take Proceed''s return
                    // path (jump to CP; CP == 0 is the top-level sentinel and
                    // halts run()).
                    //
                    // This used to be gated on is_iso_meta_builtin (catch/3,
                    // throw/1, succ/2) plus a hand-listed atomic/1, so EVERY
                    // other runtime builtin in tail position bound its outputs
                    // and then reported FAILURE -- a silent wrong answer, not
                    // a missing feature.
                    let arity: usize = p.rsplit(\'/\').next()
                        .and_then(|a| a.parse().ok()).unwrap_or(0);
                    let __pc_before = self.pc;
                    if self.execute_builtin(p, arity) {
                        self.pc = self.cp;
                        true
                    } else {
                        // Restore pc in case a partially-run builtin advanced
                        // it before failing, then fail the goal.
                        self.pc = __pc_before;
                        // D147: unknown procedure -> existence_error.
                        self.unresolved_goal("execute", p)
                    }
                }'.

wam_instruction_arm('Instruction::ExecutePc(target_pc)', Body) :-
    Body = '                self.pc = *target_pc;
                true'.

wam_instruction_arm('Instruction::Proceed', Body) :-
    Body = '                let ret = self.cp;
                self.cp = 0; // halt
                self.pc = ret;
                true'.

wam_instruction_arm('Instruction::Jump(label)', Body) :-
    Body = '                if let Some(&target_pc) = self.labels.get(label) {
                    self.pc = target_pc;
                    true
                } else { false }'.

wam_instruction_arm('Instruction::NoOp', Body) :-
    Body = '                self.pc += 1; true'.

% M144: if-then-else soft cut. GetLevel snapshots the choice-point
% depth into a (permanent) register before the condition's try_me_else;
% CutTo restores it at the commit point, removing the ITE guard CP plus
% any CPs the condition pushed - regardless of how many that was.
wam_instruction_arm('Instruction::GetLevel(yn)', Body) :-
    Body = '                // The barrier level is stored on the ITE''s own CHOICE
                // POINT, never in register `yn`.
                //
                // `wam_target.pl` reserves a permanent (Y) register for the
                // barrier *after* deciding whether the clause needs an
                // environment, so it happily emits `get_level Y1` in a clause
                // with NO `Allocate` (e.g. satisfies/2''s `gte` clause). This
                // runtime routes Y registers to the TOPMOST environment frame
                // -- which, with no Allocate of our own, is the CALLER''s. The
                // old register write therefore overwrote the caller''s
                // permanent variable Y1 with a choice-point depth: a silent
                // wrong answer (`pick/7` returned Ver = 2 instead of
                // v(0,1,0)), not a crash. That is the §8 hazard in a shape the
                // "string-named registers" defence does not cover.
                //
                // Two emission shapes (compile_if_then_else/7):
                //   1. `get_level BarrierReg` immediately BEFORE the ITE
                //      `try_me_else` -- park it as `pending_level` for that
                //      TryMeElse to record on the guard CP it pushes.
                //   2. `get_level CondBarrierReg` immediately AFTER the
                //      try_me_else (only when the condition holds a top-level
                //      `!`) -- attach it to the guard CP that already exists.
                let depth = self.choice_points.len();
                let next_is_try = matches!(self.code.get(self.pc),
                    Some(Instruction::TryMeElse(_)) | Some(Instruction::TryMeElsePc(_))
                    | Some(Instruction::TryMeElseItePc(_))
                    | Some(Instruction::TryMeElseArgs(_, _))
                    | Some(Instruction::TryMeElsePcArgs(_, _)));
                if next_is_try {
                    self.pending_level = Some((yn.clone(), depth));
                } else if let Some(cp) = self.choice_points.last_mut() {
                    cp.levels.push((yn.clone(), depth));
                }
                self.pc += 1;
                true'.

wam_instruction_arm('Instruction::CutTo(yn)', Body) :-
    Body = '                // Find the level `get_level yn` recorded, innermost
                // first: the nearest choice point that carries this barrier
                // name. Looking it up on the CP stack (rather than in a Y
                // register) makes it per-activation for free -- two nested
                // activations of the same predicate each hold their own
                // barrier, and a callee can never clobber a caller''s.
                //
                // Nothing found means the guard was already cut away by an
                // inner commit, in which case the stack is already at or below
                // the level and truncating would be a no-op anyway.
                let mut __target: Option<usize> = None;
                for __cp in self.choice_points.iter().rev() {
                    if let Some(&(_, __lvl)) =
                        __cp.levels.iter().rev().find(|(__n, _)| __n == yn) {
                        __target = Some(__lvl);
                        break;
                    }
                }
                if let Some(__lvl) = __target {
                    self.choice_points.truncate(__lvl);
                }
                self.pc += 1;
                true'.

wam_instruction_arm('Instruction::CutIte', Body) :-
    Body = '                self.choice_points.pop();
                self.pc += 1;
                true'.

% D147: a builtin_call whose name no builtin family implements (registered
% in is_builtin_pred/2 but with no Rust arm) is an unknown procedure to this
% runtime: it raises existence_error instead of failing silently.
wam_instruction_arm('Instruction::BuiltinCall(op, arity)', Body) :-
    Body = '                if self.execute_builtin(op, *arity) {
                    true
                } else if self.thrown_ball.is_some() || Self::is_runtime_builtin(op) {
                    false
                } else {
                    self.unresolved_goal("builtin_call", op)
                }'.

% R1: a builtin with a generator-resolved route (instructions.rs
% `builtin_route`). The four core arms are execute_builtin's own core arms;
% any other route enters the family cascade at that family (D124: a family
% that does not claim a name returns false untouched, so skipping the
% families before the first one that names it gives the same result).
wam_instruction_arm('Instruction::BuiltinCallR(route, op, arity)', Body) :-
    Body = '                match *route {
                    crate::instructions::builtin_route::TRUE => { self.pc += 1; true }
                    crate::instructions::builtin_route::FAIL => false,
                    crate::instructions::builtin_route::CUT => {
                        self.choice_points.truncate(self.cut_barrier); self.pc += 1; true
                    }
                    crate::instructions::builtin_route::UNIFY => {
                        let a1 = self.get_reg_raw_r(Reg::a(1)).unwrap_or(Value::Uninit);
                        let a2 = self.get_reg_raw_r(Reg::a(2)).unwrap_or(Value::Uninit);
                        if self.unify(&a1, &a2) { self.pc += 1; true } else { false }
                    }
                    r => {
                        if self.execute_builtin_from(r, op, *arity) {
                            true
                        } else if r != crate::instructions::builtin_route::FULL
                            || self.thrown_ball.is_some()
                        {
                            // Routes ARITH..META: a family names `op`, so a
                            // false is the builtin failing.
                            false
                        } else {
                            // D147: no family names `op`.
                            self.unresolved_goal("builtin_call", op)
                        }
                    }
                }'.

wam_instruction_arm('Instruction::BeginAggregate(agg_type, value_reg, result_reg)', Body) :-
    Body = '                // R-1b: one accumulator per active aggregate frame. The
                // enclosing frame''s solutions so far move into THIS frame''s
                // data (after the continuation pc) and come back when this
                // frame is finalised. The old `clear()` threw them away, so
                // `findall(A, (a(A), findall(B, b(A,B), _)), L)` kept only the
                // last A.
                let __outer_acc = std::mem::take(&mut self.aggregate_acc);
                // The continuation PC has to be known BEFORE the inner goal
                // runs. It used to be recorded by EndAggregate -- but when the
                // goal has ZERO solutions EndAggregate never executes, so the
                // finalisation read a stale `aggregate_return_pc` (0 right
                // after reset_query). pc = 0 means HALT, so
                // `findall(X, fail, L)` reported SUCCESS and silently dropped
                // every goal after it in the clause. Scan forward for the
                // matching EndAggregate instead and carry its continuation in
                // the aggregate frame. (self.pc is 1-based: code[pc-1] is the
                // current instruction, so the scan starts at index self.pc.)
                let mut __agg_depth = 0usize;
                let mut __agg_ret_pc = 0usize;
                for __i in self.pc..self.code.len() {
                    match &self.code[__i] {
                        Instruction::BeginAggregate(_, _, _) => { __agg_depth += 1; }
                        Instruction::EndAggregate(_) => {
                            if __agg_depth == 0 { __agg_ret_pc = __i + 2; break; }
                            __agg_depth -= 1;
                        }
                        _ => {}
                    }
                }
                self.choice_points.push(ChoicePoint {
                    next_pc: self.pc,
                    saved_args: self.save_regs(),
                    cp: self.cp,
                    stack: self.stack.clone(),
                    trail_len: self.trail.len(),
                    heap_len: self.heap.len(),
                    builtin_state: Some(BuiltinState {
                        suspended: None,
                        name: "aggregate_frame".to_string(),
                        args: vec![
                            Value::Atom(agg_type.clone().into()),
                            Value::Atom(value_reg.clone().into()),
                            Value::Atom(result_reg.clone().into()),
                        ],
                        data: {
                            let mut __d = Vec::with_capacity(1 + __outer_acc.len());
                            __d.push(Value::Integer(__agg_ret_pc as i64));
                            __d.extend(__outer_acc);
                            __d
                        },
                    }),
                    cut_barrier: self.cut_barrier,
                    levels: Vec::new(),
                });
                // §9: "an inlined aggregate must raise the barrier above its
                // own aggregate choice point so an inner `!` cannot strand the
                // collection". findall/bagof/setof/aggregate_all inner goals
                // are opaque cut scopes; without this, `findall(X, (d(X), !), L)`
                // truncated the choice-point stack back to the enclosing
                // clause''s barrier, DESTROYING the aggregate frame -- so
                // EndAggregate''s backtrack never found it and the whole clause
                // silently vanished. The pre-aggregate barrier is already
                // stored on the frame above, and backtrack() restores it before
                // the finalisation runs.
                self.cut_barrier = self.choice_points.len();
                self.pc += 1; true'.

wam_instruction_arm('Instruction::EndAggregate(value_reg)', Body) :-
    Body = '                if let Some(val) = self.get_reg_r(*value_reg) {
                    let __resolved = self.deref_var(&self.deref_heap(&val));
                    let mut __vars = std::collections::HashMap::new();
                    self.aggregate_acc.push(Self::findall_copy_walk(&mut __vars, &__resolved));
                    self.aggregate_return_pc = self.pc + 1;
                    self.backtrack()
                } else { false }'.

% T7 route 2: parallel aggregate embedded in a larger clause body. Drives the
% __par_enum/__par_body helper predicates by their entry-PC labels, reduces by
% agg_type (mirrors the aggregate_frame finalisation), binds result_reg in
% place, and advances to the next instruction (no choice point left behind, so
% the surrounding clause keeps running normally).
wam_instruction_arm('Instruction::ParAggregate(agg_type, enum_label, body_label, result_reg, input_regs)', Body) :-
    Body = '                let __base = self.clone();
                // Capture the external-input values from the container''s registers
                // (Y-aware, fully dereferenced) so the helpers run with them bound.
                let __ivals: Vec<Value> = input_regs.iter().map(|__r| {
                    let __raw = self.get_reg(__r).unwrap_or(Value::Unbound(__r.clone().into()));
                    self.deref_var(&self.deref_heap(&__raw))
                }).collect();
                let __vals = crate::par_aggregate::par_collect_labels(&__base, enum_label, body_label, &__ivals);
                let __result = match agg_type.as_str() {
                    "count" => Value::Integer(__vals.len() as i64),
                    "sum" => {
                        let mut sum_i: i64 = 0;
                        let mut sum_f: f64 = 0.0;
                        let mut saw_float = false;
                        for val in &__vals {
                            match self.deref_var(&self.deref_heap(val)) {
                                Value::Integer(n) => { sum_i += n; sum_f += n as f64; }
                                Value::Float(f) => { saw_float = true; sum_f += f; }
                                _ => {}
                            }
                        }
                        if saw_float { Value::Float(sum_f) } else { Value::Integer(sum_i) }
                    }
                    "max" => {
                        // Of an equal integer and float it is the float (SWI-Prolog).
                        let mut best: Option<Value> = None;
                        for val in &__vals {
                            let current = self.deref_var(&self.deref_heap(val));
                            best = match best {
                                None => Some(current),
                                Some(ref prev) => match (&current, prev) {
                                    (Value::Integer(a), Value::Integer(b)) if a > b => Some(current),
                                    (Value::Float(a), Value::Float(b)) if a > b => Some(current),
                                    (Value::Integer(a), Value::Float(b)) if (*a as f64) > *b => Some(current),
                                    (Value::Float(a), Value::Integer(b)) if *a >= (*b as f64) => Some(current),
                                    _ => Some(prev.clone()),
                                },
                            };
                        }
                        best.unwrap_or(Value::list(vec![]))
                    }
                    "min" => {
                        let mut best: Option<Value> = None;
                        for val in &__vals {
                            let current = self.deref_var(&self.deref_heap(val));
                            best = match best {
                                None => Some(current),
                                Some(ref prev) => match (&current, prev) {
                                    (Value::Integer(a), Value::Integer(b)) if a < b => Some(current),
                                    (Value::Float(a), Value::Float(b)) if a < b => Some(current),
                                    (Value::Integer(a), Value::Float(b)) if (*a as f64) < *b => Some(current),
                                    (Value::Float(a), Value::Integer(b)) if *a <= (*b as f64) => Some(current),
                                    _ => Some(prev.clone()),
                                },
                            };
                        }
                        best.unwrap_or(Value::list(vec![]))
                    }
                    _ => Value::list(__vals),
                };
                // Bind through the Y-aware accessors (get_reg/put_reg): an
                // embedded aggregate''s result register is a permanent (Y)
                // variable in the environment frame, so get_reg_raw/set_reg_str
                // would miss it. Mirrors the aggregate_frame finalisation.
                let __lhs = self.get_reg(result_reg);
                let __ok = match __lhs {
                    Some(Value::Unbound(ref __vn)) => {
                        self.trail_binding(result_reg);
                        self.put_reg(result_reg, __result.clone());
                        self.bind_var(__vn, __result);
                        true
                    }
                    // A result that is bound already, or a list with
                    // variables in it, is unified.
                    Some(__existing) => self.unify_result(&__existing, &__result),
                    None => { self.put_reg(result_reg, __result); true }
                };
                if __ok { self.pc += 1; }
                __ok'.

% --- Choice Point Instructions ---

wam_instruction_arm('Instruction::TryMeElse(label)', Body) :-
    Body = '                if let Some(&next_pc) = self.labels.get(label) {
                    let clause_barrier = self.choice_points.len();
                    self.choice_points.push(ChoicePoint {
                        next_pc,
                        saved_args: self.save_regs(),
                        cp: self.cp,
                        stack: self.stack.clone(),
                        trail_len: self.trail.len(),
                        heap_len: self.heap.len(),
                        builtin_state: None,
                        cut_barrier: self.cut_barrier,
                        // Consume the level parked by an immediately preceding
                        // GetLevel: this is the ITE guard choice point, so the
                        // barrier belongs on it.
                        levels: self.pending_level.take().into_iter().collect(),
                    });
                    if label.starts_with("L_ite_else_") {
                        self.pending_cut_barrier = None;
                    } else {
                        self.pending_cut_barrier = Some((clause_barrier, self.pc + 1));
                    }
                    self.pc += 1; true
                } else { false }'.

wam_instruction_arm('Instruction::TryMeElsePc(next_pc)', Body) :-
    Body = '                let clause_barrier = self.choice_points.len();
                self.choice_points.push(ChoicePoint {
                    next_pc: *next_pc,
                    saved_args: self.save_regs(),
                    cp: self.cp,
                    stack: self.stack.clone(),
                    trail_len: self.trail.len(),
                    heap_len: self.heap.len(),
                    builtin_state: None,
                    cut_barrier: self.cut_barrier,
                    levels: self.pending_level.take().into_iter().collect(),
                });
                self.pending_cut_barrier = Some((clause_barrier, self.pc + 1));
                self.pc += 1; true'.

% R0a (D135): the clause-entry try_me_else. Identical to the TryMeElse arm for
% a clause label, except that the choice point saves only A1..A<arity>.
wam_instruction_arm('Instruction::TryMeElseArgs(label, arity)', Body) :-
    Body = '                // R0a (D135): a clause-entry choice point saves only the
                // argument registers A1..A<arity>. On a retry
                // restore_ax_regs still clears every other dirty A/X slot, so
                // an unsaved temporary reads as Uninit, as before. The
                // generator emits this only when no other A/X register is
                // live where a retry resumes (rust_r0a_instr_options/4).
                if let Some(&next_pc) = self.labels.get(label) {
                    let clause_barrier = self.choice_points.len();
                    self.choice_points.push(ChoicePoint {
                        next_pc,
                        saved_args: self.save_arg_regs(*arity),
                        cp: self.cp,
                        stack: self.stack.clone(),
                        trail_len: self.trail.len(),
                        heap_len: self.heap.len(),
                        builtin_state: None,
                        cut_barrier: self.cut_barrier,
                        levels: self.pending_level.take().into_iter().collect(),
                    });
                    self.pending_cut_barrier = Some((clause_barrier, self.pc + 1));
                    self.pc += 1; true
                } else { false }'.

wam_instruction_arm('Instruction::TryMeElsePcArgs(next_pc, arity)', Body) :-
    Body = '                let clause_barrier = self.choice_points.len();
                self.choice_points.push(ChoicePoint {
                    next_pc: *next_pc,
                    saved_args: self.save_arg_regs(*arity),
                    cp: self.cp,
                    stack: self.stack.clone(),
                    trail_len: self.trail.len(),
                    heap_len: self.heap.len(),
                    builtin_state: None,
                    cut_barrier: self.cut_barrier,
                    levels: self.pending_level.take().into_iter().collect(),
                });
                self.pending_cut_barrier = Some((clause_barrier, self.pc + 1));
                self.pc += 1; true'.

wam_instruction_arm('Instruction::TrustMe', Body) :-
    Body = '                self.choice_points.pop();
                self.pc += 1; true'.

wam_instruction_arm('Instruction::RetryMeElse(label)', Body) :-
    Body = '                if let Some(&next_pc) = self.labels.get(label) {
                    if let Some(cp) = self.choice_points.last_mut() {
                        cp.next_pc = next_pc;
                    }
                    self.pending_cut_barrier = Some((self.choice_points.len().saturating_sub(1), self.pc + 1));
                    self.pc += 1; true
                } else { false }'.

wam_instruction_arm('Instruction::RetryMeElsePc(next_pc)', Body) :-
    Body = '                if let Some(cp) = self.choice_points.last_mut() {
                    cp.next_pc = *next_pc;
                }
                self.pending_cut_barrier = Some((self.choice_points.len().saturating_sub(1), self.pc + 1));
                self.pc += 1; true'.

% D138: the indexed dispatch chain (format_dispatch_chain/5 in wam_target.pl)
% for an index key shared by several clauses:
%     L_p_2_const_k_dispatch:
%         try   L_p_2_2_body
%         retry L_p_2_4_body
%         trust L_p_2_5_body
% Standard WAM semantics: the chain's choice point resumes at the NEXT chain
% instruction, and each entry JUMPS to its clause body. The body's Allocate
% (its first instruction when the clause allocates) takes the barrier below
% the chain's choice point, so a `!` in a dispatched clause removes it, as it
% does for a clause entered through try_me_else / retry_me_else.
wam_instruction_arm('Instruction::Try(label)', Body) :-
    Body = '                if let Some(&target) = self.labels.get(label) {
                    let clause_barrier = self.choice_points.len();
                    self.choice_points.push(ChoicePoint {
                        next_pc: self.pc + 1,
                        saved_args: self.save_regs(),
                        cp: self.cp,
                        stack: self.stack.clone(),
                        trail_len: self.trail.len(),
                        heap_len: self.heap.len(),
                        builtin_state: None,
                        cut_barrier: self.cut_barrier,
                        levels: Vec::new(),
                    });
                    self.pending_cut_barrier = Some((clause_barrier, target));
                    self.pc = target;
                    true
                } else { false }'.

wam_instruction_arm('Instruction::Retry(label)', Body) :-
    Body = '                if let Some(&target) = self.labels.get(label) {
                    let resume = self.pc + 1;
                    if let Some(cp) = self.choice_points.last_mut() {
                        cp.next_pc = resume;
                    }
                    self.pending_cut_barrier = Some((self.choice_points.len().saturating_sub(1), target));
                    self.pc = target;
                    true
                } else { false }'.

wam_instruction_arm('Instruction::Trust(label)', Body) :-
    Body = '                if let Some(&target) = self.labels.get(label) {
                    self.choice_points.pop();
                    self.pc = target;
                    true
                } else { false }'.


% R1: TryMeElse for an if-then-else / disjunction guard (`L_ite_else_*`) with
% a pre-resolved alternative PC. Same as TryMeElse(label) for such a label:
% the guard choice point parks no clause barrier.
wam_instruction_arm('Instruction::TryMeElseItePc(next_pc)', Body) :-
    Body = '                self.choice_points.push(ChoicePoint {
                    next_pc: *next_pc,
                    saved_args: self.save_regs(),
                    cp: self.cp,
                    stack: self.stack.clone(),
                    trail_len: self.trail.len(),
                    heap_len: self.heap.len(),
                    builtin_state: None,
                    cut_barrier: self.cut_barrier,
                    levels: self.pending_level.take().into_iter().collect(),
                });
                self.pending_cut_barrier = None;
                self.pc += 1; true'.


% R1: the D138 dispatch-chain entries and `jump` with pre-resolved PCs.
wam_instruction_arm('Instruction::TryPc(target)', Body) :-
    Body = '                let target = *target;
                let clause_barrier = self.choice_points.len();
                self.choice_points.push(ChoicePoint {
                    next_pc: self.pc + 1,
                    saved_args: self.save_regs(),
                    cp: self.cp,
                    stack: self.stack.clone(),
                    trail_len: self.trail.len(),
                    heap_len: self.heap.len(),
                    builtin_state: None,
                    cut_barrier: self.cut_barrier,
                    levels: Vec::new(),
                });
                self.pending_cut_barrier = Some((clause_barrier, target));
                self.pc = target;
                true'.

wam_instruction_arm('Instruction::RetryPc(target)', Body) :-
    Body = '                let target = *target;
                let resume = self.pc + 1;
                if let Some(cp) = self.choice_points.last_mut() {
                    cp.next_pc = resume;
                }
                self.pending_cut_barrier = Some((self.choice_points.len().saturating_sub(1), target));
                self.pc = target;
                true'.

wam_instruction_arm('Instruction::TrustPc(target)', Body) :-
    Body = '                self.choice_points.pop();
                self.pc = *target;
                true'.

wam_instruction_arm('Instruction::JumpPc(target)', Body) :-
    Body = '                self.pc = *target;
                true'.

% R1: SwitchOnConstantFallthrough with pre-resolved PCs (entries whose label
% the program does not define are left out: the by-name form skips them).
wam_instruction_arm('Instruction::SwitchOnConstantFallthroughPc(table)', Body) :-
    Body = '                let raw = self.get_reg_raw_r(Reg::a(1)).map(|v| Self::index_key(self.deref_var(&v)));
                if let Some(val) = raw {
                    if !val.is_unbound() {
                        for (key, target_pc) in table {
                            if *key == val {
                                return self.enter_indexed_clause(*target_pc);
                            }
                        }
                    }
                }
                self.pc += 1; true'.

% --- Indexing Instructions ---
%
% D138: every jump to a table target goes through enter_indexed_clause/1
% (state.rs), which enters a linear-chain target (`L_p_n_i`, a retry_me_else
% / trust_me line, used by the _fallthrough and second-argument forms) with a
% choice point of this call's own instead of rewriting the caller's. The
% constant forms read the key through index_key/1, which compares an empty
% Value::List as the atom [] (the aliasing GetConstant applies).

wam_instruction_arm('Instruction::SwitchOnConstant(table)', Body) :-
    Body = '                let raw = self.get_reg_raw_r(Reg::a(1)).map(|v| Self::index_key(self.deref_var(&v)));
                if let Some(val) = raw {
                    if !val.is_unbound() {
                        // Linear scan by value equality. (A binary search would
                        // require the table to be sorted by the search key; it is
                        // emitted in clause order — e.g. k0,k1,..,k9,k10 — which
                        // is NOT lexicographically sorted, so binary search
                        // dropped keys whose clause order != lexical order.)
                        let target: Option<&str> =
                            table.iter().find(|(k, _)| *k == val).map(|(_, l)| l.as_str());
                        match target {
                            // A key with multiple clauses maps to the "default"
                            // sentinel: fall through to the try_me_else chain that
                            // immediately follows the switch. (Treating it as a real
                            // label silently failed, dropping every such clause.)
                            Some("default") => { self.pc += 1; return true; }
                            Some(label) => {
                                if let Some(&pc) = self.labels.get(label) {
                                    return self.enter_indexed_clause(pc);
                                }
                                return false;
                            }
                            None => return false, // no clause indexes this key
                        }
                    }
                }
                // Unbound A1: skip dispatch, advance to next instruction
                self.pc += 1; true'.

wam_instruction_arm('Instruction::SwitchOnConstantFallthrough(table)', Body) :-
    Body = '                let raw = self.get_reg_raw_r(Reg::a(1)).map(|v| Self::index_key(self.deref_var(&v)));
                if let Some(val) = raw {
                    if !val.is_unbound() {
                        for (key, label) in table {
                            if *key == val {
                                if let Some(&pc) = self.labels.get(label) {
                                    return self.enter_indexed_clause(pc);
                                }
                            }
                        }
                    }
                }
                // No table key matched (or A1 unbound): fall through to the
                // next instruction (the try_me_else clause chain). Unlike
                // SwitchOnConstant this never fails — failing here skipped the
                // chain entirely and, because the dropped instruction also
                // shifted every later label by one, backtracking landed past
                // retry_me_else and looped.
                self.pc += 1; true'.

wam_instruction_arm('Instruction::SwitchOnConstantPc(table)', Body) :-
    Body = '                let raw = self.get_reg_raw_r(Reg::a(1)).map(|v| Self::index_key(self.deref_var(&v)));
                if let Some(val) = raw {
                    if !val.is_unbound() {
                        // Linear scan by value equality (see SwitchOnConstant:
                        // the table is in clause order, not lexically sorted, so a
                        // binary search dropped keys).
                        for (key, target_pc) in table {
                            if *key == val {
                                // R1: 0 is the "default" entry (fall through
                                // to the try_me_else chain).
                                if *target_pc == 0 { self.pc += 1; return true; }
                                return self.enter_indexed_clause(*target_pc);
                            }
                        }
                        return false;
                    }
                }
                self.pc += 1; true'.

wam_instruction_arm('Instruction::SwitchOnStructure(table)', Body) :-
    Body = '                if let Some(val) = self.get_reg_raw_r(Reg::a(1)) {
                    if let Some((f, args)) = val.univ() {
                        // D126: compare each key with `f/N` in place instead
                        // of building `format!("{}/{}", f, args.len())`.
                        let n = args.len();
                        for (k, label) in table {
                            if Self::functor_key_eq(f, n, k) {
                                if let Some(&pc) = self.labels.get(label) {
                                    return self.enter_indexed_clause(pc);
                                }
                            }
                        }
                    }
                }
                self.pc += 1; true'.

wam_instruction_arm('Instruction::SwitchOnStructurePc(table)', Body) :-
    Body = '                if let Some(val) = self.get_reg_raw_r(Reg::a(1)) {
                    if let Some((f, args)) = val.univ() {
                        // D126: compare each key with `f/N` in place (see
                        // SwitchOnStructure).
                        let n = args.len();
                        for (k, target_pc) in table {
                            if Self::functor_key_eq(f, n, k) {
                                return self.enter_indexed_clause(*target_pc);
                            }
                        }
                    }
                }
                self.pc += 1; true'.

wam_instruction_arm('Instruction::SwitchOnConstantA2(table)', Body) :-
    Body = '                if let Some(val) = self.get_reg_raw_r(Reg::a(2)).map(Self::index_key) {
                    if !val.is_unbound() {
                        for (key, label) in table {
                            if *key == val {
                                if let Some(&pc) = self.labels.get(label) {
                                    return self.enter_indexed_clause(pc);
                                }
                            }
                        }
                    }
                }
                self.pc += 1; true'.

wam_instruction_arm('Instruction::SwitchOnConstantA2Pc(table)', Body) :-
    Body = '                if let Some(val) = self.get_reg_raw_r(Reg::a(2)).map(Self::index_key) {
                    if !val.is_unbound() {
                        for (key, target_pc) in table {
                            if *key == val {
                                return self.enter_indexed_clause(*target_pc);
                            }
                        }
                    }
                }
                self.pc += 1; true'.

% ============================================================================
% PHASE 3: Helper predicates → Rust functions
% ============================================================================

%% compile_wam_helpers_to_rust(-RustCode)
%  Generates Rust methods for WAM runtime helpers.
compile_wam_helpers_to_rust(_Options, RustCode) :-
    compile_run_loop_to_rust(RunLoopCode),
    compile_backtrack_to_rust(BacktrackCode),
    compile_unwind_trail_to_rust(UnwindCode),
    compile_execute_builtin_to_rust(BuiltinCode),
    compile_execute_arith_builtin_to_rust(ArithBuiltinCode),
    compile_execute_io_builtin_to_rust(IoBuiltinCode),
    compile_execute_type_builtin_to_rust(TypeBuiltinCode),
    compile_execute_term_builtin_to_rust(TermBuiltinCode),
    compile_execute_ext_builtin_to_rust(ExtBuiltinCode),
    compile_execute_meta_builtin_to_rust(MetaBuiltinCode),
    compile_unknown_procedure_to_rust(UnknownProcCode),
    compile_execute_foreign_predicate_to_rust(ForeignCode),
    compile_resume_builtin_to_rust(ResumeCode),
    compile_fact_table_attempt_to_rust(FactTableAttemptCode),
    compile_foreign_result_helpers_to_rust(ForeignResultHelpersCode),
    compile_parse_foreign_tuple_layout_to_rust(ForeignTupleLayoutCode),
    compile_collect_native_category_ancestor_to_rust(NativeAncestorCode),
    compile_collect_native_bidirectional_ancestor_to_rust(NativeBidirectionalCode),
    compile_compute_native_countdown_sum_to_rust(NativeCountdownSumCode),
    compile_collect_native_list_suffixes_to_rust(NativeListSuffixCode),
    compile_collect_native_transitive_closure_to_rust(NativeClosureCode),
    compile_collect_native_transitive_distance_to_rust(NativeDistanceCode),
    compile_collect_native_transitive_parent_distance_to_rust(NativeParentDistanceCode),
    compile_collect_native_transitive_step_parent_distance_to_rust(NativeStepParentDistanceCode),
    compile_collect_native_weighted_shortest_path_to_rust(NativeWeightedPathCode),
    compile_collect_native_astar_shortest_path_to_rust(NativeAstarPathCode),
    compile_eval_arith_to_rust(ArithCode),
    atomic_list_concat([
        RunLoopCode, '\n\n',
        BacktrackCode, '\n\n',
        UnwindCode, '\n\n',
        BuiltinCode, '\n\n',
        ArithBuiltinCode, '\n\n',
        IoBuiltinCode, '\n\n',
        TypeBuiltinCode, '\n\n',
        TermBuiltinCode, '\n\n',
        ExtBuiltinCode, '\n\n',
        MetaBuiltinCode, '\n\n',
        UnknownProcCode, '\n\n',
        ForeignCode, '\n\n',
        ResumeCode, '\n\n',
        FactTableAttemptCode, '\n\n',
        ForeignResultHelpersCode, '\n\n',
        ForeignTupleLayoutCode, '\n\n',
        NativeAncestorCode, '\n\n',
        NativeBidirectionalCode, '\n\n',
        NativeCountdownSumCode, '\n\n',
        NativeListSuffixCode, '\n\n',
        NativeClosureCode, '\n\n',
        NativeDistanceCode, '\n\n',
        NativeParentDistanceCode, '\n\n',
        NativeStepParentDistanceCode, '\n\n',
        NativeWeightedPathCode, '\n\n',
        NativeAstarPathCode, '\n\n',
        ArithCode
    ], RustCode).

compile_run_loop_to_rust(Code) :-
    Code = '    /// Main execution loop. Runs until halt (pc=0), failure, or step limit.
    pub fn run(&mut self) -> bool {
        // R2b: with UW_WAM_CELLS set, a top-level run (a fresh query: no
        // frame, choice point or trail entry yet) executes on the heap-cell
        // machine (state::cell_wam); nested runs, lowered code and the runs
        // of the cell machine\'s bridge coprocessor stay here. Off by default.
        // R3: after `backtrack()` resumed a delegated run\'s choice point,
        // this run continues on the cell machine.
        if self.cells_run.resume_pending() {
            return cell_wam::resume_delegated(self);
        }
        if self.stack.is_empty() && self.choice_points.is_empty() && self.trail.is_empty()
            && cell_wam::delegate_top_level() {
            return cell_wam::run_on_cells(self);
        }
        // D122: borrow each instruction from an O(1) Arc snapshot of the
        // program instead of `self.fetch().cloned()`, which deep-cloned the
        // Instruction (its String names and Values) on every step only to
        // satisfy the borrow checker before `self.step(&instr)`. The snapshot
        // is re-validated with `Arc::ptr_eq` before every fetch: assigning a
        // new program to `self.code`, or a copy-on-write `Arc::make_mut`
        // edit (which must copy while this snapshot is alive), changes the
        // pointer, and the next step then fetches from the new program -- the
        // same instruction the old per-step fetch would have cloned. The
        // snapshot keeps the instruction being stepped alive even if `step`
        // replaces `self.code`, as the old clone did.
        let mut code = Arc::clone(&self.code);
        loop {
            if self.pc == 0 { return true; }
            if self.step_limit > 0 && self.step_count >= self.step_limit {
                return false;
            }
            if !Arc::ptr_eq(&code, &self.code) {
                code = Arc::clone(&self.code);
            }
            if let Some(instr) = Self::fetch_in(&code, self.pc) {
                if !self.step(instr) {
                    // ISO throw in flight: abort instead of backtracking —
                    // alternatives are discarded until a catch/3 frame
                    // (in a caller) consumes the ball.
                    if self.thrown_ball.is_some() { return false; }
                    if !self.backtrack() { return false; }
                }
                self.step_count += 1;
            } else {
                return false;
            }
        }
    }'.

compile_backtrack_to_rust(Code0) :-
    Code0 = '    /// Restore state from the top choice point without popping it.
    pub fn backtrack(&mut self) -> bool {
        // R3: a delegated top-level run keeps its choice points on the cell
        // machine; resume them there.
        if self.cells_run.active() && self.choice_points.is_empty() {
            return cell_wam::backtrack_delegated(self);
        }
        self.backtrack_count += 1;
        // Never pop a choice point at or below the current backtracking floor:
        // those belong to a caller of a first-solution meta-call and must not
        // be resumed inside the nested run (see `backtrack_floor`).
        while self.choice_points.len() > self.backtrack_floor {
            // D121: read the top choice point IN PLACE. This used to be
            // `self.choice_points.last().cloned()`, a clone of the whole
            // ChoicePoint (its saved_args Vec, its levels Vec of Strings,
            // its builtin_state) on EVERY backtrack, although the CP
            // normally stays on the stack for the next clause. Now: copy the
            // scalars, bump the stack Arc, restore the registers from a
            // borrow of saved_args, and move builtin_state out only on the
            // path that pops the CP anyway.
            let (next_pc, trail_len, heap_len, saved_cp, saved_cut_barrier, stack, has_builtin) =
                match self.choice_points.last() {
                    Some(cp) => (cp.next_pc, cp.trail_len, cp.heap_len, cp.cp, cp.cut_barrier,
                                 cp.stack.clone(), cp.builtin_state.is_some()),
                    None => break,
                };
            self.pc = next_pc;

            // 1. Unwind bindings from trail entries added since the CP.
            self.unwind_trail_bindings_only(trail_len);

            // 2. Restore stack (O(1) Arc clone), truncate trail and heap.
            self.stack = stack;
            self.trail.truncate(trail_len);
            self.heap.truncate(heap_len);

            // 3. Restore registers and control state.
            // Binding-table changes are restored by trail unwind above.
            // Nothing above touches choice_points, so the top CP is still
            // the one read above.
            self.restore_regs_from_top_cp();
            self.cp = saved_cp;
            self.cut_barrier = saved_cut_barrier;
            self.pending_cut_barrier = None;
            // A GetLevel parked between the last CP and this failure never
            // reached its TryMeElse; drop it rather than let the next
            // choice point adopt a stale barrier.
            self.pending_level = None;

            if has_builtin {
                // Pop the CP and take its builtin_state by value. The rest of
                // the popped CP is dropped inside the closure, before
                // resume_builtin runs (as the old `pop();` statement did).
                if let Some(state) = self.choice_points.pop().and_then(|cp| cp.builtin_state) {
                    if self.resume_builtin(state) {
                        return true;
                    }
                    // A ball thrown by the redo (a resumed dynamic rule body
                    // can throw) aborts backtracking, as in run().
                    if self.thrown_ball.is_some() {
                        return false;
                    }
                }
                continue;
            }
            return true;
        }
        false
    }
'.

%  D125: the binding table is keyed by the interned name (`Sym`), so the
%  unwind takes the entry's `Sym` (a u32 copy under `intern`) instead of
%  re-keying by `binding_key.to_string()`. Same entries, same reverse order,
%  same insert/remove per entry.
compile_unwind_trail_to_rust(Code) :-
    Code = '    /// Undo only binding-table entries from trail entries added since saved_len.
    fn unwind_trail_bindings_only(&mut self, saved_len: usize) {
        if self.trail.len() <= saved_len { return; }
        let new_entries = self.trail.len() - saved_len;
        for entry in self.trail.iter().rev().take(new_entries) {
            if let Some(binding_key) = entry.binding_sym() {
                match &entry.old_value {
                    Some(val) => { self.bindings.insert(binding_key, val.clone()); }
                    None => { self.bindings.remove(&binding_key); }
                }
            }
        }
    }'.

%  D124: the four core builtins (true/0, fail/0, !/0, =/2) are matched
%  BEFORE the family cascade. Before D124 they were the last arms, reached
%  only after all six family matches had failed, although they are the most
%  frequent builtins in compiled code. This is exact because (a) no family
%  claims any of these four names (pinned by
%  tests/test_wam_rust_builtin_dispatch.pl), and (b) a family that does not
%  claim a name returns false at its `_ => false` arm without touching the
%  machine (the only code ahead of a family `match op` is a pure name check
%  in the type family and a `use` in the ext family). So the old cascade
%  reached these arms with the state unchanged, and every other name still
%  runs the same cascade in the same order.
compile_execute_builtin_to_rust(Code) :-
    Code = '    /// Execute a built-in predicate by name.
    ///
    /// D124: the core builtins are matched first, then the family cascade
    /// (arith, io, type, term, ext, meta, in that order) for every other
    /// name. No family claims a core name, and a family that does not claim
    /// a name returns false without side effects, so this gives exactly the
    /// old cascade-then-core-match result.
    pub fn execute_builtin(&mut self, op: &str, arity: usize) -> bool {
        match op {
            "true/0" => { self.pc += 1; true }
            "fail/0" => false,
            "!/0" => { self.choice_points.truncate(self.cut_barrier); self.pc += 1; true }
            "=/2" => {
                // Unification: the compiler emits `X = Y` as builtin_call =/2.
                // Without a handler it fell through to `_ => false`, so even
                // `a = a` failed.
                let a1 = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.unify(&a1, &a2) { self.pc += 1; true } else { false }
            }
            _ => {
                if self.execute_arith_builtin(op, arity) { return true; }
                if self.execute_io_builtin(op, arity) { return true; }
                if self.execute_type_builtin(op, arity) { return true; }
                if self.execute_term_builtin(op, arity) { return true; }
                if self.execute_ext_builtin(op, arity) { return true; }
                if self.execute_meta_builtin(op, arity) { return true; }
                false
            }
        }
    }

    /// R1: the family cascade entered at `route` (instructions.rs
    /// `builtin_route`; ARITH..META), for a name the generator found first in
    /// that family. FULL (or anything else) is the whole `execute_builtin`.
    pub fn execute_builtin_from(&mut self, route: u8, op: &str, arity: usize) -> bool {
        use crate::instructions::builtin_route as br;
        if !(br::ARITH..=br::META).contains(&route) {
            return self.execute_builtin(op, arity);
        }
        if route <= br::ARITH && self.execute_arith_builtin(op, arity) { return true; }
        if route <= br::IO && self.execute_io_builtin(op, arity) { return true; }
        if route <= br::TYPE && self.execute_type_builtin(op, arity) { return true; }
        if route <= br::TERM && self.execute_term_builtin(op, arity) { return true; }
        if route <= br::EXT && self.execute_ext_builtin(op, arity) { return true; }
        self.execute_meta_builtin(op, arity)
    }'.

compile_execute_arith_builtin_to_rust(Code) :-
    Code = '    fn execute_arith_builtin(&mut self, op: &str, _arity: usize) -> bool {
        match op {
            "is/2" => {
                let expr = match self.get_reg_raw("A2") {
                    Some(value) => self.deref_var(&value),
                    None => return false,
                };
                if let Some(result) = self.eval_arith(&expr) {
                    let lhs = self.get_reg_raw("A1").map(|v| self.deref_var(&v));
                    // Bind as integer if result is very close to a whole number
                    let final_val = if result.fract() == 0.0 {
                        Value::Integer(result.round() as i64)
                    } else {
                        Value::Float(result)
                    };
                    match lhs {
                        Some(Value::Unbound(ref var_name)) => {
                            self.set_reg_str("A1", final_val.clone());
                            self.bind_var(var_name, final_val);
                            self.pc += 1; true
                        }
                        Some(Value::Integer(n)) if (n as f64) == result => {
                            self.pc += 1; true
                        }
                        Some(Value::Float(f)) if f == result => {
                            self.pc += 1; true
                        }
                        _ => false,
                    }
                } else { false }
            }
            ">/2" | "</2" | ">=/2" | "=</2" | "=:=/2" | "=\\\\=/2" => {
                let v1 = self.get_reg_raw("A1").map(|v| self.deref_var(&v)).and_then(|v| self.eval_arith(&v));
                let v2 = self.get_reg_raw("A2").map(|v| self.deref_var(&v)).and_then(|v| self.eval_arith(&v));
                if let (Some(n1), Some(n2)) = (v1, v2) {
                    let ok = match op {
                        ">/2" => n1 > n2,
                        "</2" => n1 < n2,
                        ">=/2" => n1 >= n2,
                        "=</2" => n1 <= n2,
                        "=:=/2" => n1 == n2,
                        "=\\\\=/2" => !n1.is_nan() && !n2.is_nan() && n1 != n2,
                        _ => false,
                    };
                    if ok { self.pc += 1; true } else { false }
                } else { false }
            }
            "==/2" => {
                let v1 = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let v2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.terms_identical(&v1, &v2) { self.pc += 1; true } else { false }
            }
            _ => false,
        }
    }'.

compile_execute_io_builtin_to_rust(Code) :-
    read_template_file('templates/targets/rust_wam/process_builtin.rs.mustache',
                       ProcessTemplate),
    render_template(ProcessTemplate, [part=helpers], ProcessHelpers),
    render_template(ProcessTemplate, [part=arms], ProcessArms),
    read_template_file('templates/targets/rust_wam/process_metrics_builtin.rs.mustache',
                       MetricsTemplate),
    render_template(MetricsTemplate, [part=helpers], MetricsHelpers),
    render_template(MetricsTemplate, [part=arms], MetricsArms),
    read_template_file('templates/targets/rust_wam/os_error_builtin.rs.mustache',
                       OsErrorTemplate),
    render_template(OsErrorTemplate, [part=helpers], OsErrorHelpers),
    render_template(OsErrorTemplate, [part=arms], OsErrorArms),
    read_template_file('templates/targets/rust_wam/process_resource_builtin.rs.mustache',
                       ResourceTemplate),
    render_template(ResourceTemplate, [part=helpers], ResourceHelpers),
    render_template(ResourceTemplate, [part=arms], ResourceArms),
    read_template_file('templates/targets/rust_wam/time_builtin.rs.mustache',
                       TimeTemplate),
    render_template(TimeTemplate, [part=helpers], TimeHelpers),
    render_template(TimeTemplate, [part=arms], TimeArms),
    read_template_file('templates/targets/rust_wam/random_builtin.rs.mustache',
                       RandomTemplate),
    render_template(RandomTemplate, [part=helpers], RandomHelpers),
    render_template(RandomTemplate, [part=arms], RandomArms),
    read_template_file('templates/targets/rust_wam/filesystem_permission_builtin.rs.mustache',
                       PermissionTemplate),
    render_template(PermissionTemplate, [part=helpers], PermissionHelpers),
    render_template(PermissionTemplate, [part=arms], PermissionArms),
    read_template_file('templates/targets/rust_wam/os_utility_builtin.rs.mustache',
                       OsUtilityTemplate),
    render_template(OsUtilityTemplate, [part=helpers], OsUtilityHelpers),
    render_template(OsUtilityTemplate, [part=arms], OsUtilityArms),
    read_template_file('templates/targets/rust_wam/process_context_builtin.rs.mustache',
                       ProcessContextTemplate),
    render_template(ProcessContextTemplate, [part=helpers], ProcessContextHelpers),
    render_template(ProcessContextTemplate, [part=arms], ProcessContextArms),
    read_template_file('templates/targets/rust_wam/stream_builtin.rs.mustache',
                       StreamTemplate),
    render_template(StreamTemplate, [part=helpers], StreamHelpers),
    render_template(StreamTemplate, [part=arms], StreamArms),
    Prefix = '    fn builtin_path_arg(&self, reg: &str) -> Option<String> {
        match self.get_reg_raw(reg)
            .map(|v| self.deref_heap(&self.deref_var(&v))) {
            Some(Value::Atom(path)) => Some(path.as_str().to_string()),
            _ => None,
        }
    }

    fn format_term_text(&self, value: &Value) -> String {
        let derefed = self.deref_heap(&self.deref_var(value));
        match derefed {
            Value::Atom(text) => text.as_str().to_string(),
            Value::Integer(number) => number.to_string(),
            Value::Float(number) => number.to_string(),
            Value::Bool(boolean) => boolean.to_string(),
            Value::Unbound(name) => {
                if name.is_empty() { "_".to_string() } else { name.as_str().to_string() }
            }
            Value::List(items) => {
                let rendered: Vec<String> = items.iter()
                    .map(|item| self.format_term_text(item))
                    .collect();
                format!("[{}]", rendered.join(", "))
            }
            Value::Str(functor, args) => {
                let name = Self::display_functor_name(&functor, args.len());
                let rendered: Vec<String> = args.iter()
                    .map(|arg| self.format_term_text(arg))
                    .collect();
                format!("{}({})", name, rendered.join(", "))
            }
            value @ Value::Ref(_) => format!("{}", value),
            Value::Uninit => "_".to_string(),
        }
    }

    fn render_format(&self, format_raw: &Value, args_raw: Option<&Value>) -> Option<String> {
        let format_value = self.deref_heap(&self.deref_var(format_raw));
        let format_text = match format_value {
            Value::Atom(text) => text.as_str().to_string(),
            Value::Integer(number) => number.to_string(),
            Value::Bool(boolean) => boolean.to_string(),
            Value::List(items) if items.is_empty() => "[]".to_string(),
            _ => return None,
        };
        let args = match args_raw {
            None => Vec::new(),
            Some(raw) => match self.deref_heap(&self.deref_var(raw)) {
                Value::List(items) => items.to_vec(),
                Value::Atom(name) if name == "[]" => Vec::new(),
                _ => return None,
            },
        };

        let mut output = String::new();
        let mut arg_index = 0usize;
        let mut chars = format_text.chars();
        while let Some(ch) = chars.next() {
            if ch != ''~'' {
                output.push(ch);
                continue;
            }
            let directive = match chars.next() {
                Some(directive) => directive,
                None => {
                    output.push(''~'');
                    break;
                }
            };
            match directive {
                ''n'' => output.push(''\\n''),
                ''t'' => output.push(''\\t''),
                ''~'' => output.push(''~''),
                ''w'' | ''p'' | ''a'' | ''d'' | ''s'' => {
                    let value = self.deref_heap(&self.deref_var(args.get(arg_index)?));
                    arg_index += 1;
                    match directive {
                        ''w'' | ''p'' => output.push_str(&self.format_term_text(&value)),
                        ''a'' => match Self::value_atom_name(&value) {
                            Some(atom) => output.push_str(&atom),
                            None => output.push_str(&self.format_term_text(&value)),
                        },
                        ''d'' => match value {
                            Value::Integer(number) => output.push_str(&number.to_string()),
                            _ => output.push_str(&self.format_term_text(&value)),
                        },
                        ''s'' => match value {
                            Value::List(items) => {
                                output.push_str(&self.code_list_to_string(&items)?);
                            }
                            _ => match Self::value_atom_name(&value) {
                                Some(atom) => output.push_str(&atom),
                                None => output.push_str(&self.format_term_text(&value)),
                            },
                        },
                        _ => unreachable!(),
                    }
                }
                unknown => {
                    output.push(''~'');
                    output.push(unknown);
                }
            }
        }
        Some(output)
    }
',
    Dispatcher = '
    fn execute_io_builtin(&mut self, op: &str, _arity: usize) -> bool {
        match op {
            "format/1" | "format/2" | "format/3" => {
                let is_format3 = op == "format/3";
                let format_reg = if is_format3 { "A2" } else { "A1" };
                let args_reg = if op == "format/2" {
                    Some("A2")
                } else if is_format3 {
                    Some("A3")
                } else {
                    None
                };
                let format_raw = self.get_reg_raw(format_reg).unwrap_or(Value::Uninit);
                let args_raw = args_reg
                    .map(|reg| self.get_reg_raw(reg).unwrap_or(Value::Uninit));
                let rendered = match self.render_format(&format_raw, args_raw.as_ref()) {
                    Some(rendered) => rendered,
                    None => return false,
                };

                if !is_format3 {
                    let mut stdout = std::io::stdout().lock();
                    if std::io::Write::write_all(&mut stdout, rendered.as_bytes()).is_err()
                        || std::io::Write::flush(&mut stdout).is_err() {
                        return false;
                    }
                    self.pc += 1;
                    return true;
                }

                let destination = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                match destination {
                    Value::Atom(name) if name == "user_output" => {
                        let mut stdout = std::io::stdout().lock();
                        if std::io::Write::write_all(&mut stdout, rendered.as_bytes()).is_err()
                            || std::io::Write::flush(&mut stdout).is_err() {
                            return false;
                        }
                        self.pc += 1; true
                    }
                    Value::Atom(name) if name == "user_error" => {
                        let mut stderr = std::io::stderr().lock();
                        if std::io::Write::write_all(&mut stderr, rendered.as_bytes()).is_err()
                            || std::io::Write::flush(&mut stderr).is_err() {
                            return false;
                        }
                        self.pc += 1; true
                    }
                    Value::Str(functor, args) if args.len() == 1 => {
                        let name = Self::display_functor_name(&functor, 1);
                        let output = match name.as_str() {
                            "atom" | "string" => Value::Atom(rendered.into()),
                            "codes" => Self::string_to_codes_value(&rendered),
                            _ => return false,
                        };
                        let mark = self.trail.len();
                        if self.unify(&args[0], &output) {
                            self.pc += 1; true
                        } else {
                            self.unwind_trail_to(mark);
                            false
                        }
                    }
                    _ => false,
                }
            }
            "write/1" | "display/1" | "print/1" => {
                // These share Display rendering for now. Standard Prolog
                // differentiates write/1, display/1, and print/1.
                if let Some(val) = self.get_reg_raw("A1") {
                    let derefed = self.deref_heap(&val);
                    print!("{}", derefed);
                    self.pc += 1; true
                } else { false }
            }
            "write_canonical/1" => {
                if let Some(val) = self.get_reg_raw("A1") {
                    let rendered = self.term_to_atom_text(&val);
                    let mut stdout = std::io::stdout().lock();
                    if std::io::Write::write_all(&mut stdout, rendered.as_bytes()).is_err() {
                        return false;
                    }
                    self.pc += 1; true
                } else { false }
            }
            "writeln/1" => {
                if let Some(val) = self.get_reg_raw("A1") {
                    let derefed = self.deref_heap(&val);
                    println!("{}", derefed);
                    self.pc += 1; true
                } else { false }
            }
            "tab/1" => {
                let mut remaining = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Integer(n)) if n >= 0 => match usize::try_from(n) {
                        Ok(count) => count,
                        Err(_) => return false,
                    },
                    _ => return false,
                };
                let spaces = [b'' ''; 64];
                let mut stdout = std::io::stdout().lock();
                while remaining > 0 {
                    let count = remaining.min(spaces.len());
                    if std::io::Write::write_all(&mut stdout, &spaces[..count]).is_err() {
                        return false;
                    }
                    remaining -= count;
                }
                self.pc += 1; true
            }
            "put_char/1" => {
                let text = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(text)) => text,
                    _ => return false,
                };
                let mut chars = text.chars();
                let ch = match (chars.next(), chars.next()) {
                    (Some(ch), None) => ch,
                    _ => return false,
                };
                let mut encoded = [0u8; 4];
                let bytes = ch.encode_utf8(&mut encoded).as_bytes();
                let mut stdout = std::io::stdout().lock();
                if std::io::Write::write_all(&mut stdout, bytes).is_err() {
                    return false;
                }
                self.pc += 1; true
            }
            "put_code/1" => {
                let ch = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Integer(code)) if code >= 0 => {
                        match u32::try_from(code).ok().and_then(char::from_u32) {
                            Some(ch) => ch,
                            None => return false,
                        }
                    }
                    _ => return false,
                };
                let mut encoded = [0u8; 4];
                let bytes = ch.encode_utf8(&mut encoded).as_bytes();
                let mut stdout = std::io::stdout().lock();
                if std::io::Write::write_all(&mut stdout, bytes).is_err() {
                    return false;
                }
                self.pc += 1; true
            }
            "file_base_name/2" | "file_directory_name/2" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let component = if op == "file_base_name/2" {
                    match path.rfind("/") {
                        Some(index) => path[index + 1..].to_string(),
                        None => path,
                    }
                } else {
                    match path.rfind("/") {
                        Some(0) => "/".to_string(),
                        Some(index) => path[..index].to_string(),
                        None => ".".to_string(),
                    }
                };
                let output = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::Atom(component.into())) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "file_name_extension/3" => {
                let file_value = self.get_reg_raw("A3")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                if let Value::Atom(file) = file_value {
                    let basename_start = file.rfind("/")
                        .map(|index| index + 1)
                        .unwrap_or(0);
                    let extension_dot = file[basename_start..]
                        .rfind(".")
                        .map(|index| basename_start + index)
                        .filter(|index| *index > basename_start);
                    let (base, extension) = match extension_dot {
                        Some(index) => (
                            file[..index].to_string(),
                            file[index + 1..].to_string(),
                        ),
                        None => (file.as_str().to_string(), String::new()),
                    };
                    let base_output = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                    let extension_output = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                    let mark = self.trail.len();
                    if !self.unify(&base_output, &Value::Atom(base.into())) {
                        self.unwind_trail_to(mark);
                        return false;
                    }
                    if self.unify(&extension_output, &Value::Atom(extension.into())) {
                        self.pc += 1; true
                    } else {
                        self.unwind_trail_to(mark);
                        false
                    }
                } else {
                    let base = match self.builtin_path_arg("A1") {
                        Some(base) => base,
                        None => return false,
                    };
                    let extension = match self.builtin_path_arg("A2") {
                        Some(extension) => extension,
                        None => return false,
                    };
                    let file = if extension.is_empty() {
                        base
                    } else {
                        format!("{}.{}", base, extension)
                    };
                    let output = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                    let mark = self.trail.len();
                    if self.unify(&output, &Value::Atom(file.into())) {
                        self.pc += 1; true
                    } else {
                        self.unwind_trail_to(mark);
                        false
                    }
                }
            }
            "is_absolute_file_name/1" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                if path.starts_with("/") { self.pc += 1; true } else { false }
            }
            "path_join/3" => {
                let base = match self.builtin_path_arg("A1") {
                    Some(base) => base,
                    None => return false,
                };
                let relative = match self.builtin_path_arg("A2") {
                    Some(relative) => relative,
                    None => return false,
                };
                let full = if relative.starts_with("/") || base.is_empty() {
                    relative
                } else if relative.is_empty() {
                    base
                } else if base.ends_with("/") {
                    format!("{}{}", base, relative)
                } else {
                    format!("{}/{}", base, relative)
                };
                let output = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::Atom(full.into())) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "realpath/2" | "read_link/2" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let resolved = if op == "realpath/2" {
                    std::fs::canonicalize(path)
                } else {
                    std::fs::read_link(path)
                };
                let resolved = match resolved
                    .ok()
                    .and_then(|path| path.into_os_string().into_string().ok()) {
                    Some(path) => path,
                    None => return false,
                };
                let output = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::Atom(resolved.into())) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "same_file/2" => {
                let first = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let second = match self.builtin_path_arg("A2") {
                    Some(path) => path,
                    None => return false,
                };
                let same = {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt;
                        match (std::fs::metadata(first), std::fs::metadata(second)) {
                            (Ok(a), Ok(b)) => a.dev() == b.dev() && a.ino() == b.ino(),
                            _ => false,
                        }
                    }
                    #[cfg(not(unix))]
                    {
                        match (std::fs::canonicalize(first), std::fs::canonicalize(second)) {
                            (Ok(a), Ok(b)) => a == b,
                            _ => false,
                        }
                    }
                };
                if same { self.pc += 1; true } else { false }
            }
            "make_directory/1" | "delete_file/1" | "delete_directory/1" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let result = match op {
                    "make_directory/1" => std::fs::create_dir(path),
                    "delete_file/1" => std::fs::remove_file(path),
                    _ => std::fs::remove_dir(path),
                };
                if result.is_ok() { self.pc += 1; true } else { false }
            }
            "copy_file/2" | "rename_file/2" => {
                let source = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let destination = match self.builtin_path_arg("A2") {
                    Some(path) => path,
                    None => return false,
                };
                let result = if op == "copy_file/2" {
                    std::fs::copy(source, destination).map(|_| ())
                } else {
                    std::fs::rename(source, destination)
                };
                if result.is_ok() { self.pc += 1; true } else { false }
            }
            "read_file_to_atom/2" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let content = match std::fs::read_to_string(path) {
                    Ok(content) => content,
                    Err(_) => return false,
                };
                let output = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::Atom(content.into())) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "write_atom_to_file/2" | "append_atom_to_file/2" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let content = match self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(content)) => content,
                    _ => return false,
                };
                let result = if op == "write_atom_to_file/2" {
                    std::fs::write(path, content.as_bytes())
                } else {
                    std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(path)
                        .and_then(|mut file| {
                            std::io::Write::write_all(&mut file, content.as_bytes())
                        })
                };
                if result.is_ok() { self.pc += 1; true } else { false }
            }
            "symlink/2" | "link/2" => {
                let source = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let destination = match self.builtin_path_arg("A2") {
                    Some(path) => path,
                    None => return false,
                };
                let success = if op == "link/2" {
                    std::fs::hard_link(source, destination).is_ok()
                } else {
                    #[cfg(unix)]
                    {
                        std::os::unix::fs::symlink(source, destination).is_ok()
                    }
                    #[cfg(windows)]
                    {
                        let result = if std::path::Path::new(&source).is_dir() {
                            std::os::windows::fs::symlink_dir(source, destination)
                        } else {
                            std::os::windows::fs::symlink_file(source, destination)
                        };
                        result.is_ok()
                    }
                    #[cfg(not(any(unix, windows)))]
                    {
                        false
                    }
                };
                if success { self.pc += 1; true } else { false }
            }
            "truncate/2" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let length = match self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Integer(length)) if length >= 0 => {
                        match u64::try_from(length) {
                            Ok(length) => length,
                            Err(_) => return false,
                        }
                    }
                    _ => return false,
                };
                let result = std::fs::OpenOptions::new()
                    .write(true)
                    .open(path)
                    .and_then(|file| file.set_len(length));
                if result.is_ok() { self.pc += 1; true } else { false }
            }
            "exists_file/1" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                match std::fs::metadata(path) {
                    Ok(metadata) if metadata.is_file() => { self.pc += 1; true }
                    _ => false,
                }
            }
            "exists_directory/1" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                match std::fs::metadata(path) {
                    Ok(metadata) if metadata.is_dir() => { self.pc += 1; true }
                    _ => false,
                }
            }
            "directory_files/2" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let entries = match std::fs::read_dir(path) {
                    Ok(entries) => entries,
                    Err(_) => return false,
                };
                let mut names = Vec::new();
                for entry in entries {
                    let entry = match entry {
                        Ok(entry) => entry,
                        Err(_) => return false,
                    };
                    let name = match entry.file_name().into_string() {
                        Ok(name) => name,
                        Err(_) => return false,
                    };
                    names.push(name);
                }
                names.sort_unstable();
                let mut files = Vec::with_capacity(names.len() + 2);
                files.push(Value::Atom(".".to_string().into()));
                files.push(Value::Atom("..".to_string().into()));
                files.extend(names.into_iter().map(Value::atom));

                let output = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::list(files)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "size_file/2" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let size = match std::fs::metadata(path)
                    .ok()
                    .and_then(|metadata| i64::try_from(metadata.len()).ok()) {
                    Some(size) => size,
                    None => return false,
                };
                let output = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::Integer(size)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "time_file/2" => {
                let path = match self.builtin_path_arg("A1") {
                    Some(path) => path,
                    None => return false,
                };
                let modified = match std::fs::metadata(path)
                    .and_then(|metadata| metadata.modified()) {
                    Ok(modified) => modified,
                    Err(_) => return false,
                };
                let seconds = match modified.duration_since(std::time::UNIX_EPOCH) {
                    Ok(duration) => duration.as_secs_f64(),
                    Err(error) => -error.duration().as_secs_f64(),
                };
                let output = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::Float(seconds)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "get_time/1" => {
                let now = std::time::SystemTime::now();
                let seconds = match now.duration_since(std::time::UNIX_EPOCH) {
                    Ok(duration) => duration.as_secs_f64(),
                    Err(error) => -error.duration().as_secs_f64(),
                };
                let output = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::Float(seconds)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "getenv/2" => {
                let name = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(name)) => name,
                    _ => return false,
                };
                let value = match std::env::var(name.as_str()) {
                    Ok(value) => value,
                    Err(_) => return false,
                };
                let output = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::Atom(value.into())) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "setenv/2" => {
                let name = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(name)) => name,
                    _ => return false,
                };
                let value = match self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(value)) => value,
                    _ => return false,
                };
                if name.is_empty()
                    || name.contains("=")
                    || name.as_bytes().contains(&0)
                    || value.as_bytes().contains(&0) {
                    return false;
                }
                std::env::set_var(name.as_str(), value.as_str());
                self.pc += 1; true
            }
            "unsetenv/1" => {
                let name = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(name)) => name,
                    _ => return false,
                };
                if name.is_empty()
                    || name.contains("=")
                    || name.as_bytes().contains(&0) {
                    return false;
                }
                std::env::remove_var(name.as_str());
                self.pc += 1; true
            }
            "getpid/1" => {
                let pid = Value::Integer(i64::from(std::process::id()));
                let output = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &pid) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "nl/0" => { println!(); self.pc += 1; true }
',
    Suffix = '
            _ => false,
        }
    }',
    atomic_list_concat(
        [Prefix, ProcessHelpers, MetricsHelpers, OsErrorHelpers, ResourceHelpers,
         TimeHelpers, RandomHelpers, PermissionHelpers, OsUtilityHelpers,
         ProcessContextHelpers, StreamHelpers,
         Dispatcher, ProcessArms, MetricsArms, OsErrorArms, ResourceArms,
         TimeArms, RandomArms, PermissionArms, OsUtilityArms,
         ProcessContextArms, StreamArms, Suffix], Code).

compile_execute_type_builtin_to_rust(Code) :-
    Code = '    fn execute_type_builtin(&mut self, op: &str, _arity: usize) -> bool {
        if !matches!(op,
            "atom/1" | "integer/1" | "float/1" | "number/1" |
            "atomic/1" | "compound/1" | "var/1" | "nonvar/1" | "is_list/1") {
            return false;
        }
        let raw = match self.get_reg_raw("A1") {
            Some(value) => value,
            None => return false,
        };
        let value = self.deref_heap(&self.deref_var(&raw));
        let ok = match op {
            "atom/1" => matches!(value, Value::Atom(_)),
            "integer/1" => matches!(value, Value::Integer(_)),
            "float/1" => matches!(value, Value::Float(_)),
            "number/1" => value.is_number(),
            "atomic/1" => {
                matches!(&value,
                    Value::Atom(_) | Value::Integer(_) | Value::Float(_) | Value::Bool(_))
                    || matches!(&value, Value::List(items) if items.is_empty())
            }
            "compound/1" => {
                value.is_compound()
                    || matches!(&value, Value::List(items) if !items.is_empty())
            }
            "var/1" => value.is_unbound(),
            "nonvar/1" => !value.is_unbound(),
            "is_list/1" => value.is_list(),
            _ => unreachable!(),
        };
        if ok { self.pc += 1; true } else { false }
    }'.

compile_execute_term_builtin_to_rust(Code) :-
    Code = '    fn execute_term_builtin(&mut self, op: &str, _arity: usize) -> bool {
        match op {
            "member/2" => {
                if let (Some(val1), Some(val2)) = (self.get_reg_raw("A1"), self.get_reg_raw("A2")) {
                    if let Value::List(items) = self.deref_heap(&val2) {
                        if items.is_empty() { return false; }
                        
                        // Push choice point for the rest of the list
                        if items.len() > 1 {
                            self.choice_points.push(ChoicePoint {
                                next_pc: self.pc,
                                saved_args: self.save_regs(),
                                stack: self.stack.clone(),
                                cp: self.cp,
                                trail_len: self.trail.len(),
                                heap_len: self.heap.len(),
                                builtin_state: Some(BuiltinState {
                                    suspended: None,
                                    name: "member/2".to_string(),
                                    args: vec![val1.clone(), val2.clone()],
                                    data: vec![Value::Integer(1)],
                                }),
                                cut_barrier: self.cut_barrier,
                                levels: Vec::new(),
                            });
                        }

                        // Try first element
                        if self.unify(&val1, &items[0]) {
                            self.pc += 1; true
                        } else { false }
                    } else { false }
                } else { false }
            }
            "length/2" => {
                let list_raw = match self.get_reg_raw("A1") {
                    Some(value) => value,
                    None => return false,
                };
                let length_raw = match self.get_reg_raw("A2") {
                    Some(value) => value,
                    None => return false,
                };
                let list = self.deref_heap(&self.deref_var(&list_raw));
                let length = self.deref_heap(&self.deref_var(&length_raw));
                let measured_length = match &list {
                    Value::List(items) => Some(items.len()),
                    Value::Atom(name) if name == "[]" => Some(0),
                    _ => None,
                };

                if let Some(count) = measured_length {
                    let length_value = Value::Integer(count as i64);
                    let mark = self.trail.len();
                    if self.unify(&length_raw, &length_value) {
                        self.pc += 1; true
                    } else {
                        self.unwind_trail_to(mark);
                        false
                    }
                } else if list.is_unbound() {
                    let count = match length {
                        Value::Integer(n) if n >= 0 => match usize::try_from(n) {
                            Ok(count) => count,
                            Err(_) => return false,
                        },
                        _ => return false,
                    };
                    let mut items = Vec::new();
                    if items.try_reserve_exact(count).is_err() { return false; }
                    for _ in 0..count {
                        self.var_counter += 1;
                        items.push(Value::Unbound(format!("_L{}", self.var_counter).into()));
                    }
                    let mark = self.trail.len();
                    if self.unify(&list_raw, &Value::list(items)) {
                        self.pc += 1; true
                    } else {
                        self.unwind_trail_to(mark);
                        false
                    }
                } else {
                    false
                }
            }
            "append/3" => {
                let a1 = match self.get_reg_raw("A1") {
                    Some(value) => value,
                    None => return false,
                };
                let a2 = match self.get_reg_raw("A2") {
                    Some(value) => value,
                    None => return false,
                };
                let a3 = match self.get_reg_raw("A3") {
                    Some(value) => value,
                    None => return false,
                };
                let left = self.value_as_list(&a1);
                let right = self.value_as_list(&a2);
                if let (Some(left), Some(right)) = (&left, &right) {
                    let mut appended = left.clone();
                    appended.extend(right.iter().cloned());
                    let mark = self.trail.len();
                    if self.unify(&a3, &Value::list(appended)) {
                        self.pc += 1; true
                    } else {
                        self.unwind_trail_to(mark);
                        false
                    }
                } else {
                    let whole = match self.value_as_list(&a3) {
                        Some(items) => items,
                        None => return false,
                    };
                    if let Some(left) = left {
                        if whole.starts_with(&left) {
                            let suffix = Value::list(whole[left.len()..].to_vec());
                            let mark = self.trail.len();
                            if self.unify(&a2, &suffix) {
                                self.pc += 1; true
                            } else {
                                self.unwind_trail_to(mark);
                                false
                            }
                        } else {
                            false
                        }
                    } else if let Some(right) = right {
                        if whole.ends_with(&right) {
                            let prefix = Value::list(whole[..whole.len() - right.len()].to_vec());
                            let mark = self.trail.len();
                            if self.unify(&a1, &prefix) {
                                self.pc += 1; true
                            } else {
                                self.unwind_trail_to(mark);
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
            }
            "functor/3" => {
                let term_raw = match self.get_reg_raw("A1") {
                    Some(value) => value,
                    None => return false,
                };
                let name_raw = match self.get_reg_raw("A2") {
                    Some(value) => value,
                    None => return false,
                };
                let arity_raw = match self.get_reg_raw("A3") {
                    Some(value) => value,
                    None => return false,
                };
                let term = self.deref_heap(&self.deref_var(&term_raw));
                match term {
                    Value::Unbound(_) => {
                        let name = self.deref_heap(&self.deref_var(&name_raw));
                        let arity = match self.deref_heap(&self.deref_var(&arity_raw)) {
                            Value::Integer(arity) if arity >= 0 => match usize::try_from(arity) {
                                Ok(arity) => arity,
                                Err(_) => return false,
                            },
                            _ => return false,
                        };
                        let built = if arity == 0 {
                            let is_atomic = match &name {
                                Value::Atom(_) | Value::Integer(_) | Value::Float(_) | Value::Bool(_) => true,
                                Value::List(items) => items.is_empty(),
                                _ => false,
                            };
                            if is_atomic {
                                name
                            } else {
                                return false;
                            }
                        } else if let Value::Atom(functor) = name {
                            let mut args = Vec::new();
                            if args.try_reserve_exact(arity).is_err() { return false; }
                            for _ in 0..arity {
                                self.var_counter += 1;
                                args.push(Value::Unbound(format!("_F{}", self.var_counter).into()));
                            }
                            Value::strv(functor, args)
                        } else {
                            return false;
                        };
                        let mark = self.trail.len();
                        if self.unify(&term_raw, &built) {
                            self.pc += 1; true
                        } else {
                            self.unwind_trail_to(mark);
                            false
                        }
                    }
                    term => {
                        let (name, arity): (Value, i64) = match &term {
                            Value::Str(functor, args) => (Value::Atom(functor.clone().into()), args.len() as i64),
                            Value::List(items) if items.is_empty() =>
                                (Value::Atom("[]".to_string().into()), 0),
                            Value::List(_) => (Value::Atom(".".to_string().into()), 2),
                            Value::Atom(name) => (Value::Atom(name.clone().into()), 0),
                            Value::Integer(_) | Value::Float(_) | Value::Bool(_) =>
                                (term.clone(), 0),
                            _ => return false,
                        };
                        let mark = self.trail.len();
                        if self.unify(&name_raw, &name)
                            && self.unify(&arity_raw, &Value::Integer(arity))
                        {
                            self.pc += 1; true
                        } else {
                            self.unwind_trail_to(mark);
                            false
                        }
                    }
                }
            }
            "arg/3" => {
                let index_raw = match self.get_reg_raw("A1") {
                    Some(value) => value,
                    None => return false,
                };
                let term_raw = match self.get_reg_raw("A2") {
                    Some(value) => value,
                    None => return false,
                };
                let output_raw = match self.get_reg_raw("A3") {
                    Some(value) => value,
                    None => return false,
                };
                let index = self.deref_heap(&self.deref_var(&index_raw));
                let term = self.deref_heap(&self.deref_var(&term_raw));
                match (index, term) {
                    (Value::Integer(n), term) if n >= 1 => {
                        let idx = match usize::try_from(n - 1) {
                            Ok(idx) => idx,
                            Err(_) => return false,
                        };
                        let arg = match &term {
                            Value::Str(_, args) => args.get(idx).cloned(),
                            Value::List(items) if n == 1 && !items.is_empty() =>
                                Some(items[0].clone()),
                            Value::List(items) if n == 2 && !items.is_empty() =>
                                Some(Value::list(items[1..].to_vec())),
                            _ => None,
                        };
                        match arg {
                            Some(a) => {
                                let mark = self.trail.len();
                                if self.unify(&output_raw, &a) {
                                    self.pc += 1; true
                                } else {
                                    self.unwind_trail_to(mark);
                                    false
                                }
                            }
                            None => false,
                        }
                    }
                    _ => false,
                }
            }
            "=../2" => {
                let term_raw = match self.get_reg_raw("A1") {
                    Some(value) => value,
                    None => return false,
                };
                let list_raw = match self.get_reg_raw("A2") {
                    Some(value) => value,
                    None => return false,
                };
                let term = self.deref_heap(&self.deref_var(&term_raw));
                match term {
                    Value::Unbound(_) => {
                        // Compose mode: build T from a nonempty proper list.
                        let items = match self.value_as_list(&list_raw) {
                            Some(items) if !items.is_empty() => items,
                            _ => return false,
                        };
                        let head = self.deref_heap(&self.deref_var(&items[0]));
                        let built = if items.len() == 1 {
                            match head {
                                Value::Atom(_) | Value::Integer(_) | Value::Float(_) | Value::Bool(_) => head,
                                Value::List(ref values) if values.is_empty() => head,
                                _ => return false,
                            }
                        } else if let Value::Atom(fname) = head {
                            Value::strv(fname, items[1..].to_vec())
                        } else {
                            return false;
                        };
                        let mark = self.trail.len();
                        if self.unify(&term_raw, &built) {
                            self.pc += 1; true
                        } else {
                            self.unwind_trail_to(mark);
                            false
                        }
                    }
                    t => {
                        // Decompose mode: build list from T.
                        let list = match &t {
                            Value::Str(f, args) => {
                                let mut items = vec![Value::Atom(f.clone().into())];
                                items.extend(args.iter().cloned());
                                Value::list(items)
                            }
                            Value::Atom(_) | Value::Integer(_)
                            | Value::Float(_) | Value::Bool(_) => {
                                Value::list(vec![t.clone()])
                            }
                            Value::List(items) if items.is_empty() => {
                                Value::list(vec![Value::Atom("[]".to_string().into())])
                            }
                            Value::List(items) => Value::list(vec![
                                Value::Atom(".".to_string().into()),
                                items[0].clone(),
                                Value::list(items[1..].to_vec()),
                            ]),
                            _ => return false,
                        };
                        let mark = self.trail.len();
                        if self.unify(&list_raw, &list) {
                            self.pc += 1; true
                        } else {
                            self.unwind_trail_to(mark);
                            false
                        }
                    }
                }
            }
            "copy_term/2" => {
                let term_raw = match self.get_reg_raw("A1") {
                    Some(value) => value,
                    None => return false,
                };
                let output_raw = match self.get_reg_raw("A2") {
                    Some(value) => value,
                    None => return false,
                };
                let term = self.deref_heap(&self.deref_var(&term_raw));
                // Sharing is preserved via a var_map from source
                // variable name to the single fresh name used for
                // ALL occurrences of that source variable. The
                // counter is bumped once per distinct source var.
                let mut var_map: std::collections::HashMap<String, String>
                    = std::collections::HashMap::new();
                let copy = Self::copy_term_walk(
                    &mut self.var_counter, &mut var_map, &term);
                let mark = self.trail.len();
                if self.unify(&output_raw, &copy) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "reverse/2" => { self.execute_reverse_builtin() }
            "atom_codes/2" | "string_codes/2" => { self.execute_atom_codes_builtin() }
            "number_codes/2" => { self.execute_number_codes_builtin() }
            "number_chars/2" => { self.execute_number_chars_builtin() }
            "atom_to_term/3" => { self.execute_atom_to_term_builtin() }
            "term_to_atom/2" => { self.execute_term_to_atom_builtin() }
            "read_term_from_atom/2" => { self.execute_read_term_from_atom_builtin(2) }
            "read_term_from_atom/3" => { self.execute_read_term_from_atom_builtin(3) }
            "read_term/2" => {
                let options = self.get_reg_raw("A2");
                self.execute_read_term_builtin(options.as_ref())
            }
            "read/1" | "read_term/1" => { self.execute_read_term_builtin(None) }
            "assert/1" => { self.execute_assert_builtin("assert/1") }
            "assertz/1" | "asserta/1" => { self.execute_assert_builtin(op) }
            "retractall/1" => { self.execute_retractall_builtin() }
            "predicate_property/2" => { self.execute_predicate_property_builtin() }
            "term_variables/2" => {
                let term = match self.get_reg_raw("A1") {
                    Some(value) => value,
                    None => return false,
                };
                let output = match self.get_reg_raw("A2") {
                    Some(value) => value,
                    None => return false,
                };
                let variables = self.variables_from_term(&term);
                let mark = self.trail.len();
                if self.unify(&output, &variables) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "numbervars/3" => {
                let term = match self.get_reg_raw("A1") {
                    Some(value) => value,
                    None => return false,
                };
                let start_raw = match self.get_reg_raw("A2") {
                    Some(value) => value,
                    None => return false,
                };
                let output = match self.get_reg_raw("A3") {
                    Some(value) => value,
                    None => return false,
                };
                let start = match self.deref_heap(&self.deref_var(&start_raw)) {
                    Value::Integer(n) => n,
                    _ => return false,
                };
                let variables = match self.variables_from_term(&term) {
                    Value::List(items) => items,
                    _ => return false,
                };
                let mark = self.trail.len();
                let mut next_number = start;
                for variable in variables.iter() {
                    let following = match next_number.checked_add(1) {
                        Some(n) => n,
                        None => { self.unwind_trail_to(mark); return false; }
                    };
                    let numbered = Value::strv(
                        "$VAR/1".to_string(),
                        vec![Value::Integer(next_number)],
                    );
                    if !self.unify(variable, &numbered) {
                        self.unwind_trail_to(mark);
                        return false;
                    }
                    next_number = following;
                }
                if self.unify(&output, &Value::Integer(next_number)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "=@=/2" | "\\\\=@=/2" => {
                let left_raw = match self.get_reg_raw("A1") {
                    Some(value) => value,
                    None => return false,
                };
                let right_raw = match self.get_reg_raw("A2") {
                    Some(value) => value,
                    None => return false,
                };
                let left = self.deref_heap(&self.deref_var(&left_raw));
                let right = self.deref_heap(&self.deref_var(&right_raw));
                let mut left_vars = std::collections::HashMap::new();
                let mut right_vars = std::collections::HashMap::new();
                let equivalent = Self::variant_terms(
                    &left,
                    &right,
                    &mut left_vars,
                    &mut right_vars,
                );
                let succeeds = if op == "=@=/2" { equivalent } else { !equivalent };
                if succeeds { self.pc += 1; true } else { false }
            }
            "unifiable/3" => {
                let left = match self.get_reg_raw("A1") {
                    Some(value) => value,
                    None => return false,
                };
                let right = match self.get_reg_raw("A2") {
                    Some(value) => value,
                    None => return false,
                };
                let output = match self.get_reg_raw("A3") {
                    Some(value) => value,
                    None => return false,
                };
                let mark = self.trail.len();
                if !self.unify(&left, &right) {
                    self.unwind_trail_to(mark);
                    return false;
                }
                // Keep raw values so alias substitutions remain X=Y after
                // the trial bindings are unwound.
                let pairs: Vec<Value> = self.trail[mark..].iter()
                    .filter_map(|entry| {
                        let name = entry.binding_name()?;
                        let bound = self.bindings.get(name)?.clone();
                        Some(Value::strv(
                            "=/2".to_string(),
                            vec![Value::Unbound(name.to_string().into()), bound],
                        ))
                })
                    .collect();
                self.unwind_trail_to(mark);
                if self.unify(&output, &Value::list(pairs)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            _ => false,
        }
    }

    /// Recursive walker for copy_term/2. Preserves variable sharing
    /// by mapping each source variable name to exactly one fresh
    /// destination variable name via var_map. Non-var values are
    /// rebuilt structurally; atomic values clone as-is.
    fn copy_term_walk(
        counter: &mut usize,
        var_map: &mut std::collections::HashMap<String, String>,
        v: &Value,
    ) -> Value {
        match v {
            Value::Unbound(name) => {
                if let Some(new_name) = var_map.get(name.as_str()) {
                    Value::Unbound(new_name.clone().into())
                } else {
                    *counter += 1;
                    let new_name = format!("_C{}", counter);
                    var_map.insert(name.as_str().to_string(), new_name.clone());
                    Value::Unbound(new_name.into())
                }
            }
            Value::Str(f, args) => {
                let new_args: Vec<Value> = args.iter()
                    .map(|a| Self::copy_term_walk(counter, var_map, a))
                    .collect();
                Value::strv(f.clone(), new_args)
            }
            Value::List(items) => {
                let new_items: Vec<Value> = items.iter()
                    .map(|i| Self::copy_term_walk(counter, var_map, i))
                    .collect();
                Value::list(new_items)
            }
            _ => v.clone(),
        }
    }

    /// findall/3 answer copy: rebuilds a resolved term with fresh
    /// variables, mapping repeats within the answer to the same new
    /// variable. Names ("_FA<n>", a prefix no other allocator uses)
    /// come from a process-wide counter (`crate::cell::FINDALL_VAR_SEQ`,
    /// shared with the cell machine''s EndAggregate) that
    /// backtracking and clause snapshots never rewind (var_counter is
    /// rewound), so a stored answer can never share a name with a
    /// variable created later. Storing the live term used to let two
    /// answers share their template variables.
    fn findall_copy_walk(
        var_map: &mut std::collections::HashMap<String, String>,
        v: &Value,
    ) -> Value {
        match v {
            Value::Unbound(name) => {
                if let Some(new_name) = var_map.get(name.as_str()) {
                    Value::Unbound(new_name.clone().into())
                } else {
                    let n = crate::cell::FINDALL_VAR_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    // "_FA" is reserved for findall answers: functor/3
                    // already names its fresh arguments "_F<n>" from
                    // var_counter, and equal names are the same variable.
                    let new_name = format!("_FA{}", n);
                    var_map.insert(name.as_str().to_string(), new_name.clone());
                    Value::Unbound(new_name.into())
                }
            }
            Value::Str(f, args) => {
                let new_args: Vec<Value> = args.iter()
                    .map(|a| Self::findall_copy_walk(var_map, a))
                    .collect();
                Value::strv(f.clone(), new_args)
            }
            Value::List(items) => {
                let new_items: Vec<Value> = items.iter()
                    .map(|i| Self::findall_copy_walk(var_map, i))
                    .collect();
                Value::list(new_items)
            }
            _ => v.clone(),
        }
    }

    fn variant_terms(
        left: &Value,
        right: &Value,
        left_vars: &mut std::collections::HashMap<String, String>,
        right_vars: &mut std::collections::HashMap<String, String>,
    ) -> bool {
        match (left, right) {
            (Value::Unbound(a), Value::Unbound(b)) => {
                if let Some(mapped) = left_vars.get(a.as_str()) {
                    return mapped.as_str() == b.as_str()
                        && right_vars.get(b.as_str()).map(|s| s.as_str()) == Some(a.as_str());
                }
                if right_vars.contains_key(b.as_str()) { return false; }
                left_vars.insert(a.as_str().to_string(), b.as_str().to_string());
                right_vars.insert(b.as_str().to_string(), a.as_str().to_string());
                true
            }
            (Value::Atom(a), Value::Atom(b)) => a == b,
            (Value::Integer(a), Value::Integer(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => same_float(*a, *b),
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::List(items), Value::Atom(atom))
            | (Value::Atom(atom), Value::List(items))
                if items.is_empty() && atom == "[]" => true,
            (Value::Str(f1, args1), Value::Str(f2, args2)) => {
                if f1 != f2 || args1.len() != args2.len() { return false; }
                for (a, b) in args1.iter().zip(args2.iter()) {
                    if !Self::variant_terms(a, b, left_vars, right_vars) {
                        return false;
                    }
                }
                true
            }
            (Value::List(items1), Value::List(items2)) => {
                if items1.len() != items2.len() { return false; }
                for (a, b) in items1.iter().zip(items2.iter()) {
                    if !Self::variant_terms(a, b, left_vars, right_vars) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn execute_reverse_builtin(&mut self) -> bool {
        let src = match self.get_reg_raw("A1") {
            Some(value) => value,
            None => return false,
        };
        let dst = match self.get_reg_raw("A2") {
            Some(value) => value,
            None => return false,
        };
        match self.value_as_list(&src) {
            Some(mut items) => {
                items.reverse();
                let mark = self.trail.len();
                if self.unify(&dst, &Value::list(items)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            None => false,
        }
    }

    fn execute_atom_codes_builtin(&mut self) -> bool {
        let atom_raw = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
        let codes_raw = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
        let atom = self.deref_heap(&self.deref_var(&atom_raw));
        let codes = self.deref_heap(&self.deref_var(&codes_raw));
        match (atom, codes) {
            (Value::Atom(text), _) => {
                let list = Self::string_to_codes_value(&text);
                if self.unify(&codes_raw, &list) { self.pc += 1; true }
                else { false }
            }
            (Value::Unbound(_), Value::List(items)) => {
                match self.code_list_to_string(&items) {
                    Some(text) => {
                        if self.unify(&atom_raw, &Value::Atom(text.into())) { self.pc += 1; true }
                        else { false }
                    }
                    None => false,
                }
            }
            _ => false,
        }
    }

    fn execute_number_codes_builtin(&mut self) -> bool {
        let num_raw = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
        let codes_raw = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
        let num = self.deref_heap(&self.deref_var(&num_raw));
        let codes = self.deref_heap(&self.deref_var(&codes_raw));
        match (num, codes) {
            (Value::Integer(n), _) => {
                let list = Self::string_to_codes_value(&n.to_string());
                if self.unify(&codes_raw, &list) { self.pc += 1; true }
                else { false }
            }
            (Value::Float(f), _) => {
                let list = Self::string_to_codes_value(&f.to_string());
                if self.unify(&codes_raw, &list) { self.pc += 1; true }
                else { false }
            }
            (Value::Unbound(_), Value::List(items)) => {
                match self.code_list_to_string(&items) {
                    Some(text) => {
                        let parsed = if let Ok(n) = text.parse::<i64>() {
                            Some(Value::Integer(n))
                        } else if let Ok(f) = text.parse::<f64>() {
                            Some(Value::Float(f))
                        } else {
                            None
                        };
                        match parsed {
                            Some(v) => {
                                if self.unify(&num_raw, &v) { self.pc += 1; true }
                                else { false }
                            }
                            None => false,
                        }
                    }
                    None => false,
                }
            }
            _ => false,
        }
    }

    fn execute_number_chars_builtin(&mut self) -> bool {
        let num_raw = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
        let chars_raw = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
        let num = self.deref_heap(&self.deref_var(&num_raw));
        let chars = self.deref_heap(&self.deref_var(&chars_raw));
        match (num, chars) {
            (Value::Integer(n), _) => {
                let list = Value::list(
                    n.to_string()
                        .chars()
                        .map(|ch| Value::Atom(ch.to_string().into()))
                        .collect(),
                );
                if self.unify(&chars_raw, &list) { self.pc += 1; true }
                else { false }
            }
            (Value::Float(f), _) => {
                let list = Value::list(
                    f.to_string()
                        .chars()
                        .map(|ch| Value::Atom(ch.to_string().into()))
                        .collect(),
                );
                if self.unify(&chars_raw, &list) { self.pc += 1; true }
                else { false }
            }
            (Value::Unbound(_), Value::List(items)) => {
                let mut text = String::new();
                for item in items.iter() {
                    match self.deref_heap(&self.deref_var(item)) {
                        Value::Atom(atom) if atom.chars().count() == 1 => {
                            text.push(atom.chars().next().unwrap());
                        }
                        _ => return false,
                    }
                }
                let parsed = if let Ok(n) = text.parse::<i64>() {
                    Some(Value::Integer(n))
                } else if let Ok(f) = text.parse::<f64>() {
                    Some(Value::Float(f))
                } else {
                    None
                };
                match parsed {
                    Some(value) => {
                        if self.unify(&num_raw, &value) { self.pc += 1; true }
                        else { false }
                    }
                    None => false,
                }
            }
            _ => false,
        }
    }

    fn execute_atom_to_term_builtin(&mut self) -> bool {
        let atom = self.get_reg_raw("A1")
            .map(|value| self.deref_heap(&self.deref_var(&value)));
        let bindings = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
        let options = Value::list(vec![Value::strv(
            "variable_names".to_string(),
            vec![bindings],
        )]);
        match atom {
            Some(Value::Atom(text)) => {
                if self.bind_compiled_parse_atom_with_options(&text, "A2", Some(&options)) {
                    self.pc += 1;
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn execute_term_to_atom_builtin(&mut self) -> bool {
        let term_raw = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
        let atom_raw = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
        let term = self.deref_heap(&self.deref_var(&term_raw));
        if matches!(term, Value::Unbound(_)) {
            let atom = self.deref_heap(&self.deref_var(&atom_raw));
            match atom {
                Value::Atom(text) => {
                    if self.bind_compiled_parse_atom(&text, "A1") { self.pc += 1; true }
                    else { false }
                }
                _ => false,
            }
        } else {
            let rendered = self.term_to_atom_text(&term);
            if self.unify(&atom_raw, &Value::Atom(rendered.into())) { self.pc += 1; true }
            else { false }
        }
    }

    fn execute_read_term_from_atom_builtin(&mut self, arity: usize) -> bool {
        let atom = self.get_reg_raw("A1")
            .map(|v| self.deref_heap(&self.deref_var(&v)));
        let options = if arity == 3 { self.get_reg_raw("A3") } else { None };
        match atom {
            Some(Value::Atom(text)) => {
                if self.bind_compiled_parse_atom_with_options(&text, "A2", options.as_ref()) {
                    self.pc += 1; true
                }
                else { false }
            }
            _ => false,
        }
    }

    fn bind_compiled_parse_atom(&mut self, atom_text: &str, target_reg: &str) -> bool {
        self.bind_compiled_parse_atom_with_options(atom_text, target_reg, None)
    }

    fn bind_compiled_parse_atom_with_options(
        &mut self,
        atom_text: &str,
        target_reg: &str,
        options: Option<&Value>,
    ) -> bool {
        let atom_text = Self::strip_term_comments(atom_text);
        let variable_names = options
            .and_then(|value| self.read_term_option_arg(value, "variable_names"));
        let variables = options
            .and_then(|value| self.read_term_option_arg(value, "variables"));
        let singletons = options
            .and_then(|value| self.read_term_option_arg(value, "singletons"));
        let syntax_errors_error = options
            .and_then(|value| self.read_term_option_atom(value, "syntax_errors"))
            .as_deref() == Some("error");
        let wants_env = variable_names.is_some() || variables.is_some() || singletons.is_some();
        let parser_entry = if wants_env {
            "parse_term_from_atom/4"
        } else {
            "parse_term_from_atom/3"
        };
        if !self.labels.contains_key("canonical_op_table/1") ||
           !self.labels.contains_key(parser_entry) {
            if syntax_errors_error {
                return self.raise_read_syntax_error();
            }
            return false;
        }
        let mut parser = WamState::new_shared(Arc::clone(&self.code), self.labels.clone());

        let ops_var = Value::Unbound("_RP_ops".to_string().into());
        parser.set_reg_str("A1", ops_var.clone());
        if !parser.run_named_label("canonical_op_table/1") {
            if syntax_errors_error {
                return self.raise_read_syntax_error();
            }
            return false;
        }
        let ops = parser.deref_heap(&parser.deref_var(&ops_var));

        parser.reset_query();
        let parsed_var = Value::Unbound("_RP_term".to_string().into());
        parser.set_reg_str("A1", Value::Atom(atom_text.into()));
        parser.set_reg_str("A2", ops);
        parser.set_reg_str("A3", parsed_var.clone());
        let var_env = Value::Unbound("_RP_env".to_string().into());
        if wants_env {
            parser.set_reg_str("A4", var_env.clone());
        }
        if !parser.run_named_label(parser_entry) {
            if syntax_errors_error {
                return self.raise_read_syntax_error();
            }
            return false;
        }

        let parsed = parser.deref_heap(&parser.deref_var(&parsed_var));
        let mut var_map: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let copied = self.copy_external_term_from(&parser, &parsed, &mut var_map);
        let target = match self.get_reg_raw(target_reg) {
            Some(target) => target,
            None => return false,
        };
        if !self.unify(&target, &copied) {
            return false;
        }
        if let Some(names_target) = variable_names {
            let names = self.copy_variable_names_from_env(&parser, &var_env, &mut var_map);
            if !self.unify(&names_target, &names) {
                return false;
            }
        }
        if let Some(variables_target) = variables {
            let variable_list = self.variables_from_term(&copied);
            if !self.unify(&variables_target, &variable_list) {
                return false;
            }
        }
        if let Some(singletons_target) = singletons {
            let singleton_list =
                self.singletons_from_term(&copied, &parser, &var_env, &mut var_map);
            if !self.unify(&singletons_target, &singleton_list) {
                return false;
            }
        }
        true
    }

    fn run_named_label(&mut self, label: &str) -> bool {
        match self.labels.get(label).copied() {
            Some(pc) => {
                self.pc = pc;
                self.cp = 0;
                self.step_count = 0;
                self.run()
            }
            None => false,
        }
    }

    fn copy_external_term_from(
        &mut self,
        source: &WamState,
        value: &Value,
        var_map: &mut std::collections::HashMap<String, String>,
    ) -> Value {
        let derefed_var = source.deref_var(value);
        let derefed = source.deref_heap(&derefed_var);
        match derefed {
            Value::Unbound(name) => {
                if let Some(new_name) = var_map.get(name.as_str()) {
                    Value::Unbound(new_name.clone().into())
                } else {
                    self.var_counter += 1;
                    let new_name = format!("_RP{}", self.var_counter);
                    var_map.insert(name.as_str().to_string(), new_name.clone());
                    Value::Unbound(new_name.into())
                }
            }
            Value::Str(f, args) => {
                let copied_args: Vec<Value> = args.iter()
                    .map(|a| self.copy_external_term_from(source, a, var_map))
                    .collect();
                Value::strv(Self::display_functor_name(&f, copied_args.len()), copied_args)
            }
            Value::List(items) => {
                let copied_items: Vec<Value> = items.iter()
                    .map(|i| self.copy_external_term_from(source, i, var_map))
                    .collect();
                Value::list(copied_items)
            }
            other => other,
        }
    }

    fn value_as_list(&self, value: &Value) -> Option<Vec<Value>> {
        let derefed = self.deref_heap(&self.deref_var(value));
        match derefed {
            Value::List(items) => Some(items.to_vec()),
            Value::Atom(s) if s == "[]" => Some(Vec::new()),
            Value::Str(f, args) if self.is_cons_functor(&f) && args.len() == 2 => {
                let mut tail = self.value_as_list(&args[1])?;
                tail.insert(0, args[0].clone());
                Some(tail)
            }
            _ => None,
        }
    }

    /// Deref a builtin argument that is meant to be a LIST, normalising the
    /// three spellings a list can arrive in (WAM_BACKEND_CONVENTIONS §1):
    /// the native `Value::List`, the ATOM `"[]"` -- which is how
    /// `put_constant []` delivers the empty list -- and a cons-functor chain
    /// (`[|]/2` / `./2`).
    ///
    /// Builtins that matched only `Value::List` silently FAILED whenever the
    /// argument was an empty list built by `put_constant`: `sort([], X)`,
    /// `keysort([], X)`, `sum_list([], N)`, `include(G, [], X)` and every
    /// other list builtin were unreachable in that (very common) case. A
    /// non-list argument is returned deref-ed and unchanged, so callers keep
    /// their existing "not a list" arms.
    fn deref_list_arg(&self, value: &Value) -> Value {
        // STRUCTURAL SHARING: when the argument ALREADY derefs to a native
        // Value::List, hand back that very list -- going through
        // value_as_list would copy the whole spine (and a builtin argument
        // is routinely the entire catalog).
        let derefed = self.deref_heap(&self.deref_var(value));
        if let Value::List(_) = derefed {
            return derefed;
        }
        match self.value_as_list(&derefed) {
            Some(items) => Value::list(items),
            None => derefed,
        }
    }

    fn pair_list_columns(
        &self,
        value: &Value,
        take_keys: bool,
        take_values: bool,
    ) -> Option<(Vec<Value>, Vec<Value>)> {
        let items = self.value_as_list(value)?;
        let mut keys = if take_keys { Vec::with_capacity(items.len()) } else { Vec::new() };
        let mut values = if take_values { Vec::with_capacity(items.len()) } else { Vec::new() };
        for item in items.iter() {
            match self.deref_heap(&self.deref_var(item)) {
                Value::Str(functor, args)
                    if args.len() == 2
                        && Self::display_functor_name(&functor, 2) == "-" => {
                    if take_keys { keys.push(args[0].clone()); }
                    if take_values { values.push(args[1].clone()); }
                }
                _ => return None,
            }
        }
        Some((keys, values))
    }

    fn string_to_codes_value(text: &str) -> Value {
        Value::list(text.chars()
            .map(|c| Value::Integer(c as i64))
            .collect())
    }

    fn code_list_to_string(&self, items: &[Value]) -> Option<String> {
        let mut out = String::new();
        for item in items {
            let derefed = self.deref_heap(&self.deref_var(item));
            match derefed {
                Value::Integer(code) if code >= 0 => {
                    out.push(char::from_u32(code as u32)?);
                }
                _ => return None,
            }
        }
        Some(out)
    }

    fn term_to_atom_text(&self, value: &Value) -> String {
        let derefed = self.deref_heap(&self.deref_var(value));
        match derefed {
            Value::Atom(s) => Self::term_atom_text(&s),
            Value::Integer(n) => n.to_string(),
            Value::Float(f) => f.to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Unbound(name) => name.as_str().to_string(),
            Value::List(items) => {
                let rendered: Vec<String> = items.iter()
                    .map(|i| self.term_to_atom_text(i))
                    .collect();
                format!("[{}]", rendered.join(", "))
            }
            Value::Str(f, args) => {
                let name = Self::display_functor_name(&f, args.len());
                let rendered: Vec<String> = args.iter()
                    .map(|a| self.term_to_atom_text(a))
                    .collect();
                format!("{}({})", Self::term_atom_text(&name), rendered.join(", "))
            }
            Value::Ref(_) => format!("{}", derefed),
            Value::Uninit => "_".to_string(),
        }
    }

    fn display_functor_name(functor: &str, arity: usize) -> String {
        let mut name = functor
            .strip_prefix("str(")
            .and_then(|s| s.strip_suffix(")"))
            .unwrap_or(functor);
        if let Some((base, ar)) = name.rsplit_once(''/'') {
            if ar.parse::<usize>().ok() == Some(arity) {
                name = base;
            }
        }
        name.to_string()
    }

    '.


compile_dynamic_db_helpers_to_rust(Code) :-
    read_template_file('templates/targets/rust_wam/dynamic_db_methods.rs.mustache', Template),
    render_template(Template, [], DbCode),
    % Bug-fix batch 1 (B3): BodyGen hand-over, aggregate_all/3, findall/3.
    read_template_file('templates/targets/rust_wam/meta_call_methods.rs.mustache', MetaTemplate),
    render_template(MetaTemplate, [], MetaCode),
    format(string(Code), "~w~n~w", [DbCode, MetaCode]).

compile_execute_foreign_predicate_to_rust(Code) :-
    Code = '    /// Execute a registered foreign predicate by name/arity.
    pub fn execute_foreign_predicate(&mut self, pred: &str, arity: usize) -> bool {
        let pred_key = if pred.contains(\'/\') && self.foreign_predicates.contains(pred) {
            pred.to_string()
        } else {
            format!("{}/{}", pred, arity)
        };
        if !self.foreign_predicates.contains(&pred_key) {
            return false;
        }
        let native_kind = match self.foreign_native_kind(&pred_key) {
            Some(kind) => kind,
            None => return false,
        };
        match native_kind {
            "category_ancestor" => {
                let cat = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(cat)) => cat,
                    _ => return false,
                };
                let root = match self.get_reg_raw("A2").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(root)) => root,
                    _ => return false,
                };
                let hops_reg = match self.get_reg_raw("A3") {
                    Some(val) => val,
                    None => return false,
                };
                let visited = match self.get_reg_raw("A4").map(|v| self.deref_var(&v)) {
                    Some(Value::List(items)) => items,
                    Some(_) => return false,
                    None => return false,
                };
                let max_depth = match self.foreign_usize_config(&pred_key, "max_depth") {
                    Some(limit) => limit,
                    None => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let cat_id = self.intern_atom(&cat);
                let root_id = self.intern_atom(&root);
                let mut visited_ids: Vec<u32> = visited.iter().filter_map(|item| {
                    match self.deref_var(item) {
                        Value::Atom(s) => Some(self.intern_atom(&s)),
                        _ => None,
                    }
                }).collect();
                let mut hops: Vec<i64> = Vec::new();
                let acc = self.resolve_edge_accessor(&edge_pred);
                self.collect_native_category_ancestor_hops(cat_id, root_id, &mut visited_ids, max_depth, &acc, 0, &mut hops);
                if hops.is_empty() {
                    return false;
                }
                let results: Vec<Value> = hops.into_iter().map(|hop| {
                    Value::strv("__tuple__".to_string(), vec![Value::Integer(hop)])
                }).collect();
                self.finish_foreign_results(&pred_key, vec![hops_reg], results)
            }
            "bidirectional_ancestor" => {
                // 5-ary interface: A1 cat (in), A2 root (in), A3 total
                // hops, A4 parent hops, A5 child hops (out, streamed per
                // budget-feasible path). Costs and budget come from f64
                // configs with the F#-parity defaults 1.0 / 3.0 / 10.0.
                let cat = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(cat)) => cat,
                    _ => return false,
                };
                let root = match self.get_reg_raw("A2").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(root)) => root,
                    _ => return false,
                };
                let total_reg = match self.get_reg_raw("A3") {
                    Some(val) => val,
                    None => return false,
                };
                let phops_reg = match self.get_reg_raw("A4") {
                    Some(val) => val,
                    None => return false,
                };
                let chops_reg = match self.get_reg_raw("A5") {
                    Some(val) => val,
                    None => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let child_pred = self.foreign_string_config(&pred_key, "child_pred")
                    .unwrap_or("category_child")
                    .to_string();
                let parent_cost = self.foreign_f64_config(&pred_key, "parent_step_cost").unwrap_or(1.0);
                let child_cost = self.foreign_f64_config(&pred_key, "child_step_cost").unwrap_or(3.0);
                let budget = self.foreign_f64_config(&pred_key, "cost_budget").unwrap_or(10.0);
                let cat_id = self.intern_atom(&cat);
                let root_id = self.intern_atom(&root);
                // Derive the downward index from the parent edges when no
                // child-direction source is registered.
                self.ensure_reverse_edge_index(&edge_pred, &child_pred);
                let mut hops: Vec<(i64, i64, i64)> = Vec::new();
                {
                    let parents = self.resolve_edge_accessor(&edge_pred);
                    let children = self.resolve_edge_accessor(&child_pred);
                    let (_dim, _branch_ratio, _branch_ratio_raw, _routing_correction, min_dist) =
                        self.calibrate_bidirectional_graph(root_id, &parents, &children);
                    self.collect_native_bidirectional_ancestor_hops(
                        cat_id, root_id, parent_cost, child_cost, budget,
                        &parents, &children, &min_dist, &mut hops);
                }
                if hops.is_empty() {
                    return false;
                }
                let results: Vec<Value> = hops.into_iter().map(|(t, p, c)| {
                    Value::strv("__tuple__".to_string(), vec![
                        Value::Integer(t),
                        Value::Integer(p),
                        Value::Integer(c),
                    ])
                }).collect();
                self.finish_foreign_results(&pred_key, vec![total_reg, phops_reg, chops_reg], results)
            }
            "countdown_sum2" => {
                let n = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Integer(n)) => n,
                    _ => return false,
                };
                let sum_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let sum = match self.compute_native_countdown_sum(n) {
                    Some(sum) => sum,
                    None => return false,
                };
                self.finish_foreign_results(&pred_key, vec![sum_reg], vec![
                    Value::strv("__tuple__".to_string(), vec![Value::Integer(sum)])
                ])
            }
            "list_suffix2" => {
                let items = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let suffix_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let suffix_filter = match self.deref_var(&suffix_reg) {
                    Value::List(items) => Some(items),
                    Value::Unbound(_) => None,
                    _ => return false,
                };
                let mut suffixes: Vec<Value> = Vec::new();
                self.collect_native_list_suffixes(&items, &mut suffixes);
                if let Some(filter) = suffix_filter {
                    suffixes.retain(|suffix| matches!(suffix, Value::List(items) if *items == filter));
                }
                if suffixes.is_empty() {
                    return false;
                }
                let results: Vec<Value> = suffixes.into_iter().map(|suffix| {
                    Value::strv("__tuple__".to_string(), vec![suffix])
                }).collect();
                self.finish_foreign_results(&pred_key, vec![suffix_reg], results)
            }
            "list_suffixes2" => {
                let items = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let suffixes_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let mut suffixes: Vec<Value> = Vec::new();
                self.collect_native_list_suffixes(&items, &mut suffixes);
                let result = Value::strv("__tuple__".to_string(), vec![Value::list(suffixes)]);
                self.finish_foreign_results(&pred_key, vec![suffixes_reg], vec![result])
            }
            "transitive_closure2" => {
                let start = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(start)) => start,
                    _ => return false,
                };
                let target_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let target_filter = match self.deref_var(&target_reg) {
                    Value::Atom(target) => Some(target),
                    Value::Unbound(_) => None,
                    _ => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let mut nodes: Vec<String> = Vec::new();
                self.collect_native_transitive_closure_nodes(&start, &edge_pred, &mut nodes);
                if let Some(target) = target_filter {
                    nodes.retain(|node| *node == target.as_str());
                }
                if nodes.is_empty() {
                    return false;
                }
                let results: Vec<Value> = nodes.into_iter().map(|node| {
                    Value::strv("__tuple__".to_string(), vec![Value::Atom(node.into())])
                }).collect();
                self.finish_foreign_results(&pred_key, vec![target_reg], results)
            }
            "transitive_distance3" => {
                let start = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(start)) => start,
                    _ => return false,
                };
                let target_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let dist_reg = match self.get_reg_raw("A3") {
                    Some(val) => val,
                    None => return false,
                };
                let target_filter = match self.deref_var(&target_reg) {
                    Value::Atom(target) => Some(target),
                    Value::Unbound(_) => None,
                    _ => return false,
                };
                let distance_filter = match self.deref_var(&dist_reg) {
                    Value::Integer(d) if d > 0 => Some(d),
                    Value::Unbound(_) => None,
                    _ => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let mut results: Vec<(String, i64)> = Vec::new();
                self.collect_native_transitive_distance_results(&start, &edge_pred, &mut results);
                if let Some(target) = target_filter {
                    results.retain(|(node, _)| *node == target.as_str());
                }
                if let Some(want_d) = distance_filter {
                    results.retain(|(_, d)| *d == want_d);
                }
                if results.is_empty() {
                    return false;
                }
                let packed_results: Vec<Value> = results.into_iter().map(|(node, dist)| {
                    Value::strv("__tuple__".to_string(), vec![
                        Value::Atom(node.into()),
                        Value::Integer(dist),
                    ])
                }).collect();
                self.finish_foreign_results(&pred_key, vec![target_reg, dist_reg], packed_results)
            }
            "transitive_parent_distance4" => {
                let start = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(start)) => start,
                    _ => return false,
                };
                let target_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let parent_reg = match self.get_reg_raw("A3") {
                    Some(val) => val,
                    None => return false,
                };
                let dist_reg = match self.get_reg_raw("A4") {
                    Some(val) => val,
                    None => return false,
                };
                let target_filter = match self.deref_var(&target_reg) {
                    Value::Atom(target) => Some(target),
                    Value::Unbound(_) => None,
                    _ => return false,
                };
                let parent_filter = match self.deref_var(&parent_reg) {
                    Value::Atom(parent) => Some(parent),
                    Value::Unbound(_) => None,
                    _ => return false,
                };
                let distance_filter = match self.deref_var(&dist_reg) {
                    Value::Integer(d) if d > 0 => Some(d),
                    Value::Unbound(_) => None,
                    _ => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let mut results: Vec<(String, String, i64)> = Vec::new();
                self.collect_native_transitive_parent_distance_results(&start, &edge_pred, &mut results);
                if let Some(target) = target_filter {
                    results.retain(|(node, _, _)| *node == target.as_str());
                }
                if let Some(parent) = parent_filter {
                    results.retain(|(_, p, _)| *p == parent.as_str());
                }
                if let Some(want_d) = distance_filter {
                    results.retain(|(_, _, d)| *d == want_d);
                }
                if results.is_empty() {
                    return false;
                }
                let packed_results: Vec<Value> = results.into_iter().map(|(node, parent, dist)| {
                    Value::strv("__tuple__".to_string(), vec![
                        Value::Atom(node.into()),
                        Value::Atom(parent.into()),
                        Value::Integer(dist),
                    ])
                }).collect();
                self.finish_foreign_results(&pred_key, vec![target_reg, parent_reg, dist_reg], packed_results)
            }
            "transitive_step_parent_distance5" => {
                let start = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(start)) => start,
                    _ => return false,
                };
                let target_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let step_reg = match self.get_reg_raw("A3") {
                    Some(val) => val,
                    None => return false,
                };
                let parent_reg = match self.get_reg_raw("A4") {
                    Some(val) => val,
                    None => return false,
                };
                let dist_reg = match self.get_reg_raw("A5") {
                    Some(val) => val,
                    None => return false,
                };
                let target_filter = match self.deref_var(&target_reg) {
                    Value::Atom(target) => Some(target),
                    Value::Unbound(_) => None,
                    _ => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let mut results: Vec<(String, String, String, i64)> = Vec::new();
                self.collect_native_transitive_step_parent_distance_results(&start, &edge_pred, &mut results);
                if let Some(target) = target_filter {
                    results.retain(|(node, _, _, _)| *node == target.as_str());
                }
                if results.is_empty() {
                    return false;
                }
                let packed_results: Vec<Value> = results.into_iter().map(|(node, step, parent, dist)| {
                    Value::strv("__tuple__".to_string(), vec![
                        Value::Atom(node.into()),
                        Value::Atom(step.into()),
                        Value::Atom(parent.into()),
                        Value::Integer(dist),
                    ])
                }).collect();
                self.finish_foreign_results(&pred_key, vec![target_reg, step_reg, parent_reg, dist_reg], packed_results)
            }
            "weighted_shortest_path3" => {
                let start = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(start)) => start,
                    _ => return false,
                };
                let target_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let dist_reg = match self.get_reg_raw("A3") {
                    Some(val) => val,
                    None => return false,
                };
                let target_filter = match self.deref_var(&target_reg) {
                    Value::Atom(target) => Some(target),
                    Value::Unbound(_) => None,
                    _ => return false,
                };
                let weight_pred = match self.foreign_string_config(&pred_key, "weight_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let mut results: Vec<(String, f64)> = Vec::new();
                self.collect_native_weighted_shortest_path_results(&start, &weight_pred, &mut results);
                if let Some(target) = target_filter {
                    results.retain(|(node, _)| *node == target.as_str());
                }
                if results.is_empty() {
                    return false;
                }
                let packed_results: Vec<Value> = results.into_iter().map(|(node, dist)| {
                    Value::strv("__tuple__".to_string(), vec![
                        Value::Atom(node.into()),
                        Value::Float(dist),
                    ])
                }).collect();
                self.finish_foreign_results(&pred_key, vec![target_reg, dist_reg], packed_results)
            }
            "astar_shortest_path4" => {
                // Contract: docs/design/WAM_ASTAR_SHORTEST_PATH4_CONTRACT.md
                // Source/Target bound atoms; Dim strictly positive integer;
                // Cost free or bound float. Target is an INPUT, not an output.
                let start = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(start)) => start,
                    _ => return false,
                };
                let target = match self.get_reg_raw("A2").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(target)) => target,
                    _ => return false,
                };
                let dim_val = match self.get_reg_raw("A3").map(|v| self.deref_var(&v)) {
                    Some(Value::Integer(d)) if d > 0 => d as f64,
                    _ => return false,
                };
                let dist_reg = match self.get_reg_raw("A4") {
                    Some(val) => val,
                    None => return false,
                };
                let weight_pred = match self.foreign_string_config(&pred_key, "weight_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let direct_pred = match self.foreign_string_config(&pred_key, "direct_dist_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                match self.collect_native_astar_shortest_path_cost(
                    &start, &weight_pred, &direct_pred, &target, dim_val)
                {
                    Some(dist) => {
                        let packed = vec![Value::Float(dist)];
                        self.finish_foreign_results(&pred_key, vec![dist_reg], packed)
                    }
                    None => false,
                }
            }
            "lazy_lmdb_lookup" => {
                // R7: lazy parent-edge lookup via the LookupSource trait.
                // A1 is the input atom key; A2 is the binding target.
                // The backend (e.g. LmdbFactSource) maps the atom to an
                // int, looks up parents, and maps each result back to
                // an atom. Mirrors Haskell EdgeLookup :: Int -> [Int]
                // but with the kernel staying in atom-space.
                let key_atom = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(s)) => s,
                    _ => return false,
                };
                let value_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let source = match self.lazy_lookup(&pred_key) {
                    Some(src) => src,
                    None => return false,
                };
                let key_int = match source.lookup_key_for_atom(&key_atom) {
                    Some(k) => k,
                    None => return false,
                };
                let value_ints = source.lookup_parents(key_int);
                if value_ints.is_empty() {
                    return false;
                }
                let results: Vec<Value> = value_ints.iter().filter_map(|vid| {
                    source.atom_for_key(*vid).map(|s| {
                        Value::strv("__tuple__".to_string(), vec![Value::Atom(s.into())])
                    })
                }).collect();
                if results.is_empty() {
                    return false;
                }
                self.finish_foreign_results(&pred_key, vec![value_reg], results)
            }
            "category_ancestor_boundary" => {
                // P2c: the boundary-distribution optimization as a foreign kernel.
                // Runs the boundary-spliced ancestor walk (collect_native_category_
                // ancestor_boundary_hist) over the cached boundary side-table, then
                // reads the path-length measure into ONE result (deterministic mode)
                // per the configured extractor. With an empty side-table it degrades
                // to full enumeration (still correct). See
                // WAM_RUST_BOUNDARY_DISTRIBUTION_SPECIFICATION.md §5/§6.
                let cat = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(c)) => c,
                    _ => return false,
                };
                let root = match self.get_reg_raw("A2").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(r)) => r,
                    _ => return false,
                };
                let out_reg = match self.get_reg_raw("A3") {
                    Some(val) => val,
                    None => return false,
                };
                let max_depth = match self.foreign_usize_config(&pred_key, "max_depth") {
                    Some(limit) => limit,
                    None => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(p) => p.to_string(),
                    None => return false,
                };
                let n = self.foreign_f64_config(&pred_key, "weight_n").unwrap_or(2.0);
                let extractor = self.foreign_string_config(&pred_key, "result_extractor")
                    .map(|s| s.to_string()).unwrap_or_else(|| "scalar".to_string());
                let cat_id = self.intern_atom(&cat);
                let root_id = self.intern_atom(&root);
                let acc = self.resolve_edge_accessor(&edge_pred);
                let result: Value = if extractor == "shortest_distance" {
                    // min-plus distance read (graph-functional-semiring increment 2):
                    // the CYCLE-CORRECT shortest hop-distance to root via the distance
                    // cache (build_boundary_distances / boundary_dist), splice-pruned at
                    // cached boundaries. Degrades to a plain (correct) BFS with an empty
                    // cache, so it is safe without a precompute. Distinct from reading the
                    // histogram support: that DFS histogram is unsound on cycles.
                    match self.category_ancestor_boundary_distance(cat_id, root_id, &acc) {
                        Some(d) => Value::Integer(d as i64),
                        None => return false, // root unreachable
                    }
                } else {
                    let mut hist: Vec<u64> = Vec::new();
                    let mut visited: Vec<u32> = vec![cat_id];
                    self.collect_native_category_ancestor_boundary_hist(
                        cat_id, root_id, &mut visited, max_depth, &acc, 0, &mut hist);
                    // weighted_power read: WeightSum = sum_{L>0} H[L] * L^-n
                    let weight_sum = || -> f64 {
                        hist.iter().enumerate().filter(|(l, _)| *l > 0)
                            .map(|(l, &c)| c as f64 * (l as f64).powf(-n)).sum()
                    };
                    match extractor.as_str() {
                        "distribution" => Value::list(
                            hist.iter().map(|&c| Value::Integer(c as i64)).collect()),
                        "effective_distance" => {
                            let ws = weight_sum();
                            if ws > 0.0 { Value::Float(ws.powf(-1.0 / n)) } else { return false; }
                        }
                        // default: scalar(weighted_power)
                        _ => Value::Float(weight_sum()),
                    }
                };
                self.finish_foreign_results(
                    &pred_key, vec![out_reg],
                    vec![Value::strv("__tuple__".to_string(), vec![result])])
            }
            "category_bridge_score" => {
                // category_bridge_score(Node, Class): Node atom in (A1), Class atom out (A2). Builds
                // the bridge scores on first use from edge_pred + mu_pred + threshold (self-calibrating
                // tau_pure), then packs bridge_class_atom(class) as a Prolog atom. The mu map is a
                // Prolog fact predicate (mu_pred config, e.g. category_mu/2) loaded via register_ffi_mu.
                // See WAM_RUST_BRIDGE_CLUSTERING.md increment 1.
                let node = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(node)) => node,
                    _ => return false,
                };
                let class_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let mu_pred = match self.foreign_string_config(&pred_key, "mu_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let threshold = self.foreign_f64_config(&pred_key, "threshold").unwrap_or(0.3);
                if !self.ensure_bridge_scores(&edge_pred, &mu_pred, threshold) {
                    return false;
                }
                let node_id = self.intern_atom(&node);
                let (class, _n_eff) = match self.category_bridge_class(node_id) {
                    Some(pair) => pair,
                    None => return false,
                };
                self.finish_foreign_results(&pred_key, vec![class_reg], vec![
                    Value::strv("__tuple__".to_string(), vec![Value::Atom(class.to_string().into())])
                ])
            }
            "bridge" => {
                // bridge(Node, Class, Neff): enumerate all bridge candidates (ranking). Node atom (A1),
                // Class atom (A2), Neff float (A3) — streamed one solution per candidate, sorted by
                // n_eff descending. Same build-on-first-use as category_bridge_score.
                let node_reg = match self.get_reg_raw("A1") {
                    Some(val) => val,
                    None => return false,
                };
                let class_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let neff_reg = match self.get_reg_raw("A3") {
                    Some(val) => val,
                    None => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let mu_pred = match self.foreign_string_config(&pred_key, "mu_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let threshold = self.foreign_f64_config(&pred_key, "threshold").unwrap_or(0.3);
                if !self.ensure_bridge_scores(&edge_pred, &mu_pred, threshold) {
                    return false;
                }
                let candidates = self.bridge_candidates();
                if candidates.is_empty() {
                    return false;
                }
                let results: Vec<Value> = candidates.into_iter().map(|(id, class, neff)| {
                    let name = self.atom_name(id).unwrap_or("").to_string();
                    Value::strv("__tuple__".to_string(), vec![
                        Value::Atom(name.into()),
                        Value::Atom(class.to_string().into()),
                        Value::Float(neff),
                    ])
                }).collect();
                self.finish_foreign_results(&pred_key, vec![node_reg, class_reg, neff_reg], results)
            }
            "category_cluster" => {
                // category_cluster(Node, ClusterId): Node atom in (A1), cluster id integer out (A2).
                // Builds the clusters on first use from edge_pred + mu_pred + threshold (leak-removal
                // components + a bridge-split level). See WAM_RUST_BRIDGE_CLUSTERING.md increment 2.
                let node = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(node)) => node,
                    _ => return false,
                };
                let id_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let mu_pred = match self.foreign_string_config(&pred_key, "mu_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let threshold = self.foreign_f64_config(&pred_key, "threshold").unwrap_or(0.3);
                // Optional tau_pure config pins the leak/bridge purity cut; absent => self-calibrating.
                let tau_pure = self.foreign_f64_config(&pred_key, "tau_pure");
                if self.clusters.is_empty() {
                    let params = crate::boundary_cache::BridgeParams { phi_min: 2, tau_div: 1.5, tau_pure };
                    self.build_clusters_named(&edge_pred, &mu_pred, threshold, &params);
                }
                if self.clusters.is_empty() {
                    return false;
                }
                let node_id = self.intern_atom(&node);
                let cluster = match self.category_cluster(node_id) {
                    Some(c) => c,
                    None => return false,
                };
                self.finish_foreign_results(&pred_key, vec![id_reg], vec![
                    Value::strv("__tuple__".to_string(), vec![Value::Integer(cluster as i64)])
                ])
            }
            "cluster_members" => {
                // cluster_members(ClusterId, Member): cluster id integer in (A1), Member atom out (A2),
                // streamed one solution per member node. Same build-on-first-use as category_cluster.
                let cluster = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Integer(c)) => c,
                    _ => return false,
                };
                let member_reg = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                let edge_pred = match self.foreign_string_config(&pred_key, "edge_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let mu_pred = match self.foreign_string_config(&pred_key, "mu_pred") {
                    Some(pred) => pred.to_string(),
                    None => return false,
                };
                let threshold = self.foreign_f64_config(&pred_key, "threshold").unwrap_or(0.3);
                let tau_pure = self.foreign_f64_config(&pred_key, "tau_pure");
                if self.clusters.is_empty() {
                    let params = crate::boundary_cache::BridgeParams { phi_min: 2, tau_div: 1.5, tau_pure };
                    self.build_clusters_named(&edge_pred, &mu_pred, threshold, &params);
                }
                if self.clusters.is_empty() {
                    return false;
                }
                if cluster < 0 {
                    return false;
                }
                let members = self.cluster_members(cluster as u32);
                if members.is_empty() {
                    return false;
                }
                let results: Vec<Value> = members.into_iter().map(|id| {
                    let name = self.atom_name(id).unwrap_or("").to_string();
                    Value::strv("__tuple__".to_string(), vec![Value::Atom(name.into())])
                }).collect();
                self.finish_foreign_results(&pred_key, vec![member_reg], results)
            }
            "seek_fact" => {
                // D43 store-backed P/2 fact source (indexed seek / lmdb gate).
                // A1/A2 are read, a bound key seeks, and matching rows stream
                // through the choice-point machinery. See execute_seek_fact_source.
                self.execute_seek_fact_source(&pred_key)
            }
            _ => false,
        }
    }'.

compile_foreign_result_helpers_to_rust(Code) :-
    Code = '    pub fn finish_foreign_results(
        &mut self,
        pred_key: &str,
        result_regs: Vec<Value>,
        results: Vec<Value>,
    ) -> bool {
        let result_mode = match self.foreign_result_mode(pred_key) {
            Some(mode) => mode,
            None => "stream",
        };
        if results.is_empty() {
            return false;
        }
        match result_mode {
            "stream" => self.apply_first_compatible_foreign_result(
                pred_key,
                result_regs,
                results,
            ),
            "deterministic" | "deterministic_collection" => {
                if results.len() != 1 {
                    return false;
                }
                self.apply_foreign_result(pred_key, &result_regs, &results[0])
            }
            _ => false,
        }
    }

    /// Jointly try complete foreign tuples until one unifies.  A candidate
    /// that conflicts through bound or aliased output registers is local
    /// failure, not exhaustion of the whole stream.  The retry choice point
    /// snapshots the state *before* the successful tuple is bound so ordinary
    /// backtracking removes every output binding.
    fn apply_first_compatible_foreign_result(
        &mut self,
        pred_key: &str,
        result_regs: Vec<Value>,
        results: Vec<Value>,
    ) -> bool {
        for (idx, result) in results.iter().enumerate() {
            let saved_args = self.save_regs();
            let saved_stack = self.stack.clone();
            let saved_cp = self.cp;
            let trail_len = self.trail.len();
            let heap_len = self.heap.len();
            let saved_cut_barrier = self.cut_barrier;

            if !self.apply_foreign_result(pred_key, &result_regs, result) {
                continue;
            }

            if idx + 1 < results.len() {
                self.choice_points.push(ChoicePoint {
                    next_pc: self.pc,
                    saved_args,
                    stack: saved_stack,
                    cp: saved_cp,
                    trail_len,
                    heap_len,
                    builtin_state: Some(BuiltinState {
                        suspended: None,
                        name: "foreign_results".to_string(),
                        args: {
                            let mut args = Vec::with_capacity(result_regs.len() + 1);
                            args.push(Value::Atom(pred_key.to_string().into()));
                            args.extend(result_regs.iter().cloned());
                            args
                        },
                        data: results[idx + 1..].to_vec(),
                    }),
                    cut_barrier: saved_cut_barrier,
                    levels: Vec::new(),
                });
            }
            return true;
        }
        false
    }

    fn apply_foreign_result(
        &mut self,
        pred_key: &str,
        result_regs: &[Value],
        result: &Value,
    ) -> bool {
        let tuple_arity = match self.foreign_result_layout(pred_key)
            .and_then(Self::parse_foreign_tuple_layout) {
            Some(arity) => arity,
            None => return false,
        };
        if result_regs.len() != tuple_arity {
            return false;
        }
        let saved_args = self.save_regs();
        let trail_len = self.trail.len();
        let heap_len = self.heap.len();
        let mut matched = true;
        match result {
            Value::Str(functor, args) if functor == "__tuple__" && args.len() == tuple_arity => {
                for (reg, arg) in result_regs.iter().zip(args.iter()) {
                    if !self.unify(reg, arg) {
                        matched = false;
                        break;
                    }
                }
            }
            _ => matched = false,
        }
        if !matched {
            self.unwind_trail_bindings_only(trail_len);
            self.trail.truncate(trail_len);
            self.heap.truncate(heap_len);
            self.restore_regs(&saved_args);
        }
        matched
    }'.

compile_parse_foreign_tuple_layout_to_rust(Code) :-
    Code = '    fn parse_foreign_tuple_layout(layout: &str) -> Option<usize> {
        if let Some(inner) = layout.strip_prefix("tuple(").and_then(|s| s.strip_suffix(")")) {
            inner.parse::<usize>().ok()
        } else {
            layout.strip_prefix("tuple:")?.parse::<usize>().ok()
        }
    }'.

compile_collect_native_category_ancestor_to_rust(Code) :-
    Code = '    pub fn collect_native_category_ancestor_hops(
        &self,
        cat_id: u32,
        root_id: u32,
        visited: &mut Vec<u32>,
        max_depth: usize,
        acc: &EdgeAccessor,
        depth: i64,
        out: &mut Vec<i64>,
    ) {
        // ROOT_ANCHORED_METRICS admissible prune: when a materialised
        // min_dist_to_root table is loaded, a node whose shortest remaining
        // distance to root exceeds the remaining depth budget cannot reach
        // root within max_depth, so the whole branch is cut. A node absent
        // from the table is unreachable and likewise pruned. Disabled (empty
        // table) by default; never changes results, only avoids exploring
        // walks that provably cannot reach root in budget.
        if !self.min_dist.is_empty() {
            match self.min_dist.get(&(cat_id as i32)) {
                Some(&d) => {
                    if depth + (d as i64) > max_depth as i64 {
                        return;
                    }
                }
                None => return,
            }
        }
        // R7: route through self.edge_parents so lazy_lookups is
        // consulted before ffi_facts. This keeps the kernels_on
        // native path working under lmdb_materialisation(lazy).
        //
        // Accumulator-passing (ported from the Haskell kernel, perf-log
        // #16/#207): thread the hop count DOWN as `depth` and emit the
        // final distance (depth + 1) when the root is reached, instead of
        // pushing 1 and incrementing every emitted result on the way back
        // up. Eliminates the O(sum-of-path-depths) re-increment pass
        // (~57M ops at simplewiki). Output is byte-identical: at a level
        // with visited.len() == L the old code yielded L (push 1 + L-1
        // increments) and this yields depth + 1 == L, in the same DFS
        // emission order.
        let parents = self.edge_parents_via(cat_id, acc);
        let root_seen = visited.contains(&root_id);
        if !root_seen {
            if parents.contains(&root_id) {
                out.push(depth + 1);
            }
        }

        if visited.len() >= max_depth {
            return;
        }

        // Single reused `visited` Vec with DFS push/pop instead of a fresh
        // per-branch allocation (was ~64M Vec allocs at simplewiki). The
        // path-so-far is restored by pop() on the way back up, so contents
        // at every level are identical to the old `[parent | visited]`
        // copy — output is byte-identical.
        for parent_id in &parents {
            if visited.contains(parent_id) {
                continue;
            }
            visited.push(*parent_id);
            self.collect_native_category_ancestor_hops(*parent_id, root_id, visited, max_depth, acc, depth + 1, out);
            visited.pop();
        }
    }'.

compile_collect_native_bidirectional_ancestor_to_rust(Code) :-
    Code = '    /// Calibrate the bidirectional graph from root_id: BFS downward via
    /// child edges computing the minimum parent-hop distance to root for
    /// every reachable node (the A* lower bound), plus degree-moment
    /// statistics for the direction-weighted distance metric. Returns
    /// (dimensionality D, branch_ratio b, branch_ratio_raw,
    ///  routing_correction, min_dist). Port of calibrateGraph in the
    /// F# kernel template (kernel_bidirectional_ancestor.fs.mustache):
    ///   D     = E[d_child]                 (average child fan-out)
    ///   b_raw = E[d^2_child] / E[d^2_parent]  (second moment ratio)
    ///   b     = b_raw * routing_correction
    /// The routing correction (avg_min_dist / avg_path_hops over a probe
    /// sample) accounts for hub correlation: where paths overlap through
    /// shared hubs, the raw b overestimates the effective branching.
    pub fn calibrate_bidirectional_graph(
        &self,
        root_id: u32,
        parents: &EdgeAccessor,
        children: &EdgeAccessor,
    ) -> (f64, f64, f64, f64, FxMap<u32, i32>) {
        let mut dist: FxMap<u32, i32> = FxMap::default();
        dist.insert(root_id, 0);
        let mut frontier: Vec<u32> = vec![root_id];
        let mut depth: i32 = 0;
        let mut sum_child_deg = 0.0f64;
        let mut sum_child_deg2 = 0.0f64;
        let mut child_nodes = 0usize;
        let mut sum_parent_deg = 0.0f64;
        let mut sum_parent_deg2 = 0.0f64;
        let mut parent_nodes = 0usize;
        while !frontier.is_empty() {
            depth += 1;
            let mut next: Vec<u32> = Vec::new();
            for &nd in &frontier {
                let ch = self.edge_parents_via(nd, children);
                if !ch.is_empty() {
                    let d = ch.len() as f64;
                    sum_child_deg += d;
                    sum_child_deg2 += d * d;
                    child_nodes += 1;
                }
                let ps = self.edge_parents_via(nd, parents);
                if !ps.is_empty() {
                    let d = ps.len() as f64;
                    sum_parent_deg += d;
                    sum_parent_deg2 += d * d;
                    parent_nodes += 1;
                }
                for c in ch {
                    if !dist.contains_key(&c) {
                        dist.insert(c, depth);
                        next.push(c);
                    }
                }
            }
            frontier = next;
        }
        let dimensionality = if child_nodes > 0 {
            (sum_child_deg / child_nodes as f64).max(1.5)
        } else {
            3.0
        };
        let branch_ratio_raw = if child_nodes > 0 && parent_nodes > 0 {
            let ed2_child = sum_child_deg2 / child_nodes as f64;
            let ed2_parent = sum_parent_deg2 / parent_nodes as f64;
            if ed2_parent > 0.0 {
                (ed2_child / ed2_parent).max(1.0)
            } else {
                1.0
            }
        } else {
            1.0
        };
        // Routing correction: probe up to 20 sample nodes at depth 3..=6,
        // enumerating budget-15 paths (parent cost 1, child cost 5,
        // A*-pruned by dist) and measuring avg_min_dist / avg_path_hops.
        // Constants mirror the F# probe exactly.
        let mut seed_sample: Vec<u32> = Vec::new();
        for (k, d) in dist.iter() {
            if *d >= 3 && *d <= 6 {
                seed_sample.push(*k);
                if seed_sample.len() >= 20 {
                    break;
                }
            }
        }
        let routing_correction = if !seed_sample.is_empty() {
            let mut total_min_d = 0.0f64;
            let mut total_hops = 0.0f64;
            let mut total_paths = 0usize;
            for &s in &seed_sample {
                total_min_d += dist[&s] as f64;
                let mut stack: Vec<(u32, f64, i64, Vec<u32>)> =
                    vec![(s, 0.0, 0, vec![s])];
                while let Some((nd, co, h, visited)) = stack.pop() {
                    if nd == root_id {
                        total_hops += h as f64;
                        total_paths += 1;
                    }
                    let gcr = |x: u32| -> f64 {
                        match dist.get(&x) {
                            Some(&d) => d as f64,
                            None => f64::INFINITY,
                        }
                    };
                    if co + 1.0 <= 15.0 {
                        for p in self.edge_parents_via(nd, parents) {
                            if visited.contains(&p) {
                                continue;
                            }
                            let nc = co + 1.0;
                            if nc + gcr(p) > 15.0 {
                                continue;
                            }
                            let mut v2 = visited.clone();
                            v2.push(p);
                            stack.push((p, nc, h + 1, v2));
                        }
                    }
                    if co + 5.0 <= 15.0 {
                        for c in self.edge_parents_via(nd, children) {
                            if visited.contains(&c) {
                                continue;
                            }
                            let nc = co + 5.0;
                            if nc + gcr(c) > 15.0 {
                                continue;
                            }
                            let mut v2 = visited.clone();
                            v2.push(c);
                            stack.push((c, nc, h + 1, v2));
                        }
                    }
                }
            }
            let avg_min_d = total_min_d / seed_sample.len() as f64;
            let avg_hops = if total_paths > 0 {
                total_hops / total_paths as f64
            } else {
                avg_min_d
            };
            if avg_hops > 0.0 {
                (avg_min_d / avg_hops).min(1.0)
            } else {
                1.0
            }
        } else {
            1.0
        };
        let branch_ratio = branch_ratio_raw * routing_correction;
        (dimensionality, branch_ratio, branch_ratio_raw, routing_correction, dist)
    }

    /// Bidirectional effective-distance kernel with path-cost pruning and
    /// A*-style lower-bound elimination. Explores parent hops (cost
    /// parent_cost) and child hops (cost child_cost) from cat_id, pruning
    /// any frontier entry whose cumulative cost plus
    /// min_dist[node] * parent_cost exceeds the budget — it cannot reach
    /// root within budget even using only parent hops (the cheapest
    /// direction). Pushes (total_hops, parent_hops, child_hops) for every
    /// path that reaches root_id within budget; the caller applies the
    /// direction-weighted distance metric. With child_cost above the
    /// budget this degenerates to upward-only search. Port of
    /// nativeKernel_bidirectional_ancestor from the F# template.
    pub fn collect_native_bidirectional_ancestor_hops(
        &self,
        cat_id: u32,
        root_id: u32,
        parent_cost: f64,
        child_cost: f64,
        budget: f64,
        parents: &EdgeAccessor,
        children: &EdgeAccessor,
        min_dist: &FxMap<u32, i32>,
        out: &mut Vec<(i64, i64, i64)>,
    ) {
        let min_cost_to_root = |nd: u32| -> f64 {
            match min_dist.get(&nd) {
                Some(&d) => d as f64 * parent_cost,
                None => f64::INFINITY,
            }
        };
        let mut stack: Vec<(u32, f64, i64, i64, i64, Vec<u32>)> =
            vec![(cat_id, 0.0, 0, 0, 0, vec![cat_id])];
        while let Some((node, cost, hops, p_hops, c_hops, visited)) = stack.pop() {
            if node == root_id && hops > 0 {
                out.push((hops, p_hops, c_hops));
            }
            if cost + parent_cost <= budget {
                for p in self.edge_parents_via(node, parents) {
                    if visited.contains(&p) {
                        continue;
                    }
                    let nc = cost + parent_cost;
                    if nc + min_cost_to_root(p) > budget {
                        continue;
                    }
                    let mut v2 = visited.clone();
                    v2.push(p);
                    stack.push((p, nc, hops + 1, p_hops + 1, c_hops, v2));
                }
            }
            if cost + child_cost <= budget {
                for c in self.edge_parents_via(node, children) {
                    if visited.contains(&c) {
                        continue;
                    }
                    let nc = cost + child_cost;
                    if nc + min_cost_to_root(c) > budget {
                        continue;
                    }
                    let mut v2 = visited.clone();
                    v2.push(c);
                    stack.push((c, nc, hops + 1, p_hops, c_hops + 1, v2));
                }
            }
        }
    }'.

compile_compute_native_countdown_sum_to_rust(Code) :-
    Code = '    pub fn compute_native_countdown_sum(&self, n: i64) -> Option<i64> {
        if n < 0 {
            return None;
        }
        let mut total = 0;
        let mut current = n;
        while current > 0 {
            total += current;
            current -= 1;
        }
        Some(total)
    }'.

compile_collect_native_list_suffixes_to_rust(Code) :-
    Code = '    pub fn collect_native_list_suffixes(
        &self,
        items: &[Value],
        out: &mut Vec<Value>,
    ) {
        for idx in 0..=items.len() {
            out.push(Value::list(items[idx..].to_vec()));
        }
    }'.

compile_collect_native_transitive_closure_to_rust(Code) :-
    Code = '    pub fn collect_native_transitive_closure_nodes(
        &self,
        start: &str,
        edge_pred: &str,
        out: &mut Vec<String>,
    ) {
        let mut seen: HashSet<String> = HashSet::new();
        let mut stack: Vec<String> = vec![start.to_string()];
        while let Some(node) = stack.pop() {
            if let Some(next_nodes) = self.indexed_atom_fact2.get(edge_pred).and_then(|table| table.get(&node)) {
                for next in next_nodes.iter().rev() {
                    if seen.insert(next.clone()) {
                        out.push(next.clone());
                        stack.push(next.clone());
                    }
                }
            }
        }
    }'.

compile_collect_native_transitive_distance_to_rust(Code) :-
    % dist+ (docs/design/WAM_TRANSITIVE_DISTANCE3_CONTRACT.md): finite BFS;
    % each target once at minimum positive distance. Visited tracks nodes
    % discovered via an edge — do not seed with start (Source appears only
    % for self-loop / nonempty cycle). Inline kept (matches surrounding
    % collect_native_* helpers; not large enough to warrant Mustache).
    Code = '    /// dist+ — docs/design/WAM_TRANSITIVE_DISTANCE3_CONTRACT.md
    pub fn collect_native_transitive_distance_results(
        &self,
        start: &str,
        edge_pred: &str,
        out: &mut Vec<(String, i64)>,
    ) {
        let mut seen: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<(String, i64)> = VecDeque::new();
        queue.push_back((start.to_string(), 0));
        while let Some((node, depth)) = queue.pop_front() {
            if let Some(next_nodes) = self.indexed_atom_fact2.get(edge_pred).and_then(|table| table.get(&node)) {
                for next in next_nodes {
                    if !seen.insert(next.clone()) {
                        continue;
                    }
                    let next_depth = depth + 1;
                    out.push((next.clone(), next_depth));
                    queue.push_back((next.clone(), next_depth));
                }
            }
        }
    }'.

compile_collect_native_transitive_parent_distance_to_rust(Code) :-
    % Shortest-positive parents
    % (docs/design/WAM_TRANSITIVE_PARENT_DISTANCE4_CONTRACT.md): finite BFS
    % with parent sets. dist tracks nodes discovered via an edge — do not
    % seed with start. Equal-shortest parents are all emitted. Inline kept
    % (matches surrounding collect_native_* helpers).
    Code = '    /// shortest-positive parents — docs/design/WAM_TRANSITIVE_PARENT_DISTANCE4_CONTRACT.md
    pub fn collect_native_transitive_parent_distance_results(
        &self,
        start: &str,
        edge_pred: &str,
        out: &mut Vec<(String, String, i64)>,
    ) {
        let mut dist: HashMap<String, i64> = HashMap::new();
        let mut parents: HashMap<String, HashSet<String>> = HashMap::new();
        let mut queue: VecDeque<(String, i64)> = VecDeque::new();
        queue.push_back((start.to_string(), 0));
        while let Some((node, depth)) = queue.pop_front() {
            if let Some(next_nodes) = self.indexed_atom_fact2.get(edge_pred).and_then(|table| table.get(&node)) {
                let next_depth = depth + 1;
                for next in next_nodes {
                    match dist.get(next).copied() {
                        None => {
                            dist.insert(next.clone(), next_depth);
                            let mut set = HashSet::new();
                            set.insert(node.clone());
                            parents.insert(next.clone(), set);
                            queue.push_back((next.clone(), next_depth));
                        }
                        Some(d0) if d0 == next_depth => {
                            parents.entry(next.clone()).or_default().insert(node.clone());
                        }
                        _ => {}
                    }
                }
            }
        }
        let mut keys: Vec<String> = dist.keys().cloned().collect();
        keys.sort();
        for target in keys {
            let d = dist[&target];
            let mut pars: Vec<String> = parents.get(&target).into_iter().flatten().cloned().collect();
            pars.sort();
            for parent in pars {
                out.push((target.clone(), parent, d));
            }
        }
    }'.

compile_collect_native_transitive_step_parent_distance_to_rust(Code) :-
    Code = '    /// Shortest-positive correlated step/parent
    /// (docs/design/WAM_TRANSITIVE_STEP_PARENT_DISTANCE5_CONTRACT.md).
    /// Level-synchronous BFS stores correlated (Step, Parent) pairs per
    /// Target — never an independent Step×Parent cross-product.
    pub fn collect_native_transitive_step_parent_distance_results(
        &self,
        start: &str,
        edge_pred: &str,
        out: &mut Vec<(String, String, String, i64)>,
    ) {
        use std::collections::{HashMap, HashSet, VecDeque};
        let Some(table) = self.indexed_atom_fact2.get(edge_pred) else { return; };
        let mut dist: HashMap<String, i64> = HashMap::new();
        let mut pairs: HashMap<String, HashSet<(String, String)>> = HashMap::new();
        let mut queue: VecDeque<(String, i64)> = VecDeque::new();
        queue.push_back((start.to_string(), 0));
        while let Some((node, d)) = queue.pop_front() {
            let nd = d + 1;
            let Some(next_nodes) = table.get(&node) else { continue; };
            for next in next_nodes {
                let cands: Vec<(String, String)> = if node == start {
                    vec![(next.clone(), start.to_string())]
                } else {
                    pairs.get(&node).into_iter().flatten()
                        .map(|(step, _)| (step.clone(), node.clone()))
                        .collect::<HashSet<_>>()
                        .into_iter()
                        .collect()
                };
                match dist.get(next).copied() {
                    None => {
                        dist.insert(next.clone(), nd);
                        pairs.insert(next.clone(), cands.into_iter().collect());
                        queue.push_back((next.clone(), nd));
                    }
                    Some(d0) if d0 == nd => {
                        let set = pairs.entry(next.clone()).or_default();
                        for c in cands { set.insert(c); }
                    }
                    _ => {}
                }
            }
        }
        let mut targets: Vec<String> = dist.keys().cloned().collect();
        targets.sort();
        for target in targets {
            let d = *dist.get(&target).unwrap();
            let mut pair_list: Vec<(String, String)> =
                pairs.get(&target).into_iter().flatten().cloned().collect();
            pair_list.sort();
            for (step, parent) in pair_list {
                out.push((target.clone(), step, parent, d));
            }
        }
    }'.

compile_collect_native_weighted_shortest_path_to_rust(Code) :-
    Code = '    /// Finite nonnegative Dijkstra for weighted_shortest_path3
    /// (docs/design/WAM_WEIGHTED_SHORTEST_PATH3_CONTRACT.md).
    /// Emit exactly one (Target, f64 cost) per reachable non-Source
    /// target at minimum path cost. Source is never emitted (even via
    /// self-loop / cycle). Integral sums remain f64 floats.
    /// Indexed edges are already atom-keyed; a reachable invalid weight
    /// (NaN / Inf / negative) fails the complete call (clears `out`).
    pub fn collect_native_weighted_shortest_path_results(
        &self,
        start: &str,
        weight_pred: &str,
        out: &mut Vec<(String, f64)>,
    ) {
        use std::collections::BinaryHeap;
        use std::cmp::Ordering;

        // Min-heap entry (Rust BinaryHeap is max-heap, so reverse ordering)
        #[derive(PartialEq)]
        struct State { cost: f64, node: String }
        impl Eq for State {}
        impl PartialOrd for State {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                other.cost.partial_cmp(&self.cost) // reversed for min-heap
            }
        }
        impl Ord for State {
            fn cmp(&self, other: &Self) -> Ordering {
                self.partial_cmp(other).unwrap_or(Ordering::Equal)
            }
        }

        let mut dist: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
        let mut heap = BinaryHeap::new();

        dist.insert(start.to_string(), 0.0);
        heap.push(State { cost: 0.0, node: start.to_string() });

        while let Some(State { cost, node }) = heap.pop() {
            // Skip if we already found a shorter path
            if let Some(&best) = dist.get(&node) {
                if cost > best { continue; }
            }

            // Explore weighted edges from this node
            if let Some(edges) = self.indexed_weighted_edge.get(weight_pred)
                .and_then(|table| table.get(&node))
            {
                for (next, weight) in edges {
                    // Reachable invalid row → fail complete kernel call.
                    if !weight.is_finite() || *weight < 0.0 {
                        out.clear();
                        return;
                    }
                    let next_cost = cost + weight;
                    let is_shorter = match dist.get(next) {
                        Some(&prev_best) => next_cost < prev_best,
                        None => true,
                    };
                    if is_shorter {
                        dist.insert(next.clone(), next_cost);
                        heap.push(State { cost: next_cost, node: next.clone() });
                    }
                }
            }
        }

        // Collect all reachable nodes (excluding start)
        out.clear();
        for (node, cost) in &dist {
            if node != start {
                out.push((node.clone(), *cost));
            }
        }
    }'.

compile_collect_native_astar_shortest_path_to_rust(Code) :-
    Code = '    /// Correctness-safe A* for astar_shortest_path4
    /// (docs/design/WAM_ASTAR_SHORTEST_PATH4_CONTRACT.md).
    /// Final cost is always the finite Dijkstra minimum. Dim/heuristic
    /// are secondary scheduling keys only. Missing h = 0.0. Source=Target
    /// returns Some(0.0). Malformed reachable edge or relevant heuristic
    /// → None (fail complete call).
    pub fn collect_native_astar_shortest_path_cost(
        &self,
        start: &str,
        weight_pred: &str,
        direct_pred: &str,
        target: &str,
        dim: f64,
    ) -> Option<f64> {
        use std::collections::BinaryHeap;
        use std::cmp::Ordering;

        if !(dim > 0.0) { return None; }
        if start == target { return Some(0.0); }

        #[derive(PartialEq)]
        struct State { g_cost: f64, f_cost: f64, node: String }
        impl Eq for State {}
        impl PartialOrd for State {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                // Primary: g (Dijkstra settle). Secondary: f schedule.
                match other.g_cost.partial_cmp(&self.g_cost) {
                    Some(Ordering::Equal) => other.f_cost.partial_cmp(&self.f_cost),
                    o => o,
                }
            }
        }
        impl Ord for State {
            fn cmp(&self, other: &Self) -> Ordering {
                self.partial_cmp(other).unwrap_or(Ordering::Equal)
            }
        }

        let heuristic = |node: &str| -> Result<f64, ()> {
            let Some(table) = self.indexed_weighted_edge.get(direct_pred) else {
                return Ok(0.0);
            };
            let Some(edges) = table.get(node) else { return Ok(0.0); };
            let mut best = f64::INFINITY;
            let mut saw = false;
            for (t, w) in edges {
                if t == target {
                    if !w.is_finite() || *w < 0.0 { return Err(()); }
                    saw = true;
                    if *w < best { best = *w; }
                }
            }
            Ok(if saw { best } else { 0.0 })
        };

        let f_cost = |g: f64, h: f64| -> f64 { g.powf(dim) + h.powf(dim) };

        let mut dist: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
        let mut heap = BinaryHeap::new();
        let h_start = heuristic(start).ok()?;
        dist.insert(start.to_string(), 0.0);
        heap.push(State {
            g_cost: 0.0,
            f_cost: f_cost(0.0, h_start),
            node: start.to_string(),
        });

        while let Some(State { g_cost, f_cost: _, node }) = heap.pop() {
            if let Some(&best) = dist.get(&node) {
                if g_cost > best { continue; }
            }
            // Settled by g-cost (Dijkstra). Safe even if h overestimates.
            if node == target {
                return Some(g_cost);
            }
            if let Some(edges) = self.indexed_weighted_edge.get(weight_pred)
                .and_then(|table| table.get(&node))
            {
                for (next, weight) in edges {
                    if !weight.is_finite() || *weight < 0.0 {
                        return None;
                    }
                    let next_g = g_cost + weight;
                    let is_shorter = match dist.get(next) {
                        Some(&prev_best) => next_g < prev_best,
                        None => true,
                    };
                    if is_shorter {
                        dist.insert(next.clone(), next_g);
                        let h = heuristic(next).ok()?;
                        heap.push(State {
                            g_cost: next_g,
                            f_cost: f_cost(next_g, h),
                            node: next.clone(),
                        });
                    }
                }
            }
        }
        None
    }'.

% T9 fact-table enumeration helper (generic, predicate-independent). Each
% candidate is a Value::List of column values; unify all columns with the query
% args. On the first match leave a choice point carrying the remaining candidates
% (resumed via the "fact_table" arm of resume_builtin) so backtrack() yields the
% next matching row. Mirrors builtin_between_attempt for choice-point bookkeeping.
compile_fact_table_attempt_to_rust(Code) :-
    Code = '    /// T9: try each candidate fact row against the query args, leaving a
    /// choice point for the rest so backtrack() enumerates further matches. On
    /// success the pc is set to cont_pc (the call site continuation: pc+1 for a
    /// `call`, or the saved cp for a tail-call `execute`). The continuation is
    /// stashed as the first data slot so resume_builtin can restore it.
    pub fn fact_table_attempt(&mut self, args: Vec<Value>, cands: Vec<Value>, cont_pc: usize) -> bool {
        let mut rest = cands;
        while !rest.is_empty() {
            let row = rest.remove(0);
            let cols = match &row { Value::List(c) => c.clone(), _ => continue };
            if cols.len() != args.len() { continue; }
            // Snapshot the machine BEFORE this row binds anything, so a later
            // backtrack restores exactly here and resume_builtin retries on rest.
            let cp_trail = self.trail.len();
            let cp_heap = self.heap.len();
            let cp_regs = self.save_regs();
            let cp_stack = self.stack.clone();
            let mut ok = true;
            for (a, c) in args.iter().zip(cols.iter()) {
                if !self.unify(a, c) { ok = false; break; }
            }
            if ok {
                if !rest.is_empty() {
                    let mut data = Vec::with_capacity(rest.len() + 1);
                    data.push(Value::Integer(cont_pc as i64));
                    data.append(&mut rest);
                    self.choice_points.push(ChoicePoint {
                        next_pc: cont_pc,
                        saved_args: cp_regs,
                        stack: cp_stack,
                        cp: self.cp,
                        trail_len: cp_trail,
                        heap_len: cp_heap,
                        builtin_state: Some(BuiltinState {
                            suspended: None,
                            name: "fact_table".to_string(),
                            args: args.clone(),
                            data,
                        }),
                        cut_barrier: self.cut_barrier,
                        levels: Vec::new(),
                    });
                }
                self.pc = cont_pc;
                return true;
            }
            // This row failed: undo any partial bindings/heap and try the next.
            self.unwind_trail_to(cp_trail);
            self.heap.truncate(cp_heap);
        }
        false
    }'.

compile_resume_builtin_to_rust(Code) :-
    Code = '    fn resume_builtin(&mut self, state: BuiltinState) -> bool {
        use std::cmp::Ordering;
        match state.name.as_str() {
            "fact_table" => {
                // T9: resume a fact-table scan at the next candidate row. The
                // machine has already been restored to the pre-row snapshot. The
                // continuation pc is data[0]; the remaining candidates follow.
                if state.data.is_empty() { return false; }
                let cont_pc = match &state.data[0] { Value::Integer(n) => *n as usize, _ => return false };
                let rest: Vec<Value> = state.data[1..].to_vec();
                self.fact_table_attempt(state.args, rest, cont_pc)
            }
            "aggregate_frame" => {
                // R-1b: this frame''s solutions are in aggregate_acc; the
                // enclosing frame''s accumulator was parked in data[1..] by
                // BeginAggregate. Put it back FIRST, so every exit below
                // (including bagof/setof failing on an empty set) leaves the
                // enclosing frame''s list intact, and finalise from `acc`.
                let mut state = state;
                let outer_acc: Vec<Value> = if state.data.len() > 1 {
                    state.data.split_off(1)
                } else {
                    Vec::new()
                };
                let acc = std::mem::replace(&mut self.aggregate_acc, outer_acc);
                if state.args.len() != 3 { return false; }
                let agg_type = match &state.args[0] {
                    Value::Atom(s) => s.as_str(),
                    _ => return false,
                };
                let result_reg = match &state.args[2] {
                    Value::Atom(s) => s.clone(),
                    _ => return false,
                };

                let result = match agg_type {
                    "sum" => {
                        let mut sum_i: i64 = 0;
                        let mut sum_f: f64 = 0.0;
                        let mut saw_float = false;
                        for val in &acc {
                            match self.deref_var(&self.deref_heap(val)) {
                                Value::Integer(n) => {
                                    sum_i += n;
                                    sum_f += n as f64;
                                }
                                Value::Float(f) => {
                                    saw_float = true;
                                    sum_f += f;
                                }
                                _ => {}
                            }
                        }
                        if saw_float { Value::Float(sum_f) } else { Value::Integer(sum_i) }
                    }
                    "count" => Value::Integer(acc.len() as i64),
                    "collect" => Value::list(acc),
                    // bagof/setof differ from findall in exactly two ways at
                    // this (witness-free) level: they FAIL on an empty
                    // solution set, and setof sorts + dedups. The 4-operand
                    // begin_aggregate form that carries them used to fall
                    // through to NoOp, so the aggregate frame was never pushed
                    // and the whole clause failed.
                    // aggregate_all(bag(T)/set(T), ...) of no solutions is
                    // [] (SWI-Prolog); only bagof/setof fail.
                    "bagof" | "bag" => {
                        if acc.is_empty() && agg_type == "bagof" { return false; }
                        Value::list(acc)
                    }
                    "setof" | "set" => {
                        if acc.is_empty() && agg_type == "setof" { return false; }
                        let mut items: Vec<Value> = acc
                            .iter()
                            .map(|v| self.deref_heap(&self.deref_var(v)))
                            .collect();
                        items.sort_by(|a, b| self.sort_cmp(a, b));
                        items.dedup_by(|a, b| self.sort_cmp(a, b) == Ordering::Equal);
                        Value::list(items)
                    }
                    "max" => {
                        // Of an equal integer and float it is the float (SWI-Prolog).
                        let mut best: Option<Value> = None;
                        for val in &acc {
                            let current = self.deref_var(&self.deref_heap(val));
                            best = match best {
                                None => Some(current),
                                Some(ref prev) => {
                                    match (&current, prev) {
                                        (Value::Integer(a), Value::Integer(b)) if a > b => Some(current),
                                        (Value::Float(a), Value::Float(b)) if a > b => Some(current),
                                        (Value::Integer(a), Value::Float(b)) if (*a as f64) > *b => Some(current),
                                        (Value::Float(a), Value::Integer(b)) if *a >= (*b as f64) => Some(current),
                                        _ => Some(prev.clone()),
                                    }
                                }
                            };
                        }
                        // aggregate_all(max/min(E), ...) of no solutions
                        // fails (SWI-Prolog); it used to give [].
                        match best { Some(b) => b, None => return false }
                    }
                    "min" => {
                        let mut best: Option<Value> = None;
                        for val in &acc {
                            let current = self.deref_var(&self.deref_heap(val));
                            best = match best {
                                None => Some(current),
                                Some(ref prev) => {
                                    match (&current, prev) {
                                        (Value::Integer(a), Value::Integer(b)) if a < b => Some(current),
                                        (Value::Float(a), Value::Float(b)) if a < b => Some(current),
                                        (Value::Integer(a), Value::Float(b)) if (*a as f64) < *b => Some(current),
                                        (Value::Float(a), Value::Integer(b)) if *a <= (*b as f64) => Some(current),
                                        _ => Some(prev.clone()),
                                    }
                                }
                            };
                        }
                        // aggregate_all(max/min(E), ...) of no solutions
                        // fails (SWI-Prolog); it used to give [].
                        match best { Some(b) => b, None => return false }
                    }
                    _ => return false,
                };

                // Bind through the Y-aware accessors. An aggregate embedded in a
                // larger clause body has a *permanent* (Y) result register, which
                // lives in the environment frame, not the flat regs array, so
                // get_reg_raw/set_reg_str would read/write a dead slot (Uninit)
                // and never surface the result to the clause variable. get_reg/
                // put_reg handle both temporary (A/X) and permanent (Y) registers.
                let lhs = self.get_reg(&result_reg);
                match lhs {
                    Some(Value::Unbound(ref var_name)) => {
                        self.trail_binding(&result_reg);
                        self.put_reg(&result_reg, result.clone());
                        self.bind_var(var_name, result);
                    }
                    // A result that is bound already, or a list with
                    // variables in it, is unified.
                    Some(existing) => {
                        if !self.unify_result(&existing, &result) { return false; }
                    }
                    None => {
                        self.put_reg(&result_reg, result);
                    }
                }
                // Prefer the continuation recorded by BeginAggregate (correct
                // even when the inner goal had no solutions); fall back to the
                // EndAggregate-recorded value for frames built elsewhere.
                self.pc = match state.data.first() {
                    Some(Value::Integer(n)) if *n > 0 => *n as usize,
                    _ => self.aggregate_return_pc,
                };
                true
            }
            "member/2" => {
                let val1 = state.args[0].clone();
                let val2 = state.args[1].clone();
                let idx = match state.data[0] {
                    Value::Integer(n) => n as usize,
                    _ => return false,
                };
                
                if let Value::List(items) = self.deref_heap(&val2) {
                    if idx >= items.len() { return false; }
                    
                    // Push choice point for the rest of the list if any
                    if idx + 1 < items.len() {
                        self.choice_points.push(ChoicePoint {
                            next_pc: self.pc,
                            saved_args: self.save_regs(),
                            stack: self.stack.clone(),
                            cp: self.cp,
                            trail_len: self.trail.len(),
                            heap_len: self.heap.len(),
                            builtin_state: Some(BuiltinState {
                                suspended: None,
                                name: "member/2".to_string(),
                                args: state.args.clone(),
                                data: vec![Value::Integer((idx + 1) as i64)],
                            }),
                            cut_barrier: self.cut_barrier,
                            levels: Vec::new(),
                        });
                    }
                    
                    // Try current element
                    if self.unify(&val1, &items[idx]) {
                        self.pc += 1; true
                    } else { false }
                } else { false }
            }
            "between/3" => {
                let x_raw = state.args[0].clone();
                let (n, high) = match (&state.data[0], &state.data[1]) {
                    (Value::Integer(n), Value::Integer(h)) => (*n, *h),
                    _ => return false,
                };
                self.builtin_between_attempt(&x_raw, n, high)
            }
            "select/3" => {
                let x_raw = state.args[0].clone();
                let items = match &state.args[1] {
                    Value::List(items) => items.clone(),
                    _ => return false,
                };
                let rest_raw = state.args[2].clone();
                let idx = match state.data[0] {
                    Value::Integer(n) => n as usize,
                    _ => return false,
                };
                self.builtin_select_attempt(&x_raw, &items, &rest_raw, idx)
            }
            "nth0/3" | "nth1/3" => {
                let base: i64 = if state.name == "nth1/3" { 1 } else { 0 };
                let n_raw = state.args[0].clone();
                let items = match &state.args[1] {
                    Value::List(items) => items.clone(),
                    _ => return false,
                };
                let elem_raw = state.args[2].clone();
                let idx = match state.data[0] {
                    Value::Integer(n) => n as usize,
                    _ => return false,
                };
                let name = state.name.clone();
                self.builtin_nth_attempt(&name, base, &n_raw, &items, &elem_raw, idx)
            }
            "atom_concat/3" => {
                let a1_raw = state.args[0].clone();
                let a2_raw = state.args[1].clone();
                let chars: Vec<char> = match &state.args[2] {
                    Value::Atom(s) => s.chars().collect(),
                    _ => return false,
                };
                let split = match state.data[0] {
                    Value::Integer(n) => n as usize,
                    _ => return false,
                };
                self.builtin_atom_concat_attempt(&a1_raw, &a2_raw, &chars, split)
            }
            "indexed_atom_fact2" => {
                let pred = match state.args.get(0) {
                    Some(Value::Atom(pred)) => pred.clone(),
                    _ => return false,
                };
                let key = match state.args.get(1) {
                    Some(Value::Atom(key)) => key.as_str().to_string(),
                    _ => return false,
                };
                let idx = match state.data.get(0) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                let values = match self.indexed_atom_fact2.get(pred.as_str()).and_then(|table| table.get(key.as_str())) {
                    Some(values) => values,
                    None => return false,
                };
                if idx >= values.len() { return false; }
                if idx + 1 < values.len() {
                    self.choice_points.push(ChoicePoint {
                        next_pc: self.pc,
                        saved_args: self.save_regs(),
                        stack: self.stack.clone(),
                        cp: self.cp,
                        trail_len: self.trail.len(),
                        heap_len: self.heap.len(),
                        builtin_state: Some(BuiltinState {
                            suspended: None,
                            name: "indexed_atom_fact2".to_string(),
                            args: state.args.clone(),
                            data: vec![Value::Integer((idx + 1) as i64)],
                        }),
                        cut_barrier: self.cut_barrier,
                        levels: Vec::new(),
                    });
                }
                let a2 = match self.get_reg_raw("A2") {
                    Some(val) => val,
                    None => return false,
                };
                if self.unify(&a2, &Value::Atom(values[idx].clone().into())) {
                    self.pc += 1; true
                } else { false }
            }
            "dynamic_call" => {
                let key = match state.args.get(0) {
                    Some(Value::Atom(key)) => key.as_str().to_string(),
                    _ => return false,
                };
                let start_idx = match state.data.get(0) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                let cont_pc = match state.data.get(1) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                self.dynamic_call_attempt(key, start_idx, cont_pc)
            }
            "dynamic_retract" => {
                let key = match state.args.get(0) {
                    Some(Value::Atom(key)) => key.as_str().to_string(),
                    _ => return false,
                };
                let pattern = match state.args.get(1) {
                    Some(pattern) => pattern.clone(),
                    _ => return false,
                };
                let start_idx = match state.data.get(0) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                let cont_pc = match state.data.get(1) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                self.dynamic_retract_attempt(key, start_idx, pattern, cont_pc)
            }
            "dynamic_clause" => {
                let key = match state.args.get(0) {
                    Some(Value::Atom(key)) => key.as_str().to_string(),
                    _ => return false,
                };
                let head = match state.args.get(1) {
                    Some(head) => head.clone(),
                    _ => return false,
                };
                let body = match state.args.get(2) {
                    Some(body) => body.clone(),
                    _ => return false,
                };
                let start_idx = match state.data.get(0) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                let cont_pc = match state.data.get(1) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                self.dynamic_clause_attempt(key, start_idx, head, body, cont_pc)
            }
            "current_predicate" => {
                let keys = match state.args.get(0) {
                    Some(Value::List(keys)) => keys.to_vec(),
                    _ => return false,
                };
                let name = match state.args.get(1) {
                    Some(name) => name.clone(),
                    _ => return false,
                };
                let arity = match state.args.get(2) {
                    Some(arity) => arity.clone(),
                    _ => return false,
                };
                let start_idx = match state.data.get(0) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                let cont_pc = match state.data.get(1) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                self.current_predicate_attempt(keys, start_idx, name, arity, cont_pc)
            }
            "dynamic_rule_body" => {
                // Bug-fix batch 1 (B4): resume the body''s suspended solver.
                let cont_pc = match state.data.get(0) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                let clause_cp_depth = match state.data.get(1) {
                    Some(Value::Integer(n)) => *n as usize,
                    _ => return false,
                };
                match state.suspended {
                    Some(gen) => self.dynamic_rule_body_resume(gen, cont_pc, clause_cp_depth),
                    None => false,
                }
            }
            "foreign_results" => {
                let pred_key = match state.args.get(0) {
                    Some(Value::Atom(pred_key)) => pred_key.clone(),
                    _ => return false,
                };
                if self.apply_first_compatible_foreign_result(
                    &pred_key,
                    state.args[1..].to_vec(),
                    state.data,
                ) {
                    self.pc += 1; true
                } else { false }
            }
            _ => false,
        }
    }'.


compile_execute_ext_builtin_to_rust(Code) :-
    Code = '    /// Standard order class: Var < Number < Atom < Compound.
    /// Bool orders as its atom name; the empty list as the atom [].
    /// Structural identity for `==/2` / `\\==/2`, with the same list aliasing
    /// `unify` and `term_compare` already apply (WAM_BACKEND_CONVENTIONS §1):
    /// the atom `[]` IS the empty list, a `[|]/2`/`./2` cons chain IS a native
    /// list cell, and `Str("f/2", _)` IS `Str("f", _)`. Raw `Value: PartialEq`
    /// made `L == []` FALSE whenever `L` came back from a builtin as the
    /// native empty list -- e.g. after `findall(X, Goal, L)` with no solutions.
    fn terms_identical(&self, a: &Value, b: &Value) -> bool {
        let da = self.deref_heap(&self.deref_var(a));
        let db = self.deref_heap(&self.deref_var(b));
        self.identical_derefed(&da, &db)
    }

    fn identical_derefed(&self, da: &Value, db: &Value) -> bool {
        match (da, db) {
            (Value::List(l), Value::Atom(s)) | (Value::Atom(s), Value::List(l))
                if l.is_empty() && s == "[]" => true,
            (Value::List(l), Value::Str(f, args)) | (Value::Str(f, args), Value::List(l))
                if self.is_cons_functor(f) && args.len() == 2 && !l.is_empty() => {
                self.terms_identical(&l[0], &args[0])
                    && self.terms_identical(&Value::list(l[1..].to_vec()), &args[1])
            }
            (Value::List(l1), Value::List(l2)) => {
                l1.len() == l2.len()
                    && l1.iter().zip(l2.iter()).all(|(x, y)| self.terms_identical(x, y))
            }
            (Value::Str(f1, a1), Value::Str(f2, a2)) => {
                if a1.len() != a2.len() { return false; }
                let same_functor = f1 == f2
                    || (self.is_cons_functor(f1) && self.is_cons_functor(f2))
                    || Self::display_functor_name(f1, a1.len())
                        == Self::display_functor_name(f2, a2.len());
                same_functor
                    && a1.iter().zip(a2.iter()).all(|(x, y)| self.terms_identical(x, y))
            }
            _ => da == db,
        }
    }

    fn term_order_class(v: &Value) -> u8 {
        match v {
            Value::Unbound(_) | Value::Ref(_) | Value::Uninit => 0,
            Value::Integer(_) | Value::Float(_) => 1,
            Value::Atom(_) | Value::Bool(_) => 2,
            Value::Str(_, _) => 3,
            Value::List(items) => if items.is_empty() { 2 } else { 3 },
        }
    }

    fn value_atom_name(v: &Value) -> Option<String> {
        match v {
            // De-intern to the NAME (sort-order trap, approach a): ordering must
            // compare atom names, never interned ids. Byte-identical to the
            // pre-intern `s.clone()`.
            Value::Atom(s) => Some(s.as_str().to_string()),
            Value::Bool(true) => Some("true".to_string()),
            Value::Bool(false) => Some("false".to_string()),
            Value::List(items) if items.is_empty() => Some("[]".to_string()),
            _ => None,
        }
    }

    /// Atomic-to-text for atom_concat/atom_length style builtins
    /// (atoms, numbers, booleans; not compounds or variables).
    fn value_atomic_text(v: &Value) -> Option<String> {
        match v {
            Value::Integer(n) => Some(n.to_string()),
            Value::Float(f) => Some(format!("{}", f)),
            other => Self::value_atom_name(other),
        }
    }

    /// Standard order of terms (pragmatic subset shared with sort/2,
    /// msort/2, compare/3 and the @-comparison family). Numbers compare
    /// by value with Float preceding an equal Integer; atoms textually;
    /// compounds by arity, then functor name, then args left to right, a
    /// list being the compound `[|](Head, Tail)` (so a strict prefix
    /// precedes its extension).
    /// Unbound variables order by internal name — stable within a query.
    pub fn term_compare(&self, a: &Value, b: &Value) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        let da = self.deref_heap(&self.deref_var(a));
        let db = self.deref_heap(&self.deref_var(b));
        let ca = Self::term_order_class(&da);
        let cb = Self::term_order_class(&db);
        if ca != cb {
            return ca.cmp(&cb);
        }
        match ca {
            0 => {
                // De-intern to the NAME (sort-order trap): variable order is by
                // internal name, never by interned id.
                let na = match &da { Value::Unbound(n) => n.as_str().to_string(), _ => String::new() };
                let nb = match &db { Value::Unbound(n) => n.as_str().to_string(), _ => String::new() };
                na.cmp(&nb)
            }
            1 => {
                if let (Value::Float(x), Value::Float(y)) = (&da, &db) { return float_order(*x, *y); }
                let fa = match &da { Value::Integer(n) => *n as f64, Value::Float(f) => *f, _ => 0.0 };
                let fb = match &db { Value::Integer(n) => *n as f64, Value::Float(f) => *f, _ => 0.0 };
                match fa.partial_cmp(&fb).unwrap_or(Ordering::Equal) {
                    Ordering::Equal => {
                        let ka = matches!(da, Value::Integer(_)) as u8;
                        let kb = matches!(db, Value::Integer(_)) as u8;
                        ka.cmp(&kb)
                    }
                    o => o,
                }
            }
            2 => {
                let na = Self::value_atom_name(&da).unwrap_or_default();
                let nb = Self::value_atom_name(&db).unwrap_or_default();
                na.cmp(&nb)
            }
            _ => match (&da, &db) {
                (Value::List(l1), Value::List(l2)) => {
                    let n = l1.len().min(l2.len());
                    for i in 0..n {
                        let o = self.term_compare(&l1[i], &l2[i]);
                        if o != Ordering::Equal { return o; }
                    }
                    l1.len().cmp(&l2.len())
                }
                (Value::List(l), Value::Str(f, args))
                    if self.is_cons_functor(f) && args.len() == 2 && !l.is_empty() => {
                    let o = self.term_compare(&l[0], &args[0]);
                    if o != Ordering::Equal { return o; }
                    self.term_compare(&Value::list(l[1..].to_vec()), &args[1])
                }
                (Value::Str(f, args), Value::List(l))
                    if self.is_cons_functor(f) && args.len() == 2 && !l.is_empty() => {
                    let o = self.term_compare(&args[0], &l[0]);
                    if o != Ordering::Equal { return o; }
                    self.term_compare(&args[1], &Value::list(l[1..].to_vec()))
                }
                (Value::Str(f1, a1), Value::Str(f2, a2)) => {
                    match a1.len().cmp(&a2.len()) {
                        Ordering::Equal => {
                            let n1 = Self::display_functor_name(f1, a1.len());
                            let n2 = Self::display_functor_name(f2, a2.len());
                            match n1.cmp(&n2) {
                                Ordering::Equal => {
                                    for i in 0..a1.len() {
                                        let o = self.term_compare(&a1[i], &a2[i]);
                                        if o != Ordering::Equal { return o; }
                                    }
                                    Ordering::Equal
                                }
                                o => o,
                            }
                        }
                        o => o,
                    }
                }
                // A list against a non-cons compound: the list is `[|]/2`
                (Value::List(_), Value::Str(f, args)) => 2usize.cmp(&args.len())
                    .then_with(|| "[|]".cmp(Self::display_functor_name(f, args.len()).as_str())),
                (Value::Str(f, args), Value::List(_)) => args.len().cmp(&2usize)
                    .then_with(|| Self::display_functor_name(f, args.len()).as_str().cmp("[|]")),
                _ => Ordering::Equal,
            },
        }
    }

    /// Borrowing (allocation-free) form of `value_atom_name`, used by the
    /// decorate-sort comparator so an atom-class compare never clones the
    /// atom name. Returns the SAME bytes `value_atom_name` would return.
    fn value_atom_name_ref(v: &Value) -> Option<&str> {
        match v {
            Value::Atom(s) => Some(s.as_str()),
            Value::Bool(true) => Some("true"),
            Value::Bool(false) => Some("false"),
            Value::List(items) if items.is_empty() => Some("[]"),
            _ => None,
        }
    }

    /// Decorate-sort comparator. Produces the SAME standard-order-of-terms
    /// ordering as `term_compare`, but TRUSTS that both operands are already
    /// fully dereferenced -- the invariant the sort/msort/keysort/setof
    /// builtins establish by pre-dereffing each element once (O(n)) before
    /// sorting. It therefore performs NO `deref_heap`/`deref_var` at any level
    /// (the whole re-deref that made `term_compare` O(n log n) inside the
    /// comparator), and compares compound functor names through the id-keyed
    /// `functor_of_sym` (D101/D102) -- byte-identical to `functor_of` but O(1):
    /// the `str(...)`-strip + slash-`rfind` + arity-`parse` reverse-scan was
    /// precomputed once at intern time, so no per-comparison `memrchr` /
    /// `next_match_back` and no functor String allocation occur. `deref_heap`
    /// has already normalised every compound functor to its bare form, so this
    /// is idempotent. Under the `intern` OFF build `functor_of_sym` delegates to
    /// the borrowing `functor_of`.
    pub fn term_compare_derefed(&self, a: &Value, b: &Value) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        let ca = Self::term_order_class(a);
        let cb = Self::term_order_class(b);
        if ca != cb {
            return ca.cmp(&cb);
        }
        match ca {
            0 => {
                let na = match a { Value::Unbound(n) => n.as_str(), _ => "" };
                let nb = match b { Value::Unbound(n) => n.as_str(), _ => "" };
                na.cmp(nb)
            }
            1 => {
                if let (Value::Float(x), Value::Float(y)) = (a, b) { return float_order(*x, *y); }
                let fa = match a { Value::Integer(n) => *n as f64, Value::Float(f) => *f, _ => 0.0 };
                let fb = match b { Value::Integer(n) => *n as f64, Value::Float(f) => *f, _ => 0.0 };
                match fa.partial_cmp(&fb).unwrap_or(Ordering::Equal) {
                    Ordering::Equal => {
                        let ka = matches!(a, Value::Integer(_)) as u8;
                        let kb = matches!(b, Value::Integer(_)) as u8;
                        ka.cmp(&kb)
                    }
                    o => o,
                }
            }
            2 => {
                let na = Self::value_atom_name_ref(a).unwrap_or("");
                let nb = Self::value_atom_name_ref(b).unwrap_or("");
                na.cmp(nb)
            }
            _ => match (a, b) {
                (Value::List(l1), Value::List(l2)) => {
                    let n = l1.len().min(l2.len());
                    for i in 0..n {
                        let o = self.term_compare_derefed(&l1[i], &l2[i]);
                        if o != Ordering::Equal { return o; }
                    }
                    l1.len().cmp(&l2.len())
                }
                (Value::List(l), Value::Str(f, args))
                    if self.is_cons_functor(f) && args.len() == 2 && !l.is_empty() => {
                    let o = self.term_compare_derefed(&l[0], &args[0]);
                    if o != Ordering::Equal { return o; }
                    self.term_compare_derefed(&Value::list(l[1..].to_vec()), &args[1])
                }
                (Value::Str(f, args), Value::List(l))
                    if self.is_cons_functor(f) && args.len() == 2 && !l.is_empty() => {
                    let o = self.term_compare_derefed(&args[0], &l[0]);
                    if o != Ordering::Equal { return o; }
                    self.term_compare_derefed(&args[1], &Value::list(l[1..].to_vec()))
                }
                (Value::Str(f1, a1), Value::Str(f2, a2)) => {
                    match a1.len().cmp(&a2.len()) {
                        Ordering::Equal => {
                            let n1 = Self::functor_of_sym(f1, a1.len());
                            let n2 = Self::functor_of_sym(f2, a2.len());
                            match n1.cmp(n2) {
                                Ordering::Equal => {
                                    for i in 0..a1.len() {
                                        let o = self.term_compare_derefed(&a1[i], &a2[i]);
                                        if o != Ordering::Equal { return o; }
                                    }
                                    Ordering::Equal
                                }
                                o => o,
                            }
                        }
                        o => o,
                    }
                }
                // A list against a non-cons compound: the list is `[|]/2`
                (Value::List(_), Value::Str(f, args)) => 2usize.cmp(&args.len())
                    .then_with(|| "[|]".cmp(Self::functor_of_sym(f, args.len()))),
                (Value::Str(f, args), Value::List(_)) => args.len().cmp(&2usize)
                    .then_with(|| Self::functor_of_sym(f, args.len()).cmp("[|]")),
                _ => Ordering::Equal,
            },
        }
    }

    /// Sort comparator dispatch used by the pre-dereffing sort builtins
    /// (sort/2, msort/2, sort/4, keysort/2, setof). With the `decorate_sort`
    /// feature (default ON) it uses `term_compare_derefed`, trusting the
    /// pre-deref and skipping the per-comparison re-deref/alloc. With the
    /// feature OFF it falls back to `term_compare` (which re-derefs both
    /// operands) so the two builds can be A/B compared. Output is
    /// byte-identical either way -- this is a behaviour-preserving refactor.
    #[cfg(feature = "decorate_sort")]
    #[inline]
    pub fn sort_cmp(&self, a: &Value, b: &Value) -> std::cmp::Ordering {
        self.term_compare_derefed(a, b)
    }
    #[cfg(not(feature = "decorate_sort"))]
    #[inline]
    pub fn sort_cmp(&self, a: &Value, b: &Value) -> std::cmp::Ordering {
        self.term_compare(a, b)
    }

    fn value_is_ground(&self, v: &Value) -> bool {
        match self.deref_heap(&self.deref_var(v)) {
            Value::Unbound(_) => false,
            Value::List(items) => items.iter().all(|i| self.value_is_ground(i)),
            Value::Str(_, args) => args.iter().all(|a| self.value_is_ground(a)),
            _ => true,
        }
    }

    fn raise_builtin_error(&mut self, formal: Value) -> bool {
        self.var_counter += 1;
        let context = Value::Unbound(format!("_MB{}", self.var_counter).into());
        self.thrown_ball = Some(Value::strv(
            "error".to_string(), vec![formal, context]));
        false
    }

    /// Extract the 1-based compound argument used by sort/4. None
    /// means compare the whole term, including Key=0 and out-of-range
    /// keys. Lists expose their head and tail as arguments 1 and 2.
    fn builtin_sort_key(&self, value: &Value, position: usize) -> Option<Value> {
        if position == 0 { return None; }
        let term = self.deref_heap(&self.deref_var(value));
        match &term {
            Value::Str(_, args) if position <= args.len() => {
                Some(self.deref_heap(&self.deref_var(&args[position - 1])))
            }
            Value::List(items) if !items.is_empty() && position == 1 => {
                Some(self.deref_heap(&self.deref_var(&items[0])))
            }
            Value::List(items) if !items.is_empty() && position == 2 => {
                Some(Value::list(items[1..].to_vec()))
            }
            _ => None,
        }
    }

    /// Test list membership by unification. Failed candidates are
    /// unwound; the first successful candidate keeps its bindings.
    fn builtin_unify_member(&mut self, item: &Value, candidates: &[Value]) -> bool {
        for candidate in candidates {
            let mark = self.trail.len();
            if self.unify(item, candidate) { return true; }
            self.unwind_trail_to(mark);
        }
        false
    }

    /// One alternative of between/3 enumeration: bind X to N, leaving a
    /// choice point for N+1..High. Called from the first builtin
    /// dispatch and from resume_builtin on backtrack.
    fn builtin_between_attempt(&mut self, x_raw: &Value, n: i64, high: i64) -> bool {
        if n > high { return false; }
        if n < high {
            self.choice_points.push(ChoicePoint {
                next_pc: self.pc,
                saved_args: self.save_regs(),
                stack: self.stack.clone(),
                cp: self.cp,
                trail_len: self.trail.len(),
                heap_len: self.heap.len(),
                builtin_state: Some(BuiltinState {
                    suspended: None,
                    name: "between/3".to_string(),
                    args: vec![x_raw.clone()],
                    data: vec![Value::Integer(n + 1), Value::Integer(high)],
                }),
                cut_barrier: self.cut_barrier,
                levels: Vec::new(),
            });
        }
        if self.unify(x_raw, &Value::Integer(n)) { self.pc += 1; true } else { false }
    }

    /// One alternative of select/3 over a bound list: unify X with item
    /// idx and Rest with the list minus that item.
    fn builtin_select_attempt(&mut self, x_raw: &Value, items: &[Value], rest_raw: &Value, idx: usize) -> bool {
        if idx >= items.len() { return false; }
        if idx + 1 < items.len() {
            self.choice_points.push(ChoicePoint {
                next_pc: self.pc,
                saved_args: self.save_regs(),
                stack: self.stack.clone(),
                cp: self.cp,
                trail_len: self.trail.len(),
                heap_len: self.heap.len(),
                builtin_state: Some(BuiltinState {
                    suspended: None,
                    name: "select/3".to_string(),
                    args: vec![x_raw.clone(), Value::list(items.to_vec()), rest_raw.clone()],
                    data: vec![Value::Integer((idx + 1) as i64)],
                }),
                cut_barrier: self.cut_barrier,
                levels: Vec::new(),
            });
        }
        let mut rest: Vec<Value> = items.to_vec();
        rest.remove(idx);
        if self.unify(x_raw, &items[idx]) && self.unify(rest_raw, &Value::list(rest)) {
            self.pc += 1; true
        } else { false }
    }

    /// One alternative of nth0/nth1 enumeration with an unbound index.
    /// base is 0 for nth0, 1 for nth1; name carries it through resume.
    fn builtin_nth_attempt(&mut self, name: &str, base: i64, n_raw: &Value, items: &[Value], elem_raw: &Value, idx: usize) -> bool {
        if idx >= items.len() { return false; }
        if idx + 1 < items.len() {
            self.choice_points.push(ChoicePoint {
                next_pc: self.pc,
                saved_args: self.save_regs(),
                stack: self.stack.clone(),
                cp: self.cp,
                trail_len: self.trail.len(),
                heap_len: self.heap.len(),
                builtin_state: Some(BuiltinState {
                    suspended: None,
                    name: name.to_string(),
                    args: vec![n_raw.clone(), Value::list(items.to_vec()), elem_raw.clone()],
                    data: vec![Value::Integer((idx + 1) as i64)],
                }),
                cut_barrier: self.cut_barrier,
                levels: Vec::new(),
            });
        }
        if self.unify(n_raw, &Value::Integer(idx as i64 + base))
            && self.unify(elem_raw, &items[idx]) {
            self.pc += 1; true
        } else { false }
    }

    /// One alternative of atom_concat/3 split enumeration over a bound
    /// third argument (chars is its full character vector).
    fn builtin_atom_concat_attempt(&mut self, a1_raw: &Value, a2_raw: &Value, chars: &[char], split: usize) -> bool {
        if split > chars.len() { return false; }
        if split < chars.len() {
            let whole: String = chars.iter().collect();
            self.choice_points.push(ChoicePoint {
                next_pc: self.pc,
                saved_args: self.save_regs(),
                stack: self.stack.clone(),
                cp: self.cp,
                trail_len: self.trail.len(),
                heap_len: self.heap.len(),
                builtin_state: Some(BuiltinState {
                    suspended: None,
                    name: "atom_concat/3".to_string(),
                    args: vec![a1_raw.clone(), a2_raw.clone(), Value::Atom(whole.into())],
                    data: vec![Value::Integer((split + 1) as i64)],
                }),
                cut_barrier: self.cut_barrier,
                levels: Vec::new(),
            });
        }
        let prefix: String = chars[..split].iter().collect();
        let suffix: String = chars[split..].iter().collect();
        if self.unify(a1_raw, &Value::Atom(prefix.into())) && self.unify(a2_raw, &Value::Atom(suffix.into())) {
            self.pc += 1; true
        } else { false }
    }

    /// Extended builtin dispatch: term ordering, list utilities, atom
    /// and string text operations, integer relations. F#-parity sweep —
    /// every op here is already emitted as builtin_call by the shared
    /// WAM compiler (is_builtin_pred), so missing arms previously failed
    /// closed at runtime.
    fn execute_ext_builtin(&mut self, op: &str, _arity: usize) -> bool {
        use std::cmp::Ordering;
        match op {
            "\\\\=/2" => {
                // Not unifiable: trial-unify, then unwind any bindings.
                let a1 = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                let unified = self.unify(&a1, &a2);
                self.unwind_trail_to(mark);
                if unified { false } else { self.pc += 1; true }
            }
            "\\\\==/2" => {
                let v1 = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let v2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.terms_identical(&v1, &v2) { false } else { self.pc += 1; true }
            }
            "@</2" | "@=</2" | "@>/2" | "@>=/2" => {
                let a1 = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let o = self.term_compare(&a1, &a2);
                let ok = match op {
                    "@</2" => o == Ordering::Less,
                    "@=</2" => o != Ordering::Greater,
                    "@>/2" => o == Ordering::Greater,
                    "@>=/2" => o != Ordering::Less,
                    _ => false,
                };
                if ok { self.pc += 1; true } else { false }
            }
            "compare/3" => {
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let a3 = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                let sym = match self.term_compare(&a2, &a3) {
                    Ordering::Less => "<",
                    Ordering::Equal => "=",
                    Ordering::Greater => ">",
                };
                let a1 = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                if self.unify(&a1, &Value::Atom(sym.to_string().into())) { self.pc += 1; true } else { false }
            }
            "msort/2" | "sort/2" => {
                let list = match self.get_reg_raw("A1").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let mut sorted: Vec<Value> = list.iter()
                    .map(|v| self.deref_heap(&self.deref_var(v)))
                    .collect();
                sorted.sort_by(|a, b| self.sort_cmp(a, b));
                if op == "sort/2" {
                    sorted.dedup_by(|a, b| self.sort_cmp(a, b) == Ordering::Equal);
                }
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.unify(&a2, &Value::list(sorted)) { self.pc += 1; true } else { false }
            }
            "sort/4" => {
                let key_position = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Integer(position)) if position >= 0 => {
                        match usize::try_from(position) {
                            Ok(position) => position,
                            Err(_) => return false,
                        }
                    }
                    _ => return false,
                };
                let order = match self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(order)) => order,
                    _ => return false,
                };
                let (descending, deduplicate) = match order.as_str() {
                    "@<" => (false, true),
                    "@=<" => (false, false),
                    "@>" => (true, true),
                    "@>=" => (true, false),
                    _ => return false,
                };
                let list = match self.get_reg_raw("A3")
                    .map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let mut keyed = Vec::with_capacity(list.len());
                for item in list.iter() {
                    let value = self.deref_heap(&self.deref_var(item));
                    let key = self.builtin_sort_key(&value, key_position);
                    keyed.push((value, key));
                }
                keyed.sort_by(|a, b| {
                    let a_key = a.1.as_ref().unwrap_or(&a.0);
                    let b_key = b.1.as_ref().unwrap_or(&b.0);
                    let ordering = self.sort_cmp(a_key, b_key);
                    if descending { ordering.reverse() } else { ordering }
                });
                if deduplicate {
                    keyed.dedup_by(|a, b| {
                        let a_key = a.1.as_ref().unwrap_or(&a.0);
                        let b_key = b.1.as_ref().unwrap_or(&b.0);
                        self.sort_cmp(a_key, b_key) == Ordering::Equal
                    });
                }
                let sorted = keyed.into_iter()
                    .map(|(value, _)| value)
                    .collect::<Vec<_>>();
                let output = self.get_reg_raw("A4").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::list(sorted)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "keysort/2" => {
                let list = match self.get_reg_raw("A1").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let mut keyed: Vec<(Value, Value)> = Vec::with_capacity(list.len());
                for item in list.iter() {
                    match self.deref_heap(&self.deref_var(item)) {
                        Value::Str(f, args)
                            if args.len() == 2 && Self::display_functor_name(&f, 2) == "-" =>
                            keyed.push((args[0].clone(), Value::Str(f, args))),
                        _ => return false,
                    }
                }
                keyed.sort_by(|a, b| self.sort_cmp(&a.0, &b.0));
                let sorted: Vec<Value> = keyed.into_iter().map(|kv| kv.1).collect();
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.unify(&a2, &Value::list(sorted)) { self.pc += 1; true } else { false }
            }
            "pairs_keys/2" | "pairs_values/2" => {
                let pairs = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let take_keys = op == "pairs_keys/2";
                let (keys, values) = match self.pair_list_columns(&pairs, take_keys, !take_keys) {
                    Some(parts) => parts,
                    None => return false,
                };
                let projected = if op == "pairs_keys/2" { keys } else { values };
                let output = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::list(projected)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "pairs_keys_values/3" => {
                let pairs_raw = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let keys_raw = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let values_raw = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                let pairs = self.deref_heap(&self.deref_var(&pairs_raw));
                if matches!(pairs, Value::Unbound(_)) {
                    let keys = match self.value_as_list(&keys_raw) {
                        Some(items) => items,
                        None => return false,
                    };
                    let values = match self.value_as_list(&values_raw) {
                        Some(items) if items.len() == keys.len() => items,
                        _ => return false,
                    };
                    let zipped: Vec<Value> = keys.into_iter().zip(values)
                        .map(|(key, value)| Value::strv("-".to_string(), vec![key, value]))
                        .collect();
                    let mark = self.trail.len();
                    if self.unify(&pairs_raw, &Value::list(zipped)) {
                        self.pc += 1; true
                    } else {
                        self.unwind_trail_to(mark);
                        false
                    }
                } else {
                    let (keys, values) = match self.pair_list_columns(&pairs_raw, true, true) {
                        Some(parts) => parts,
                        None => return false,
                    };
                    let mark = self.trail.len();
                    if !self.unify(&keys_raw, &Value::list(keys)) {
                        self.unwind_trail_to(mark);
                        return false;
                    }
                    if self.unify(&values_raw, &Value::list(values)) {
                        self.pc += 1; true
                    } else {
                        self.unwind_trail_to(mark);
                        false
                    }
                }
            }
            "memberchk/2" => {
                // First element that unifies wins, deterministically;
                // failed attempts are unwound, the winning binding kept.
                let x = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let list = match self.get_reg_raw("A2").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                for item in list.iter() {
                    let mark = self.trail.len();
                    if self.unify(&x, item) { self.pc += 1; return true; }
                    self.unwind_trail_to(mark);
                }
                false
            }
            "last/2" => {
                let list = match self.get_reg_raw("A1").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) if !items.is_empty() => items,
                    _ => return false,
                };
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let last = list[list.len() - 1].clone();
                if self.unify(&a2, &last) { self.pc += 1; true } else { false }
            }
            "nth0/3" | "nth1/3" => {
                let base: i64 = if op == "nth1/3" { 1 } else { 0 };
                let n_raw = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let list = match self.get_reg_raw("A2").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let elem_raw = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                match self.deref_var(&n_raw) {
                    Value::Integer(n) => {
                        let idx = n - base;
                        if idx < 0 || idx as usize >= list.len() { return false; }
                        let item = list[idx as usize].clone();
                        if self.unify(&elem_raw, &item) { self.pc += 1; true } else { false }
                    }
                    Value::Unbound(_) => self.builtin_nth_attempt(op, base, &n_raw, &list, &elem_raw, 0),
                    _ => false,
                }
            }
            "numlist/3" => {
                let low = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Integer(n)) => n,
                    _ => return false,
                };
                let high = match self.get_reg_raw("A2").map(|v| self.deref_var(&v)) {
                    Some(Value::Integer(n)) => n,
                    _ => return false,
                };
                if low > high { return false; }
                let items: Vec<Value> = (low..=high).map(Value::Integer).collect();
                let a3 = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                if self.unify(&a3, &Value::list(items)) { self.pc += 1; true } else { false }
            }
            "delete/3" => {
                // Keep elements that do NOT unify with A2 (trial-unify,
                // always unwound — matches the no-residual-bindings use).
                let list = match self.get_reg_raw("A1").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let pat = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let mut kept: Vec<Value> = Vec::new();
                for item in list.iter() {
                    let mark = self.trail.len();
                    let matched = self.unify(&pat, item);
                    self.unwind_trail_to(mark);
                    if !matched { kept.push(item.clone()); }
                }
                let a3 = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                if self.unify(&a3, &Value::list(kept)) { self.pc += 1; true } else { false }
            }
            "subtract/3" => {
                let list = match self.get_reg_raw("A1").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let excluded = match self.get_reg_raw("A2").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let kept: Vec<Value> = list.iter()
                    .filter(|item| !excluded.contains(item))
                    .cloned()
                    .collect();
                let a3 = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                if self.unify(&a3, &Value::list(kept)) { self.pc += 1; true } else { false }
            }
            "intersection/3" => {
                let left = match self.get_reg_raw("A1")
                    .map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let right = match self.get_reg_raw("A2")
                    .map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let mark = self.trail.len();
                let mut common = Vec::with_capacity(left.len());
                for item in left.iter() {
                    if self.builtin_unify_member(item, &right) {
                        common.push(item.clone());
                    }
                }
                let output = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                if self.unify(&output, &Value::list(common)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "union/3" => {
                let left = match self.get_reg_raw("A1")
                    .map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let right = match self.get_reg_raw("A2")
                    .map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let mark = self.trail.len();
                let mut union = Vec::with_capacity(left.len() + right.len());
                union.extend(left.iter().cloned());
                for item in right.iter() {
                    if !self.builtin_unify_member(item, &left) {
                        union.push(item.clone());
                    }
                }
                let output = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                if self.unify(&output, &Value::list(union)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "list_to_set/2" => {
                let items = match self.get_reg_raw("A1")
                    .map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let mark = self.trail.len();
                let mut unique = Vec::with_capacity(items.len());
                for item in items.iter() {
                    if !self.builtin_unify_member(item, &unique) {
                        unique.push(item.clone());
                    }
                }
                let output = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.unify(&output, &Value::list(unique)) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "select/3" => {
                let x_raw = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let list = match self.get_reg_raw("A2").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) if !items.is_empty() => items,
                    _ => return false,
                };
                let rest_raw = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                self.builtin_select_attempt(&x_raw, &list, &rest_raw, 0)
            }
            "between/3" => {
                let low = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Integer(n)) => n,
                    _ => return false,
                };
                let high = match self.get_reg_raw("A2").map(|v| self.deref_var(&v)) {
                    Some(Value::Integer(n)) => n,
                    _ => return false,
                };
                let x_raw = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                match self.deref_var(&x_raw) {
                    Value::Integer(x) => {
                        if low <= x && x <= high { self.pc += 1; true } else { false }
                    }
                    Value::Unbound(_) => self.builtin_between_attempt(&x_raw, low, high),
                    _ => false,
                }
            }
            "succ/2" => {
                // Bidirectional natural-number successor: succ(X, Y) iff
                // Y = X + 1, X >= 0, Y >= 1. Reached via the ISO
                // meta-builtin Call fallback (the shared compiler emits
                // call succ/2, not builtin_call).
                let v1 = self.get_reg_raw("A1").map(|v| self.deref_var(&v)).unwrap_or(Value::Uninit);
                let v2 = self.get_reg_raw("A2").map(|v| self.deref_var(&v)).unwrap_or(Value::Uninit);
                match (&v1, &v2) {
                    (Value::Integer(x), _) if *x >= 0 => {
                        let y = Value::Integer(x + 1);
                        if self.unify(&v2, &y) { self.pc += 1; true } else { false }
                    }
                    (Value::Unbound(_), Value::Integer(y)) if *y >= 1 => {
                        let x = Value::Integer(y - 1);
                        if self.unify(&v1, &x) { self.pc += 1; true } else { false }
                    }
                    _ => false,
                }
            }
            "plus/3" => {
                let vals: Vec<Value> = ["A1", "A2", "A3"].iter()
                    .map(|r| self.get_reg_raw(r).map(|v| self.deref_var(&v)).unwrap_or(Value::Uninit))
                    .collect();
                let ints: Vec<Option<i64>> = vals.iter().map(|v| match v {
                    Value::Integer(n) => Some(*n),
                    _ => None,
                }).collect();
                match (ints[0], ints[1], ints[2]) {
                    (Some(a), Some(b), Some(c)) => {
                        if a + b == c { self.pc += 1; true } else { false }
                    }
                    (Some(a), Some(b), None) => {
                        if self.unify(&vals[2], &Value::Integer(a + b)) { self.pc += 1; true } else { false }
                    }
                    (Some(a), None, Some(c)) => {
                        if self.unify(&vals[1], &Value::Integer(c - a)) { self.pc += 1; true } else { false }
                    }
                    (None, Some(b), Some(c)) => {
                        if self.unify(&vals[0], &Value::Integer(c - b)) { self.pc += 1; true } else { false }
                    }
                    _ => false,
                }
            }
            "sum_list/2" | "sumlist/2" | "max_list/2" | "min_list/2" => {
                let list = match self.get_reg_raw("A1").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let mut nums: Vec<f64> = Vec::with_capacity(list.len());
                let mut all_int = true;
                let mut ints: Vec<i64> = Vec::with_capacity(list.len());
                for item in list.iter() {
                    match self.deref_var(item) {
                        Value::Integer(n) => { nums.push(n as f64); ints.push(n); }
                        Value::Float(f) => { nums.push(f); all_int = false; }
                        _ => return false,
                    }
                }
                let result = match op {
                    "sum_list/2" | "sumlist/2" => {
                        if all_int { Value::Integer(ints.iter().fold(0i64, |a, b| a.wrapping_add(*b))) }
                        else { Value::Float(nums.iter().sum()) }
                    }
                    "max_list/2" => {
                        if nums.is_empty() { return false; }
                        if all_int { Value::Integer(*ints.iter().max().unwrap()) }
                        else { Value::Float(nums.iter().cloned().fold(f64::NEG_INFINITY, f64::max)) }
                    }
                    _ => {
                        if nums.is_empty() { return false; }
                        if all_int { Value::Integer(*ints.iter().min().unwrap()) }
                        else { Value::Float(nums.iter().cloned().fold(f64::INFINITY, f64::min)) }
                    }
                };
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.unify(&a2, &result) { self.pc += 1; true } else { false }
            }
            "atom_length/2" | "string_length/2" => {
                let text = match self.get_reg_raw("A1").map(|v| self.deref_var(&v))
                    .as_ref().and_then(Self::value_atomic_text) {
                    Some(t) => t,
                    None => return false,
                };
                let len = Value::Integer(text.chars().count() as i64);
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.unify(&a2, &len) { self.pc += 1; true } else { false }
            }
            "split_string/4" => {
                let text = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .as_ref().and_then(Self::value_atomic_text) {
                    Some(t) => t,
                    None => return false,
                };
                let separators = match self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .as_ref().and_then(Self::value_atomic_text) {
                    Some(t) => t.chars().collect::<Vec<_>>(),
                    None => return false,
                };
                let pads = match self.get_reg_raw("A3")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .as_ref().and_then(Self::value_atomic_text) {
                    Some(t) => t.chars().collect::<Vec<_>>(),
                    None => return false,
                };
                let parts = text
                    .split(|ch| separators.contains(&ch))
                    .map(|part| {
                        Value::Atom(part.trim_matches(|ch| pads.contains(&ch)).to_string().into())
                    })
                    .collect::<Vec<_>>();
                let output = self.get_reg_raw("A4").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::list(parts)) {
                    self.pc += 1;
                    true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "atom_split/3" => {
                let text = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(s)) => s,
                    _ => return false,
                };
                let separator = match self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(s)) => s,
                    _ => return false,
                };
                let mut separator_chars = separator.chars();
                let separator_char = match separator_chars.next() {
                    Some(ch) if separator_chars.next().is_none() => ch,
                    _ => return false,
                };
                let parts = text
                    .split(separator_char)
                    .map(|part| Value::Atom(part.to_string().into()))
                    .collect::<Vec<_>>();
                let output = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if self.unify(&output, &Value::list(parts)) {
                    self.pc += 1;
                    true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "atom_starts_with/2" | "atom_ends_with/2" | "atom_contains/2" => {
                let text = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(s)) => s,
                    _ => return false,
                };
                let fragment = match self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(s)) => s,
                    _ => return false,
                };
                let matched = match op {
                    "atom_starts_with/2" => text.starts_with(fragment.as_str()),
                    "atom_ends_with/2" => text.ends_with(fragment.as_str()),
                    "atom_contains/2" => text.contains(fragment.as_str()),
                    _ => false,
                };
                if matched { self.pc += 1; true } else { false }
            }
            "atom_concat/3" | "string_concat/3" => {
                let v1 = self.get_reg_raw("A1").map(|v| self.deref_var(&v)).unwrap_or(Value::Uninit);
                let v2 = self.get_reg_raw("A2").map(|v| self.deref_var(&v)).unwrap_or(Value::Uninit);
                let t1 = Self::value_atomic_text(&v1);
                let t2 = Self::value_atomic_text(&v2);
                if let (Some(t1), Some(t2)) = (&t1, &t2) {
                    let a3 = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                    let whole = Value::Atom(format!("{}{}", t1, t2).into());
                    return if self.unify(&a3, &whole) { self.pc += 1; true } else { false };
                }
                // Split mode: enumerate prefix/suffix pairs of a bound A3.
                let whole = match self.get_reg_raw("A3").map(|v| self.deref_var(&v))
                    .as_ref().and_then(Self::value_atomic_text) {
                    Some(t) => t,
                    None => return false,
                };
                let chars: Vec<char> = whole.chars().collect();
                let a1_raw = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                let a2_raw = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                self.builtin_atom_concat_attempt(&a1_raw, &a2_raw, &chars, 0)
            }
            "sub_atom/5" => {
                // Deterministic extraction mode: Atom, Before and Length
                // must be bound. Character indexing matches atom_length/2.
                let text = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(text)) => text,
                    _ => return false,
                };
                let before = match self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Integer(n)) if n >= 0 => match usize::try_from(n) {
                        Ok(n) => n,
                        Err(_) => return false,
                    },
                    _ => return false,
                };
                let length = match self.get_reg_raw("A3")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Integer(n)) if n >= 0 => match usize::try_from(n) {
                        Ok(n) => n,
                        Err(_) => return false,
                    },
                    _ => return false,
                };
                let chars: Vec<char> = text.chars().collect();
                let end = match before.checked_add(length) {
                    Some(end) if end <= chars.len() => end,
                    _ => return false,
                };
                let after = match i64::try_from(chars.len() - end) {
                    Ok(after) => after,
                    Err(_) => return false,
                };
                let sub: String = chars[before..end].iter().collect();
                let a4 = self.get_reg_raw("A4").unwrap_or(Value::Uninit);
                let a5 = self.get_reg_raw("A5").unwrap_or(Value::Uninit);
                let mark = self.trail.len();
                if !self.unify(&a4, &Value::Integer(after)) {
                    self.unwind_trail_to(mark);
                    return false;
                }
                if self.unify(&a5, &Value::Atom(sub.into())) {
                    self.pc += 1; true
                } else {
                    self.unwind_trail_to(mark);
                    false
                }
            }
            "string_code/3" => {
                let offset = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Integer(n)) if n >= 1 => match usize::try_from(n - 1) {
                        Ok(i) => i,
                        Err(_) => return false,
                    },
                    _ => return false,
                };
                let text = match self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(s)) => s,
                    _ => return false,
                };
                let code = match text.chars().nth(offset) {
                    Some(ch) => Value::Integer(ch as i64),
                    None => return false,
                };
                let a3 = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                if self.unify(&a3, &code) { self.pc += 1; true } else { false }
            }
            "char_code/2" => {
                let v1 = self.get_reg_raw("A1").map(|v| self.deref_var(&v)).unwrap_or(Value::Uninit);
                match &v1 {
                    Value::Atom(s) if s.chars().count() == 1 => {
                        let code = Value::Integer(s.chars().next().unwrap() as i64);
                        let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                        if self.unify(&a2, &code) { self.pc += 1; true } else { false }
                    }
                    _ => {
                        let code = match self.get_reg_raw("A2").map(|v| self.deref_var(&v)) {
                            Some(Value::Integer(n)) => n,
                            _ => return false,
                        };
                        let ch = match char::from_u32(code as u32) {
                            Some(c) => c,
                            None => return false,
                        };
                        if self.unify(&v1, &Value::Atom(ch.to_string().into())) { self.pc += 1; true } else { false }
                    }
                }
            }
            "atom_chars/2" | "string_chars/2" => {
                let v1 = self.get_reg_raw("A1").map(|v| self.deref_var(&v)).unwrap_or(Value::Uninit);
                if let Some(text) = Self::value_atomic_text(&v1) {
                    let chars: Vec<Value> = text.chars()
                        .map(|c| Value::Atom(c.to_string().into()))
                        .collect();
                    let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                    return if self.unify(&a2, &Value::list(chars)) { self.pc += 1; true } else { false };
                }
                let list = match self.get_reg_raw("A2").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let mut text = String::new();
                for item in list.iter() {
                    match self.deref_var(item) {
                        Value::Atom(s) => text.push_str(&s),
                        _ => return false,
                    }
                }
                if self.unify(&v1, &Value::Atom(text.into())) { self.pc += 1; true } else { false }
            }
            "atom_string/2" | "string_to_atom/2" => {
                // Atoms double as strings in this runtime; both are
                // text-identity conversions in either direction.
                let v1 = self.get_reg_raw("A1").map(|v| self.deref_var(&v)).unwrap_or(Value::Uninit);
                let v2 = self.get_reg_raw("A2").map(|v| self.deref_var(&v)).unwrap_or(Value::Uninit);
                if let Some(t) = Self::value_atomic_text(&v1) {
                    let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                    return if self.unify(&a2, &Value::Atom(t.into())) { self.pc += 1; true } else { false };
                }
                if let Some(t) = Self::value_atomic_text(&v2) {
                    let a1 = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                    return if self.unify(&a1, &Value::Atom(t.into())) { self.pc += 1; true } else { false };
                }
                false
            }
            "upcase_atom/2" | "downcase_atom/2" => {
                let text = match self.get_reg_raw("A1").map(|v| self.deref_var(&v))
                    .as_ref().and_then(Self::value_atomic_text) {
                    Some(t) => t,
                    None => return false,
                };
                let cased = if op == "upcase_atom/2" { text.to_uppercase() } else { text.to_lowercase() };
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.unify(&a2, &Value::Atom(cased.into())) { self.pc += 1; true } else { false }
            }
            "atom_number/2" => {
                let v1 = self.get_reg_raw("A1").map(|v| self.deref_var(&v)).unwrap_or(Value::Uninit);
                match &v1 {
                    Value::Atom(s) => {
                        let num = if let Ok(n) = s.parse::<i64>() {
                            Value::Integer(n)
                        } else if let Ok(f) = s.parse::<f64>() {
                            Value::Float(f)
                        } else {
                            return false;
                        };
                        let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                        if self.unify(&a2, &num) { self.pc += 1; true } else { false }
                    }
                    _ => {
                        let text = match self.get_reg_raw("A2").map(|v| self.deref_var(&v)) {
                            Some(Value::Integer(n)) => n.to_string(),
                            Some(Value::Float(f)) => format!("{}", f),
                            _ => return false,
                        };
                        if self.unify(&v1, &Value::Atom(text.into())) { self.pc += 1; true } else { false }
                    }
                }
            }
            "number_string/2" => {
                // number_string(?Number, ?String): the string arg is A2 (the
                // reverse of atom_number/2). The store adapter parses version /
                // constraint cells this way (split_string then number_string on
                // each field). Atoms double as strings in this runtime.
                let v2 = self.get_reg_raw("A2").map(|v| self.deref_heap(&self.deref_var(&v))).unwrap_or(Value::Uninit);
                if let Some(t) = Self::value_atomic_text(&v2) {
                    let trimmed = t.trim();
                    let num = if let Ok(n) = trimmed.parse::<i64>() {
                        Value::Integer(n)
                    } else if let Ok(f) = trimmed.parse::<f64>() {
                        Value::Float(f)
                    } else {
                        return false;
                    };
                    let a1 = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                    return if self.unify(&a1, &num) { self.pc += 1; true } else { false };
                }
                // Number -> String direction.
                let text = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Integer(n)) => n.to_string(),
                    Some(Value::Float(f)) => format!("{}", f),
                    _ => return false,
                };
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.unify(&a2, &Value::Atom(text.into())) { self.pc += 1; true } else { false }
            }
            "atomic_list_concat/2" => {
                let items = match self.get_reg_raw("A1").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let mut text = String::new();
                for item in items.iter() {
                    match Self::value_atomic_text(&self.deref_var(item)) {
                        Some(t) => text.push_str(&t),
                        None => return false,
                    }
                }
                let a2 = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                if self.unify(&a2, &Value::Atom(text.into())) { self.pc += 1; true } else { false }
            }
            "atomic_list_concat/3" => {
                // Join mode (+List, +Sep, ?Atom) or split mode
                // (?List, +Sep nonempty, +Atom).
                let sep = match self.get_reg_raw("A2").map(|v| self.deref_var(&v))
                    .as_ref().and_then(Self::value_atomic_text) {
                    Some(s) => s,
                    None => return false,
                };
                let v1 = self.get_reg_raw("A1").map(|v| self.deref_heap(&self.deref_var(&v))).unwrap_or(Value::Uninit);
                match v1 {
                    Value::List(items) => {
                        let mut parts: Vec<String> = Vec::with_capacity(items.len());
                        for item in items.iter() {
                            match Self::value_atomic_text(&self.deref_var(item)) {
                                Some(t) => parts.push(t),
                                None => return false,
                            }
                        }
                        let joined = Value::Atom(parts.join(&sep).into());
                        let a3 = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                        if self.unify(&a3, &joined) { self.pc += 1; true } else { false }
                    }
                    Value::Unbound(_) => {
                        if sep.is_empty() { return false; }
                        let whole = match self.get_reg_raw("A3").map(|v| self.deref_var(&v))
                            .as_ref().and_then(Self::value_atomic_text) {
                            Some(t) => t,
                            None => return false,
                        };
                        let parts: Vec<Value> = whole.split(&sep as &str)
                            .map(|p| Value::Atom(p.to_string().into()))
                            .collect();
                        let a1 = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                        if self.unify(&a1, &Value::list(parts)) { self.pc += 1; true } else { false }
                    }
                    _ => false,
                }
            }
            "code_type/2" => {
                // Check-only ASCII classification, matching the LLVM
                // hybrid WAM contract. Enumeration is intentionally absent.
                let code = match self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Integer(code)) if (0..=255).contains(&code) => code as u8,
                    _ => return false,
                };
                let ty = match self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v))) {
                    Some(Value::Atom(ty)) => ty,
                    _ => return false,
                };
                let ok = match ty.as_str() {
                    "alpha" => code.is_ascii_alphabetic(),
                    "alnum" => code.is_ascii_alphanumeric(),
                    "digit" => code.is_ascii_digit(),
                    "upper" => code.is_ascii_uppercase(),
                    "lower" => code.is_ascii_lowercase(),
                    "space" => code.is_ascii_whitespace(),
                    "white" => code == 32 || code == 9,
                    "punct" => code.is_ascii_punctuation(),
                    "graph" => code.is_ascii_graphic(),
                    "ascii" => code.is_ascii(),
                    "csym" => code.is_ascii_alphanumeric() || code == 95,
                    "csymf" => code.is_ascii_alphabetic() || code == 95,
                    "newline" => code == 10,
                    "end_of_line" => code == 10 || code == 13,
                    _ => return false,
                };
                if ok { self.pc += 1; true } else { false }
            }
            "char_type/2" => {
                // +Char mode only; the common type terms. Parameterized
                // forms unify their argument (digit weight, case pairs).
                let ch = match self.get_reg_raw("A1").map(|v| self.deref_var(&v)) {
                    Some(Value::Atom(s)) if s.chars().count() == 1 => s.chars().next().unwrap(),
                    _ => return false,
                };
                let ty = self.get_reg_raw("A2").map(|v| self.deref_heap(&self.deref_var(&v))).unwrap_or(Value::Uninit);
                match &ty {
                    Value::Atom(t) => {
                        let ok = match t.as_str() {
                            "alpha" => ch.is_alphabetic(),
                            "alnum" => ch.is_alphanumeric(),
                            "csym" => ch.is_alphanumeric() || ch == ''_'',
                            "csymf" => ch.is_alphabetic() || ch == ''_'',
                            "space" | "white" => ch.is_whitespace(),
                            "punct" => ch.is_ascii_punctuation(),
                            "graph" => !ch.is_whitespace() && !ch.is_control(),
                            "ascii" => ch.is_ascii(),
                            "upper" => ch.is_uppercase(),
                            "lower" => ch.is_lowercase(),
                            "end_of_line" => (ch as u32) == 10 || (ch as u32) == 13,
                            "newline" => (ch as u32) == 10,
                            _ => return false,
                        };
                        if ok { self.pc += 1; true } else { false }
                    }
                    Value::Str(f, args) if args.len() == 1 => {
                        let name = Self::display_functor_name(f, 1);
                        let arg = args[0].clone();
                        match name.as_str() {
                            "digit" => {
                                match ch.to_digit(10) {
                                    Some(w) => {
                                        if self.unify(&arg, &Value::Integer(w as i64)) {
                                            self.pc += 1; true
                                        } else { false }
                                    }
                                    None => false,
                                }
                            }
                            "to_lower" => {
                                let lo = ch.to_lowercase().next().unwrap_or(ch);
                                if self.unify(&arg, &Value::Atom(lo.to_string().into())) { self.pc += 1; true } else { false }
                            }
                            "to_upper" => {
                                let up = ch.to_uppercase().next().unwrap_or(ch);
                                if self.unify(&arg, &Value::Atom(up.to_string().into())) { self.pc += 1; true } else { false }
                            }
                            "upper" => {
                                if !ch.is_uppercase() { return false; }
                                let lo = ch.to_lowercase().next().unwrap_or(ch);
                                if self.unify(&arg, &Value::Atom(lo.to_string().into())) { self.pc += 1; true } else { false }
                            }
                            "lower" => {
                                if !ch.is_lowercase() { return false; }
                                let up = ch.to_uppercase().next().unwrap_or(ch);
                                if self.unify(&arg, &Value::Atom(up.to_string().into())) { self.pc += 1; true } else { false }
                            }
                            _ => false,
                        }
                    }
                    _ => false,
                }
            }
            "ground/1" => {
                let v = self.get_reg_raw("A1").unwrap_or(Value::Uninit);
                if self.value_is_ground(&v) { self.pc += 1; true } else { false }
            }
            "must_be/2" => {
                let type_value = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                if matches!(&type_value, Value::Unbound(_)) {
                    return self.raise_builtin_error(
                        Value::Atom("instantiation_error".to_string().into()));
                }
                let type_name = match Self::value_atom_name(&type_value) {
                    Some(name) => name,
                    None => return self.raise_builtin_error(Value::strv(
                        "type_error".to_string(),
                        vec![Value::Atom("atom".to_string().into()), type_value],
                    )),
                };
                let value = self.get_reg_raw("A2")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                if matches!(&value, Value::Unbound(_))
                    && type_name != "var" && type_name != "nonvar" {
                    return self.raise_builtin_error(
                        Value::Atom("instantiation_error".to_string().into()));
                }

                let is_atom = Self::value_atom_name(&value).is_some();
                let is_compound = matches!(&value, Value::Str(_, _))
                    || matches!(&value, Value::List(items) if !items.is_empty());
                let ok = match type_name.as_str() {
                    "atom" => is_atom,
                    "integer" => matches!(&value, Value::Integer(_)),
                    "float" => matches!(&value, Value::Float(_)),
                    "number" => value.is_number(),
                    "compound" => is_compound,
                    "var" => matches!(&value, Value::Unbound(_)),
                    "nonvar" => !matches!(&value, Value::Unbound(_) | Value::Uninit),
                    "atomic" => is_atom || value.is_number(),
                    "callable" => is_atom || is_compound,
                    "boolean" => matches!(&value, Value::Bool(_))
                        || matches!(&value, Value::Atom(name)
                            if name == "true" || name == "false"),
                    "list" | "is_list" => matches!(&value, Value::List(_))
                        || matches!(&value, Value::Atom(name) if name == "[]"),
                    "ground" => {
                        if !self.value_is_ground(&value) {
                            return self.raise_builtin_error(
                                Value::Atom("instantiation_error".to_string().into()));
                        }
                        true
                    }
                    _ => return self.raise_builtin_error(Value::strv(
                        "domain_error".to_string(),
                        vec![Value::Atom("type".to_string().into()), type_value],
                    )),
                };
                if ok {
                    self.pc += 1; true
                } else {
                    self.raise_builtin_error(Value::strv(
                        "type_error".to_string(),
                        vec![Value::Atom(type_name.into()), value],
                    ))
                }
            }
            _ => false,
        }
    }'.

compile_execute_meta_builtin_to_rust(Code) :-
    Code = '    /// Execute meta-predicates that require goal evaluation.
    fn execute_meta_builtin(&mut self, op: &str, _arity: usize) -> bool {
        match op {
            "call/1" | "call/2" | "call/3" | "call/4" | "call/5" | "call/6"
            | "call/7" | "call/8" => {
                // §9: the goal of call/1 is an OPAQUE cut scope -- a `!` inside
                // may prune only the call''s own choice points. call_goal_once
                // sets the barrier to the scope entry depth and drops anything
                // the goal leaves behind (first-solution meta-call).
                //
                // Before this arm existed the runtime had NO call/N at all:
                // `execute call/1` found no label and simply failed, so every
                // clause ending in call/1 was dead.
                let base = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                let extra: Vec<Value> = (2.._arity + 1)
                    .map(|i| self.get_reg_raw(&format!("A{}", i))
                        .map(|v| self.deref_var(&v))
                        .unwrap_or(Value::Uninit))
                    .collect();
                let goal = if extra.is_empty() {
                    base
                } else {
                    match self.extend_goal(&base, &extra) {
                        Some(g) => g,
                        None => return false,
                    }
                };
                let saved_pc = self.pc;
                if self.call_goal_once(&goal) {
                    self.pc = saved_pc + 1;
                    true
                } else { false }
            }
            "aggregate_all/3" => self.builtin_aggregate_all(),
            "findall/3" => self.builtin_findall(),
            "ignore/1" => {
                // ignore(G) :- (call(G) -> true ; true). The goal runs as
                // call/1 runs it (call_goal_once): an opaque cut scope with a
                // backtrack floor at the call''s entry depth, first solution
                // only. When it fails, the bindings it made are undone and
                // ignore/1 succeeds; a ball thrown inside it propagates.
                // Before this arm `call ignore/1` found no label and no
                // builtin, so ignore/1 failed.
                let goal = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                let saved_pc = self.pc;
                let trail_mark = self.trail.len();
                let heap_mark = self.heap.len();
                if !self.call_goal_once(&goal) {
                    if self.thrown_ball.is_some() { return false; }
                    // call_goal_once restored the stack and dropped the
                    // goal''s Y-register entries, so this undoes bindings only.
                    self.unwind_trail_to(trail_mark);
                    self.heap.truncate(heap_mark);
                }
                self.pc = saved_pc + 1;
                true
            }
            "\\\\+/1" => {
                // Negation-as-failure using WAM choice point mechanism.
                // Push a choice point that will succeed if the goal fails.
                // If the goal succeeds, cut and fail (negation).
                let goal = self.get_reg_raw("A1");
                let goal = goal.map(|v| self.deref_heap(&v));
                match goal {
                    Some(Value::Str(functor, args)) if functor == "member/2" && args.len() == 2 => {
                        // Fast path for \\+(member(X, List)) — direct list scan,
                        // no choice points, no builtin dispatch overhead.
                        let needle = self.deref_var(&args[0]);
                        let haystack = self.deref_var(&args[1]);
                        let found = match &haystack {
                            Value::List(items) => items.iter().any(|item| {
                                let di = self.deref_var(item);
                                di == needle
                            }),
                            _ => false,
                        };
                        // Negate: if found, \\+ fails; if not found, \\+ succeeds
                        if found { return false; }
                        self.pc += 1;
                        return true;
                    }
                    Some(Value::Str(functor, args)) => {
                        let naf_pc = self.pc;

                        // Push a NAF choice point for general goals.
                        let cp_depth = self.choice_points.len();
                        self.choice_points.push(ChoicePoint {
                            next_pc: 0,
                            stack: self.stack.clone(),
                            saved_args: self.save_regs(),
                            cp: self.cp,
                            trail_len: self.trail.len(),
                            heap_len: self.heap.len(),
                            builtin_state: Some(BuiltinState {
                                suspended: None,
                                name: "naf_succeed".to_string(),
                                args: vec![Value::Integer(naf_pc as i64)],
                                data: vec![],
                            }),
                            cut_barrier: self.cut_barrier,
                            levels: Vec::new(),
                        });

                        let pred_key = format!("{}", functor);
                        let arity = args.len();
                        check_arg_count(arity);
                        for (i, arg) in args.iter().enumerate() {
                            self.set_reg(&format!("A{}", i + 1), arg.clone());
                        }

                        if self.execute_builtin(&pred_key, arity) {
                            self.choice_points.truncate(cp_depth);
                            return false;
                        }
                        // D147: a ball thrown by the goal propagates.
                        if self.thrown_ball.is_some() {
                            self.choice_points.truncate(cp_depth);
                            return false;
                        }

                        // Try as compiled predicate via label dispatch
                        if let Some(&target_pc) = self.labels.get(&pred_key) {
                            self.pc = target_pc;
                            self.cp = 0; // halt sentinel for sub-run
                            let goal_ok = self.run();
                            if goal_ok {
                                // Goal succeeded → \\+ fails.
                                // Remove the NAF choice point and any nested ones.
                                self.choice_points.truncate(cp_depth);
                                return false;
                            }
                            if self.thrown_ball.is_some() {
                                self.choice_points.truncate(cp_depth);
                                return false;
                            }
                            // Goal failed → backtrack will reach our NAF CP
                            // (it may already have been reached by run()''s backtrack)
                        } else {
                            // D147: `\\+ unknown` raises existence_error (the
                            // functor may lack its arity suffix, e.g. a goal
                            // built by extend_goal, so normalise the key).
                            let key = format!("{}/{}",
                                Self::display_functor_name(&functor, arity), arity);
                            if !self.procedure_is_known(&key) {
                                self.choice_points.truncate(cp_depth);
                                return self.unresolved_goal("call", &key);
                            }
                        }

                        // Goal failed entirely. The NAF CP should still be on the stack
                        // (or was already consumed by backtrack). Either way, \\+ succeeds.
                        // Clean up: ensure the NAF CP is removed if still present.
                        if self.choice_points.len() > cp_depth {
                            self.choice_points.truncate(cp_depth);
                        }
                        // Restore state from the NAF CP we pushed
                        // (backtrack may have already done this, but be safe)
                        self.pc = naf_pc + 1;
                        true
                    }
                    _ => false,
                }
            }
            "throw/1" => {
                // ISO throw/1: deep-deref the ball and put it in flight.
                // The run loop sees the failing step with a pending ball
                // and aborts instead of backtracking; the nearest catch/3
                // whose catcher unifies consumes it.
                let ball = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Atom("instantiation_error".to_string().into()));
                self.thrown_ball = Some(ball);
                false
            }
            "catch/3" => {
                // ISO catch/3 (first-solution semantics, like the F# port):
                // snapshot, meta-call the goal; on a thrown ball restore
                // the snapshot, unify the catcher, and run recovery —
                // rethrowing when the catcher does not unify. Mirrors the
                // F# CatcherFrame shape with mutable-state restoration in
                // place of immutable snapshots.
                let catch_pc = self.pc;
                let goal = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                let catcher_raw = self.get_reg_raw("A2").unwrap_or(Value::Uninit);
                let recovery_raw = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                let saved_regs = self.save_regs();
                let trail_mark = self.trail.len();
                let heap_mark = self.heap.len();
                let stack_snapshot = self.stack.clone();
                let cp_depth = self.choice_points.len();
                let saved_cp = self.cp;
                let saved_cut = self.cut_barrier;
                // R-1a (L3): the goal''s nested run may resume only choice
                // points it pushed itself. Without the floor a failing goal
                // backtracked into the CALLER''s clause alternatives from
                // inside the nested run, and catch/3 could not restore them.
                let saved_floor = self.backtrack_floor;
                self.backtrack_floor = cp_depth;
                // R-1e: the goal is opaque to cut, like call/1 (and as
                // call_goal_once does): a `!` inside it prunes back to the
                // catch entry and no further. Before, it truncated to the
                // enclosing clause''s B0 and removed the caller''s choice
                // points. Every exit below restores saved_cut.
                self.cut_barrier = cp_depth;
                let goal_ok = self.call_goal_value(&goal);
                self.backtrack_floor = saved_floor;
                if goal_ok {
                    // Goal succeeded: commit to its first solution
                    // (bindings carry forward) and advance past catch/3.
                    self.choice_points.truncate(cp_depth);
                    self.cp = saved_cp;
                    self.cut_barrier = saved_cut;
                    self.pc = catch_pc + 1;
                    return true;
                }
                match self.thrown_ball.take() {
                    None => {
                        // Plain goal failure: catch/3 fails. Restore the
                        // pre-goal view so partial bindings do not leak.
                        if self.choice_points.len() > cp_depth {
                            self.choice_points.truncate(cp_depth);
                        }
                        self.unwind_trail_to(trail_mark);
                        self.heap.truncate(heap_mark);
                        self.stack = stack_snapshot;
                        self.restore_regs(&saved_regs);
                        self.cp = saved_cp;
                        self.cut_barrier = saved_cut;
                        false
                    }
                    Some(ball) => {
                        if self.choice_points.len() > cp_depth {
                            self.choice_points.truncate(cp_depth);
                        }
                        self.unwind_trail_to(trail_mark);
                        self.heap.truncate(heap_mark);
                        self.stack = stack_snapshot;
                        self.restore_regs(&saved_regs);
                        self.cp = saved_cp;
                        self.cut_barrier = saved_cut;
                        let mark2 = self.trail.len();
                        if self.unify(&catcher_raw, &ball) {
                            let recovery = self.deref_heap(&self.deref_var(&recovery_raw));
                            // R-1a: the recovery goal gets its own floor.
                            let saved_floor = self.backtrack_floor;
                            self.backtrack_floor = self.choice_points.len();
                            let recovery_ok = self.call_goal_value(&recovery);
                            self.backtrack_floor = saved_floor;
                            if recovery_ok {
                                self.pc = catch_pc + 1;
                                true
                            } else { false }
                        } else {
                            // Catcher does not unify: rethrow for an
                            // outer catch frame.
                            self.unwind_trail_to(mark2);
                            self.thrown_ball = Some(ball);
                            false
                        }
                    }
                }
            }
            "maplist/2" | "maplist/3" | "maplist/4" | "maplist/5" => {
                // maplist(Goal, L1, ..., Lk): call Goal extended with the
                // i-th element of every list, for every i. Unbound list
                // arguments are unified with fresh-variable lists of the
                // length determined by the first bound list. Each element
                // call commits to its first solution.
                let nlists = _arity - 1;
                let goal = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                let raw_lists: Vec<Value> = (0..nlists)
                    .map(|j| self.get_reg_raw(&format!("A{}", j + 2)).unwrap_or(Value::Uninit))
                    .collect();
                let mut elems: Vec<Option<Vec<Value>>> = Vec::with_capacity(nlists);
                let mut n: Option<usize> = None;
                for raw in &raw_lists {
                    // deref_list_arg aliases the atom [] (put_constant) with
                    // Value::List -- matching only List used to reject empty
                    // maplist/2 over [] (CONVENTIONS §1, defect 1).
                    match self.deref_list_arg(raw) {
                        Value::List(items) => {
                            match n {
                                Some(len) if len != items.len() => return false,
                                _ => n = Some(items.len()),
                            }
                            elems.push(Some(items.to_vec()));
                        }
                        Value::Unbound(_) => elems.push(None),
                        _ => return false,
                    }
                }
                let n = match n {
                    Some(n) => n,
                    None => return false, // all lists unbound: unbounded
                };
                for j in 0..nlists {
                    if elems[j].is_none() {
                        let fresh: Vec<Value> = (0..n).map(|_| self.fresh_meta_var()).collect();
                        if !self.unify(&raw_lists[j], &Value::list(fresh.clone())) {
                            return false;
                        }
                        elems[j] = Some(fresh);
                    }
                }
                for i in 0..n {
                    let extra: Vec<Value> = (0..nlists)
                        .map(|j| self.deref_var(&elems[j].as_ref().unwrap()[i]))
                        .collect();
                    let g = match self.extend_goal(&goal, &extra) {
                        Some(g) => g,
                        None => return false,
                    };
                    if !self.call_goal_once(&g) { return false; }
                }
                self.pc += 1; true
            }
            "predsort/3" => {
                // predsort(Pred, List, Sorted). Pred(Order, X, Y) binds
                // Order to < / > / =. Capture A3 BEFORE the comparator
                // meta-calls: call_goal_key writes Order/X/Y into A1-A3
                // and a leftover binding would make Unify compare a
                // version term to the sorted list (D61 Go bug 2).
                use std::cmp::Ordering;
                let pred = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                let items = match self.get_reg_raw("A2").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items.to_vec(),
                    _ => return false,
                };
                let out = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                let pred_is_compare = matches!(&pred, Value::Atom(n) if n == "compare");
                let mut idxs: Vec<usize> = (0..items.len()).collect();
                let mut cmp_failed = false;
                idxs.sort_by(|&i, &j| {
                    if cmp_failed { return i.cmp(&j); }
                    let x = items[i].clone();
                    let y = items[j].clone();
                    let ord = if pred_is_compare {
                        self.term_compare(&x, &y)
                    } else {
                        match self.predsort_order(&pred, &x, &y) {
                            Some(o) => o,
                            None => { cmp_failed = true; Ordering::Equal }
                        }
                    };
                    ord.then(i.cmp(&j))
                });
                if cmp_failed { return false; }
                let sorted: Vec<Value> = idxs.iter().map(|&k| items[k].clone()).collect();
                if self.unify(&out, &Value::list(sorted)) { self.pc += 1; true } else { false }
            }
            "include/3" | "exclude/3" => {
                // Filter: keep elements for which the test call succeeds
                // (include) or fails (exclude). Test-call bindings are
                // trial-only and unwound after each element.
                //
                // R0b: capture the output argument A3 BEFORE the element
                // calls, as predsort/3 does. The element goal loads A1..An
                // (call_goal_key, the callee''s put_*, lowered put_reg) and
                // unwind_trail_to restores no A/X register, so A3 read after
                // the loop would be whatever the last element call left there.
                let goal = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                let items = match self.get_reg_raw("A2").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let a3 = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                let keep_on = op == "include/3";
                let mut kept: Vec<Value> = Vec::new();
                for item in items.iter() {
                    let g = match self.extend_goal(&goal, &[self.deref_var(item)]) {
                        Some(g) => g,
                        None => return false,
                    };
                    let mark = self.trail.len();
                    let ok = self.call_goal_once_full_save(&g);
                    self.unwind_trail_to(mark);
                    if !ok && self.thrown_ball.is_some() { return false; }
                    if ok == keep_on { kept.push(item.clone()); }
                }
                if self.unify(&a3, &Value::list(kept)) { self.pc += 1; true } else { false }
            }
            "partition/4" => {
                // R0b: A3/A4 captured before the element calls (see include/3).
                let goal = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                let items = match self.get_reg_raw("A2").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let a3 = self.get_reg_raw("A3").unwrap_or(Value::Uninit);
                let a4 = self.get_reg_raw("A4").unwrap_or(Value::Uninit);
                let mut incl: Vec<Value> = Vec::new();
                let mut excl: Vec<Value> = Vec::new();
                for item in items.iter() {
                    let g = match self.extend_goal(&goal, &[self.deref_var(item)]) {
                        Some(g) => g,
                        None => return false,
                    };
                    let mark = self.trail.len();
                    let ok = self.call_goal_once_full_save(&g);
                    self.unwind_trail_to(mark);
                    if !ok && self.thrown_ball.is_some() { return false; }
                    if ok { incl.push(item.clone()); } else { excl.push(item.clone()); }
                }
                if self.unify(&a3, &Value::list(incl)) && self.unify(&a4, &Value::list(excl)) {
                    self.pc += 1; true
                } else { false }
            }
            "foldl/4" | "foldl/5" => {
                // foldl(Goal, L1[, L2], V0, V): thread an accumulator
                // through per-element calls Goal(X1[, X2], Acc0, Acc1).
                let two_lists = op == "foldl/5";
                let goal = self.get_reg_raw("A1")
                    .map(|v| self.deref_heap(&self.deref_var(&v)))
                    .unwrap_or(Value::Uninit);
                let l1 = match self.get_reg_raw("A2").map(|v| self.deref_list_arg(&v)) {
                    Some(Value::List(items)) => items,
                    _ => return false,
                };
                let l2: Option<Vec<Value>> = if two_lists {
                    match self.get_reg_raw("A3").map(|v| self.deref_list_arg(&v)) {
                        Some(Value::List(items)) if items.len() == l1.len() => Some(items.to_vec()),
                        _ => return false,
                    }
                } else { None };
                let acc0_reg = if two_lists { "A4" } else { "A3" };
                let out_reg = if two_lists { "A5" } else { "A4" };
                let mut acc = self.get_reg_raw(acc0_reg)
                    .map(|v| self.deref_var(&v))
                    .unwrap_or(Value::Uninit);
                // R0b: capture the output argument before the element calls,
                // which load A1..An (see include/3).
                let out = self.get_reg_raw(out_reg).unwrap_or(Value::Uninit);
                for i in 0..l1.len() {
                    let next = self.fresh_meta_var();
                    let mut extra: Vec<Value> = vec![self.deref_var(&l1[i])];
                    if let Some(ref l2v) = l2 {
                        extra.push(self.deref_var(&l2v[i]));
                    }
                    extra.push(acc.clone());
                    extra.push(next.clone());
                    let g = match self.extend_goal(&goal, &extra) {
                        Some(g) => g,
                        None => return false,
                    };
                    if !self.call_goal_once_full_save(&g) { return false; }
                    acc = self.deref_var(&next);
                }
                if self.unify(&out, &acc) { self.pc += 1; true } else { false }
            }
            _ => false,
        }
    }

    /// Append arguments to a callable (call/N semantics for the
    /// maplist/include/foldl family). Atoms become compounds; compound
    /// goals get the extra arguments appended after their own.
    fn extend_goal(&self, base: &Value, extra: &[Value]) -> Option<Value> {
        match base {
            Value::Atom(name) => Some(Value::strv(name.clone(), extra.to_vec())),
            Value::Str(f, args) => {
                let name = Self::display_functor_name(f, args.len());
                let mut all = args.to_vec();
                all.extend_from_slice(extra);
                Some(Value::strv(name, all))
            }
            _ => None,
        }
    }

    fn fresh_meta_var(&mut self) -> Value {
        self.var_counter += 1;
        Value::Unbound(format!("_M{}", self.var_counter).into())
    }

    /// First-solution meta-call used by the maplist family: any choice
    /// points the sub-call leaves behind are discarded (deterministic
    /// commit per element). The environment stack is snapshotted and
    /// restored so a nested `run()` (user comparator, is_v3/1, …) cannot
    /// Deallocate the caller''s Env frame — that is what made
    /// `sort_versions_desc` fail after a successful predsort/3: reverse/2
    /// then ran, but the clause Deallocate found no Env (P3 deb path;
    /// v/3 uses sort/2 and never nested-ran).
    fn call_goal_once(&mut self, goal: &Value) -> bool {
        let cp_depth = self.choice_points.len();
        // §9 barrier-raising context: a meta-called goal is an opaque cut
        // scope, so `!` inside it prunes back to the scope entry and no
        // further. Without this the cut escaped into the enclosing clause.
        let saved_barrier = self.cut_barrier;
        let saved_floor = self.backtrack_floor;
        let stack_snapshot = self.stack.clone();
        let trail_mark = self.trail.len();
        self.cut_barrier = cp_depth;
        // Bound failure-backtracking to this meta-call: if the goal fails, the
        // nested run stops at cp_depth and reports failure rather than
        // consuming the caller''s choice points.
        self.backtrack_floor = cp_depth;
        let ok = self.call_goal_value(goal);
        self.backtrack_floor = saved_floor;
        self.cut_barrier = saved_barrier;
        if self.choice_points.len() > cp_depth {
            self.choice_points.truncate(cp_depth);
        }
        // The nested run allocated its own Env frames and (via
        // PutVariable/GetVariable) pushed Yi-register trail entries that record
        // the OLD value of a Yi in one of THOSE frames. Restoring the stack
        // snapshot below discards those frames and returns every outer Yi to
        // its pre-call value, so those trail entries are redundant. Worse, they
        // are harmful: unwind_trail_to applies a register entry with put_reg,
        // which targets the CURRENT topmost Env frame -- after the restore that
        // is the CALLER''s frame, not the nested one -- so the caller''s own
        // unwind_trail_to (predsort_order, negation, include, forall) would
        // overwrite the caller''s live Yi (e.g. the predsort output variable)
        // with the nested frame''s stale value, and reverse/2 then saw an
        // unbound list and failed. Drop the nested run''s Yi-register trail
        // entries here, keeping binding entries (so predsort_order can still
        // read the comparator''s Order result). Since R0b the trail holds no
        // Ai/Xi entries (trail_binding records Y registers only), so after this
        // filter the tail is binding entries only. A caller that needs its own
        // A/X registers after this call reads them before it (include/3,
        // partition/4, foldl/4,5, predsort/3) or restores them explicitly
        // (predsort_order, catch/3).
        if self.trail.len() > trail_mark {
            let tail = self.trail.split_off(trail_mark);
            for e in tail {
                let is_frame_local_reg = e.register_name()
                    .map_or(false, |r| r.as_bytes().first() == Some(&b''Y''));
                if !is_frame_local_reg {
                    self.trail.push(e);
                }
            }
        }
        self.stack = stack_snapshot;
        ok
    }

    /// R0a (D135): `call_goal_once` for a builtin that reads one of its
    /// argument registers AFTER the call (include/3, exclude/3, partition/4,
    /// foldl/4,5 read their output register once every element is done).
    /// Clause-entry choice points pushed by the goal take the full register
    /// save while it runs, as they did before R0a, so a retry inside the goal
    /// restores that register exactly as before.
    fn call_goal_once_full_save(&mut self, goal: &Value) -> bool {
        let saved = std::mem::replace(&mut self.clause_cp_full_save, true);
        let ok = self.call_goal_once(goal);
        self.clause_cp_full_save = saved;
        ok
    }

    /// Comparator for predsort/3: Pred(Order, X, Y). Saves and restores
    /// A-registers around the meta-call (the comparator writes A1-A3)
    /// and truncates leftover CPs via call_goal_once so a later resolve
    /// failure cannot backtrack into a stale version_lt ITE.
    fn predsort_order(&mut self, pred: &Value, x: &Value, y: &Value) -> Option<std::cmp::Ordering> {
        use std::cmp::Ordering;
        let order = self.fresh_meta_var();
        let g = self.extend_goal(pred, &[order.clone(), x.clone(), y.clone()])?;
        let trail_mark = self.trail.len();
        let saved = self.save_regs();
        let ok = self.call_goal_once(&g);
        self.restore_regs(&saved);
        if !ok {
            self.unwind_trail_to(trail_mark);
            return None;
        }
        let atom = match self.deref_heap(&self.deref_var(&order)) {
            Value::Atom(s) => s,
            _ => {
                self.unwind_trail_to(trail_mark);
                return None;
            }
        };
        let o = match atom.as_str() {
            "<" => Ordering::Less,
            ">" => Ordering::Greater,
            _ => Ordering::Equal,
        };
        self.unwind_trail_to(trail_mark);
        Some(o)
    }

    /// Predicates the shared WAM compiler emits as Call/Execute (no
    /// is_builtin_pred entry) but that this runtime implements as
    /// builtins. Mirrors the F# isIsoMetaBuiltin routing.
    ///
    /// No longer a gate: Call/Execute now fall back to the whole builtin
    /// table (WAM_BACKEND_CONVENTIONS §7). Kept as documentation of the
    /// three names that used to be the ONLY ones routed.
    #[allow(dead_code)]
    fn is_iso_meta_builtin(pred: &str) -> bool {
        matches!(pred, "catch/3" | "throw/1" | "succ/2")
    }

    /// §7: "a builtin the runtime genuinely does not implement should still
    /// fail loudly enough to find". Since D147 an undefined predicate is
    /// told apart from one that merely FAILED (procedure_is_known) and raises
    /// existence_error (unresolved_goal); this opt-in diagnostic
    /// (UW_WAM_WARN_UNKNOWN) remains for known goals that fail by name and
    /// for the unknown(fail) policy.
    fn warn_unresolved_goal(form: &str, pred: &str) {
        if std::env::var_os("UW_WAM_WARN_UNKNOWN").is_some() {
            eprintln!("[wam_rust] {} of unresolved goal {} failed", form, pred);
        }
    }

    /// Meta-call a goal VALUE (catch/3 goal and recovery, callable
    /// terms). Atoms true/fail are inlined; other goals dispatch to the
    /// builtin table first, then to a labelled predicate via a sub-run
    /// (the same architecture as the general negation path). Returns
    /// the first solution; on a thrown ball it returns false with the
    /// ball left in flight for the caller to inspect.
    fn call_goal_value(&mut self, goal: &Value) -> bool {
        match goal {
            Value::Atom(name) if name == "true" => true,
            Value::Atom(name) if name == "fail" || name == "false" => false,
            Value::Atom(name) if name == "!" => {
                // Cut inside a meta-call: local to the enclosing opaque scope,
                // whose entry depth call_goal_once parked in cut_barrier.
                self.choice_points.truncate(self.cut_barrier);
                true
            }
            Value::Str(f, args) if args.len() == 2
                && Self::display_functor_name(f, 2) == "," => {
                let a = self.deref_heap(&self.deref_var(&args[0]));
                let b = self.deref_heap(&self.deref_var(&args[1]));
                let depth = self.choice_points.len();
                if !self.call_goal_value(&a) { return false; }
                if self.call_goal_value(&b) { return true; }
                if self.thrown_ball.is_some() { return false; }
                // The right conjunct failed. If the left one left choice
                // points behind we would have to retry it -- which this
                // structural meta-call cannot do (the alternatives live in the
                // interpreter, not in this walk). Refuse loudly rather than
                // report a first-solution answer as if it were the only one.
                if self.choice_points.len() > depth {
                    eprintln!("[wam_rust] call/1: cannot retry a nondeterministic \
left conjunct; conjunction reported as failed (first-solution meta-call)");
                }
                false
            }
            Value::Str(f, args) if args.len() == 2
                && Self::display_functor_name(f, 2) == ";" => {
                let a = self.deref_heap(&self.deref_var(&args[0]));
                // ( C -> T ; E ): the condition is its own opaque scope.
                if let Value::Str(cf, cargs) = &a {
                    if cargs.len() == 2 && Self::display_functor_name(cf, 2) == "->" {
                        let cond = self.deref_heap(&self.deref_var(&cargs[0]));
                        let then = self.deref_heap(&self.deref_var(&cargs[1]));
                        let els = self.deref_heap(&self.deref_var(&args[1]));
                        let mark = self.trail.len();
                        if self.call_goal_once(&cond) {
                            return self.call_goal_value(&then);
                        }
                        self.unwind_trail_to(mark);
                        // A ball thrown by the condition propagates; the
                        // else branch must not run (D147).
                        if self.thrown_ball.is_some() { return false; }
                        return self.call_goal_value(&els);
                    }
                }
                let mark = self.trail.len();
                if self.call_goal_value(&a) { return true; }
                self.unwind_trail_to(mark);
                if self.thrown_ball.is_some() { return false; }
                let b = self.deref_heap(&self.deref_var(&args[1]));
                self.call_goal_value(&b)
            }
            Value::Str(f, args) if args.len() == 2
                && Self::display_functor_name(f, 2) == "->" => {
                let cond = self.deref_heap(&self.deref_var(&args[0]));
                let then = self.deref_heap(&self.deref_var(&args[1]));
                if self.call_goal_once(&cond) {
                    self.call_goal_value(&then)
                } else { false }
            }
            Value::Str(f, args) if args.len() == 1
                && Self::display_functor_name(f, 1) == "\\\\+" => {
                let inner = self.deref_heap(&self.deref_var(&args[0]));
                let mark = self.trail.len();
                let ok = self.call_goal_once(&inner);
                self.unwind_trail_to(mark);
                // D147: `\\+ G` where G throws propagates the ball (SWI), it
                // does not succeed.
                !ok && self.thrown_ball.is_none()
            }
            Value::Atom(name) => {
                let key = format!("{}/0", name);
                self.call_goal_key(&key, 0, &[])
            }
            Value::Str(functor, args) => {
                let arity = args.len();
                let name = Self::display_functor_name(functor, arity);
                let key = format!("{}/{}", name, arity);
                let dargs: Vec<Value> = args.iter().map(|a| self.deref_var(a)).collect();
                self.call_goal_key(&key, arity, &dargs)
            }
            _ => false,
        }
    }

    fn call_goal_key(&mut self, key: &str, arity: usize, args: &[Value]) -> bool {
        check_arg_count(args.len());
        for (i, arg) in args.iter().enumerate() {
            self.set_reg(&format!("A{}", i + 1), arg.clone());
        }
        let saved_pc = self.pc;
        if key == "retract/1" {
            return self.dynamic_retract_call(saved_pc);
        }
        if key == "clause/2" {
            return self.dynamic_clause_call(saved_pc);
        }
        if key == "current_predicate/1" {
            return self.current_predicate_call(saved_pc);
        }
        if self.execute_builtin(key, arity) {
            self.pc = saved_pc;
            return true;
        }
        if self.thrown_ball.is_some() {
            return false;
        }
        if let Some(&target_pc) = self.labels.get(key) {
            let saved_cp = self.cp;
            self.pc = target_pc;
            self.cp = 0; // halt sentinel for the sub-run
            let ok = self.run();
            self.cp = saved_cp;
            self.pc = saved_pc;
            return ok;
        }
        if self.dynamic_call(key, saved_pc) {
            self.pc = saved_pc;
            return true;
        }
        // D147: unknown procedure -> existence_error (call/N, catch/3, ...).
        self.unresolved_goal("call", key)
    }'.

% =====================================================================
% D147: unknown procedures raise existence_error (SWI unknown=error)
% =====================================================================
%
% A by-name call (Call/Execute with no label, a meta-call through
% call_goal_key / meta_call_first, a builtin_call no family implements, a
% lowered call with no label) whose name nothing defines used to FAIL
% silently, so `->`/`\+` took the wrong branch. It now raises
% error(existence_error(procedure, Name/Arity), context(Caller, _)) as
% SWI-Prolog does with its default `unknown` flag. "Defined" means any of:
% a WAM label, a predicate of the compiled program (any class: lowered,
% native, fact table, failed stub; crate::program_predicate_known), a
% `:- dynamic` declaration of the source (also program_predicate_known), a
% dynamic predicate touched at run time (dynamic_db / dynamic_known), a
% registered foreign predicate, or a name the builtin dispatch implements
% (is_runtime_builtin, generated from the builtin families' own code). Only
% a name outside all of them is unknown. The policy is the crate constant
% UNKNOWN_PROCEDURE_FLAG (generator option unknown(error|warning|fail), or
% the generating process's `unknown` flag), overridable at run time with
% UW_WAM_UNKNOWN=error|warning|fail.

%% rust_runtime_builtin_names(-Names) is det.
%  Every Rust string literal of the form "Name/Arity" (as Rust source text,
%  escapes kept) in the builtin family code, plus the names the core
%  dispatch and the Call/Execute arms handle themselves. Over-inclusion
%  (a literal that is not a match arm) only makes a name "known", i.e. keeps
%  the old silent failure for it; it can never raise a spurious error.
rust_runtime_builtin_names(Names) :-
    rust_builtin_family_codes(Families),
    findall(Lit,
            ( member(_-Code, Families),
              atom_codes(Code, Cs),
              rust_pi_string_literal(Cs, Lit) ),
            Lits),
    Core = ["true/0", "fail/0", "!/0", "=/2", "retract/1", "clause/2",
            "current_predicate/1", "assert/1", "read_term/2"],
    append(Core, Lits, All),
    sort(All, Names).

%  rust_pi_string_literal(+Codes, -Literal) is nondet: the body text of each
%  Rust string literal in Codes that ends in /<digits>. Char literals
%  ('"', '\'') are skipped so they cannot open a string.
rust_pi_string_literal(Cs, Lit) :-
    rust_string_literals(Cs, Bodies),
    member(Body, Bodies),
    rust_pi_body(Body),
    string_codes(Lit, Body).

% (39 = quote, 92 = backslash, 34 = double quote)
rust_string_literals([], []).
rust_string_literals([39, 92, _, 39|T], Ls) :- !, rust_string_literals(T, Ls).
rust_string_literals([39, C, 39|T], Ls) :- C \== 92, !, rust_string_literals(T, Ls).
rust_string_literals([34|T], [Body|Ls]) :- !,
    rust_string_body(T, Body, Rest),
    rust_string_literals(Rest, Ls).
rust_string_literals([_|T], Ls) :- rust_string_literals(T, Ls).

rust_string_body([], [], []).
rust_string_body([34|T], [], T) :- !.
rust_string_body([92, C|T], [92, C|B], R) :- !, rust_string_body(T, B, R).
rust_string_body([C|T], [C|B], R) :- rust_string_body(T, B, R).

rust_pi_body(Body) :-
    append(Name, [0'/|Digits], Body),
    Name \== [],
    Digits \== [],
    forall(member(D, Digits), code_type(D, digit)),
    !.

compile_unknown_procedure_to_rust(Code) :-
    rust_runtime_builtin_names(Names),
    findall(Line,
            ( member(N, Names), format(string(Line), '            "~w",', [N]) ),
            Lines0),
    atomic_list_concat(Lines0, '\n', NameLines),
    format(string(Code),
'    /// D147: true when the builtin dispatch (execute_builtin\'s core arms and
    /// families, plus the names the Call/Execute arms intercept) implements
    /// `key`. Generated from the families\' own "Name/Arity" literals.
    pub fn is_runtime_builtin(key: &str) -> bool {
        static NAMES: OnceLock<HashSet<&\'static str>> = OnceLock::new();
        NAMES.get_or_init(|| [
~w
        ].into_iter().collect()).contains(key)
    }

    /// D147: SWI-Prolog\'s `unknown` flag for this program: "error"
    /// (default), "warning" or "fail". Fixed at generation time
    /// (crate::UNKNOWN_PROCEDURE_FLAG); UW_WAM_UNKNOWN=error|warning|fail
    /// overrides it at run time.
    pub fn unknown_procedure_policy() -> &\'static str {
        static POLICY: OnceLock<&\'static str> = OnceLock::new();
        POLICY.get_or_init(|| match std::env::var("UW_WAM_UNKNOWN").as_deref() {
            Ok("error") => "error",
            Ok("warning") => "warning",
            Ok("fail") => "fail",
            _ => crate::UNKNOWN_PROCEDURE_FLAG,
        })
    }

    /// D147: does anything define the procedure `key` ("name/arity")?
    pub fn procedure_is_known(&self, key: &str) -> bool {
        Self::is_runtime_builtin(key)
            || self.labels.contains_key(key)
            || self.dynamic_db.contains_key(key)
            || self.dynamic_known.contains(key)
            || self.foreign_predicates.contains(key)
            || crate::program_predicate_known(key)
    }

    /// D147: the predicate whose WAM code holds `pc` (the entry label with
    /// the largest pc not above it), as "name/arity".
    fn predicate_at_pc(&self, pc: usize) -> Option<String> {
        Self::predicate_at_pc_in(&self.labels, pc)
    }

    /// `predicate_at_pc` over a label table (the cell machine keeps its own).
    fn predicate_at_pc_in(labels: &HashMap<String, usize>, pc: usize) -> Option<String> {
        let mut best: Option<(usize, &String)> = None;
        for (name, &lpc) in labels.iter() {
            if lpc > pc || name.starts_with("L_") { continue; }
            let is_pi = name.rsplit_once(\'/\')
                .map_or(false, |(n, a)| !n.is_empty() && a.parse::<usize>().is_ok());
            if !is_pi { continue; }
            if best.map_or(true, |(b, _)| lpc > b) { best = Some((lpc, name)); }
        }
        best.map(|(_, n)| n.clone())
    }

    /// D147: `Name/Arity` as a term, from a "name/arity" key.
    fn indicator_term(key: &str) -> Value {
        let (name, arity) = match key.rsplit_once(\'/\') {
            Some((n, a)) => (n, a.parse::<i64>().unwrap_or(0)),
            None => (key, 0),
        };
        Value::strv("//2".to_string(),
            vec![Value::Atom(name.to_string().into()), Value::Integer(arity)])
    }

    /// D147: a by-name goal nothing resolved. A KNOWN procedure (a builtin
    /// that failed, an empty dynamic predicate, ...) just fails, as before;
    /// an unknown one follows the `unknown` policy. Always returns false.
    fn unresolved_goal(&mut self, form: &str, key: &str) -> bool {
        if self.thrown_ball.is_some() { return false; }
        if self.procedure_is_known(key) {
            Self::warn_unresolved_goal(form, key);
            return false;
        }
        let caller = self.predicate_at_pc(self.pc);
        self.raise_unknown_procedure(form, key, caller.as_deref())
    }

    /// D147: the no-label branch of a LOWERED call/execute of `key` from the
    /// lowered predicate `caller`. Always returns false.
    pub fn unresolved_lowered_call(&mut self, key: &str, caller: &str) -> bool {
        if self.thrown_ball.is_some() || self.procedure_is_known(key) {
            return false;
        }
        let caller = if caller.is_empty() { None } else { Some(caller) };
        self.raise_unknown_procedure("lowered call", key, caller)
    }

    /// D147: apply the `unknown` policy to the unknown procedure `key`.
    /// "error": put error(existence_error(procedure, Name/Arity),
    /// context(Caller, _)) in flight (SWI-Prolog\'s shape; Caller is the
    /// predicate holding the call, unbound when not known).
    fn raise_unknown_procedure(&mut self, form: &str, key: &str, caller: Option<&str>) -> bool {
        match Self::unknown_procedure_policy() {
            "fail" => {
                Self::warn_unresolved_goal(form, key);
                false
            }
            "warning" => {
                eprintln!("Warning: Unknown procedure: {}", key);
                false
            }
            _ => {
                self.var_counter += 1;
                let ctx_tail = Value::Unbound(format!("_UP{}", self.var_counter).into());
                let ctx_head = match caller {
                    Some(c) => Self::indicator_term(c),
                    None => {
                        self.var_counter += 1;
                        Value::Unbound(format!("_UP{}", self.var_counter).into())
                    }
                };
                let formal = Value::strv("existence_error/2".to_string(),
                    vec![Value::Atom("procedure".to_string().into()), Self::indicator_term(key)]);
                let context = Value::strv("context/2".to_string(), vec![ctx_head, ctx_tail]);
                self.thrown_ball = Some(Value::strv("error/2".to_string(), vec![formal, context]));
                false
            }
        }
    }

    /// D147: SWI-Prolog\'s message for an uncaught unknown-procedure error
    /// (`Unknown procedure: name/arity`), for drivers that report an
    /// uncaught ball; None for any other ball or none.
    pub fn unknown_procedure_message(&self) -> Option<String> {
        let ball = self.thrown_ball.as_ref()?;
        if let Value::Str(f, args) = ball {
            if Self::display_functor_name(f, args.len()) == "error" && args.len() == 2 {
                if let Value::Str(ef, eargs) = &args[0] {
                    if Self::display_functor_name(ef, eargs.len()) == "existence_error"
                        && eargs.len() == 2
                        && matches!(&eargs[0], Value::Atom(p) if p == "procedure")
                    {
                        if let Value::Str(sf, sargs) = &eargs[1] {
                            if sargs.len() == 2 && Self::display_functor_name(sf, 2) == "/" {
                                return Some(format!("Unknown procedure: {}/{}",
                                    sargs[0], sargs[1]));
                            }
                        }
                    }
                }
            }
        }
        None
    }', [NameLines]).


compile_resume_naf_to_rust(Code) :-
    Code = ''.

compile_eval_arith_to_rust(Code) :-
    Code = '    /// Evaluate an arithmetic expression to a float.
    /// TODO: Implement a dual integer/float arithmetic path for better performance and precision.
    fn eval_arith(&self, expr: &Value) -> Option<f64> {
        match expr {
            Value::Integer(n) => Some(*n as f64),
            Value::Float(f) => Some(*f),
            Value::Ref(addr) => {
                // Dereference heap structure
                let derefed = self.deref_heap(expr);
                if let Value::Str(op, args) = &derefed {
                    self.eval_arith_compound(op, args)
                } else {
                    self.eval_arith(&derefed)
                }
            }
            Value::Str(op, args) => self.eval_arith_compound(op, args),
            Value::Unbound(_) => {
                // A bound placeholder variable (e.g. the embedded arg of a
                // nested expression +(+(A,B),C)) derefs through the binding
                // table to the real subterm. Without this it fell to None and
                // any depth>=2 arithmetic failed.
                let d = self.deref_var(expr);
                if d == *expr { None } else { self.eval_arith(&d) }
            }
            Value::Atom(name) => {
                // Try register dereference
                if name.starts_with(\'A\') || name.starts_with(\'X\') || name.starts_with(\'Y\') {
                    self.get_reg(name).and_then(|v| self.eval_arith(&v))
                } else if let Ok(n) = name.parse::<f64>() {
                    Some(n)
                } else { None }
            }
            _ => None,
        }
    }

    fn eval_arith_compound(&self, op: &str, args: &[Value]) -> Option<f64> {
        // Strip arity suffix from functor (e.g. "+/2" -> "+"). Only a
        // trailing `/<digits>`: a bare `/` or `//` (a term copied out with
        // its bare functor name, e.g. across the heap-cell machine\'s
        // bridge) is the operator itself, not `""` or `/`.
        let bare_op = match op.rfind(''/'') {
            Some(slash) if slash > 0 && op.len() > slash + 1
                && op[slash + 1..].bytes().all(|b| b.is_ascii_digit()) => &op[..slash],
            _ => op,
        };
        if args.len() == 2 {
            let a = self.eval_arith(&args[0])?;
            let b = self.eval_arith(&args[1])?;
            match bare_op {
                "+" => Some(a + b),
                "-" => Some(a - b),
                "*" => Some(a * b),
                "/" if b != 0.0 => Some(a / b),
                "//" if b != 0.0 => Some((a / b).trunc()),
                "mod" if b != 0.0 => {
                    let remainder = a % b;
                    if remainder != 0.0
                        && (remainder.is_sign_negative() != b.is_sign_negative())
                    {
                        Some(remainder + b)
                    } else {
                        Some(remainder)
                    }
                }
                "**" => Some(a.powf(b)),
                _ => None,
            }
        } else if args.len() == 1 {
            let a = self.eval_arith(&args[0])?;
            match bare_op {
                "-" => Some(-a),
                "abs" => Some(a.abs()),
                _ => None,
            }
        } else { None }
    }'.

% ============================================================================
% ASSEMBLY: Combine Phase 2 + Phase 3 into complete runtime
% ============================================================================

%% compile_wam_runtime_to_rust(+Options, -RustCode)
%  Generates the complete impl WamState block with step(), run(),
%  backtrack(), and all helper methods.
compile_wam_runtime_to_rust(Options, RustCode) :-
    compile_step_wam_to_rust(Options, StepCode),
    compile_wam_helpers_to_rust(Options, HelpersCode),
    format(string(RustCode),
'impl WamState {
~w

~w
}', [StepCode, HelpersCode]).

% ============================================================================
% WAM PREDICATE WRAPPER: Compile a Prolog predicate via WAM to Rust
% ============================================================================

%% compile_wam_predicate_to_rust(+Pred/Arity, +WamCode, +Options, -RustCode)
%  Given WAM compiled code for a predicate, generate a Rust wrapper function
%  that creates instruction data and executes it via the WAM runtime.
compile_wam_predicate_to_rust(Pred/Arity, WamCode, Options, RustCode) :-
    atom_string(Pred, PredStr),
    % Foreign-lowered kernel wrappers keep the bare predicate name: they are
    % the project's public entry points (imported as `use crate::pred;` by
    % consumers, e.g. tests/test_wam_rust_runtime.pl's integration test).
    % Generic WAM wrappers keep the arity-suffixed name so same-name
    % predicates of different arities (read_term_from_atom/2 vs /3 in
    % runtime-parser mode) don't collide.
    (   option(foreign_lowering(ForeignSpecForName), Options),
        rust_foreign_spec(Pred/Arity, ForeignSpecForName, _, _)
    ->  rust_safe_function_name(Pred, FuncName)
    ;   rust_safe_function_name(Pred/Arity, FuncName)
    ),
    build_rust_wam_arg_list(Arity, ArgList),
    build_rust_wam_arg_setup(Arity, ArgSetup),
    foreign_wrapper_setup(Pred/Arity, WamCode, Options, InstrSetup, ForeignSetup, RunExpr),
    % T7: consult the compile-time parallel-aggregate gate (cost machinery).
    % Gated behind parallel_aggregates(true); otherwise AggAnno = '' and output
    % is byte-identical to before.
    rust_predicate_parallel_decision(Pred/Arity, Options, ParDecision),
    rust_parallel_annotation(ParDecision, AggAnno),
    format(string(RustCode),
'/// WAM-compiled predicate: ~w/~w
/// Compiled via WAM for predicates that resist native lowering.
~wpub fn ~w(~w) -> bool {
    use std::collections::HashMap;
~w
~w
~w
    ~w
}', [PredStr, Arity, AggAnno, FuncName, ArgList, InstrSetup, ForeignSetup, ArgSetup, RunExpr]).

% --- T7 compile-time parallel-aggregate gate --------------------------------
%
% First codegen consumer of the cost machinery: decide, per predicate, whether
% any forkable aggregate (findall/aggregate_all/bagof/setof) in its clause
% bodies is worth parallelising, and annotate the generated function so the
% phase-2 runtime can dispatch on it. Decision-only here — no semantics change.
% Feature-gated by parallel_aggregates(true) (default off → no output change).
% Fully defensive: any failure (module not loaded, no source, no aggregate)
% degrades to `sequential` and emits nothing.

rust_predicate_parallel_decision(Pred/Arity, Options, Decision) :-
    (   option(parallel_aggregates(true), Options),
        catch(rust_pred_par_decision(Pred/Arity, Options, D), _, fail)
    ->  Decision = D
    ;   Decision = sequential
    ).

rust_pred_par_decision(Pred/Arity, Options, Decision) :-
    option(module_name(Mod0), Options, user),
    ( atom(Mod0) -> Module = Mod0 ; Module = user ),
    functor(Head, Pred, Arity),
    findall(Body, clause(Module:Head, Body), Bodies),
    Bodies \== [],
    collect_forkable_generators(Bodies, Gens),
    Gens \== [],
    build_cost_model(Module, Model),
    (   member(Gen, Gens),
        goal_parallel_decision(Gen, Model, parallel)
    ->  goal_cost_tier(Gen, Model, Tier),
        Decision = parallel(Tier)
    ;   Decision = sequential
    ).

% Collect the generator goals of every forkable aggregate appearing anywhere in
% the given clause bodies.
collect_forkable_generators(Bodies, Gens) :-
    findall(Gen,
            ( member(B, Bodies),
              body_subgoal(B, G),
              nonvar(G),
              forkable_aggregate(G, _Tmpl, Gen) ),
            Gens0),
    sort(Gens0, Gens).

% Enumerate sub-goals of a body, descending through control constructs.
body_subgoal(G, _) :- var(G), !, fail.
body_subgoal((A, B), S) :- !, ( body_subgoal(A, S) ; body_subgoal(B, S) ).
body_subgoal((A ; B), S) :- !, ( body_subgoal(A, S) ; body_subgoal(B, S) ).
body_subgoal((A -> B), S) :- !, ( body_subgoal(A, S) ; body_subgoal(B, S) ).
body_subgoal((A *-> B), S) :- !, ( body_subgoal(A, S) ; body_subgoal(B, S) ).
body_subgoal(\+ A, S) :- !, body_subgoal(A, S).
body_subgoal(G, G).

rust_parallel_annotation(parallel(Tier), Anno) :- !,
    format(atom(Anno),
           '/// T7: parallel-eligible aggregate (cost gate tier: ~w)~n', [Tier]).
rust_parallel_annotation(_, '').

% --- T7 route-1 injection: native par_collect wrapper -----------------------
%
% When a predicate's single clause body IS a parallel-eligible forkable
% aggregate, emit it as a native Rust function that calls the runtime
% orchestrator par_collect over two synthesised helper predicates
% (__par_enum_*/1, __par_body_*/2) and reduces by aggregate type. The helpers
% are returned to the caller to add to the project's compile set (they become
% ordinary WAM predicate functions). Fails (predicate compiled normally) unless
% the clause is a single forkable aggregate that splits and the gate says
% parallel. Gated by parallel_aggregates(true).

rust_parallel_aggregate_wrapper(QPI, Options, Helpers, WrapperRust) :-
    option(parallel_aggregates(true), Options),
    ( QPI = Module:Pred/Arity -> true ; QPI = Pred/Arity, Module = user ),
    functor(Head, Pred, Arity),
    findall(t, clause(Module:Head, _), Marks), Marks = [t],  % exactly one clause
    clause(Module:Head, Body),                                % bind Head + Body
    forkable_aggregate(Body, _Tmpl, InnerGoal),
    Head =.. [Pred|Args],
    build_cost_model(Module, CM),
    aggregate_result(Body, Result0),
    % External inputs = head args the aggregate's inner goal reads (minus result):
    % they must be bound when the enum/body helpers run.
    rust_external_inputs(InnerGoal, Args, Result0, ExternalInputs),
    parallel_aggregate_transform(Body, ExternalInputs, CM, Pred, Helpers,
        par_aggregate(AggType, EnumName/EnumArity, BodyName/BodyArity, Result)),
    nth1(ResultIdx, Args, ResultArg), ResultArg == Result, !,
    rust_safe_function_name(Pred/Arity, FName),
    rust_safe_function_name(EnumName/EnumArity, EnumFn),
    rust_safe_function_name(BodyName/BodyArity, BodyFn),
    build_rust_wam_arg_list(Arity, ArgList),
    rust_agg_reduce(AggType, ReduceExpr),
    % Closure call-args: external-input clones (by head-arg position) then the
    % tuple var (enum) / tuple var + value var (body).
    rust_ext_clone_args(ExternalInputs, Args, CloneList),
    append(CloneList, ['__in'], EnumCA), atomic_list_concat(EnumCA, ', ', EnumCallArgs),
    append(CloneList, ['__in', '__v'], BodyCA), atomic_list_concat(BodyCA, ', ', BodyCallArgs),
    format(string(WrapperRust),
'/// T7 parallel aggregate (route 1): ~w/~w
pub fn ~w(~w) -> bool {
    let __base = vm.clone();
    let __vals = crate::par_aggregate::par_collect(&__base,
        |__m, __in| crate::~w(__m, ~w),
        |__m, __in, __v| crate::~w(__m, ~w));
    let __res = ~w;
    vm.unify(&a~w, &__res)
}', [Pred, Arity, FName, ArgList, EnumFn, EnumCallArgs, BodyFn, BodyCallArgs, ReduceExpr, ResultIdx]).

% External inputs: distinct head-arg variables the inner goal reads, excluding
% the result var. (Vars the aggregate enumerator/body need bound from the caller.)
rust_external_inputs(InnerGoal, Args, Result, ExternalInputs) :-
    term_variables(InnerGoal, IGVars),
    % include/3 (not findall) so the collected vars stay IDENTICAL to the head
    % args — rust_ext_clone_args/3 then finds each by ==.
    include(rust_is_ext_input(IGVars, Result), Args, Raw),
    rust_dedup_vars(Raw, ExternalInputs).

rust_is_ext_input(IGVars, Result, A) :-
    var(A), A \== Result, rust_var_member(IGVars, A).

rust_var_member([V|_], A) :- V == A, !.
rust_var_member([_|T], A) :- rust_var_member(T, A).

rust_dedup_vars([], []).
rust_dedup_vars([V|Vs], [V|R]) :- exclude(==(V), Vs, Vs1), rust_dedup_vars(Vs1, R).

% Map each external-input var to "a<HeadIndex>.clone()".
rust_ext_clone_args([], _, []).
rust_ext_clone_args([V|Vs], Args, [Clone|Rest]) :-
    nth1(Idx, Args, A), A == V, !,
    format(atom(Clone), 'a~w.clone()', [Idx]),
    rust_ext_clone_args(Vs, Args, Rest).

% Reduce the collected per-branch values by aggregate type (mirrors the
% aggregate_frame finalisation in the interpreter).
rust_agg_reduce(collect, "Value::list(__vals)") :- !.
rust_agg_reduce(count, "Value::Integer(__vals.len() as i64)") :- !.
rust_agg_reduce(sum, Expr) :- !,
    Expr = "{ let mut si: i64 = 0; let mut sf: f64 = 0.0; let mut isf = false; for v in &__vals { match v { Value::Integer(n) => { si += *n; sf += *n as f64; }, Value::Float(f) => { isf = true; sf += *f; }, _ => {} } } if isf { Value::Float(sf) } else { Value::Integer(si) } }".
rust_agg_reduce(max, Expr) :- !, rust_agg_minmax_reduce(">", Expr).
rust_agg_reduce(min, Expr) :- !, rust_agg_minmax_reduce("<", Expr).
% set: sorted, duplicate-free (standard order of terms via the runtime's
% term_compare; dedup adjacent equals after sort).
rust_agg_reduce(set, Expr) :- !,
    Expr = "{ let mut __s = __vals; __s.sort_by(|a, b| vm.term_compare(a, b)); __s.dedup_by(|a, b| vm.term_compare(a, b) == std::cmp::Ordering::Equal); Value::list(__s) }".

% max/min share a fold; Cmp is the Rust comparison operator (">" or "<").
% Mirrors the interpreter's aggregate_frame max/min (Integer/Float mixed).
% Of an equal integer and float it is the float, as in SWI-Prolog.
rust_agg_minmax_reduce(Cmp, Expr) :-
    format(string(Expr),
"{ let mut __best: Option<Value> = None; for v in &__vals { let __take = match &__best { None => true, Some(p) => match (v, p) { (Value::Integer(a), Value::Integer(b)) => a ~w b, (Value::Float(a), Value::Float(b)) => a ~w b, (Value::Integer(a), Value::Float(b)) => (*a as f64) ~w *b, (Value::Float(a), Value::Integer(b)) => *a ~w= (*b as f64), _ => false } }; if __take { __best = Some(v.clone()); } } __best.unwrap_or(Value::list(vec![])) }",
           [Cmp, Cmp, Cmp, Cmp]).

% Partition the project predicate list: predicates whose body is a
% parallel-eligible aggregate are replaced by (a) their synthesised enum/body
% helper predicates (compiled normally) and (b) a native par_collect wrapper
% (returned in Wrappers, appended to the project code). All others pass through.
rust_inject_parallel_aggregates(Preds0, Options, Preds, Wrappers) :-
    (   option(parallel_aggregates(true), Options)
    ->  rust_partition_par(Preds0, Options, Kept, HelperPIs, Wrappers),
        append(Kept, HelperPIs, Preds)
    ;   Preds = Preds0, Wrappers = []
    ).

rust_partition_par([], _, [], [], []).
rust_partition_par([PI|Rest], Options, Kept, HelperPIs, Wrappers) :-
    (   catch(rust_parallel_aggregate_wrapper(PI, Options, Helpers, Wrapper), _, fail)
    ->  rust_pi_module(PI, Module),
        maplist(rust_assert_helper(Module), Helpers, MyHelperPIs),
        rust_partition_par(Rest, Options, Kept, RestHelperPIs, RestWrappers),
        append(MyHelperPIs, RestHelperPIs, HelperPIs),
        Wrappers = [Wrapper|RestWrappers]
    ;   rust_partition_par(Rest, Options, Kept0, HelperPIs, Wrappers),
        Kept = [PI|Kept0]
    ).

rust_pi_module(Module:_, Module) :- !.
rust_pi_module(_, user).

% Assert one synthesised helper clause into its source module (replacing any
% prior version) and return its module-qualified PI for the compile set.
rust_assert_helper(Module, (Head :- Body), Module:Name/Arity) :-
    functor(Head, Name, Arity),
    functor(Clean, Name, Arity),
    retractall(Module:Clean),
    copy_term((Head :- Body), (H :- B)),
    assertz(Module:(H :- B)).

% --- T7 route 2: aggregates EMBEDDED in a larger clause body ----------------
%
% Unlike route 1 (whole-body aggregate -> native par_collect wrapper), an
% embedded aggregate must run mid-clause inside the WAM. This pass keeps the
% containing predicate as a WAM predicate but (a) synthesises the same
% enum/body helpers as route 1 (added to the compile set so they get entry
% labels) and (b) records a rewrite so the containing predicate's
% begin_aggregate..end_aggregate block is replaced by a single par_aggregate
% instruction referencing those helper labels. Gated by parallel_aggregates(true)
% and the same cost gate as route 1 (only expensive/recursive inner bodies).

rust_inject_embedded_par_aggregates(Preds0, Options, Preds, Rewrites) :-
    (   option(parallel_aggregates(true), Options)
    ->  rust_partition_embedded(Preds0, Options, HelperPIs, Rewrites),
        append(Preds0, HelperPIs, Preds)
    ;   Preds = Preds0, Rewrites = []
    ).

rust_partition_embedded([], _, [], []).
rust_partition_embedded([PI|Rest], Options, HelperPIs, Rewrites) :-
    (   catch(rust_embedded_par_aggregate(PI, Options, MyHelpers, Rewrite), _, fail)
    ->  rust_pi_module(PI, Module),
        maplist(rust_assert_helper(Module), MyHelpers, MyHelperPIs),
        rust_partition_embedded(Rest, Options, RestHelperPIs, RestRewrites),
        append(MyHelperPIs, RestHelperPIs, HelperPIs),
        Rewrites = [Rewrite|RestRewrites]
    ;   rust_partition_embedded(Rest, Options, HelperPIs, Rewrites)
    ).

% Succeeds for a single-clause predicate whose body contains (but is not
% itself) a forkable aggregate that the cost gate sends parallel and whose
% reduce type the par_aggregate handler supports.
rust_embedded_par_aggregate(QPI, _Options, Helpers,
        rewrite(Pred/Arity, EnumName, BodyName, EnumArity)) :-
    ( QPI = Module:Pred/Arity -> true ; QPI = Pred/Arity, Module = user ),
    functor(Head, Pred, Arity),
    findall(t, clause(Module:Head, _), [t]),     % exactly one clause
    clause(Module:Head, Body),
    \+ forkable_aggregate(Body, _, _),           % not whole-body (that is route 1)
    rust_body_embedded_aggregate(Body, AggGoal),
    % External inputs: variables the aggregate's inner goal reads that the
    % enclosing clause binds (head args / preceding goals). They become LEADING
    % params of the __par_enum/__par_body helpers (via the /6 transform) and, at
    % the WAM-text splice, their container registers are recorded on the
    % par_aggregate line so the ParAggregate handler captures their values and
    % threads them in — so e.g. eg_p(1,R) enumerates only link(1), not every link.
    % Order is inner-goal first-appearance, matching the block's first-read order
    % the splice uses for the register list. (If the splice can't line the
    % registers up 1:1 with these inputs it leaves the aggregate sequential.)
    rust_embedded_aggregate_inputs(Head, Body, AggGoal, ExternalInputs),
    build_cost_model(Module, CM),
    parallel_aggregate_transform(AggGoal, ExternalInputs, CM, Pred, Helpers,
        par_aggregate(AggType, EnumName/EnumArity, BodyName/_BodyArity, _Result)),
    rust_supported_par_agg_type(AggType),
    !.

% External inputs of an embedded aggregate: variables its inner goal reads that
% are bound by the enclosing clause (head or the other body goals), excluding the
% result var, in inner-goal first-appearance order. These are threaded into the
% parallel helpers (see rust_embedded_par_aggregate); [] for an input-less
% embedded aggregate.
rust_embedded_aggregate_inputs(Head, Body, AggGoal, Ext) :-
    forkable_aggregate(AggGoal, _Tmpl, InnerGoal),
    aggregate_result(AggGoal, Result),
    rust_conj_list(Body, Goals),
    exclude(==(AggGoal), Goals, OtherGoals),
    term_variables([Head|OtherGoals], OuterVars),
    term_variables(InnerGoal, InnerVars),
    % NB: a yall lambda would copy OuterVars/Result per call (breaking var
    % identity); rust_is_ext_input/3 (defined above for route 1) is a named
    % helper so == compares the real clause variables. It is symmetric in its
    % first two list/var roles, so reusing it here is correct.
    include(rust_is_ext_input(OuterVars, Result), InnerVars, Ext0),
    rust_dedup_vars(Ext0, Ext).

rust_conj_list((A, B), L) :- !, rust_conj_list(A, LA), rust_conj_list(B, LB), append(LA, LB, L).
rust_conj_list(G, [G]).

% Find the first forkable aggregate goal inside a (possibly nested) conjunction.
rust_body_embedded_aggregate((A, B), Agg) :-
    !,
    (   forkable_aggregate(A, _, _)
    ->  Agg = A
    ;   rust_body_embedded_aggregate(B, Agg)
    ).
rust_body_embedded_aggregate(Goal, Goal) :-
    forkable_aggregate(Goal, _, _).

% Reduce types the ParAggregate handler implements (must match the sequential
% aggregate_frame finalisation so par == seq).
rust_supported_par_agg_type(T) :- memberchk(T, [collect, count, sum, max, min]).

% Rewrite the WAM text lines of a predicate flagged for embedded parallelism:
% splice a single `par_aggregate` line over its begin_aggregate..end_aggregate
% block. No-op (Lines unchanged) when there is no matching rewrite directive.
rust_rewrite_embedded_aggregate(Lines0, PI, Rewrites, Lines) :-
    memberchk(rewrite(PI, EnumName, BodyName, EnumArity), Rewrites),
    !,
    rust_splice_par_aggregate(Lines0, EnumName, BodyName, EnumArity, Lines).
rust_rewrite_embedded_aggregate(Lines, _, _, Lines).

% Splice a single par_aggregate line over the begin_aggregate..end_aggregate
% block. The external-input registers are recovered from the block: Y-registers
% READ inside it but NOT written there (so bound by the enclosing clause), minus
% the value and result registers, in first-read order. That order matches the
% helpers' leading-param order (inner-goal first-appearance), so register i feeds
% param i. The transform's K (= EnumArity-1) must equal the register count; if
% not, we leave the block sequential (correct fallback) rather than mis-thread.
rust_splice_par_aggregate(Lines0, EnumName, BodyName, EnumArity, Lines) :-
    rust_find_begin_agg(Lines0, Before, Type, ValueReg, ResultReg, AfterBegin),
    rust_take_to_end_agg(AfterBegin, BlockLines, AfterEnd),
    rust_block_input_regs(BlockLines, ValueReg, ResultReg, InputRegs),
    length(InputRegs, K),
    ExpectedK is EnumArity - 1,
    (   K =:= ExpectedK
    ->  BodyArity is EnumArity + 1,
        (   InputRegs == []
        ->  format(string(ParLine), '    par_aggregate ~w, ~w/~w, ~w/~w, ~w',
                   [Type, EnumName, EnumArity, BodyName, BodyArity, ResultReg])
        ;   atomic_list_concat(InputRegs, ', ', RegsStr),
            format(string(ParLine), '    par_aggregate ~w, ~w/~w, ~w/~w, ~w, ~w',
                   [Type, EnumName, EnumArity, BodyName, BodyArity, ResultReg, RegsStr])
        ),
        append(Before, [ParLine|AfterEnd], Lines)
    ;   Lines = Lines0                            % count mismatch -> stay sequential
    ).

rust_find_begin_agg([Line|Rest], [], Type, ValueReg, ResultReg, Rest) :-
    wam_tokenize_line(Line, Parts),
    Parts = ["begin_aggregate", Type0, ValueReg0, ResultReg0|_],
    clean_comma(Type0, Type),
    clean_comma(ValueReg0, ValueReg),
    clean_comma(ResultReg0, ResultReg),
    !.
rust_find_begin_agg([Line|Rest], [Line|Before], Type, ValueReg, ResultReg, After) :-
    rust_find_begin_agg(Rest, Before, Type, ValueReg, ResultReg, After).

% Capture the block lines between begin_aggregate and end_aggregate (exclusive),
% returning the lines after end_aggregate as the tail.
rust_take_to_end_agg([Line|Rest], [], Rest) :-
    wam_tokenize_line(Line, Parts),
    Parts = ["end_aggregate"|_],
    !.
rust_take_to_end_agg([Line|Rest], [Line|Block], After) :-
    rust_take_to_end_agg(Rest, Block, After).

% External-input registers of an aggregate block: Y-registers read but not
% written inside it (bound by the enclosing clause), minus the value/result
% registers, deduplicated in first-read order.
rust_block_input_regs(BlockLines, ValueReg, ResultReg, InputRegs) :-
    rust_block_rw(BlockLines, Reads, Writes),
    include(rust_not_in(Writes), Reads, R1),
    include(rust_not_in([ValueReg, ResultReg]), R1, R2),
    rust_string_dedup(R2, InputRegs).

rust_not_in(List, X) :- \+ memberchk(X, List).

% Reads (first-appearance order) and Writes of Y-registers across a block.
rust_block_rw([], [], []).
rust_block_rw([Line|Rest], Reads, Writes) :-
    wam_tokenize_line(Line, Parts0),
    maplist(clean_comma, Parts0, Parts),
    rust_line_rw(Parts, LReads, LWrites),
    rust_block_rw(Rest, Reads0, Writes0),
    append(LReads, Reads0, Reads),
    append(LWrites, Writes0, Writes).

% Y-register reads (source operand) / writes (destination operand) per instr.
rust_line_rw(["put_value", Src, _],     R, []) :- ( rust_is_yreg(Src) -> R = [Src] ; R = [] ), !.
rust_line_rw(["get_value", Src, _],     R, []) :- ( rust_is_yreg(Src) -> R = [Src] ; R = [] ), !.
rust_line_rw(["set_value", Src],        R, []) :- ( rust_is_yreg(Src) -> R = [Src] ; R = [] ), !.
rust_line_rw(["unify_value", Src],      R, []) :- ( rust_is_yreg(Src) -> R = [Src] ; R = [] ), !.
rust_line_rw(["put_variable", Dst, _],  [], W) :- ( rust_is_yreg(Dst) -> W = [Dst] ; W = [] ), !.
rust_line_rw(["get_variable", Dst, _],  [], W) :- ( rust_is_yreg(Dst) -> W = [Dst] ; W = [] ), !.
rust_line_rw(["set_variable", Dst],     [], W) :- ( rust_is_yreg(Dst) -> W = [Dst] ; W = [] ), !.
rust_line_rw(["unify_variable", Dst],   [], W) :- ( rust_is_yreg(Dst) -> W = [Dst] ; W = [] ), !.
rust_line_rw(_, [], []).

% A Y-register token: 'Y' followed by >= 1 digits (e.g. "Y2"). A-registers and
% structure/atom operands are not external-input slots.
rust_is_yreg(S) :-
    atom_string(A, S),
    atom_chars(A, ['Y'|Ds]),
    Ds = [_|_],
    forall(member(D, Ds), char_type(D, digit)).

rust_string_dedup([], []).
rust_string_dedup([X|Xs], [X|R]) :- exclude(==(X), Xs, Xs1), rust_string_dedup(Xs1, R).

% --- T9 fact-table inline: detection + row extraction ----------------------
%
% Recognise a predicate whose every clause is a ground unit clause (a fact) and
% extract its rows (one ground arg-tuple per clause, source order). When the row
% count is in the inline window [t9_min_rows, t9_max_rows] this is a native fact
% table + indexed lookup (T9), an optimisation over T4. Pure analysis — no
% codegen. Fails (predicate handled by the existing T4/WAM path) when any clause
% is a rule or non-ground, or when the row count is outside the window. Below
% t9_min_rows the T4 inline cost is negligible; above t9_max_rows inlining (T4 or
% T9) bloats compile time / the binary, so the fact set should come from an
% EXTERNAL source (LMDB/TSV) instead — see rust_maybe_warn_oversized_facts/2.

rust_fact_table_classify(QPI, Options, fact_info(Arity, Rows)) :-
    ( QPI = Module:Pred/Arity -> true ; QPI = Pred/Arity, Module = user ),
    functor(Head, Pred, Arity),
    findall(Head-Body, clause(Module:Head, Body), Clauses),
    Clauses = [_|_],                                  % at least one clause
    forall(member(CH-CB, Clauses), rust_fact_clause(CH, CB)),
    findall(Args, ( member(FH-true, Clauses), FH =.. [_|Args] ), Rows),
    rust_t9_min_rows(Options, Min),
    rust_t9_max_rows(Options, Max),
    length(Rows, NR),
    NR >= Min,
    NR =< Max.

% a fact clause: body `true`, head args all ground.
rust_fact_clause(Head, Body) :-
    Body == true,
    Head =.. [_|Args],
    forall(member(A, Args), ground(A)).

rust_t9_min_rows(Options, N) :-
    ( member(t9_min_rows(N), Options) -> true ; N = 64 ).

% Upper bound on inlining a fact predicate. Above this many rows, inlining (T9
% data table or T4 instructions) is declined and the fact set should be provided
% by an external source. Configurable via t9_max_rows.
rust_t9_max_rows(Options, N) :-
    ( member(t9_max_rows(N), Options) -> true ; N = 256 ).

% True when QPI is an all-ground-facts predicate whose row count exceeds the
% inline cap (so it is too large to inline). NR is its row count, Max the cap.
rust_fact_table_oversized(QPI, Options, NR, Max) :-
    ( QPI = Module:Pred/Arity -> true ; QPI = Pred/Arity, Module = user ),
    functor(Head, Pred, Arity),
    findall(Head-Body, clause(Module:Head, Body), Clauses),
    Clauses = [_|_],
    forall(member(CH-CB, Clauses), rust_fact_clause(CH, CB)),
    length(Clauses, NR),
    rust_t9_max_rows(Options, Max),
    NR > Max.

% Emit a one-line warning when a large ground-fact predicate is being inlined
% (T4) because it exceeds the T9 inline cap — recommending an external fact
% source. Silent when fact-table inlining is explicitly disabled. Always succeeds.
rust_maybe_warn_oversized_facts(QPI, Options) :-
    (   \+ option(fact_table_inline(false), Options),
        rust_fact_table_oversized(QPI, Options, NR, Max)
    ->  ( QPI = M:P/A -> true ; QPI = P/A, M = user ),
        format(user_error,
            '  ~w:~w/~w: ~w ground facts exceed t9_max_rows (~w) — not inlined; use an external fact source (e.g. LMDB/TSV)~n',
            [M, P, A, NR, Max])
    ;   true
    ).

% --- T9 fact-table inline: emission -----------------------------------------
%
% emit_fact_table_rust(+Pred/Arity, +fact_info(Arity,Rows), +Options, -RustCode):
% emit a lazily-built (OnceLock) row table + first-argument hash index, and a
% public enumeration fn. The fn dereferences its args; when the first arg is a
% bound atomic value it selects that index bucket (O(1) lookup), otherwise it
% scans all rows; it then drives crate fact_table_attempt, which unifies every
% column and leaves a choice point per remaining candidate so backtrack() yields
% the next matching row — same solution sequence/order as the T4/WAM path.
emit_fact_table_rust(Pred/Arity, fact_info(Arity, Rows), _Options, RustCode) :-
    Arity >= 1,
    rust_safe_function_name(Pred/Arity, FName),
    % row literals: vec![ vec![<col literals>], ... ] in source order
    maplist(rust_fact_row_literal, Rows, RowLiterals),
    atomic_list_concat(RowLiterals, ',\n            ', RowsBody),
    % public fn signature: (vm, a1: Value, .., aN: Value)
    numlist(1, Arity, Idxs),
    findall(AD, ( member(I, Idxs), format(atom(AD), 'a~w: Value', [I]) ), ArgDecls),
    atomic_list_concat(['vm: &mut WamState'|ArgDecls], ', ', SigArgs),
    findall(AN, ( member(I, Idxs), format(atom(AN), 'a~w', [I]) ), ArgNames),
    atomic_list_concat(ArgNames, ', ', ArgsVec),
    length(Rows, NRows),
    format(string(RustCode),
'#[allow(clippy::type_complexity)]
fn ~w_table() -> &''static (Vec<Vec<Value>>, std::collections::HashMap<String, Vec<usize>>) {
    static T: std::sync::OnceLock<(Vec<Vec<Value>>, std::collections::HashMap<String, Vec<usize>>)> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let rows: Vec<Vec<Value>> = vec![
            ~w
        ];
        let mut idx: std::collections::HashMap<String, Vec<usize>> = std::collections::HashMap::new();
        for (i, r) in rows.iter().enumerate() {
            if let Some(k) = r[0].fact_index_key() {
                idx.entry(k).or_default().push(i);
            }
        }
        (rows, idx)
    })
}

/// T9 fact table: ~w/~w (~w rows). First-arg hash index + choice-point enumeration.
/// cont_pc is the call-site continuation (pc+1 for `call`, saved cp for `execute`).
fn ~w_run(vm: &mut WamState, args: Vec<Value>, cont_pc: usize) -> bool {
    let __args: Vec<Value> = args.iter().map(|v| vm.deref_var(&vm.deref_heap(v))).collect();
    let (__rows, __idx) = ~w_table();
    // Bound atomic first arg -> that index bucket; otherwise full scan.
    let __cands: Vec<Value> = match __args[0].fact_index_key() {
        Some(k) => __idx.get(&k).map(|is| is.iter().map(|&i| Value::list(__rows[i].clone())).collect()).unwrap_or_default(),
        None => __rows.iter().map(|r| Value::list(r.clone())).collect(),
    };
    vm.fact_table_attempt(__args, __cands, cont_pc)
}

/// Public entry: direct callers get the next-instruction continuation (pc+1).
pub fn ~w(~w) -> bool {
    let __cont = vm.pc + 1;
    ~w_run(vm, vec![~w], __cont)
}',
        [FName, RowsBody, Pred, Arity, NRows, FName, FName, FName, SigArgs, FName, ArgsVec]),
    !.

% One row -> `vec![<col1>, <col2>, ...]`.
rust_fact_row_literal(Row, Literal) :-
    maplist(rust_term_to_value_literal, Row, ColLits),
    atomic_list_concat(ColLits, ', ', Inner),
    format(string(Literal), 'vec![~w]', [Inner]).

% A ground Prolog term -> a Rust `Value::...` literal (matches the runtime Value
% enum: Atom/Integer/Float/Str/List). [] maps to an empty Value::List.
rust_term_to_value_literal(T, Lit) :- integer(T), !,
    format(string(Lit), 'Value::Integer(~w)', [T]).
rust_term_to_value_literal(T, Lit) :- float(T), !,
    format(string(Lit), 'Value::Float(~w)', [T]).
rust_term_to_value_literal(T, Lit) :- is_list(T), !,
    maplist(rust_term_to_value_literal, T, Es),
    atomic_list_concat(Es, ', ', Inner),
    format(string(Lit), 'Value::list(vec![~w])', [Inner]).
rust_term_to_value_literal(T, Lit) :- atom(T), !,
    escape_rust_string(T, E),
    format(string(Lit), 'Value::Atom("~w".to_string().into())', [E]).
rust_term_to_value_literal(T, Lit) :- string(T), !,
    escape_rust_string(T, E),
    format(string(Lit), 'Value::Atom("~w".to_string().into())', [E]).
rust_term_to_value_literal(T, Lit) :- compound(T), !,
    T =.. [F|Args],
    escape_rust_string(F, EF),
    maplist(rust_term_to_value_literal, Args, Es),
    atomic_list_concat(Es, ', ', Inner),
    format(string(Lit), 'Value::strv("~w".to_string(), vec![~w])', [EF, Inner]).

% --- T7 embedded-aggregate wiring, step 1: pure clause-lifting pass ----------
%
% Apply lift_embedded_aggregate across a predicate's clauses, lifting every
% embedded parallel-eligible aggregate into a whole-body helper predicate and
% replacing it in-place with a call. Returns the rewritten clauses + the
% synthesised helper clauses. Pure/read-only: it reads clauses via clause/2 and
% builds terms; it does NOT assert/retract, so the user's module is untouched.
% Succeeds only if at least one aggregate was lifted (else the predicate is
% compiled by the existing path). Each lift gets a unique Seed (Pred_Arity_N).

rust_lift_predicate_clauses(QPI, Model, Rewritten, Helpers) :-
    ( QPI = Module:Pred/Arity -> true ; QPI = Pred/Arity, Module = user ),
    functor(Tmpl, Pred, Arity),
    findall((Tmpl :- B), clause(Module:Tmpl, B), Clauses),
    Clauses = [_|_],
    rust_lift_clauses(Clauses, Model, Pred, Arity, 0, Rewritten, Helpers, Changed),
    Changed == true.

rust_lift_clauses([], _, _, _, _, [], [], false).
rust_lift_clauses([(H :- B)|Cs], Model, P, A, Seed0,
                  [(H :- NB)|RR], Helpers, Changed) :-
    rust_lift_clause_fully(H, B, Model, P, A, Seed0, NB, MyHelpers, Seed1),
    rust_lift_clauses(Cs, Model, P, A, Seed1, RR, RestHelpers, ChangedRest),
    append(MyHelpers, RestHelpers, Helpers),
    ( ( MyHelpers \== [] ; ChangedRest == true ) -> Changed = true ; Changed = false ).

% Lift every embedded aggregate in one clause body (iterate until none remain).
rust_lift_clause_fully(H, B, Model, P, A, Seed0, NB, Helpers, SeedN) :-
    format(atom(Seed), '~w_~w_~w', [P, A, Seed0]),
    ( lift_embedded_aggregate(H, B, Model, Seed, NB1, Helper)
    ->  Seed1 is Seed0 + 1,
        rust_lift_clause_fully(H, NB1, Model, P, A, Seed1, NB, RestHelpers, SeedN),
        Helpers = [Helper|RestHelpers]
    ;   NB = B, Helpers = [], SeedN = Seed0
    ).

foreign_wrapper_setup(Pred/Arity, WamCode, Options, InstrSetup, Setup, RunExpr) :-
    (   option(foreign_lowering(ForeignSpec), Options),
        rust_foreign_spec(Pred/Arity, ForeignSpec, SetupOps, EntryPred/EntryArity)
    ->  InstrSetup = '    vm.code = std::sync::Arc::new(Vec::new());
    vm.labels = HashMap::new();
    vm.pc = 1;',
        rust_foreign_setup_code(SetupOps, Setup),
        format(string(RunExpr),
            'vm.execute_foreign_predicate("~w", ~w)', [EntryPred, EntryArity])
    ;   rust_wam_fit_registers(Pred/Arity, WamCode, FitCode),
        wam_code_to_rust_instructions(FitCode, Pred/Arity, Options, InstrLiterals, LabelLiterals),
        format(string(InstrSetup),
'    let code: Vec<Instruction> = vec![
~w
    ];
    let mut labels: HashMap<String, usize> = HashMap::new();
~w
    vm.code = std::sync::Arc::new(code);
    vm.labels = labels;
    vm.pc = 1;', [InstrLiterals, LabelLiterals]),
        Setup = "",
        RunExpr = 'vm.run()'
    ).

rust_foreign_spec(Pred/Arity,
        foreign_predicate(Pred/Arity, SetupOps, RewriteCalls),
        SetupOps,
        Pred/Arity) :-
    is_list(SetupOps),
    is_list(RewriteCalls).

rust_foreign_setup_code([], "").
rust_foreign_setup_code(Ops, Setup) :-
    maplist(rust_foreign_setup_line, Ops, Lines),
    atomic_list_concat(Lines, '\n', Setup).

% ============================================================================
% graph_analysis/4 — the pipeline DECLARATION (WAM_RUST_BRIDGE_CLUSTERING.md
% increment 3). Collapses the verbose per-predicate foreign_lowering blocks of
% increments 1+2 into one statement: the author declares the shared inputs
% (edge predicate, mu predicate, threshold, sketch k) and the list of query
% predicates ONCE, and this expands to exactly the
% foreign_lowering(foreign_predicate(Pred/Arity, SetupOps, [])) terms that were
% hand-written, threading the shared configs + the right native_kind /
% result-mode / layout / register_ffi_mu into each from the table below. The
% build-dependency (clusters -> bridges -> sketches) is already handled by the
% build-on-first-use ensure_* chain in state.rs, so this is declaration
% BUNDLING — not a new build mechanism.
% ============================================================================

:- dynamic graph_analysis_decl/4.

%% bridge_query_kind(+Pred/Arity, -NativeKind, -ResultMode, -ResultLayout)
%  The table mapping each known graph-analysis query predicate to its dispatch
%  native_kind and result shape (mirrors the merged dispatch arms / kernel
%  metadata). `wants_k` (below) says whether a predicate also takes the sketch k.
bridge_query_kind(category_bridge_score/2, category_bridge_score, deterministic, tuple(1)).
bridge_query_kind(bridge/3,                bridge,                stream,        tuple(3)).
bridge_query_kind(category_cluster/2,      category_cluster,      deterministic, tuple(1)).
bridge_query_kind(cluster_members/2,       cluster_members,       stream,        tuple(1)).

%% graph_analysis(+EdgePred, +Inputs, +Stages, +Queries) is det.
%  Directive form: record the declaration for later expansion by
%  graph_analysis_options/2. Inputs: [mu(MuPred), threshold(T)]; Stages:
%  [sketches(k=K), bridges, clusters]; Queries: a list of Pred/Arity.
graph_analysis(EdgePred, Inputs, Stages, Queries) :-
    assertz(graph_analysis_decl(EdgePred, Inputs, Stages, Queries)).

%% graph_analysis_options(-Options, -QueryPreds) is det.
%  Expand ALL asserted graph_analysis/4 declarations into the list of
%  foreign_lowering(...) options (Options) and the flat list of exposed query
%  predicate indicators (QueryPreds), ready to splice into write_wam_rust_project/3.
graph_analysis_options(Options, QueryPreds) :-
    findall(Os-Qs,
            ( graph_analysis_decl(E, I, S, Qs),
              graph_analysis_expand(E, I, S, Qs, Os) ),
            Pairs),
    pairs_keys_values(Pairs, OptsLists, QueryLists),
    append(OptsLists, Options),     % concat per-decl option lists
    append(QueryLists, QueryPreds). % concat per-decl query lists

%% graph_analysis_expand(+EdgePred, +Inputs, +Stages, +Queries, -Options) is det.
%  Pure expansion of ONE declaration into the per-query foreign_lowering terms.
%  Threads the shared edge_pred / mu_pred / threshold / k and harvests the mu
%  facts (MuPred/2) into each register_ffi_mu, exactly as the hand-written
%  increment-1/2 blocks did.
graph_analysis_expand(EdgePred, Inputs, Stages, Queries, Options) :-
    ( member(mu(MuPred), Inputs)        -> true ; MuPred = category_mu ),
    ( member(threshold(T), Inputs)      -> true ; T = 0.3 ),
    ( member(sketches(KSpec), Stages), ga_ksize(KSpec, K) -> true ; K = none ),
    ga_harvest_mu(MuPred, MuData),
    maplist(graph_analysis_query_lowering(EdgePred, MuPred, T, K, MuData),
            Queries, Options).

ga_ksize(k=K, K) :- !.
ga_ksize(K, K) :- integer(K).

%% ga_harvest_mu(+MuPred, -MuData)
%  Read the user's MuPred(Node, Score) facts into a Name-Score pair list (the
%  same data register_ffi_mu embeds). Empty if the predicate is undefined.
ga_harvest_mu(MuPred, MuData) :-
    ( catch(findall(N-Sc,
                ( G =.. [MuPred, N, Sc], catch(call(user:G), _, fail) ),
                MuData0), _, MuData0 = [])
    -> MuData = MuData0
    ;  MuData = [] ).

%% graph_analysis_query_lowering(+EdgePred,+MuPred,+T,+K,+MuData,+Pred/Arity,-Lowering)
%  Build the foreign_lowering(foreign_predicate(...)) term for one query
%  predicate from the shared inputs + the per-predicate table entry.
graph_analysis_query_lowering(EdgePred, MuPred, T, K, MuData, Pred/Arity,
        foreign_lowering(foreign_predicate(Pred/Arity, Ops, []))) :-
    bridge_query_kind(Pred/Arity, NativeKind, Mode, Layout),
    Base = [ register_foreign_native_kind(Pred/Arity, NativeKind),
             register_foreign_result_mode(Pred/Arity, Mode),
             register_foreign_result_layout(Pred/Arity, Layout),
             register_foreign_string_config(Pred/Arity, edge_pred, EdgePred),
             register_foreign_string_config(Pred/Arity, mu_pred, MuPred),
             register_foreign_f64_config(Pred/Arity, threshold, T) ],
    ( integer(K) -> KOps = [register_foreign_usize_config(Pred/Arity, k, K)] ; KOps = [] ),
    append(Base, KOps, Ops0),
    append(Ops0, [register_ffi_mu(Pred/Arity, MuPred, MuData)], Ops).

rust_foreign_setup_line(register_foreign_native_kind(Pred/Arity, Kind), Line) :-
    format(string(Line),
        '    vm.register_foreign_native_kind("~w/~w", "~w");', [Pred, Arity, Kind]).
rust_foreign_setup_line(register_foreign_result_layout(Pred/Arity, Layout), Line) :-
    rust_foreign_result_layout_literal(Layout, LayoutLiteral),
    format(string(Line),
        '    vm.register_foreign_result_layout("~w/~w", "~w");', [Pred, Arity, LayoutLiteral]).
rust_foreign_setup_line(register_foreign_result_mode(Pred/Arity, Mode), Line) :-
    format(string(Line),
        '    vm.register_foreign_result_mode("~w/~w", "~w");', [Pred, Arity, Mode]).
rust_foreign_setup_line(register_foreign_string_config(Pred/Arity, Key, ValuePred/ValueArity), Line) :-
    format(string(Line),
        '    vm.register_foreign_string_config("~w/~w", "~w", "~w/~w");',
        [Pred, Arity, Key, ValuePred, ValueArity]).
rust_foreign_setup_line(register_foreign_string_config(Pred/Arity, Key, Value), Line) :-
    format(string(Line),
        '    vm.register_foreign_string_config("~w/~w", "~w", "~w");',
        [Pred, Arity, Key, Value]).
rust_foreign_setup_line(register_foreign_usize_config(Pred/Arity, Key, Value), Line) :-
    format(string(Line),
        '    vm.register_foreign_usize_config("~w/~w", "~w", ~w);', [Pred, Arity, Key, Value]).
rust_foreign_setup_line(register_foreign_f64_config(Pred/Arity, Key, Value), Line) :-
    format(string(Line),
        '    vm.register_foreign_f64_config("~w/~w", "~w", ~w);', [Pred, Arity, Key, Value]).
rust_foreign_setup_line(register_ffi_mu(_Pred/_Arity, MuPred, Pairs), Line) :-
    % Load a node->score (μ membership) fact table for the bridge detector, the score-fact analogue
    % of register_indexed_atom_fact2. MuPred names the μ predicate (e.g. category_mu); Pairs is a list
    % of Name-Score terms harvested from the μ facts.
    rust_mu_pairs_literal(Pairs, PairsLiteral),
    format(string(Line),
        '    vm.register_ffi_mu("~w", &~w);', [MuPred, PairsLiteral]).
rust_foreign_setup_line(register_indexed_atom_fact2(Pred/Arity, Pairs), Line) :-
    rust_fact_pairs_literal(Pairs, PairsLiteral),
    format(string(Line),
        '    vm.register_indexed_atom_fact2_pairs("~w/~w", &~w);',
        [Pred, Arity, PairsLiteral]).
rust_foreign_setup_line(register_indexed_weighted_edge(Pred/Arity, Triples), Line) :-
    rust_fact_triples_literal(Triples, TriplesLiteral),
    format(string(Line),
        '    vm.register_indexed_weighted_edge_triples("~w/~w", &~w);',
        [Pred, Arity, TriplesLiteral]).

rust_fact_pairs_literal(Pairs, Literal) :-
    maplist(rust_fact_pair_literal, Pairs, PairLiterals),
    atomic_list_concat(PairLiterals, ', ', Joined),
    format(string(Literal), '[~w]', [Joined]).

rust_fact_pair_literal(Left-Right, Literal) :-
    escape_rust_string(Left, ELeft),
    escape_rust_string(Right, ERight),
    format(string(Literal), '("~w", "~w")', [ELeft, ERight]).

rust_mu_pairs_literal(Pairs, Literal) :-
    maplist(rust_mu_pair_literal, Pairs, PairLiterals),
    atomic_list_concat(PairLiterals, ', ', Joined),
    format(string(Literal), '[~w]', [Joined]).

rust_mu_pair_literal(Name-Score, Literal) :-
    escape_rust_string(Name, EName),
    format(string(Literal), '("~w", ~w)', [EName, Score]).

rust_fact_triples_literal(Triples, Literal) :-
    maplist(rust_fact_triple_literal, Triples, TripleLiterals),
    atomic_list_concat(TripleLiterals, ', ', Joined),
    format(string(Literal), '[~w]', [Joined]).

rust_fact_triple_literal(Left-Right-Weight, Literal) :-
    escape_rust_string(Left, ELeft),
    escape_rust_string(Right, ERight),
    format(string(Literal), '("~w", "~w", ~w)', [ELeft, ERight, Weight]).

rust_foreign_result_layout_literal(tuple(Arity), Literal) :-
    format(string(Literal), 'tuple:~w', [Arity]).
rust_foreign_result_layout_literal(Layout, Layout).

%% wam_code_to_rust_instructions(+WamCodeStr, +PredIndicator, +Options, -InstrLiterals, -LabelLiterals)
%  Parses a WAM code string and generates Rust vec![] entries and label map inserts.
wam_code_to_rust_instructions(WamCode, PredIndicator, Options, InstrLiterals, LabelLiterals) :-
    atom_string(WamCode, WamStr),
    split_string(WamStr, "\n", "", Lines),
    % R1: this predicate is its own program (PCs from 1), so its local branch
    % targets resolve against its own labels. Calls keep the by-name form.
    empty_assoc(A0),
    rust_wam_label_assoc([g(Lines, 1)], A0, LabelAssoc),
    wam_lines_to_rust(Lines, 1, PredIndicator, ['$rust_labels'(LabelAssoc)|Options],
                      InstrParts, LabelParts),
    atomic_list_concat(InstrParts, '\n', InstrLiterals),
    atomic_list_concat(LabelParts, '\n', LabelLiterals).

wam_lines_to_rust([], _, _, _, [], []).
wam_lines_to_rust([Line|Rest], PC, PredIndicator, Options, Instrs, Labels) :-
    wam_tokenize_line(Line, CleanParts),
    (   CleanParts == []
    ->  wam_lines_to_rust(Rest, PC, PredIndicator, Options, Instrs, Labels)
    ;   CleanParts = [First|_],
        (   % Label line: "pred/2:" or "L_pred_2_2:"
            sub_string(First, _, 1, 0, ":")
        ->  sub_string(First, 0, _, 1, LabelName),
            escape_rust_string(LabelName, ELabelName),
            format(string(LabelInsert),
                '    labels.insert("~w".to_string(), ~w);', [ELabelName, PC]),
            Labels = [LabelInsert|RestLabels],
            wam_lines_to_rust(Rest, PC, PredIndicator, Options, Instrs, RestLabels)
        ;   % Instruction line
            wam_line_to_rust_instr(CleanParts, PredIndicator, Options, RustInstr),
            (   sub_string(RustInstr, 0, _, _, "/*")
            ->  format(string(InstrEntry), '        ~w', [RustInstr])
            ;   format(string(InstrEntry), '        ~w,', [RustInstr])
            ),
            NPC is PC + 1,
            Instrs = [InstrEntry|RestInstrs],
            wam_lines_to_rust(Rest, NPC, PredIndicator, Options, RestInstrs, Labels)
        )
    ).

%% wam_line_to_rust_instr(+Parts, +PredIndicator, +Options, -RustExpr)
%  Converts parsed WAM instruction parts to a Rust Instruction enum literal.
% R1: register operands are emitted as decoded `Reg` values
% (wam_rust_reg:rust_reg_literal/2), not as `"A1".to_string()` names.
wam_line_to_rust_instr(["get_constant", C, Ai], _, _, Rust) :-
    clean_comma(C, CC), clean_comma(Ai, CAi),
    rust_const_value(CC, VExpr),
    rust_reg_literal(CAi, RAi),
    format(string(Rust),
        'Instruction::GetConstant(~w, ~w)',
        [VExpr, RAi]).
wam_line_to_rust_instr(["get_variable", Xn, Ai], _, _, Rust) :-
    clean_comma(Xn, CXn), clean_comma(Ai, CAi),
    rust_reg_literal(CXn, RXn), rust_reg_literal(CAi, RAi),
    format(string(Rust),
        'Instruction::GetVariable(~w, ~w)',
        [RXn, RAi]).
wam_line_to_rust_instr(["get_value", Xn, Ai], _, _, Rust) :-
    clean_comma(Xn, CXn), clean_comma(Ai, CAi),
    rust_reg_literal(CXn, RXn), rust_reg_literal(CAi, RAi),
    format(string(Rust),
        'Instruction::GetValue(~w, ~w)',
        [RXn, RAi]).
wam_line_to_rust_instr(["arg", N, T, D], _, _, Rust) :-
    clean_comma(N, CN), clean_comma(T, CT), clean_comma(D, CD),
    number_string(NI, CN), integer(NI), NI >= 1,
    rust_reg_literal(CT, RT), rust_reg_literal(CD, RD),
    format(string(Rust), 'Instruction::Arg(~w, ~w, ~w)', [NI, RT, RD]).
wam_line_to_rust_instr(["get_structure", FN, Ai], _, _, Rust) :-
    clean_comma(FN, CFN), clean_comma(Ai, CAi),
    escape_rust_string(CFN, ECFN),
    rust_reg_literal(CAi, RAi),
    format(string(Rust),
        'Instruction::GetStructure(Functor::new("~w"), ~w)',
        [ECFN, RAi]).
wam_line_to_rust_instr(["get_list", Ai], _, _, Rust) :-
    clean_comma(Ai, CAi),
    rust_reg_literal(CAi, RAi),
    format(string(Rust),
        'Instruction::GetList(~w)', [RAi]).
wam_line_to_rust_instr(["unify_variable", Xn], _, _, Rust) :-
    rust_reg_literal(Xn, RXn),
    format(string(Rust),
        'Instruction::UnifyVariable(~w)', [RXn]).
wam_line_to_rust_instr(["unify_value", Xn], _, _, Rust) :-
    rust_reg_literal(Xn, RXn),
    format(string(Rust),
        'Instruction::UnifyValue(~w)', [RXn]).
wam_line_to_rust_instr(["unify_constant", C], _, _, Rust) :-
    rust_const_value(C, VExpr),
    format(string(Rust), 'Instruction::UnifyConstant(~w)', [VExpr]).
wam_line_to_rust_instr(["put_constant", C, Ai], _, _, Rust) :-
    clean_comma(C, CC), clean_comma(Ai, CAi),
    rust_const_value(CC, VExpr),
    rust_reg_literal(CAi, RAi),
    format(string(Rust),
        'Instruction::PutConstant(~w, ~w)',
        [VExpr, RAi]).

wam_line_to_rust_instr(["put_variable", Xn, Ai], _, _, Rust) :-
    clean_comma(Xn, CXn), clean_comma(Ai, CAi),
    rust_reg_literal(CXn, RXn), rust_reg_literal(CAi, RAi),
    format(string(Rust),
        'Instruction::PutVariable(~w, ~w)',
        [RXn, RAi]).
wam_line_to_rust_instr(["put_value", Xn, Ai], _, _, Rust) :-
    clean_comma(Xn, CXn), clean_comma(Ai, CAi),
    rust_reg_literal(CXn, RXn), rust_reg_literal(CAi, RAi),
    format(string(Rust),
        'Instruction::PutValue(~w, ~w)',
        [RXn, RAi]).
wam_line_to_rust_instr(["put_structure", FN, Ai], _, _, Rust) :-
    clean_comma(FN, CFN), clean_comma(Ai, CAi),
    escape_rust_string(CFN, ECFN),
    rust_reg_literal(CAi, RAi),
    format(string(Rust),
        'Instruction::PutStructure(Functor::new("~w"), ~w)',
        [ECFN, RAi]).
wam_line_to_rust_instr(["put_list", Ai], _, _, Rust) :-
    rust_reg_literal(Ai, RAi),
    format(string(Rust),
        'Instruction::PutList(~w)', [RAi]).
wam_line_to_rust_instr(["set_variable", Xn], _, _, Rust) :-
    rust_reg_literal(Xn, RXn),
    format(string(Rust),
        'Instruction::SetVariable(~w)', [RXn]).
wam_line_to_rust_instr(["set_value", Xn], _, _, Rust) :-
    rust_reg_literal(Xn, RXn),
    format(string(Rust),
        'Instruction::SetValue(~w)', [RXn]).
wam_line_to_rust_instr(["set_constant", C], _, _, Rust) :-
    rust_const_value(C, VExpr),
    format(string(Rust), 'Instruction::SetConstant(~w)', [VExpr]).
wam_line_to_rust_instr(["allocate"], _, _, "Instruction::Allocate").
wam_line_to_rust_instr(["deallocate"], _, _, "Instruction::Deallocate").
% R1: control resolved to PCs when the program is generated.
%
% When the caller passes the program's label table ('$rust_labels'(Assoc),
% built by rust_wam_label_assoc/3 with the same label -> PC numbering
% wam_lines_to_rust/6 emits into `labels`), every branch target the table
% knows is emitted as a PC, so the hot path never looks a label up by name:
%
%   try_me_else L      -> TryMeElsePc / TryMeElsePcArgs (R0a) /
%                         TryMeElseItePc (L_ite_else_*: no clause barrier)
%   retry_me_else L    -> RetryMeElsePc
%   try/retry/trust L  -> TryPc / RetryPc / TrustPc (D138 dispatch chains)
%   jump L             -> JumpPc
%   switch_on_*        -> the *Pc tables (a key whose label the table does not
%                         know is dropped where the runtime skips it, and the
%                         string form is kept where the runtime fails on it)
%
% `call P`/`execute P` resolve only in the shared table of a project
% ('$rust_pc_calls'(LoweredKeys)): the Call/Execute arms try `lowered_call`
% BEFORE the label, so a predicate the lowered dispatch names keeps the
% by-name form; for every other label the arm's first live branch is the
% jump, which CallPc/ExecutePc perform. A target with no label (builtins,
% foreign, dynamic, fact tables) keeps the by-name form and its fallbacks.
% `labels` itself is still emitted in full for entry lookup and meta-calls.
wam_line_to_rust_instr(["call", P, N], Pred/Arity, Options, Rust) :-
    memberchk('$rust_pc_calls'(Lowered), Options),
    memberchk('$rust_labels'(Assoc), Options),
    clean_comma(P, CP), clean_comma(N, CN),
    escape_rust_string(CP, ECP),
    (   number_string(Num, CN) -> true ; Num = 0 ),
    \+ rust_foreign_rewrite_call(Options, Pred/Arity, ECP, Num, _, _),
    text_to_string(CP, CPS),
    \+ memberchk(CPS, Lowered),
    get_assoc(CPS, Assoc, PC),
    !,
    format(string(Rust), 'Instruction::CallPc(~w, ~w)', [PC, Num]).
wam_line_to_rust_instr(["execute", P], Pred/Arity, Options, Rust) :-
    memberchk('$rust_pc_calls'(Lowered), Options),
    memberchk('$rust_labels'(Assoc), Options),
    escape_rust_string(P, EP),
    \+ rust_foreign_rewrite_execute(Options, Pred/Arity, EP, _, _),
    text_to_string(P, PS),
    \+ memberchk(PS, Lowered),
    get_assoc(PS, Assoc, PC),
    !,
    format(string(Rust), 'Instruction::ExecutePc(~w)', [PC]).
wam_line_to_rust_instr(["try_me_else", Label], Pred/Arity, Options, Rust) :-
    rust_label_pc(Options, Label, PC),
    !,
    text_to_string(Label, LabelS),
    (   memberchk('$r0a_clause_cp_args', Options),
        format(string(Expected), "L_~w_~w_2", [Pred, Arity]),
        LabelS == Expected
    ->  format(string(Rust), 'Instruction::TryMeElsePcArgs(~w, ~w)', [PC, Arity])
    ;   sub_string(LabelS, 0, _, _, "L_ite_else_")
    ->  format(string(Rust), 'Instruction::TryMeElseItePc(~w)', [PC])
    ;   format(string(Rust), 'Instruction::TryMeElsePc(~w)', [PC])
    ).
wam_line_to_rust_instr(["retry_me_else", Label], _, Options, Rust) :-
    rust_label_pc(Options, Label, PC),
    !,
    format(string(Rust), 'Instruction::RetryMeElsePc(~w)', [PC]).
wam_line_to_rust_instr(["try", Label], _, Options, Rust) :-
    rust_label_pc(Options, Label, PC),
    !,
    format(string(Rust), 'Instruction::TryPc(~w)', [PC]).
wam_line_to_rust_instr(["retry", Label], _, Options, Rust) :-
    rust_label_pc(Options, Label, PC),
    !,
    format(string(Rust), 'Instruction::RetryPc(~w)', [PC]).
wam_line_to_rust_instr(["trust", Label], _, Options, Rust) :-
    rust_label_pc(Options, Label, PC),
    !,
    format(string(Rust), 'Instruction::TrustPc(~w)', [PC]).
wam_line_to_rust_instr(["jump", Label], _, Options, Rust) :-
    rust_label_pc(Options, Label, PC),
    !,
    format(string(Rust), 'Instruction::JumpPc(~w)', [PC]).
% switch_on_constant FAILS on a key whose label is unknown, and falls through
% on "default" (PC 0 in the Pc table), so it resolves only when every entry
% does.
wam_line_to_rust_instr(["switch_on_constant"|Entries0], _, Options, Rust) :-
    memberchk('$rust_labels'(Assoc), Options),
    rust_index_entries(Entries0, Entries),
    maplist(rust_pc_entry_constant(Assoc, default_zero), Entries, Resolved),
    \+ memberchk(unresolved, Resolved),
    !,
    atomic_list_concat(Resolved, ', ', Joined),
    format(string(Rust), 'Instruction::SwitchOnConstantPc(vec![~w])', [Joined]).
% The other three forms skip a matching key whose label is unknown and go on
% scanning, so such entries are dropped.
wam_line_to_rust_instr(["switch_on_constant_fallthrough"|Entries0], _, Options, Rust) :-
    memberchk('$rust_labels'(Assoc), Options),
    !,
    rust_index_entries(Entries0, Entries),
    rust_drop_default_keys(Entries, JumpEntries),
    maplist(rust_pc_entry_constant(Assoc, unresolved), JumpEntries, Resolved0),
    exclude(==(unresolved), Resolved0, Resolved),
    atomic_list_concat(Resolved, ', ', Joined),
    format(string(Rust),
        'Instruction::SwitchOnConstantFallthroughPc(vec![~w])', [Joined]).
wam_line_to_rust_instr(["switch_on_structure"|Entries0], _, Options, Rust) :-
    memberchk('$rust_labels'(Assoc), Options),
    !,
    rust_index_entries(Entries0, Entries),
    maplist(rust_pc_entry_structure(Assoc), Entries, Resolved0),
    exclude(==(unresolved), Resolved0, Resolved),
    atomic_list_concat(Resolved, ', ', Joined),
    format(string(Rust), 'Instruction::SwitchOnStructurePc(vec![~w])', [Joined]).
wam_line_to_rust_instr(["switch_on_constant_a2"|Entries0], _, Options, Rust) :-
    memberchk('$rust_labels'(Assoc), Options),
    !,
    rust_index_entries(Entries0, Entries1),
    rust_drop_default_keys(Entries1, Entries),
    maplist(rust_pc_entry_constant(Assoc, unresolved), Entries, Resolved0),
    exclude(==(unresolved), Resolved0, Resolved),
    atomic_list_concat(Resolved, ', ', Joined),
    format(string(Rust), 'Instruction::SwitchOnConstantA2Pc(vec![~w])', [Joined]).

wam_line_to_rust_instr(["call", P, N], Pred/Arity, Options, Rust) :-
    clean_comma(P, CP), clean_comma(N, CN),
    escape_rust_string(CP, ECP),
    (   number_string(Num, CN) -> true ; Num = 0 ),
    (   rust_foreign_rewrite_call(Options, Pred/Arity, ECP, Num, ForeignPred, ForeignArity)
    ->  format(string(Rust),
            'Instruction::CallForeign("~w".to_string(), ~w)', [ForeignPred, ForeignArity])
    ;   format(string(Rust),
            'Instruction::Call("~w".to_string(), ~w)', [ECP, Num])
    ).
wam_line_to_rust_instr(["execute", P], Pred/Arity, Options, Rust) :-
    escape_rust_string(P, EP),
    (   rust_foreign_rewrite_execute(Options, Pred/Arity, EP, ForeignPred, ForeignArity)
    ->  format(string(Rust),
            'Instruction::CallForeign("~w".to_string(), ~w)', [ForeignPred, ForeignArity])
    ;   format(string(Rust),
            'Instruction::Execute("~w".to_string())', [EP])
    ).
% D43 store-backed fact source body: `call_foreign store_pkg/2 2` dispatches
% straight to execute_foreign_predicate (the "seek_fact" native kind), then the
% predicate's `proceed` returns to the caller. Emitted by classify_predicates
% for each rust_wam_fact_sources declaration; the caller reaches the store
% predicate by label exactly like any other predicate, so no call-site rewrite
% is needed (mirrors the Go lane's call_fact_stream + proceed body).
wam_line_to_rust_instr(["call_foreign", P, N], _, _, Rust) :-
    clean_comma(P, CP), clean_comma(N, CN),
    escape_rust_string(CP, ECP),
    (   number_string(Num, CN) -> true ; Num = 0 ),
    format(string(Rust),
        'Instruction::CallForeign("~w".to_string(), ~w)', [ECP, Num]).
wam_line_to_rust_instr(["proceed"], _, _, "Instruction::Proceed").
% R1: builtin calls carry a dispatch route resolved here (instructions.rs
% `builtin_route`). The four core builtins get their own route and run inline
% in the step arm; any other name enters execute_builtin's family cascade at
% the first family whose generated code contains the name as a string
% literal. A family's only claims are literal `"name/N" =>` arms (no guard
% arms; checked by tests/test_wam_rust_r1_encoding.pl), so every family before
% that one does not claim the name, and a family that does not claim a name
% returns false without touching the machine (D124). A name no family's code
% contains takes the full path (route FULL), exactly as before.
wam_line_to_rust_instr(["builtin_call", Op, N], _, Options, Rust) :-
    \+ memberchk(rust_named_calls(true), Options),
    clean_comma(Op, COp), clean_comma(N, CN),
    escape_rust_string(COp, ECOp),
    (   number_string(Num, CN) -> true ; Num = 0 ),
    text_to_string(ECOp, ES),
    rust_builtin_route(ES, Route),
    !,
    format(string(Rust),
        'Instruction::BuiltinCallR(~w, "~w".to_string(), ~w)', [Route, ECOp, Num]).

wam_line_to_rust_instr(["builtin_call", Op, N], _, _, Rust) :-
    clean_comma(Op, COp), clean_comma(N, CN),
    escape_rust_string(COp, ECOp),
    (   number_string(Num, CN) -> true ; Num = 0 ),
    format(string(Rust),
        'Instruction::BuiltinCall("~w".to_string(), ~w)', [ECOp, Num]).
wam_line_to_rust_instr(["begin_aggregate", Type, ValueReg, ResultReg], _, _, Rust) :-
    clean_comma(Type, CType),
    clean_comma(ValueReg, CValueReg),
    clean_comma(ResultReg, CResultReg),
    format(string(Rust),
        'Instruction::BeginAggregate("~w".to_string(), "~w".to_string(), "~w".to_string())',
        [CType, CValueReg, CResultReg]).
% bagof/setof carry a 4th operand: the ISO free-witness registers as
% "'Y1;Y2'" (see aggregate_witness_clause/5 in wam_target.pl). An EMPTY
% witness list means bagof/setof behave as collect-that-fails-when-empty
% (setof additionally sorts), which the Rust aggregate frame implements.
% A NON-empty witness list means ISO grouping — one solution per distinct
% witness binding — which this runtime does not implement; refuse to
% compile rather than emit a silently ungrouped answer.
wam_line_to_rust_instr(["begin_aggregate", Type, ValueReg, ResultReg, Witness],
                       PredIndicator, _, Rust) :-
    clean_comma(Type, CType),
    clean_comma(ValueReg, CValueReg),
    clean_comma(ResultReg, CResultReg),
    clean_comma(Witness, CWitness0),
    rust_strip_witness_quotes(CWitness0, CWitness),
    (   CWitness == ""
    ->  format(string(Rust),
            'Instruction::BeginAggregate("~w".to_string(), "~w".to_string(), "~w".to_string())',
            [CType, CValueReg, CResultReg])
    ;   throw(error(unsupported_wam_instruction(
                        bagof_setof_witness_grouping(CType, CWitness)),
                    context(wam_rust_target:wam_line_to_rust_instr/4,
                            PredIndicator)))
    ).
wam_line_to_rust_instr(["end_aggregate", ValueReg], _, _, Rust) :-
    clean_comma(ValueReg, CValueReg),
    rust_reg_literal(CValueReg, RValueReg),
    format(string(Rust),
        'Instruction::EndAggregate(~w)', [RValueReg]).
% T7 route 2: par_aggregate AggType, EnumLabel, BodyLabel, ResultReg [, InReg...]
% (EnumLabel/BodyLabel are predicate-indicator entry labels, e.g.
% __par_enum_foo/2). Any trailing tokens are the container registers holding the
% aggregate's external inputs, in helper-parameter order (empty for input-less).
% Emitted by rust_rewrite_embedded_aggregates.
wam_line_to_rust_instr(["par_aggregate", Type, EnumLabel, BodyLabel, ResultReg | InRegs0], _, _, Rust) :-
    clean_comma(Type, CType),
    clean_comma(EnumLabel, CEnumLabel),
    clean_comma(BodyLabel, CBodyLabel),
    clean_comma(ResultReg, CResultReg),
    maplist(clean_comma, InRegs0, InRegs),
    findall(Q, ( member(R, InRegs), format(atom(Q), '"~w".to_string()', [R]) ), QuotedRegs),
    atomic_list_concat(QuotedRegs, ', ', RegsInner),
    format(string(Rust),
        'Instruction::ParAggregate("~w".to_string(), "~w".to_string(), "~w".to_string(), "~w".to_string(), vec![~w])',
        [CType, CEnumLabel, CBodyLabel, CResultReg, RegsInner]).
% R0a (D135): the clause-entry try_me_else of a multi-clause predicate
% (`try_me_else L_<Pred>_<Arity>_2`, emitted by wam_target's clause chain)
% becomes TryMeElseArgs(Label, Arity) when the program-wide liveness check
% (rust_r0a_instr_options/4) put '$r0a_clause_cp_args' in Options: its
% choice point saves only A1..A<Arity>. Every other try_me_else (ITE guards,
% disjunctions: L_ite_else_N; indexing chains) keeps the full dirty-set save.
wam_line_to_rust_instr(["try_me_else", Label], Pred/Arity, Options, Rust) :-
    memberchk('$r0a_clause_cp_args', Options),
    format(string(Expected), "L_~w_~w_2", [Pred, Arity]),
    text_to_string(Label, LabelS),
    LabelS == Expected,
    !,
    escape_rust_string(Label, ELabel),
    format(string(Rust),
        'Instruction::TryMeElseArgs("~w".to_string(), ~w)', [ELabel, Arity]).
wam_line_to_rust_instr(["try_me_else", Label], _, _, Rust) :-
    escape_rust_string(Label, ELabel),
    format(string(Rust),
        'Instruction::TryMeElse("~w".to_string())', [ELabel]).
% D138: the indexed dispatch chain's try/retry/trust (format_dispatch_chain/5
% in wam_target.pl) have standard-WAM semantics -- the choice point's
% alternative is the NEXT chain instruction and control JUMPS to the body
% label. They used to be mapped to TryMeElse/RetryMeElse/TrustMe, which take
% the label as the alternative and fall through: a key shared by several
% clauses ran off the end of the chain and returned no solutions.
wam_line_to_rust_instr(["try", Label], _, _, Rust) :-
    escape_rust_string(Label, ELabel),
    format(string(Rust),
        'Instruction::Try("~w".to_string())', [ELabel]).
wam_line_to_rust_instr(["trust_me"], _, _, "Instruction::TrustMe").
wam_line_to_rust_instr(["trust", Label], _, _, Rust) :-
    escape_rust_string(Label, ELabel),
    format(string(Rust),
        'Instruction::Trust("~w".to_string())', [ELabel]).
wam_line_to_rust_instr(["retry_me_else", Label], _, _, Rust) :-
    escape_rust_string(Label, ELabel),
    format(string(Rust),
        'Instruction::RetryMeElse("~w".to_string())', [ELabel]).
wam_line_to_rust_instr(["retry", Label], _, _, Rust) :-
    escape_rust_string(Label, ELabel),
    format(string(Rust),
        'Instruction::Retry("~w".to_string())', [ELabel]).
wam_line_to_rust_instr(["jump", Label], _, _, Rust) :-
    escape_rust_string(Label, ELabel),
    format(string(Rust),
        'Instruction::Jump("~w".to_string())', [ELabel]).
% M144: legacy cut_ite (only emitted when ite_use_y_level is off) pops
% the single ITE guard CP. Mis-cuts when the condition pushed inner CPs
% - the same limitation the LLVM target had pre-M17 - but strictly
% better than the previous NoOp translation, which never committed at
% all. The Rust compile path now defaults ite_use_y_level(true), so
% normal compiles emit get_level/cut instead.
wam_line_to_rust_instr(["cut_ite"], _, _, "Instruction::CutIte").
wam_line_to_rust_instr(["get_level", Yn], _, _, Rust) :-
    clean_comma(Yn, CYn),
    format(string(Rust), 'Instruction::GetLevel("~w".to_string())', [CYn]).
wam_line_to_rust_instr(["cut", Yn], _, _, Rust) :-
    clean_comma(Yn, CYn),
    format(string(Rust), 'Instruction::CutTo("~w".to_string())', [CYn]).
% Indexing instructions. Each entry is `Key:Label`; rust_index_entries/2
% first re-joins a quoted key with its label (see there).
wam_line_to_rust_instr(["switch_on_constant"|Entries0], _, _, Rust) :-
    rust_index_entries(Entries0, Entries),
    maplist(parse_index_entry_constant, Entries, RustEntries),
    atomic_list_concat(RustEntries, ', ', Joined),
    format(string(Rust), 'Instruction::SwitchOnConstant(vec![~w])', [Joined]).
wam_line_to_rust_instr(["switch_on_constant_fallthrough"|Entries0], _, _, Rust) :-
    rust_index_entries(Entries0, Entries),
    % Entries with a "default" target mean "fall through" for that key, so
    % they carry no jump and are dropped from the table. Emitting this as a
    % real instruction (rather than the unknown-fallback comment) keeps every
    % later label PC aligned — the missing instruction shifted them by one.
    rust_drop_default_keys(Entries, JumpEntries),
    maplist(parse_index_entry_constant, JumpEntries, RustEntries),
    atomic_list_concat(RustEntries, ', ', Joined),
    format(string(Rust),
        'Instruction::SwitchOnConstantFallthrough(vec![~w])', [Joined]).
wam_line_to_rust_instr(["switch_on_structure"|Entries0], _, _, Rust) :-
    rust_index_entries(Entries0, Entries),
    maplist(parse_index_entry_structure, Entries, RustEntries),
    atomic_list_concat(RustEntries, ', ', Joined),
    format(string(Rust), 'Instruction::SwitchOnStructure(vec![~w])', [Joined]).
wam_line_to_rust_instr(["switch_on_constant_a2"|Entries0], _, _, Rust) :-
    rust_index_entries(Entries0, Entries1),
    % Same per-clause table shape as the _fallthrough form (A2 also falls
    % through on a miss), so the same "default" rule applies.
    rust_drop_default_keys(Entries1, Entries),
    maplist(parse_index_entry_constant, Entries, RustEntries),
    atomic_list_concat(RustEntries, ', ', Joined),
    format(string(Rust), 'Instruction::SwitchOnConstantA2(vec![~w])', [Joined]).
% Fallback for unknown instructions. Emit a real NoOp (not a bare comment):
% a comment is dropped from the vec! literal, which shifts every later label
% PC by one and corrupts backtracking (a missing trust_me/retry_me_else made
% the choice point loop). NoOp preserves alignment, and for the indexing
% hints that land here (switch_on_term, ...) falling through to the
% try_me_else chain is correct.
%
% Only indexing hints (switch_on_*) may become NoOp. Any other
% untranslated instruction is an error: as a NoOp it silently did
% nothing (arg/3 left its result unbound).
wam_line_to_rust_instr([Op | Rest], _, _, Rust) :-
    atom_string(OpA, Op),
    sub_atom(OpA, 0, _, _, switch_on_),
    !,
    atomic_list_concat([Op | Rest], ' ', Joined),
    format(string(Rust), 'Instruction::NoOp /* indexing hint: ~w */', [Joined]).
wam_line_to_rust_instr(Parts, _, _, _) :-
    throw(error(unsupported_instruction_tokens(Parts), wam_line_to_rust_instr/4)).

%% rust_strip_witness_quotes(+Raw, -Inner)
%  "'Y1;Y2'" -> "Y1;Y2"; "''" -> "".
rust_strip_witness_quotes(Raw, Inner) :-
    text_to_string(Raw, S0),
    (   string_concat("'", Rest, S0),
        string_concat(Mid, "'", Rest)
    ->  Inner = Mid
    ;   Inner = S0
    ).

%% rust_const_value(+Const, -RustValueExpr)
%  Render a WAM constant token as the right Value variant. Numeric
%  constants MUST become Value::Integer/Value::Float, not Value::Atom:
%  put_constant/get_constant previously emitted Value::Atom("28") for the
%  integer 28, so `R is <expr>` with R bound to a ground integer (the head
%  arg, e.g. cbi_arith(28) or the cfib(N,R) result check) failed — is/2's
%  result match only handles Unbound/Integer/Float, not Atom. That failure
%  triggered runaway backtracking in recursive programs (fib). set_/
%  unify_constant already did this; this routes the remaining two through
%  the same rule.
rust_const_value(C, Expr) :-
    wam_classify_constant_token(C, Class),
    (   Class = integer(N)
    ->  format(string(Expr), 'Value::Integer(~w)', [N])
    ;   Class = float(N)
    ->  format(string(Expr), 'Value::Float(~w)', [N])
    ;   Class = atom(A)
    ->  escape_rust_string(A, Escaped),
        format(string(Expr), 'Value::Atom("~w".to_string().into())', [Escaped])
    ).

rust_foreign_rewrite_call(Options, CurrentPred, TargetPredArity, Num, ForeignPred, ForeignArity) :-
    option(foreign_lowering(ForeignSpec), Options),
    rust_foreign_spec(CurrentPred, ForeignSpec, _, RewriteCalls, ForeignPred/ForeignArity),
    member(TargetPred/TargetArity, RewriteCalls),
    format(string(ExpectedTarget), "~w/~w", [TargetPred, TargetArity]),
    TargetPredArity == ExpectedTarget,
    Num =:= ForeignArity.

rust_foreign_rewrite_execute(Options, CurrentPred, TargetPredArity, ForeignPred, ForeignArity) :-
    option(foreign_lowering(ForeignSpec), Options),
    rust_foreign_spec(CurrentPred, ForeignSpec, _, RewriteCalls, ForeignPred/ForeignArity),
    member(TargetPred/TargetArity, RewriteCalls),
    format(string(ExpectedTarget), "~w/~w", [TargetPred, TargetArity]),
    TargetPredArity == ExpectedTarget.

rust_foreign_spec(Pred/Arity,
        foreign_predicate(Pred/Arity, SetupOps, RewriteCalls),
        SetupOps,
        RewriteCalls,
        Pred/Arity) :-
    is_list(SetupOps),
    is_list(RewriteCalls).

%% is_default_index_entry(+Entry) — true for a "K:default" switch entry.
is_default_index_entry(Entry) :-
    ( string(Entry) -> S = Entry ; atom_string(Entry, S) ),
    sub_string(S, _, _, 0, ":default").

%% rust_index_entries(+Tokens, -Entries)
%  D138: wam_tokenize_line/2 ends a quoted token at its closing quote, so a
%  quoted key (`'Hello World':L_..`, `'a:b':L_..`) arrives as two tokens,
%  the key and `:Label`. Re-join every `:`-led token onto the key before it.
%  (Unquoted entries arrive whole.)
rust_index_entries([], []).
rust_index_entries([Key, Tok|Rest], Entries) :-
    string_concat(":", _, Tok),
    !,
    string_concat(Key, Tok, Entry),
    rust_index_entries([Entry|Rest], Entries).
rust_index_entries([E|Rest], [E|Entries]) :-
    rust_index_entries(Rest, Entries).

%% rust_drop_default_keys(+Entries, -JumpEntries)
%  The _fallthrough and second-argument tables list one entry PER CLAUSE in
%  clause order (build_constant_index/5), so a key can repeat, and the
%  runtime takes a key's FIRST entry. A first entry "default" (clause 1)
%  means "run the whole try_me_else chain" -- a fall-through, i.e. no table
%  hit -- so D138 drops EVERY entry of such a key. Dropping only the
%  "default" entry let a later entry of the same key win: `a:default ..
%  a:L_p_3_3` entered at clause 3 and lost clause 1.
rust_drop_default_keys(Entries, JumpEntries) :-
    findall(K,
            ( member(E, Entries),
              is_default_index_entry(E),
              rust_index_entry_split(E, K, _) ),
            DefaultKeys),
    exclude(rust_entry_key_in(DefaultKeys), Entries, JumpEntries).

rust_entry_key_in(Keys, Entry) :-
    rust_index_entry_split(Entry, K, _),
    memberchk(K, Keys).

%% rust_index_entry_split(+Entry, -KeyStr, -Label) is semidet.
%  Split `Key:Label` at the LAST colon: labels never contain one, keys may
%  (`'a:b'`).
rust_index_entry_split(Entry, KeyStr, Label) :-
    findall(B, sub_string(Entry, B, 1, _, ":"), Bs),
    max_list(Bs, Before),
    sub_string(Entry, 0, Before, _, KeyStr),
    LabelStart is Before + 1,
    sub_string(Entry, LabelStart, _, 0, Label).

%  D138: the key is classified exactly like a get_constant operand
%  (rust_const_value/2), so the table key and the clause head's constant are
%  the same Value: a float key used to be emitted as Value::Integer(2.5) (a
%  compile error), `true`/`false` as Value::Bool (never equal to the atom a
%  head or a caller builds), and a quoted atom kept its quotes.
parse_index_entry_constant(Entry, Rust) :-
    (   rust_index_entry_split(Entry, ValStr, Label)
    ->  rust_const_value(ValStr, VExpr),
        escape_rust_string(Label, ELabel),
        format(string(Rust), '(~w, "~w".to_string())', [VExpr, ELabel])
    ;   escape_rust_string(Entry, EEntry),
        format(string(Rust), '(Value::Atom("~w".to_string().into()), "unknown".to_string())', [EEntry])
    ).

%  A structure key is `Name/Arity`; quote_wam_constant/2 quotes it when the
%  name needs quoting ('Foo/1'), and the runtime compares the bare text.
parse_index_entry_structure(Entry, Rust) :-
    (   rust_index_entry_split(Entry, FunctorTok, Label)
    ->  wam_classify_constant_token(FunctorTok, Class),
        (   Class = atom(Functor0) -> true ; Functor0 = FunctorTok ),
        escape_rust_string(Functor0, Functor),
        escape_rust_string(Label, ELabel),
        format(string(Rust), '("~w".to_string(), "~w".to_string())', [Functor, ELabel])
    ;   escape_rust_string(Entry, EEntry),
        format(string(Rust), '("~w".to_string(), "unknown".to_string())', [EEntry])
    ).


%% rust_label_pc(+Options, +Label, -PC) is semidet.
rust_label_pc(Options, Label, PC) :-
    memberchk('$rust_labels'(Assoc), Options),
    text_to_string(Label, LabelS),
    get_assoc(LabelS, Assoc, PC).

%% rust_pc_entry_constant(+Assoc, +DefaultMode, +Entry, -Rust)
%  `(Value, pc)` for a `Key:Label` entry, or `unresolved`. DefaultMode
%  default_zero maps a "default" label to PC 0 (fall through).
rust_pc_entry_constant(Assoc, DefaultMode, Entry, Rust) :-
    (   rust_index_entry_split(Entry, ValStr, Label)
    ->  (   Label == "default", DefaultMode == default_zero
        ->  PC = 0
        ;   get_assoc(Label, Assoc, PC)
        ->  true
        ;   PC = none
        ),
        (   PC == none
        ->  Rust = unresolved
        ;   rust_const_value(ValStr, VExpr),
            format(string(Rust), '(~w, ~w)', [VExpr, PC])
        )
    ;   Rust = unresolved
    ).

%% rust_pc_entry_structure(+Assoc, +Entry, -Rust)
rust_pc_entry_structure(Assoc, Entry, Rust) :-
    (   rust_index_entry_split(Entry, FunctorTok, Label),
        get_assoc(Label, Assoc, PC)
    ->  wam_classify_constant_token(FunctorTok, Class),
        (   Class = atom(Functor0) -> true ; Functor0 = FunctorTok ),
        escape_rust_string(Functor0, Functor),
        format(string(Rust), '("~w".to_string(), ~w)', [Functor, PC])
    ;   Rust = unresolved
    ).

%% rust_wam_label_assoc(+Groups, +Assoc0, -Assoc)
%  Groups: g(Lines, StartPC) per predicate, in program order. The label -> PC
%  table wam_lines_to_rust/6 emits as `labels.insert(..)` lines: a label names
%  the PC of the next instruction line, and a later insert of the same label
%  replaces an earlier one, as HashMap::insert does.
rust_wam_label_assoc([], A, A).
rust_wam_label_assoc([g(Lines, PC0)|Gs], A0, A) :-
    rust_wam_lines_labels(Lines, PC0, A0, A1),
    rust_wam_label_assoc(Gs, A1, A).

rust_wam_lines_labels([], _, A, A).
rust_wam_lines_labels([Line|Rest], PC, A0, A) :-
    wam_tokenize_line(Line, Parts),
    (   Parts == []
    ->  rust_wam_lines_labels(Rest, PC, A0, A)
    ;   Parts = [First|_],
        sub_string(First, _, 1, 0, ":")
    ->  sub_string(First, 0, _, 1, Name0),
        text_to_string(Name0, Name),
        put_assoc(Name, A0, PC, A1),
        rust_wam_lines_labels(Rest, PC, A1, A)
    ;   PC1 is PC + 1,
        rust_wam_lines_labels(Rest, PC1, A0, A)
    ).

%% rust_lowered_dispatch_keys(+DispatchCode, -Keys)
%  The predicate keys `lowered_call` routes (its `"<key>" =>` arms).
rust_lowered_dispatch_keys(Code, Keys) :-
    split_string(Code, "\n", "", Lines),
    findall(Key,
            ( member(L, Lines),
              sub_string(L, 0, 9, _, "        \""),
              sub_string(L, 9, _, 0, Rest),
              sub_string(Rest, B, _, _, "\" =>"),
              sub_string(Rest, 0, B, _, EKey),
              rust_unescape_string(EKey, Key) ),
            Keys).

%% rust_unescape_string(+Escaped, -Text)
%  Inverse of escape_rust_string/2 (`\\` and `\"` only).
rust_unescape_string(Escaped, Text) :-
    string_codes(Escaped, Cs0),
    rust_unescape_codes(Cs0, Cs),
    string_codes(Text, Cs).

rust_unescape_codes([], []).
rust_unescape_codes([0'\\, C|Cs], [C|Rs]) :- !, rust_unescape_codes(Cs, Rs).
rust_unescape_codes([C|Cs], [C|Rs]) :- rust_unescape_codes(Cs, Rs).


%% rust_builtin_route(+EscapedName, -Route) is det.
%  R1 builtin dispatch route (instructions.rs `builtin_route`): 0..3 for the
%  four core builtins execute_builtin matches first, 4..9 for the first
%  family (arith, io, type, term, ext, meta: the cascade order) whose
%  generated code contains the name as a Rust string literal, 10 (the full
%  path) otherwise. EscapedName is the name as escape_rust_string/2 writes it,
%  which is how it appears inside the families' literals.
rust_builtin_route("true/0", 0) :- !.
rust_builtin_route("fail/0", 1) :- !.
rust_builtin_route("!/0", 2) :- !.
rust_builtin_route("=/2", 3) :- !.
rust_builtin_route(Name, Route) :-
    rust_builtin_family_codes(Families),
    format(string(Quoted), "\"~w\"", [Name]),
    (   member(R-Code, Families),
        sub_string(Code, _, _, _, Quoted)
    ->  Route = R
    ;   Route = 10
    ).

:- dynamic rust_builtin_family_codes_cache/1.

%% rust_builtin_family_codes(-Families) is det.
%  Route-Code for each builtin family, in cascade order: exactly the Rust
%  code compile_wam_helpers_to_rust/2 emits for that family.
rust_builtin_family_codes(Families) :-
    (   rust_builtin_family_codes_cache(Families0)
    ->  Families = Families0
    ;   compile_execute_arith_builtin_to_rust(C4),
        compile_execute_io_builtin_to_rust(C5),
        compile_execute_type_builtin_to_rust(C6),
        compile_execute_term_builtin_to_rust(C7),
        compile_execute_ext_builtin_to_rust(C8),
        compile_execute_meta_builtin_to_rust(C9),
        Families0 = [4-C4, 5-C5, 6-C6, 7-C7, 8-C8, 9-C9],
        assertz(rust_builtin_family_codes_cache(Families0)),
        Families = Families0
    ).

clean_comma(Str, Clean) :-
    (   sub_string(Str, _, 1, 0, ",")
    ->  sub_string(Str, 0, _, 1, Clean)
    ;   Clean = Str
    ).

%% escape_rust_string(+In, -Out)
%  Escapes backslashes and double-quotes for embedding in a Rust string literal.
escape_rust_string(In, Out) :-
    atom_string(In, S),
    split_string(S, "\\", "", Parts),
    atomics_to_string(Parts, "\\\\", Escaped1),
    split_string(Escaped1, "\"", "", Parts2),
    atomics_to_string(Parts2, "\\\"", Out).

atomics_to_string([], _, "").
atomics_to_string([X], _, X).
atomics_to_string([X, Y|Rest], Sep, Result) :-
    atomics_to_string([Y|Rest], Sep, Tail),
    string_concat(X, Sep, XSep),
    string_concat(XSep, Tail, Result).

build_rust_wam_arg_list(0, "vm: &mut WamState") :- !.
build_rust_wam_arg_list(Arity, ArgList) :-
    numlist(1, Arity, Indices),
    maplist([I, S]>>format(atom(S), "a~w: Value", [I]), Indices, Parts),
    atomic_list_concat(['vm: &mut WamState'|Parts], ', ', ArgList).

build_rust_wam_arg_setup(0, "") :- !.
build_rust_wam_arg_setup(Arity, Setup) :-
    numlist(1, Arity, Indices),
    maplist([I, S]>>format(string(S),
        '    vm.set_reg("A~w", a~w);', [I, I]), Indices, Lines),
    atomic_list_concat(Lines, '\n', Setup).

% ============================================================================
% FFI KERNEL DETECTION AND RUST REGISTRATION CODE GENERATION
% ============================================================================

%% detect_kernels(+Predicates, -DetectedKernels)
%  Run shared kernel detection on each predicate. Returns a list of
%  Key-Kernel pairs where Key is 'pred/arity' atom and Kernel is the
%  full recursive_kernel(Kind, Pred/Arity, ConfigOps) term.
detect_kernels([], []).
detect_kernels([PI|Rest], Kernels) :-
    (   PI = Module:Pred/Arity -> true ; PI = Pred/Arity, Module = user ),
    functor(Head, Pred, Arity),
    (   rust_runtime_parser_support_module(Module)
    ->  Clauses = []
    ;   catch(findall(Head-Body, Module:clause(Head, Body), Clauses),
              _, Clauses = [])
    ),
    (   Clauses \= [],
        detect_recursive_kernel(Pred, Arity, Clauses, Kernel)
    ->  format(atom(Key), '~w/~w', [Pred, Arity]),
        Kernels = [Key-Kernel|RestKernels]
    ;   Kernels = RestKernels
    ),
    detect_kernels(Rest, RestKernels).

%% rust_maybe_upgrade_bidirectional(+Options, +Kernel0, -Kernel)
%  kernel_mode(bidirectional) upgrades a detected category_ancestor
%  kernel to bidirectional_ancestor. Mirrors the Haskell/F# targets
%  (maybe_upgrade_bidirectional) — explicit opt-in, never default.
%  The upgraded kernel has a 5-ary interface:
%      Pred(Cat, Root, TotalHops, ParentHops, ChildHops)
%  streaming one solution per budget-feasible path between Cat and
%  Root (parent hops cost parent_step_cost, child hops cost
%  child_step_cost, pruned at cost_budget with an A* lower bound).
%  Cost overrides and the child edge predicate may be passed as
%  project options: parent_step_cost/1, child_step_cost/1,
%  cost_budget/1 (floats), child_pred/1 (atom; default
%  category_child — when absent at runtime the index is derived by
%  reversing the eager parent table).
rust_maybe_upgrade_bidirectional(Options,
        recursive_kernel(category_ancestor, Pred/4, Config0),
        recursive_kernel(bidirectional_ancestor, Pred/5, Config)) :-
    option(kernel_mode(bidirectional), Options),
    !,
    rust_bidirectional_config_extras(Options, Extras),
    append(Config0, Extras, Config).
rust_maybe_upgrade_bidirectional(_, Kernel, Kernel).

rust_bidirectional_config_extras(Options, Extras) :-
    findall(Term,
        ( member(Key, [parent_step_cost, child_step_cost, cost_budget,
                       child_pred]),
          Term =.. [Key, _],
          option(Term, Options) ),
        Extras).

%% rust_maybe_upgrade_boundary(+Options, +Kernel0, -Kernel)
%  boundary_optimization(true) upgrades a detected category_ancestor kernel to
%  the category_ancestor_boundary kernel (the boundary-distribution
%  optimization). Explicit opt-in, never default — see
%  WAM_RUST_BOUNDARY_DISTRIBUTION_{PHILOSOPHY,SPECIFICATION,CACHE_PLAN}.md.
%  The upgraded kernel has a 3-ary interface:
%      Pred(Cat, Root, Result)
%  emitting ONE deterministic result (no choice point) read from the
%  path-length measure of the spliced boundary histogram. The result_extractor
%  config selects which read: scalar (weighted_power), effective_distance
%  (d_eff = WeightSum^(-1/N)), distribution (the raw histogram), or
%  shortest_distance (the cycle-correct min-plus shortest hop-distance to root,
%  read from the distance cache rather than the histogram — increment 2).
%
%  Config extras (project options, with defaults):
%    boundary_weight_n(N)            — the functional exponent N (default 2.0)
%    boundary_result_extractor(E)    — scalar | effective_distance | distribution
%                                      | shortest_distance   (default scalar)
%
%  max_depth and edge_pred carry over from the detected category_ancestor
%  config. The boundary side-table (build_boundary_suffix) is a separate runtime
%  precompute; with an empty side-table the kernel degrades to full enumeration
%  (still correct — the splice is an exact mirror of the production walk), so the
%  lowering is correct by default and the speedup is unlocked once boundary
%  nodes are precomputed.
rust_maybe_upgrade_boundary(Options,
        recursive_kernel(category_ancestor, Pred/4, Config0),
        recursive_kernel(category_ancestor_boundary, Pred/3, Config)) :-
    option(boundary_optimization(true), Options),
    !,
    option(boundary_weight_n(N), Options, 2.0),
    option(boundary_result_extractor(Extractor), Options, scalar),
    append(Config0, [weight_n(N), result_extractor(Extractor)], Config).
rust_maybe_upgrade_boundary(_, Kernel, Kernel).

%% rust_maybe_upgrade_kernel(+Options, +Kernel0, -Kernel)
%  Apply the available opt-in upgrades to a detected category_ancestor kernel.
%  bidirectional and boundary are mutually exclusive (both rewrite
%  category_ancestor): if bidirectional fires first, the boundary upgrade no
%  longer matches; if neither option is set, both are no-ops.
rust_maybe_upgrade_kernel(Options, Kernel0, Kernel) :-
    rust_maybe_upgrade_bidirectional(Options, Kernel0, Kernel1),
    rust_maybe_upgrade_boundary(Options, Kernel1, Kernel).

%% rust_upgrade_kernel_pair(+Options, +Key0-Kernel0, -Key-Kernel)
%  Apply the bidirectional upgrade to a detected Key-Kernel pair,
%  rewriting the key to the upgraded predicate indicator (Pred/5) so
%  registration, dispatch, and the public wrapper stay consistent.
rust_upgrade_kernel_pair(Options, Key0-Kernel0, Key-Kernel) :-
    rust_maybe_upgrade_kernel(Options, Kernel0, Kernel),
    (   Kernel0 == Kernel
    ->  Key = Key0
    ;   Kernel = recursive_kernel(Kind, Pred/Arity, _),
        format(atom(Key), '~w/~w', [Pred, Arity]),
        format(user_error, '[WAM-Rust] kernel upgraded: ~w -> ~w (~w)~n',
               [Key0, Kind, Key])
    ).

%% rust_bidirectional_wrapper_code(+Pred, +Kernel, -Code)
%  Public 5-ary wrapper for an upgraded bidirectional_ancestor kernel:
%  Pred(Cat, Root, TotalHops, ParentHops, ChildHops). Self-registers
%  the kernel metadata + configs (like the other kernel wrappers) and
%  dispatches through execute_foreign_predicate. Parent edge facts must
%  be registered on the VM beforehand (register_ffi_fact_pairs or a
%  lazy lookup source); the child-direction index is derived on first
%  call when absent.
rust_bidirectional_wrapper_code(Pred, Kernel, Code) :-
    Kernel = recursive_kernel(bidirectional_ancestor, Pred/5, _),
    rust_safe_function_name(Pred, FuncName),
    format(atom(Key), '~w/5', [Pred]),
    with_output_to(string(RegLines), emit_kernel_registration(Key-Kernel)),
    format(string(Code),
'/// Bidirectional ancestor kernel wrapper (5-ary):
/// ~w(Cat, Root, TotalHops, ParentHops, ChildHops).
/// Upgraded from a detected category_ancestor kernel by
/// kernel_mode(bidirectional). Register parent edges on the VM first
/// (register_ffi_fact_pairs or a lazy lookup source); the
/// child-direction index is derived on first call when absent.
pub fn ~w(vm: &mut WamState, a1: Value, a2: Value, a3: Value, a4: Value, a5: Value) -> bool {
    vm.code = std::sync::Arc::new(Vec::new());
    vm.labels = std::collections::HashMap::new();
    vm.pc = 1;
~w    vm.set_reg("A1", a1);
    vm.set_reg("A2", a2);
    vm.set_reg("A3", a3);
    vm.set_reg("A4", a4);
    vm.set_reg("A5", a5);
    vm.execute_foreign_predicate("~w", 5)
}', [Pred, FuncName, RegLines, Pred]).

%% rust_boundary_wrapper_code(+Pred, +Kernel, -Code)
%  Public 3-ary wrapper for an upgraded category_ancestor_boundary kernel:
%  Pred(Cat, Root, Result). Self-registers the kernel metadata + configs (like
%  the other kernel wrappers) and dispatches through execute_foreign_predicate,
%  binding A3 to the single deterministic result. Register parent edges on the
%  VM first (register_ffi_fact_pairs or a lazy lookup source). The boundary
%  side-table is a separate precompute (vm.build_boundary_suffix); with an empty
%  side-table the kernel still returns the correct aggregate by full enumeration.
rust_boundary_wrapper_code(Pred, Kernel, Code) :-
    Kernel = recursive_kernel(category_ancestor_boundary, Pred/3, _),
    rust_safe_function_name(Pred, FuncName),
    format(atom(Key), '~w/3', [Pred]),
    with_output_to(string(RegLines), emit_kernel_registration(Key-Kernel)),
    format(string(Code),
'/// Boundary-distribution ancestor kernel wrapper (3-ary):
/// ~w(Cat, Root, Result).
/// Upgraded from a detected category_ancestor kernel by
/// boundary_optimization(true). Register parent edges on the VM first
/// (register_ffi_fact_pairs or a lazy lookup source); precompute the
/// boundary side-table to unlock the splice speedup — call
/// vm.build_boundary_suffix_root_near(root, d_pre, max_depth, edge_pred)
/// after loading min_dist to pick + precompute the root-near band, or
/// vm.build_boundary_suffix(band, ..) for an explicit band. An empty
/// side-table degrades to full enumeration (still correct).
pub fn ~w(vm: &mut WamState, a1: Value, a2: Value, a3: Value) -> bool {
    vm.code = std::sync::Arc::new(Vec::new());
    vm.labels = std::collections::HashMap::new();
    vm.pc = 1;
~w    vm.set_reg("A1", a1);
    vm.set_reg("A2", a2);
    vm.set_reg("A3", a3);
    vm.execute_foreign_predicate("~w", 3)
}', [Pred, FuncName, RegLines, Pred]).

%% generate_setup_foreign_predicates_rust(+DetectedKernels, -RustCode)
%  Generates a Rust function that registers all detected FFI kernels with
%  the WamState at startup. Uses kernel_metadata/4 and kernel_config/2 to
%  produce the correct register_foreign_* calls for each kernel.
generate_setup_foreign_predicates_rust([], Code) :- !,
    Code = "pub fn setup_foreign_predicates(_vm: &mut WamState) {\n    // No kernels detected\n}\n\npub fn foreign_pred_keys() -> HashSet<String> {\n    HashSet::new()\n}".
generate_setup_foreign_predicates_rust(DetectedKernels, Code) :-
    pairs_keys(DetectedKernels, Keys),
    with_output_to(string(Body), (
        format('pub fn setup_foreign_predicates(vm: &mut WamState) {~n'),
        forall(member(KV, DetectedKernels), emit_kernel_registration(KV)),
        format('}~n~n'),
        format('pub fn foreign_pred_keys() -> HashSet<String> {~n'),
        format('    let mut s = HashSet::new();~n'),
        forall(member(K, Keys),
               format('    s.insert("~w".to_string());~n', [K])),
        format('    s~n'),
        format('}~n')
    )),
    Code = Body.

%% rust_generate_setup_foreign(+DetectedKernels, +StoreLines, +StoreKeys, -Code)
%  setup_foreign_predicates() + foreign_pred_keys() combining detected FFI
%  kernels and D43 store-backed seek sources. Delegates to the kernel-only
%  generator when nothing at all is registered (keeps the `_vm` no-arg form).
rust_generate_setup_foreign(Kernels, StoreLines, StoreKeys, Code) :-
    (   Kernels == [], StoreLines == []
    ->  generate_setup_foreign_predicates_rust([], Code)
    ;   pairs_keys(Kernels, KKeys),
        with_output_to(string(Body), (
            format('pub fn setup_foreign_predicates(vm: &mut WamState) {~n'),
            forall(member(KV, Kernels), emit_kernel_registration(KV)),
            forall(member(Line, StoreLines), format('~w~n', [Line])),
            format('}~n~n'),
            format('pub fn foreign_pred_keys() -> HashSet<String> {~n'),
            format('    let mut s = HashSet::new();~n'),
            forall(member(K, KKeys),
                   format('    s.insert("~w".to_string());~n', [K])),
            forall(member(K, StoreKeys),
                   format('    s.insert("~w".to_string());~n', [K])),
            format('    s~n'),
            format('}~n')
        )),
        Code = Body
    ).

%% emit_kernel_registration(+Key-Kernel)
%  Emit Rust registration statements for a single detected kernel.
emit_kernel_registration(Key-Kernel) :-
    kernel_metadata(Kernel, NativeKind, ResultLayout, ResultMode),
    kernel_config(Kernel, ConfigOps),
    format('    vm.register_foreign_predicate("~w");~n', [Key]),
    format('    vm.register_foreign_native_kind("~w", "~w");~n', [Key, NativeKind]),
    ResultLayout =.. [tuple, N],
    format('    vm.register_foreign_result_layout("~w", "tuple(~w)");~n', [Key, N]),
    format('    vm.register_foreign_result_mode("~w", "~w");~n', [Key, ResultMode]),
    emit_kernel_config_ops(Key, ConfigOps).

%% emit_kernel_config_ops(+Key, +ConfigOps)
%  Emit register_foreign_usize_config / register_foreign_string_config
%  calls for each config operation extracted from the kernel.
emit_kernel_config_ops(_, []).
emit_kernel_config_ops(Key, [Op|Rest]) :-
    Op =.. [ConfigKey, RawValue],
    (   RawValue = EdgePred/_ ->
        % edge_pred(foo/2) -> register string config "edge_pred" = "foo"
        format('    vm.register_foreign_string_config("~w", "~w", "~w");~n',
               [Key, ConfigKey, EdgePred])
    ;   integer(RawValue) ->
        format('    vm.register_foreign_usize_config("~w", "~w", ~w);~n',
               [Key, ConfigKey, RawValue])
    ;   float(RawValue) ->
        format('    vm.register_foreign_f64_config("~w", "~w", ~w);~n',
               [Key, ConfigKey, RawValue])
    ;   atom(RawValue) ->
        format('    vm.register_foreign_string_config("~w", "~w", "~w");~n',
               [Key, ConfigKey, RawValue])
    ;   true  % skip unknown config types
    ),
    emit_kernel_config_ops(Key, Rest).

% ============================================================================
% CARGO PROJECT GENERATION
% ============================================================================

%% write_wam_rust_project(+Predicates, +Options, +ProjectDir)
%  Generates a complete Cargo crate with:
%  - Cargo.toml
%  - src/value.rs      (Value enum — from template)
%  - src/instructions.rs (Instruction enum — from template)
%  - src/state.rs      (WamState struct — from template + transpiled runtime)
%  - src/lib.rs        (module layout + compiled predicates)
%
%  Predicates is a list of Module:Pred/Arity indicators to compile.
%  Each predicate is attempted via native lowering first, falling back
%  to WAM compilation.
%
%  Options:
%    module_name(Name)   — crate/module name (default: 'wam_generated')
%    wam_fallback(Bool)  — enable/disable WAM fallback (default: true)
%    include_runtime(Bool) — include transpiled WAM runtime (default: true)
%    emit_mode(Mode)     — interpreter | functions (default: interpreter)
%    parallel(Bool)      — enable Rayon parallel execution (default: false)
%    kernel_mode(bidirectional) — upgrade detected category_ancestor
%                          kernels to the 5-ary bidirectional_ancestor
%                          kernel (see rust_maybe_upgrade_bidirectional/3)
%    boundary_optimization(Bool) — upgrade detected category_ancestor
%                          kernels to the 3-ary category_ancestor_boundary
%                          kernel, the boundary-distribution optimization
%                          (default false; see rust_maybe_upgrade_boundary/3).
%                          Tunables: boundary_weight_n(N) (default 2.0),
%                          boundary_result_extractor(scalar | effective_distance
%                          | distribution | shortest_distance; default scalar).
%    csr_child_index(Bool) — emit src/csr_fact_source.rs, a LookupSource
%                          over the reverse-CSR artifact for the
%                          bidirectional kernel child direction
%                          (default: false)
write_wam_rust_project(Predicates, Options, ProjectDir) :-
    option(module_name(ModuleName), Options, 'wam_generated'),
    get_time(TimeStamp),
    format_time(string(Date), "%Y-%m-%d %H:%M:%S", TimeStamp),
    wam_target_runtime_parser(wam_rust, Options, RuntimeParserMode),
    rust_validate_runtime_parser_mode(Predicates, RuntimeParserMode),
    rust_project_predicates(Predicates, RuntimeParserMode, ProjectPredicates),

    % Detect recursive kernels in the predicate list. Detected kernels
    % are handled by the FFI (execute_foreign_predicate) at runtime and
    % are excluded from WAM compilation. The detected kernel list is used
    % to auto-generate setup_foreign_predicates() in lib.rs.
    (   option(no_kernels(true), Options)
    ->  DetectedKernels = [],
        format(user_error, '[WAM-Rust] kernel detection suppressed~n', [])
    ;   detect_kernels(ProjectPredicates, DetectedKernels0),
        maplist(rust_upgrade_kernel_pair(Options), DetectedKernels0, DetectedKernels),
        (   DetectedKernels \= []
        ->  pairs_keys(DetectedKernels, DetectedKeys),
            format(user_error, '[WAM-Rust] detected kernels: ~w~n', [DetectedKeys])
        ;   true
        )
    ),

    % Create directory structure
    make_directory_path(ProjectDir),
    directory_file_path(ProjectDir, 'src', SrcDir),
    make_directory_path(SrcDir),

    % LMDB options:
    %   lmdb_mode(none | cursor)            - whether LMDB is used at all
    %   lmdb_crate(lmdb_zero | heed | auto) - which Rust binding (when mode != none)
    %
    % auto currently resolves to lmdb_zero (the default).  See
    % docs/design/WAM_RUST_LMDB_CRATE_DECISION.md for why both are supported
    % and why lmdb-zero is the default.
    option(lmdb_mode(LmdbMode), Options, none),
    option(lmdb_crate(LmdbCrateOpt), Options, auto),
    resolve_lmdb_crate(LmdbCrateOpt, LmdbCrate),
    (   LmdbMode == cursor
    ->  (   LmdbCrate == lmdb_zero
        ->  UseLmdbZero = true,  UseHeed = false
        ;   LmdbCrate == heed
        ->  UseLmdbZero = false, UseHeed = true
        ;   format(user_error,
                '[WAM-Rust] ERROR: unknown lmdb_crate ~w, falling back to lmdb_zero~n',
                [LmdbCrate]),
            UseLmdbZero = true,  UseHeed = false
        )
    ;   UseLmdbZero = false, UseHeed = false
    ),

    % D108: does THIS generated project's store-backed fact sources
    % (rust_wam_fact_sources) declare any lmdb(Dir) source? build.pl's
    % store_sources/3 makes every source in one build either ALL indexed(_)
    % or ALL lmdb(_) (never mixed), so this is a per-project fact, not a
    % per-predicate one. Only gates the Cargo.toml dependency + the
    % `store_lmdb` default feature -- independent of the lmdb_mode(cursor)
    % graph-edge option above (unrelated subsystem; UseLmdbZero/UseHeed for
    % lib.rs's `pub mod lmdb_fact_source` stay driven by lmdb_mode only).
    (   option(rust_wam_fact_sources(FactSources0), Options, []),
        member(source(_, lmdb(_)), FactSources0)
    ->  StoreUsesLmdb = true
    ;   StoreUsesLmdb = false
    ),
    ( (UseLmdbZero == true ; StoreUsesLmdb == true) -> CargoUseLmdbZero = true ; CargoUseLmdbZero = false ),
    (   StoreUsesLmdb == true
    ->  StoreLmdbDefaultFeatures = ', "store_lmdb"'
    ;   StoreLmdbDefaultFeatures = ''
    ),

    % D110: mimalloc as the process global allocator. OFF by default in the
    % generator so a plain generated crate has NO external deps and builds
    % under `cargo build --offline` with no network (the invariant the
    % cross-target conformance smoke relies on -- see
    % tests/test_wam_cross_target_conformance.pl). Opt in with the
    % `mimalloc(true)` build option (the pkg_resolver benches do). Like
    % `store_lmdb`/lmdb-zero above, BOTH the optional dependency line AND the
    % feature's `dep:mimalloc` activation are gated: when off, cargo never even
    % resolves mimalloc from the registry index (an unactivated-but-declared
    % optional dep is still resolved into Cargo.lock, which is what breaks an
    % offline build), so the feature is emitted empty (`mimalloc = []`).
    option(mimalloc(UseMimalloc), Options, false),
    (   UseMimalloc == true
    ->  MimallocDefaultFeatures = ', "mimalloc"',
        MimallocFeatureLine = 'mimalloc = ["dep:mimalloc"]'
    ;   MimallocDefaultFeatures = '',
        MimallocFeatureLine = 'mimalloc = []'
    ),

    % Generate Cargo.toml (conditionally adds exactly one of lmdb-zero or heed;
    % CargoUseLmdbZero also covers the D108 store-lmdb reader, which reuses the
    % same lmdb-zero dependency line -- see the comment above).
    % parallel(true) promotes rayon from an optional dep to a hard dep so the
    % generated bench can call par_iter without a --features flag.
    option(parallel(UseRayon), Options, false),
    render_named_template(rust_wam_cargo,
        [module_name=ModuleName,
         use_lmdb_zero=CargoUseLmdbZero,
         use_heed=UseHeed,
         use_rayon=UseRayon,
         use_mimalloc=UseMimalloc],
        CargoContent0),
    % Decorate-sort (round #1 hot-path opt): expose the sort-comparator path as
    % a Cargo feature (default ON) so an ON build and an OFF build are
    % sha-distinct binaries for a clean A/B, while output stays byte-identical.
    % Appended here rather than in the shared cargo template so the wiring stays
    % inside the wam_rust target (the shared template also feeds other lanes).
    format(atom(FeaturesBlock),
        '\n[features]\ndefault = ["decorate_sort", "intern", "intern_fxhash", "intern_sym_thread", "deref_memo", "trail_enum", "store_cache"~w~w]\n# When off, the sort/msort/keysort/setof builtins fall back to the original\n# `term_compare` (re-deref) path; output is byte-identical to the on build.\ndecorate_sort = []\n# Hot-path opt #2 (D96): intern functor/atom/var names to u32 ids so term\n# construction, `deref_var` and the `"f/N"` functor parse stop allocating tiny\n# name Strings. Default ON (A/B: B3 -29% Ir/-29% wall, B2 -41% Ir/-32% wall,\n# byte-identical). Off = the pre-intern String path, kept for A/B via\n# `--no-default-features --features decorate_sort`; the two are sha-distinct.\nintern = []\n# Hot-path opt #8 (D112): swap the interner name->id lookup map from std\'s\n# default SipHash to the crate\'s FxHash (state.rs `FxBuildHasher`). The D111\n# post-mimalloc re-profile put interner hashing at 8.1% of B3 Ir (`hash_one`\n# 4.5% + `sip::write` 3.7%) -- every `intern()` SipHashes the name string to\n# probe the map. Byte-identical BY CONSTRUCTION: a name\'s id comes from the\n# `len` first-sight counter, never the hash, and the map\'s iteration order is\n# never observed, so the hasher cannot change any id or output. Default ON.\n# Off = the exact pre-D112 SipHash map; the isolated A/B baseline (mimalloc held ON, only this lever toggled) is\n# `--no-default-features --features "decorate_sort intern deref_memo trail_enum store_cache mimalloc"`.\nintern_fxhash = []\n# Hot-path opt #9 (D113): thread interned `Sym` ids through term construction so\n# the hot deref/rebuild sites (deref_heap Str + Ref arms, heap_node_shallow,\n# deref_shallow) build a `Value::Str` functor from a cached id instead of\n# de-interning an existing `Sym` to `&str` and RE-interning it (a round-trip\n# that re-hashes on every rebuild). The functor name/inner are interned ONCE per\n# functor id, cached in the id-keyed `Decomp` (`name_sym`/`inner_sym`), and read\n# back via `crate::value::functor_sym`. Byte-identical BY CONSTRUCTION: the\n# cached id IS `intern(name)`/`intern(inner)`, interning is canonical, so it\n# resolves to the exact string the old `functor.into()` produced. Requires\n# `intern` (ids); a no-op fallback to the pre-D113 intern path otherwise.\n# Default ON. Off = the exact pre-D113 re-intern path, isolated A/B baseline via\n# `--no-default-features --features "decorate_sort intern intern_fxhash deref_memo trail_enum store_cache mimalloc"`.\nintern_sym_thread = []\n# Hot-path opt #5 (D103): cache deref-stability on the Arc-shared Args spine so\n# `deref_heap` skips re-walking + rebuilding already-canonical (ground, no\n# "f/N" functor, no cons-Str) terms. The flag is set ONLY from deref_heap\'s\n# own verified verbatim-identity path, so an ON short-circuit is byte-identical\n# to the OFF full walk. Default ON. Off = the exact pre-D103 deref_heap (no\n# cache field consulted), a perfect A/B baseline, via\n# `--no-default-features --features "decorate_sort intern"`.\nderef_memo = []\n# Hot-path opt #6 (D104): enum-tag the backtrack trail (D94 #4 lever, B2 bind\n# path). `TrailEntry.key` becomes `TrailKey::Binding(name)` / `Register(name)`\n# instead of a `String`, so `bind_var` stops `format!("__binding__{}")`-concat-\n# allocating on every variable bind and `unwind_trail_to` matches the variant\n# instead of `strip_prefix`-parsing on every unwind (also removes any risk of a\n# register name colliding with the `"__binding__"` prefix). Default ON. Off =\n# the exact pre-D104 `format!`/`strip_prefix` String path, a perfect A/B\n# baseline, via `--no-default-features --features "decorate_sort intern deref_memo"`;\n# output is byte-identical ON vs OFF.\ntrail_enum = []\n# Hot-path opt #7 (D106): L1 decoded-row cache on SeekFactSource (D43 store\n# seek path). A bound-key seek caches its decoded `Vec<(Value, Value)>` rows\n# (verbatim, in seek order) by the tagged lookup key, so a repeat seek for the\n# same key skips the .idx binary search and the .data reads/decode. The store\n# is read-only for the life of a resolve, so a key always yields the same\n# rows -- byte-safe by construction. `scan_all` (unbound arg1) is never cached.\n# Default ON. Off = the exact pre-D106 seek path (no cache field consulted),\n# a perfect A/B baseline, via\n# `--no-default-features --features "decorate_sort intern deref_memo trail_enum"`;\n# output is byte-identical ON vs OFF.\nstore_cache = []\n# D108: real LMDB reader for SeekFactSource\'s lmdb(Dir) tier (opt-in, NON-\n# default parity backend -- see docs/reports/wam_rust_lmdb_store_backend.md).\n# Gated behind this feature (rather than always compiling `use lmdb_zero`)\n# because seek_fact_source.rs is emitted into EVERY wam_rust crate\n# unconditionally, most of which never add lmdb-zero as a dependency; the\n# feature is declared in every crate\'s [features] table (empty when unused,\n# exactly like `parallel` below) so `#[cfg(feature = "store_lmdb")]` never\n# trips Cargo\'s unexpected-cfgs lint. Auto-default-ON ONLY for a project whose\n# rust_wam_fact_sources are lmdb(Dir) (this Cargo.toml then also carries a\n# real, non-optional lmdb-zero dependency); every other project leaves it\n# out of `default` and never links lmdb-zero at all. When off (or absent),\n# `SeekFactSource::rows` on an lmdb(Dir) source fails loudly at query time\n# (`lmdb_seek_missing_error`) -- never a silent fallback to indexed(...).\nstore_lmdb = []\n# D110: mimalloc as the process global allocator (drop-in swap -- changes HOW\n# memory is allocated, not WHAT is computed, so output is byte-identical to\n# the system-allocator build BY CONSTRUCTION). Motivated by the D109\n# re-profile: glibc malloc internals were about 37% of B3 Ir on the term path.\n# `mimalloc` is an OPTIONAL dependency (vendors + `cc`-compiles the mimalloc\n# C source; no system lib needed) gated behind this feature via Cargo\'s\n# `dep:mimalloc` syntax, exactly like `store_lmdb` above, so an OFF build\n# (`--no-default-features --features "decorate_sort intern deref_memo trail_enum store_cache"`)\n# never fetches or compiles the mimalloc crate at all. OFF by default in the\n# generator so a plain generated crate has no external deps and builds under\n# `cargo build --offline` (the conformance-smoke invariant); the pkg_resolver\n# benches opt in via the `mimalloc(true)` build option, which flips this line to\n# `mimalloc = ["dep:mimalloc"]` and adds "mimalloc" to `default`. When off the\n# feature is emitted empty (`mimalloc = []`) and the optional dep line is\n# omitted, so cargo never resolves mimalloc from the registry index. The\n# `#[global_allocator]` static itself lives in each BINARY crate root (never\n# lib.rs) -- src/main.rs (the `bench` bin) and the hand-written shim\n# `src/bin/uw_resolve/main.rs` / `src/bin/uw_resolve_store/main.rs` -- each\n# gated behind `#[cfg(feature = "mimalloc")]`, so an OFF build links the\n# system (glibc) allocator instead. See docs/reports/wam_rust_mimalloc_ab.md.\n~w\n# T7 parallel-aggregate path (state.rs `#[cfg(feature="parallel")]`). Declared\n# so Cargo\'s unexpected-cfgs lint knows the name (adding [features] above turns\n# that lint on). Off by default and empty: enabling it needs rayon, which is a\n# hard dep only under the generator\'s parallel(true) option.\nparallel = []\n# R2a (heap-cell rewrite, design section 11.3): debug checks for the cell core\n# (cell_machine.rs): trail every bind and slot write, check retained cells,\n# L1/L3 and env-slot ownership, poison truncated heap cells. Off by default;\n# `cargo test --release --lib --features paranoid` runs the cell tests under it.\nparanoid = []\n',
        [MimallocDefaultFeatures, StoreLmdbDefaultFeatures, MimallocFeatureLine]),
    atom_concat(CargoContent0, FeaturesBlock, CargoContent),
    directory_file_path(ProjectDir, 'Cargo.toml', CargoPath),
    write_file(CargoPath, CargoContent),

    % Generate src/lmdb_fact_source.rs from the chosen crate's template
    (   UseLmdbZero == true
    ->  read_template_file('templates/targets/rust_wam/lmdb_fact_source_lmdb_zero.rs.mustache',
                           LmdbTemplate),
        render_template(LmdbTemplate, [date=Date], LmdbCode),
        directory_file_path(SrcDir, 'lmdb_fact_source.rs', LmdbPath),
        write_file(LmdbPath, LmdbCode)
    ;   UseHeed == true
    ->  read_template_file('templates/targets/rust_wam/lmdb_fact_source_heed.rs.mustache',
                           LmdbTemplate),
        render_template(LmdbTemplate, [date=Date], LmdbCode),
        directory_file_path(SrcDir, 'lmdb_fact_source.rs', LmdbPath),
        write_file(LmdbPath, LmdbCode)
    ;   true
    ),

    % Generate src/csr_fact_source.rs when the CSR child index is
    % requested: a LookupSource over the reverse-CSR artifact
    % (build_reverse_csr_artifact.py), typically registered under
    % "category_child/2" for the bidirectional kernel child direction.
    option(csr_child_index(UseCsr), Options, false),
    (   UseCsr == true
    ->  read_template_file('templates/targets/rust_wam/csr_fact_source.rs.mustache',
                           CsrTemplate),
        render_template(CsrTemplate, [date=Date], CsrCode),
        directory_file_path(SrcDir, 'csr_fact_source.rs', CsrPath),
        write_file(CsrPath, CsrCode)
    ;   true
    ),

    % Write value.rs from template file
    read_template_file('templates/targets/rust_wam/value.rs.mustache', ValueTemplate),
    render_template(ValueTemplate, [date=Date], ValueCode),
    directory_file_path(SrcDir, 'value.rs', ValuePath),
    write_file(ValuePath, ValueCode),

    % Write instructions.rs from template file
    read_template_file('templates/targets/rust_wam/instructions.rs.mustache', InstrTemplate),
    render_template(InstrTemplate, [date=Date], InstrCode),
    directory_file_path(SrcDir, 'instructions.rs', InstrPath),
    write_file(InstrPath, InstrCode),

    % Generate state.rs: template + transpiled runtime methods
    option(include_runtime(IncludeRuntime), Options, true),
    read_template_file('templates/targets/rust_wam/state.rs.mustache', StateTemplate),
    (   IncludeRuntime == true
    ->  compile_dynamic_db_helpers_to_rust(DynamicDbCode)
    ;   DynamicDbCode = ''
    ),
    render_template(StateTemplate, [date=Date, dynamic_db_methods=DynamicDbCode], StateBase),
    rust_cell_ref_tests_decl(CellRefTestsDecl),
    (   IncludeRuntime == true
    ->  compile_wam_runtime_to_rust(Options, RuntimeCode),
        format(string(StateCode), "~w\n\n~w~w", [StateBase, RuntimeCode, CellRefTestsDecl])
    ;   StateCode = StateBase
    ),
    directory_file_path(SrcDir, 'state.rs', StatePath),
    write_file(StatePath, StateCode),

    % R2a (heap-cell rewrite): the cell core (cell.rs, cell_machine.rs and its
    % child modules), built alongside the Value runtime and called only by
    % tests. The reference-model tests against today's Value algorithms are a
    % child module of state.rs, so they are emitted only with the runtime.
    % See docs/reports/wam_rust_r2a_cell_core.md.
    write_rust_cell_core_files(SrcDir, Date, IncludeRuntime),

    % Write par_aggregate.rs (T7 parallel-aggregate runtime) from template file
    read_template_file('templates/targets/rust_wam/par_aggregate.rs.mustache', ParAggTemplate),
    render_template(ParAggTemplate, [date=Date], ParAggCode),
    directory_file_path(SrcDir, 'par_aggregate.rs', ParAggPath),
    write_file(ParAggPath, ParAggCode),

    % Write boundary_cache.rs (P1: exact path-length-histogram splice core) from
    % template file. See WAM_RUST_BOUNDARY_DISTRIBUTION_CACHE_PLAN.md.
    read_template_file('templates/targets/rust_wam/boundary_cache.rs.mustache', BoundaryTemplate),
    render_template(BoundaryTemplate, [date=Date], BoundaryCode),
    directory_file_path(SrcDir, 'boundary_cache.rs', BoundaryPath),
    write_file(BoundaryPath, BoundaryCode),

    % Always emit src/seek_fact_source.rs (D43 store-backed P/2 seek reader).
    % It has no external deps beyond std + crate::value, so it compiles into
    % every crate; store-less builds simply never register a source.
    read_template_file('templates/targets/rust_wam/seek_fact_source.rs.mustache', SeekTemplate),
    render_template(SeekTemplate, [date=Date], SeekCode),
    directory_file_path(SrcDir, 'seek_fact_source.rs', SeekPath),
    write_file(SeekPath, SeekCode),

    % Generate setup_foreign_predicates: detected kernels + any store-backed
    % seek sources declared via rust_wam_fact_sources.
    rust_store_fact_setup_lines(Options, StoreSetupLines, StoreSetupKeys),
    rust_generate_setup_foreign(DetectedKernels, StoreSetupLines, StoreSetupKeys, SetupForeignCode),

    % Compile predicates and generate lib.rs
    pairs_keys(DetectedKernels, DetectedKeys),
    compile_predicates_for_project(ProjectPredicates, [foreign_pred_keys(DetectedKeys)|Options], PredicatesCode),
    % Declare the seek module at crate root (mod decls may follow the `use`s the
    % lib template emits). state.rs references crate::seek_fact_source, so the
    % declaration must be present in every crate.
    format(string(FullPredicatesCode),
        "pub mod seek_fact_source;\npub mod cell;\npub mod cell_machine;\n\n~w\n\n~w",
        [SetupForeignCode, PredicatesCode]),
    render_named_template(rust_wam_lib,
        [module_name=ModuleName, date=Date, predicates_code=FullPredicatesCode,
         use_lmdb_zero=UseLmdbZero,
         use_heed=UseHeed,
         use_csr=UseCsr],
        LibContent),
    directory_file_path(SrcDir, 'lib.rs', LibPath),
    write_file(LibPath, LibContent),

    % Generate src/main.rs benchmark harness from template file.
    % Rust crate names auto-convert dashes to underscores, so e.g.
    % package "wam-rust-bench" => crate "wam_rust_bench" for imports.
    atom_string(ModuleName, ModuleNameStr),
    string_chars(ModuleNameStr, ModuleChars),
    maplist([C, U]>>(C == '-' -> U = '_' ; U = C), ModuleChars, UnderscoreChars),
    string_chars(CrateName, UnderscoreChars),
    read_template_file('templates/targets/rust_wam/main.rs.mustache', MainTemplate),
    (   memberchk(_-recursive_kernel(bidirectional_ancestor, _, _), DetectedKernels)
    ->  HasBidirectional = true
    ;   HasBidirectional = false
    ),
    render_template(MainTemplate,
        [date=Date, crate_name=CrateName, bidirectional_kernel=HasBidirectional],
        MainContent),
    directory_file_path(SrcDir, 'main.rs', MainRsPath),
    write_file(MainRsPath, MainContent),

    format('WAM Rust project created at: ~w~n', [ProjectDir]),
    format('  Predicates compiled: ~w~n', [ProjectPredicates]).

%% rust_cell_ref_tests_decl(-Decl)
%  The `#[cfg(test)]` child-module declaration appended to state.rs (R2a):
%  the reference-model tests compare the cell core with today's private
%  `Value` algorithms, so they live under `state`.
rust_cell_ref_tests_decl('\n\n// R2a: reference-model tests of the heap-cell core against the Value runtime.\n#[cfg(test)]\n#[path = "cell_ref_tests.rs"]\nmod cell_ref_tests;\n\n// R2b: the WAM machine on heap cells, a child module of state so that its\n// bridge reaches the WamState coprocessor\'s private items.\n#[path = "cell_wam.rs"]\npub mod cell_wam;\n').

%% write_rust_cell_core_files(+SrcDir, +Date, +IncludeRuntime)
%  Emit the heap-cell core (R2a of the heap-cell rewrite design): `cell.rs`
%  and `cell_machine.rs` (declared in lib.rs), `cell_bridge.rs` and
%  `cell_machine_tests.rs` (child modules of cell_machine via `#[path]`), and,
%  with the runtime, `cell_ref_tests.rs` (a child module of state) and the R2b
%  machine on cells, `cell_wam.rs` with its tests `cell_wam_tests.rs` (a child
%  module of state, declared by rust_cell_ref_tests_decl/1), and the R4 native
%  builtins on cells, `cell_builtins.rs` with `cell_builtins_tests.rs`
%  (child modules of cell_wam).
write_rust_cell_core_files(SrcDir, Date, IncludeRuntime) :-
    Files0 = [cell-'cell.rs', cell_machine-'cell_machine.rs',
              cell_bridge-'cell_bridge.rs', cell_machine_tests-'cell_machine_tests.rs'],
    (   IncludeRuntime == true
    ->  append(Files0, [cell_ref_tests-'cell_ref_tests.rs', cell_wam-'cell_wam.rs',
                         cell_wam_tests-'cell_wam_tests.rs',
                         cell_builtins-'cell_builtins.rs',
                         cell_builtins_tests-'cell_builtins_tests.rs',
                         cell_regions-'cell_regions.rs',
                         cell_regions_tests-'cell_regions_tests.rs',
                         cell_lowered-'cell_lowered.rs'], Files)
    ;   Files = Files0
    ),
    forall(member(Base-Out, Files),
           (   format(atom(TPath), 'templates/targets/rust_wam/~w.rs.mustache', [Base]),
               read_template_file(TPath, T),
               render_template(T, [date=Date], Code),
               directory_file_path(SrcDir, Out, OutPath),
               write_file(OutPath, Code)
           )).

%% rust_project_predicates(+UserPreds, +Mode, -ProjectPreds)
%  In `compiled` mode, append the portable parser plus the target-agnostic
%  wrapper predicates. Other modes leave the user predicate list unchanged.
rust_project_predicates(Predicates, compiled(prolog_term_parser), ProjectPredicates) :-
    !,
    rust_runtime_parser_predicates(ParserPreds),
    rust_runtime_parser_wrapper_predicates(WrapperPreds),
    append([Predicates, ParserPreds, WrapperPreds], Combined),
    sort(Combined, ProjectPredicates).
rust_project_predicates(Predicates, _RuntimeParserMode, Predicates).

rust_runtime_parser_support_module(prolog_term_parser).
rust_runtime_parser_support_module(cpp_runtime_parser_wrappers).

rust_runtime_parser_predicates(Predicates) :-
    findall(prolog_term_parser:Name/Arity,
        (   current_predicate(prolog_term_parser:Name/Arity),
            functor(Head, Name, Arity),
            \+ predicate_property(prolog_term_parser:Head, imported_from(_)),
            once(clause(prolog_term_parser:Head, _))
        ),
        Raw),
    sort(Raw, Predicates).

rust_runtime_parser_wrapper_predicates(Predicates) :-
    findall(cpp_runtime_parser_wrappers:Name/Arity,
        (   current_predicate(cpp_runtime_parser_wrappers:Name/Arity),
            functor(Head, Name, Arity),
            \+ predicate_property(cpp_runtime_parser_wrappers:Head,
                                  imported_from(_)),
            once(clause(cpp_runtime_parser_wrappers:Head, _))
        ),
        Raw),
    sort(Raw, Predicates).

rust_validate_runtime_parser_mode(Predicates, none) :-
    !,
    (   rust_predicates_parser_dependency(Predicates, Pred, Builtin)
    ->  throw(error(permission_error(use, runtime_parser, Builtin),
                    context(write_wam_rust_project/3,
                            parser_disabled_for_predicate(Pred))))
    ;   true
    ).
rust_validate_runtime_parser_mode(_Predicates, _Mode).

rust_predicates_parser_dependency(Predicates, Pred, Builtin) :-
    member(Pred, Predicates),
    rust_predicate_clause(Pred, _Head, Body),
    parser_dependent_body_goal(Body, Builtin),
    !.

rust_predicate_clause(Module:Name/Arity, Head, Body) :-
    !,
    functor(Head, Name, Arity),
    clause(Module:Head, Body).
rust_predicate_clause(Name/Arity, Head, Body) :-
    functor(Head, Name, Arity),
    clause(user:Head, Body).

%% compile_predicates_for_project(+Predicates, +Options, -Code)
%  Two-pass compilation: collects all WAM-fallback predicates into a shared
%  code+labels table so cross-predicate WAM calls (Execute/Call) work.
%  Native-lowered predicates are compiled independently as before.
compile_predicates_for_project(Predicates0, Options, Code) :-
    % Pass 0 (T7 route-1): pull out predicates whose body is a parallel-eligible
    % aggregate — synthesise their enum/body helpers (added to the compile set)
    % and emit a native par_collect wrapper for each. No-op unless
    % parallel_aggregates(true).
    rust_inject_parallel_aggregates(Predicates0, Options, Predicates1, ParWrappers),
    % Pass 0.5 (T7 route-2): aggregates EMBEDDED in larger clause bodies —
    % synthesise their enum/body helpers (added to the compile set) and record a
    % rewrite to splice a par_aggregate instruction over the begin/end block.
    rust_inject_embedded_par_aggregates(Predicates1, Options, Predicates, EmbeddedRewrites),
    % Pass 1: classify each predicate as native, wam, or failed.
    % F11 self-tail-recursion lowering is default-OFF (measured net-negative on
    % B2 — see docs/reports/wam_rust_f11_census_and_stage1.md); publish the gate
    % as a module flag the emitter honors uniformly across emit modes.
    ( rust_f11_enabled(Options) -> nb_setval(rust_f11_flag, true) ; nb_setval(rust_f11_flag, false) ),
    classify_predicates(Predicates, Options, Classified),
    % Pass 2: collect WAM entries with cumulative PCs, build shared table
    % R0a: decide, for the whole shared table, whether clause-entry choice
    % points may save only A1..An (rust_r0a_instr_options/4).
    rust_r0a_instr_options(Classified, EmbeddedRewrites, Options, InstrOpts0),
    % D55 sound intermediate: a crate-level lowered_call referenced by the
    % Call/Execute handlers (always emitted; empty match when nothing is
    % eligible). R1: computed before the shared table, because a call to a
    % predicate it routes keeps the by-name Call/Execute form (see
    % wam_line_to_rust_instr/4); every other labelled call becomes CallPc.
    rust_lowered_dispatch_fn(Classified, Options, LoweredDispatchCode),
    (   option(rust_named_calls(true), Options)
    ->  InstrOpts = [rust_named_calls(true)|InstrOpts0]
    ;   rust_lowered_dispatch_keys(LoweredDispatchCode, LoweredKeys),
        InstrOpts = ['$rust_pc_calls'(LoweredKeys)|InstrOpts0]
    ),
    collect_wam_entries(Classified, 1, EmbeddedRewrites, InstrOpts, WamEntries, AllInstrParts, AllLabelParts),
    % Generate shared WAM table if any WAM predicates exist
    (   WamEntries \== []
    ->  atomic_list_concat(AllLabelParts, '\n', AllLabels),
        length(AllInstrParts, NInstrParts),
        % A single vec![...] of the whole program in one function makes rustc's
        % optimizer memory blow up super-linearly with function size; past a few
        % thousand instructions an opt-level>=2 build is OOM-killed. Split large
        % programs into per-chunk builder functions the optimizer handles
        % cheaply. The threshold (6000) sits above every crate that compiled as
        % one vec before this change, so their generated output is byte-identical
        % and only genuinely large programs (e.g. the store-backed resolver at
        % ~9.9k instructions) take the chunked path.
        (   NInstrParts > 6000
        ->  rust_shared_wam_chunked(AllInstrParts, AllLabels, SharedCode)
        ;   atomic_list_concat(AllInstrParts, '\n', AllInstrs),
            format(string(SharedCode),
'use std::sync::OnceLock;

static SHARED_WAM: OnceLock<(std::sync::Arc<Vec<Instruction>>, HashMap<String, usize>)> = OnceLock::new();

fn get_shared_wam() -> &\'static (std::sync::Arc<Vec<Instruction>>, HashMap<String, usize>) {
    SHARED_WAM.get_or_init(|| {
        let mut labels: HashMap<String, usize> = HashMap::new();
~w
        let code: Vec<Instruction> = vec![
~w
        ];
        (std::sync::Arc::new(code), labels)
    })
}

pub fn shared_wam_program() -> (Vec<Instruction>, HashMap<String, usize>) {
    let (code, labels) = get_shared_wam();
    let code: &Vec<Instruction> = code;
    (code.clone(), labels.clone())
}', [AllLabels, AllInstrs])
        )
    ;   % No shared-WAM predicates in this project. Still emit
        % shared_wam_program/0: templates/targets/rust_wam/main.rs.mustache
        % (and materialisation_setup.rs.mustache) import and call it
        % unconditionally, so omitting it breaks compilation of every
        % all-native/all-kernel project.
        SharedCode =
'pub fn shared_wam_program() -> (Vec<Instruction>, HashMap<String, usize>) {
    (Vec::new(), HashMap::new())
}'
    ),
    % Pass 3: generate code for each predicate
    generate_predicate_codes(Classified, WamEntries, Options, PredCodes),
    % Combine shared table + predicate code (+ T7 parallel wrappers)
    (   SharedCode == ""
    ->  atomic_list_concat(PredCodes, '\n\n', Body0)
    ;   atomic_list_concat(PredCodes, '\n\n', PredCodesStr),
        format(string(Body0), "~w\n\n~w", [SharedCode, PredCodesStr])
    ),
    (   ParWrappers == []
    ->  Body1 = Body0
    ;   atomic_list_concat(ParWrappers, '\n\n', WrapStr),
        format(string(Body1), "~w\n\n// --- T7 parallel-aggregate wrappers (route 1) ---\n~w",
               [Body0, WrapStr])
    ),
    % T9 call-site dispatch: a crate-level fact_table_call referenced by the
    % Call/Execute handlers (always emitted; empty match when no fact tables).
    rust_fact_table_dispatch_fn(Classified, DispatchCode),
    % D147: crate-level program_predicate_known/1 and the `unknown` policy
    % referenced by the runtime's unresolved-goal handler.
    rust_unknown_procedure_fn(Predicates, Classified, Options, UnknownCode),
    % D160: the highest X register, for the machine switch (cell_wam.rs).
    rust_program_max_x_const(Classified, MaxXCode),
    % (LoweredDispatchCode was built before the shared table, above.)
    rust_label_not_builtin_fn(Predicates, NotBuiltinCode),
    format(string(Code), "~w\n\n~w\n\n~w\n\n~w\n\n~w\n\n~w",
           [Body1, DispatchCode, LoweredDispatchCode, NotBuiltinCode,
            UnknownCode, MaxXCode]).

%% rust_program_max_x_const(+Classified, -Code)
%  D160: emit `PROGRAM_MAX_X`, the highest X register of the program's WAM
%  code (shared table and lowered functions).
rust_program_max_x_const(Classified, Code) :-
    findall(X, ( member(C, Classified),
                 rust_r0a_classified_wam(C, _, _, WamCode, _),
                 rust_wam_max_x(WamCode, X) ), Xs),
    max_list([0|Xs], MaxX),
    format(string(Code),
'/// D160: the highest X register the compiled program uses. A program that
/// needs more than the heap-cell machine has runs on the `Value` machine
/// (state::cell_wam::delegate_top_level).
#[allow(dead_code)]
pub const PROGRAM_MAX_X: usize = ~w;', [MaxX]).

%% rust_unknown_procedure_fn(+Predicates, +Classified, +Options, -Code)
%  D147: emit
%   * `UNKNOWN_PROCEDURE_FLAG`: the `unknown` policy. Option unknown(Flag)
%     (error, warning or fail); without it the generating process's
%     `unknown` flag when that is fail or warning; otherwise error (SWI's
%     default).
%   * `program_predicate_known(key)`: every predicate of the compiled program
%     (any class, so a lowered, native, fact-table or failed-stub predicate
%     never counts as unknown even where it has no WAM label), every
%     `:- dynamic` predicate of the source modules (SWI: such a predicate
%     with no clauses fails, it does not raise), and the option
%     dynamic_predicates(PIs).
rust_unknown_procedure_fn(Predicates, Classified, Options, Code) :-
    rust_unknown_flag(Options, Flag),
    findall(P/A, member(classified(_, P, A, _, _), Classified), Compiled),
    findall(M, ( member(PI, Predicates),
                 ( PI = M:_/_ -> true ; M = user ) ), Ms0),
    sort(Ms0, Ms),
    findall(F/A,
            ( member(M, Ms),
              catch(current_predicate(M:F/A), _, fail),
              functor(H, F, A),
              predicate_property(M:H, dynamic),
              \+ predicate_property(M:H, imported_from(_)) ),
            Dynamic),
    (   option(dynamic_predicates(Extra0), Options)
    ->  findall(F/A, ( member(X, Extra0), ( X = _:F/A -> true ; X = F/A ) ), Extra)
    ;   Extra = []
    ),
    append([Compiled, Dynamic, Extra], All0),
    findall(K, ( member(F/A, All0),
                 format(atom(K0), '~w/~w', [F, A]),
                 escape_rust_string(K0, K) ), Ks0),
    sort(Ks0, Ks),
    (   Ks == []
    ->  Body = '    false'
    ;   findall(L, ( member(K, Ks), format(atom(L), '"~w"', [K]) ), Ls),
        atomic_list_concat(Ls, '\n        | ', Alts),
        format(atom(Body), '    matches!(key,\n          ~w)', [Alts])
    ),
    format(string(Code),
'/// D147: the `unknown` policy for procedures nothing defines (SWI-Prolog\'s
/// `unknown` flag): "error" raises existence_error(procedure, PI), "warning"
/// prints a warning and fails, "fail" fails. UW_WAM_UNKNOWN overrides it.
pub const UNKNOWN_PROCEDURE_FLAG: &str = "~w";

/// D147: predicates the compiled program defines (any class) or declares
/// dynamic. A call to one of these never raises existence_error.
#[allow(dead_code)]
pub fn program_predicate_known(key: &str) -> bool {
~w
}', [Flag, Body]).

rust_unknown_flag(Options, Flag) :-
    (   option(unknown(F0), Options)
    ->  (   memberchk(F0, [error, warning, fail])
        ->  Flag = F0
        ;   domain_error(unknown_flag, F0)
        )
    ;   catch(current_prolog_flag(unknown, F1), _, fail),
        memberchk(F1, [warning, fail])
    ->  Flag = F1
    ;   Flag = error
    ).

%% rust_fact_table_dispatch_fn(+Classified, -Code)
%  Emit `fact_table_call(vm, pred, cont_pc) -> Option<bool>`: a match over the
%  fact-table predicates routing a WAM call/execute to the right `<fn>_run`,
%  reading args from the A registers. Some(ok) if pred is a fact table, else None.
rust_fact_table_dispatch_fn(Classified, Code) :-
    findall(P/A,
            member(classified(_, P, A, fact_table, _), Classified),
            FactPIs),
    maplist(rust_fact_dispatch_arm, FactPIs, Arms),
    atomic_list_concat(Arms, '\n', ArmsStr),
    findall(KA, ( member(P/A, FactPIs), escape_rust_string(P, EP),
                  format(atom(KA), '        "~w/~w" => true,~n', [EP, A]) ), KeyArms),
    atomic_list_concat(KeyArms, '', KeyArmsStr),
    findall(TA, ( member(P/A, FactPIs), escape_rust_string(P, EP),
                  rust_safe_function_name(P/A, FN),
                  format(atom(TA), '        "~w/~w" => Some(~w_table()),~n', [EP, A, FN]) ), TableArms),
    atomic_list_concat(TableArms, '', TableArmsStr),
    format(string(Code),
'/// T9 call-site dispatch: route a WAM call/execute of a fact-table predicate to
/// its enumerator. Some(ok) if `pred` is a fact table, None otherwise.
#[allow(unused_variables)]
pub fn fact_table_call(vm: &mut WamState, pred: &str, cont_pc: usize) -> Option<bool> {
    match pred {
~w        _ => None,
    }
}

/// R4: is `pred` a fact table (`fact_table_call` answers it)? The heap-cell
/// machine copies a by-name call\'s arguments to its coprocessor for the
/// fact-table route only then.
#[allow(unused_variables)]
pub fn has_fact_table(pred: &str) -> bool {
    match pred {
~w        _ => false,
    }
}

/// R5: a fact table\'s rows and first-argument index, for the heap-cell
/// machine, which enumerates them natively (`CellWam::fact_table_native`).
#[allow(unused_variables, clippy::type_complexity)]
pub fn fact_table_rows(pred: &str) -> Option<&\'static (Vec<Vec<Value>>, std::collections::HashMap<String, Vec<usize>>)> {
    match pred {
~w        _ => None,
    }
}', [ArmsStr, KeyArmsStr, TableArmsStr]).

% =====================================================================
% D55 sound intermediate: reaching the LOWERED tier from the interpreter
% =====================================================================
%
% `emit_mode(functions)` lowers most predicates to direct Rust functions, but
% until now nothing routed an interpreted `call`/`execute` to one: the lowered
% functions kept their WAM label and were dead code. The hook below is shaped
% exactly like T9's `fact_table_call/3` — a crate-level name-keyed match
% consulted by both the Call and Execute arms BEFORE label lookup.
%
% Dispatching every lowered predicate would be UNSOUND: the lowered tier is
% first-solution-only (a lowered function returns `bool` and leaves no choice
% point for the caller to retry), while the interpreter backtracks. So only the
% classes whose first solution is their ONLY solution are offered, and even
% those are checked at runtime (see `WamState::lowered_dispatch`, which rolls
% the machine back and declines when the call leaves a choice point behind).
%
% Eligibility is a greatest fixpoint over the call graph — start with every
% `deterministic` / `clause_chain` predicate and drop any whose body reaches
% something not itself eligible, until nothing more drops. Self- and mutual
% recursion therefore stay eligible, which is the same optimistic-then-swept
% shape mprolog's whole-predicate classifier uses for the identical problem
% (`docs/proposals/MPROLOG_MINING_NOTES.md`, finding F2).
%
% Disable with `lowered_dispatch(false)`; it is otherwise on whenever
% `emit_mode(functions)` is.

%% rust_label_not_builtin_fn(+Predicates, -Code)
%  R4 (heap-cell rewrite): `label_not_builtin(key)`, true for a predicate key
%  of this program that no builtin family can claim: its name occurs in no
%  family's generated code as a string literal (rust_builtin_route/2 gives the
%  full route, 10), so `WamState::execute_builtin` returns false for it without
%  touching the machine. The heap-cell machine's meta-call then runs such a key
%  as the labelled predicate without first bridging it to its coprocessor's
%  builtin table (`maplist(is_v3, Vs)` bridged every element before).
rust_label_not_builtin_fn(Predicates, Code) :-
    findall(Arm,
            (   member(P, Predicates),
                (   P = _:Name/Arity -> true ; P = Name/Arity ),
                format(atom(Key), '~w/~w', [Name, Arity]),
                escape_rust_string(Key, Esc),
                rust_builtin_route(Esc, 10),
                format(atom(Arm), '        "~w" => true,', [Esc])
            ),
            Arms0),
    sort(Arms0, Arms),
    atomic_list_concat(Arms, '\n', ArmsStr),
    format(string(Code),
'/// R4: true for a predicate key of this program that no builtin family can
/// claim (its name is not a string literal of any family\'s code), so the
/// heap-cell machine runs it as a labelled predicate without asking its
/// coprocessor\'s builtin table first.
#[allow(unused_variables)]
pub fn label_not_builtin(key: &str) -> bool {
    match key {
~w
        _ => false,
    }
}', [ArmsStr]).

%% rust_lowered_dispatch_fn(+Classified, +Options, -Code)
%
%  Two banks are offered through `lowered_call`:
%   * The D55 sound-intermediate bank (emit_mode(functions) only): the cp-clean
%     greatest-fixpoint over deterministic / clause_chain candidates.
%   * The F11 tail-loop bank (EVERY emit mode): tail_loop candidates whose body
%     is rollback-safe (only pure builtins, no foreign calls). Their user body
%     calls run floor-protected and the runtime lowered_dispatch guard declines
%     any call that turns out non-deterministic, so the conservative cp-clean
%     fixpoint is not needed here — see the F11 header in
%     wam_rust_lowered_emitter.pl.
rust_lowered_dispatch_fn(Classified, Options, Code) :-
    (   option(lowered_dispatch(false), Options)
    ->  Eligible = []
    ;   rust_lowered_dispatch_candidates(Classified, Cands),
        partition(rust_cand_tail_loop, Cands, TailCands, OtherCands),
        include(rust_f11_dispatch_ok, TailCands, F11Eligible),
        (   option(emit_mode(functions), Options)
        ->  % A dispatched F11 predicate leaves no choice point (guard-enforced),
            % so it is cp-clean to its callers: seed the fixpoint with its keys.
            findall(K, member(lo_cand(K, _, _, _, _), F11Eligible), F11Keys),
            rust_lowered_dispatch_fixpoint(OtherCands, F11Keys, OtherEligible)
        ;   OtherEligible = []
        ),
        append(F11Eligible, OtherEligible, Eligible0)
    ),
    % Stage 2 region 1: wire the fused matching_deps/4 ⊕ dep_to_req/3 region in
    % front of the D55/F11 banks when the flag is on and the frozen shape is
    % present. Its runtime half (cell_regions.rs; until R6a also
    % WamState::region_matching_deps_dispatch) carries
    % the G-1..G-5 argument; here we only route the call to it. Any other bank's
    % matching_deps/4 arm is dropped so the region arm is the single match arm.
    (   \+ option(lowered_dispatch(false), Options),
        rust_region1_applicable(Options)
    ->  exclude(rust_region1_is_matching_deps, Eligible0, Eligible1),
        RegionArm1 = '        "matching_deps/4" => vm.region_matching_deps_dispatch(cont_pc),',
        RegionArms1 = [RegionArm1]
    ;   Eligible1 = Eligible0,
        RegionArms1 = []
    ),
    % Stage 2 region 2: wire the fused matching_versions/4 ⊕ satisfies/2 ⊕
    % version_lt/2 region (its whole segs_lt/order_lt/order_val transitive chain
    % is inlined natively) in front of the banks when the flag is on and the
    % frozen shape is present. `satisfies`/`version_lt` are SHARED with other
    % callers, so the region inlines a PRIVATE native copy of each and leaves the
    % interpreted predicates fully intact — only the matching_versions/4 dispatch
    % arm routes to the native region, so no other call site changes behaviour.
    (   \+ option(lowered_dispatch(false), Options),
        rust_region2_applicable(Options)
    ->  exclude(rust_region2_is_matching_versions, Eligible1, Eligible2),
        RegionArm2 = '        "matching_versions/4" => vm.region_matching_versions_dispatch(cont_pc),',
        RegionArms2 = [RegionArm2]
    ;   Eligible2 = Eligible1,
        RegionArms2 = []
    ),
    % Stage 2 region 3a (B3 index builder): wire the fused key_dep_rows/3 ⊕
    % dep_to_req/3 region when the flag is on and the frozen shape is present.
    % dep_to_req is region 1's already-validated native, reused here; only the
    % key_dep_rows/3 dispatch arm routes to the region. The store lane's
    % key_dep_rows_store never matches.
    (   \+ option(lowered_dispatch(false), Options),
        rust_region3a_applicable(Options)
    ->  exclude(rust_region3a_is_key_dep_rows, Eligible2, Eligible3a),
        RegionArm3a = '        "key_dep_rows/3" => vm.region_key_dep_rows_dispatch(cont_pc),',
        RegionArms3a = [RegionArm3a]
    ;   Eligible3a = Eligible2,
        RegionArms3a = []
    ),
    % Stage 2 region 3b (B3 index builder): wire the fused group_keyed/2 ⊕
    % same_key/4 region when the flag is on and the frozen shape is present.
    % same_key is called only from group_keyed and is inlined natively (nested
    % loop with an explicit accumulator, no resume-state CP). One region serves
    % both group_keyed call sites (dep rows and pkg rows). The store lane never
    % matches.
    (   \+ option(lowered_dispatch(false), Options),
        rust_region3b_applicable(Options)
    ->  exclude(rust_region3b_is_group_keyed, Eligible3a, Eligible3b),
        RegionArm3b = '        "group_keyed/2" => vm.region_group_keyed_dispatch(cont_pc),',
        RegionArms3b = [RegionArm3b]
    ;   Eligible3b = Eligible3a,
        RegionArms3b = []
    ),
    % Stage 2 region 4 (B3 index builder): wire the fused build_tree/4 (balanced
    % BST builder over a difference list) when the flag is on and the frozen shape
    % is present. It is deterministic (single clause, hard `->` commit, no CP), so
    % it stays in the deterministic tier. The store lane never calls build_tree on
    % its resolve path.
    (   \+ option(lowered_dispatch(false), Options),
        rust_region4_applicable(Options)
    ->  exclude(rust_region4_is_build_tree, Eligible3b, Eligible4),
        RegionArm4 = '        "build_tree/4" => vm.region_build_tree_dispatch(cont_pc),',
        RegionArms4 = [RegionArm4]
    ;   Eligible4 = Eligible3b,
        RegionArms4 = []
    ),
    % Stage 2 region 5 (committed-choice recursion): wire dep_breaks/5 — a
    % committing `->` whose CONDITION contains a nondet sub-goal
    % (dep_breaks_need, member/2 inside), committed before the sole tail
    % self-call in the else-branch. Class (a) per the D85 classification: the
    % commit makes it single-solution, so it lowers deterministically exactly
    % like regions 1-4 (native loop, P2 minimal snapshot, NO resume-state CP).
    % dep_breaks_need/selected_ver are inlined natively; satisfies/version_lt
    % reuse region 2's private native copies. The store lane never matches.
    (   \+ option(lowered_dispatch(false), Options),
        rust_region5_applicable(Options)
    ->  exclude(rust_region5_is_dep_breaks, Eligible4, Eligible),
        RegionArm5 = '        "dep_breaks/5" => vm.region_dep_breaks_dispatch(cont_pc),',
        RegionArms5 = [RegionArm5]
    ;   Eligible = Eligible4,
        RegionArms5 = []
    ),
    append([RegionArms1, RegionArms2, RegionArms3a, RegionArms3b, RegionArms4, RegionArms5], RegionArms),
    % Genrec: the GENERAL deterministic-recursion recognizer
    % (src/unifyweaver/core/deterministic_recursion.pl, taxonomy §11). Where the
    % regions above are per-predicate =@=-frozen shape checks, genrec classifies
    % every candidate predicate with the compositional pipeline and emits arms
    % for the sibling-gap tail_loop family (filter_satisfies, key_pkg_rows) that
    % no region covers. Regions WIN on overlap: genrec never emits a key a region
    % claims, and its emittable shapes (list_filter over satisfies/2, pkg-row
    % list_map_index) do not overlap any region shape. Genrec keys are dropped
    % from Eligible so no F11/D55 bank arm duplicates them.
    (   \+ option(lowered_dispatch(false), Options),
        rust_genrec_enabled(Options)
    ->  rust_genrec_arms(Classified, GenrecArms, GenrecKeys)
    ;   GenrecArms = [], GenrecKeys = []
    ),
    exclude(rust_genrec_claims(GenrecKeys), Eligible, EligibleFinal),
    append([RegionArms, GenrecArms], AllPreArms),
    maplist(rust_lowered_dispatch_arm, EligibleFinal, Arms0),
    % R5: the same lowered functions' cell twins, for the heap-cell machine
    % (the regions run natively there by `lowered_region`).
    maplist(rust_lowered_dispatch_arm_cells, EligibleFinal, CellArms),
    atomic_list_concat(CellArms, '\n', CellArmsStr),
    append(AllPreArms, Arms0, Arms),
    % R6a: the `Value` regions are gone (the heap-cell machine runs the
    % regions natively, cell_regions.rs). The region and genrec arms
    % (`"name/N" => vm.region_<r>_dispatch(cont_pc),`) only name the region
    % for `has_lowered` and `lowered_region` now; the `Value` machine's
    % `lowered_call` offers the lowered functions alone, so on that machine
    % a region predicate runs interpreted.
    atomic_list_concat(Arms0, '\n', ArmsStr),
    length(Arms0, NEligible),
    % R3: the same keys as a cheap membership test, so the heap-cell machine
    % bridges a by-name call to the lowered tier only when it is offered.
    findall(KA, ( member(A, Arms), rust_lowered_arm_key_true(A, KA) ), KeyArms),
    atomic_list_concat(KeyArms, '\n', KeyArmsStr),
    % R5: the keys routed to a Stage-2 region, by region id, so the heap-cell
    % machine runs the region natively (cell_regions.rs) instead of bridging.
    findall(RA, ( member(A, Arms), rust_lowered_arm_region(A, RA) ), RegionIdArms),
    atomic_list_concat(RegionIdArms, '\n', RegionIdArmsStr),
    format(string(Code),
'/// D55 call-site dispatch for the LOWERED tier: route a WAM call/execute of a
/// lowered predicate to its generated Rust function. `Some(ok)` when the
/// predicate ran as a function, `None` when the interpreter must handle it
/// (not eligible, first argument outside the dispatch guard, or the call
/// turned out not to be deterministic and was rolled back).
///
/// ~w predicate(s) offered here. Only classes whose first solution is their
/// only solution are, and `WamState::lowered_dispatch` verifies that claim at
/// runtime rather than trusting it. The Stage-2 regions are not offered here:
/// they run on the heap-cell machine only (`lowered_region`, R6a).
#[allow(unused_variables)]
pub fn lowered_call(vm: &mut WamState, pred: &str, cont_pc: usize) -> Option<bool> {
    match pred {
~w
        _ => None,
    }
}

/// R3: does the lowered tier offer `pred` (a lowered function of
/// `lowered_call`, or a Stage-2 region of `lowered_region`)? The heap-cell
/// machine looks for a lowered function or a region only then.
#[allow(unused_variables)]
pub fn has_lowered(pred: &str) -> bool {
    match pred {
~w
        _ => false,
    }
}

/// R5: the Stage-2 region `lowered_call` routes `pred` to, by the id of
/// `cell_regions.rs` (0: none). The heap-cell machine runs these natively.
#[allow(unused_variables)]
pub fn lowered_region(pred: &str) -> u8 {
    match pred {
~w
        _ => 0,
    }
}

/// R5: `lowered_call` on the heap-cell machine for the lowered functions
/// (not the regions): each runs as its cell twin under
/// `CellWam::lowered_dispatch_cells`, the runtime half of the same
/// first-solution contract.
#[allow(unused_variables)]
pub fn lowered_call_cells(cw: &mut crate::state::cell_wam::CellWam, pred: &str, cont_pc: usize) -> Option<bool> {
    match pred {
~w
        _ => None,
    }
}', [NEligible, ArmsStr, KeyArmsStr, RegionIdArmsStr, CellArmsStr]).

%% rust_lowered_arm_region(+Arm, -RegionArm)
%  R5: `        "name/N" => vm.region_<r>_dispatch(cont_pc),` as
%  `        "name/N" => <id>,` with the region's id in cell_regions.rs. (Since
%  R6a the `vm.region_<r>_dispatch` arm text only names the region: the
%  `WamState` methods of that name were removed, and the arm is never
%  emitted into `lowered_call`.)
rust_lowered_arm_region(Arm, RegionArm) :-
    rust_region_method_id(Method, Id),
    format(atom(Call), 'vm.~w(cont_pc)', [Method]),
    sub_atom(Arm, _, _, _, Call),
    !,
    rust_lowered_arm_key_true(Arm, KeyArm),
    sub_atom(KeyArm, B, _, _, ' => true,'),
    !,
    sub_atom(KeyArm, 0, B, _, Prefix),
    format(atom(RegionArm), '~w => ~w,', [Prefix, Id]).

%% rust_region_method_id(?Method, ?Id)
%  The region ids of templates/targets/rust_wam/cell_regions.rs.mustache, by
%  the name of the `WamState` method that ran the region on the `Value`
%  machine until R6a (the last commit with them: f4f8c28).
rust_region_method_id(region_matching_deps_dispatch, 1).
rust_region_method_id(region_matching_versions_dispatch, 2).
rust_region_method_id(region_key_dep_rows_dispatch, 3).
rust_region_method_id(region_group_keyed_dispatch, 4).
rust_region_method_id(region_build_tree_dispatch, 5).
rust_region_method_id(region_dep_breaks_dispatch, 6).
rust_region_method_id(region_filter_satisfies_dispatch, 7).
rust_region_method_id(region_key_pkg_rows_dispatch, 8).
rust_region_method_id(region_tree_lookup_dispatch, 9).

%% rust_lowered_arm_key_true(+Arm, -KeyArm)
%  `        "name/N" => ...` as `        "name/N" => true,`.
rust_lowered_arm_key_true(Arm, KeyArm) :-
    sub_atom(Arm, B, _, _, '"'),
    !,
    B1 is B + 1,
    sub_atom(Arm, B1, _, 0, Rest),
    sub_atom(Rest, E, _, _, '"'),
    !,
    sub_atom(Rest, 0, E, _, Key),
    format(atom(KeyArm), '        "~w" => true,', [Key]).

% =====================================================================
% Genrec — general deterministic-recursion recognizer wiring (step 7)
% =====================================================================
%
% The Rust back-end (step 7) of the target-agnostic classifier in
% src/unifyweaver/core/deterministic_recursion.pl. It runs
% deterministic_recursion_class/3 over every candidate predicate and, for those
% assigned a tail_loop shape it has a proven byte-identical native method for,
% emits a `lowered_call` dispatch arm. This REPLACES per-predicate hand-written
% =@= region recognizers with one general classifier — the sibling-gap family
% (filter_satisfies, key_pkg_rows) is covered here with no region of its own.
%
% Default ON. Disable with the `genrec(false)` option or `UW_GENREC_OFF=1`.
% Additionally shape-gated: a project without a matching tail_loop predicate is
% unaffected either way (no arm emitted). The native regions
% (cell_regions.rs: filter_satisfies, key_pkg_rows, tree_lookup; until R6a also
% WamState::region_filter_satisfies_dispatch etc.) carry the G-1..G-5 argument
% and the runtime decline guard.

%% rust_genrec_enabled(+Options) is semidet.
rust_genrec_enabled(Options) :-
    (   option(genrec(V), Options)
    ->  V == true
    ;   getenv('UW_GENREC_OFF', '1')
    ->  fail
    ;   true
    ).

%% rust_genrec_arms(+Classified, -Arms, -Keys) is det.
%  Classify every candidate predicate; for each whose class maps to an
%  emittable native method (and whose key no region already claims), emit the
%  dispatch arm. Keys are returned so they can be dropped from the F11/D55 bank.
rust_genrec_arms(Classified, Arms, Keys) :-
    findall(P/A, member(classified(_, P, A, _, _), Classified), PIs0),
    sort(PIs0, PIs),
    rust_region_claimed_keys(Claimed),
    findall(Key-Arm,
            ( member(P/A, PIs),
              format(atom(Key), '~w/~w', [P, A]),
              \+ memberchk(Key, Claimed),
              catch(deterministic_recursion_class(user, P/A, Class), _, fail),
              rust_genrec_shape_method(Class, Method),
              escape_rust_string(Key, EKey),
              format(atom(Arm),
                     '        "~w" => vm.~w(cont_pc),', [EKey, Method]) ),
            Pairs0),
    % de-dup on key (a predicate is classified once, but guard against repeats)
    rust_genrec_dedup(Pairs0, Pairs),
    pairs_keys_values(Pairs, Keys, Arms).

rust_genrec_dedup([], []).
rust_genrec_dedup([K-V|T], [K-V|R]) :-
    exclude([K2-_]>>(K2==K), T, T1),
    rust_genrec_dedup(T1, R).

%% rust_region_claimed_keys(-Keys) is det.
%  The fixed set of predicate keys the hand-built regions 1-5 own; genrec never
%  emits an arm for any of them (regions win on overlap). None of these are in
%  genrec's emittable shape set anyway — this is belt-and-suspenders.
rust_region_claimed_keys([
    'matching_deps/4', 'matching_versions/4', 'key_dep_rows/3',
    'group_keyed/2', 'build_tree/4', 'dep_breaks/5'
]).

%% rust_genrec_shape_method(+Class, -Method) is semidet.
%  Map a classifier CLASS to the WamState native dispatch method that lowers it
%  byte-identically. Only the shapes with a proven native method are listed;
%  every other class (committed, mutual, bst_descent, dep-row map, decline, ...)
%  simply has no clause here, so genrec declines it to the interpreter.
rust_genrec_shape_method(tail_loop(_:_, list_filter(satisfies/2, 1, 2, 3)),
                         region_filter_satisfies_dispatch).
rust_genrec_shape_method(tail_loop(_:_, list_map_index(package/2, pkg_row, 1, 2, 3)),
                         region_key_pkg_rows_dispatch).
rust_genrec_shape_method(tail_loop(_:_, bst_descent('t'/4, 2, 3, 1, 2, 3)),
                         region_tree_lookup_dispatch).

%% rust_genrec_claims(+Keys, +Cand) is semidet.
%  True when the F11/D55 candidate's key is one genrec already emitted (so it
%  must be dropped from the bank to avoid a duplicate match arm).
rust_genrec_claims(Keys, lo_cand(K, _, _, _, _)) :- memberchk(K, Keys).

%% rust_lowered_dispatch_candidates(+Classified, -Cands)
%  Every lowered predicate whose class carries a dispatch profile, paired with
%  it. `lo_cand(Key, FuncName, Reason, Guards, Profile)`.
rust_lowered_dispatch_candidates(Classified, Cands) :-
    findall(lo_cand(Key, FName, Reason, Guards, Profile),
            ( member(classified(_, P, A, lowered, lowered_code(_, WamCode, Reason)),
                     Classified),
              rust_lowered_dispatch_profile(P/A, WamCode, Reason, Profile),
              Profile = dispatch_profile(_, _, _, Guards),
              format(atom(Key), '~w/~w', [P, A]),
              rust_lowered_func_name(P/A, FName) ),
            Cands).

%% rust_lowered_dispatch_fixpoint(+Cands, -Eligible)
%
%  A LOWERED function reaches a user callee by running it INTERPRETED
%  (`emit_one(call)` sets `pc` and calls `run()`), NOT by calling the callee's
%  own lowered function. That matters for soundness: an interpreted MULTI-clause
%  callee leaves a live choice point behind, and a later failure inside the
%  same lowered function backtracks straight into it — escaping the function's
%  own scope. `lowered_dispatch`'s after-the-fact "did it leave a choice point"
%  guard cannot undo damage that already happened mid-run.
%
%  So a predicate may be dispatched only when every user predicate it calls is
%  CP-CLEAN when interpreted: single-clause (a `deterministic` or `ite_lowered`
%  class — an `ite` prunes its transient choice point with a cut before
%  returning), transitively. `clause_chain` / `multi_clause_n` are multi-clause
%  and are NOT cp-clean, so nothing that calls one is dispatched — but a LEAF
%  `clause_chain` (a fact table like `kind/2`) has no user callees and stays
%  dispatchable itself; an interpreted caller then reaches it through
%  `lowered_call`, which routes to its clean cascade.
%
%  Both properties are greatest fixpoints over the candidate call graph
%  (start optimistic, drop what fails, repeat) — the same shape mprolog's
%  whole-predicate determinism classifier uses (`MPROLOG_MINING_NOTES.md`, F2).
rust_lowered_dispatch_fixpoint(Cands, Eligible) :-
    rust_lowered_dispatch_fixpoint(Cands, [], Eligible).

%% rust_lowered_dispatch_fixpoint(+Cands, +ExtraCleanKeys, -Eligible)
%  ExtraCleanKeys are predicates already known cp-clean to callers (e.g. the
%  dispatched F11 tail-loop bank, which leaves no choice point).
rust_lowered_dispatch_fixpoint(Cands, ExtraCleanKeys, Eligible) :-
    rust_cp_clean_fixpoint(Cands, ExtraCleanKeys, CleanKeys0),
    append(ExtraCleanKeys, CleanKeys0, CleanKeys),
    include(rust_lowered_dispatch_ok(CleanKeys), Cands, Eligible).

%% rust_cp_clean_fixpoint(+Cands, +ExtraCleanKeys, -CleanKeys)
%  The keys of candidates that are single-clause (deterministic/ite_lowered)
%  AND transitively call only cp-clean predicates with pure builtins and no
%  foreign calls. ExtraCleanKeys are treated as cp-clean throughout.
rust_cp_clean_fixpoint(Cands, ExtraCleanKeys, CleanKeys) :-
    include(rust_cp_clean_shaped, Cands, Clean0),
    rust_cp_clean_iterate(Clean0, ExtraCleanKeys, Cands, Clean),
    findall(K, member(lo_cand(K, _, _, _, _), Clean), CleanKeys).

rust_cp_clean_shaped(lo_cand(_, _, Reason, _, _)) :-
    memberchk(Reason, [deterministic, ite_lowered]).

rust_cp_clean_iterate(Clean, ExtraCleanKeys, AllCands, Result) :-
    findall(K, member(lo_cand(K, _, _, _, _), Clean), Keys0),
    append(ExtraCleanKeys, Keys0, Keys),
    include(rust_lowered_dispatch_ok(Keys), Clean, Kept),
    (   Kept == Clean
    ->  Result = Clean
    ;   rust_cp_clean_iterate(Kept, ExtraCleanKeys, AllCands, Result)
    ).

rust_lowered_dispatch_ok(CleanKeys,
        lo_cand(_, _, _, _, dispatch_profile(Calls, Builtins, Foreigns, _))) :-
    Foreigns == [],
    forall(member(C, Calls), rust_lowered_dispatch_key_member(C, CleanKeys)),
    forall(member(B, Builtins), rust_lowered_dispatch_pure_builtin(B)).

%% rust_cand_tail_loop(+Cand) — the candidate is an F11 tail-loop predicate.
rust_cand_tail_loop(lo_cand(_, _, tail_loop, _, _)).

%% rust_f11_dispatch_ok(+Cand) is semidet.
%  An F11 tail-loop candidate is offered when its body is rollback-safe: no
%  foreign calls and only side-effect-free builtins (so a declined attempt the
%  guard rolls back is invisible). User body CALLS are permitted — they run
%  floor-protected and the runtime guard declines any that leave a choice point,
%  so they cannot corrupt the caller or drop solutions.
rust_f11_dispatch_ok(lo_cand(_, _, tail_loop, _,
        dispatch_profile(_Calls, Builtins, Foreigns, _))) :-
    Foreigns == [],
    forall(member(B, Builtins), rust_lowered_dispatch_pure_builtin(B)).

rust_lowered_dispatch_key_member(C, Keys) :-
    ( atom(C) -> K = C ; atom_string(K, C) ),
    memberchk(K, Keys).

%% rust_lowered_dispatch_pure_builtin(+Op)
%  The builtins a dispatched predicate may use. `builtin_call` runs through
%  `execute_builtin` in the lowered function EXACTLY as it does in the
%  interpreter, so a builtin can never make the two paths disagree by itself.
%  The list is still a whitelist rather than a blacklist for one reason: when
%  `lowered_dispatch` declines and rolls back, anything the attempt already did
%  to the outside world would happen twice. Everything here is side-effect
%  free, so a rolled-back attempt is invisible.
rust_lowered_dispatch_pure_builtin(Op0) :-
    ( atom(Op0) -> Op = Op0 ; atom_string(Op, Op0) ),
    rust_dispatch_pure_builtin(Op).

rust_dispatch_pure_builtin('!/0').
rust_dispatch_pure_builtin('is/2').
rust_dispatch_pure_builtin('=/2').
rust_dispatch_pure_builtin('\\=/2').
rust_dispatch_pure_builtin('=:=/2').
rust_dispatch_pure_builtin('=\\=/2').
rust_dispatch_pure_builtin('</2').
rust_dispatch_pure_builtin('>/2').
rust_dispatch_pure_builtin('=</2').
rust_dispatch_pure_builtin('>=/2').
rust_dispatch_pure_builtin('==/2').
rust_dispatch_pure_builtin('\\==/2').
rust_dispatch_pure_builtin('@</2').
rust_dispatch_pure_builtin('@>/2').
rust_dispatch_pure_builtin('@=</2').
rust_dispatch_pure_builtin('@>=/2').
rust_dispatch_pure_builtin('compare/3').
rust_dispatch_pure_builtin('var/1').
rust_dispatch_pure_builtin('nonvar/1').
rust_dispatch_pure_builtin('atom/1').
rust_dispatch_pure_builtin('atomic/1').
rust_dispatch_pure_builtin('number/1').
rust_dispatch_pure_builtin('integer/1').
rust_dispatch_pure_builtin('float/1').
rust_dispatch_pure_builtin('compound/1').
rust_dispatch_pure_builtin('callable/1').
rust_dispatch_pure_builtin('is_list/1').
rust_dispatch_pure_builtin('ground/1').
rust_dispatch_pure_builtin('functor/3').
rust_dispatch_pure_builtin('arg/3').
rust_dispatch_pure_builtin('=../2').
rust_dispatch_pure_builtin('copy_term/2').
rust_dispatch_pure_builtin('succ/2').
rust_dispatch_pure_builtin('plus/3').
rust_dispatch_pure_builtin('atom_length/2').
rust_dispatch_pure_builtin('atom_codes/2').
rust_dispatch_pure_builtin('atom_chars/2').
rust_dispatch_pure_builtin('atom_number/2').
rust_dispatch_pure_builtin('char_code/2').
rust_dispatch_pure_builtin('number_codes/2').
rust_dispatch_pure_builtin('number_chars/2').
rust_dispatch_pure_builtin('upcase_atom/2').
rust_dispatch_pure_builtin('downcase_atom/2').
rust_dispatch_pure_builtin('length/2').
rust_dispatch_pure_builtin('msort/2').
rust_dispatch_pure_builtin('sort/2').
rust_dispatch_pure_builtin('keysort/2').
rust_dispatch_pure_builtin('reverse/2').
rust_dispatch_pure_builtin('sum_list/2').
rust_dispatch_pure_builtin('sumlist/2').
rust_dispatch_pure_builtin('max_list/2').
rust_dispatch_pure_builtin('min_list/2').
rust_dispatch_pure_builtin('list_to_set/2').
rust_dispatch_pure_builtin('numlist/3').

%% rust_lowered_dispatch_arm(+Cand, -Arm)
%  `deterministic` dispatches unconditionally; `clause_chain` only when the
%  first argument is bound to one of the cascade's own discriminators — with
%  anything else the cascade returns `false` meaning "declined", which an
%  interpreted caller must never read as "failed".
rust_lowered_dispatch_arm(lo_cand(Key0, FName, _, [], _), Arm) :- !,
    escape_rust_string(Key0, Key),
    format(string(Arm),
'        "~w" => vm.lowered_dispatch(~w, cont_pc),', [Key, FName]).
rust_lowered_dispatch_arm(lo_cand(Key0, FName, _, Guards, _), Arm) :-
    escape_rust_string(Key0, Key),
    maplist(rust_lowered_guard_literal, Guards, Lits),
    atomic_list_concat(Lits, ' | ', LitStr),
    format(string(Arm),
'        "~w" => {
            let __hit = matches!(vm.match_reg_atom_str("A1"), ~w);
            if __hit { vm.lowered_dispatch(~w, cont_pc) } else { None }
        }', [Key, LitStr, FName]).

%% rust_lowered_dispatch_arm_cells(+Cand, -Arm)
%  R5: rust_lowered_dispatch_arm/2 for the cell twin.
rust_lowered_dispatch_arm_cells(lo_cand(Key0, FName, _, [], _), Arm) :- !,
    escape_rust_string(Key0, Key),
    format(string(Arm),
'        "~w" => cw.lowered_dispatch_cells(~w_cells, cont_pc),', [Key, FName]).
rust_lowered_dispatch_arm_cells(lo_cand(Key0, FName, _, Guards, _), Arm) :-
    escape_rust_string(Key0, Key),
    maplist(rust_lowered_guard_literal, Guards, Lits),
    atomic_list_concat(Lits, ' | ', LitStr),
    format(string(Arm),
'        "~w" => {
            let __hit = matches!(cw.match_reg_atom_str("A1"), ~w);
            if __hit { cw.lowered_dispatch_cells(~w_cells, cont_pc) } else { None }
        }', [Key, LitStr, FName]).

rust_lowered_guard_literal(Atom, Lit) :-
    escape_rust_string(Atom, Esc),
    format(atom(Lit), 'Some("~w")', [Esc]).

rust_fact_dispatch_arm(Pred/Arity, Arm) :-
    rust_safe_function_name(Pred/Arity, FName),
    numlist(1, Arity, Idxs),
    findall(Read,
            ( member(I, Idxs),
              format(atom(Read),
                '            let a~w = vm.get_reg_raw("A~w").unwrap_or(Value::Unbound("_A~w".to_string().into()));',
                [I, I, I]) ),
            Reads),
    atomic_list_concat(Reads, '\n', ReadsStr),
    findall(AN, ( member(I, Idxs), format(atom(AN), 'a~w', [I]) ), ANs),
    atomic_list_concat(ANs, ', ', ArgsVec),
    escape_rust_string(Pred, EPred),
    format(string(Arm),
'        "~w/~w" => {
~w
            Some(~w_run(vm, vec![~w], cont_pc))
        }', [EPred, Arity, ReadsStr, FName, ArgsVec]).

%% rust_pred_has_control_constructs(+Module:Pred/Arity)
%  True if any clause body uses a backtracking-driven control construct
%  (\+, ->, ;, once, forall, or a cut). The native Rust emitter
%  (rust_target.pl) targets deterministic shapes (tail-recursion kernels,
%  fact lookups) and does NOT model these: it mis-lowers them into a whole
%  stdin-driven program whose body, under include_main(false), dangles at
%  module level (syntax error). Mirrors go_pred_has_control_constructs/1;
%  used to decline native and route such predicates to the lowered/WAM path.
rust_pred_has_control_constructs(Module:Pred/Arity) :-
    functor(Head, Pred, Arity),
    clause(Module:Head, Body),
    rust_body_has_control(Body),
    !.

%% rust_f11_enabled(+Options) is semidet.
%  F11 self-tail-recursion lowering is a landed-but-DEFAULT-OFF bank. Stage 0's
%  census found 46% of the B2 differential's call/execute dispatches land in
%  F11-shaped predicates, but the subset that is SAFE to dispatch as a
%  first-solution native loop (mutually-exclusive clauses, pure body — see
%  wam_rust_f11_lowerable) is dominated by SHALLOW catalog accessors, and for
%  those the two per-call register-file snapshots the sound-dispatch guard and
%  the loop take (the O2 cost in WAM_RUST_LOWERED_TIER_THROUGHPUT_PLAN.md §2)
%  cost about what the removed interpreter dispatch saves. Measured
%  neutral-to-slightly-negative on B2/B3, so it does not get banked ON by
%  default ("bank it if it helps"). It is fully implemented, gated, and both
%  lanes stay green WITH it on (term 2600/0/0, store 503/0). Enable with the
%  `f11_tail_loop(true)` option or `UW_F11_ON=1`.
rust_f11_enabled(Options) :-
    ( option(f11_tail_loop(V), Options), V == true -> true
    ; getenv('UW_F11_ON', '1')
    ).

% =====================================================================
% Stage 2 region 1 — fused native region: matching_deps/4 ⊕ dep_to_req/3
% =====================================================================
%
% The lowered-tier throughput plan §5 (P1 direct native calls + P2 minimal
% snapshot) and the measurement spike (docs/reports/wam_rust_stage2_spike.md)
% target this one deterministic region. The RUNTIME half lives in
% cell_regions.rs (until R6a also state.rs.mustache's
% `WamState::region_matching_deps_dispatch`, which carries
% the full G-1..G-5 soundness argument); this half decides, at codegen time,
% whether to WIRE that region into `lowered_call` for the project being built.
%
% It is wired only when BOTH hold:
%   1. the region flag is on (default ON; disable with `region1(false)` or
%      `UW_REGION1_OFF=1`), and
%   2. the project actually contains `matching_deps/4` and `dep_to_req/3` with
%      the EXACT frozen resolver shape (rust_region1_*_ok/0 below). The check is
%      structural (variable *sharing* is verified, names are not), so it fires
%      for resolver.pl and never for a different program — the store lane uses
%      `matching_deps_store`/`dep_to_req_store` and so never matches.
% When either fails the region method is inert dead code and the predicate runs
% interpreted, byte-identical to the region-off build.

%% rust_region1_is_matching_deps(+Cand) is semidet.
rust_region1_is_matching_deps(lo_cand(K, _, _, _, _)) :- K == 'matching_deps/4'.

%% rust_region1_enabled(+Options) is semidet.
%  Default ON. The real interleaved drift-cancelling A/B on this box
%  (docs/reports/wam_rust_stage2_region1.md) measured a clear, consistent
%  ~7% B2 win (median ~1.6 s of ~23.3 s) with every gate green in both
%  configs, CONFIRMING the spike's ~6% machinery-floor projection — so per the
%  plan's "bank it if it helps" the region is banked ON. It stays gated:
%  disable with the `region1(false)` option or `UW_REGION1_OFF=1`. The region
%  is additionally shape-gated (rust_region1_applicable/1), so a project
%  without the frozen matching_deps/dep_to_req shape is unaffected either way.
rust_region1_enabled(Options) :-
    (   option(region1(V), Options)
    ->  V == true
    ;   getenv('UW_REGION1_OFF', '1')
    ->  fail
    ;   true
    ).

%% rust_region1_applicable(+Options) is semidet.
rust_region1_applicable(Options) :-
    rust_region1_enabled(Options),
    rust_region1_matching_deps_ok,
    rust_region1_dep_to_req_ok.

%% rust_region1_matching_deps_ok is semidet.
%  matching_deps/4 is EXACTLY the frozen two clauses:
%    matching_deps([], _, _, []).
%    matching_deps([depends(N,V,D,C)|Rest], Name, Ver, Out) :-
%        ( N==Name, V==Ver -> dep_to_req(D,C,Req), Out=[Req|Rs] ; Out=Rs ),
%        matching_deps(Rest, Name, Ver, Rs).
%  The whole head-body clause is compared with `=@=` (variant): structure is
%  matched exactly and variable *sharing* is verified, while variable *names*
%  are irrelevant.
rust_region1_matching_deps_ok :-
    findall(H-B, ( H = matching_deps(_,_,_,_), clause(user:H, B) ), Clauses),
    Clauses = [_, _],
    once(( member(CB, Clauses), rust_region1_md_base(CB) )),
    once(( member(CR, Clauses), rust_region1_md_rec(CR) )).

rust_region1_md_base(Clause) :-
    Clause =@= ( matching_deps([], _, _, []) - true ).

rust_region1_md_rec(Clause) :-
    Clause =@= ( matching_deps([depends(N,V,D,C)|Rest], Name, Ver, Out) -
                 ( ( N==Name, V==Ver
                   -> dep_to_req(D,C,Req), Out=[Req|Rs]
                   ;  Out=Rs
                   ),
                   matching_deps(Rest, Name, Ver, Rs) ) ).

%% rust_region1_dep_to_req_ok is semidet.
%  dep_to_req/3 is EXACTLY the frozen committed rewrite:
%    dep_to_req(alternatives(Alts), _C, req(alternatives(Alts), any)) :- !.
%    dep_to_req(D, C, req(D, C)).
rust_region1_dep_to_req_ok :-
    findall(H-B, ( H = dep_to_req(_,_,_), clause(user:H, B) ), Clauses),
    Clauses = [_, _],
    once(( member(C1, Clauses), rust_region1_dtr_c1(C1) )),
    once(( member(C2, Clauses), rust_region1_dtr_c2(C2) )).

rust_region1_dtr_c1(Clause) :-
    Clause =@= ( dep_to_req(alternatives(Alts), _C, req(alternatives(Alts), any)) - ! ).

rust_region1_dtr_c2(Clause) :-
    Clause =@= ( dep_to_req(D, C, req(D, C)) - true ).

% =====================================================================
% Stage 2 region 2 — fused native region:
%   matching_versions/4 ⊕ satisfies/2 ⊕ version_lt/2
% =====================================================================
%
% `matching_versions/4` walks a package list and per element runs the
% `N==Name, satisfies(V,C)` guard; `satisfies/2` in turn calls `version_lt/2`,
% whose deb/3 path pulls in the whole Debian §5.6.12 segment walk
% (`segs_lt`/`pad_head`/`segs_lt_1`/`order_lt`/`order_val`). This region fuses
% that entire 3-deep chain into ONE native function entered once
% (cell_regions.rs; until R6a `WamState::region_matching_versions_dispatch`,
% which carries the G-1..G-5 argument, in state.rs.mustache).
%
% SHARED-CALLEE handling: `satisfies/2` (and `version_lt/2`) are called from many
% other predicates (filter_satisfies, layer_satisfies, provide_satisfies, cmp_ver,
% ...). The region does NOT lower the shared predicate globally; it inlines a
% PRIVATE native copy for the fused region only and leaves the interpreted
% `satisfies`/`version_lt` untouched, so every other call site is byte-identical
% to the region-off build BY CONSTRUCTION. Only the `matching_versions/4` dispatch
% arm routes to the region.
%
% Wired only when BOTH the region flag is on AND the project contains the EXACT
% frozen shape of ALL of matching_versions/satisfies/version_lt AND the whole
% version_lt transitive chain (each verified below with `=@=`, variant: structure
% and variable *sharing* matched, names irrelevant). The store lane's
% matching_versions_store never matches, so it is untouched.

%% rust_region2_is_matching_versions(+Cand) is semidet.
rust_region2_is_matching_versions(lo_cand(K, _, _, _, _)) :- K == 'matching_versions/4'.

%% rust_region2_enabled(+Options) is semidet.
%  Default decision recorded in docs/reports/wam_rust_stage2_region2.md after the
%  real interleaved A/B. Disable with the `region2(false)` option or
%  `UW_REGION2_OFF=1`; force on with `region2(true)`.
rust_region2_enabled(Options) :-
    (   option(region2(V), Options)
    ->  V == true
    ;   getenv('UW_REGION2_OFF', '1')
    ->  fail
    ;   true
    ).

%% rust_region2_applicable(+Options) is semidet.
%  Region-2 flag on AND every predicate in the fused chain matches its frozen
%  shape. Any mismatch leaves the region inert (dead code) and the predicates
%  run interpreted.
rust_region2_applicable(Options) :-
    rust_region2_enabled(Options),
    rust_region2_matching_versions_ok,
    rust_region2_satisfies_ok,
    rust_region2_version_lt_ok,
    rust_region2_segs_lt_ok,
    rust_region2_pad_head_ok,
    rust_region2_segs_lt_1_ok,
    rust_region2_order_lt_ok,
    rust_region2_order_val_ok.

%% rust_region2_matching_versions_ok is semidet.
%    matching_versions([], _Name, _C, []).
%    matching_versions([package(N, V)|Rest], Name, C, Out) :-
%        ( N == Name, satisfies(V, C) -> Out = [V|Vs] ; Out = Vs ),
%        matching_versions(Rest, Name, C, Vs).
rust_region2_matching_versions_ok :-
    findall(H-B, ( H = matching_versions(_,_,_,_), clause(user:H, B) ), Clauses),
    Clauses = [_, _],
    once(( member(CB, Clauses), rust_region2_mv_base(CB) )),
    once(( member(CR, Clauses), rust_region2_mv_rec(CR) )).

rust_region2_mv_base(Clause) :-
    Clause =@= ( matching_versions([], _, _, []) - true ).

rust_region2_mv_rec(Clause) :-
    Clause =@= ( matching_versions([package(N, V)|Rest], Name, C, Out) -
                 ( ( N == Name, satisfies(V, C)
                   -> Out = [V|Vs]
                   ;  Out = Vs
                   ),
                   matching_versions(Rest, Name, C, Vs) ) ).

%% rust_region2_satisfies_ok is semidet.
%    satisfies(_Ver, any).
%    satisfies(Ver, eq(E))    :- Ver = E.
%    satisfies(Ver, gte(G))   :- \+ version_lt(Ver, G).
%    satisfies(Ver, lte(G))   :- \+ version_lt(G, Ver).
%    satisfies(Ver, lt(H))    :- version_lt(Ver, H).
%    satisfies(Ver, gt(H))    :- version_lt(H, Ver).
%    satisfies(Ver, range(Lo, Hi)) :- \+ version_lt(Ver, Lo), version_lt(Ver, Hi).
rust_region2_satisfies_ok :-
    findall(H-B, ( H = satisfies(_,_), clause(user:H, B) ), Clauses),
    Clauses = [C1, C2, C3, C4, C5, C6, C7],
    C1 =@= ( satisfies(_Ver, any) - true ),
    C2 =@= ( satisfies(Ver2, eq(E)) - (Ver2 = E) ),
    C3 =@= ( satisfies(Ver3, gte(G3)) - ( \+ version_lt(Ver3, G3) ) ),
    C4 =@= ( satisfies(Ver4, lte(G4)) - ( \+ version_lt(G4, Ver4) ) ),
    C5 =@= ( satisfies(Ver5, lt(H5)) - version_lt(Ver5, H5) ),
    C6 =@= ( satisfies(Ver6, gt(H6)) - version_lt(H6, Ver6) ),
    C7 =@= ( satisfies(Ver7, range(Lo, Hi)) -
             ( \+ version_lt(Ver7, Lo), version_lt(Ver7, Hi) ) ).

%% rust_region2_version_lt_ok is semidet.
%    version_lt(v(A,B,C), v(D,E,F)) :-
%        ( A < D -> true ; A =:= D, B < E -> true ; A =:= D, B =:= E, C < F ).
%    version_lt(deb(E1,U1,R1), deb(E2,U2,R2)) :-
%        ( E1 < E2 -> true
%        ; E1 =:= E2, segs_lt(U1,U2) -> true
%        ; E1 =:= E2, \+ segs_lt(U1,U2), \+ segs_lt(U2,U1), segs_lt(R1,R2) ).
rust_region2_version_lt_ok :-
    findall(H-B, ( H = version_lt(_,_), clause(user:H, B) ), Clauses),
    Clauses = [_, _],
    once(( member(CV, Clauses), rust_region2_vlt_v3(CV) )),
    once(( member(CD, Clauses), rust_region2_vlt_deb(CD) )).

rust_region2_vlt_v3(Clause) :-
    Clause =@= ( version_lt(v(A, B, C), v(D, E, F)) -
                 ( A < D
                 -> true
                 ;  A =:= D, B < E
                 -> true
                 ;  A =:= D, B =:= E, C < F
                 ) ).

rust_region2_vlt_deb(Clause) :-
    Clause =@= ( version_lt(deb(E1, U1, R1), deb(E2, U2, R2)) -
                 ( E1 < E2
                 -> true
                 ;  E1 =:= E2, segs_lt(U1, U2)
                 -> true
                 ;  E1 =:= E2, \+ segs_lt(U1, U2), \+ segs_lt(U2, U1), segs_lt(R1, R2)
                 ) ).

%% rust_region2_segs_lt_ok is semidet.
%    segs_lt([], []) :- !, fail.
%    segs_lt(A, B) :- pad_head(A, A1), pad_head(B, B1), segs_lt_1(A1, B1).
rust_region2_segs_lt_ok :-
    findall(H-B, ( H = segs_lt(_,_), clause(user:H, B) ), Clauses),
    Clauses = [C1, C2],
    C1 =@= ( segs_lt([], []) - ( !, fail ) ),
    C2 =@= ( segs_lt(A, B) - ( pad_head(A, A1), pad_head(B, B1), segs_lt_1(A1, B1) ) ).

%% rust_region2_pad_head_ok is semidet.
%    pad_head([], [s([], 0)]) :- !.
%    pad_head(Segs, Segs).
rust_region2_pad_head_ok :-
    findall(H-B, ( H = pad_head(_,_), clause(user:H, B) ), Clauses),
    Clauses = [C1, C2],
    C1 =@= ( pad_head([], [s([], 0)]) - ! ),
    C2 =@= ( pad_head(Segs, Segs) - true ).

%% rust_region2_segs_lt_1_ok is semidet.
%    segs_lt_1([s(O1,N1)|T1], [s(O2,N2)|T2]) :-
%        ( order_lt(O1,O2) -> true
%        ; O1 == O2, N1 < N2 -> true
%        ; O1 == O2, N1 =:= N2, segs_lt(T1,T2) ).
rust_region2_segs_lt_1_ok :-
    findall(H-B, ( H = segs_lt_1(_,_), clause(user:H, B) ), Clauses),
    Clauses = [C1],
    C1 =@= ( segs_lt_1([s(O1, N1)|T1], [s(O2, N2)|T2]) -
             ( order_lt(O1, O2)
             -> true
             ;  O1 == O2, N1 < N2
             -> true
             ;  O1 == O2, N1 =:= N2, segs_lt(T1, T2)
             ) ).

%% rust_region2_order_lt_ok is semidet.
%    order_lt([], []) :- !, fail.
%    order_lt([], [C|_]) :- order_val(C, V), 0 < V.
%    order_lt([C|_], []) :- order_val(C, V), V < 0.
%    order_lt([A|As], [B|Bs]) :-
%        order_val(A, VA), order_val(B, VB),
%        ( VA < VB -> true ; VA =:= VB, order_lt(As, Bs) ).
rust_region2_order_lt_ok :-
    findall(H-B, ( H = order_lt(_,_), clause(user:H, B) ), Clauses),
    Clauses = [C1, C2, C3, C4],
    C1 =@= ( order_lt([], []) - ( !, fail ) ),
    C2 =@= ( order_lt([], [C2c|_]) - ( order_val(C2c, V2), 0 < V2 ) ),
    C3 =@= ( order_lt([C3c|_], []) - ( order_val(C3c, V3), V3 < 0 ) ),
    C4 =@= ( order_lt([A4|As4], [B4|Bs4]) -
             ( order_val(A4, VA), order_val(B4, VB),
               ( VA < VB -> true ; VA =:= VB, order_lt(As4, Bs4) ) ) ).

%% rust_region2_order_val_ok is semidet.
%    order_val(126, -1) :- !.
%    order_val(C, C) :- C >= 65, C =< 90, !.
%    order_val(C, C) :- C >= 97, C =< 122, !.
%    order_val(C, V) :- V is C + 256.
rust_region2_order_val_ok :-
    findall(H-B, ( H = order_val(_,_), clause(user:H, B) ), Clauses),
    Clauses = [C1, C2, C3, C4],
    C1 =@= ( order_val(126, -1) - ! ),
    C2 =@= ( order_val(Ca, Ca) - ( Ca >= 65, Ca =< 90, ! ) ),
    C3 =@= ( order_val(Cb, Cb) - ( Cb >= 97, Cb =< 122, ! ) ),
    C4 =@= ( order_val(Cc, Vc) - ( Vc is Cc + 256 ) ).

% =====================================================================
% Stage 2 region 3a — fused native region: key_dep_rows/3 ⊕ dep_to_req/3
% =====================================================================
%
% The B3 index builder. `key_dep_rows/3` walks a dependency list building a
% keyed row (N-V)-I-Req per element (with a monotone position counter I) and
% calls `dep_to_req/3` per element. This is region 1's `matching_deps/4` shape
% minus the N==Name/V==Ver filter plus the counter, so it is compiled to a
% native loop with the identical P1 (direct native dep_to_req) + P2 (minimal
% snapshot) recipe. The RUNTIME half lives in cell_regions.rs (until R6a
% also in state.rs.mustache, `WamState::region_key_dep_rows_dispatch`, which carries the full G-1..G-5
% argument); this half decides, at codegen time, whether to WIRE it into
% `lowered_call`. `dep_to_req/3` is region 1's already-validated native, reused.
%
% Wired only when BOTH hold: the region-3a flag is on (default ON; disable with
% `region3a(false)` or `UW_REGION3A_OFF=1`) AND the project contains
% `key_dep_rows/3` and `dep_to_req/3` with the EXACT frozen resolver shape
% (verified with `=@=`, variant: structure + variable sharing, names irrelevant).
% The store lane uses `key_dep_rows_store`/`dep_to_req_store` and never matches.

%% rust_region3a_is_key_dep_rows(+Cand) is semidet.
rust_region3a_is_key_dep_rows(lo_cand(K, _, _, _, _)) :- K == 'key_dep_rows/3'.

%% rust_region3a_enabled(+Options) is semidet.
%  Default per the real B3 A/B recorded in docs/reports/wam_rust_stage2_region3.md.
rust_region3a_enabled(Options) :-
    (   option(region3a(V), Options)
    ->  V == true
    ;   getenv('UW_REGION3A_OFF', '1')
    ->  fail
    ;   true
    ).

%% rust_region3a_applicable(+Options) is semidet.
rust_region3a_applicable(Options) :-
    rust_region3a_enabled(Options),
    rust_region3a_key_dep_rows_ok,
    rust_region1_dep_to_req_ok.   % same dep_to_req/3, reuse region 1's check

%% rust_region3a_key_dep_rows_ok is semidet.
%    key_dep_rows([], _I, []).
%    key_dep_rows([depends(N, V, D, C)|Rest], I, [(N-V)-I-Req|Ks]) :-
%        dep_to_req(D, C, Req),
%        I1 is I + 1,
%        key_dep_rows(Rest, I1, Ks).
rust_region3a_key_dep_rows_ok :-
    findall(H-B, ( H = key_dep_rows(_,_,_), clause(user:H, B) ), Clauses),
    Clauses = [_, _],
    once(( member(CB, Clauses), rust_region3a_kdr_base(CB) )),
    once(( member(CR, Clauses), rust_region3a_kdr_rec(CR) )).

rust_region3a_kdr_base(Clause) :-
    Clause =@= ( key_dep_rows([], _, []) - true ).

rust_region3a_kdr_rec(Clause) :-
    Clause =@= ( key_dep_rows([depends(N,V,D,C)|Rest], I, [(N-V)-I-Req|Ks]) -
                 ( dep_to_req(D, C, Req),
                   I1 is I + 1,
                   key_dep_rows(Rest, I1, Ks) ) ).

% =====================================================================
% Stage 2 region 3b — fused native region: group_keyed/2 ⊕ same_key/4
% =====================================================================
%
% The other B3 index builder. `group_keyed/2` walks a SORTED keyed-row list and
% groups consecutive rows sharing a key, using `same_key/4` (called only from
% here) to consume each run. Both recursions are last-call and both output lists
% are built top-down, so the fusion is a pair of nested native loops with an
% explicit accumulator (no resume-state choice point — this stays deterministic;
% the nondet round is not entered). The row shape `K-_-X` matches BOTH call
% sites (dep rows `(N-V)-I-Req` and pkg rows `N-I-V`), so one region serves both.
% The RUNTIME half lives in cell_regions.rs (until R6a also in
% state.rs.mustache, `WamState::region_group_keyed_dispatch` + `region_key_val`, carrying G-1..G-5).
%
% Wired only when BOTH hold: the region-3b flag is on (default ON; disable with
% `region3b(false)` or `UW_REGION3B_OFF=1`) AND the project contains
% `group_keyed/2` and `same_key/4` with the EXACT frozen resolver shape. The
% store lane's renamed copies never match.

%% rust_region3b_is_group_keyed(+Cand) is semidet.
rust_region3b_is_group_keyed(lo_cand(K, _, _, _, _)) :- K == 'group_keyed/2'.

%% rust_region3b_enabled(+Options) is semidet.
rust_region3b_enabled(Options) :-
    (   option(region3b(V), Options)
    ->  V == true
    ;   getenv('UW_REGION3B_OFF', '1')
    ->  fail
    ;   true
    ).

%% rust_region3b_applicable(+Options) is semidet.
rust_region3b_applicable(Options) :-
    rust_region3b_enabled(Options),
    rust_region3b_group_keyed_ok,
    rust_region3b_same_key_ok.

%% rust_region3b_group_keyed_ok is semidet.
%    group_keyed([], []).
%    group_keyed([K-_-X|Rest], [K-[X|Xs]|Gs]) :-
%        same_key(Rest, K, Xs, Rest1),
%        group_keyed(Rest1, Gs).
rust_region3b_group_keyed_ok :-
    findall(H-B, ( H = group_keyed(_,_), clause(user:H, B) ), Clauses),
    Clauses = [_, _],
    once(( member(CB, Clauses), rust_region3b_gk_base(CB) )),
    once(( member(CR, Clauses), rust_region3b_gk_rec(CR) )).

rust_region3b_gk_base(Clause) :-
    Clause =@= ( group_keyed([], []) - true ).

rust_region3b_gk_rec(Clause) :-
    Clause =@= ( group_keyed([K-_-X|Rest], [K-[X|Xs]|Gs]) -
                 ( same_key(Rest, K, Xs, Rest1),
                   group_keyed(Rest1, Gs) ) ).

%% rust_region3b_same_key_ok is semidet.
%    same_key([], _K, [], []).
%    same_key([K2-I-X|Rest], K, Xs, Rest1) :-
%        ( K2 == K -> Xs = [X|Xs1], same_key(Rest, K, Xs1, Rest1)
%        ;           Xs = [], Rest1 = [K2-I-X|Rest] ).
rust_region3b_same_key_ok :-
    findall(H-B, ( H = same_key(_,_,_,_), clause(user:H, B) ), Clauses),
    Clauses = [_, _],
    once(( member(CB, Clauses), rust_region3b_sk_base(CB) )),
    once(( member(CR, Clauses), rust_region3b_sk_rec(CR) )).

rust_region3b_sk_base(Clause) :-
    Clause =@= ( same_key([], _, [], []) - true ).

rust_region3b_sk_rec(Clause) :-
    Clause =@= ( same_key([K2-I-X|Rest], K, Xs, Rest1) -
                 ( K2 == K
                 -> Xs = [X|Xs1], same_key(Rest, K, Xs1, Rest1)
                 ;  Xs = [], Rest1 = [K2-I-X|Rest]
                 ) ).

% =====================================================================
% Stage 2 region 4 — fused native region: build_tree/4 (balanced BST builder)
% =====================================================================
%
% The remaining B3 index builder (~21.9% of B3 `resolve_layered` dispatches, per
% the census). `list_to_tree/2` measures the grouped-row list length and hands it
% to `build_tree/4`, which builds a balanced binary search tree by
% divide-and-conquer, threading the leftover suffix out through a difference-list
% `Rest`:
%
%   build_tree(N, Pairs, Tree, Rest) :-
%       ( N =:= 0
%       -> Tree = t, Rest = Pairs
%       ;  NL is (N - 1) // 2, NR is N - 1 - NL,
%          build_tree(NL, Pairs, L, [K-V|Mid]),
%          build_tree(NR, Mid,   R, Rest),
%          Tree = t(L, K, V, R) ).
%
% It is a SINGLE clause whose body is a hard `->` commit on `N =:= 0` (an
% arithmetic test leaving no choice point), so it is deterministic — at most one
% solution — with NO backtracking and NO resume-state choice point. The recursion
% is non-tail (two self-calls then the node is built) but balanced (NL, NR differ
% by at most one), so its depth is O(log N); the RUNTIME half (cell_regions.rs; until R6a
% state.rs.mustache `WamState::region_build_tree_dispatch`, carrying the full G-1..G-5 argument)
% realises it as a bounded native recursion over the materialised input (an
% explicit stack of depth O(log N)) — no interpreter recursion, no frame, no CP.
% This half decides, at codegen time, whether to WIRE it into `lowered_call`.
%
% Wired only when BOTH hold: the region-4 flag is on (default ON; disable with
% `region4(false)` or `UW_REGION4_OFF=1`) AND the project contains `build_tree/4`
% with the EXACT frozen resolver shape (verified with `=@=`). The store lane does
% not call build_tree on its resolve path, so the region is inert there.

%% rust_region4_is_build_tree(+Cand) is semidet.
rust_region4_is_build_tree(lo_cand(K, _, _, _, _)) :- K == 'build_tree/4'.

%% rust_region4_enabled(+Options) is semidet.
%  Default per the real B3 A/B recorded in docs/reports/wam_rust_stage2_region4.md.
rust_region4_enabled(Options) :-
    (   option(region4(V), Options)
    ->  V == true
    ;   getenv('UW_REGION4_OFF', '1')
    ->  fail
    ;   true
    ).

%% rust_region4_applicable(+Options) is semidet.
rust_region4_applicable(Options) :-
    rust_region4_enabled(Options),
    rust_region4_build_tree_ok.

%% rust_region4_build_tree_ok is semidet.
%    build_tree(N, Pairs, Tree, Rest) :-
%        ( N =:= 0
%        -> Tree = t, Rest = Pairs
%        ;  NL is (N - 1) // 2, NR is N - 1 - NL,
%           build_tree(NL, Pairs, L, [K-V|Mid]),
%           build_tree(NR, Mid,   R, Rest),
%           Tree = t(L, K, V, R) ).
rust_region4_build_tree_ok :-
    findall(H-B, ( H = build_tree(_,_,_,_), clause(user:H, B) ), Clauses),
    Clauses = [C1],
    C1 =@= ( build_tree(N, Pairs, Tree, Rest) -
             ( N =:= 0
             -> Tree = t, Rest = Pairs
             ;  NL is (N - 1) // 2,
                NR is N - 1 - NL,
                build_tree(NL, Pairs, L, [K-V|Mid]),
                build_tree(NR, Mid, R, Rest),
                Tree = t(L, K, V, R)
             ) ).

% =====================================================================
% Stage 2 region 5 — committed-choice recursion: dep_breaks/5
% =====================================================================
%
% The last of the three "nondet drivers" the D85 classification
% (docs/reports/wam_rust_nondet_driver_classification.md) examined. Unlike the
% other two (pick/7 is dead code; blocked_from/4 genuinely exposes alternatives),
% dep_breaks/5 is class (a) — committed-per-iteration recursion — and is
% therefore ALREADY deterministic. It needs NO resolver rewrite; only a
% recognizer widening of the region-4 committing-`->` family.
%
%   dep_breaks([depends(HN, HV, D, C)|Rest], N, V, Acc, COut) :-
%       (   HN == N,
%           HV == V,
%           dep_breaks_need(Acc, D, C, CBroken)   % NONDET (member/2 inside) but
%       ->  COut = CBroken                         % COMMITTED by the `->` before
%       ;   dep_breaks(Rest, N, V, Acc, COut)      % the sole tail self-call (else)
%       ).
%
% Where region 4's build_tree/4 special-cases an ARITHMETIC committing test
% (`N =:= 0`, which is semidet and never binds), region 5 widens the family to a
% committing condition whose per-iteration goal CONTAINS a nondeterministic
% sub-goal (`dep_breaks_need`, which enumerates alternatives via member/2). The
% `->` commits that sub-goal's first solution BEFORE the else-branch tail
% self-call, so backtracking can never re-enter it: the whole predicate has
% AT MOST ONE solution and leaves NO choice point — exactly the deterministic
% tier (regions 1–4), G-4/G-5 vacuous. It is additionally consumed
% first-solution (`dep_breaks_moving/5` under first_broken/4's `-> Broken=...`),
% so the commit is doubly confirmed.
%
% The single clause has no base case: on an empty depends list there is no
% matching clause, so dep_breaks/5 FAILS (which the runtime realises as
% Some(false), the interpreter's genuine failure — NOT a decline).
%
% The runtime half (cell_regions.rs; until R6a state.rs.mustache
% `WamState::region_dep_breaks_dispatch`,
% carrying the full G-1..G-5 argument) walks the depends list natively, evaluates
% the committing condition per element with P1 direct native calls
% (`region_dep_breaks_need`/`region_selected_ver` inlining the frozen
% dep_breaks_need/selected_ver, reusing region 2's already-validated
% `region_satisfies`/`region_version_lt`), and on the first committing element
% unifies COut and returns — a plain native loop, P2 3-scalar minimal snapshot,
% NO resume-state choice point.
%
% Wired only when BOTH hold: the region-5 flag is on (default ON; disable with
% `region5(false)` or `UW_REGION5_OFF=1`) AND the project contains dep_breaks/5,
% dep_breaks_need/4 and selected_ver/3 with the EXACT frozen resolver shapes
% (verified with `=@=`), plus satisfies/2 + version_lt/2 (the region 2 chain the
% native condition reuses). The store lane's `_store`-renamed copies never match.

%% rust_region5_is_dep_breaks(+Cand) is semidet.
rust_region5_is_dep_breaks(lo_cand(K, _, _, _, _)) :- K == 'dep_breaks/5'.

%% rust_region5_enabled(+Options) is semidet.
%  Default per the real B2 A/B recorded in docs/reports/wam_rust_stage2_region5.md.
rust_region5_enabled(Options) :-
    (   option(region5(V), Options)
    ->  V == true
    ;   getenv('UW_REGION5_OFF', '1')
    ->  fail
    ;   true
    ).

%% rust_region5_applicable(+Options) is semidet.
%  The committing-condition body AND the two committed sub-predicates it inlines
%  natively AND the satisfies/version_lt chain region 2 already validates. If any
%  shape is off, the region is not wired and the interpreter runs dep_breaks/5.
rust_region5_applicable(Options) :-
    rust_region5_enabled(Options),
    rust_region5_dep_breaks_ok,
    rust_region5_dep_breaks_need_ok,
    rust_region5_selected_ver_ok,
    % The condition's satisfies/version_lt sub-goals reuse region 2's native
    % copies, so the same frozen shapes must be present.
    rust_region2_satisfies_ok,
    rust_region2_version_lt_ok,
    rust_region2_segs_lt_ok,
    rust_region2_pad_head_ok,
    rust_region2_segs_lt_1_ok.

%% rust_region5_dep_breaks_ok is semidet.
%    dep_breaks([depends(HN, HV, D, C)|Rest], N, V, Acc, COut) :-
%        (   HN == N, HV == V, dep_breaks_need(Acc, D, C, CBroken)
%        ->  COut = CBroken
%        ;   dep_breaks(Rest, N, V, Acc, COut)
%        ).
rust_region5_dep_breaks_ok :-
    findall(H-B, ( H = dep_breaks(_,_,_,_,_), clause(user:H, B) ), Clauses),
    Clauses = [C1],
    C1 =@= ( dep_breaks([depends(HN, HV, D, C)|Rest], N, V, Acc, COut) -
             ( ( HN == N,
                 HV == V,
                 dep_breaks_need(Acc, D, C, CBroken)
               ->  COut = CBroken
               ;   dep_breaks(Rest, N, V, Acc, COut)
               ) ) ).

%% rust_region5_dep_breaks_need_ok is semidet.
%    dep_breaks_need(Acc, alternatives(Alts), _C, COut) :- !,
%        member(dep(D, COut), Alts), selected_ver(Acc, D, MV),
%        \+ satisfies(MV, COut),
%        \+ (member(dep(D2, C2), Alts), selected_ver(Acc, D2, MV2), satisfies(MV2, C2)).
%    dep_breaks_need(Acc, D, C, C) :- selected_ver(Acc, D, MV), \+ satisfies(MV, C).
rust_region5_dep_breaks_need_ok :-
    findall(H-B, ( H = dep_breaks_need(_,_,_,_), clause(user:H, B) ), Clauses),
    Clauses = [CAlt, CPlain],
    CAlt =@= ( dep_breaks_need(Acc, alternatives(Alts), _C, COut) -
               ( !,
                 member(dep(D, COut), Alts),
                 selected_ver(Acc, D, MV),
                 \+ satisfies(MV, COut),
                 \+ ( member(dep(D2, C2), Alts),
                      selected_ver(Acc, D2, MV2),
                      satisfies(MV2, C2) )
               ) ),
    CPlain =@= ( dep_breaks_need(Acc2, D3, C3, C3) -
                 ( selected_ver(Acc2, D3, MV3),
                   \+ satisfies(MV3, C3) ) ).

%% rust_region5_selected_ver_ok is semidet.
%    selected_ver([H|Rest], Name, Ver) :-
%        ( H = Name-Ver -> true ; selected_ver(Rest, Name, Ver) ).
rust_region5_selected_ver_ok :-
    findall(H-B, ( H = selected_ver(_,_,_), clause(user:H, B) ), Clauses),
    Clauses = [C1],
    C1 =@= ( selected_ver([HH|Rest], Name, Ver) -
             ( HH = Name-Ver
             -> true
             ;  selected_ver(Rest, Name, Ver)
             ) ).

%% rust_pred_heads_exclusive(+Module, +Pred, +Arity) is semidet.
%  True when the predicate's clause heads are pairwise non-unifiable — the
%  determinism carrier the F11 tail-loop lowering requires (see
%  rust_heads_mutually_exclusive/1 in wam_rust_lowered_emitter). Fresh copies
%  are gathered so the live database heads are never bound.
rust_pred_heads_exclusive(Module, Pred, Arity) :-
    functor(Proto, Pred, Arity),
    findall(H, ( clause(Module:Proto, _), copy_term(Proto, H) ), Heads),
    rust_heads_mutually_exclusive(Heads).

rust_body_has_control(G) :- var(G), !, fail.
rust_body_has_control((_ -> _)) :- !.
rust_body_has_control((_ ; _)) :- !.
rust_body_has_control(\+ _) :- !.
rust_body_has_control(not(_)) :- !.
rust_body_has_control(once(_)) :- !.
rust_body_has_control(forall(_, _)) :- !.
rust_body_has_control(!) :- !.
rust_body_has_control((A , B)) :- !, ( rust_body_has_control(A) -> true ; rust_body_has_control(B) ).
rust_body_has_control(_) :- fail.

%% rust_wam_fact_source_spec(+P, +Arity, +Options, -Spec)
%  True when Options declare a store-backed source for P/Arity. Only P/2 is
%  served (mirrors the Go go_wam_fact_source_spec / wamjs contract).
%    Spec = indexed(Prefix)   % D43 UWFI/UWIX seek store: Prefix.data + .idx
%         | lmdb(Dir)         % opt-in; loud error if no reader is built in
rust_wam_fact_source_spec(P, Arity, Options, Spec) :-
    Arity =:= 2,
    (   option(rust_wam_fact_sources(Sources), Options)
    ->  true
    ;   Sources = []
    ),
    member(source(PI, Spec), Sources),
    rust_wam_fact_source_pi_match(PI, P, Arity).

rust_wam_fact_source_pi_match(_:Name/Ar, P, Arity) :- !,
    Name == P, Ar =:= Arity.
rust_wam_fact_source_pi_match(Name/Ar, P, Arity) :-
    Name == P, Ar =:= Arity.

%% rust_fact_stream_wam_text(+P, +Arity, -WamText)
%  The two-instruction predicate body served for a store fact source: dispatch
%  to execute_foreign_predicate (native kind "seek_fact") then proceed. The
%  caller reaches this by label like any other predicate.
rust_fact_stream_wam_text(P, Arity, WamText) :-
    format(atom(WamText),
        '~w/~w:\n    call_foreign ~w/~w ~w\n    proceed\n',
        [P, Arity, P, Arity, Arity]).

%% rust_store_fact_setup_lines(+Options, -Lines, -Keys)
%  One block of registration statements per store-backed source and the set of
%  "name/arity" keys registered, for splicing into setup_foreign_predicates /
%  foreign_pred_keys. indexed(Prefix) registers a seek source; lmdb(Dir)
%  registers the loud-error tier.
rust_store_fact_setup_lines(Options, Lines, Keys) :-
    (   option(rust_wam_fact_sources(Sources), Options)
    ->  true
    ;   Sources = []
    ),
    findall(Block-Key,
        ( member(source(PI, Spec), Sources),
          rust_store_fact_source_pred(PI, Pred, Arity),
          format(atom(Key), '~w/~w', [Pred, Arity]),
          rust_store_fact_register_block(Key, Spec, Block)
        ),
        Pairs0),
    sort(Pairs0, Pairs),
    findall(B, member(B-_, Pairs), Lines),
    findall(K, member(_-K, Pairs), Keys).

rust_store_fact_source_pred(_:Name/Ar, Name, Ar) :- !.
rust_store_fact_source_pred(Name/Ar, Name, Ar).

rust_store_fact_register_block(Key, indexed(Prefix), Block) :-
    rust_store_abs_path(Prefix, AbsPrefix),
    escape_rust_string(AbsPrefix, EscPrefix),
    format(atom(Block),
'    vm.register_foreign_predicate("~w");
    vm.register_foreign_native_kind("~w", "seek_fact");
    vm.register_foreign_result_layout("~w", "tuple(2)");
    vm.register_foreign_result_mode("~w", "stream");
    vm.register_indexed_seek_fact2("~w", "~w");',
        [Key, Key, Key, Key, Key, EscPrefix]).
rust_store_fact_register_block(Key, lmdb(Dir), Block) :-
    rust_store_abs_path(Dir, AbsDir),
    escape_rust_string(AbsDir, EscDir),
    format(atom(Block),
'    vm.register_foreign_predicate("~w");
    vm.register_foreign_native_kind("~w", "seek_fact");
    vm.register_foreign_result_layout("~w", "tuple(2)");
    vm.register_foreign_result_mode("~w", "stream");
    vm.register_lmdb_seek_fact2("~w", "~w");',
        [Key, Key, Key, Key, Key, EscDir]).

rust_store_abs_path(Path, Abs) :-
    atom_string(Path, PathStr),
    working_directory(Cwd, Cwd),
    (   catch(absolute_file_name(PathStr, Abs0, [relative_to(Cwd)]), _, fail),
        Abs0 \== []
    ->  Abs = Abs0
    ;   Abs = PathStr
    ).

%% rust_shared_wam_chunked(+AllInstrParts, +AllLabels, -SharedCode)
%  The chunked form of the shared WAM table: each ~800-instruction slice becomes
%  a small wam_chunk_N() -> Vec<Instruction> builder the optimizer handles
%  cheaply, and get_shared_wam concatenates them. Byte-for-byte equivalent to
%  the single-vec form (same instruction order, same absolute PCs, so the
%  label table is unchanged) but does not OOM rustc on large programs.
rust_shared_wam_chunked(AllInstrParts, AllLabels, SharedCode) :-
    rust_chunk_list(AllInstrParts, 800, Chunks),
    findall(FnText-ExtLine,
        ( nth0(I, Chunks, Chunk),
          atomic_list_concat(Chunk, '\n', ChunkBody),
          format(atom(FnText),
'fn wam_chunk_~w() -> Vec<Instruction> {\n    vec![\n~w\n    ]\n}',
                 [I, ChunkBody]),
          format(atom(ExtLine), '        code.extend(wam_chunk_~w());', [I])
        ),
        Pairs),
    findall(F, member(F-_, Pairs), FnTexts),
    findall(E, member(_-E, Pairs), ExtLines),
    atomic_list_concat(FnTexts, '\n\n', FnsBlock),
    atomic_list_concat(ExtLines, '\n', ExtBlock),
    format(string(SharedCode),
'use std::sync::OnceLock;

~w

static SHARED_WAM: OnceLock<(std::sync::Arc<Vec<Instruction>>, HashMap<String, usize>)> = OnceLock::new();

fn get_shared_wam() -> &\'static (std::sync::Arc<Vec<Instruction>>, HashMap<String, usize>) {
    SHARED_WAM.get_or_init(|| {
        let mut labels: HashMap<String, usize> = HashMap::new();
~w
        let mut code: Vec<Instruction> = Vec::new();
~w
        (std::sync::Arc::new(code), labels)
    })
}

pub fn shared_wam_program() -> (Vec<Instruction>, HashMap<String, usize>) {
    let (code, labels) = get_shared_wam();
    let code: &Vec<Instruction> = code;
    (code.clone(), labels.clone())
}', [FnsBlock, AllLabels, ExtBlock]).

%% rust_chunk_list(+List, +Size, -Chunks)
%  Split List into consecutive sublists of at most Size elements (order kept).
rust_chunk_list([], _, []) :- !.
rust_chunk_list(List, Size, [Chunk|Rest]) :-
    length(Prefix, Size),
    append(Prefix, Suffix, List),
    !,
    Chunk = Prefix,
    rust_chunk_list(Suffix, Size, Rest).
rust_chunk_list(List, _, [List]).

%% classify_predicates(+Predicates, +Options, -Classified)
%  Returns list of classify(Module, Pred, Arity, Strategy, ExtraData) terms.
classify_predicates([], _, []).
classify_predicates([PredIndicator|Rest], Options, [Entry|RestEntries]) :-
    (   PredIndicator = Module:Pred/Arity -> true
    ;   PredIndicator = Pred/Arity, Module = user
    ),
    % D160: whatever the predicate compiles to.
    rust_check_arity(Pred/Arity),
    % Warn (once, here) if this is a large ground-fact predicate we will NOT
    % inline because it exceeds the cap — it falls through to T4 below, but the
    % right fix is an external fact source.
    rust_maybe_warn_oversized_facts(Module:Pred/Arity, Options),
    (   % D43 store-backed P/2 fact source: declared via rust_wam_fact_sources.
        % Compile to a two-instruction body [call_foreign, proceed] (like the
        % Go lane's call_fact_stream) so callers reach it by label exactly like
        % any other predicate. The seek source itself is registered in
        % setup_foreign_predicates. Checked first so a `:- dynamic` store
        % predicate never falls through to the fact-table / dynamic paths.
        rust_wam_fact_source_spec(Pred, Arity, Options, _Spec)
    ->  rust_fact_stream_wam_text(Pred, Arity, WamText),
        format(user_error, '  ~w/~w: store-backed fact source (seek)~n', [Pred, Arity]),
        Entry = classified(Module, Pred, Arity, wam, WamText)
    ;   % T9 fact-table inline: an all-ground-facts predicate whose row count is
        % in the inline window [t9_min_rows, t9_max_rows] compiles to a static
        % row table + first-arg hash index + choice-point enumeration, instead of
        % T4 instruction sequences. Default in-range (faster compile + correct vs
        % T4); opt out with fact_table_inline(false). Checked first so it wins.
        \+ option(fact_table_inline(false), Options),
        rust_fact_table_classify(Module:Pred/Arity, Options, FInfo),
        catch(emit_fact_table_rust(Pred/Arity, FInfo, Options, FactCode), _, fail)
    ->  format(user_error, '  ~w/~w: fact table (T9)~n', [Pred, Arity]),
        Entry = classified(Module, Pred, Arity, fact_table, FactCode)
    ;   % Check for auto-detectable FFI kernel FIRST (unless suppressed)
        \+ option(no_kernels(true), Options),
        \+ rust_runtime_parser_support_module(Module),
        functor(KHead, Pred, Arity),
        findall(KHead-KBody, Module:clause(KHead, KBody), KClauses),
        KClauses \= [],
        detect_recursive_kernel(Pred, Arity, KClauses, Kernel0)
    ->  rust_maybe_upgrade_kernel(Options, Kernel0, Kernel),
        format(user_error, '  ~w/~w: ffi kernel (~w)~n', [Pred, Arity, Kernel]),
        % Besides the CallForeign dispatch route, emit a public Rust wrapper
        % function (bare predicate name) so library consumers can call the
        % kernel directly: `use crate::pred; pred(&mut vm, args...)`.
        % Without this, ffi_kernel predicates had no callable symbol at all.
        (   Kernel = recursive_kernel(bidirectional_ancestor, _, _)
        ->  % Upgraded kernel: the public interface widens to 5 args
            % (Cat, Root, TotalHops, ParentHops, ChildHops), so the
            % legacy 4-ary spec wrapper does not apply.
            rust_bidirectional_wrapper_code(Pred, Kernel, WrapperCode),
            Entry = classified(Module, Pred, Arity, ffi_kernel,
                               kernel_with_wrapper(Kernel, WrapperCode))
        ;   Kernel = recursive_kernel(category_ancestor_boundary, _, _)
        ->  % Upgraded boundary kernel: the public interface narrows to 3 args
            % (Cat, Root, Result) — one deterministic aggregate/distribution.
            rust_boundary_wrapper_code(Pred, Kernel, WrapperCode),
            Entry = classified(Module, Pred, Arity, ffi_kernel,
                               kernel_with_wrapper(Kernel, WrapperCode))
        ;   catch(rust_target:rust_foreign_lowering_spec(Pred, Arity, KClauses,
                                                          ForeignSpec),
                  _, fail),
            catch(compile_wam_predicate_to_rust(Pred/Arity, '',
                      [foreign_lowering(ForeignSpec)|Options], WrapperCode),
                  _, fail)
        ->  Entry = classified(Module, Pred, Arity, ffi_kernel,
                               kernel_with_wrapper(Kernel, WrapperCode))
        ;   Entry = classified(Module, Pred, Arity, ffi_kernel, Kernel)
        )
    ;   % Try native Rust lowering (disable WAM fallback inside rust_target
        % so we can distinguish truly-native from WAM-needing predicates).
        % Decline native for backtracking control constructs (\+, ->, ;,
        % once, forall, cut): the native emitter mis-lowers them (see
        % rust_pred_has_control_constructs/1), so route them to the
        % lowered/WAM path which models choicepoints correctly.
        \+ rust_pred_has_control_constructs(Module:Pred/Arity),
        catch(
            rust_target:compile_predicate_to_rust(Module:Pred/Arity,
                [include_main(false), wam_fallback(false)|Options], PredCode),
            _, fail)
    ->  format(user_error, '  ~w/~w: native lowering~n', [Pred, Arity]),
        Entry = classified(Module, Pred, Arity, native, PredCode)
    ;   % Fall back to WAM compilation
        option(wam_fallback(WamFB), Options, true),
        WamFB \== false,
        % M144: emit if-then-else with get_level Yn / cut Yn rather than
        % the legacy cut_ite. The naive single-CP cut_ite mis-commits
        % when the condition pushes inner choice points; get_level/cut
        % snapshots and restores the CP depth exactly (same change the
        % LLVM target made in M17). The Rust runtime now implements
        % both instructions.
        ( memberchk(ite_use_y_level(_), Options)
        -> WamOptions0 = Options
        ;  WamOptions0 = [ite_use_y_level(true)|Options]
        ),
        % Inline bagof/3 and setof/3 into begin_aggregate/end_aggregate the
        % same way findall/3 already is (the JS target has always compiled
        % with this on). Without it they reached the backend as
        % `execute bagof/3` -- a name with no label and no runtime builtin,
        % i.e. an unconditional failure. The aggregate frame implements the
        % witness-free semantics (fail on empty; setof sorts and dedups);
        % a non-empty ISO witness list refuses to compile, loudly.
        ( memberchk(inline_bagof_setof(_), WamOptions0)
        -> WamOptions1 = WamOptions0
        ;  WamOptions1 = [inline_bagof_setof(true)|WamOptions0]
        ),
        % Inside a branch or an aggregate such groups stay a call: the cell
        % engine runs bagof/3 and setof/3 as goals.
        % Both engines run aggregate_all/3 and findall/3 as goals too, with any
        % goal and template.
        WamOptions = [inline_inner_groups(false),
                      called_aggregates([aggregate_all, findall, bagof, setof])|WamOptions1],
        wam_target:compile_predicate_to_wam(Module:Pred/Arity, WamOptions, WamCode0),
        % R-1c: initialise, before the guard, every permanent variable first
        % seen inside an if-then-else/disjunction and read after it (Rust
        % only; the shared compiler is unchanged). Feeds both the shared
        % instruction table and the lowered emitter.
        rust_ite_init_permanent_vars(WamCode0, WamCode1),
        % D160: refuse a predicate whose registers fit neither machine.
        rust_wam_fit_registers(Pred/Arity, WamCode1, WamCode),
        (   option(foreign_lowering(ForeignSpec), Options),
            rust_foreign_spec(Pred/Arity, ForeignSpec, _, _)
        ->  % Foreign-lowered: compile individually (not shared WAM)
            compile_wam_predicate_to_rust(Pred/Arity, WamCode, Options, PredCode),
            format(user_error, '  ~w/~w: WAM fallback (foreign)~n', [Pred, Arity]),
            Entry = classified(Module, Pred, Arity, wam_foreign, PredCode)
        ;   % F11 self-tail-recursion -> native loop. Reachable in EVERY emit
            % mode (a small, safe, first-solution bank), gated by
            % f11_tail_loop (default on). Two gates beyond the WAM shape check:
            % the clause heads must be mutually exclusive (determinism carrier,
            % so committing to the loop's first solution drops no answer), and
            % the usual decline-if-unsure fallback applies. See Stage 1 of
            % docs/proposals/WAM_RUST_LOWERED_TIER_THROUGHPUT_PLAN.md.
            rust_f11_enabled(Options),
            wam_rust_lowerable(Pred/Arity, WamCode, tail_loop),
            rust_pred_heads_exclusive(Module, Pred, Arity)
        ->  lower_predicate_to_rust(Pred/Arity, WamCode, Options, RustLines),
            atomic_list_concat(RustLines, '\n', PredCode),
            format(user_error, '  ~w/~w: lowered (tail_loop F11)~n', [Pred, Arity]),
            Entry = classified(Module, Pred, Arity, lowered, lowered_code(PredCode, WamCode, tail_loop))
        ;   % Try lowered emitter when emit_mode(functions)
            option(emit_mode(functions), Options),
            wam_rust_lowerable(Pred/Arity, WamCode, Reason)
        ->  lower_predicate_to_rust(Pred/Arity, WamCode, Options, RustLines),
            atomic_list_concat(RustLines, '\n', PredCode),
            format(user_error, '  ~w/~w: lowered (~w)~n', [Pred, Arity, Reason]),
            Entry = classified(Module, Pred, Arity, lowered, lowered_code(PredCode, WamCode, Reason))
        ;   % Standard WAM fallback: will use shared table
            format(user_error, '  ~w/~w: WAM fallback~n', [Pred, Arity]),
            Entry = classified(Module, Pred, Arity, wam, WamCode)
        )
    ;   % Neither worked — emit a stub
        format(string(PredCode),
            '// ~w/~w: compilation failed (neither native nor WAM)', [Pred, Arity]),
        Entry = classified(Module, Pred, Arity, failed, PredCode)
    ),
    classify_predicates(Rest, Options, RestEntries).

%% rust_ite_init_permanent_vars(+WamCode0, -WamCode) is det.
%  R-1c (docs/proposals/wam_rust_heap_cell_rewrite_design.md §12.1, §6.2 item 3,
%  §6.6). After an if-then-else the shared compiler continues with the Then
%  branch's variable map (`compile_if_then_else/7`: `Vf = V2`; disjunctions:
%  `Vf = V1`). So a permanent variable whose FIRST occurrence is inside the
%  construct is written by a first-occurrence instruction on one path only:
%
%    p(A,R) :- ( q(A,X) -> true ; true ), r(X,R).
%      get_level Y4 / try_me_else L_ite_else_1 / put_value Y1,A1 /
%      put_variable Y2,A2 / call q/2 / ... / L_ite_cont_1: put_value Y2,A1
%
%  When q fails, backtracking to the guard restores the environment snapshot,
%  so the else path reaches `put_value Y2` with Y2 absent and fails (SWI:
%  X stays unbound and r/2 runs). A variable first seen in the ELSE branch is
%  the mirror case: the read after the construct is compiled as another
%  first occurrence and replaces the else branch's binding with a fresh
%  variable.
%
%  The Rust target therefore rewrites each clause's WAM text. A construct is
%  `try_me_else L_ite_else_N ... L_ite_else_N: ... L_ite_cont_N:` (an ITE or
%  a disjunction). Its SCOPE is the code its guard dominates: from the guard
%  to the end of the branch of the enclosing construct that contains it (the
%  enclosing `L_ite_else_M:` label when it sits in a Then/left branch, the
%  enclosing `L_ite_cont_M:` when it sits in an Else/right branch), or to the
%  end of the clause at top level. For every Yn whose first occurrence lies
%  strictly inside a construct and which occurs again after that construct
%  but within its scope, it inserts the self-init `put_variable Yn, Yn` (the
%  form the shared compiler already uses for aggregate result variables)
%  before the outermost such construct's guard (before its `get_level`, when
%  there is one), and turns every first-occurrence instruction for Yn
%  (get/put/unify/set _variable) inside that scope into its _value form.
%  Occurrences outside the scope (in a sibling branch of an enclosing
%  construct) are on paths the guard does not dominate and stay as they are.
%  Yn then holds a fresh variable on every path through the guard, the CP
%  snapshot taken at the guard includes it, and the lowered tier, which reads
%  the same text, behaves the same way. Barrier registers (get_level / cut
%  operands) are never candidates. Clauses are delimited by any label that is
%  not an `L_ite_` label; Y numbering is per clause.
rust_ite_init_permanent_vars(WamCode0, WamCode) :-
    atom_string(WamCode0, Str),
    split_string(Str, "\n", "", Lines0),
    (   \+ ( member(L, Lines0), sub_string(L, _, _, _, "L_ite_else_") )
    ->  WamCode = WamCode0
    ;   rust_r1c_segments(Lines0, [], Segs),
        maplist(rust_r1c_segment, Segs, Segs1),
        append(Segs1, Lines),
        atomic_list_concat(Lines, '\n', WamCode)
    ).

rust_r1c_segments([], Cur, [Seg]) :- reverse(Cur, Seg).
rust_r1c_segments([L|Ls], Cur, Segs) :-
    (   Cur \== [], rust_r1c_clause_label(L)
    ->  reverse(Cur, Seg),
        Segs = [Seg|Rest],
        rust_r1c_segments(Ls, [L], Rest)
    ;   rust_r1c_segments(Ls, [L|Cur], Segs)
    ).

rust_r1c_clause_label(L) :-
    split_string(L, "", " \t", [T]),
    sub_string(T, _, 1, 0, ":"),
    \+ sub_string(T, 0, _, _, "L_ite_").

rust_r1c_tokens(L, Toks) :-
    split_string(L, " ,\t", " ,\t", Parts),
    exclude(==(""), Parts, Toks).

%  Y operands of a line; ITE barrier registers are not variables.
rust_r1c_line_ys(L, Ys) :-
    rust_r1c_tokens(L, Toks),
    (   Toks = [Op|Args], \+ memberchk(Op, ["get_level", "cut"])
    ->  include(rust_r1c_is_y, Args, Ys)
    ;   Ys = []
    ).

rust_r1c_is_y(T) :-
    string_concat("Y", N, T),
    N \== "",
    string_codes(N, Cs),
    forall(member(C, Cs), code_type(C, digit)).

rust_r1c_segment(Lines, Lines1) :-
    length(Lines, N),
    (   N =:= 0 -> Idxs = [] ; numlist(1, N, Idxs) ),
    pairs_keys_values(IL, Idxs, Lines),
    rust_r1c_regions(IL, Regions),
    (   Regions == []
    ->  Lines1 = Lines
    ;   findall(Y, ( member(_-L, IL), rust_r1c_line_ys(L, Ys), member(Y, Ys) ), Ys0),
        sort(Ys0, AllYs),
        findall(init(Guard, Y, ScopeEnd),
                ( member(Y, AllYs),
                  rust_r1c_first_occ(IL, Y, F),
                  findall(G-SE, ( member(R, Regions), R = r(G, S, _, E),
                                  S < F, F < E,
                                  rust_r1c_scope_end(R, Regions, N, SE),
                                  rust_r1c_occurs_between(IL, Y, E, SE) ),
                          GEs),
                  GEs \== [],
                  msort(GEs, [Guard-ScopeEnd|_])   % outermost: earliest guard
                ),
                Inits0),
        msort(Inits0, Inits),
        (   Inits == []
        ->  Lines1 = Lines
        ;   rust_r1c_rewrite(IL, Inits, Lines1)
        )
    ).

%  r(GuardIdx, TryIdx, ElseLabelIdx, ContIdx) for every `try_me_else
%  L_ite_else_N` with its `L_ite_else_N:` and `L_ite_cont_N:` labels in the
%  same clause.
rust_r1c_regions(IL, Regions) :-
    findall(r(G, I, K, J),
            ( member(I-L, IL),
              rust_r1c_tokens(L, ["try_me_else", Label]),
              sub_string(Label, 0, 11, _, "L_ite_else_"),
              sub_string(Label, 11, _, 0, Num),
              atomic_list_concat([Label, ":"], ElseAtom),
              atom_string(ElseAtom, ElseLine),
              member(K-LK, IL),
              split_string(LK, "", " \t", [ElseLine]),
              atomic_list_concat(["L_ite_cont_", Num, ":"], ContAtom),
              atom_string(ContAtom, ContLine),
              member(J-LJ, IL),
              split_string(LJ, "", " \t", [ContLine]),
              I0 is I - 1,
              (   member(I0-LG, IL), rust_r1c_tokens(LG, ["get_level", _])
              ->  G = I0
              ;   G = I
              ) ),
            Regions).

rust_r1c_first_occ(IL, Y, F) :-
    member(F-L, IL), rust_r1c_line_ys(L, Ys), memberchk(Y, Ys), !.

%  The last line a construct's guard dominates: the end of the enclosing
%  construct's branch that contains it, or the clause end (N) at top level.
rust_r1c_scope_end(r(_, I, _, J), Regions, N, End) :-
    findall(IP-r(IP, KP, JP),
            ( member(r(_, IP, KP, JP), Regions), IP < I, J < JP ),
            Parents),
    (   Parents == []
    ->  End = N
    ;   max_member(_-r(_, KP, JP), Parents),      % innermost: latest try
        (   I < KP -> End = KP ; End = JP )
    ).

rust_r1c_occurs_between(IL, Y, E, End) :-
    member(K-L, IL), K > E, K =< End,
    rust_r1c_line_ys(L, Ys), memberchk(Y, Ys), !.

rust_r1c_rewrite(IL, Inits, Lines) :-
    findall(Line,
            ( member(I-L, IL),
              (   member(init(I, Y, _), Inits),
                  format(string(Line), "    put_variable ~w, ~w", [Y, Y])
              ;   rust_r1c_convert(I, L, Inits, Line)
              ) ),
            Lines).

rust_r1c_convert(I, L, Inits, Line) :-
    rust_r1c_tokens(L, Toks),
    (   Toks = [Op, Y|_],
        rust_r1c_var_to_value(Op, Op1),
        member(init(G, Y, End), Inits), G < I, I =< End,
        sub_string(L, B, _, A, Op)
    ->  sub_string(L, 0, B, _, Pre),
        sub_string(L, _, A, 0, Post),
        atomic_list_concat([Pre, Op1, Post], LineA),
        atom_string(LineA, Line)
    ;   Line = L
    ).

rust_r1c_var_to_value("get_variable", "get_value").
rust_r1c_var_to_value("put_variable", "put_value").
rust_r1c_var_to_value("unify_variable", "unify_value").
rust_r1c_var_to_value("set_variable", "set_value").

% ---------------------------------------------------------------------------
% R0a (D135): arity-only register save at clause-entry choice points
% ---------------------------------------------------------------------------
%
% A clause-entry choice point (the `try_me_else L_<P>_<N>_2` that opens a
% multi-clause predicate's clause chain) used to save every dirty A/X
% register, like every other choice point. On a retry it now restores only
% A1..AN; restore_ax_regs still clears every other dirty slot, so an unsaved
% temporary reads as Uninit, as before.
%
% Why that is enough, and what this check verifies. After a retry the
% machine runs clause k of P and then returns to the continuation the choice
% point saved. A register outside A1..AN differs from the full save only if
% something reads it before writing it, either
%
%   (a) clause k itself: by the WAM convention a clause reads only its
%       argument registers before it writes a temporary; or
%   (b) the continuation of a call that (transitively) entered P: by the WAM
%       convention no A/X register is live across a call.
%
% Rust code that runs a goal in a nested run() (call/N, catch/3, the \+
% builtin, maplist, predsort, the dynamic-clause solver, lowered
% call/execute, lowered_dispatch) reads its own Rust locals afterwards, or
% restores a full save_regs snapshot it took itself, so its continuation is
% the compiled code after the `call`/`builtin_call` that started it: case
% (b). Four builtins do read an argument register after their goals ran:
% include/3, exclude/3 and partition/4 read A3 (and A4), foldl/4,5 read A4
% (A5). They can also be reached through call/N with a goal built at run
% time, which no static check sees, so they run their goals with
% `clause_cp_full_save` set and every clause choice point pushed meanwhile
% keeps the full save (call_goal_once_full_save). The benchmark main.rs reads
% A1 back after running dimension_n/1 and sets the flag the same way.
%
% The shared compiler does not keep the convention everywhere. Its
% permanent-variable rule exposes the goals inside a first-position
% ITE/disjunction/aggregate but not inside forall/2, \+/1 or once/1, so in
% `p(A, B) :- forall(q(A), s(B)).` B stays in X2 and is read after
% `call q/1`; and a count/constant aggregate collects its A1 placeholder
% after the inner goal. In the lowered tier an ITE whose condition calls a
% predicate restores the else branch's registers through the trail, not a
% guard choice point, so the else branch's registers are live across that
% call too. So the generator checks the convention instead of assuming it: a
% liveness pass over every shared-table predicate's WAM (interpreted and
% lowered), and the arity-only form is emitted only if
%
%   (a') at every retry label L_<P>_<N>_k (k >= 2), and at the predicate's
%        entry, only A1..AN are live, and
%   (b') after every instruction that can run predicate code (call,
%        builtin_call, call_foreign) no A/X register is live; in a lowered
%        predicate a call inside an ITE condition also counts the else
%        branch's live registers.
%
% The decision is per program: one violation anywhere keeps the full save for
% every clause choice point (it is printed). An instruction the pass does not
% model also keeps the full save. ITE guards, aggregate frames, builtin/redo,
% fact-table, foreign and dynamic choice points, lo_clause_snapshot and the
% other lowered snapshots never use the arity-only form.
% clause_cp_arity_save(false) turns it off.

%% rust_r0a_instr_options(+Classified, +Rewrites, +Options, -InstrOpts) is det.
rust_r0a_instr_options(_, _, Options, []) :-
    option(clause_cp_arity_save(false), Options),
    !.
% Testing and measurement only: arity-only clause choice points WITHOUT the
% check. Unsound for the shapes described above
% (tests/test_wam_rust_r0a_clause_cps.pl shows each of them failing).
rust_r0a_instr_options(_, _, Options, ['$r0a_clause_cp_args']) :-
    option(clause_cp_arity_save(unchecked), Options),
    !,
    format(user_error,
           '  R0a: clause_cp_arity_save(unchecked): arity-only clause choice points without the liveness check~n',
           []).
rust_r0a_instr_options(Classified, Rewrites, _, InstrOpts) :-
    findall(r0a_pred(Pred/Arity, Lines, Kind),
            ( member(C, Classified),
              rust_r0a_classified_wam(C, Pred, Arity, WamCode, Kind),
              atom_string(WamCode, WamStr),
              split_string(WamStr, "\n", "", Lines0),
              rust_rewrite_embedded_aggregate(Lines0, Pred/Arity, Rewrites, Lines) ),
            Preds),
    (   rust_r0a_program_unsafe(Preds, Why)
    ->  format(user_error,
               '  R0a: clause choice points keep the full register save: ~q~n', [Why]),
        InstrOpts = []
    ;   InstrOpts = ['$r0a_clause_cp_args']
    ).

rust_r0a_classified_wam(classified(_, P, A, wam, W), P, A, W, interpreted).
rust_r0a_classified_wam(classified(_, P, A, lowered, lowered_code(_, W, _)), P, A, W, lowered).

%% rust_r0a_program_unsafe(+Preds, -Why) is semidet.
%  True (with the first reason found) when some predicate breaks (a') or (b').
rust_r0a_program_unsafe(Preds, Why) :-
    member(r0a_pred(PI, Lines, Kind), Preds),
    catch(rust_r0a_pred_unsafe(PI, Lines, Kind, Why),
          E,
          (   E = r0a_unmodelled(Why0)
          ->  Why = Why0
          ;   Why = analysis_error(PI, E)
          )),
    !.

%% rust_r0a_pred_unsafe(+PI, +Lines, +Kind, -Why) is semidet.
rust_r0a_pred_unsafe(PI, Lines, Kind, Why) :-
    rust_r0a_parse(Lines, PI, Instrs, Opens, Labels),
    length(Instrs, N),
    N > 0,
    InstrT =.. [i|Instrs],
    numlist(1, N, Idxs),
    maplist(rust_r0a_effect(PI, InstrT, N, Labels), Idxs, Effs),
    EffT =.. [e|Effs],
    rust_r0a_liveness(EffT, N, Live),
    (   rust_r0a_entry_violation(PI, Labels, Live, Why)
    ->  true
    ;   OpenT =.. [o|Opens],
        rust_r0a_call_violation(PI, Kind, EffT, OpenT, Labels, Live, N, Why)
    ).

%% rust_r0a_parse(+Lines, +PI, -Instrs, -Opens, -Labels)
%  Instrs: the token lists of the instruction lines, in order (index = PC
%  offset + 1, as wam_lines_to_rust/6 numbers them). Opens: for each
%  instruction, the ITE/disjunction else labels whose condition region it is
%  in. Labels: an assoc from label name to the index of the next instruction.
rust_r0a_parse(Lines, PI, Instrs, Opens, Labels) :-
    empty_assoc(L0),
    rust_r0a_parse(Lines, PI, 1, [], Instrs, Opens, L0, Labels).

rust_r0a_parse([], _, _, _, [], [], L, L).
rust_r0a_parse([Line|Rest], PI, I, Open, Instrs, Opens, L0, L) :-
    wam_tokenize_line(Line, Parts0),
    maplist(clean_comma, Parts0, Parts1),
    exclude(==(""), Parts1, Parts),
    (   Parts == []
    ->  rust_r0a_parse(Rest, PI, I, Open, Instrs, Opens, L0, L)
    ;   Parts = [First|_],
        sub_string(First, _, 1, 0, ":")
    ->  sub_string(First, 0, _, 1, Name),
        put_assoc(Name, L0, I, L1),
        exclude(==(Name), Open, Open1),
        rust_r0a_parse(Rest, PI, I, Open1, Instrs, Opens, L1, L)
    ;   Instrs = [Parts|Instrs1],
        Opens = [Open|Opens1],
        (   Parts = ["try_me_else", Else],
            sub_string(Else, 0, _, _, "L_ite_else_")
        ->  Open1 = [Else|Open]
        ;   Open1 = Open
        ),
        I1 is I + 1,
        rust_r0a_parse(Rest, PI, I1, Open1, Instrs1, Opens1, L0, L)
    ).

%% rust_r0a_effect(+PI, +InstrT, +N, +Labels, +I, -Effect)
%  Effect = e(Uses, Defs, Succs, Kind): the A/X registers instruction I reads
%  and writes (ordsets), its successor indices, and Kind = runs(Op) for an
%  instruction that can run predicate code, plain otherwise. An unmodelled
%  instruction throws r0a_unmodelled/1.
rust_r0a_effect(PI, InstrT, N, Labels, I, e(Uses, Defs, Succs, Kind)) :-
    arg(I, InstrT, [Op|Args]),
    Next is I + 1,
    (   rust_r0a_op(Op, Args, PI, InstrT, N, Labels, I, U0, D0, S0, Kind)
    ->  true
    ;   throw(r0a_unmodelled(unmodelled_instruction(PI, I, [Op|Args])))
    ),
    include(rust_r0a_ax_reg, U0, U1), sort(U1, Uses),
    include(rust_r0a_ax_reg, D0, D1), sort(D1, Defs),
    maplist(rust_r0a_succ_index(Next), S0, S1),
    include(rust_r0a_within(N), S1, Succs).

rust_r0a_within(N, S) :- S =< N.

rust_r0a_succ_index(Next, next, Next) :- !.
rust_r0a_succ_index(_, S, S).

rust_r0a_ax_reg(R) :-
    string(R),
    string_codes(R, [C|Ds]),
    memberchk(C, [0'A, 0'X]),
    Ds \== [],
    forall(member(D, Ds), code_type(D, digit)).

%% rust_r0a_op(+Op, +Args, +PI, +InstrT, +N, +Labels, +I, -Uses, -Defs, -Succs, -Kind)
rust_r0a_op("get_variable", [R, A], _, _, _, _, _, [A], [R], [next], plain).
rust_r0a_op("get_value", [R, A], _, _, _, _, _, [R, A], [], [next], plain).
rust_r0a_op("get_constant", [_, A], _, _, _, _, _, [A], [], [next], plain).
rust_r0a_op("get_structure", [_, A], _, _, _, _, _, [A], [], [next], plain).
rust_r0a_op("get_list", [A], _, _, _, _, _, [A], [], [next], plain).
rust_r0a_op("unify_variable", [R], _, _, _, _, _, [], [R], [next], plain).
rust_r0a_op("unify_value", [R], _, _, _, _, _, [R], [], [next], plain).
rust_r0a_op("unify_constant", [_], _, _, _, _, _, [], [], [next], plain).
rust_r0a_op("put_variable", [R, A], _, _, _, _, _, [], [R, A], [next], plain).
rust_r0a_op("put_value", [R, A], _, _, _, _, _, [R], [A], [next], plain).
rust_r0a_op("put_constant", [_, A], _, _, _, _, _, [], [A], [next], plain).
rust_r0a_op("put_structure", [_, A], _, _, _, _, _, [], [A], [next], plain).
rust_r0a_op("put_list", [A], _, _, _, _, _, [], [A], [next], plain).
rust_r0a_op("set_variable", [R], _, _, _, _, _, [], [R], [next], plain).
rust_r0a_op("set_value", [R], _, _, _, _, _, [R], [], [next], plain).
rust_r0a_op("set_constant", [_], _, _, _, _, _, [], [], [next], plain).
rust_r0a_op("allocate", [], _, _, _, _, _, [], [], [next], plain).
rust_r0a_op("deallocate", [], _, _, _, _, _, [], [], [next], plain).
rust_r0a_op("trust_me", [], _, _, _, _, _, [], [], [next], plain).
rust_r0a_op("trust", [_], _, _, _, _, _, [], [], [next], plain).
rust_r0a_op("cut_ite", [], _, _, _, _, _, [], [], [next], plain).
rust_r0a_op("get_level", [_], _, _, _, _, _, [], [], [next], plain).
rust_r0a_op("cut", [_], _, _, _, _, _, [], [], [next], plain).
rust_r0a_op("proceed", [], _, _, _, _, _, [], [], [], plain).
rust_r0a_op("jump", [L], PI, _, _, Labels, _, [], [], [S], plain) :-
    rust_r0a_label(PI, Labels, L, S).
rust_r0a_op(Op, [L], PI, _, _, Labels, _, [], [], [next, S], plain) :-
    memberchk(Op, ["try_me_else", "retry_me_else", "try", "retry"]),
    rust_r0a_label(PI, Labels, L, S).
rust_r0a_op("call", [P, NS], _, _, _, _, _, Uses, [], [next], runs("call")) :-
    rust_r0a_arg_regs(P, NS, Uses).
rust_r0a_op("call_foreign", [P, NS], _, _, _, _, _, Uses, [], [next], runs("call_foreign")) :-
    rust_r0a_arg_regs(P, NS, Uses).
rust_r0a_op("builtin_call", [P, NS], _, _, _, _, _, Uses, [], Succs, Kind) :-
    rust_r0a_arg_regs(P, NS, Uses),
    (   P == "fail/0"
    ->  Succs = [], Kind = plain
    ;   Succs = [next], Kind = runs("builtin_call")
    ).
rust_r0a_op("execute", [P], _, _, _, _, _, Uses, [], [], plain) :-
    rust_r0a_arg_regs(P, "", Uses).
% begin_aggregate only records the register names. The code after
% end_aggregate is reached only by finalisation, which backtracks into the
% aggregate frame (a full-save choice point pushed by begin_aggregate) and
% then reads the result register: so that code, and the result register's
% value at begin_aggregate, are successors/uses of begin_aggregate, not of
% end_aggregate. The value register is read by end_aggregate.
rust_r0a_op("begin_aggregate", [_, _, R|W], PI, InstrT, N, _, I, [R|W], [], [next, After], plain) :-
    I1 is I + 1,
    (   rust_r0a_matching_end(InstrT, N, I1, 0, End)
    ->  After is End + 1
    ;   throw(r0a_unmodelled(unmatched_begin_aggregate(PI, I)))
    ).
rust_r0a_op("end_aggregate", [V], _, _, _, _, _, [V], [], [], plain).
% par_aggregate runs its helpers on clones of the machine.
rust_r0a_op("par_aggregate", [_, _, _, R|In], _, _, _, _, _, [R|In], [], [next], plain).
% Indexing (switch_on_constant, _fallthrough, _structure, _term and their
% second-argument _a2 forms): reads A1 (A2), jumps to any label it names or
% falls through.
rust_r0a_op(Op, Entries, PI, _, _, Labels, _, [A], [], [next|Targets], plain) :-
    sub_string(Op, 0, _, _, "switch_on_"),
    (   sub_string(Op, _, _, 0, "_a2") -> A = "A2" ; A = "A1" ),
    foldl(rust_r0a_switch_target(PI, Labels), Entries, [], Targets).

rust_r0a_switch_target(PI, Labels, Entry, Acc, Targets) :-
    split_string(Entry, ":", "", Pieces),
    (   Pieces = [_, _|_]
    ->  last(Pieces, Target),
        (   Target == "default"
        ->  Targets = Acc
        ;   rust_r0a_label(PI, Labels, Target, S),
            Targets = [S|Acc]
        )
    ;   get_assoc(Entry, Labels, S)
    ->  Targets = [S|Acc]
    ;   Targets = Acc
    ).

rust_r0a_label(PI, Labels, L, S) :-
    (   get_assoc(L, Labels, S)
    ->  true
    ;   throw(r0a_unmodelled(unknown_label(PI, L)))
    ).

rust_r0a_matching_end(InstrT, N, I, Depth, End) :-
    I =< N,
    arg(I, InstrT, [Op|_]),
    I1 is I + 1,
    (   Op == "end_aggregate"
    ->  (   Depth =:= 0
        ->  End = I
        ;   D1 is Depth - 1,
            rust_r0a_matching_end(InstrT, N, I1, D1, End)
        )
    ;   Op == "begin_aggregate"
    ->  D1 is Depth + 1,
        rust_r0a_matching_end(InstrT, N, I1, D1, End)
    ;   rust_r0a_matching_end(InstrT, N, I1, Depth, End)
    ).

%% rust_r0a_arg_regs(+PredText, +ArityText, -Regs)
%  A1..An for a call of P/n (n from ArityText, else from the P/n spelling).
rust_r0a_arg_regs(P, NS, Regs) :-
    (   number_string(N, NS)
    ->  true
    ;   sub_string(P, B, 1, _, "/"),
        \+ ( sub_string(P, B1, 1, _, "/"), B1 > B ),
        B2 is B + 1,
        sub_string(P, B2, _, 0, AS),
        number_string(N, AS)
    ->  true
    ;   throw(r0a_unmodelled(unknown_arity(P)))
    ),
    rust_r0a_a_regs(N, Regs).

%% rust_r0a_a_regs(+N, -Regs): the ordset {A1..AN}.
rust_r0a_a_regs(N, Regs) :-
    findall(R, ( between(1, N, K), format(string(R), "A~w", [K]) ), Regs0),
    sort(Regs0, Regs).

%% rust_r0a_liveness(+EffT, +N, -Live)
%  Backward liveness of A/X registers to a fixpoint. Live is a term whose
%  argument I is the ordset live on entry to instruction I.
rust_r0a_liveness(EffT, N, Live) :-
    length(Empty, N),
    maplist(=([]), Empty),
    Live =.. [live|Empty],
    rust_r0a_fix(EffT, N, Live).

rust_r0a_fix(EffT, N, Live) :-
    rust_r0a_pass(N, EffT, Live, false, Changed),
    (   Changed == true
    ->  rust_r0a_fix(EffT, N, Live)
    ;   true
    ).

rust_r0a_pass(0, _, _, C, C) :- !.
rust_r0a_pass(I, EffT, Live, C0, C) :-
    arg(I, EffT, e(Uses, Defs, Succs, _)),
    foldl(rust_r0a_union_live(Live), Succs, [], Out),
    ord_subtract(Out, Defs, Out1),
    ord_union(Out1, Uses, In),
    arg(I, Live, Old),
    (   In == Old
    ->  C1 = C0
    ;   setarg(I, Live, In),
        C1 = true
    ),
    I1 is I - 1,
    rust_r0a_pass(I1, EffT, Live, C1, C).

rust_r0a_union_live(Live, S, Acc, Out) :-
    arg(S, Live, L),
    ord_union(Acc, L, Out).

%% (a'): only A1..AN live where a retry resumes (L_<P>_<N>_k, k >= 2).
%  The predicate's entry (instruction 1) is checked too: a call's uses are
%  modelled as A1..An, which holds only if no callee reads more.
rust_r0a_entry_violation(Pred/Arity, Labels, Live, clause_entry_reads(Pred/Arity, Label, Extra)) :-
    rust_r0a_a_regs(Arity, As),
    (   Label = entry, I = 1
    ;   rust_r0a_retry_label(Pred, Arity, Labels, 2, Label, I)
    ),
    arg(I, Live, L),
    ord_subtract(L, As, Extra),
    Extra \== [],
    !.

%  The retry labels L_<P>_<N>_2, L_<P>_<N>_3, ... present in the predicate.
rust_r0a_retry_label(Pred, Arity, Labels, K, Label, I) :-
    format(string(L0), "L_~w_~w_~w", [Pred, Arity, K]),
    get_assoc(L0, Labels, I0),
    (   Label = L0, I = I0
    ;   K1 is K + 1,
        rust_r0a_retry_label(Pred, Arity, Labels, K1, Label, I)
    ).

%% (b'): nothing A/X live after an instruction that can run predicate code.
rust_r0a_call_violation(PI, Kind, EffT, OpenT, Labels, Live, N,
                        live_across_call(PI, I, Op, Regs)) :-
    between(1, N, I),
    arg(I, EffT, e(_, _, Succs, runs(Op))),
    findall(L, ( member(S, Succs), arg(S, Live, L) ), Ls0),
    (   Kind == lowered
    ->  arg(I, OpenT, Open),
        findall(L, ( member(E, Open), get_assoc(E, Labels, S), arg(S, Live, L) ), Ls1)
    ;   Ls1 = []
    ),
    append(Ls0, Ls1, Ls),
    ord_union(Ls, Regs),
    Regs \== [],
    !.

%% collect_wam_entries(+Classified, +StartPC, +Rewrites, +InstrOpts,
%%                     -WamEntries, -AllInstrParts, -AllLabelParts)
%  Iterates over classified predicates, collecting WAM code with cumulative PCs.
%  WamEntries is a list of wam_entry(Pred, Arity, StartPC) terms. InstrOpts are
%  the program-wide instruction options (R0a: see rust_r0a_instr_options/4).
%  R1: a first pass numbers every label of the shared table (the same numbering
%  the `labels.insert` lines get), and the emitting pass receives that table
%  as '$rust_labels'(Assoc) so branch targets are emitted as PCs.
collect_wam_entries(Classified, PC0, Rewrites, InstrOpts0, Entries, Instrs, Labels) :-
    rust_wam_groups(Classified, PC0, Rewrites, Groups),
    findall(g(Lines, PC), member(wg(_, _, PC, Lines), Groups), LGroups),
    empty_assoc(A0),
    rust_wam_label_assoc(LGroups, A0, Assoc),
    InstrOpts = ['$rust_labels'(Assoc)|InstrOpts0],
    rust_emit_wam_groups(Groups, InstrOpts, Entries, Instrs, Labels).

%% rust_wam_groups(+Classified, +PC, +Rewrites, -Groups)
%  wg(Pred, Arity, StartPC, Lines) for each predicate of the shared table.
rust_wam_groups([], _, _, []).
rust_wam_groups([C|Rest], PC, Rewrites, [wg(Pred, Arity, PC, Lines)|Groups]) :-
    rust_shared_wam_code(C, Pred, Arity, WamCode),
    !,
    atom_string(WamCode, WamStr),
    split_string(WamStr, "\n", "", Lines0),
    rust_rewrite_embedded_aggregate(Lines0, Pred/Arity, Rewrites, Lines),
    rust_wam_instr_count(Lines, 0, Count),
    NextPC is PC + Count,
    rust_wam_groups(Rest, NextPC, Rewrites, Groups).
rust_wam_groups([_|Rest], PC, Rewrites, Groups) :-
    rust_wam_groups(Rest, PC, Rewrites, Groups).

rust_shared_wam_code(classified(_, Pred, Arity, wam, WamCode), Pred, Arity, WamCode).
rust_shared_wam_code(classified(_, Pred, Arity, lowered, lowered_code(_, WamCode, _)), Pred, Arity, WamCode).

%  The number of instruction lines (what wam_lines_to_rust/6 emits one vec!
%  entry for): non-empty lines whose first token is not a `label:`.
rust_wam_instr_count([], N, N).
rust_wam_instr_count([Line|Rest], N0, N) :-
    wam_tokenize_line(Line, Parts),
    (   Parts == []
    ->  N1 = N0
    ;   Parts = [First|_], sub_string(First, _, 1, 0, ":")
    ->  N1 = N0
    ;   N1 is N0 + 1
    ),
    rust_wam_instr_count(Rest, N1, N).

rust_emit_wam_groups([], _, [], [], []).
rust_emit_wam_groups([wg(Pred, Arity, PC, Lines)|Gs], InstrOpts,
                     [wam_entry(Pred, Arity, PC)|Entries], AllInstrs, AllLabels) :-
    wam_lines_to_rust(Lines, PC, Pred/Arity, InstrOpts, InstrParts, LabelParts),
    rust_emit_wam_groups(Gs, InstrOpts, Entries, RestInstrs, RestLabels),
    append(InstrParts, RestInstrs, AllInstrs),
    append(LabelParts, RestLabels, AllLabels).

%% generate_predicate_codes(+Classified, +WamEntries, +Options, -PredCodes)
%  Generates Rust code for each classified predicate. Options is threaded so the
%  shared-table WAM path can consult the T7 parallel-aggregate gate.
generate_predicate_codes([], _, _, []).
generate_predicate_codes([classified(_, Pred, Arity, ffi_kernel,
                                     kernel_with_wrapper(Kernel, WrapperCode))|Rest],
                         WamEntries, Options, [Code|RestCodes]) :-
    !,
    Kernel = recursive_kernel(Kind, _, _),
    format(string(Code),
        "// Strategy: ffi_kernel (~w)\n// ~w/~w dispatched via CallForeign → execute_foreign_predicate\n~w",
        [Kind, Pred, Arity, WrapperCode]),
    generate_predicate_codes(Rest, WamEntries, Options, RestCodes).
generate_predicate_codes([classified(_, Pred, Arity, ffi_kernel, Kernel)|Rest],
                         WamEntries, Options, [Code|RestCodes]) :-
    % FFI kernel — no WAM code needed; handled by setup_foreign_predicates
    % and execute_foreign_predicate at runtime via CallForeign dispatch.
    Kernel = recursive_kernel(Kind, _, _),
    format(string(Code),
        "// Strategy: ffi_kernel (~w)\n// ~w/~w dispatched via CallForeign → execute_foreign_predicate",
        [Kind, Pred, Arity]),
    generate_predicate_codes(Rest, WamEntries, Options, RestCodes).
generate_predicate_codes([classified(_, _Pred, _Arity, native, PredCode)|Rest],
                         WamEntries, Options, [Code|RestCodes]) :-
    format(string(Code), "// Strategy: native\n~w", [PredCode]),
    generate_predicate_codes(Rest, WamEntries, Options, RestCodes).
generate_predicate_codes([classified(_, _Pred, _Arity, fact_table, PredCode)|Rest],
                         WamEntries, Options, [Code|RestCodes]) :-
    format(string(Code), "// Strategy: fact_table (T9)\n~w", [PredCode]),
    generate_predicate_codes(Rest, WamEntries, Options, RestCodes).
generate_predicate_codes([classified(_, _Pred, _Arity, wam_foreign, PredCode)|Rest],
                         WamEntries, Options, [Code|RestCodes]) :-
    format(string(Code), "// Strategy: wam\n~w", [PredCode]),
    generate_predicate_codes(Rest, WamEntries, Options, RestCodes).
generate_predicate_codes([classified(_, _Pred, _Arity, lowered, lowered_code(PredCode, _, _))|Rest],
                         WamEntries, Options, [Code|RestCodes]) :-
    format(string(Code), "// Strategy: lowered\n~w", [PredCode]),
    generate_predicate_codes(Rest, WamEntries, Options, RestCodes).
generate_predicate_codes([classified(_, Pred, Arity, wam, _WamCode)|Rest],
                         WamEntries, Options, [Code|RestCodes]) :-
    % Look up this predicate's start PC in the shared table
    member(wam_entry(Pred, Arity, StartPC), WamEntries),
    compile_wam_predicate_to_rust_shared(Pred/Arity, StartPC, Options, Code),
    generate_predicate_codes(Rest, WamEntries, Options, RestCodes).
generate_predicate_codes([classified(_, _Pred, _Arity, failed, PredCode)|Rest],
                         WamEntries, Options, [Code|RestCodes]) :-
    format(string(Code), "// Strategy: failed\n~w", [PredCode]),
    generate_predicate_codes(Rest, WamEntries, Options, RestCodes).

%% compile_wam_predicate_to_rust_shared(+Pred/Arity, +StartPC, +Options, -RustCode)
%  Generates a thin WAM predicate wrapper that references the shared code table.
%  Consults the T7 parallel-aggregate gate (cost machinery) so project-mode
%  codegen carries the same parallel-eligibility annotation as the standalone
%  path; gated behind parallel_aggregates(true), so default output is unchanged.
compile_wam_predicate_to_rust_shared(Pred/Arity, StartPC, Options, RustCode) :-
    atom_string(Pred, PredStr),
    rust_safe_function_name(Pred/Arity, FuncName),
    build_rust_wam_arg_list(Arity, ArgList),
    build_rust_wam_arg_setup(Arity, ArgSetup),
    rust_predicate_parallel_decision(Pred/Arity, Options, ParDecision),
    rust_parallel_annotation(ParDecision, AggAnno),
    format(string(RustCode),
'// Strategy: wam
/// WAM-compiled predicate: ~w/~w (shared table, pc=~w)
/// Compiled via WAM for predicates that resist native lowering.
~wpub fn ~w(~w) -> bool {
    let (code, labels) = get_shared_wam();
    vm.code = code.clone();
    vm.labels = labels.clone();
    vm.pc = ~w;
~w
    vm.run()
}', [PredStr, Arity, StartPC, AggAnno, FuncName, ArgList, StartPC, ArgSetup]).

%% write_file(+Path, +Content)
write_file(Path, Content) :-
    setup_call_cleanup(
        open(Path, write, Stream),
        format(Stream, "~w", [Content]),
        close(Stream)
    ).

%% read_template_file(+RelativePath, -Content)
%  Reads a template file from the project directory.
read_template_file(RelativePath, Content) :-
    (   exists_file(RelativePath)
    ->  read_file_to_string(RelativePath, Content, [])
    ;   resolve_template_path(RelativePath, AbsPath), exists_file(AbsPath)
    ->  read_file_to_string(AbsPath, Content, [])
    ;   format(atom(Content),
            '// Template not found: ~w', [RelativePath])
    ).

%% resolve_template_path(+RelativePath, -AbsPath)
%  Resolve a repo-root-relative template path against this module's source
%  location, so generation works from any working directory (e.g. the
%  conformance harness runs from tests/, where the cwd-relative
%  'templates/...' path does not exist). Mirrors the python/go targets.
resolve_template_path(RelativePath, AbsPath) :-
    source_file(wam_rust_target:write_wam_rust_project(_,_,_), ThisFile),
    file_directory_name(ThisFile, TargetsDir),   % src/unifyweaver/targets
    atomic_list_concat([TargetsDir, '/../../../', RelativePath], Raw),
    absolute_file_name(Raw, AbsPath).

% ============================================================================
% CARGO CHECK VALIDATION
% ============================================================================

%% cargo_check_project(+ProjectDir, -Result)
%  Runs `cargo check` on a generated Rust project to verify the code compiles.
%  Result is one of:
%    ok               — cargo check succeeded
%    error(ExitCode, Output) — cargo check failed
%    not_available     — cargo not found on PATH
cargo_check_project(ProjectDir, Result) :-
    (   % Check if cargo is available
        catch(
            (process_create(path(cargo), ['--version'],
                [stdout(pipe(S)), stderr(pipe(_)), process(Pid)]),
             read_string(S, _, _), close(S),
             process_wait(Pid, exit(0))),
            _, fail)
    ->  % Run cargo check
        format(atom(Cmd), 'cd "~w" && cargo check 2>&1', [ProjectDir]),
        catch(
            (process_create(path(sh), ['-c', Cmd],
                [stdout(pipe(Out)), stderr(pipe(Err)), process(Pid2)]),
             read_string(Out, _, OutStr), close(Out),
             read_string(Err, _, ErrStr), close(Err),
             process_wait(Pid2, exit(ExitCode))),
            E,
            (format(user_error, 'cargo check error: ~w~n', [E]),
             ExitCode = -1, OutStr = "", ErrStr = "")
        ),
        (   ExitCode == 0
        ->  Result = ok,
            format('cargo check: OK~n')
        ;   atomic_list_concat([OutStr, ErrStr], '\n', FullOutput),
            Result = error(ExitCode, FullOutput),
            format(user_error, 'cargo check failed (exit ~w):~n~w~n',
                [ExitCode, FullOutput])
        )
    ;   Result = not_available,
        format(user_error, 'cargo not found on PATH~n', [])
    ).

%% resolve_lmdb_crate(+Spec, -Crate)
%
%  Resolve the lmdb_crate codegen option to a concrete crate name.
%  Spec is one of: lmdb_zero | heed | auto.
%  When auto, defaults to lmdb_zero (current empirical preference; see
%  docs/design/WAM_RUST_LMDB_CRATE_DECISION.md).
%
%  Future heuristics (target core count, fixture write-permissions,
%  measured throughput) would slot in here, following the pattern from
%  resolve_auto_cache_strategy/2 and resolve_auto_lmdb_cache_mode/2 in
%  src/unifyweaver/core/cost_model.pl.

resolve_lmdb_crate(lmdb_zero, lmdb_zero) :- !.
resolve_lmdb_crate(heed, heed) :- !.
resolve_lmdb_crate(auto, lmdb_zero) :- !.
resolve_lmdb_crate(Other, lmdb_zero) :-
    format(user_error,
        '[WAM-Rust] WARNING: unknown lmdb_crate ~w, defaulting to lmdb_zero~n',
        [Other]).
