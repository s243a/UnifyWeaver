:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% wam_python_target.pl - WAM-to-Python Transpilation Target
%
% Transpiles WAM runtime predicates (wam_runtime.pl) to Python code.
% Uses trail-based mutable state (classical WAM), not persistent data
% structures. No external Python dependencies.
%
% Two emit modes:
%   1. Interpreter mode: dispatch table + run_wam(instrs, state) loop
%   2. Lowered/function mode: each predicate as a Python function with
%      explicit continuation passing (model on Rust target)
%
% Python runtime register encoding:
%   A1 → 1, A2 → 2, ..., AN → N
%   X1 → 129, X2 → 130, ..., XN → 128+N
%   Y1 → 301, Y2 → 302, ..., YN → 300+N
%
% See: docs/design/WAM_RUST_TRANSPILATION_IMPLEMENTATION_PLAN.md

:- module(wam_python_target, [
	compile_step_wam_to_python/2,          % +Options, -PythonCode
	compile_wam_helpers_to_python/2,       % +Options, -PythonCode
	compile_wam_runtime_to_python/2,       % +Options, -PythonCode
	compile_wam_predicate_to_python/4,     % +Pred/Arity, +WamCode, +Options, -PythonCode
	compile_wam_predicate_items_to_python/4, % +Pred/Arity, +Items, +Options, -PythonCode
	wam_instruction_to_python_literal/2,   % +WamInstr, -PyLiteral
	wam_line_to_python_literal/2,          % +Parts, -PyLit
	wam_items_to_python_instructions/4,  % +Items, +PredIndicator, -InstrLits, -LabelLits
	write_wam_python_project/3,            % +Predicates, +Options, +ProjectDir
	emit_wam_python/3,                     % +Predicates, +Options, +Mode
	iso_errors_resolve_options/2,          % +Options, -Config
	iso_errors_load_config/2,              % +File, -Config
	iso_errors_mode_for/3,                 % +Config, +PI, -Mode
	iso_errors_warn_multi_module/2,        % +Config, +Predicates
	iso_errors_rewrite/4,                  % +Config, +PI, +Items0, -Items
	iso_errors_rewrite_text/4,             % +Config, +PI, +WamText0, -WamText
	wam_python_iso_audit/3,                % +Predicates, +Options, -Audit
	wam_python_iso_audit_report/1          % +Audit
]).

:- use_module(library(lists)).
:- use_module(library(option)).
:- use_module('../core/template_system').
:- use_module('../core/prolog_term_parser').
:- use_module('../bindings/python_wam_bindings').
:- use_module('../targets/wam_target', [
	compile_predicate_to_wam/3,
	compile_predicate_to_wam_text/3,
	compile_predicate_to_wam_items/3
]).
:- use_module('../targets/wam_ir_mode', [wam_ir_mode/4]).
:- use_module('../core/iso_errors',
              [ iso_errors_resolve_options/2,
                iso_errors_load_config/2,
                iso_errors_mode_for/3,
                iso_errors_warn_multi_module/2,
                iso_errors_rewrite/4,
                iso_errors_rewrite_item/3,
                iso_errors_audit_normalise_pi/2,
                iso_errors_audit_walk/5
              ]).
:- use_module('../targets/wam_python_lowered_emitter', [
	emit_lowered_python/4,
	is_deterministic_pred_py/1,
	parse_wam_text_py/2,
	python_func_name/2,
	py_structured_clause1/2,
	py_multi_clause_1/2,
	py_multi_clause_n/2,
	emit_multi_clause_n_python/4,
	emit_structured_python/4
]).
:- use_module('../targets/wam_text_parser',
              [wam_classify_constant_token/2,
               wam_tokenize_line/2,
               wam_recognise_instruction/2,
               wam_text_to_items/2]).
:- use_module(wam_runtime_parser_capability, [
	parser_dependent_body_goal/2,
	wam_target_runtime_parser/3
]).

% ============================================================================
% TOP-LEVEL ENTRY POINT
% ============================================================================

%% emit_wam_python(+Predicates, +Options, +Mode)
%  Top-level entry: dispatches to interpreter or lowered mode.
%  Mode is one of: interpreter, lowered
emit_wam_python(Predicates, Options, interpreter) :-
	!,
	option(project_dir(ProjectDir), Options, 'wam_python_out'),
	write_wam_python_project(Predicates, Options, ProjectDir).
emit_wam_python(Predicates, Options, lowered) :-
	!,
	option(project_dir(ProjectDir), Options, 'wam_python_out'),
	merge_options([emit_mode(lowered)], Options, Options1),
	write_wam_python_project(Predicates, Options1, ProjectDir).
emit_wam_python(Predicates, Options, _Mode) :-
	% Default to interpreter mode
	emit_wam_python(Predicates, Options, interpreter).

% ============================================================================
% PHASE 2: step_wam/3 → Python if/elif chain
% ============================================================================

%% compile_step_wam_to_python(+Options, -PythonCode)
%  Generates the body of the step() method as Python if/elif dispatch.
%  Each step_wam/3 clause becomes one elif branch.
compile_step_wam_to_python(_Options, PythonCode) :-
	findall(Branch, compile_step_branch(Branch), Branches),
	atomic_list_concat(Branches, '\n', BranchesCode),
	format(string(PythonCode),
'    def step(self, instr):
        """Execute a single WAM instruction. Returns True on success."""
~w
        else:
            return False', [BranchesCode]).

%% compile_step_branch(-BranchCode)
%  Each WAM instruction maps to an if/elif branch.
compile_step_branch(BranchCode) :-
	wam_instruction_branch(InstrCheck, BodyCode),
	format(string(BranchCode),
		'        ~w:\n~w', [InstrCheck, BodyCode]).

% --- Head Unification Instructions ---

wam_instruction_branch('if instr[0] == \"get_constant\"', Body) :-
	Body = '            c, ai = instr[1], instr[2]
            val = get_reg(self, ai)
            if val is None:
                return False
            d = deref(val, self)
            if isinstance(d, Var):
                bind(d, c, self)
                self.regs[ai] = c
                return True
            return d == c'.

wam_instruction_branch('elif instr[0] == \"get_variable\"', Body) :-
	Body = '            xn, ai = instr[1], instr[2]
            val = get_reg(self, ai)
            if val is None:
                return False
            set_reg(self, xn, deref(val, self))
            return True'.

wam_instruction_branch('elif instr[0] == \"get_value\"', Body) :-
	Body = '            xn, ai = instr[1], instr[2]
            val_a = get_reg(self, ai)
            val_x = get_reg(self, xn)
            if val_a is None:
                return False
            if val_x is None:
                return False
            return unify(val_a, val_x, self)'.

wam_instruction_branch('elif instr[0] == \"get_structure\"', Body) :-
	Body = '            fn, arity, ai = instr[1], instr[2], instr[3]
            val = get_reg(self, ai)
            if val is None:
                return False
            d = deref(val, self)
            if isinstance(d, Var):
                # Write mode
                addr = heap_put(self, Compound(fn, [None] * arity))
                bind(d, Ref(addr), self)
                self.s = addr + 1
                self.mode = \'write\'
                return True
            if isinstance(d, Compound) and d.functor == fn and len(d.args) == arity:
                # Read mode
                self.s = 0
                self.mode = \'read\'
                self._struct_args = list(d.args)
                return True
            if isinstance(d, Ref):
                cell = heap_get(self, d.addr)
                if isinstance(cell, Compound) and cell.functor == fn and len(cell.args) == arity:
                    self.s = 0
                    self.mode = \'read\'
                    self._struct_args = list(cell.args)
                    return True
            return False'.

wam_instruction_branch('elif instr[0] == \"get_list\"', Body) :-
	Body = '            ai = instr[1]
            val = get_reg(self, ai)
            if val is None:
                return False
            d = deref(val, self)
            if isinstance(d, Var):
                addr = heap_put(self, Compound(\".\", [None, None]))
                bind(d, Ref(addr), self)
                self.s = addr + 1
                self.mode = \'write\'
                return True
            if isinstance(d, Compound) and d.functor == \".\" and len(d.args) == 2:
                self.s = 0
                self.mode = \'read\'
                self._struct_args = list(d.args)
                return True
            return False'.

wam_instruction_branch('elif instr[0] == \"get_nil\"', Body) :-
	Body = '            ai = instr[1]
            val = get_reg(self, ai)
            if val is None:
                return False
            d = deref(val, self)
            if isinstance(d, Var):
                bind(d, Atom(\"[]\"), self)
                self.regs[ai] = Atom(\"[]\")
                return True
            return isinstance(d, Atom) and d.name == \"[]\"'.

wam_instruction_branch('elif instr[0] == \"get_integer\"', Body) :-
	Body = '            n, ai = instr[1], instr[2]
            val = get_reg(self, ai)
            if val is None:
                return False
            d = deref(val, self)
            if isinstance(d, Var):
                bind(d, Int(n), self)
                self.regs[ai] = Int(n)
                return True
            return isinstance(d, Int) and d.n == n'.

wam_instruction_branch('elif instr[0] == \"get_float\"', Body) :-
	Body = '            f, ai = instr[1], instr[2]
            val = get_reg(self, ai)
            if val is None:
                return False
            d = deref(val, self)
            if isinstance(d, Var):
                bind(d, Float(f), self)
                self.regs[ai] = Float(f)
                return True
            return isinstance(d, Float) and d.f == f'.

% --- Unify Instructions ---

wam_instruction_branch('elif instr[0] == \"unify_variable\"', Body) :-
	Body = '            xn = instr[1]
            if self.mode == \'read\':
                if hasattr(self, \'_struct_args\') and self.s < len(self._struct_args):
                    set_reg(self, xn, self._struct_args[self.s])
                    self.s += 1
                    return True
                return False
            else:
                v = Var()
                addr = heap_put(self, v)
                set_reg(self, xn, v)
                self.s += 1
                return True'.

wam_instruction_branch('elif instr[0] == \"unify_value\"', Body) :-
	Body = '            xn = instr[1]
            val = get_reg(self, xn)
            if val is None:
                return False
            if self.mode == \'read\':
                if hasattr(self, \'_struct_args\') and self.s < len(self._struct_args):
                    result = unify(val, self._struct_args[self.s], self)
                    self.s += 1
                    return result
                return False
            else:
                heap_put(self, val)
                self.s += 1
                return True'.

wam_instruction_branch('elif instr[0] == \"unify_constant\"', Body) :-
	Body = '            c = instr[1]
            if self.mode == \'read\':
                if hasattr(self, \'_struct_args\') and self.s < len(self._struct_args):
                    result = unify(c, self._struct_args[self.s], self)
                    self.s += 1
                    return result
                return False
            else:
                heap_put(self, c)
                self.s += 1
                return True'.

wam_instruction_branch('elif instr[0] == \"unify_nil\"', Body) :-
	Body = '            if self.mode == \'read\':
                if hasattr(self, \'_struct_args\') and self.s < len(self._struct_args):
                    result = unify(Atom(\"[]\"), self._struct_args[self.s], self)
                    self.s += 1
                    return result
                return False
            else:
                heap_put(self, Atom(\"[]\"))
                self.s += 1
                return True'.

wam_instruction_branch('elif instr[0] == \"unify_void\"', Body) :-
	Body = '            n = instr[1] if len(instr) > 1 else 1
            if self.mode == \'read\':
                self.s += n
                return True
            else:
                for _ in range(n):
                    heap_put(self, Var())
                    self.s += 1
                return True'.

% --- Body Construction Instructions ---

wam_instruction_branch('elif instr[0] == \"put_variable\"', Body) :-
	Body = '            xn, ai = instr[1], instr[2]
            v = Var()
            set_reg(self, xn, v)
            set_reg(self, ai, v)
            return True'.

wam_instruction_branch('elif instr[0] == \"put_value\"', Body) :-
	Body = '            xn, ai = instr[1], instr[2]
            val = get_reg(self, xn)
            if val is not None:
                set_reg(self, ai, val)
                return True
            return False'.

wam_instruction_branch('elif instr[0] == \"put_unsafe_value\"', Body) :-
	Body = '            yn, ai = instr[1], instr[2]
            val = get_reg(self, yn)
            if val is None:
                return False
            d = deref(val, self)
            if isinstance(d, Var):
                new_var = Var()
                addr = heap_put(self, new_var)
                bind(d, new_var, self)
                set_reg(self, ai, new_var)
            else:
                set_reg(self, ai, d)
            return True'.

wam_instruction_branch('elif instr[0] == \"put_constant\"', Body) :-
	Body = '            c, ai = instr[1], instr[2]
            set_reg(self, ai, c)
            return True'.

wam_instruction_branch('elif instr[0] == \"put_nil\"', Body) :-
	Body = '            ai = instr[1]
            set_reg(self, ai, Atom(\"[]\"))
            return True'.

wam_instruction_branch('elif instr[0] == \"put_integer\"', Body) :-
	Body = '            n, ai = instr[1], instr[2]
            set_reg(self, ai, Int(n))
            return True'.

wam_instruction_branch('elif instr[0] == \"put_float\"', Body) :-
	Body = '            f, ai = instr[1], instr[2]
            set_reg(self, ai, Float(f))
            return True'.

wam_instruction_branch('elif instr[0] == \"put_structure\"', Body) :-
	Body = '            fn, arity, ai = instr[1], instr[2], instr[3]
            addr = heap_put(self, Compound(fn, [None] * arity))
            set_reg(self, ai, Ref(addr))
            self.s = 0
            self.mode = \'write\'
            self._struct_write_addr = addr
            self._struct_write_idx = 0
            self._struct_write_arity = arity
            return True'.

wam_instruction_branch('elif instr[0] == \"put_list\"', Body) :-
	Body = '            ai = instr[1]
            addr = heap_put(self, Compound(\".\", [None, None]))
            set_reg(self, ai, Ref(addr))
            self.s = 0
            self.mode = \'write\'
            self._struct_write_addr = addr
            self._struct_write_idx = 0
            self._struct_write_arity = 2
            return True'.

% --- Control Instructions ---

wam_instruction_branch('elif instr[0] == \"call\"', Body) :-
	Body = '            pred, arity = instr[1], instr[2]
            target_pc = self.labels.get(pred)
            if target_pc is not None:
                self.cp = self._pc + 1
                self._pc = target_pc - 1  # will be incremented by run loop
                return True
            # Try foreign predicate
            return execute_foreign(pred, arity, None, self)'.

wam_instruction_branch('elif instr[0] == \"execute\"', Body) :-
	Body = '            pred = instr[1]
            target_pc = self.labels.get(pred)
            if target_pc is not None:
                self._pc = target_pc - 1  # will be incremented by run loop
                return True
            return False'.

wam_instruction_branch('elif instr[0] == \"proceed\"', Body) :-
	Body = '            if self.cp is None:
                self.halt = True
                return True
            self._pc = self.cp - 1  # will be incremented by run loop
            self.cp = None
            return True'.

wam_instruction_branch('elif instr[0] == \"fail\"', Body) :-
	Body = '            return False'.

wam_instruction_branch('elif instr[0] == \"halt\"', Body) :-
	Body = '            self.halt = True
            return True'.

wam_instruction_branch('elif instr[0] == \"allocate\"', Body) :-
	Body = '            frame = EnvFrame(saved_cp=self.cp)
            self.stack.append(frame)
            self.e = len(self.stack) - 1
            self.cut_b = self.b
            return True'.

wam_instruction_branch('elif instr[0] == \"deallocate\"', Body) :-
	Body = '            if self.e >= 0 and self.e < len(self.stack):
                frame = self.stack[self.e]
                if isinstance(frame, EnvFrame):
                    self.cp = frame.saved_cp
                    return True
            return False'.

% --- Choice Point Instructions ---

wam_instruction_branch('elif instr[0] == \"try_me_else\"', Body) :-
	Body = '            label = instr[1]
            n_args = instr[2] if len(instr) > 2 else 20
            next_pc = self.labels.get(label)
            if next_pc is None:
                return False
            push_choice_point(self, n_args, next_pc)
            return True'.

wam_instruction_branch('elif instr[0] == \"retry_me_else\"', Body) :-
	Body = '            label = instr[1]
            next_pc = self.labels.get(label)
            if next_pc is None:
                return False
            if not restore_choice_point(self):
                return False
            if self.b >= 0 and self.b < len(self.stack):
                cp = self.stack[self.b]
                if isinstance(cp, ChoicePoint):
                    cp.next_clause = next_pc
            return True'.

wam_instruction_branch('elif instr[0] == \"trust_me\"', Body) :-
	Body = '            if not restore_choice_point(self):
                return False
            # Pop the choice point
            if self.b >= 0 and self.b < len(self.stack):
                cp = self.stack[self.b]
                if isinstance(cp, ChoicePoint):
                    self.b = cp.saved_b
            return True'.

wam_instruction_branch('elif instr[0] == \"try\"', Body) :-
	Body = '            label = instr[1]
            n_args = instr[2] if len(instr) > 2 else 20
            target_pc = self.labels.get(label)
            if target_pc is None:
                return False
            push_choice_point(self, n_args, self._pc + 1)
            self._pc = target_pc - 1
            return True'.

wam_instruction_branch('elif instr[0] == \"retry\"', Body) :-
	Body = '            label = instr[1]
            target_pc = self.labels.get(label)
            if target_pc is None:
                return False
            if not restore_choice_point(self):
                return False
            if self.b >= 0 and self.b < len(self.stack):
                cp = self.stack[self.b]
                if isinstance(cp, ChoicePoint):
                    cp.next_clause = self._pc + 1
            self._pc = target_pc - 1
            return True'.

wam_instruction_branch('elif instr[0] == \"trust\"', Body) :-
	Body = '            label = instr[1]
            target_pc = self.labels.get(label)
            if target_pc is None:
                return False
            if not restore_choice_point(self):
                return False
            if self.b >= 0 and self.b < len(self.stack):
                cp = self.stack[self.b]
                if isinstance(cp, ChoicePoint):
                    self.b = cp.saved_b
            self._pc = target_pc - 1
            return True'.

% --- Cut Instructions ---

wam_instruction_branch('elif instr[0] == \"neck_cut\"', Body) :-
	Body = '            if self.b > self.cut_b:
                # Remove choice points above cut barrier
                while self.b > self.cut_b and self.b >= 0 and self.b < len(self.stack):
                    cp = self.stack[self.b]
                    if isinstance(cp, ChoicePoint):
                        self.b = cp.saved_b
                    else:
                        break
            return True'.

% M17 soft cut. The barrier level is kept on the if-then-else''s own CHOICE
% POINT (record_ite_level / lookup_ite_level in the runtime), never in the
% register `yn`: `compile_if_then_else/7` reserves the barrier Y *after* the
% has-environment decision, so `get_level Y1` also reaches clauses with no
% `allocate`, where a Y write lands in the CALLER''s frame. See
% `WamRuntime.ChoicePoint.levels` and docs/WAM_PYTHON_STATUS.md (gap A2).
wam_instruction_branch('elif instr[0] == \"get_level\"', Body) :-
	Body = '            yn = instr[1]
            code = getattr(self, "_code", None)
            nxt = None
            if code is not None and 0 <= self._pc + 1 < len(code):
                nxt = code[self._pc + 1][0]
            record_ite_level(self, yn, nxt)
            return True'.

wam_instruction_branch('elif instr[0] == \"cut\"', Body) :-
	Body = '            yn = instr[1]
            level = lookup_ite_level(self, yn)
            if level is not None:
                _cut_to(self, level)
            return True'.

% --- Indexing Instructions ---

wam_instruction_branch('elif instr[0] == \"switch_on_term\"', Body) :-
	Body = '            var_label, const_label, list_label, struct_label = instr[1], instr[2], instr[3], instr[4]
            val = get_reg(self, 1)  # A1
            if val is None or isinstance(val, Var):
                target = self.labels.get(var_label)
            elif isinstance(val, Atom) or isinstance(val, Int) or isinstance(val, Float):
                target = self.labels.get(const_label)
            elif isinstance(val, Compound) and val.functor == \".\":
                target = self.labels.get(list_label)
            elif isinstance(val, Compound):
                target = self.labels.get(struct_label)
            else:
                target = self.labels.get(var_label)
            if target is not None:
                self._pc = target - 1
                return True
            return False'.

wam_instruction_branch('elif instr[0] == \"switch_on_constant\"', Body) :-
	Body = '            table = instr[1]  # dict: value → label
            val = get_reg(self, 1)  # A1
            if val is None:
                return False
            d = deref(val, self)
            if isinstance(d, Var):
                return True  # skip dispatch for unbound
            key = None
            if isinstance(d, Atom):
                key = d.name
            elif isinstance(d, Int):
                key = d.n
            if key is not None and key in table:
                target = self.labels.get(table[key])
                if target is not None:
                    self._pc = target - 1
                    return True
            return False'.

wam_instruction_branch('elif instr[0] == \"switch_on_structure\"', Body) :-
	Body = '            table = instr[1]  # dict: functor/arity → label
            val = get_reg(self, 1)  # A1
            if val is None:
                return False
            d = deref(val, self)
            if isinstance(d, Compound):
                key = f\"{d.functor}/{len(d.args)}\"
                if key in table:
                    target = self.labels.get(table[key])
                    if target is not None:
                        self._pc = target - 1
                        return True
            return False'.

% --- Arithmetic Instructions ---

wam_instruction_branch('elif instr[0] == \"is\"', Body) :-
	Body = '            target_reg, expr_reg = instr[1], instr[2]
            expr_val = get_reg(self, expr_reg)
            if expr_val is None:
                return False
            result = eval_arith(expr_val, self)
            if result is None:
                return False
            if result == int(result):
                result_val = Int(int(result))
            else:
                result_val = Float(result)
            target_val = get_reg(self, target_reg)
            if target_val is None or isinstance(target_val, Var):
                set_reg(self, target_reg, result_val)
                if isinstance(target_val, Var):
                    bind(target_val, result_val, self)
                return True
            return unify(target_val, result_val, self)'.

wam_instruction_branch('elif instr[0] == \"builtin_call\"', Body) :-
	Body = '            op, arity = instr[1], instr[2]
            return self._execute_builtin(op, arity)'.

wam_instruction_branch('elif instr[0] == \"call_foreign\"', Body) :-
	Body = '            pred, arity = instr[1], instr[2]
            args = [get_reg(self, i + 1) for i in range(arity)]
            return execute_foreign(pred, arity, args, self)'.

% ============================================================================
% PHASE 3: Helper predicates → Python functions
% ============================================================================

%% compile_wam_helpers_to_python(+Options, -PythonCode)
%  Generates Python methods for WAM runtime helpers.
compile_wam_helpers_to_python(_Options, PythonCode) :-
	compile_run_loop_to_python(RunLoopCode),
	compile_backtrack_method_to_python(BacktrackCode),
	compile_fetch_to_python(FetchCode),
	compile_execute_builtin_to_python(BuiltinCode),
	compile_collect_results_to_python(CollectCode),
	atomic_list_concat([
		RunLoopCode, '\n\n',
		BacktrackCode, '\n\n',
		FetchCode, '\n\n',
		BuiltinCode, '\n\n',
		CollectCode
	], PythonCode).

compile_run_loop_to_python(Code) :-
	Code = '    def run(self):
        """Main execution loop. Runs until halt, failure, or step limit."""
        self._pc = 0
        while True:
            if self.halt:
                return True
            if self.step_limit > 0 and self.step_count >= self.step_limit:
                return False
            instr = self._fetch()
            if instr is None:
                return False
            if not self.step(instr):
                if not self._backtrack():
                    return False
            else:
                self._pc += 1
            self.step_count += 1'.

compile_backtrack_method_to_python(Code) :-
	Code = '    def _backtrack(self):
        """Restore state from the top choice point."""
        while self.b >= 0 and self.b < len(self.stack):
            cp = self.stack[self.b]
            if not isinstance(cp, ChoicePoint):
                return False
            # Undo trail bindings
            unwind_trail(self, cp.trail_top)
            # Trim heap (dict-based)
            heap_trim(self, cp.heap_top)
            # Restore registers
            for i in range(len(cp.saved_regs)):
                self.regs[i] = cp.saved_regs[i]
            # Restore control
            self.e = cp.saved_e
            self.cp = cp.saved_cp
            self.cut_b = cp.cut_b
            # Jump to next clause
            self._pc = cp.next_clause - 1
            return True
        return False'.

compile_fetch_to_python(Code) :-
	Code = '    def _fetch(self):
        """Fetch the instruction at the current PC."""
        if 0 <= self._pc < len(self.code):
            return self.code[self._pc]
        return None'.

compile_execute_builtin_to_python(Code) :-
	Code = '    def _execute_builtin(self, op, arity):
        """Execute a built-in predicate by name."""
        # Arithmetic comparisons
        if op == \"=:=\" and arity == 2:
            a = eval_arith(get_reg(self, 1), self)
            b = eval_arith(get_reg(self, 2), self)
            return a is not None and b is not None and a == b
        if op == \"=\\\\=\" and arity == 2:
            a = eval_arith(get_reg(self, 1), self)
            b = eval_arith(get_reg(self, 2), self)
            return a is not None and b is not None and a != b
        if op == \"<\" and arity == 2:
            a = eval_arith(get_reg(self, 1), self)
            b = eval_arith(get_reg(self, 2), self)
            return a is not None and b is not None and a < b
        if op == \">\" and arity == 2:
            a = eval_arith(get_reg(self, 1), self)
            b = eval_arith(get_reg(self, 2), self)
            return a is not None and b is not None and a > b
        if op == \">=\" and arity == 2:
            a = eval_arith(get_reg(self, 1), self)
            b = eval_arith(get_reg(self, 2), self)
            return a is not None and b is not None and a >= b
        if op == \"=<\" and arity == 2:
            a = eval_arith(get_reg(self, 1), self)
            b = eval_arith(get_reg(self, 2), self)
            return a is not None and b is not None and a <= b
        # Unification
        if op == \"=\" and arity == 2:
            return unify(get_reg(self, 1), get_reg(self, 2), self)
        if op == \"\\\\=\" and arity == 2:
            return not unify(get_reg(self, 1), get_reg(self, 2), self)
        # Type checks
        if op == \"atom\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            return isinstance(d, Atom)
        if op == \"integer\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            return isinstance(d, Int)
        if op == \"float\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            return isinstance(d, Float)
        if op == \"number\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            return isinstance(d, (Int, Float))
        if op == \"var\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            return isinstance(d, Var)
        if op == \"nonvar\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            return not isinstance(d, Var)
        if op == \"compound\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            return isinstance(d, Compound)
        # I/O
        if op == \"write\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            print(_format_value(d), end=\"\")
            return True
        if op == \"write_canonical\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            print(_format_canonical_value(d), end=\"\")
            return True
        if op == \"writeln\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            print(_format_value(d))
            return True
        if op == \"tab\" and arity == 1:
            d = deref(get_reg(self, 1), self)
            if not isinstance(d, Int) or d.n < 0:
                return False
            print(\" \" * d.n, end=\"\")
            return True
        if op == \"format\" and arity in (1, 2, 3):
            return _execute_format_builtin(self, arity)
        if op == \"nl\" and arity == 0:
            print()
            return True
        # Term manipulation
        if op == \"copy_term\" and arity == 2:
            original = deref(get_reg(self, 1), self)
            copy = _deep_copy_term(original, {}, self)
            set_reg(self, 2, copy)
            return True
        if op == \"functor\" and arity == 3:
            d = deref(get_reg(self, 1), self)
            if isinstance(d, Compound):
                return (unify(get_reg(self, 2), Atom(d.functor), self) and
                        unify(get_reg(self, 3), Int(len(d.args)), self))
            if isinstance(d, Atom):
                return (unify(get_reg(self, 2), d, self) and
                        unify(get_reg(self, 3), Int(0), self))
            return False
        if op == \"=..\" and arity == 2:
            d = deref(get_reg(self, 1), self)
            if isinstance(d, Compound):
                lst = Atom(d.functor)
                for arg in reversed(d.args):
                    lst = Compound(\".\", [arg, lst])
                return unify(get_reg(self, 2), lst, self)
            if isinstance(d, Atom):
                return unify(get_reg(self, 2), Compound(\".\", [d, Atom(\"[]\")]), self)
            return False
        return False'.

compile_collect_results_to_python(Code) :-
	Code = '    def collect_results(self, arity):
        """Gather results from A1..An registers after a successful run."""
        results = []
        for i in range(1, arity + 1):
            val = get_reg(self, i)
            if val is not None:
                results.append(val)
            else:
                results.append(None)
        return results'.

% ============================================================================
% Utility: format Value for printing
% ============================================================================

compile_format_value_to_python(Code) :-
	Code = '
def _format_value(val):
    """Format a Value for Prolog-style output."""
    if isinstance(val, Atom):
        return val.name
    if isinstance(val, Int):
        return str(val.n)
    if isinstance(val, Float):
        return str(val.f)
    if isinstance(val, Compound):
        if val.functor == \".\" and len(val.args) == 2:
            return \"[\" + _format_list(val, _format_value) + \"]\"
        args_str = \", \".join(_format_value(a) for a in val.args)
        return f\"{val.functor}({args_str})\"
    if isinstance(val, Var):
        return \"_\" if val.ref is None else _format_value(val.ref)
    if isinstance(val, Ref):
        return f\"ref({val.addr})\"
    return str(val)

def _atom_needs_canonical_quote(name):
    if name == \"[]\":
        return False
    if not name:
        return True
    try:
        int(name)
        return True
    except ValueError:
        try:
            float(name)
            return True
        except ValueError:
            pass
    if not name[0].islower():
        return True
    return any(not (ch.isalnum() or ch == \"_\") for ch in name)

def _canonical_atom_text(name):
    if not _atom_needs_canonical_quote(name):
        return name
    return \"''\" + name.replace(\"\\\\\", \"\\\\\\\\\").replace(\"''\", \"\\\\''\") + \"''\"

def _format_canonical_value(val):
    """Format a Value for write_canonical/1."""
    if isinstance(val, Atom):
        return _canonical_atom_text(val.name)
    if isinstance(val, Int):
        return str(val.n)
    if isinstance(val, Float):
        return str(val.f)
    if isinstance(val, Compound):
        if val.functor == \".\" and len(val.args) == 2:
            return \"[\" + _format_list(val, _format_canonical_value) + \"]\"
        args_str = \", \".join(_format_canonical_value(a) for a in val.args)
        return f\"{_canonical_atom_text(val.functor)}({args_str})\"
    if isinstance(val, Var):
        return \"_\" if val.ref is None else _format_canonical_value(val.ref)
    if isinstance(val, Ref):
        return f\"ref({val.addr})\"
    return str(val)

def _format_list(val, formatter):
    """Format a ./2 cons-cell chain as a Prolog list."""
    items = []
    current = val
    while isinstance(current, Compound) and current.functor == \".\" and len(current.args) == 2:
        items.append(formatter(current.args[0]))
        current = current.args[1]
    if isinstance(current, Atom) and current.name == \"[]\":
        return \", \".join(items)
    items.append(\"|\" + formatter(current))
    return \", \".join(items)

def _legacy_term_to_list(val):
    items = []
    current = val
    while isinstance(current, Var) and current.ref is not None:
        current = current.ref
    while isinstance(current, Compound) and current.functor == \".\" and len(current.args) == 2:
        head = current.args[0]
        while isinstance(head, Var) and head.ref is not None:
            head = head.ref
        items.append(head)
        current = current.args[1]
        while isinstance(current, Var) and current.ref is not None:
            current = current.ref
    if isinstance(current, Atom) and current.name == \"[]\":
        return items
    return None

def _legacy_list_from_codes(codes):
    result = Atom(\"[]\")
    for code in reversed(codes):
        result = Compound(\".\", [Int(code), result])
    return result

def _legacy_render_format(fmt, args):
    out = []
    ai = 0
    i = 0
    while i < len(fmt):
        ch = fmt[i]
        if ch != \"~\" or i + 1 >= len(fmt):
            out.append(ch)
            i += 1
            continue
        i += 1
        d = fmt[i]
        if d == \"n\":
            out.append(\"\\n\")
        elif d == \"t\":
            out.append(\"\\t\")
        elif d == \"~\":
            out.append(\"~\")
        elif d in (\"w\", \"p\"):
            if ai >= len(args):
                return None
            out.append(_format_value(args[ai]))
            ai += 1
        elif d == \"a\":
            if ai >= len(args):
                return None
            v = args[ai]
            out.append(v.name if isinstance(v, Atom) else _format_value(v))
            ai += 1
        elif d == \"d\":
            if ai >= len(args):
                return None
            v = args[ai]
            out.append(str(v.n) if isinstance(v, Int) else _format_value(v))
            ai += 1
        elif d == \"s\":
            if ai >= len(args):
                return None
            v = args[ai]
            if isinstance(v, Atom):
                out.append(v.name)
            else:
                codes = _legacy_term_to_list(v)
                if codes is not None and all(isinstance(c, Int) for c in codes):
                    out.append(\"\".join(chr(c.n) for c in codes))
                else:
                    out.append(_format_value(v))
            ai += 1
        else:
            out.append(\"~\" + d)
        i += 1
    return \"\".join(out)

def _execute_format_builtin(state, arity):
    fmt = deref(get_reg(state, 2 if arity == 3 else 1), state)
    if isinstance(fmt, Atom):
        fmt_text = fmt.name
    elif isinstance(fmt, Int):
        fmt_text = str(fmt.n)
    else:
        return False
    args = [] if arity == 1 else _legacy_term_to_list(deref(get_reg(state, 3 if arity == 3 else 2), state))
    if args is None:
        return False
    rendered = _legacy_render_format(fmt_text, args)
    if rendered is None:
        return False
    if arity != 3:
        print(rendered, end=\"\")
        return True
    dest = deref(get_reg(state, 1), state)
    if isinstance(dest, Atom):
        if dest.name == \"user_output\":
            print(rendered, end=\"\")
            return True
        if dest.name == \"user_error\":
            print(rendered, end=\"\", file=__import__(\"sys\").stderr)
            return True
        return False
    if isinstance(dest, Compound) and len(dest.args) == 1:
        if dest.functor in (\"atom\", \"atom/1\", \"string\", \"string/1\"):
            return unify(dest.args[0], Atom(rendered), state)
        if dest.functor in (\"codes\", \"codes/1\"):
            return unify(dest.args[0], _legacy_list_from_codes([ord(ch) for ch in rendered]), state)
    return False

def _deep_copy_term(val, var_map, state):
    """Deep copy a term, renaming variables."""
    if isinstance(val, Var):
        vid = id(val)
        if vid in var_map:
            return var_map[vid]
        new_var = Var()
        var_map[vid] = new_var
        if val.ref is not None:
            new_var.ref = _deep_copy_term(val.ref, var_map, state)
        return new_var
    if isinstance(val, Compound):
        new_args = [_deep_copy_term(a, var_map, state) for a in val.args]
        return Compound(val.functor, new_args)
    return val'.

% ============================================================================
% PHASE 4: WAM Instruction Serialization
% ============================================================================

%% python_value_literal(+PrologTerm, -PyLiteral)
%  Convert a Prolog term to a Python value literal.
python_value_literal(atom(A), PyVal) :- !,
	escape_python_string(A, Esc),
	format(atom(PyVal), 'Atom("~w")', [Esc]).
python_value_literal(integer(I), PyVal) :- !,
	format(atom(PyVal), 'Int(~w)', [I]).
python_value_literal(N, PyVal) :- integer(N), !,
	format(atom(PyVal), 'Int(~w)', [N]).
python_value_literal(N, PyVal) :- float(N), !,
	format(atom(PyVal), 'Float(~w)', [N]).
python_value_literal(A, PyVal) :- atom(A), !,
	escape_python_string(A, Esc),
	format(atom(PyVal), 'Atom("~w")', [Esc]).
python_value_literal(S, PyVal) :- string(S), !,
	escape_python_string(S, Esc),
	format(atom(PyVal), 'Atom("~w")', [Esc]).

%% wam_instruction_to_python_literal(+WamInstr, -PyLiteral)
%  Convert WAM instruction term to Python tuple literal.

wam_instruction_to_python_literal(get_constant(C, Ai), Py) :-
	python_value_literal(C, PyVal),
	format(atom(Py), '("get_constant", ~w, ~w)', [PyVal, Ai]).
wam_instruction_to_python_literal(get_variable(Xn, Ai), Py) :-
	format(atom(Py), '("get_variable", ~w, ~w)', [Xn, Ai]).
wam_instruction_to_python_literal(get_value(Xn, Ai), Py) :-
	format(atom(Py), '("get_value", ~w, ~w)', [Xn, Ai]).
wam_instruction_to_python_literal(get_structure(Fn, Arity, Ai), Py) :-
	format(atom(Py), '("get_structure", "~w", ~w, ~w)', [Fn, Arity, Ai]).
wam_instruction_to_python_literal(get_list(Ai), Py) :-
	format(atom(Py), '("get_list", ~w)', [Ai]).
wam_instruction_to_python_literal(get_nil(Ai), Py) :-
	format(atom(Py), '("get_nil", ~w)', [Ai]).
wam_instruction_to_python_literal(get_integer(N, Ai), Py) :-
	format(atom(Py), '("get_integer", ~w, ~w)', [N, Ai]).
wam_instruction_to_python_literal(get_float(F, Ai), Py) :-
	format(atom(Py), '("get_float", ~w, ~w)', [F, Ai]).

wam_instruction_to_python_literal(unify_variable(Xn), Py) :-
	format(atom(Py), '("unify_variable", ~w)', [Xn]).
wam_instruction_to_python_literal(unify_value(Xn), Py) :-
	format(atom(Py), '("unify_value", ~w)', [Xn]).
wam_instruction_to_python_literal(unify_constant(C), Py) :-
	python_value_literal(C, PyVal),
	format(atom(Py), '("unify_constant", ~w)', [PyVal]).
wam_instruction_to_python_literal(unify_nil, Py) :-
	Py = '("unify_nil",)'.
wam_instruction_to_python_literal(unify_void(N), Py) :-
	format(atom(Py), '("unify_void", ~w)', [N]).

wam_instruction_to_python_literal(put_variable(Xn, Ai), Py) :-
	format(atom(Py), '("put_variable", ~w, ~w)', [Xn, Ai]).
wam_instruction_to_python_literal(put_value(Xn, Ai), Py) :-
	format(atom(Py), '("put_value", ~w, ~w)', [Xn, Ai]).
wam_instruction_to_python_literal(put_unsafe_value(Yn, Ai), Py) :-
	format(atom(Py), '("put_unsafe_value", ~w, ~w)', [Yn, Ai]).
wam_instruction_to_python_literal(put_constant(C, Ai), Py) :-
	python_value_literal(C, PyVal),
	format(atom(Py), '("put_constant", ~w, ~w)', [PyVal, Ai]).
wam_instruction_to_python_literal(put_nil(Ai), Py) :-
	format(atom(Py), '("put_nil", ~w)', [Ai]).
wam_instruction_to_python_literal(put_integer(N, Ai), Py) :-
	format(atom(Py), '("put_integer", ~w, ~w)', [N, Ai]).
wam_instruction_to_python_literal(put_float(F, Ai), Py) :-
	format(atom(Py), '("put_float", ~w, ~w)', [F, Ai]).
wam_instruction_to_python_literal(put_structure(Fn, Ai, Arity), Py) :-
	format(atom(Py), '("put_structure", "~w", ~w, ~w)', [Fn, Arity, Ai]).
wam_instruction_to_python_literal(put_list(Ai), Py) :-
	format(atom(Py), '("put_list", ~w)', [Ai]).

wam_instruction_to_python_literal(call(P, N), Py) :-
	format(atom(Py), '("call", "~w", ~w)', [P, N]).
wam_instruction_to_python_literal(execute(P), Py) :-
	format(atom(Py), '("execute", "~w")', [P]).
wam_instruction_to_python_literal(proceed, Py) :-
	Py = '("proceed",)'.
wam_instruction_to_python_literal(fail, Py) :-
	Py = '("fail",)'.
wam_instruction_to_python_literal(halt, Py) :-
	Py = '("halt",)'.
wam_instruction_to_python_literal(allocate, Py) :-
	Py = '("allocate",)'.
wam_instruction_to_python_literal(deallocate, Py) :-
	Py = '("deallocate",)'.

wam_instruction_to_python_literal(try_me_else(Label), Py) :-
	format(atom(Py), '("try_me_else", "~w")', [Label]).
wam_instruction_to_python_literal(retry_me_else(Label), Py) :-
	format(atom(Py), '("retry_me_else", "~w")', [Label]).
wam_instruction_to_python_literal(trust_me, Py) :-
	Py = '("trust_me",)'.
wam_instruction_to_python_literal(try(Label), Py) :-
	format(atom(Py), '("try", "~w")', [Label]).
wam_instruction_to_python_literal(retry(Label), Py) :-
	format(atom(Py), '("retry", "~w")', [Label]).
wam_instruction_to_python_literal(trust(Label), Py) :-
	format(atom(Py), '("trust", "~w")', [Label]).

wam_instruction_to_python_literal(neck_cut, Py) :-
	Py = '("neck_cut",)'.
wam_instruction_to_python_literal(get_level(Yn), Py) :-
	format(atom(Py), '("get_level", ~w)', [Yn]).
wam_instruction_to_python_literal(cut(Yn), Py) :-
	format(atom(Py), '("cut", ~w)', [Yn]).

wam_instruction_to_python_literal(switch_on_term(V, C, L, S), Py) :-
	format(atom(Py), '("switch_on_term", "~w", "~w", "~w", "~w")', [V, C, L, S]).
wam_instruction_to_python_literal(switch_on_constant(Table), Py) :-
	switch_table_to_python_dict(Table, PyDict),
	format(atom(Py), '("switch_on_constant", ~w)', [PyDict]).
wam_instruction_to_python_literal(switch_on_structure(Table), Py) :-
	switch_table_to_python_dict(Table, PyDict),
	format(atom(Py), '("switch_on_structure", ~w)', [PyDict]).

wam_instruction_to_python_literal(is(Target, Expr), Py) :-
	format(atom(Py), '("is", ~w, ~w)', [Target, Expr]).
wam_instruction_to_python_literal(builtin_call(Op, Arity), Py) :-
	format(atom(Py), '("builtin_call", "~w", ~w)', [Op, Arity]).
wam_instruction_to_python_literal(call_foreign(Pred, Arity), Py) :-
	format(atom(Py), '("call_foreign", "~w", ~w)', [Pred, Arity]).

%% switch_table_to_python_dict(+Table, -PyDict)
%  Convert a switch table (list of Key-Label pairs) to a Python dict literal.
switch_table_to_python_dict(Table, PyDict) :-
	(   is_list(Table)
	->  maplist(switch_entry_to_python, Table, Entries),
		atomic_list_concat(Entries, ', ', EntriesStr),
		format(atom(PyDict), '{~w}', [EntriesStr])
	;   PyDict = '{}'
	).

switch_entry_to_python(Key-Label, Entry) :-
	(   atom(Key) -> format(atom(Entry), '"~w": "~w"', [Key, Label])
	;   integer(Key) -> format(atom(Entry), '~w: "~w"', [Key, Label])
	;   format(atom(Entry), '"~w": "~w"', [Key, Label])
	).


% ============================================================================
% WAM items → Python instruction literals
% ============================================================================

%% wam_items_to_python_instructions(+Items, +PredIndicator, -InstrLiterals, -LabelLiterals)
%  Convert structured WAM items directly into Python instruction literals.
%  This is the migration bridge for items-mode target generation: callers that
%  already have `label(Name)` / instruction items can bypass WAM text tokenizing.
wam_items_to_python_instructions(Items, _PredIndicator, InstrLiterals, LabelLiterals) :-
	wam_items_to_python_(Items, 0, InstrParts, LabelParts),
	atomic_list_concat(InstrParts, '\n', InstrLiterals),
	atomic_list_concat(LabelParts, '\n', LabelLiterals).

wam_items_to_python_([], _, [], []).
wam_items_to_python_([label(LabelName)|Rest], PC, [LabelEntry|RestInstrs], [LabelEntry|RestLabels]) :-
	!,
	format(string(LabelEntry), '        ("__label__", "~w"),', [LabelName]),
	wam_items_to_python_(Rest, PC, RestInstrs, RestLabels).
wam_items_to_python_([Item|Rest], PC, Instrs, Labels) :-
	(   wam_item_to_python_literal(Item, PyInstr)
	->  format(string(InstrEntry), '        ~w,', [PyInstr]),
		NPC is PC + 1,
		Instrs = [InstrEntry|RestInstrs],
		wam_items_to_python_(Rest, NPC, RestInstrs, Labels)
	;   python_skippable_item(Item)
	->  format(string(InstrEntry), '        # SKIP ITEM: ~q', [Item]),
		NPC is PC + 1,
		Instrs = [InstrEntry|RestInstrs],
		wam_items_to_python_(Rest, NPC, RestInstrs, Labels)
	;   throw(error(unsupported_instruction_tokens(Item), wam_items_to_python_/4))
	).

wam_item_to_python_literal(get_constant(C, Ai), Py) :-
	python_item_constant_literal(C, PyVal), clean_comma(Ai, CAi),
	format(atom(Py), '("get_constant", ~w, ~w)', [PyVal, CAi]).
wam_item_to_python_literal(unify_constant(C), Py) :-
	python_item_constant_literal(C, PyVal),
	format(atom(Py), '("unify_constant", ~w)', [PyVal]).
wam_item_to_python_literal(set_constant(C), Py) :-
	python_item_constant_literal(C, PyVal),
	format(atom(Py), '("set_constant", ~w)', [PyVal]).
wam_item_to_python_literal(put_constant(C, Ai), Py) :-
	python_item_constant_literal(C, PyVal), clean_comma(Ai, CAi),
	format(atom(Py), '("put_constant", ~w, ~w)', [PyVal, CAi]).
wam_item_to_python_literal(Item, Py) :-
	wam_item_to_line_parts(Item, Parts),
	wam_line_to_python_literal(Parts, Py).

%% python_skippable_op(+Op) / python_skippable_item(+Item)
%  Indexing hints the Python backend may leave as a comment.
python_skippable_op(Op) :-
	atom_string(OpA, Op),
	sub_atom(OpA, 0, _, _, switch_on_).

python_skippable_item(Item) :-
	compound(Item),
	functor(Item, Name, _),
	python_skippable_op(Name).

python_item_constant_literal(Token, PyVal) :-
	string(Token),
	!,
	python_text_constant_literal(Token, PyVal).
python_item_constant_literal(Token, PyVal) :-
	integer(Token),
	!,
	format(atom(PyVal), 'Int(~w)', [Token]).
python_item_constant_literal(Token, PyVal) :-
	float(Token),
	!,
	format(atom(PyVal), 'Float(~w)', [Token]).
python_item_constant_literal(Token, PyVal) :-
	atom(Token),
	!,
	atom_string(Token, Name),
	escape_python_string(Name, Esc),
	format(atom(PyVal), 'Atom("~w")', [Esc]).
python_item_constant_literal(Token, PyVal) :-
	term_string(Token, Name),
	escape_python_string(Name, Esc),
	format(atom(PyVal), 'Atom("~w")', [Esc]).

wam_item_to_line_parts(get_variable(Xn, Ai), ["get_variable", Xn, Ai]).
wam_item_to_line_parts(get_value(Xn, Ai), ["get_value", Xn, Ai]).
wam_item_to_line_parts(get_structure(Fn, Ai), ["get_structure", Fn, Ai]).
wam_item_to_line_parts(get_list(Ai), ["get_list", Ai]).
wam_item_to_line_parts(get_nil(Ai), ["get_nil", Ai]).
wam_item_to_line_parts(get_integer(N, Ai), ["get_integer", N, Ai]).
wam_item_to_line_parts(get_float(F, Ai), ["get_float", F, Ai]).
wam_item_to_line_parts(unify_variable(Xn), ["unify_variable", Xn]).
wam_item_to_line_parts(unify_value(Xn), ["unify_value", Xn]).
wam_item_to_line_parts(unify_nil, ["unify_nil"]).
wam_item_to_line_parts(unify_void(N), ["unify_void", N]).
wam_item_to_line_parts(set_variable(Xn), ["set_variable", Xn]).
wam_item_to_line_parts(set_value(Xn), ["set_value", Xn]).
wam_item_to_line_parts(set_local_value(Xn), ["set_local_value", Xn]).
wam_item_to_line_parts(set_nil, ["set_nil"]).
wam_item_to_line_parts(set_integer(N), ["set_integer", N]).
wam_item_to_line_parts(set_void(N), ["set_void", N]).
wam_item_to_line_parts(put_variable(Xn, Ai), ["put_variable", Xn, Ai]).
wam_item_to_line_parts(put_value(Xn, Ai), ["put_value", Xn, Ai]).
wam_item_to_line_parts(arg(N, T, D), ["arg", N, T, D]).
wam_item_to_line_parts(put_unsafe_value(Yn, Ai), ["put_unsafe_value", Yn, Ai]).
wam_item_to_line_parts(put_nil(Ai), ["put_nil", Ai]).
wam_item_to_line_parts(put_integer(N, Ai), ["put_integer", N, Ai]).
wam_item_to_line_parts(put_float(F, Ai), ["put_float", F, Ai]).
wam_item_to_line_parts(put_structure(Fn, Ai), ["put_structure", Fn, Ai]).
wam_item_to_line_parts(put_list(Ai), ["put_list", Ai]).
wam_item_to_line_parts(call(P, N), ["call", P, N]).
wam_item_to_line_parts(execute(P), ["execute", P]).
wam_item_to_line_parts(proceed, ["proceed"]).
wam_item_to_line_parts(fail, ["fail"]).
wam_item_to_line_parts(halt, ["halt"]).
wam_item_to_line_parts(allocate, ["allocate"]).
wam_item_to_line_parts(deallocate, ["deallocate"]).
wam_item_to_line_parts(try_me_else(Label), ["try_me_else", Label]).
wam_item_to_line_parts(retry_me_else(Label), ["retry_me_else", Label]).
wam_item_to_line_parts(trust_me, ["trust_me"]).
wam_item_to_line_parts(try(Label), ["try", Label]).
wam_item_to_line_parts(retry(Label), ["retry", Label]).
wam_item_to_line_parts(trust(Label), ["trust", Label]).
wam_item_to_line_parts(neck_cut, ["neck_cut"]).
wam_item_to_line_parts(get_level(Yn), ["get_level", Yn]).
wam_item_to_line_parts(cut(Yn), ["cut", Yn]).
wam_item_to_line_parts(switch_on_term(Args), Parts) :-
	append(["switch_on_term"], Args, Parts).
wam_item_to_line_parts(is(Target, Expr), ["is", Target, Expr]).
wam_item_to_line_parts(builtin_call(Op, Arity), ["builtin_call", Op, Arity]).
wam_item_to_line_parts(call_foreign(Pred, Arity), ["call_foreign", Pred, Arity]).
wam_item_to_line_parts(begin_aggregate(AggType, ValueReg, ResultReg), ["begin_aggregate", AggType, ValueReg, ResultReg]).
wam_item_to_line_parts(end_aggregate(ValueReg), ["end_aggregate", ValueReg]).
wam_item_to_line_parts(cut_ite, ["cut_ite"]).
wam_item_to_line_parts(jump(Label), ["jump", Label]).
wam_item_to_line_parts(call_indexed_atom_fact2(Pred), ["call_indexed_atom_fact2", Pred]).
wam_item_to_line_parts(base_category_ancestor(CatReg, TargetReg, VisitedReg), ["base_category_ancestor", CatReg, TargetReg, VisitedReg]).
wam_item_to_line_parts(base_category_ancestor_bind(CatReg, TargetReg, HopsReg, VisitedReg), ["base_category_ancestor_bind", CatReg, TargetReg, HopsReg, VisitedReg]).
wam_item_to_line_parts(recurse_category_ancestor(MidReg, RootReg, ChildHopsReg, VisitedReg, Pred, Skip), ["recurse_category_ancestor", MidReg, RootReg, ChildHopsReg, VisitedReg, Pred, Skip]).
wam_item_to_line_parts(return_add1(OutReg, InReg), ["return_add1", OutReg, InReg]).

% ============================================================================
% WAM line parsing → Python instruction literals
% ============================================================================

%% wam_line_to_python_literal(+Parts, -PyLit)
%  Parse a split WAM text line into a Python instruction literal.

%% clean_comma(+S, -Clean)
%  Remove trailing comma from a string/atom.
clean_comma(S, Clean) :-
	atom_string(S, Str),
	(   sub_string(Str, Before, 1, 0, ",")
	->  sub_string(Str, 0, Before, _, CleanStr),
		atom_string(Clean, CleanStr)
	;   Clean = S
	).

%% python_functor_arity(+FunctorSlashArity, -Arity)
%  Arity is the FINAL '/'-separated component of a 'name/arity' functor.
%  Taking the last part (not requiring exactly two) is essential for
%  operators whose functor itself contains '/', e.g. '///2' (integer
%  division //) or '//2' (float division /): splitting those on '/' yields
%  3-4 parts, so the old [_Name, ArStr] pattern fell through to arity 0.
%  A 0-arity '//' compound then carried no argument cells and eval_arith
%  could not apply it, so `X is 17 // 5` failed (the cbi_arith divergence).
python_functor_arity(CFn, Arity) :-
	(   split_string(CFn, "/", "", Parts),
	    last(Parts, ArStr),
	    number_string(A, ArStr)
	->  Arity = A
	;   Arity = 0
	).

%% escape_python_string(+In, -Out)
%  Escape a string for Python string literal.
escape_python_string(In, Out) :-
	(   atom(In)
	->  atom_string(In, S)
	;   string(In)
	->  S = In
	;   term_string(In, S)
	),
	split_string(S, "\\", "", Parts),
	atomic_list_concat(Parts, "\\\\", S1),
	split_string(S1, "\"", "", Parts2),
	atomic_list_concat(Parts2, "\\\"", Out).

clean_wam_constant_token(Token, Clean) :-
	% Kept for legacy callers — strips outer quotes if present, drops
	% trailing comma otherwise. Constant emission should use
	% python_text_constant_literal/2 below, which preserves the
	% atom-vs-number distinction via wam_classify_constant_token/2.
	atom_string(Token, S),
	string_length(S, Len),
	Len >= 2,
	sub_string(S, 0, 1, _, "'"),
	sub_string(S, _, 1, 0, "'"),
	!,
	InnerLen is Len - 2,
	sub_string(S, 1, InnerLen, 1, Inner),
	atom_string(Clean, Inner).
clean_wam_constant_token(Token, Clean) :-
	clean_comma(Token, Clean).

%% python_text_constant_literal(+Token, -PyVal) is det.
%
%  Convert a WAM constant token to a Python Value literal.
%  Atom-vs-number disambiguation goes through
%  wam_text_parser:wam_classify_constant_token/2: tokens with outer
%  single quotes are atoms regardless of inner shape (so `'5'` is
%  the atom `'5'`, distinct from the integer 5). Strips a trailing
%  comma left attached by the split-based tokenizer before
%  classifying.
python_text_constant_literal(Token, PyVal) :-
	clean_comma(Token, Token1),
	wam_classify_constant_token(Token1, Class),
	(   Class = integer(N)
	->  format(atom(PyVal), 'Int(~w)', [N])
	;   Class = float(F)
	->  format(atom(PyVal), 'Float(~w)', [F])
	;   Class = atom(Name),
	    escape_python_string(Name, Esc),
	    format(atom(PyVal), 'Atom("~w")', [Esc])
	).

wam_line_to_python_literal(["get_constant", C, Ai], Py) :-
	python_text_constant_literal(C, PyVal), clean_comma(Ai, CAi),
	format(atom(Py), '("get_constant", ~w, ~w)', [PyVal, CAi]).
wam_line_to_python_literal(["get_variable", Xn, Ai], Py) :-
	clean_comma(Xn, CXn), clean_comma(Ai, CAi),
	format(atom(Py), '("get_variable", ~w, ~w)', [CXn, CAi]).
wam_line_to_python_literal(["get_value", Xn, Ai], Py) :-
	clean_comma(Xn, CXn), clean_comma(Ai, CAi),
	format(atom(Py), '("get_value", ~w, ~w)', [CXn, CAi]).
wam_line_to_python_literal(["get_structure", Fn, Ai], Py) :-
	clean_comma(Fn, CFn), clean_comma(Ai, CAi),
	python_functor_arity(CFn, Arity),
	escape_python_string(CFn, EFn),
	format(atom(Py), '("get_structure", "~w", ~w, ~w)', [EFn, Arity, CAi]).
wam_line_to_python_literal(["get_list", Ai], Py) :-
	clean_comma(Ai, CAi),
	format(atom(Py), '("get_list", ~w)', [CAi]).
wam_line_to_python_literal(["get_nil", Ai], Py) :-
	clean_comma(Ai, CAi),
	format(atom(Py), '("get_nil", ~w)', [CAi]).
wam_line_to_python_literal(["get_integer", N, Ai], Py) :-
	clean_comma(N, CN), clean_comma(Ai, CAi),
	format(atom(Py), '("get_integer", ~w, ~w)', [CN, CAi]).
wam_line_to_python_literal(["get_float", F, Ai], Py) :-
	clean_comma(F, CF), clean_comma(Ai, CAi),
	format(atom(Py), '("get_float", ~w, ~w)', [CF, CAi]).
wam_line_to_python_literal(["unify_variable", Xn], Py) :-
	clean_comma(Xn, CXn),
	format(atom(Py), '("unify_variable", ~w)', [CXn]).
wam_line_to_python_literal(["unify_value", Xn], Py) :-
	clean_comma(Xn, CXn),
	format(atom(Py), '("unify_value", ~w)', [CXn]).
wam_line_to_python_literal(["unify_constant", C], Py) :-
	python_text_constant_literal(C, PyVal),
	format(atom(Py), '("unify_constant", ~w)', [PyVal]).
wam_line_to_python_literal(["unify_nil"], Py) :-
	Py = '("unify_nil",)'.
wam_line_to_python_literal(["unify_void", N], Py) :-
	clean_comma(N, CN),
	format(atom(Py), '("unify_void", ~w)', [CN]).
% --- set_* instructions (always write mode, used after put_structure/put_list) ---
wam_line_to_python_literal(["set_variable", Xn], Py) :-
	clean_comma(Xn, CXn),
	format(atom(Py), '("set_variable", ~w)', [CXn]).
wam_line_to_python_literal(["set_value", Xn], Py) :-
	clean_comma(Xn, CXn),
	format(atom(Py), '("set_value", ~w)', [CXn]).
wam_line_to_python_literal(["set_local_value", Xn], Py) :-
	clean_comma(Xn, CXn),
	format(atom(Py), '("set_local_value", ~w)', [CXn]).
wam_line_to_python_literal(["set_constant", C], Py) :-
	python_text_constant_literal(C, PyVal),
	format(atom(Py), '("set_constant", ~w)', [PyVal]).
wam_line_to_python_literal(["set_nil"], Py) :-
	Py = '("set_nil",)'.
wam_line_to_python_literal(["set_integer", N], Py) :-
	clean_comma(N, CN),
	format(atom(Py), '("set_integer", ~w)', [CN]).
wam_line_to_python_literal(["set_void", N], Py) :-
	clean_comma(N, CN),
	format(atom(Py), '("set_void", ~w)', [CN]).
wam_line_to_python_literal(["put_variable", Xn, Ai], Py) :-
	clean_comma(Xn, CXn), clean_comma(Ai, CAi),
	format(atom(Py), '("put_variable", ~w, ~w)', [CXn, CAi]).
wam_line_to_python_literal(["put_value", Xn, Ai], Py) :-
	clean_comma(Xn, CXn), clean_comma(Ai, CAi),
	format(atom(Py), '("put_value", ~w, ~w)', [CXn, CAi]).
wam_line_to_python_literal(["put_unsafe_value", Yn, Ai], Py) :-
	clean_comma(Yn, CYn), clean_comma(Ai, CAi),
	format(atom(Py), '("put_unsafe_value", ~w, ~w)', [CYn, CAi]).
wam_line_to_python_literal(["put_constant", C, Ai], Py) :-
	python_text_constant_literal(C, PyVal), clean_comma(Ai, CAi),
	format(atom(Py), '("put_constant", ~w, ~w)', [PyVal, CAi]).
wam_line_to_python_literal(["put_nil", Ai], Py) :-
	clean_comma(Ai, CAi),
	format(atom(Py), '("put_nil", ~w)', [CAi]).
wam_line_to_python_literal(["put_integer", N, Ai], Py) :-
	clean_comma(N, CN), clean_comma(Ai, CAi),
	format(atom(Py), '("put_integer", ~w, ~w)', [CN, CAi]).
wam_line_to_python_literal(["put_float", F, Ai], Py) :-
	clean_comma(F, CF), clean_comma(Ai, CAi),
	format(atom(Py), '("put_float", ~w, ~w)', [CF, CAi]).
wam_line_to_python_literal(["put_structure", Fn, Ai], Py) :-
	clean_comma(Fn, CFn), clean_comma(Ai, CAi),
	python_functor_arity(CFn, Arity),
	escape_python_string(CFn, EFn),
	format(atom(Py), '("put_structure", "~w", ~w, ~w)', [EFn, Arity, CAi]).
wam_line_to_python_literal(["put_list", Ai], Py) :-
	clean_comma(Ai, CAi),
	format(atom(Py), '("put_list", ~w)', [CAi]).
wam_line_to_python_literal(["call", P, N], Py) :-
	clean_comma(P, CP), clean_comma(N, CN),
	escape_python_string(CP, EP),
	format(atom(Py), '("call", "~w", ~w)', [EP, CN]).
wam_line_to_python_literal(["execute", P], Py) :-
	clean_comma(P, CP),
	escape_python_string(CP, EP),
	format(atom(Py), '("execute", "~w")', [EP]).
wam_line_to_python_literal(["proceed"], Py) :-
	Py = '("proceed",)'.
wam_line_to_python_literal(["fail"], Py) :-
	Py = '("fail",)'.
wam_line_to_python_literal(["halt"], Py) :-
	Py = '("halt",)'.
wam_line_to_python_literal(["allocate"], Py) :-
	Py = '("allocate",)'.
wam_line_to_python_literal(["deallocate"], Py) :-
	Py = '("deallocate",)'.
wam_line_to_python_literal(["try_me_else", Label], Py) :-
	clean_comma(Label, CL),
	format(atom(Py), '("try_me_else", "~w")', [CL]).
wam_line_to_python_literal(["retry_me_else", Label], Py) :-
	clean_comma(Label, CL),
	format(atom(Py), '("retry_me_else", "~w")', [CL]).
wam_line_to_python_literal(["trust_me"], Py) :-
	Py = '("trust_me",)'.
wam_line_to_python_literal(["try", Label], Py) :-
	clean_comma(Label, CL),
	format(atom(Py), '("try", "~w")', [CL]).
wam_line_to_python_literal(["retry", Label], Py) :-
	clean_comma(Label, CL),
	format(atom(Py), '("retry", "~w")', [CL]).
wam_line_to_python_literal(["trust", Label], Py) :-
	clean_comma(Label, CL),
	format(atom(Py), '("trust", "~w")', [CL]).
wam_line_to_python_literal(["neck_cut"], Py) :-
	Py = '("neck_cut",)'.
wam_line_to_python_literal(["get_level", Yn], Py) :-
	clean_comma(Yn, CYn),
	format(atom(Py), '("get_level", ~w)', [CYn]).
wam_line_to_python_literal(["cut", Yn], Py) :-
	clean_comma(Yn, CYn),
	format(atom(Py), '("cut", ~w)', [CYn]).
wam_line_to_python_literal(["switch_on_term"|Args], Py) :-
	maplist(clean_comma, Args, CArgs),
	CArgs = [V, C, L, S],
	format(atom(Py), '("switch_on_term", "~w", "~w", "~w", "~w")', [V, C, L, S]).
wam_line_to_python_literal(["is", Target, Expr], Py) :-
	clean_comma(Target, CT), clean_comma(Expr, CE),
	format(atom(Py), '("is", ~w, ~w)', [CT, CE]).
wam_line_to_python_literal(["builtin_call", Op, Arity], Py) :-
	clean_comma(Op, COp), clean_comma(Arity, CArity),
	escape_python_string(COp, EOp),
	format(atom(Py), '("builtin_call", "~w", ~w)', [EOp, CArity]).
wam_line_to_python_literal(["call_foreign", Pred, Arity], Py) :-
	clean_comma(Pred, CP), clean_comma(Arity, CA),
	escape_python_string(CP, EP),
	format(atom(Py), '("call_foreign", "~w", ~w)', [EP, CA]).
% --- aggregate instructions ---
wam_line_to_python_literal(["begin_aggregate", AggType, ValueReg, ResultReg], Py) :-
	clean_comma(AggType, CAT),
	clean_comma(ValueReg, CVR),
	clean_comma(ResultReg, CRR),
	format(atom(Py), '("begin_aggregate", "~w", ~w, ~w)', [CAT, CVR, CRR]).
wam_line_to_python_literal(["end_aggregate", ValueReg], Py) :-
	clean_comma(ValueReg, CVR),
	format(atom(Py), '("end_aggregate", ~w)', [CVR]).
% --- cut_ite and jump ---
wam_line_to_python_literal(["cut_ite"], Py) :-
	Py = '("cut_ite",)'.
wam_line_to_python_literal(["jump", Label], Py) :-
	clean_comma(Label, CL),
	escape_python_string(CL, EL),
	format(atom(Py), '("jump", "~w")', [EL]).
% --- Indexed-fact + category-ancestor kernel instructions (Rust parity) ---
wam_line_to_python_literal(["call_indexed_atom_fact2", Pred], Py) :-
	clean_comma(Pred, CP),
	escape_python_string(CP, EP),
	format(atom(Py), '("call_indexed_atom_fact2", "~w")', [EP]).
wam_line_to_python_literal(["base_category_ancestor", CatReg, TargetReg, VisitedReg], Py) :-
	clean_comma(CatReg, CC),
	clean_comma(TargetReg, CT),
	clean_comma(VisitedReg, CV),
	format(atom(Py), '("base_category_ancestor", ~w, ~w, ~w)', [CC, CT, CV]).
wam_line_to_python_literal(["base_category_ancestor_bind", CatReg, TargetReg, HopsReg, VisitedReg], Py) :-
	clean_comma(CatReg, CC),
	clean_comma(TargetReg, CT),
	clean_comma(HopsReg, CH),
	clean_comma(VisitedReg, CV),
	format(atom(Py), '("base_category_ancestor_bind", ~w, ~w, ~w, ~w)', [CC, CT, CH, CV]).
wam_line_to_python_literal(["recurse_category_ancestor", MidReg, RootReg, ChildHopsReg, VisitedReg, Pred, Skip], Py) :-
	clean_comma(MidReg, CM),
	clean_comma(RootReg, CR),
	clean_comma(ChildHopsReg, CCH),
	clean_comma(VisitedReg, CV),
	clean_comma(Pred, CP),
	clean_comma(Skip, CSk),
	escape_python_string(CP, EP),
	format(atom(Py), '("recurse_category_ancestor", ~w, ~w, ~w, ~w, "~w", ~w)',
		[CM, CR, CCH, CV, EP, CSk]).
% arg N, T, D: the shared compiler's arg/3 lowering (literal N). D is
% unified with the selected argument of T.
wam_line_to_python_literal(["arg", N, TReg, DReg], Py) :-
	clean_comma(TReg, CT), clean_comma(DReg, CD),
	(   integer(N) -> NI = N
	;   clean_comma(N, CN), number_string(NI, CN)
	),
	integer(NI), NI >= 1,
	format(atom(Py), '("arg", ~w, ~w, ~w)', [NI, CT, CD]).
wam_line_to_python_literal(["return_add1", OutReg, InReg], Py) :-
	clean_comma(OutReg, CO),
	clean_comma(InReg, CI),
	format(atom(Py), '("return_add1", ~w, ~w)', [CO, CI]).

% ============================================================================
% PHASE 5: Predicate Compilation
% ============================================================================

%% python_safe_id(+Atom, -SafeStr)
%  Convert a Prolog atom to a valid Python identifier by replacing
%  illegal characters: '$' -> '__dollar__', '-' -> '_', '\\+' -> 'not_'
python_safe_id(Atom, SafeStr) :-
	atom_string(Atom, Str),
	sub_string_replace(Str, "$", "__", Str1),
	sub_string_replace(Str1, "-", "_", Str2),
	sub_string_replace(Str2, "\\+", "not_", SafeStr).

%% sub_string_replace(+Str, +From, +To, -Result)
sub_string_replace(Str, From, To, Result) :-
	(   sub_string(Str, Before, _, After, From)
	->  sub_string(Str, 0, Before, _, Prefix),
	    sub_string(Str, _, After, 0, Suffix),
	    sub_string_replace(Suffix, From, To, RestReplaced),
	    string_concat(Prefix, To, PrefixTo),
	    string_concat(PrefixTo, RestReplaced, Result)
	;   Result = Str
	).

%% compile_wam_predicate_to_python(+Pred/Arity, +WamCode, +Options, -PythonCode)
%  Converts WAM instruction output for a predicate to Python code.
%  Emits a register_predicate(raw_program) call so the flat program can be
%  built by load_program in main.py.
compile_wam_predicate_to_python(Pred/Arity, WamCode, Options, PythonCode) :-
	wam_code_to_python_instructions(WamCode, Pred/Arity, InstrLiterals, _LabelLiterals),
	format_python_wam_registrar(Pred/Arity, Options, InstrLiterals, PythonCode).

%% compile_wam_predicate_items_to_python(+Pred/Arity, +Items, +Options, -PythonCode)
%  Converts structured WAM items for a predicate to Python code.
%  This is the item-driven counterpart to compile_wam_predicate_to_python/4;
%  callers can bypass WAM text when they already have label/instruction items.
compile_wam_predicate_items_to_python(Pred/Arity, Items, Options, PythonCode) :-
	wam_items_to_python_instructions(Items, Pred/Arity, InstrLiterals, _LabelLiterals),
	format_python_wam_registrar(Pred/Arity, Options, InstrLiterals, PythonCode).

format_python_wam_registrar(Pred/Arity, Options, InstrLiterals, PythonCode) :-
	atom_string(Pred, PredStr),
	python_func_name(Pred/Arity, FuncName),
	option(registrar_prefix(RegistrarPrefix), Options, ''),
	atom_concat(RegistrarPrefix, FuncName, RegistrarName),
	format(atom(LabelKey), '~w/~w', [PredStr, Arity]),
	format(string(PythonCode),
'def ~w(raw_program):
    """Register WAM code for ~w/~w into raw_program dict."""
    raw_program["~w"] = (
~w
    )
', [RegistrarName, PredStr, Arity, LabelKey, InstrLiterals]).

%% compile_lowered_wam_predicate_to_python(+Pred/Arity, +WamCode, +Options, -PythonCode)
%  Emits a direct lowered Python predicate plus a separate registrar that
%  inserts a call_lowered stub into raw_program. The separate registrar avoids
%  a name collision with the pred_* lowered function itself.
compile_lowered_wam_predicate_to_python(Pred/Arity, WamCode, Options, PythonCode) :-
	% Soft-cut if-then-else / negation / once lowers via the shared
	% structurer; single deterministic predicates take the straight-line path.
	% Multi-clause predicates prefer T4 (every clause body lowered, the
	% try/retry/trust dispatch scaffold retained so the runtime's choice-point
	% machinery drives backtracking) and fall back to T3 (clause-1 fast path,
	% clauses 2+ left as full bytecode) when some later clause is unsupported.
	(   py_structured_clause1(WamCode, Structured)
	->  emit_structured_python(Pred/Arity, Structured, Options, LoweredFn),
	    stub_lowered_registrar(Pred/Arity, Registrar)
	;   parse_wam_text_py(WamCode, Instrs),
	    is_deterministic_pred_py(Instrs)
	->  emit_lowered_python(Pred/Arity, Instrs, Options, LoweredFn),
	    stub_lowered_registrar(Pred/Arity, Registrar)
	;   py_multi_clause_n(WamCode, Clauses)
	->  emit_multi_clause_n_python(Pred/Arity, Clauses, Options, LoweredFn),
	    multi_clause_n_registrar(Pred/Arity, WamCode, Options, Registrar)
	;   py_multi_clause_1(WamCode, Clause1Instrs)
	->  emit_lowered_python(Pred/Arity, Clause1Instrs, Options, LoweredFn),
	    multi_clause_1_registrar(Pred/Arity, WamCode, Registrar)
	),
	atomic_list_concat([LoweredFn, '\n\n', Registrar], PythonCode).

%% stub_lowered_registrar(+Pred/Arity, -Registrar)
%  Whole-predicate replacement: the lowered function captures the COMPLETE
%  predicate semantics (T1 single clause, or T2 structured if-then-else), so
%  the registered program is just a call_lowered stub.
stub_lowered_registrar(Pred/Arity, Registrar) :-
	atom_string(Pred, PredStr),
	python_func_name(Pred/Arity, FuncName),
	atom_concat(register_, FuncName, RegistrarName),
	format(atom(LabelKey), '~w/~w', [PredStr, Arity]),
	format(string(Registrar),
'def ~w(raw_program):
    """Register lowered WAM code for ~w/~w into raw_program dict."""
    raw_program["~w"] = (
        ("call_lowered", ~w, ~w),
        ("proceed",),
    )
', [RegistrarName, PredStr, Arity, LabelKey, FuncName, Arity]).

%% multi_clause_1_registrar(+Pred/Arity, +WamCode, -Registrar)
%  T3 registrar: keep the FULL predicate bytecode but replace clause 1's body
%  with a call_lowered to the lowered clause-1 function. The leading
%  try_me_else (pushing the choice point onto clause 2) and the clause-2+
%  bytecode are retained verbatim, so on clause-1 SUCCESS the call_lowered
%  falls through to proceed (the clause-2 choice point is correctly left for
%  backtracking), and on clause-1 FAILURE the runtime's call_lowered handler
%  calls fail(), which pops that choice point — restoring trail and registers —
%  and resumes the interpreter at clause 2. Labels are emitted as inline
%  ("__label__", Name) markers, so load_program recomputes PCs and no manual
%  PC arithmetic is needed after the clause-1 collapse.
multi_clause_1_registrar(Pred/Arity, WamCode, Registrar) :-
	wam_code_to_python_instructions(WamCode, Pred/Arity, FullInstrLiterals, _Labels),
	split_string(FullInstrLiterals, "\n", "", Lines0),
	python_func_name(Pred/Arity, FuncName),
	rewrite_clause1_to_call_lowered(Lines0, FuncName, Arity, Lines),
	atomic_list_concat(Lines, '\n', Body),
	atom_string(Pred, PredStr),
	atom_concat(register_, FuncName, RegistrarName),
	format(atom(LabelKey), '~w/~w', [PredStr, Arity]),
	format(string(Registrar),
'def ~w(raw_program):
    """Register T3 clause-1 fast path for ~w/~w (clauses 2+ stay in bytecode)."""
    raw_program["~w"] = (
~w
    )
', [RegistrarName, PredStr, Arity, LabelKey, Body]).

%% multi_clause_n_registrar(+Pred/Arity, +WamCode, -Registrar)
%  T4 registrar (hybrid): keep the FULL predicate bytecode but replace EVERY
%  clause's body with a call_lowered to that clause's native function
%  (pred_*_cK). The try_me_else / retry_me_else / trust_me dispatch scaffold and
%  all labels are retained verbatim, so the runtime's choice-point machinery
%  still drives clause dispatch and backtracking exactly as for the bytecode
%  interpreter — but each clause body now runs as native Python. On a clause's
%  call_lowered SUCCESS the scaffold falls through to that clause's proceed
%  (later-clause choice points left for backtracking); on FAILURE the runtime
%  calls fail(), popping to the next clause's retry_me_else / trust_me. Labels
%  stay inline ("__label__", Name), so load_program recomputes PCs after the
%  per-clause body collapse.
multi_clause_n_registrar(Pred/Arity, WamCode, Options, Registrar) :-
	wam_code_to_python_instructions(WamCode, Pred/Arity, FullInstrLiterals, _Labels),
	split_string(FullInstrLiterals, "\n", "", Lines0),
	python_func_name(Pred/Arity, FuncBase),
	rewrite_clauses_to_call_lowered(Lines0, FuncBase, Arity, 0, Lines1),
	% T6 first-argument indexing: if the predicate carries a switch index (left
	% by the compiler as a "# SKIP: switch_on_constant ..." comment) and has
	% enough distinct keys, turn it into a real ("switch_on_constant", {...})
	% instruction so the runtime jumps O(1) to the matching clause body for a
	% bound first arg (skipping to the try/retry chain for an unbound one).
	python_t6_enable_switch(Lines1, FuncBase, Options, Lines),
	atomic_list_concat(Lines, '\n', Body),
	atom_string(Pred, PredStr),
	atom_concat(register_, FuncBase, RegistrarName),
	format(atom(LabelKey), '~w/~w', [PredStr, Arity]),
	format(string(Registrar),
'def ~w(raw_program):
    """Register T4 all-clauses lowering for ~w/~w (native bodies, bytecode dispatch)."""
    raw_program["~w"] = (
~w
    )
', [RegistrarName, PredStr, Arity, LabelKey, Body]).

%% python_t6_enable_switch(+Lines, +FuncBase, +Options, -Out)
%  T6 first-argument indexing. The compiler emits the index as a comment
%  ("# SKIP: switch_on_constant s01:default s02:L_..._2_body ..."). When it has
%  >= t6_min_clauses entries (default 8) and a single "default" slot (clause 1),
%  rewrite it into a real ("switch_on_constant", {key: label, ...}) instruction
%  and insert a fresh clause-1 body label (the index's "default" slot) so EVERY
%  key maps to a real label — required because the runtime's switch_on_constant
%  fails (not falls through) on a bound key that is absent, and skips to the
%  following try/retry chain only for an UNBOUND first argument. Below the
%  threshold (or with no switch index) the predicate keeps the T4
%  bytecode-dispatch behaviour and Lines is returned unchanged.
python_t6_enable_switch(Lines, FuncBase, Options, Out) :-
	( member(t6_min_clauses(Min), Options) -> true ; Min = 8 ),
	once(( member(SkipLine, Lines),
	       sub_string(SkipLine, _, _, _, "# SKIP: switch_on_constant") )),
	python_parse_switch_skip(SkipLine, Entries),
	length(Entries, NE), NE >= Min,
	include([_-L]>>(L == "default"), Entries, Defaults),
	Defaults = [_],          % exactly one default slot (clause 1)
	!,
	format(atom(C1Label), 'L_~w_clause1_body', [FuncBase]),
	maplist(python_switch_entry_resolved(C1Label), Entries, EntryStrs),
	atomic_list_concat(EntryStrs, ', ', DictBody),
	format(string(SwitchLit), '        ("switch_on_constant", {~w}),', [DictBody]),
	maplist(python_replace_line(SkipLine, SwitchLit), Lines, Lines1),
	python_insert_c1_label(Lines1, C1Label, Out).
python_t6_enable_switch(Lines, _FuncBase, _Options, Lines).

%% python_parse_switch_skip(+SkipLine, -Entries)  Entries = [KeyStr-LabelStr, ...]
python_parse_switch_skip(SkipLine, Entries) :-
	split_string(SkipLine, " \t", " \t", Toks0),
	exclude(==(""), Toks0, Toks),
	append(_, ["switch_on_constant"|EntryToks], Toks),
	!,
	maplist(python_parse_switch_entry, EntryToks, Entries).

python_parse_switch_entry(Tok, Key-Label) :-
	sub_string(Tok, Bi, 1, _, ":"), !,
	sub_string(Tok, 0, Bi, _, Key),
	Ai is Bi + 1,
	sub_string(Tok, Ai, _, 0, Label).

%% python_switch_entry_resolved(+C1Label, +Key-Label0, -EntryStr)
%  Resolve the "default" label to the inserted clause-1 body label; quote atom
%  keys, leave integer keys bare (matching switch_entry_to_python).
python_switch_entry_resolved(C1Label, Key-Label0, EntryStr) :-
	( Label0 == "default" -> Label = C1Label ; Label = Label0 ),
	( number_string(N, Key)
	->  format(string(EntryStr), '~w: "~w"', [N, Label])
	;   format(string(EntryStr), '"~w": "~w"', [Key, Label]) ).

python_replace_line(Target, New, Line, Out) :-
	( Line == Target -> Out = New ; Out = Line ).

%% python_insert_c1_label(+Lines, +C1Label, -Out)
%  Insert ("__label__", C1Label) right after the FIRST try_me_else literal, so a
%  switch hit on the clause-1 key lands on clause 1's body (skipping the
%  try_me_else, hence no choice point — the bound case is deterministic).
python_insert_c1_label([L|Ls], C1Label, Out) :-
	(   sub_string(L, _, _, _, "(\"try_me_else\"")
	->  format(string(LabelLit), '        ("__label__", "~w"),', [C1Label]),
	    Out = [L, LabelLit | Ls]
	;   Out = [L|Rest],
	    python_insert_c1_label(Ls, C1Label, Rest)
	).
python_insert_c1_label([], _C1Label, []).

%% rewrite_clauses_to_call_lowered(+Lines, +FuncBase, +Arity, +K, -Out)
%  Walk the predicate's instruction literals, replacing each clause body with a
%  single call_lowered to pred_*_c<K> (K = 1-based clause index, incremented at
%  each proceed/fail terminator). Labels, the try/retry/trust dispatch markers,
%  and switch SKIP comments are passed through unchanged; body instruction
%  literals are dropped (their work moves into the per-clause function).
rewrite_clauses_to_call_lowered([], _FuncBase, _Arity, _K, []).
rewrite_clauses_to_call_lowered([L|Ls], FuncBase, Arity, K, Out) :-
	(   clause_terminal_literal(L)
	->  K1 is K + 1,
	    format(atom(FN), '~w_c~w', [FuncBase, K1]),
	    format(string(CallLowered), '        ("call_lowered", ~w, ~w),', [FN, Arity]),
	    Out = [CallLowered, L | Rest],
	    rewrite_clauses_to_call_lowered(Ls, FuncBase, Arity, K1, Rest)
	;   clause_passthrough_literal(L)
	->  Out = [L | Rest],
	    rewrite_clauses_to_call_lowered(Ls, FuncBase, Arity, K, Rest)
	;   % body instruction literal — drop (folded into the per-clause function)
	    rewrite_clauses_to_call_lowered(Ls, FuncBase, Arity, K, Out)
	).

clause_terminal_literal(L) :-
	( sub_string(L, _, _, _, '("proceed",)')
	; sub_string(L, _, _, _, '("fail",)') ).

clause_passthrough_literal(L) :-
	( sub_string(L, _, _, _, '("__label__"')
	; sub_string(L, _, _, _, '("try_me_else"')
	; sub_string(L, _, _, _, '("retry_me_else"')
	; sub_string(L, _, _, _, '("trust_me",)')
	; sub_string(L, _, _, _, "# SKIP")
	).

%% rewrite_clause1_to_call_lowered(+Lines, +FuncName, +Arity, -Out)
%  Replace the clause-1 body literals — those strictly between the predicate's
%  first try_me_else literal and the next ("__label__", ...) literal (clause 2)
%  — with a single call_lowered + proceed. Everything before the try_me_else
%  (the pred label and any switch_on_* indexing prefix) and from clause 2
%  onward is preserved verbatim.
rewrite_clause1_to_call_lowered(Lines, FuncName, Arity, Out) :-
	nth0(I0, Lines, TmeLine), sub_string(TmeLine, _, _, _, "try_me_else"), !,
	Skip is I0 + 1,
	length(Head, Skip), append(Head, AfterTme, Lines),
	nth0(J, AfterTme, LblLine), sub_string(LblLine, _, _, _, "__label__"), !,
	length(Clause1Body, J), append(Clause1Body, Clauses2Plus, AfterTme),
	format(string(CallLowered), '        ("call_lowered", ~w, ~w),', [FuncName, Arity]),
	Proceed = '        ("proceed",),',
	append(Head, [CallLowered, Proceed|Clauses2Plus], Out).

%% build_python_wam_arg_list(+Arity, -ArgList)
%  Build the Python function argument list.
build_python_wam_arg_list(0, "args_state") :- !.
build_python_wam_arg_list(Arity, ArgList) :-
	numlist(1, Arity, Indices),
	maplist([I, S]>>format(atom(S), "a~w", [I]), Indices, Parts),
	atomic_list_concat(['args_state'|Parts], ', ', ArgList).

%% build_python_wam_arg_setup(+Arity, -Setup)
%  Build register setup code for predicate arguments.
build_python_wam_arg_setup(0, "") :- !.
build_python_wam_arg_setup(Arity, Setup) :-
	numlist(1, Arity, Indices),
	maplist([I, S]>>format(string(S),
		'    set_reg(state, ~w, a~w)', [I, I]), Indices, Lines),
	atomic_list_concat(Lines, '\n', Setup).

%% wam_code_to_python_instructions(+WamCode, +PredIndicator, -InstrLiterals, -LabelLiterals)
%  Parse WAM text code into Python instruction literals and label assignments.
wam_code_to_python_instructions(WamCode, _PredIndicator, InstrLiterals, LabelLiterals) :-
	atom_string(WamCode, WamStr),
	split_string(WamStr, "\n", "", Lines),
	wam_lines_to_python(Lines, 0, InstrParts, LabelParts),
	atomic_list_concat(InstrParts, '\n', InstrLiterals),
	atomic_list_concat(LabelParts, '\n', LabelLiterals).

wam_lines_to_python([], _, [], []).
wam_lines_to_python([Line|Rest], PC, Instrs, Labels) :-
	%% Quote-respecting tokeniser: the naive `split_string` on whitespace
	%% broke any atom token containing a space (e.g. `':- p'`), splitting
	%% it across multiple parts and causing wam_line_to_python_literal/2
	%% to silently emit `# SKIP: ...` instead of the real put_constant.
	%% wam_text_parser:wam_tokenize_line/2 honours the WAM-text
	%% single-quote convention.
	wam_tokenize_line(Line, CleanParts),
	(   CleanParts == []
	->  wam_lines_to_python(Rest, PC, Instrs, Labels)
	;   CleanParts = [First|_],
		(   % Label line: "pred/2:" or "L_label:"
			sub_string(First, _, 1, 0, ":")
		->  sub_string(First, 0, _, 1, LabelName),
			% Emit a __label__ pseudo-instruction so load_program can record the PC
			format(string(LabelEntry), '        ("__label__", "~w"),', [LabelName]),
			Labels = [LabelEntry|RestLabels],
			Instrs = [LabelEntry|RestInstrs],
			wam_lines_to_python(Rest, PC, RestInstrs, RestLabels)
		;   % Instruction line
			(   wam_line_to_python_literal(CleanParts, PyInstr)
			->  format(string(InstrEntry), '        ~w,', [PyInstr]),
				NPC is PC + 1,
				Instrs = [InstrEntry|RestInstrs],
				wam_lines_to_python(Rest, NPC, RestInstrs, Labels)
			;   % An indexing hint (switch_on_*) may stay a comment: the
				% try/retry chain after it is the full dispatch, and T6
				% turns switch_on_constant back into an instruction.
				% Any other untranslated instruction would silently
				% vanish from the program, so it is an error.
				CleanParts = [Op0|_],
				(   python_skippable_op(Op0) -> true
				;   throw(error(unsupported_instruction_tokens(CleanParts),
				                wam_lines_to_python/4))
				),
				atomic_list_concat(CleanParts, " ", LineStr),
				format(string(InstrEntry), '        # SKIP: ~w', [LineStr]),
				NPC is PC + 1,
				Instrs = [InstrEntry|RestInstrs],
				wam_lines_to_python(Rest, NPC, RestInstrs, Labels)
			)
		)
	).

% ============================================================================
% PHASE 6: compile_wam_runtime_to_python
% ============================================================================

%% compile_wam_runtime_to_python(+Options, -PythonCode)
%  Return the packaged static runtime source.
%
%  Historically this predicate generated a second WAM runtime from bindings,
%  which drifted from the WamRuntime.py copied into real generated projects.
%  Keep this API as a read-through compatibility layer so callers and tests see
%  the same runtime that write_wam_python_project/3 packages.
compile_wam_runtime_to_python(_Options, PythonCode) :-
	static_runtime_source_path(SrcPath),
	read_file_to_string(SrcPath, PythonCode, []).


% ============================================================================
% ISO Error Configuration And Rewrite Plumbing
% ============================================================================
%
% The reusable helpers (option resolution, mode lookup, config-file
% loader, multi-module warning, item-level rewrite, audit walker)
% live in src/unifyweaver/core/iso_errors.pl and are imported via
% use_module at the top of this file.  What stays here:
%   - Python key tables (multifile facts asserted into iso_errors),
%     including read/read_term/read_term_from_atom which only Python
%     supports via the runtime-parser substrate.
%   - Text-level rewrite + plans wrapper.
%   - wam_python_iso_audit/3 itself plus its parse-lines helpers.

% Multifile dispatch tables -- assert into iso_errors so the shared
% mode/audit helpers see our entries.
iso_errors:iso_errors_default_to_iso("is/2", "is_iso/2").
iso_errors:iso_errors_default_to_iso(">/2", ">_iso/2").
iso_errors:iso_errors_default_to_iso("</2", "<_iso/2").
iso_errors:iso_errors_default_to_iso(">=/2", ">=_iso/2").
iso_errors:iso_errors_default_to_iso("=</2", "=<_iso/2").
iso_errors:iso_errors_default_to_iso("=:=/2", "=:=_iso/2").
iso_errors:iso_errors_default_to_iso("=\\=/2", "=\\=_iso/2").
iso_errors:iso_errors_default_to_iso("succ/2", "succ_iso/2").
iso_errors:iso_errors_default_to_iso("read_term_from_atom/2", "read_term_from_atom_iso/2").
iso_errors:iso_errors_default_to_iso("read_term_from_atom/3", "read_term_from_atom_iso/3").
iso_errors:iso_errors_default_to_iso("read/1", "read_iso/1").
iso_errors:iso_errors_default_to_iso("read_term/1", "read_term_iso/1").
iso_errors:iso_errors_default_to_iso("read/2", "read_iso/2").

iso_errors:iso_errors_default_to_lax("is/2", "is_lax/2").
iso_errors:iso_errors_default_to_lax(">/2", ">_lax/2").
iso_errors:iso_errors_default_to_lax("</2", "<_lax/2").
iso_errors:iso_errors_default_to_lax(">=/2", ">=_lax/2").
iso_errors:iso_errors_default_to_lax("=</2", "=<_lax/2").
iso_errors:iso_errors_default_to_lax("=:=/2", "=:=_lax/2").
iso_errors:iso_errors_default_to_lax("=\\=/2", "=\\=_lax/2").
iso_errors:iso_errors_default_to_lax("succ/2", "succ_lax/2").
iso_errors:iso_errors_default_to_lax("read_term_from_atom/2", "read_term_from_atom_lax/2").
iso_errors:iso_errors_default_to_lax("read_term_from_atom/3", "read_term_from_atom_lax/3").
iso_errors:iso_errors_default_to_lax("read/1", "read_lax/1").
iso_errors:iso_errors_default_to_lax("read_term/1", "read_term_lax/1").
iso_errors:iso_errors_default_to_lax("read/2", "read_lax/2").

%% iso_errors_rewrite_plans(+Config, +Plans0, -Plans)
%  Python-specific pred_plan wrapper: applies iso_errors_rewrite_text
%  to each pred_plan(Pred, Arity, WamRepr, wam) plan's WAM text, then
%  refreshes the structured items used by interpreter-mode codegen.
iso_errors_rewrite_plans(Config, Plans0, Plans) :-
	maplist(iso_errors_rewrite_plan(Config), Plans0, Plans).

iso_errors_rewrite_plan(Config, pred_plan(Pred, Arity, Wam0, wam), pred_plan(Pred, Arity, Wam, wam)) :-
	!,
	(   Wam0 = wam_items(text(WamText0), _Items0)
	->  iso_errors_rewrite_text(Config, Pred/Arity, WamText0, WamText),
	    python_wam_text_plan(WamText, Wam)
	;   Wam0 = wam_items(items_only, Items0)
	->  iso_errors_rewrite(Config, Pred/Arity, Items0, Items),
	    python_wam_items_plan(Items, Wam)
	;   wam_plan_text(Wam0, WamText0)
	->  iso_errors_rewrite_text(Config, Pred/Arity, WamText0, WamText),
	    python_wam_text_plan(WamText, Wam)
	).
iso_errors_rewrite_plan(_, Plan, Plan).

%% iso_errors_rewrite_text(+Config, +PI, +WamText, -RewrittenText)
iso_errors_rewrite_text(Config, PI, WamText, RewrittenText) :-
	iso_errors_mode_for(Config, PI, Mode),
	(   Mode == false,
	    \+ iso_errors_has_lax_entries
	->  RewrittenText = WamText
	;   atom_string(WamText, S),
		split_string(S, "\n", "", Lines),
		maplist(iso_errors_rewrite_line(Mode), Lines, RewrittenLines),
		atomic_list_concat(RewrittenLines, '\n', RewrittenText)
	).

iso_errors_has_lax_entries :- iso_errors:iso_errors_default_to_lax(_, _), !.

% Rewrite one line via the shared items pipeline. Tokenize the line
% with the shared quote-aware tokenizer, recognise it to a structured
% WAM item, apply the shared item-level ISO rewrite, and splice the
% new key back into the original line.
%
% iso_errors_rewrite_item/3 (in core/iso_errors) is the single source
% of truth for the builtin_call / put_structure / call / execute key
% swaps — this target no longer carries its own per-shape text rules.
% All four rewritable shapes carry the key as their first argument, so
% arg(1, ...) extracts old/new keys generically.
%
% Splicing rather than re-printing the recognised item preserves the
% original whitespace byte-for-byte, so existing text output is
% unaffected. Any failure along the chain (unrecognised line, key not
% in the ISO/lax tables, splice miss) falls through to OutLine = Line.
iso_errors_rewrite_line(Mode, Line, OutLine) :-
	(   wam_tokenize_line(Line, Tokens),
	    wam_recognise_instruction(Tokens, Item0),
	    iso_errors_rewrite_item(Mode, Item0, Item1),
	    Item0 \== Item1,
	    arg(1, Item0, OldKey),
	    arg(1, Item1, NewKey),
	    iso_errors_splice_line(Line, OldKey, NewKey, OutLine)
	->  true
	;   OutLine = Line
	).

% Kept: the audit (iso_errors_audit_classify_line/2) still uses this to
% strip the trailing comma from a builtin_call key token.
iso_errors_clean_key_token(Token0, Token) :-
	(   string_concat(Token, ",", Token0)
	->  true
	;   Token = Token0
	).

iso_errors_splice_line(Line, Key, NewKey, OutLine) :-
	sub_string(Line, Before, KLen, _After, Key),
	string_length(Key, KLen),
	sub_string(Line, 0, Before, _, Pre),
	PostStart is Before + KLen,
	sub_string(Line, PostStart, _, 0, Post),
	string_concat(Pre, NewKey, T1),
	string_concat(T1, Post, OutLine), !.

%% wam_python_iso_audit(+Predicates, +Options, -Audit)
wam_python_iso_audit(Predicates, Options, Audit) :-
	iso_errors_resolve_options(Options, Config),
	findall(audit(PI, Mode, Sites), (
		member(P, Predicates),
		iso_errors_audit_normalise_pi(P, PI),
		iso_errors_mode_for(Config, PI, Mode),
		iso_errors_audit_predicate(PI, Mode, Sites)
	), Audit).

iso_errors_audit_predicate(PI, Mode, Sites) :-
	(   catch(
		    ( iso_errors_audit_wam_for_pi(PI, WamText),
		      iso_errors_audit_parse_lines(WamText, Items)
		    ),
		    _, fail)
	->  iso_errors_audit_walk(Items, 0, Mode, [], SitesRev),
		reverse(SitesRev, Sites)
	;   Sites = []
	).

iso_errors_audit_wam_for_pi(Module:Pred/Arity, WamText) :- !,
	compile_predicate_to_wam(Module:Pred/Arity, [], WamText).
iso_errors_audit_wam_for_pi(Pred/Arity, WamText) :-
	compile_predicate_to_wam(Pred/Arity, [], WamText).

iso_errors_audit_parse_lines(WamText, Items) :-
	atom_string(WamText, S),
	split_string(S, "\n", "", Lines),
	maplist(iso_errors_audit_parse_one, Lines, MaybeItems),
	exclude(==(skip), MaybeItems, Items).

iso_errors_audit_parse_one(Line, Item) :-
	split_string(Line, " \t", " \t", Parts0),
	exclude(==(""), Parts0, Parts),
	iso_errors_audit_classify_line(Parts, Item).

iso_errors_audit_classify_line([], skip).
iso_errors_audit_classify_line([Tok], label) :-
	string_concat(_, ":", Tok), !.
iso_errors_audit_classify_line(["builtin_call", Key0 | _], builtin_call(Key, 0)) :- !,
	iso_errors_clean_key_token(Key0, Key).
iso_errors_audit_classify_line(_, other).

wam_python_iso_audit_report([]).
wam_python_iso_audit_report([audit(PI, Mode, Sites)|Rest]) :-
	format('~w [~w]~n', [PI, Mode]),
	(   Sites == []
	->  format('  (no builtin_call sites)~n', [])
	;   forall(member(site(PC, Orig, Res, Src, Flip), Sites),
	           format('  pc=~w  ~w -> ~w  (~w)  flip-changes=~w~n',
	                  [PC, Orig, Res, Src, Flip]))
	),
	wam_python_iso_audit_report(Rest).

% ============================================================================
% PHASE 7: Project Generation
% ============================================================================

%% write_wam_python_project(+Predicates, +Options, +ProjectDir)
%  Generates a runnable Python WAM project in ProjectDir.
%
%  Generated files:
%    - wam_runtime.py   — WAM runtime copied from wam_python_runtime/
%    - predicates.py    — compiled predicates (via compile_wam_predicate_to_python/4)
%    - main.py          — entry point: parses argv, runs a named predicate,
%                         prints register results
%    - __init__.py      — empty; marks the directory as a Python package
%
%  Options recognised:
%    module_name(Name)  — Python module name (default: 'wam_generated')
%    project_dir(Dir)   — overridden by ProjectDir argument
%    emit_mode(Mode)    — interpreter (default) or lowered
%    parallel(true)     — emit a __main__ block that calls run_parallel
%
%  Follows the same layout as write_wam_fsharp_project/3 in wam_fsharp_target.pl.
write_wam_python_project(Predicates, Options, ProjectDir) :-
	option(module_name(ModuleName), Options, 'wam_generated'),
	wam_target_runtime_parser(wam_python, Options, RuntimeParserMode),
	validate_python_runtime_parser_mode(Predicates, RuntimeParserMode),
	python_project_predicates(Predicates, RuntimeParserMode, ProjectPredicates),

	% Create directory structure
	make_directory_path(ProjectDir),

	% Copy static runtime
	copy_static_runtime(ProjectDir),

	% Generate __init__.py (makes directory a Python package)
	directory_file_path(ProjectDir, '__init__.py', InitPath),
	write_file(InitPath, ""),

	% Generate predicates.py
	compile_all_predicates(ProjectPredicates, [runtime_parser_mode(RuntimeParserMode)|Options], PredicatesCode),
	directory_file_path(ProjectDir, 'predicates.py', PredPath),
	write_file(PredPath, PredicatesCode),

	% Generate main.py — benchmark driver > parallel > plain
	(   option(benchmark(true), Options)
	->  generate_benchmark_main_py(Predicates, ModuleName, MainCode)
	;   option(parallel(true), Options)
	->  generate_parallel_main_py(Predicates, ModuleName, MainCode)
	;   generate_main_py(Predicates, ModuleName, MainCode)
	),
	directory_file_path(ProjectDir, 'main.py', MainPath),
	write_file(MainPath, MainCode),

	format('WAM Python project created at: ~w~n', [ProjectDir]),
	format('  Predicates compiled: ~w~n', [Predicates]).

%% copy_static_runtime(+ProjectDir)
%  Copy the static WamRuntime.py into the project directory.
%  Uses module source location for reliable path resolution.
copy_static_runtime(ProjectDir) :-
	directory_file_path(ProjectDir, 'wam_runtime.py', DestPath),
	static_runtime_source_path(SrcPath),
	copy_file(SrcPath, DestPath).

%% static_runtime_source_path(-SrcPath)
%  Resolve the packaged Python WAM runtime relative to this module.
static_runtime_source_path(SrcPath) :-
	source_file(wam_python_target:compile_step_wam_to_python(_,_), ThisFile),
	file_directory_name(ThisFile, ThisDir),
	directory_file_path(ThisDir, 'wam_python_runtime/WamRuntime.py', SrcPath),
	exists_file(SrcPath).

%% is_ffi_predicate(+Functor, +Arity, +Options)
%  True if this predicate is handled by a registered foreign predicate,
%  meaning we can skip WAM compilation and emit a direct execute_foreign call.
is_ffi_predicate(Functor, Arity, Options) :-
	option(foreign_predicates(FPs), Options, []),
	member(Functor/Arity, FPs).

%% compile_all_predicates(+Predicates, +Options, -Code)
%  Compile all predicates into Python code.
%  FFI-owned fact predicates are skipped (emit a direct foreign call stub).
compile_all_predicates([], _Options, "# No predicates compiled\n").
compile_all_predicates(Predicates, Options, Code) :-
	Predicates \= [],
	option(runtime_parser_mode(RuntimeParserMode), Options, none),
	python_runtime_parser_mode_literal(RuntimeParserMode, RuntimeParserModeCode),
	format(string(RuntimeParserLine), 'RUNTIME_PARSER = ~w~n~n',
	       [RuntimeParserModeCode]),
	iso_errors_resolve_options(Options, IsoConfig),
	iso_errors_warn_multi_module(IsoConfig, Predicates),
	plan_python_predicates(Predicates, Options, Plans0),
	iso_errors_rewrite_plans(IsoConfig, Plans0, Plans),
	lowered_route_set(Plans, Options, LoweredSet),
	maplist(compile_planned_predicate(Options, LoweredSet), Plans, PredCodes),
	% Collect function names for build_program() registry
	maplist(pred_func_name(Options), Predicates, FuncNames),
	build_program_func(FuncNames, BuildProgramCode),
	atomic_list_concat([
		'"""WAM-compiled predicates — generated by UnifyWeaver"""\n',
		'from wam_runtime import *\n',
		% Structure read/write-ctx helpers (underscore-prefixed, so not pulled in
		% by `import *`) used by the lowered emitter to build/match compounds with
		% the same model as the bytecode interpreter.
		'from wam_runtime import _begin_write_ctx, _write_ctx_put, _begin_read_ctx, _read_ctx_get, _read_ctx_skip, _is_cons_functor\n',
		'# WAM register index constants (A1..A128 = 1..128, X1..X128 = 129..256, Y1..Y128 = 301..428)\n',
		'globals().update({f\"A{i}\": i for i in range(1, 129)})\n',
		'globals().update({f\"X{i}\": 128 + i for i in range(1, 129)})\n',
		'globals().update({f\"Y{i}\": 300 + i for i in range(1, 129)})\n',
		RuntimeParserLine
		| PredCodes
	], '\n\n', PredSection),
	atomic_list_concat([PredSection, '\n\n', BuildProgramCode], Code).

python_runtime_parser_mode_literal(none,
	'{"kind": "none", "entry": None, "source": None}') :- !.
python_runtime_parser_mode_literal(native(Entry), Code) :-
	!,
	format(string(Code),
	       '{"kind": "native", "entry": "~w", "source": None}',
	       [Entry]).
python_runtime_parser_mode_literal(compiled(SourceModule), Code) :-
	format(string(Code),
	       '{"kind": "compiled", "entry": None, "source": "~w"}',
	       [SourceModule]).

python_project_predicates(Predicates, compiled(prolog_term_parser), ProjectPredicates) :-
	!,
	python_runtime_parser_predicates(ParserPredicates),
	append(Predicates, ParserPredicates, Combined),
	sort(Combined, ProjectPredicates).
python_project_predicates(Predicates, _RuntimeParserMode, Predicates).

python_runtime_parser_predicates(Predicates) :-
	findall(prolog_term_parser:Name/Arity,
		(   current_predicate(prolog_term_parser:Name/Arity),
			functor(Head, Name, Arity),
			once(clause(prolog_term_parser:Head, _)),
			\+ predicate_property(prolog_term_parser:Head, imported_from(_))
		),
		Raw),
	sort(Raw, Predicates).

validate_python_runtime_parser_mode(Predicates, none) :-
	!,
	(   python_predicates_parser_dependency(Predicates, Pred, Builtin)
	->  throw(error(permission_error(use, runtime_parser, Builtin),
	                context(write_wam_python_project/3,
	                        parser_disabled_for_predicate(Pred))))
	;   true
	).
validate_python_runtime_parser_mode(_Predicates, _Mode).

python_predicates_parser_dependency(Predicates, Pred, Builtin) :-
	member(Pred, Predicates),
	python_predicate_clause(Pred, _Head, Body),
	parser_dependent_body_goal(Body, Builtin),
	!.

python_predicate_clause(Module:Name/Arity, Head, Body) :-
	!,
	functor(Head, Name, Arity),
	clause(Module:Head, Body).
python_predicate_clause(Name/Arity, Head, Body) :-
	functor(Head, Name, Arity),
	clause(user:Head, Body).

plan_python_predicates(Predicates, Options, Plans) :-
	maplist(plan_python_predicate(Options), Predicates, Plans).

plan_python_predicate(Options, _Module:Pred/Arity-WamText,
                      pred_plan(Pred, Arity, Wam, Kind)) :- !,
	(   is_ffi_predicate(Pred, Arity, Options)
	->  Kind = ffi,
	    Wam = ''
	;   python_wam_text_plan(WamText, Wam),
	    Kind = wam
	).
plan_python_predicate(Options, Module:Pred/Arity,
                      pred_plan(Pred, Arity, Wam, Kind)) :- !,
	(   is_ffi_predicate(Pred, Arity, Options)
	->  Kind = ffi,
	    Wam = ''
	;   python_plan_compile_predicate(Options, Module:Pred/Arity, Wam)
	->  Kind = wam
	;   Wam = '',
	    Kind = missing
	).
plan_python_predicate(Options, Pred/Arity-WamText, pred_plan(Pred, Arity, Wam, Kind)) :- !,
	(   is_ffi_predicate(Pred, Arity, Options)
	->  Kind = ffi,
	    Wam = ''
	;   python_wam_text_plan(WamText, Wam),
	    Kind = wam
	).
plan_python_predicate(Options, Pred/Arity, pred_plan(Pred, Arity, Wam, Kind)) :-
	(   is_ffi_predicate(Pred, Arity, Options)
	->  Kind = ffi,
	    Wam = ''
	;   python_plan_compile_predicate(Options, Pred/Arity, Wam)
	->  Kind = wam
	;   Wam = '',
	    Kind = missing
	).

python_plan_compile_predicate(Options, PredIndicator, Wam) :-
	python_wam_emit_ir_mode(Options, IrMode),
	(   IrMode = wam_text
	->  compile_predicate_to_wam_text(PredIndicator, [ite_use_y_level(true), called_aggregates([])], WamText),
	    python_wam_text_plan(WamText, Wam)
	;   (IrMode = wam_items_bridge ; IrMode = wam_items_native)
	->  compile_predicate_to_wam_items(PredIndicator, [ite_use_y_level(true), called_aggregates([])], Items),
	    python_wam_items_plan(Items, Wam)
	).

python_wam_emit_ir_mode(Options, IrMode) :-
	(   option(emit_mode(lowered), Options)
	->  EmitMode = lowered
	;   EmitMode = interpreter
	),
	wam_ir_mode(wam_python, EmitMode, Options, IrMode),
	(   IrMode == direct_target
	->  throw(error(domain_error(wam_python_ir_mode, direct_target),
	                python_plan_compile_predicate/3))
	;   true
	).

python_wam_text_plan(WamText, wam_items(text(WamText), Items)) :-
	wam_text_to_items(WamText, Items).

python_wam_items_plan(Items, wam_items(items_only, Items)).

wam_plan_text(wam_items(text(WamText), _Items), WamText) :- !.
wam_plan_text(wam_items(items_only, _Items), _) :- !, fail.
wam_plan_text(WamText, WamText).

wam_plan_items(wam_items(_Source, Items), Items) :- !.
wam_plan_items(WamText, Items) :-
	wam_text_to_items(WamText, Items).

lowered_route_set(Plans, Options, LoweredSet) :-
	(   option(emit_mode(lowered), Options)
	->  findall(Pred/Arity,
	        ( member(pred_plan(Pred, Arity, Wam, wam), Plans),
	          lowered_candidate_wam(Wam)
	        ),
	        Candidates0),
	    sort(Candidates0, Candidates),
	    fix_lowered_route_set(Candidates, Plans, Options, LoweredSet)
	;   LoweredSet = []
	).

lowered_candidate_wam(Wam) :-
	wam_plan_text(Wam, WamText),
	(   parse_wam_text_py(WamText, Instrs),
	    is_deterministic_pred_py(Instrs)
	;   py_structured_clause1(WamText, _)    % soft-cut if-then-else / \+ / once
	;   py_multi_clause_n(WamText, _)        % T4: multi-clause, all clauses lowered
	;   py_multi_clause_1(WamText, _)        % T3: multi-clause clause-1 fast path
	).

fix_lowered_route_set(Current, Plans, Options, Final) :-
	include(lowered_route_supported(Plans, Options, Current), Current, Next0),
	sort(Next0, Next),
	(   Next == Current
	->  Final = Next
	;   fix_lowered_route_set(Next, Plans, Options, Final)
	).

lowered_route_supported(Plans, Options, Current, Pred/Arity) :-
	member(pred_plan(Pred, Arity, Wam, wam), Plans),
	wam_plan_text(Wam, WamText),
	parse_wam_text_py(WamText, Instrs),
	findall(CalleePred/CalleeArity, direct_wam_call(Instrs, CalleePred/CalleeArity), Calls0),
	sort(Calls0, Calls),
	forall(member(CalleePred/CalleeArity, Calls),
	    ( whole_predicate_lowering(Plans, Current, CalleePred/CalleeArity)
	    ; is_ffi_predicate(CalleePred, CalleeArity, Options)
	    ; \+ planned_predicate(Plans, CalleePred/CalleeArity)
	    )).

%% whole_predicate_lowering(+Plans, +Current, +Pred/Arity) is semidet.
%  True when Pred/Arity is lowered as a COMPLETE predicate (T1 deterministic
%  single clause, or T2 structured if-then-else) — its pred_* function captures
%  the whole predicate, so a lowered caller may invoke it directly. A T3
%  predicate (py_multi_clause_1, clause-1 fast path only) is deliberately
%  excluded: its pred_* runs clause 1 alone, with clauses 2+ reachable only via
%  the interpreter's call_lowered fallback. So a predicate that directly calls a
%  T3 predicate must NOT be lowered itself — it stays in the bytecode
%  interpreter and reaches the T3 predicate (and its fallback) through a normal
%  bytecode call.
whole_predicate_lowering(Plans, Current, Pred/Arity) :-
	member(Pred/Arity, Current),
	member(pred_plan(Pred, Arity, Wam, wam), Plans),
	wam_plan_text(Wam, WamText),
	(   parse_wam_text_py(WamText, Instrs), is_deterministic_pred_py(Instrs)
	;   py_structured_clause1(WamText, _)
	).

planned_predicate(Plans, Pred/Arity) :-
	member(pred_plan(Pred, Arity, _WamCode, Kind), Plans),
	Kind \= missing.

direct_wam_call(Instrs, Pred/Arity) :-
	member(Instr, Instrs),
	(   Instr = call(PredStr, ArityStr)
	;   Instr = call_foreign(PredStr, ArityStr)
	),
	pred_string_indicator(PredStr, ArityStr, Pred/Arity).
direct_wam_call(Instrs, Pred/Arity) :-
	member(execute(PredStr), Instrs),
	pred_string_indicator(PredStr, _ArityStr, Pred/Arity).

pred_string_indicator(PredStr, ArityStr, Pred/Arity) :-
	atom_string(PredAtom, PredStr),
	(   sub_atom(PredAtom, B, 1, _, '/')
	->  sub_atom(PredAtom, 0, B, _, Pred),
	    B1 is B + 1,
	    sub_atom(PredAtom, B1, _, 0, ArityAtom),
	    atom_number(ArityAtom, Arity)
	;   Pred = PredAtom,
	    atom_string(ArityAtom0, ArityStr),
	    atom_number(ArityAtom0, Arity)
	).

compile_planned_predicate(Options, LoweredSet, pred_plan(Pred, Arity, Wam, Kind), PredCode) :-
	(   Kind = ffi
	->  compile_ffi_stub_predicate(Pred, Arity, Options, PredCode)
	;   Kind = missing
	->  atom_string(Pred, PredStr),
	    format(string(PredCode), '# Could not compile ~w/~w to WAM\n', [PredStr, Arity])
	;   member(Pred/Arity, LoweredSet)
	->  wam_plan_text(Wam, WamText),
	    compile_lowered_wam_predicate_to_python(Pred/Arity, WamText, Options, PredCode)
	;   option(emit_mode(lowered), Options)
	->  wam_plan_items(Wam, Items),
	    compile_wam_predicate_items_to_python(Pred/Arity, Items, [registrar_prefix(register_)|Options], PredCode)
	;   wam_plan_items(Wam, Items),
	    compile_wam_predicate_items_to_python(Pred/Arity, Items, Options, PredCode)
	).

%% pred_func_name(+Options, +PredSpec, -FuncName)
%  Get the Python function name for a predicate (for build_program registry).
pred_func_name(Options, _Module:Pred/Arity, FuncName) :- !,
	pred_registrar_func_name(Options, Pred/Arity, FuncName).
pred_func_name(Options, _Module:Pred/Arity-_, FuncName) :- !,
	pred_registrar_func_name(Options, Pred/Arity, FuncName).
pred_func_name(Options, Pred/Arity-_, FuncName) :- !,
	pred_registrar_func_name(Options, Pred/Arity, FuncName).
pred_func_name(Options, Pred/Arity, FuncName) :-
	pred_registrar_func_name(Options, Pred/Arity, FuncName).

pred_registrar_func_name(Options, Pred/Arity, RegistrarName) :-
	python_func_name(Pred/Arity, FuncName),
	(   option(emit_mode(lowered), Options)
	->  atom_concat(register_, FuncName, RegistrarName)
	;   RegistrarName = FuncName
	).

%% build_program_func(+FuncNames, -Code)
%  Emit a build_program(raw_program) function that calls all pred_* registrars.
build_program_func(FuncNames, Code) :-
	maplist([N, Line]>>format(atom(Line), '    ~w(raw_program)', [N]),
		FuncNames, Lines),
	atomic_list_concat(Lines, '\n', Body),
	format(string(Code),
'def build_program(raw_program=None):\n    if raw_program is None:\n        raw_program = {}\n~w\n    return raw_program\n',
	[Body]).

compile_one_predicate(Options, _Module:PredSpec, PredCode) :-
	!,
	compile_one_predicate(Options, PredSpec, PredCode).
compile_one_predicate(Options, Pred/Arity-WamCode, PredCode) :-
	(   is_ffi_predicate(Pred, Arity, Options)
	->  compile_ffi_stub_predicate(Pred, Arity, Options, PredCode)
	;   option(emit_mode(lowered), Options),
	    compile_lowered_wam_predicate_to_python(Pred/Arity, WamCode, Options, PredCode)
	->  true
	;   option(emit_mode(lowered), Options)
	->  compile_wam_predicate_to_python(Pred/Arity, WamCode, [registrar_prefix(register_)|Options], PredCode)
	;   compile_wam_predicate_to_python(Pred/Arity, WamCode, Options, PredCode)
	).
compile_one_predicate(Options, Pred/Arity, PredCode) :-
	(   is_ffi_predicate(Pred, Arity, Options)
	->  compile_ffi_stub_predicate(Pred, Arity, Options, PredCode)
	;   (   compile_predicate_to_wam(Pred/Arity, [called_aggregates([])], WamCode)
		->  compile_one_predicate(Options, Pred/Arity-WamCode, PredCode)
		;   atom_string(Pred, PredStr),
			format(string(PredCode),
				'# Could not compile ~w/~w to WAM\n', [PredStr, Arity])
		)
	).

%% compile_ffi_stub_predicate(+Pred, +Arity, -Code)
%  Emit a registration function that inserts a call_foreign stub into raw_program.
compile_ffi_stub_predicate(Pred, Arity, PredCode) :-
	compile_ffi_stub_predicate(Pred, Arity, [], PredCode).

compile_ffi_stub_predicate(Pred, Arity, Options, PredCode) :-
	atom_string(Pred, PredStr),
	python_func_name(Pred/Arity, FuncName),
	(   option(emit_mode(lowered), Options)
	->  atom_concat(register_, FuncName, RegistrarName)
	;   RegistrarName = FuncName
	),
	format(atom(LabelKey), '~w/~w', [PredStr, Arity]),
	format(string(PredCode),
'def ~w(raw_program):
    """Register FFI stub for ~w/~w — dispatches via call_foreign."""
    raw_program["~w"] = (
        ("call_foreign", "~w", ~w),
        ("proceed",),
    )
', [RegistrarName, PredStr, Arity, LabelKey, PredStr, Arity]).

%% generate_main_py(+Predicates, +ModuleName, -Code)
%  Generate a main.py entry point.
generate_main_py(_Predicates, ModuleName, Code) :-
	format(string(Code),
'"""~w — WAM-to-Python entry point (generated by UnifyWeaver)"""
import sys
from wam_runtime import *
from predicates import *

def _init_query_args(query, state):
    try:
        arity = int(query.rsplit("/", 1)[1])
    except (IndexError, ValueError):
        return
    for i in range(1, arity + 1):
        if get_reg(state, i) is None:
            set_reg(state, i, state.fresh_var())

def main():
    state = WamState()
    # Build a raw program dict from predicates, then flatten + pre-resolve
    raw_program = build_program()
    code, labels = load_program(raw_program)
    # Run a user-specified query
    if len(sys.argv) > 1:
        query = sys.argv[1]
        if query in labels:
            _init_query_args(query, state)
            if run_wam(code, labels, query, state):
                results = []
                for i in range(1, 11):
                    val = get_reg(state, i)
                    if val is not None:
                        results.append((i, val))
                for i, r in results:
                    print(f"A{i} = {repr(r)}")
            else:
                print("false.")
        else:
            print(f"Unknown predicate: {query}")
            sys.exit(1)
    else:
        print("Usage: python main.py <predicate_name>")
        sys.exit(1)

if __name__ == "__main__":
    main()
', [ModuleName]).

%% generate_parallel_main_py(+Predicates, +ModuleName, -Code)
%  Generate a main.py entry point that uses run_parallel for concurrent seeds.
generate_parallel_main_py(_Predicates, ModuleName, Code) :-
	format(string(Code),
'"""~w — WAM-to-Python parallel entry point (generated by UnifyWeaver)"""
import sys
from wam_runtime import *
from predicates import *

def main():
    # Build a raw program dict from predicates, then flatten + pre-resolve
    raw_program = build_program()
    code, labels = load_program(raw_program)

    # Define seeds — each seed is a list of initial register values
    seeds = [
        [Atom("query")],
    ]

    # Run seeds in parallel (ProcessPoolExecutor, falls back to threads)
    max_workers = 0  # 0 = use cpu_count
    results = run_parallel(code, labels, sys.argv[1] if len(sys.argv) > 1 else "query", seeds, max_workers)
    for i, res in enumerate(results):
        if res is not None:
            print(f"Seed {i}: {res}")
        else:
            print(f"Seed {i}: false.")

if __name__ == "__main__":
    main()
', [ModuleName]).

%% generate_benchmark_main_py(+Predicates, +ModuleName, -Code)
%  Generate a main.py benchmark driver that:
%    1. Loads TSV facts from a data directory (argv[1])
%    2. Registers category_parent/2 as a foreign predicate backed by the TSV dict
%    3. Runs the effective_distance query with Stopwatch timing
%    4. Outputs query_ms / total_ms compatible with the cross-target benchmark table
generate_benchmark_main_py(_Predicates, ModuleName, Code) :-
	format(string(Code),
'"""~w — WAM benchmark driver (generated by UnifyWeaver)"""
import sys
import os
import csv
import time
from wam_runtime import *
from predicates import *


def load_tsv_pairs(path):
    """Load a two-column TSV (with header row) into dict: key -> [val, ...]"""
    result = {}
    if not os.path.exists(path):
        return result
    with open(path, newline=\'\', encoding=\'utf-8\') as f:
        reader = csv.reader(f, delimiter=\'\t\')
        next(reader, None)  # skip header row
        for row in reader:
            if len(row) >= 2:
                k, v = row[0], row[1]
                result.setdefault(k, []).append(v)
    return result


def load_single_column(path):
    """Load a one-column TSV (with header row) into a list."""
    result = []
    if not os.path.exists(path):
        return result
    with open(path, newline=\'\', encoding=\'utf-8\') as f:
        reader = csv.reader(f, delimiter=\'\t\')
        next(reader, None)  # skip header row
        for row in reader:
            if row:
                result.append(row[0])
    return result


def register_category_parent(category_parents):
    """Register category_parent/2 as a foreign predicate backed by TSV dict."""
    def category_parent_foreign(args, state, resume_ip=-1):
        child = deref(args[0], state)
        if not isinstance(child, Atom):
            return False
        parents = category_parents.get(child.name, [])
        if not parents:
            return False
        # Push a choice point for each extra parent using closure-based continuations.
        # Each closure unifies A2 with its parent and returns resume_ip.
        for p in reversed(parents[1:]):
            parent_atom = make_atom(p)
            def make_cont(pa, rip):
                def cont(s):
                    v = deref(get_reg(s, 2), s)
                    if unify(v, pa, s):
                        return rip
                    return -1
                return cont
            push_choice_point(state, 2, make_cont(parent_atom, resume_ip))
        # Unify A2 with the first parent
        return unify(get_reg(state, 2), make_atom(parents[0]), state)
    register_foreign(\'category_parent\', 2, category_parent_foreign)


def run_benchmark(data_dir, n_reps):
    t0 = time.perf_counter()

    # Load TSV facts
    category_parents = load_tsv_pairs(os.path.join(data_dir, \'category_parent.tsv\'))
    article_categories = load_tsv_pairs(os.path.join(data_dir, \'article_category.tsv\'))
    roots = load_single_column(os.path.join(data_dir, \'root_categories.tsv\'))
    root = roots[0] if roots else \'Physics\'

    load_ms = int((time.perf_counter() - t0) * 1000)
    print(f\'load_ms={load_ms}\', file=sys.stderr)

    # Register foreign predicates
    register_category_parent(category_parents)

    # Pre-flatten category_parent pairs once (used for indexed-table init below).
    category_parent_pairs = [
        (child, p) for child, parents in category_parents.items() for p in parents
    ]

    # Build WAM program via predicates.build_program()
    raw_program = build_program()
    code, labels = load_program(raw_program)

    # Collect seeds: all article -> category mappings
    seeds = []
    for article, cats in article_categories.items():
        for cat in cats:
            seeds.append((article, cat, root))
    if not seeds:
        seeds = [(\'test\', root, root)]

    setup_ms = int((time.perf_counter() - t0) * 1000)
    query_pred = \'category_ancestor$effective_distance_sum_selected/3\'
    print(f\'setup_ms={setup_ms} queryPred={query_pred}\', file=sys.stderr)

    best_query_ms = None
    n_solutions = 0
    for rep in range(1, n_reps + 1):
        t_q = time.perf_counter()
        rep_solutions = 0
        for (article, cat, rt) in seeds:
            state = WamState()
            # Rust-parity: populate indexed fact table for O(1) category_parent/2
            # lookups consumed by call_indexed_atom_fact2 / base_category_ancestor*.
            register_indexed_atom_fact2_pairs(state, \'category_parent/2\', category_parent_pairs)
            set_reg(state, 1, make_atom(cat))
            set_reg(state, 2, make_atom(rt))
            set_reg(state, 3, state.fresh_var())
            try:
                ok = run_wam(code, labels, query_pred, state)
                if ok:
                    rep_solutions += 1
            except Exception:
                pass
        q_ms = int((time.perf_counter() - t_q) * 1000)
        print(f\'rep={rep} query_ms={q_ms} seeds={len(seeds)} solutions={rep_solutions}\', file=sys.stderr)
        if best_query_ms is None or q_ms < best_query_ms:
            best_query_ms = q_ms
        n_solutions = rep_solutions

    total_ms = int((time.perf_counter() - t0) * 1000)
    print(f\'query_ms={best_query_ms} seeds={len(seeds)} solutions={n_solutions} reps={n_reps}\')
    print(f\'total_ms={total_ms}\')


def main():
    if len(sys.argv) < 2:
        print(\'Usage: python main.py <data_dir> [n_reps]\', file=sys.stderr)
        sys.exit(1)
    data_dir = sys.argv[1]
    n_reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    run_benchmark(data_dir, n_reps)


if __name__ == \'__main__\':
    main()
', [ModuleName]).

%% write_file(+Path, +Content)
%  Write content to a file. The runtime and generated modules embed UTF-8
%  characters (arrows / dashes in comments and docstrings), so the stream
%  is opened as UTF-8 regardless of the process locale (POSIX/ASCII in many
%  CI containers) — otherwise write/2 raises an encoding error.
write_file(Path, Content) :-
	setup_call_cleanup(
		open(Path, write, Stream, [encoding(utf8)]),
		write(Stream, Content),
		close(Stream)).
