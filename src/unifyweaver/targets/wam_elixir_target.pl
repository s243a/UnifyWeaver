:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% wam_elixir_target.pl - WAM-to-Elixir Transpilation Target
%
% Transpiles WAM runtime to Elixir source code.
% Phase 2: WAM instructions → case arms (Elixir pattern match)
% Phase 3: Helper functions → Elixir def bodies
%
% WAM state uses Elixir structs with immutable updates:
%   %WamState{pc: 1, cp: :halt, regs: %{}, heap: [], trail: [],
%             choice_points: [], stack: [], code: [], labels: %{}}

:- module(wam_elixir_target, [
    compile_step_wam_to_elixir/2,       % +Options, -Code
    compile_wam_helpers_to_elixir/2,     % +Options, -Code
    compile_wam_runtime_to_elixir/2,     % +Options, -Code
    compile_wam_predicate_to_elixir/4,   % +Pred/Arity, +WamCode, +Options, -Code
    write_wam_elixir_project/3,          % +Predicates, +Options, +ProjectDir
    wam_elixir_case/2,                   % +InstrName, -ElixirCode
    wam_elixir_resolve_emit_mode/2,      % +Options, -Mode
    % ISO errors plumbing (PR #3) — see WAM_ELIXIR_GAPS_SPECIFICATION.md
    % §3 PR #3. Key tables shipped empty so all predicates below are
    % no-op rewrites; the first ISO-aware builtin lands in PR #4.
    iso_errors_resolve_options/2,        % +Options, -Config
    iso_errors_load_config/2,            % +File, -Config
    iso_errors_mode_for/3,               % +Config, +PI, -Mode
    iso_errors_warn_multi_module/2,      % +Config, +Predicates
    iso_errors_rewrite/4,                % +Config, +PI, +Items0, -Items
    iso_errors_rewrite_text/4,           % +Config, +PI, +WamText, -RewrittenText
    wam_elixir_iso_audit/3,              % +Predicates, +Options, -Audit
    wam_elixir_iso_audit_report/1        % +Audit
]).

:- use_module(library(lists)).
:- use_module(library(option)).
:- use_module(library(filesex), [make_directory_path/1, directory_file_path/3]).
:- use_module('../core/template_system').
:- use_module('../bindings/elixir_wam_bindings').
:- use_module('../targets/wam_target', [compile_predicate_to_wam/3]).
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
:- use_module('wam_text_parser',
              [ wam_tokenize_line/2,
                wam_recognise_instruction/2,
                wam_text_to_items/2
              ]).
:- use_module('../targets/wam_elixir_utils', [camel_case/2, elixir_scope_cuts/4]).
:- use_module('../core/recursive_kernel_detection',
              [detect_recursive_kernel/4, kernel_config/2]).
:- use_module('wam_elixir_lowered_emitter', [lower_predicate_to_elixir/4]).
:- use_module('wam_elixir_utils', [reg_id/2, clean_comma/2, is_label_part/1, camel_case/2, parse_arity/2]).
:- use_module(wam_runtime_parser_capability, [
    parser_dependent_body_goal/2,
    wam_target_runtime_parser/3
]).

:- discontiguous wam_elixir_case/2.

%% wam_elixir_resolve_emit_mode(+Options, -Mode)
wam_elixir_resolve_emit_mode(Options, Mode) :-
    (   option(emit_mode(M), Options)
    ->  Mode = M
    ;   Mode = interpreter
    ).

%% wam_elixir_emit_ir_mode(+Options, +EmitMode, -IrMode) is det.
%  Elixir interpreter mode can consume shared WAM items through the bridge.
%  Lowered mode remains text-backed because its classifiers and emitter still
%  analyse WAM text directly.
wam_elixir_emit_ir_mode(Options, EmitMode, IrMode) :-
    wam_ir_mode(wam_elixir, EmitMode, Options, IrMode),
    (   IrMode == direct_target
    ->  throw(error(domain_error(wam_elixir_ir_mode, direct_target),
                    wam_elixir_emit_ir_mode/3))
    ;   IrMode == wam_items_native
    ->  throw(error(existence_error(wam_ir_mode, wam_items_native),
                    wam_elixir_emit_ir_mode/3))
    ;   true
    ).

% ============================================================================
% PHASE 2: WAM Instructions → Elixir case arms
% ============================================================================

%% compile_step_wam_to_elixir(+Options, -Code)
%  Generates the step/2 function with a case expression on instruction tuples.
compile_step_wam_to_elixir(_Options, Code) :-
    findall(Arm, compile_elixir_step_arm(Arm), Arms),
    atomic_list_concat(Arms, '\n\n', ArmsCode),
    format(string(Code),
'  @doc "Execute a single WAM instruction, returning updated state or :fail"
  def step(state, instr) do
    case instr do
~w

      _ -> :fail
    end
  end', [ArmsCode]).

compile_elixir_step_arm(ArmCode) :-
    wam_elixir_case(InstrName, BodyCode),
    format(string(ArmCode), '      # ~w\n~w', [InstrName, BodyCode]).

% --- Head Unification Instructions ---

wam_elixir_case(get_constant,
'      {:get_constant, c, ai} ->
        val = Map.get(state.regs, ai)
        cond do
          constant_match?(val, c) ->
            %{state | pc: state.pc + 1}
          match?({:unbound, _}, val) ->
            state
            |> trail_binding(ai)
            |> put_reg(ai, c)
            |> Map.put(:pc, state.pc + 1)
          true -> :fail
        end').

wam_elixir_case(get_variable,
'      {:get_variable, xn, ai} ->
        val = Map.get(state.regs, ai)
        state
        |> trail_binding(xn)
        |> put_reg(xn, val)
        |> Map.put(:pc, state.pc + 1)').

wam_elixir_case(get_value,
'      {:get_value, xn, ai} ->
        val_a = deref_var(state, Map.get(state.regs, ai))
        val_x = get_reg(state, xn)
        case unify(state, val_a, val_x) do
          {:ok, new_state} -> %{new_state | pc: new_state.pc + 1}
          :fail -> :fail
        end').

wam_elixir_case(get_structure,
'      {:get_structure, fn_name, arity, ai} ->
        val = Map.get(state.regs, ai)
        cond do
          match?({:unbound, _}, val) ->
            addr = state.heap_len
            args_at = addr + 1
            # RESERVE the argument cells up front. Write mode used to
            # append each argument at heap_len as it arrived, which
            # assumes the term stays contiguous. A NESTED term breaks
            # that: its own functor cell is allocated at heap_len, in
            # the middle of the enclosing term arg region, so the
            # enclosing tail landed above the nested term and the cons
            # cell was never completed. Reserving means a nested term
            # allocated later goes ABOVE these cells and every argument
            # still lands in its own slot. Same fix as the C runtime
            # WamArgCtx stack.
            reserved =
              Enum.reduce(0..(arity - 1)//1,
                          Map.put(state.heap, addr, {:str, fn_name}),
                          fn i, h ->
                            Map.put(h, args_at + i,
                                    {:unbound, {:heap_ref, args_at + i}})
                          end)
            base =
              state
              |> Map.put(:heap, reserved)
              |> Map.put(:heap_len, args_at + arity)
            # Bind the VARIABLE the register held, not merely the
            # register slot. In a clause head, ai is the callee A slot
            # while the variable inside it belongs to the CALLER, so
            # overwriting only the register left the caller output
            # unbound: cbuild_one(X, [tk(X)|[]]) built the term and
            # threw it away. unify handles both unbound spellings
            # (heap_ref cell and register id) and trails the binding.
            bound =
              case unify(base, val, {:ref, addr}) do
                {:ok, st} -> st
                :fail -> base
              end
            bound
            |> trail_binding(ai)
            |> Map.put(:regs, Map.put(bound.regs, ai, {:ref, addr}))
            |> Map.put(:stack, [{:write_ctx, args_at, arity} | bound.stack])
            |> Map.put(:pc, state.pc + 1)
          match?({:ref, _}, val) ->
            {:ref, addr} = val
            step_get_structure_ref(state, fn_name, arity, addr)
          true -> :fail
        end').

wam_elixir_case(get_list,
'      {:get_list, ai} ->
        val = Map.get(state.regs, ai)
        cond do
          match?({:unbound, _}, val) ->
            addr = state.heap_len
            args_at = addr + 1
            # Head and tail cells reserved up front; see get_structure.
            reserved =
              state.heap
              |> Map.put(addr, {:str, "./2"})
              |> Map.put(args_at, {:unbound, {:heap_ref, args_at}})
              |> Map.put(args_at + 1, {:unbound, {:heap_ref, args_at + 1}})
            base =
              state
              |> Map.put(:heap, reserved)
              |> Map.put(:heap_len, args_at + 2)
            # Same caller-output binding as get_structure above.
            bound =
              case unify(base, val, {:ref, addr}) do
                {:ok, st} -> st
                :fail -> base
              end
            bound
            |> trail_binding(ai)
            |> Map.put(:regs, Map.put(bound.regs, ai, {:ref, addr}))
            |> Map.put(:stack, [{:write_ctx, args_at, 2} | bound.stack])
            |> Map.put(:pc, state.pc + 1)
          match?({:ref, _}, val) ->
            {:ref, addr} = val
            step_get_structure_ref(state, "./2", 2, addr)
          is_list(val) ->
            %{state | stack: [{:unify_ctx, val} | state.stack], pc: state.pc + 1}
          true -> :fail
        end').

% --- Body Construction Instructions ---

wam_elixir_case(put_constant,
'      {:put_constant, c, ai} ->
        %{state | regs: Map.put(state.regs, ai, c), pc: state.pc + 1}').

wam_elixir_case(put_variable,
'      {:put_variable, xn, ai} ->
        fresh = {:unbound, make_ref()}
        state
        |> trail_binding(xn)
        |> put_reg(xn, fresh)
        |> put_reg(ai, fresh)
        |> Map.put(:pc, state.pc + 1)').

wam_elixir_case(put_value,
'      {:put_value, xn, ai} ->
        val = get_reg(state, xn)
        state
        |> trail_binding(ai)
        |> Map.put(:regs, Map.put(state.regs, ai, val))
        |> Map.put(:pc, state.pc + 1)').

wam_elixir_case(put_structure,
'      {:put_structure, fn_name, arity, ai} ->
        addr = state.heap_len
        new_heap = Map.put(state.heap, addr, {:str, fn_name})
        state
        |> trail_binding(ai)
        |> Map.put(:regs, Map.put(state.regs, ai, {:ref, addr}))
        |> Map.put(:heap, new_heap)
        |> Map.put(:heap_len, addr + 1)
        |> Map.put(:stack, [{:write_ctx, arity} | state.stack])
        |> Map.put(:pc, state.pc + 1)').

wam_elixir_case(put_list,
'      {:put_list, ai} ->
        addr = state.heap_len
        new_heap = Map.put(state.heap, addr, {:str, "./2"})
        state
        |> trail_binding(ai)
        |> Map.put(:regs, Map.put(state.regs, ai, {:ref, addr}))
        |> Map.put(:heap, new_heap)
        |> Map.put(:heap_len, addr + 1)
        |> Map.put(:stack, [{:write_ctx, 2} | state.stack])
        |> Map.put(:pc, state.pc + 1)').

wam_elixir_case(set_variable,
'      {:set_variable, xn} ->
        addr = state.heap_len
        fresh = {:unbound, {:heap_ref, addr}}
        new_heap = Map.put(state.heap, addr, fresh)
        state
        |> put_reg(xn, fresh)
        |> Map.put(:heap, new_heap)
        |> Map.put(:heap_len, addr + 1)
        |> Map.put(:pc, state.pc + 1)').

wam_elixir_case(set_value,
'      {:set_value, xn} ->
        val = get_reg(state, xn)
        addr = state.heap_len
        %{state | heap: Map.put(state.heap, addr, val), heap_len: addr + 1, pc: state.pc + 1}').

wam_elixir_case(set_constant,
'      {:set_constant, c} ->
        addr = state.heap_len
        %{state | heap: Map.put(state.heap, addr, c), heap_len: addr + 1, pc: state.pc + 1}').

% --- Unification Instructions ---

wam_elixir_case(unify_variable,
'      {:unify_variable, xn} ->
        step_unify_variable(state, xn)').

wam_elixir_case(unify_value,
'      {:unify_value, xn} ->
        step_unify_value(state, xn)').

wam_elixir_case(unify_constant,
'      {:unify_constant, c} ->
        step_unify_constant(state, c)').

% --- Control Flow Instructions ---

wam_elixir_case(call,
'      # Fast path: label pre-resolved at codegen to integer PC.
      {:call, target_pc, _n} when is_integer(target_pc) ->
        %{state | pc: target_pc, cp: state.pc + 1, cut_point: state.choice_points}
      # Meta-call call/N — caught BEFORE label lookup so the
      # "call/N" string is dispatched as the meta-call, not
      # treated as a missing user predicate. The `n` field IS
      # the total arity (= 1 base goal + extras), matching the
      # WAM compiler''s emission convention.
      {:call, "call/" <> _, total_arity} ->
        dispatch_call_meta(state, total_arity, state.pc + 1)
      # catch/3 + throw/1 (PR #2). Same caught-before-label-lookup
      # pattern as call/N — the dispatched goal is handled by
      # execute_catch / execute_throw runtime helpers (see
      # WAM_ELIXIR_GAPS_SPECIFICATION.md PR #2).
      {:call, "catch/3", 3} ->
        execute_catch(%{state | cp: state.pc + 1})
      {:call, "throw/1", 1} ->
        execute_throw(state)
      # Fallback: unresolved string label (cross-module/orphan).
      {:call, p, _n} when is_binary(p) ->
        case Map.get(state.labels, p) do
          nil -> :fail
          target_pc ->
            %{state | pc: target_pc, cp: state.pc + 1, cut_point: state.choice_points}
        end').

wam_elixir_case(execute,
'      # Fast path: label pre-resolved at codegen to integer PC.
      {:execute, target_pc} when is_integer(target_pc) ->
        %{state | pc: target_pc, cut_point: state.choice_points}
      # Tail-position meta-call call/N. Total arity comes from
      # the op-name suffix (Execute carries no arity field).
      # Integer.parse/1 instead of String.to_integer/1 so a
      # malformed opcode (corrupted instr stream) fails cleanly
      # rather than raising ArgumentError.
      {:execute, "call/" <> arity_str} ->
        case Integer.parse(arity_str) do
          {total_arity, ""} -> dispatch_call_meta(state, total_arity, state.cp)
          _ -> :fail
        end
      # Tail-position catch/3 + throw/1 (PR #2).
      {:execute, "catch/3"} ->
        execute_catch(state)
      {:execute, "throw/1"} ->
        execute_throw(state)
      # Fallback: unresolved string label.
      {:execute, p} when is_binary(p) ->
        case Map.get(state.labels, p) do
          nil -> :fail
          target_pc -> %{state | pc: target_pc, cut_point: state.choice_points}
        end').

wam_elixir_case(proceed,
'      :proceed ->
        %{state | pc: state.cp}').

wam_elixir_case(allocate,
'      {:allocate, _n} ->
        # Save caller\'s Y-regs in the new env so the callee can freely
        # use Y-reg slots (ids 201-299) without clobbering the caller.
        # Y-regs live in their own state field, so swap is O(1).
        # The env also keeps the clause\'s cut barrier (see `cut_to_clause/1`).
        new_env = %{cp: state.cp, y_regs_saved: state.y_regs, cut_point: state.cut_point}
        %{state | stack: [new_env | state.stack], y_regs: %{}, pc: state.pc + 1}').

wam_elixir_case(deallocate,
'      :deallocate ->
        case state.stack do
          [env | rest] ->
            # Discard current frame\'s Y-regs and restore the caller\'s.
            %{state | cp: env.cp, stack: rest,
              y_regs: Map.get(env, :y_regs_saved, %{}), pc: state.pc + 1}
          _ -> %{state | pc: state.pc + 1}
        end').

% --- Choice Point Instructions ---

% M147: if-then-else commit. cut_ite pops the ITE guard choice point
% pushed by the condition's try_me_else; previously this instruction
% reached the step/2 catch-all (:fail), so the condition never
% committed and a failing then-branch backtracked into the else
% branch (the M144 bug class). jump transfers to the continuation
% label after the then-branch.
wam_elixir_case(cut_ite,
'      :cut_ite ->
        case state.choice_points do
          [_guard | rest] -> %{state | choice_points: rest, pc: state.pc + 1}
          [] -> %{state | pc: state.pc + 1}
        end').

% The commit of the construct whose try_me_else has this target (see
% elixir_scope_cuts/4).
wam_elixir_case(cut_to_guard,
'      {:cut_to_guard, target, keep} ->
        target = if is_integer(target), do: target, else: resolve_label(state, target)
        state |> cut_to_guard(target, keep) |> Map.put(:pc, state.pc + 1)').

wam_elixir_case(jump,
'      {:jump, target} when is_integer(target) ->
        %{state | pc: target}
      {:jump, label} when is_binary(label) ->
        %{state | pc: resolve_label(state, label)}').

wam_elixir_case(try_me_else,
'      # Fast path: label pre-resolved at codegen to integer PC.
      {:try_me_else, target} when is_integer(target) ->
        cp = %{pc: target, regs: state.regs, y_regs: state.y_regs,
               heap: state.heap, heap_len: state.heap_len,
               cp: state.cp, trail: state.trail, trail_len: state.trail_len, stack: state.stack}
        %{state | choice_points: [cp | state.choice_points], pc: state.pc + 1}
      # Fallback: unresolved string label.
      {:try_me_else, label} when is_binary(label) ->
        target = resolve_label(state, label)
        cp = %{pc: target, regs: state.regs, y_regs: state.y_regs,
               heap: state.heap, heap_len: state.heap_len,
               cp: state.cp, trail: state.trail, trail_len: state.trail_len, stack: state.stack}
        %{state | choice_points: [cp | state.choice_points], pc: state.pc + 1}').

wam_elixir_case(retry_me_else,
'      # Fast path: label pre-resolved at codegen to integer PC.
      {:retry_me_else, target} when is_integer(target) ->
        case state.choice_points do
          [_old | rest] ->
            cp = %{pc: target, regs: state.regs, y_regs: state.y_regs,
                   heap: state.heap, heap_len: state.heap_len,
                   cp: state.cp, trail: state.trail, trail_len: state.trail_len, stack: state.stack}
            %{state | choice_points: [cp | rest], pc: state.pc + 1}
          _ -> %{state | pc: state.pc + 1}
        end
      # Fallback: unresolved string label.
      {:retry_me_else, label} when is_binary(label) ->
        target = resolve_label(state, label)
        case state.choice_points do
          [_old | rest] ->
            cp = %{pc: target, regs: state.regs, y_regs: state.y_regs,
                   heap: state.heap, heap_len: state.heap_len,
                   cp: state.cp, trail: state.trail, trail_len: state.trail_len, stack: state.stack}
            %{state | choice_points: [cp | rest], pc: state.pc + 1}
          _ -> %{state | pc: state.pc + 1}
        end').

wam_elixir_case(trust_me,
'      :trust_me ->
        case state.choice_points do
          [_ | rest] -> %{state | choice_points: rest, pc: state.pc + 1}
          _ -> %{state | pc: state.pc + 1}
        end').

% --- Indexing Instructions ---

wam_elixir_case(switch_on_constant,
'      {:switch_on_constant, entries} ->
        step_switch_on_constant(state, entries)').

% --- Builtin Instructions ---

wam_elixir_case(builtin_call,
'      {:builtin_call, op, arity} ->
        execute_builtin(state, op, arity)').

% ============================================================================
% PHASE 3: Helper functions → Elixir def bodies
% ============================================================================

%% compile_wam_helpers_to_elixir(+Options, -Code)
compile_wam_helpers_to_elixir(_Options, Code) :-
    compile_run_loop_to_elixir(RunCode),
    compile_backtrack_to_elixir(BTCode),
    compile_unwind_trail_to_elixir(UnwindCode),
    compile_utility_helpers_to_elixir(UtilCode),
    compile_aggregate_helpers_to_elixir(AggCode),
    atomic_list_concat([RunCode, '\n\n', BTCode, '\n\n', UnwindCode, '\n\n', UtilCode, '\n\n', AggCode], Code).

compile_run_loop_to_elixir(Code) :-
    format(string(Code),
'  @doc "Main fetch-step-backtrack loop"
  def run(state) do
    cond do
      state.pc == :halt -> {:ok, state}
      true ->
        instr = fetch(state)
        case step(state, instr) do
          :fail ->
            case backtrack(state) do
              :fail -> :fail
              {:ok, new_state} -> run(new_state)
            end
          new_state -> run(new_state)
        end
    end
  end

  defp fetch(state) do
    elem(state.code, state.pc - 1)
  end', []).

compile_backtrack_to_elixir(Code) :-
    format(string(Code),
'  @doc """
  `!`: drop the choice points pushed since the clause\'s predicate was
  entered, its own next clauses included. The barrier is in the clause\'s
  env frame; the compiler gives every clause with a cut one.

  An aggregate frame above the barrier means that the cut is written inside
  a findall/3 goal of this clause. It is local to that goal, and the frame
  has to stay for the aggregate to finish.

  The barrier is counted, not restored: a list saved earlier can hold an
  aggregate frame without the answers collected since.
  """
  def cut_to_clause(state) do
    barrier =
      case Enum.find(state.stack, &is_map/1) do
        %{cut_point: saved} -> saved
        _ -> state.cut_point
      end

    excess = length(state.choice_points) - length(barrier)
    %{state | choice_points: drop_choice_points(state.choice_points, excess)}
  end

  defp drop_choice_points([cp | rest], n) when n > 0 and not is_map_key(cp, :agg_type),
    do: drop_choice_points(rest, n - 1)
  defp drop_choice_points(cps, _n), do: cps

  @doc """
  The commit of an if-then-else, a negation or once/1: drop the choice point
  its try_me_else pushed and all newer ones. With `keep`, for a cut inside a
  condition, that choice point itself stays. It is named by `guard` in
  lowered code and by its target pc in the interpreter.
  """
  def cut_to_guard(state, guard, keep) do
    case find_guard(state.choice_points, guard) do
      nil -> raise "cut: the choice point of #{inspect(guard)} is gone before its commit"
      [_ | rest] when not keep -> %{state | choice_points: rest}
      cps -> %{state | choice_points: cps}
    end
  end

  defp find_guard([], _guard), do: nil
  defp find_guard([%{guard: guard} | _] = cps, guard), do: cps
  defp find_guard([%{pc: guard} | _] = cps, guard), do: cps
  defp find_guard([_ | rest], guard), do: find_guard(rest, guard)

  @doc "Restore from most recent choice point"
  def backtrack(state) do
    case state.choice_points do
      [] -> :fail
      [cp | rest] ->
        # Aggregate frames are popped via finalise_aggregate/4 instead
        # of the ordinary unwind/restore path: they have no failure
        # target (cp.pc is nil) and need to bind the accumulator into
        # :agg_result_reg before resuming via :agg_return_cp.
        #
        # In Tier-2 parallel-branch context (branch_mode: true), the
        # branchs PARENT agg CP returns its local accum to the parent
        # instead of finalising — the parent merges branch contributions
        # before finalising on its own state. The parent agg CP is
        # tagged with :branch_sentinel at branch entry (Phase 4d);
        # NESTED agg CPs pushed by inner findalls inside the branchs
        # clause body lack the sentinel and finalise normally. Without
        # this distinction, a nested findalls accum would leak up as
        # the branchs return value. See branch_backtrack/1 and
        # WAM_ELIXIR_TIER2_FINDALL_PHASE4.md sections 4 and 4.6.
        case Map.get(cp, :agg_type) do
          nil ->
            backtrack_ordinary(state, cp, rest)
          agg_type ->
            cond do
              Map.get(state, :branch_mode, false) and
                  Map.get(cp, :branch_sentinel, false) ->
                {:branch_exhausted, Enum.reverse(Map.get(cp, :agg_accum, []))}
              true ->
                finalise_aggregate(state, cp, rest, agg_type)
            end
        end
    end
  end

  defp backtrack_ordinary(state, cp, rest) do
    # cp.trail_len is the mark — unwind all entries pushed after that.
    state = state
    |> unwind_trail(cp.trail_len)
    |> Map.put(:pc, cp.pc)
    |> Map.put(:regs, cp.regs)
    |> Map.put(:y_regs, Map.get(cp, :y_regs, %{}))
    |> Map.put(:heap, cp.heap)
    |> Map.put(:heap_len, cp.heap_len)
    |> Map.put(:cp, cp.cp)
    |> Map.put(:stack, cp.stack)
    |> Map.put(:trail, cp.trail)
    |> Map.put(:trail_len, cp.trail_len)
    |> Map.put(:choice_points, rest)
    # For the choice point of a clause, `rest` is what there was when the
    # predicate was entered: the barrier that the next clause has to save.
    |> Map.put(:cut_point, rest)

    cond do
      is_function(cp.pc) ->
        # The retried clause may throw {:fail, thrown_state} (its own
        # guards failed, with CPs accumulated during its body) or
        # {:return, result} (it succeeded). Translate back into the
        # {:ok, state} | :fail contract so the caller does not need to
        # know about clause-local control flow.
        try do
          cp.pc.(state)
        catch
          {:fail, thrown_state} -> backtrack(thrown_state)
          {:return, result} -> result
        end

      match?({:fact_stream, _, _}, cp.pc) ->
        # Phase-B fact-stream CP: resume iteration over the remaining
        # tail of the fact list. The snapshot already restored regs /
        # trail / heap to their pre-unify state, so resume_fact_stream
        # just needs to attempt the next fact.
        {:fact_stream, remaining, arity} = cp.pc
        try do
          resume_fact_stream(state, remaining, arity)
        catch
          {:fail, thrown_state} -> backtrack(thrown_state)
          {:return, result} -> result
        end

      match?({:agg_next_group, _, _}, cp.pc) ->
        {:agg_next_group, remaining, outputs} = cp.pc
        [group | more] = remaining
        # The snapshot is the state from before the first group was bound.
        state =
          if more != [] do
            next_cp = %{cp | pc: {:agg_next_group, more, outputs}}
            %{state | choice_points: [next_cp | rest]}
          else
            state
          end
        try do
          state = bind_aggregate_outputs(state, outputs, group)
          state.cp.(state)
        catch
          {:fail, thrown_state} -> backtrack(thrown_state)
          {:return, result} -> result
        end

      true ->
        {:ok, state}
    end
  end', []).

compile_unwind_trail_to_elixir(Code) :-
    format(string(Code),
'  @doc "Undo register bindings back to trail mark"
  def unwind_trail(state, mark) do
    # mark is the trail_len when the choice point was created.
    # Newest entries are at the head of state.trail.
    curr_len = state.trail_len
    if curr_len <= mark do
      state
    else
      drop_n = curr_len - mark
      entries_to_undo = Enum.take(state.trail, drop_n)
      new_trail = Enum.drop(state.trail, drop_n)

      Enum.reduce(entries_to_undo, %{state | trail: new_trail, trail_len: mark}, fn {key, old_val}, s ->
        case key do
          {:heap_ref, addr} ->
             val = if old_val == :not_set, do: {:unbound, {:heap_ref, addr}}, else: old_val
             %{s | heap: Map.put(s.heap, addr, val)}
          _ ->
             if is_integer(key) and key >= 201 and key < 300 do
               new_yr = if old_val == :not_set, do: Map.delete(s.y_regs, key), else: Map.put(s.y_regs, key, old_val)
               %{s | y_regs: new_yr}
             else
               new_regs = if old_val == :not_set, do: Map.delete(s.regs, key), else: Map.put(s.regs, key, old_val)
               %{s | regs: new_regs}
             end
        end
      end)
    end
  end', []).

compile_utility_helpers_to_elixir(Code) :-
    format(string(Code),
'  def trail_binding(state, {:heap_ref, addr} = key) do
    old = Map.get(state.heap, addr, :not_set)
    %{state | trail: [{key, old} | state.trail], trail_len: state.trail_len + 1}
  end

  def trail_binding(state, key) do
    old =
      if is_integer(key) and key >= 201 and key < 300 do
        Map.get(state.y_regs, key, :not_set)
      else
        Map.get(state.regs, key, :not_set)
      end
    %{state | trail: [{key, old} | state.trail], trail_len: state.trail_len + 1}
  end

  def put_reg(state, reg, val) do
    if is_integer(reg) and reg >= 201 and reg < 300 do
      %{state | y_regs: Map.put(state.y_regs, reg, val)}
    else
      %{state | regs: Map.put(state.regs, reg, val)}
    end
  end

  # Raw reg lookup without deref. Use when you need the literal slot
  # value (for instance to pattern-match {:unbound, id} and trail-bind
  # through id). Routes Y-reg keys to state.y_regs.
  def get_reg_raw(state, reg) do
    if is_integer(reg) and reg >= 201 and reg < 300 do
      Map.get(state.y_regs, reg)
    else
      Map.get(state.regs, reg)
    end
  end

  def get_reg(state, reg) do
    val =
      if is_integer(reg) and reg >= 201 and reg < 300 do
        Map.get(state.y_regs, reg, {:unbound, reg})
      else
        Map.get(state.regs, reg, {:unbound, reg})
      end
    deref_var(state, val)
  end

  defp resolve_label(state, label) do
    target = Map.get(state.labels, label, state.pc)
    target
  end

  def parse_functor_arity(fn_name) do
    case String.split(fn_name, "/") do
      [_, arity_str] -> String.to_integer(arity_str)
      _ -> 0
    end
  end

  @doc """
  Partition a regs map into {y_regs, other_regs} by reg-id range.
  Y-registers use ids 201..299 (see wam_elixir_utils:reg_id/2).
  Used by allocate/deallocate to isolate Y-regs per env frame —
  without this, recursive calls to the same predicate clobber each
  other\'s permanents.
  """
  def split_y_regs(regs) do
    Enum.reduce(regs, {%{}, %{}}, fn {k, v}, {ys, others} ->
      if is_integer(k) and k >= 201 and k < 300 do
        {Map.put(ys, k, v), others}
      else
        {ys, Map.put(others, k, v)}
      end
    end)
  end

  @doc """
  Rematerialise output A-registers from the caller\'s saved unbound vars.
  Call after run(args) and after each next_solution/1 to get correct
  values in state.regs — during a clause the A-regs are used as scratch
  and may hold intermediate heap refs or foreign temporaries.
  """
  def materialise_args(state) do
    Enum.reduce(state.arg_vars, state, fn {i, v}, s ->
      %{s | regs: Map.put(s.regs, i, deref_var(s, v))}
    end)
  end

  @doc """
  Driver-facing next-solution helper: backtracks, then rematerialises
  the A-regs for caller-supplied unbound args. Returns {:ok, state} or
  :fail — matches the run/1 contract.
  """
  def next_solution(state) do
    result =
      try do
        backtrack(state)
      catch
        # No catch/3 for it: the query ends, as in run(args).
        {:wam_throw, term, _heap, _heap_len} ->
          IO.puts(:stderr, "Uncaught Prolog throw: #{inspect(term)}")
          :fail
      end

    case result do
      {:ok, s} -> {:ok, materialise_args(s)}
      other -> other
    end
  end

  @doc """
  Terminal continuation for CPS-lowered predicates. When a clause\'s
  `proceed` opcode runs, it tail-calls the continuation stored in
  state.cp. At the top level of a driver-initiated call, state.cp is
  this function — `run(args)` installs it before entering the clause
  chain. All it does is wrap the final state in the run/1 success
  contract.
  """
  def terminal_cp(state), do: {:ok, state}

  @doc """
  Phase-B fact-stream entry point. Called by an `inline_data`-layout
  predicate\'s `run/1` with the module\'s `@facts` literal. Iterates the
  list, attempts to unify each tuple with state.regs[1..arity], and on
  success pushes a fact-stream CP (shape `{:fact_stream, remaining,
  arity}`) so backtracking resumes at the next tuple. Emits the driver
  contract via state.cp — same as a CPS-lowered clause after a
  successful head unify.
  """
  def stream_facts(state, facts, arity) do
    resume_fact_stream(state, facts, arity)
  end

  @doc """
  Resume a fact-stream scan from the current list tail. Called both from
  `stream_facts/3` (initial call) and from `backtrack/1` (after popping
  a fact-stream CP). Empty list → `{:fail, state}` propagates to the
  caller; caller\'s outer catch routes to `backtrack`.
  """
  def resume_fact_stream(state, [], _arity), do: throw({:fail, state})
  def resume_fact_stream(state, [tuple | rest], arity) do
    trail_mark = state.trail_len
    case try_unify_fact_tuple(state, tuple, 1, arity) do
      {:ok, bound_state} ->
        # Push a CP snapshotting PRE-unify state. On later backtrack,
        # unwind_trail(trail_mark) rolls back any bindings we just made.
        cp = %{
          pc: {:fact_stream, rest, arity},
          regs: state.regs,
          y_regs: state.y_regs,
          heap: state.heap,
          heap_len: state.heap_len,
          cp: state.cp,
          trail: state.trail,
          trail_len: trail_mark,
          stack: state.stack
        }
        s_with_cp = %{bound_state | choice_points: [cp | bound_state.choice_points]}
        s_with_cp.cp.(s_with_cp)

      :fail ->
        # Partial unify may have bound regs before failing — roll back
        # to the pre-attempt trail mark so `rest` is tried on clean state.
        cleaned = unwind_trail(state, trail_mark)
        resume_fact_stream(cleaned, rest, arity)
    end
  end

  defp try_unify_fact_tuple(state, _tuple, i, arity) when i > arity, do: {:ok, state}
  defp try_unify_fact_tuple(state, tuple, i, arity) do
    element = elem(tuple, i - 1)
    case element do
      :_var ->
        # Head was a variable — any incoming value unifies trivially.
        try_unify_fact_tuple(state, tuple, i + 1, arity)

      value ->
        reg_val = deref_var(state, Map.get(state.regs, i))
        case reg_val do
          {:unbound, _} ->
            # Caller left this arg unbound. Bind it to the fact\'s value
            # via put_reg so the trail records it and the binding is
            # undoable on backtrack.
            {:unbound, id} = reg_val
            s2 = state
                 |> trail_binding(id)
                 |> put_reg(id, value)
            try_unify_fact_tuple(s2, tuple, i + 1, arity)

          bound when bound == value ->
            try_unify_fact_tuple(state, tuple, i + 1, arity)

          _ ->
            :fail
        end
    end
  end

  @doc "Read `len` consecutive heap cells starting at `start`."
  def heap_slice(_state, _start, 0), do: []
  def heap_slice(state, start, len) when len > 0 do
    Enum.map(0..(len - 1), fn i -> Map.get(state.heap, start + i) end)
  end

  @doc "Append `val` to the heap; returns {new_state, addr}."
  def heap_push(state, val) do
    addr = state.heap_len
    {%{state | heap: Map.put(state.heap, addr, val), heap_len: addr + 1}, addr}
  end

  # An unbound heap cell holds a SELF-reference: heap[addr] is
  # {:unbound, {:heap_ref, addr}}. A cell holding a heap_ref to a
  # DIFFERENT address is a var-var alias and must be followed --
  # the old `_addr` wildcard stopped on both, so an aliased variable
  # reported itself as unbound and the next binding overwrote the
  # alias instead of reaching its partner.
  #
  # {:write_hole, addr} is a register tag written by set_variable, not
  # a heap value. Reading the register follows the hole cell. put_structure
  # / put_list are the only ops that fill the hole; everyone else must
  # see the unbound (or whatever it has since been bound to).
  def deref_var(state, {:write_hole, addr}) do
    deref_var(state, {:unbound, {:heap_ref, addr}})
  end

  def deref_var(state, {:unbound, {:heap_ref, addr}} = ref) do
    case Map.get(state.heap, addr) do
      {:unbound, {:heap_ref, ^addr}} -> ref
      nil -> ref
      val -> deref_var(state, val)
    end
  end

  def deref_var(state, {:unbound, id}) do
    lookup =
      if is_integer(id) and id >= 201 and id < 300 do
        Map.get(state.y_regs, id)
      else
        Map.get(state.regs, id)
      end
    case lookup do
      nil -> {:unbound, id}
      {:unbound, ^id} -> {:unbound, id}
      val -> deref_var(state, val)
    end
  end
  def deref_var(_state, val), do: val

  def step_get_structure_ref(state, fn_name, arity, addr) do
    entry = Map.get(state.heap, addr)
    if step_get_structure_matches?(entry, fn_name) do
      args = heap_slice(state, addr + 1, arity)
      new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
      %{state | stack: [{:unify_ctx, args} | state.stack], pc: new_pc}
    else
      :fail
    end
  end

  # Functor match with cons-cell aliasing.
  #
  # ISO list functor aliases: "./2" and "[|]/2" are the same
  # cons-cell functor. put_list emits "./2"; put_structure [|]/2
  # emits "[|]/2". Without treating these as equivalent, a list
  # built piecewise (put_list head, put_structure [|]/2 for the
  # next cons) cannot be walked end-to-end by get_list — it
  # succeeds on the FIRST cell (./2) but fails on subsequent
  # cells ([|]/2). Surfaced by em/2 recursion through bagof/setof
  # in the member-enumerator follow-up.
  defp step_get_structure_matches?({:str, fn_name}, fn_name), do: true
  defp step_get_structure_matches?({:str, "./2"}, "[|]/2"), do: true
  defp step_get_structure_matches?({:str, "[|]/2"}, "./2"), do: true
  defp step_get_structure_matches?(_, _), do: false

  def step_unify_variable(state, xn) do
    case state.stack do
      [{:unify_ctx, [arg | rest]} | stack_rest] ->
        new_stack = if rest == [], do: stack_rest, else: [{:unify_ctx, rest} | stack_rest]
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        state |> trail_binding(xn) |> put_reg(xn, arg)
        |> Map.put(:stack, new_stack) |> Map.put(:pc, new_pc)
      # Reserved-cell form, pushed by get_structure / get_list write
      # mode: the destination address is carried so a nested term
      # allocated in between cannot displace the remaining arguments.
      [{:write_ctx, dest, n} | stack_rest] when n > 0 ->
        fresh = {:unbound, {:heap_ref, dest}}
        new_stack =
          if n == 1, do: stack_rest, else: [{:write_ctx, dest + 1, n - 1} | stack_rest]
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        state |> put_reg(xn, fresh)
        |> Map.put(:heap, Map.put(state.heap, dest, fresh))
        |> Map.put(:stack, new_stack) |> Map.put(:pc, new_pc)
      # Legacy append form, still used by put_structure / put_list. The
      # compiler emits nested puts args-first, so contiguity holds there.
      [{:write_ctx, n} | stack_rest] when n > 0 ->
        addr = state.heap_len
        fresh = {:unbound, {:heap_ref, addr}}
        new_stack = if n == 1, do: stack_rest, else: [{:write_ctx, n - 1} | stack_rest]
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        state |> put_reg(xn, fresh)
        |> Map.put(:heap, Map.put(state.heap, addr, fresh))
        |> Map.put(:heap_len, addr + 1)
        |> Map.put(:stack, new_stack) |> Map.put(:pc, new_pc)
      _ -> :fail
    end
  end

  def step_unify_value(state, xn) do
    val = get_reg(state, xn)
    case state.stack do
      [{:unify_ctx, [arg | rest]} | stack_rest] ->
        case unify(state, val, arg) do
          {:ok, new_state} ->
            new_stack = if rest == [], do: stack_rest, else: [{:unify_ctx, rest} | stack_rest]
            new_pc = if is_integer(new_state.pc), do: new_state.pc + 1, else: new_state.pc
            %{new_state | stack: new_stack, pc: new_pc}
          :fail -> :fail
        end
      [{:write_ctx, dest, n} | stack_rest] when n > 0 ->
        new_stack =
          if n == 1, do: stack_rest, else: [{:write_ctx, dest + 1, n - 1} | stack_rest]
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        %{state | heap: Map.put(state.heap, dest, val), stack: new_stack, pc: new_pc}
      [{:write_ctx, n} | stack_rest] when n > 0 ->
        new_stack = if n == 1, do: stack_rest, else: [{:write_ctx, n - 1} | stack_rest]
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        addr = state.heap_len
        %{state | heap: Map.put(state.heap, addr, val), heap_len: addr + 1, stack: new_stack, pc: new_pc}
      _ -> :fail
    end
  end

  def step_unify_constant(state, c) do
    case state.stack do
      [{:unify_ctx, [arg | rest]} | stack_rest] ->
        case unify(state, c, arg) do
          {:ok, new_state} ->
            new_stack = if rest == [], do: stack_rest, else: [{:unify_ctx, rest} | stack_rest]
            new_pc = if is_integer(new_state.pc), do: new_state.pc + 1, else: new_state.pc
            %{new_state | stack: new_stack, pc: new_pc}
          :fail -> :fail
        end
      [{:write_ctx, dest, n} | stack_rest] when n > 0 ->
        new_stack =
          if n == 1, do: stack_rest, else: [{:write_ctx, dest + 1, n - 1} | stack_rest]
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        %{state | heap: Map.put(state.heap, dest, c), stack: new_stack, pc: new_pc}
      [{:write_ctx, n} | stack_rest] when n > 0 ->
        new_stack = if n == 1, do: stack_rest, else: [{:write_ctx, n - 1} | stack_rest]
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        addr = state.heap_len
        %{state | heap: Map.put(state.heap, addr, c), heap_len: addr + 1, stack: new_stack, pc: new_pc}
      _ -> :fail
    end
  end

  defp step_switch_on_constant(state, entries) do
    val = get_reg(state, 1)
    cond do
      match?({:unbound, _}, val) -> %{state | pc: if(is_integer(state.pc), do: state.pc + 1, else: state.pc)}
      true ->
        # entries is expected to be a list of {key, label} or a map.
        map = if is_map(entries), do: entries, else: Map.new(entries)
        key = constant_lookup_key(val)
        case Map.get(map, key) do
          "default" -> %{state | pc: if(is_integer(state.pc), do: state.pc + 1, else: state.pc)}
          nil -> :fail
          label -> %{state | pc: resolve_label(state, label)}
        end
    end
  end

  def constant_match?("[]", []), do: true
  def constant_match?([], "[]"), do: true
  def constant_match?(a, b), do: a == b

  defp constant_lookup_key([]), do: "[]"
  defp constant_lookup_key(v), do: v

  @doc "Unify two WAM values"
  # Both operands are DEREFERENCED first. Without this, unify saw the
  # caller''s raw value -- typically a register still holding
  # {:unbound, {:heap_ref, addr}} for a cell that has since been
  # aliased to another variable -- and the first unbound branch
  # overwrote heap[addr] directly, silently discarding the alias. A
  # repeated variable in a head structure (csame(p(X, X), X)) is the
  # shape that exposes it: unify_value aliases slot 0 with slot 1, then
  # get_value binds slot 0 over the alias and slot 1 stays unbound.
  # unify_arg_list already derefd its args before recursing; doing it
  # here makes that redundant rather than load-bearing.
  def unify(state, v1_raw, v2_raw) do
    v1 = deref_var(state, v1_raw)
    v2 = deref_var(state, v2_raw)
    cond do
      v1 == v2 -> {:ok, state}
      constant_match?(v1, v2) -> {:ok, state}
      match?({:unbound, {:heap_ref, _addr}}, v1) ->
        {:unbound, {:heap_ref, addr}} = v1
        new_heap = Map.put(state.heap, addr, v2)
        new_state = state |> trail_binding({:heap_ref, addr})
        {:ok, %{new_state | heap: new_heap}}
      match?({:unbound, {:heap_ref, _addr}}, v2) ->
        {:unbound, {:heap_ref, addr}} = v2
        new_heap = Map.put(state.heap, addr, v1)
        new_state = state |> trail_binding({:heap_ref, addr})
        {:ok, %{new_state | heap: new_heap}}
      match?({:unbound, _}, v1) ->
        {:unbound, id} = v1
        new_state = state |> trail_binding(id) |> put_reg(id, v2)
        {:ok, new_state}
      match?({:unbound, _}, v2) ->
        {:unbound, id} = v2
        new_state = state |> trail_binding(id) |> put_reg(id, v1)
        {:ok, new_state}
      # Structural unification of two compound terms. Both args are
      # {:ref, addr} pointing to {:str, "name/arity"} heap cells.
      # If functors + arities match, walk arg lists pairwise. The
      # list functor aliases "./2" and "[|]/2" also count as a match
      # here, mirroring step_get_structure_ref/4. Args are derefd
      # against the LATEST state inside unify_arg_list so bindings
      # made by earlier arg unifies are visible to later ones.
      # Partial-fail leaves bindings in the trail; the callers
      # choice-point unwinds them via unwind_trail on backtrack —
      # same contract as every other unify branch.
      #
      # Without this clause, error(K, _) = error(type_error, ctx)
      # falls to the :fail arm even though the two compounds are
      # structurally compatible. That broke catch-pattern matching
      # with structured error/2 terms throughout PRs #2-#5; this
      # closes the gap.
      match?({:ref, _}, v1) and match?({:ref, _}, v2) ->
        {:ref, addr1} = v1
        {:ref, addr2} = v2
        case {Map.get(state.heap, addr1), Map.get(state.heap, addr2)} do
          {{:str, fn1}, {:str, fn2}} ->
            # Cons-cell functor aliasing: "./2" (put_list) and "[|]/2"
            # (put_structure) are the SAME ISO cons functor. The
            # get_structure match path already treats them as
            # equivalent via step_get_structure_matches?/2; this clause
            # must too, or a constructed list ("./2") fails to unify
            # against an already-ground list compound ("[|]/2") in a
            # clause head — e.g. capp([a],[b],[a,b]) returned false
            # while capp([a],[b],X), X=[a,b] succeeded.
            if fn1 == fn2 or step_get_structure_matches?({:str, fn1}, fn2) do
              arity = parse_functor_arity(fn1)
              args1 = heap_slice(state, addr1 + 1, arity)
              args2 = heap_slice(state, addr2 + 1, arity)
              unify_arg_list(state, args1, args2)
            else
              :fail
            end
          _ -> :fail
        end
      # An aggregate hands back lists and {:struct, f, args} tuples, not
      # heap cells. They unify with a heap term argument by argument.
      true ->
        case {compound_view(state, v1), compound_view(state, v2)} do
          {{fn1, args1}, {fn2, args2}} ->
            if fn1 == fn2 or step_get_structure_matches?({:str, fn1}, fn2) do
              unify_arg_list(state, args1, args2)
            else
              :fail
            end
          _ -> :fail
        end
    end
  end

  defp compound_view(_state, [h | t]), do: {"[|]/2", [h, t]}
  defp compound_view(_state, {:struct, functor, args}), do: {functor, args}
  defp compound_view(state, {:ref, addr}) do
    case Map.get(state.heap, addr) do
      {:str, functor} ->
        {functor, heap_slice(state, addr + 1, parse_functor_arity(functor))}
      _ -> nil
    end
  end
  defp compound_view(_state, _), do: nil

  # Walk two arg lists pairwise, threading state. Each arg is derefd
  # against the LATEST state so bindings made by earlier unifies are
  # visible. Returns {:ok, state} on success, :fail otherwise.
  defp unify_arg_list(state, [], []), do: {:ok, state}
  defp unify_arg_list(state, [a | as], [b | bs]) do
    a_d = deref_var(state, a)
    b_d = deref_var(state, b)
    case unify(state, a_d, b_d) do
      {:ok, new_state} -> unify_arg_list(new_state, as, bs)
      :fail -> :fail
    end
  end
  defp unify_arg_list(_, _, _), do: :fail

  @doc "Execute a builtin predicate"
  def execute_builtin(state, op, arity) do
    case {op, arity} do
      {op_key, 2} when op_key in ["is/2", "is_lax/2"] ->
        # is_lax/2 is an alias of is/2 — both fail silently on bad
        # eval. is_lax/2 exists as a separate dispatch key so user
        # code can write `is_lax(X, Expr)` to opt out of an
        # enclosing ISO-mode predicates rewrite (the three-forms
        # guarantee from WAM_ELIXIR_PARITY_PHILOSOPHY §5).
        #
        # eval_arith throws {:eval_error, _} on non-evaluable input.
        # Catch it here and convert to :fail so lax semantics match
        # ISO Prolog (silent failure). Without this wrap, bad RHS
        # would escape to the top-level run(args) wrapper and
        # surface as a CRASHED diagnostic — wrong for lax mode.
        expr = get_reg(state, 2)
        try do
          result = eval_arith(state, expr)
          lhs = get_reg(state, 1)
          new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
          cond do
            match?({:unbound, _}, lhs) ->
              id = case lhs do {:unbound, i} -> i end
              state
              |> trail_binding(id)
              |> put_reg(id, result)
              |> Map.put(:pc, new_pc)
            lhs == result -> %{state | pc: new_pc}
            true -> :fail
          end
        catch
          {:eval_error, _} -> :fail
        end
      {"is_iso/2", 2} ->
        # ISO-strict arithmetic. Three checks BEFORE eval so the
        # diagnostic captures the actual culprit shape:
        #   1. RHS contains unbound -> instantiation_error
        #   2. RHS has /0 or //0     -> evaluation_error(zero_divisor)
        #   3. eval_arith throws     -> type_error(evaluable, Culprit)
        # On success: bind/compare same as the lax body above.
        rhs_raw = get_reg(state, 2)
        cond do
          iso_term_contains_unbound(state, rhs_raw) ->
            {state2, err} = make_instantiation_error(state)
            throw_iso_error(state2, err)
          iso_term_has_zero_divide(state, rhs_raw) ->
            {state2, err} = make_evaluation_error(state, "zero_divisor")
            throw_iso_error(state2, err)
          true ->
            try do
              result = eval_arith(state, rhs_raw)
              lhs = get_reg(state, 1)
              new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
              cond do
                match?({:unbound, _}, lhs) ->
                  id = case lhs do {:unbound, i} -> i end
                  state
                  |> trail_binding(id)
                  |> put_reg(id, result)
                  |> Map.put(:pc, new_pc)
                lhs == result -> %{state | pc: new_pc}
                true -> :fail
              end
            catch
              {:eval_error, culprit} ->
                {state2, c} = iso_arith_culprit(state, culprit)
                {state3, err} = make_type_error(state2, "evaluable", c)
                throw_iso_error(state3, err)
            end
        end
      {"=/2", 2} ->
        # Body unification: X = Y. Reuses unify/3 — the same machinery
        # the WAM head-unification instructions call into. On success,
        # advance pc and keep the bindings; on failure, return :fail
        # so the surrounding catch can backtrack.
        v1 = get_reg(state, 1)
        v2 = get_reg(state, 2)
        case unify(state, v1, v2) do
          {:ok, new_state} ->
            new_pc = if is_integer(new_state.pc), do: new_state.pc + 1, else: new_state.pc
            %{new_state | pc: new_pc}
          :fail -> :fail
        end
      {"\\\\=/2", 2} ->
        # Body negation-of-unify (the \\=/2 op). Tests unify without
        # committing — Elixirs immutability means we just discard the
        # post-unify state on the success path. If unify succeeds the
        # two args *would* unify, so the goal fails; if unify fails,
        # the goal holds and we advance pc with the original
        # (untouched) state.
        v1 = get_reg(state, 1)
        v2 = get_reg(state, 2)
        case unify(state, v1, v2) do
          {:ok, _discarded} -> :fail
          :fail ->
            new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
            %{state | pc: new_pc}
        end
      {"==/2", 2} ->
        # Strict equality on the heap. terms_equal?/3 walks both sides
        # and records structure-address pairs already assumed equal, so
        # a cycle finishes (X = f(f(X)) and Y = f(Y) are one tree) and
        # distinct unbound variables stay unequal. deep_copy_value stays
        # the aggregate copier; this comparison does not call it.
        if terms_equal?(state, get_reg(state, 1), get_reg(state, 2)) do
          new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
          %{state | pc: new_pc}
        else
          :fail
        end
      {"\\\\==/2", 2} ->
        if terms_equal?(state, get_reg(state, 1), get_reg(state, 2)) do
          :fail
        else
          new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
          %{state | pc: new_pc}
        end
      {"fail/0", 0} ->
        # Explicit Prolog fail. The default-arm hardening below throws
        # {:unknown_builtin, ...} for un-handled ops; without an
        # explicit arm here, fail/0 would have hit the throw arm and
        # surface as a crash instead of an ordinary backtrack-driving
        # failure. (Pre-hardening, fail/0 worked accidentally because
        # the default arm returned :fail — same semantic, wrong reason.)
        :fail
      {"true/0", 0} ->
        # ISO `true` — succeeds unconditionally. Same default-arm
        # hardening reasoning as fail/0 above.
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        %{state | pc: new_pc}
      # M147: type-check builtins. These were absent from this table,
      # so any predicate calling var/1, nonvar/1, atom/1, etc. crashed
      # with {:unknown_builtin, ...} in every emit mode.
      {"var/1", 1} ->
        v = get_reg(state, 1)
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        if match?({:unbound, _}, v), do: %{state | pc: new_pc}, else: :fail
      {"nonvar/1", 1} ->
        v = get_reg(state, 1)
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        if match?({:unbound, _}, v), do: :fail, else: %{state | pc: new_pc}
      {"atom/1", 1} ->
        v = get_reg(state, 1)
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        if is_binary(v) or v == [], do: %{state | pc: new_pc}, else: :fail
      {"integer/1", 1} ->
        v = get_reg(state, 1)
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        if is_integer(v), do: %{state | pc: new_pc}, else: :fail
      {"number/1", 1} ->
        v = get_reg(state, 1)
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        if is_number(v), do: %{state | pc: new_pc}, else: :fail
      {"atomic/1", 1} ->
        v = get_reg(state, 1)
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        cond do
          match?({:unbound, _}, v) -> :fail
          is_binary(v) or is_number(v) or v == [] -> %{state | pc: new_pc}
          true -> :fail
        end
      # PR #5: arith compares — default form + _lax alias share one
      # arm per operator. eval_arith wrapped in try/catch so bad
      # input silently fails per ISO lax semantics (matches the
      # is/2 fix from PR #4).
      {op, 2} when op in ["</2", "<_lax/2"] ->
        try do
          v1 = eval_arith(state, get_reg(state, 1))
          v2 = eval_arith(state, get_reg(state, 2))
          new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
          if v1 < v2, do: %{state | pc: new_pc}, else: :fail
        catch
          {:eval_error, _} -> :fail
        end
      {op, 2} when op in [">/2", ">_lax/2"] ->
        try do
          v1 = eval_arith(state, get_reg(state, 1))
          v2 = eval_arith(state, get_reg(state, 2))
          new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
          if v1 > v2, do: %{state | pc: new_pc}, else: :fail
        catch
          {:eval_error, _} -> :fail
        end
      {op, 2} when op in ["=</2", "=<_lax/2"] ->
        try do
          v1 = eval_arith(state, get_reg(state, 1))
          v2 = eval_arith(state, get_reg(state, 2))
          new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
          if v1 <= v2, do: %{state | pc: new_pc}, else: :fail
        catch
          {:eval_error, _} -> :fail
        end
      {op, 2} when op in [">=/2", ">=_lax/2"] ->
        try do
          v1 = eval_arith(state, get_reg(state, 1))
          v2 = eval_arith(state, get_reg(state, 2))
          new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
          if v1 >= v2, do: %{state | pc: new_pc}, else: :fail
        catch
          {:eval_error, _} -> :fail
        end
      {op, 2} when op in ["=:=/2", "=:=_lax/2"] ->
        try do
          v1 = eval_arith(state, get_reg(state, 1))
          v2 = eval_arith(state, get_reg(state, 2))
          new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
          if v1 == v2, do: %{state | pc: new_pc}, else: :fail
        catch
          {:eval_error, _} -> :fail
        end
      {op, 2} when op in ["=\\\\=/2", "=\\\\=_lax/2"] ->
        try do
          v1 = eval_arith(state, get_reg(state, 1))
          v2 = eval_arith(state, get_reg(state, 2))
          new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
          if v1 != v2, do: %{state | pc: new_pc}, else: :fail
        catch
          {:eval_error, _} -> :fail
        end
      # PR #5: ISO arith compares — one combined arm. Same
      # three-way classification as is_iso/2: instantiation_error
      # for unbound, evaluation_error(zero_divisor) for /0 in
      # either operand subtree, type_error(evaluable, _) for
      # non-evaluable atoms. Strips "_iso" from the op string
      # to derive the comparison operator (binds via cond).
      {op_key, 2}
        when op_key in [">_iso/2", "<_iso/2", ">=_iso/2",
                        "=<_iso/2", "=:=_iso/2", "=\\\\=_iso/2"] ->
        a_raw = get_reg(state, 1)
        b_raw = get_reg(state, 2)
        cond do
          iso_term_contains_unbound(state, a_raw) or
            iso_term_contains_unbound(state, b_raw) ->
            {s2, err} = make_instantiation_error(state)
            throw_iso_error(s2, err)
          iso_term_has_zero_divide(state, a_raw) or
            iso_term_has_zero_divide(state, b_raw) ->
            {s2, err} = make_evaluation_error(state, "zero_divisor")
            throw_iso_error(s2, err)
          true ->
            try do
              a = eval_arith(state, a_raw)
              b = eval_arith(state, b_raw)
              new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
              ok =
                cond do
                  op_key == ">_iso/2"  -> a > b
                  op_key == "<_iso/2"  -> a < b
                  op_key == ">=_iso/2" -> a >= b
                  op_key == "=<_iso/2" -> a <= b
                  op_key == "=:=_iso/2" -> a == b
                  op_key == "=\\\\=_iso/2" -> a != b
                end
              if ok, do: %{state | pc: new_pc}, else: :fail
            catch
              {:eval_error, culprit} ->
                {s2, c} = iso_arith_culprit(state, culprit)
                {s3, err} = make_type_error(s2, "evaluable", c)
                throw_iso_error(s3, err)
            end
        end
      # PR #5: succ/2 (default + lax alias) — bidirectional
      # successor predicate. succ(X, Y) means Y = X + 1 with X >= 0.
      # Lax: silently fail on bad args. ISO: throw per SPEC §6.
      {op, 2} when op in ["succ/2", "succ_lax/2"] ->
        a = deref_var(state, get_reg(state, 1))
        b = deref_var(state, get_reg(state, 2))
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        cond do
          # Both unbound -> fail (lax) / instantiation_error (iso).
          match?({:unbound, _}, a) and match?({:unbound, _}, b) -> :fail
          # X bound, non-integer -> fail.
          not match?({:unbound, _}, a) and not is_integer(a) -> :fail
          # Y bound, non-integer -> fail.
          not match?({:unbound, _}, b) and not is_integer(b) -> :fail
          # X negative -> fail.
          is_integer(a) and a < 0 -> :fail
          # X bound: compute Y = X + 1 and unify (or compare).
          is_integer(a) ->
            next = a + 1
            cond do
              is_integer(b) ->
                if b == next, do: %{state | pc: new_pc}, else: :fail
              match?({:unbound, _}, b) ->
                {:unbound, id} = b
                state
                |> trail_binding(id)
                |> put_reg(id, next)
                |> Map.put(:pc, new_pc)
            end
          # X unbound, Y bound: compute X = Y - 1 (Y must be > 0).
          is_integer(b) and b > 0 ->
            {:unbound, id} = a
            state
            |> trail_binding(id)
            |> put_reg(id, b - 1)
            |> Map.put(:pc, new_pc)
          # Y zero or negative -> fail (lax) / domain_error (iso).
          true -> :fail
        end
      # PR #5: succ_iso/2 — ISO-strict successor. Throws per SPEC §6:
      #   both unbound          -> instantiation_error
      #   X non-integer (bound) -> type_error(integer, X)
      #   Y non-integer (bound) -> type_error(integer, Y)
      #   X negative            -> type_error(not_less_than_zero, X)
      #   Y <= 0                -> domain_error(not_less_than_zero, Y)
      {"succ_iso/2", 2} ->
        a = deref_var(state, get_reg(state, 1))
        b = deref_var(state, get_reg(state, 2))
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        cond do
          match?({:unbound, _}, a) and match?({:unbound, _}, b) ->
            {s2, err} = make_instantiation_error(state)
            throw_iso_error(s2, err)
          not match?({:unbound, _}, a) and not is_integer(a) ->
            {s2, err} = make_type_error(state, "integer", a)
            throw_iso_error(s2, err)
          not match?({:unbound, _}, b) and not is_integer(b) ->
            {s2, err} = make_type_error(state, "integer", b)
            throw_iso_error(s2, err)
          is_integer(a) and a < 0 ->
            {s2, err} = make_type_error(state, "not_less_than_zero", a)
            throw_iso_error(s2, err)
          is_integer(a) ->
            next = a + 1
            cond do
              is_integer(b) ->
                if b == next, do: %{state | pc: new_pc}, else: :fail
              match?({:unbound, _}, b) ->
                {:unbound, id} = b
                state
                |> trail_binding(id)
                |> put_reg(id, next)
                |> Map.put(:pc, new_pc)
            end
          # a unbound, b integer.
          is_integer(b) and b <= 0 ->
            {s2, err} = make_domain_error(state, "not_less_than_zero", b)
            throw_iso_error(s2, err)
          is_integer(b) ->
            {:unbound, id} = a
            state
            |> trail_binding(id)
            |> put_reg(id, b - 1)
            |> Map.put(:pc, new_pc)
        end
      {"length/2", 2} ->
        # length walks the list. The list may be either a native Elixir
        # list (driver-supplied, e.g. ["Classical_mechanics"]) or a
        # heap-built `./2` chain (produced by put_list when the
        # compiler constructs [Mid|Visited] from a mix of reg and heap
        # values). Mixed recursion handles both forms; the empty list
        # terminator is either Elixir `[]` or the atom string "[]".
        list = deref_var(state, get_reg(state, 1))
        len = wam_list_length(state, list)
        if len == :fail, do: throw({:fail, state})
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        case unify(state, len, get_reg(state, 2)) do
          {:ok, s} -> %{s | pc: new_pc}
          :fail -> :fail
        end
      {neg_op, 1} when neg_op in ["\\\\+/1", "\\+/1"] ->
        # Negation: \\+ Goal
        # Note: Ground atoms as goals (e.g. \\+ true) always fail negation check 
        # in this implementation as they are not runnable without arity.
        goal_val = deref_var(state, get_reg(state, 1))
        # Isolated state for negation check. In lowered code the goal goes on
        # with state.cp when it succeeds, which here is the end of the check.
        temp_state = %{state | choice_points: [], stack: []}
        temp_state =
          if lowered?(state), do: %{temp_state | cp: &terminal_cp/1}, else: temp_state

        # Determine if goal succeeds or fails
        res = case goal_val do
          {:ref, addr} ->
            case Map.get(state.heap, addr) do
              {:str, pred_arity} ->
                arity = parse_functor_arity(pred_arity)
                args = heap_slice(state, addr + 1, arity)
                call_state = Enum.with_index(args, 1)
                |> Enum.reduce(temp_state, fn {arg, i}, s -> %{s | regs: Map.put(s.regs, i, arg)} end)

                try do
                  case WamDispatcher.call(pred_arity, call_state) do
                    {:ok, _} -> :success
                    :fail -> :fail
                  end
                catch
                  :fail -> :fail
                  {:fail, _} -> :fail
                  {:return, :fail} -> :fail
                  {:return, _} -> :success
                  # The check has no catch frame of the caller: look for one
                  # there.
                  {:wam_throw, ball, heap, heap_len} when state.code == {} ->
                    raise_ball(adopt_ball(state, ball, heap, heap_len), ball)
                  # Let other exceptions propagate for easier debugging
                end
              _ -> :fail
            end
          _ -> :fail
        end

        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        case res do
          :fail -> %{state | pc: new_pc}
          :success -> :fail
        end
      {"member/2", 2} ->
        # member walks the list. Like length/2, handles both native
        # Elixir lists and heap-built `./2` chains produced by put_list.
        #
        # Note: this is a DETERMINISTIC boolean check — true if item
        # is in list, false otherwise. It does NOT enumerate (push
        # choice points). For backtracking enumeration (the canonical
        # ISO member/2 used by bagof/setof), define member/2 as a
        # user predicate with two clauses; the WAM compiler emits
        # try_me_else / retry_me_else / trust_me which IS the proper
        # enumeration. See tests/test_wam_elixir_classic_programs.pl
        # for the user-defined member/2 used in bagof/setof tests.
        #
        # An earlier attempt at making this arm an enumerator failed
        # because mid-body backtracking through a builtin requires
        # the lowered emitter to split bodies into sub-segments
        # around the builtin call (which it does not). Switching to
        # user-defined member/2 sidesteps that.
        item = deref_var(state, get_reg(state, 1))
        list = deref_var(state, get_reg(state, 2))
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        if wam_list_member?(state, item, list) do
          %{state | pc: new_pc}
        else
          :fail
        end
      {"append/3", 3} ->
        # Deterministic append: walk arg1 + arg2 into a native list,
        # unify with arg3. Native-list output works against unbound
        # arg3 (the common case) and against an arg3 that is itself
        # a native list of the same shape. Doesnt work against arg3
        # being a heap-built ./2 chain — unify/3 only does shallow
        # comparison and the structural equality check fails. Filed
        # as an audit-known limitation; covers the typical usage.
        l1 = deref_var(state, get_reg(state, 1))
        l2 = deref_var(state, get_reg(state, 2))
        case wam_list_to_native(state, l1) do
          {:ok, n1} ->
            case wam_list_to_native(state, l2) do
              {:ok, n2} ->
                appended = n1 ++ n2
                case unify(state, get_reg(state, 3), appended) do
                  {:ok, new_state} ->
                    new_pc = if is_integer(new_state.pc), do: new_state.pc + 1, else: new_state.pc
                    %{new_state | pc: new_pc}
                  :fail -> :fail
                end
              :fail -> :fail
            end
          :fail -> :fail
        end
      {"write/1", 1} ->
        v = deref_var(state, get_reg(state, 1))
        IO.write(format_term_for_write(v))
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        %{state | pc: new_pc}
      {"nl/0", 0} ->
        IO.puts("")
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        %{state | pc: new_pc}
      {"format/1", 1} ->
        # format(Atom) — atom is the format string, no args.
        fstr = deref_var(state, get_reg(state, 1))
        IO.write(prolog_format(state, fstr, []))
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        %{state | pc: new_pc}
      {"format/2", 2} ->
        # format(Atom, Args) — atom is the format string, Args is a list.
        fstr = deref_var(state, get_reg(state, 1))
        args = deref_var(state, get_reg(state, 2))
        case wam_list_to_native(state, args) do
          {:ok, native_args} ->
            IO.write(prolog_format(state, fstr, native_args))
            new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
            %{state | pc: new_pc}
          :fail -> :fail
        end
      {"functor/3", 3} ->
        # functor(Term, Name, Arity). Two modes:
        #
        # Decompose: Term is bound — extract Name and Arity. Atomic
        # terms have arity 0 and report themselves as the name.
        # Compound terms unpack from their heap-side {:str, "F/N"}
        # cell.
        #
        # Build: Term is unbound, Name + Arity are bound — allocate
        # a fresh compound on the heap with `arity` unbound argument
        # cells, bind Term to its ref. Atomic-result case (arity 0)
        # binds Term directly to the Name value.
        term = deref_var(state, get_reg(state, 1))
        case term do
          {:unbound, _} = unb ->
            name = deref_var(state, get_reg(state, 2))
            arity = deref_var(state, get_reg(state, 3))
            case build_functor_term(state, name, arity) do
              {:ok, state2, term_val} ->
                case unify(state2, unb, term_val) do
                  {:ok, s} ->
                    new_pc = if is_integer(s.pc), do: s.pc + 1, else: s.pc
                    %{s | pc: new_pc}
                  :fail -> :fail
                end
              :fail -> :fail
            end
          _ ->
            case term_functor_arity(state, term) do
              {:ok, fname, farity} ->
                case unify(state, get_reg(state, 2), fname) do
                  {:ok, s1} ->
                    case unify(s1, get_reg(s1, 3), farity) do
                      {:ok, s2} ->
                        new_pc = if is_integer(s2.pc), do: s2.pc + 1, else: s2.pc
                        %{s2 | pc: new_pc}
                      :fail -> :fail
                    end
                  :fail -> :fail
                end
              :fail -> :fail
            end
        end
      {"arg/3", 3} ->
        # arg(N, Term, Arg). Read mode: N must be a bound positive
        # integer, Term must be a bound compound. heap[Term-addr + N]
        # is the Nth arg slot; deref + unify with Arg.
        n = deref_var(state, get_reg(state, 1))
        term = deref_var(state, get_reg(state, 2))
        case {n, term} do
          {n, {:ref, addr}} when is_integer(n) and n >= 1 ->
            case Map.get(state.heap, addr) do
              {:str, _fn} ->
                arg_val = deref_var(state, Map.get(state.heap, addr + n))
                case unify(state, get_reg(state, 3), arg_val) do
                  {:ok, s} ->
                    new_pc = if is_integer(s.pc), do: s.pc + 1, else: s.pc
                    %{s | pc: new_pc}
                  :fail -> :fail
                end
              _ -> :fail
            end
          _ -> :fail
        end
      {"=../2", 2} ->
        # Univ. Two modes:
        #
        # Decompose: Term bound — Term =.. List builds [Functor | Args]
        # as a native list. Atomic Term decomposes to [Term].
        #
        # Compose: Term unbound, List bound — first list element is
        # the functor name, rest are args. Build a fresh compound
        # on the heap and bind Term to its ref. Singleton list
        # ([Atom]) binds Term directly to the atom.
        term = deref_var(state, get_reg(state, 1))
        case term do
          {:unbound, _} = unb ->
            list = deref_var(state, get_reg(state, 2))
            case wam_list_to_native(state, list) do
              {:ok, [name]} when is_binary(name) or is_atom(name) or is_number(name) ->
                # Singleton: Term = Name (atomic).
                case unify(state, unb, name) do
                  {:ok, s} ->
                    new_pc = if is_integer(s.pc), do: s.pc + 1, else: s.pc
                    %{s | pc: new_pc}
                  :fail -> :fail
                end
              {:ok, [name | args]} ->
                case build_compound_term(state, name, args) do
                  {:ok, state2, term_val} ->
                    case unify(state2, unb, term_val) do
                      {:ok, s} ->
                        new_pc = if is_integer(s.pc), do: s.pc + 1, else: s.pc
                        %{s | pc: new_pc}
                      :fail -> :fail
                    end
                  :fail -> :fail
                end
              _ -> :fail
            end
          _ ->
            result =
              case term do
                {:ref, addr} ->
                  case Map.get(state.heap, addr) do
                    {:str, fn_name} ->
                      fname = parse_functor_name(fn_name)
                      farity = parse_functor_arity(fn_name)
                      args = if farity > 0 do
                        Enum.map(heap_slice(state, addr + 1, farity),
                                 &deref_var(state, &1))
                      else
                        []
                      end
                      [fname | args]
                    _ -> :fail
                  end
                v when is_number(v) or is_binary(v) or is_atom(v) -> [v]
                _ -> :fail
              end
            case result do
              :fail -> :fail
              list ->
                case unify(state, get_reg(state, 2), list) do
                  {:ok, s} ->
                    new_pc = if is_integer(s.pc), do: s.pc + 1, else: s.pc
                    %{s | pc: new_pc}
                  :fail -> :fail
                end
            end
        end
      {"copy_term/2", 2} ->
        # copy_term(Original, Copy). Walks Originals heap structure,
        # allocating a fresh copy with renamed variables. Sharing is
        # preserved: occurrences of the SAME unbound var in the input
        # map to the SAME fresh var in the output (e.g., copy_term of
        # p(X, X) gives p(Z, Z), not p(Z1, Z2)). Atomic values pass
        # through unchanged — theyre immutable and have no var
        # identity to rename.
        original = deref_var(state, get_reg(state, 1))
        {state2, copy_val, _vmap} = deep_copy_with_fresh_vars(state, original, %{})
        case unify(state2, get_reg(state2, 2), copy_val) do
          {:ok, s} ->
            new_pc = if is_integer(s.pc), do: s.pc + 1, else: s.pc
            %{s | pc: new_pc}
          :fail -> :fail
        end
      {"!/0", 0} ->
        new_pc = if is_integer(state.pc), do: state.pc + 1, else: state.pc
        %{cut_to_clause(state) | pc: new_pc}
      {"call/" <> _, n} ->
        # call/N meta-call, in the interpreter: lowered code has
        # run_builtin_goal/2 for this and for catch/3 and ^/2 below.
        # The :call / :execute step arms go to the same helper (see
        # wam_elixir_case(call, ...) and wam_elixir_case(execute, ...)).
        # See WAM_ELIXIR_GAPS_SPECIFICATION.md PR #1.
        dispatch_call_meta(state, n, state.cp)
      {"catch/3", 3} ->
        # catch(Goal, Catcher, Recovery). Side-stack a CatcherFrame,
        # dispatch Goal under a try/catch that intercepts {:wam_throw, _}
        # raised by execute_throw. See WAM_ELIXIR_GAPS_SPECIFICATION.md
        # PR #2 §4.
        execute_catch(state)
      {"^/2", 2} ->
        # Existential quantifier transparency. Var^Goal means
        # "existentially quantify Var inside Goal" — for bagof/setof
        # WITHOUT witness-group backtracking (PR 1 scope), this is
        # just dispatch the Goal (A2) and ignore the binder (A1).
        # Once witness grouping lands, the binder will be used to
        # skip Var when computing free-variables-of-Goal.
        #
        # Load A2 into A1 and dispatch as a 1-arity meta-call.
        goal_term = deref_var(state, get_reg(state, 2))
        prepared = %{state | regs: Map.put(state.regs, 1, goal_term)}
        dispatch_call_meta(prepared, 1, state.cp)
      {"findall/3", 3} ->
        execute_aggregate_meta(state, :collect)
      {"bagof/3", 3} ->
        execute_aggregate_meta(state, :bagof)
      {"setof/3", 3} ->
        execute_aggregate_meta(state, :setof)
      {"throw/1", 1} ->
        execute_throw(state)
      _ ->
        # Hardening: surface unimplemented builtins instead of silently
        # returning :fail. The pre-hardening default arm masked
        # missing-builtin bugs as ordinary clause failures (see
        # benchmarks/wam_elixir_builtin_coverage.md). Throw a tagged
        # tuple so the error catch-all in run/1 reports it clearly
        # rather than collapsing to :fail. Real Prolog `fail` has its
        # own explicit `{"fail/0", 0}` arm above; new builtins should
        # be added rather than relying on the silent-:fail accident.
        throw({:unknown_builtin, op, arity})
    end
  end

  # ---- call/N meta-call dispatch -----------------------------------
  #
  # Mirrors the C++ dispatch_call_meta in wam_cpp_target.pl. The
  # WAM compiler emits call(Goal[, X1..Xk]) usage as
  #   {:execute, "call/N"}        -- when call/N is the body tail
  #   {:call,    "call/N", N}     -- otherwise (non-tail)
  # with the base goal in A1 and any extras in A2..AN. The :call
  # and :execute step arms catch the "call/" prefix BEFORE doing
  # label lookup and route here.
  #
  # Build the combined goal:
  #   - A1 atom        (`true`, `fail`, `append`)  -> use as-is, arity = total - 1
  #   - A1 compound    ({:ref, addr} -> {:str, "name/baseN"}) ->
  #       gather base args from heap, append extras, total = baseN + (total - 1)
  # Then load the combined args into A1..A_total, set cp to after_pc,
  # and route through WamDispatcher.call (which knows about user
  # predicates and falls through to execute_builtin for builtins).
  #
  # `defp`: only invoked from within WamRuntime (execute_builtin
  # arm + the :call/:execute step arms via the same module). Not
  # part of the runtime''s external API.
  # Meta-call dispatch for findall/3, bagof/3, setof/3.
  # A1=Template, A2=Goal, A3=Result. Pushes an aggregate frame,
  # sets cp to a collector closure, then dispatches Goal via
  # dispatch_call_meta. Each time Goal succeeds the collector
  # captures the template value and throws fail to drive the next
  # solution. When Goal exhausts, backtrack finds the aggregate
  # frame and finalise_aggregate groups + binds the result.
  defp execute_aggregate_meta(state, kind) do
    template_ref = get_reg_raw(state, 1)
    goal = deref_var(state, get_reg(state, 2))
    result_reg_val = get_reg_raw(state, 3)

    # For bagof/setof: walk Goal to find witness vars not in Template
    # and not under ^/2. In the meta-call path we track witness
    # bindings by storing the derefed unbound refs directly (not
    # register IDs, since meta-call args are heap-allocated, not in
    # fixed registers).
    witness_refs =
      if kind in [:bagof, :setof] do
        template_vars = collect_term_vars(state, template_ref, MapSet.new())
        {goal_vars, _} = collect_goal_witnesses(state, goal, template_vars)
        goal_vars
      else
        []
      end

    # Push aggregate frame. value_reg and result_reg are register
    # indices in the inline path, but here we store a sentinel (-1)
    # and use the saved refs directly.
    state = push_aggregate_frame(state, kind, -1, -1, [])
    # Stash template_ref, result_reg_val, and witness_refs in the
    # aggregate CP so the collector and finaliser can read them.
    {updated_cps, _} =
      Enum.map_reduce(state.choice_points, false, fn cp, done ->
        cond do
          done -> {cp, done}
          Map.has_key?(cp, :agg_type) ->
            cp = cp
            |> Map.put(:meta_template_ref, template_ref)
            |> Map.put(:meta_result_ref, result_reg_val)
            |> Map.put(:meta_witness_refs, witness_refs)
            {cp, true}
          true -> {cp, done}
        end
      end)
    state = %{state | choice_points: updated_cps}

    # Collector closure: on each Goal success, capture template
    # value and witness values, then fail to drive the next solution.
    collector = fn(s) ->
      {updated, _} =
        Enum.map_reduce(s.choice_points, false, fn cp, done ->
          cond do
            done -> {cp, done}
            Map.has_key?(cp, :agg_type) ->
              val = copy_solution(s, cp, template_ref)
              cp = Map.put(cp, :agg_accum, [val | Map.get(cp, :agg_accum, [])])
              w_refs = Map.get(cp, :meta_witness_refs, [])
              cp =
                if w_refs != [] do
                  wvals = Enum.map(w_refs, fn wr ->
                    deep_copy_value(s, deref_var(s, wr))
                  end)
                  Map.put(cp, :agg_witness_accum, [wvals | Map.get(cp, :agg_witness_accum, [])])
                else
                  cp
                end
              {cp, true}
            true -> {cp, done}
          end
        end)
      throw({:fail, %{s | choice_points: updated}})
    end

    # Load Goal into A1 and dispatch as 1-arity meta-call with
    # cp = collector so Goal proceeds into collection.
    state = %{state | regs: Map.put(state.regs, 1, goal)}
    if lowered?(state),
      do: call_goal(state, 1, collector),
      else: dispatch_call_meta(state, 1, collector)
  end

  # Walk a term collecting unbound variable refs.
  defp collect_term_vars(_state, {:unbound, _} = ref, seen) do
    if MapSet.member?(seen, ref), do: seen, else: MapSet.put(seen, ref)
  end
  defp collect_term_vars(state, {:ref, addr}, seen) do
    case Map.get(state.heap, addr) do
      {:str, fn_name} ->
        arity = parse_functor_arity(fn_name)
        Enum.reduce(1..max(arity, 1), seen, fn i, acc ->
          if arity == 0, do: acc,
          else: collect_term_vars(state, deref_var(state, Map.get(state.heap, addr + i)), acc)
        end)
      _ -> seen
    end
  end
  defp collect_term_vars(state, val, seen) do
    derefed = deref_var(state, val)
    if derefed != val, do: collect_term_vars(state, derefed, seen), else: seen
  end

  # Walk Goal collecting witness vars: vars not in exclude set and
  # not under ^/2 LHS. Returns {witness_list, seen_set}.
  defp collect_goal_witnesses(state, {:unbound, _} = ref, exclude) do
    if MapSet.member?(exclude, ref), do: {[], exclude},
    else: {[ref], MapSet.put(exclude, ref)}
  end
  defp collect_goal_witnesses(state, {:ref, addr}, exclude) do
    case Map.get(state.heap, addr) do
      {:str, "^/2"} ->
        lhs = deref_var(state, Map.get(state.heap, addr + 1))
        lhs_vars = collect_term_vars(state, lhs, MapSet.new())
        exclude2 = MapSet.union(exclude, lhs_vars)
        rhs = deref_var(state, Map.get(state.heap, addr + 2))
        collect_goal_witnesses(state, rhs, exclude2)
      {:str, fn_name} ->
        arity = parse_functor_arity(fn_name)
        if arity > 0 do
          Enum.reduce(1..arity, {[], exclude}, fn i, {acc, exc} ->
            arg = deref_var(state, Map.get(state.heap, addr + i))
            {new_vars, new_exc} = collect_goal_witnesses(state, arg, exc)
            {acc ++ new_vars, new_exc}
          end)
        else
          {[], exclude}
        end
      _ -> {[], exclude}
    end
  end
  defp collect_goal_witnesses(state, val, exclude) do
    derefed = deref_var(state, val)
    if derefed != val, do: collect_goal_witnesses(state, derefed, exclude),
    else: {[], exclude}
  end

  # ---- Goals of call/N, catch/3 and findall/3 in lowered code ------
  #
  # A lowered predicate does not return to its caller. It ends in a tail call
  # of the function in state.cp, so what it returns is the end of the whole
  # query, or of a branch of a Tier-2 wrapper: {:ok, state} for a solution,
  # {:branch_exhausted, solutions}, or :fail when no alternative is left. A
  # failure is a throw of {:fail, state}, to the function of the clause, which
  # backtracks: that state has the alternatives that are left and what an
  # aggregate has collected. So a goal is a tail call too, and nothing
  # here may turn its result or its failure into something else.
  #
  # The interpreter does return, with the state after the goal. It has
  # dispatch_call_meta/3 and execute_catch/1 for that.

  defp lowered?(state), do: state.code == {}

  @doc """
  Run a builtin as the goal of a call in lowered code, and go on with state.cp.
  WamDispatcher.call/2 comes here with each name that has no module.
  """
  def run_builtin_goal(state, pred) do
    arity = parse_functor_arity(pred)

    case pred do
      "call/" <> _ ->
        call_goal(state, arity, state.cp)

      "catch/3" ->
        catch_goal(state)

      "^/2" ->
        goal = deref_var(state, get_reg(state, 2))
        call_goal(%{state | regs: Map.put(state.regs, 1, goal)}, 1, state.cp)

      # These go on by themselves, once their goal has no more solutions.
      aggregate when aggregate in ["findall/3", "bagof/3", "setof/3"] ->
        execute_builtin(state, aggregate, 3)

      # The cut of a called goal is local to it, and this one has nothing
      # before it.
      "!/0" ->
        state.cp.(state)

      _ ->
        case execute_builtin(state, pred, arity) do
          :fail -> throw({:fail, state})
          new_state when is_map(new_state) -> new_state.cp.(new_state)
        end
    end
  end

  # The goal is in A1. Further arguments for it are in A2 and so on.
  defp call_goal(state, total_arity, cp) do
    goal = deref_var(state, get_reg(state, 1))
    extras = for i <- 2..total_arity//1, do: deref_var(state, get_reg(state, i))

    case build_call_target(state, goal, extras) do
      {:ok, pred_arity, prepared} -> WamDispatcher.call(pred_arity, %{prepared | cp: cp})
      :fail -> throw({:fail, state})
    end
  end

  # catch(Goal, Catcher, Recovery). While Goal runs, it has a frame on the env
  # stack. Goal goes on with catch_exit/1, which takes the frame off, so an
  # exception of what comes after the catch/3 does not find it. Choice points
  # save the stack: when Goal goes on for its next solution, the frame is back.
  # Its cut_point is what the frame of a clause has: a cut in Goal is local.
  defp catch_goal(state) do
    frame = %{
      catch: make_ref(),
      catcher: deref_var(state, get_reg(state, 2)),
      recovery: deref_var(state, get_reg(state, 3)),
      cp: state.cp,
      cut_point: state.choice_points,
      trail_len: state.trail_len,
      regs: state.regs,
      y_regs: state.y_regs
    }

    call_goal(%{state | stack: [frame | state.stack]}, 1, &catch_exit/1)
  end

  defp catch_exit(%{stack: [%{catch: _, cp: cp} | rest]} = state),
    do: cp.(%{state | stack: rest, cp: cp})

  # Give the ball, a copy on the heap of `state`, to the innermost catch/3 that
  # is running and takes it. This is called in the middle of a clause too, from
  # a builtin, so the result of the recovery is thrown, past the rest of that
  # clause, to the nearest function that takes one.
  #
  # Where no catch/3 takes the ball, it is thrown itself, to run(args). A
  # branch of a Tier-2 wrapper does that also for each catch/3 that was running
  # when the branches started, and says which one is the innermost that is still
  # running there. The parent goes on from that one: what the clauses before
  # this one have found stays, and what the later ones have found does not
  # count.
  defp raise_ball(state, ball) do
    running = Enum.drop_while(state.stack, &(not match?(%{catch: _}, &1)))
    sentinel = Enum.find(state.choice_points, &is_map_key(&1, :branch_catches))
    of_parent = if sentinel, do: sentinel.branch_catches, else: []

    case running do
      [%{catch: id} = frame | rest] ->
        if id in of_parent,
          do: throw_ball(state, ball, sentinel, id),
          else: raise_ball_at(state, ball, frame, rest)

      [] ->
        throw_ball(state, ball, sentinel, :none)
    end
  end

  defp throw_ball(state, ball, nil, _id),
    do: throw({:wam_throw, ball, state.heap, state.heap_len})
  defp throw_ball(state, ball, %{agg_accum: accum}, id),
    do: throw({:branch_throw, Enum.reverse(accum), id, ball, state.heap, state.heap_len})

  defp raise_ball_at(state, ball, frame, rest) do
    older = choice_points_of(state, frame)
    state = unwind_trail(state, frame.trail_len)

    state = %{state |
      choice_points: older,
      regs: frame.regs,
      y_regs: frame.y_regs,
      stack: rest
    }

    case unify(state, frame.catcher, ball) do
      {:ok, bound} ->
        bound = %{bound | regs: Map.put(bound.regs, 1, frame.recovery)}
        throw({:return, call_goal(bound, 1, frame.cp)})

      :fail ->
        raise_ball(state, ball)
    end
  end

  # The choice points from before the catch/3 with this frame. While it runs,
  # they are the oldest ones of the state, and all that can change in them is
  # what an aggregate has collected. If they are not, or the trail is shorter
  # than it was, the state is broken: going on would give wrong answers.
  defp choice_points_of(state, %{cut_point: older} = frame) do
    newer = length(state.choice_points) - length(older)
    kept = if newer >= 0, do: Enum.drop(state.choice_points, newer), else: []

    unless same_choice_points?(kept, older),
      do: raise "catch/3: the choice points from before its goal are gone"

    unless frame.trail_len <= state.trail_len,
      do: raise "catch/3: the trail from before its goal is gone"

    kept
  end

  defp same_choice_points?([], []), do: true
  defp same_choice_points?([a | as], [b | bs]) do
    (a === b or
       (is_map_key(a, :agg_type) and not_collected(a) === not_collected(b))) and
      same_choice_points?(as, bs)
  end
  defp same_choice_points?(_, _), do: false

  defp not_collected(cp), do: Map.drop(cp, [:agg_accum, :agg_witness_accum])

  # The process or the check that threw a ball started with the heap of `state`.
  # The ball is a copy that it made later, so its cells come after those: take
  # them over, and leave the older ones as they are here.
  defp adopt_ball(state, ball, heap, heap_len) do
    check_ball(heap, ball, state.heap_len)
    %{state | heap: Map.merge(heap, state.heap), heap_len: max(state.heap_len, heap_len)}
  end

  # A ball outlives the bindings and the heap cells of the goal that threw it.
  # It has to be a copy: cells from `first` on, and variables with a name from
  # make_ref/0, not one of a register or a heap cell. That they are new ones
  # follows from the copy, which makes such a name for each variable that it
  # finds. It is not checked here.
  defp check_ball(heap, ball, first) do
    unless own_term?(heap, ball, first),
      do: raise "throw/1: the ball is not a copy: #{inspect(ball)}"
  end

  defp own_term?(heap, {:ref, addr}, first) when addr >= first do
    case Map.get(heap, addr) do
      {:str, functor} ->
        Enum.all?(1..parse_functor_arity(functor)//1, &own_term?(heap, Map.get(heap, addr + &1), first))
      _ -> false
    end
  end
  defp own_term?(heap, [h | t], first), do: own_term?(heap, h, first) and own_term?(heap, t, first)
  defp own_term?(heap, {:struct, _, args}, first), do: Enum.all?(args, &own_term?(heap, &1, first))
  defp own_term?(_heap, {:unbound, id}, _first), do: is_reference(id)
  defp own_term?(_heap, [], _first), do: true
  defp own_term?(_heap, val, _first), do: is_binary(val) or is_number(val) or (is_atom(val) and val != nil)

  defp dispatch_call_meta(state, total_arity, after_pc) do
    goal = deref_var(state, get_reg(state, 1))
    # Elixir descending-range trap: `for i <- 2..1` would raise
    # in Elixir 1.16+ (without an explicit step) and would yield
    # [2, 1] in older Elixir. The `total_arity > 1` guard
    # short-circuits the 0-extras case so the comprehension only
    # runs on a real ascending range.
    extras =
      if total_arity > 1 do
        for i <- 2..total_arity, do: deref_var(state, get_reg(state, i))
      else
        []
      end

    case build_call_target(state, goal, extras) do
      {:ok, pred_arity, prepared_state} ->
        call_state = %{prepared_state | cp: after_pc}
        try do
          case WamDispatcher.call(pred_arity, call_state) do
            # Why override pc to after_pc here? WamDispatcher.call
            # returns the dispatched goal''s post-state, whose
            # pc is whatever the called goal''s last instruction
            # left it at (typically state.pc + 1 for builtins, or
            # the user-pred''s last-instr pc for lowered predicates).
            # Neither matches the meta-call''s logical resumption
            # point, which is after_pc (= state.pc + 1 for non-tail
            # call, state.cp for tail execute). Forcing pc to
            # after_pc makes the meta-call behave like a single
            # logical instruction regardless of what the dispatched
            # goal did internally. PRs #2-5 (catch/throw + ISO)
            # depend on this invariant.
            {:ok, post_state} -> %{post_state | pc: after_pc}
            :fail -> :fail
          end
        catch
          # :fail and {:fail, _} — internal control-flow throws used
          # for backtrack propagation. Cargoed from the \\+/1 block
          # (see negation_as_failure handling); same semantics.
          :fail -> :fail
          {:fail, _} -> :fail
          # {:return, _} — same provenance as the catch arms in the
          # negation block. Some lowered code paths use throw({:return,
          # state}) to short-circuit out of a body. Re-pin pc the
          # same way the success path does.
          {:return, post_state} -> %{post_state | pc: after_pc}
        end
      :fail -> :fail
    end
  end

  # Build the combined predicate-key + load A-regs from the goal+extras.
  # Atomic goal: arity is just the count of extras.
  # Compound {:ref, addr} -> {:str, "name/baseN"}: read base args
  # from heap, concat extras, total = baseN + length(extras).
  defp build_call_target(state, goal, extras) when is_binary(goal) do
    arity = length(extras)
    pred_arity = "#{goal}/#{arity}"
    new_state = load_args_into_regs(state, 1, extras)
    {:ok, pred_arity, new_state}
  end
  defp build_call_target(state, goal, extras) when is_atom(goal) and not is_nil(goal) do
    build_call_target(state, Atom.to_string(goal), extras)
  end
  defp build_call_target(state, {:ref, addr}, extras) do
    case Map.get(state.heap, addr) do
      {:str, base_pred_arity} ->
        base_arity = parse_functor_arity(base_pred_arity)
        name = parse_functor_name(base_pred_arity)
        base_args = heap_slice(state, addr + 1, base_arity)
        combined = base_args ++ extras
        total = base_arity + length(extras)
        pred_arity = "#{name}/#{total}"
        new_state = load_args_into_regs(state, 1, combined)
        {:ok, pred_arity, new_state}
      _ -> :fail
    end
  end
  # Catch-all: unbound goal, malformed term, or otherwise unrecognised
  # shape. Returns :fail (lax semantics), matching the rest of the
  # current Elixir runtime. PR #3 (ISO errors plumbing) will replace
  # this with `instantiation_error` for the unbound-goal case
  # specifically; the malformed-shape cases stay :fail.
  defp build_call_target(_state, _goal, _extras), do: :fail

  # Write a list of arg values into consecutive A-regs starting at
  # start_reg. Note: callers pass start_reg=1, which means the FIRST
  # extra (or first base-arg, for compound goals) overwrites A1 — the
  # register that originally held the base goal-term. That is correct:
  # after dispatch_call_meta builds the combined name/total_arity,
  # the dispatched predicate''s arg 1 is the FIRST argument of the
  # combined call, not the base-goal term. The base-goal value is no
  # longer needed once pred_arity is built.
  defp load_args_into_regs(state, start_reg, args) do
    args
    |> Enum.with_index(start_reg)
    |> Enum.reduce(state, fn {arg, i}, s -> %{s | regs: Map.put(s.regs, i, arg)} end)
  end

  # ---- catch/3 + throw/1 (PR #2) -----------------------------------
  # In the interpreter. Lowered code has catch_goal/1 and raise_ball/2.
  #
  # Mirrors the C++ catch/throw infrastructure (commit 151c0178). The
  # WAM compiler emits catch/3 and throw/1 as ordinary control
  # instructions whose op-name is dispatched here through the same
  # builtin-call path that PR #1''s call/N uses.
  #
  # Architecture (Option A from WAM_ELIXIR_PARITY_PHILOSOPHY.md §5):
  # side-stack CatcherFrame held in state.catcher_frames. throw/1
  # raises {:wam_throw, term} as a BEAM throw — execute_catch wraps
  # the dispatched goal in try/catch to intercept it. State
  # restoration is manual (trail unwind + reg/stack snapshot).
  #
  # Why BEAM throw rather than purely manual stack walking: lowered
  # mode runs each instruction as plain Elixir function calls — there
  # is no PC-driven dispatch loop to hijack. BEAM''s throw semantics
  # are how we unwind across nested predicate calls back to the
  # nearest enclosing catch. Side-stack catcher_frames carries the
  # WAM-level state; BEAM throw carries the unwinding mechanism.
  # Option B (further simplifying via process-level exit() etc.) is
  # deferred per PHILOSOPHY §5.

  defp execute_catch(state) do
    # A1 = goal-term, A2 = catcher pattern, A3 = recovery goal.
    # Snapshot a deref''d copy of catcher / recovery so subsequent
    # reg overwriting (when dispatch_call_meta loads A1 with the
    # goals first arg) doesn''t lose them.
    catcher = deref_var(state, get_reg(state, 2))
    recovery = deref_var(state, get_reg(state, 3))
    saved_cp = state.cp

    # Build the frame. base_cp_count and trail_mark let us truncate
    # / unwind state on a matching throw. Reg / stack snapshots are
    # full copies — Elixir maps and lists are persistent so the
    # snapshot cost is structural-share, not deep-copy.
    frame = %{
      catcher_term: catcher,
      recovery_term: recovery,
      saved_cp: saved_cp,
      trail_mark: state.trail_len,
      base_cp_count: length(state.choice_points),
      saved_regs: state.regs,
      saved_y_regs: state.y_regs,
      saved_stack: state.stack
    }
    state_with_frame = %{state | catcher_frames: [frame | state.catcher_frames]}

    try do
      # Dispatch A1 as a goal-term tail call with cp = saved_cp so
      # the goal''s normal proceed lands at the meta-calls return
      # point. We reuse dispatch_call_meta with total_arity=1 (A1
      # only, no extras) — same machinery PR #1 already verified.
      case dispatch_call_meta(state_with_frame, 1, saved_cp) do
        :fail ->
          # Goal failed without throwing. Catch propagates failure;
          # recovery is NOT invoked. The catcher_frame disappears
          # because state_with_frame doesnt escape this function.
          :fail
        post_state when is_map(post_state) ->
          # Goal succeeded. Pop our frame from catcher_frames before
          # returning (the post-state inherits the frame from
          # state_with_frame; we remove it now that the catch scope
          # has ended).
          %{post_state | catcher_frames: tl(post_state.catcher_frames)}
      end
    catch
      {:wam_throw, thrown_term, thrown_heap, thrown_heap_len} ->
        # A throw fired somewhere inside the dispatched goal. Try
        # to unify the thrown term against our catcher pattern.
        # First restore state from the snapshot (rolls back any
        # bindings the goal made before throwing).
        restored0 = restore_from_catcher_frame(state_with_frame, frame)
        # Merge the throw-time heap so the thrown terms {:ref, _}
        # cells resolve. Without this, structured-pattern catchers
        # against compound thrown terms silently fail because the
        # heap cells are not visible from the catch-time state. See
        # execute_throw for the full rationale.
        restored = %{restored0 |
                     heap: Map.merge(restored0.heap, thrown_heap),
                     heap_len: max(restored0.heap_len, thrown_heap_len)}
        # Unify catcher pattern against the thrown term. On match,
        # bindings to pattern vars persist into the recovery goal.
        case unify(restored, frame.catcher_term, thrown_term) do
          {:ok, bound_state} ->
            # Match. Pop our frame, load A1 with the recovery goal,
            # dispatch via the same call/N path. cp = saved_cp so
            # the recovery goals proceed lands at the meta-calls
            # return point.
            popped = %{bound_state |
                       catcher_frames: tl(bound_state.catcher_frames),
                       regs: Map.put(bound_state.regs, 1, frame.recovery_term)}
            dispatch_call_meta(popped, 1, saved_cp)
          :fail ->
            # No match. Re-throw to outer catcher (BEAM unwinds
            # past us to the next enclosing try/catch).
            throw({:wam_throw, thrown_term, thrown_heap, thrown_heap_len})
        end
    end
  end

  defp execute_throw(state) do
    # A1 = thrown term. Deep-copy with fresh vars so any unbound
    # leaves are independent of the catch boundary — the catcher
    # sees the value as it was at throw time, even if the
    # original vars get rolled back during state restoration.
    #
    # Compound-unify follow-up: bundle the post-copy heap + heap_len
    # with the throw so execute_catch can merge them into its
    # restored state before unifying. Without this, the thrown
    # terms {:ref, _} addresses point to cells in state2.heap
    # that do not exist in the catch-time state (the catch captured
    # state BEFORE the goal ran, including its heap allocations).
    # That made structured-pattern catchers like error(K, _) silently
    # fail to match — they ARE structurally compatible but the
    # catch could not reach the thrown terms heap cells.
    raw = deref_var(state, get_reg(state, 1))
    {state2, thrown_copy, _vmap} = deep_copy_with_fresh_vars(state, raw, %{})
    if lowered?(state) do
      check_ball(state2.heap, thrown_copy, state.heap_len)
      raise_ball(state2, thrown_copy)
    end

    if state.catcher_frames == [] do
      # No catcher exists anywhere on the BEAM call stack. ISO
      # says this is an uncaught error that terminates the program;
      # we soften to :fail + stderr diagnostic so the lowered
      # run(args) wrapper returns cleanly rather than crashing.
      IO.puts(:stderr, "Uncaught Prolog throw: #{inspect(thrown_copy)}")
      :fail
    else
      # At least one frame exists. Throw — execute_catch up the
      # stack will catch, merge the heap, then unify.
      throw({:wam_throw, thrown_copy, state2.heap, state2.heap_len})
    end
  end

  # ---- ISO error term constructors (PR #3) -------------------------
  #
  # Mirrors the C++ runtime helpers from wam_cpp_target.pl:
  #   make_instantiation_error  -> instantiation_error (atom)
  #   make_type_error/2         -> type_error(Expected, Culprit)
  #   make_domain_error/2       -> domain_error(Domain, Culprit)
  #   make_evaluation_error/1   -> evaluation_error(Kind)
  #
  # These build the *inner* error term. throw_iso_error/2 wraps it
  # in the outer error/2 (with Context = a fresh unbound), binds it
  # into A1, then dispatches via execute_throw so the existing
  # catch/3 machinery (PR #2) handles unwinding to a matching
  # catcher.
  #
  # No builtin uses these yet — they exist so PR #4 (is_iso/2 +
  # is_lax/2) can ship runtime-only changes without revisiting the
  # generator side.

  @doc """
  Build instantiation_error inner term — an atom per ISO.

  All make_*_error/* helpers return {state, term} for API uniformity,
  even when (as here) no heap allocation is needed.
  """
  def make_instantiation_error(state), do: {state, "instantiation_error"}

  @doc "Build type_error(Expected, Culprit) inner term. Returns {state, term}."
  def make_type_error(state, expected, culprit) when is_binary(expected) do
    {:ok, s, t} = build_compound_term(state, "type_error", [expected, culprit])
    {s, t}
  end

  @doc "Build domain_error(Domain, Culprit) inner term. Returns {state, term}."
  def make_domain_error(state, domain, culprit) when is_binary(domain) do
    {:ok, s, t} = build_compound_term(state, "domain_error", [domain, culprit])
    {s, t}
  end

  @doc "Build evaluation_error(Kind) inner term. Returns {state, term}."
  def make_evaluation_error(state, kind) when is_binary(kind) do
    {:ok, s, t} = build_compound_term(state, "evaluation_error", [kind])
    {s, t}
  end

  # ---- ISO arithmetic classifier helpers (PR #4) ------------------
  #
  # Three small walkers used by is_iso/2 (and the future arith-compare
  # ISO arms in PR #5) to classify the RHS BEFORE eval, so the
  # diagnostic carries the right culprit. All defp — internal to
  # the runtime template.

  # Walk a derefed term, return true if any unbound found anywhere
  # in the tree. Used by is_iso/2 to detect instantiation_error.
  defp iso_term_contains_unbound(state, val) do
    case deref_var(state, val) do
      {:unbound, _} -> true
      {:ref, addr} ->
        case Map.get(state.heap, addr) do
          {:str, fn_name} ->
            arity = parse_functor_arity(fn_name)
            args = heap_slice(state, addr + 1, arity)
            Enum.any?(args, fn a -> iso_term_contains_unbound(state, a) end)
          _ -> false
        end
      _ -> false
    end
  end

  # Walk a derefed term, return true if there is a literal /0 or //0
  # divide (or mod/rem by zero) anywhere in the tree. WAM functor
  # names: / of arity 2 is "//2" (two slashes); // of arity 2 is
  # "///2" (three slashes). mod/2 and rem/2 use their literal names.
  defp iso_term_has_zero_divide(state, val) do
    case deref_var(state, val) do
      {:ref, addr} ->
        case Map.get(state.heap, addr) do
          {:str, op} when op in ["//2", "///2", "mod/2", "rem/2"] ->
            args = heap_slice(state, addr + 1, 2)
            case args do
              [_v1, v2] ->
                v2_d = deref_var(state, v2)
                v2_d == 0 or v2_d == "0" or v2_d == 0.0 or
                  iso_term_has_zero_divide(state, v2_d)
              _ -> false
            end
          {:str, fn_name} ->
            arity = parse_functor_arity(fn_name)
            args = heap_slice(state, addr + 1, arity)
            Enum.any?(args, fn a -> iso_term_has_zero_divide(state, a) end)
          _ -> false
        end
      _ -> false
    end
  end

  # Build the Name/Arity culprit term ISO wants in
  # type_error(evaluable, Culprit). Atomic culprits become Name/0;
  # compound culprits become Name/Arity (extracted from the {:str,
  # "name/arity"} heap cell). Returns {state, term}.
  defp iso_arith_culprit(state, val) when is_binary(val) do
    {:ok, s, t} = build_compound_term(state, "/", [val, 0])
    {s, t}
  end
  defp iso_arith_culprit(state, val) when is_atom(val) and not is_nil(val) do
    iso_arith_culprit(state, Atom.to_string(val))
  end
  defp iso_arith_culprit(state, {:ref, addr}) do
    case Map.get(state.heap, addr) do
      {:str, fn_name} ->
        case String.split(fn_name, "/") do
          [name, arity_str] ->
            case Integer.parse(arity_str) do
              {arity, ""} ->
                {:ok, s, t} = build_compound_term(state, "/", [name, arity])
                {s, t}
              _ -> iso_arith_culprit_unknown(state)
            end
          _ -> iso_arith_culprit_unknown(state)
        end
      _ -> iso_arith_culprit_unknown(state)
    end
  end
  defp iso_arith_culprit(state, _val), do: iso_arith_culprit_unknown(state)

  defp iso_arith_culprit_unknown(state) do
    {:ok, s, t} = build_compound_term(state, "/", ["unknown", 0])
    {s, t}
  end

  @doc """
  Throw an ISO-style error from a builtin.

  Wraps the inner err_term in `error(ErrTerm, _)` (Context is a fresh
  unbound var per SPEC §5), binds it into A1, then dispatches via
  execute_throw. execute_throw raises {:wam_throw, _} which the
  nearest enclosing execute_catch (PR #2) catches and tries to match
  against its catcher pattern.

  Returns whatever execute_throw returns: :fail when no catcher
  matches anywhere, otherwise control transfers to the matched
  catchers recovery goal. Callers should treat this as a tail call
  out of the current builtin; the return value flows back through
  execute_builtin to the dispatch sites wrapper.
  """
  def throw_iso_error(state, err_term) do
    fresh_context = {:unbound, make_ref()}
    {:ok, state2, error_compound} =
      build_compound_term(state, "error", [err_term, fresh_context])
    state3 = %{state2 | regs: Map.put(state2.regs, 1, error_compound)}
    execute_throw(state3)
  end

  # Restore state from a CatcherFrame snapshot:
  #   - Trail rolled back to the mark (undoes variable bindings).
  #   - Choice-point stack truncated to the base count (drops any
  #     CPs the dispatched goal pushed).
  #   - Regs and env stack restored from snapshot.
  # Heap is intentionally NOT rolled back — new cells become
  # unreachable garbage but cause no correctness issue. Trail
  # rollback un-binds heap vars that were bound during the goal.
  defp restore_from_catcher_frame(state, frame) do
    unwound = unwind_trail(state, frame.trail_mark)
    current_cp_count = length(unwound.choice_points)
    new_cps =
      if current_cp_count > frame.base_cp_count do
        Enum.drop(unwound.choice_points,
                  current_cp_count - frame.base_cp_count)
      else
        unwound.choice_points
      end
    %{unwound |
      choice_points: new_cps,
      regs: frame.saved_regs,
      y_regs: Map.get(frame, :saved_y_regs, %{}),
      stack: frame.saved_stack}
  end

  # Extract the functor-name part from a "name/arity" string.
  defp parse_functor_name(fn_name) do
    case String.split(fn_name, "/") do
      [name, _arity_str] -> name
      _ -> fn_name
    end
  end

  # Compute (Name, Arity) for a derefd term — used by functor/3.
  # Atomic values (numbers, strings/atoms) report themselves as the
  # name with arity 0. Compound terms unpack from the {:str, F/N}
  # heap cell. Unbound and unrecognised shapes return :fail (build
  # mode is not yet supported).
  defp term_functor_arity(state, {:ref, addr}) do
    case Map.get(state.heap, addr) do
      {:str, fn_name} ->
        {:ok, parse_functor_name(fn_name), parse_functor_arity(fn_name)}
      _ -> :fail
    end
  end
  defp term_functor_arity(_state, v) when is_number(v), do: {:ok, v, 0}
  defp term_functor_arity(_state, v) when is_binary(v), do: {:ok, v, 0}
  defp term_functor_arity(_state, v) when is_atom(v) and not is_nil(v), do: {:ok, v, 0}
  defp term_functor_arity(_state, _), do: :fail

  # Build a fresh compound term with `arity` unbound argument cells
  # for functor/3 in build mode. Atomic-result case (arity 0) just
  # returns the name as the term value. Returns {:ok, state, term}
  # on success or :fail when args are mistyped.
  defp build_functor_term(state, name, 0)
       when is_binary(name) or is_atom(name) or is_number(name) do
    {:ok, state, name}
  end
  defp build_functor_term(state, name, arity)
       when is_integer(arity) and arity > 0 and (is_binary(name) or is_atom(name)) do
    name_str = if is_atom(name), do: Atom.to_string(name), else: name
    fn_name = "#{name_str}/#{arity}"
    addr = state.heap_len
    heap1 = Map.put(state.heap, addr, {:str, fn_name})
    {final_heap, _} =
      Enum.reduce(1..arity, {heap1, addr + 1}, fn _, {h, a} ->
        {Map.put(h, a, {:unbound, {:heap_ref, a}}), a + 1}
      end)
    new_state = %{state | heap: final_heap, heap_len: addr + 1 + arity}
    {:ok, new_state, {:ref, addr}}
  end
  defp build_functor_term(_state, _, _), do: :fail

  # Build a fresh compound term from a functor name and a list of
  # already-evaluated argument values for =../2 in compose mode.
  defp build_compound_term(state, name, args)
       when (is_binary(name) or is_atom(name)) and is_list(args) do
    arity = length(args)
    name_str = if is_atom(name), do: Atom.to_string(name), else: name
    fn_name = "#{name_str}/#{arity}"
    addr = state.heap_len
    heap1 = Map.put(state.heap, addr, {:str, fn_name})
    {final_heap, _} =
      Enum.reduce(args, {heap1, addr + 1}, fn arg, {h, a} ->
        {Map.put(h, a, arg), a + 1}
      end)
    new_state = %{state | heap: final_heap, heap_len: addr + 1 + arity}
    {:ok, new_state, {:ref, addr}}
  end
  defp build_compound_term(_state, _, _), do: :fail

  # Walk a term, allocating a fresh copy with renamed variables for
  # copy_term/2 and throw/1. The var_map argument carries the in-progress mapping
  # from input-var-id to output-fresh-var so the same input var
  # consistently maps to the same fresh output var (sharing
  # preserved). Returns {state, copy, updated_var_map}.
  defp deep_copy_with_fresh_vars(state, {:unbound, id}, var_map) do
    case Map.get(var_map, id) do
      nil ->
        fresh = {:unbound, make_ref()}
        {state, fresh, Map.put(var_map, id, fresh)}
      existing ->
        {state, existing, var_map}
    end
  end
  defp deep_copy_with_fresh_vars(state, {:ref, addr}, var_map) do
    case Map.get(state.heap, addr) do
      {:str, fn_name} ->
        arity = parse_functor_arity(fn_name)
        # Recursively copy each arg, threading state and var_map.
        {args_rev, state2, vm2} =
          if arity > 0 do
            Enum.reduce(1..arity, {[], state, var_map}, fn i, {acc, s, vm} ->
              raw = Map.get(s.heap, addr + i)
              arg_val = deref_var(s, raw)
              {s_next, copy, vm_next} = deep_copy_with_fresh_vars(s, arg_val, vm)
              {[copy | acc], s_next, vm_next}
            end)
          else
            {[], state, var_map}
          end
        args = Enum.reverse(args_rev)
        new_addr = state2.heap_len
        heap1 = Map.put(state2.heap, new_addr, {:str, fn_name})
        {final_heap, _} =
          Enum.reduce(args, {heap1, new_addr + 1}, fn a_val, {h, a} ->
            {Map.put(h, a, a_val), a + 1}
          end)
        new_state = %{state2 | heap: final_heap, heap_len: new_addr + 1 + arity}
        {new_state, {:ref, new_addr}, vm2}
      _ ->
        {state, {:ref, addr}, var_map}
    end
  end
  # The lists and {:struct, f, args} tuples that builtins and aggregates make
  # are not on the heap, but there can be variables in them too.
  defp deep_copy_with_fresh_vars(state, [h | t], var_map) do
    {state, head, var_map} = deep_copy_with_fresh_vars(state, deref_var(state, h), var_map)
    {state, tail, var_map} = deep_copy_with_fresh_vars(state, deref_var(state, t), var_map)
    {state, [head | tail], var_map}
  end
  defp deep_copy_with_fresh_vars(state, {:struct, functor, args}, var_map) do
    {state, args, var_map} = deep_copy_with_fresh_vars(state, args, var_map)
    {state, {:struct, functor, args}, var_map}
  end
  defp deep_copy_with_fresh_vars(state, val, var_map), do: {state, val, var_map}

  defp wam_list_to_native(_state, []), do: {:ok, []}
  defp wam_list_to_native(_state, "[]"), do: {:ok, []}
  defp wam_list_to_native(_state, list) when is_list(list), do: {:ok, list}
  defp wam_list_to_native(state, {:ref, addr}) do
    # Cons cells get tagged either `./2` (early put_list emit) or
    # `[|]/2` (later set_value emit) depending on which lowering arm
    # produced them. Both shapes appear in lists built inline in a
    # clause body — the existing wam_list_length/wam_list_member?
    # check only `./2`, which is a separate audit-noted limitation.
    # We accept both to make append/3 work end-to-end on inline lists.
    case Map.get(state.heap, addr) do
      {:str, cons} when cons in ["./2", "[|]/2"] ->
        [h, tail] = heap_slice(state, addr + 1, 2)
        head_val = deref_var(state, h)
        case wam_list_to_native(state, deref_var(state, tail)) do
          {:ok, rest} -> {:ok, [head_val | rest]}
          :fail -> :fail
        end
      _ -> :fail
    end
  end
  defp wam_list_to_native(_state, _), do: :fail

  defp format_term_for_write({:str, name}), do: name
  defp format_term_for_write({:ref, _} = ref), do: inspect(ref)
  defp format_term_for_write({:unbound, _}), do: "_"
  defp format_term_for_write(v) when is_binary(v), do: v
  defp format_term_for_write(v) when is_number(v), do: to_string(v)
  defp format_term_for_write(v) when is_atom(v), do: Atom.to_string(v)
  defp format_term_for_write(v) when is_list(v) do
    "[" <> Enum.map_join(v, ",", &format_term_for_write/1) <> "]"
  end
  defp format_term_for_write(v), do: inspect(v)

  # Minimal Prolog format/2 implementation. Supports `~~w` (write next
  # arg), `~~a` (atom), `~~d` (integer), `~~s` (string), `~~n` (newline).
  # Unknown directives pass through verbatim — better to print weird
  # output than to crash a debug-line.
  defp prolog_format(state, fmt, args) when is_binary(fmt) do
    do_format(state, String.graphemes(fmt), args, [])
    |> Enum.reverse()
    |> Enum.join("")
  end
  defp prolog_format(state, fmt, args) when is_list(fmt) do
    prolog_format(state, IO.iodata_to_binary(fmt), args)
  end
  defp prolog_format(state, fmt, args) do
    prolog_format(state, format_term_for_write(fmt), args)
  end
  defp do_format(_state, [], _args, acc), do: acc
  defp do_format(state, ["~~", "n" | rest], args, acc) do
    do_format(state, rest, args, ["\n" | acc])
  end
  defp do_format(state, ["~~", d | rest], [arg | args_rest], acc)
       when d in ["w", "a", "d", "s", "p"] do
    do_format(state, rest, args_rest, [format_term_for_write(deref_var(state, arg)) | acc])
  end
  defp do_format(state, [c | rest], args, acc) do
    do_format(state, rest, args, [c | acc])
  end

  defp wam_list_length(_state, []), do: 0
  defp wam_list_length(_state, "[]"), do: 0
  defp wam_list_length(_state, list) when is_list(list), do: length(list)
  defp wam_list_length(state, {:ref, addr}) do
    # Cons cells get tagged either `./2` (early put_list emit) or
    # `[|]/2` (later put_structure emit) depending on which lowering
    # arm produced them. Both shapes appear in inline list literals
    # built in a clause body. Accept both so list-walking builtins
    # work end-to-end on the mixed-functor chains.
    case Map.get(state.heap, addr) do
      {:str, cons} when cons in ["./2", "[|]/2"] ->
        [_h, tail] = heap_slice(state, addr + 1, 2)
        case wam_list_length(state, deref_var(state, tail)) do
          :fail -> :fail
          n -> n + 1
        end
      _ -> :fail
    end
  end
  defp wam_list_length(_state, _), do: :fail

  defp wam_list_member?(_state, _item, []), do: false
  defp wam_list_member?(_state, _item, "[]"), do: false
  defp wam_list_member?(_state, item, list) when is_list(list), do: item in list
  defp wam_list_member?(state, item, {:ref, addr}) do
    case Map.get(state.heap, addr) do
      {:str, cons} when cons in ["./2", "[|]/2"] ->
        [h, tail] = heap_slice(state, addr + 1, 2)
        if deref_var(state, h) == item do
          true
        else
          wam_list_member?(state, item, deref_var(state, tail))
        end
      _ -> false
    end
  end
  defp wam_list_member?(_state, _item, _), do: false

  defp eval_arith(_state, n) when is_number(n), do: n
  # PR #5: unbound input -> {:eval_error, _} throw. Without this
  # clause eval_arith would infinite-loop (`val -> eval_arith(state,
  # deref_var(state, val))` re-derefs to the same unbound). The lax
  # compare / is arms catch {:eval_error, _} and convert to :fail;
  # the ISO variants catch unbound BEFORE this via
  # iso_term_contains_unbound and throw instantiation_error instead.
  defp eval_arith(_state, {:unbound, _}), do: throw({:eval_error, "unbound"})
  defp eval_arith(_state, n) when is_binary(n) do
    # Try integer first and only accept a full-match parse — otherwise
    # `Integer.parse("1.5")` would swallow the `1` and drop the `.5`.
    # Fall back to float only when the integer parse leaves a remainder
    # (i.e. the input was `"1.5"` or `"3.14e2"`), not when the number is
    # genuinely integral like `"1"`. Previous order (Float first) turned
    # every integer head-constant into a float the moment `is/2`
    # touched it, breaking drivers that expected `is_integer(hops)`.
    case Integer.parse(n) do
      {i, ""} -> i
      _ ->
        case Float.parse(n) do
          {f, ""} -> f
          _ -> throw({:eval_error, n})
        end
    end
  end
  defp eval_arith(state, {:ref, addr}) do
    case Map.get(state.heap, addr) do
      {:str, "+/2"} ->
        [v1, v2] = heap_slice(state, addr + 1, 2)
        eval_arith(state, v1) + eval_arith(state, v2)
      {:str, "-/2"} ->
        [v1, v2] = heap_slice(state, addr + 1, 2)
        eval_arith(state, v1) - eval_arith(state, v2)
      {:str, "*/2"} ->
        [v1, v2] = heap_slice(state, addr + 1, 2)
        eval_arith(state, v1) * eval_arith(state, v2)
      # PR #5: integer divide //2 and general divide /. Both follow
      # uniform-fail on divide-by-zero in lax mode (Elixir limitation:
      # BEAM arithmetic raises ArithmeticError on float divide by
      # zero rather than producing IEEE inf/nan; we cannot return
      # inf/nan from pure BEAM arithmetic. See PR #5 description for
      # the deferred IEEE-754 lax behavior). ISO mode catches divide-
      # by-zero BEFORE this via iso_term_has_zero_divide -> throws
      # evaluation_error(zero_divisor) before eval_arith is called.
      {:str, "///2"} ->
        # // is integer division (truncating).
        a = eval_arith(state, hd(heap_slice(state, addr + 1, 1)))
        b = eval_arith(state, hd(heap_slice(state, addr + 2, 1)))
        if b == 0, do: throw({:eval_error, "zero_divisor"}), else: div(a, b)
      {:str, "//2"} ->
        # / is general division — float result when either operand is
        # a float, integer truncate otherwise. Divide by zero fails.
        a = eval_arith(state, hd(heap_slice(state, addr + 1, 1)))
        b = eval_arith(state, hd(heap_slice(state, addr + 2, 1)))
        cond do
          b == 0 -> throw({:eval_error, "zero_divisor"})
          b == 0.0 -> throw({:eval_error, "zero_divisor"})
          is_float(a) or is_float(b) -> a / b
          true -> div(a, b)
        end
      {:str, "mod/2"} ->
        a = eval_arith(state, hd(heap_slice(state, addr + 1, 1)))
        b = eval_arith(state, hd(heap_slice(state, addr + 2, 1)))
        if b == 0, do: throw({:eval_error, "zero_divisor"}),
                   else: Integer.mod(a, b)
      {:str, "rem/2"} ->
        a = eval_arith(state, hd(heap_slice(state, addr + 1, 1)))
        b = eval_arith(state, hd(heap_slice(state, addr + 2, 1)))
        if b == 0, do: throw({:eval_error, "zero_divisor"}), else: rem(a, b)
      val -> eval_arith(state, val)
    end
  end
  defp eval_arith(state, val), do: eval_arith(state, deref_var(state, val))', []).

%% compile_aggregate_helpers_to_elixir(-Code)
%
%  Emits the Tier-2 aggregate-frame substrate: two runtime helpers that
%  consume aggregate-frame choice points but don\'t produce them. See
%  docs/design/WAM_TIERED_LOWERING.md for the full plan.
%
%  An "aggregate frame" is a choice point with an `:agg_type` field set
%  to one of `:findall | :bagof | :setof | :aggregate_all | :sum | :count`.
%  Aggregate wrappers (findall/3, bagof/3, etc.) push such a CP at entry
%  and consume it at exit, accumulating solutions in the CP\'s `:agg_accum`
%  list. Infrastructure PR: no wrapper pushes the marker yet; these
%  helpers are dead code until PR2 adds Tier-2 emission and a later PR
%  adds findall/bagof/aggregate_all.
%
%  `in_forkable_aggregate_frame?/1` answers "may a Tier-2 fan-out emit
%  under the current CP stack?" — true only if the nearest aggregate
%  frame is order-independent (findall/aggregate_all). bagof/setof have
%  witness-variable semantics that forbid naive parallelisation.
%
%  `merge_into_aggregate/2` takes a state and a branch-results list,
%  locates the nearest aggregate frame, and adds the results to its
%  accumulator in their order. Returns the updated state.
compile_aggregate_helpers_to_elixir(Code) :-
    format(string(Code),
'  @doc """
  True if the nearest aggregate frame on the CP stack is forkable
  (findall / aggregate_all — both order-independent). Returns false
  for bagof/setof (witness-variable dependency) and for an empty or
  non-aggregate-bearing CP stack.

  Note on the alphabet: the WAM compiler\'s compile_aggregate_all/5
  emits `:collect` for findall/3 (via the collect-Template wrapper
  in compile_findall/5), but the Elixir target translates
  `collect → findall` at the begin_aggregate emission site
  (agg_type_atom/2 in wam_elixir_lowered_emitter.pl, per
  WAM_ELIXIR_TIER2_FINDALL.md §6.4). Consequently the only
  forkable atoms this function ever sees in emitted modules are
  `:findall` and `:aggregate_all` — `:collect` never reaches the
  runtime substrate.

  Consumed by the Tier-2 wrapper (`par_wrap_segment/4`, PR #1608)
  as a correctness gate: outside a forkable aggregate, parallel
  fan-out would strand solutions that the sequential
  enumeration path would otherwise surface.
  """
  def in_forkable_aggregate_frame?(state) do
    Enum.any?(state.choice_points, fn cp ->
      case Map.get(cp, :agg_type) do
        :findall -> true
        :aggregate_all -> true
        _ -> false
      end
    end)
  end

  @doc """
  True if the newest choice point is the frame of a findall or an
  aggregate_all: the goal has left no alternative and is not inside a
  condition. The Tier-2 wrapper forks only then. Each branch gets the
  choice points as they are, so it would take the alternatives of an
  earlier goal once per branch, and a condition would commit inside a
  branch, where the choice point that it cuts back to is not the parent\'s.
  """
  def aggregate_frame_on_top?(%{choice_points: [%{agg_type: type} | _]}),
    do: type in [:findall, :aggregate_all]
  def aggregate_frame_on_top?(_state), do: false

  @doc """
  Note in the clause\'s env frame, before a call, whether a `!` or a side
  effect of the clause can still run after it. Lowered code of a predicate with
  one of them does this at every call, so the note of an earlier call does not
  stay.
  """
  def note_order_ahead(state, ahead) do
    %{state | stack: note_in_env(state.stack, ahead)}
  end

  defp note_in_env([env | rest], ahead) when is_map(env),
    do: [Map.put(env, :order_ahead, ahead) | rest]
  defp note_in_env([unify_ctx | rest], ahead), do: [unify_ctx | note_in_env(rest, ahead)]

  @doc """
  True if a `!` or a side effect is still to come before the solution reaches
  the aggregate frame on top, in the findall goal itself or in a clause that it
  has called. Such a cut drops the alternatives of the calls before it, and the
  side effect runs once for each of their answers, in order.

  Those clauses have the env frames pushed since the aggregate frame, and the
  goal is in the one below them. The frames further down go on after the
  aggregate: what they do does not concern its solutions.

  A findall/3 that call/N runs has no clause of its own. The frame below is
  then the one of the clause with the call/N, so a cut or a side effect after
  that runs the goal in order without need. That costs time, not answers.
  """
  def order_ahead?(%{choice_points: [%{agg_type: _, stack: outer} | _], stack: stack}) do
    envs = Enum.filter(stack, &is_map/1)
    pushed = length(envs) - Enum.count(outer, &is_map/1)

    envs
    |> Enum.take(pushed + 1)
    |> Enum.any?(&Map.get(&1, :order_ahead, false))
  end

  @doc """
  Run the clause branches of a Tier-2 wrapper in parallel. Returns their
  solutions as one list, in the order of `branches`, whichever ends first.

  A branch runs until its alternatives are used up. backtrack/1 then reaches
  the aggregate frame with the branch_sentinel and gives
  {:branch_exhausted, solutions}, also when the clause has none. It can come
  thrown as {:return, _}: that is how the indexing of a predicate that the
  clause called leaves the clause it did not need.

  Nothing else is the end of a branch. A list without the solutions of one
  branch would look like an answer, so there is no time limit, and whatever
  else a branch gives, throws or raises comes out here. A Prolog exception
  is raised once more in the parent, by merge_into_aggregate/2, which gets
  {:threw, solutions, catch_id, ball, heap, heap_len} for it. With several, it
  is the one of the first clause, and `solutions` are those that come before it.
  """
  def run_branches(branches, branch_state) do
    [sentinel | rest] = branch_state.choice_points
    running = for %{catch: id} <- branch_state.stack, do: id
    sentinel = Map.put(sentinel, :branch_catches, running)
    branch_state = %{branch_state | choice_points: [sentinel | rest]}

    branches
    |> Task.async_stream(&run_branch(&1, branch_state),
         ordered: true, timeout: :infinity, max_concurrency: System.schedulers_online())
    |> Enum.reduce_while([], fn
      {:ok, {:solutions, solutions}}, before -> {:cont, [solutions | before]}
      {:ok, ended}, before -> {:halt, {ended, before}}
    end)
    |> case do
      {{:throw, {:branch_throw, solutions, id, ball, heap, heap_len}, _trace}, before} ->
        {:threw, Enum.concat(Enum.reverse([solutions | before])), id, ball, heap, heap_len}

      {{kind, reason, trace}, _before} ->
        :erlang.raise(kind, reason, trace)

      all ->
        Enum.concat(Enum.reverse(all))
    end
  end

  # In the branch\'s own process, where an uncaught throw would end the parent.
  defp run_branch(branch, branch_state) do
    result =
      try do
        branch.(branch_state)
      catch
        :throw, {:return, returned} -> returned
      end

    case result do
      {:branch_exhausted, solutions} when is_list(solutions) -> {:solutions, solutions}
      _ -> raise "a parallel branch ended before its alternatives were used up"
    end
  catch
    :throw, {:fail, _state} ->
      {:error, RuntimeError.exception("a parallel branch failed outside its aggregate"), __STACKTRACE__}
    kind, reason -> {kind, reason, __STACKTRACE__}
  end

  @doc """
  Add branch results to the nearest aggregate frame\'s accumulator.
  Used by the Tier-2 wrapper after `run_branches/2` has fully exhausted
  all branches, before the parent goes on with the aggregate.

  The list is in the order in which the solutions come. The accumulator has
  the newest one first, as `aggregate_collect/2` leaves it, and
  `finalise_aggregate/4` turns it round.

  If no aggregate frame is present (caller misuse — Tier-2 gate should
  have prevented this), the state is returned unchanged.

  If a branch has thrown a Prolog exception, this does not return: the
  exception goes on in the parent, from the end of the solutions before it. A
  catch/3 that had ended in the branch is still running in the parent, and must
  not get it.
  """
  def merge_into_aggregate(state, {:threw, solutions, id, ball, heap, heap_len}) do
    running = Enum.drop_while(state.stack, &(not match?(%{catch: ^id}, &1)))

    if running == [] and id != :none,
      do: raise "a parallel branch gave an exception for a catch/3 that is not running"

    %{state | stack: running}
    |> merge_into_aggregate(solutions)
    |> adopt_ball(ball, heap, heap_len)
    |> raise_ball(ball)
  end

  def merge_into_aggregate(state, branch_results) when is_list(branch_results) do
    {updated_cps, _merged} =
      Enum.map_reduce(state.choice_points, false, fn cp, merged ->
        cond do
          merged -> {cp, merged}
          Map.has_key?(cp, :agg_type) ->
            prior = Map.get(cp, :agg_accum, [])
            {Map.put(cp, :agg_accum, Enum.reverse(branch_results, prior)), true}
          true -> {cp, merged}
        end
      end)
    %{state | choice_points: updated_cps}
  end

  @doc """
  Per-value aggregator entry point — same role as `aggregate_collect/2`
  but takes the value directly instead of reading from a register.
  Used by kernel-dispatch wrappers running in fold-form, where the
  kernel emits each solution value via a callback instead of building
  a list and calling `merge_into_aggregate/2`.

  Convention matches `aggregate_collect/2`: prepend (O(1)); the final
  `Enum.reverse` in `finalise_aggregate/4` restores encounter order.
  `merge_into_aggregate/2` keeps the same convention for a pre-built
  list.

  Cost note: each call walks `state.choice_points` to find the
  aggregate frame (O(D) where D is the cp-stack depth). For folds
  that emit many values per kernel call, prefer
  `split_at_aggregate_cp/1` — extract the agg cp once, thread its
  `:agg_accum` directly through the fold, reassemble at the end. The
  dispatch wrapper does that.
  """
  def aggregate_push_one(state, value) do
    {updated_cps, _pushed} =
      Enum.map_reduce(state.choice_points, false, fn cp, pushed ->
        cond do
          pushed -> {cp, pushed}
          Map.has_key?(cp, :agg_type) ->
            prior = Map.get(cp, :agg_accum, [])
            {Map.put(cp, :agg_accum, [value | prior]), true}
          true -> {cp, pushed}
        end
      end)
    %{state | choice_points: updated_cps}
  end

  @doc """
  One-pass cp-stack walk that extracts the topmost aggregate frame.
  Returns `{above, agg_cp, below}` where `above` are the cps before
  the aggregate frame (in original order) and `below` are the cps
  after it. Returns `nil` if no aggregate frame is on the stack.

  Use to amortise the cp-stack walk across many fold steps: walk once
  to extract, fold against `agg_cp.agg_accum` directly (avoids one cp
  walk per push), then reassemble via
  `above ++ [updated_agg_cp | below]`. Without this, a fold that
  emits N values into a stack of depth D would do O(N×D) cp walks via
  `aggregate_push_one/2`; with it, the total cp work is O(D).
  """
  def split_at_aggregate_cp(state) do
    split_at_aggregate_cp_loop(state.choice_points, [])
  end

  defp split_at_aggregate_cp_loop([], _above), do: nil
  defp split_at_aggregate_cp_loop([cp | rest], above) do
    if Map.has_key?(cp, :agg_type) do
      {Enum.reverse(above), cp, rest}
    else
      split_at_aggregate_cp_loop(rest, [cp | above])
    end
  end

  @doc """
  Tier-2 runtime cost probe — companion to the static forkMinCost
  gate. The static gate (par_wrap_segment/4) decides at codegen
  time whether a predicates worst-case clause body is heavy enough
  to amortise Task.async_stream overhead. The runtime probe takes a
  measurement on the FIRST invocation of each Tier-2-eligible
  predicate, then sticks with that decision for subsequent calls.

  Decision is keyed by predicate-name string and stored in an ETS
  table created lazily on first call. Three states:

    :probe          — no measurement yet; caller must run sequential
                      and report elapsed time via tier2_probe_update/3.
    :go_sequential  — sequential beat or matched threshold; stay
                      sequential.
    :go_parallel    — sequential exceeded threshold; fan out
                      via Task.async_stream from now on.

  See benchmarks/wam_elixir_tier2_findall.md "Calibration" section
  for the derivation. Both nested_findall and arith workloads
  converge at a sequential-time crossover near 1500us on a 4-core
  box; recommended default is `runtime_cost_probe(1500)`. Setting a
  lower value (e.g. 1000) errs toward fanning out earlier; higher
  values (e.g. 2000) only fork when confidently above crossover.
  """
  def tier2_probe_decision(pred_key) do
    ensure_tier2_probe_table()
    case :ets.lookup(:tier2_cost_probe, pred_key) do
      [{_, decision}] -> decision
      [] -> :probe
    end
  end

  def tier2_probe_update(pred_key, us, threshold_us) do
    ensure_tier2_probe_table()
    decision = if us > threshold_us, do: :go_parallel, else: :go_sequential
    :ets.insert(:tier2_cost_probe, {pred_key, decision})
    :ok
  end

  defp ensure_tier2_probe_table do
    if :ets.whereis(:tier2_cost_probe) == :undefined do
      try do
        :ets.new(:tier2_cost_probe, [:set, :public, :named_table])
        :ok
      rescue
        ArgumentError -> :ok
      end
    end
    :ok
  end

  @doc """
  Point the aggregate frame that was just pushed at the function after
  the matching end_aggregate, where finalise goes on.

  The state.cp that the frame captured is where the clause returns to.
  Finalising with that would jump past the rest of the clause: a goal
  after the aggregate could not make the clause fail, and a second
  findall would be dead code. It has to be known at the push, not at
  end_aggregate: a goal without answers never gets there, and in a
  parallel fan-out only the copies of the frame in the branches do.
  """
  def set_aggregate_continuation(state, next) do
    [agg_cp | rest] = state.choice_points
    %{state | choice_points: [%{agg_cp | cp: next} | rest]}
  end

  @doc """
  Phase 4a substrate — variant of backtrack/1 for parallel-branch
  context. When the topmost CP is an aggregate frame, returns
  {:branch_exhausted, local_accum} INSTEAD of finalising. This lets
  a Tier-2 super-wrappers Task.async_stream branch return its local
  contribution to the parent for merging via merge_into_aggregate/2,
  rather than triggering a finalise that would only see the branchs
  partial accum.

  Phase 4b will wire this into the super-wrappers branch wrapper —
  see WAM_ELIXIR_TIER2_FINDALL_PHASE4.md sections 4.2/4.3 for the
  control flow. Phase 4c activates intra_query_parallel(true) and
  validates end-to-end.

  Behaviour by topmost-CP type:
    - empty stack → {:branch_exhausted, []} — branch produced
      nothing (e.g., the clauses head failed to match).
    - :agg_type set → {:branch_exhausted, Enum.reverse(accum)} —
      branch reached its own agg frame, enumeration is exhausted,
      return local accum (reversed because aggregate_collect
      prepends for O(1)).
    - other CP type → falls through to backtrack_ordinary/3 —
      resume the next clause-body alternative. backtrack_ordinarys
      result (a state via cp.pc.(state), or {:ok, state}) flows
      through; the wrap_segment catch chain may re-enter via
      backtrack/branch_backtrack as enumeration continues.

  Note on wiring: Phase 4a only adds this helper. Phase 4b decides
  how branches route their wrap_segment catches through it (e.g.,
  via a :branch_mode state field that backtrack/1 dispatches on,
  or via super-wrapper-installed catch arms). The proposals
  question 1 (section 9 Q1) asks reviewers about return-vs-throw
  shape; for Phase 4a we use the return shape per the proposal
  default, leaving room for Phase 4b to revisit if needed.
  """
  def branch_backtrack(state) do
    case state.choice_points do
      [] ->
        {:branch_exhausted, []}
      [cp | rest] ->
        case Map.get(cp, :agg_type) do
          nil ->
            backtrack_ordinary(state, cp, rest)
          _agg_type ->
            {:branch_exhausted, Enum.reverse(Map.get(cp, :agg_accum, []))}
        end
    end
  end

  @doc """
  Push an aggregate-frame choice point. Captures the same snapshot
  fields as a try_me_else CP (regs, heap, heap_len, trail, trail_len,
  stack, cp) so finalise_aggregate/4 can restore the pre-aggregate
  state, plus four aggregate-specific fields:

    - :agg_type        — :collect|:findall|:aggregate_all|:sum|:count|
                         :max|:min|:bag|:set (the alphabet emitted by
                         compile_aggregate_all/5 in wam_target.pl).
    - :agg_value_reg   — register holding the per-solution Template
                         value at end_aggregate time.
    - :agg_result_reg  — register that finalise binds the aggregated
                         value to.
    - :agg_accum       — accumulator, prepended to (O(1)) by
                         aggregate_collect/2; reversed at finalise.
                         merge_into_aggregate/2 also writes here for
                         the Tier-2 parallel-fan-out path.

  state.cp is captured as :cp, which compiled code replaces with the
  function after end_aggregate (set_aggregate_continuation/2); finalise
  restores it then tail-calls via the restored state.cp (no separate :agg_return_cp field — the
  proposal §4.1 listed one, but they would always equal :cp at push
  time, so the duplication was dropped during implementation).
  The .pc field is set to nil because aggregate frames have no
  failure target — backtrack/1 routes them to finalise instead of
  resuming a clause.
  """
  def push_aggregate_frame(state, agg_type, value_reg, result_reg) do
    push_aggregate_frame(state, agg_type, value_reg, result_reg, [])
  end

  def push_aggregate_frame(state, agg_type, value_reg, result_reg, witness_regs) do
    cp = %{
      pc: nil,
      regs: state.regs,
      y_regs: state.y_regs,
      heap: state.heap,
      heap_len: state.heap_len,
      cp: state.cp,
      trail: state.trail,
      trail_len: state.trail_len,
      stack: state.stack,
      agg_type: agg_type,
      agg_value_reg: value_reg,
      agg_result_reg: result_reg,
      agg_accum: [],
      agg_witness_regs: witness_regs,
      agg_witness_accum: []
    }
    %{state | choice_points: [cp | state.choice_points]}
  end

  @doc """
  Per-solution collector for sequential fail-driven enumeration.
  Reads value_reg, derefs it, prepends to the nearest aggregate
  frame\'s :agg_accum (O(1)). Returns updated state.

  Atomic values (strings/numbers/atoms) survive trail unwind without
  copy because theyre value types in BEAM. Compound values that
  reference heap cells (e.g. structures from put_structure +
  set_value, emitted by compile_aggregate_alls compound-Template
  construction code) are deep-copied via copy_solution/3 below —
  the captured value becomes a self-contained {:struct, "name/arity",
  [args]} tuple that survives backtracks heap-rewind. Without
  deep-copy, all elements of accum would point to the same heap
  region (because end_aggregates throw fail rewinds the heap; the
  next iterations put_structure overwrites the same addresses).

  If no aggregate frame is present, returns state unchanged (caller
  misuse — emitter should always pair end_aggregate with begin).

  Walk cost: O(N) in choice-point depth per call (for the agg-frame
  search) plus O(M) in heap-structure size (for deep_copy). Both
  acceptable for Phase 3; if Phase 4 profiling shows either
  dominates, separate optimisations can address them.
  """
  def aggregate_collect(state, value_reg) do
    raw = get_reg_raw(state, value_reg)
    {updated_cps, _collected} =
      Enum.map_reduce(state.choice_points, false, fn cp, collected ->
        cond do
          collected -> {cp, collected}
          Map.has_key?(cp, :agg_type) ->
            prior = Map.get(cp, :agg_accum, [])
            val = copy_solution(state, cp, raw)
            cp = Map.put(cp, :agg_accum, [val | prior])
            witness_regs = Map.get(cp, :agg_witness_regs, [])
            cp =
              if witness_regs != [] do
                wvals = Enum.map(witness_regs, fn wr ->
                  deep_copy_value(state, deref_var(state, get_reg(state, wr)))
                end)
                prior_w = Map.get(cp, :agg_witness_accum, [])
                Map.put(cp, :agg_witness_accum, [wvals | prior_w])
              else
                cp
              end
            {cp, true}
          true -> {cp, collected}
        end
      end)
    %{state | choice_points: updated_cps}
  end

  @doc """
  A copy of a solution for an aggregate. The heap cells and the bindings of the
  goal are gone when the aggregate ends, so nothing in the copy may need them:

    {:ref, addr}    a structure, as {:struct, "name/arity", [arg_copies...]}
    {:unbound, _}   its value, or else a new variable: the same one for each
                    place in the solution that has it, another one for each
                    solution
    [h | t] and {:struct, f, args}, which builtins and inner aggregates make:
                    there can be variables in them too
    anything else   an atomic value, as it is

  A {:ref, addr} to a cell that is no structure is an error.

  With free variables, as a bagof or setof can have them, a solution can share
  a variable with their values, and the solutions are grouped by these. So a
  variable without a value stays as it is in both, until finalise_aggregate/4
  has the groups and gives each its own variables.
  """
  def copy_solution(state, agg_cp, val) do
    vars = if grouped?(agg_cp), do: :keep, else: %{}
    elem(copy_out(state, val, vars), 0)
  end

  defp grouped?(agg_cp),
    do: Map.get(agg_cp, :agg_witness_regs, []) != [] or Map.get(agg_cp, :meta_witness_refs, []) != []

  @doc "The value of a free variable of a bagof or setof: see copy_solution/3."
  def deep_copy_value(state, val), do: elem(copy_out(state, val, :keep), 0)

  # New variables for the values of the free variables and the solutions of one
  # group. No variable is looked up here: the ones in the group had no value, and
  # their heap cells are free by now.
  defp own_variables({witness_vals, solutions}) do
    {[witness_vals | solutions], _vars} = rename([witness_vals | solutions], %{})
    {witness_vals, solutions}
  end

  defp rename({:unbound, id}, vars) do
    vars = Map.put_new_lazy(vars, id, fn -> {:unbound, make_ref()} end)
    {Map.fetch!(vars, id), vars}
  end
  defp rename({:struct, functor, args}, vars) do
    {args, vars} = rename(args, vars)
    {{:struct, functor, args}, vars}
  end
  defp rename([h | t], vars) do
    {head, vars} = rename(h, vars)
    {tail, vars} = rename(t, vars)
    {[head | tail], vars}
  end
  defp rename(val, vars), do: {val, vars}

  defp copy_out(state, {:write_hole, addr}, vars),
    do: copy_out(state, {:unbound, {:heap_ref, addr}}, vars)
  defp copy_out(state, {:unbound, id} = var, vars) do
    case deref_var(state, var) do
      ^var when vars == :keep -> {var, vars}
      ^var when is_map_key(vars, id) -> {Map.fetch!(vars, id), vars}
      ^var ->
        fresh = {:unbound, make_ref()}
        {fresh, Map.put(vars, id, fresh)}
      val -> copy_out(state, val, vars)
    end
  end
  defp copy_out(state, {:ref, addr}, vars) do
    case Map.get(state.heap, addr) do
      {:str, functor} ->
        args = heap_slice(state, addr + 1, parse_functor_arity(functor))
        copy_out(state, {:struct, functor, args}, vars)
      cell ->
        raise "an aggregate cannot copy its solution: no structure at #{addr}, but #{inspect(cell)}"
    end
  end
  defp copy_out(state, {:struct, functor, args}, vars) do
    {args, vars} = Enum.map_reduce(args, vars, &copy_out(state, &1, &2))
    {{:struct, functor, args}, vars}
  end
  defp copy_out(state, [h | t], vars) do
    {head, vars} = copy_out(state, h, vars)
    {tail, vars} = copy_out(state, t, vars)
    {[head | tail], vars}
  end
  defp copy_out(_state, val, vars), do: {val, vars}

  # Coinductive == on the current heap. seen holds {addr_a, addr_b}
  # pairs of structure cells already assumed equal. Re-entering a pair
  # is success, which is what makes X = f(f(X)) and Y = f(Y) equal
  # without copying either term. A {:struct, functor, args} value is a
  # copy already produced for an aggregate; it is matched against a
  # heap structure argument-wise so acyclic == stays the same as
  # deep_copy_value then Elixir ==.
  defp terms_equal?(state, a, b) do
    terms_equal?(state, a, b, MapSet.new())
  end

  defp terms_equal?(state, a0, b0, seen) do
    a = eq_view(state, a0)
    b = eq_view(state, b0)
    cond do
      a == b -> true
      match?({:heap_str, _, _}, a) and match?({:heap_str, _, _}, b) ->
        {:heap_str, aa, fa} = a
        {:heap_str, ba, fb} = b
        key = {aa, ba}
        cond do
          MapSet.member?(seen, key) -> true
          fa != fb -> false
          true ->
            arity = parse_functor_arity(fa)
            eq_paired_args(state, aa, ba, arity, MapSet.put(seen, key))
        end
      match?({:heap_str, _, _}, a) and match?({:struct, _, _}, b) ->
        eq_heap_vs_struct(state, a, b, seen)
      match?({:struct, _, _}, a) and match?({:heap_str, _, _}, b) ->
        eq_heap_vs_struct(state, b, a, seen)
      match?({:struct, _, _}, a) and match?({:struct, _, _}, b) ->
        {:struct, fa, args_a} = a
        {:struct, fb, args_b} = b
        fa == fb and length(args_a) == length(args_b) and
          Enum.all?(Enum.zip(args_a, args_b), fn {x, y} -> terms_equal?(state, x, y, seen) end)
      true -> false
    end
  end

  defp eq_view(state, {:write_hole, addr}) do
    eq_view(state, {:unbound, {:heap_ref, addr}})
  end
  defp eq_view(state, {:unbound, _} = unb) do
    derefed = deref_var(state, unb)
    if derefed == unb, do: unb, else: eq_view(state, derefed)
  end
  defp eq_view(state, {:ref, addr} = ref) do
    case Map.get(state.heap, addr) do
      {:str, functor} -> {:heap_str, addr, eq_functor(functor)}
      _ -> ref
    end
  end
  # An aggregate hands back native lists: the same terms as "[]" and as the
  # cons cells that a clause builds, which put_list calls "./2".
  defp eq_view(_state, []), do: "[]"
  defp eq_view(_state, [h | t]), do: {:struct, "[|]/2", [h, t]}
  defp eq_view(_state, {:struct, functor, args}), do: {:struct, eq_functor(functor), args}
  defp eq_view(_state, val), do: val

  defp eq_functor("./2"), do: "[|]/2"
  defp eq_functor(functor), do: functor

  defp eq_paired_args(_state, _aa, _ba, 0, _seen), do: true
  defp eq_paired_args(state, aa, ba, n, seen) when n > 0 do
    Enum.all?(1..n, fn i ->
      terms_equal?(state, Map.get(state.heap, aa + i), Map.get(state.heap, ba + i), seen)
    end)
  end

  defp eq_heap_vs_struct(state, {:heap_str, addr, functor}, {:struct, functor2, args}, seen) do
    arity = parse_functor_arity(functor)
    if functor != functor2 or length(args) != arity do
      false
    else
      eq_heap_struct_args(state, addr, args, arity, seen)
    end
  end

  defp eq_heap_struct_args(_state, _addr, _args, 0, _seen), do: true
  defp eq_heap_struct_args(state, addr, args, n, seen) when n > 0 do
    Enum.all?(Enum.with_index(args, 1), fn {arg, i} ->
      terms_equal?(state, Map.get(state.heap, addr + i), arg, seen)
    end)
  end

  @doc """
  Reduce :agg_accum per :agg_type, bind the result to :agg_result_reg,
  restore the pre-aggregate snapshot, and tail-call the saved
  continuation (the restored state.cp). Called by backtrack/1 when
  the popped CP carries :agg_type.

  :collect / :findall / :aggregate_all → reversed list (preserves
  enumeration order for sequential; non-deterministic for the
  parallel Tier-2 path, which is acceptable because both forkable
  aggregators are order-independent by definition).

  :sum / :count / :max / :min mirror compile_aggregate_all/5\'s
  alphabet. :bag is collect-with-duplicates; :set deduplicates.

  Empty-accumulator semantics:
    :collect/:findall/:aggregate_all/:bag/:set → []
    :sum   → 0     (Enum.sum identity)
    :count → 0     (length identity)
    :max/:min → throws {:fail, state} — no identity exists, and
                returning nil would silently propagate as a non-WAM
                value into downstream get_constant unification. Fail
                is the canonical Prolog semantics for max/min over
                an empty bag.
  """
  # Standard order of terms (ISO §7.2): Var < Number < Atom <
  # String < Compound. Within each class, natural ordering. Compound
  # terms compare by arity then functor name then args (recursive).
  # Used by :setof to produce sorted, dedup-ready output. Bag values
  # are atomic (strings/numbers/atoms) or {:struct, "name/arity",
  # [args]} from deep_copy_value/2 — the captured-value shape is
  # what we sort.
  def standard_term_compare(a, b) do
    standard_term_compare_lt(a, b)
  end

  defp term_class({:unbound, _}), do: 0
  defp term_class(v) when is_number(v), do: 1
  defp term_class(v) when is_atom(v), do: 2
  defp term_class(v) when is_binary(v), do: 3
  defp term_class({:struct, _, _}), do: 4
  defp term_class({:str, _}), do: 4
  defp term_class({:ref, _}), do: 4
  defp term_class(_), do: 5

  defp standard_term_compare_lt(a, b) do
    ca = term_class(a)
    cb = term_class(b)
    cond do
      ca != cb -> ca <= cb
      ca == 1 -> a <= b   # numbers
      ca == 2 -> Atom.to_string(a) <= Atom.to_string(b)
      ca == 3 -> a <= b   # binaries (atoms-as-strings + actual strings)
      ca == 4 -> compound_lt(a, b)
      true -> true        # fallback for unknowns; deterministic order
    end
  end

  defp compound_lt({:struct, name_a, args_a}, {:struct, name_b, args_b}) do
    arity_a = length(args_a)
    arity_b = length(args_b)
    cond do
      arity_a != arity_b -> arity_a <= arity_b
      name_a != name_b -> name_a <= name_b
      true -> args_list_lt(args_a, args_b)
    end
  end
  defp compound_lt(a, b), do: inspect(a) <= inspect(b)

  defp args_list_lt([], []), do: true
  defp args_list_lt([a | as], [b | bs]) do
    cond do
      a == b -> args_list_lt(as, bs)
      true -> standard_term_compare_lt(a, b)
    end
  end
  defp args_list_lt(_, _), do: true

  def finalise_aggregate(state, agg_cp, rest_cps, agg_type) do
    # The frame is off the stack from here on, also when the aggregate fails.
    state = restore_aggregate_snapshot(state, agg_cp, rest_cps)
    accum_rev = Enum.reverse(agg_cp.agg_accum)
    witness_regs = Map.get(agg_cp, :agg_witness_regs, [])
    meta_witness_refs = Map.get(agg_cp, :meta_witness_refs, [])
    witness_accum_rev = Enum.reverse(Map.get(agg_cp, :agg_witness_accum, []))
    has_witnesses = (witness_regs != [] or meta_witness_refs != []) and
                    witness_accum_rev != []

    # Witness-group path for bagof/setof with free witnesses.
    if agg_type in [:bagof, :setof] and has_witnesses do
      if accum_rev == [], do: throw({:fail, state})
      groups = group_by_witness(accum_rev, witness_accum_rev, agg_type) |> Enum.map(&own_variables/1)
      if groups == [], do: throw({:fail, state})
      finalise_witness_group(state, agg_cp, groups)
    else
      result =
        case agg_type do
          t when t in [:collect, :findall, :aggregate_all, :bag] -> accum_rev
          :set -> accum_rev |> Enum.sort(&standard_term_compare/2) |> Enum.uniq()
          :bagof ->
            if accum_rev == [],
              do: throw({:fail, state}),
              else: accum_rev
          :setof ->
            if accum_rev == [],
              do: throw({:fail, state}),
              else:
                accum_rev
                |> Enum.sort(&standard_term_compare/2)
                |> Enum.uniq()
          :sum -> Enum.sum(accum_rev)
          :count -> length(accum_rev)
          :max ->
            if accum_rev == [], do: throw({:fail, state}), else: best_number(accum_rev, &>/2)
          :min ->
            if accum_rev == [], do: throw({:fail, state}), else: best_number(accum_rev, &</2)
        end
      restored =
        bind_aggregate_outputs(state, aggregate_outputs(agg_cp, []), {[], result})
    # No env-frame pop here. The pop logic from #1661 (which
    # simulated deallocate to handle the case where end_aggregates
    # throw fail bypassed the predicates deallocate) is no longer
    # needed: with the end_aggregate sub-segment split (this PR),
    # the post-end_aggregate sub-segment ALWAYS contains the
    # predicates deallocate (or, for findalls in the middle of a
    # body, more body code that eventually reaches deallocate).
    # agg_cp.cp points at that sub-segment thanks to
    # set_aggregate_continuation/2. The natural deallocate handles env
    # cleanup correctly for all cases: single-level findall (k2 =
    # deallocate+proceed), nested findall (inner_k2 = deallocate
    # restoring outer_k1 as cp, then proceed jumps to outer_k1),
    # and multi-findall in one body (k2..k_n stay in the predicates
    # frame, the final k_last deallocates).
    #
    # Removing the pop also fixes the multi-findall-in-one-body
    # bug: the prior pop overwrote agg_cp.cp with env.cp during
    # restoration, defeating set_aggregate_continuation.
      restored.cp.(restored)
    end
  end

  # max and min of aggregate_all/3. An integer is compared with a float as a
  # float, and of an equal integer and float it is the float, as in SWI-Prolog.
  defp best_number(numbers, better) do
    Enum.reduce(numbers, fn
      n, best when is_integer(n) and is_float(best) ->
        if better.(n * 1.0, best), do: n, else: best
      n, best when is_float(n) and is_integer(best) ->
        if better.(best * 1.0, n), do: best, else: n
      n, best ->
        if better.(n, best), do: n, else: best
    end)
  end

  # Group solutions by witness-variable equality. Returns a list of
  # {witness_values, template_values} pairs. For setof, groups are
  # sorted by witness values (ISO standard order) and template values
  # within each group are sorted and deduped.
  defp group_by_witness(vals, wvals, agg_type) do
    zipped = Enum.zip(vals, wvals)
    grouped =
      Enum.group_by(zipped, fn {_v, w} -> w end, fn {v, _w} -> v end)
      |> Enum.map(fn {wkey, templates} ->
        sorted_templates =
          case agg_type do
            :setof ->
              templates
              |> Enum.sort(&standard_term_compare/2)
              |> Enum.uniq()
            _ ->
              templates
          end
        {wkey, sorted_templates}
      end)
      |> Enum.sort(fn {w1, _}, {w2, _} ->
        standard_term_compare(w1, w2)
      end)
    grouped
  end

  # Bind the first group and leave a choice point for the others. The
  # choice point holds the state from before any group is bound.
  defp finalise_witness_group(restored, agg_cp, [group | remaining]) do
    outputs = aggregate_outputs(agg_cp, Map.get(agg_cp, :agg_witness_regs, []))
    restored =
      if remaining != [] do
        iter_cp = %{
          pc: {:agg_next_group, remaining, outputs},
          regs: restored.regs,
          y_regs: restored.y_regs,
          heap: restored.heap,
          heap_len: restored.heap_len,
          cp: restored.cp,
          trail: restored.trail,
          trail_len: restored.trail_len,
          stack: restored.stack
        }
        %{restored | choice_points: [iter_cp | restored.choice_points]}
      else
        restored
      end
    restored = bind_aggregate_outputs(restored, outputs, group)
    restored.cp.(restored)
  end

  defp restore_aggregate_snapshot(state, agg_cp, rest_cps) do
    %{state |
      regs: agg_cp.regs,
      y_regs: Map.get(agg_cp, :y_regs, %{}),
      heap: agg_cp.heap,
      heap_len: agg_cp.heap_len,
      trail: agg_cp.trail,
      trail_len: agg_cp.trail_len,
      stack: agg_cp.stack,
      cp: agg_cp.cp,
      choice_points: rest_cps
    }
  end

  # Where the witnesses and the result of an aggregate go: registers for an
  # inlined one, the variables themselves for a meta-called one
  # (agg_result_reg == -1).
  defp aggregate_outputs(%{agg_result_reg: -1} = agg_cp, _witness_regs) do
    {Map.get(agg_cp, :meta_witness_refs, []), Map.get(agg_cp, :meta_result_ref)}
  end
  defp aggregate_outputs(agg_cp, witness_regs) do
    {Enum.map(witness_regs, &({:reg, &1})), {:reg, agg_cp.agg_result_reg}}
  end

  # Unify the outputs with one group of answers. An output that is bound
  # already, or shared with another variable, is treated as in any other
  # goal; a mismatch fails, and the next group or an older choice point
  # goes on.
  defp bind_aggregate_outputs(state, {witnesses, result}, {wvals, vals}) do
    Enum.zip([result | witnesses], [vals | wvals])
    |> Enum.reduce(state, fn {output, value}, st ->
      term =
        case output do
          {:reg, reg} -> get_reg(st, reg)
          _ -> output
        end
      case unify(st, term, value) do
        {:ok, st1} -> st1
        :fail -> throw({:fail, st})
      end
    end)
  end', []).

% ============================================================================
% ASSEMBLY: Combine Phase 2 + Phase 3
% ============================================================================

%% compile_wam_runtime_to_elixir(+Options, -Code)
compile_wam_runtime_to_elixir(Options, Code) :-
    option(runtime_parser_mode(RuntimeParserMode), Options, none),
    elixir_runtime_parser_mode_literal(RuntimeParserMode, RuntimeParserModeCode),
    compile_step_wam_to_elixir(Options, StepCode),
    compile_wam_helpers_to_elixir(Options, HelpersCode),
    compile_fact_source_runtime_to_elixir(FactSourceCode),
    format(string(Code),
'defmodule WamRuntime do
  @moduledoc "WAM Virtual Machine runtime - generated by UnifyWeaver"

  def runtime_parser, do: ~w

  defmodule WamState do
    # heap is a map keyed by integer address; heap_len is the next free addr.
    # trail_len caches list length to avoid O(n) re-measure on unwind.
    # code is a tuple so fetch is O(1) via elem/2 instead of O(pc) via Enum.at.
    # Phase A perf: O(1) append/read/replace instead of list O(n) operations.
    defstruct pc: 1, cp: :halt, regs: %{}, y_regs: %{},
              heap: %{}, heap_len: 0,
              trail: [], trail_len: 0,
              choice_points: [], stack: [], code: {}, labels: %{},
              # arg_vars is the list of {reg_id, unbound_tuple} for each
              # caller-supplied unbound arg. Set by run(args) at entry so
              # next_solution/1 can rematerialise output regs on every
              # solution (A-regs get clobbered as scratch during clauses).
              arg_vars: [],
              # cut_point is the choice_points list as it was when the
              # latest predicate was entered, before that predicate pushed
              # one for its own next clause. `allocate` saves it to the env
              # frame, where `!` reads it (see cut_to_clause/1).
              cut_point: [],
              # parallel_depth counts how many Tier-2 parallel fan-outs
              # are currently active on this branch of the search. The
              # Tier-2 wrapper increments it when spawning Task.async_stream
              # children and checks > 0 to short-circuit back to
              # sequential — prevents B^D spark explosion on recursive
              # predicates. See docs/design/WAM_TIERED_LOWERING.md.
              parallel_depth: 0,
              # branch_mode marks a snapshot as belonging to a Tier-2
              # parallel-branch task. When true, backtrack/1 routes
              # aggregate-frame CPs to branch_backtracks return-shape
              # (returning local accum to the parent for merging) rather
              # than to finalise_aggregate (which would only see the
              # branchs partial accum). Set by the super-wrapper when
              # forking; preserved across the branchs internal
              # enumeration. See WAM_ELIXIR_TIER2_FINDALL_PHASE4.md
              # section 4 for the protocol.
              branch_mode: false,
              # Side-stack of catch/3 frames (PR #2). Each frame holds the
              # catcher pattern, the recovery goal, and enough state
              # snapshot to restore on a matching throw. Walked from the
              # top in execute_throw. Pushed in execute_catch; popped on
              # the protected goals normal proceed (or after a matching
              # recovery dispatches). See WAM_ELIXIR_GAPS_SPECIFICATION.md
              # PR #2 §4.1.
              catcher_frames: []
  end

~w

~w
end

~w', [RuntimeParserModeCode, StepCode, HelpersCode, FactSourceCode]).

elixir_runtime_parser_mode_literal(none,
    '%{kind: :none, entry: nil, source: nil}') :- !.
elixir_runtime_parser_mode_literal(native(Entry), Code) :-
    !,
    format(string(Code),
           '%{kind: :native, entry: :~w, source: nil}',
           [Entry]).
elixir_runtime_parser_mode_literal(compiled(SourceModule), Code) :-
    format(string(Code),
           '%{kind: :compiled, entry: nil, source: :~w}',
           [SourceModule]).

%% compile_fact_source_runtime_to_elixir(-Code)
%  Emits the Phase-D external_source runtime: FactSource behaviour,
%  FactSource.Tsv adaptor, and FactSourceRegistry. Generic enough
%  that future adaptors (SQLite, ETS, hash-table artifacts, etc.)
%  plug in by implementing the behaviour — mirrors C# query runtime\'s
%  IRetentionAwareRelationProvider + preprocessed-artifact direction.
compile_fact_source_runtime_to_elixir(Code) :-
    format(string(Code),
'defmodule WamRuntime.FactSource do
  @moduledoc """
  Logical access contract for fact-only predicates backed by external
  data. TSV today; SQLite / ETS / hash-table artifacts tomorrow.

  Drivers register a concrete source for a predicate before calling
  its `run/1`. The generated `external_source` layout looks the
  source up by predicate indicator, then dispatches through this
  module\'s facade which forwards to the struct\'s module.
  """

  @callback open(term(), pos_integer(), term()) :: struct()
  @callback stream_all(struct(), term()) :: Enumerable.t()
  @callback lookup_by_arg1(struct(), term(), term()) :: Enumerable.t()
  @callback close(struct(), term()) :: :ok

  @optional_callbacks close: 2

  # Struct-based dispatch so the caller doesn\'t need to know which
  # concrete module implements the behaviour.
  def stream_all(%module{} = handle, state), do: module.stream_all(handle, state)
  def lookup_by_arg1(%module{} = handle, key, state), do: module.lookup_by_arg1(handle, key, state)
  def close(%module{} = handle, state) do
    if function_exported?(module, :close, 2), do: module.close(handle, state), else: :ok
  end
end

defmodule WamRuntime.FactSource.Tsv do
  @moduledoc """
  Two-column TSV fact source. Loads the file eagerly on `open/3`,
  caches rows as a tuple list and a first-arg index map. Later
  adaptors may stream or memory-map; the behaviour contract does
  not require eager retention.

  Spec fields:
    path    — path to the TSV file (required)
    arity   — number of columns per row (required; only 2 supported)
    header  — :skip (default) discards the first line; :none keeps it
  """
  @behaviour WamRuntime.FactSource
  defstruct [:path, :arity, :rows, :by_arg1]

  @impl true
  def open(%{path: path, arity: arity} = spec, _pred_arity, _state) when arity == 2 do
    header_mode = Map.get(spec, :header, :skip)

    stream = File.stream!(path)

    stream =
      case header_mode do
        :skip -> Stream.drop(stream, 1)
        :none -> stream
      end

    rows =
      stream
      |> Enum.map(fn line ->
        [a, b] = line |> String.trim_trailing("\n") |> String.split("\t", parts: 2)
        {a, b}
      end)

    by_arg1 =
      rows
      |> Enum.reverse()
      |> Enum.reduce(%{}, fn {a, _b} = tuple, acc ->
        Map.update(acc, a, [tuple], &[tuple | &1])
      end)

    %__MODULE__{path: path, arity: arity, rows: rows, by_arg1: by_arg1}
  end

  @impl true
  def stream_all(%__MODULE__{rows: rows}, _state), do: rows

  @impl true
  def lookup_by_arg1(%__MODULE__{by_arg1: idx}, key, _state) do
    Map.get(idx, key, [])
  end

  @impl true
  def close(_handle, _state), do: :ok
end

defmodule WamRuntime.FactSource.Ets do
  @moduledoc """
  ETS-table fact source. Lightweight second adaptor that proves the
  FactSource behaviour is generic — zero external deps (ETS ships
  with OTP) and a storage shape meaningfully different from the
  TSV adaptor\'s list-of-tuples. The driver populates the table
  before registering the source; the adaptor just wraps the table
  reference and forwards lookups.

  Spec fields:
    table   — ETS table identifier or named atom (required)
    arity   — number of columns per tuple (required; only 2 supported)

  Keying convention: arg1 is the ETS key. Use a :bag table if a
  single arg1 can map to multiple tuples (e.g. `category_parent/2`);
  :set tables are fine for unique-key predicates.
  """
  @behaviour WamRuntime.FactSource
  defstruct [:table, :arity]

  @impl true
  def open(%{table: table, arity: arity}, _pred_arity, _state) when arity == 2 do
    %__MODULE__{table: table, arity: arity}
  end

  @impl true
  def stream_all(%__MODULE__{table: table}, _state), do: :ets.tab2list(table)

  @impl true
  def lookup_by_arg1(%__MODULE__{table: table}, key, _state) do
    :ets.lookup(table, key)
  end

  @impl true
  def close(_handle, _state), do: :ok
end

defmodule WamRuntime.FactSource.Sqlite do
  @moduledoc """
  SQLite fact source. Disk-backed artifact adaptor — the
  "preprocessed-artifact" shape `PREPROCESSED_PREDICATE_ARTIFACTS.md`
  describes for the C# side, but for Elixir. Predicates too large to
  inline can live in a .sqlite file; the runtime prepares the two
  queries once per source and steps them per call.

  **Driver must add `:exqlite` to its own mix deps** before loading
  this generated runtime. To keep the runtime dep-free for drivers
  that don\'t use SQLite, this module references `Exqlite.Sqlite3`
  indirectly via `Module.concat/1`; the reference is resolved at
  call time, so compilation does not fail if `:exqlite` is absent
  (you just get an `UndefinedFunctionError` when the adaptor is
  actually used).

  Spec fields:
    path          — path to the .sqlite file (required)
    query_all     — SQL returning all rows as 2-column result set
                    (required; e.g. "SELECT a, b FROM cp")
    query_by_arg1 — SQL with one bound parameter returning matching
                    rows (required; e.g. "SELECT a, b FROM cp WHERE a = ?1")
    arity         — number of columns per tuple (required; only 2 supported)
  """
  @behaviour WamRuntime.FactSource
  defstruct [:db, :query_all, :query_by_arg1, :arity]

  # Resolve Exqlite.Sqlite3 indirectly so the runtime still compiles
  # when the driver hasn\'t added :exqlite. Callers who never touch
  # this adaptor pay zero cost; callers who do get a clear
  # UndefinedFunctionError at open/3.
  defp sqlite3_module, do: Module.concat([Exqlite, Sqlite3])

  @impl true
  def open(%{path: path, query_all: q_all, query_by_arg1: q_by1, arity: arity},
           _pred_arity, _state) when arity == 2 do
    mod = sqlite3_module()
    {:ok, db} = apply(mod, :open, [path])
    %__MODULE__{db: db, query_all: q_all, query_by_arg1: q_by1, arity: arity}
  end

  @impl true
  def stream_all(%__MODULE__{db: db, query_all: q_all}, _state) do
    mod = sqlite3_module()
    {:ok, stmt} = apply(mod, :prepare, [db, q_all])
    try do
      collect_rows(mod, db, stmt, [])
    after
      apply(mod, :release, [db, stmt])
    end
  end

  @impl true
  def lookup_by_arg1(%__MODULE__{db: db, query_by_arg1: q_by1}, key, _state) do
    mod = sqlite3_module()
    {:ok, stmt} = apply(mod, :prepare, [db, q_by1])
    try do
      :ok = apply(mod, :bind, [db, stmt, [key]])
      collect_rows(mod, db, stmt, [])
    after
      apply(mod, :release, [db, stmt])
    end
  end

  @impl true
  def close(%__MODULE__{db: db}, _state) do
    apply(sqlite3_module(), :close, [db])
    :ok
  end

  defp collect_rows(mod, db, stmt, acc) do
    case apply(mod, :step, [db, stmt]) do
      :done -> Enum.reverse(acc)
      {:row, row} -> collect_rows(mod, db, stmt, [List.to_tuple(row) | acc])
      _other -> Enum.reverse(acc)
    end
  end
end

defmodule WamRuntime.FactSource.Lmdb do
  @moduledoc """
  LMDB fact source. Memory-mapped key/value store — the response to
  the materialisation-cost bottleneck above 100k+ facts documented
  in docs/WAM_TARGET_ROADMAP.md. Mirrors what Haskell uses, with
  one important caveat: targets the **safe key/value API**, not the
  raw-pointer interface that caused crashes in the Haskell pipeline.
  Lookups go through txn_get and cursor get/get-next, never through
  raw-pointer dereferences.

  Driver responsibility:
    1. Add an LMDB binding to its mix deps. The runtime expects a
       module named `Elmdb`; the Hex `:elmdb` package exposes an
       Erlang module named `:elmdb`, so real drivers should provide a
       tiny bridge module with the function names used below. To keep
       this runtime dep-free for drivers that dont use LMDB, the module
       is referenced indirectly via Module.concat — same trick as the
       SQLite adaptor uses for :exqlite.
    2. Open the LMDB env + database handle (dbi). Populate facts.
    3. Pass env/dbi to this adaptors open/3 via the spec.

  Spec fields:
    env     — LMDB env handle (required; pre-opened by driver)
    dbi     — LMDB database handle within env (required)
    arity   — number of columns per tuple (required; only 2 supported)
    dupsort — true if a single arg1 maps to multiple arg2s (default
              false; matches the LMDB MDB_DUPSORT flag the driver
              should have set when opening the dbi)

  Keying convention: the LMDB key is arg1; the value is arg2 (or
  one of several arg2s under MDB_DUPSORT). lookup_by_arg1 uses
  txn_get for unique keys and cursor MDB_SET / MDB_NEXT_DUP for
  dupsort.
  """
  @behaviour WamRuntime.FactSource
  defstruct [:env, :dbi, :arity, :dupsort]

  defp lmdb_module, do: Module.concat([Elmdb])

  @impl true
  def open(%{env: env, dbi: dbi, arity: arity} = spec, _pred_arity, _state)
      when arity == 2 do
    %__MODULE__{
      env: env,
      dbi: dbi,
      arity: arity,
      dupsort: Map.get(spec, :dupsort, false)
    }
  end

  @impl true
  def stream_all(%__MODULE__{env: env, dbi: dbi}, _state) do
    mod = lmdb_module()
    {:ok, txn} = apply(mod, :ro_txn_begin, [env])
    try do
      {:ok, cur} = apply(mod, :ro_txn_cursor_open, [txn, dbi])
      try do
        scan_cursor_all(mod, cur, [])
      after
        apply(mod, :ro_txn_cursor_close, [cur])
      end
    after
      apply(mod, :ro_txn_commit, [txn])
    end
  end

  @impl true
  def lookup_by_arg1(%__MODULE__{env: env, dbi: dbi, dupsort: dupsort}, key, _state) do
    mod = lmdb_module()
    {:ok, txn} = apply(mod, :ro_txn_begin, [env])
    try do
      if dupsort do
        {:ok, cur} = apply(mod, :ro_txn_cursor_open, [txn, dbi])
        try do
          collect_dupsort(mod, cur, key)
        after
          apply(mod, :ro_txn_cursor_close, [cur])
        end
      else
        case apply(mod, :txn_get, [txn, dbi, key]) do
          {:ok, val} -> [{key, val}]
          :not_found -> []
          _ -> []
        end
      end
    after
      apply(mod, :ro_txn_commit, [txn])
    end
  end

  @impl true
  def close(%__MODULE__{env: _env}, _state) do
    # Env lifecycle belongs to the driver — multiple FactSources may
    # share one env. The driver calls env_close when its done.
    :ok
  end

  # Scan the entire database via cursor MDB_FIRST + MDB_NEXT.
  defp scan_cursor_all(mod, cur, acc) do
    case apply(mod, :ro_txn_cursor_get, [cur, :first, nil]) do
      {:ok, k, v} -> scan_cursor_next(mod, cur, [{k, v} | acc])
      :not_found -> Enum.reverse(acc)
      _ -> Enum.reverse(acc)
    end
  end

  defp scan_cursor_next(mod, cur, acc) do
    case apply(mod, :ro_txn_cursor_get, [cur, :next, nil]) do
      {:ok, k, v} -> scan_cursor_next(mod, cur, [{k, v} | acc])
      :not_found -> Enum.reverse(acc)
      _ -> Enum.reverse(acc)
    end
  end

  # Dupsort scan: position cursor at MDB_SET key, then walk
  # MDB_NEXT_DUP until exhausted.
  defp collect_dupsort(mod, cur, key) do
    case apply(mod, :ro_txn_cursor_get, [cur, :set, key]) do
      {:ok, ^key, v} -> collect_dupsort_next(mod, cur, key, [{key, v}])
      :not_found -> []
      _ -> []
    end
  end

  defp collect_dupsort_next(mod, cur, key, acc) do
    case apply(mod, :ro_txn_cursor_get, [cur, :next_dup, nil]) do
      {:ok, ^key, v} -> collect_dupsort_next(mod, cur, key, [{key, v} | acc])
      _ -> Enum.reverse(acc)
    end
  end
end

defmodule WamRuntime.FactSource.LmdbIntIds do
  @moduledoc """
  LMDB FactSource variant that exposes integer IDs end-to-end. Designed
  for production-scale workloads (>50k unique nodes) where atom-interning
  is not viable due to BEAMs atom-table cap (~~1M default), and where the
  in-memory int-tuple FactSource recipe from PR #1815 wouldnt fit RAM
  (~~1M categories at full Wikipedia scale).

  See `docs/proposals/wam_elixir_lmdb_int_id_factsource.md` for the full
  architecture rationale; this moduledoc is the API summary only.

  Status: function bodies are wired and covered by a MockElmdb e2e plus
  a real-`:elmdb` integration fixture that runs when the local NIF
  toolchain can compile the dependency.

  Architecture: three LMDB sub-databases inside one env.

  | Sub-DB       | Key                       | Value                     | Notes                                  |
  | ------------ | ------------------------- | ------------------------- | -------------------------------------- |
  | facts_dbi    | 8-byte BE u64 (arg1 id)   | 8-byte BE u64 (arg2 id)   | MDB_DUPSORT for arg1 -> many arg2s.    |
  | key_to_id    | binary (UTF-8 string)     | 8-byte BE u64             | Input translation (string -> id).      |
  | id_to_key    | 8-byte BE u64             | binary                    | Output translation (id -> string).     |

  ID assignment is INSERT-time (driver responsibility). Driver populates
  all three sub-databases consistently when ingesting facts.

  Driver responsibility (mirrors PR #1792s `Lmdb`):
    1. Add an LMDB binding to mix deps and provide a module named
       `Elmdb` with this runtime shape. For the Hex `:elmdb`
       package, that bridge delegates to the Erlang module `:elmdb`.
       The module is referenced indirectly via `Module.concat([Elmdb])`
       so this runtime emits without the dependency.
    2. Open the LMDB env, create the three sub-databases.
    3. Ingest facts: for each `(arg1_str, arg2_str)` row, look up or
       allocate the integer ID for each side and write to all three DBs.
    4. Pass env + the three dbi handles to this adaptors `open/3`.

  Pair this with the int-tuple kernel path: the dispatch wrappers
  `dests_fn` reads ids directly from `lookup_by_arg1_id/3` and feeds them
  to `WamRuntime.GraphKernel.CategoryAncestor.fold_hops_with_dests/6`.
  No string interning at lookup time; the kernel sees integers throughout.
  """
  @behaviour WamRuntime.FactSource
  defstruct [
    :env, :facts_dbi, :key_to_id_dbi, :id_to_key_dbi, :arity, :dupsort,
    :cache_table, :cache_capacity
  ]

  defp lmdb_module, do: Module.concat([Elmdb])

  defp encode_id(id) when is_integer(id) and id >= 0, do: <<id::64-big-unsigned>>
  defp decode_id(<<id::64-big-unsigned>>), do: id

  @impl true
  def open(%{env: env, facts_dbi: facts, key_to_id_dbi: k2i,
             id_to_key_dbi: i2k, arity: arity} = spec, _pred_arity, _state)
      when arity == 2 do
    cache_capacity = Map.get(spec, :cache_capacity, 0)
    cache_table =
      if cache_capacity > 0 do
        :ets.new(__MODULE__, [:set, :public, read_concurrency: true, write_concurrency: true])
      else
        nil
      end

    %__MODULE__{
      env: env,
      facts_dbi: facts,
      key_to_id_dbi: k2i,
      id_to_key_dbi: i2k,
      arity: arity,
      dupsort: Map.get(spec, :dupsort, true),
      cache_table: cache_table,
      cache_capacity: cache_capacity
    }
  end

  @doc """
  Fast-path lookup. Returns `[{key_id, value_id}, ...]` where both
  components are integers — no string translation. This is the API the
  kernel-dispatch wrapper should call when the FactSource is int-id
  backed.
  """
  def lookup_by_arg1_id(%__MODULE__{} = handle, key_id, _state) when is_integer(key_id) do
    case cache_get(handle, key_id) do
      {:hit, pairs} ->
        pairs
      :miss ->
        pairs = lookup_by_arg1_id_uncached(handle, key_id)
        cache_put(handle, key_id, pairs)
        pairs
    end
  end

  defp lookup_by_arg1_id_uncached(
         %__MODULE__{env: env, facts_dbi: dbi, dupsort: dupsort},
         key_id
       ) do
    mod = lmdb_module()
    bin_key = encode_id(key_id)
    {:ok, txn} = apply(mod, :ro_txn_begin, [env])
    try do
      if dupsort do
        {:ok, cur} = apply(mod, :ro_txn_cursor_open, [txn, dbi])
        try do
          collect_dupsort_ids(mod, cur, bin_key, key_id)
        after
          apply(mod, :ro_txn_cursor_close, [cur])
        end
      else
        case apply(mod, :txn_get, [txn, dbi, bin_key]) do
          {:ok, bin_val} -> [{key_id, decode_id(bin_val)}]
          :not_found -> []
          _ -> []
        end
      end
    after
      apply(mod, :ro_txn_commit, [txn])
    end
  end

  defp cache_get(%__MODULE__{cache_table: nil}, _key_id), do: :miss
  defp cache_get(%__MODULE__{cache_capacity: cap}, _key_id) when cap <= 0, do: :miss
  defp cache_get(%__MODULE__{cache_table: table, cache_capacity: cap}, key_id) do
    slot = :erlang.phash2(key_id, cap)
    case :ets.lookup(table, slot) do
      [{^slot, ^key_id, pairs}] -> {:hit, pairs}
      _ -> :miss
    end
  end

  defp cache_put(%__MODULE__{cache_table: nil}, _key_id, _pairs), do: :ok
  defp cache_put(%__MODULE__{cache_capacity: cap}, _key_id, _pairs) when cap <= 0, do: :ok
  defp cache_put(%__MODULE__{cache_table: table, cache_capacity: cap}, key_id, pairs) do
    slot = :erlang.phash2(key_id, cap)
    :ets.insert(table, {slot, key_id, pairs})
    :ok
  end

  @doc """
  Warm the bounded arg1 cache from one sequential LMDB scan. This mirrors
  the Haskell cache idea that batched reads are cheaper than many small
  cursor lookups: each arg1 adjacency list is inserted into the same
  overwrite-on-collision cache used by `lookup_by_arg1_id/3`.
  """
  def preload_arg1_cache(%__MODULE__{cache_table: nil}, _state), do: :disabled
  def preload_arg1_cache(%__MODULE__{cache_capacity: cap}, _state) when cap <= 0, do: :disabled
  def preload_arg1_cache(%__MODULE__{} = handle, state) do
    handle
    |> stream_all(state)
    |> Enum.chunk_by(fn {key_id, _value_id} -> key_id end)
    |> Enum.reduce(0, fn pairs, count ->
      [{key_id, _} | _] = pairs
      cache_put(handle, key_id, pairs)
      count + 1
    end)
  end

  @impl true
  def lookup_by_arg1(%__MODULE__{} = handle, key, state) when is_binary(key) do
    # Backwards-compatible binary-key entry. Translates key -> id,
    # delegates to the int-id fast path, translates value ids -> binaries
    # on the way out. Two extra LMDB reads per lookup vs the fast path —
    # use lookup_by_arg1_id/3 directly when possible.
    case lookup_id(handle, key) do
      nil -> []
      key_id ->
        for {k_id, v_id} <- lookup_by_arg1_id(handle, key_id, state) do
          {lookup_key(handle, k_id), lookup_key(handle, v_id)}
        end
    end
  end

  @doc """
  Boundary translator: binary node name -> integer ID. Returns `nil` if
  the key has no entry. Caller usually invokes this once at the input
  boundary (parse user-supplied article name).
  """
  def lookup_id(%__MODULE__{env: env, key_to_id_dbi: dbi}, key) when is_binary(key) do
    mod = lmdb_module()
    {:ok, txn} = apply(mod, :ro_txn_begin, [env])
    try do
      case apply(mod, :txn_get, [txn, dbi, key]) do
        {:ok, bin_id} -> decode_id(bin_id)
        :not_found -> nil
        _ -> nil
      end
    after
      apply(mod, :ro_txn_commit, [txn])
    end
  end

  @doc """
  Boundary translator: integer ID -> binary node name. Returns `nil` if
  the ID has no entry. Caller usually invokes this once at the output
  boundary (format result IDs back to display names).
  """
  def lookup_key(%__MODULE__{env: env, id_to_key_dbi: dbi}, id) when is_integer(id) do
    mod = lmdb_module()
    bin_id = encode_id(id)
    {:ok, txn} = apply(mod, :ro_txn_begin, [env])
    try do
      case apply(mod, :txn_get, [txn, dbi, bin_id]) do
        {:ok, key} -> key
        :not_found -> nil
        _ -> nil
      end
    after
      apply(mod, :ro_txn_commit, [txn])
    end
  end

  @doc """
  Driver-side ingestion helper. Populates all three sub-databases
  consistently for a list of `{arg1_str, arg2_str}` pairs:

  - `key_to_id_dbi`: assigns sequential integer IDs (starting at
    `:start_id`, default 0) to each unique string in encounter order.
  - `id_to_key_dbi`: reverse map, written atomically alongside.
  - `facts_dbi`: writes the `(arg1_id, arg2_id)` pair as 8-byte BE
    u64 keys/values.

  Idempotent for previously-seen strings — looks up the existing ID
  before allocating a new one.

  Options:
    `:start_id` (integer, default 0) — ID to assign to the first
      unseen string. For batch ingestion across multiple calls,
      pass the previous calls returned `:next_id`.
    `:txn` (LMDB rw_txn handle, default nil) — if set, run all
      writes inside the caller-supplied transaction. If nil, this
      function opens its own rw_txn and commits at the end.

  Returns `{:ok, %{pairs_seen: integer, new_ids: integer, next_id: integer}}`
  on success. The `next_id` is `start_id + new_ids` and should be
  persisted (e.g. via the callers metadata DB or a sentinel key in
  `id_to_key_dbi`) for the next batch.

  Runtime exercise is covered by MockElmdb and by a gated real-`:elmdb`
  fixture.
  """
  def ingest_pairs(%__MODULE__{} = handle, pairs, opts \\\\ [])
      when is_list(pairs) do
    start_id = Keyword.get(opts, :start_id, 0)
    user_txn = Keyword.get(opts, :txn, nil)
    mod = lmdb_module()

    {txn, owns_txn} =
      if user_txn do
        {user_txn, false}
      else
        {:ok, t} = apply(mod, :rw_txn_begin, [handle.env])
        {t, true}
      end

    try do
      {next_id, pairs_seen, new_ids} =
        Enum.reduce(pairs, {start_id, 0, 0}, fn {a1, a2}, {nid, seen, allocated} ->
          {a1_id, nid, allocated} = intern_one(handle, mod, txn, a1, nid, allocated)
          {a2_id, nid, allocated} = intern_one(handle, mod, txn, a2, nid, allocated)
          :ok = apply(mod, :txn_put, [txn, handle.facts_dbi,
                                      encode_id(a1_id), encode_id(a2_id)])
          {nid, seen + 1, allocated}
        end)

      if owns_txn, do: :ok = apply(mod, :txn_commit, [txn])
      {:ok, %{pairs_seen: pairs_seen, new_ids: new_ids, next_id: next_id}}
    catch
      kind, reason ->
        if owns_txn, do: apply(mod, :txn_abort, [txn])
        {:error, {kind, reason}}
    end
  end

  # Look up or allocate an ID for one string.
  # Returns {id, updated_next_id, updated_allocated_count}.
  defp intern_one(handle, mod, txn, str, next_id, allocated) when is_binary(str) do
    case apply(mod, :txn_get, [txn, handle.key_to_id_dbi, str]) do
      {:ok, bin_id} ->
        {decode_id(bin_id), next_id, allocated}
      :not_found ->
        bin_id = encode_id(next_id)
        :ok = apply(mod, :txn_put, [txn, handle.key_to_id_dbi, str, bin_id])
        :ok = apply(mod, :txn_put, [txn, handle.id_to_key_dbi, bin_id, str])
        {next_id, next_id + 1, allocated + 1}
    end
  end

  @doc """
  Migration helper: convert an existing PR #1792 string-keyed `Lmdb`
  env to an int-id-keyed `LmdbIntIds` env. Cursor-walks the source
  envs facts DB, assigns sequential IDs to unique strings in
  encounter order, and populates the destination envs three
  sub-databases consistently.

  Arguments:
    `source_handle` — `%WamRuntime.FactSource.Lmdb{}` pointing at the
      existing string-keyed env (PR #1792 shape).
    `dest_handle` — freshly opened `%WamRuntime.FactSource.LmdbIntIds{}`
      with empty `facts_dbi` / `key_to_id_dbi` / `id_to_key_dbi`.

  Options:
    `:start_id` (default 0) — first ID to assign.
    `:batch_size` (default 10_000) — commit per-batch to bound the
      rw_txns dirty-page memory at large scale.

  Returns `{:ok, %{pairs_migrated: integer, ids_assigned: integer,
  next_id: integer}}`.

  Runtime exercise is covered by MockElmdb and by a gated real-`:elmdb`
  fixture.
  """
  def migrate_from_string_keyed(source_handle, %__MODULE__{} = dest_handle, opts \\\\ []) do
    start_id = Keyword.get(opts, :start_id, 0)
    batch_size = Keyword.get(opts, :batch_size, 10_000)

    # Stream the source envs (key, value) pairs (binaries from PR #1792)
    # then batch into ingest_pairs/3 calls.
    all_pairs = WamRuntime.FactSource.Lmdb.stream_all(source_handle, nil)

    {final_next_id, total_pairs, total_new_ids} =
      all_pairs
      |> Enum.chunk_every(batch_size)
      |> Enum.reduce({start_id, 0, 0}, fn batch, {nid, total_p, total_n} ->
        case ingest_pairs(dest_handle, batch, start_id: nid) do
          {:ok, %{pairs_seen: p, new_ids: n, next_id: new_nid}} ->
            {new_nid, total_p + p, total_n + n}
          {:error, reason} ->
            throw({:migrate_failed, reason})
        end
      end)

    {:ok, %{pairs_migrated: total_pairs, ids_assigned: total_new_ids,
            next_id: final_next_id}}
  end

  @impl true
  def stream_all(%__MODULE__{env: env, facts_dbi: dbi}, _state) do
    mod = lmdb_module()
    {:ok, txn} = apply(mod, :ro_txn_begin, [env])
    try do
      {:ok, cur} = apply(mod, :ro_txn_cursor_open, [txn, dbi])
      try do
        scan_int_pairs_all(mod, cur, [])
      after
        apply(mod, :ro_txn_cursor_close, [cur])
      end
    after
      apply(mod, :ro_txn_commit, [txn])
    end
  end

  @impl true
  def close(%__MODULE__{env: _env, cache_table: table}, _state) do
    if is_reference(table), do: :ets.delete(table)
    # Env lifecycle belongs to the driver — multiple FactSources may share
    # one env. The driver calls env_close when its done with all of them.
    :ok
  end

  defp collect_dupsort_ids(mod, cur, bin_key, key_id) do
    case apply(mod, :ro_txn_cursor_get, [cur, :set, bin_key]) do
      {:ok, ^bin_key, bin_v} ->
        collect_dupsort_ids_next(mod, cur, bin_key, key_id,
                                  [{key_id, decode_id(bin_v)}])
      :not_found -> []
      _ -> []
    end
  end

  defp collect_dupsort_ids_next(mod, cur, bin_key, key_id, acc) do
    case apply(mod, :ro_txn_cursor_get, [cur, :next_dup, nil]) do
      {:ok, ^bin_key, bin_v} ->
        collect_dupsort_ids_next(mod, cur, bin_key, key_id,
                                  [{key_id, decode_id(bin_v)} | acc])
      _ -> Enum.reverse(acc)
    end
  end

  defp scan_int_pairs_all(mod, cur, acc) do
    case apply(mod, :ro_txn_cursor_get, [cur, :first, nil]) do
      {:ok, k, v} -> scan_int_pairs_next(mod, cur, [{decode_id(k), decode_id(v)} | acc])
      :not_found -> Enum.reverse(acc)
      _ -> Enum.reverse(acc)
    end
  end

  defp scan_int_pairs_next(mod, cur, acc) do
    case apply(mod, :ro_txn_cursor_get, [cur, :next, nil]) do
      {:ok, k, v} -> scan_int_pairs_next(mod, cur, [{decode_id(k), decode_id(v)} | acc])
      :not_found -> Enum.reverse(acc)
      _ -> Enum.reverse(acc)
    end
  end
end

defmodule WamRuntime.GraphKernel.TransitiveClosure do
  @moduledoc """
  Native transitive-closure kernel — bypasses WAM dispatch for the
  canonical pattern:

      tc(X, Z) :- edge(X, Z).
      tc(X, Z) :- edge(X, Y), tc(Y, Z).

  Iterative BFS using a MapSet for visited tracking. Composes with
  any edge source — the callers neighbors_fn(node) callback returns
  outgoing edges as `[{from, to}, ...]` tuples (matching the
  FactSource lookup_by_arg1 contract). For LMDB-backed graphs the
  callback closes over the FactSource handle; for in-memory ETS or
  native lists it walks them directly.

  Why bypass WAM: per benchmarks/wam_elixir_tier2_findall.md and
  docs/WAM_TARGET_ROADMAP.md, kernel-based lowering is the largest
  unrealised perf lever for graph workloads (Gos category_ancestor
  FFI kernel hit 52x at scale-300). This is the first such kernel
  for Elixir. Future work: pattern-recognition pass that detects
  the tc/2 shape in source Prolog and routes calls here automatically.

  Semantics: returns nodes reachable from `start` via at least one
  edge step. The starting node itself is NOT included unless reachable
  via a cycle (matches Prolog tc/2 — same as `findall(Z, tc(X, Z), Zs)`
  with X bound, Z unbound).
  """

  @doc """
  Reachable-set as an Elixir list. Order is not specified.

  `neighbors_fn` is a 1-arity function: given a node, returns a list
  of `{from, to}` tuples for outgoing edges. The from arg is the
  query node (kept for FactSource-shape compatibility); only `to`
  is used.
  """
  def reachable_from(neighbors_fn, start) when is_function(neighbors_fn, 1) do
    seeds =
      neighbors_fn.(start)
      |> Enum.map(fn {_from, to} -> to end)
    bfs(neighbors_fn, seeds, MapSet.new())
    |> MapSet.to_list()
  end

  defp bfs(_fn, [], visited), do: visited
  defp bfs(neighbors_fn, [node | rest], visited) do
    if MapSet.member?(visited, node) do
      bfs(neighbors_fn, rest, visited)
    else
      next =
        neighbors_fn.(node)
        |> Enum.map(fn {_from, to} -> to end)
      bfs(neighbors_fn, rest ++ next, MapSet.put(visited, node))
    end
  end

  @doc """
  Convenience for callers backed by a FactSource adaptor:
  `reachable_from_source(source_module, source_handle, start, state)`.
  Wraps the lookup_by_arg1 callback into a neighbors_fn closure.
  """
  def reachable_from_source(source_module, source_handle, start, state \\\\ nil) do
    fun = fn node -> source_module.lookup_by_arg1(source_handle, node, state) end
    reachable_from(fun, start)
  end
end

defmodule WamRuntime.GraphKernel.TransitiveDistance do
  @moduledoc """
  Native transitive-distance kernel — bypasses WAM dispatch for the
  canonical pattern:

      trans_dist(X, Y, 1) :- edge(X, Y).
      trans_dist(X, Y, N) :-
          edge(X, Mid),
          trans_dist(Mid, Y, N1),
          N is N1 + 1.

  Contract: dist+ (docs/design/WAM_TRANSITIVE_DISTANCE3_CONTRACT.md).
  Finite BFS emits each reachable target exactly once with its minimum
  positive edge distance. Visited tracks nodes discovered via an
  outgoing edge — not seeded with `start` — so Source appears only for
  a self-loop (distance 1) or the shortest nonempty cycle.
  """

  @doc """
  Returns `[{target, distance}, ...]` — one pair per reachable target
  at minimum positive distance. `neighbors_fn` receives a node, returns
  a list of `{from, to}` tuples (FactSource lookup_by_arg1 contract);
  only `to` is read.
  """
  def collect_pairs(neighbors_fn, start) when is_function(neighbors_fn, 1) do
    bfs(neighbors_fn, :queue.in({start, 0}, :queue.new()), MapSet.new(), [])
    |> Enum.reverse()
  end

  defp bfs(neighbors_fn, q, visited, acc) do
    case :queue.out(q) do
      {:empty, _} ->
        acc

      {{:value, {node, depth}}, q1} ->
        next_depth = depth + 1
        {q2, visited2, acc2} =
          Enum.reduce(neighbors_fn.(node), {q1, visited, acc}, fn {_from, target}, {qq, vv, aa} ->
            if MapSet.member?(vv, target) do
              {qq, vv, aa}
            else
              {
                :queue.in({target, next_depth}, qq),
                MapSet.put(vv, target),
                [{target, next_depth} | aa]
              }
            end
          end)

        bfs(neighbors_fn, q2, visited2, acc2)
    end
  end

  @doc """
  Convenience for FactSource-backed graphs.
  """
  def collect_pairs_from_source(source_module, source_handle, start, state \\\\ nil) do
    fun = fn node -> source_module.lookup_by_arg1(source_handle, node, state) end
    collect_pairs(fun, start)
  end
end

defmodule WamRuntime.GraphKernel.TransitiveParentDistance do
  @moduledoc """
  Native transitive-parent-distance kernel — bypasses WAM dispatch
  for the canonical pattern:

      pd(X, Y, X, 1) :- edge(X, Y).
      pd(X, Y, P, N) :-
          edge(X, Mid),
          pd(Mid, Y, P, N1),
          N is N1 + 1.

  Contract: shortest-positive parents
  (docs/design/WAM_TRANSITIVE_PARENT_DISTANCE4_CONTRACT.md).
  Finite BFS emits every distinct `{target, parent, distance}` where
  `distance` is dist+ and `parent` is an immediate predecessor on some
  shortest positive path. Equal-shortest parents are all emitted.
  Distance map tracks nodes discovered via an outgoing edge — not
  seeded with `start` — so Source appears only for a self-loop
  (`{source, source, 1}`) or the shortest nonempty cycle.
  """

  @doc """
  Returns `[{target, predecessor, distance}, ...]` — one triple per
  distinct shortest-parent. `neighbors_fn` receives a node, returns
  a list of `{from, to}` tuples (FactSource lookup_by_arg1 contract);
  only `to` is read as the neighbour.
  """
  def collect_triples(neighbors_fn, start) when is_function(neighbors_fn, 1) do
    bfs(neighbors_fn, :queue.in({start, 0}, :queue.new()), %{}, %{})
  end

  defp bfs(neighbors_fn, q, dist, parents) do
    case :queue.out(q) do
      {:empty, _} ->
        dist
        |> Map.keys()
        |> Enum.sort()
        |> Enum.flat_map(fn t ->
          d = Map.fetch!(dist, t)
          Map.get(parents, t, MapSet.new())
          |> MapSet.to_list()
          |> Enum.sort()
          |> Enum.map(fn p -> {t, p, d} end)
        end)

      {{:value, {node, depth}}, q1} ->
        next_depth = depth + 1

        {q2, dist2, parents2} =
          Enum.reduce(neighbors_fn.(node), {q1, dist, parents}, fn {_from, target}, {qq, dd, pp} ->
            if atom_node?(target) do
              case Map.get(dd, target) do
                nil ->
                  {
                    :queue.in({target, next_depth}, qq),
                    Map.put(dd, target, next_depth),
                    Map.put(pp, target, MapSet.new([node]))
                  }

                ^next_depth ->
                  {qq, dd, Map.update!(pp, target, &MapSet.put(&1, node))}

                _ ->
                  {qq, dd, pp}
              end
            else
              # TPD4 is an atom-node relation. Mixed-domain fact rows must
              # neither become outputs nor bridge an otherwise atom path.
              {qq, dd, pp}
            end
          end)

        bfs(neighbors_fn, q2, dist2, parents2)
    end
  end

  # Default lowering represents atoms as binaries; intern_atoms(true) uses
  # BEAM atoms. Other FactSource values are outside the TPD4 node domain.
  defp atom_node?(value), do: is_binary(value) or is_atom(value)

  @doc """
  Convenience for FactSource-backed graphs.
  """
  def collect_triples_from_source(source_module, source_handle, start, state \\\\ nil) do
    fun = fn node -> source_module.lookup_by_arg1(source_handle, node, state) end
    collect_triples(fun, start)
  end
end

defmodule WamRuntime.GraphKernel.TransitiveStepParentDistance do
  @moduledoc """
  Native transitive-step-parent-distance kernel — bypasses WAM dispatch
  for the canonical pattern:

      tspd(X, Y, Y, X, 1) :- edge(X, Y).
      tspd(X, Y, Mid, P, D) :-
          edge(X, Mid),
          tspd(Mid, Y, _IgnoredStep, P, D1),
          D is D1 + 1.

  Contract: shortest-positive correlated step/parent
  (docs/design/WAM_TRANSITIVE_STEP_PARENT_DISTANCE5_CONTRACT.md).
  Finite level-synchronous BFS emits every distinct
  `{target, step, parent, distance}` where `distance` is dist+ and
  `(step, parent)` is a correlated pair on some shortest positive path.
  Never cross-product independent Step/Parent sets. Distance map tracks
  nodes discovered via an outgoing edge — not seeded with `start`.
  """

  @doc """
  Returns `[{target, step, parent, distance}, ...]` — one quadruple per
  distinct shortest correlated pair. `neighbors_fn` receives a node,
  returns a list of `{from, to}` tuples; only `to` is read.
  """
  def collect_quads(neighbors_fn, start) when is_function(neighbors_fn, 1) do
    bfs(neighbors_fn, start, :queue.in({start, 0}, :queue.new()), %{}, %{})
  end

  defp bfs(neighbors_fn, source, q, dist, pairs) do
    case :queue.out(q) do
      {:empty, _} ->
        dist
        |> Map.keys()
        |> Enum.sort()
        |> Enum.flat_map(fn t ->
          d = Map.fetch!(dist, t)
          Map.get(pairs, t, MapSet.new())
          |> MapSet.to_list()
          |> Enum.sort()
          |> Enum.map(fn {step, parent} -> {t, step, parent, d} end)
        end)

      {{:value, {node, depth}}, q1} ->
        next_depth = depth + 1

        {q2, dist2, pairs2} =
          Enum.reduce(neighbors_fn.(node), {q1, dist, pairs}, fn {_from, target}, {qq, dd, pp} ->
            if atom_node?(target) do
              cands =
                if node === source do
                  [{target, source}]
                else
                  Map.get(pp, node, MapSet.new())
                  |> Enum.map(fn {step, _} -> {step, node} end)
                  |> Enum.uniq()
                end

              case Map.get(dd, target) do
                nil ->
                  {
                    :queue.in({target, next_depth}, qq),
                    Map.put(dd, target, next_depth),
                    Map.put(pp, target, MapSet.new(cands))
                  }

                ^next_depth ->
                  {qq, dd, Map.update!(pp, target, fn set ->
                    Enum.reduce(cands, set, &MapSet.put(&2, &1))
                  end)}

                _ ->
                  {qq, dd, pp}
              end
            else
              {qq, dd, pp}
            end
          end)

        bfs(neighbors_fn, source, q2, dist2, pairs2)
    end
  end

  defp atom_node?(value), do: is_binary(value) or is_atom(value)

  @doc """
  Convenience for FactSource-backed graphs.
  """
  def collect_quads_from_source(source_module, source_handle, start, state \\\\ nil) do
    fun = fn node -> source_module.lookup_by_arg1(source_handle, node, state) end
    collect_quads(fun, start)
  end
end

defmodule WamRuntime.GraphKernel.WeightedShortestPath do
  @moduledoc """
  Native Dijkstra shortest-path kernel for weighted_shortest_path3
  (docs/design/WAM_WEIGHTED_SHORTEST_PATH3_CONTRACT.md).

      wsp(X, Y, W) :- weighted_edge(X, Y, W).
      wsp(X, Y, TotalW) :-
          weighted_edge(X, Mid, W1),
          wsp(Mid, Y, RestW),
          TotalW is RestW + W1.

  Returns `[{target, cost}, ...]` — the SHORTEST-path float cost from
  `start` to each reachable node (excluding start itself). Source is
  never emitted (even via self-loop / cycle). Integral sums remain floats.

  A reachable invalid row (non-atom destination, non-numeric / NaN /
  Inf / negative weight) returns `:invalid` so the dispatch wrapper
  fails the complete kernel call.

  Ported from the Rust kernel
  `collect_native_weighted_shortest_path_results` in
  src/unifyweaver/targets/wam_rust_target.pl (which uses BinaryHeap
  with reversed Ordering for min-heap behaviour). Elixir uses
  `:gb_sets` of `{cost, node}` tuples — Erlang term ordering puts
  numerically-smaller cost first, then ties broken by node ordering,
  giving min-first via `:gb_sets.take_smallest/1`.

  Edge predicate is 3-ary: `weighted_edges_fn(node)` receives a node
  and returns `[{from, to, weight}, ...]` triples (the weight at
  position 3, matching the FactSource lookup_by_arg1 contract for
  arity-3 predicates).

  Cycle handling: Dijkstra naturally bounds termination via the dist
  map. Cycles do not loop indefinitely (a nodes dist gets updated
  only on improvement, eventually no improvement possible).
  """

  @doc """
  Returns `[{target, cost}, ...]` — shortest path float cost from
  `start` to every reachable non-source node, or `:invalid` when a
  reachable edge row is invalid. `weighted_edges_fn` is a 1-arity
  function receiving a node, returns `[{from, to, weight}, ...]` triples.
  """
  def collect_path_costs(weighted_edges_fn, start)
      when is_function(weighted_edges_fn, 1) do
    initial_dist = %{start => 0.0}
    initial_heap = :gb_sets.singleton({0.0, start})
    case dijkstra(weighted_edges_fn, initial_heap, initial_dist) do
      :invalid -> :invalid
      final_dist ->
        final_dist
        |> Enum.flat_map(fn
          {^start, _} -> []
          {node, cost} -> [{node, cost * 1.0}]
        end)
    end
  end

  defp dijkstra(weighted_edges_fn, heap, dist) do
    case :gb_sets.is_empty(heap) do
      true -> dist
      false ->
        {{cost, node}, heap1} = :gb_sets.take_smallest(heap)
        # Skip stale entries: if dist[node] is already lower than
        # `cost`, we found a better path AFTER pushing this entry.
        best = Map.fetch!(dist, node)
        if cost > best do
          dijkstra(weighted_edges_fn, heap1, dist)
        else
          case relax_edges(weighted_edges_fn.(node), cost, heap1, dist) do
            :invalid -> :invalid
            {new_heap, new_dist} ->
              dijkstra(weighted_edges_fn, new_heap, new_dist)
          end
        end
    end
  end

  defp relax_edges(edges, cost, heap, dist) do
    Enum.reduce_while(edges, {heap, dist}, fn row, {h, d} ->
      case row do
        {_from, next, weight} ->
          cond do
            not is_binary(next) ->
              {:halt, :invalid}
            not valid_edge_weight?(weight) ->
              {:halt, :invalid}
            true ->
              w = weight * 1.0
              next_cost = cost + w
              case Map.fetch(d, next) do
                {:ok, prev} when prev <= next_cost ->
                  {:cont, {h, d}}
                _ ->
                  {:cont,
                   {:gb_sets.add({next_cost, next}, h),
                    Map.put(d, next, next_cost)}}
              end
          end
        _ ->
          {:halt, :invalid}
      end
    end)
  end

  # Finite nonnegative: integers >= 0; floats via IEEE (NaN fails
  # comparison; Inf * 0.0 is NaN so fails == 0.0).
  defp valid_edge_weight?(w) when is_integer(w), do: w >= 0
  defp valid_edge_weight?(w) when is_float(w), do: w >= 0.0 and w * 0.0 == 0.0
  defp valid_edge_weight?(_), do: false

  @doc """
  Convenience for FactSource-backed graphs (3-arity weighted_edge
  predicate). The FactSource adaptor must support `arity == 3` and
  return `[{from, to, weight}, ...]` from `lookup_by_arg1`.
  """
  def collect_path_costs_from_source(source_module, source_handle, start, state \\\\ nil) do
    fun = fn node -> source_module.lookup_by_arg1(source_handle, node, state) end
    collect_path_costs(fun, start)
  end
end

defmodule WamRuntime.GraphKernel.AstarShortestPath do
  @moduledoc """
  Correctness-safe A* for astar_shortest_path4
  (docs/design/WAM_ASTAR_SHORTEST_PATH4_CONTRACT.md).

  Canonical pattern:

      astar(X, Y, _Dim, W) :- weighted_edge(X, Y, W).
      astar(X, Y, Dim, TotalW) :-
          weighted_edge(X, Mid, W1),
          astar(Mid, Y, Dim, RestW),
          TotalW is RestW + W1.

  Final FloatCost is always the finite Dijkstra minimum (PQ settled
  by g-cost). Minkowski-style f(n) = g(n)^D + h(n)^D is a secondary
  scheduling key only — never used for early-stop under unchecked f.
  Missing h = 0.0. Source=Target → [{target, 0.0}]. Malformed
  reachable edge or relevant heuristic → empty result (fail call).

  Two edge predicates per call:
    - `weighted_edges_fn(node)` -> [{from, to, weight}, ...]
    - `direct_dist_fn(node)` -> [{from, to, weight}, ...]
      Heuristic rows for `to == target`; missing → 0.0; duplicate →
      min valid; NaN/Inf/neg → fail.

  Cycle handling: naturally bounded via the dist map (stale PQ skip).
  """

  @doc """
  Returns `[{node, g_cost}, ...]` for settled non-source nodes, or
  `[{target, 0.0}]` when Source=Target. Search settles Target by
  g-cost and returns at most that singleton after dispatch post-filter.
  Source and Target must be atom terms; `dim` must be a positive integer.
  """
  def collect_path_costs(weighted_edges_fn, direct_dist_fn, start, target, dim)
      when is_function(weighted_edges_fn, 1) and is_function(direct_dist_fn, 1)
       and is_integer(dim) and dim > 0 do
    cond do
      not valid_node?(start) or not valid_node?(target) ->
        []
      start == target ->
        [{target, 0.0}]
      true ->
        case heuristic(direct_dist_fn, start, target) do
          :invalid -> []
          h_start ->
            initial_f = f_cost(0, h_start, dim)
            # Primary key g, secondary f (Dijkstra settle).
            initial_heap = :gb_sets.singleton({0, initial_f, start})
            case astar_loop(weighted_edges_fn, direct_dist_fn, target, dim,
                            initial_heap, %{start => 0.0}) do
              :invalid -> []
              final_dist ->
                final_dist
                |> Enum.flat_map(fn
                  {^start, _} -> []
                  {node, cost} -> [{node, cost * 1.0}]
                end)
            end
        end
    end
  end
  def collect_path_costs(_, _, _, _, _), do: []

  defp astar_loop(weighted_edges_fn, direct_dist_fn, target, dim, heap, dist) do
    case :gb_sets.is_empty(heap) do
      true -> dist
      false ->
        {{g_cost, _f_cost, node}, heap1} = :gb_sets.take_smallest(heap)
        best = Map.fetch!(dist, node)
        cond do
          # Stale-entry skip: better path was found AFTER pushing this entry.
          g_cost > best ->
            astar_loop(weighted_edges_fn, direct_dist_fn, target, dim, heap1, dist)

          # Settled by g-cost (Dijkstra). Safe even if h overestimates.
          node == target ->
            dist

          true ->
            edges = weighted_edges_fn.(node)
            case relax_edges(edges, g_cost, heap1, dist, direct_dist_fn, target, dim) do
              :invalid -> :invalid
              {new_heap, new_dist} ->
                astar_loop(weighted_edges_fn, direct_dist_fn, target, dim,
                           new_heap, new_dist)
            end
        end
    end
  end

  defp relax_edges(edges, g_cost, heap, dist, direct_dist_fn, target, dim) do
    Enum.reduce_while(edges, {heap, dist}, fn row, {h, d} ->
      case row do
        {_from, next, weight} ->
          cond do
            not valid_node?(next) ->
              {:halt, :invalid}
            not valid_edge_weight?(weight) ->
              {:halt, :invalid}
            true ->
              w = weight * 1.0
              next_g = g_cost + w
              if not valid_edge_weight?(next_g) do
                {:halt, :invalid}
              else
                case Map.fetch(d, next) do
                  {:ok, prev} when prev <= next_g ->
                    {:cont, {h, d}}
                  _ ->
                    case heuristic(direct_dist_fn, next, target) do
                      :invalid -> {:halt, :invalid}
                      h_next ->
                        f_next = f_cost(next_g, h_next, dim)
                        {:cont, {:gb_sets.add({next_g, f_next, next}, h),
                                 Map.put(d, next, next_g)}}
                    end
                end
              end
          end
        _ ->
          {:halt, :invalid}
      end
    end)
  end

  # Finite nonnegative: integers >= 0; floats via IEEE (NaN fails
  # comparison; Inf * 0.0 is NaN so fails == 0.0).
  defp valid_edge_weight?(w) when is_integer(w), do: w >= 0
  defp valid_edge_weight?(w) when is_float(w), do: w >= 0.0 and w * 0.0 == 0.0
  defp valid_edge_weight?(_), do: false

  defp valid_node?(value),
    do: is_binary(value) or (is_atom(value) and not is_nil(value))

  # Missing h = 0.0. Duplicate (node,target) → min valid.
  # Malformed relevant row → :invalid.
  defp heuristic(direct_dist_fn, node, target) do
    edges = direct_dist_fn.(node)
    edges
    |> Enum.reduce_while({:miss, nil}, fn
      {_from, to, w}, acc when to == target ->
        if not valid_edge_weight?(w) do
          {:halt, :invalid}
        else
          wv = w * 1.0
          case acc do
            {:miss, _} -> {:cont, {:hit, wv}}
            {:hit, best} when wv < best -> {:cont, {:hit, wv}}
            other -> {:cont, other}
          end
        end
      _, acc -> {:cont, acc}
    end)
    |> case do
      :invalid -> :invalid
      {:miss, _} -> 0.0
      {:hit, best} -> best
    end
  end

  # Secondary scheduling key only — Minkowski-style f = g^D + h^D.
  # Overflow must not turn a finite Dijkstra result into a kernel crash.
  defp f_cost(g, h, dim) do
    value = :math.pow(g, dim) + :math.pow(h, dim)
    if valid_edge_weight?(value), do: value, else: g
  rescue
    ArithmeticError -> g
  end

  @doc """
  Convenience for FactSource-backed graphs. Both `weighted_source` and
  `direct_source` may be the same handle if no separate
  direct_dist_pred is configured (the detectors fallback shape).
  """
  def collect_path_costs_from_source(weighted_source_module, weighted_source_handle,
                                     direct_source_module, direct_source_handle,
                                     start, target, dim, state \\\\ nil) do
    weighted_fn = fn node ->
      weighted_source_module.lookup_by_arg1(weighted_source_handle, node, state)
    end
    direct_fn = fn node ->
      direct_source_module.lookup_by_arg1(direct_source_handle, node, state)
    end
    collect_path_costs(weighted_fn, direct_fn, start, target, dim)
  end
end

defmodule WamRuntime.GraphKernel.CategoryAncestor do
  @moduledoc """
  Native bounded-ancestor kernel — path-enumeration variant of TC
  with hops counter, per-path visited list, and max-depth cutoff.
  Matches the canonical shape:

      category_ancestor(Cat, Parent, 1, Visited) :-
          category_parent(Cat, Parent),
          \\+ member(Parent, Visited).
      category_ancestor(Cat, Ancestor, Hops, Visited) :-
          max_depth(MaxD), length(Visited, D), D < MaxD, !,
          category_parent(Cat, Mid),
          \\+ member(Mid, Visited),
          category_ancestor(Mid, Ancestor, H1, [Mid|Visited]),
          Hops is H1 + 1.

  Critically, the Visited list is **per-path** (grows as
  `[Mid|Visited]` on recursion). For a graph A->B->C and A->C the
  Prolog version enumerates BOTH paths to C with different hop
  counts — the kernel preserves that semantics rather than the
  BFS-dedup shortcut, so aggregations like effective_distances
  `Σ d^(-N)` produce correct results.

  Ported from the Rust kernel `collect_native_category_ancestor_hops`
  in src/unifyweaver/targets/wam_rust_target.pl. Identical algorithm,
  BEAM idioms.

  Node identifier types — the kernel is term-agnostic. `cat`, `root`,
  visited-list members, and dests-list members are compared with `==`
  and `:lists.member/2`; any term with sensible equality works. In
  practice three patterns are common:

  * **Atoms** (e.g. `:Physics`). Atom comparison is immediate-word
    compare on BEAM, plus atom-table entries carry precomputed hashes
    so `Map.get` lookups are fast. Best per-call latency at workloads
    up to ~~50k unique nodes. Above that, the global atom table cap
    (~~1M default, shared with the rest of the VM) makes atoms
    unsuitable.

  * **Integers** with `Map`-backed FactSource. Required for production
    scale (e.g. full Wikipedia category data ~~1M unique categories).
    `Map.get` on integer keys recomputes `:erlang.phash2` per call
    (~~10-15% slower than atoms at the scales we measured), but no
    table cap.

  * **Integers with tuple-as-array FactSource** (RECOMMENDED at
    scale). When integer IDs are contiguous (`0..N-1`, e.g. produced
    by an LMDB key-id mapping or a one-shot intern pass), store
    `cat -> [parent_id, ...]` as a tuple of length N+1. `dests_fn` is
    `fn n -> elem(cp_tuple, n) end` — O(1) read, no hashing. About
    2x faster than atom-Map and 2.2x faster than int-Map at 10k.
    Note: contrary to an earlier claim in this doc, no shipping
    target currently uses LMDBs internal record positions as the
    interning key — Haskell, Rust, and Scala all maintain a separate
    string -> int table at codegen or runtime. See
    docs/proposals/wam_elixir_lmdb_int_id_factsource.md for the
    LMDB-native design that would actually achieve the integration.
  """

  @doc """
  Collect hop counts for every simple path from `cat` to `root` of
  length up to `max_depth`. Returns a list of integers — same path
  may show up multiple times under different routes; aggregations
  consume this list as-is.

  `neighbors_fn` is a 1-arity function: given a node, returns a list
  of `{from, to}` tuples (matching the FactSource.lookup_by_arg1
  contract). For each call, only `to` is read.

  Performance note: the implementation pattern-matches `{_from, to}` per
  neighbor. For workloads where the FactSource can return bare
  destinations directly (no tuple wrapping), prefer
  `collect_hops_with_dests/4` — at scale-1k+ on Wikipedia category data
  it cuts ~~20-25% off the runtime by eliminating the per-neighbor
  tuple construction.
  """
  def collect_hops(neighbors_fn, cat, root, max_depth)
      when is_function(neighbors_fn, 1) and is_integer(max_depth) do
    collect_n(neighbors_fn, cat, root, [], max_depth, [], 0)
    |> Enum.reverse()
  end

  @doc """
  Tuple-input fold variant — same as `fold_hops_with_dests/6` but
  pairs with `collect_hops/4` (neighbors_fn returning `{from, to}`
  tuples instead of bare destinations). Used by the kernel-dispatch
  wrapper that sits behind `WamRuntime.FactSource.lookup_by_arg1`,
  whose contract returns tuples.
  """
  def fold_hops(neighbors_fn, cat, root, max_depth, init_acc, hop_fn)
      when is_function(neighbors_fn, 1) and is_integer(max_depth)
       and is_function(hop_fn, 2) do
    fold_n(neighbors_fn, cat, root, [], max_depth, init_acc, 0, hop_fn)
  end

  @doc """
  Same semantics as `collect_hops/4` but `dests_fn` returns a bare list
  of destination nodes (no `{from, to}` tuple wrapping). Use this when
  the underlying FactSource can produce destinations directly.
  """
  def collect_hops_with_dests(dests_fn, cat, root, max_depth)
      when is_function(dests_fn, 1) and is_integer(max_depth) do
    collect_d(dests_fn, cat, root, [], max_depth, [], 0)
    |> Enum.reverse()
  end

  @doc """
  Same tree walk as `collect_hops_with_dests/4` but folds each hop count
  through `hop_fn.(hop, acc)` instead of consing onto a list. The walker
  never materialises an intermediate list — `init_acc` threads through
  every call directly.

  `hop_fn :: (hop_count :: integer, acc) -> acc`. Called once per simple
  path from `cat` to `root` of length up to `max_depth`. Hop counts are
  delivered in DFS post-order (the same sequence `collect_hops_with_dests/4`
  would prepend, just without the cons cells).

  This is the BEAM-native analogue of Rust iterator `fold` /
  Haskell list-comprehension fusion: passing the consumer fold INTO
  the producer eliminates the intermediate sequence allocation
  entirely. Use this when the consumer is `sum`, `count`, `max`,
  power-sum aggregation, etc. Use `collect_hops_with_dests/4` only
  when the consumer needs the materialised list (multi-pass or
  random-access).

  Example — power-sum aggregation as in `effective_distance/3`:

      fold_hops_with_dests(dests_fn, cat, root, 10, 0.0, fn hop, acc ->
        acc + :math.pow(hop + 1, -n)
      end)

  No list of hops is ever built; the BEAM stays in the recursion frame
  and accumulates the float directly. Equivalent to the GHC
  deforestation that `wam_haskell_target.pl` relies on for the same
  workload.
  """
  def fold_hops_with_dests(dests_fn, cat, root, max_depth, init_acc, hop_fn)
      when is_function(dests_fn, 1) and is_integer(max_depth)
       and is_function(hop_fn, 2) do
    fold_d(dests_fn, cat, root, [], max_depth, init_acc, 0, hop_fn)
  end

  @doc """
  Same as `fold_hops_with_dests/6`, but seeds the visited list with
  `cat`. This matches the canonical effective-distance call shape
  `category_ancestor(Cat, Root, Hops, [Cat])`, preventing cycles from
  revisiting the starting category.
  """
  def fold_hops_with_dests_seeded(dests_fn, cat, root, max_depth, init_acc, hop_fn)
      when is_function(dests_fn, 1) and is_integer(max_depth)
       and is_function(hop_fn, 2) do
    fold_d(dests_fn, cat, root, [cat], max_depth, init_acc, 0, hop_fn)
  end

  # `depth` is the number of edges already taken to reach `cat`; pushed hop
  # counts are `depth + 1` for any direct edge `cat -> root` we discover.
  # That replaces the original post-recursion split/map/++ bump pattern
  # (which spent ~~28% of runtime on length/1, Enum.split, and ++ at scale).
  # The direct-edge check is also fused into the same reduce that recurses,
  # so neighbors are scanned once per step instead of twice.
  #
  # Bound semantics: matches the Rust reference impl
  # `collect_native_category_ancestor_hops` in wam_rust_target.pl. Rust seeds
  # `visited` with `[cat]` and stops recursing when `visited.len() >= max_depth`,
  # giving max top-level hop count = max_depth. Here `visited` is seeded with
  # `[]`, so the equivalent gate is `next_depth < max_depth` (the deepest
  # direct-edge check still pushes `next_depth = max_depth`). The earlier
  # Elixir kernel started with `visited = []` AND used `length(visited) >= max_depth`,
  # which allowed one extra level of direct check vs Rust and over-counted
  # paths near the depth boundary by ~~7% on Wikipedia category data.
  #
  # Two variants below — `_n` takes neighbors_fn returning {from, to} tuples
  # (FactSource.lookup_by_arg1 contract), `_d` takes dests_fn returning bare
  # destinations. Sharing one implementation via a normalise lambda costs
  # ~~20% in measurement (closure dispatch per neighbor), so they are kept
  # separate. Keep the bodies in sync.
  # Use `:lists.member/2` directly instead of `to in visited` (which compiles
  # to `Enum.member?` outside guards). Skips the Enum protocol dispatch — at
  # scale-1k this is ~~6-7% of total runtime that goes to dispatch overhead
  # before falling through to the same lists.member call.
  # Invariant: `root` is never in `visited`. Both public entry points
  # (`collect_hops/4`, `collect_hops_with_dests/4`) seed visited = []; the
  # `to == root` branch below pushes a hop and stops without recursing, so
  # only non-root nodes ever enter visited via the `true ->` branch. The
  # `root_blocked? = :lists.member(root, visited)` check that earlier
  # versions ran on every recursion step was therefore always false. Removed
  # — saves ~~6.5% of runtime at 1k by halving the lists:member call count.
  # If a future caller needs to seed visited with root pre-included, that
  # contract should be made explicit (e.g., a separate entry point).
  #
  # `can_recurse?` is also constant for the entire dests list at one
  # recursion level (depends only on `depth`, not on the dest), so we
  # split into two walkers — `walk_*_recurse/N` may descend, `walk_*_leaf/N`
  # only counts direct hits. That hoists the per-element conditional out
  # of the inner loop.
  #
  # Hand-recursive walkers replace `Enum.reduce` to avoid per-call closure
  # allocation + dispatch (which was the largest cost block in the post-PR-#1810
  # profile: `Enum.reduce/3 lists^foldl/2-0` at ~~22% combined with the
  # closure body at ~~14%).
  # `collect_n/7` and `collect_d/7` are kept only as the public-API entries
  # that establish the initial state. The per-recursion-step trampoline they
  # used to be (compute next_depth, branch on bound, dispatch to walker) is
  # now inlined into walk_*_recurse below — saves one function dispatch per
  # recursion step (was ~~20% of runtime in `collect_d/7` alone in the
  # post-Lever-A+B profile at 1k).
  defp collect_n(neighbors_fn, cat, root, visited, max_depth, acc, depth) do
    next_depth = depth + 1
    if next_depth < max_depth do
      walk_n_recurse(neighbors_fn.(cat), neighbors_fn, root, visited, max_depth, next_depth, acc)
    else
      walk_n_leaf(neighbors_fn.(cat), root, next_depth, acc)
    end
  end

  defp walk_n_recurse([], _, _, _, _, _, acc), do: acc
  defp walk_n_recurse([{_from, to} | rest], nf, root, vis, mx, nd, acc) when to === root do
    ac = if :lists.member(to, vis), do: acc, else: [nd | acc]
    walk_n_recurse(rest, nf, root, vis, mx, nd, ac)
  end
  defp walk_n_recurse([{_from, to} | rest], nf, root, vis, mx, nd, acc) do
    ac =
      case :lists.member(to, vis) do
        true -> acc
        false ->
          new_nd = nd + 1
          if new_nd < mx do
            walk_n_recurse(nf.(to), nf, root, [to | vis], mx, new_nd, acc)
          else
            walk_n_leaf(nf.(to), root, new_nd, acc)
          end
      end
    walk_n_recurse(rest, nf, root, vis, mx, nd, ac)
  end

  defp walk_n_leaf([], _, _, acc), do: acc
  defp walk_n_leaf([{_from, to} | rest], root, nd, acc) do
    ac = if to == root, do: [nd | acc], else: acc
    walk_n_leaf(rest, root, nd, ac)
  end

  # Tuple-input fold walkers — same shape as fold_d/fold_d_recurse/fold_d_leaf
  # but the input neighbor list is `[{from, to} | rest]` (FactSource
  # `lookup_by_arg1` contract) so the from-side is unpacked at pattern-match
  # time. Keep in sync with walk_n_recurse / walk_n_leaf and with the
  # dests-side fold_d_* below.
  defp fold_n(neighbors_fn, cat, root, visited, max_depth, acc, depth, hop_fn) do
    next_depth = depth + 1
    if next_depth < max_depth do
      fold_n_recurse(neighbors_fn.(cat), neighbors_fn, root, visited, max_depth, next_depth, acc, hop_fn)
    else
      fold_n_leaf(neighbors_fn.(cat), root, next_depth, acc, hop_fn)
    end
  end

  defp fold_n_recurse([], _, _, _, _, _, acc, _), do: acc
  defp fold_n_recurse([{_from, to} | rest], nf, root, vis, mx, nd, acc, hop_fn) when to === root do
    ac = if :lists.member(to, vis), do: acc, else: hop_fn.(nd, acc)
    fold_n_recurse(rest, nf, root, vis, mx, nd, ac, hop_fn)
  end
  defp fold_n_recurse([{_from, to} | rest], nf, root, vis, mx, nd, acc, hop_fn) do
    ac =
      case :lists.member(to, vis) do
        true -> acc
        false ->
          new_nd = nd + 1
          if new_nd < mx do
            fold_n_recurse(nf.(to), nf, root, [to | vis], mx, new_nd, acc, hop_fn)
          else
            fold_n_leaf(nf.(to), root, new_nd, acc, hop_fn)
          end
      end
    fold_n_recurse(rest, nf, root, vis, mx, nd, ac, hop_fn)
  end

  defp fold_n_leaf([], _, _, acc, _), do: acc
  defp fold_n_leaf([{_from, to} | rest], root, nd, acc, hop_fn) do
    ac = if to == root, do: hop_fn.(nd, acc), else: acc
    fold_n_leaf(rest, root, nd, ac, hop_fn)
  end

  defp collect_d(dests_fn, cat, root, visited, max_depth, acc, depth) do
    next_depth = depth + 1
    if next_depth < max_depth do
      walk_d_recurse(dests_fn.(cat), dests_fn, root, visited, max_depth, next_depth, acc)
    else
      walk_d_leaf(dests_fn.(cat), root, next_depth, acc)
    end
  end

  defp walk_d_recurse([], _, _, _, _, _, acc), do: acc
  # Direct hit on root: a separate clause with `when to === root` guard
  # so BEAMs clause selection dispatches without paying the cond chain
  # overhead. Measured ~~5-12% improvement on chunked-parallel at 10k.
  defp walk_d_recurse([to | rest], df, root, vis, mx, nd, acc) when to === root do
    ac = if :lists.member(to, vis), do: acc, else: [nd | acc]
    walk_d_recurse(rest, df, root, vis, mx, nd, ac)
  end
  defp walk_d_recurse([to | rest], df, root, vis, mx, nd, acc) do
    ac =
      case :lists.member(to, vis) do
        true -> acc
        false ->
          new_nd = nd + 1
          if new_nd < mx do
            walk_d_recurse(df.(to), df, root, [to | vis], mx, new_nd, acc)
          else
            walk_d_leaf(df.(to), root, new_nd, acc)
          end
      end
    walk_d_recurse(rest, df, root, vis, mx, nd, ac)
  end

  defp walk_d_leaf([], _, _, acc), do: acc
  defp walk_d_leaf([to | rest], root, nd, acc) do
    ac = if to == root, do: [nd | acc], else: acc
    walk_d_leaf(rest, root, nd, ac)
  end

  # === fold variant ===
  # Same recursion shape as collect_d / walk_d_recurse / walk_d_leaf, but
  # threads `acc` through `hop_fn.(nd, acc)` on each direct hit instead of
  # prepending to a list. Kept as a separate set of defps so the
  # collect_hops_with_dests/4 (list-building) path keeps its inlined
  # `[nd | acc]` and pays no closure dispatch — the fold path pays one
  # closure call per HIT (much rarer than per-recursion-step), which is
  # vastly cheaper than the cons-cell allocation + GC that the list path
  # would trigger across thousands of paths. Bodies tagged "keep in sync
  # with walk_d_*" — the only structural difference is the action on a
  # direct hit (cons vs hop_fn).
  defp fold_d(dests_fn, cat, root, visited, max_depth, acc, depth, hop_fn) do
    next_depth = depth + 1
    if next_depth < max_depth do
      fold_d_recurse(dests_fn.(cat), dests_fn, root, visited, max_depth, next_depth, acc, hop_fn)
    else
      fold_d_leaf(dests_fn.(cat), root, next_depth, acc, hop_fn)
    end
  end

  defp fold_d_recurse([], _, _, _, _, _, acc, _), do: acc
  defp fold_d_recurse([to | rest], df, root, vis, mx, nd, acc, hop_fn) when to === root do
    ac = if :lists.member(to, vis), do: acc, else: hop_fn.(nd, acc)
    fold_d_recurse(rest, df, root, vis, mx, nd, ac, hop_fn)
  end
  defp fold_d_recurse([to | rest], df, root, vis, mx, nd, acc, hop_fn) do
    ac =
      case :lists.member(to, vis) do
        true -> acc
        false ->
          new_nd = nd + 1
          if new_nd < mx do
            fold_d_recurse(df.(to), df, root, [to | vis], mx, new_nd, acc, hop_fn)
          else
            fold_d_leaf(df.(to), root, new_nd, acc, hop_fn)
          end
      end
    fold_d_recurse(rest, df, root, vis, mx, nd, ac, hop_fn)
  end

  defp fold_d_leaf([], _, _, acc, _), do: acc
  defp fold_d_leaf([to | rest], root, nd, acc, hop_fn) do
    ac = if to == root, do: hop_fn.(nd, acc), else: acc
    fold_d_leaf(rest, root, nd, ac, hop_fn)
  end

  @doc """
  Convenience wrapper for FactSource-backed graphs.
  """
  def collect_hops_from_source(source_module, source_handle, cat, root,
                               max_depth, state \\\\ nil) do
    fun = fn node -> source_module.lookup_by_arg1(source_handle, node, state) end
    collect_hops(fun, cat, root, max_depth)
  end
end

defmodule WamRuntime.FactSourceRegistry do
  @moduledoc """
  Predicate-indicator → source-handle map. Uses :persistent_term so
  lookups are O(1) and lock-free from any process.
  """

  def register(pred_indicator, source) when is_binary(pred_indicator) do
    :persistent_term.put({__MODULE__, pred_indicator}, source)
  end

  def lookup(pred_indicator) when is_binary(pred_indicator) do
    :persistent_term.get({__MODULE__, pred_indicator}, nil)
  end

  def lookup!(pred_indicator) do
    case lookup(pred_indicator) do
      nil ->
        raise "No FactSource registered for #{pred_indicator}. " <>
              "Call WamRuntime.FactSourceRegistry.register/2 before calling Pred.run/1."

      source ->
        source
    end
  end

  def unregister(pred_indicator) do
    :persistent_term.erase({__MODULE__, pred_indicator})
  end
end', []).

% ============================================================================
% PREDICATE WRAPPER
% ============================================================================

%% compile_wam_predicate_to_elixir(+Pred/Arity, +WamCode, +Options, -Code)
compile_wam_predicate_to_elixir(Pred/Arity, WamCode, _Options, Code) :-
    atom_string(Pred, PredStr),
    % M147: Elixir module names must be capitalized. The raw lowercase
    % predicate name (WamPred.probe1) is a CompileError, so interpreter-
    % mode projects never even loaded.
    camel_case(PredStr, ModStr),
    wam_code_to_elixir_instructions(WamCode, InstrLiterals, LabelLiterals),
    format(string(Code),
'defmodule WamPred.~w do
  @moduledoc "WAM-compiled predicate: ~w/~w"

  # code is a tuple so WamRuntime.fetch uses elem/2 for O(1) instruction lookup.
  def code do
    {
~w
    }
  end

  def labels do
    %{~w}
  end

  def run(args) do
    state = %WamRuntime.WamState{code: code(), labels: labels(), pc: 1}
    # Rewrite caller unbounds to fresh refs + track them in state.arg_vars
    # (see lowered emitter run(args) for the full rationale).
    {state, arg_vars} = Enum.with_index(args, 1)
    |> Enum.reduce({state, []}, fn {arg, i}, {s, vars} ->
      case arg do
        {:unbound, _} ->
          v = {:unbound, make_ref()}
          {%{s | regs: Map.put(s.regs, i, v)}, [{i, v} | vars]}
        other ->
          {%{s | regs: Map.put(s.regs, i, other)}, vars}
      end
    end)
    state = %{state | arg_vars: arg_vars}
    try do
      case WamRuntime.run(state) do
        {:ok, final} -> {:ok, WamRuntime.materialise_args(final)}
        other -> other
      end
    catch
      # PR #2: uncaught Prolog throw -> :fail + stderr (not crash).
      {:wam_throw, term, _heap, _heap_len} ->
        IO.puts(:stderr, "Uncaught Prolog throw: #{inspect(term)}")
        :fail
    end
  end
end', [ModStr, PredStr, Arity, InstrLiterals, LabelLiterals]).

%% wam_code_to_elixir_instructions(+WamCodeStr, -InstrLiterals, -LabelLiterals)
%  Two-pass: pass 1 collects labels → PC map; pass 2 emits instructions
%  with label references pre-resolved to integer PCs where possible.
wam_code_to_elixir_instructions(WamCode, InstrLiterals, LabelLiterals) :-
    is_list(WamCode),
    !,
    collect_item_labels_pass(WamCode, 1, LabelsList),
    wam_items_to_elixir(WamCode, 1, LabelsList, InstrParts, LabelParts),
    atomic_list_concat(InstrParts, '\n', InstrLiterals),
    atomic_list_concat(LabelParts, ', ', LabelLiterals).
wam_code_to_elixir_instructions(WamCode, InstrLiterals, LabelLiterals) :-
    atom_string(WamCode, WamStr),
    split_string(WamStr, "\n", "", Lines),
    collect_labels_pass(Lines, 1, LabelsList),
    wam_lines_to_elixir(Lines, 1, LabelsList, InstrParts, LabelParts),
    atomic_list_concat(InstrParts, '\n', InstrLiterals),
    atomic_list_concat(LabelParts, ', ', LabelLiterals).

%% collect_labels_pass(+Lines, +StartPC, -LabelsList)
%  Returns a list of LabelName-PC pairs (strings and integers).
collect_labels_pass([], _, []).
collect_labels_pass([Line|Rest], PC, Labels) :-
    split_string(Line, " \t,", " \t,", Parts),
    delete(Parts, "", CleanParts),
    (   CleanParts == [] -> collect_labels_pass(Rest, PC, Labels)
    ;   CleanParts = [First|_], is_label_part(First)
    ->  sub_string(First, 0, _, 1, LabelName),
        Labels = [LabelName-PC | RestLabels],
        collect_labels_pass(Rest, PC, RestLabels)
    ;   NPC is PC + 1,
        collect_labels_pass(Rest, NPC, Labels)
    ).

wam_lines_to_elixir([], _, _, [], []).
wam_lines_to_elixir([Line|Rest], PC, LabelsList, Instrs, Labels) :-
    split_string(Line, " \t,", " \t,", Parts),
    delete(Parts, "", CleanParts),
    (   CleanParts == []
    ->  wam_lines_to_elixir(Rest, PC, LabelsList, Instrs, Labels)
    ;   CleanParts = [First|_],
        (   is_label_part(First)
        ->  sub_string(First, 0, _, 1, LabelName),
            format(string(LabelInsert), '"~w" => ~w', [LabelName, PC]),
            Labels = [LabelInsert|RestLabels],
            wam_lines_to_elixir(Rest, PC, LabelsList, Instrs, RestLabels)
        ;   wam_line_to_elixir_instr(CleanParts, LabelsList, ElixirInstr),
            format(string(InstrEntry), '      ~w,', [ElixirInstr]),
            NPC is PC + 1,
            Instrs = [InstrEntry|RestInstrs],
            wam_lines_to_elixir(Rest, NPC, LabelsList, RestInstrs, Labels)
        )
    ).

collect_item_labels_pass([], _, []).
collect_item_labels_pass([label(LabelName)|Rest], PC, [LabelName-PC|Labels]) :-
    !,
    collect_item_labels_pass(Rest, PC, Labels).
collect_item_labels_pass([_|Rest], PC, Labels) :-
    NPC is PC + 1,
    collect_item_labels_pass(Rest, NPC, Labels).

wam_items_to_elixir([], _, _, [], []).
wam_items_to_elixir([label(LabelName)|Rest], PC, LabelsList, Instrs, Labels) :-
    !,
    format(string(LabelInsert), '"~w" => ~w', [LabelName, PC]),
    Labels = [LabelInsert|RestLabels],
    wam_items_to_elixir(Rest, PC, LabelsList, Instrs, RestLabels).
wam_items_to_elixir([Item|Rest], PC, LabelsList, [InstrEntry|RestInstrs], Labels) :-
    wam_item_parts(Item, Parts),
    wam_line_to_elixir_instr(Parts, LabelsList, ElixirInstr),
    format(string(InstrEntry), '      ~w,', [ElixirInstr]),
    NPC is PC + 1,
    wam_items_to_elixir(Rest, NPC, LabelsList, RestInstrs, Labels).

wam_item_parts(get_constant(C, Ai), ["get_constant", C, Ai]).
wam_item_parts(get_variable(Xn, Ai), ["get_variable", Xn, Ai]).
wam_item_parts(get_value(Xn, Ai), ["get_value", Xn, Ai]).
wam_item_parts(get_structure(F, Ai), ["get_structure", F, Ai]).
wam_item_parts(get_list(Ai), ["get_list", Ai]).
wam_item_parts(get_nil(Ai), ["get_nil", Ai]).
wam_item_parts(get_integer(N, Ai), ["get_integer", N, Ai]).
wam_item_parts(get_float(F, Ai), ["get_float", F, Ai]).
wam_item_parts(unify_variable(Xn), ["unify_variable", Xn]).
wam_item_parts(unify_value(Xn), ["unify_value", Xn]).
wam_item_parts(unify_constant(C), ["unify_constant", C]).
wam_item_parts(unify_nil, ["unify_nil"]).
wam_item_parts(unify_void(N), ["unify_void", N]).
wam_item_parts(put_variable(Xn, Ai), ["put_variable", Xn, Ai]).
wam_item_parts(put_value(Xn, Ai), ["put_value", Xn, Ai]).
wam_item_parts(put_unsafe_value(Yn, Ai), ["put_unsafe_value", Yn, Ai]).
wam_item_parts(put_constant(C, Ai), ["put_constant", C, Ai]).
wam_item_parts(put_nil(Ai), ["put_nil", Ai]).
wam_item_parts(put_integer(N, Ai), ["put_integer", N, Ai]).
wam_item_parts(put_float(F, Ai), ["put_float", F, Ai]).
wam_item_parts(put_structure(F, Ai), ["put_structure", F, Ai]).
wam_item_parts(put_list(Ai), ["put_list", Ai]).
wam_item_parts(set_variable(Xn), ["set_variable", Xn]).
wam_item_parts(set_value(Xn), ["set_value", Xn]).
wam_item_parts(set_local_value(Xn), ["set_local_value", Xn]).
wam_item_parts(set_constant(C), ["set_constant", C]).
wam_item_parts(set_nil, ["set_nil"]).
wam_item_parts(set_integer(N), ["set_integer", N]).
wam_item_parts(set_void(N), ["set_void", N]).
wam_item_parts(call(P, N), ["call", P, N]).
wam_item_parts(execute(P), ["execute", P]).
wam_item_parts(proceed, ["proceed"]).
wam_item_parts(fail, ["fail"]).
wam_item_parts(allocate, ["allocate"]).
wam_item_parts(deallocate, ["deallocate"]).
wam_item_parts(builtin_call(Op, Ar), ["builtin_call", Op, Ar]).
wam_item_parts(call_foreign(Pred, Ar), ["call_foreign", Pred, Ar]).
wam_item_parts(arg(N, Reg, OutReg), ["arg", N, Reg, OutReg]).
wam_item_parts(try_me_else(L), ["try_me_else", L]).
wam_item_parts(retry_me_else(L), ["retry_me_else", L]).
wam_item_parts(trust_me, ["trust_me"]).
wam_item_parts(try(L), ["try", L]).
wam_item_parts(retry(L), ["retry", L]).
wam_item_parts(trust(L), ["trust", L]).
wam_item_parts(jump(L), ["jump", L]).
wam_item_parts(cut_ite, ["cut_ite"]).
wam_item_parts(cut_to_guard(L), ["cut_to_guard", L]).
wam_item_parts(cut_above_guard(L), ["cut_above_guard", L]).
wam_item_parts(begin_aggregate(K, V, R), ["begin_aggregate", K, V, R]).
wam_item_parts(begin_aggregate(K, V, R, W), ["begin_aggregate", K, V, R, W]).
wam_item_parts(end_aggregate(R), ["end_aggregate", R]).
wam_item_parts(switch_on_constant(Es), ["switch_on_constant"|Es]).
wam_item_parts(switch_on_constant_fallthrough(Es), ["switch_on_constant_fallthrough"|Es]).
wam_item_parts(switch_on_constant_a2(Es), ["switch_on_constant_a2"|Es]).
wam_item_parts(switch_on_constant_a2_fallthrough(Es), ["switch_on_constant_a2_fallthrough"|Es]).
wam_item_parts(switch_on_structure(Es), ["switch_on_structure"|Es]).
wam_item_parts(switch_on_structure_a2(Es), ["switch_on_structure_a2"|Es]).
wam_item_parts(switch_on_term(Ts), ["switch_on_term"|Ts]).
wam_item_parts(switch_on_term_a2(Ts), ["switch_on_term_a2"|Ts]).
wam_item_parts(Item, Parts) :-
    Item =.. [Name|Args],
    atom_string(Name, NameStr),
    maplist(wam_item_arg_string, Args, ArgStrs),
    Parts = [NameStr|ArgStrs].

wam_item_arg_string(Value, Str) :-
    (   string(Value)
    ->  Str = Value
    ;   atom(Value)
    ->  atom_string(Value, Str)
    ;   number(Value)
    ->  number_string(Value, Str)
    ;   term_string(Value, Str)
    ).

%% resolve_label(+LabelStr, +LabelsList, -Resolved)
%  Finds the PC for LabelStr in LabelsList. On hit, Resolved is an integer.
%  On miss (cross-module / orphan), Resolved is the original string — the
%  runtime path through state.labels handles those.
resolve_label(LabelStr, LabelsList, Resolved) :-
    (   member(LabelStr-PC, LabelsList)
    ->  Resolved = PC
    ;   Resolved = LabelStr
    ).

wam_line_to_elixir_instr(["try_me_else", L], LabelsList, Instr) :-
    clean_comma(L, CL),
    resolve_label(CL, LabelsList, R),
    (   integer(R)
    ->  format(string(Instr), '{:try_me_else, ~w}', [R])
    ;   format(string(Instr), '{:try_me_else, "~w"}', [R])
    ).
wam_line_to_elixir_instr(["retry_me_else", L], LabelsList, Instr) :-
    clean_comma(L, CL),
    resolve_label(CL, LabelsList, R),
    (   integer(R)
    ->  format(string(Instr), '{:retry_me_else, ~w}', [R])
    ;   format(string(Instr), '{:retry_me_else, "~w"}', [R])
    ).
wam_line_to_elixir_instr(["trust_me"], _, ':trust_me').
wam_line_to_elixir_instr(["put_structure", F, Ai], _, Instr) :-
    clean_comma(F, CF), clean_comma(Ai, CAi), reg_id(CAi, AiId),
    parse_arity(CF, Arity),
    format(string(Instr), '{:put_structure, "~w", ~w, ~w}', [CF, Arity, AiId]).
wam_line_to_elixir_instr(["get_structure", F, Ai], _, Instr) :-
    clean_comma(F, CF), clean_comma(Ai, CAi), reg_id(CAi, AiId),
    parse_arity(CF, Arity),
    format(string(Instr), '{:get_structure, "~w", ~w, ~w}', [CF, Arity, AiId]).
wam_line_to_elixir_instr(["unify_variable", Xn], _, Instr) :-
    clean_comma(Xn, CXn), reg_id(CXn, XnId),
    format(string(Instr), '{:unify_variable, ~w}', [XnId]).
wam_line_to_elixir_instr(["unify_value", Xn], _, Instr) :-
    clean_comma(Xn, CXn), reg_id(CXn, XnId),
    format(string(Instr), '{:unify_value, ~w}', [XnId]).
wam_line_to_elixir_instr(["unify_constant", C], _, Instr) :-
    clean_comma(C, CC),
    format(string(Instr), '{:unify_constant, "~w"}', [CC]).
wam_line_to_elixir_instr(["set_variable", Xn], _, Instr) :-
    clean_comma(Xn, CXn), reg_id(CXn, XnId),
    format(string(Instr), '{:set_variable, ~w}', [XnId]).
wam_line_to_elixir_instr(["set_value", Xn], _, Instr) :-
    clean_comma(Xn, CXn), reg_id(CXn, XnId),
    format(string(Instr), '{:set_value, ~w}', [XnId]).
wam_line_to_elixir_instr(["set_constant", C], _, Instr) :-
    clean_comma(C, CC),
    format(string(Instr), '{:set_constant, "~w"}', [CC]).
wam_line_to_elixir_instr(["get_constant", C, Ai], _, Instr) :-
    clean_comma(C, CC), clean_comma(Ai, CAi), reg_id(CAi, AiId),
    format(string(Instr), '{:get_constant, "~w", ~w}', [CC, AiId]).
wam_line_to_elixir_instr(["get_variable", Xn, Ai], _, Instr) :-
    clean_comma(Xn, CXn), clean_comma(Ai, CAi),
    reg_id(CXn, XnId), reg_id(CAi, AiId),
    format(string(Instr), '{:get_variable, ~w, ~w}', [XnId, AiId]).
wam_line_to_elixir_instr(["get_value", Xn, Ai], _, Instr) :-
    clean_comma(Xn, CXn), clean_comma(Ai, CAi),
    reg_id(CXn, XnId), reg_id(CAi, AiId),
    format(string(Instr), '{:get_value, ~w, ~w}', [XnId, AiId]).
wam_line_to_elixir_instr(["put_constant", C, Ai], _, Instr) :-
    clean_comma(C, CC), clean_comma(Ai, CAi), reg_id(CAi, AiId),
    format(string(Instr), '{:put_constant, "~w", ~w}', [CC, AiId]).
wam_line_to_elixir_instr(["put_variable", Xn, Ai], _, Instr) :-
    clean_comma(Xn, CXn), clean_comma(Ai, CAi),
    reg_id(CXn, XnId), reg_id(CAi, AiId),
    format(string(Instr), '{:put_variable, ~w, ~w}', [XnId, AiId]).
wam_line_to_elixir_instr(["put_value", Xn, Ai], _, Instr) :-
    clean_comma(Xn, CXn), clean_comma(Ai, CAi),
    reg_id(CXn, XnId), reg_id(CAi, AiId),
    format(string(Instr), '{:put_value, ~w, ~w}', [XnId, AiId]).
wam_line_to_elixir_instr(["proceed"], _, ':proceed').
wam_line_to_elixir_instr(["call", P, N], LabelsList, Instr) :-
    clean_comma(P, CP), clean_comma(N, CN),
    resolve_label(CP, LabelsList, R),
    (   integer(R)
    ->  format(string(Instr), '{:call, ~w, ~w}', [R, CN])
    ;   format(string(Instr), '{:call, "~w", ~w}', [R, CN])
    ).
wam_line_to_elixir_instr(["execute", P], LabelsList, Instr) :-
    clean_comma(P, CP),
    resolve_label(CP, LabelsList, R),
    (   integer(R)
    ->  format(string(Instr), '{:execute, ~w}', [R])
    ;   format(string(Instr), '{:execute, "~w"}', [R])
    ).
wam_line_to_elixir_instr(["allocate", N], _, Instr) :-
    clean_comma(N, CN),
    format(string(Instr), '{:allocate, ~w}', [CN]).
% M147: the WAM compiler emits bare `allocate` (no frame-size operand).
% This previously fell to the {:raw, ...} fallback, and the runtime
% step/2 catch-all turned EVERY such instruction into :fail - so every
% interpreter-mode predicate with an environment frame wrong-failed.
wam_line_to_elixir_instr(["allocate"], _, '{:allocate, 0}').
% M147: if-then-else control. cut_ite and jump had no converter clauses,
% so the ITE commit fell to {:raw, ...} -> :fail: the condition could
% never commit and execution always backtracked into the else branch
% (wrong SUCCESS for then-branch failures - the M144 bug class).
wam_line_to_elixir_instr(["cut_ite"], _, ':cut_ite').
wam_line_to_elixir_instr([Op, L], LabelsList, Instr) :-
    ( Op == "cut_to_guard" -> Keep = false ; Op == "cut_above_guard", Keep = true ),
    !,
    clean_comma(L, CL),
    resolve_label(CL, LabelsList, R),
    (   integer(R)
    ->  format(string(Instr), '{:cut_to_guard, ~w, ~w}', [R, Keep])
    ;   format(string(Instr), '{:cut_to_guard, "~w", ~w}', [R, Keep])
    ).
wam_line_to_elixir_instr(["jump", L], LabelsList, Instr) :-
    clean_comma(L, CL),
    resolve_label(CL, LabelsList, R),
    (   integer(R)
    ->  format(string(Instr), '{:jump, ~w}', [R])
    ;   format(string(Instr), '{:jump, "~w"}', [R])
    ).
wam_line_to_elixir_instr(["deallocate"], _, ':deallocate').
wam_line_to_elixir_instr(["builtin_call", Op, Ar], _, Instr) :-
    clean_comma(Op, COp), clean_comma(Ar, CAr),
    (   sub_atom(COp, 0, 1, _, '\\') % Handle \+ / 1
    ->  sub_atom(COp, 1, _, 0, Rest),
        format(string(Instr), '{:builtin_call, "\\\\~w", ~w}', [Rest, CAr])
    ;   format(string(Instr), '{:builtin_call, "~w", ~w}', [COp, CAr])
    ).
wam_line_to_elixir_instr(Parts, _, Instr) :-
    atomic_list_concat(Parts, ' ', Combined),
    format(string(Instr), '{:raw, "~w"}', [Combined]).

% ============================================================================
% PROJECT GENERATION
% ============================================================================

%% write_wam_elixir_project(Predicates, Options, ProjectDir)
write_wam_elixir_project(Predicates, Options, ProjectDir) :-
    option(module_name(ModuleName), Options, 'wam_generated'),
    wam_elixir_resolve_emit_mode(Options, Mode),
    wam_elixir_emit_ir_mode(Options, Mode, IrMode),
    wam_target_runtime_parser(wam_elixir, Options, RuntimeParserMode),
    validate_elixir_runtime_parser_mode(Predicates, RuntimeParserMode),
    Options1 = [runtime_parser_mode(RuntimeParserMode)|Options],
    make_directory_path(ProjectDir),
    directory_file_path(ProjectDir, 'lib', LibDir),
    make_directory_path(LibDir),
    % Atom-interning experiment: when the user passes intern_atoms(true),
    % set a process-wide flag that elixir_constant_literal/2 in the
    % lowered emitter consults. setup_call_cleanup/3 retracts the flag
    % afterward so a failed lowering doesnt leak the setting into
    % subsequent generations. Off by default (existing behaviour
    % preserved — every constant emits as a binary).
    setup_call_cleanup(
        atom_interning_setup(Options1),
        do_write_wam_elixir_project(Predicates, Options1, ProjectDir,
                                     Mode, IrMode, ModuleName, LibDir),
        atom_interning_cleanup(Options1)
    ).

validate_elixir_runtime_parser_mode(Predicates, none) :-
    !,
    (   elixir_predicates_parser_dependency(Predicates, Pred, Builtin)
    ->  throw(error(permission_error(use, runtime_parser, Builtin),
                    context(write_wam_elixir_project/3,
                            parser_disabled_for_predicate(Pred))))
    ;   true
    ).
validate_elixir_runtime_parser_mode(_Predicates, _Mode).

elixir_predicates_parser_dependency(Predicates, Pred, Builtin) :-
    member(PredSpec, Predicates),
    elixir_predicate_spec_indicator(PredSpec, Pred),
    elixir_predicate_clause(Pred, _Head, Body),
    parser_dependent_body_goal(Body, Builtin),
    !.

elixir_predicate_spec_indicator(Module:PredSpec, Module:Pred) :-
    !,
    elixir_predicate_spec_indicator(PredSpec, Pred).
elixir_predicate_spec_indicator(Pred/Arity-_WamCode, Pred/Arity) :- !.
elixir_predicate_spec_indicator(Pred/Arity, Pred/Arity).

elixir_predicate_clause(Module:Name/Arity, Head, Body) :-
    !,
    functor(Head, Name, Arity),
    clause(Module:Head, Body).
elixir_predicate_clause(Name/Arity, Head, Body) :-
    functor(Head, Name, Arity),
    clause(user:Head, Body).

atom_interning_setup(Options) :-
    (   option(intern_atoms(true), Options)
    ->  assertz(wam_elixir_lowered_emitter:intern_atoms_enabled)
    ;   true
    ).

%% detect_kernel_for_predicate(+Pred, +Arity, -Kernel)
%  Runs the shared recursive-kernel detector on the user-asserted
%  clauses for Pred/Arity. The detector is target-neutral (lives in
%  src/unifyweaver/core/recursive_kernel_detection.pl); same module
%  Rust uses. Returns the full recursive_kernel(Kind, Pred/Arity,
%  ConfigOps) term on success.
detect_kernel_for_predicate(Pred, Arity, Kernel) :-
    functor(Head, Pred, Arity),
    findall(Head-Body, user:clause(Head, Body), Clauses),
    Clauses \= [],
    detect_recursive_kernel(Pred, Arity, Clauses, Kernel).

%% emit_kernel_dispatch_module(+ModuleName, +Pred, +Arity, +Kernel, -Code)
%  Dispatch by kernel kind to the appropriate emitter. Adding a new
%  kernel kind requires only adding a new clause here + the runtime
%  module in compile_wam_runtime_to_elixir.
emit_kernel_dispatch_module(ModuleName, Pred, _Arity,
                            recursive_kernel(transitive_closure2, _, ConfigOps),
                            Code) :-
    member(edge_pred(EdgePred/_), ConfigOps),
    compile_tc_kernel_dispatch_module(ModuleName, Pred, EdgePred, Code).
emit_kernel_dispatch_module(ModuleName, Pred, _Arity,
                            recursive_kernel(category_ancestor, _, ConfigOps),
                            Code) :-
    member(edge_pred(EdgePred/_), ConfigOps),
    member(max_depth(MaxDepth), ConfigOps),
    compile_category_ancestor_dispatch_module(ModuleName, Pred, EdgePred, MaxDepth, Code).
emit_kernel_dispatch_module(ModuleName, Pred, _Arity,
                            recursive_kernel(transitive_distance3, _, ConfigOps),
                            Code) :-
    member(edge_pred(EdgePred/_), ConfigOps),
    compile_transitive_distance_dispatch_module(ModuleName, Pred, EdgePred, Code).
emit_kernel_dispatch_module(ModuleName, Pred, _Arity,
                            recursive_kernel(transitive_parent_distance4, _, ConfigOps),
                            Code) :-
    member(edge_pred(EdgePred/_), ConfigOps),
    compile_transitive_parent_distance_dispatch_module(ModuleName, Pred, EdgePred, Code).
emit_kernel_dispatch_module(ModuleName, Pred, _Arity,
                            recursive_kernel(transitive_step_parent_distance5, _, ConfigOps),
                            Code) :-
    member(edge_pred(EdgePred/_), ConfigOps),
    compile_transitive_step_parent_distance_dispatch_module(ModuleName, Pred, EdgePred, Code).
emit_kernel_dispatch_module(ModuleName, Pred, _Arity,
                            recursive_kernel(weighted_shortest_path3, _, ConfigOps),
                            Code) :-
    member(edge_pred(EdgePred/_), ConfigOps),
    compile_weighted_shortest_path_dispatch_module(ModuleName, Pred, EdgePred, Code).
emit_kernel_dispatch_module(ModuleName, Pred, _Arity,
                            recursive_kernel(astar_shortest_path4, _, ConfigOps),
                            Code) :-
    member(edge_pred(EdgePred/_), ConfigOps),
    member(direct_dist_pred(DirectPred/_), ConfigOps),
    member(dimensionality(Dim), ConfigOps),
    compile_astar_shortest_path_dispatch_module(ModuleName, Pred, EdgePred, DirectPred, Dim, Code).

%% compile_tc_kernel_dispatch_module(+ModuleName, +Pred, +EdgePred, -Code)
%
%  Emit a per-predicate dispatch module that routes calls through
%  WamRuntime.GraphKernel.TransitiveClosure.reachable_from instead
%  of the WAM-bytecode lower chain. Replaces what lower_predicate_to_-
%  elixir would have emitted for predicates matching the canonical
%  TC pattern.
%
%  Driver responsibility: register the edge predicate as a FactSource
%  so the kernel can fetch neighbours. The dispatch module looks the
%  source up by indicator string (e.g., "edge/2") at call time.
%
%  Findall integration: when called from inside a `findall(Z, tc(X, Z),
%  L)` aggregate frame, the surrounding state.cp does aggregate_collect
%  + throw fail per result. We iterate the kernels reachable list,
%  trail-bind reg 2, call state.cp, catch the fail, unwind trail, try
%  the next. After exhaustion, throw fail to terminate the predicate.
%
%  Driver-direct call (state.cp = terminal_cp): the FIRST iteration
%  returns {:ok, state} without throwing; we halt and propagate.
compile_tc_kernel_dispatch_module(ModuleName, Pred, EdgePred, Code) :-
    atom_string(ModuleName, ModName),
    camel_case(ModName, CamelMod),
    atom_string(Pred, PredStr),
    camel_case(PredStr, CamelPred),
    atom_string(EdgePred, EdgePredStr),
    format(string(EdgeKey), "~w/2", [EdgePredStr]),
    format(string(Code),
'defmodule ~w.~w do
  @moduledoc """
  Kernel-dispatched ~w/2 (auto-recognised TC pattern over ~w/2).
  Replaces the WAM-bytecode lowering for this predicate; routes
  calls through WamRuntime.GraphKernel.TransitiveClosure.

  Edge source must be registered via WamRuntime.FactSourceRegistry
  under the indicator "~w" before calling. The registered handle
  must implement the WamRuntime.FactSource behaviour (any of
  FactSource.Lmdb, FactSource.Sqlite, FactSource.Ets, FactSource.Tsv,
  or a driver-supplied module).
  """

  def run(%WamRuntime.WamState{} = state) do
    start_val = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 1))
    edge_handle = WamRuntime.FactSourceRegistry.lookup!("~w")
    neighbors_fn = fn node ->
      WamRuntime.FactSource.lookup_by_arg1(edge_handle, node, state)
    end
    reachable =
      WamRuntime.GraphKernel.TransitiveClosure.reachable_from(
        neighbors_fn, start_val)

    # Two-mode dispatch:
    #
    # (a) Findall / aggregate context — an aggregate frame is on the
    #     CP stack (gated by in_forkable_aggregate_frame?/1, the same
    #     check the Tier-2 super-wrapper uses). Dump ALL kernel
    #     results into the agg_accum in one go via merge_into_-
    #     aggregate, then throw fail to drive the standard
    #     backtrack -> finalise_aggregate flow. Avoids iterating
    #     state.cp per result, which would let the calling clauses
    #     k1 catch its own fail and finalise after one solution.
    #
    # (b) Driver-direct call — no agg frame; return the FIRST
    #     reachable node bound into result reg 2 as a single solution.
    #     Subsequent solutions are not enumerable in this mode (no
    #     choice point to drive backtracking), but the typical
    #     driver-direct call shape is `findall(Z, tc(X, Z), L)` which
    #     hits path (a).
    if WamRuntime.in_forkable_aggregate_frame?(state) do
      merged = WamRuntime.merge_into_aggregate(state, reachable)
      throw({:fail, merged})
    else
      case reachable do
        [first | _] ->
          case bind_result_reg(state, 2, first) do
            nil -> throw({:fail, state})
            bound -> {:ok, bound}
          end
        [] -> throw({:fail, state})
      end
    end
  end

  def run(args) when is_list(args) do
    state = %WamRuntime.WamState{code: {}, labels: %{}, pc: 1}
    {state, arg_vars} =
      Enum.with_index(args, 1)
      |> Enum.reduce({state, []}, fn {arg, i}, {s, vars} ->
        case arg do
          {:unbound, _} ->
            v = {:unbound, make_ref()}
            {%{s | regs: Map.put(s.regs, i, v)}, [{i, v} | vars]}
          other ->
            {%{s | regs: Map.put(s.regs, i, other)}, vars}
        end
      end)
    state = %{state | arg_vars: arg_vars, cp: &WamRuntime.terminal_cp/1}
    try do
      case run(state) do
        {:ok, final} -> {:ok, WamRuntime.materialise_args(final)}
        other -> other
      end
    catch
      {:fail, _} -> :fail
      {:return, result} -> result
      error ->
        IO.puts("Predicate ~w CRASHED: #{inspect(error)}")
        :fail
    end
  end

  defp bind_result_reg(state, reg_idx, value) do
    case WamRuntime.get_reg_raw(state, reg_idx) do
      {:unbound, id} ->
        state |> WamRuntime.trail_binding(id) |> WamRuntime.put_reg(id, value)
      ^value -> state
      _ -> nil
    end
  end
end
',
    [CamelMod, CamelPred,
     PredStr, EdgePredStr,
     EdgeKey,
     EdgeKey,
     CamelPred]).

%% compile_category_ancestor_dispatch_module(+ModuleName, +Pred,
%%   +EdgePred, +MaxDepth, -Code)
%
%  Dispatch module for category_ancestor pattern (4-ary; bounded
%  ancestor with hops + per-path visited list). Mirrors the TC
%  dispatchers shape but binds the hops register (A3) per result
%  rather than the destination register, since the canonical form
%  is `category_ancestor(StartCat, Root, Hops, Visited)` — Root is
%  bound on entry (an arg, not a variable to enumerate) and the
%  enumeration is over distinct path-lengths.
%
%  Aggregations like effective_distance call this inside
%  `aggregate_all(sum(W), (path_to_root(...), W is Hops^(-N)), S)` —
%  each enumerated Hops produces one W contribution. Faithful path-
%  enumeration semantics matter because two routes A->B->C and A->C
%  give DIFFERENT hop counts that both contribute to the sum.
compile_category_ancestor_dispatch_module(ModuleName, Pred, EdgePred, MaxDepth, Code) :-
    atom_string(ModuleName, ModName),
    camel_case(ModName, CamelMod),
    atom_string(Pred, PredStr),
    camel_case(PredStr, CamelPred),
    atom_string(EdgePred, EdgePredStr),
    format(string(EdgeKey), "~w/2", [EdgePredStr]),
    format(string(Code),
'defmodule ~w.~w do
  @moduledoc """
  Kernel-dispatched ~w/4 (auto-recognised category_ancestor pattern
  over ~w/2; max_depth=~w). Routes calls through
  WamRuntime.GraphKernel.CategoryAncestor.

  Edge source must be registered via WamRuntime.FactSourceRegistry
  under the indicator "~w" before calling.
  """

  @max_depth ~w

  def run(%WamRuntime.WamState{} = state) do
    cat_val  = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 1))
    root_val = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 2))
    edge_handle = WamRuntime.FactSourceRegistry.lookup!("~w")
    neighbors_fn = fn node ->
      WamRuntime.FactSource.lookup_by_arg1(edge_handle, node, state)
    end

    if WamRuntime.in_forkable_aggregate_frame?(state) do
      # Fold-form path: stream each hop directly into the aggregate
      # frames :agg_accum. Skips both the intermediate hops list AND
      # the per-hit cp-stack walk that aggregate_push_one/2 would do —
      # split_at_aggregate_cp/1 walks the cp stack ONCE and exposes
      # :agg_accum, the fold prepends in O(1) per hit, and the
      # reassembled state is thrown back up to finalise_aggregate.
      # Total cp work is O(D) for the dispatch instead of O(N×D).
      #
      # Equivalent semantics to the legacy collect+merge path for
      # findall/sum/count/max aggregates whose value register IS the
      # kernel hop output. Transform-aware shapes —
      # `aggregate_all(sum(W), (Goal, W is f(Hops)), R)` — are NOT
      # yet handled: the dispatch wrapper does not see `f`, so it
      # would push raw hops where f(Hops) values are expected. Those
      # queries currently bypass kernel dispatch and run on plain
      # WAM; the follow-up emitter pass will recognise them at
      # compile time and compile the arithmetic into hop_fn.
      {above, agg_cp, below} = WamRuntime.split_at_aggregate_cp(state)
      new_accum =
        WamRuntime.GraphKernel.CategoryAncestor.fold_hops(
          neighbors_fn, cat_val, root_val, @max_depth, agg_cp.agg_accum,
          fn hop, accum -> [hop | accum] end
        )
      new_agg_cp = %{agg_cp | agg_accum: new_accum}
      new_state = %{state | choice_points: above ++ [new_agg_cp | below]}
      throw({:fail, new_state})
    else
      hops_list =
        WamRuntime.GraphKernel.CategoryAncestor.collect_hops(
          neighbors_fn, cat_val, root_val, @max_depth)
      case hops_list do
        [first | _] ->
          case bind_hops_reg(state, 3, first) do
            nil -> throw({:fail, state})
            bound -> {:ok, bound}
          end
        [] -> throw({:fail, state})
      end
    end
  end

  def run(args) when is_list(args) do
    state = %WamRuntime.WamState{code: {}, labels: %{}, pc: 1}
    {state, arg_vars} =
      Enum.with_index(args, 1)
      |> Enum.reduce({state, []}, fn {arg, i}, {s, vars} ->
        case arg do
          {:unbound, _} ->
            v = {:unbound, make_ref()}
            {%{s | regs: Map.put(s.regs, i, v)}, [{i, v} | vars]}
          other ->
            {%{s | regs: Map.put(s.regs, i, other)}, vars}
        end
      end)
    state = %{state | arg_vars: arg_vars, cp: &WamRuntime.terminal_cp/1}
    try do
      case run(state) do
        {:ok, final} -> {:ok, WamRuntime.materialise_args(final)}
        other -> other
      end
    catch
      {:fail, _} -> :fail
      {:return, result} -> result
      error ->
        IO.puts("Predicate ~w CRASHED: #{inspect(error)}")
        :fail
    end
  end

  defp bind_hops_reg(state, reg_idx, value) do
    case WamRuntime.get_reg_raw(state, reg_idx) do
      {:unbound, id} ->
        state |> WamRuntime.trail_binding(id) |> WamRuntime.put_reg(id, value)
      ^value -> state
      _ -> nil
    end
  end
end
',
    [CamelMod, CamelPred,
     PredStr, EdgePredStr, MaxDepth,
     EdgeKey,
     MaxDepth,
     EdgeKey,
     CamelPred]).

%% compile_transitive_distance_dispatch_module(+ModuleName, +Pred, +EdgePred, -Code)
%
%  Dispatch module for the transitive_distance3 pattern (3-ary; the
%  shape detected by detect_transitive_distance/4 in
%  recursive_kernel_detection.pl). Routes calls through
%  WamRuntime.GraphKernel.TransitiveDistance.collect_pairs.
%
%  Unlike TC (where reg 2 alone is enumerated) or category_ancestor
%  (where reg 2 is bound on entry and only reg 3 is enumerated), here
%  BOTH reg 2 (target) and reg 3 (distance) get bound per solution.
%  The kernel returns [{target, distance}, ...]; the dispatch wrapper
%  inspects the active aggregate frames :agg_value_reg at runtime to
%  decide which slice of the pair to contribute:
%    - val_reg == 2 -> push targets       (`findall(T, td(s, T, _), Ts)`)
%    - val_reg == 3 -> push distances     (`findall(D, td(s, _, D), Ds)`)
%    - otherwise    -> push pair tuples   (`findall(T-D, ...)` etc.)
%
%  Driver-direct call (no aggregate frame): filters against any bound
%  A2/A3 values, binds the first compatible pair, and pushes an ordinary
%  function-backed choice point for the remaining pairs.  This makes all
%  four TD3 modes use the same retry path as the rest of the Elixir WAM.
compile_transitive_distance_dispatch_module(ModuleName, Pred, EdgePred, Code) :-
    atom_string(ModuleName, ModName),
    camel_case(ModName, CamelMod),
    atom_string(Pred, PredStr),
    camel_case(PredStr, CamelPred),
    atom_string(EdgePred, EdgePredStr),
    format(string(EdgeKey), "~w/2", [EdgePredStr]),
    format(string(Code),
'defmodule ~w.~w do
  @moduledoc """
  Kernel-dispatched ~w/3 (auto-recognised transitive_distance3
  pattern over ~w/2). Routes calls through
  WamRuntime.GraphKernel.TransitiveDistance.

  Edge source must be registered via WamRuntime.FactSourceRegistry
  under the indicator "~w" before calling.
  """

  def run(%WamRuntime.WamState{} = state) do
    start_val = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 1))
    # Prolog atoms are represented as binaries by the Elixir WAM.  Keep
    # the fleet TD3 input contract explicit: an unbound or non-atom Source
    # fails even if an external fact store happens to contain such a key.
    unless is_binary(start_val), do: throw({:fail, state})
    edge_handle = WamRuntime.FactSourceRegistry.lookup!("~w")
    neighbors_fn = fn node ->
      WamRuntime.FactSource.lookup_by_arg1(edge_handle, node, state)
    end
    pairs =
      WamRuntime.GraphKernel.TransitiveDistance.collect_pairs(
        neighbors_fn, start_val)
      |> compatible_pairs(state)

    if WamRuntime.in_forkable_aggregate_frame?(state) do
      # Slice the pairs based on which register the active aggregate
      # is capturing. split_at_aggregate_cp/1 walks the cp stack ONCE
      # so the per-pair contribution is O(1) (no per-push cp walk,
      # same fix-shape as PR #1814 used for category_ancestor).
      {above, agg_cp, below} = WamRuntime.split_at_aggregate_cp(state)
      contributions =
        case agg_cp.agg_value_reg do
          2 -> Enum.map(pairs, fn {t, _d} -> t end)
          3 -> Enum.map(pairs, fn {_t, d} -> d end)
          _ -> pairs
        end
      # Appended, so finalise_aggregate/4 gives these in reverse order. The
      # kernels below do the same.
      new_accum = agg_cp.agg_accum ++ contributions
      new_agg_cp = %{agg_cp | agg_accum: new_accum}
      new_state = %{state | choice_points: above ++ [new_agg_cp | below]}
      throw({:fail, new_state})
    else
      stream_pairs(state, pairs)
    end
  end

  def run(args) when is_list(args) do
    state = %WamRuntime.WamState{code: {}, labels: %{}, pc: 1}
    {state, arg_vars} =
      Enum.with_index(args, 1)
      |> Enum.reduce({state, []}, fn {arg, i}, {s, vars} ->
        case arg do
          {:unbound, _} ->
            v = {:unbound, make_ref()}
            {%{s | regs: Map.put(s.regs, i, v)}, [{i, v} | vars]}
          other ->
            {%{s | regs: Map.put(s.regs, i, other)}, vars}
        end
      end)
    state = %{state | arg_vars: arg_vars, cp: &WamRuntime.terminal_cp/1}
    try do
      case run(state) do
        {:ok, final} -> {:ok, WamRuntime.materialise_args(final)}
        other -> other
      end
    catch
      {:fail, _} -> :fail
      {:return, result} -> result
      error ->
        IO.puts("Predicate ~w CRASHED: #{inspect(error)}")
        :fail
    end
  end

  # Keep only candidates that jointly unify with the callers current A2/A3.
  # Checking both bindings against the same immutable candidate state is
  # important when the output registers share a variable: independent
  # wildcard checks would accept {atom, integer} for td(S, X, X).  The
  # filtered list is also the aggregate fast paths contribution source, so
  # aggregates observe the same tuple-unification contract as direct retry.
  defp compatible_pairs(pairs, state) do
    Enum.filter(pairs, fn {candidate_target, candidate_distance} ->
      not is_nil(bind_two_regs(state, candidate_target, candidate_distance))
    end)
  end

  # Yield one pair and retain the pre-bind snapshot in a normal Elixir-WAM
  # choice point. WamRuntime.next_solution/1 drives the closure on retry;
  # backtrack_ordinary restores registers, trail, heap, CP and stack before
  # invoking it, so every pair attempt is independent.
  defp stream_pairs(state, []), do: throw({:fail, state})
  defp stream_pairs(state, [{target, distance} | rest]) do
    case bind_two_regs(state, target, distance) do
      nil ->
        # Covers aliased output variables such as td(S, X, X): both slots
        # look unbound during the pre-filter, but tuple unification must fail.
        stream_pairs(state, rest)

      bound when rest == [] ->
        {:ok, bound}

      bound ->
        iter_cp = %{
          pc: fn restored -> stream_pairs(restored, rest) end,
          regs: state.regs,
          y_regs: state.y_regs,
          heap: state.heap,
          heap_len: state.heap_len,
          cp: state.cp,
          trail: state.trail,
          trail_len: state.trail_len,
          stack: state.stack
        }

        {:ok, %{bound | choice_points: [iter_cp | bound.choice_points]}}
    end
  end

  # Bind both A2 (target) and A3 (distance). Either binding failure
  # returns nil so stream_pairs/2 can continue with the next candidate.
  defp bind_two_regs(state, target, distance) do
    with {:ok, s1} <- bind_one(state, 2, target),
         {:ok, s2} <- bind_one(s1, 3, distance) do
      s2
    else
      _ -> nil
    end
  end

  defp bind_one(state, reg_idx, value) do
    case WamRuntime.get_reg(state, reg_idx) do
      {:unbound, id} ->
        {:ok,
         state
         |> WamRuntime.trail_binding(id)
         |> WamRuntime.put_reg(id, value)}
      ^value -> {:ok, state}
      _ -> :error
    end
  end
end
',
    [CamelMod, CamelPred,
     PredStr, EdgePredStr,
     EdgeKey,
     EdgeKey,
     CamelPred]).

%% compile_transitive_parent_distance_dispatch_module(+ModuleName, +Pred, +EdgePred, -Code)
%
%  Dispatch module for the transitive_parent_distance4 pattern (4-ary;
%  detected by detect_transitive_parent_distance/4 in
%  recursive_kernel_detection.pl). Routes calls through
%  WamRuntime.GraphKernel.TransitiveParentDistance.collect_triples.
%
%  Three enumerated registers per solution: A2 (target), A3 (parent
%  / immediate predecessor), A4 (distance). Reuses the TD3 joint-
%  compatibility filter + ordinary function-backed choicepoint stream
%  (including aggregate aliases): filter triples against bound A2/A3/A4
%  jointly, then stream_triples/2. Aggregate slicing projects columns
%  from the already-filtered triple list.
compile_transitive_parent_distance_dispatch_module(ModuleName, Pred, EdgePred, Code) :-
    atom_string(ModuleName, ModName),
    camel_case(ModName, CamelMod),
    atom_string(Pred, PredStr),
    camel_case(PredStr, CamelPred),
    atom_string(EdgePred, EdgePredStr),
    format(string(EdgeKey), "~w/2", [EdgePredStr]),
    format(string(Code),
'defmodule ~w.~w do
  @moduledoc """
  Kernel-dispatched ~w/4 (auto-recognised transitive_parent_distance4
  pattern over ~w/2). Routes calls through
  WamRuntime.GraphKernel.TransitiveParentDistance (shortest-positive
  parents contract).

  Edge source must be registered via WamRuntime.FactSourceRegistry
  under the indicator "~w" before calling.
  """

  def run(%WamRuntime.WamState{} = state) do
    start_val = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 1))
    unless source_atom?(start_val), do: throw({:fail, state})
    edge_handle = WamRuntime.FactSourceRegistry.lookup!("~w")
    neighbors_fn = fn node ->
      WamRuntime.FactSource.lookup_by_arg1(edge_handle, node, state)
    end
    triples =
      WamRuntime.GraphKernel.TransitiveParentDistance.collect_triples(
        neighbors_fn, start_val)
      |> compatible_triples(state)

    if WamRuntime.in_forkable_aggregate_frame?(state) do
      # Slice jointly filtered triples. Independent column projection
      # after joint filter preserves tuple integrity for aliased outputs.
      {above, agg_cp, below} = WamRuntime.split_at_aggregate_cp(state)
      contributions =
        case agg_cp.agg_value_reg do
          2 -> Enum.map(triples, fn {t, _p, _d} -> t end)
          3 -> Enum.map(triples, fn {_t, p, _d} -> p end)
          4 -> Enum.map(triples, fn {_t, _p, d} -> d end)
          _ -> triples
        end
      new_accum = agg_cp.agg_accum ++ contributions
      new_agg_cp = %{agg_cp | agg_accum: new_accum}
      new_state = %{state | choice_points: above ++ [new_agg_cp | below]}
      throw({:fail, new_state})
    else
      stream_triples(state, triples)
    end
  end

  def run(args) when is_list(args) do
    state = %WamRuntime.WamState{code: {}, labels: %{}, pc: 1}
    {state, arg_vars} =
      Enum.with_index(args, 1)
      |> Enum.reduce({state, []}, fn {arg, i}, {s, vars} ->
        case arg do
          {:unbound, _} ->
            v = {:unbound, make_ref()}
            {%{s | regs: Map.put(s.regs, i, v)}, [{i, v} | vars]}
          other ->
            {%{s | regs: Map.put(s.regs, i, other)}, vars}
        end
      end)
    state = %{state | arg_vars: arg_vars, cp: &WamRuntime.terminal_cp/1}
    try do
      case run(state) do
        {:ok, final} -> {:ok, WamRuntime.materialise_args(final)}
        other -> other
      end
    catch
      {:fail, _} -> :fail
      {:return, result} -> result
      error ->
        IO.puts("Predicate ~w CRASHED: #{inspect(error)}")
        :fail
    end
  end

  defp compatible_triples(triples, state) do
    Enum.filter(triples, fn {t, p, d} ->
      not is_nil(bind_three_regs(state, t, p, d))
    end)
  end

  defp stream_triples(state, []), do: throw({:fail, state})
  defp stream_triples(state, [{target, parent, distance} | rest]) do
    case bind_three_regs(state, target, parent, distance) do
      nil ->
        stream_triples(state, rest)

      bound when rest == [] ->
        {:ok, bound}

      bound ->
        iter_cp = %{
          pc: fn restored -> stream_triples(restored, rest) end,
          regs: state.regs,
          y_regs: state.y_regs,
          heap: state.heap,
          heap_len: state.heap_len,
          cp: state.cp,
          trail: state.trail,
          trail_len: state.trail_len,
          stack: state.stack
        }

        {:ok, %{bound | choice_points: [iter_cp | bound.choice_points]}}
    end
  end

  defp bind_three_regs(state, target, parent, distance) do
    with {:ok, s1} <- bind_one(state, 2, target),
         {:ok, s2} <- bind_one(s1, 3, parent),
         {:ok, s3} <- bind_one(s2, 4, distance) do
      s3
    else
      _ -> nil
    end
  end

  defp bind_one(state, reg_idx, value) do
    case WamRuntime.get_reg(state, reg_idx) do
      {:unbound, id} ->
        {:ok,
         state
         |> WamRuntime.trail_binding(id)
         |> WamRuntime.put_reg(id, value)}
      ^value -> {:ok, state}
      _ -> :error
    end
  end

  # Lowered Elixir uses binaries for Prolog atoms by default and BEAM
  # atoms when intern_atoms(true) is enabled. Both representations are
  # valid here; numbers, variables and compound terms remain invalid as
  # a bound Source for this graph kernel.
  defp source_atom?(value), do: is_binary(value) or is_atom(value)
end
',
    [CamelMod, CamelPred,
     PredStr, EdgePredStr,
     EdgeKey,
     EdgeKey,
     CamelPred]).

%% compile_transitive_step_parent_distance_dispatch_module(+ModuleName, +Pred, +EdgePred, -Code)
%
%  Dispatch module for the transitive_step_parent_distance5 pattern
%  (5-ary; detected by detect_transitive_step_parent_distance/4 in
%  recursive_kernel_detection.pl). Routes calls through
%  WamRuntime.GraphKernel.TransitiveStepParentDistance.collect_quads.
%
%  FOUR enumerated registers per solution: A2 (target), A3 (step),
%  A4 (parent), A5 (distance). Reuses the TPD4 joint-compatibility
%  filter + ordinary function-backed choicepoint stream: filter quads
%  against bound A2/A3/A4/A5 jointly, then stream_quads/2. Aggregate
%  slicing projects columns from the already-filtered quad list.
compile_transitive_step_parent_distance_dispatch_module(ModuleName, Pred, EdgePred, Code) :-
    atom_string(ModuleName, ModName),
    camel_case(ModName, CamelMod),
    atom_string(Pred, PredStr),
    camel_case(PredStr, CamelPred),
    atom_string(EdgePred, EdgePredStr),
    format(string(EdgeKey), "~w/2", [EdgePredStr]),
    format(string(Code),
'defmodule ~w.~w do
  @moduledoc """
  Kernel-dispatched ~w/5 (auto-recognised transitive_step_parent_distance5
  pattern over ~w/2). Routes calls through
  WamRuntime.GraphKernel.TransitiveStepParentDistance (shortest-positive
  correlated step/parent contract).

  Edge source must be registered via WamRuntime.FactSourceRegistry
  under the indicator "~w" before calling.
  """

  def run(%WamRuntime.WamState{} = state) do
    start_val = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 1))
    unless source_atom?(start_val), do: throw({:fail, state})
    edge_handle = WamRuntime.FactSourceRegistry.lookup!("~w")
    neighbors_fn = fn node ->
      WamRuntime.FactSource.lookup_by_arg1(edge_handle, node, state)
    end
    quads =
      WamRuntime.GraphKernel.TransitiveStepParentDistance.collect_quads(
        neighbors_fn, start_val)
      |> compatible_quads(state)

    if WamRuntime.in_forkable_aggregate_frame?(state) do
      {above, agg_cp, below} = WamRuntime.split_at_aggregate_cp(state)
      contributions =
        case agg_cp.agg_value_reg do
          2 -> Enum.map(quads, fn {t, _s, _p, _d} -> t end)
          3 -> Enum.map(quads, fn {_t, s, _p, _d} -> s end)
          4 -> Enum.map(quads, fn {_t, _s, p, _d} -> p end)
          5 -> Enum.map(quads, fn {_t, _s, _p, d} -> d end)
          _ -> quads
        end
      new_accum = agg_cp.agg_accum ++ contributions
      new_agg_cp = %{agg_cp | agg_accum: new_accum}
      new_state = %{state | choice_points: above ++ [new_agg_cp | below]}
      throw({:fail, new_state})
    else
      stream_quads(state, quads)
    end
  end

  def run(args) when is_list(args) do
    state = %WamRuntime.WamState{code: {}, labels: %{}, pc: 1}
    {state, arg_vars} =
      Enum.with_index(args, 1)
      |> Enum.reduce({state, []}, fn {arg, i}, {s, vars} ->
        case arg do
          {:unbound, _} ->
            v = {:unbound, make_ref()}
            {%{s | regs: Map.put(s.regs, i, v)}, [{i, v} | vars]}
          other ->
            {%{s | regs: Map.put(s.regs, i, other)}, vars}
        end
      end)
    state = %{state | arg_vars: arg_vars, cp: &WamRuntime.terminal_cp/1}
    try do
      case run(state) do
        {:ok, final} -> {:ok, WamRuntime.materialise_args(final)}
        other -> other
      end
    catch
      {:fail, _} -> :fail
      {:return, result} -> result
      error ->
        IO.puts("Predicate ~w CRASHED: #{inspect(error)}")
        :fail
    end
  end

  defp compatible_quads(quads, state) do
    Enum.filter(quads, fn {t, s, p, d} ->
      not is_nil(bind_four_regs(state, t, s, p, d))
    end)
  end

  defp stream_quads(state, []), do: throw({:fail, state})
  defp stream_quads(state, [{target, step, parent, distance} | rest]) do
    case bind_four_regs(state, target, step, parent, distance) do
      nil ->
        stream_quads(state, rest)

      bound when rest == [] ->
        {:ok, bound}

      bound ->
        iter_cp = %{
          pc: fn restored -> stream_quads(restored, rest) end,
          regs: state.regs,
          y_regs: state.y_regs,
          heap: state.heap,
          heap_len: state.heap_len,
          cp: state.cp,
          trail: state.trail,
          trail_len: state.trail_len,
          stack: state.stack
        }

        {:ok, %{bound | choice_points: [iter_cp | bound.choice_points]}}
    end
  end

  defp bind_four_regs(state, target, step, parent, distance) do
    with {:ok, s1} <- bind_one(state, 2, target),
         {:ok, s2} <- bind_one(s1, 3, step),
         {:ok, s3} <- bind_one(s2, 4, parent),
         {:ok, s4} <- bind_one(s3, 5, distance) do
      s4
    else
      _ -> nil
    end
  end

  defp bind_one(state, reg_idx, value) do
    case WamRuntime.get_reg(state, reg_idx) do
      {:unbound, id} ->
        {:ok,
         state
         |> WamRuntime.trail_binding(id)
         |> WamRuntime.put_reg(id, value)}
      ^value -> {:ok, state}
      _ -> :error
    end
  end

  defp source_atom?(value), do: is_binary(value) or is_atom(value)
end
',
    [CamelMod, CamelPred,
     PredStr, EdgePredStr,
     EdgeKey,
     EdgeKey,
     CamelPred]).

%% compile_weighted_shortest_path_dispatch_module(+ModuleName, +Pred, +EdgePred, -Code)
%
%  Dispatch module for the weighted_shortest_path3 pattern (3-ary
%  predicate over a 3-ary weighted_edge/3 source). Routes calls
%  through WamRuntime.GraphKernel.WeightedShortestPath.collect_path_costs.
%  Contract: docs/design/WAM_WEIGHTED_SHORTEST_PATH3_CONTRACT.md.
%
%  TWO enumerated registers per solution: A2 (target), A3 (cost). The
%  wrapper inspects the active aggregate frames :agg_value_reg at
%  runtime to slice the (target, cost) pair:
%    - val_reg == 2 -> push targets
%    - val_reg == 3 -> push costs
%    - otherwise    -> push pair tuples
%
%  Driver-direct call: filters against any bound A2/A3 values via
%  compatible_pairs/2, then stream_pairs/2 (same ordinary multi-result
%  retry as TD3/TPD4). Source is never in the pair list. Invalid
%  reachable edge rows fail the complete call.
compile_weighted_shortest_path_dispatch_module(ModuleName, Pred, EdgePred, Code) :-
    atom_string(ModuleName, ModName),
    camel_case(ModName, CamelMod),
    atom_string(Pred, PredStr),
    camel_case(PredStr, CamelPred),
    atom_string(EdgePred, EdgePredStr),
    format(string(EdgeKey), "~w/3", [EdgePredStr]),
    format(string(Code),
'defmodule ~w.~w do
  @moduledoc """
  Kernel-dispatched ~w/3 (auto-recognised weighted_shortest_path3
  pattern over ~w/3). Routes calls through
  WamRuntime.GraphKernel.WeightedShortestPath (Dijkstra).
  Contract: docs/design/WAM_WEIGHTED_SHORTEST_PATH3_CONTRACT.md.

  Edge source must be registered via WamRuntime.FactSourceRegistry
  under the indicator "~w" before calling. The registered handle
  must support arity 3 and return `[{from, to, weight}, ...]` from
  lookup_by_arg1.

  Emits one float-cost pair per reachable non-Source target.
  Driver-direct retry uses compatible_pairs/stream_pairs like TD3.
  """

  def run(%WamRuntime.WamState{} = state) do
    start_val = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 1))
    unless is_binary(start_val), do: throw({:fail, state})
    edge_handle = WamRuntime.FactSourceRegistry.lookup!("~w")
    weighted_edges_fn = fn node ->
      WamRuntime.FactSource.lookup_by_arg1(edge_handle, node, state)
    end
    case WamRuntime.GraphKernel.WeightedShortestPath.collect_path_costs(
           weighted_edges_fn, start_val) do
      :invalid -> throw({:fail, state})
      pairs0 ->
        pairs = pairs0 |> compatible_pairs(state)
        if WamRuntime.in_forkable_aggregate_frame?(state) do
          {above, agg_cp, below} = WamRuntime.split_at_aggregate_cp(state)
          contributions =
            case agg_cp.agg_value_reg do
              2 -> Enum.map(pairs, fn {t, _w} -> t end)
              3 -> Enum.map(pairs, fn {_t, w} -> w end)
              _ -> pairs
            end
          new_accum = agg_cp.agg_accum ++ contributions
          new_agg_cp = %{agg_cp | agg_accum: new_accum}
          new_state = %{state | choice_points: above ++ [new_agg_cp | below]}
          throw({:fail, new_state})
        else
          stream_pairs(state, pairs)
        end
    end
  end

  def run(args) when is_list(args) do
    state = %WamRuntime.WamState{code: {}, labels: %{}, pc: 1}
    {state, arg_vars} =
      Enum.with_index(args, 1)
      |> Enum.reduce({state, []}, fn {arg, i}, {s, vars} ->
        case arg do
          {:unbound, _} ->
            v = {:unbound, make_ref()}
            {%{s | regs: Map.put(s.regs, i, v)}, [{i, v} | vars]}
          other ->
            {%{s | regs: Map.put(s.regs, i, other)}, vars}
        end
      end)
    state = %{state | arg_vars: arg_vars, cp: &WamRuntime.terminal_cp/1}
    try do
      case run(state) do
        {:ok, final} -> {:ok, WamRuntime.materialise_args(final)}
        other -> other
      end
    catch
      {:fail, _} -> :fail
      {:return, result} -> result
      error ->
        IO.puts("Predicate ~w CRASHED: #{inspect(error)}")
        :fail
    end
  end

  defp compatible_pairs(pairs, state) do
    Enum.filter(pairs, fn {candidate_target, candidate_cost} ->
      not is_nil(bind_two_regs(state, candidate_target, candidate_cost))
    end)
  end

  defp stream_pairs(state, []), do: throw({:fail, state})
  defp stream_pairs(state, [{target, cost} | rest]) do
    case bind_two_regs(state, target, cost) do
      nil ->
        stream_pairs(state, rest)

      bound when rest == [] ->
        {:ok, bound}

      bound ->
        iter_cp = %{
          pc: fn restored -> stream_pairs(restored, rest) end,
          regs: state.regs,
          y_regs: state.y_regs,
          heap: state.heap,
          heap_len: state.heap_len,
          cp: state.cp,
          trail: state.trail,
          trail_len: state.trail_len,
          stack: state.stack
        }

        {:ok, %{bound | choice_points: [iter_cp | bound.choice_points]}}
    end
  end

  defp bind_two_regs(state, target, cost) do
    with {:ok, s1} <- bind_one(state, 2, target),
         {:ok, s2} <- bind_one(s1, 3, cost) do
      s2
    else
      _ -> nil
    end
  end

  defp bind_one(state, reg_idx, value) do
    case WamRuntime.get_reg_raw(state, reg_idx) do
      {:unbound, id} ->
        {:ok,
         state
         |> WamRuntime.trail_binding(id)
         |> WamRuntime.put_reg(id, value)}
      ^value -> {:ok, state}
      _ -> :error
    end
  end
end
',
    [CamelMod, CamelPred,
     PredStr, EdgePredStr,
     EdgeKey,
     EdgeKey,
     CamelPred]).

%% compile_astar_shortest_path_dispatch_module(+ModuleName, +Pred, +EdgePred, +DirectPred, +Dim, -Code)
%
%  Dispatch module for the astar_shortest_path4 pattern. Routes
%  calls through WamRuntime.GraphKernel.AstarShortestPath. Reads
%  TWO FactSources at runtime (weighted_edge + direct_dist edges)
%  via the registry, plus three argument registers:
%    - A1: start (must be bound to an atom term)
%    - A2: target (must be bound to an atom term)
%    - A3: dim (must be a strictly positive integer)
%    - A4: cost (free or bound to an exactly matching float)
%
%  The kernel returns at most one solution and the wrapper binds A4.
%  Aggregate-frame routing and direct-call lifecycle remain unchanged.
compile_astar_shortest_path_dispatch_module(ModuleName, Pred, EdgePred, DirectPred, _Dim, Code) :-
    atom_string(ModuleName, ModName),
    camel_case(ModName, CamelMod),
    atom_string(Pred, PredStr),
    camel_case(PredStr, CamelPred),
    atom_string(EdgePred, EdgePredStr),
    atom_string(DirectPred, DirectPredStr),
    format(string(EdgeKey), "~w/3", [EdgePredStr]),
    format(string(DirectKey), "~w/3", [DirectPredStr]),
    format(string(Code),
'defmodule ~w.~w do
  @moduledoc """
  Kernel-dispatched ~w/4 (auto-recognised astar_shortest_path4 pattern
  over ~w/3 with ~w/3 as the heuristic source). Routes calls through
  WamRuntime.GraphKernel.AstarShortestPath.

  Both edge sources must be registered via WamRuntime.FactSourceRegistry:
    - "~w" — forward weighted edges
    - "~w" — direct heuristic distances (may be the same indicator
      if no separate direct_dist_pred was configured at compile time)
  """

  def run(%WamRuntime.WamState{} = state) do
    start_val = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 1))
    target_val = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 2))
    dim_val = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 3))
    cost_val = WamRuntime.deref_var(state, WamRuntime.get_reg(state, 4))

    unless valid_node?(start_val) and valid_node?(target_val) and
           is_integer(dim_val) and dim_val > 0 and valid_cost_arg?(cost_val),
      do: throw({:fail, state})

    weighted_handle = WamRuntime.FactSourceRegistry.lookup!("~w")
    direct_handle = WamRuntime.FactSourceRegistry.lookup!("~w")
    weighted_fn = fn node ->
      WamRuntime.FactSource.lookup_by_arg1(weighted_handle, node, state)
    end
    direct_fn = fn node ->
      WamRuntime.FactSource.lookup_by_arg1(direct_handle, node, state)
    end

    pairs =
      WamRuntime.GraphKernel.AstarShortestPath.collect_path_costs(
        weighted_fn, direct_fn, start_val, target_val, dim_val)

    # Surface only the bound target and enforce Prologs typed float
    # unification before either ordinary or aggregate-frame routing.
    pairs = Enum.filter(pairs, fn {n, cost} ->
      n == target_val and cost_compatible?(cost_val, cost)
    end)

    if WamRuntime.in_forkable_aggregate_frame?(state) do
      {above, agg_cp, below} = WamRuntime.split_at_aggregate_cp(state)
      contributions =
        case agg_cp.agg_value_reg do
          2 -> Enum.map(pairs, fn {t, _w} -> t end)
          4 -> Enum.map(pairs, fn {_t, w} -> w end)
          _ -> pairs
        end
      new_accum = agg_cp.agg_accum ++ contributions
      new_agg_cp = %{agg_cp | agg_accum: new_accum}
      new_state = %{state | choice_points: above ++ [new_agg_cp | below]}
      throw({:fail, new_state})
    else
      case pairs do
        [{_first_target, first_cost} | _] ->
          case bind_cost(state, first_cost) do
            nil -> throw({:fail, state})
            bound -> {:ok, bound}
          end
        [] -> throw({:fail, state})
      end
    end
  end

  def run(args) when is_list(args) do
    state = %WamRuntime.WamState{code: {}, labels: %{}, pc: 1}
    {state, arg_vars} =
      Enum.with_index(args, 1)
      |> Enum.reduce({state, []}, fn {arg, i}, {s, vars} ->
        case arg do
          {:unbound, _} ->
            v = {:unbound, make_ref()}
            {%{s | regs: Map.put(s.regs, i, v)}, [{i, v} | vars]}
          other ->
            {%{s | regs: Map.put(s.regs, i, other)}, vars}
        end
      end)
    state = %{state | arg_vars: arg_vars, cp: &WamRuntime.terminal_cp/1}
    try do
      case run(state) do
        {:ok, final} -> {:ok, WamRuntime.materialise_args(final)}
        other -> other
      end
    catch
      {:fail, _} -> :fail
      {:return, result} -> result
      error ->
        IO.puts("Predicate ~w CRASHED: #{inspect(error)}")
        :fail
    end
  end

  defp bind_cost(state, first_cost) do
    case bind_one(state, 4, first_cost) do
      {:ok, s} -> s
      _ -> nil
    end
  end

  defp valid_node?(value),
    do: is_binary(value) or (is_atom(value) and not is_nil(value))

  defp valid_cost_arg?({:unbound, _}), do: true
  defp valid_cost_arg?(value), do: is_float(value)

  defp cost_compatible?({:unbound, _}, _candidate), do: true
  defp cost_compatible?(bound, candidate), do: bound === candidate

  defp bind_one(state, reg_idx, value) do
    case WamRuntime.get_reg_raw(state, reg_idx) do
      {:unbound, id} ->
        {:ok,
         state
         |> WamRuntime.trail_binding(id)
         |> WamRuntime.put_reg(id, value)}
      ^value -> {:ok, state}
      _ -> :error
    end
  end
end
',
    [CamelMod, CamelPred,
     PredStr, EdgePredStr, DirectPredStr,
     EdgeKey,
     DirectKey,
     EdgeKey,
     DirectKey,
     CamelPred]).

atom_interning_cleanup(Options) :-
    (   option(intern_atoms(true), Options)
    ->  retractall(wam_elixir_lowered_emitter:intern_atoms_enabled)
    ;   true
    ).

elixir_interpreter_wam_code(WamText, wam_text, WamText) :- !.
elixir_interpreter_wam_code(WamText, wam_items_bridge, Items) :-
    wam_text_to_items(WamText, Items).


do_write_wam_elixir_project(Predicates, Options, ProjectDir,
                             Mode, IrMode, ModuleName, LibDir) :-
    % PR #4: resolve ISO config + warn on multi-module bare overrides
    % BEFORE per-predicate compilation, then thread the per-PI
    % rewrite into the predicate emit loop below.
    iso_errors_resolve_options(Options, IsoConfig),
    iso_errors_warn_multi_module(IsoConfig, Predicates),
    % Generate runtime module
    compile_wam_runtime_to_elixir(Options, RuntimeCode),
    directory_file_path(LibDir, 'wam_runtime.ex', RuntimePath),
    open(RuntimePath, write, RS),
    write(RS, RuntimeCode),
    close(RS),
    % Generate dispatcher for lowered mode
    (   Mode == lowered
    ->  generate_elixir_dispatcher(Predicates, Options, DispatcherCode),
        directory_file_path(LibDir, 'wam_dispatcher.ex', DispatcherPath),
        open(DispatcherPath, write, DS),
        write(DS, DispatcherCode),
        close(DS)
    ;   true
    ),
    % Generate predicate modules. When kernel_dispatch(true) is set,
    % run the shared recursive-kernel detector (target-neutral; same
    % module Rust uses) on each predicate. If a kernel kind is
    % detected, emit a kernel-dispatch module instead of the WAM
    % lower chain. Today supports transitive_closure2 and
    % category_ancestor; adding more kernel kinds is just an Elixir-
    % runtime port + an emit_kernel_dispatch_module clause.
    forall(
        member(Pred/Arity-WamCode, Predicates),
        (   % PR #4: rewrite default-form ISO-relevant builtin keys
            % per the predicate's mode (looked up in IsoConfig).
            % No-op when tables are empty OR predicate is lax-mode
            % with empty lax table (the common case).
            iso_errors_rewrite_text(IsoConfig, Pred/Arity,
                                    WamCode, IsoWamCode),
            % Elixir has no try/retry/trust: multi-clause switch keys
            % fall through to the try_me_else chain instead.
            wam_target:wam_drop_switch_dispatch(IsoWamCode, ChainWamCode),
            (   (   option(kernel_dispatch(true), Options),
                    Mode == lowered,
                    detect_kernel_for_predicate(Pred, Arity, Kernel)
                ->  emit_kernel_dispatch_module(ModuleName, Pred, Arity,
                                                Kernel, PredCode)
                ;   (   Mode == lowered
                    ->  lower_predicate_to_elixir(Pred/Arity,
                            ChainWamCode, Options, PredCode)
                    ;   % lower_predicate_to_elixir/4 does this itself
                        elixir_scope_cuts(Pred/Arity, ChainWamCode, Options, RewrittenWamCode),
                        elixir_interpreter_wam_code(RewrittenWamCode, IrMode,
                            InterpreterWamCode),
                        compile_wam_predicate_to_elixir(Pred/Arity,
                            InterpreterWamCode, Options, PredCode)
                    )
                )
            ),
            atom_string(Pred, PredStr),
            format(atom(PredFile), '~w.ex', [PredStr]),
            directory_file_path(LibDir, PredFile, PredPath),
            open(PredPath, write, PS),
            write(PS, PredCode),
            close(PS)
        )
    ),
    % Generate mix.exs
    format(string(MixCode),
'defmodule ~w.MixProject do
  use Mix.Project

  def project do
    [
      app: :~w,
      version: "0.1.0",
      elixir: "~~> 1.14",
      deps: []
    ]
  end
end', [ModuleName, ModuleName]),
    directory_file_path(ProjectDir, 'mix.exs', MixPath),
    open(MixPath, write, MS),
    write(MS, MixCode),
    close(MS).

generate_elixir_dispatcher(Predicates, Options, Code) :-
    option(module_name(ModName), Options, 'WamPredLow'),
    camel_case(ModName, CamelMod),
    findall(Case,
        (   member(Pred/Arity-_, Predicates),
            atom_string(Pred, PredStr),
            camel_case(PredStr, CamelPred),
            format(string(Case), '  def call("~w/~w", state), do: ~w.~w.run(state)', [PredStr, Arity, CamelMod, CamelPred])
        ),
        Cases
    ),
    atomic_list_concat(Cases, '\n', CasesStr),
    format(string(Code),
'defmodule WamDispatcher do
  @moduledoc "Global dispatcher for dynamic WAM calls"

~w
  # Fallback: meta-calls (e.g. \\+ Goal) may target builtins whose
  # module the compiler didn\'t register. Try the builtin table before
  # declaring the predicate undefined. Lowered code goes on with state.cp
  # after the builtin, the interpreter with the state that comes back.
  def call(pred, %{code: {}} = state), do: WamRuntime.run_builtin_goal(state, pred)

  def call(pred, state) do
    arity = WamRuntime.parse_functor_arity(pred)
    case WamRuntime.execute_builtin(state, pred, arity) do
      :fail -> :fail
      new_state when is_map(new_state) -> {:ok, new_state}
      _ -> throw({:undefined_predicate, pred})
    end
  end
end', [CasesStr]).

% ============================================================================
% ISO error configuration (PR #3 — plumbing)
% ============================================================================
%
% Per-predicate ISO-error dispatch. See:
%   docs/design/WAM_ELIXIR_PARITY_PHILOSOPHY.md
%   docs/design/WAM_ELIXIR_GAPS_SPECIFICATION.md
%
% Mirrors C++ commit f7d2c932 (feat(wam-cpp): ISO-errors plumbing).
%
% This PR ships the API but does NOT wire iso_errors_rewrite/4 into
% the actual compilation flow. Two reasons:
%   1. Key tables iso_errors_default_to_iso/2 and
%      iso_errors_default_to_lax/2 are empty — every default key
%      passes through unchanged, so wiring would be a no-op walk.
%   2. The Elixir lowered emitter parses WAM text line-by-line
%      (no items-list intermediate). Wiring the rewrite cleanly
%      requires either a small refactor to add an items pre-pass,
%      or a brittle text-level token-replacement. Both are deferred
%      to PR #4 where the first table entry makes the wiring earn
%      its complexity.
%
% PR #3 ships: API + audit predicate + runtime helpers, all as
% standalone exports. Behaviour is identical to pre-PR-#3.

%% Multifile dispatch tables -- assert into the shared iso_errors
%% module so the shared mode/audit helpers see our entries.  Each
%% (DefaultKey -> IsoKey or LaxKey) entry needs a matching runtime
%% builtin branch; adding an entry without a runtime branch silently
%% rewrites default calls to dead keys.
iso_errors:iso_errors_default_to_iso("is/2", "is_iso/2").
iso_errors:iso_errors_default_to_lax("is/2", "is_lax/2").

iso_errors:iso_errors_default_to_iso(">/2",   ">_iso/2").
iso_errors:iso_errors_default_to_lax(">/2",   ">_lax/2").
iso_errors:iso_errors_default_to_iso("</2",   "<_iso/2").
iso_errors:iso_errors_default_to_lax("</2",   "<_lax/2").
iso_errors:iso_errors_default_to_iso(">=/2",  ">=_iso/2").
iso_errors:iso_errors_default_to_lax(">=/2",  ">=_lax/2").
iso_errors:iso_errors_default_to_iso("=</2",  "=<_iso/2").
iso_errors:iso_errors_default_to_lax("=</2",  "=<_lax/2").
iso_errors:iso_errors_default_to_iso("=:=/2", "=:=_iso/2").
iso_errors:iso_errors_default_to_lax("=:=/2", "=:=_lax/2").
iso_errors:iso_errors_default_to_iso("=\\=/2", "=\\=_iso/2").
iso_errors:iso_errors_default_to_lax("=\\=/2", "=\\=_lax/2").
iso_errors:iso_errors_default_to_iso("succ/2", "succ_iso/2").
iso_errors:iso_errors_default_to_lax("succ/2", "succ_lax/2").

%% wam_elixir_iso_audit(+Predicates, +Options, -Audit)
%  Read-only inspection of how each predicate's builtin_call sites
%  would resolve under the given options. Returns a list of
%  audit(PI, Mode, Sites). Each Site is:
%    site(PC, OrigKey, ResolvedKey, Source, WouldChangeOnFlip)
%  Source is one of: default, explicit_iso, explicit_lax.
%
%  Predicates may arrive as bare PIs (Pred/Arity) or as the
%  Pred/Arity-WamCode pairs that write_wam_elixir_project/3 uses.
%  Both shapes are supported.
wam_elixir_iso_audit(Predicates, Options, Audit) :-
    iso_errors_resolve_options(Options, Config),
    findall(audit(PI, Mode, Sites), (
        member(P, Predicates),
        iso_errors_audit_normalise_pi(P, PI),
        iso_errors_mode_for(Config, PI, Mode),
        iso_errors_audit_predicate(PI, Mode, Sites)
    ), Audit).

iso_errors_audit_predicate(PI, Mode, Sites) :-
    (   catch(
            ( wam_target:compile_predicate_to_wam(PI, [], WamText),
              iso_errors_audit_parse_lines(WamText, Items)
            ),
            _, fail)
    ->  iso_errors_audit_walk(Items, 0, Mode, [], SitesRev),
        reverse(SitesRev, Sites)
    ;   Sites = []
    ).

% Light-weight WAM-text parser for the audit. Only recognises the
% builtin_call shape that the audit cares about — everything else
% becomes an opaque `other` item that the walker advances past.
% Elixir-specific: the audit_classify_line has a 3-element pattern
% (the third slot is the arity string).  The shared audit walker
% normalises this away.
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
iso_errors_audit_classify_line([Tok], Item) :-
    string_concat(_, ":", Tok), !,   % label line, e.g. "foo/2:"
    Item = label.
iso_errors_audit_classify_line(["builtin_call", KeyComma, _ArityStr], Item) :- !,
    string_concat(Key, ",", KeyComma),
    Item = builtin_call(Key, 0).
iso_errors_audit_classify_line(["builtin_call", Key, _ArityStr], Item) :- !,
    Item = builtin_call(Key, 0).
iso_errors_audit_classify_line(_, other).

%% iso_errors_rewrite_text(+Config, +PI, +WamText, -RewrittenText)
%  Token-aware text-level rewrite of WAM text for one predicate.
%  This is the wiring deferred in PR #3: with PR #4's first table
%  entry (is/2 -> is_iso/2 / is_lax/2), the rewrite becomes
%  meaningful and needs to slot into the compilation flow before
%  the lowered emitter sees the WAM text.
%
%  Why text-level rather than items-level: Elixir's lowered emitter
%  parses WAM text line-by-line internally. Adding an items
%  intermediate would require a refactor of the emitter (its own
%  design decision tracked in WAM_ITEMS_API_SPECIFICATION.md). A
%  bounded text-level pass keeps PR #4 small while still giving
%  the rewrite the four shapes from PHILOSOPHY §4 (builtin_call,
%  put_structure, call, execute).
%
%  When more ISO builtins land (PR #5), this same predicate handles
%  them — entries in the iso_errors_default_to_iso/lax tables are
%  the only thing that needs to change.
iso_errors_rewrite_text(Config, PI, WamText, RewrittenText) :-
    iso_errors_mode_for(Config, PI, Mode),
    (   Mode == false,
        \+ iso_errors_has_lax_entries
    ->  % Default-mode and lax table is empty -> no-op fast path.
        % Avoids splitting + rejoining the text for the common case.
        RewrittenText = WamText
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

% Replace the FIRST occurrence of Key in Line with NewKey. Both are
% string. Simple substring replacement — Key is a "name/arity"
% token surrounded by space or comma in the WAM line, so collisions
% with other content are essentially impossible at this layer.
iso_errors_splice_line(Line, Key, NewKey, OutLine) :-
    sub_string(Line, Before, KLen, _After, Key),
    string_length(Key, KLen),
    sub_string(Line, 0, Before, _, Pre),
    PostStart is Before + KLen,
    sub_string(Line, PostStart, _, 0, Post),
    string_concat(Pre, NewKey, T1),
    string_concat(T1, Post, OutLine),
    !.

%% wam_elixir_iso_audit_report(+Audit)
%  Human-readable pretty-print of an audit result.
wam_elixir_iso_audit_report([]).
wam_elixir_iso_audit_report([audit(PI, Mode, Sites)|Rest]) :-
    format('~w [~w]~n', [PI, Mode]),
    (   Sites == []
    ->  format('  (no builtin_call sites)~n', [])
    ;   forall(member(site(PC, Orig, Res, Src, Flip), Sites),
               format('  pc=~w  ~w -> ~w  (~w)  flip-changes=~w~n',
                      [PC, Orig, Res, Src, Flip]))
    ),
    wam_elixir_iso_audit_report(Rest).
