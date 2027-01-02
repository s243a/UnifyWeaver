:- encoding(utf8).
% SPDX-License-Identifier: MIT OR Apache-2.0
% Copyright (c) 2025 John William Creighton (@s243a)
%
% fsharp_wam_bindings.pl - WAM-specific F# bindings for UnifyWeaver
%
% Provides the register-level and state-management bindings used by the
% WAM-to-F# transpilation target. The F# design mirrors the Haskell WAM
% target closely:
%
%   - `Value` discriminated union (DU) replaces Haskell's `data Value`
%   - `WamState` record with Map.t fields replaces Haskell's WamState
%   - `WamContext` (read-only) carries code array, labels, FFI facts
%   - Immutable F# `Map<'K,'V>` (FSharp.Collections.Map) gives O(1)
%     structural-sharing snapshots for choice points — the same key
%     insight that brought the Haskell target from ~4700ms to 75ms.
%     See docs/design/WAM_PERF_OPTIMIZATION_LOG.md for the full timeline.
%
% Key differences from the Haskell target:
%   - F# uses a `Value array` (600, longer for a very large clause) for
%     registers — O(1) access with Array.copy snapshots for choice points
%     (matches Go's [512]Value)
%   - Choice points use `{ ... with field = v }` record update syntax
%   - Pattern matching is `match x with | Pat -> ...` not `case x of`
%   - Immutability is the default — no need for Bang patterns / UNPACK
%   - `option<'T>` replaces `Maybe a`; `Some`/`None` replace `Just`/`Nothing`
%   - The run loop uses tail-recursive style without GHC-specific pragmas
%
% Performance notes (inherited from Haskell/Rust opt log):
%   1. Pre-resolve Call labels to direct PC ints at load time
%   2. Cache trail/heap lengths as counters in WamState (don't use List.length)
%   3. Split WamState (hot, per-step) from WamContext (cold, read-only)
%   4. Skip WAM-compilation of FFI-owned fact predicates entirely
%   5. Intern atoms as ints at the FFI boundary (eliminates Map<string,_>
%      hashing inside the kernel's recursive hot loop)
%
% See: docs/design/WAM_PERF_OPTIMIZATION_LOG.md
%      docs/vision/HASKELL_TARGET_ROADMAP.md   (closest analog)

:- module(fsharp_wam_bindings, [
    init_fsharp_wam_bindings/0,
    fsharp_wam_value_type/0,          % Emit the Value DU
    fsharp_wam_state_type/0,          % Emit WamState record
    fsharp_wam_context_type/0,        % Emit WamContext record
    fsharp_wam_choicepoint_type/0,    % Emit ChoicePoint record
    fsharp_wam_helpers/0,             % Emit derefVar, getReg, putReg, evalArith
    fsharp_wam_type_header/1,         % -Code: full type + helper preamble
    fsharp_wam_register_number/2,     % +RegName, -Int
    fsharp_wam_reg_default/2,         % +Type, -FSharpExpr
    fsharp_wam_result_wrap/2,         % +Type, -FSharpExpr  (wraps `rv`)
    fsharp_wam_result_wrap_rv/3       % +Type, +Index, -FSharpExpr (wraps `rv_I`)
]).

:- use_module('../core/binding_registry').

%% init_fsharp_wam_bindings
init_fsharp_wam_bindings.

%% fsharp_wam_register_number(+RegName, -Int) is det.
%  The number of a register in the generated code, of its own for each name:
%  A1-A99 → 1-99, X1-X99 → 101-199, Y1-Y383 → 201-583, _XT0-_XT15 → 584-599, and
%  from 600 up the rest of each bank in turns. The runtime side is next to getReg,
%  with isYRegister. Throws for a name that is not one of these, such as X0, and
%  for a number that the runtime has no room for (RegisterLimit).
%
%  `_XT<N>` holds a compound argument while the template of an aggregate is put
%  together. Like an X register it keeps its value when the structure for it is
%  put there (clearPutTarget).
fsharp_wam_register_number(Reg, Int) :-
    (   atom_string(RegA, Reg),
        fsharp_wam_register_bank(Prefix, First, Base, Size, Turn),
        atom_concat(Prefix, NumA, RegA),
        atom_number(NumA, Num), integer(Num), Num >= First,
        atom_number(Canonical, Num), Canonical == NumA
    ->  (   Num < Size
        ->  Int is Base + Num
        ;   Int is 600 + 4 * (Num - Size) + Turn
        )
    ;   throw(error(domain_error(wam_register, Reg), _))
    ),
    (   Int < 1048576
    ->  true
    ;   throw(error(representation_error(wam_registers), context(_, Reg)))
    ).

% fsharp_wam_register_bank(?Prefix, ?First, ?Base, ?Size, ?Turn)
fsharp_wam_register_bank('A',   1,   0, 100, 0).
fsharp_wam_register_bank('X',   1, 100, 100, 1).
fsharp_wam_register_bank('Y',   1, 200, 384, 2).
fsharp_wam_register_bank('_XT', 0, 584,  16, 3).

% ============================================================================
% Value discriminated union — mirrors Haskell `data Value`
% ============================================================================
%
% F# DUs are structurally equivalent to Haskell ADTs.
% Map<int,Value> replaces Data.IntMap for registers/bindings.
% Key insight: Map<int,Value> is immutable and persistent — saving a choice
% point snapshot is O(1) (pointer copy of the root), just like Haskell's
% Data.Map.  Backtracking = swap the reference back.

fsharp_wam_value_type :-
    writeln(
"/// Discriminated union for runtime Prolog values.
///
/// F# auto-generates structural equality and structural comparison for
/// DUs, so we deliberately do NOT use [<CustomEquality; CustomComparison>]
/// here.  An earlier version did, with `Equals(obj) = match ... -> this = other`
/// and `IComparable.CompareTo = compare this other` overrides — both
/// recurse through the very operator they''re trying to define, which
/// would stack-overflow if ever exercised on the hot path.  The runtime
/// hot path matches Value variants pattern-by-pattern anyway, so the
/// override was unreachable; removing it is a pure cleanup.
///
/// For Prolog-standard term order (Var < Number < Atom < Compound) — as
/// required by compare/3, @</2 and friends, sort/2, msort/2 — call the
/// runtime helper compareTerms (defined below) directly.  F#''s default
/// structural comparison is NOT Prolog-standard order: it follows the
/// DU constructor declaration order (Atom < Integer < Float < VList < ...).
type Value =
    | Atom    of string
    | Integer of int
    | Float   of float
    | VList   of Value list
    | Str     of string * Value list   // functor name, args
    | Unbound of int                   // variable id
    | Ref     of int                   // heap reference
    | VSet    of Set<string>           // visited-set: Set of atom strings
                                        // (F# atoms are string-based; Haskell
                                        //  uses IS.IntSet of interned int IDs)").

% ============================================================================
% TrailEntry — mirrors Haskell `data TrailEntry`
% ============================================================================

fsharp_wam_trail_entry_type :-
    writeln(
"type TrailEntry = { TrailVarId: int; TrailOldVal: Value option }").

% ============================================================================
% MergeStrategy + AggregateFrame — mirrors Haskell `MergeStrategy` + `AggFrame`
% ============================================================================
%
% AggMergeStrategy classifies an aggregate's combine semantics so the WAM
% runtime can decide whether to evaluate branches in parallel (forkable
% strategies: sum/count/bag/set/findall) or fall back to sequential
% choice-point backtracking (everything else).  Computed at BeginAggregate
% time from the aggType string via inferMergeStrategy (defined in
% WamRuntime).

fsharp_wam_agg_frame_type :-
    writeln(
"type MergeStrategy =
    | MergeSum
    | MergeCount
    | MergeBag
    | MergeSet
    | MergeFindall
    | MergeSequential   // not forkable: fall back to sequential backtrack

type AggFrame =
    { AggType:           string
      AggValReg:         int
      AggResReg:         int
      AggReturnPC:       int
      AggOuterAccum:     Value list
      AggMergeStrategy:  MergeStrategy }").

% ============================================================================
% BuiltinState — mirrors Haskell `BuiltinState`
% ============================================================================

fsharp_wam_builtin_state_type :-
    writeln(
"type BuiltinState =
    | FactRetry      of varId: int * remaining: string list * retPC: int
    | HopsRetry      of varId: int * remaining: int list   * retPC: int
    | FFIStreamRetry of outRegs: int list * outVars: int list * remaining: Value list list * retPC: int * returnCP: int * returnCutBar: int * returnB0Stack: int list
    /// select/3 enumeration choice point.  Each remaining candidate is
    /// a pair (selected, rest_items): on backtrack the runtime restores
    /// the CP snapshot, unifies elemReg with `selected`, and binds
    /// outReg to VList rest_items.  Mirrors the Go target's
    /// SelectResults field (templates/targets/go_wam/state.go.mustache).
    | SelectRetry    of elemReg: int * outReg: int * remaining: (Value * Value list) list * retPC: int
    /// member/2 backtracking choice point.  `remaining` is the unflattened
    /// list-tail still to be tried after the current success; on backtrack
    /// the runtime restores the CP snapshot and walks `remaining` looking
    /// for the next unifiable element.  Needed because the parser uses
    /// `member(op(Name, P, T), OpTable), is_op_type(T), !` and depends on
    /// backtracking into member when the type guard fails.
    | MemberRetry    of elemReg: int * remaining: Value list * retPC: int
    /// T9 fact-table enumeration choice point.  `args` are the query argument
    /// values (deref''d at call time); `remaining` are the candidate rows still
    /// to try, each a `VList` of column values.  On backtrack the runtime
    /// restores the CP snapshot and unifies every column of the next matching
    /// row against `args`, leaving a fresh FactTableRetry CP if more remain.
    | FactTableRetry of args: Value list * remaining: Value list * retPC: int").

% ============================================================================
% EnvFrame — mirrors Haskell `EnvFrame`
% ============================================================================

fsharp_wam_env_frame_type :-
    writeln(
"type EnvFrame = { EfSavedCP: int; EfYRegs: Map<int, Value>; EfSavedCutBar: int }

/// Exception carrier for Prolog throw/1.  The thrown term is
/// deep-dereferenced before being raised so the catcher sees the
/// value the thrower intended, not bindings that may have changed
/// during unwind.  Uncaught throws propagate to the top-level entry
/// point (dispatchCall / runPredicate).
exception WamException of Value").

% ============================================================================
% ChoicePoint — mirrors Haskell `ChoicePoint`
%
% Key: cpBindings is a Map<int,Value> snapshot — O(1) to save/restore
% because F# maps are persistent immutable trees (structural sharing).
% ============================================================================

fsharp_wam_choicepoint_type :-
    writeln(
"/// Register array size — matches Go's [512]Value + padding for X/Y regs. A
/// clause that needs more gets a longer array (regsWithRoom). Divisible by 4.
[<Literal>]
let MaxRegs = 600

/// No register has this number or a higher one. The compiler refuses a clause
/// that needs one, and the runtime a goal with that many arguments.
[<Literal>]
let RegisterLimit = 1048576

type ChoicePoint =
    { CpNextPC   : int
      CpRegs     : Value array        // O(1) snapshot via Array.copy
      CpStack    : EnvFrame list
      CpCP       : int
      CpTrailLen : int
      CpHeapLen  : int
      CpBindings : Map<int, Value>   // O(1) snapshot — immutable tree
      CpCutBar   : int
      // The B0 stack at CP creation time (issue #2400 fu).
      // Call/CallResolved push onto WsB0Stack; Proceed pops.  Backtracking
      // into this CP has to drop the pushes of calls that failed since, and
      // bring back what a Proceed popped since, when the CP belongs to a call
      // that has returned.  A depth would do for the first only.
      CpB0Stack  : int list
      // The goals of catch/3 that were running (WsCatchers).
      CpCatchers : CatcherFrame list
      // On the choice point of an if-then-else: how many choice points a
      // `cut Yn` keeps, by the number of Yn (GetLevel, CutLevel).
      CpLevels   : (int * int) list
      CpAggFrame : AggFrame option
      CpBuiltin  : BuiltinState option }").

% ============================================================================
% WamState — hot, per-step mutable state (F# record, updated with `{ s with ... }`)
%
% Performance notes:
%   - wsTrailLen / wsHeapLen / wsCPsLen are explicit counters; never call
%     List.length in the hot loop (lists don't cache length)
%   - wsVarCounter is bumped on PutVariable to avoid rehashing
%   - wsAggAccum accumulates values for aggregate/3
% ============================================================================

fsharp_wam_state_type :-
    writeln(
"and WamState =
    { WsPC        : int
      WsRegs      : Value array          // A/X/Y registers — O(1) array access
      WsStack     : EnvFrame list        // environment frames
      WsHeap      : Value list           // term construction
      WsHeapLen   : int                  // cached List.length WsHeap
      WsTrail     : TrailEntry list      // binding history
      WsTrailLen  : int                  // cached List.length WsTrail
      WsCP        : int                  // continuation pointer
      WsCPs       : ChoicePoint list     // choice point stack
      WsCPsLen    : int                  // cached List.length WsCPs
      WsBindings  : Map<int, Value>      // variable bindings (O(1) snapshot)
      WsCutBar    : int                  // cut barrier depth
      WsVarCounter: int                  // fresh variable id counter
      WsBuilder   : BuilderState option  // PutStructure / PutList accumulator
      // Stack of outer build / read contexts saved when a GetStructure
      // or GetList nests into the active context (e.g. `[op(:-,1200,xfx)|T]`
      // needs the outer BuildList active while the inner BuildStruct
      // fills, then restores on inner materialization).  Both R
      // (templates/targets/r_wam/runtime.R.mustache build_stack) and
      // Python (src/unifyweaver/targets/wam_python_runtime/WamRuntime.py
      // write_stack/read_stack) maintain the same stack discipline.
      WsBuilderStack : BuilderState list
      WsAggAccum  : Value list           // aggregate accumulator
      // Cut-barrier (B0) stack — pushed by Call/CallResolved before
      // jumping into a callee and popped by Proceed on return.
      // Execute/ExecutePc (tail call) updates WsCutBar in place but
      // does NOT push or pop — the caller's frame is gone, so the
      // stack depth must remain matched with Call/Proceed pairs
      // only.  Standard-WAM B0 protocol: each Call saves the
      // caller's cut barrier here and sets WsCutBar = WsCPsLen
      // (the count BEFORE the callee's leading TryMeElse pushes
      // CP_self).  Without this, a `:- ..., !.` in the callee
      // never drops the predicate's own retry CP because the
      // barrier was set AFTER TryMeElse already incremented
      // WsCPsLen — see issue #2400 follow-up.
      WsB0Stack   : int list
      // The goals that are terms (catch/3, call/N) and are running, innermost
      // first (callGoal).  A goal that has returned is not in it, but comes
      // back with a choice point that it left.
      WsCatchers  : CatcherFrame list
    }

/// A goal that is a term and is running: that of a catch/3 or its recovery, or
/// one of call/N or another meta-call.
and CatcherFrame =
    { /// The catcher and the recovery.  None for a goal that is not one of a
      /// catch/3, which catches nothing.
      CfCatcher : (Value * Value) option
      /// The state to go on in when the goal returns: that of the call, but
      /// with the PC and the rest as they are after it.  A throw goes back to
      /// it too.  Its registers are its own, because putReg writes in place.
      CfReturn  : WamState
      /// What is left to run before the goal returns.
      CfSteps   : GoalStep list }

and GoalStep =
    /// Call a term.  A cut in it is local to it.
    | CallTerm of goal: Value
    /// Run a term that bodyOf gave.  A cut in it keeps `keep` choice points.
    | RunBody  of body: Value * keep: int
    /// Keep `keep` choice points: a cut, or the commit of an if-then-else.
    | CutTo    of keep: int

and BuilderState =
    | BuildStruct of fn: string * reg: int * arity: int * args: Value list
    | BuildList   of reg: int * items: Value list
    | ReadArgs    of items: Value list").

% ============================================================================
% WamContext — cold, read-only context threaded through the run loop
%
% Split from WamState so that the hot-path record updates don't copy the
% large code array or label map on every step — same lesson as the Haskell
% Phase-B hot/cold split (commit ab829695 in the perf log).
% ============================================================================

fsharp_wam_context_type :-
    writeln(
"/// Abstraction over fact-source access patterns.  Implementations:
///   - EagerLookupSource: wraps a pre-loaded Map<int, int list> (Phase 1 eager).
///   - LmdbCursorLookup: reads LMDB on demand per key (Phase 2 lazy).
/// The WAM kernel dispatch checks WcLookupSources before falling back
/// to the legacy WcFfiFacts path.  This lets lazy and cached modes
/// plug in without changing caller code.
type ILookupSource =
    abstract member Lookup : int -> int list

/// Eager implementation: wraps a fully-materialised Map built at startup.
type EagerLookupSource(data: Map<int, int list>) =
    member _.Data = data
    interface ILookupSource with
        member _.Lookup(key) =
            Map.tryFind key data |> Option.defaultValue []

/// Dictionary-backed eager lookup: O(1) amortized access without the
/// cost of building an immutable Map. Used when the caller only needs
/// ILookupSource (not a Map for kernel dispatch).
type DictLookupSource(data: System.Collections.Generic.Dictionary<int, int list>) =
    member _.Dict = data
    interface ILookupSource with
        member _.Lookup(key) =
            let ok, vs = data.TryGetValue(key)
            if ok then vs else []


type WamContext =
    { WcCode            : Instruction array    // instruction array (O(1) fetch)
      WcLabels          : Map<string, int>     // label → PC
      WcForeignFacts    : Map<string, Map<string, string list>>
                                               // pred → key → [value, ...]
      WcFfiFacts        : Map<string, Map<int, int list>>
                                               // interned facts for FFI kernels
      WcFfiWeightedFacts: Map<string, Map<int, (int * float) list>>
                                               // weighted FFI facts (Dijkstra etc.)
      WcAtomIntern      : Map<string, int>     // atom string → int id
      WcAtomDeintern    : Map<int, string>     // int id → atom string
      WcForeignConfig   : Map<string, int>     // config_int values
      WcLoweredPredicates: Map<string, WamContext -> WamState -> WamState option>
                                               // predicate name → lowered fn
      WcLookupSources   : Map<string, ILookupSource>
                                               // pred → polymorphic fact source
                                               // (eager Map, lazy LMDB cursor, or
                                               // cached decorator). Checked BEFORE
                                               // WcFfiFacts by kernel dispatch.
      WcCancellationToken: System.Threading.CancellationToken option
                                               // optional hard-cancel signal.
                                               // `run` checks this each loop
                                               // iteration and returns None when
                                               // cancellation is requested.  Wired
                                               // by runNegationParallel via
                                               // Async.CancellationToken so the
                                               // first successful branch can
                                               // halt sibling branches'' work
                                               // (CPU/thread savings beyond the
                                               // wall-time win from Async.Choice).
    }").

% ============================================================================
% Instruction DU — mirrors Haskell `data Instruction`
% ============================================================================

fsharp_wam_instruction_type :-
    writeln(
"/// The constants of a switch and the PC of the clause for each, sorted for
/// binary search.  A number and the atom of its digits are different keys.
type ConstIndex =
    { CiAtoms:    (string * int) array
      CiIntegers: (int * int) array }

type Instruction =
    // Head unification
    | GetConstant    of c: Value * ai: int
    | GetVariable    of xn: int  * ai: int
    | GetValue       of xn: int  * ai: int
    | GetStructure   of fn: string * arity: int * ai: int
    | GetList        of ai: int
    | UnifyVariable  of xn: int
    | UnifyValue     of xn: int
    | UnifyConstant  of c: Value
    // Body building
    | PutConstant    of c: Value * ai: int
    | PutVariable    of xn: int  * ai: int
    | PutValue       of xn: int  * ai: int
    | PutStructure   of fn: string * ai: int * arity: int
    | PutList        of ai: int
    | SetValue       of xn: int
    | SetVariable    of xn: int
    | SetConstant    of c: Value
    // Control
    | Call           of pred: string * arity: int
    | CallResolved   of pc: int * arity: int
    | CallForeign    of pred: string * arity: int
    | ExecuteForeign of pred: string
    | Execute        of pred: string
    | ExecutePc      of pc: int
    | Proceed
    | Fail
    | Allocate
    | Deallocate
    | Jump           of label: string
    | JumpPc         of pc: int
    // Choice points
    | TryMeElse      of label: string
    | TryMeElsePc    of nextPC: int
    | RetryMeElse    of label: string
    | RetryMeElsePc  of nextPC: int
    | TrustMe
    // Indexed-dispatch chain ops.  Standard-WAM `try` / `retry` /
    // `trust` (no `_me_else`).  Emitted into the synthesized
    // try/retry/trust chains that switch_on_term / switch_on_constant /
    // switch_on_structure target when a dispatch group has >1
    // matching clause (issue #2400).  Unlike the linear chain''s
    // _me_else variants, these CARRY the target body label and
    // store the in-chain fall-through PC in the CP.
    | Try            of label: string
    | TryPc          of targetPC: int
    | Retry          of label: string
    | RetryPc        of targetPC: int
    | Trust          of label: string
    | TrustPc        of targetPC: int
    // Parallel variants (Phase 4.1 stubs — alias to sequential at runtime)
    | ParTryMeElse     of label: string
    | ParTryMeElsePc   of nextPC: int
    | ParRetryMeElsePc of nextPC: int
    | ParRetryMeElse   of label: string
    | ParTrustMe
    // Indexing
    // `ai` is the argument to look at: 1, or 2 for the _a2 switches.
    | SwitchOnConstant   of table: Map<Value, string> * ai: int
    | SwitchOnConstantPc of table: ConstIndex * ai: int
    // Type-based indexing: dispatch on the argument''s type.  An atomic one
    // hits constTable; Str (F, args) builds the F-slash-N key and hits
    // structTable; a list jumps to listLabel/listPc.  Every
    // miss falls through to PC+1 (the linear try_me_else chain).
    // Label form is emitted by the WAM text translator; resolveCallInstrs
    // rewrites to the PC form at load time.
    | SwitchOnTerm   of constTable: Map<Value, string>
                       * structTable: (string * string) array
                       * listLabel: string
                       * ai: int
    | SwitchOnTermPc of constTable: ConstIndex
                       * structTable: (string * int) array
                       * listPc: int
                       * ai: int
    // Builtins
    | BuiltinCall    of name: string * arity: int
    | CutIte
    | GetLevel       of reg: int
    | CutLevel       of reg: int
    // Aggregation
    | BeginAggregate of aggType: string * valReg: int * resReg: int
    | EndAggregate   of valReg: int
    // ----------------------------------------------------------------------
    // Phase I — Haskell-only specialized instructions ported to F#.
    // These are performance optimizations emitted by the WAM compiler's
    // analysis passes; their semantics live in step (see wam_fsharp_target.pl).
    //   PutStructureDyn: runtime-parsed functor (name and arity from registers).
    //   Arg: specialized arg/3 with literal N.
    //   NotMemberList: specialized \\+ member(X, L) with L a VList.
    //   NotMemberConstAtoms: specialized \\+ member(X, [a, b, c]) with the
    //     atoms baked into the instruction at compile time.
    //   BuildEmptySet / SetInsert / NotMemberSet: VSet visited-set support
    //     (uses Set<string>; Haskell uses IS.IntSet of interned atom IDs).
    | PutStructureDyn       of nameReg: int * arityReg: int * targetReg: int
    | Arg                   of n: int * tReg: int * aReg: int
    | NotMemberList         of xReg: int * lReg: int
    | NotMemberConstAtoms   of xReg: int * atoms: string list
    | BuildEmptySet         of reg: int
    | SetInsert             of elemReg: int * inReg: int * outReg: int
    | NotMemberSet          of elemReg: int * setReg: int").

% ============================================================================
% Helper functions — derefVar, getReg, putReg, addToBuilder, evalArith
% ============================================================================

fsharp_wam_helpers :-
    writeln(
"// ============================================================================
// Helper functions
// ============================================================================

/// T9 first-argument index key: a canonical string for an atomic value, or
/// None for compound / list / unbound values (which can only match via a full
/// scan).  Keys both the stored rows and the query arg, so a bound atomic first
/// argument selects exactly the matching index bucket.
let factIndexKey (v: Value) : string option =
    match v with
    | Atom s    -> Some s
    | Integer n -> Some (\"i\" + string n)
    | Float f   -> Some (\"f\" + string f)
    | _         -> None

/// Resolve a fact lookup function for kernel dispatch.  Returns
/// int -> int list, which kernels call directly instead of
/// Map.tryFind.  This avoids materialising the entire relation
/// into a Map — critical for lazy/cached modes at large scale
/// (enwiki 10M edges: Map.add would take ~140s).
///
/// Dispatch order:
///   1. WcLookupSources (ILookupSource.Lookup — works for eager,
///      lazy cursor, cached two-level, dict)
///   2. WcFfiFacts (legacy Map<int, int list> path)
///   3. empty (returns [] for any key)
let resolveFactLookup (pred: string) (ctx: WamContext) : (int -> int list) =
    match Map.tryFind pred ctx.WcLookupSources with
    | Some src -> src.Lookup
    | None ->
        match Map.tryFind pred ctx.WcFfiFacts with
        | Some factMap -> fun key -> Map.tryFind key factMap |> Option.defaultValue []
        | None -> fun _ -> []

/// Legacy: resolve a fact Map for callers that still need Map<int, int list>.
/// Prefer resolveFactLookup for new code.
let resolveFactMap (pred: string) (ctx: WamContext) : Map<int, int list> =
    match Map.tryFind pred ctx.WcLookupSources with
    | Some (:? EagerLookupSource as eager) -> eager.Data
    | Some (:? DictLookupSource as dict) ->
        dict.Dict |> Seq.fold (fun acc kv ->
            Map.add kv.Key kv.Value acc) Map.empty
    | Some _ ->
        Map.tryFind pred ctx.WcFfiFacts |> Option.defaultValue Map.empty
    | None ->
        Map.tryFind pred ctx.WcFfiFacts |> Option.defaultValue Map.empty

/// Merge two maps (right-biased: values from m2 overwrite m1).
let mapUnion (m1: Map<'k, 'v>) (m2: Map<'k, 'v>) : Map<'k, 'v> =
    Map.fold (fun acc k v -> Map.add k v acc) m1 m2

/// Dereference a value through the binding chain.
let rec derefVar (bindings: Map<int, Value>) (v: Value) : Value =
    match v with
    | Unbound vid ->
        match Map.tryFind vid bindings with
        | Some bound -> derefVar bindings bound
        | None       -> v
    | _ -> v

/// Walk a list-shaped value into a flat F# list of derefd elements.
/// Lists may be stored as VList (proper, ground-tail) OR as a chain of
/// Str(\"[|]\", [h; t]) cons cells (when materialized with a non-ground
/// tail in addToBuilder).  Builtins that consume lists -- atom_codes/2,
/// length/2, member/2, etc. -- only matched VList before this helper,
/// so anything built via the cons-cell shape (everything coming out of
/// take_digits / take_ident / parser accumulators) was opaque.  Returns
/// None for improper / partial lists.
let rec valueToProperList (bindings: Map<int, Value>) (v: Value) : Value list option =
    match derefVar bindings v with
    | Atom \"[]\"                  -> Some []
    | VList items                ->
        // Items may themselves contain Unbound vars or cons-cell tails;
        // surface them as-is for the caller to deref.
        Some items
    | Str (\"[|]\", [h; t])        ->
        match valueToProperList bindings t with
        | Some rest -> Some (h :: rest)
        | None      -> None
    | _ -> None

// Register numbers. A number is an index into the register array, and no two
// registers have the same one:
//   A1-A99 -> 1-99, X1-X99 -> 101-199, Y1-Y383 -> 201-583,
//   the first 16 scratch registers of an aggregate template -> 584-599.
// Those past the end of their bank take turns from MaxRegs up, and the last two
// bits tell them apart: 0 is A, 1 is X, 2 is Y, 3 is scratch.
// fsharp_wam_register_number/2 is the compiler side of this. An array is as long
// as the clauses that ran needed (regsWithRoom), so that a small program never
// copies more than MaxRegs.

let isARegister (n: int) : bool = if n < MaxRegs then n < 100 else n &&& 3 = 0
let isYRegister (n: int) : bool = if n < MaxRegs then n > 200 && n < 584 else n &&& 3 = 2

/// The number of argument register Ai.
let argRegister (i: int) : int = if i < 100 then i else MaxRegs + 4 * (i - 100)

/// The array itself if it has register n, or else a longer copy.
let regsWithRoom (n: int) (regs: Value array) : Value array =
    if n < regs.Length then regs
    elif n >= RegisterLimit then failwithf \"the F# runtime has no room for register %d\" n
    else
        let longer = Array.create ((n / 64 + 1) * 64) (Unbound -1)
        Array.blit regs 0 longer 0 regs.Length
        longer

/// A copy of the registers with v in register n.
let setReg (n: int) (v: Value) (regs: Value array) : Value array =
    let roomy = regsWithRoom n regs
    let r = if obj.ReferenceEquals(roomy, regs) then Array.copy regs else roomy
    r.[n] <- v
    r

/// The registers of a goal that is entered with these arguments.
let regsOfArgs (args: Value list) : Value array =
    let regs = regsWithRoom (argRegister (List.length args)) (Array.create MaxRegs (Unbound -1))
    args |> List.iteri (fun i arg -> regs.[argRegister (i + 1)] <- arg)
    regs

let private arrayReg (n: int) (s: WamState) : Value option =
    if n >= 0 && n < s.WsRegs.Length then
        match s.WsRegs.[n] with
        | Unbound -1 -> None   // sentinel = uninitialized
        | v -> Some (derefVar s.WsBindings v)
    else None

/// Look up a register, dereference through bindings.
let getReg (n: int) (s: WamState) : Value option =
    // Y registers are mirrored in the current env frame -- prefer the frame
    // copy since the WsRegs entry may have been clobbered by a called
    // predicate using the same numeric index for its own environment.
    // R (env$perm_vars) and Python (_Y_BASE = 301) use the same
    // discipline.
    if isYRegister n then
        match s.WsStack with
        | frame :: _ when Map.containsKey (n - 200) frame.EfYRegs ->
            Some (derefVar s.WsBindings (Map.find (n - 200) frame.EfYRegs))
        | _ -> arrayReg n s
    else arrayReg n s

/// Set a register value.  Mutates WsRegs in place for X-regs and the WsRegs
/// mirror of Y-regs; the env-frame EfYRegs Map is updated via the normal
/// record-with allocation.
///
/// In-place mutation is safe because WAM state ownership is single-threaded
/// in this runtime: each step returns the new state, the caller uses it,
/// and the previous reference is dead.  CPs snapshot WsRegs via an explicit
/// Array.copy at TryMeElse / BeginAggregate / FactRetry / etc., so any
/// subsequent in-place write doesn't bleed back into the CP's saved regs.
/// Removing the previous per-write Array.copy of the 512-entry MaxRegs
/// array dropped putReg from ~32% of CPU time (per dotnet-trace on the
/// parser-heavy benchmark) to near zero.
let putReg (n: int) (v: Value) (s: WamState) : WamState =
    let s =
        if n < s.WsRegs.Length then s
        else { s with WsRegs = regsWithRoom n s.WsRegs }
    if n >= 0 then s.WsRegs.[n] <- v
    match s.WsStack with
    | frame :: rest when isYRegister n ->
        let newFrame = { frame with EfYRegs = Map.add (n - 200) v frame.EfYRegs }
        { s with WsStack = newFrame :: rest }
    | _ -> s

/// Empty register n before a Put builds a term into it. An A register is only
/// argument staging: what it still holds, often a head variable, has nothing to
/// do with the new term, and addToBuilder would bind that variable to it. X, Y
/// and scratch registers keep their value: there it is the SetVariable
/// placeholder of an outer term, which addToBuilder must bind.
let clearPutTarget (n: int) (s: WamState) : WamState =
    if isARegister n then putReg n (Unbound -1) s else s

/// Dereference a heap pointer.
let derefHeap (heap: Value list) (v: Value) : Value option =
    match v with
    | Ref i ->
        if i < List.length heap then Some (List.item i heap)
        else None
    | _ -> Some v

// ============================================================================
// ISO error-term constructors.  Mirror the Python/Elixir/C++ shapes:
//   error(ErrorTerm, Context) where Context is an unbound var for v1.
// throwIsoError wraps an ErrorTerm in the error/2 envelope, deep-derefs
// it (so the catcher sees what the thrower meant, not stale bindings),
// then raises WamException for the nearest catch/3 that takes it.
// ============================================================================

/// Build error(instantiation_error, _) inner.
let makeInstantiationError () : Value = Atom \"instantiation_error\"

/// Build error(type_error(Expected, Culprit), _) inner.
let makeTypeError (expected: string) (culprit: Value) : Value =
    Str (\"type_error\", [Atom expected; culprit])

/// Build error(domain_error(Domain, Culprit), _) inner.
let makeDomainError (domain: string) (culprit: Value) : Value =
    Str (\"domain_error\", [Atom domain; culprit])

/// Build error(evaluation_error(Kind), _) inner.
let makeEvaluationError (kind: string) : Value =
    Str (\"evaluation_error\", [Atom kind])

/// Deep-deref a Value through current bindings so the thrown term is
/// self-contained.  Mirrors Python _deep_copy_term''s deref pass.
let rec derefDeep (bindings: Map<int, Value>) (v: Value) : Value =
    match derefVar bindings v with
    | Str (fn, args) -> Str (fn, args |> List.map (derefDeep bindings))
    | VList items    -> VList (items |> List.map (derefDeep bindings))
    | other          -> other

/// Wrap an ISO error term in error(ErrorTerm, _) and raise WamException.
/// The fresh unbound Context slot follows the C++ spec §5 decision: the
/// standard catcher shape `error(Pattern, _)` will unify regardless.
let throwIsoError (s: WamState) (errTerm: Value) : 'a =
    let wrapped = Str (\"error\", [derefDeep s.WsBindings errTerm; Unbound s.WsVarCounter])
    raise (WamException wrapped)

/// Build a predicate-indicator term (Atom/Arity) for ISO error reports.
/// Used as the Culprit for type_error(evaluable, X/N).
let makePredIndicator (name: string) (arity: int) : Value =
    Str (\"/\", [Atom name; Integer arity])

/// True iff any subterm in v dereferences to an unbound variable.
/// Used by is_iso/2 and the ISO arithmetic-compare variants to
/// detect instantiation_error before evaluating.
let rec hasUnboundDeep (bindings: Map<int, Value>) (v: Value) : bool =
    match derefVar bindings v with
    | Unbound _      -> true
    | Str (_, args)  -> args  |> List.exists (hasUnboundDeep bindings)
    | VList items    -> items |> List.exists (hasUnboundDeep bindings)
    | _              -> false

/// Build the Name/Arity culprit term used by type_error(evaluable, ...).
/// Walks one level: Atom 'foo' -> foo/0; Str (f, args) -> f/(length args);
/// anything else -> unknown/0.  Mirrors Python iso_arith_culprit.
let arithCulprit (bindings: Map<int, Value>) (expr: Value) : Value =
    match derefVar bindings expr with
    | Atom name      -> makePredIndicator name 0
    | Str (fn, args) -> makePredIndicator fn (List.length args)
    | _              -> makePredIndicator \"unknown\" 0

/// True for predicate names the WAM compiler emits as Call/Execute
/// (meta-call shape) but that the F# step function handles as ISO
/// builtins.  The Call/Execute step arms check this to route through
/// BuiltinCall dispatch.
let isIsoMetaBuiltin (pred: string) : bool =
    match pred with
    | \"catch/3\" | \"throw/1\"
    | \"is_iso/2\" | \"is_lax/2\"
    | \"<_iso/2\" | \">_iso/2\" | \">=_iso/2\" | \"=<_iso/2\"
    | \"=:=_iso/2\" | \"=\\\\=_iso/2\"
    | \"<_lax/2\" | \">_lax/2\" | \">=_lax/2\" | \"=<_lax/2\"
    | \"=:=_lax/2\" | \"=\\\\=_lax/2\"
    | \"succ/2\" | \"succ_iso/2\" | \"succ_lax/2\" -> true
    | _ -> false

/// Arity of an ISO meta-builtin.  Used by the Execute step arm to
/// reconstruct the BuiltinCall instruction.
let isoMetaBuiltinArity (pred: string) : int =
    match pred with
    | \"throw/1\" -> 1
    | \"catch/3\" -> 3
    | _ -> 2  // is_*, comparison ops, succ all arity 2

/// Append a value to the current builder (PutStructure / PutList).
// popBuilderStack: when an inner builder is finished (BuildStruct/List
// arity filled, or ReadArgs exhausted), restore the outer builder
// from WsBuilderStack so the parent structure can keep filling.
// Both R (build_stack pop in append_build_arg) and Python (write_stack
// pop in _finish_write_ctx) do this on every fill completion -- not
// just the final one -- in case the parent is also at its limit.
// We don''t cascade-fill here (the parent already holds an Unbound
// var bound to the inner struct via its register, so derefVar
// resolves it transparently); we just unwind the saved contexts.
let popBuilderStack (s: WamState) : WamState =
    match s.WsBuilderStack with
    | outer :: rest -> { s with WsBuilder = Some outer; WsBuilderStack = rest }
    | []            -> { s with WsBuilder = None }

// pushBuilderIfActive: when starting a new inner build/read context
// (GetStructure / GetList on a register that produces nesting), save
// the current builder onto the stack so the inner can use WsBuilder
// without clobbering the outer.  No-op when there''s no active
// builder.  Returns the modified state; callers then set the new
// WsBuilder on the returned state.
let pushBuilderIfActive (s: WamState) : WamState =
    match s.WsBuilder with
    | Some b -> { s with WsBuilderStack = b :: s.WsBuilderStack }
    | None   -> s

let addToBuilder (value: Value) (s: WamState) : WamState option =
    match s.WsBuilder with
    | None -> None
    | Some (BuildStruct (fn, reg, arity, args)) ->
        let args' = args @ [value]
        if List.length args' = arity then
            let str = Str (fn, args')
            // Route the destination write through putReg so Y registers
            // (n >= 201) land in the env frame rather than WsRegs.
            // Snapshot the previous value first for binding trail.
            let regVal =
                match getReg reg s with
                | Some v -> v
                | None   -> Unbound -1
            let s0 = putReg reg str s
            // Cycle check: bind regVal''s vid to the new struct ONLY
            // when vid doesn''t appear inside the struct.  Two
            // patterns drive this (#2400 continuation):
            //   1. PutList ai + SetValue Yn where Yn=ai (cyclic):
            //      ai was the caller''s output var.  SetValue reads
            //      Yn = ai = Unbound vid, appends it as the tail.
            //      Materialization sees vid inside the new term ->
            //      skipping the bind prevents `vid -> Str(...,vid)`
            //      cycle.  (E.g. parse_primary''s tk_lparen clause
            //      building `[tk_rparen | Rest]` where Rest is the
            //      caller''s output reg.)
            //   2. SetVariable Yn + PutStructure Yn (non-cyclic):
            //      Yn was a fresh var, also referenced by some outer
            //      builder.  Materialization binds vid -> new struct
            //      so the outer ref derefs to the new term.  (E.g.
            //      parse_op_loop building `[OpName|[Left|[Right|[]]]]`
            //      via successive PutStructure on fresh tail vars.)
            let regValVid =
                match derefVar s.WsBindings regVal with
                | Unbound v -> v
                | _ -> -1
            let rec containsVid v =
                match derefVar s.WsBindings v with
                | Unbound v' when v' >= 0 -> v' = regValVid
                | Str (_, xs) | VList xs -> List.exists containsVid xs
                | _ -> false
            let s0' =
                match derefVar s.WsBindings regVal with
                // Only a variable that the term stands for gets here:
                //   - a SetVariable placeholder in an X or Y register,
                //     filled by a Put;
                //   - the argument that GetStructure / GetList matches in
                //     write mode, usually in an A register.
                // A Put into an A register starts from an empty one
                // (clearPutTarget), so a head variable left there is safe.
                // A check on the register class here would be wrong: it
                // would drop the bindings of the Get instructions.
                | Unbound vid when vid >= 0 && not (containsVid str) ->
                    { s0 with
                         WsBindings= Map.add vid str s.WsBindings
                         WsTrail   = { TrailVarId = vid; TrailOldVal = Map.tryFind vid s.WsBindings } :: s.WsTrail
                         WsTrailLen= s.WsTrailLen + 1 }
                | _ -> s0
            let s1 = popBuilderStack s0'
            Some { s1 with WsPC = s.WsPC + 1 }
        else
            Some { s with WsPC = s.WsPC + 1; WsBuilder = Some (BuildStruct (fn, reg, arity, args')) }
    | Some (BuildList (reg, items)) ->
        let items' = items @ [value]
        if List.length items' = 2 then
            let head = List.item 0 items'
            let tail = List.item 1 items'
            let listVal =
                // Cons cell with tail.  Atom \"[]\" is the empty-list
                // atom and must collapse to VList []; otherwise
                // `[53|[]]` materializes as VList [Integer 53; Atom \"[]\"]
                // which is a two-element list, not a singleton.  The
                // parser library''s tokenize / take_digits / etc. build
                // single-element accumulators via `[H|[]]` SetConstant
                // pairs, so this case is hit constantly.
                //
                // When the tail is anything else (Unbound, Str, ...),
                // use Str(\"[|]\", [h; t]) -- the proper Prolog cons-cell
                // representation -- so the tail can stay symbolic.
                // GetList recognizes both shapes.  Without this,
                // building `[H|T]` with T unbound produced a flat
                // VList [H; T] which represents the WRONG list.
                match derefVar s.WsBindings tail with
                | VList t      -> VList (head :: t)
                | Atom \"[]\"    -> VList [head]
                | derefdTail   -> Str (\"[|]\", [head; derefdTail])
            // Y-aware write of materialized list value to destination reg.
            let regVal =
                match getReg reg s with
                | Some v -> v
                | None   -> Unbound -1
            let s0 = putReg reg listVal s
            // Cycle check — see BuildStruct above for context.  Same
            // rule: bind regVal''s vid to listVal unless vid appears
            // inside listVal (which would create a self-reference).
            let regValVid =
                match derefVar s.WsBindings regVal with
                | Unbound v -> v
                | _ -> -1
            let rec containsVid v =
                match derefVar s.WsBindings v with
                | Unbound v' when v' >= 0 -> v' = regValVid
                | Str (_, xs) | VList xs -> List.exists containsVid xs
                | _ -> false
            let s0' =
                match derefVar s.WsBindings regVal with
                // Same variables as for BuildStruct above.
                | Unbound vid when vid >= 0 && not (containsVid listVal) ->
                    { s0 with
                         WsBindings= Map.add vid listVal s.WsBindings
                         WsTrail   = { TrailVarId = vid; TrailOldVal = Map.tryFind vid s.WsBindings } :: s.WsTrail
                         WsTrailLen= s.WsTrailLen + 1 }
                | _ -> s0
            let s1 = popBuilderStack s0'
            Some { s1 with WsPC = s.WsPC + 1 }
        else
            Some { s with WsPC = s.WsPC + 1; WsBuilder = Some (BuildList (reg, items')) }
    | Some (ReadArgs _) -> None

let readNextArg (s: WamState) : (Value * WamState) option =
    match s.WsBuilder with
    | Some (ReadArgs (v :: rest)) ->
        let s' =
            if List.isEmpty rest then popBuilderStack s
            else { s with WsBuilder = Some (ReadArgs rest) }
        Some (derefVar s.WsBindings v, s')
    | _ -> None

/// Arithmetic evaluator over Value terms.
let rec evalArith (bindings: Map<int, Value>) (v: Value) : float option =
    let d = derefVar bindings v
    match d with
    | Integer n -> Some (float n)
    | Float   f -> Some f
    | Str (\"+\", [a; b]) ->
        Option.map2 (+) (evalArith bindings a) (evalArith bindings b)
    | Str (\"-\", [a; b]) ->
        Option.map2 (-) (evalArith bindings a) (evalArith bindings b)
    | Str (\"*\", [a; b]) ->
        Option.map2 (*) (evalArith bindings a) (evalArith bindings b)
    | Str (\"/\", [a; b]) ->
        match evalArith bindings a, evalArith bindings b with
        | Some x, Some y when y <> 0.0 -> Some (x / y)
        | _ -> None
    | Str (\"//\", [a; b]) ->
        // Prolog integer division: truncate quotient toward zero (SWI default,
        // integer_rounding_function = toward_zero).
        match evalArith bindings a, evalArith bindings b with
        | Some x, Some y when y <> 0.0 -> Some (float (truncate (x / y)))
        | _ -> None
    | Str (\"mod\", [a; b]) ->
        match evalArith bindings a, evalArith bindings b with
        | Some x, Some y when y <> 0.0 -> Some (float (int x % int y))
        | _ -> None
    | _ -> None

let intKeyOrder =
    System.Collections.Generic.Comparer<int * int>.Create(fun (a, _) (b, _) -> compare a b)

/// Binary search on a sorted (string * int) array. Returns Some pc or None.
let binarySearchStr (arr: (string * int) array) (key: string) : int option =
    let mutable lo = 0
    let mutable hi = arr.Length - 1
    let mutable result = -1
    while lo <= hi && result = -1 do
        let mid = (lo + hi) / 2
        let cmp = System.String.Compare(fst arr.[mid], key, System.StringComparison.Ordinal)
        if cmp = 0 then result <- mid
        elif cmp < 0 then lo <- mid + 1
        else hi <- mid - 1
    if result >= 0 then Some (snd arr.[result]) else None

/// The PC that a switch has for a value, if any.
let constIndexPc (index: ConstIndex) (v: Value) : int option =
    match v with
    | Atom a     -> binarySearchStr index.CiAtoms a
    | VList []   -> binarySearchStr index.CiAtoms \"[]\"
    | Integer n  ->
        let i = System.Array.BinarySearch(index.CiIntegers, (n, 0), intKeyOrder)
        if i >= 0 then Some (snd index.CiIntegers.[i]) else None
    | _ -> None

/// The index of a switch.  A label without a PC (`default`: the first clause)
/// has no entry, and the call goes on to the clause chain.
let constIndex (labels: Map<string, int>) (table: Map<Value, string>) : ConstIndex =
    let entries =
        table |> Map.toArray
              |> Array.choose (fun (v, label) ->
                    Map.tryFind label labels |> Option.map (fun pc -> (v, pc)))
    { CiAtoms =
        entries |> Array.choose (function (Atom a, pc) -> Some (a, pc) | _ -> None)
                |> Array.sortWith (fun (a, _) (b, _) -> System.String.CompareOrdinal(a, b))
      CiIntegers =
        entries |> Array.choose (function (Integer n, pc) -> Some (n, pc) | _ -> None)
                |> Array.sortBy fst }

/// Undo a single trail entry during backtrack.
let undoBinding (bindings: Map<int, Value>) (e: TrailEntry) : Map<int, Value> =
    match e.TrailOldVal with
    | Some old -> Map.add e.TrailVarId old bindings
    | None     -> Map.remove e.TrailVarId bindings

/// What is left to do in copyTerm: a value to copy, or a compound term to put
/// together from the last copies, which are those of its parts.
type CopyStep =
    | CopyValue of Value
    | MakeTerm of Value

/// The term that `root` stands for now, on its own: every bound variable is
/// replaced by its value, at any depth, and every unbound one by a fresh
/// variable, the same one wherever it occurs. Returns the state with those
/// variables taken. A proper list becomes a VList.
///
/// What backtracking undoes later does not change the result, so an answer of an
/// aggregate is kept like this, and it is copy_term/2. The steps are on a stack of
/// their own, so a deep term or a long list does not use up that of the thread.
/// A compound that occurs more than once is copied once, and its copy is shared:
/// X1 = f(X0, X0), X2 = f(X1, X1), ... takes time for each X, not for each path.
let copyTerm (root: Value) (s: WamState) : Value * WamState =
    let bindings = s.WsBindings
    let atomic v = match v with Atom _ | Integer _ | Float _ | VList [] -> true | _ -> false
    match derefVar bindings root with
    | v when atomic v -> v, s
    | VList items as v when List.forall atomic items -> v, s
    | root ->
    let names  = System.Collections.Generic.Dictionary<int, int>()
    // The copy of each compound that was met, by identity, and null for one whose
    // parts are not all copied yet. To meet such a one again is a cycle.
    let copies = System.Collections.Generic.Dictionary<Value, Value>(HashIdentity.Reference)
    let steps  = System.Collections.Generic.Stack<CopyStep>()
    let made   = System.Collections.Generic.Stack<Value>()
    let take n =
        let mutable parts = []
        for _ in 1 .. n do parts <- made.Pop() :: parts
        parts
    let copyParts v parts =
        match copies.TryGetValue v with
        | true, copy when isNull (box copy) ->
            throwIsoError s (Str (\"representation_error\", [ Atom \"cyclic_term\" ]))
        | true, copy -> made.Push copy
        | _ ->
            copies.[v] <- Unchecked.defaultof<Value>
            steps.Push(MakeTerm v)
            // The last one first, so the copies are made in order.
            for part in List.rev parts do steps.Push(CopyValue part)
    steps.Push(CopyValue root)
    while steps.Count > 0 do
        match steps.Pop() with
        | MakeTerm v ->
            let copy =
                match v with
                | Str (\"[|]\", [ _; _ ]) ->
                    let tail = made.Pop()
                    let item = made.Pop()
                    match tail with
                    | VList rest  -> VList (item :: rest)
                    | Atom \"[]\" -> VList [ item ]
                    | _           -> Str (\"[|]\", [ item; tail ])
                | Str (name, args) -> Str (name, take (List.length args))
                | VList items      -> VList (take (List.length items))
                | other            -> other
            copies.[v] <- copy
            made.Push copy
        | CopyValue v ->
            match derefVar bindings v with
            | Unbound vid ->
                if not (names.ContainsKey vid) then names.[vid] <- s.WsVarCounter + names.Count
                made.Push(Unbound names.[vid])
            | VList items as v when List.forall atomic items -> made.Push v
            | VList items as v    -> copyParts v items
            | Str (_, parts) as v -> copyParts v parts
            | other               -> made.Push other
    made.Pop(), { s with WsVarCounter = s.WsVarCounter + names.Count }

/// Where a dereferenced value stands in the standard order of terms:
///
///   Var < Number < [] < Atom < Compound
///
/// As in SWI-Prolog, [] comes before every atom. A list that is not empty is a
/// compound, whichever of the two forms it has.
let standardRank (v: Value) : int =
    match v with
    | Unbound _              -> 0
    | Integer _ | Float _    -> 1
    | VList [] | Atom \"[]\"   -> 2
    | Atom _                 -> 3
    | Str _ | VList _        -> 4
    | VSet _                 -> 5
    | Ref _                  -> 6

/// Standard order of two dereferenced values that are not both compound. Numbers
/// go by value, and of a float and an integer that are equal the float is first.
let compareSimple (a: Value) (b: Value) : int =
    match a, b with
    | Integer x, Integer y -> compare x y
    | Float x,   Float y   ->
        // CompareTo has nan as the least, and equal to itself; -0.0 is below 0.0.
        let c = x.CompareTo y
        if c = 0 && x = 0.0 then compare (System.Double.IsNegative y) (System.Double.IsNegative x) else c
    | Integer x, Float y   -> if (float x).CompareTo y < 0 then -1 else 1
    | Float x,   Integer y -> if x.CompareTo (float y) > 0 then 1 else -1
    | _ ->
        let c = compare (standardRank a) (standardRank b)
        if c <> 0 then c
        else
            match a, b with
            | Unbound x, Unbound y -> compare x y
            | Atom x,    Atom y    -> System.String.CompareOrdinal(x, y)
            | VSet x,    VSet y    -> compare x y  // F# Set has structural comparison
            | Ref x,     Ref y     -> compare x y
            | _                    -> 0            // [] and []

/// The standard order of two terms as they are under `bindings`: below 0, 0 or
/// above 0. None: they differ, but have no order, see below.
///
/// Two compounds go by arity, then name, then their arguments from the left. A
/// list is '[|]'(Item, Tail) in both forms, so [1, 2] is below [3], and a VList
/// equals the chain of cells with the same items.
///
/// So the order is that of the first place from the left where the terms differ.
/// Cyclic terms can have no first one: X = f(X, 1) and Y = f(Y, 2) differ in their
/// second argument, before that in the one of their first argument, and so on. Any
/// answer for those could go round in a circle with other terms, so there is none.
/// Where there is a first place, cyclic terms have the order of it, and terms that
/// differ nowhere are equal.
///
/// What is still to be compared is on a stack of its own, so a deep term does not
/// use up that of the thread. After the first thousand compounds, each pair of
/// them is looked at once, by identity. A pair that was met before is equal so
/// far, or the comparison would be over. So it ends for cyclic terms, and terms
/// that share their parts take time for the parts and not for the paths through
/// them. If the pair is still open, that is a cycle, and a difference that comes up
/// before that pair is done is not the first one.
let tryCompareTerms (bindings: Map<int, Value>) (a: Value) (b: Value) : int voption =
    let isCompound v = match v with Str _ | VList (_ :: _) -> true | _ -> false
    let a = derefVar bindings a
    let b = derefVar bindings b
    if not (isCompound a && isCompound b) then ValueSome (compareSimple a b)
    else
    // Pairs of lists: arguments, or the items of two VLists, of which one can
    // be longer. With `true`, a pair of compounds whose parts are done.
    let todo = System.Collections.Generic.Stack<struct (Value list * Value list * bool)>()
    // How many pairs were open when this one was opened, itself included; 0 when
    // it is done.
    let pairs =
        lazy (System.Collections.Generic.Dictionary<struct (Value * Value), int>(
                HashIdentity.FromFunctions
                    (fun (struct (x, y)) -> LanguagePrimitives.PhysicalHash x * 31 + LanguagePrimitives.PhysicalHash y)
                    (fun (struct (x, y)) (struct (u, v)) -> obj.ReferenceEquals(x, u) && obj.ReferenceEquals(y, v))))
    let compound x y =
        match x, y with
        | VList xs, VList ys -> todo.Push(struct (xs, ys, false)); 0
        | VList (h :: t), Str (\"[|]\", [ h2; t2 ]) -> todo.Push(struct ([ h; VList t ], [ h2; t2 ], false)); 0
        | Str (\"[|]\", [ h; t ]), VList (h2 :: t2) -> todo.Push(struct ([ h; t ], [ h2; VList t2 ], false)); 0
        | _ ->
            // A VList gets here only beside a compound of another name or arity.
            let parts v = match v with Str (name, args) -> name, args | _ -> \"[|]\", [ v; v ]
            let nameX, argsX = parts x
            let nameY, argsY = parts y
            let byArity = compare (List.length argsX) (List.length argsY)
            if byArity <> 0 then byArity
            else
                let byName = System.String.CompareOrdinal(nameX, nameY)
                if byName = 0 then todo.Push(struct (argsX, argsY, false))
                byName
    let mutable met = 0
    let mutable opened = 0
    // The outermost open pair that was met again inside itself.
    let noCycle = System.Int32.MaxValue
    let mutable cycle = noCycle
    let mutable order = compound a b
    while order = 0 && todo.Count > 0 do
        match todo.Pop() with
        | struct ([ x ], [ y ], true) ->
            if cycle >= opened then cycle <- noCycle
            opened <- opened - 1
            pairs.Value.[struct (x, y)] <- 0
        | struct ([], [], _)  -> ()
        | struct ([], _, _)   -> order <- -1
        | struct (_, [], _)   -> order <- 1
        | struct (x :: xt, y :: yt, _) ->
            if not (List.isEmpty xt && List.isEmpty yt) then todo.Push(struct (xt, yt, false))
            let x = derefVar bindings x
            let y = derefVar bindings y
            if not (obj.ReferenceEquals(x, y)) then
                if not (isCompound x && isCompound y) then order <- compareSimple x y
                elif met < 1000 then
                    met <- met + 1
                    order <- compound x y
                else
                    match pairs.Value.TryGetValue(struct (x, y)) with
                    | true, 0     -> ()
                    | true, level -> cycle <- min cycle level
                    | _ ->
                        opened <- opened + 1
                        pairs.Value.[struct (x, y)] <- opened
                        todo.Push(struct ([ x ], [ y ], true))
                        order <- compound x y
    if order <> 0 && cycle <> noCycle then ValueNone else ValueSome order

/// The same, where an order is needed. compare/3, @</2 and its kin, sort/2, msort/2
/// and the set of an aggregate all go by it, and ==/2 by tryCompareTerms. F#'s own
/// `compare` on Value follows the order of the constructors, which is another one.
let compareTerms (s: WamState) (a: Value) (b: Value) : int =
    match tryCompareTerms s.WsBindings a b with
    | ValueSome order -> order
    | ValueNone -> throwIsoError s (Str (\"representation_error\", [ Atom \"cyclic_term\" ]))

/// Dereferenced items in the order of `compounds`, which is asked about two
/// compounds only. Of equal ones, `unique` keeps the first.
let sortBy (compounds: Value -> Value -> int) (unique: bool) (items: Value list) : Value list =
    // Numbers and atoms are most of what is sorted, so those go the short way.
    let inOrder a b =
        match a, b with
        | Integer x, Integer y -> compare x y
        | (Str _ | VList (_ :: _)), (Str _ | VList (_ :: _)) -> compounds a b
        | _ -> compareSimple a b
    let sorted =
        try List.sortWith inOrder items
        // What a comparison raises comes out of the sort wrapped.
        with :? System.InvalidOperationException as e when (match e.InnerException with WamException _ -> true | _ -> false) ->
            raise e.InnerException
    if not unique then sorted
    else
        let addNew kept item =
            match kept with
            | last :: _ when inOrder last item = 0 -> kept
            | _ -> item :: kept
        List.rev (List.fold addNew [] sorted)

/// The items in standard order, for sort/2 (unique) and msort/2.
let sortTerms (s: WamState) (unique: bool) (items: Value list) : Value list =
    items |> List.map (derefVar s.WsBindings) |> sortBy (compareTerms s) unique

/// The answers of an aggregate as a set. They are copies, so there is nothing
/// bound in them, and none is cyclic (copyTerm).
let setOfCopies (answers: Value list) : Value list =
    sortBy (fun a b -> ValueOption.get (tryCompareTerms Map.empty a b)) true answers").

% ============================================================================
% Combined preamble emitter
% ============================================================================

fsharp_wam_type_header(Code) :-
    with_output_to(string(Code), (
        writeln("module WamTypes"),
        nl,
        writeln("open System.Collections.Generic"),
        nl,
        fsharp_wam_value_type,         nl,
        fsharp_wam_trail_entry_type,   nl,
        fsharp_wam_agg_frame_type,     nl,
        fsharp_wam_builtin_state_type, nl,
        fsharp_wam_env_frame_type,     nl,
        fsharp_wam_choicepoint_type,   nl,
        fsharp_wam_state_type,         nl,
        fsharp_wam_instruction_type,   nl,
        fsharp_wam_context_type,       nl,
        fsharp_wam_helpers
    )).

% ============================================================================
% Type-driven codegen helpers (used by wam_fsharp_target.pl)
% ============================================================================

%% fsharp_wam_reg_default(+Type, -FSharpExpr)
%  Default Value constructor when a register lookup returns None.
fsharp_wam_reg_default(atom,        'Atom ""').
fsharp_wam_reg_default(integer,     'Integer 0').
fsharp_wam_reg_default(vlist_atoms, 'VList []').

%% fsharp_wam_result_wrap(+Type, -FSharpExpr)
%  Wrap kernel result `rv` into a Value. For atoms, the kernel returns
%  an interned int id — de-intern via WcAtomDeintern before wrapping.
fsharp_wam_result_wrap(integer, 'Integer rv').
fsharp_wam_result_wrap(atom,    'Atom (Map.tryFind rv ctx.WcAtomDeintern |> Option.defaultValue "")').
fsharp_wam_result_wrap(float,   'Float rv').

%% fsharp_wam_result_wrap_rv(+Type, +Index, -FSharpExpr)
%  Like fsharp_wam_result_wrap but for rv_<Index> tuple components.
fsharp_wam_result_wrap_rv(integer, I, Expr) :-
    format(atom(Expr), 'Integer rv_~w', [I]).
fsharp_wam_result_wrap_rv(atom, I, Expr) :-
    format(atom(Expr), 'Atom (Map.tryFind rv_~w ctx.WcAtomDeintern |> Option.defaultValue "")', [I]).
fsharp_wam_result_wrap_rv(float, I, Expr) :-
    format(atom(Expr), 'Float rv_~w', [I]).
