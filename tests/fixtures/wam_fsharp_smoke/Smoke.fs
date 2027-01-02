module Program

// Runtime smoke for the F# WAM target.
//
// Replaces the default Program.fs (the category-ancestor benchmark driver)
// when the test harness wants to actually execute the runtime rather than
// just verify it builds.  Imports the *real* generated WamTypes +
// WamRuntime — same build flags, same module structure — and drives a
// handful of representative scenarios that exercise:
//   - Basic step instructions (PutConstant, Proceed, GetConstant)
//   - Backtracking via try_me_else / trust_me
//   - Standard-order term comparison (compareTerms)
//   - Variable dereferencing through binding chains (derefVar)
//   - Parallel WAM helpers (enumerateParBranches)
//
// The smoke does NOT depend on Predicates.fs or Lowered.fs content —
// it constructs Instruction arrays inline.  That keeps the test
// independent of which predicates the project happened to be generated
// with.  Tests/fixtures uses the same approach as the Haskell GHC
// smoke (tests/fixtures/wam_put_structure_dyn_smoke/Smoke.hs).
//
// Output contract:
//   - Each scenario prints `[PASS] <name>` or `[FAIL] <name>`.
//   - A final `RESULT <passes>/<total>` line is parsed by the
//     Prolog test driver to determine overall outcome.
//   - Exit code is 0 iff every scenario passes.

open WamTypes
open WamRuntime

let mutable passes = 0
let mutable fails = 0

let assertTrue (name: string) (cond: bool) =
    if cond then
        passes <- passes + 1
        printfn "[PASS] %s" name
    else
        fails <- fails + 1
        printfn "[FAIL] %s" name

let mkEmptyState () =
    { WsPC         = 0
      WsRegs       = Array.create MaxRegs (Unbound -1)
      WsStack      = []
      WsHeap       = []
      WsHeapLen    = 0
      WsTrail      = []
      WsTrailLen   = 0
      WsCP         = 0
      WsCPs        = []
      WsCPsLen     = 0
      WsBindings   = Map.empty
      WsCutBar     = 0
      WsVarCounter = 0
      WsBuilder    = None
      WsBuilderStack = []
      WsAggAccum   = []
      WsB0Stack    = []
      WsCatchers   = [] }

let mkContext (code: Instruction array) (labels: Map<string, int>) =
    { WcCode              = code
      WcLabels            = labels
      WcForeignFacts      = Map.empty
      WcFfiFacts          = Map.empty
      WcFfiWeightedFacts  = Map.empty
      WcAtomIntern        = Map.empty
      WcAtomDeintern      = Map.empty
      WcForeignConfig     = Map.empty
      WcLoweredPredicates = Map.empty
      WcLookupSources     = Map.empty
      WcCancellationToken = None }

// -- Scenario 0: registers past the end of their bank ----------------------

let scenario_register_banks () =
    // The numbers that fsharp_wam_register_number/2 gives: A, X, Y and the scratch
    // registers of a template. Every one keeps its value next to all the others.
    let high bank size turn n = if n < size then bank + n else MaxRegs + 4 * (n - size) + turn
    let banks =
        [ "A", high 0 100 0, 1; "X", high 100 100 1, 1; "Y", high 200 384 2, 1; "scratch", high 584 16 3, 0 ]
    let all = [ for (name, number, first) in banks do for n in first .. 700 -> name, n, number n ]
    assertTrue "registers: the kinds are told apart"
               (all |> List.forall (fun (name, n, reg) ->
                    isARegister reg = (name = "A") && isYRegister reg = (name = "Y")
                    && (name <> "A" || argRegister n = reg)))
    let value name n = Str (name, [ Integer n ])
    let framed () = { mkEmptyState () with WsStack = [ { EfSavedCP = 0; EfYRegs = Map.empty; EfSavedCutBar = 0 } ] }
    let empty = framed ()
    assertTrue "registers: one that was not set is empty"
               (all |> List.forall (fun (_, _, reg) -> getReg reg empty = None) && empty.WsRegs.Length = MaxRegs)
    let holdsAll (s: WamState) = all |> List.forall (fun (name, n, reg) -> getReg reg s = Some (value name n))
    for (order, regs) in [ "up", all; "down", List.rev all ] do
        let put = regs |> List.fold (fun s (name, n, reg) -> putReg reg (value name n) s) (framed ())
        assertTrue (sprintf "registers: each holds its own value, set from the low end %s" order) (holdsAll put)
        let stepped =
            regs |> List.fold (fun s (name, n, reg) ->
                        step (mkContext [||] Map.empty) s (PutConstant (value name n, reg)) |> Option.get) (mkEmptyState ())
        assertTrue (sprintf "registers: the same by PutConstant, %s" order) (holdsAll stepped)
    // A callee with an environment of its own leaves the Y registers of its caller.
    let put = all |> List.fold (fun s (name, n, reg) -> putReg reg (value name n) s) (framed ())
    let callee =
        all |> List.fold (fun s (_, _, reg) -> if isYRegister reg then putReg reg (Atom "other") s else s)
                         { put with WsStack = { EfSavedCP = 0; EfYRegs = Map.empty; EfSavedCutBar = 0 } :: put.WsStack }
    assertTrue "registers: the caller's Y registers outlive a call" (holdsAll { callee with WsStack = List.tail callee.WsStack })
    // setReg gives a copy, also where it has to be a longer one.
    let regs = Array.create MaxRegs (Unbound -1)
    let longer = setReg (MaxRegs + 41) (Atom "x") (setReg 5 (Atom "a") regs)
    assertTrue "registers: setReg copies" (regs.[5] = Unbound -1 && longer.[5] = Atom "a" && longer.[MaxRegs + 41] = Atom "x")
    let args = [ for i in 1 .. 700 -> Integer i ]
    let entered = { mkEmptyState () with WsRegs = regsOfArgs args }
    assertTrue "registers: 700 arguments" ([ for i in 1 .. 700 -> (getReg (argRegister i) entered).Value ] = args)
    let refused f = try f () |> ignore; false with Failure _ -> true
    assertTrue "registers: no array is made for a number past the limit"
               (refused (fun () -> putReg RegisterLimit (Atom "x") (mkEmptyState ()))
                && refused (fun () -> setReg System.Int32.MaxValue (Atom "x") regs))
    assertTrue "registers: the last number has room" ((setReg (RegisterLimit - 1) (Atom "x") regs).Length = RegisterLimit)
    // A choice point and a catcher keep the array as it was, shorter than the one
    // that the machine has when it comes back to them, and it can grow again.
    let x n = MaxRegs + 4 * n + 1
    let short = putReg 5 (Atom "a") (mkEmptyState ())
    let withCP = pushClauseCP 7 short
    let grown = withCP |> putReg 5 (Atom "b") |> putReg (x 200) (Atom "high")
    match backtrack grown with
    | Some s ->
        assertTrue "registers: a choice point brings its shorter array back"
                   (s.WsRegs.Length = MaxRegs && getReg 5 s = Some (Atom "a") && getReg (x 200) s = None)
        let again = putReg (x 300) (Atom "again") s
        assertTrue "registers: and it grows again, without the values of the first time"
                   (getReg (x 300) again = Some (Atom "again") && getReg (x 200) again = None && getReg 5 again = Some (Atom "a"))
        match backtrack again with
        | Some s -> assertTrue "registers: the choice point still has its own" (s.WsRegs.Length = MaxRegs && getReg 5 s = Some (Atom "a"))
        | None -> assertTrue "registers: the choice point is still there" false
    | None -> assertTrue "registers: back to the choice point" false
    let ball = Atom "ball"
    let running = runGoal (mkContext [| Fail; Proceed |] Map.empty)
    let entered = (running (callGoal (Str ("=", [ Integer 1; Integer 1 ])) (Some (Unbound 7, Atom "true")) short)).Value
    let back = (running (recover ball (entered |> putReg 5 (Atom "b") |> putReg (x 200) (Atom "high")))).Value
    assertTrue "registers: a throw brings back the shorter array of the call"
               (back.WsRegs.Length = MaxRegs && getReg 5 back = Some (Atom "a") && getReg (x 200) back = None)
    assertTrue "registers: and it grows again after the throw"
               (getReg (x 300) (putReg (x 300) (Atom "again") back) = Some (Atom "again") && short.WsRegs.Length = MaxRegs)
    assertTrue "registers: a few arguments take no longer array"
               ((regsOfArgs (List.take 99 args)).Length = MaxRegs && (regsOfArgs []).Length = MaxRegs)

// -- Scenario 1: PutConstant writes to register and advances PC ------------

let scenario_put_constant () =
    let code = [| PutConstant (Atom "foo", 1) |]
    let ctx = mkContext code Map.empty
    let s0 = mkEmptyState ()
    match step ctx s0 code.[0] with
    | Some s ->
        assertTrue "PutConstant: register 1 = Atom \"foo\""
                   (s.WsRegs.[1] = Atom "foo")
        assertTrue "PutConstant: PC advanced by 1"
                   (s.WsPC = 1)
    | None ->
        assertTrue "PutConstant should succeed" false

// -- Scenario 2: GetConstant unifies with bound register --------------------

let scenario_get_constant_match () =
    let code = [| GetConstant (Atom "foo", 1) |]
    let ctx = mkContext code Map.empty
    let regs = Array.create MaxRegs (Unbound -1)
    regs.[1] <- Atom "foo"
    let s0 = { mkEmptyState () with WsRegs = regs }
    match step ctx s0 code.[0] with
    | Some s ->
        assertTrue "GetConstant (matched): PC advanced"
                   (s.WsPC = 1)
    | None ->
        assertTrue "GetConstant (matched) should succeed" false

let scenario_get_constant_mismatch () =
    let code = [| GetConstant (Atom "foo", 1) |]
    let ctx = mkContext code Map.empty
    let regs = Array.create MaxRegs (Unbound -1)
    regs.[1] <- Atom "bar"
    let s0 = { mkEmptyState () with WsRegs = regs }
    match step ctx s0 code.[0] with
    | Some _ ->
        assertTrue "GetConstant (mismatch) should fail" false
    | None ->
        assertTrue "GetConstant (mismatch): returns None" true

// -- Scenario 3: Proceed returns to CP --------------------------------------

let scenario_proceed_returns_to_cp () =
    let code = [| Proceed |]
    let ctx = mkContext code Map.empty
    let s0 = { mkEmptyState () with WsPC = 0; WsCP = 42 }
    match step ctx s0 code.[0] with
    | Some s ->
        assertTrue "Proceed: PC <- CP" (s.WsPC = 42)
        assertTrue "Proceed: CP cleared" (s.WsCP = 0)
    | None ->
        assertTrue "Proceed should succeed" false

// -- Scenario 4: compareTerms gives Prolog standard order ------------------

let scenario_compare_terms () =
    let cell h t = Str ("[|]", [ h; t ])
    let f x = Str ("f", [ x ])
    let nil = Atom "[]"
    let bound = Map.ofList [ 1, Integer 1; 2, Unbound 3; 3, Integer 2; 4, cell (Integer 2) (Unbound 5); 5, nil; 6, VList [ Integer 2 ] ]
    let s = { mkEmptyState () with WsBindings = bound }
    // In the order of SWI-Prolog. The terms on one line are equal.
    let order =
        [ [ Unbound 90 ]; [ Unbound 91 ]
          [ Float nan ]; [ Float -0.0 ]; [ Float 0.0 ]; [ Integer 0 ]; [ Float 1.0 ]; [ Integer 1; Unbound 1 ]; [ Float 1.5 ]
          [ Integer 2; Unbound 2 ]
          [ nil; VList []; Unbound 5 ]; [ Atom "" ]; [ Atom "B" ]; [ Atom "a" ]
          [ f (Integer 1); f (Unbound 1) ]; [ f (Integer 2); f (Unbound 2) ]
          [ f (VList [ Integer 2 ]); f (cell (Integer 2) nil); f (Unbound 4); f (Unbound 6) ]
          [ Str ("-", [ Atom "z"; Atom "z" ]) ]
          [ cell (Integer 1) (Unbound 90) ]
          [ VList [ Integer 1 ]; cell (Integer 1) nil; cell (Unbound 1) (VList []); VList [ Unbound 1 ] ]
          [ cell (Integer 1) (Atom "a") ]
          [ VList [ Integer 1; Integer 2 ]; cell (Integer 1) (Unbound 4); cell (Integer 1) (Unbound 6); cell (Integer 1) (VList [ Unbound 2 ]) ]
          [ VList [ Integer 1; Integer 2; Integer 0 ]; cell (Integer 1) (VList [ Integer 2; Integer 0 ]) ]
          [ VList [ Integer 2 ]; Unbound 4; Unbound 6 ]
          [ VList [ VList [ Integer 1 ] ]; cell (cell (Integer 1) nil) nil ]
          [ Str ("a", [ Integer 1; Integer 2 ]) ]
          [ Str ("a", [ Integer 1; Integer 2; Integer 3 ]) ] ]
        |> List.mapi (fun i equal -> equal |> List.map (fun v -> i, v)) |> List.concat
    let wrong =
        [ for i, a in order do
            for j, b in order do
                if sign (compareTerms s a b) <> compare i j then yield a, b ]
    assertTrue (sprintf "compareTerms: the standard order, wrong for %A" (List.truncate 2 wrong)) (List.isEmpty wrong)
    let sorted = sortTerms s false (order |> List.rev |> List.map snd)
    assertTrue "sortTerms: all of them from the other end"
               (List.forall2 (fun (_, a) b -> compareTerms s a b = 0) order sorted)
    assertTrue "sortTerms: each once" (List.length (sortTerms s true (sorted @ sorted)) = 1 + (order |> List.map fst |> List.max))

// A term 200,000 levels deep, terms whose parts are shared (2^60 paths through 60
// terms), and lists of 200,000 items.
let scenario_compare_large_terms () =
    let under bindings = compareTerms { mkEmptyState () with WsBindings = bindings }
    let chain depth last (one: Value -> Value) from =
        [ for i in 1 .. depth -> from + i, (if i = depth then last else one (Unbound (from + i + 1))) ]
    let compareUnder one depth last1 last2 =
        under (Map.ofList (chain depth last1 one 0 @ chain depth last2 one 1000000)) (Unbound 1) (Unbound 1000001)
    for name, one, depth in [ "deep", (fun v -> Str ("s", [ v ])), 200000
                              "shared", (fun v -> Str ("g", [ v; v ])), 60
                              "shared lists", (fun v -> VList [ v; v ]), 60
                              "shared tails", (fun v -> Str ("[|]", [ v; v ])), 60 ] do
        assertTrue (sprintf "compareTerms: %s terms" name)
                   (compareUnder one depth (Atom "a") (Atom "a") = 0 && compareUnder one depth (Atom "a") (Atom "b") < 0
                    && compareUnder one depth (Atom "b") (Atom "a") > 0)
    let n = 200000
    let items = [ for i in 1 .. n -> Integer i ]
    let cells = Map.ofList [ for i in 1 .. n + 1 -> i, (if i > n then Atom "[]" else Str ("[|]", [ Integer i; Unbound (i + 1) ])) ]
    assertTrue "compareTerms: a long list in both forms"
               (under cells (Unbound 1) (VList items) = 0 && under cells (VList (items @ [ Integer 1 ])) (Unbound 1) > 0)
    assertTrue "sortTerms: a long list of equal items" (sortTerms (mkEmptyState ()) true (List.replicate n (Atom "a")) = [ Atom "a" ])

// Terms that hold themselves. They are equal if they differ nowhere. If not, they
// have the order of the first place from the left where they differ, and no order
// if there is no first one.
let scenario_compare_cyclic_terms () =
    let f a b = Str ("f", [ a; b ])
    let cell h t = Str ("[|]", [ h; t ])
    let v = Unbound
    let a = Atom "a"
    let loops =
        Map.ofList
            [ // f(f(..., 1), 1) in three ways, one with 2 on the second level, one with 2.
              1, f (v 1) (Integer 1); 2, f (f (v 2) (Integer 1)) (Integer 1); 3, f (v 9) (Integer 1); 9, v 1
              4, f (f (v 4) (Integer 2)) (Integer 1); 5, f (v 5) (Integer 2)
              // [a, a, ...] in three ways, and with a b in the third place.
              10, cell a (v 10); 11, cell a (cell a (v 11)); 12, cell a (v 13); 13, cell a (v 12)
              14, cell a (cell a (cell (Atom "b") (v 14)))
              // L = [a, L] as a VList and as cells; M = [a, M, b].
              20, VList [ a; v 20 ]; 21, cell a (cell (v 21) (Atom "[]")); 22, VList [ a; cell a (cell (v 22) (VList [])) ]
              23, VList [ a; v 23; Atom "b" ]; 24, VList [ a; v 20; Atom "b" ]; 25, cell a (cell (v 20) (cell (Atom "c") (VList []))) ]
    let compareTwo x y = tryCompareTerms loops (v x) (v y)
    let holds name x y expected =
        assertTrue (sprintf "compareTerms, cyclic: %s" name) (compareTwo x y = ValueSome expected && compareTwo y x = ValueSome (-expected))
    for x, y in [ 1, 2; 1, 3; 2, 3; 10, 11; 10, 12; 11, 12; 20, 21; 20, 22; 21, 22 ] do
        holds (sprintf "%d equals %d" x y) x y 0
    // Every b is after a place where both have an a.
    holds "a, a, ... is below a, a, b, ..." 10 14 -1
    holds "the same cyclic part, then b and c" 24 25 -1
    holds "[a, L] is below [a, L, b]" 20 24 -1
    for x, y in [ 1, 4; 1, 5; 4, 5; 2, 5 ] do
        assertTrue (sprintf "compareTerms, cyclic: %d and %d have no first place" x y)
                   (compareTwo x y = ValueNone && compareTwo y x = ValueNone)
    let raises work =
        try work () |> ignore; false
        with WamException (Str ("error", [ Str ("representation_error", [ Atom "cyclic_term" ]); Unbound id ])) -> id >= 0
    let s = { mkEmptyState () with WsBindings = loops }
    assertTrue "compareTerms, cyclic: no order is an error" (raises (fun () -> compareTerms s (v 1) (v 5)))
    assertTrue "sortTerms, cyclic: no order is an error" (raises (fun () -> sortTerms s false [ v 5; Integer 1; v 1 ]))
    assertTrue "termEqual, cyclic: no order is not equal" (not (termEqual (v 1) (v 5) s) && termEqual (v 1) (v 2) s)

// Random systems of cyclic terms, as in A = f(A, C), B = f(D, 0), C = f(B, B), ...,
// with lists in both forms and aliases. Where there is an order it is a true one.
let scenario_compare_cyclic_random () =
    let random = System.Random 7
    let roots = 7
    let wrong = ResizeArray<string>()
    let mutable equal, ordered, without = 0, 0, 0
    let sorts = [| 0; 0 |]
    let check name bindings =
        let c = Array2D.init roots roots (fun i j -> tryCompareTerms bindings (Unbound (i + 1)) (Unbound (j + 1)))
        for i in 0 .. roots - 1 do
            if c.[i, i] <> ValueSome 0 then wrong.Add(name + ": not equal to itself")
            for j in 0 .. roots - 1 do
                match c.[i, j], c.[j, i] with
                | ValueNone, ValueNone -> without <- without + 1
                | ValueSome x, ValueSome y when sign x = -(sign y) -> if x = 0 then equal <- equal + 1 else ordered <- ordered + 1
                | _ -> wrong.Add(name + ": not the other way round")
                for k in 0 .. roots - 1 do
                    match c.[i, j], c.[j, k] with
                    // Equal terms are alike to every other.
                    | ValueSome 0, other when ValueOption.map sign other <> ValueOption.map sign c.[i, k] -> wrong.Add(name + ": equal, but not alike")
                    | ValueSome x, ValueSome y when x <= 0 && y <= 0 && x + y < 0 ->
                        match c.[i, k] with
                        | ValueSome z when z < 0 -> ()
                        | _ -> wrong.Add(name + ": not transitive")
                    | _ -> ()
        // To sort them is an error if two of them have no order, whichever way they
        // stood before, as a sort has to compare the ones that get next to each other.
        let s = { mkEmptyState () with WsBindings = bindings }
        let isError = c |> Seq.cast<int voption> |> Seq.contains ValueNone
        let items = Integer 1 :: List.init roots (fun i -> Unbound (i + 1))
        let orders =
            [ for unique in [ false; true ] ->
                [ for _ in 1 .. 4 ->
                    try Some (sortTerms s unique (List.sortBy (fun _ -> random.Next()) items))
                    with WamException _ -> None ] ]
        for sorted in orders do
            let alike = function
                | Some xs, Some ys -> List.length xs = List.length ys && List.forall2 (fun x y -> termEqual x y s) xs ys
                | None, None -> true
                | _ -> false
            if sorted |> List.exists (fun result -> Option.isNone result <> isError) then wrong.Add(name + ": sort and compare do not agree")
            elif sorted |> List.exists (fun result -> not (alike (sorted.Head, result))) then wrong.Add(name + ": sorts in two ways")
            sorts.[if isError then 1 else 0] <- sorts.[if isError then 1 else 0] + 1
    // The system that showed that a plain walk goes round in a circle.
    let f a b = Str ("f", [ a; b ])
    let v = Unbound
    check "C, E, D" (Map.ofList [ 1, f (v 1) (v 3); 2, f (v 4) (Integer 0); 3, f (v 2) (v 2); 4, f (v 5) (v 2); 5, f (v 3) (v 1); 6, v 3; 7, v 5 ])
    for round in 1 .. 1000 do
        let part () = if random.Next 5 = 0 then Integer (random.Next 2) else v (1 + random.Next roots)
        let term i =
            match random.Next 8 with
            | 0 -> VList [ part (); part () ]
            | 1 -> VList [ part () ]
            | 2 -> Str ("[|]", [ part (); Str ("[|]", [ part (); Atom "[]" ]) ])
            | 3 -> Str ("[|]", [ part (); part () ])
            | 4 when i > 1 -> v (1 + random.Next(i - 1))
            | 5 -> f (f (part ()) (part ())) (part ())
            | _ -> f (part ()) (part ())
        check (sprintf "system %d" round) (Map.ofList [ for i in 1 .. roots -> i, term i ])
    assertTrue (sprintf "compareTerms, cyclic: %d systems wrong, %s" (wrong |> Seq.distinctBy (fun w -> w.Split(':').[0]) |> Seq.length) (String.concat "; " (Seq.truncate 3 wrong))) (wrong.Count = 0)
    assertTrue (sprintf "compareTerms, cyclic: all three kinds (%d equal, %d in order, %d without)" equal ordered without)
               (equal > 1000 && ordered > 1000 && without > 1000)
    assertTrue (sprintf "sortTerms, cyclic: %d sorts, and %d that are an error" sorts.[0] sorts.[1]) (sorts.[0] > 100 && sorts.[1] > 100)

// -- Scenario 5: derefVar follows the binding chain ------------------------

let scenario_deref_var () =
    let bs = Map.ofList [ (1, Unbound 2); (2, Atom "x") ]
    assertTrue "derefVar: 1 -> 2 -> Atom \"x\""
               (derefVar bs (Unbound 1) = Atom "x")
    assertTrue "derefVar: non-Unbound passthrough"
               (derefVar bs (Atom "y") = Atom "y")
    assertTrue "derefVar: unbound stays Unbound"
               (derefVar Map.empty (Unbound 99) = Unbound 99)

// -- Scenario 6: enumerateParBranches walks Par* chains --------------------

let scenario_enumerate_par_branches () =
    // PC 0: ParTryMeElsePc 3   (branch 1 entry at PC 1)
    // PC 1: Proceed             (branch 1 body)
    // PC 2: (unused)
    // PC 3: ParTrustMe          (last branch entry at PC 4)
    // PC 4: Proceed             (branch 2 body)
    let code = [|
        ParTryMeElsePc 3      // PC 0
        Proceed                // PC 1
        Proceed                // PC 2
        ParTrustMe             // PC 3
        Proceed                // PC 4
    |]
    let ctx = mkContext code Map.empty
    let branches = enumerateParBranches ctx 0 3
    assertTrue "enumerateParBranches: yields both branch entry PCs"
               (branches = [1; 4])

    // 3-branch chain via ParRetryMeElsePc in the middle.
    let code3 = [|
        ParTryMeElsePc 3      // PC 0
        Proceed                // PC 1 (branch 1)
        Proceed                // PC 2
        ParRetryMeElsePc 5    // PC 3
        Proceed                // PC 4 (branch 2)
        ParTrustMe             // PC 5
        Proceed                // PC 6 (branch 3)
    |]
    let ctx3 = mkContext code3 Map.empty
    let branches3 = enumerateParBranches ctx3 0 3
    assertTrue "enumerateParBranches: 3-branch chain via ParRetryMeElsePc"
               (branches3 = [1; 4; 6])

// -- Scenario 7: Try/Trust backtracking via run ----------------------------

let scenario_backtrack_run () =
    // Two-clause predicate emulating:
    //   p(a). p(b).
    // Layout:
    //   PC 0: TryMeElsePc 3       — push CP for clause 2
    //   PC 1: GetConstant (Atom "a", 1)
    //   PC 2: Proceed
    //   PC 3: TrustMe             — pop CP (last clause)
    //   PC 4: GetConstant (Atom "b", 1)
    //   PC 5: Proceed
    let code = [|
        TryMeElsePc 3
        GetConstant (Atom "a", 1)
        Proceed
        TrustMe
        GetConstant (Atom "b", 1)
        Proceed
    |]
    let ctx = mkContext code Map.empty
    // Query: p(b) — should succeed on clause 2 via backtrack.
    let regs = Array.create MaxRegs (Unbound -1)
    regs.[1] <- Atom "b"
    let s0 = { mkEmptyState () with WsPC = 1; WsCP = 0; WsRegs = regs }
    // Drive the first try: GetConstant a fails -> backtrack to clause 2.
    // Use run to exercise the full backtracking machinery, NOT just one
    // step.  But run terminates on WsPC = 0, so we'd need a sentinel.
    // Instead, just check that backtrack works on a single failure:
    match step ctx s0 (TryMeElsePc 3) with
    | Some s1 ->
        // First clause head: GetConstant a vs Atom "b" -> mismatch -> None.
        let s2 = { s1 with WsPC = 1 }
        match step ctx s2 code.[1] with
        | None ->
            // Now backtrack.
            match backtrack s2 with
            | Some s3 ->
                assertTrue "Backtrack: returns to clause 2 (PC = 3)"
                           (s3.WsPC = 3)
                // Restored regs from CP snapshot
                assertTrue "Backtrack: regs restored"
                           (s3.WsRegs.[1] = Atom "b")
            | None ->
                assertTrue "Backtrack should succeed" false
        | Some _ ->
            assertTrue "GetConstant (mismatch) should fail" false
    | None ->
        assertTrue "TryMeElsePc should succeed" false

// -- Scenario 8: unifyVal binds and trails ---------------------------------

let scenario_unify_val () =
    let s0 = mkEmptyState ()
    // unifyVal (Unbound 1) (Atom "x") s0 should bind 1 -> Atom "x"
    match unifyVal (Unbound 1) (Atom "x") s0 with
    | Some s1 ->
        assertTrue "unifyVal: bindings[1] = Atom \"x\""
                   (Map.tryFind 1 s1.WsBindings = Some (Atom "x"))
        assertTrue "unifyVal: trail entry created"
                   (s1.WsTrailLen = 1)
    | None ->
        assertTrue "unifyVal (Unbound, Atom) should succeed" false

    // unifyVal (Atom "x") (Atom "y") s0 should fail
    match unifyVal (Atom "x") (Atom "y") s0 with
    | Some _ ->
        assertTrue "unifyVal (Atom x, Atom y) should fail" false
    | None ->
        assertTrue "unifyVal (Atom x, Atom y): returns None" true

// -- Scenario 9: PutStructureDyn (Phase-I specialized instruction) ---------

let scenario_put_structure_dyn () =
    // PutStructureDyn nameReg=1 arityReg=2 targetReg=3
    // A1 = Atom "foo", A2 = Integer 2  =>  WsBuilder = BuildStruct ("foo", 3, 2, [])
    let code = [| PutStructureDyn (1, 2, 3) |]
    let ctx = mkContext code Map.empty
    let regs = Array.create MaxRegs (Unbound -1)
    regs.[1] <- Atom "foo"
    regs.[2] <- Integer 2
    let s0 = { mkEmptyState () with WsRegs = regs }
    match step ctx s0 code.[0] with
    | Some s ->
        assertTrue "PutStructureDyn: PC advanced" (s.WsPC = 1)
        match s.WsBuilder with
        | Some (BuildStruct (fn, reg, arity, args)) ->
            assertTrue "PutStructureDyn: builder functor = \"foo\"" (fn = "foo")
            assertTrue "PutStructureDyn: builder target reg = 3" (reg = 3)
            assertTrue "PutStructureDyn: builder arity = 2" (arity = 2)
            assertTrue "PutStructureDyn: builder args = []" (args = [])
        | _ ->
            assertTrue "PutStructureDyn: builder should be BuildStruct" false
    | None ->
        assertTrue "PutStructureDyn should succeed with Atom + non-neg Integer" false

    // Negative arity: should fail.
    let regs2 = Array.create MaxRegs (Unbound -1)
    regs2.[1] <- Atom "foo"
    regs2.[2] <- Integer -1
    let s0b = { mkEmptyState () with WsRegs = regs2 }
    match step ctx s0b code.[0] with
    | Some _ ->
        assertTrue "PutStructureDyn: negative arity should fail" false
    | None ->
        assertTrue "PutStructureDyn: negative arity returns None" true

    // Non-Atom name: should fail.
    let regs3 = Array.create MaxRegs (Unbound -1)
    regs3.[1] <- Integer 42
    regs3.[2] <- Integer 0
    let s0c = { mkEmptyState () with WsRegs = regs3 }
    match step ctx s0c code.[0] with
    | Some _ ->
        assertTrue "PutStructureDyn: non-Atom name should fail" false
    | None ->
        assertTrue "PutStructureDyn: non-Atom name returns None" true

// -- Scenario 9b: which old register value a built term is bound to --------

let scenario_build_target_occupant () =
    // Each run builds a one-argument term into a register that holds the
    // unbound variable 7, and returns what 7 is bound to afterwards.
    let run (instr: Instruction) (tail: Instruction list) (reg: int) =
        let code = List.toArray (instr :: tail)
        let ctx = mkContext code Map.empty
        let regs = Array.create MaxRegs (Unbound -1)
        regs.[1] <- Atom "g"
        regs.[2] <- Integer 1
        regs.[reg] <- Unbound 7
        let s0 = { mkEmptyState () with WsRegs = regs }
        let final =
            Array.fold (fun st i -> Option.bind (fun s -> step ctx s i) st) (Some s0) code
        match final with
        | Some s -> Some (Map.tryFind 7 s.WsBindings, s.WsRegs.[reg])
        | None   -> None
    let one = [SetConstant (Atom "a")]
    let two = [SetConstant (Atom "a"); SetConstant (Atom "[]")]
    let g = Str ("g", [Atom "a"])
    let l = VList [Atom "a"]
    // A register, Put: 7 is an old argument, and stays unbound.
    assertTrue "PutStructure A3: old argument stays unbound"
               (run (PutStructure ("g", 3, 1)) one 3 = Some (None, g))
    assertTrue "PutList A3: old argument stays unbound"
               (run (PutList 3) two 3 = Some (None, l))
    // X register, Put: 7 is the placeholder of an outer term.
    assertTrue "PutStructure X4: placeholder is bound"
               (run (PutStructure ("g", 104, 1)) one 104 = Some (Some g, g))
    assertTrue "PutList X4: placeholder is bound"
               (run (PutList 104) two 104 = Some (Some l, l))
    // X register, PutStructureDyn: the target is new, so 7 is left over.
    assertTrue "PutStructureDyn X4: old value stays unbound"
               (run (PutStructureDyn (1, 2, 104)) one 104 = Some (None, g))
    // A register, Get in write mode: 7 is the argument being matched.
    assertTrue "GetStructure A3: argument is bound"
               (run (GetStructure ("g", 1, 3)) [UnifyConstant (Atom "a")] 3 = Some (Some g, g))
    assertTrue "GetList A3: argument is bound"
               (run (GetList 3) [UnifyConstant (Atom "a"); UnifyConstant (Atom "[]")] 3 = Some (Some l, l))

    // The remaining checks keep the whole state. Register numbers: A1-A99
    // are 1-99, X1-X99 are 101-199, Y1-Y99 are 201-299.
    let steps (code: Instruction list) (s0: WamState) =
        let arr = List.toArray code
        let ctx = mkContext arr Map.empty
        Array.fold (fun st i -> Option.bind (fun s -> step ctx s i) st) (Some s0) arr
    let start () =
        let regs = Array.create MaxRegs (Unbound -1)
        regs.[3] <- Unbound 7
        regs.[105] <- Unbound 7
        { mkEmptyState () with WsRegs = regs }
    let bound (s: WamState) = Map.tryFind 7 s.WsBindings

    // Y register, Put: a placeholder too, kept in the environment frame.
    let y =
        steps [Allocate] (start ())
        |> Option.map (putReg 201 (Unbound 7))
        |> Option.bind (steps [PutStructure ("g", 201, 1); SetConstant (Atom "a")])
    assertTrue "PutStructure Y1: placeholder is bound"
               (match y with
                | Some s -> bound s = Some g && getReg 201 s = Some g
                | None   -> false)

    // The old argument of A3 is also in X5 and inside the new term. It must
    // stay free there, and can be bound afterwards.
    let build = [PutStructure ("g", 3, 2); SetValue 105; SetConstant (Atom "b")]
    let term = Str ("g", [Unbound 7; Atom "b"])
    match steps build (start ()) with
    | Some s ->
        assertTrue "Put A3 with an alias inside: A3 holds the term" (s.WsRegs.[3] = term)
        assertTrue "Put A3 with an alias inside: alias stays free"
                   (bound s = None && getReg 105 s = Some (Unbound 7))
        match steps [GetConstant (Atom "c", 105)] s with
        | Some s2 ->
            assertTrue "Put A3 with an alias inside: alias can be bound later"
                       (getReg 105 s2 = Some (Atom "c") && bound s2 = Some (Atom "c"))
        | None ->
            assertTrue "GetConstant on the alias should succeed" false
    | None ->
        assertTrue "Put A3 with an alias inside should succeed" false

    // Backtracking to a choice point made after the build finds the new term
    // in A3, not the old argument.
    match steps (build @ [TryMeElsePc 1; PutConstant (Atom "z", 3)]) (start ()) |> Option.bind backtrack with
    | Some s ->
        assertTrue "Backtrack to after the Put: A3 holds the term, old argument free"
                   (s.WsRegs.[3] = term && bound s = None)
    | None ->
        assertTrue "Backtrack to after the Put should succeed" false
    // Backtracking to one made before it finds the old argument, still free.
    match steps (TryMeElsePc 1 :: build) (start ()) |> Option.bind backtrack with
    | Some s ->
        assertTrue "Backtrack to before the Put: A3 holds the old argument, free"
                   (s.WsRegs.[3] = Unbound 7 && bound s = None)
    | None ->
        assertTrue "Backtrack to before the Put should succeed" false

// -- Scenario 10: Arg (specialized arg/3) ----------------------------------

let scenario_arg_specialized () =
    // Arg 2 tReg=1 aReg=2 on a Str ("foo", [Atom "a"; Atom "b"; Atom "c"])
    // should extract Atom "b" into register 2.
    let code = [| Arg (2, 1, 2) |]
    let ctx = mkContext code Map.empty
    let regs = Array.create MaxRegs (Unbound -1)
    regs.[1] <- Str ("foo", [Atom "a"; Atom "b"; Atom "c"])
    let s0 = { mkEmptyState () with WsRegs = regs }
    match step ctx s0 code.[0] with
    | Some s ->
        assertTrue "Arg: PC advanced" (s.WsPC = 1)
        assertTrue "Arg: aReg = 2nd subterm (Atom \"b\")"
                   (s.WsRegs.[2] = Atom "b")
    | None ->
        assertTrue "Arg should succeed on Str + valid N" false

    // VList head-or-tail virtualization: N=1 head, N=2 tail
    let codeHead = [| Arg (1, 1, 2) |]
    let regsH = Array.create MaxRegs (Unbound -1)
    regsH.[1] <- VList [Atom "h"; Atom "t1"; Atom "t2"]
    let s0H = { mkEmptyState () with WsRegs = regsH }
    let ctxH = mkContext codeHead Map.empty
    match step ctxH s0H codeHead.[0] with
    | Some s ->
        assertTrue "Arg: VList N=1 head"
                   (s.WsRegs.[2] = Atom "h")
    | None ->
        assertTrue "Arg should succeed for VList N=1" false

    let codeTail = [| Arg (2, 1, 2) |]
    let regsT = Array.create MaxRegs (Unbound -1)
    regsT.[1] <- VList [Atom "h"; Atom "t1"; Atom "t2"]
    let s0T = { mkEmptyState () with WsRegs = regsT }
    let ctxT = mkContext codeTail Map.empty
    match step ctxT s0T codeTail.[0] with
    | Some s ->
        assertTrue "Arg: VList N=2 tail (VList [t1; t2])"
                   (s.WsRegs.[2] = VList [Atom "t1"; Atom "t2"])
    | None ->
        assertTrue "Arg should succeed for VList N=2" false

    // Out-of-range N: should fail.
    let codeOOR = [| Arg (5, 1, 2) |]
    let regsOOR = Array.create MaxRegs (Unbound -1)
    regsOOR.[1] <- Str ("foo", [Atom "a"; Atom "b"])
    let s0OOR = { mkEmptyState () with WsRegs = regsOOR }
    let ctxOOR = mkContext codeOOR Map.empty
    match step ctxOOR s0OOR codeOOR.[0] with
    | Some _ ->
        assertTrue "Arg: out-of-range N should fail" false
    | None ->
        assertTrue "Arg: out-of-range N returns None" true

    // The result register is unified with the argument. Variable 7 is in the
    // term g(7, b), 8 in the result, and both ways to call arg/3 are run: the
    // instruction, and the builtin with its position in A1.
    let ways =
        [ "Arg", 3, 4, Arg (1, 3, 4)
          "Arg into Y1", 3, 201, Arg (1, 3, 201)
          "arg/3", 2, 3, BuiltinCall ("arg/3", 3) ]
    let term = Str ("f", [Str ("g", [Unbound 7; Atom "b"])])
    for (name, tReg, resReg, instr) in ways do
        let run (t: Value) (result: Value) (bindings: Map<int, Value>) =
            let ctx = mkContext [| instr |] Map.empty
            let regs = Array.create MaxRegs (Unbound -1)
            regs.[1] <- Integer 1
            regs.[tReg] <- t
            let s0 = { mkEmptyState () with WsRegs = regs; WsBindings = bindings }
            step ctx (putReg resReg result s0) instr
        let get v (s: WamState) = derefVar s.WsBindings (Unbound v)
        match run term (Str ("g", [Atom "a"; Unbound 8])) Map.empty with
        | Some s ->
            assertTrue (name + ": both sides partly bound are unified")
                       (s.WsPC = 1 && get 7 s = Atom "a" && get 8 s = Atom "b")
            assertTrue (name + ": both bindings are on the trail")
                       (s.WsTrailLen = 2 && List.length s.WsTrail = 2)
        | None ->
            assertTrue (name + ": partly bound result should succeed") false
        // The argument got its value after the term was built.
        assertTrue (name + ": argument bound later matches")
                   (match run (Str ("f", [Unbound 7])) (Atom "a") (Map.ofList [7, Atom "a"]) with
                    | Some s -> s.WsPC = 1 && s.WsTrailLen = 0
                    | None   -> false)
        // The result is the argument's own variable. Bound to itself it would
        // make derefVar loop, so look at the map and not through it.
        assertTrue (name + ": own variable stays free")
                   (match run (Str ("f", [Unbound 7])) (Unbound 7) Map.empty with
                    | Some s -> s.WsPC = 1 && Map.isEmpty s.WsBindings
                    | None   -> false)
        assertTrue (name + ": mismatch fails")
                   (Option.isNone (run term (Str ("g", [Atom "a"; Atom "c"])) Map.empty))

// -- Scenario 10b: builtins that unify their result (bindOutput) -----------

let scenario_builtin_output_unify () =
    let start (args: Value list) =
        let regs = Array.create MaxRegs (Unbound -1)
        args |> List.iteri (fun i v -> regs.[i + 1] <- v)
        { mkEmptyState () with WsRegs = regs }
    let call name (s0: WamState) =
        let instr = BuiltinCall (name, 3)
        step (mkContext [| instr |] Map.empty) s0 instr
    let get v (s: WamState) = derefVar s.WsBindings (Unbound v)
    let noSelfTrail (s: WamState) =
        List.length s.WsTrail = s.WsTrailLen
        && s.WsBindings |> Map.forall (fun v value -> value <> Unbound v)

    // select(X, [a, b, c], Rest), X = 7 and the variable in Rest = 8. All the
    // answers by backtracking, in order. The first one comes from the builtin
    // and the others from its choice point (SelectRetry).
    let answers rest =
        let rec redo (so: WamState option) acc =
            match so with
            | Some s when List.length acc < 10 ->
                redo (backtrack s) ((get 7 s, get 8 s, s.WsPC, s.WsTrailLen, noSelfTrail s) :: acc)
            | _ -> List.rev acc
        redo (call "select/3" (start [Unbound 7; VList [Atom "a"; Atom "b"; Atom "c"]; rest])) []
    // The rejected X = a leaves no binding and no trail entry behind.
    assertTrue "select/3, Rest = [a, Y]: exactly (b, c) and (c, b)"
               (answers (VList [Atom "a"; Unbound 8]) =
                    [ Atom "b", Atom "c", 1, 2, true
                      Atom "c", Atom "b", 1, 2, true ])
    assertTrue "select/3, Rest = [Y, b]: only (c, a)"
               (answers (VList [Unbound 8; Atom "b"]) = [ Atom "c", Atom "a", 1, 2, true ])
    assertTrue "select/3, Rest = [Y, Y]: no answer"
               (answers (VList [Unbound 8; Unbound 8]) = [])

    // Two results that are the same variable: the second one is unified with
    // the value that the first one just got.
    assertTrue "functor(0, N, N): N = 0, PC advanced once"
               (match call "functor/3" (start [Integer 0; Unbound 7; Unbound 7]) with
                | Some s -> get 7 s = Integer 0 && s.WsPC = 1 && s.WsTrailLen = 1 && noSelfTrail s
                | None   -> false)
    let s0 = start [Str ("f", [Atom "a"]); Unbound 7; Unbound 7]
    assertTrue "functor(f(a), N, N): fails, N stays free"
               (Option.isNone (call "functor/3" s0)
                && get 7 s0 = Unbound 7 && s0.WsRegs.[2] = Unbound 7 && s0.WsRegs.[3] = Unbound 7
                && s0.WsTrailLen = 0)

    // A result register that was never set still fails.
    assertTrue "arg/3: unset result register fails"
               (Option.isNone (call "arg/3" (start [Integer 1; Str ("f", [Atom "a"])])))

// -- Scenario 11: NotMemberList (Phase-I) ----------------------------------

let scenario_not_member_list () =
    // NotMemberList xReg=1 lReg=2 with X = Atom "z", L = [a, b, c]
    // -> succeed (z not in list).
    let code = [| NotMemberList (1, 2) |]
    let ctx = mkContext code Map.empty
    let regsOK = Array.create MaxRegs (Unbound -1)
    regsOK.[1] <- Atom "z"
    regsOK.[2] <- VList [Atom "a"; Atom "b"; Atom "c"]
    let s0OK = { mkEmptyState () with WsRegs = regsOK }
    match step ctx s0OK code.[0] with
    | Some s ->
        assertTrue "NotMemberList: X not in list -> success"
                   (s.WsPC = 1)
    | None ->
        assertTrue "NotMemberList: X not in list should succeed" false

    // X = Atom "b" is in [a, b, c] -> fail.
    let regsBad = Array.create MaxRegs (Unbound -1)
    regsBad.[1] <- Atom "b"
    regsBad.[2] <- VList [Atom "a"; Atom "b"; Atom "c"]
    let s0Bad = { mkEmptyState () with WsRegs = regsBad }
    match step ctx s0Bad code.[0] with
    | Some _ ->
        assertTrue "NotMemberList: X in list should fail" false
    | None ->
        assertTrue "NotMemberList: X in list returns None" true

// -- Scenario 12: NotMemberConstAtoms (Phase-I) -----------------------------

let scenario_not_member_const_atoms () =
    // X = Atom "z" not in [a; b; c] -> succeed.
    let code = [| NotMemberConstAtoms (1, ["a"; "b"; "c"]) |]
    let ctx = mkContext code Map.empty
    let regs1 = Array.create MaxRegs (Unbound -1)
    regs1.[1] <- Atom "z"
    let s1 = { mkEmptyState () with WsRegs = regs1 }
    match step ctx s1 code.[0] with
    | Some _ ->
        assertTrue "NotMemberConstAtoms: Atom \"z\" notin [a;b;c]" true
    | None ->
        assertTrue "NotMemberConstAtoms (z): should succeed" false

    // X = Atom "b" is in the list -> fail.
    let regs2 = Array.create MaxRegs (Unbound -1)
    regs2.[1] <- Atom "b"
    let s2 = { mkEmptyState () with WsRegs = regs2 }
    match step ctx s2 code.[0] with
    | Some _ ->
        assertTrue "NotMemberConstAtoms: Atom \"b\" in list should fail" false
    | None ->
        assertTrue "NotMemberConstAtoms (b): returns None" true

    // Non-atom ground (Integer): cannot unify with atoms -> succeed.
    let regs3 = Array.create MaxRegs (Unbound -1)
    regs3.[1] <- Integer 42
    let s3 = { mkEmptyState () with WsRegs = regs3 }
    match step ctx s3 code.[0] with
    | Some _ ->
        assertTrue "NotMemberConstAtoms: Integer can't unify with atoms" true
    | None ->
        assertTrue "NotMemberConstAtoms (Integer): should succeed" false

    // Unbound: could-unify -> fail (matches Prolog \+ member(X, [a,b,c])
    // when X is unbound).  Use a non-sentinel register slot first.
    let regs4 = Array.create MaxRegs (Unbound -1)
    regs4.[1] <- Unbound 100  // not the -1 sentinel
    let s4 = { mkEmptyState () with WsRegs = regs4 }
    match step ctx s4 code.[0] with
    | Some _ ->
        assertTrue "NotMemberConstAtoms: Unbound should fail (could-unify)" false
    | None ->
        assertTrue "NotMemberConstAtoms (Unbound): returns None" true

// -- Scenario 13: VSet family (BuildEmptySet / SetInsert / NotMemberSet) ---

let scenario_vset_family () =
    // BuildEmptySet 1 -> WsRegs.[1] = VSet (empty Set<string>)
    let code1 = [| BuildEmptySet 1 |]
    let ctx1 = mkContext code1 Map.empty
    let s0 = mkEmptyState ()
    match step ctx1 s0 code1.[0] with
    | Some s ->
        assertTrue "BuildEmptySet: WsRegs[1] = VSet Set.empty"
                   (s.WsRegs.[1] = VSet Set.empty)
    | None ->
        assertTrue "BuildEmptySet should succeed" false

    // SetInsert elem=2, in=1, out=3 on (VSet {}) -> VSet {"x"}
    let code2 = [| SetInsert (2, 1, 3) |]
    let ctx2 = mkContext code2 Map.empty
    let regs2 = Array.create MaxRegs (Unbound -1)
    regs2.[1] <- VSet Set.empty
    regs2.[2] <- Atom "x"
    let s2 = { mkEmptyState () with WsRegs = regs2 }
    match step ctx2 s2 code2.[0] with
    | Some s ->
        assertTrue "SetInsert: outReg = VSet {\"x\"}"
                   (s.WsRegs.[3] = VSet (Set.ofList ["x"]))
    | None ->
        assertTrue "SetInsert should succeed on Atom + VSet" false

    // NotMemberSet: elem=1, set=2 with set = {"a"; "b"} and elem = "z"
    // -> succeed (z not in set).
    let code3 = [| NotMemberSet (1, 2) |]
    let ctx3 = mkContext code3 Map.empty
    let regs3 = Array.create MaxRegs (Unbound -1)
    regs3.[1] <- Atom "z"
    regs3.[2] <- VSet (Set.ofList ["a"; "b"])
    let s3 = { mkEmptyState () with WsRegs = regs3 }
    match step ctx3 s3 code3.[0] with
    | Some _ ->
        assertTrue "NotMemberSet: \"z\" notin {\"a\";\"b\"} -> success" true
    | None ->
        assertTrue "NotMemberSet (z): should succeed" false

    // elem = "a" IS in the set -> fail.
    let regs4 = Array.create MaxRegs (Unbound -1)
    regs4.[1] <- Atom "a"
    regs4.[2] <- VSet (Set.ofList ["a"; "b"])
    let s4 = { mkEmptyState () with WsRegs = regs4 }
    match step ctx3 s4 code3.[0] with
    | Some _ ->
        assertTrue "NotMemberSet: \"a\" in set should fail" false
    | None ->
        assertTrue "NotMemberSet (a): returns None" true

// -- Scenario 14: runNegationParallel end-to-end ---------------------------
//
// Builds a Par* chain inside a context with labels so \+/1 routes through
// runNegationParallel.  The "goal" is a 3-branch chain where every branch
// dead-ends via Fail; expected: negation succeeds (no branch goal succeeded).

let scenario_run_negation_parallel_all_fail () =
    // Labels: "g/0" -> PC 0 (the ParTryMeElsePc).
    // PC 0: ParTryMeElsePc 3
    // PC 1: Fail
    // PC 2: Proceed  (unreachable past Fail)
    // PC 3: ParRetryMeElsePc 5
    // PC 4: Fail
    // PC 5: ParTrustMe
    // PC 6: Fail
    let code = [|
        ParTryMeElsePc 3         // 0
        Fail                      // 1
        Proceed                   // 2
        ParRetryMeElsePc 5       // 3
        Fail                      // 4
        ParTrustMe                // 5
        Fail                      // 6
    |]
    let labels = Map.ofList [ ("g/0", 0) ]
    let ctx = mkContext code labels
    let s0 = mkEmptyState ()
    // runNegationParallel directly: all branches Fail -> false (no goal
    // succeeded -> \+ would succeed).
    let anySucceeded = runNegationParallel ctx s0 0 3
    assertTrue "runNegationParallel: all-Fail chain => false (negation succeeds)"
               (anySucceeded = false)

let scenario_run_negation_parallel_one_succeeds () =
    // Same shape but the second branch reaches Proceed.
    // PC 0: ParTryMeElsePc 3
    // PC 1: Fail
    // PC 2: (filler)
    // PC 3: ParRetryMeElsePc 5
    // PC 4: Proceed              // <-- this branch succeeds
    // PC 5: ParTrustMe
    // PC 6: Fail
    let code = [|
        ParTryMeElsePc 3
        Fail
        Proceed
        ParRetryMeElsePc 5
        Proceed
        ParTrustMe
        Fail
    |]
    let labels = Map.ofList [ ("g/0", 0) ]
    let ctx = mkContext code labels
    let s0 = mkEmptyState ()
    let anySucceeded = runNegationParallel ctx s0 0 3
    assertTrue "runNegationParallel: one-Proceed branch => true (negation fails)"
               (anySucceeded = true)

// -- Scenario 15: ParTryMeElsePc OUTSIDE an aggregate aliases to sequential
//
// forkOrSequential checks for a forkable aggregate frame in WsCPs; absent
// one, it falls back to the sequential TryMeElse step.  This scenario
// locks in that contract.

let scenario_par_step_aliases_to_sequential () =
    let code = [| ParTryMeElsePc 99 |]
    let ctx = mkContext code Map.empty
    let s0 = mkEmptyState ()
    match step ctx s0 code.[0] with
    | Some s ->
        assertTrue "ParTryMeElsePc (no agg frame): PC advanced"
                   (s.WsPC = 1)
        assertTrue "ParTryMeElsePc (no agg frame): one CP pushed"
                   (s.WsCPsLen = 1)
        match s.WsCPs with
        | cp :: _ ->
            assertTrue "ParTryMeElsePc (no agg frame): CP next PC = else target"
                       (cp.CpNextPC = 99)
        | [] ->
            assertTrue "ParTryMeElsePc: CP list should be non-empty" false
    | None ->
        assertTrue "ParTryMeElsePc should succeed" false

// -- Scenario 16: inferMergeStrategy + isForkableStrategy ------------------

let scenario_merge_strategy_helpers () =
    assertTrue "inferMergeStrategy: \"sum\" -> MergeSum"
               (inferMergeStrategy "sum" = MergeSum)
    assertTrue "inferMergeStrategy: \"count\" -> MergeCount"
               (inferMergeStrategy "count" = MergeCount)
    assertTrue "inferMergeStrategy: \"bag\" -> MergeBag"
               (inferMergeStrategy "bag" = MergeBag)
    assertTrue "inferMergeStrategy: \"set\" -> MergeSet"
               (inferMergeStrategy "set" = MergeSet)
    assertTrue "inferMergeStrategy: \"findall\" -> MergeFindall"
               (inferMergeStrategy "findall" = MergeFindall)
    assertTrue "inferMergeStrategy: \"collect\" -> MergeFindall (alias)"
               (inferMergeStrategy "collect" = MergeFindall)
    assertTrue "inferMergeStrategy: unknown -> MergeSequential"
               (inferMergeStrategy "unknown_strategy" = MergeSequential)
    assertTrue "isForkableStrategy: MergeSum"     (isForkableStrategy MergeSum)
    assertTrue "isForkableStrategy: MergeCount"   (isForkableStrategy MergeCount)
    assertTrue "isForkableStrategy: MergeBag"     (isForkableStrategy MergeBag)
    assertTrue "isForkableStrategy: MergeSet"     (isForkableStrategy MergeSet)
    assertTrue "isForkableStrategy: MergeFindall" (isForkableStrategy MergeFindall)
    assertTrue "isForkableStrategy: MergeSequential -> false"
               (not (isForkableStrategy MergeSequential))

// -- Scenario 17: combineParBranchResults per-strategy semantics ----------

let scenario_combine_par_branch_results () =
    // Sum: numeric sum, demotes to Integer when whole.
    let sumResult = combineParBranchResults MergeSum [Integer 1; Integer 2; Integer 3]
    assertTrue "combineParBranchResults sum [1; 2; 3] = Integer 6"
               (sumResult = Integer 6)
    // Count: sum of per-branch counts.
    let countResult = combineParBranchResults MergeCount [Integer 1; Integer 1; Integer 1]
    assertTrue "combineParBranchResults count [1; 1; 1] = Integer 3"
               (countResult = Integer 3)
    // Bag: concat of per-branch VLists.
    let bagResult =
        combineParBranchResults MergeBag
            [VList [Atom "a"; Atom "b"]; VList [Atom "c"]]
    let bagExpected = VList [Atom "a"; Atom "b"; Atom "c"]
    assertTrue "combineParBranchResults bag [[a;b]; [c]] = VList [a;b;c]"
               (bagResult = bagExpected)
    // Set: dedup'd concat.
    let setResult =
        combineParBranchResults MergeSet
            [VList [Atom "a"; Atom "b"]; VList [Atom "b"; Atom "c"]]
    let setExpected = VList [Atom "a"; Atom "b"; Atom "c"]
    assertTrue "combineParBranchResults set [[a;b]; [b;c]] = VList [a;b;c] (dedup)"
               (setResult = setExpected)
    // Findall: same as bag (preserves order + duplicates).
    let findallResult =
        combineParBranchResults MergeFindall
            [VList [Atom "a"]; VList [Atom "a"]; VList [Atom "b"]]
    let findallExpected = VList [Atom "a"; Atom "a"; Atom "b"]
    assertTrue "combineParBranchResults findall [[a]; [a]; [b]] = VList [a;a;b]"
               (findallResult = findallExpected)

// -- Scenario 18: findEndAggregate finds the matching EndAggregate --------

let scenario_find_end_aggregate () =
    let code = [|
        BeginAggregate ("sum", 2, 1)   // PC 0
        ParTryMeElsePc 3               // PC 1
        BeginAggregate ("count", 4, 3) // PC 2
        EndAggregate 4                  // PC 3
        ParTrustMe                      // PC 4
        EndAggregate 2                  // PC 5
        Proceed                         // PC 6 — where the outer one goes on
    |]
    let ctx = mkContext code Map.empty
    assertTrue "findEndAggregate: skips the aggregate inside the goal"
               (findEndAggregate ctx 0 = 6)
    assertTrue "findEndAggregate: the inner aggregate has its own"
               (findEndAggregate ctx 2 = 4)
    // No EndAggregate: PC 0 would end the clause with success, so it stops.
    let unmatched = mkContext [| BeginAggregate ("sum", 2, 1); Proceed |] Map.empty
    let refused =
        try
            step unmatched (mkEmptyState ()) unmatched.WcCode.[0] |> ignore
            false
        with _ -> true
    assertTrue "BeginAggregate without EndAggregate: refused" refused

// -- Scenario 19: removeNearestAggFrame drops the nearest agg-frame CP ----

let scenario_remove_nearest_agg_frame () =
    let plainCP : ChoicePoint = {
        CpNextPC = 10; CpRegs = Array.empty; CpStack = []
        CpCP = 0; CpTrailLen = 0; CpHeapLen = 0
        CpBindings = Map.empty; CpCutBar = 0
        CpB0Stack = []
        CpCatchers = []
        CpLevels   = []
        CpAggFrame = None; CpBuiltin = None }
    let aggCP : ChoicePoint = {
        plainCP with CpAggFrame = Some { AggType = "sum"; AggValReg = 2
                                         AggResReg = 1; AggReturnPC = 0; AggOuterAccum = []
                                         AggMergeStrategy = MergeSum } }
    let cps = [plainCP; aggCP; plainCP]
    let trimmed = removeNearestAggFrame cps
    assertTrue "removeNearestAggFrame: drops the aggregate-frame CP"
               (List.length trimmed = 2)
    assertTrue "removeNearestAggFrame: neither remaining CP has an AggFrame"
               (trimmed |> List.forall (fun cp -> cp.CpAggFrame.IsNone))

// -- Scenario 20: forkOrSequential dispatches forkable vs sequential -----
//
// Inside a non-forkable (MergeSequential) aggregate frame, ParTryMeElsePc
// must still fall back to sequential TryMeElse semantics (a CP gets pushed,
// PC advances past the Par* instruction).  No aggregate frame at all =>
// same fallback.  Inside a forkable aggregate, the fallback only kicks in
// if branch count < forkMinBranches (= 3).

let scenario_par_step_inside_sequential_aggregate () =
    let code = [| ParTryMeElsePc 99 |]
    let ctx = mkContext code Map.empty
    let aggCP : ChoicePoint = {
        CpNextPC = 0; CpRegs = Array.empty; CpStack = []
        CpCP = 0; CpTrailLen = 0; CpHeapLen = 0
        CpBindings = Map.empty; CpCutBar = 0
        CpB0Stack = []
        CpCatchers = []
        CpLevels   = []
        CpAggFrame = Some { AggType = "unknown"; AggValReg = 2
                            AggResReg = 1; AggReturnPC = 0; AggOuterAccum = []
                            AggMergeStrategy = MergeSequential }
        CpBuiltin = None }
    let s0 = { mkEmptyState () with WsCPs = [aggCP]; WsCPsLen = 1 }
    match step ctx s0 code.[0] with
    | Some s ->
        assertTrue "ParTryMeElsePc (MergeSequential agg): fallback adds 1 CP"
                   (s.WsCPsLen = 2)
    | None ->
        assertTrue "ParTryMeElsePc inside agg should succeed" false

// -- Scenarios 21-23: end-to-end forkParBranches via run ------------------
//
// Drive the full BeginAggregate -> ParTryMeElsePc -> branch chain ->
// EndAggregate cycle through `run`, asserting on the aggregated result.
// This is the first test that exercises forkOrSequential's fork path
// from start to finish — earlier scenarios only unit-tested the helpers.
//
// IMPORTANT: AggResReg must be initialized to `Unbound vid` (a real
// var ID, not the -1 sentinel) BEFORE BeginAggregate fires, otherwise
// finalizeAggregate's `match resVal with | Some (Unbound vid) -> ...`
// arm doesn't bind anything (the sentinel branch via getReg returns
// None, falling through to the no-op `| _ ->` case).  In real Prolog
// codegen, the caller does this via a PutVariable that precedes the
// aggregate's BeginAggregate.
//
// Layout (PCs are positions in the WcCode array):
//   PC 0: BeginAggregate "sum" 2 1
//   PC 1: ParTryMeElsePc 5       -- forkable point; 3 branches
//   PC 2: PutConstant (Integer 10) 2   -- branch 1 body
//   PC 3: EndAggregate 2          -- finalize per-branch (AggReturnPC = 4)
//   PC 4: Proceed                 -- fork's post-EndAgg continuation
//   PC 5: ParRetryMeElsePc 9      -- branch 2 entry = 6
//   PC 6: PutConstant (Integer 20) 2
//   PC 7: EndAggregate 2
//   PC 8: Proceed
//   PC 9: ParTrustMe              -- branch 3 entry = 10
//   PC 10: PutConstant (Integer 30) 2
//   PC 11: EndAggregate 2
//   PC 12: Proceed
//
// Expected: WsRegs.[1] = Integer 60 (10 + 20 + 30) after run halts.

// mkResRegState returns a state with the result register at `resReg`
// initialized to Unbound 100 (a real var id) and WsPC = 1.  PC 0 is
// `run`'s halt sentinel, so all WAM layouts must start their first
// real instruction at PC 1 (or higher).
let mkResRegState (resReg: int) =
    let r = Array.create MaxRegs (Unbound -1)
    r.[resReg] <- Unbound 100   // valid Unbound vid for finalizeAggregate
    { mkEmptyState () with WsRegs = r; WsVarCounter = 101; WsPC = 1 }

let scenario_fork_sum_via_run () =
    let code = [|
        Proceed                         // PC 0 — unused (halt sentinel)
        BeginAggregate ("sum", 2, 1)   // PC 1
        ParTryMeElsePc 6                // PC 2 — elsePC = 6
        PutConstant (Integer 10, 2)    // PC 3 — branch 1 body
        EndAggregate 2                  // PC 4
        Proceed                         // PC 5 — branch 1 halts (AggReturnPC = 5)
        ParRetryMeElsePc 10             // PC 6 — branch 2 entry = 7
        PutConstant (Integer 20, 2)    // PC 7
        EndAggregate 2                  // PC 8
        Proceed                         // PC 9
        ParTrustMe                      // PC 10 — branch 3 entry = 11
        PutConstant (Integer 30, 2)    // PC 11
        EndAggregate 2                  // PC 12
        Proceed                         // PC 13
    |]
    let ctx = mkContext code Map.empty
    let s0 = mkResRegState 1
    match run ctx s0 with
    | Some sf ->
        let actual = derefVar sf.WsBindings sf.WsRegs.[1]
        assertTrue "fork sum via run: AggResReg (deref'd) = Integer 60 (10+20+30)"
                   (actual = Integer 60)
    | None ->
        assertTrue "fork sum via run should succeed" false

let scenario_fork_count_via_run () =
    // aggType = "count".  Each branch's EndAggregate finalizes a count
    // of 1 (one value pushed); fork combines via MergeCount which sums
    // per-branch counts => Integer 3.
    let code = [|
        Proceed                              // PC 0 — halt sentinel
        BeginAggregate ("count", 2, 1)      // PC 1
        ParTryMeElsePc 6                     // PC 2
        PutConstant (Integer 10, 2)         // PC 3
        EndAggregate 2                       // PC 4
        Proceed                              // PC 5
        ParRetryMeElsePc 10                  // PC 6
        PutConstant (Integer 20, 2)         // PC 7
        EndAggregate 2                       // PC 8
        Proceed                              // PC 9
        ParTrustMe                           // PC 10
        PutConstant (Integer 30, 2)         // PC 11
        EndAggregate 2                       // PC 12
        Proceed                              // PC 13
    |]
    let ctx = mkContext code Map.empty
    let s0 = mkResRegState 1
    match run ctx s0 with
    | Some sf ->
        let actual = derefVar sf.WsBindings sf.WsRegs.[1]
        assertTrue "fork count via run: AggResReg = Integer 3 (3 branches)"
                   (actual = Integer 3)
    | None ->
        assertTrue "fork count via run should succeed" false

let scenario_fork_bag_via_run () =
    // aggType = "bag".  Each branch's EndAggregate finalizes a one-
    // element VList [Integer X]; fork concats them.
    let code = [|
        Proceed                              // PC 0
        BeginAggregate ("bag", 2, 1)
        ParTryMeElsePc 6
        PutConstant (Integer 10, 2)
        EndAggregate 2
        Proceed
        ParRetryMeElsePc 10
        PutConstant (Integer 20, 2)
        EndAggregate 2
        Proceed
        ParTrustMe
        PutConstant (Integer 30, 2)
        EndAggregate 2
        Proceed
    |]
    let ctx = mkContext code Map.empty
    let s0 = mkResRegState 1
    let expected = VList [Integer 10; Integer 20; Integer 30]
    match run ctx s0 with
    | Some sf ->
        let actual = derefVar sf.WsBindings sf.WsRegs.[1]
        assertTrue "fork bag via run: AggResReg = VList [10; 20; 30]"
                   (actual = expected)
    | None ->
        assertTrue "fork bag via run should succeed" false

// The branches number their variables from the same counter, and bind them in
// states of their own.  Three answers f(g(_)): whole, with three variables.
let scenario_fork_terms_via_run () =
    let branch = [ PutStructure ("f", 2, 1); SetVariable 105; PutStructure ("g", 105, 1); SetVariable 106
                   EndAggregate 2; Proceed ]
    let code =
        [ [ Proceed; BeginAggregate ("bag", 2, 1); ParTryMeElsePc 9 ]; branch
          [ ParRetryMeElsePc 16 ]; branch; [ ParTrustMe ]; branch ]
        |> List.concat |> List.toArray
    // A state for each run, as registers are written in place.  Once is not enough:
    // branches that share something go wrong only now and then.
    let answer _ =
        match run (mkContext code Map.empty) (mkResRegState 1) with
        | Some sf ->
            match derefVar sf.WsBindings sf.WsRegs.[1] with
            | VList [ Str ("f", [ Str ("g", [ Unbound a ]) ]); Str ("f", [ Str ("g", [ Unbound b ]) ])
                      Str ("f", [ Str ("g", [ Unbound c ]) ]) ]
                when List.length (List.distinct [ a; b; c ]) = 3
                     && List.forall (fun v -> v > 100 && v < sf.WsVarCounter && not (sf.WsBindings.ContainsKey v)) [ a; b; c ] -> None
            | other -> Some (sprintf "%A" other)
        | None -> Some "no answer"
    let wrong = List.init 2000 answer |> List.choose id
    assertTrue (sprintf "fork terms via run: %d of 2000 wrong, %s" (List.length wrong) (String.concat " " (List.truncate 1 wrong)))
               (List.isEmpty wrong)

// Each branch puts its own number in X1 and, a thousand steps later, wants the number of
// the next branch there.  None succeeds, unless they write in the same registers.
let scenario_negation_own_registers () =
    let branch n =
        [ GetVariable (101, n + 1) ] @ List.replicate 997 (GetVariable (102, 1))
        @ [ GetConstant (Integer ((n + 1) % 3), 101); Proceed ]
    let code = [ [ ParTryMeElsePc 1001 ]; branch 0; [ ParRetryMeElsePc 2002 ]; branch 1; [ ParTrustMe ]; branch 2 ]
               |> List.concat |> List.toArray
    let ctx = mkContext code Map.empty
    let start _ =
        let s = mkEmptyState ()
        for n in 0 .. 2 do s.WsRegs.[n + 1] <- Integer n
        s
    let wrong = List.init 500 (fun i -> runNegationParallel ctx (start i) 0 1001) |> List.filter id
    assertTrue (sprintf "runNegationParallel: %d of 500 wrong, as branches share registers" (List.length wrong)) (List.isEmpty wrong)

// The answers of the branches are one set: in order, and each once.
let scenario_fork_set_via_run () =
    let branch n = [ PutConstant (n, 2); EndAggregate 2; Proceed ]
    let lst = VList [ Integer 1 ]
    let code =
        [ [ Proceed; BeginAggregate ("set", 2, 1); ParTryMeElsePc 6 ]; branch lst; [ ParRetryMeElsePc 10 ]; branch (Atom "b")
          [ ParRetryMeElsePc 14 ]; branch (Str ("[|]", [ Integer 1; Atom "[]" ])); [ ParTrustMe ]; branch (Integer 7) ]
        |> List.concat |> List.toArray
    match run (mkContext code Map.empty) (mkResRegState 1) with
    | Some sf -> assertTrue (sprintf "fork set via run: %A" sf.WsRegs.[1])
                            (derefVar sf.WsBindings sf.WsRegs.[1] = VList [ Integer 7; Atom "b"; lst ])
    | None -> assertTrue "fork set via run should succeed" false

// -- Scenario 23b: copyTerm --------------------------------------------------

let scenario_copy_term () =
    let bound = Map.ofList [ 1, Str ("g", [ Unbound 2; Unbound 3 ]); 2, Atom "a"; 5, Unbound 6
                             7, Str ("[|]", [ Integer 2; Unbound 8 ]); 8, VList [ Integer 3 ] ]
    let s = { mkEmptyState () with WsBindings = bound; WsVarCounter = 50 }
    let check name v expected taken =
        let copy, s1 = copyTerm v s
        assertTrue ("copyTerm: " + name) (copy = expected && s1.WsVarCounter = 50 + taken)
    check "an atom" (Unbound 2) (Atom "a") 0
    check "what is bound inside, at any depth" (Str ("f", [ Unbound 1 ])) (Str ("f", [ Str ("g", [ Atom "a"; Unbound 50 ]) ])) 1
    check "one new variable for each, aliases too"
          (Str ("h", [ Unbound 3; Unbound 5; Unbound 6; Unbound 3 ]))
          (Str ("h", [ Unbound 50; Unbound 51; Unbound 51; Unbound 50 ])) 2
    check "a list in two forms" (Str ("[|]", [ Unbound 2; Unbound 7 ])) (VList [ Atom "a"; Integer 2; Integer 3 ]) 0
    check "an open list" (Str ("[|]", [ Unbound 3; Unbound 4 ])) (Str ("[|]", [ Unbound 50; Unbound 51 ])) 2
    check "items of a list" (VList [ Unbound 1; Unbound 3 ])
          (VList [ Str ("g", [ Atom "a"; Unbound 50 ]); Unbound 50 ]) 1
    // A variable for each level, then a term that holds itself.
    let depth = 200000
    let deep = Map.ofList [ for i in 1 .. depth -> i, (if i = depth then Atom "end" else Str ("s", [ Unbound (i + 1) ])) ]
    let rec levels n v =
        match v with
        | Str ("s", [ v ]) -> levels (n + 1) v
        | Atom "end" -> n
        | _ -> -1
    let copy, _ = copyTerm (Unbound 1) { s with WsBindings = deep }
    assertTrue "copyTerm: a deep term" (levels 0 copy = depth - 1)
    // Each level occurs more than once in the next one: 2^60 paths, 60 terms.
    for name, both in [ "a term", (fun v -> Str ("g", [ v; v ])); "a list", (fun v -> VList [ v; v ])
                        "a tail", (fun v -> Str ("[|]", [ v; v ])); "a wide term", (fun v -> Str ("w", List.replicate 50 v)) ] do
        let shared = Map.ofList [ for i in 1 .. 60 -> i, (if i = 60 then VList [ Unbound 99 ] else both (Unbound (i + 1))) ]
        let rec left n v =
            match v with
            | VList [ Unbound 200 ] -> n
            | Str (_, v :: _) | VList (v :: _) -> left (n + 1) v
            | _ -> -1
        let once, s1 = copyTerm (Unbound 1) { s with WsBindings = shared; WsVarCounter = 200 }
        // The copy has no bound variable left, and still shares its parts.
        let twice, _ = copyTerm (Str ("f", [ once; once ])) { s1 with WsVarCounter = 200 }
        assertTrue (sprintf "copyTerm: %s that shares its parts" name) (left 0 once = 59 && left 0 twice = 60)
    for name, loop in [ "a list", Str ("[|]", [ Atom "a"; Unbound 1 ]); "a term", Str ("f", [ Unbound 1; Unbound 1 ]) ] do
        let caught =
            try copyTerm (Unbound 1) { s with WsBindings = Map.ofList [ 1, loop ] } |> ignore; None
            with WamException ball -> Some ball
        match caught with
        | Some (Str ("error", [ Str ("representation_error", [ Atom "cyclic_term" ]); _ ])) ->
            assertTrue (sprintf "copyTerm: %s that holds itself is an error" name) true
        | other -> assertTrue (sprintf "copyTerm: %s that holds itself: %A" name other) false

// -- Scenario 24: forkOrSequential dispatch for non-forkable strategy -----
//
// aggType = "unknown" → MergeSequential → not forkable.  We don't
// drive full run here because the multi-branch SEQUENTIAL dispatch
// path via Par* aliasing has a deeper issue (RetryMeElse modifies the
// top CP, but backtrack already popped it — leaving the agg frame as
// the modified target).  That's a pre-existing bug outside this PR's
// scope.  Instead we verify the DISPATCH DECISION: after the ParTryMeElsePc
// step in an "unknown" aggregate, the agg frame should still be on
// WsCPs (fork didn't consume it) AND a new TryMeElsePc CP should be on
// top (the sequential fallback pushed one).

let scenario_fork_sequential_fallback_dispatch () =
    // aggType = "unknown" → MergeSequential → not forkable.  We verify
    // the DISPATCH DECISION: after the ParTryMeElsePc step in an
    // "unknown" aggregate, the agg frame should still be on WsCPs (fork
    // didn't consume it) AND a new TryMeElsePc CP should be on top
    // (the sequential fallback pushed one).
    //
    // (Driving the full multi-branch sequential WAM via `run` exposes a
    // pre-existing bug — RetryMeElse modifies the top CP, but backtrack
    // already popped it — leaving the agg frame as the modified target.
    // Out of scope for this PR; tested at the dispatch level instead.)
    let code = [|
        Proceed                             // PC 0 — halt sentinel
        BeginAggregate ("unknown", 2, 1)   // PC 1
        ParTryMeElsePc 4                    // PC 2 — elsePC = 4
        Proceed                             // PC 3 — branch 1 placeholder
        EndAggregate 2                      // PC 4
    |]
    let ctx = mkContext code Map.empty
    let s0 = mkResRegState 1
    // Step BeginAggregate (PC 1), then ParTryMeElsePc (PC 2).
    match step ctx s0 code.[1] with
    | Some s1 ->
        // After BeginAggregate: WsCPs = [aggCP], WsCPsLen = 1.
        assertTrue "BeginAggregate (unknown): pushes aggCP"
                   (s1.WsCPsLen = 1)
        match step ctx s1 code.[2] with
        | Some s2 ->
            // After ParTryMeElsePc on non-forkable agg: fallback pushed
            // a TryMeElsePc CP => 2 CPs total.
            assertTrue "ParTryMeElsePc (MergeSequential agg): fallback pushes a 2nd CP"
                       (s2.WsCPsLen = 2)
            assertTrue "ParTryMeElsePc (MergeSequential agg): top CP is non-agg (TryMeElse fallback)"
                       (s2.WsCPs.Head.CpAggFrame.IsNone)
            assertTrue "ParTryMeElsePc (MergeSequential agg): agg frame still present below"
                       (s2.WsCPs |> List.exists (fun cp -> cp.CpAggFrame.IsSome))
        | None ->
            assertTrue "ParTryMeElsePc should not fail" false
    | None ->
        assertTrue "BeginAggregate should not fail" false

// -- Scenario 25: forkOrSequential dispatch below forkMinBranches ---------
//
// 2 branches: forkable strategy but |branches| = 2 < forkMinBranches (3),
// so falls back to sequential.  Same dispatch-level assertion as scenario 24.

let scenario_fork_below_min_branches_dispatch () =
    let code = [|
        Proceed                             // PC 0
        BeginAggregate ("sum", 2, 1)       // PC 1
        ParTryMeElsePc 5                    // PC 2 — only 2 branches (entry 3 + entry 6)
        Proceed                             // PC 3
        Proceed                             // PC 4
        ParTrustMe                          // PC 5
        Proceed                             // PC 6
        EndAggregate 2                      // PC 7
    |]
    let ctx = mkContext code Map.empty
    let s0 = mkResRegState 1
    match step ctx s0 code.[1] with
    | Some s1 ->
        match step ctx s1 code.[2] with
        | Some s2 ->
            // enumerateParBranches returns [3; 6] (length 2 < 3 threshold).
            assertTrue "ParTryMeElsePc (below threshold): fallback pushes TryMeElsePc CP"
                       (s2.WsCPsLen = 2)
            assertTrue "ParTryMeElsePc (below threshold): top CP is non-agg"
                       (s2.WsCPs.Head.CpAggFrame.IsNone)
        | None ->
            assertTrue "ParTryMeElsePc should not fail (below threshold)" false
    | None ->
        assertTrue "BeginAggregate should not fail" false

// -- The choice point of a clause chain ------------------------------------
//
// retry_me_else / trust_me and retry / trust work on the choice point that
// their chain pushed.  With any other on top, or none, they stop the program.
// A switch that jumps to such a clause gives the call one of its own and
// leaves the caller's as it is.

let mkCP (nextPC: int) (aggFrame: AggFrame option) (builtin: BuiltinState option) : ChoicePoint =
    { CpNextPC   = nextPC
      CpRegs     = Array.create MaxRegs (Unbound -1)
      CpStack    = []
      CpCP       = 0
      CpTrailLen = 0
      CpHeapLen  = 0
      CpBindings = Map.empty
      CpCutBar   = 0
      CpB0Stack  = []
      CpCatchers = []
      CpLevels   = []
      CpAggFrame = aggFrame
      CpBuiltin  = builtin }

let withCPs (cps: ChoicePoint list) =
    { mkEmptyState () with WsPC = 1; WsCPs = cps; WsCPsLen = List.length cps }

let scenario_chain_choice_point () =
    let ctx = mkContext [| Fail; Fail; Fail; Fail |] (Map.ofList [ ("next", 3) ])
    let aggregate =
        { AggType = "findall"; AggValReg = 1; AggResReg = 2; AggReturnPC = 3
          AggOuterAccum = []; AggMergeStrategy = MergeFindall }
    let chainOps =
        [ TrustMe; RetryMeElse "next"; RetryMeElsePc 3
          ParTrustMe; ParRetryMeElse "next"; ParRetryMeElsePc 3
          Trust "next"; TrustPc 3; Retry "next"; RetryPc 3 ]
    let caller = mkCP 9 None None
    let foreign =
        [ "no choice point", []
          "an aggregate", [ mkCP 0 (Some aggregate) None; caller ]
          "a builtin", [ mkCP 0 None (Some (FactRetry (1, [ "b" ], 3))); caller ] ]
    for name, cps in foreign do
        let refused op =
            try step ctx (withCPs cps) op |> ignore; false
            with Failure message -> message.Contains "choice point of its chain"
        assertTrue (sprintf "Clause chain: refuses %s" name) (List.forall refused chainOps)
    let own = mkCP 2 None None
    let nextPCs op =
        step ctx (withCPs [ own; caller ]) op
        |> Option.map (fun s -> s.WsPC, s.WsCPsLen, s.WsCPs |> List.map (fun cp -> cp.CpNextPC))
    assertTrue "Clause chain: trust takes its own choice point off"
               (nextPCs TrustMe = Some (2, 1, [ 9 ]) && nextPCs (TrustPc 3) = Some (3, 1, [ 9 ])
                && nextPCs (Trust "next") = Some (3, 1, [ 9 ]))
    assertTrue "Clause chain: retry_me_else moves its own choice point on"
               (nextPCs (RetryMeElsePc 3) = Some (2, 2, [ 3; 9 ])
                && nextPCs (RetryMeElse "next") = Some (2, 2, [ 3; 9 ]))
    assertTrue "Clause chain: retry moves its own choice point on"
               (nextPCs (RetryPc 3) = Some (3, 2, [ 2; 9 ])
                && nextPCs (Retry "next") = Some (3, 2, [ 2; 9 ]))

let scenario_catch_invariants () =
    let ctx = mkContext [| Fail; Proceed |] Map.empty
    let caller = withCPs [ mkCP 9 None None ]
    let called = callGoal (Str ("=", [ Integer 1; Integer 1 ])) (Some (Unbound 7, Atom "true")) caller
    let entered = (runGoal ctx called).Value
    assertTrue "Catch: a builtin goal ends at goalEnd, in its frame"
               (entered.WsPC = goalEnd && entered.WsCatchers.Length = 1 && entered.WsCatchers.Head.CfSteps.IsEmpty)
    let ended = run { ctx with WcCode = [| Fail; Execute "none/0" |] } { entered with WsCPs = []; WsCPsLen = 0 }
    assertTrue "Catch: run ends the goal and goes on after the catch" (ended = None)
    assertTrue "Catch: the end of a goal takes its frame off"
               (let ended = (runGoal ctx entered).Value in ended.WsPC = 1 && List.isEmpty ended.WsCatchers)
    let refused (part: string) action =
        try action () |> ignore; false
        with Failure message -> message.Contains part
    // -1 stands for a label that is not found, goalEnd - 1 is for builtins.
    for pc in [ -1; goalEnd - 1; -100 ] do
        assertTrue (sprintf "Catch: PC %d is not the end of a goal" pc)
                   (refused "no instruction at PC" (fun () -> run ctx { entered with WsPC = pc }))
    let ball = Atom "ball"
    assertTrue "Catch: a throw goes back to the call"
               (let s = (runGoal ctx (recover ball entered)).Value in s.WsPC = 1 && s.WsCPsLen = 1 && List.isEmpty s.WsCatchers)
    let lost = "lost the choice points of its caller"
    assertTrue "Catch: refuses a stack without the caller's choice points"
               (refused lost (fun () -> recover ball { entered with WsCPs = []; WsCPsLen = 0 }))
    assertTrue "Catch: refuses a stack with others in their place"
               (refused lost (fun () -> recover ball { entered with WsCPs = [ mkCP 9 None None ] }))

let scenario_called_terms () =
    let ctx = mkContext [| Fail; Fail |] Map.empty
    let caller = mkCP 9 None None
    let start = withCPs [ caller ]
    let conj a b = Str (",", [ a; b ])
    let equal a b = Str ("=", [ a; b ])
    // The state after the goal, or None when it has no answer.
    let rec solve (s: WamState) =
        if s.WsPC <> goalEnd then Some s
        else runGoal ctx s |> Option.bind solve
    let call goal = solve (callGoal goal None start)
    let failing = equal (Integer 1) (Integer 2)
    let holds goal = match call goal with Some s -> s.WsPC = start.WsPC | None -> false
    assertTrue "Called term: goes on where its caller does, with the caller's choice point"
               (match call (conj (equal (Unbound 5) (Integer 3)) (Atom "true")) with
                | Some s -> s.WsPC = start.WsPC && s.WsCatchers.IsEmpty && s.WsStack = start.WsStack
                            && derefVar s.WsBindings (Unbound 5) = Integer 3
                            && s.WsCPsLen = 1 && System.Object.ReferenceEquals(s.WsCPs, start.WsCPs)
                | None -> false)
    // A step that fails comes back to what the ones before it left.
    let either a b = Str (";", [ a; b ])
    let ifElse c t e = either (Str ("->", [ c; t ])) e
    let is n = equal (Unbound 5) (Integer n)
    let answer goal = call goal |> Option.map (fun s -> derefVar s.WsBindings (Unbound 5), s.WsCPsLen)
    assertTrue "Called term: the second arm after a first that fails at once" (answer (either failing (is 2)) = Some (Integer 2, 1))
    assertTrue "Called term: a first arm keeps the second" (answer (either (is 1) (is 2)) = Some (Integer 1, 2))
    assertTrue "Called term: a commit takes the else part and what the condition left"
               (answer (ifElse (either (is 1) (is 2)) (Atom "true") (is 3)) = Some (Integer 1, 1))
    assertTrue "Called term: the else part" (answer (ifElse failing (is 1) (is 3)) = Some (Integer 3, 1))
    assertTrue "Called term: a cut takes the choice points of the goal, not the caller's"
               (answer (conj (either (is 1) (is 2)) (Atom "!")) = Some (Integer 1, 1))
    assertTrue "Called term: negation"
               (holds (Str ("\\+", [ failing ])) && not (holds (Str ("\\+", [ conj (is 1) (Atom "true") ]))))
    // The builtin, which looks through a list itself when all is atomic.
    let notMember needle items =
        let s = { start with WsBindings = Map.ofList [ (5, Integer 1) ] }
        s.WsRegs.[1] <- Str ("member", [ needle; VList items ])
        step ctx s (BuiltinCall ("\\+/1", 1)) |> Option.bind solve
        // Without an answer it goes back to the caller's choice point.
        |> Option.exists (fun after -> after.WsPC = start.WsPC + 1)
    let f v = Str ("f", [ v ])
    assertTrue "Called term: \\+ member(X, L)"
               (notMember (Integer 4) [ Integer 1; Atom "a" ] && not (notMember (Atom "a") [ Integer 1; Atom "a" ])
                && notMember (f (Integer 2)) [ f (Unbound 5) ] && not (notMember (f (Integer 1)) [ f (Unbound 5) ])
                && not (notMember (Unbound 6) [ Integer 1 ]))
    // rel/2 is a predicate of alpha, only/1 one of user.
    let modules =
        mkContext [| Fail; Proceed |] (Map.ofList [ for name in [ "rel/2"; "alpha:rel/2"; "only/1"; "user:only/1" ] -> name, 1 ])
    let inM m goal = Str (":", [ m; goal ])
    let enters goal =
        try (runGoal modules (callGoal goal None start)).Value.WsPC = 1
        with Failure message when message.Contains "of another module" -> false
    let rel, only = Str ("rel", [ Atom "k" ]), Atom "only"
    let add goal = Str ("call", [ goal; Unbound 8 ])
    let alpha, beta, user = Atom "alpha", Atom "beta", Atom "user"
    assertTrue "Called term: a module name that is that of the predicate, or none"
               ([ add (inM alpha rel); add rel; add (inM user only); add only; inM beta (add (inM alpha rel)); inM alpha (Str ("once", [ add rel ])) ]
                |> List.forall enters)
    assertTrue "Called term: stops for a predicate of another module"
               ([ add (inM beta rel); add (inM user rel); add (inM alpha only); inM alpha (add (inM beta rel)); inM beta (Str ("once", [ add rel ]))
                  Str ("->", [ Atom "true"; inM beta (add rel) ]) ]
                |> List.forall (enters >> not))
    assertTrue "Called term: a builtin is in every module" (holds (inM (Atom "m") (conj (inM (Atom "n") (is 1)) (is 1))))
    let thrown goal = try call goal |> ignore; None with WamException (Str ("error", [ e; _ ])) -> Some e
    let mixed = conj failing (Integer 1)
    assertTrue "Called term: a module name has to be one"
               (thrown (inM (Unbound 9) (is 1)) = Some (Atom "instantiation_error") && thrown (add (inM (Unbound 9) only)) = Some (Atom "instantiation_error")
                && thrown (conj failing (inM (Integer 1) (is 1))) = Some (Str ("type_error", [ Atom "module"; Integer 1 ])))
    assertTrue "Called term: not callable, before any of it runs"
               (thrown mixed = Some (Str ("type_error", [ Atom "callable"; mixed ])) && thrown (Unbound 5) = Some (Atom "instantiation_error"))
    assertTrue "Called term: an aggregate stops with an error"
               (try call (Str ("findall", [ Unbound 5; Atom "true"; Unbound 6 ])) |> ignore; false
                with Failure message -> message.Contains "cannot call findall/3")

let scenario_if_then_else_levels () =
    // PC 1 is the if-then-else, PC 3 the level of a cut in its condition.
    let code = [| Fail; GetLevel 201; TryMeElsePc 9; GetLevel 202; Fail; CutLevel 202; CutLevel 201; Fail; Fail; Fail |]
    let ctx = mkContext code Map.empty
    let frame = { EfSavedCP = 0; EfYRegs = Map.ofList [ (201, Atom "one"); (202, Atom "two") ]; EfSavedCutBar = 0 }
    let start = { withCPs [ mkCP 8 None None; mkCP 7 None None ] with WsStack = [ frame ] }
    let at pc s = (step ctx { s with WsPC = pc } code.[pc]).Value
    let tried = at 1 start
    assertTrue "Levels: get_level takes its try_me_else along"
               (tried.WsPC = 3 && tried.WsCPsLen = 3 && tried.WsCPs.Head.CpNextPC = 9)
    let entered = at 3 tried
    assertTrue "Levels: they leave the registers of the environment alone"
               (entered.WsStack = [ frame ] && entered.WsRegs = start.WsRegs)
    // What the condition leaves: choice points of calls, and one of a call with
    // an if-then-else of its own that has not committed.
    let below = pushClauseCP 6 (pushClauseCP 5 entered)
    assertTrue "Levels: a cut in the condition keeps the if-then-else"
               (let s = at 5 below in s.WsCPsLen = 3 && s.WsCPs.Head.CpNextPC = 9 && s.WsPC = 6)
    assertTrue "Levels: the commit goes back to before the if-then-else"
               (let s = at 6 below in s.WsCPsLen = 2 && System.Object.ReferenceEquals(s.WsCPs, start.WsCPs))
    let inner = at 1 below
    assertTrue "Levels: a cut takes the innermost level of its name"
               ((at 6 inner).WsCPsLen = below.WsCPsLen && (at 6 (at 6 inner)).WsCPsLen = 2)
    // Malformed code stops with an error, and leaves the state as it was.
    let refuses (text: string) pc (s: WamState) =
        let regs, cps = Array.copy s.WsRegs, s.WsCPs
        (try at pc s |> ignore; false with Failure message -> message.Contains text)
        && s.WsRegs = regs && System.Object.ReferenceEquals(s.WsCPs, cps)
    assertTrue "Levels: refuses a cut without a level"
               (refuses "no choice point of this clause has its level" 6 start)
    // A callee's clause starts here, and its caller has a level of the same name.
    let callee = { below with WsCutBar = below.WsCPsLen }
    assertTrue "Levels: refuses the level of a caller"
               (refuses "no choice point of this clause has its level" 6 callee)
    assertTrue "Levels: a callee's own level comes before its caller's"
               (let s = at 6 (at 1 callee) in s.WsCPsLen = below.WsCPsLen
                                              && System.Object.ReferenceEquals(s.WsCPs, below.WsCPs))
    let withLevel keep = { tried with WsCPs = { tried.WsCPs.Head with CpLevels = [ (201, keep) ] } :: tried.WsCPs.Tail }
    assertTrue "Levels: refuses a level that is not at its choice point"
               ([ 0; 1; 4 ] |> List.forall (fun keep -> refuses "on choice point 3" 6 (withLevel keep)))
    assertTrue "Levels: a condition's level needs the opening of its if-then-else on top"
               ([ start                                                  // no level
                  pushClauseCP 5 tried                                   // a clause of a call
                  { tried with WsCutBar = tried.WsCPsLen }               // the caller's
                  { tried with WsCPs = { tried.WsCPs.Head with CpBuiltin = Some (MemberRetry (1, [], 5)) } :: tried.WsCPs.Tail } ]
                |> List.forall (refuses "not in the condition" 3))
    assertTrue "Levels: refuses a get_level at the end of the code"
               (try step ctx { start with WsPC = code.Length - 1 } (GetLevel 201) |> ignore; false
                with Failure message -> message.Contains "no instruction after it")

let scenario_switch_into_chain () =
    let labels = Map.ofList [ ("second", 4); ("third", 6); ("body", 7) ]
    // PC 4 is the second clause of a chain and PC 6 the last.
    // The switch looks at argument `ai`. The other argument has a key of the
    // tables too, which must not count.
    let run ai retryOp trustOp switchOp key =
        let code = [| Fail; switchOp; TryMeElsePc 4; Proceed; retryOp; Proceed; trustOp; Proceed |]
        let ctx = mkContext code labels
        let caller = mkCP 9 None None
        let s0 = withCPs [ caller ]
        s0.WsRegs.[1] <- Atom "a"
        s0.WsRegs.[2] <- Atom "a"
        s0.WsRegs.[ai] <- key
        step ctx s0 switchOp
        |> Option.map (fun s ->
            s.WsPC, s.WsCPsLen, s.WsCPs |> List.map (fun cp -> cp.CpNextPC),
            System.Object.ReferenceEquals(List.last s.WsCPs, caller))
    let constants = Map.ofList [ (Integer 3, "second"); (Atom "3", "third"); (Atom "a", "body"); (Atom "d", "default") ]
    let structures = [| ("f/1", 4); ("g/1", 6) |]
    for ai in [ 1; 2 ] do
        for form, retryOp, trustOp in
            [ "label", RetryMeElse "third", TrustMe
              "PC", RetryMeElsePc 6, TrustMe
              "parallel", ParRetryMeElsePc 6, ParTrustMe ] do
            for name, switchOp in
                [ "SwitchOnConstant", SwitchOnConstant (constants, ai)
                  "SwitchOnConstantPc", SwitchOnConstantPc (constIndex labels constants, ai)
                  "SwitchOnTermPc", SwitchOnTermPc (constIndex labels constants, structures, 4, ai) ] do
                let enter = run ai retryOp trustOp switchOp
                assertTrue (sprintf "%s on A%d into a chain (%s): own choice point for retry_me_else" name ai form)
                           (enter (Integer 3) = Some (5, 2, [ 6; 9 ], true))
                assertTrue (sprintf "%s on A%d into a chain (%s): none for trust_me" name ai form)
                           (enter (Atom "3") = Some (7, 1, [ 9 ], true))
                let chain = Some (2, 1, [ 9 ], true)
                assertTrue (sprintf "%s on A%d (%s): to a clause body" name ai form)
                           (enter (Atom "a") = Some (7, 1, [ 9 ], true))
                assertTrue (sprintf "%s on A%d (%s): on to the chain for the first clause, a miss and a free key" name ai form)
                           ([ Atom "d"; Atom "z"; Integer 7; Unbound 5 ] |> List.forall (fun key -> enter key = chain))
        let enter = run ai (RetryMeElsePc 6) TrustMe (SwitchOnTermPc (constIndex labels constants, structures, 4, ai))
        assertTrue (sprintf "SwitchOnTermPc on A%d into a chain: a structure and a list" ai)
                   ([ Str ("f", [ Integer 1 ]); VList [ Integer 1 ] ]
                    |> List.forall (fun key -> enter key = Some (5, 2, [ 6; 9 ], true)))
        assertTrue (sprintf "SwitchOnTermPc on A%d into a chain: the last structure" ai)
                   (enter (Str ("g", [ Integer 1 ])) = Some (7, 1, [ 9 ], true))
        assertTrue (sprintf "SwitchOnTermPc on A%d: on to the chain for another arity and the empty list" ai)
                   ([ Str ("f", []); VList [] ] |> List.forall (fun key -> enter key = Some (2, 1, [ 9 ], true)))

[<EntryPoint>]
let main _argv =
    scenario_register_banks ()
    scenario_put_constant ()
    scenario_get_constant_match ()
    scenario_get_constant_mismatch ()
    scenario_proceed_returns_to_cp ()
    scenario_compare_terms ()
    scenario_compare_large_terms ()
    scenario_compare_cyclic_terms ()
    scenario_compare_cyclic_random ()
    scenario_deref_var ()
    scenario_enumerate_par_branches ()
    scenario_backtrack_run ()
    scenario_unify_val ()
    scenario_put_structure_dyn ()
    scenario_build_target_occupant ()
    scenario_arg_specialized ()
    scenario_builtin_output_unify ()
    scenario_not_member_list ()
    scenario_not_member_const_atoms ()
    scenario_vset_family ()
    scenario_run_negation_parallel_all_fail ()
    scenario_run_negation_parallel_one_succeeds ()
    scenario_par_step_aliases_to_sequential ()
    scenario_merge_strategy_helpers ()
    scenario_combine_par_branch_results ()
    scenario_find_end_aggregate ()
    scenario_remove_nearest_agg_frame ()
    scenario_par_step_inside_sequential_aggregate ()
    scenario_fork_sum_via_run ()
    scenario_fork_count_via_run ()
    scenario_fork_bag_via_run ()
    scenario_fork_terms_via_run ()
    scenario_negation_own_registers ()
    scenario_fork_set_via_run ()
    scenario_copy_term ()
    scenario_fork_sequential_fallback_dispatch ()
    scenario_fork_below_min_branches_dispatch ()
    scenario_chain_choice_point ()
    scenario_catch_invariants ()
    scenario_called_terms ()
    scenario_if_then_else_levels ()
    scenario_switch_into_chain ()
    let total = passes + fails
    printfn "RESULT %d/%d" passes total
    if fails > 0 then 1 else 0
