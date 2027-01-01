/// `<key> <A1> <A1> ...` for each one-argument predicate on the command line.
/// After an answer the driver backtracks into the machine, so no findall/3
/// takes part. `--builtins <name/arity> ...` prints instead what each builtin
/// does to the choice points and the PC. (Replaces the conformance entry point.)
let answers (key: string) : string list =
    let ctx = mkContext ()
    let s = mkState ()
    s.WsRegs.[1] <- Unbound 0
    let display v =
        match v with
        | Integer n -> string n
        | Atom a    -> a
        | other     -> (sprintf "%A" other).Replace(" ", "")
    let rec collect n result =
        match result with
        | Some _ when n = 100 -> [ "more" ]
        | Some (s: WamState) ->
            display (derefVar s.WsBindings (Unbound 0)) :: collect (n + 1) (backtrack s |> Option.bind (run ctx))
        | None -> []
    collect 0 (dispatchCall ctx key { s with WsVarCounter = 1 })

/// Runs `step` on the builtin with every combination of the sample arguments.
/// `ok` when each success goes on to the next instruction with the choice points
/// it came with, `choice` when one leaves more, `other` when one goes elsewhere,
/// `never` when none succeeds.
let builtin (key: string) : string =
    let ctx = mkContext ()
    let arity = int (key.Substring(key.LastIndexOf '/' + 1))
    let list = VList [ Integer 1; Atom "a"; Integer 1 ]
    let samples i =
        [ Unbound i; Integer 1; Integer 2; Float 1.5; Atom "a"; Atom "[]"; Atom "12"; list
          VList [ Unbound (i + 3); Atom "a" ]; Str ("f", [ Unbound (i + 6); Atom "a" ])
          Str ("[|]", [ Integer 1; Unbound (i + 9) ])
          Str ("+", [ Integer 1; Integer 2 ]); Str ("member", [ Unbound (i + 12); list ]) ]
    let rec combos i =
        if i > arity then [ [] ]
        else [ for v in samples i do for rest in combos (i + 1) -> v :: rest ]
    let before = mkState ()
    let outcome args =
        let regs = Array.copy before.WsRegs
        args |> List.iteri (fun i v -> regs.[i + 1] <- v)
        let s = pushClauseCP 7 { before with WsRegs = regs; WsPC = 5; WsVarCounter = 100 }
        try
            match step ctx s (BuiltinCall (key, arity)) with
            | None -> "fails"
            | Some r when r.WsCPsLen > 1 || List.length r.WsCPs > 1 -> "choice"
            | Some r when r.WsPC = 6 && r.WsCPsLen = 1 && List.length r.WsCPs = 1 -> "ok"
            | Some _ -> "other"
        with _ -> "fails"
    let seen = combos 1 |> List.map outcome |> Set.ofList
    [ "choice"; "other"; "ok" ] |> List.tryFind seen.Contains |> Option.defaultValue "never"

[<EntryPoint>]
let main argv =
    match List.ofArray argv with
    | "--builtins" :: keys ->
        let out = System.Console.Out
        System.Console.SetOut System.IO.TextWriter.Null
        let lines = keys |> List.map (fun k -> k + " " + builtin k)
        System.Console.SetOut out
        lines |> List.iter (printfn "%s")
    | keys ->
        // A machine that does not come to an end must not hold up the test run.
        for key in keys do
            let line = ref [ "no-end" ]
            let work = System.Threading.Thread((fun () -> line.Value <- answers key), 64 * 1024 * 1024, IsBackground = true)
            work.Start()
            let ended = work.Join 10000
            printfn "%s" (String.concat " " (key :: line.Value))
            if not ended then exit 0
    0
