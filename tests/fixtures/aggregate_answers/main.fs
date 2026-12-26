/// Prints every answer of one-argument predicates: a line "<key> <A1> <A1> ..."
/// for each key on the command line.  After an answer the driver backtracks
/// into the machine, so no aggregate takes part.  Prints `more` after 20 answers.
/// (This replaces the entry point of the conformance Program.fs.)
let answers (key: string) : string list =
    let ctx = mkContext ()
    let s = mkState ()
    s.WsRegs.[1] <- Unbound 0
    let display v =
        match v with
        | Integer n -> string n
        | other     -> sprintf "%A" other
    let rec collect n result =
        match result with
        | Some _ when n = 20 -> [ "more" ]
        | Some (s: WamState) ->
            display (derefVar s.WsBindings (Unbound 0)) :: collect (n + 1) (backtrack s |> Option.bind (run ctx))
        | None -> []
    collect 0 (dispatchCall ctx key { s with WsVarCounter = 1 })

[<EntryPoint>]
let main argv =
    for key in argv do
        printfn "%s" (String.concat " " (key :: answers key))
    0
