# W3 join / nested-cut COMBINED-HEAD matrix

- **Note:** this file is separate from the immutable baseline report.
- Kind: `combined`
- Branch: ``
- **Fixture / harness head SHA:** `4996fd74c05d679cd8613bf5230555bce73fa715`
- **Source dirty:** yes (working-file hashes below; HEAD blobs not used)
- **Compiler working SHA** (`wam_target.pl`): `e2b2371431c8a80bb60ed7634e5a314dba69a094`
- **Fixture working SHA** (`wam_conformance_fixtures.pl`): `1eb6111c5d6c2d2e1967fa73b67fc006eb8b9a52`
- **Harness working SHA** (`test_wam_w3_join_cut_regression.pl`): `1b3a4450a77f3c2d4abb8a8d96e2e1bbc6ef2084`
- **Overlay:** `compiler=#4602@4996fd7 + fixtures/harness=#4595@7e4c575 (scratch overlay; not pushed)`
- Kind flags: opt-in diagnostic (no `ct_xfail`, no shared-default flip)
- First-binding: `once(Goal), Y == Expected` (not `once((Goal, Y==Expected))`)
- findall: fresh `Actual` then `Actual == Expected` (identity); negative controls expect false; cut-free control in `w3_findall_ctrl`

## Default / CI vs opt-in W3 scope

**Green CI alone is NOT evidence that W3 passes.**

| Mode | What runs | W3 diagnostics |
|---|---|---|
| Default local `run_tests` on `test_wam_cross_target_conformance.pl` | `conformance_program/2` only | **not registered** — skipped |
| CI `wam_conformance_smoke` | explicit `CONFORMANCE_PROGRAMS=member,append,...` (no `w3_*`) | **not listed** — skipped |
| CI `wam_r_conformance` | explicit R program list (no `w3_*`) | **not listed** — skipped |
| This diagnostic runner (`run_w3_join_cut_matrix`) | `w3_diagnostic_program/2` only | **opt-in — this is the W3 run** |


- `conformance_program/2` count: [ack,append,arg_share,branch_eq,branch_mk,buildnest,builtins,emptylist,fib,findall_fresh,findall_functor,findall_share,member,nan_ident,nested,redo_frame,repeatvar,reverse,share_eq,sharevar,stale_arg,switch_multi,wide]
- `w3_diagnostic_program/2` list: `[w3_join_bind,w3_cut_bind,w3_findall_ctrl,w3_cut_enum,w3_cut_edge]`
- Overlap conformance ∩ w3: **none** (opt-in intact)

## SWI-Prolog oracle

Oracle status: **PASS** (direct inventory + 33 registered wrappers; exact multiplicity)

### Direct-answer inventory

- `bug1_else` (else-init p(0,Y)): want `[f(1)]` → pass
- `bug1_then` (then-init p_then(2,Y)): want `[f(2,2)]` → pass
- `bug1_disj` ((fail ; Z=1), Y=f(Z)): want `[f(1)]` → pass
- `bug1_neg_join` (\+(X=99), else-init): want `[f(1)]` → pass
- `bug1_alias` (else Z=1,A=Z): want `[f(1,1)]` → pass
- `bug1_nested` (nested join first answer B=mid): want `mid` → pass
- `bug1_live` (else-init then call): want `[f(1)]` → pass
- `bug2_q_first` (q(2,Y) first binding (once then ==)): want `a` → pass
- `bug2_q_enum` (q(2,Y) ordered answers): want `[a,c]` → pass
- `bug2_q_enum_neg` (q enum wrong list must fail): want `false` → pass
- `bug2_caller_enum` (caller+q ordered): want `[1-a,1-c,2-a,2-c]` → pass
- `bug2_cond_fail_else` (((2,!,fail)->a;b)): want `[b]` → pass
- `bug2_ordinary_cut` (ord cut/nocut): want `[[first],[second]]` → pass
- `bug2_probe_first` (probe first binding (once then ==)): want `else_branch` → pass
- `bug2_probe_enum` (probe ordered): want `[else_branch,next_clause]` → pass
- `bug2_probe_enum_neg` (probe wrong list must fail): want `false` → pass
- `findall_ctrl` (cut-free findall [a,b,a]): want `[a,b,a]` → pass
- `findall_ctrl_neg` (cut-free wrong list must fail): want `false` → pass
- `edge_cut_then` (cut in then): want `[then_cut]` → pass
- `edge_cut_else` (cut in else): want `[else_cut]` → pass
- `edge_nest_cond` (nested cond+cut): want `[inner,next]` → pass
- `edge_neg_cut` (\+((!,fail);true) succeeds): want `true` → pass
- `edge_neg_cut_caller` (neg-cut leaves caller CPs): want `[1,2]` → pass
- `edge_dup` (duplicate answers): want `[x,y,x]` → pass
- `edge_dup_neg` (dup wrong list must fail): want `false` → pass
- `edge_untaken` (untaken then branch): want `f(else_taken)` → pass
- `edge_neg_var` (var first in negation then else-init): want `f(1)` → pass

### Registered wrapper Boolean checks (33)

- `w3_join_bind` / `w3jc_else_only_ok/1`([ok]) → pass
- `w3_join_bind` / `w3jc_then_only_ok/1`([ok]) → pass
- `w3_join_bind` / `w3jc_disj_ok/1`([ok]) → pass
- `w3_join_bind` / `w3jc_neg_join_ok/1`([ok]) → pass
- `w3_join_bind` / `w3jc_alias_ok/1`([ok]) → pass
- `w3_join_bind` / `w3jc_nested_ok/1`([ok]) → pass
- `w3_join_bind` / `w3jc_live_ok/1`([ok]) → pass
- `w3_cut_bind` / `w3jc_q_first_ok/1`([ok]) → pass
- `w3_cut_bind` / `w3jc_cond_fail_ok/1`([ok]) → pass
- `w3_cut_bind` / `w3jc_ord_cut_ok/1`([ok]) → pass
- `w3_cut_bind` / `w3jc_ord_nocut_ok/1`([ok]) → pass
- `w3_cut_bind` / `w3jc_probe_first_ok/1`([ok]) → pass
- `w3_cut_bind` / `w3jc_cut_then_ok/1`([ok]) → pass
- `w3_cut_bind` / `w3jc_cut_else_ok/1`([ok]) → pass
- `w3_findall_ctrl` / `w3jc_findall_ctrl_ok/1`([ok]) → pass
- `w3_findall_ctrl` / `w3jc_findall_ctrl_neg/1`([ok]) → pass
- `w3_cut_enum` / `w3jc_q_enum_ok/1`([ok]) → pass
- `w3_cut_enum` / `w3jc_q_enum_neg/1`([ok]) → pass
- `w3_cut_enum` / `w3jc_caller_enum_ok/1`([ok]) → pass
- `w3_cut_enum` / `w3jc_caller_enum_neg/1`([ok]) → pass
- `w3_cut_enum` / `w3jc_ord_enum_ok/1`([ok]) → pass
- `w3_cut_enum` / `w3jc_ord_enum_neg/1`([ok]) → pass
- `w3_cut_enum` / `w3jc_probe_enum_ok/1`([ok]) → pass
- `w3_cut_enum` / `w3jc_probe_enum_neg/1`([ok]) → pass
- `w3_cut_edge` / `w3jc_cut_then_enum_ok/1`([ok]) → pass
- `w3_cut_edge` / `w3jc_cut_else_enum_ok/1`([ok]) → pass
- `w3_cut_edge` / `w3jc_nest_cond_ok/1`([ok]) → pass
- `w3_cut_edge` / `w3jc_neg_cut_ok/1`([ok]) → pass
- `w3_cut_edge` / `w3jc_neg_cut_caller_ok/1`([ok]) → pass
- `w3_cut_edge` / `w3jc_dup_enum_ok/1`([ok]) → pass
- `w3_cut_edge` / `w3jc_dup_enum_neg/1`([ok]) → pass
- `w3_cut_edge` / `w3jc_untaken_ok/1`([ok]) → pass
- `w3_cut_edge` / `w3jc_neg_var_ok/1`([ok]) → pass

## Toolchain inventory

| Tool | Version / status |
|---|---|
| `swipl` | SWI-Prolog version 9.0.4 for x86_64-linux |
| `node` | v22.24.0 |
| `rustc` | rustc 1.83.0 (90b35a623 2024-11-26) |
| `cargo` | cargo 1.83.0 (5ffbef321 2024-10-29) |
| `go` | go version go1.22.2 linux/amd64 |
| `python3` | Python 3.12.3 |
| `gcc` | gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 |
| `g++` | g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0 |
| `scalac` | **unavailable** |
| `wasmtime` | **unavailable** |
| `kotlinc` | **unavailable** |
| `dotnet` | **unavailable** |
| `Rscript` | **unavailable** |

### Registered targets

| Target | Toolchain | Available? |
|---|---|---|
| `scala` | `[scalac]` | no |
| `elixir` | `[elixir]` | yes |
| `wat` | `[wat2wasm,node]` | yes |
| `haskell` | `[ghc,cabal]` | yes |
| `python` | `[python3]` | yes |
| `javascript` | `[node]` | yes |
| `go` | `[go]` | yes |
| `rust` | `[cargo]` | yes |
| `c` | `[gcc]` | yes |
| `cpp` | `[g++]` | yes |
| `kotlin` | `[gradle]` | no |
| `kotlin_functions` | `[gradle]` | no |
| `fsharp` | `[dotnet]` | no |
| `fsharp_functions` | `[dotnet]` | no |
| `r` | `[Rscript]` | no |
| `r_functions` | `[Rscript]` | no |


## Shared-compiler WAM (read-only modes)

Compiler default leaves `ite_use_y_level` false (legacy `cut_ite`).
Several backends force `ite_use_y_level(true)` in their project writers;
this dump shows both modes without flipping any shared default.

### w3jc_else_only/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_else_only/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    put_variable Y3, Y3
    try_me_else L_ite_else_1
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut_ite
    builtin_call true/0, 0
    jump L_ite_cont_1
L_ite_else_1:
    trust_me
    put_value Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_1:
    put_value Y2, A1
    put_structure f/1, A2
    set_value Y3
    builtin_call =/2, 2
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_else_only/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    put_variable Y3, Y3
    get_level Y4
    try_me_else L_ite_else_2
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut Y4
    builtin_call true/0, 0
    jump L_ite_cont_2
L_ite_else_2:
    trust_me
    put_value Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_2:
    put_value Y2, A1
    put_structure f/1, A2
    set_value Y3
    builtin_call =/2, 2
    deallocate
    proceed```

### w3jc_then_only/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_then_only/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    put_variable Y3, Y3
    try_me_else L_ite_else_3
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut_ite
    put_value Y3, A1
    put_value Y1, A2
    builtin_call =/2, 2
    jump L_ite_cont_3
L_ite_else_3:
    trust_me
    builtin_call true/0, 0
L_ite_cont_3:
    put_value Y2, A1
    put_structure f/2, A2
    set_value Y3
    set_value Y3
    builtin_call =/2, 2
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_then_only/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    put_variable Y3, Y3
    get_level Y4
    try_me_else L_ite_else_4
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut Y4
    put_value Y3, A1
    put_value Y1, A2
    builtin_call =/2, 2
    jump L_ite_cont_4
L_ite_else_4:
    trust_me
    builtin_call true/0, 0
L_ite_cont_4:
    put_value Y2, A1
    put_structure f/2, A2
    set_value Y3
    set_value Y3
    builtin_call =/2, 2
    deallocate
    proceed```

### w3jc_disj/1

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_disj/1:
    allocate
    get_variable Y1, A1
    put_variable Y2, Y2
    try_me_else L_ite_else_5
    builtin_call fail/0, 0
    jump L_ite_cont_5
L_ite_else_5:
    trust_me
    put_value Y2, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_5:
    put_value Y1, A1
    put_structure f/1, A2
    set_value Y2
    builtin_call =/2, 2
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_disj/1:
    allocate
    get_variable Y1, A1
    put_variable Y2, Y2
    try_me_else L_ite_else_6
    builtin_call fail/0, 0
    jump L_ite_cont_6
L_ite_else_6:
    trust_me
    put_value Y2, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_6:
    put_value Y1, A1
    put_structure f/1, A2
    set_value Y2
    builtin_call =/2, 2
    deallocate
    proceed```

### w3jc_neg_join/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_neg_join/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    try_me_else L_ite_else_7
    put_value Y1, A1
    put_constant 99, A2
    builtin_call =/2, 2
    builtin_call !/0, 0
    builtin_call fail/0, 0
    jump L_ite_cont_7
L_ite_else_7:
    trust_me
    builtin_call true/0, 0
L_ite_cont_7:
    put_variable Y3, Y3
    try_me_else L_ite_else_8
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut_ite
    builtin_call true/0, 0
    jump L_ite_cont_8
L_ite_else_8:
    trust_me
    put_value Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_8:
    put_value Y2, A1
    put_structure f/1, A2
    set_value Y3
    builtin_call =/2, 2
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_neg_join/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    get_level Y4
    try_me_else L_ite_else_9
    put_value Y1, A1
    put_constant 99, A2
    builtin_call =/2, 2
    cut Y4
    builtin_call fail/0, 0
    jump L_ite_cont_9
L_ite_else_9:
    trust_me
    builtin_call true/0, 0
L_ite_cont_9:
    put_variable Y3, Y3
    get_level Y5
    try_me_else L_ite_else_10
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut Y5
    builtin_call true/0, 0
    jump L_ite_cont_10
L_ite_else_10:
    trust_me
    put_value Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_10:
    put_value Y2, A1
    put_structure f/1, A2
    set_value Y3
    builtin_call =/2, 2
    deallocate
    proceed```

### w3jc_alias/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_alias/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    try_me_else L_ite_else_11
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut_ite
    put_variable Y4, A1
    put_variable Y3, A2
    builtin_call =/2, 2
    jump L_ite_cont_11
L_ite_else_11:
    trust_me
    put_variable Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
    put_variable Y4, A1
    put_value Y3, A2
    builtin_call =/2, 2
L_ite_cont_11:
    put_value Y2, A1
    put_structure f/2, A2
    set_value Y3
    set_value Y4
    builtin_call =/2, 2
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_alias/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    get_level Y5
    try_me_else L_ite_else_12
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut Y5
    put_variable Y4, A1
    put_variable Y3, A2
    builtin_call =/2, 2
    jump L_ite_cont_12
L_ite_else_12:
    trust_me
    put_variable Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
    put_variable Y4, A1
    put_value Y3, A2
    builtin_call =/2, 2
L_ite_cont_12:
    put_value Y2, A1
    put_structure f/2, A2
    set_value Y3
    set_value Y4
    builtin_call =/2, 2
    deallocate
    proceed```

### w3jc_nested/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_nested/2:
    allocate
    get_variable Y1, A1
    get_variable Y3, A2
    try_me_else L_ite_else_13
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    put_variable Y2, Y2
    put_variable Y4, Y4
    try_me_else L_ite_else_14
    put_value Y1, A1
    put_constant 2, A2
    builtin_call >/2, 2
    cut_ite
    put_value Y2, A1
    put_constant big, A2
    builtin_call =/2, 2
    jump L_ite_cont_14
L_ite_else_14:
    trust_me
    put_value Y4, A1
    put_constant mid, A2
    builtin_call =/2, 2
L_ite_cont_14:
    put_variable Y5, A1
    put_list A2
    set_value Y2
    set_variable X7
    put_structure [|]/2, X7
    set_value Y4
    set_constant []
    builtin_call =/2, 2
    jump L_ite_cont_13
L_ite_else_13:
    trust_me
    put_variable Y5, A1
    put_list A2
    set_variable Y4
    set_constant []
    builtin_call =/2, 2
L_ite_cont_13:
    put_value Y3, A1
    put_structure r/2, A2
    set_value Y4
    set_value Y5
    builtin_call =/2, 2
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_nested/2:
    allocate
    get_variable Y1, A1
    get_variable Y3, A2
    try_me_else L_ite_else_15
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    put_variable Y2, Y2
    put_variable Y4, Y4
    get_level Y6
    try_me_else L_ite_else_16
    put_value Y1, A1
    put_constant 2, A2
    builtin_call >/2, 2
    cut Y6
    put_value Y2, A1
    put_constant big, A2
    builtin_call =/2, 2
    jump L_ite_cont_16
L_ite_else_16:
    trust_me
    put_value Y4, A1
    put_constant mid, A2
    builtin_call =/2, 2
L_ite_cont_16:
    put_variable Y5, A1
    put_list A2
    set_value Y2
    set_variable X7
    put_structure [|]/2, X7
    set_value Y4
    set_constant []
    builtin_call =/2, 2
    jump L_ite_cont_15
L_ite_else_15:
    trust_me
    put_variable Y5, A1
    put_list A2
    set_variable Y4
    set_constant []
    builtin_call =/2, 2
L_ite_cont_15:
    put_value Y3, A1
    put_structure r/2, A2
    set_value Y4
    set_value Y5
    builtin_call =/2, 2
    deallocate
    proceed```

### w3jc_live/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_live/2:
    allocate
    get_variable Y1, A1
    get_variable Y3, A2
    put_variable Y2, Y2
    try_me_else L_ite_else_17
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut_ite
    builtin_call true/0, 0
    jump L_ite_cont_17
L_ite_else_17:
    trust_me
    put_value Y2, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_17:
    put_value Y2, A1
    put_variable Y4, A2
    call w3jc_id/2, 2
    put_value Y3, A1
    put_structure f/1, A2
    set_value Y4
    builtin_call =/2, 2
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_live/2:
    allocate
    get_variable Y1, A1
    get_variable Y3, A2
    put_variable Y2, Y2
    get_level Y5
    try_me_else L_ite_else_18
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut Y5
    builtin_call true/0, 0
    jump L_ite_cont_18
L_ite_else_18:
    trust_me
    put_value Y2, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_18:
    put_value Y2, A1
    put_variable Y4, A2
    call w3jc_id/2, 2
    put_value Y3, A1
    put_structure f/1, A2
    set_value Y4
    builtin_call =/2, 2
    deallocate
    proceed```

### w3jc_q/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_q/2:
    try_me_else L_w3jc_q_2_2
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    try_me_else L_ite_else_19
    try_me_else L_ite_else_20
    put_value Y1, A1
    put_constant 1, A2
    builtin_call =/2, 2
    jump L_ite_cont_20
L_ite_else_20:
    trust_me
    put_value Y1, A1
    put_constant 2, A2
    builtin_call =/2, 2
    builtin_call !/0, 0
L_ite_cont_20:
    cut_ite
    put_value Y2, A1
    put_constant a, A2
    builtin_call =/2, 2
    jump L_ite_cont_19
L_ite_else_19:
    trust_me
    put_value Y2, A1
    put_constant b, A2
    builtin_call =/2, 2
L_ite_cont_19:
    deallocate
    proceed
L_w3jc_q_2_2:
    trust_me
L_w3jc_q_2_2_body:
    get_variable X1, A1
    get_constant c, A2
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_q/2:
    try_me_else L_w3jc_q_2_2
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    get_level Y3
    try_me_else L_ite_else_21
    get_level Y4
    try_me_else L_ite_else_22
    put_value Y1, A1
    put_constant 1, A2
    builtin_call =/2, 2
    jump L_ite_cont_22
L_ite_else_22:
    trust_me
    put_value Y1, A1
    put_constant 2, A2
    builtin_call =/2, 2
    cut Y4
L_ite_cont_22:
    cut Y3
    put_value Y2, A1
    put_constant a, A2
    builtin_call =/2, 2
    jump L_ite_cont_21
L_ite_else_21:
    trust_me
    put_value Y2, A1
    put_constant b, A2
    builtin_call =/2, 2
L_ite_cont_21:
    deallocate
    proceed
L_w3jc_q_2_2:
    trust_me
L_w3jc_q_2_2_body:
    get_variable X1, A1
    get_constant c, A2
    proceed```

### w3jc_cond_fail/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_cond_fail/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    try_me_else L_ite_else_23
    put_value Y1, A1
    put_constant 2, A2
    builtin_call =/2, 2
    builtin_call !/0, 0
    builtin_call fail/0, 0
    cut_ite
    put_value Y2, A1
    put_constant a, A2
    builtin_call =/2, 2
    jump L_ite_cont_23
L_ite_else_23:
    trust_me
    put_value Y2, A1
    put_constant b, A2
    builtin_call =/2, 2
L_ite_cont_23:
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_cond_fail/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    get_level Y3
    try_me_else L_ite_else_24
    get_level Y4
    put_value Y1, A1
    put_constant 2, A2
    builtin_call =/2, 2
    cut Y4
    builtin_call fail/0, 0
    cut Y3
    put_value Y2, A1
    put_constant a, A2
    builtin_call =/2, 2
    jump L_ite_cont_24
L_ite_else_24:
    trust_me
    put_value Y2, A1
    put_constant b, A2
    builtin_call =/2, 2
L_ite_cont_24:
    deallocate
    proceed```

### w3jc_ord/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_ord/2:
    try_me_else L_w3jc_ord_2_2
    allocate
    get_variable X2, A1
    get_variable Y1, A2
    put_value X2, A1
    put_constant 1, A2
    builtin_call =/2, 2
    builtin_call !/0, 0
    put_value Y1, A1
    put_constant first, A2
    builtin_call =/2, 2
    deallocate
    proceed
L_w3jc_ord_2_2:
    trust_me
L_w3jc_ord_2_2_body:
    get_variable X1, A1
    get_constant second, A2
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_ord/2:
    try_me_else L_w3jc_ord_2_2
    allocate
    get_variable X2, A1
    get_variable Y1, A2
    put_value X2, A1
    put_constant 1, A2
    builtin_call =/2, 2
    builtin_call !/0, 0
    put_value Y1, A1
    put_constant first, A2
    builtin_call =/2, 2
    deallocate
    proceed
L_w3jc_ord_2_2:
    trust_me
L_w3jc_ord_2_2_body:
    get_variable X1, A1
    get_constant second, A2
    proceed```

### w3jc_probe/1

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_probe/1:
    try_me_else L_w3jc_probe_1_2
    allocate
    get_variable Y1, A1
    try_me_else L_ite_else_25
    try_me_else L_ite_else_26
    builtin_call !/0, 0
    builtin_call fail/0, 0
    jump L_ite_cont_26
L_ite_else_26:
    trust_me
    builtin_call true/0, 0
L_ite_cont_26:
    cut_ite
    put_value Y1, A1
    put_constant then_branch, A2
    builtin_call =/2, 2
    jump L_ite_cont_25
L_ite_else_25:
    trust_me
    put_value Y1, A1
    put_constant else_branch, A2
    builtin_call =/2, 2
L_ite_cont_25:
    deallocate
    proceed
L_w3jc_probe_1_2:
    trust_me
L_w3jc_probe_1_2_body:
    get_constant next_clause, A1
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_probe/1:
    try_me_else L_w3jc_probe_1_2
    allocate
    get_variable Y1, A1
    get_level Y2
    try_me_else L_ite_else_27
    get_level Y3
    try_me_else L_ite_else_28
    cut Y3
    builtin_call fail/0, 0
    jump L_ite_cont_28
L_ite_else_28:
    trust_me
    builtin_call true/0, 0
L_ite_cont_28:
    cut Y2
    put_value Y1, A1
    put_constant then_branch, A2
    builtin_call =/2, 2
    jump L_ite_cont_27
L_ite_else_27:
    trust_me
    put_value Y1, A1
    put_constant else_branch, A2
    builtin_call =/2, 2
L_ite_cont_27:
    deallocate
    proceed
L_w3jc_probe_1_2:
    trust_me
L_w3jc_probe_1_2_body:
    get_constant next_clause, A1
    proceed```

### w3jc_cut_then/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_cut_then/2:
    try_me_else L_w3jc_cut_then_2_2
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    try_me_else L_ite_else_29
    put_value Y1, A1
    put_constant 1, A2
    builtin_call =/2, 2
    cut_ite
    builtin_call !/0, 0
    put_value Y2, A1
    put_constant then_cut, A2
    builtin_call =/2, 2
    jump L_ite_cont_29
L_ite_else_29:
    trust_me
    put_value Y2, A1
    put_constant else_arm, A2
    builtin_call =/2, 2
L_ite_cont_29:
    deallocate
    proceed
L_w3jc_cut_then_2_2:
    trust_me
L_w3jc_cut_then_2_2_body:
    get_variable X1, A1
    get_constant after, A2
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_cut_then/2:
    try_me_else L_w3jc_cut_then_2_2
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    get_level Y3
    try_me_else L_ite_else_30
    put_value Y1, A1
    put_constant 1, A2
    builtin_call =/2, 2
    cut Y3
    builtin_call !/0, 0
    put_value Y2, A1
    put_constant then_cut, A2
    builtin_call =/2, 2
    jump L_ite_cont_30
L_ite_else_30:
    trust_me
    put_value Y2, A1
    put_constant else_arm, A2
    builtin_call =/2, 2
L_ite_cont_30:
    deallocate
    proceed
L_w3jc_cut_then_2_2:
    trust_me
L_w3jc_cut_then_2_2_body:
    get_variable X1, A1
    get_constant after, A2
    proceed```

### w3jc_cut_else/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_cut_else/2:
    try_me_else L_w3jc_cut_else_2_2
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    try_me_else L_ite_else_31
    put_value Y1, A1
    put_constant 1, A2
    builtin_call =/2, 2
    cut_ite
    put_value Y2, A1
    put_constant then_arm, A2
    builtin_call =/2, 2
    jump L_ite_cont_31
L_ite_else_31:
    trust_me
    builtin_call !/0, 0
    put_value Y2, A1
    put_constant else_cut, A2
    builtin_call =/2, 2
L_ite_cont_31:
    deallocate
    proceed
L_w3jc_cut_else_2_2:
    trust_me
L_w3jc_cut_else_2_2_body:
    get_variable X1, A1
    get_constant after, A2
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_cut_else/2:
    try_me_else L_w3jc_cut_else_2_2
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    get_level Y3
    try_me_else L_ite_else_32
    put_value Y1, A1
    put_constant 1, A2
    builtin_call =/2, 2
    cut Y3
    put_value Y2, A1
    put_constant then_arm, A2
    builtin_call =/2, 2
    jump L_ite_cont_32
L_ite_else_32:
    trust_me
    builtin_call !/0, 0
    put_value Y2, A1
    put_constant else_cut, A2
    builtin_call =/2, 2
L_ite_cont_32:
    deallocate
    proceed
L_w3jc_cut_else_2_2:
    trust_me
L_w3jc_cut_else_2_2_body:
    get_variable X1, A1
    get_constant after, A2
    proceed```

### w3jc_nest_cond/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_nest_cond/2:
    try_me_else L_w3jc_nest_cond_2_2
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    try_me_else L_ite_else_33
    try_me_else L_ite_else_34
    put_value Y1, A1
    put_constant 2, A2
    builtin_call =/2, 2
    cut_ite
    builtin_call !/0, 0
    jump L_ite_cont_34
L_ite_else_34:
    trust_me
    put_value Y1, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_34:
    cut_ite
    put_value Y2, A1
    put_constant inner, A2
    builtin_call =/2, 2
    jump L_ite_cont_33
L_ite_else_33:
    trust_me
    put_value Y2, A1
    put_constant outer_else, A2
    builtin_call =/2, 2
L_ite_cont_33:
    deallocate
    proceed
L_w3jc_nest_cond_2_2:
    trust_me
L_w3jc_nest_cond_2_2_body:
    get_variable X1, A1
    get_constant next, A2
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_nest_cond/2:
    try_me_else L_w3jc_nest_cond_2_2
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    get_level Y3
    try_me_else L_ite_else_35
    get_level Y4
    get_level Y5
    try_me_else L_ite_else_36
    put_value Y1, A1
    put_constant 2, A2
    builtin_call =/2, 2
    cut Y5
    cut Y4
    jump L_ite_cont_36
L_ite_else_36:
    trust_me
    put_value Y1, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_36:
    cut Y3
    put_value Y2, A1
    put_constant inner, A2
    builtin_call =/2, 2
    jump L_ite_cont_35
L_ite_else_35:
    trust_me
    put_value Y2, A1
    put_constant outer_else, A2
    builtin_call =/2, 2
L_ite_cont_35:
    deallocate
    proceed
L_w3jc_nest_cond_2_2:
    trust_me
L_w3jc_nest_cond_2_2_body:
    get_variable X1, A1
    get_constant next, A2
    proceed```

### w3jc_neg_cut_disc/0

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_neg_cut_disc/0:
    allocate

    try_me_else L_ite_else_37
    try_me_else L_ite_else_38
    builtin_call !/0, 0
    builtin_call fail/0, 0
    jump L_ite_cont_38
L_ite_else_38:
    trust_me
    builtin_call true/0, 0
L_ite_cont_38:
    builtin_call !/0, 0
    builtin_call fail/0, 0
    jump L_ite_cont_37
L_ite_else_37:
    trust_me
    builtin_call true/0, 0
L_ite_cont_37:
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_neg_cut_disc/0:
    allocate

    get_level Y1
    try_me_else L_ite_else_39
    get_level Y2
    try_me_else L_ite_else_40
    cut Y2
    builtin_call fail/0, 0
    jump L_ite_cont_40
L_ite_else_40:
    trust_me
    builtin_call true/0, 0
L_ite_cont_40:
    cut Y1
    builtin_call fail/0, 0
    jump L_ite_cont_39
L_ite_else_39:
    trust_me
    builtin_call true/0, 0
L_ite_cont_39:
    deallocate
    proceed```

### w3jc_neg_var/2

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_neg_var/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    put_variable Y3, Y3
    try_me_else L_ite_else_41
    put_value Y1, A1
    put_constant 2, A2
    builtin_call =/2, 2
    put_value Y3, A1
    put_constant 9, A2
    builtin_call =/2, 2
    builtin_call !/0, 0
    builtin_call fail/0, 0
    jump L_ite_cont_41
L_ite_else_41:
    trust_me
    builtin_call true/0, 0
L_ite_cont_41:
    try_me_else L_ite_else_42
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut_ite
    builtin_call true/0, 0
    jump L_ite_cont_42
L_ite_else_42:
    trust_me
    put_value Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_42:
    put_value Y2, A1
    put_structure f/1, A2
    set_value Y3
    builtin_call =/2, 2
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_neg_var/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
    put_variable Y3, Y3
    get_level Y4
    try_me_else L_ite_else_43
    put_value Y1, A1
    put_constant 2, A2
    builtin_call =/2, 2
    put_value Y3, A1
    put_constant 9, A2
    builtin_call =/2, 2
    cut Y4
    builtin_call fail/0, 0
    jump L_ite_cont_43
L_ite_else_43:
    trust_me
    builtin_call true/0, 0
L_ite_cont_43:
    get_level Y5
    try_me_else L_ite_else_44
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut Y5
    builtin_call true/0, 0
    jump L_ite_cont_44
L_ite_else_44:
    trust_me
    put_value Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_44:
    put_value Y2, A1
    put_structure f/1, A2
    set_value Y3
    builtin_call =/2, 2
    deallocate
    proceed```

### w3jc_plain/1

**default (`ite_use_y_level` off / `cut_ite`):**
```
w3jc_plain/1:
    switch_on_constant a:default b:L_w3jc_plain_1_2_body
    try_me_else L_w3jc_plain_1_2
    get_constant a, A1
    proceed
L_w3jc_plain_1_2:
    retry_me_else L_w3jc_plain_1_3
L_w3jc_plain_1_2_body:
    get_constant b, A1
    proceed
L_w3jc_plain_1_3:
    trust_me
L_w3jc_plain_1_3_body:
    get_constant a, A1
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_plain/1:
    switch_on_constant a:default b:L_w3jc_plain_1_2_body
    try_me_else L_w3jc_plain_1_2
    get_constant a, A1
    proceed
L_w3jc_plain_1_2:
    retry_me_else L_w3jc_plain_1_3
L_w3jc_plain_1_2_body:
    get_constant b, A1
    proceed
L_w3jc_plain_1_3:
    trust_me
L_w3jc_plain_1_3_body:
    get_constant a, A1
    proceed```

## Per-target results

### Selected available targets

- `python`
- `javascript`
- `go`
- `rust`
- `c`
- `cpp`
- `haskell`
- `elixir`
- `wat`

### Target `python` / program `w3_join_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=python` program=`w3_join_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_live_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `python` / program `w3_cut_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=python` program=`w3_cut_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_then_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `python` / program `w3_findall_ctrl` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=python` program=`w3_findall_ctrl`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_findall_ctrl_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_findall_ctrl_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `python` / program `w3_cut_enum` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=python` program=`w3_cut_enum`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_q_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_caller_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_probe_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_enum_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `python` / program `w3_cut_edge` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=python` program=`w3_cut_edge`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_cut_then_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nest_cond_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_caller_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_untaken_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_var_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `javascript` / program `w3_join_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=javascript` program=`w3_join_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_live_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `javascript` / program `w3_cut_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=javascript` program=`w3_cut_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_then_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `javascript` / program `w3_findall_ctrl` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=javascript` program=`w3_findall_ctrl`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_findall_ctrl_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_findall_ctrl_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `javascript` / program `w3_cut_enum` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=javascript` program=`w3_cut_enum`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_q_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_caller_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_probe_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_enum_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `javascript` / program `w3_cut_edge` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=javascript` program=`w3_cut_edge`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_cut_then_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nest_cond_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_caller_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_untaken_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_var_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `go` / program `w3_join_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=go` program=`w3_join_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_live_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `go` / program `w3_cut_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=go` program=`w3_cut_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_then_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `go` / program `w3_findall_ctrl` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=go` program=`w3_findall_ctrl`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_findall_ctrl_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_findall_ctrl_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `go` / program `w3_cut_enum` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=go` program=`w3_cut_enum`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_q_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_caller_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_probe_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_enum_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `go` / program `w3_cut_edge` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=go` program=`w3_cut_edge`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_cut_then_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nest_cond_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_caller_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_untaken_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_var_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `rust` / program `w3_join_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=rust` program=`w3_join_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_live_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `rust` / program `w3_cut_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=rust` program=`w3_cut_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_then_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `rust` / program `w3_findall_ctrl` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=rust` program=`w3_findall_ctrl`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_findall_ctrl_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_findall_ctrl_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `rust` / program `w3_cut_enum` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=rust` program=`w3_cut_enum`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_q_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_caller_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_probe_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_enum_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `rust` / program `w3_cut_edge` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=rust` program=`w3_cut_edge`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_cut_then_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nest_cond_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_caller_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_untaken_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_var_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `c` / program `w3_join_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=c` program=`w3_join_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_live_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `c` / program `w3_cut_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=c` program=`w3_cut_bind`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_first_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_cut_then_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `c` / program `w3_findall_ctrl` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=c` program=`w3_findall_ctrl`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_findall_ctrl_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_findall_ctrl_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `c` / program `w3_cut_enum` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=c` program=`w3_cut_enum`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_q_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_caller_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_probe_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_probe_enum_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `c` / program `w3_cut_edge` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=c` program=`w3_cut_edge`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_cut_then_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nest_cond_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_neg_cut_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_neg_cut_caller_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_dup_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_untaken_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_var_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `cpp` / program `w3_join_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=cpp` program=`w3_join_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_live_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `cpp` / program `w3_cut_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=cpp` program=`w3_cut_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_then_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `cpp` / program `w3_findall_ctrl` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=cpp` program=`w3_findall_ctrl`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_findall_ctrl_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_findall_ctrl_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `cpp` / program `w3_cut_enum` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=cpp` program=`w3_cut_enum`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_q_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_caller_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_probe_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_enum_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `cpp` / program `w3_cut_edge` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=cpp` program=`w3_cut_edge`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_cut_then_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nest_cond_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_caller_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_untaken_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_var_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `haskell` / program `w3_join_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=haskell` program=`w3_join_bind`
- Result: **build_failure**
- Detail: `haskell_build_failed(1,"Warning: Caught exception during _mirrors lookup:DnsNoData\nWarning: No mirrors found for http://hackage.haskell.org/\n<repo>/root.json does not have enough signatures signed with the appropriate keys\n")`

### Target `haskell` / program `w3_cut_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=haskell` program=`w3_cut_bind`
- Result: **build_failure**
- Detail: `haskell_build_failed(1,"Warning: Caught exception during _mirrors lookup:DnsNoData\nWarning: No mirrors found for http://hackage.haskell.org/\n<repo>/root.json does not have enough signatures signed with the appropriate keys\n")`

### Target `haskell` / program `w3_findall_ctrl` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=haskell` program=`w3_findall_ctrl`
- Result: **build_failure**
- Detail: `haskell_build_failed(1,"Warning: Caught exception during _mirrors lookup:DnsNoData\nWarning: No mirrors found for http://hackage.haskell.org/\n<repo>/root.json does not have enough signatures signed with the appropriate keys\n")`

### Target `haskell` / program `w3_cut_enum` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=haskell` program=`w3_cut_enum`
- Result: **build_failure**
- Detail: `haskell_build_failed(1,"Warning: Caught exception during _mirrors lookup:DnsNoData\nWarning: No mirrors found for http://hackage.haskell.org/\n<repo>/root.json does not have enough signatures signed with the appropriate keys\n")`

### Target `haskell` / program `w3_cut_edge` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=haskell` program=`w3_cut_edge`
- Result: **build_failure**
- Detail: `haskell_build_failed(1,"Warning: Caught exception during _mirrors lookup:DnsNoData\nWarning: No mirrors found for http://hackage.haskell.org/\n<repo>/root.json does not have enough signatures signed with the appropriate keys\n")`

### Target `elixir` / program `w3_join_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=elixir` program=`w3_join_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_live_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `elixir` / program `w3_cut_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=elixir` program=`w3_cut_bind`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_first_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_cut_then_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `elixir` / program `w3_findall_ctrl` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=elixir` program=`w3_findall_ctrl`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_findall_ctrl_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_findall_ctrl_neg/1` | `[ok]` | `false` | `true` | mismatch |

### Target `elixir` / program `w3_cut_enum` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=elixir` program=`w3_cut_enum`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_q_enum_neg/1` | `[ok]` | `false` | `true` | mismatch |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_caller_enum_neg/1` | `[ok]` | `false` | `true` | mismatch |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_neg/1` | `[ok]` | `false` | `true` | mismatch |
| `w3jc_probe_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_probe_enum_neg/1` | `[ok]` | `false` | `true` | mismatch |

### Target `elixir` / program `w3_cut_edge` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=elixir` program=`w3_cut_edge`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_cut_then_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nest_cond_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_cut_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_neg_cut_caller_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_dup_enum_neg/1` | `[ok]` | `false` | `true` | mismatch |
| `w3jc_untaken_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_var_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `wat` / program `w3_join_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=wat` program=`w3_join_bind`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_live_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `wat` / program `w3_cut_bind` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=wat` program=`w3_cut_bind`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_probe_first_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_cut_then_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cut_else_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `wat` / program `w3_findall_ctrl` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=wat` program=`w3_findall_ctrl`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_findall_ctrl_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_findall_ctrl_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `wat` / program `w3_cut_enum` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=wat` program=`w3_cut_enum`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_q_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_caller_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_ord_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_probe_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_probe_enum_neg/1` | `[ok]` | `false` | `false` | pass |

### Target `wat` / program `w3_cut_edge` (fixture head 4996fd74c05d679cd8613bf5230555bce73fa715)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Opt-in: `w3_diagnostic_program` (not in default/CI CONFORMANCE_PROGRAMS)
- Command: diagnostic matrix runner with `CONFORMANCE_TARGETS=wat` program=`w3_cut_edge`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_cut_then_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_cut_else_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_nest_cond_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_neg_cut_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_neg_cut_caller_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_dup_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_dup_enum_neg/1` | `[ok]` | `false` | `false` | pass |
| `w3jc_untaken_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_neg_var_ok/1` | `[ok]` | `true` | `true` | pass |

## Failure classification legend

- **pass** — actual matched expected (`==`)
- **incorrect_answers** / **mismatch** — ran, wrong true/false
- **unsupported_instruction** — build rejected an opcode
- **build_error** / **build_failed** — compile/link failed
- **timeout** — query exceeded adapter timeout
- **runner_crash** — process died / non-contract stdout
- **unavailable** — toolchain not on PATH
- **unknown_requested** — name in CONFORMANCE_TARGETS is not registered

## Diagnostic gate

**PASS** (oracle ok, non-empty available targets)

## Haskell / Elixir / WAT diagnosis (#4602 CI run 51631895277)

Overlay used for this report: compiler `#4602` tip `4996fd74c` (blob `e2b2371431…`) + fixtures/harness from `#4595` tip `7e4c575c6` (fixture blob `1eb6111c5d…`, harness blob `1b3a4450a7…`). Scratch worktree only; compiler changes were **not** pushed to either PR branch.

### CI exact-head failures (evidence)

| Target | Hard failure (CI) | Notes from job logs |
|---|---|---|
| haskell | `cond_cut: ccu_ok/1([all])` expected true got false; `ccu_ok/1([wrong])` expected false got true | `branch_var` not in hard-failure list (passes). Job 159592983540. |
| elixir | `branch_var: bvj_ok/1([all])` expected true got false | `cond_cut` xfails tolerated (legacy `cut_ite`). Job 159592983578. |
| wat | `branch_var: bvj_ok/1([all])` expected true got false | `cond_cut` xfails tolerated; `ccu_ok([wrong])` XPASS under xfail. Job 159592983729. |

### Local base `1864efcd6` vs head `4996fd74c` (identical #4602 fixtures overlaid on both)

Toolchains installed: ghc 9.4.7 + cabal 3.8.1, elixir 1.14, wabt 1.0.34, node. **Haskell cabal could not fetch a signed Hackage index here** (`DnsNoData` mirrors / root.json signatures) even over HTTPS — local Haskell *execution* unavailable; Haskell diagnosis is **CI logs + emitted WAM**, marked as such.

#### Elixir (`branch_var`)

| Shape | Base | Head | Classification |
|---|---|---|---|
| else, right, fail_then, nested, call, once | fail | **pass** | Fixed by #4602 shared compiler |
| wrong | fail (true) | **pass** (false) | Fixed by #4602 |
| aggregate (drives `all`) | fail | fail | **Residual target-specific** (or incomplete shared aggregate path on elixir emitter) — CI hard fail |
| cond_cut shapes (then, next, cut_fail, neg, right_arm, all, wrong) | fail | fail | **Pre-existing backend limitation** — legacy `cut_ite` / no `get_level` (matches `ct_xfail(elixir, cond_cut)`) |
| then-arm isolation (`ccu_ok(then/next/cut_fail)`) | fail | fail | Same legacy limitation; independent of `right_arm` / `order` |

#### WAT (`branch_var`)

| Shape | Base | Head | Classification |
|---|---|---|---|
| else, unbound, right, fail_then, nested, deep, call, alias_unbound, once | fail | **pass** | Fixed by #4602 shared compiler |
| wrong | fail | **pass** | Fixed by #4602 |
| aggregate (drives `all`) | fail | fail | **Residual target-specific** on wat — CI hard fail |
| cond_cut (then-arm + nested cut shapes) | fail | fail | **Pre-existing backend limitation** (`ct_xfail(wat, cond_cut)`) |

#### Haskell (CI + WAM only)

Emitted WAM base→head for `ccu_or/2`, `ccu_then/2`, `ccu_fail/1` under `ite_use_y_level(true)` shows nested `!` rewritten from `builtin_call !/0` to `get_level`/`cut Yn`, and `bvj_else` gets `put_variable Yn,Yn` + `set_value`. Haskell runtime also gained `guardOnTop` so a condition that starts with a disjunction parks the level on the ITE guard CP (`wam_haskell_target.pl` diff vs `1864efc`).

Despite that, CI on tip `4996fd7` still hard-fails `cond_cut` (`all`/`wrong`) while `branch_var` passes — classify as **new/incomplete #4602 Haskell cond_cut regression** (not a pre-existing xfail; haskell is expected to have `get_level`). Local replay blocked by Hackage index.

### Combined W3 matrix vs baseline (shared-compiler signal)

On python/javascript/go/rust/cpp: combined head is **all PASS** for all five W3 programs (baseline had widespread Bug1/Bug2 fails).  
On c: join_bind PASS; cut_* still incorrect (legacy mode — target-specific).  
On elixir/wat: join_bind PASS; cut_* incorrect (legacy / backend).  
On haskell: local build_failure (toolchain/index), not a W3 semantic verdict.

