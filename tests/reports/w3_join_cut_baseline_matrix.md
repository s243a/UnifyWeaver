# W3 join / nested-cut baseline matrix

- Base commit (requested): `b9217aa136ea110674034a107b7ee6bcb6242e63` (#4593)
- Branch: `cursor/wam-w3-join-cut-regression-1efe`
- Head SHA: `b9217aa136ea110674034a107b7ee6bcb6242e63`
- Kind: diagnostic regression (no `ct_xfail`, no shared-default flip)
- Query kinds: `w3_join_bind`/`w3_cut_bind` = existence-only binding wrappers; `w3_cut_enum` = findall ordered-answer wrappers

## SWI-Prolog oracle

- `bug1_else`: p(0,Y) -> [f(1)] → `[f(1)]`
- `bug1_then`: then-init p_then(2,Y) -> [f(2,2)] → `[f(2,2)]`
- `bug1_disj`: (fail ; Z=1), Y=f(Z) -> [f(1)] → `[f(1)]`
- `bug1_neg_join`: \+(X=99), else-init -> [f(1)] → `[f(1)]`
- `bug1_alias`: else Z=1,A=Z -> [f(1,1)] → `[f(1,1)]`
- `bug1_nested`: nested join X=2 first answer binds B=mid → `mid`
- `bug1_live`: else-init then call -> [f(1)] → `[f(1)]`
- `bug2_nested_cut`: q(2,Y) -> [a,c] → `[a,c]`
- `bug2_caller`: caller pick then q(2,_) -> [1-a,1-c,2-a,2-c] → `[1-a,1-c,2-a,2-c]`
- `bug2_cond_fail_else`: ((2,!,fail)->a;b) -> [b] → `[b]`
- `bug2_ordinary_cut`: ord(1)->[first]; ord(2)->[second] → `[[first],[second]]`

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
| `elixir` | **unavailable** |
| `ghc` | **unavailable** |
| `wasmtime` | **unavailable** |
| `kotlinc` | **unavailable** |
| `dotnet` | **unavailable** |
| `Rscript` | **unavailable** |

### Registered targets

| Target | Toolchain | Available? |
|---|---|---|
| `scala` | `[scalac]` | no |
| `elixir` | `[elixir]` | no |
| `wat` | `[wat2wasm,node]` | no |
| `haskell` | `[ghc,cabal]` | no |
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
    try_me_else L_ite_else_1
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut_ite
    builtin_call true/0, 0
    jump L_ite_cont_1
L_ite_else_1:
    trust_me
    put_variable Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_1:
    put_value Y2, A1
    put_structure f/1, A2
    set_variable Y3
    builtin_call =/2, 2
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_else_only/2:
    allocate
    get_variable Y1, A1
    get_variable Y2, A2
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
    put_variable Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_2:
    put_value Y2, A1
    put_structure f/1, A2
    set_variable Y3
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
    try_me_else L_ite_else_3
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut_ite
    put_variable Y3, A1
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
    get_level Y4
    try_me_else L_ite_else_4
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut Y4
    put_variable Y3, A1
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
    try_me_else L_ite_else_5
    builtin_call fail/0, 0
    jump L_ite_cont_5
L_ite_else_5:
    trust_me
    put_variable Y2, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_5:
    put_value Y1, A1
    put_structure f/1, A2
    set_variable Y2
    builtin_call =/2, 2
    deallocate
    proceed```

**`ite_use_y_level(true)` (`get_level`/`cut Yn`):**
```
w3jc_disj/1:
    allocate
    get_variable Y1, A1
    try_me_else L_ite_else_6
    builtin_call fail/0, 0
    jump L_ite_cont_6
L_ite_else_6:
    trust_me
    put_variable Y2, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_6:
    put_value Y1, A1
    put_structure f/1, A2
    set_variable Y2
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
    try_me_else L_ite_else_8
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut_ite
    builtin_call true/0, 0
    jump L_ite_cont_8
L_ite_else_8:
    trust_me
    put_variable Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_8:
    put_value Y2, A1
    put_structure f/1, A2
    set_variable Y3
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
    put_variable Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_10:
    put_value Y2, A1
    put_structure f/1, A2
    set_variable Y3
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
    try_me_else L_ite_else_14
    put_value Y1, A1
    put_constant 2, A2
    builtin_call >/2, 2
    cut_ite
    put_variable Y2, A1
    put_constant big, A2
    builtin_call =/2, 2
    jump L_ite_cont_14
L_ite_else_14:
    trust_me
    put_variable Y4, A1
    put_constant mid, A2
    builtin_call =/2, 2
L_ite_cont_14:
    put_variable Y5, A1
    put_list A2
    set_value Y2
    set_variable X7
    put_structure [|]/2, X7
    set_variable Y4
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
    get_level Y6
    try_me_else L_ite_else_16
    put_value Y1, A1
    put_constant 2, A2
    builtin_call >/2, 2
    cut Y6
    put_variable Y2, A1
    put_constant big, A2
    builtin_call =/2, 2
    jump L_ite_cont_16
L_ite_else_16:
    trust_me
    put_variable Y4, A1
    put_constant mid, A2
    builtin_call =/2, 2
L_ite_cont_16:
    put_variable Y5, A1
    put_list A2
    set_value Y2
    set_variable X7
    put_structure [|]/2, X7
    set_variable Y4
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
    try_me_else L_ite_else_17
    put_value Y1, A1
    put_constant 1, A2
    builtin_call >/2, 2
    cut_ite
    builtin_call true/0, 0
    jump L_ite_cont_17
L_ite_else_17:
    trust_me
    put_variable Y2, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_17:
    put_variable Y2, A1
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
    put_variable Y2, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_18:
    put_variable Y2, A1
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
    builtin_call !/0, 0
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

## Per-target results

### Target `python` / program `w3_join_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=python CONFORMANCE_PROGRAMS=w3_join_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_live_ok/1` | `[ok]` | `true` | `false` | mismatch |

### Target `python` / program `w3_cut_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=python CONFORMANCE_PROGRAMS=w3_cut_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `python` / program `w3_cut_enum` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=python CONFORMANCE_PROGRAMS=w3_cut_enum swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |

### Target `javascript` / program `w3_join_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=javascript CONFORMANCE_PROGRAMS=w3_join_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_live_ok/1` | `[ok]` | `true` | `false` | mismatch |

### Target `javascript` / program `w3_cut_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=javascript CONFORMANCE_PROGRAMS=w3_cut_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `javascript` / program `w3_cut_enum` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=javascript CONFORMANCE_PROGRAMS=w3_cut_enum swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `go` / program `w3_join_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=go CONFORMANCE_PROGRAMS=w3_join_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_live_ok/1` | `[ok]` | `true` | `false` | mismatch |

### Target `go` / program `w3_cut_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=go CONFORMANCE_PROGRAMS=w3_cut_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `go` / program `w3_cut_enum` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=go CONFORMANCE_PROGRAMS=w3_cut_enum swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `rust` / program `w3_join_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=rust CONFORMANCE_PROGRAMS=w3_join_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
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

### Target `rust` / program `w3_cut_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=rust CONFORMANCE_PROGRAMS=w3_cut_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `rust` / program `w3_cut_enum` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=rust CONFORMANCE_PROGRAMS=w3_cut_enum swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `c` / program `w3_join_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=c CONFORMANCE_PROGRAMS=w3_join_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_live_ok/1` | `[ok]` | `true` | `false` | mismatch |

### Target `c` / program `w3_cut_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=c CONFORMANCE_PROGRAMS=w3_cut_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `c` / program `w3_cut_enum` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=c CONFORMANCE_PROGRAMS=w3_cut_enum swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `error(c_run_failed(ctw_1/0,139))` | runner_crash |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `error(c_run_failed(ctw_2/0,139))` | runner_crash |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `false` | mismatch |

### Target `cpp` / program `w3_join_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=cpp CONFORMANCE_PROGRAMS=w3_join_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **incorrect_answers**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_else_only_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_then_only_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_disj_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_neg_join_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_alias_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_nested_ok/1` | `[ok]` | `true` | `false` | mismatch |
| `w3jc_live_ok/1` | `[ok]` | `true` | `false` | mismatch |

### Target `cpp` / program `w3_cut_bind` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=cpp CONFORMANCE_PROGRAMS=w3_cut_bind swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_first_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_cond_fail_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_cut_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_nocut_ok/1` | `[ok]` | `true` | `true` | pass |

### Target `cpp` / program `w3_cut_enum` (commit b9217aa136ea110674034a107b7ee6bcb6242e63)

- Compiler mode: backend project-writer default (several force `ite_use_y_level(true)`; shared default stays off)
- Command: `CONFORMANCE_TARGETS=cpp CONFORMANCE_PROGRAMS=w3_cut_enum swipl -q -f init.pl -s tests/test_wam_cross_target_conformance.pl -g "run_tests" -t halt`
- Verdict: **pass**

| Query | Args | Expected | Actual | Class |
|---|---|---|---|---|
| `w3jc_q_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_caller_enum_ok/1` | `[ok]` | `true` | `true` | pass |
| `w3jc_ord_enum_ok/1` | `[ok]` | `true` | `true` | pass |

## Failure classification legend

- **pass** — actual matched expected
- **incorrect_answers** / **mismatch** — ran, wrong true/false
- **unsupported_instruction** — build rejected an opcode
- **build_error** / **build_failed** — compile/link failed
- **timeout** — query exceeded adapter timeout
- **unavailable** — toolchain not on PATH (see inventory)
- **missing_toolchain** — adapter threw existence_error for an executable
- **runner_crash** — process died / non-contract stdout (e.g. C segfault exit 139)

## Summary table (existence vs enumeration)

| Target | Mode note | w3_join_bind (Bug1 exist) | w3_cut_bind (Bug2 exist) | w3_cut_enum (Bug2 findall) | Classification |
|---|---|---|---|---|---|
| python | forces `ite_use_y_level(true)` | FAIL (5/7) | PASS | FAIL (3/3) | incorrect_answers |
| javascript | forces `ite_use_y_level(true)` | FAIL (5/7) | PASS | PASS | incorrect_answers (Bug1 only) |
| go | forces `ite_use_y_level(true)` | FAIL (5/7) | PASS | PASS | incorrect_answers (Bug1 only) |
| rust | forces `ite_use_y_level(true)` + **R1c rewrite** | PASS | PASS | PASS | pass (target-local repair) |
| c | shared default path (no forced y-level in writer) | FAIL (5/7) | FAIL (2/4) | CRASH/FAIL | incorrect_answers + runner_crash |
| cpp | forces `ite_use_y_level(true)` | FAIL (5/7) | PASS | PASS | incorrect_answers (Bug1 only) |
| scala / elixir / wat / haskell / kotlin / fsharp / r | — | — | — | — | **unavailable toolchain** |

Bug1 failures share the same pattern: `else_only`, `disj`, `neg_join`, `nested`, `live` return false; `then_only` and `alias` return true.

### Bug1 smoking-gun WAM (`w3jc_else_only/2`, shared compiler)

Else branch allocates `Y3` with `put_variable`, but the join continuation rebuilds with `set_variable Y3` (fresh cell) instead of `set_value Y3`:

```
L_ite_else_1:
    trust_me
    put_variable Y3, A1
    put_constant 1, A2
    builtin_call =/2, 2
L_ite_cont_1:
    put_value Y2, A1
    put_structure f/1, A2
    set_variable Y3          % BUG: loses else binding
```

`ite_use_y_level(true)` only swaps `cut_ite` → `get_level`/`cut Yn`; it does **not** fix the join init.

### Bug2 smoking-gun WAM (`w3jc_q/2`, `ite_use_y_level(true)`)

Nested `!` stays `builtin_call !/0` (clause-scoped). Rattle's `normal_body/3` prepends a condition-local `!` so the compiler emits `get_level Y4` / `cut Y4` for the nested cut. Without that rewrite, backends that implement `!/0` against the clause `cut_barrier` may drop later clauses — C shows this; several y-level backends still pass today's enum wrappers (runtime `cut_barrier` placement differs).

## `ite_use_y_level(true)` / cut-barrier audit (no defaults flipped)

| Target | Forces `ite_use_y_level(true)` in writer? | Emits/handles `get_level`+`cut Yn`? | Still has `cut_ite` path? | Old ITE pattern-match? | Notes |
|---|---|---|---|---|---|
| javascript | yes | yes (`get_level`, `CutTo`/`cut`) | yes (legacy) | lowered folds on `cut_ite` | Bug1 exposed; Bug2 enum OK here |
| rust | yes | yes | yes (legacy CutIte) | R1c rewrites ITE regions | **R1c** inserts `put_variable Y,Y` and rewrites `set_variable`→`set_value` inside ITE — target-local Bug1 repair |
| go | yes | yes | yes | lowered uses `cut_ite` | Bug1 exposed |
| python | yes | yes | yes | — | Bug1 exposed; Bug2 enum fail (findall path) |
| cpp | yes | yes | yes | lowered uses `cut_ite` | Bug1 exposed |
| c | no (passes Options through) | yes (literals for get_level/cut/cut_ite) | yes | — | Bug1 + Bug2 + segfault on findall enum |
| scala | no (`[]` options) | **no get_level** | cut_ite only | scala lowered structures on `cut_ite` | unavailable here |
| elixir | no | **no get_level** | cut_ite only | — | unavailable |
| wat | no | **no get_level** | cut_ite only | — | unavailable |
| haskell | yes | yes | yes | lowered heavy `cut_ite` use | unavailable |
| kotlin | no | get_level literal present | cut_ite | lowered cut_ite | unavailable |
| fsharp | no | **no get_level** | CutIte | lowered cut_ite | unavailable |
| r | no | **no get_level** | yes | **yes** — rewrites `try_me_else`→`try_me_else_ite` when next marker is `cut_ite` | unavailable; strongest old-pattern matcher |
| rattle_wam | yes + `normal_body/3` | yes (pinned opcodes) | refused if unexpected | N/A | workaround owner for both bugs |

**Do not flip the shared default** until Claude's `wam_target.pl` fix lands; emitters that only understand `cut_ite` (scala/elixir/wat/fsharp/r) need a follow-up once y-level becomes default.

