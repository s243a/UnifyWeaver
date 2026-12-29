# PLAWK Stage A1 — Shared Runtime Dependency Inventory & Port Record

**Stage:** A1 (narrow additive runtime port)
**Status:** Draft PR — do not merge without exact-head review, green CI, and owner approval.

This document is the Stage A1 port record. The 121-token map below is a
**review inventory** for prioritizing later Stage A slices — it is **not** a
proof of dependency closure for the awk-fatal cluster (that cluster's
transitive deps are listed under Stage A1 delivered cluster).

Reproduce the inventory pins and hybrid extracts with repository-relative
commands (from the repo root):

```bash
git rev-parse origin/main
git show 1454df8cd25a0325be3cf6f8ad300a2e89c652d4:templates/targets/llvm_wam/runtime/fields.ll.mustache
python3 tests/fixtures/plawk_stage_a1/compare_awk_fatal_bodies.py
```

## Exact pins

| Ref | Full SHA |
|-----|----------|
| `origin/main` (integration base) | `84fc08afc746c4e4faa38d49fa2a68f5bf718aec` |
| Hybrid reference (pinned) | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |
| Stage A1 functional port commit | `5c332acf4487d7b5deffc6e3fce58209126c2252` |
| Branch tip at inventory refresh | `de79601db74e779b9f47f7b26b1152666351a5d9` |

Hybrid files via `git show <hybrid_ref>:<path>`. Base-commit missing-functionality
receipt: emit a default module at the main pin and show clang rejects a driver
that calls `@wam_awk_divisor_checked` (undefined symbol).

## Category totals (121 `@wam_*` tokens from `plawk_native_codegen.pl` — review inventory)

| Category | Count | Notes |
|----------|------:|-------|
| Present on main (same define signature) | 29 | Deep body classes below |
| Missing on main (hybrid define found) | 71 | Rename-aware search below |
| Prefix / fragment / global / LMDB stem | 21 | Fully resolved in §Catch-alls |
| **Total** | **121** | |

### Present body-class totals (29)

| Body class | Count |
|------------|------:|
| `identical` | 22 |
| `cosmetic_only` | 0 |
| `behavioral_diff` | 7 |

### Rename-search totals (71 missing)

| Result | Count |
|--------|------:|
| `no_equivalent` | 55 |
| `candidate_with_reason` | 16 |

## Type / state layout

| Type | Status | Notes |
|------|--------|-------|
| `%Value` | identical |  |
| `%WamAssocI64Table` | identical |  |
| `%Instruction` | identical |  |
| `%ChoicePoint` | differs | regs/saved-regs `[64 x %Value]` (main) vs `[128 x %Value]` (hybrid); hybrid `%WamState` adds obj_meta/obj_entries/reader fields |
| `%WamState` | differs | regs/saved-regs `[64 x %Value]` (main) vs `[128 x %Value]` (hybrid); hybrid `%WamState` adds obj_meta/obj_entries/reader fields |
| `%WamFieldBuf` | hybrid_only | needed by later fields/wamo/eval ports |
| `%WamStrBuf` | hybrid_only | needed by later fields/wamo/eval ports |
| `%WamMetaRow` | hybrid_only | needed by later fields/wamo/eval ports |
| `%WamEntryRow` | hybrid_only | needed by later fields/wamo/eval ports |
| `%WamCatchFrame` | hybrid_only | needed by later fields/wamo/eval ports |

`%Value = { i32, i64 }` and `%WamAssocI64Table` match. Do **not** auto-merge `state.ll.mustache` / `types.ll.mustache` from hybrid.

## Present-same-sig deep compare (29)

Method: compare full signatures (return + args); record layouts of types used; normalize bodies (strip comments/whitespace; SSA/label rename) → `identical` / `cosmetic_only` / `behavioral_diff`.

| Symbol | Body class | Sig match | Conditional availability | Diff / notes |
|--------|------------|-----------|--------------------------|--------------|
| `@wam_assoc_i64_free` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_assoc_i64_get` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_assoc_i64_inc` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_assoc_i64_iter_next` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_assoc_i64_key_at` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_assoc_i64_new` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_assoc_i64_value_at` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_atom_field_f64_value` | behavioral_diff | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | Main parses the field slice with libc @strtod; hybrid calls @wam_awk_strtod (awk-compatible numeric conversion, missing on main). Same signature/%Value layou... |
| `@wam_atom_field_i64_cmp_value` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_atom_field_i64_value` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_atom_field_slice_value` | behavioral_diff | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | Hybrid adds an FS-regex path via @wam_fs_regex_field_slice_value when @wam_fs_regex_pattern_ptr is set; main is separator-byte field slicing only. \| auto: hy... |
| `@wam_atom_to_string` | behavioral_diff | True | unconditional core state/runtime helper | Hybrid recognizes owned string-value (SV) handles (tag bit 2^61) and returns their byte pointer; main atom-table lookup path only (no SV tag branch). \| auto:... |
| `@wam_cleanup` | identical | True | unconditional core state/runtime helper | — |
| `@wam_deref_value` | identical | True | unconditional core state/runtime helper | body IR text match; %WamState layout differs (shared prefix field indices; width still diverges) |
| `@wam_heap_push` | identical | True | unconditional core state/runtime helper | body IR text match; %WamState layout differs (shared prefix field indices; width still diverges) |
| `@wam_intern_atom` | identical | True | unconditional core state/runtime helper | — |
| `@wam_label_pc` | identical | True | unconditional core state/runtime helper | body IR text match; %WamState layout differs (shared prefix field indices; width still diverges) |
| `@wam_object_call_i64` | identical | True | emit_wamo_loader(true) — opt-in; default modules omit wam_object_support_ir/1 | body IR text match; %WamState layout differs (shared prefix field indices; width still diverges) |
| `@wam_object_load` | identical | True | emit_wamo_loader(true) — opt-in; default modules omit wam_object_support_ir/1 | body IR text match; %WamState layout differs (shared prefix field indices; width still diverges) |
| `@wam_prepare_call` | behavioral_diff | True | unconditional core state/runtime helper | Hybrid calls @wam_catch_reset before arming the call; main prepare_call has no catch-frame reset. \| auto: hybrid-only calls: ['wam_catch_reset'] |
| `@wam_set_reg` | identical | True | unconditional core state/runtime helper | body IR text match; %WamState layout differs (shared prefix field indices; width still diverges) |
| `@wam_slice_i64_parse_value` | identical | True | unconditional core state/runtime helper | — |
| `@wam_state_free` | behavioral_diff | True | unconditional core state/runtime helper | Hybrid frees additional object-meta / catch / reader fields present only on hybrid %WamState; main frees the narrower 64-reg state. \| auto: normalized line c... |
| `@wam_state_new` | behavioral_diff | True | unconditional core state/runtime helper | Allocates/zeroes register file using width constant: main 64 vs hybrid 128, matching %WamState / %ChoicePoint layout divergence. Not safe to treat as interch... |
| `@wam_stream_close_value` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_stream_open_value` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_stream_read_line_transient_value` | behavioral_diff | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | Hybrid line reader is RS-mode aware (regex RS via @wam_rs_regex_find, RT update via @wam_rt_set/@wam_rt_clear, replay helper); main is a simpler newline/byte... |
| `@wam_stream_read_record` | identical | True | unconditional in default write_wam_llvm_project/3 runtime splice (not emit_wamo_loader) | — |
| `@wam_transient_atom_from_bytes` | identical | True | unconditional core state/runtime helper | — |

### Surprising behavioral diffs

- **`@wam_atom_field_f64_value`:** Main parses the field slice with libc @strtod; hybrid calls @wam_awk_strtod (awk-compatible numeric conversion, missing on main). Same signature/%Value layout. | auto: main-only calls: ['strtod']; hybrid-only calls: ['wam_awk_strtod']
- **`@wam_atom_field_slice_value`:** Hybrid adds an FS-regex path via @wam_fs_regex_field_slice_value when @wam_fs_regex_pattern_ptr is set; main is separator-byte field slicing only. | auto: hybrid-only calls: ['wam_fs_regex_field_slice_value']; normalized line count main=125 hybrid=131
- **`@wam_atom_to_string`:** Hybrid recognizes owned string-value (SV) handles (tag bit 2^61) and returns their byte pointer; main atom-table lookup path only (no SV tag branch). | auto: normalized line count main=30 hybrid=39
- **`@wam_prepare_call`:** Hybrid calls @wam_catch_reset before arming the call; main prepare_call has no catch-frame reset. | auto: hybrid-only calls: ['wam_catch_reset']
- **`@wam_state_free`:** Hybrid frees additional object-meta / catch / reader fields present only on hybrid %WamState; main frees the narrower 64-reg state. | auto: normalized line count main=51 hybrid=74
- **`@wam_state_new`:** Allocates/zeroes register file using width constant: main 64 vs hybrid 128, matching %WamState / %ChoicePoint layout divergence. Not safe to treat as interchangeable. | auto: register-file width constant 64(main) vs 128(hybrid); normalized line count main=69 hybrid=79
- **`@wam_stream_read_line_transient_value`:** Hybrid line reader is RS-mode aware (regex RS via @wam_rs_regex_find, RT update via @wam_rt_set/@wam_rt_clear, replay helper); main is a simpler newline/byte reader without those globals. | auto: hybrid-only calls: ['memcmp', 'wam_rs_regex_find', 'wam_rt_clear', 'wam_rt_set', 'wam_stream_reader_set_replay']; normalized line count main=125 hybrid=251

## Missing on main — rename-aware search (71)

Search methods (per symbol): exact define name on main; stem-token overlap on main `@wam_*` defines; semantic alias dictionary (`getline`/`read_line`/`strnum`/`numeric_cmp`/`field_buf`/…); curated PLAWK alias map; `wam_*` callee-set overlap excluding `execute_builtin`.

### Candidates with reason (16)

| Missing symbol | Candidate on main | Confidence | Reason |
|----------------|-------------------|------------|--------|
| `@wam_atom_field_strnum_cmp_int` | @wam_atom_field_i64_cmp_value | medium | Main has integer field compare; hybrid strnum_cmp_* adds awk strnum duality (numeric-if-looks-numeric) |
| `@wam_awk_strtod` | libc @strtod (inlined in @wam_atom_field_f64_value on main) | medium | Main calls @strtod directly; hybrid routes numeric parse through @wam_awk_strtod |
| `@wam_fields_get` | @wam_atom_field_slice_value / @wam_atom_field_* family | medium | Main parses fields from atom values; hybrid %WamFieldBuf mutable buffer API is absent |
| `@wam_getline_file` | @wam_stream_open_value + @wam_stream_read_line_transient_value | medium | Main has stream open/read-line primitives; hybrid getline_* wraps path→open→read for awk getline semantics |
| `@wam_getline_file_record` | @wam_stream_open_value + @wam_stream_read_record | medium | Record-oriented cousin of stream read; not a drop-in (RS-mode/globals differ on hybrid) |
| `@wam_getline_main_record` | @wam_stream_read_record | medium | Main record reader exists; hybrid getline_main_record is awk-facing wrapper |
| `@wam_getline_main_var` | @wam_stream_read_line_transient_value | medium | Same underlying line reader; hybrid adds awk variable-binding / handle conventions |
| `@wam_object_call_assoc` | @wam_object_call_i64 | medium | wam_* callee overlap ['wam_cleanup', 'wam_deref_value', 'wam_heap_push', 'wam_prepare_call', 'wam_set_reg'] (n=5) |
| `@wam_object_call_assoc_str` | @wam_object_call_i64 | medium | wam_* callee overlap ['wam_cleanup', 'wam_deref_value', 'wam_heap_push', 'wam_prepare_call', 'wam_set_reg'] (n=5) |
| `@wam_object_call_bytes` | @wam_object_call_i64 (emit_wamo_loader) | medium | Same family; bytes/f64/assoc/posarray/record variants missing on main |
| `@wam_object_call_f64` | @wam_object_call_i64 (emit_wamo_loader) | medium | Same object-call family; main only ships i64 variant under emit_wamo_loader(true) |
| `@wam_object_call_posarray` | @wam_object_call_i64 | medium | wam_* callee overlap ['wam_cleanup', 'wam_deref_value', 'wam_heap_push', 'wam_prepare_call', 'wam_set_reg'] (n=5) |
| `@wam_object_call_posarray_str` | @wam_object_call_i64 | medium | wam_* callee overlap ['wam_cleanup', 'wam_deref_value', 'wam_heap_push', 'wam_prepare_call', 'wam_set_reg'] (n=5) |
| `@wam_object_call_record` | @wam_object_call_i64 | medium | wam_* callee overlap ['wam_cleanup', 'wam_deref_value', 'wam_heap_push', 'wam_prepare_call', 'wam_set_reg'] (n=5) |
| `@wam_object_load_cached` | @wam_object_load (emit_wamo_loader) | high | Uncached loader present on main when emit_wamo_loader(true); cached variant hybrid-only |
| `@wam_regex_match` | @wam_regex_field_match | medium | Main has field-scoped regex match helper; not general @wam_regex_match/gsub |

### No equivalent (55)

All other missing symbols: no drop-in rename found. Weak/low-confidence name overlaps (if any) are recorded in JSON under `rename_search.candidates` but are **not** treated as ports.

<details><summary>No-equivalent symbols by hybrid provider</summary>

- `templates/targets/llvm_wam/runtime/strnum.ll.mustache` (22): `@wam_awk_f64_to_i64`, `@wam_awk_field_int_value`, `@wam_awk_i64_text`, `@wam_awk_num_text`, `@wam_intern_i64_decimal`, `@wam_print_awk_number`, `@wam_strnum_cmp`, `@wam_strnum_cmp_double`, `@wam_strnum_cmp_int`, `@wam_strnum_cmp_slices`, `@wam_strnum_truth`, `@wam_sv_commit`, `@wam_sv_cstr`, `@wam_sv_data`, `@wam_sv_dup`, `@wam_sv_eq_id`, `@wam_sv_free`, `@wam_sv_grow`, `@wam_sv_key`, `@wam_sv_len`, `@wam_sv_reserve`, `@wam_sv_set`
- `templates/targets/llvm_wam/runtime/fields.ll.mustache` (13): `@wam_atom_field_cstr`, `@wam_atom_field_strnum_cmp_double`, `@wam_awk_divisor_checked`, `@wam_awk_divisor_checked_i64`, `@wam_awk_field_index_checked`, `@wam_fields_free`, `@wam_fields_join`, `@wam_fields_join_str`, `@wam_fields_new`, `@wam_fields_set`, `@wam_intern_subsep_key_comp`, `@wam_str_split_into`, `@wam_str_split_into_re`
- `templates/targets/llvm_wam/runtime/assoc_table.ll.mustache` (9): `@wam_assoc_f64_add`, `@wam_assoc_f64_set`, `@wam_assoc_f64_value_at`, `@wam_assoc_i64_delete`, `@wam_assoc_i64_exists`, `@wam_assoc_i64_print`, `@wam_assoc_i64_set`, `@wam_assoc_str_print`, `@wam_assoc_sv_delete`
- `templates/targets/llvm_wam/runtime/streams.ll.mustache` (5): `@wam_argc`, `@wam_argv_get`, `@wam_environ_get`, `@wam_getline_pipe`, `@wam_getline_pipe_record`
- `templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache` (3): `@wam_object_entry_index`, `@wam_object_eval`, `@wam_object_vm_entry_pc`
- `templates/targets/llvm_wam/runtime/regex.ll.mustache` (3): `@wam_regex_gsub`, `@wam_rs_regex_init`, `@wam_rt_set`

</details>

## Catch-all / prefix tokens (21) — fully resolved

### String-prefix fragments

#### `@wam_assoc_`

- **Kind:** string_prefix_fragment
- **How generated:** String prefix / substring token in plawk_native_codegen.pl allowlists (member(Allowed, ["@wam_assoc_i64_new(", ..., "@wam_assoc_f64_"])) and sub_string(..., "@wam_assoc_f64_") for f64-mode detection. Does not concatenate arbitrary suffixes at emit time for unknown names; concrete symbols are the fixed assoc_table.ll.mustache defines.
- **Concrete symbols (19):** `@wam_assoc_f64_add`, `@wam_assoc_f64_get`, `@wam_assoc_f64_print`, `@wam_assoc_f64_set`, `@wam_assoc_f64_value_at`, `@wam_assoc_i64_delete`, `@wam_assoc_i64_exists`, `@wam_assoc_i64_free`, `@wam_assoc_i64_get`, `@wam_assoc_i64_inc`, `@wam_assoc_i64_iter_next`, `@wam_assoc_i64_key_at`, `@wam_assoc_i64_new`, `@wam_assoc_i64_print`, `@wam_assoc_i64_resize`, `@wam_assoc_i64_set`, `@wam_assoc_i64_value_at`, `@wam_assoc_str_print`, `@wam_assoc_sv_delete`

#### `@wam_assoc_f64_`

- **Kind:** string_prefix_fragment
- **How generated:** Prefix for f64 assoc entry points; codegen concatenates/matches @wam_assoc_f64_add|set|value_at via substring and typed emit paths.
- **Concrete symbols (5):** `@wam_assoc_f64_add`, `@wam_assoc_f64_get`, `@wam_assoc_f64_print`, `@wam_assoc_f64_set`, `@wam_assoc_f64_value_at`

#### `@wam_object_call_`

- **Kind:** string_prefix_fragment
- **How generated:** Prefix naming family for typed object-call helpers. Codegen emits call sites to concrete @wam_object_call_{i64,f64,bytes,assoc,assoc_str,posarray,posarray_str,record} from wamo_loader.ll.mustache, and embeds a local define for @wam_object_call_posarray_value inside plawk_native_codegen.pl (dual value+kind tables).
- **Concrete symbols (9):** `@wam_object_call_assoc`, `@wam_object_call_assoc_str`, `@wam_object_call_bytes`, `@wam_object_call_f64`, `@wam_object_call_i64`, `@wam_object_call_posarray`, `@wam_object_call_posarray_str`, `@wam_object_call_posarray_value`, `@wam_object_call_record`

#### `@wam_rt_`

- **Kind:** string_prefix_fragment
- **How generated:** Prefix covering RT (awk match text) globals (@wam_rt_ptr/@wam_rt_len/@wam_rt_buf/@wam_rt_cap/@wam_rt_suppress) emitted from wam_llvm_target.pl globals block, plus helpers @wam_rt_set/@wam_rt_clear in regex.ll.mustache. Codegen loads @wam_rt_ptr/@wam_rt_len for RT; not a define itself.
- **Concrete symbols (7):** `@wam_rt_buf`, `@wam_rt_cap`, `@wam_rt_clear`, `@wam_rt_len`, `@wam_rt_ptr`, `@wam_rt_set`, `@wam_rt_suppress`

#### `@wam_object_call_posarray_value`

- **Kind:** codegen_local_define (not a mere prefix)
- **Hybrid provider:** examples/plawk/codegen/llvm/plawk_native_codegen.pl (embedded define)
- **Signature:** `i1 (%WamState* %vm, i32 %entry_pc, i32 %nargs, %Value* %args, i32 %out_reg, %WamAssocI64Table* %table, %WamAssocI64Table* %kindtable)`
- **Main:** absent
- **Notes:** Not a mere prefix fragment: full helper defined inside plawk_native_codegen.pl for dual-table (value+kind) positional arrays; walks flat list into assoc tables via @wam_assoc_i64_set.

### Globals (RS / RT / SUBSEP / FS regex)

| Symbol | Hybrid provider | Hybrid decl (abbrev) | On main? |
|--------|-----------------|----------------------|----------|
| `@wam_rs_ptr` | `src/unifyweaver/targets/wam_llvm_target.pl` | `@wam_rs_ptr = global i8* getelementptr inbounds ([2 x i8], [2 x i8]* @.wam_rs_default, i64` | False |
| `@wam_rs_len` | `src/unifyweaver/targets/wam_llvm_target.pl` | `@wam_rs_len = global i64 1` | False |
| `@wam_rs_mode` | `src/unifyweaver/targets/wam_llvm_target.pl` | `@wam_rs_mode = global i8 0` | False |
| `@wam_rt_ptr` | `src/unifyweaver/targets/wam_llvm_target.pl` | `@wam_rt_ptr = global i8* getelementptr inbounds ([1 x i8], [1 x i8]* @.wam_rt_empty, i64 0` | False |
| `@wam_rt_len` | `src/unifyweaver/targets/wam_llvm_target.pl` | `@wam_rt_len = global i64 0` | False |
| `@wam_subsep_ptr` | `src/unifyweaver/targets/wam_llvm_target.pl` | `@wam_subsep_ptr = global i8* getelementptr inbounds ([2 x i8], [2 x i8]* @.wam_subsep_defa` | False |
| `@wam_subsep_len` | `src/unifyweaver/targets/wam_llvm_target.pl` | `@wam_subsep_len = global i64 1` | False |
| `@wam_fs_regex_pattern_ptr` | `templates/targets/llvm_wam/runtime/regex.ll.mustache` | `@wam_fs_regex_pattern_ptr = internal global i8* null` | False |

Related hybrid-only globals (not in the 121 list but in the same blocks): `@wam_rs_regex_cache`, `@wam_rt_buf`, `@wam_rt_cap`, `@wam_rt_suppress`, `@wam_fs_regex_cache`.

### LMDB cache stems → C providers

All eight map to exported functions in hybrid `src/unifyweaver/targets/wam_cache_lmdb.c` (schema helper: `wam_cache_lmdb_schema.c`). Codegen `plawk_cache_fn/5` emits `declare void @…` when cache backend=`lmdb`. **Absent on main pin** (no `wam_cache_lmdb.c`).

| Symbol | C function |
|--------|------------|
| `@wam_cache_commit_lmdb` | `wam_cache_commit_lmdb` |
| `@wam_cache_commit_lmdb_str` | `wam_cache_commit_lmdb_str` |
| `@wam_cache_commit_lmdb_str_sub` | `wam_cache_commit_lmdb_str_sub` |
| `@wam_cache_commit_lmdb_sub` | `wam_cache_commit_lmdb_sub` |
| `@wam_cache_load_lmdb` | `wam_cache_load_lmdb` |
| `@wam_cache_load_lmdb_str` | `wam_cache_load_lmdb_str` |
| `@wam_cache_load_lmdb_str_sub` | `wam_cache_load_lmdb_str_sub` |
| `@wam_cache_load_lmdb_sub` | `wam_cache_load_lmdb_sub` |

## Consumers

- **Primary:** `examples/plawk/codegen/llvm/plawk_native_codegen.pl` — **121** unique `@wam_*` (the 121 list).
- **Secondary (separate count):** `examples/plawk/codegen/llvm/plawk_stache.pl` — **4** symbols: `@wam_assoc_f64_set`, `@wam_assoc_i64_get`, `@wam_assoc_i64_inc`, `@wam_assoc_str_print`.
- Counted separately; not part of the 121 required tokens.

## Stage A1 delivered cluster

**Cluster:** `awk_fatal_checks`

**Emission:** **OPT-IN via emit_awk_fatal_runtime(true)** (default: omitted (byte-identical to pre-A1 main when option absent/false)). Verified opt-in on branch: `True`.

**Symbols from the 121 list:**
- `@wam_awk_field_index_checked`
- `@wam_awk_divisor_checked`
- `@wam_awk_divisor_checked_i64`

**Support (not in 121):**
- `@wam_awk_div_zero_fatal`
- `declare i32 @fflush(i8*)`

- Fragment: `templates/targets/llvm_wam/runtime/awk_fatal_checks.ll.mustache`
- Export: `llvm_awk_fatal_runtime_ir/1`
- Transitive deps: {'globals': [], 'types': [], 'helpers': ['@write', '@exit', '@fflush', '@wam_awk_div_zero_fatal'], 'notes': 'Zero coupling to %Value/%WamState/field buffers/streams/assoc'}


### How ported (additive, not a wholesale shared-file copy)

- New fragment `templates/targets/llvm_wam/runtime/awk_fatal_checks.ll.mustache` (plain IR; no `template_library` yet).
- New export `llvm_awk_fatal_runtime_ir/1` on `main`’s `wam_llvm_target`.
- `write_wam_llvm_project/3` splices the fragment into `runtime_functions` **only when** `emit_awk_fatal_runtime(true)`.
- Default (option absent/false) restores byte-identical IR to pre-A1 `main` (verified by suite).
- `pattern_stache.pl`, PTX/GPU, and hybrid `wam_llvm_target.pl` tip were **not** copied.

### Compatibility tests

`tests/core/test_wam_llvm_awk_fatal_runtime.pl`

- Base evidence: default module (no opt-in) does not emit the helpers; linking a driver that calls `@wam_awk_divisor_checked` fails with an undefined reference.
- Opt-in evidence: buffered stdout prefix + exact stderr (including trailing newline) + exit 2; divisor fatals use a merged-stream probe to pin fflush-before-diagnostic; negative-field keeps hybrid write(2)-then-exit order.
- Explicit check that `emit_awk_fatal_runtime(false)` and the default (option absent) produce equivalent module output.
- Argv-safe `process_create(path(clang), [...])` (paths with spaces).
- Body compare fixture vs hybrid fragment for the four defines + two error constants.

### Host deps and I/O order

The opt-in fragment declares `@fflush` but requires the host module's `@write` /
`@exit` declarations (`write_wam_llvm_project/3` externals + `state.ll.mustache`).
Divisor fatals flush buffered stdout before the diagnostic; negative-field writes
stderr then `exit(2)` (stdout flush after) — inherited hybrid order, not a bug.

### `heap_grow` / default emit

Because emission is **opt-in**, default modules never contain awk-fatal `exit(2)`.
`tests/core/test_wam_llvm_heap_grow.pl` keeps its original module-wide
`exit(i32 2)` assertion unchanged (no scoping required).


## Remaining missing clusters (with key transitive deps)

### `templates/targets/llvm_wam/runtime/strnum.ll.mustache` (23 missing from 121)

- `@wam_awk_f64_to_i64`
- `@wam_awk_field_int_value`
- `@wam_awk_i64_text`
- `@wam_awk_num_text`
- `@wam_awk_strtod`
- `@wam_intern_i64_decimal`
- `@wam_print_awk_number`
- `@wam_strnum_cmp`
- `@wam_strnum_cmp_double`
- `@wam_strnum_cmp_int`
- `@wam_strnum_cmp_slices`
- `@wam_strnum_truth`
- `@wam_sv_commit`
- `@wam_sv_cstr`
- `@wam_sv_data`
- `@wam_sv_dup`
- `@wam_sv_eq_id`
- `@wam_sv_free`
- `@wam_sv_grow`
- `@wam_sv_key`
- `@wam_sv_len`
- `@wam_sv_reserve`
- `@wam_sv_set`

**Types:** `%Value`, `%WamI64Parse`
**Support helpers (sample):** `@wam_atom_field_f64_value`, `@wam_atom_field_i64_value`, `@wam_atom_to_string`, `@wam_awk_num_fmt`, `@wam_awk_numeric_start`, `@wam_intern_atom`, `@wam_looks_numeric`, `@wam_strnum_slice_buf`, `@wam_strnum_slice_cap`

### `templates/targets/llvm_wam/runtime/fields.ll.mustache` (12 missing from 121)

- `@wam_atom_field_cstr`
- `@wam_atom_field_strnum_cmp_double`
- `@wam_atom_field_strnum_cmp_int`
- `@wam_fields_free`
- `@wam_fields_get`
- `@wam_fields_join`
- `@wam_fields_join_str`
- `@wam_fields_new`
- `@wam_fields_set`
- `@wam_intern_subsep_key_comp`
- `@wam_str_split_into`
- `@wam_str_split_into_re`

**Types:** `%Value`, `%WamAssocI64Entry`, `%WamAssocI64Table`, `%WamFieldBuf`, `%WamI64Parse`, `%WamSlice`
**Globals:** `@wam_field_cstr_buf`, `@wam_field_cstr_cap`
**Support helpers (sample):** `@wam_assoc_i64_set`, `@wam_atom_field_i64_value`, `@wam_atom_field_slice_value`, `@wam_awk_div_zero_fatal`, `@wam_field_cstr_buf`, `@wam_field_cstr_cap`, `@wam_fields_new_re`, `@wam_i64_cmp_value`, `@wam_intern_atom`, `@wam_strnum_cmp_double`, `@wam_strnum_cmp_int`, `@wam_subsep_comp_slice`, `@wam_subsep_len`, `@wam_subsep_ptr`, `@wam_sv_free`, `@wam_sv_set`

### `templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache` (11 missing from 121)

- `@wam_object_call_assoc`
- `@wam_object_call_assoc_str`
- `@wam_object_call_bytes`
- `@wam_object_call_f64`
- `@wam_object_call_posarray`
- `@wam_object_call_posarray_str`
- `@wam_object_call_record`
- `@wam_object_entry_index`
- `@wam_object_eval`
- `@wam_object_load_cached`
- `@wam_object_vm_entry_pc`

**Types:** `%Compound`, `%Value`, `%WamAssocI64Table`, `%WamEntryRow`, `%WamState`
**Support helpers (sample):** `@wam_assoc_i64_inc`, `@wam_assoc_i64_set`, `@wam_atom_to_string`, `@wam_cleanup`, `@wam_compiler_cache_count`, `@wam_compiler_cache_paths`, `@wam_compiler_cache_pcs`, `@wam_compiler_cache_vms`, `@wam_deref_value`, `@wam_dyn_dup_functor`, `@wam_heap_push`, `@wam_intern_atom`, `@wam_label_pc`, `@wam_object_entry_index_bytes`, `@wam_object_load`, `@wam_object_load_bytes`, `@wam_prepare_call`, `@wam_set_reg`

### `templates/targets/llvm_wam/runtime/streams.ll.mustache` (9 missing from 121)

- `@wam_argc`
- `@wam_argv_get`
- `@wam_environ_get`
- `@wam_getline_file`
- `@wam_getline_file_record`
- `@wam_getline_main_record`
- `@wam_getline_main_var`
- `@wam_getline_pipe`
- `@wam_getline_pipe_record`

**Types:** `%Value`
**Globals:** `@wam_getline_pipe_reg_fp`, `@wam_getline_pipe_reg_ids`, `@wam_getline_pipe_reg_n`, `@wam_getline_pipe_reg_state`, `@wam_getline_reg_h`, `@wam_getline_reg_ids`, `@wam_getline_reg_n`
**Support helpers (sample):** `@wam_atom_to_string`, `@wam_getline_pipe_reg_fp`, `@wam_getline_pipe_reg_ids`, `@wam_getline_pipe_reg_n`, `@wam_getline_pipe_reg_state`, `@wam_getline_reg_h`, `@wam_getline_reg_ids`, `@wam_getline_reg_n`, `@wam_intern_atom`, `@wam_rs_len`, `@wam_rs_mode`, `@wam_rs_ptr`, `@wam_rt_clear`, `@wam_rt_set`, `@wam_rt_suppress`, `@wam_stream_open_value`, `@wam_stream_read_line_impl`, `@wam_stream_read_line_transient_value`, `@wam_sv_free`, `@wam_sv_set`, `@wam_transient_atom_from_bytes`, `@wam_transient_line_buf`

### `templates/targets/llvm_wam/runtime/assoc_table.ll.mustache` (9 missing from 121)

- `@wam_assoc_f64_add`
- `@wam_assoc_f64_set`
- `@wam_assoc_f64_value_at`
- `@wam_assoc_i64_delete`
- `@wam_assoc_i64_exists`
- `@wam_assoc_i64_print`
- `@wam_assoc_i64_set`
- `@wam_assoc_str_print`
- `@wam_assoc_sv_delete`

**Types:** `%WamAssocI64Entry`, `%WamAssocI64Table`
**Support helpers (sample):** `@wam_assoc_i64_get`, `@wam_assoc_i64_resize`, `@wam_assoc_i64_value_at`, `@wam_atom_to_string`, `@wam_sv_free`

### `templates/targets/llvm_wam/runtime/regex.ll.mustache` (4 missing from 121)

- `@wam_regex_gsub`
- `@wam_regex_match`
- `@wam_rs_regex_init`
- `@wam_rt_set`

**Types:** `%WamStrBuf`
**Support helpers (sample):** `@wam_rs_ptr`, `@wam_rs_regex_cache`, `@wam_rt_buf`, `@wam_rt_cap`, `@wam_rt_clear`, `@wam_rt_len`, `@wam_rt_ptr`, `@wam_rt_suppress`, `@wam_sb_putc`, `@wam_sb_putn`, `@wam_sv_set`

## Remaining non-`@wam_*` shared deps

| Item | Role | Status |
|------|------|--------|
| `llvm_emit_atom_field_str_cmp_guard/8` | Codegen guard helper for atom-field string compares | hybrid-side; not required by Stage A1 awk_fatal cluster |
| `llvm_emit_atom_field_strnum_cmp_guard/7` | Codegen guard helper for atom-field strnum compares | hybrid-side; depends on strnum/fields ports |
| `dynamic_store_goal` | Dynamic predicate store / assertz path in wam_target | later wam_target.pl port; out of A1 |
| `wam_bootstrap_compiler` | Bootstrap compiler for WAMO/eval paths | needed with object_eval / wamo extras |
| `template_library` | Mustache template assembly substrate | hybrid uses split runtime/*.ll.mustache; main still embeds much IR in wam_llvm_target.pl |
| `wam_llvm_runtime_libs` | Runtime library packaging / link units | later substrate PR |
| `state/types mustache reconciliation` | %WamState register width 64(main) vs 128(hybrid); hybrid-only %WamFieldBuf/%WamStrBuf/WAMO types | do not auto-merge; required before fields/wamo ports that touch state layout |

## Suggested later Stage A slices

1. **strnum core** (`wam_strnum_*`, awk number text/strtod/SV) — watch behavioral gap vs main `@strtod` inlining.
2. **assoc extensions** (`set`/`delete`/`exists`/`print`/`f64_*`).
3. **fields / SUBSEP / str_split** — needs `%WamFieldBuf` on main types.
4. **streams / getline / argc** — RS/RT globals + heavier I/O; note behavioral gap already in `@wam_stream_read_line_transient_value`.
5. **regex / RT** — POSIX regex + RT globals.
6. **wamo_loader extras** — after `emit_wamo_loader` parity review; register-width reconciliation first if state-touching.
7. **LMDB cache** C + optional linkage.
8. **`template_library` + `wam_llvm_runtime_libs`** assembly path.

## Assumptions requiring review

1. Stage A1 awk fatal helpers remain **opt-in** (`emit_awk_fatal_runtime(true)`); default modules stay byte-identical to pre-A1 main.
2. Fatal messages keep hybrid `plawk: fatal: ...` wording.
3. `exit(2)` after `fflush(null)` matches intended awk/gawk fatal semantics for this slice.
4. Hybrid register-file width (128) vs main (64) remains unresolved and out of scope for A1 — but several "present" helpers already **behaviorally** depend on it (`state_new`/`state_free`) or call hybrid-only catch/RS/RT paths.
5. No change to `wam_check_aggregates/2`, continuation, foreign kernels, or `dynamic_store_goal` in A1.

## Out of scope

- Modern PLAWK overlay (`examples/plawk/codegen/llvm/**`, full `tests/test_plawk_*.pl`)
- CI job wiring for PLAWK
- Wholesale hybrid merge

## Per-symbol summary table (121)

| Symbol | Category | Main provider | Hybrid provider |
|--------|----------|---------------|-----------------|
| `@wam_argc` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_argv_get` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_assoc_` | prefix_or_fragment | substring |  |
| `@wam_assoc_f64_` | prefix_or_fragment |  |  |
| `@wam_assoc_f64_add` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_f64_set` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_f64_value_at` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_delete` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_exists` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_free` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_get` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_inc` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_iter_next` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_key_at` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_new` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_print` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_set` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_i64_value_at` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_str_print` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_assoc_sv_delete` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |
| `@wam_atom_field_cstr` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_atom_field_f64_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_atom_field_i64_cmp_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_atom_field_i64_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_atom_field_slice_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_atom_field_strnum_cmp_double` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_atom_field_strnum_cmp_int` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_atom_to_string` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | src/unifyweaver/targets/wam_llvm_target.pl |
| `@wam_awk_divisor_checked` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_awk_divisor_checked_i64` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_awk_f64_to_i64` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_awk_field_index_checked` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_awk_field_int_value` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_awk_i64_text` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_awk_num_text` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_awk_strtod` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_cache_commit_lmdb` | prefix_or_fragment |  |  |
| `@wam_cache_commit_lmdb_str` | prefix_or_fragment |  |  |
| `@wam_cache_commit_lmdb_str_sub` | prefix_or_fragment |  |  |
| `@wam_cache_commit_lmdb_sub` | prefix_or_fragment |  |  |
| `@wam_cache_load_lmdb` | prefix_or_fragment |  |  |
| `@wam_cache_load_lmdb_str` | prefix_or_fragment |  |  |
| `@wam_cache_load_lmdb_str_sub` | prefix_or_fragment |  |  |
| `@wam_cache_load_lmdb_sub` | prefix_or_fragment |  |  |
| `@wam_cleanup` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache |
| `@wam_deref_value` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache |
| `@wam_environ_get` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_fields_free` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_fields_get` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_fields_join` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_fields_join_str` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_fields_new` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_fields_set` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_fs_regex_pattern_ptr` | prefix_or_fragment |  |  |
| `@wam_getline_file` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_getline_file_record` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_getline_main_record` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_getline_main_var` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_getline_pipe` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_getline_pipe_record` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_heap_push` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache |
| `@wam_intern_atom` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | src/unifyweaver/targets/wam_llvm_target.pl |
| `@wam_intern_i64_decimal` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_intern_subsep_key_comp` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_label_pc` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache |
| `@wam_object_call_` | prefix_or_fragment | substring |  |
| `@wam_object_call_assoc` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_call_assoc_str` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_call_bytes` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_call_f64` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_call_i64` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_call_posarray` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_call_posarray_str` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_call_posarray_value` | prefix_or_fragment |  |  |
| `@wam_object_call_record` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_entry_index` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_eval` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_load` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_load_cached` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_object_vm_entry_pc` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |
| `@wam_prepare_call` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache |
| `@wam_print_awk_number` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_regex_gsub` | missing_on_main |  | templates/targets/llvm_wam/runtime/regex.ll.mustache |
| `@wam_regex_match` | missing_on_main |  | templates/targets/llvm_wam/runtime/regex.ll.mustache |
| `@wam_rs_len` | prefix_or_fragment |  |  |
| `@wam_rs_mode` | prefix_or_fragment |  |  |
| `@wam_rs_ptr` | prefix_or_fragment |  |  |
| `@wam_rs_regex_init` | missing_on_main |  | templates/targets/llvm_wam/runtime/regex.ll.mustache |
| `@wam_rt_` | prefix_or_fragment |  |  |
| `@wam_rt_len` | prefix_or_fragment |  |  |
| `@wam_rt_ptr` | prefix_or_fragment |  |  |
| `@wam_rt_set` | missing_on_main |  | templates/targets/llvm_wam/runtime/regex.ll.mustache |
| `@wam_set_reg` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache |
| `@wam_slice_i64_parse_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_state_free` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache |
| `@wam_state_new` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache |
| `@wam_stream_close_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_stream_open_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_stream_read_line_transient_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_stream_read_record` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/streams.ll.mustache |
| `@wam_strnum_cmp` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_strnum_cmp_double` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_strnum_cmp_int` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_strnum_cmp_slices` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_strnum_truth` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_str_split_into` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_str_split_into_re` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |
| `@wam_subsep_len` | prefix_or_fragment |  |  |
| `@wam_subsep_ptr` | prefix_or_fragment |  |  |
| `@wam_sv_commit` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_sv_cstr` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_sv_data` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_sv_dup` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_sv_eq_id` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_sv_free` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_sv_grow` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_sv_key` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_sv_len` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_sv_reserve` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_sv_set` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |
| `@wam_transient_atom_from_bytes` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | src/unifyweaver/targets/wam_llvm_target.pl |



## Evidence appendix (Stage A1 refresh)

### Emission policy
Helpers are **opt-in** via `emit_awk_fatal_runtime(true)` (or `llvm_awk_fatal_runtime_ir/1` append).
Default `write_wam_llvm_project/3` output is unchanged vs base. `test_wam_llvm_heap_grow.pl`
keeps its original module-wide `exit(i32 2)` check.

### Base-commit missing-functionality receipt
Against checkout at `84fc08afc746c4e4faa38d49fa2a68f5bf718aec`:
- Default-emitted module has no `wam_awk_divisor_checked` / `wam_awk_field_index_checked`.
- Appending a driver that calls `@wam_awk_divisor_checked` → clang fails with
  `use of undefined value '@wam_awk_divisor_checked'`.
- Reproducible via the suite test `default_emit_fails_to_link_with_undefined_divisor_symbol`
  and `python3 tests/fixtures/plawk_stage_a1/compare_awk_fatal_bodies.py` on the port tip.

### LLVM IR compare (default emit)
| Module | Result | SHA-256 (prefix) |
|--------|--------|------------------|
| plain `ir_probe/1` | byte-identical | `aac93ab138db26aa…` (880140 bytes) |
| `make_list/2` | byte-identical | `c0256843eff38e38…` (881070 bytes) |
| `parent/2` + `foreign_lowering(true)` | byte-identical | `688eb64ce8e978a0…` (880575 bytes) |
| plain + `emit_awk_fatal_runtime(true)` | differs by awk-fatal fragment only | head `b799f23aa79563d7…` |

### PTX / GPU compare
No PTX sources touched in this PR (`git diff` empty under `ptx_*`).
Representative generated artifacts identical base vs head:
- `ptx_body_shape` tree_distance report term SHA `8155b7464cbabe46…`
- `ptx_row_lower(near/4, …)` export term SHA `edb42f05b910d06a…`

### Pre-existing suite failures (same on base and head)
| Suite | Shared failure |
|-------|----------------|
| `test_wam_llvm_aggregate.pl` | `number_fact/1` not in predicate list |
| `test_wam_llvm_builtin_execution.pl` | `setof/3` compile route missing |
| `test_wam_llvm_lowered_emitter.pl` | `lw_choice/2` unexpected_shape(clause_chain) |

Aggregate/continuation alternative coverage that **does** pass on head:
- `tests/core/test_wam_llvm_findall_execution.pl` (M9 all passed)
- `tests/test_wam_text_parser.pl` (34 passed; includes begin_aggregate recognition / `wam_check_aggregates` surface)

### CI discovery of new suite
`.github/workflows/test.yml` lists core tests **explicitly**; it does **not** glob `tests/core/test_wam_llvm_*.pl`.
Therefore `tests/core/test_wam_llvm_awk_fatal_runtime.pl` is **not** auto-discovered or run by existing CI (no CI wiring added in this stage).
Recommended future home (pending owner): the primary Linux `test` job — already has
`swipl` and `python3`; does **not** currently install `clang` (suite uses
`condition(clang_available)` and would skip without it).
