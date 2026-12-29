# PLAWK Stage A1 — Shared Runtime Dependency Inventory & Port Record

**Stage:** A1 (narrow additive runtime port)
**Status:** Draft PR — do not merge without exact-head review, green CI, and owner approval.

## Exact pins

| Ref | Full SHA |
|-----|----------|
| `origin/main` (integration base) | `84fc08afc746c4e4faa38d49fa2a68f5bf718aec` |
| Hybrid reference (pinned) | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |
| Hybrid branch tip at fetch | `1454df8cd25a0325be3cf6f8ad300a2e89c652d4` |
| Stage A1 functional port commit | `5c332acf4487d7b5deffc6e3fce58209126c2252` |
| Stage A1 branch tip | use `git rev-parse origin/cursor/plawk-a1-awk-fatal-runtime-31e2` (docs-only commits may sit above the port) |

Hybrid branch tip matched the pinned reviewed commit (includes merged #4693, #4694, #4696).
Earlier plan analyzed hybrid `f98a215497d22bbfd472c76f35ddb8518da27663` / main `72af3ed25e538245142d581d23ec162d4762d875`; this Stage A1 re-verified against the pins above.

## `@wam_*` inventory (121 required tokens)

### Count explanation

The 121 tokens are unique @wam_* matches from plawk_native_codegen.pl. Some are string-prefix fragments (e.g. @wam_assoc_, @wam_object_call_, @wam_rt_) or globals (@wam_rs_ptr) or LMDB name stems without define on tip templates (cache_*_lmdb*).

Re-verified count from `examples/plawk/codegen/llvm/plawk_native_codegen.pl` at the hybrid pin: **121** unique `@wam_*` matches (unchanged from the earlier plan).

### Totals by category (rename-aware define scan on `main` templates + `wam_llvm_target.pl`)

| Category | Count | Meaning |
|----------|------:|---------|
| Present on `main` (same define signature) | 29 | Provider already exists on `main` |
| Missing on `main` (hybrid define found) | 71 | Genuine missing helpers |
| Prefix / fragment / global / LMDB stem | 21 | Not a standalone missing define on tip templates |
| **Total required tokens** | **121** | |

Of the 21 non-define tokens:
- True string-prefix fragments: 5 — `@wam_assoc_, @wam_assoc_f64_, @wam_object_call_, @wam_object_call_posarray_value, @wam_rt_`
- Globals / loads (RS/RT/SUBSEP/FS regex): 8
- LMDB cache name stems (C / cache unit, not IR defines in tip templates as `@wam_cache_*_lmdb`): 8

ABI diffs among present symbols: **0** (define argument lists matched where both sides define the symbol).

### Per-symbol map

Columns: symbol, category, main provider, hybrid provider, signatures.

| Symbol | Category | Main provider | Hybrid provider | Main args | Hybrid args |
|--------|----------|---------------|-----------------|-----------|-------------|
| `@wam_argc` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |  |  |
| `@wam_argv_get` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |  | i64 %idx |
| `@wam_assoc_` | prefix_or_fragment | substring |  |  |  |
| `@wam_assoc_f64_` | prefix_or_fragment |  |  |  |  |
| `@wam_assoc_f64_add` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |  | %WamAssocI64Table* %table, i64 %key, double %delta |
| `@wam_assoc_f64_set` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |  | %WamAssocI64Table* %table, i64 %key, double %value |
| `@wam_assoc_f64_value_at` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |  | %WamAssocI64Table* %table, i64 %slot |
| `@wam_assoc_i64_delete` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |  | %WamAssocI64Table* %table, i64 %key |
| `@wam_assoc_i64_exists` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |  | %WamAssocI64Table* %table, i64 %key |
| `@wam_assoc_i64_free` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache | %WamAssocI64Table* %table | %WamAssocI64Table* %table |
| `@wam_assoc_i64_get` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache | %WamAssocI64Table* %table, i64 %key | %WamAssocI64Table* %table, i64 %key |
| `@wam_assoc_i64_inc` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache | %WamAssocI64Table* %table, i64 %key, i64 %delta | %WamAssocI64Table* %table, i64 %key, i64 %delta |
| `@wam_assoc_i64_iter_next` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache | %WamAssocI64Table* %table, i64 %start | %WamAssocI64Table* %table, i64 %start |
| `@wam_assoc_i64_key_at` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache | %WamAssocI64Table* %table, i64 %idx | %WamAssocI64Table* %table, i64 %idx |
| `@wam_assoc_i64_new` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache | i64 %requested_cap | i64 %requested_cap |
| `@wam_assoc_i64_print` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |  | %WamAssocI64Table* %table, i64 %key |
| `@wam_assoc_i64_set` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |  | %WamAssocI64Table* %table, i64 %key, i64 %value |
| `@wam_assoc_i64_value_at` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache | %WamAssocI64Table* %table, i64 %idx | %WamAssocI64Table* %table, i64 %idx |
| `@wam_assoc_str_print` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |  | %WamAssocI64Table* %table, i64 %key |
| `@wam_assoc_sv_delete` | missing_on_main |  | templates/targets/llvm_wam/runtime/assoc_table.ll.mustache |  | %WamAssocI64Table* %table, i64 %key |
| `@wam_atom_field_cstr` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %Value %atom_value, i64 %field_index, i8 %sep |
| `@wam_atom_field_f64_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/strnum.ll.mustache | %Value %line, i64 %field_index, i8 %sep | %Value %line, i64 %field_index, i8 %sep |
| `@wam_atom_field_i64_cmp_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/fields.ll.mustache | %Value %atom_value, i64 %field_index, i8 %sep, i64 %expected, i32 %op | %Value %atom_value, i64 %field_index, i8 %sep, i64 %expected, i32 %op |
| `@wam_atom_field_i64_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/fields.ll.mustache | %Value %atom_value, i64 %field_index, i8 %sep | %Value %atom_value, i64 %field_index, i8 %sep |
| `@wam_atom_field_slice_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/fields.ll.mustache | %Value %atom_value, i64 %field_index, i8 %sep | %Value %atom_value, i64 %field_index, i8 %sep |
| `@wam_atom_field_strnum_cmp_double` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %Value %atom_value, i64 %field_index, i8 %sep, double %expected, i32 %op |
| `@wam_atom_field_strnum_cmp_int` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %Value %atom_value, i64 %field_index, i8 %sep, i64 %expected, i32 %op |
| `@wam_atom_to_string` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | src/unifyweaver/targets/wam_llvm_target.pl | i64 %id | i64 %id |
| `@wam_awk_divisor_checked` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | double %den |
| `@wam_awk_divisor_checked_i64` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | i64 %den |
| `@wam_awk_f64_to_i64` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | double %v |
| `@wam_awk_field_index_checked` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | i64 %index |
| `@wam_awk_field_int_value` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | %Value %line, i64 %field_index, i8 %sep |
| `@wam_awk_i64_text` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %v, i8* %buf |
| `@wam_awk_num_text` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | double %v, i8* %buf |
| `@wam_awk_strtod` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i8* %s |
| `@wam_cache_commit_lmdb` | prefix_or_fragment |  |  |  |  |
| `@wam_cache_commit_lmdb_str` | prefix_or_fragment |  |  |  |  |
| `@wam_cache_commit_lmdb_str_sub` | prefix_or_fragment |  |  |  |  |
| `@wam_cache_commit_lmdb_sub` | prefix_or_fragment |  |  |  |  |
| `@wam_cache_load_lmdb` | prefix_or_fragment |  |  |  |  |
| `@wam_cache_load_lmdb_str` | prefix_or_fragment |  |  |  |  |
| `@wam_cache_load_lmdb_str_sub` | prefix_or_fragment |  |  |  |  |
| `@wam_cache_load_lmdb_sub` | prefix_or_fragment |  |  |  |  |
| `@wam_cleanup` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache |  |  |
| `@wam_deref_value` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache | %WamState* %vm, %Value %v | %WamState* %vm, %Value %v |
| `@wam_environ_get` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |  | i8* %name |
| `@wam_fields_free` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %WamFieldBuf* %fb |
| `@wam_fields_get` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %WamFieldBuf* %fb, i64 %idx |
| `@wam_fields_join` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %WamFieldBuf* %fb, i8 %ofs |
| `@wam_fields_join_str` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %WamFieldBuf* %fb, i8* %sep, i64 %seplen |
| `@wam_fields_new` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | i8* %rec, i8 %sep |
| `@wam_fields_set` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %WamFieldBuf* %fb, i64 %idx, i8* %ptr, i64 %len |
| `@wam_fs_regex_pattern_ptr` | prefix_or_fragment |  |  |  |  |
| `@wam_getline_file` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |  | i8* %pathptr, i64 %pathlen, i64* %line_id_out |
| `@wam_getline_file_record` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |  | i8* %pathptr, i64 %pathlen |
| `@wam_getline_main_record` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |  | %Value %handle |
| `@wam_getline_main_var` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |  | %Value %handle, i64* %line_id_out |
| `@wam_getline_pipe` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |  | i8* %cmdptr, i64 %cmdlen, i64* %line_id_out |
| `@wam_getline_pipe_record` | missing_on_main |  | templates/targets/llvm_wam/runtime/streams.ll.mustache |  | i8* %cmdptr, i64 %cmdlen |
| `@wam_heap_push` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache | %WamState* %vm, %Value %val | %WamState* %vm, %Value %val |
| `@wam_intern_atom` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | src/unifyweaver/targets/wam_llvm_target.pl | i8* %str, i64 %len | i8* %str, i64 %len |
| `@wam_intern_i64_decimal` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %n |
| `@wam_intern_subsep_key_comp` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %Value %line, {i64, i8*, i64}* %comps, i64 %n, i8 %fs |
| `@wam_label_pc` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache | %WamState* %vm, i32 %label_idx | %WamState* %vm, i32 %label_idx |
| `@wam_object_call_` | prefix_or_fragment | substring |  |  |  |
| `@wam_object_call_assoc` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | %WamState* %vm, i32 %entry_pc, i32 %nargs, %Value* %args, i32 %out_reg, %WamAssocI64Table* %table |
| `@wam_object_call_assoc_str` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | %WamState* %vm, i32 %entry_pc, i32 %nargs, %Value* %args, i32 %out_reg, %WamAssocI64Table* %table |
| `@wam_object_call_bytes` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | %WamState* %vm, i32 %entry_pc, i32 %nargs, %Value* %args, i32 %out_reg |
| `@wam_object_call_f64` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | %WamState* %vm, i32 %entry_pc, i32 %nargs, %Value* %args, i32 %out_reg |
| `@wam_object_call_i64` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache | %WamState* %vm, i32 %entry_pc, i32 %nargs, %Value* %args, i32 %out_reg | %WamState* %vm, i32 %entry_pc, i32 %nargs, %Value* %args, i32 %out_reg |
| `@wam_object_call_posarray` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | %WamState* %vm, i32 %entry_pc, i32 %nargs, %Value* %args, i32 %out_reg, %WamAssocI64Table* %table |
| `@wam_object_call_posarray_str` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | %WamState* %vm, i32 %entry_pc, i32 %nargs, %Value* %args, i32 %out_reg, %WamAssocI64Table* %table |
| `@wam_object_call_posarray_value` | prefix_or_fragment |  |  |  |  |
| `@wam_object_call_record` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | %WamState* %vm, i32 %entry_pc, i32 %nargs, %Value* %args, i32 %out_reg, i32 %nfields, i8* %typecodes |
| `@wam_object_entry_index` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | i8* %path, i8* %name, i64 %namelen |
| `@wam_object_eval` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | %WamState* %cvm, i32 %cpc, i8* %src, i64 %srclen |
| `@wam_object_load` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache | i8* %path | i8* %path |
| `@wam_object_load_cached` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | i8* %path |
| `@wam_object_vm_entry_pc` | missing_on_main |  | templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache |  | %WamState* %vm, i8* %name, i64 %namelen |
| `@wam_prepare_call` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache | %WamState* %vm, i32 %start_pc | %WamState* %vm, i32 %start_pc |
| `@wam_print_awk_number` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i8* %fmt, double %v |
| `@wam_regex_gsub` | missing_on_main |  | templates/targets/llvm_wam/runtime/regex.ll.mustache |  | i8* %ptr, i64 %len, i8* %pattern, i8** %cache, i8* %repl, i64 %repl_len, i1 %global, i64* %count_p |
| `@wam_regex_match` | missing_on_main |  | templates/targets/llvm_wam/runtime/regex.ll.mustache |  | i8* %ptr, i64 %len, i8* %pattern, i8** %cache, i64* %rstart_p, i64* %rlength_p |
| `@wam_rs_len` | prefix_or_fragment |  |  |  |  |
| `@wam_rs_mode` | prefix_or_fragment |  |  |  |  |
| `@wam_rs_ptr` | prefix_or_fragment |  |  |  |  |
| `@wam_rs_regex_init` | missing_on_main |  | templates/targets/llvm_wam/runtime/regex.ll.mustache |  |  |
| `@wam_rt_` | prefix_or_fragment |  |  |  |  |
| `@wam_rt_len` | prefix_or_fragment |  |  |  |  |
| `@wam_rt_ptr` | prefix_or_fragment |  |  |  |  |
| `@wam_rt_set` | missing_on_main |  | templates/targets/llvm_wam/runtime/regex.ll.mustache |  | i8* %src, i64 %len |
| `@wam_set_reg` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache | %WamState* %vm, i32 %idx, %Value %val | %WamState* %vm, i32 %idx, %Value %val |
| `@wam_slice_i64_parse_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/fields.ll.mustache | i8* %source_ptr, i64 %source_len | i8* %source_ptr, i64 %source_len |
| `@wam_state_free` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache | %WamState* %vm | %WamState* %vm |
| `@wam_state_new` | present_same_sig | templates/targets/llvm_wam/state.ll.mustache | templates/targets/llvm_wam/state.ll.mustache | %Instruction* %code, i32 %code_len, i32* %labels, i32 %label_count | %Instruction* %code, i32 %code_len, i32* %labels, i32 %label_count |
| `@wam_stream_close_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/streams.ll.mustache | %Value %handle_value | %Value %handle_value |
| `@wam_stream_open_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/streams.ll.mustache | %Value %path_value | %Value %path_value |
| `@wam_stream_read_line_transient_value` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/streams.ll.mustache | %Value %handle_value | %Value %handle_value |
| `@wam_stream_read_record` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | templates/targets/llvm_wam/runtime/streams.ll.mustache | %Value %handle_value, i64 %size, i8* %dst | %Value %handle_value, i64 %size, i8* %dst |
| `@wam_strnum_cmp` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i8* %as, i8 %akind, i8* %bs, i8 %bkind |
| `@wam_strnum_cmp_double` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i8* %as, i8 %akind, double %bval |
| `@wam_strnum_cmp_int` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i8* %as, i8 %akind, i64 %bval |
| `@wam_strnum_cmp_slices` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i8* %ap, i64 %alen, i8* %bp, i64 %blen |
| `@wam_strnum_truth` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i8* %s |
| `@wam_str_split_into` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %WamAssocI64Table* %table, i8* %str, i64 %len, i8 %sep |
| `@wam_str_split_into_re` | missing_on_main |  | templates/targets/llvm_wam/runtime/fields.ll.mustache |  | %WamAssocI64Table* %table, i8* %str, i64 %len, i8* %pattern, i8** %cache |
| `@wam_subsep_len` | prefix_or_fragment |  |  |  |  |
| `@wam_subsep_ptr` | prefix_or_fragment |  |  |  |  |
| `@wam_sv_commit` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %h, i64 %len |
| `@wam_sv_cstr` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %v |
| `@wam_sv_data` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %h |
| `@wam_sv_dup` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %v |
| `@wam_sv_eq_id` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %v, i64 %id |
| `@wam_sv_free` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %v |
| `@wam_sv_grow` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %old, i64 %extra |
| `@wam_sv_key` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %v |
| `@wam_sv_len` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %v |
| `@wam_sv_reserve` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %old, i64 %need |
| `@wam_sv_set` | missing_on_main |  | templates/targets/llvm_wam/runtime/strnum.ll.mustache |  | i64 %old, i8* %src, i64 %len |
| `@wam_transient_atom_from_bytes` | present_same_sig | src/unifyweaver/targets/wam_llvm_target.pl | src/unifyweaver/targets/wam_llvm_target.pl | i8* %src, i64 %len | i8* %src, i64 %len |

### Consumer

Primary consumer: `examples/plawk/codegen/llvm/plawk_native_codegen.pl` (hybrid). Secondary: `plawk_stache.pl` (few symbols). Not landed in this PR.

### Type / state layout notes (review)

- `%Value = { i32, i64 }` matches on both tips for the scanned headers.
- Hybrid `%WamState` / `%ChoicePoint` use **128** register slots; `main` uses **64**. Stage A1 helpers do **not** touch state layout.
- Hybrid adds `%WamFieldBuf`, `%WamStrBuf`, WAMO/meta/dyn types absent on `main` — needed by later fields/wamo ports, not by Stage A1.
- Do not auto-merge `state.ll.mustache` / `types.ll.mustache` from hybrid.

## Stage A1 cluster delivered

**Cluster:** `awk_fatal_checks`

**Why this cluster:** Smallest self-contained missing dependency among the 71 missing defines. Zero coupling to `%Value`, `%WamState`, field buffers, streams, or assoc tables. Uses only libc `@write` / `@exit` / `@fflush`. Independently useful for PLAWK division/modulo and negative `$(expr)` fatals.

**Symbols from the 121 list:**
- `@wam_awk_field_index_checked`
- `@wam_awk_divisor_checked`
- `@wam_awk_divisor_checked_i64`

**Support (not in the 121 list but required):**
- `@wam_awk_div_zero_fatal`
- `declare i32 @fflush(i8*)`

**How ported (additive, not a wholesale shared-file copy):**
- New fragment `templates/targets/llvm_wam/runtime/awk_fatal_checks.ll.mustache` (plain IR; no `template_library` yet).
- New export `llvm_awk_fatal_runtime_ir/1` on `main`’s `wam_llvm_target`.
- Default `write_wam_llvm_project/3` splices the fragment into `runtime_functions`.
- `emit_awk_fatal_runtime(false)` restores byte-identical IR to pre-A1 `main` (verified).
- `pattern_stache.pl`, PTX/GPU, and hybrid `wam_llvm_target.pl` tip were **not** copied.

**Compatibility tests:** `tests/core/test_wam_llvm_awk_fatal_runtime.pl`
- Base evidence: `emit_awk_fatal_runtime(false)` + driver calling `@wam_awk_divisor_checked` fails to link (undefined reference).
- Head evidence: nonzero divisors / non-negative indexes return values; zero divisor and negative index exit status 2 with gawk-like messages.

**heap_grow adjustment:** Scoped the legacy `exit(i32 2)` assertion to `@wam_heap_push` body so intentional awk fatal exits are not false positives.

## Remaining dependencies (candidate later ports)

### templates/targets/llvm_wam/runtime/regex.ll.mustache (4 missing from 121)
- `@wam_regex_gsub`
- `@wam_regex_match`
- `@wam_rs_regex_init`
- `@wam_rt_set`

### templates/targets/llvm_wam/runtime/streams.ll.mustache (9 missing from 121)
- `@wam_argc`
- `@wam_argv_get`
- `@wam_environ_get`
- `@wam_getline_file`
- `@wam_getline_file_record`
- `@wam_getline_main_record`
- `@wam_getline_main_var`
- `@wam_getline_pipe`
- `@wam_getline_pipe_record`

### templates/targets/llvm_wam/runtime/assoc_table.ll.mustache (9 missing from 121)
- `@wam_assoc_f64_add`
- `@wam_assoc_f64_set`
- `@wam_assoc_f64_value_at`
- `@wam_assoc_i64_delete`
- `@wam_assoc_i64_exists`
- `@wam_assoc_i64_print`
- `@wam_assoc_i64_set`
- `@wam_assoc_str_print`
- `@wam_assoc_sv_delete`

### templates/targets/llvm_wam/runtime/wamo_loader.ll.mustache (11 missing from 121)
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

### templates/targets/llvm_wam/runtime/fields.ll.mustache (12 missing from 121)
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

### templates/targets/llvm_wam/runtime/strnum.ll.mustache (23 missing from 121)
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

Suggested later Stage A slices (smallest-first, additive):
1. **strnum core** (`wam_strnum_*`, `wam_looks_numeric`, awk number text/strtod) — mostly libc; watch slice buffers.
2. **assoc extensions** (`set`/`delete`/`exists`/`print`/`f64_*`) — extends tables already on `main`.
3. **fields / SUBSEP / str_split** — needs `%WamFieldBuf` type add on `main` types template.
4. **streams / getline / argc** — heavier I/O + RS globals.
5. **regex / RT** — POSIX regex + RT globals.
6. **wamo_loader extras** + bootstrap/eval — after loader parity review.
7. **LMDB cache** C + optional linkage.
8. **`template_library` + `wam_llvm_runtime_libs`** assembly path — larger substrate PR.

## Assumptions requiring review

1. Default-on splice of awk fatal helpers into every native LLVM module is acceptable (opt-out via `emit_awk_fatal_runtime(false)` for byte-identical compares).
2. Fatal messages keep the `plawk: fatal: ...` wording from hybrid (even before modern PLAWK overlay lands).
3. `exit(2)` after `fflush(null)` matches intended awk/gawk fatal semantics for this slice.
4. No change to `wam_check_aggregates/2`, continuation, foreign kernels, loader, or `dynamic_store_goal` in this PR (latter still a later `wam_target.pl` port if needed).
5. Hybrid register-file width (128) vs `main` (64) remains unresolved and out of scope for A1.

## Out of scope (later stages)

- Modern PLAWK overlay (`examples/plawk/codegen/llvm/**`, full `tests/test_plawk_*.pl`)
- CI job wiring for PLAWK
- Wholesale hybrid merge

