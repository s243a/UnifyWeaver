<!--
SPDX-License-Identifier: MIT OR Apache-2.0
Copyright (c) 2026 John William Creighton (@s243a)
-->

# plawk scalar value model: storage kind × unset

**Status**: design specification. It describes behaviour that is implemented and
pinned by tests; changes to it are design changes, not bug fixes.

Related: `PLAWK_STRNUM_DUALITY.md` (how the storage kind is chosen, and the
string/number duality of field copies).

## 1. The awk rule

awk is dynamically typed. Every value can be read as a number or as a string, and
a variable that has never been assigned is a third state, *uninitialised*, which
reads as:

| context | value |
|---|---|
| numeric (`n + 1`, `n == 0`, `printf "%d"`) | `0` |
| string (`print n`, `n "x"`, `n == ""`, `printf "%s"`) | `""` |

`print` renders its operands as strings, so an unassigned variable prints as the
empty string:

```
$ printf 'a 5\nb 7\n' | gawk '{ print n, $1; n += $2 }'
 a                  <- n unset: ""
5 b
```

gawk 5.1.0 (`LC_ALL=C`) is the oracle for everything below.

## 2. plawk's model: a slot is `kind | unset`

plawk types every scalar **statically**, into one storage kind (chosen by
`plawk_scalar_typed_slots/3`; precedence double > strnum > string > counter):

| slot kind | storage | typical source |
|---|---|---|
| `scalar_counter(N)` | `i64` | `n++`, `n = 3` |
| `scalar_double(N)` | `double` | `t += $2`, `x = 1.5` |
| `scalar_string(N)` | string value (`i64`): atom id or owned handle | `s = "a" "b"`, `sub/gsub` target |
| `scalar_strnum(N)` | string value (`i64`) holding the field bytes | `x = $1` |

A field copy `x = $N` stores the field's text, so it needs a string or strnum
slot. In text mode a name that is also written a number (`x = 0`, `x = x * 2`)
types numeric, and its field copy **declines**: awk's value after the copy is the
text, which a counter or double cannot hold (the counter's strict integer parse
read "10.5" as 0).

A **string value** is an interned atom id (a literal, `ENVIRON` / `ARGV`, a
for-in key, a `gsub` result) or an **owned handle** (`2^61 | ptr`) for text built
at run time (a field copy, a concatenation, `sprintf`). Every reader resolves
either kind through `@wam_atom_to_string`. A handle belongs to exactly one slot:
an overwrite reuses or frees it, and a copy duplicates it. String equality
therefore compares text, never ids; used as an array key, a value is interned
first. See `PLAWK_STRING_STORAGE.md`.

The storage kind is **not** the whole type. Semantically a slot holds

    kind | unset

and `unset` is represented **outside** the storage value:

- **numeric slots** (counter, double): the register starts at the type zero
  (`0`, `0.0`) and a separate **assigned mark** records whether the slot has ever
  been written: one bit per slot in `@plawk_slot_assigned`. The mark is
  *monotonic* (false → true, never back), so it needs no SSA threading through the
  record loop's phis: a plain store wherever a write is emitted is correct, inside
  branches and loops included.
- **string / strnum slots**: the value `0` is the unset sentinel; it renders as
  `""`, and it is EQUAL to `""` (`@wam_sv_eq_id`: `m == ""` is true before m is
  assigned, which the min / max idiom `if (m == "" || x < m) m = x` relies on --
  it compared id 0 with the interned `""` atom and was false). No mark is needed.

The type zero is therefore *not* a second value of the type. It is how the `unset`
case **reads in a numeric context**, which is exactly awk's rule. The empty string
is not a double; it is how the `unset` case **renders in a print**.

## 3. How each context reads the `unset` case

| context | numeric slot (counter / double) | string / strnum slot |
|---|---|---|
| arithmetic, numeric comparison | the type zero (register value) | — |
| `print` (END, rule body, BEGIN prelude, END loop body) | `""` when the mark is clear; else the number | `""` for id 0 |
| `printf "%d"` / `"%g"` argument | the number (unset = `0`) | — |
| concatenation: `print n "x"`, `s = n "x"` | `""` when the mark is clear; else the number's text (integral as an integer, else `%.6g`, CONVFMT) | as a string |
| other string contexts of a numeric slot: `n == ""`, `printf "%s", n` | **declined** (exit 3): not lowered | as a string |

Declining is deliberate: a context whose awk value would be `""` is never allowed
to silently produce `"0"`.

## 4. Where the print rule is enforced

- **END prints**: `plawk_numeric_slot_print/5` renders a tracked numeric slot from
  its mark (the original END-context fix: `{ n++ } END { print n }` on empty input
  prints an empty line).
- **Rule-body, BEGIN-prelude and END-loop prints** (the shared rule walker): a
  print of a *tracked* slot that is not **definitely assigned** at that point is
  rewritten by `plawk_unset_counter_read_field/4` to
  - `ssa_or_unset(Value, Slot)` for a counter, which lowers to the `i64_or_empty`
    print type (the same one an absent array element uses), and
  - `ssa_f64_or_unset(Value, Slot)` for a double, which lowers to the `f64_or_empty`
    print type: the mark selects `@wam_print_awk_number`'s empty format, which
    prints nothing.
- **Definitely assigned** (`plawk_walker_assigned_get/1`) is tracked as the walker
  goes: a straight-line write adds the name, and a branch or loop body may not run,
  so the set is restored after it. A value that is the direct result of an
  assignment op is also known to be assigned. So `{ n++; print n }` and
  `for (i = 0; ...) print i` emit no runtime check; the check appears only where
  the variable can really be unassigned (a read before any write, a write only
  under an `if`, END over possibly empty input).

- **Array-rule (assoc) driver globals**: the array-rule chains keep a scalar in a
  module global `@plawk_scalar_<Name>`, not a slot. A name that adds a field
  anywhere in the program (`n += $2`; `plawk_program_assoc_f64_scalars/2`, decided
  program-wide so every pass of a multipass program agrees) is a **double** global
  with an `i1` `@plawk_scalar_<Name>_set` mark, which every add stores; its print
  selects `@wam_print_awk_number`'s empty format while the mark is clear. It was an
  i64 fed the strict integer parse, so `n += $2` over "1.5" added 0. Any `i64` use
  of such a global (a key read, a `k = $N` copy) declines
  (`plawk_assoc_f64_scalars_ir_ok/2`). An integer-only accumulator (`n++`,
  `n += 1`) stays an i64, unchanged.

## 5. The trackability rule (the safety invariant)

A slot renders `""`-when-unset **only if every reachable write to it stores the
mark**. `plawk_unset_tracked_slots/3` enforces this: a name is tracked only when
each of its assignments is update-shaped (it goes through the one marking emitter,
`plawk_scalar_update_operation_ir/9`), or is one of the writers that store the mark
themselves (`plawk_unset_marking_action/2`: the `n = split(...)` and `n = gsub(...)`
counts, every `status = getline …` capture status, and a `dynrec_bind` destructure).

A name only READ by a plain assignment to another name (`m = n * 2`, `t += n`)
is not written by it, so the read does not count against n
(`plawk_unset_plain_read/2`; it used to, and `{ n++; m = n * 2 } END { print n }`
printed 0 on empty input). A bare COPY `m = n` between numeric slots of one kind,
n tracked and not definitely assigned, carries n's mark into m's (awk's copy of an
uninitialised value is uninitialised) and keeps n's value, so m's print keeps its
runtime check.

A getline capture status is marked whenever the capture *runs*, including when
the return is EOF `0` or error `-1`: executed EOF prints `0`, not `""`. An
unexecuted capture (empty input so the rule never ran, or a skipped branch)
leaves the mark clear and prints `""`.

A `dynrec_bind` marks every numeric bind name whenever the destructure *runs*
(including `str(P,L)` pointer/length halves). The record-slot array is
zero-initialised before the call. **Atomic** failures — predicate fail, arity
mismatch, or a non-Compound return — leave those zeros in place (`@wam_object_call_record`
returns before the field loop). A mid-deserialize type mismatch after a valid
earlier field may leave that earlier field already written (slots for later
fields stay at zero-init); the bind action still ran, so the names are marked.
Success and every executed bind path therefore assign (including an assigned
`0` / `0.0`). An unexecuted bind (empty input so the rule never ran, a skipped
`if`, or an unmatched pattern) leaves the mark clear and prints `""`.

A name also written by a writer that does not mark is **not tracked** and keeps
printing the type zero. So the failure mode of a missed writer is a *known
divergence* (`0` where awk prints `""`), never a wrongly empty value for an
assigned variable.

## 6. Array elements follow the same rule

An absent element is the array analogue of `unset`, with existence playing the
part of the mark: `print c[k]` prints `""` for an absent key (`i64_or_empty` on
`@wam_assoc_i64_exists`), and a numeric read of it is `0`. A positional (split)
table's absent position prints `""` through `@wam_assoc_str_print`.

## 7. Tests that pin this specification

- `tests/test_plawk_unset_scalar.pl`: END rendering, the trackability rule,
  rule-body counter and double prints, definitely-assigned elision.
- `tests/test_plawk_begin_compute.pl`: BEGIN-prelude values and unset reads.
- `tests/test_plawk_subgsub_match.pl`: an unset `n = gsub(...)` count.
- `tests/test_plawk_mixed_rules.pl`: absent array elements print `""`.
- `tests/test_plawk_assoc_f64_scalar.pl`, `tests/test_plawk_crosspass_scalar.pl`:
  the array-rule driver's double accumulators, unset print, cross-pass sums.
- `tests/test_plawk_strnum_scalar_float.pl`: scalars against float literals, a
  strnum in float arithmetic, and the field-copy-into-numeric-slot decline.
- `tests/test_plawk_unset_end_assign.pl`: unset `== ""`, straight-line END
  assignments, copies and reads of possibly-unset values.
- `tests/test_plawk_getline_status_unset.pl`: getline capture status --
  unexecuted/`""`, executed EOF `0`, success `1`, error `-1`.
- `tests/test_plawk_dynrec_bind_unset.pl`: dynrec_bind -- skipped/`""`,
  successful values (including `0` / `0.0`), atomic failed call assigns `0`,
  mid-field type mismatch keeps the valid first field, multi-slot / success-then-skip
  / fail-after-assign, `str(P,L)` mark IR, runtime-source `dyncall_at`.

## 8. Open edges

- The remaining string readings of a numeric slot (`printf "%s", n`, `n == ""`) are
  declined, not lowered. A concatenation is lowered (section 3): its number parts
  go through `@wam_awk_num_text` / `%ld`, and the mark selects `""` for unset
  (`tests/test_plawk_concat_numbers.pl`).
- Getline capture status and dynrec binds both mark and are tracked
  (`tests/test_plawk_getline_status_unset.pl`,
  `tests/test_plawk_dynrec_bind_unset.pl`). A future writer that does not store
  the mark leaves its names untracked (see §5).
