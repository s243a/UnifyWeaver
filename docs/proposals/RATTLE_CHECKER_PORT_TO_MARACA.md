<!-- SPDX-License-Identifier: MIT OR Apache-2.0 -->
<!-- Copyright (c) 2026 John William Creighton (s243a) -->

# Moving the Rattle rewrite checker into maraca-pl

**Status:** done (Dec 22): both steps merged, see §8. Port plan reviewed by
dot (revision 2 folded in the review of 3677b9a: exit codes, `--samples`, the
design note stays). **[John]** marks John's ideas, **[dot]** dot's survey and proposal,
**Open:** questions for review.

*Sections 1 to 7 are the plan as reviewed before the port, kept for the
record; they speak of the checker in UnifyWeaver because it was there then.
§8 says what landed.*

## 1. Why

maraca-pl is the standalone syntax checker for Rattle and the AnTT in its
contracts. The rewrite checks (`tests/rattle_check/rewrite_check.pl`, design
in `RATTLE_REWRITE_PROOFS.md`) live in UnifyWeaver. John's stated plan is to
move them to maraca-pl when they are ready, so that someone can run them on
Rattle code without cloning UnifyWeaver, and maraca-pl stays a standalone
tool. **[John]** also raised making maraca-pl a submodule of UnifyWeaver and
letting UnifyWeaver ship smaller packages; §6 covers both.

## 2. What the checker depends on today

**[dot]** surveyed this at `3d05ada` (#4558); checked again at `ffd3a09`
(main, Dec 22). The map holds:

| Module | Loads | From UnifyWeaver | Move cost |
|---|---|---|---|
| `rewrite_check.pl` | `lists`, `apply`, `option`, `random`; `contract_search` (readers, `run_function/4`, `eval_contract/5`) | nothing else | copy as is |
| `contract_search.pl` | `lists`, `apply`, `option`, `random`; maraca-pl's `antt_tokens/3`, loaded only if the submodule path exists | nothing; the Prolog source to compare against is a callback (`:Source`) the caller passes | copy, make the lexer import required |
| `lint.pl` | maraca-pl's `maraca_syntax` (conditional), `std_allowlist.txt`, `rattle_macros.txt` | rules for what the Rattle target may emit | **stays** (see §3) |

Neither checker module calls the generator, a target or anything under
`src/`. Both take the `.rt` text and the specs text as strings.

Where the tie to UnifyWeaver is: the tests. Of the checker tests in
`tests/test_rattle_target.pl`, most build their input from the generator
(`sum_code/3` calls `rattle_target:compile_predicate/3`, mutants call
`rattle_target:rattle_specs/2`, then edit the text). The generator's output
for each shape is already pinned by a golden file in `tests/fixtures/rattle/`
(test_sum, sub_fold, mul_fold, count_items, sum_right, sub_right, mul_right,
list_length, factorial), and golden tests assert that the two are equal. So
the checker tests can run on the golden files with the same text edits.

Checked by running it: a scratch folder holding only the two modules and
maraca-pl's `prolog/`, with no UnifyWeaver, gives "rewrite matched under
checker rules; not Rattle-proved" on eight golden files (test_sum, sub_fold,
mul_fold, count_items, sum_right, sub_right, mul_right, list_length) and
`not_shown(does_not_apply(...))` on factorial. The files were copied, nothing
committed.

No open PR touches `rewrite_check.pl`, `contract_search.pl` or
`test_rattle_target.pl` (checked Dec 22, 12 open PRs).

## 3. What moves and what stays

Moves to maraca-pl:

- `prolog/rewrite_check.pl` and `prolog/contract_search.pl`, module names
  unchanged (`rattle_rewrite_check`, `rattle_contract_search`).
- The checker's unit tests, rewritten to read the golden files (copied to
  `tests/fixtures/rewrite/`) instead of calling the generator: the matches,
  the mutants, and the theorem samples for each shape R1 and R2 cover.
- A short "Rewrite checks" section in maraca-pl's README that says what a
  match means and links to `RATTLE_REWRITE_PROOFS.md` for the design.

Stays in UnifyWeaver:

- Tests of UnifyWeaver's generated code: golden files, the generator's
  shapes, the counter-example search against the Prolog source (it needs the
  `:Source` callback), and an end-to-end check that each generated shape
  still gives `rewrite(matched, _)`. These load the checker from the
  submodule.
- `lint.pl`. It checks what the Rattle target may emit (its subset, the std
  allowlist, the macro list), which is UnifyWeaver's policy, not Rattle's
  syntax.
- The design note `RATTLE_REWRITE_PROOFS.md`, for now; maraca-pl's README
  links to it **[dot]**.

Licence: the two files are `MIT OR Apache-2.0`; maraca-pl is Apache-2.0. The
copies take the Apache-2.0 option and keep the copyright line.

## 4. No circular dependency

The dependency stays one way, as it is today:

    UnifyWeaver --(submodule, tests only)--> maraca-pl --> swipl

maraca-pl never loads anything from UnifyWeaver. After the port there is one
copy of the checker, in maraca-pl; UnifyWeaver deletes its copies in the same
PR that moves its submodule pin, so there aren't two sets of rules to keep in
step **[dot]**.

The lexer import becomes required **[dot]**. Today, if the submodule path is
wrong, `contract_search.pl` loads without `antt_tokens/3`, and the AnTT is
refused as outside the fragment (`not_in_fragment(antt_lex(Text))` for a
term; the golden test_sum gives `not_in_fragment(specs_lex)`, checked in the
scratch copy of §2): valid AnTT reads as outside the fragment instead of as a
setup failure. In maraca-pl the import
is a plain `use_module(antt_syntax)` beside it, which fails loudly.

In UnifyWeaver, `test_rattle_target.pl` loads `rewrite_check` and
`contract_search` without a check today. After the port they come from the
submodule, so their load gets the same guard as `maraca_syntax`'s: skipped
with a message locally when the submodule isn't checked out, failing in CI.

## 5. A command for the rewrite checks

    swipl scripts/rewrite_check.pl path/to/file.rt path/to/specs/Lib.antt
    swipl scripts/rewrite_check.pl --samples path/to/file.rt path/to/specs/Lib.antt

It runs maraca-pl's syntax check on both files first, then the rewrite check,
and prints one line:

- `matched: rewrite matched under checker rules; not Rattle-proved` (the
  strongest result it can give; never "proved" or "verified")
- `not shown: <reason>` (a theorem doesn't apply, is unknown, or the rewrite
  doesn't match the ensures: the checker did not establish the claim; this
  may be a limitation of the checker or a code/contract mismatch **[dot]**)
- `not in fragment: <what>`, `syntax: <maraca-pl result>` or
  `checker error: <conflict>`

`--samples` adds `theorem_samples/4` on boundary and random inputs, and says
that sampling covers those inputs only.

Exit codes **[dot]**:

- `0`: matched.
- `2`: inconclusive. Not shown, not in fragment, maraca-pl's
  `not_checked` / `antt_not_checked` (text it didn't fully check), and, with
  `--samples`, sampling that couldn't run, including when no sampled input
  met the requires.
- `1`: a syntax refusal, a checker error or a setup failure. A missing lexer
  is a setup failure: the command stops with a setup message and exits 1. It
  must not log a load warning and go on to report `specs_lex`.

With `--samples`, a sampled mismatch overrides an earlier match and exits 1.
It is reported as a discrepancy between the checker's theorems and the code
on that input, not as a Rattle proof failure. If sampling can't run, the
command says so; it never reports sampling as passed. The maraca-pl-only CLI
test pins each of these exit cases.

Left out of the command **[dot]**: the extractor's test hooks
(`drop_facts`, `extra_facts`) and the deliberately wrong theorems
(`mutate(...)`). They stay options of the Prolog API for tests.

The existing `maraca_check.pl` and `antt_check.pl` are unchanged **[dot]**.

The counter-example search gets no command in this port: its main check
compares with the Prolog source, which a Rattle-only user doesn't have, and `--samples` is no substitute for
it **[dot]**. **Open (later):** a `contract_search` mode with no source that
reports the source comparison as skipped, not passed.

## 6. Packaging

maraca-pl is already a submodule of UnifyWeaver, at
`tests/rattle_check/maraca-pl` since #4510 (Dec 19), so that half of John's
idea is in place.

Smaller UnifyWeaver packages are not needed for this port: the survey found no
coupling beyond maraca-pl's lexer **[dot]**. They may still be worth doing for
their own reason, so that people can use UnifyWeaver without the code for
every target. Draft #4544 (an optional `uw` CLI and a default archive
manifest) is the natural place to start: its manifest already leaves out
`tests/`, where the checker lives today. A per-target split would be a
separate proposal.

## 7. Steps

1. **maraca-pl PR.** Add the two modules, the command, the unit tests on the
   copied golden files, the README section, and a CI step that runs the new
   tests. Acceptance **[dot]**: in a fresh maraca-pl checkout with no
   UnifyWeaver, the syntax check still passes; a left fold (test_sum) and a
   subtraction right fold (sub_right) match; an input outside the shapes
   (factorial's range loop, or an edited loop) is reported as not shown; the
   strongest result reads "rewrite matched under checker rules; not
   Rattle-proved".
2. **UnifyWeaver PR, after step 1 merges.** Move the submodule pin to the
   merged maraca-pl commit, delete `tests/rattle_check/rewrite_check.pl` and
   `contract_search.pl`, load them from the submodule with the guard in §4,
   and run the generator tests against that copy. Acceptance: the same tests
   pass with the same counts as before the move, and none is skipped in CI.

Each step is reviewed by dot and merged on John's word.

## 8. Outcome (Dec 22)

Both steps merged: maraca-pl #3 (e7215d7) and UnifyWeaver #4565 (14663c1),
each reviewed by dot. Where the result differs from the plan above:

- The exit codes and the line printed for each result live in maraca-pl's
  `prolog/rewrite_outcome.pl`, so the tests can pin a sampled mismatch,
  which the command offers no way to cause. A checker error from sampling
  exits 1, not 2 **[dot]**.
- The command counts any error or warning while loading `prolog/` as a setup
  failure. Before that, a syntax error at the end of `contract_search.pl`
  still gave a match **[dot]**.
- Lambdas declare their global variables (`{Free}/[X]>>Goal`), and each
  module imports `library(yall)` **[dot]**. With yall loaded first, as in
  UnifyWeaver's tests, undeclared globals became fresh variables and the
  first rewrite test hung.
- maraca-pl's tests carry 103 of UnifyWeaver's 105 rewrite checks. The two
  that compare with the counter-example search stay in UnifyWeaver.
- UnifyWeaver loads all three modules from the submodule or none: missing or
  old, the gated checks skip locally and fail in CI; present but not loading
  cleanly, they fail everywhere **[dot]**. `lint.pl` loads after that guarded
  load. `test_rattle_target.pl` gives 377 PASS before and after the move.
