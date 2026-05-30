# Proposal: Codegen Interpreter Resolution

**Status:** Draft
**Author:** John William Creighton (@s243a)
**Co-Author:** Claude Code (Opus 4.7)
**Date:** 2026-05-29
**Related:** `src/unifyweaver/sources/xml_source.pl`, `src/unifyweaver/glue/*.pl`,
`src/unifyweaver/sources/*.pl`, `tests/helpers/smoke_paths.pl`

## Summary

A pattern has emerged across UnifyWeaver's codegen modules: bash and shell
templates emit hardcoded interpreter names (`python3`, sometimes `python`,
occasionally other CLIs).  When the generated script runs on a system where
that exact name does not resolve to a working interpreter --- most visibly
on Windows, where `python3` is the Microsoft Store app-execution alias that
exits 49 and prompts an install --- the generated script fails before
reaching its real work.

This proposal introduces a small, explicit API that codegen sites use to
emit an interpreter invocation.  Each call site can opt into one of three
resolution modes (`detect`, `current_environment`, `specify`).  The default
preserves the runtime portability that hardcoded names lack, and users with
a specific interpreter in mind (a venv, a pinned absolute path, a Nix store
result) can override per call site or globally.

The same surface generalises beyond Python --- `node`, `ruby`, `perl`,
`Rscript`, `bash`, and any other CLI invoked from inside emitted shell can
go through it --- so the proposal frames the API around "interpreter" in
general rather than baking in Python-specific assumptions.

## Motivation

### The immediate problem

While porting the F#/Haskell test harnesses to Windows we discovered that
generated bash from `xml_source.pl` (and ~12 other codegen modules) embeds
the literal string `python3 ...`.  On Windows with the standard Python
installer, the script reaches a Microsoft Store stub instead of CPython,
which exits 49 with an install prompt.  Test runs that exercise the
generated bash (e.g. `test_xml_source.pl`) fail every Python-using case.

A targeted runtime detection snippet in the xml_source templates unblocked
3 of 4 failing cases.  But the same pattern appears in:

- `sources/sqlite_source.pl`         (1 site: bash heredoc into python)
- `sources/semantic_source.pl`       (3 sites: heredoc + pipe + script run)
- `sources/bash_pipeline_source.pl`  (1 site: script invocation)
- `glue/shell_glue.pl`               (1 site: pipeline step emission)
- `glue/pipe_glue.pl`                (1 site)
- `glue/native_glue.pl`              (1 site)
- `glue/full_pipeline.pl`            (1 site: runtime command)
- `glue/deployment_glue.pl`          (1 site: app entrypoint)
- `glue/cross_runtime_pipeline.pl`   (1 site)
- `mindmap/glue/mindmap_glue.pl`     (2 sites: bash command + Prolog-level)
- `examples/pearltrees/test_codegen.pl` (test-side, not strictly codegen)

Inlining the detection loop ad hoc in each site would work but spreads the
same 5-line bash snippet across the tree.  A shared codegen helper is
cleaner and lets us iterate the resolution policy in one place.

### Beyond the immediate problem

The same kind of resolution lookup applies any time emitted code invokes an
external CLI.  Today's tree has examples for `python` / `python3`;
plausibly tomorrow's adds `node` vs `nodejs`, `ruby` vs `ruby3.2`,
`Rscript` (where the casing matters on case-sensitive filesystems and not
on Windows), `bash` (which may be at `/bin/bash`, `/usr/local/bin/bash`,
`/data/data/com.termux/files/usr/bin/bash`, or only available via WSL on
some Windows configs), `perl`, `awk` / `gawk` / `mawk`, etc.

We do not have to solve all of these in one go --- this proposal is mostly
about Python because that is the active pain point --- but the API should
be shaped so that other interpreters drop in trivially when their pain
arrives.

## Resolution Modes

Three modes, named to match common intuition:

### `detect` (default)

Emit a small bash snippet that walks a candidate list at runtime and picks
the first command whose `--version` invocation exits 0.  The selected name
is bound to a shell variable (e.g. `_uw_py`) that subsequent commands in
the same script reference.

```bash
# emitted at the top of the generated script (once)
_uw_py=""
for _uw_cand in python python3; do
    if "$_uw_cand" --version >/dev/null 2>&1; then _uw_py="$_uw_cand"; break; fi
done
[[ -z "$_uw_py" ]] && { echo "Error: no working python interpreter found" >&2; exit 127; }
# ... later in the script:
"$_uw_py" myscript.py "$@"
```

**Pros:** Generated scripts ship to any machine and find a working
interpreter on their own.  Rejects the Microsoft Store stub correctly
because it exits 49, not 0.

**Cons:** Adds 5--6 lines of preamble to every generated script.  Each
script invocation re-probes (cheap, but not free).

### `current_environment`

At codegen time, resolve the interpreter name on the machine running the
transpiler and embed the resulting literal in the emitted script.  No
preamble, no runtime probing.

```bash
# emitted with the resolved literal baked in
python myscript.py "$@"          # on the codegen machine, `python` won
```

**Pros:** Smallest generated scripts.  Predictable: what you see in the
emitted code is what runs.

**Cons:** Generated script is implicitly tied to the codegen machine's
environment.  If the script is shipped (deployed, committed, run on CI),
the embedded name may not resolve on the target.

### `specify`

Caller provides the interpreter command literally as an option.  No
detection, no probing.

```prolog
compile_predicate_to_python(Pred, [python_command('/opt/venvs/myapp/bin/python')], Code)
```

```bash
# emitted exactly as specified
/opt/venvs/myapp/bin/python myscript.py "$@"
```

**Pros:** Works for venvs, Nix store paths, system-pinned interpreters,
CI runners with non-standard layouts.  No detection overhead anywhere.

**Cons:** Caller is responsible for the value being correct on every host
the script runs on.  Embedded absolute paths break portability of the
generated script (which may be acceptable: the caller asked for it).

## Proposed API

A new module --- working name `src/unifyweaver/glue/shell_emit.pl` --- exposes:

```prolog
%! interpreter_resolution(+InterpName, +Options, -Mode) is det.
%
% Determine the resolution mode for InterpName from Options, falling
% back to the global default and finally to `detect`.
%
%   InterpName: python | node | ruby | rscript | bash | perl | ...
%   Options:    keyword list passed through from the caller's compile/3.
%               Recognised keys:
%                 interpreter_resolution(Mode)             % global
%                 interpreter_resolution(InterpName, Mode) % per-interpreter
%                 InterpName_command(Cmd)                  % specify shortcut
%   Mode:       detect | current_environment | specify(Cmd)

%! emit_interpreter_setup(+InterpName, +Options, -BashSnippet) is det.
%
% Returns the bash code to place near the top of a generated script.
% Sets `_uw_<interp>` (e.g. `_uw_py`) to a runnable command per the
% selected mode.
%
%   detect              -> emits the candidate-loop snippet
%   current_environment -> emits `_uw_py=<literal-from-host>`
%   specify(Cmd)        -> emits `_uw_py=<Cmd>`

%! emit_interpreter_invoke(+InterpName, +Args, -BashSnippet) is det.
%
% Returns `"$_uw_<interp>" Args` regardless of mode.  Generated
% scripts that emit setup once and invoke many times stay consistent.
```

### Candidate lists

Each known interpreter ships with its own candidate ordering.  Initial
table (extensible per `interpreter_candidates/2` facts):

| Interpreter | Candidates (in priority order)         | Notes |
|-------------|----------------------------------------|-------|
| `python`    | `python`, `python3`                    | `python` first wins on Windows (where `python3` is the Store stub) and on modern Linux distros that provide both. |
| `node`      | `node`, `nodejs`                       | Debian-family historically used `nodejs`. |
| `ruby`      | `ruby`                                 | One canonical name. |
| `rscript`   | `Rscript`                              | Case matters on case-sensitive FS. |
| `bash`      | `bash`                                 | One canonical name. |
| `perl`      | `perl`                                 | One canonical name. |

### Defaults

- The library default is `detect`.
- A codegen call site may pass `interpreter_resolution(Mode)` to change
  the default for all interpreters in that emission.
- A codegen call site may pass `interpreter_resolution(python, Mode)`
  (or `python_command(Cmd)` as shorthand for `specify(Cmd)`) for a
  specific interpreter.
- Mode chosen by call site option > global option > library default.

## Migration

Codegen modules that today hardcode `python3 ...` would change as follows:

```prolog
% Before:
format(atom(Cmd), 'python3 "~w"', [ScriptPath]).

% After:
shell_emit:emit_interpreter_invoke(python, Args, InvokeCmd),
format(atom(Cmd), '~w "~w"', [InvokeCmd, ScriptPath]).
```

For multi-line bash templates, the `emit_interpreter_setup` block is
appended near the top of the template (e.g. via a mustache `{{python_setup}}`
slot) and bodies replace `python3` with `"$_uw_py"`.

Pattern-pin tests like `tests/integration/glue/test_shell_glue.pl` that
assert the emitted bash contains `'python3 "script.py"'` would need to
match the new shape (something like `'"$_uw_py" "script.py"'` plus a
separate assertion that the setup block is present).  This is mechanical
but is the only test churn introduced by the migration.

## Open Questions

1. **Variable naming.**  Is `_uw_py` (UnifyWeaver-prefixed) clear enough,
   or do we want a fully namespaced prefix like `__UW_INTERP_PYTHON__`?
   Trade-off is readability of the emitted bash vs. collision risk in
   user-provided template fragments.

2. **Where to put the helper.**  `src/unifyweaver/glue/shell_emit.pl`
   matches the convention but the helper is broader than "glue".
   Alternatives: `src/unifyweaver/codegen/shell_emit.pl`,
   `src/unifyweaver/core/shell_emit.pl`.

3. **Caching.**  In `current_environment` mode, do we cache the detection
   result for the codegen process, or re-probe per emission?  Caching is
   cheap and removes a per-emission process_create.

4. **Override propagation.**  When a caller wires multiple sub-codegens
   together (e.g. a deployment glue invokes a source codegen), should
   `interpreter_resolution` flow through automatically, or must each
   level pass it explicitly?  Implicit propagation is friendlier; explicit
   is more auditable.

5. **`bash` itself.**  This proposal treats `bash` as one of the
   interpreters resolvable via the same API.  On Windows the Git for
   Windows bash is what gets picked up by `path(bash)`, which is correct
   for shell scripts but is *not* a place where the Microsoft Store stub
   issue applies.  Including `bash` here is consistent but possibly
   over-engineered; we can defer until there's a concrete need.

6. **Coexistence with the existing `tests/helpers/smoke_paths.pl`
   `python_cmd/1`.**  That predicate solves the *Prolog-side*
   `process_create(path(python_cmd), ...)` problem for test harnesses
   running on the developer's machine.  The codegen API solves the
   *generated-bash-side* problem for scripts shipped elsewhere.  They are
   complementary; both will continue to exist.  Worth a one-line note in
   `smoke_paths.pl`'s header pointing at this proposal.

## Non-Goals

- Not solving the broader codegen-target-detection problem (e.g. "which
  C compiler should we use", "which JVM").  That has its own scope.
- Not introducing a configuration file.  All resolution is via Options
  passed at the codegen call site, with an environment variable
  (`UW_INTERPRETER_RESOLUTION`?) as a possible later addition if needed.
- Not changing the test-harness side (`smoke_paths.pl:python_cmd/1`).
  That stays as-is; the codegen API is additive.

## Migration Plan (if accepted)

1. Land `shell_emit.pl` with `interpreter_resolution/3`,
   `emit_interpreter_setup/3`, `emit_interpreter_invoke/3`.  Initial
   support for `python` only.

2. Migrate `xml_source.pl` to use the new API (replacing the inline
   detection loop currently in `xml_iterparse_source` and
   `xml_xmllint_source`).  This is the regression-test for the API:
   `test_xml_source.pl` already exercises it on Windows.

3. Migrate the remaining 11 codegen sites.  Update affected pattern-pin
   tests as we go.

4. Add `node`, `rscript`, etc. when a concrete need arises.

5. Update relevant proposal/spec docs and the `CHANGELOG`-equivalent.

Step 1 is small (~100 lines).  Steps 2 and 3 are mechanical search/replace
plus pattern-pin test updates.  Total: probably one PR for steps 1-2 and
a second PR for step 3.
