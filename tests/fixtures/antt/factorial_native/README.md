# Standalone AnTT unary factorial — native research receipts

This directory archives two previously checked **standalone mathematical
AnTT** factorial packages and their exact receipts, distinct from both the
[Rattle iterator evidence](../../rattle/factorial_iterator/README.md) and the
[optional browser-port WASM replay](../../../../docs/ANTT_SIDECAR.md).
The native worker performed the runs recorded here; reviewing or
validating these archives does not rerun the native checker.

| Exact artifact | SHA-256 | Payloads in ZIP checksum manifest |
| --- | --- | ---: |
| [AnTT-native-factorial-3237c149.zip](AnTT-native-factorial-3237c149.zip) | `9f78d35ad59b6326107e875844aa10c6013c3f54bb785a58f295b5987a6fcdde` | 71 |
| [AnTT-proved-factorial-3237c149.zip](AnTT-proved-factorial-3237c149.zip) | `9bd7e0dcb4565a743237e78d48a110fb35ffab5b3ac963df8e4a353791b02473` | 109 |

The [fast-kernel receipt](AnTT-native-factorial-3237c149.md) and
[proved-kernel receipt](AnTT-proved-factorial-3237c149.md) are the worker's
unchanged accompanying reports. Both record upstream
`anthropics/rattle@3237c1496bb7566637d2bacf51c67d8c984d4e56`, AnTT tree
`622e065c08bc3f4300aabff45c91902fb0d28b38`, standard-library tree
`82058a7546e6ff7d96b794b39bd4cdc6d8d00dff` and the previously emitted
factorial golden fixture from UnifyWeaver
`84a61d23917affd0afb9849ec99524a82b0a030d`. The resolved std inventory and
source/fixture identities, flags, toolchain and binary hashes, diagnostics
and resource-sampling limits are retained in the original archives.

## What was recorded

* **Fast native source check:** the source worker built the pinned AnTT
  checker from staged upstream sources with a checksum-verified toolchain
  and vendored dependencies, using locked offline Cargo. The strict
  cache-free check accepted Model 3/3, Consumer 2/2, Lib 0/0, with no holes
  and seven dependencies elaborated. Three deliberately negative source
  controls failed at the intended locations. For the two false base cases,
  dependent `base_again` was skipped rather than independently rejected.
  In the opacity control, the proposition remains true but a bare
  `refl` cannot unfold the imported definition across the module boundary.
* **Native proved core check:** the source worker subsequently elaborated
  the same fresh positive fixture into a separate initially empty cache,
  and the pinned `antt-core --kernel proved` executable checked the complete
  positive .oantt modules, reporting 1,172 items in 10 modules. The five
  explicitly requested names and their exact types matched, with no axioms
  or native-code answers reported for those statements. The three Model
  names are public definitions/lemmas; the two Consumer names are local
  checked definitions, **not** additional public exports. The archive also
  records the three source controls and three separate core mutations of
  checker-printed Model/Consumer terms. Unchanged printed terms checked;
  the two false Model mutations failed at `factorial_base.@unfolding`
  and the consumer mutation failed at `base_again.@unfolding` with
  TypeMismatch.

A separate educational Lesson 0 check is not material to the factorial
fixture and is not included in this repository archive. Its case-specific
limits and inputs differ; these factorial receipts do not assert results or
resource bounds for that lesson.

## Offline receipt checks (not proof re-execution)

From this directory, run `sha256sum -c SHA256SUMS` to check both original
ZIPs and both reports. Extract each ZIP into its own fresh private directory,
then run its inner `sha256sum -c SHA256SUMS`. Inspect the supplied validation
scripts before using them: `python3 evidence/validate.py` in the fast archive
and `python3 verify.py` in the proved archive validate saved logs, outcomes,
member hashes and, for the proved archive, the five signatures and paired
negative controls. They do **not** execute either kernel. They do not
establish independently reproduced build provenance.

The exact commands for actual native source and core replay, including cache,
asset, module and resource constraints, are in the attached original
receipts. The compiler and standard-library sources, toolchain binaries and
full build cache are not bundled; replay is a separate opt-in activity.
The sampled watchdog was not a dedicated hard memory quota. No resource
guarantee follows from the recorded peaks, timeouts or budgets.

## Recognition and trust boundary

The reviewed results are **unary natural factorial mathematical evidence**,
not a signed Rattle or machine-integer factorial proof, an ABI/WAM/codegen
certificate, a Prolog semantics proof or a resource contract. They neither
admit a theorem to Maraca-PL nor grant any production trust authority.

The proved kernel verifies the submitted core items and types; it does not
establish source-to-core fidelity or general source-level module privacy.
The fast and proved kernels share upstream provenance, the Rust toolchain and
parts of the input, term and printing infrastructure. The upstream description
of a translated kernel's Lean proof says that proof is unpublished. This
archive is therefore not detached proof validation by an independently
authenticated implementation or independent binary reproduction. The archive
retains the receipts, not a separate source-to-binary proof.

The browser-only harness, emitter and all ordinary tests and CI workflows
are unchanged by adding these archival files.
