# Rattle target

Status: Stage 0 scaffold. Pinned against anthropics/rattle commit `3237c1496bb7` (Dec 17, 2026).
Rattle is an unmaintained research preview (x86-64 Linux only).

Emitted files are `.rs`, which Rattle treats as its Rust dialect, and which stock
`rustc --edition 2024` also accepts. Stages 0 to 4 are checked without the Rattle
compiler. Contracts (`.rt`, `requires`/`ensures`) are a later optional track.

Test: `swipl -g run_tests -t halt tests/test_rattle_target.pl`

Stages: 0 scaffold, 1 accumulator list sum, 2 recursion patterns, 3 bindings,
4 clause-body lowering, 5 baseline WAM, 6 WAM optimizations.
