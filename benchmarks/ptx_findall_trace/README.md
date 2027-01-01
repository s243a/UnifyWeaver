# Workload traces for bounded findall/3 row kernels

Step 3 of the findall design-space doc (§7, "collect real workload
traces"). The question: before building faster stable packing (step 4),
does producing a list actually dominate cost on real inputs, and if not,
what does (proof enumeration, output padding, JIT)? Plan reviewed by
[dot] in #dot-notes before the code.

## What is measured

Each config pairs a `findall/3` predicate with a **count control** on the
same facts, key mode and rows:

```prolog
kids(F, L)  :- findall(C, child(F, C), L).        nkids(F, N)  :- aggregate_all(count, child(F, _), N).
items(F, L) :- findall(I, placed(F, I), L).       nitems(F, N) :- aggregate_all(count, placed(F, _), N).
ups(X, L)   :- findall(A, anc(X, A), L).          nups(X, N)   :- aggregate_all(count, anc(X, _), N).
anc(X, X).
anc(X, A) :- parent(X, P), anc(P, A).             % :- ptx_bound(anc/2, max_depth(K))
```

The control shares the enumeration (`enum`) but skips template
collection and uses a reduction instead of stable prefix/element packing.
So **findall minus count is the incremental cost of producing a list**
(extra stores, template handling, different generated code), not pure
packing time ([dot]). Paired absolute times and deltas are reported, not
a "fraction of runtime due to packing".

Counts are kept apart ([dot]): `S_declared` (`max_answers(S)`),
`S_classifier` (the classifier's `slots(N)` label), `slot_tables` (the
physical table width the lowering emitted, from the loaded facts' max per
key) and the **live** answers per sampled row (A, min/median/p90/p99/max,
share empty, share over M).

Per config, `size` (CPU) records IR ops, PTX instructions, lowering and
emit time, table cells, and parity; `gpu` (CUDA) runs each findall/count
pair in a **fresh subprocess** (`CUDA_CACHE_DISABLE=1`) and records:

- cold phases separately: CUDA init, PTX emit, table upload, JIT, first call;
- peak host RSS (sampled by the parent) and peak GPU memory;
- a correctness gate before any timing: the GPU against the Python
  reference on the first `--check-rows` rows (ordered duplicates, empty
  lists, `incomplete` past M or past the walk bound);
- warmed timing per batch size R: 5 warmups, 20 trials, findall/count
  order rotated each trial, CUDA events for the op and for the row kernel
  alone, wall clock for end to end (host rows in, results back);
- output bytes: the dense `R·(M+3)·4` against a CSR equivalent with
  offsets, the true answer count on complete rows and the rows over M.

A config that passes the RAM cap (`--ram-cap-mb`, default 6,144) or wall
cap (`--wall-cap-s`, default 600) is killed and recorded as
`censored_ram`/`censored_wall` with the phase it reached (lowering vs JIT
vs device allocation): a meaningful censored observation, not a failed
run ([dot]). Trimmed timings are never extrapolated to the real size.

The reference itself is checked against SWI (`ptx_row_oracle`) and the
simulator on a stratified sample in `size` (widest key, keys at M and
M + 1, an empty key, a repeated witness, a seeded uniform draw) and on
every row of small trees in `tests/test_ptx_findall_trace.py`.

## Workloads

- **Public, seeded synthetic** (`--synthetic family[:nodes[:width[:seed]]]`):
  `empty` (rows are leaves), `sparse`, `dense` (every row at S),
  `repeated` (each child fact twice), `hub` (one hot key in the rows),
  `powerlaw` (preferential attachment), `matched` (fan-outs drawn from a
  binned histogram, e.g. the private tree's, via `--histogram`).
- `--hub w` adds a copy with a hub of width w **outside** the sampled rows,
  so the compiled S grows while the sampled answers stay the same; varying
  M then changes packing independently ([dot]).
- `--trim k` adds a copy keeping the first k facts per key, marked trimmed.
- **Private** (John's PC only): `--private-edges` (TSV `child<TAB>parent`,
  the Pearltrees folder tree, every parent link kept in order) and
  `--private-placements` (TSV `item<TAB>folder`, bookmark placements with
  their multiplicity and order). IDs are renumbered 1..N in first-seen
  order in memory. `parent/2` for the walk takes each folder's first parent.

**Privacy.** Private facts and rows exist only in memory and in a job file
under `--scratch` (default `~/.cache/ptx_findall_trace`, outside the repo,
deleted after each config). Every record written to `--out` holds counts,
binned histograms and timings only: no names, IDs, URLs, topology or
per-row values. Private records are not committed.

## Running

From the repo root (needs `swipl`; `gpu` needs PyTorch with CUDA and
`cuda-python`, as `examples/ptx_rows/gpu_check.py`):

```bash
T=benchmarks/ptx_findall_trace/findall_trace.py
# counts only (safe to share)
python3 $T stats --private-edges E.tsv --private-placements P.tsv
# CPU sizes and parity
python3 $T size --synthetic powerlaw:6000 --trim 16 --hub 128 --preds kids,ups --out size.jsonl
# GPU (one subprocess per findall/count pair)
python3 $T gpu --synthetic powerlaw:6000 --preds kids --M 4,16,64,full --R 1024,16384,262144 --out gpu.jsonl
python3 benchmarks/ptx_findall_trace/report.py size.jsonl gpu.jsonl
```

Size on CPU first, then run a small GPU matrix around the real S and M,
not the whole product ([dot]). `--max-ops` (default 150,000) skips a
findall kernel above that size as `not_attempted`; `--stage-budget-s`
(default 3 h) bounds the whole GPU stage.

## Decision rule (declared before the GPU run)

- If the incremental list cost dominates matched warmed time, **or** the
  findall kernel hits the JIT/RAM cap while its count control fits: try
  stable packing (step 4) first.
- If the count control itself hits the cap at real S: prioritize proof
  iteration (§5E).
- If allocation or transfer of padding is the demonstrated bottleneck (not
  just a large byte ratio): compare a ragged representation (§5D).

These may coexist. The primary paired comparison uses M large enough for
every sampled row to finish (`M_full`); smaller M is an over-width
experiment, reported with its completion rate, not as an equivalent
answer.

## GPU results (John's PC, GTX 1660 SUPER, c7d103b, Dec 23)

Public records and their tables: [results/](results/) ([TABLES.md](results/TABLES.md)).
Every config that finished passed the correctness gate: the first 16,384
of the timed rows (all 1,024 in the smoke) against the reference, 0
wrong. The private Pearltrees run (folder tree and bookmark placements)
was reported as counts and timings only and is not committed.

`powerlaw:6000`, `kids/2`, S = 175, R = 262,144 rows, kernel ms (CUDA
events, median of 20) and cold JIT seconds. "Over M" is the timed rows
whose answers don't fit (those rows are `incomplete`, so small M is not
the same answer as M = 175):

| M | over M | findall IR ops | kernel ms findall / count | JIT s findall / count | peak host RSS (pair child) |
|---:|---:|---:|---|---|---:|
| 4 | 12,535 | 2,817 | 8.6 / 12.6 | 0.84 / 0.11 | 1.0 GB |
| 16 | 1,574 | 7,029 | 17.2 / 13.1 | 2.5 / 0.11 | 1.1 GB |
| 64 | 130 | 23,877 | 59.8 / 12.9 | 12.9 / 0.11 | 1.6 GB |
| 175 (every row finishes) | 0 | 62,835 | 141.1 / 13.2 | 78.3 / 0.11 | 3.1 GB |
| 175, hub of 256 (S = 256) | 0 | 91,836 | 366.2 / 23.4 | 223.6 / 0.23 | 4.9 GB |

Notes on reading these ([dot] on the results):

- **First call.** The records' `first_call_s` after the JIT phase is 75.7 s
  at M = 175 and 228.8 s with the hub. That is a second JIT, a harness
  bug fixed after this run: the child loaded the module for the device
  `cuda` and the op's first call loaded it again for `cuda:0`. So the
  cold cost of one load is the JIT column, and the peak RSS, which is
  for the whole findall/count child process and not per role, may
  include two loaded copies. The child now records the op's kernel and
  table cache entries after the first call and stops unless both are 1.
  Use the corrected harness for all new before/after measurements.
- **End to end.** At M = 175, 230 ms end to end (rows in from the host,
  results back) against 143 ms for the resident op is about 87 ms of
  host and transfer overhead in aggregate, not a measured copy time. The
  4.2 MB CSR size is what a CSR layout would hold, not a measured one.
  This does not establish padding transfer as a bottleneck.
- **Small M.** At M = 4 the findall kernel was faster than its count
  control (8.6 against 12.6 ms; 17.3 against 23.3 ms with the hub). 4.8%
  of those rows are over width and the two kernels compile to different
  code, so that is not a full-result comparison; the control is not a
  strict lower bound at small M.
- **Private placements.** At the width every folder needs (M = 222,
  100,576 ops) the findall child reached its 600 s budget during its
  first call (that is the child's wall cap, not a measured 600 s call).
  This was observed under the old double-load harness, so it does not
  establish that the corrected harness would reach 600 s or 4.9 GB
  ([dot]); likewise every peak RSS here is a historical pair-process
  peak, not the expected new one. The child runs the list before the
  count, so that child measured no count; the count for the same facts, S and rows ran in the M = 64
  config (a count does not depend on M): kernel 3.2 ms, JIT 0.14 s.
- **Caps.** The RAM and wall caps supervise the GPU child only. Lowering
  and export run in the parent, outside them, and `--stage-budget-s` is
  checked between configs. Guard that phase before much larger private
  runs.
- The bounded ancestor walk (`ups/2`, S = 16) stays small: 0.63 against
  0.21 ms at M = 16.

### Against the decision rule

- **Rule 1 holds.** At M = 175, with identical fact tables and no row over
  width, the list kernel takes 141 against 13 ms (366 against 23 ms with
  the hub), the gap grows with M at fixed S, and the JIT and host RAM
  follow while the count control stays at 0.1-0.2 s. That is strong
  evidence of incremental list-production cost, though not an isolated
  packing timer. So **stable dense packing (step 4) comes first** ([dot]
  agrees). First before/after pair: the public `powerlaw:6000` M = 175
  stress case and the histogram-matched M = 32 case (1.999 against
  0.471 ms).
- **Rule 2 does not hold.** No count control came near a cap (JIT at most
  0.23 s, kernel at most 23 ms).
- **Rule 3 is not shown.** Ragged output and proof iteration wait until
  the step 4 comparison.

## Step 4: stable packing, store against select

`findall/3` lists are now packed by one guarded store per slot
([PTX_PREDICATE_BODIES.md §10.7](../../docs/proposals/PTX_PREDICATE_BODIES.md)),
where the select form summed every slot into every column. `--compare`
runs both on the same facts and rows, beside the count control: role
`findall` is the stored form, role `select` the old one.

CPU sizes (a cloud session, SWI-Prolog 9.0.4; every config's sample
matched the reference, SWI and the simulator in both forms):

| workload | pred | S | M | IR ops select / store / count | PTX instructions select / store / count |
|---|---|---:|---:|---|---|
| powerlaw:6000 | kids | 175 | 4 | 2,817 / 1,238 / 888 | 16,749 / 9,929 / 8,516 |
| powerlaw:6000 | kids | 175 | 175 | 62,835 / 1,235 / 888 | 286,223 / 9,907 / 8,516 |
| powerlaw:6000 | ups | 16 | 4 | 293 / 170 / 138 | 1,914 / 1,363 / 1,213 |
| powerlaw:6000 | ups | 16 | 16 | 662 / 167 / 138 | 3,517 / 1,334 / 1,213 |
| matched:6000 | kids | 32 | 4 | 529 / 237 / 173 | 3,164 / 1,921 / 1,652 |
| matched:6000 | kids | 32 | 32 | 2,346 / 234 / 173 | 11,234 / 1,899 / 1,652 |

(Before guarded reads, which add 2 PTX instructions a slot and no op.)

What the GPU comparison measures ([dot]'s plan):

- the first pair is `powerlaw:6000` at M = 175 and `matched:6000` at
  M = 32, where every row finishes; M = 4 is there to catch a loss at
  small widths, and is an over-width experiment as before;
- each kernel at the automatic JIT level and at a fixed level 1, because
  the automatic level changes at 2,000 IR ops and the two forms can fall
  on different sides of it;
- `--cold-alone`: JIT time and peak host RSS of each kernel in a process
  of its own;
- the resident cost includes zeroing and packing: both happen inside the
  one row-kernel launch, which the record counts (`row_kernel_launches`).

On a CUDA machine, from the repo root, with no other GPU work running
(about 15 minutes, public synthetic data only):

```bash
T=benchmarks/ptx_findall_trace/findall_trace.py; O=~/.cache/ptx_findall_trace
H=benchmarks/ptx_findall_trace/results/stats_bins.json
python3 examples/ptx_rows/gpu_check.py          # 26 is the packing
python3 $T gpu --synthetic powerlaw:2000 --preds kids --M 4,full --R 1024 \
  --compare --jit-levels auto,1 --out $O/pack_smoke.jsonl
python3 $T gpu --synthetic powerlaw:6000 --preds kids,ups --M 4,full --R 1024,16384,262144 \
  --compare --jit-levels auto,1 --cold-alone --out $O/pack_public.jsonl
python3 $T gpu --synthetic matched:6000 --histogram $H --preds kids --M 4,full \
  --R 1024,16384,262144 --compare --jit-levels auto,1 --cold-alone --out $O/pack_matched.jsonl
python3 benchmarks/ptx_findall_trace/report.py $O/pack_smoke.jsonl $O/pack_public.jsonl $O/pack_matched.jsonl
```

### First GPU run (376590c, GTX 1660 SUPER)

All 26 GPU checks passed, and no row was wrong in any role, level or
config. Full tables: [results/PACK_TABLES.md](results/PACK_TABLES.md).
Kernel ms at R = 262,144; store and count at the automatic level, select at
level 1 (its automatic level); JIT and RSS each in a process of its own:

| workload | S | M | JIT s store / select | RSS MB store / select | store | select | count |
|---|---:|---:|---|---|---:|---:|---:|
| powerlaw:6000 kids | 175 | 175 | 0.45 / 85.0 | 973 / 2,965 | 38.2 | 142.7 | 12.8 |
| powerlaw:6000 kids | 175 | 4 | 0.33 / 0.86 | 893 / 896 | 31.7 | 8.7 | 13.0 |
| matched:6000 kids | 32 | 32 | 0.12 / 0.27 | 797 / 772 | 1.99 | 1.99 | 0.46 |

Storing wins at full width and removes the JIT cost. At M = 4 over 175
slots it is 3.6 times slower (37.1 against 12.3 ms end to end), at
R = 16,384 level, at R = 1,024 faster. [dot]: too large a loss to accept as
the default everywhere.

### Second GPU run: guarded reads, two by two

Every kernel above loads 350 table cells a row, a flag and a value per
slot, for a mean of one answer. §10.7's guarded reads skip the value where
the flag is 0. Whether that explains M = 4 is a hypothesis; the test is
each packing with and without the guard at the same JIT levels, the count
control unchanged ([dot]). `dense:6000:32` has every slot of every row in
use, so the guard saves nothing there.

`sass_loads.py` counts the loads in the machine code and how many are
predicated, to see that the guard survives `ptxas`.

```bash
T=benchmarks/ptx_findall_trace/findall_trace.py; O=~/.cache/ptx_findall_trace
H=benchmarks/ptx_findall_trace/results/stats_bins.json
B="--preds kids --R 1024,16384,262144 --compare --reads both --jit-levels auto,1 --cold-alone"
python3 examples/ptx_rows/gpu_check.py
python3 benchmarks/ptx_findall_trace/sass_loads.py powerlaw:6000 4 $O/sass
python3 $T gpu --synthetic powerlaw:6000 --M 4 $B --out $O/reads.jsonl
python3 $T gpu --synthetic matched:6000 --histogram $H --M full $B --out $O/reads.jsonl
python3 $T gpu --synthetic dense:6000:32 --M full $B --out $O/reads.jsonl
python3 $T gpu --synthetic powerlaw:6000 --M full $B --out $O/reads.jsonl     # the long one
python3 benchmarks/ptx_findall_trace/report.py $O/reads.jsonl
```

Results (a3ffc6b, GTX 1660 SUPER, driver 591.74, torch 2.13.0+cu130). Full
tables: [results/READS_TABLES.md](results/READS_TABLES.md).

**Correctness.** All 26 GPU checks passed. In each config the first 16,384
rows of the batch were compared with the reference in every role and level,
0 wrong. The 262,144-row batches are timings: their other rows were not
compared. No run hit a time or memory cap. In the machine code of the M = 4
kernels, 175 of 351 loads are predicated with the guard, 0 without.

**Kernel ms at R = 262,144, by JIT level.** Every select
kernel here is over 2,000 ops, so its automatic level is 1.

| workload | M | level | store | store, all reads | select | select, all reads | count |
|---|---:|---|---:|---:|---:|---:|---:|
| powerlaw:6000 | 4 | auto | 12.08 | 31.78 | 9.41 | 8.67 | 12.42 |
| powerlaw:6000 | 4 | 1 | 12.34 | 33.99 | 9.41 | 8.67 | 12.67 |
| powerlaw:6000 | 175 | auto | 16.59 | 38.29 | 132.4 | 139.5 | 12.61 |
| powerlaw:6000 | 175 | 1 | 24.95 | 45.65 | 132.4 | 139.5 | 12.37 |
| matched:6000 | 32 | auto | 1.34 | 1.99 | 2.53 | 2.00 | 0.46 |
| matched:6000 | 32 | 1 | 1.48 | 2.78 | 2.53 | 2.00 | 0.46 |
| dense:6000:32 | 32 | auto | 4.10 | 3.83 | 1.68 | 1.70 | 0.12 |
| dense:6000:32 | 32 | 1 | 4.16 | 4.20 | 1.68 | 1.70 | 0.11 |

**Kernel ms by batch size**, store (guarded) against select with all reads,
both at the automatic level:

| workload | M | R = 1,024 | R = 16,384 | R = 262,144 |
|---|---:|---|---|---|
| powerlaw:6000 | 4 | 0.128 / 0.198 | 0.216 / 0.592 | 12.08 / 8.67 |
| powerlaw:6000 | 175 | 0.153 / 1.224 | 0.753 / 7.793 | 16.59 / 139.5 |
| matched:6000 | 32 | 0.073 / 0.093 | 0.163 / 0.221 | 1.34 / 2.00 |
| dense:6000:32 | 32 | 0.066 / 0.075 | 0.296 / 0.193 | 4.10 / 1.70 |

**Cold and repeated.** JIT time of each kernel in its own process, and end
to end time (with transfers) of one warmed batch of 262,144 rows. The last
column is the JIT time that store saves over what it loses per batch: about
how many such batches it takes before select with all reads is ahead.

| workload | M | JIT s store / select, all reads | RSS MB | end to end ms | select ahead after |
|---|---:|---|---|---|---|
| powerlaw:6000 | 4 | 0.43 / 0.77 | 929 / 943 | 15.0 / 11.7 | about 100 batches |
| powerlaw:6000 | 175 | 0.53 / 81.3 | 1,080 / 3,082 | 103.3 / 228.7 | never |
| matched:6000 | 32 | 0.12 / 0.26 | 870 / 875 | 17.8 / 18.6 | never |
| dense:6000:32 | 32 | 0.12 / 0.26 | 790 / 804 | 21.3 / 18.6 | about 50 batches |

**Reading.** Store with guarded reads is the default (accepted by [dot]).
The guard brings store at M = 4 level with the count control and more than
halves it at full width. Two losses against select remain, both at large
batches: a narrow list over a wide table, and a table with every slot in
use. For the first, try [splitting the
batch](#why-one-large-batch-is-slow-on-a-wide-table): store is then ahead on
this workload. For repeated large batches of the second, try
`list_pack(select), list_reads(all)`. The guard does not help select. Why dense is slower was
not measured (§10.7 has a hypothesis), and no threshold for choosing
automatically follows from one GPU.

## CPU results (public synthetic, main 170d09c)

See [CPU_SIZES.md](CPU_SIZES.md).

## Run on John's PC (GTX 1660 SUPER)

One GPU queue item, about 3 hours at most. Start after any GPU job already
running or queued has finished, and don't overlap other GPU work.

1. Check out this branch in its own worktree. Needs `swipl`, PyTorch with
   CUDA and `cuda-python`, as `examples/ptx_rows/gpu_check.py`.
2. Private data, kept off GitHub: write two TSVs under
   `~/.cache/ptx_findall_trace/private/` (outside the repo, never committed):
   `folders.tsv`, one line `child_folder<TAB>parent_folder` per parent link
   of the Pearltrees folder hierarchy the filing/gating work uses (every
   link, in file order); `placements.tsv`, one line `bookmark<TAB>folder`
   per bookmark placement (repeats and order kept). Any string IDs.
3. From the worktree root:

```bash
T=benchmarks/ptx_findall_trace/findall_trace.py; O=~/.cache/ptx_findall_trace
P="--private-edges $O/private/folders.tsv --private-placements $O/private/placements.tsv"
python3 $T stats $P > $O/stats.json
python3 $T size $P --trim 16 --trim 64 --preds kids,items,ups --M 1,4,16,64,full --out $O/size_private.jsonl
# smoke: the harness's first CUDA run; fix only harness code if it breaks
python3 $T gpu --synthetic powerlaw:2000 --preds kids --M 4,full --R 1024 --out $O/gpu_smoke.jsonl
python3 $T gpu --synthetic powerlaw:6000 --hub 256 --preds kids,ups --M 4,16,64,full --R 1024,16384,262144 --out $O/gpu_public.jsonl
python3 $T gpu $P --trim 16 --trim 64 --preds kids,items,ups --M 4,16,64,full --R 1024,16384,262144 --out $O/gpu_private.jsonl
python3 $T gpu --synthetic matched:6000 --histogram $O/stats.json --preds kids --M 4,16,64,full --R 1024,16384,262144 --out $O/gpu_matched.jsonl
python3 benchmarks/ptx_findall_trace/report.py $O/gpu_smoke.jsonl $O/gpu_public.jsonl $O/gpu_matched.jsonl
python3 benchmarks/ptx_findall_trace/report.py $O/size_private.jsonl $O/gpu_private.jsonl
```

4. Commit only the public records (`gpu_smoke`, `gpu_public`,
   `gpu_matched`, and the `fanout_bins`/`placed_bins` of `stats.json`)
   under `benchmarks/ptx_findall_trace/results/` with their tables.
   Private size and GPU records stay on the PC; their tables (counts and
   timings only) go in the run's report, not the repo.

## Step 5: reading a list in the row

`length/2`, `nth0/3` and `nth1/3` now read a list inside the row that
built it ([PTX_PREDICATE_BODIES.md §10.8](../../docs/proposals/PTX_PREDICATE_BODIES.md)).
`--consumers` adds three roles on each config's own goal, none with a list
output:

```prolog
length_of(X, N) :- findall(V, child(X, V), L), length(L, N).
last_of(X, E)   :- findall(V, child(X, V), L), length(L, N), ( nth1(N, L, E0) -> E = E0 ; E = -1 ).
span_of(X, D)   :- findall(V, child(X, V), L), length(L, N), ( nth0(0, L, A), nth1(N, L, E) -> D is E - A ; D = -1 ).
```

CPU sizes are in §10.8; every config's sample matched the reference, SWI and
the simulator in every role. The GPU run was to answer:

- are the reads right on the device (check 27, and the reference check of
  each config's first 16,384 rows);
- does `length` run level with the count control? Those two compute the same
  answer, so they are the only like-for-like pair;
- what do one indexed read (`last`) and two (`span`), each a fold over all
  `S` slots, cost beside the count? The stored list (role `findall`) is
  there for scale. These compute different things, so their times are the
  cost of a workload, not a speedup ([dot]). `dense:6000:32` has every slot
  in use.

**GPU run (550e307, GTX 1660 SUPER, driver 591.74, Dec 25):** the reads are
right (27 of 27 checks; 0 wrong of 16,384 rows in every role of all three
workloads, at both JIT levels). `length` runs within 5% of the count, except
on `dense` at the default JIT (0.149 against 0.121 ms). On 32 slots `last`
and `span` take at most 0.16 ms more than the count for 262,144 rows, a
difference between kernels with different answers, not a cost per read
([dot]). On `powerlaw` (175 slots) `last` is faster than the count in the
largest batch (4.5 against 12.9 ms) and slower at 16,384 rows; the count is
the one that slows down, [explained
below](#why-one-large-batch-is-slow-on-a-wide-table). Numbers:
[§10.8](../../docs/proposals/PTX_PREDICATE_BODIES.md); tables:
[CONSUMERS_TABLES.md](results/CONSUMERS_TABLES.md) and `consumers.jsonl`.

To repeat it on a CUDA machine, from the repo root, with no other GPU work
running (public synthetic data only):

```bash
T=benchmarks/ptx_findall_trace/findall_trace.py; O=~/.cache/ptx_findall_trace
H=benchmarks/ptx_findall_trace/results/stats_bins.json
B="--preds kids --R 1024,16384,262144 --consumers --jit-levels auto,1 --cold-alone"
python3 examples/ptx_rows/gpu_check.py          # 27 checks; 27 is the list reads
python3 $T gpu --synthetic powerlaw:6000 --M 4 $B --out $O/consumers.jsonl
python3 $T gpu --synthetic matched:6000 --histogram $H --M full $B --out $O/consumers.jsonl
python3 $T gpu --synthetic dense:6000:32 --M full $B --out $O/consumers.jsonl
python3 benchmarks/ptx_findall_trace/report.py $O/consumers.jsonl
```

### Lists of pairs and a fold

`--folds` ([PTX_PREDICATE_BODIES.md §10.9](../../docs/proposals/PTX_PREDICATE_BODIES.md))
gives each child of `kids` a made-up distance and adds four roles:

```prolog
sum_of(X, T)     :- aggregate_all(sum(D), hop(X, _, D), T).
total_of(X, T)   :- findall(C-D, hop(X, C, D), L), foldl(add_distance, L, 0, T).
nearest_of(X, C) :- findall(C1-D1, hop(X, C1, D1), L),
                    ( nth0(0, L, C0-D0) -> foldl(closer, L, C0-D0, C-_) ; C = -1 ).
pairs_of(X, L)   :- findall(C-D, hop(X, C, D), L).          % a list output
```

CPU sizes are in §10.9; every sample matched the reference, SWI and the
simulator in every role. Run on a GTX 1660 SUPER at 7797cd019 (PR #4623,
comment 8088769879; `results/folds.jsonl`, `results/FOLDS_TABLES.md`):

- pairs and folds are right on the device: check 28 passed, and no row was
  wrong among each config's first 16,384, in any role;
- `sum` and `total` give the same answer, so they are the only like-for-like
  pair. At 262,144 rows and JIT level 1 the fold's kernel takes 9.8 ms against
  4.8 on powerlaw, 0.61 against 0.19 on dense and 0.64 against 0.90 on
  matched;
- at the default level `sum` takes 30.4 ms on powerlaw, 6.3 times its level-1
  time, which is the large-batch slowdown below;
- `nearest` and `pairs` are there for scale: they compute other things.

To repeat it, with `T`, `O` and `H` as above:

```bash
B="--preds kids --R 1024,16384,262144 --folds --jit-levels auto,1 --cold-alone"
python3 examples/ptx_rows/gpu_check.py          # 28 checks; 28 is pairs and folds
python3 $T gpu --synthetic powerlaw:6000 --M 4 $B --out $O/folds.jsonl
python3 $T gpu --synthetic matched:6000 --histogram $H --M full $B --out $O/folds.jsonl
python3 $T gpu --synthetic dense:6000:32 --M full $B --out $O/folds.jsonl
python3 benchmarks/ptx_findall_trace/report.py $O/folds.jsonl
```

### Trying a list's items

`--items` ([PTX_PREDICATE_BODIES.md §10.10](../../docs/proposals/PTX_PREDICATE_BODIES.md))
adds three roles on the same distances:

```prolog
scan_of(X, N)  :- aggregate_all(count, ( step(X, _, D), D < 0 ), N).
kept_of(X, N)  :- findall(C-D, step(X, C, D), L),
                  aggregate_all(count, ( member(_-D1, L), D1 < 0 ), N).
first_of(X, C) :- findall(C1-D1, step(X, C1, D1), L),
                  ( member(C0-D, L), D < 0 -> C = C0 ; C = -1 ).
```

CPU sizes are in §10.10; every sample matched the reference, SWI and the
simulator in every role. Run on a GTX 1660 SUPER at bb515bc2c (PR #4627,
comment 8089047067; `results/items.jsonl`, `results/ITEMS_TABLES.md`):

- both forms of `member/2` are right on the device: check 29 passed, and no
  row was wrong among each config's first 16,384, in any role;
- `scan` and `kept` give the same answer, so they are the only like-for-like
  pair. At 262,144 rows and JIT level 1, going through the list takes 5.6 ms
  against 4.7 from the facts on powerlaw, 0.31 against 0.19 on dense and 0.48
  against 0.89 on matched;
- at the default level `scan` takes 28.7 ms on powerlaw, 6.1 times its level-1
  time, as `sum` does above and for the same reason;
- `first` is there for scale. A row's wires are all computed, so stopping at
  the first item saves no work in a kernel; it is there for its meaning.

To repeat it:

```bash
B="--preds kids --R 1024,16384,262144 --items --jit-levels auto,1 --cold-alone"
python3 examples/ptx_rows/gpu_check.py          # 29 checks; 29 is member/2
python3 $T gpu --synthetic powerlaw:6000 --M 4 $B --out $O/items.jsonl
python3 $T gpu --synthetic matched:6000 --histogram $H --M full $B --out $O/items.jsonl
python3 $T gpu --synthetic dense:6000:32 --M full $B --out $O/items.jsonl
python3 benchmarks/ptx_findall_trace/report.py $O/items.jsonl
```

## Why one large batch is slow on a wide table

`last` looked three times faster than the count at 262,144 rows on
`powerlaw` (step 5 above). The count is the odd one: one launch of 262,144
rows takes 4.5 times as long as sixteen launches of 16,384. The records since
Dec 23 imply 3.1 to 3.9 for the count, and about 3.5 for `length` and the
guarded stored list at `M = 4`. `last` and `select` don't do it.

`batch_split.py` changes the launches and the table layout, never the machine
code ([dot] on the controls):

- `one`, `split`: single launches of eight sizes, and all rows in launches of
  8,192 to 65,536;
- `sorted`: the same keys grouped by key, so neighbours read the same cells;
- `compact`, `spread`: a quarter and a half of the keys, picked across the
  fan-outs, in two tables that differ only in where those keys' cells lie:
  together, or spread over the whole id range. The rows, answers (up to the
  renumbering) and incomplete rows are the same in both.

Each kernel runs in processes of its own, and every row of every condition is
checked against the reference (status, raw columns from NaN buffers, no
failed check). Launches into buffers made beforehand, launches through the op
and host time are kept apart. The device times span the whole sequence of
launches, gaps included. Both reports fail on an incomplete receipt or a
counter the card doesn't have.

**GPU run (e2b1000, GTX 1660 SUPER, driver 591.74, Dec 26):** 0 wrong rows in
15 processes. Median device ms over three processes (`select` with guarded
reads):

| condition | count | count, level 1 | `last` | store, `M = 4` | select, `M = 4` |
|---|---:|---:|---:|---:|---:|
| one:16384 | 0.173 | 0.191 | 0.316 | 0.198 | 0.619 |
| one:65536 | 1.462 | 0.760 | 1.149 | 0.828 | 2.457 |
| one:262144 | 12.213 | 12.087 | 4.419 | 11.978 | 9.690 |
| split:16384 | 2.743 | 2.580 | 4.606 | 2.823 | 9.959 |
| split:32768 | 3.169 | 2.547 | 4.527 | 3.126 | 9.857 |
| sorted | 0.180 | 0.228 | 3.256 | 0.667 | 8.795 |
| compact:1500 | 2.172 | 2.139 | 3.977 | 2.193 | 9.372 |
| spread:1500 | 13.129 | 14.290 | 4.399 | 11.155 | 9.735 |

Bytes read from GPU memory per row (Nsight Compute, a separate run from flushed
caches at base clocks):

| condition | count | count, level 1 | `last` | store, `M = 4` | select, `M = 4` |
|---|---:|---:|---:|---:|---:|
| one:16384 | 1,561 | 1,555 | 1,460 | 577 | 3,524 |
| one:262144 | 6,968 | 6,464 | 1,445 | 6,362 | 3,515 |
| compact:1500 | 10 | 11 | 809 | 43 | 2,922 |
| spread:1500 | 7,192 | 7,619 | 1,436 | 5,782 | 3,512 |

All tables: [SPLIT_TABLES.md](results/SPLIT_TABLES.md),
[SPLIT_COUNTERS.md](results/SPLIT_COUNTERS.md).

**Reading.**

- **Shown:** where the cells lie has a large effect. The same rows and answers
  take 2.2 or 13.1 ms on the count. Smaller launches help as much, with the table
  as it is.
- **Supported:** the 1.5 MB L2 cache is what runs out. The 175 presence
  columns take 4.2 MB, and memory traffic rises and falls with the time. That
  rows drift apart inside a large launch is inferred, not measured.
- **Not enough on its own:** the average number of active warps. The count at
  level 1 keeps 7.6 on each SM, `last` 7.9, and only the count slows down.
  Occupancy, scheduling and address translation may still play a part.
- **Open:** why `last` and `select` keep the same traffic at every batch size.
  They use all 255 registers and local memory, but the sum and the filtered
  count differ as much between two JIT levels, and there neither level uses
  local memory (next section).
- **The miss counter** exceeds the read requests here, so no hit rate can be
  worked out from the two.
- **Sorting** the keys makes the count 68 times faster in the kernel, but the
  cost of reordering the rows and putting the answers back was not measured.
- **For users:** for repeated large batches over a wide table, try launches of
  16,384 to 32,768 rows, but check first
  ([when to split](#when-to-split-a-batch)). One table on one card supports no
  threshold, and nothing is split automatically.

```bash
T=benchmarks/ptx_findall_trace/batch_split.py; O=~/.cache/ptx_findall_trace
python3 $T run --out $O/split.jsonl          # 5 kernels, 3 processes each; about 5 minutes
python3 $T report $O/split.jsonl
python3 $T counters --out-dir $O/counters    # Nsight Compute, a separate run
python3 $T report-counters $O/counters
```

### Second run: the sum and the filtered count at two JIT levels

`sum` (`--folds`) and `scan` (`--items`) looked slow in one large batch only at
the driver's default JIT level: 30.4 and 28.7 ms on `powerlaw` against 4.8 and
4.7 at level 1, from the same PTX, while the plain count takes 12 ms at both.
The same script times them, with the made-up distances kept when the nodes are
renumbered, so only the JIT level, the launches and the layout change. A row
reads 350 columns here, so 750 keys take as much of the L2 cache (1.05 MB) as
1,500 do for the count, and 1,500 keys (2.1 MB) no longer fit. The job checks
first that `compact:N` and `spread:N` expect the same rows ([dot]).

**GPU run (affa9bc, same card and driver, Dec 26):** 0 wrong rows in 18
processes. Median device ms over three processes, default level / level 1:

| condition | `sum` | ratio | `scan` | ratio |
|---|---:|---:|---:|---:|
| one:16384 | 0.334 / 0.345 | 0.97 | 0.313 / 0.321 | 0.97 |
| one:65536 | 4.729 / 1.259 | 3.76 | 1.858 / 1.242 | 1.50 |
| one:262144 | 30.868 / 4.838 | 6.38 | 26.502 / 4.770 | 5.56 |
| split:16384 | 5.264 / 5.206 | 1.01 | 5.066 / 5.295 | 0.96 |
| compact:750 | 3.720 / 3.061 | 1.22 | 3.100 / 2.547 | 1.22 |
| spread:750 | 33.935 / 5.054 | 6.71 | 26.746 / 4.954 | 5.40 |
| compact:1500 | 5.770 / 4.478 | 1.29 | 4.978 / 4.872 | 1.02 |
| spread:1500 | 33.531 / 4.874 | 6.88 | 27.517 / 27.730 | 0.99 |

A median hides something at level 1. There the same launch of the same kernel
over the same table takes about 5 ms or about 28 ms, intermittently under the
same nominal conditions, and few are in between. Share of timed sequences that
took more than twice the fastest of either level. Each figure pools 60 of the
prepared kernel and 60 of the op; a sequence is one launch, or all 16 for
`split:16384`:

| condition | `sum` | `sum`, level 1 | `scan` | `scan`, level 1 |
|---|---:|---:|---:|---:|
| one:262144 | 100% | 0% | 100% | 5% |
| split:16384 | 0% | 0% | 0% | 0% |
| compact:750 | 2% | 0% | 0% | 0% |
| spread:750 | 100% | 31% | 100% | 42% |
| compact:1500 | 0% | 0% | 0% | 0% |
| spread:1500 | 100% | 4% | 100% | 64% |

The prepared kernel alone gives 25 of 60 and 41 of 60 for `scan` at level 1
with `spread:750` and `spread:1500`, and each of the three processes has both
speeds.

All tables: [JIT_TABLES.md](results/JIT_TABLES.md),
[JIT_COUNTERS.md](results/JIT_COUNTERS.md).

**Reading,** by the rule set before the run ([dot]): a ratio between 2/3 and
1.5 in `split:16384` and `compact:750`, with the default level's own time there
at most half of its time in `one:262144` and `spread:750`, and a ratio of 3 or
more in `spread:750`.

- **Layout and JIT level interact:** both kernels meet the rule. In these
  tests, splitting the batch removed the large slowdown at both levels, and so
  did putting the cells together **[dot]**.
- **The counters agree.** In one large launch `sum` reads 17,778 bytes a row
  from GPU memory at the default level and 3,491 at level 1; with 750 keys
  together 289 and 127.
- **Level 1 is not immune** (seen after the run, not asked in advance). It is
  intermittently as slow as the default level. Its counted large `scan` launch
  was a slow one: 20.2 ms and 12,339 bytes a row. What sets the speed of a
  launch, and whether launches are independent, isn't established **[dot]**.
- **A hypothesis, not measured:** two speeds for one launch look like a
  feedback. Rows that drift apart miss the cache more, and the misses make them
  drift further. The compile would then decide how easily a launch tips over.
  The counters come from a separate, profiled run, and 1.05 and 2.1 MB are
  nominal footprints, not what was measured to be in the L2 cache **[dot]**.
- **Open:** the mechanism, and what in the default level's code makes the
  slowdown so easy to hit. The reports
  that hold the driver's code were kept but not read, because the rule asks
  for that only when splitting doesn't help.
- **For users:** if a large batch over a wide table is slow
  ([how to tell](#when-to-split-a-batch)), split it: launches of
  16,384 rows showed no large slowdown here. Level 1 usually helps the original
  layout, but it is not a reliable remedy across the layouts tested **[dot]**.
  It is one table on one card, so nothing is chosen automatically.
  `RowPredicateOp(export, rows_per_launch=16384)` splits a batch when asked
  to. The runs above split it by hand, one op launch for each part; the next
  one uses the option.

```bash
T=benchmarks/ptx_findall_trace/batch_split.py; O=~/.cache/ptx_findall_trace
A="--kernels count,count@1,sum,sum@1,scan,scan@1 --keys 750,1500"
python3 $T run $A --sweep 16384,32768,65536,131072,262144 --split 16384 --out $O/jit.jsonl
python3 $T report $O/jit.jsonl
python3 $T counters $A --out-dir $O/jit_counters     # Nsight Compute, a separate run
python3 $T report-counters $O/jit_counters
```

The counters stage runs single launches only, so there are no counters for
`split`. It leaves Nsight's reports (`*.ncu-rep`) next to the logs. They name
the machine, so they are not committed.

### Third run: the op splits the batch itself

`split:N` on the op's path now goes through `rows_per_launch=N`, and the
launches the op makes are counted (16 for each split batch, 1 for the others).
The prepared kernel is still split by hand.

**GPU run (abfb23e, same card and driver, Dec 27):** 0 wrong rows in 9
processes. Median device ms over three processes, default JIT level, 262,144
rows; the split takes launches of 16,384:

| kernel | op, one launch | op, `rows_per_launch` | times faster | split by hand |
|---|---:|---:|---:|---:|
| `count` | 11.779 | 2.825 | 4.2 | 2.776 |
| `sum` | 31.414 | 5.372 | 5.8 | 5.311 |
| `scan` | 27.055 | 5.131 | 5.3 | 5.155 |

On the host clock, submit to finish, the op is 4.4, 5.9 and 5.2 times faster.
All tables: [SPLIT_OPTION_TABLES.md](results/SPLIT_OPTION_TABLES.md).

The answers were checked separately, before the timing: 4 of 4 checks of the
seams between launches (`examples/ptx_rows/gpu_check_rows_per_launch.py`) and
all 31 row-kernel checks with launches of 97 rows (`gpu_check.py
--rows-per-launch 97`). PyTorch's own detector found no host sync between the
launches; it is a prototype and can miss some.

- **The option costs about what splitting by hand does,** within 2% here.
- **Two unusually fast sequences at the default level [dot]** (seen after the
  run): of the 120 large `scan` launches, two took 5.4 and 6.1 ms against a
  median of 27. The second run had none in 120, and two are too few to call a
  second speed. None of the 360 split sequences took twice the fastest of its
  kernel.
- It is the same table and the same card as before, so the default stays one
  launch.

```bash
python3 $T run --kernels count,sum,scan --sweep 262144 --split 16384 --keys 750 --out $O/split_option.jsonl
python3 $T report $O/split_option.jsonl
```

### When to split a batch

Not every large batch over a wide table is slow, so check before setting
`rows_per_launch`. Time the kernel in one launch of the whole batch and in one
of 16,384 rows, and compare

    whole batch  /  (rows / 16,384 * small launch)

Use the same table and JIT level and a warmed-up kernel for both, and take the
small launch from rows that are typical of the batch. If the batch isn't a
multiple of 16,384 rows, time the short last launch on its own.

- **Well above 1** (4 to 6 for `count`, `sum` and `scan` here, at the default
  JIT level): the batch is slow for its size. Try `rows_per_launch=16384`.
- **From about 0.7 to a little above 1:** it can go either way, so time the split.
  In this range are `last` and select, which don't gain, and two of the category
  kernels below, which do.
- **Well below that:** splitting is likely to cost time. The launches would add
  more than they save.

This is a screen, not a prediction of the speedup **[dot]**. The estimate
includes one small launch's overhead for each part, so it is usually too high:
0.97 to 1.21 times what the split took in the first two runs, and 1.17 to 1.67
times on the category links. It is not an upper bound, because caches, row order
and launch overhead can move it either way. For the final choice, time the batch with
`rows_per_launch` set, from end to end if that is what matters. The ranges are
from a few kernels on one card.

**Wikipedia category links** (`examples/ptx_category_neighbours`, same card,
262,144 rows). Nine kernels were run split on Jan 1 2027, after the screen had
been applied to them. Of these, three gained from launches of 16,384 rows:
`closest_agg/3` on Simple English (ratio 1.82, 2.2 times faster split), `near/4`
on English (1.02, 1.4 times) and `closest_agg/3` on English (0.73, 1.1 times).
Two were undecided (0.77 and 0.82), and the four below 0.65 took longer split. The
details are in
[its README](../../examples/ptx_category_neighbours/README.md#splitting-the-large-batch).
