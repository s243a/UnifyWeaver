# CPU sizes on public synthetic trees (main 170d09c)

Produced in a cloud session (SWI-Prolog 9.0.4, no GPU) with

```bash
python3 benchmarks/ptx_findall_trace/findall_trace.py size \
  --synthetic powerlaw:6000 --synthetic dense:4096:16 --synthetic repeated:4096:16 \
  --synthetic empty:4096:16 --trim 16 --hub 128 --hub 256 \
  --preds kids,ups --M 1,4,16,64,full --sample 16
python3 benchmarks/ptx_findall_trace/findall_trace.py size \
  --synthetic sparse:4096 --hub 128 --preds kids,ups --K 64 --M 1,4,16,64,full --sample 16
```

Raw records: [cpu_sizes_170d09c.jsonl](cpu_sizes_170d09c.jsonl). Every
config's Python reference matched SWI and the simulator on its stratified
sample ("parity ok"). S is the classifier's `slots(N)`; for `kids/2` it
equals the emitted table width (the loaded facts' widest key), for `ups/2`
it is K + 1 levels. "rows over M" is the share of sampled rows whose live
answers exceed M (those rows are `incomplete`); for `ups/2` it also counts
rows deeper than the walk bound K (also `incomplete`).

## What this shows

- The list costs about **2·S·M IR ops** beyond the count control's ~5·S
  (`powerlaw:6000`, S = 175: 888 ops for the count; 7,029 at M = 16;
  23,877 at M = 64; 62,835 at M = 175). In PTX instructions: 8,516 against
  35,661, 111,309 and 286,223.
- **S is set by the widest key, not by the row.** On the power-law tree
  the median row has no children and p99 has 12, but one key with 175
  makes every row's kernel 175 slots wide. A hub outside the sampled rows
  (`hub 256`) raises the findall kernel from 23,877 to 34,893 ops at M = 64
  with the sampled answers unchanged.
- **M needed to finish every row is the widest key too** (`M_full` =
  175). At M = 16 only 0.6% of power-law rows are over width, for 7,029
  ops instead of 62,835.
- The bounded ancestor walk (`ups/2`) is small on these trees (S = K + 1
  ≤ 16: 662 ops against 138), because its slots are levels, not table
  multiplicity.
- For scale: §4 of the design doc reports the generic `tree_distance`
  kernel at 53,255 ops with a driver JIT past 6 GB of host RAM. The
  findall kernels at real widths (S = M ≥ 175) are past that size, while
  their count controls stay under 1,300 ops. Whether the JIT and warmed
  time follow is what the GPU stage measures.

| workload | pred | S | M | rows over M | findall IR ops | count IR ops | findall PTX instr | count PTX instr | lower s | parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| powerlaw:6000 | kids | 175 | 1 | 16.87% | 1764 | 888 | 12021 | 8516 | 3.534 | ok |
| powerlaw:6000 | kids | 175 | 4 | 4.78% | 2817 | 888 | 16749 | 8516 | 3.48 | ok |
| powerlaw:6000 | kids | 175 | 16 | 0.60% | 7029 | 888 | 35661 | 8516 | 3.791 | ok |
| powerlaw:6000 | kids | 175 | 64 | 0.05% | 23877 | 888 | 111309 | 8516 | 4.721 | ok |
| powerlaw:6000 | kids | 175 | 175 | 0.00% | 62835 | 888 | 286223 | 8516 | 7.071 | ok |
| powerlaw:6000 | ups | 16 | 1 | 99.98% | 200 | 138 | 1505 | 1213 | 1.204 | ok |
| powerlaw:6000 | ups | 16 | 4 | 83.83% | 293 | 138 | 1914 | 1213 | 1.209 | ok |
| powerlaw:6000 | ups | 16 | 16 | 0.00% | 662 | 138 | 3517 | 1213 | 1.233 | ok |
| powerlaw:6000, trimmed 16 | kids | 16 | 1 | 16.87% | 174 | 93 | 1209 | 884 | 0.567 | ok |
| powerlaw:6000, trimmed 16 | kids | 16 | 4 | 4.78% | 273 | 93 | 1644 | 884 | 0.567 | ok |
| powerlaw:6000, trimmed 16 | kids | 16 | 16 | 0.00% | 666 | 93 | 3362 | 884 | 0.58 | ok |
| powerlaw:6000, hub 128 | kids | 175 | 1 | 16.87% | 1764 | 888 | 12021 | 8516 | 3.534 | ok |
| powerlaw:6000, hub 128 | kids | 175 | 4 | 4.78% | 2817 | 888 | 16749 | 8516 | 3.552 | ok |
| powerlaw:6000, hub 128 | kids | 175 | 16 | 0.60% | 7029 | 888 | 35661 | 8516 | 3.839 | ok |
| powerlaw:6000, hub 128 | kids | 175 | 64 | 0.05% | 23877 | 888 | 111309 | 8516 | 4.862 | ok |
| powerlaw:6000, hub 128 | kids | 175 | 175 | 0.00% | 62835 | 888 | 286223 | 8516 | 7.25 | ok |
| powerlaw:6000, hub 256 | kids | 256 | 1 | 16.87% | 2574 | 1293 | 17529 | 12404 | 5.165 | ok |
| powerlaw:6000, hub 256 | kids | 256 | 4 | 4.78% | 4113 | 1293 | 24444 | 12404 | 5.184 | ok |
| powerlaw:6000, hub 256 | kids | 256 | 16 | 0.60% | 10269 | 1293 | 52104 | 12404 | 5.571 | ok |
| powerlaw:6000, hub 256 | kids | 256 | 64 | 0.05% | 34893 | 1293 | 162744 | 12404 | 7.006 | ok |
| powerlaw:6000, hub 256 | kids | 256 | 175 | 0.00% | 91836 | 1293 | 418599 | 12404 | 10.357 | ok |
| dense:4096:16 | kids | 16 | 1 | 100.00% | 174 | 93 | 1209 | 884 | 0.44 | ok |
| dense:4096:16 | kids | 16 | 4 | 100.00% | 273 | 93 | 1644 | 884 | 0.455 | ok |
| dense:4096:16 | kids | 16 | 16 | 0.00% | 666 | 93 | 3362 | 884 | 0.476 | ok |
| dense:4096:16 | ups | 3 | 1 | 99.61% | 44 | 34 | 374 | 316 | 0.686 | ok |
| dense:4096:16 | ups | 3 | 3 | 0.00% | 50 | 34 | 381 | 316 | 0.669 | ok |
| dense:4096:16, trimmed 16 | kids | 16 | 1 | 100.00% | 174 | 93 | 1209 | 884 | 0.453 | ok |
| dense:4096:16, trimmed 16 | kids | 16 | 4 | 100.00% | 273 | 93 | 1644 | 884 | 0.45 | ok |
| dense:4096:16, trimmed 16 | kids | 16 | 16 | 0.00% | 666 | 93 | 3362 | 884 | 0.474 | ok |
| dense:4096:16, hub 128 | kids | 128 | 1 | 100.00% | 1294 | 653 | 8825 | 6260 | 1.881 | ok |
| dense:4096:16, hub 128 | kids | 128 | 4 | 100.00% | 2065 | 653 | 12284 | 6260 | 1.814 | ok |
| dense:4096:16, hub 128 | kids | 128 | 16 | 0.00% | 5149 | 653 | 26120 | 6260 | 2.031 | ok |
| dense:4096:16, hub 256 | kids | 256 | 1 | 100.00% | 2574 | 1293 | 17529 | 12404 | 3.39 | ok |
| dense:4096:16, hub 256 | kids | 256 | 4 | 100.00% | 4113 | 1293 | 24444 | 12404 | 3.475 | ok |
| dense:4096:16, hub 256 | kids | 256 | 16 | 0.00% | 10269 | 1293 | 52104 | 12404 | 3.95 | ok |
| repeated:4096:16 | kids | 32 | 1 | 100.00% | 334 | 173 | 2297 | 1652 | 0.656 | ok |
| repeated:4096:16 | kids | 32 | 4 | 100.00% | 529 | 173 | 3164 | 1652 | 0.675 | ok |
| repeated:4096:16 | kids | 32 | 16 | 100.00% | 1309 | 173 | 6632 | 1652 | 0.713 | ok |
| repeated:4096:16 | kids | 32 | 32 | 0.00% | 2346 | 173 | 11234 | 1652 | 0.798 | ok |
| repeated:4096:16 | ups | 3 | 1 | 99.61% | 44 | 34 | 374 | 316 | 0.664 | ok |
| repeated:4096:16 | ups | 3 | 3 | 0.00% | 50 | 34 | 381 | 316 | 0.677 | ok |
| repeated:4096:16, trimmed 16 | kids | 16 | 1 | 100.00% | 174 | 93 | 1209 | 884 | 0.445 | ok |
| repeated:4096:16, trimmed 16 | kids | 16 | 4 | 100.00% | 273 | 93 | 1644 | 884 | 0.457 | ok |
| repeated:4096:16, trimmed 16 | kids | 16 | 16 | 0.00% | 666 | 93 | 3362 | 884 | 0.468 | ok |
| repeated:4096:16, hub 128 | kids | 128 | 1 | 100.00% | 1294 | 653 | 8825 | 6260 | 1.844 | ok |
| repeated:4096:16, hub 128 | kids | 128 | 4 | 100.00% | 2065 | 653 | 12284 | 6260 | 1.877 | ok |
| repeated:4096:16, hub 128 | kids | 128 | 16 | 100.00% | 5149 | 653 | 26120 | 6260 | 2.06 | ok |
| repeated:4096:16, hub 128 | kids | 128 | 32 | 0.00% | 9261 | 653 | 44568 | 6260 | 2.243 | ok |
| repeated:4096:16, hub 256 | kids | 256 | 1 | 100.00% | 2574 | 1293 | 17529 | 12404 | 3.493 | ok |
| repeated:4096:16, hub 256 | kids | 256 | 4 | 100.00% | 4113 | 1293 | 24444 | 12404 | 3.568 | ok |
| repeated:4096:16, hub 256 | kids | 256 | 16 | 100.00% | 10269 | 1293 | 52104 | 12404 | 3.937 | ok |
| repeated:4096:16, hub 256 | kids | 256 | 32 | 0.00% | 18477 | 1293 | 88984 | 12404 | 4.336 | ok |
| empty:4096:16 | kids | 16 | 1 | 0.00% | 174 | 93 | 1209 | 884 | 0.445 | ok |
| empty:4096:16 | ups | 4 | 1 | 100.00% | 56 | 42 | 461 | 385 | 0.677 | ok |
| empty:4096:16 | ups | 4 | 4 | 0.00% | 74 | 42 | 517 | 385 | 0.685 | ok |
| empty:4096:16, trimmed 16 | kids | 16 | 1 | 0.00% | 174 | 93 | 1209 | 884 | 0.448 | ok |
| empty:4096:16, hub 128 | kids | 128 | 1 | 0.00% | 1294 | 653 | 8825 | 6260 | 1.806 | ok |
| empty:4096:16, hub 256 | kids | 256 | 1 | 0.00% | 2574 | 1293 | 17529 | 12404 | 3.459 | ok |
| sparse:4096 | kids | 2 | 1 | 15.23% | 34 | 23 | 257 | 212 | 0.296 | ok |
| sparse:4096 | kids | 2 | 2 | 0.00% | 35 | 23 | 251 | 212 | 0.292 | ok |
| sparse:4096 | ups | 65 | 1 | 99.98% | 788 | 530 | 5768 | 4594 | 0.945 | ok |
| sparse:4096 | ups | 65 | 4 | 99.73% | 1175 | 530 | 7500 | 4594 | 0.962 | ok |
| sparse:4096 | ups | 65 | 16 | 98.14% | 2723 | 530 | 14424 | 4594 | 1.044 | ok |
| sparse:4096 | ups | 65 | 64 | 95.24% | 8915 | 530 | 42120 | 4594 | 1.366 | ok |
| sparse:4096 | ups | 65 | 65 | 95.19% | 9041 | 530 | 42668 | 4594 | 1.422 | ok |
| sparse:4096, hub 128 | kids | 128 | 1 | 15.23% | 1294 | 653 | 8825 | 6260 | 2.064 | ok |
| sparse:4096, hub 128 | kids | 128 | 2 | 0.00% | 1551 | 653 | 9978 | 6260 | 2.06 | ok |

