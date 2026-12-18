# tree_distance/3: CPU vs GPU

**The GPU wins on throughput, not on single-call speed.** For one pair, or
a few hundred, the CPU is faster, by about 50× at one pair. From 16,384
pairs per call (65,536 on the smallest tree) the GPU wins, even when the
IDs start and end on the host. At 1,048,576 pairs it is 2.6–7.6× faster
than the best CPU version end to end. When the data already lives on the
GPU it is 3.4–31× faster, and 4–58× counting the kernel alone. Shallow,
balanced trees gain the most; deep, uneven trees gain much less.

![CPU vs GPU, time per call against pairs per call](cpu_vs_gpu.png)

Each panel is one tree; both axes are logarithmic. The dashed line is the
smallest batch from which the GPU, end to end, stays faster than every CPU
version.

## Setup

- One machine, so CPU and GPU are comparable: Intel i7-10700KF under WSL2
  (PyTorch uses 4 threads), NVIDIA GTX 1660 SUPER (sm_75, driver 591.74),
  torch 2.13.0+cu130, JAX 0.6.2. Measured on #4498 at `bdf728e1a`.
- Trees from `benchmarks/ptx_tree_distance/compare_versions.py`: binary
  trees (balanced, depth 7–13) and random trees (uneven; depth 14 at 255
  nodes, reaching the bound of 64 at 4,095 and 16,383 nodes), at 255, 4,095
  and 16,383 nodes. `max_depth` is 64.
- Uniform random pairs with a few unknown IDs in each batch, from 1 pair to
  1,048,576 in ×4 steps. Each time is the median of repeated calls.
- Every version gave the same `dist` and `bad` on every batch (720 timed
  rows, no mismatch).

Script: [`benchmarks/ptx_tree_distance/cpu_vs_gpu.py`](../../benchmarks/ptx_tree_distance/cpu_vs_gpu.py).
Raw results: [`cpu_vs_gpu.json`](cpu_vs_gpu.json). To rerun (the JAX
version is skipped if JAX isn't importable):

```bash
python3 benchmarks/ptx_tree_distance/cpu_vs_gpu.py --json cpu_vs_gpu.json --plot cpu_vs_gpu.png
```

### Versions

CPU (IDs and results on the host):

- **Python walk:** climb parent links until the two nodes meet. Fastest for
  a handful of pairs; run up to 262,144 pairs.
- **PyTorch list:** `AncestorListDistance` on CPU (padded ancestor rows).
- **JAX integer arm (#4469):** `integer_batch`, jitted, on JAX's CPU
  device. This is the fastest CPU version from about 1,000 pairs up.

GPU, each timed three ways:

- **End to end:** the IDs start on the host. The timed call copies them to
  the GPU, runs the op and copies `dist` and `bad` back. This is the fair
  comparison with the CPU.
- **Resident:** the IDs are already on the GPU and the results stay there,
  as for an op inside a model on the GPU.
- **Kernel only:** just the row kernel, timed with CUDA events, with the IDs
  already converted. There's no host transfer in it.

The GPU versions are the PTX op with the ancestry lowering (rows padded to
the tree's real depth), the PTX op with the default builder lowering (rows
padded to 65), and the PyTorch list version on the GPU (no single kernel, so
no kernel-only time).

## Results

**Where the GPU starts to win, and by how much.** "Faster by" compares the
best CPU version with the best GPU version at that batch.

| tree | nodes | depth | GPU wins from, end to end | from, resident | 1 pair: CPU faster by | 1M pairs: GPU faster by, end to end | resident | kernel only |
|---|---|---|---|---|---|---|---|---|
| binary | 255 | 7 | 65,536 | 4,096 | 21×¹ | 7.6× | 31× | 58× |
| random | 255 | 14 | 16,384 | 4,096 | 55× | 7.2× | 18× | 31× |
| binary | 4,095 | 11 | 16,384 | 4,096 | 54× | 5.0× | 21× | 39× |
| random | 4,095 | 64 | 16,384 | 4,096 | 46× | 5.2× | 8.3× | 10× |
| binary | 16,383 | 13 | 16,384 | 4,096 | 55× | 5.6× | 21× | 37× |
| random | 16,383 | 64 | 16,384 | 4,096 | 49× | 2.6× | 3.4× | 4× |

¹ The Python walk's one-pair time on this first tree was 0.025 ms; on the
other five it was 0.008–0.010 ms. With 0.009 ms it would be about 50×, as
for the others.

**At 1,048,576 pairs** (ms per call):

| tree | nodes | best CPU (JAX) | CPU PyTorch list | best GPU, end to end | best GPU, resident | best GPU kernel |
|---|---|---|---|---|---|---|
| binary | 255 | 56.4 | 375 | 7.4 (ancestry) | 1.84 (ancestry) | 0.98 (ancestry) |
| random | 255 | 53.9 | 205 | 7.5 (builder) | 2.94 (ancestry) | 1.73 (ancestry) |
| binary | 4,095 | 54.2 | 314 | 10.9 (builder) | 2.58 (ancestry) | 1.41 (ancestry) |
| random | 4,095 | 56.3 | 356 | 10.9 (builder) | 6.77 (builder) | 5.57 (builder) |
| binary | 16,383 | 60.2 | 225 | 10.7 (ancestry) | 2.87 (ancestry) | 1.63 (ancestry) |
| random | 16,383 | 56.6 | 233 | 21.4 (PyTorch list) | 16.7 (ancestry) | 14.9 (ancestry) |

The baseline matters. Against the CPU PyTorch list version the GPU would
look 11–51× faster end to end at 1M pairs (14–204× resident). JAX on the
CPU is about 4–7× faster than that list version, which brings the
end-to-end lead down to 2.6–7.6×.

## Why the CPU wins small batches: the GPU's costs

- **Per call:** about 0.05 ms for the kernel launch alone, about 0.29 ms for
  a whole call of the op on IDs already on the GPU (ID conversion, output
  allocation, launch), and about 0.44 ms with the copies to and from the
  host. The PyTorch list version on the GPU costs about 0.6 ms (resident)
  and 0.8 ms (end to end), because it runs several kernels. The Python walk
  does one pair in about 0.009 ms, and PyTorch or JAX on the CPU in about
  0.15–0.17 ms.
- **Host transfers:** the IDs go in as int64 (16 MB for 1M pairs) and
  `dist` and `bad` come back (8 MB). That's about 4 ms per call at 1M pairs
  for the builder and list versions. For the ancestry version the end-to-end
  minus resident difference was noisier (6–20 ms), which we haven't
  explained yet.
- **One-time costs per tree:** building the op takes 7–46 ms for the
  builder lowering and 250–2,300 ms for the ancestry lowering, which runs
  `swipl` to export its circuit (longest on the deep 16,383-node tree). The
  first call loads the module and uploads the tables: 2–64 ms. The first
  GPU op in a process also pays CUDA and library start-up, here about
  0.3–0.5 s.
- **Memory:** the tables live on the GPU (up to about 1.1M floats, ~4 MB,
  here), plus the batch's inputs and outputs.

So the GPU pays off when calls are large, or when many calls share a
process and the data stays on the GPU.

## Deep or uneven trees gain less

The random trees at 4,095 and 16,383 nodes reach the depth bound of 64. A
pair there can need up to 65 path entries, against at most 14 on the
16,383-node binary tree. The ancestry layout pads rows only to the tree's
real depth, so on deep trees it has no padding to save. At 16,383 nodes the
GPU's lead at 1M pairs falls from 5.6× (binary) to 2.6× (random) end to
end, and from 37× to 4× kernel only. On the 4,095-node random tree the
ancestry kernel is also slower than the builder (12.7 vs 5.6 ms kernel only at 1M
pairs), for reasons not yet investigated. Real trees that are deep and uneven should
expect results nearer the random rows than the binary ones.

## Caveats

- Neither side is tuned. The CPU numbers use 4 PyTorch threads under WSL2,
  and the Python walk is plain Python. A compiled walk would move the
  crossover, mostly for small and middle batches. The GPU side is a
  consumer card (GTX 1660 SUPER), with pageable host memory for the copies.
- The JAX integer arm here runs on the **CPU**. In the earlier GPU timing
  table on #4498 (`compare_versions.py`, measured at `17d7cdb79`), `jax_int`
  ran on the GPU and its times included host-device copies on every call, so
  they were not kernel-only. The numbers in this document were all measured
  at `bdf728e1a`.
