# One size budget across several GPU predicates

**Status:** design, Dec 25 2026, with dot's review of the first draft
folded in and marked **[dot]**. Slices 1 and 2 of §7 are built (#4613,
#4616; PTX_PREDICATE_BODIES.md §12), the cap is not. The CPU probe behind the numbers is
[`benchmarks/ptx_shared_budget/cpu_probe.py`](../../benchmarks/ptx_shared_budget/cpu_probe.py).

**The ask [John]** (Dec 24): a predicate should have a maximum size, "because
you might want to do more than one thing at once inside a gpu"; "some kind of
optimization process would be better" given the space constraints; and "there
is a cost to looping, so one pass is better if space is available".

Each claim is marked:

- **[measured]**: a recorded run, on the GTX 1660 SUPER unless it says CPU.
- **[documented]**: NVIDIA's documentation, listed at the end.
- **[derived]**: arithmetic on measured or documented numbers.
- **[conjecture]**: my reasoning, not tested.

## 1. Recommendation

1. **Don't divide GPU space between separate kernels.** They take turns, and
   the one that is running has every register and warp slot to itself. Looping
   one predicate leaves no extra room for the next.
2. **Share repeated work first [dot].** Two predicates that need the same
   distance should launch it once. That removes work instead of moving it.
3. **Then give a group of predicates one cap on total ops, as a limit on code
   size.** Code size, and the first-call compile that goes with it, does add
   up across kernels. Every member keeps its single pass, where its own
   limit allows one, while the total fits.
   When it doesn't, loop the members that lose the least by it.
4. **No optimizer is needed.** Each member has a few forms to choose from, so
   trying every combination is cheap for a group of a few predicates. Without
   a cap there is nothing to share: each predicate decides alone.
5. **Leave overlapping kernels out until one GPU check says they help** (§8).

## 2. What "at once" means on this card

There are three ways to do more than one thing on a GPU, and they share
different things.

| | In turn (today) | Overlapping | Merged into one kernel |
|---|---|---|---|
| How | Launches queued on one stream | Launches on two streams, one process | One body computes both answers |
| Shared at the same moment | Device memory only | Registers and warp slots | Registers, and the warp's slowest row |
| Adds up over the group | Compile time, tables, code | The same | Ops, trips and live values, in one kernel |
| Does an op budget describe it? | Yes, as code size | No | Partly |

**In PyTorch it is the first.** `RowPredicateOp` queues each prior launch and
its own launch on the current stream, and a stream runs its operations in
order **[documented]**. **In JAX I can say less [dot].** The kernel runs on
whatever stream XLA passes to the FFI call. Launches that depend on each other
are ordered, but XLA may schedule independent work differently, and only a
profile would show it.

Taking turns doesn't free memory: weights, tables, code and buffers all stay
allocated **[dot]**.

**Overlap is allowed, not promised.** Two streams of one process may overlap
if the hardware has room; two processes only take time slices unless MPS runs
**[documented]**. A study of NVIDIA scheduling found that a later kernel's
blocks are placed only once the earlier kernel has none left to place, though
two kernels can then share an SM. On NVIDIA's forum a moderator says overlap
needs conditions "not typical of efficient CUDA kernel launches", and that
aiming for it is mostly misguided.

**One large batch already fills the card.** An SM holds 65,536 registers
and at most 32 warps of 32 threads **[documented]**, and this card has 22 SMs
(1,408 cores at 64 each). So it holds 22,528 rows at once at up to 64
registers per row, and fewer above that:

| Kernel (one thread per row) | Ops | Registers per row | Spill bytes | Rows on the card at once |
|---|---:|---:|---:|---:|
| Walk, single pass (`-O1`) | 5,740 | 255 | 2,680 | 5,632 |
| Walk, loop, `max_ops(2000)` | 1,793 | 255 | 772 | 5,632 |
| Walk, loop, `max_ops(1000)` | 920 | 255 | 72 | 5,632 |
| Walk, loop, 4 levels a trip | 532 | 189 | 0 | 5,632 |
| Walk, loop, 2 levels a trip | 338 | 135 | 0 | 8,448 |
| Walk, loop, 1 level a trip | 241 | 106 | 0 | 11,264 |
| `findall`, 175 slots, list of 175 | 1,235 | 28 | 0 | 22,528 |
| `tree_distance/3`, the launch before `near/4` | 344 | 113 | 0 | 11,264 |
| `near/4` after that launch | 11 | 24 | 0 | 22,528 |

Registers and spills are **[measured]** on CPU with `ptxas` 12.9 for `sm_75`,
at `-O3` unless marked, and `-O1` above 2,000 ops, as the op does. The last
column is **[derived]** for our blocks of 128 threads, assuming registers are
handed out 8 at a time. Spill bytes are what the assembler reports, not
measured memory traffic **[dot]**. The driver's own JIT may allocate
differently; §8 reads its numbers.

Three things follow:

- **Ops don't predict registers.** 1,235 ops of `findall` need 28; 241 ops of
  the walk need 106. An op budget can't stand in for room on the card.
- **Looping the walk to 1,793 or 920 ops frees no room.** Both still use 255
  registers, and a 20,000-row batch fills the card about 3.6 times over.
- **Two walks can overlap only in small batches or at the tail of one.** At
  255 registers, two blocks take every register of an SM, so nothing else
  fits beside them **[derived]**.

Limiting registers per row at compile time would make room, at a price: held
to 128 the 920-op walk spills 776 bytes per row, and held to 64 it spills
1,864, against 72 **[measured, CPU]**. A kernel that uses much local memory is
also less likely to overlap with another **[documented]**.

## 3. Why merging is not the default

Putting two predicates in one kernel saves a launch. Here is what it costs
for the depth-64 walk **[measured, CPU]**:

| Body | Single pass, ops | At `max_ops(1000)` | At 8 levels a trip |
|---|---:|---:|---:|
| One walk | 5,740 | 920 ops, up to 25 trips | 920 ops, up to 25 trips |
| Two unrelated walks | 11,479 | 867 ops, up to 127 trips | 1,837 ops, up to 49 trips |
| One walk, called twice | 11,480 | 869 ops, up to 127 trips | 1,839 ops, up to 49 trips |
| One walk, called once, used twice | 5,748 | 928 ops, up to 25 trips | 928 ops, up to 25 trips |

- **Merging under the same cap makes looping worse.** Six recursions share the
  body instead of three, so each trip covers fewer levels and the worst row
  needs five times the trips. Two separate kernels would have 25 each.
- **The compiler doesn't notice that two calls are the same.** Sharing has to
  come from the program, as in the last row, or from the group (§6).
- **One failure would spread.** A row whose first goal fails has no second
  answer, so a merged kernel would also need a status for each predicate.

Merging can still pay for small bodies on the same rows, where the launch is
most of the cost **[conjecture]**. Write that as one predicate; it works now.

## 4. What does add up: code size and compile time

Cold first call, driver cache off **[measured]**, from
[PTX_PREDICATE_BODIES.md](PTX_PREDICATE_BODIES.md) §9.3 and §11.9:

| Walk kernel | Ops | Cold first call | Warmed, 20,000 rows |
|---|---:|---:|---:|
| Single pass (JIT level 1) | 5,740 | 6.85 s | 2.23 ms |
| Loop, `max_ops(2000)` (default JIT) | 1,793 | 1.19 s | 3.28 ms |
| Loop, `max_ops(1000)` (default JIT) | 920 | 0.54 s | 3.32 ms |

The cold times come from two separate runs, and each includes the first
launch.

**One pass is faster warmed, but it has to earn back its compile.** Against
the 920-op loop it saves 1.09 ms a batch and costs 6.3 s more up front, so on
this workload it pays after about 5,800 batches of 20,000 rows **[derived]**.
The driver keeps compiled kernels on disk (1 GiB by default) until it is
upgraded **[documented]**, so those batches count over the life of the cache,
not one process.

That is one predicate, one batch size and one card. It is not a general
threshold **[dot]**: cache eviction, loading the module in each new process,
the batch size and a changed table size all move it. A changed table size
changes the PTX and compiles again; changed facts of the same size don't
**[measured, CPU]**.

**The cap counts ops, not seconds [dot].** Ops are reproducible. Seconds are
not: at the default JIT level 3,345 ops took 20.58 s and 1,793 took 1.19 s. At
a fixed level 1 the three timed loop bodies and the single pass took 0.9 to
1.6 ms per op **[derived]**, so there the total is a rough guide to cold start.

## 5. Choosing which members loop

**Without a cap the choice separates.** Total time is a sum over members of
compile time plus rows times time per row. No member's choice changes
another's, so a joint optimizer has nothing to do.

**With a cap** the question is which members to loop. That needs an estimate
of what looping costs each one, in this order:

1. **A measured warm time** for that form, given in the group's options.
2. **A placeholder:** `rows × single-pass ops`. The walk's loops at 920 and
   1,793 ops took 1.5 times its single pass, and this assumes the same ratio
   everywhere. One recursion is too little to rank mixed predicates by
   **[dot]**, so the export labels it `estimated`, apart from the ops, which
   are exact.

The two are never mixed **[dot]**: milliseconds and `rows × ops` can't be
added. Measured times are used only if every form being compared has one, for
the same workload shape and scaled by the calls expected. If any is missing,
the whole comparison uses the placeholder and is labelled `estimated`.

I compared rules on 1,500 made-up groups per column, two forms per member,
against trying every combination. The figure is extra loss under the
placeholder, as a share of looping everything **[measured, CPU, synthetic]**:

| Rule | 3 members, same rows | 8 members, same rows | 3 members, rows vary 1,000-fold | 8 members, rows vary 1,000-fold |
|---|---:|---:|---:|---:|
| Equal shares of the cap | 25% | 36% | 34% | 54% |
| Loop the largest first | 12% | 11% | 19% | 25% |
| Least loss per op freed, then undo what turned out not needed | 5% | 4% | 1% | 1% |

Equal shares also found no answer in 2 to 4% of the groups, which its figures
leave out.

- **Splitting the cap evenly is the wrong rule.** It loops small predicates
  while room goes unused.
- **The good simple rule is close, and trying everything is simpler still:**
  12 members with two forms are 4,096 sums.
- The error in the loss estimate is likely larger than the gap between the
  last rule and the best **[conjecture]**. A solver would add nothing.

## 6. The design

### What someone writes

```prolog
:- ptx_group(ancestry,
       [walk_distance/3, near/4, kids/2],
       [ max_ops(4000),                          % total over the group
         expected_rows(walk_distance/3, 1000000) ]).   % optional weight
```

Nothing changes in the predicates or their clauses. A predicate outside a
group behaves as it does today.

Slice 2 names members as goals instead, `[near(a, b, k, _), ...]`, because
sharing a launch needs to know which columns are the same, and it refuses
`max_ops` and `expected_rows` until the cap exists (PTX_PREDICATE_BODIES.md
§12.1).

A limit for one predicate already works in its declaration, checked here:

```prolog
:- ptx_predicate(walk_distance/3,
       [methods([lowered(rows, [loop(max_ops(2000))]), host(swi)])]).
```

A member keeps that as its own ceiling inside the group. **Watch the
spelling:** `lowered(rows, [max_ops(2000)])` was accepted and ignored, and
the walk came out at 5,740 ops, as with any unknown option there. Since #4613
it is an error.

### What the planner does

1. **Lower every member alone**, in the form it would have outside the group:
   its fixed schedule if it declares one, otherwise its single pass, or the
   body that fits its own ceiling. If the total is within `max_ops`, stop, so
   one pass stays wherever it is allowed **[John]**. The group never overrides
   a member's own limit **[dot]**.
2. **Otherwise list each member's other forms [dot]:** the body under its own
   ceiling if it declares one, the body under `loop(max_ops(1000))`, and its
   smallest legal body (`levels_per_pass(1)`). Drop repeats, and any form that
   is larger than another and measured no faster.
3. **Try every combination without the smallest bodies.** Of those that fit,
   take the least loss. Ties go to fewer looped members, then to fewer trips,
   then to declared order.
4. **Allow the smallest bodies only if nothing fits.** The placeholder rates
   every loop of a member the same, so it would always pick the smallest, and
   I found no GPU timing of one: the walk's takes up to 193 trips. Once a member's smallest
   body has a measured time, it joins step 3 like any other form **[dot]**.
5. **Refuse, saying what was tried:** `group_too_large(max_ops(N),
   smallest_offered(S))` is the smallest total among the forms offered, not a
   proof that no smaller program exists **[dot]**. A group with more than
   100,000 combinations is refused before the search.

A member with a fixed schedule (`passes(P)`, `levels_per_pass(L)`) has only
that form.

**The total counts every compiled kernel, once each [dot].** That includes the
prior launches a member needs, and theirs. §9.1's limit leaves priors out
because it sizes one kernel; a group cap that did so would miss most of
`near/4`, which is 11 ops after a 344-op `tree_distance/3`. Two members that
compile the same kernel pay for it once.

The export records the cap, the total, each member's form with its ops and
its loss (measured or estimated), and the forms it gave up, so a surprising
choice can be read rather than guessed.

### What runs

Members stay separate kernels on the caller's stream, each with its own
outputs and status. The group object adds:

- **`preload()`**, which compiles every member up front, so the cold cost
  comes at a chosen moment.
- **One compiled kernel and one table copy** where two members have the same
  ones. Every op loads its own today.
- **One launch of a shared prior.** `near/4` and `weighted_distance/4` each
  launch `tree_distance/3` for themselves today.

The first two only save code and memory. The third saves work, and needs more
care **[dot]**. One launch may serve two members only if they give it the same
input rows, argument mapping, table contents, options and meaning of each
status. Each member still applies its own order of failures, so one member's
bad row can't change the other's answer. Results are reused within one call,
never kept for the next.

Sharing can matter more than any split. The bounded grammar work got 55,034
ops down to 465 by sharing repeated parts
([BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md](BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md)
§2.1). A recursive helper written as clauses can't be a prior launch yet, only
a named one, so sharing the walk itself needs that proposal's staged
relations.

### What it leaves out

- A register budget, and launches on two streams, until §8's check.
- Automatic merging (§3).
- Compile time in seconds as the unit. It varies with the driver, the JIT
  level and the machine; ops are reproducible.
- Memory planning. The largest single kernel here is under 1 MB of code.

## 7. Slices, each its own PR

The order is dot's, and I agree with it.

1. **Done (#4613). Refuse unknown options** in `lowered(rows, Opts)`, and correct §9.1's
   spelling.
2. **Done (#4616). Shared prior launch:** the group object without a cap. CPU tests, each
   against the members run alone **[dot]**: two consumers with the same rows,
   and with different rows; a prior that fails late; a missing and an invalid
   row; and tables changed between calls. Then a parity check on the GPU.
3. **The cap:** the planner and the export. CPU tests: the choice against
   every combination; a group that fits leaves every member as it was alone; a
   member's own ceiling kept; no mixing of measured and estimated loss; a
   prior's ops counted once; each refusal; each member's answers unchanged.

## 8. The GPU check on overlapping

**Question:** do two of our kernels finish sooner on two streams than one
after the other? If not, a budget for room on the card has nothing to manage.
Slices 1 to 3 don't wait for this **[dot]**.

It would run on John's PC, with John's approval. **Not started.**

1. Load the 920-op walk loop and the 175-slot `findall`. Read their registers
   and local memory from the driver (`CU_FUNC_ATTRIBUTE_NUM_REGS`,
   `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`) and the blocks that fit
   (`cuOccupancyMaxActiveBlocksPerMultiprocessor` at 128 threads). That needs
   no launch and checks §2's table.
2. For walk with walk, walk with `findall` and `findall` with `findall`, at
   1,024, 4,096, 20,000 and 262,144 rows, run both on one stream and then on
   two. Both streams wait on one start event, and a third joins their end
   events for the timing. The host never waits between launches **[dot]**.
3. **Controls [dot]:** kernels compiled and buffers allocated beforehand,
   separate output buffers, the same inputs every time, raised clocks, a
   rotated order, and nothing else on the GPU, Windows included. Record the
   driver, JIT options, temperature and clocks. Report paired device and wall
   times with their spread, and a timeline showing real overlap if WSL2's
   tools give one. Check outputs and statuses outside the timed part.

**Decided in advance:** two streams must be at least 10% faster for some pair
at 20,000 rows or more, in each of three repeated runs, to justify designing a
register budget. A gain only at 1,024 or 4,096 rows is worth a note on small
batches. Otherwise overlap is dropped. I expect no gain at 20,000 rows and up,
and a possible one below about 2,800 rows, where a walk leaves half the card
free **[conjecture]**.

**In the same session**, time the walk loop at 1, 2 and 4 levels a trip (241,
338 and 532 ops). They need fewer registers, so more rows fit at once, but
take more trips. Those times would replace §6 step 4's caution with a number.

## 9. John's choices

1. **What to build:** all three slices, or the first two and no cap until a
   real group is too big? I suggest the first two. I know of no group
   today that needs the cap.
2. **Run §8's check on the PC?** It decides whether overlapping kernels are
   worth designing for. Nothing else waits on it.

## Sources

- [CUDA Programming Guide, asynchronous execution](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html):
  streams are in order; overlap depends on available hardware.
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/),
  concurrent kernel execution: contexts, MPS, and local memory.
- [Turing Tuning Guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html.md):
  registers, warps and blocks per SM.
- [CUDA environment variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)
  and [JIT caching](https://developer.nvidia.com/blog/cuda-pro-tip-understand-fat-binaries-jit-caching/):
  the compute cache, its size, and driver upgrades.
- [Driver API, execution control](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html):
  the function attributes in §8, and [occupancy](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__OCCUPANCY.html).
- [Characterizing Concurrency Mechanisms for NVIDIA GPUs](https://ar5iv.labs.arxiv.org/html/2110.00459):
  how blocks from two streams are placed.
- [NVIDIA forum, concurrent kernel launches](https://forums.developer.nvidia.com/t/deep-dive-in-concurrent-kernel-launches/70090):
  the moderator's view.
