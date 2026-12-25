# One size budget across several GPU predicates

**Status:** design for review (dot), Dec 25 2026. Nothing here is built. The
CPU probe behind the numbers is
[`benchmarks/ptx_shared_budget/cpu_probe.py`](../../benchmarks/ptx_shared_budget/cpu_probe.py).

**The ask [John]** (Dec 24): a predicate should have a maximum size, "because
you might want to do more than one thing at once inside a gpu"; "some kind of
optimization process would be better" given the space constraints; and "there
is a cost to looping, so one pass is better if space is available".

Each claim is marked:

- **[measured]**: a recorded run, on the GTX 1660 SUPER unless it says CPU.
- **[documented]**: NVIDIA's or XLA's documentation, listed at the end.
- **[derived]**: arithmetic on measured or documented numbers.
- **[conjecture]**: my reasoning, not tested.

## 1. Recommendation

1. **Don't divide GPU space between separate kernels.** They take turns on
   the card, and each has all of it while it runs. Looping one predicate
   leaves no extra room for the next.
2. **Give a group of predicates one cap on total ops, as a limit on
   first-call compile time.** That is the cost that does add up across
   kernels. Every member keeps its single pass while the total fits. When it
   doesn't, loop the members that lose the least by it.
3. **No optimizer is needed.** Each recursive predicate has two forms worth
   choosing between, so trying every combination covers a dozen members.
   Without a cap there is nothing to share: each predicate decides alone.
4. **Share repeated work before splitting the budget.** One walk used twice
   costs half of two walks, with nothing lost at run time.
5. **Leave overlapping kernels out until one GPU check says they help** (§8).

## 2. What "at once" means on this card

There are three ways to do more than one thing on a GPU, and they share
different things.

| | In turn (today) | Overlapping | Merged into one kernel |
|---|---|---|---|
| How | Launches queued on one stream | Launches on two streams, one process | One body computes both answers |
| Shared at the same moment | Nothing but device memory | Registers and warp slots | Registers, and the warp's slowest row |
| Adds up over the group | Compile time, tables, code | The same | Ops, trips and live values, in one kernel |
| Does an op budget describe it? | Yes, as compile time | No | Partly |

**Today it is the first.** `RowPredicateOp` queues each prior launch and its
own launch on PyTorch's current stream, and a stream runs its operations in
order **[documented]**. In JAX, XLA lowers a program to a linear sequence of
launches **[documented]**; I found nothing in its documentation that promises
two compute kernels overlapping on one GPU.

**Overlap is allowed, not promised.** Two streams of one process may overlap
if the hardware has room; two processes only take time slices unless MPS runs
**[documented]**. A study of NVIDIA scheduling found that a later kernel's
blocks are placed only once the earlier kernel has none left to place, though
two kernels can then share an SM. On NVIDIA's forum a moderator says overlap
needs conditions "not typical of efficient CUDA kernel launches", and that
aiming for it is mostly misguided.

**One of our launches usually fills the card.** An SM holds 65,536 registers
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
| `near/4` after its prior launch | 11 | 24 | 0 | 22,528 |

Registers and spills are **[measured]** on CPU with `ptxas` 12.9 for `sm_75`,
at `-O3` unless marked, and `-O1` above 2,000 ops, as the op does. The last
column is **[derived]**, assuming registers are handed out 8 at a time. The
driver's own JIT may allocate differently; §8 reads its numbers.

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

## 4. What does add up: compile time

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
the 920-op loop it saves 1.09 ms a batch and costs 6.3 s more up front, so it
pays after about 5,800 batches of 20,000 rows, or **roughly 100 million rows**
**[derived]**. The driver keeps compiled kernels on disk (1 GiB by default)
until it is upgraded **[documented]**, so those rows count over the life of
the cache, not one process. A changed table size changes the PTX and compiles
again; changed facts of the same size don't **[measured, CPU]**.

At a fixed JIT level 1 the three timed loop bodies and the single pass took
0.9 to 1.6 ms per op cold **[derived]**. So total ops is a fair stand-in for the
group's total cold start, within a factor of two. At the default JIT level it
is not: 3,345 ops took 20.58 s and 1,793 took 1.19 s.

**Break-even barely depends on size [conjecture].** If compile time and warmed
time both grow with ops, ops cancel, and 100 million rows is the threshold for
any looped recursion on this card. That rests on one predicate.

## 5. Choosing which members loop

**Without a cap the choice separates.** Total time is a sum over members of
compile time plus rows times time per row. No member's choice changes
another's, so each picks its own cheaper form and a joint optimizer has
nothing to do.

**With a cap** the question is which members to loop. Take the loss of
looping a member as `rows × single-pass ops`: the measured walk loops at 1.5
times its single pass, and I assume the same ratio elsewhere
**[conjecture]**, so the constant drops out. No time constants are needed.

I compared rules on 1,500 made-up groups per row, against trying every
combination. The figure is extra loss, as a share of looping everything
**[measured, CPU, synthetic]**:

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
  12 members are 4,096 sums. So the planner tries every combination, up to 12
  loopable members, and refuses a larger group with a clear error.
- The error in the loss estimate is likely larger than the gap between the
  last rule and the best **[conjecture]**. A solver would add nothing.

## 6. The design

### What someone writes

```prolog
:- ptx_group(ancestry,
       [walk_distance/3, near/4, kids/2],
       [ max_ops(4000),                       % total over the group
         expected_rows(walk_distance/3, 5.0e8) ]).   % optional
```

Nothing changes in the predicates or their clauses. A predicate outside a
group behaves as it does today.

A limit for one predicate already works in its declaration, checked here:

```prolog
:- ptx_predicate(walk_distance/3,
       [methods([lowered(rows, [loop(max_ops(2000))]), host(swi)])]).
```

A member keeps that as its own ceiling inside the group. **Watch the
spelling:** `lowered(rows, [max_ops(2000)])`, which PTX_PREDICATE_BODIES.md
§9.1 shows, is accepted and ignored, and the walk comes out at 5,740 ops. So
is any unknown option there. Refusing unknown options is a small fix of its
own and should land first.

### What the planner does

1. Lower every member alone. If the total is within `max_ops`, stop: every
   member keeps its single pass **[John]**.
2. Otherwise lower the looped form of each member that has one, with
   `loop(max_ops(1000))`. At 920 ops the walk ran as fast as at 1,793 (3.32
   against 3.28 ms) and compiled in half the time, so one small form is
   enough. A member with no body that small has no looped form.
3. Of the combinations that fit, take the least total loss (§5). Break ties
   by fewer looped members, then by declared order. `expected_rows` defaults
   to the same for every member.
4. If none fits, refuse: `group_too_large(max_ops(N), smallest_total(S))`.

A member with a fixed schedule (`passes(P)`, `levels_per_pass(L)`) keeps it,
and its ops count. Named prior launches don't count, as in §9.1 there.

The export records the cap, the total, each member's form and ops, and the
form it gave up, so a surprising choice can be read rather than guessed.

### What runs

Members stay separate kernels, launched in turn on the caller's stream, each
with its own status, so answers can't change. The group object adds:

- **`preload()`**, which compiles every member up front, so the cold cost
  comes at a chosen moment.
- **One copy of each table.** Every op uploads its own today.
- **One launch of a shared prior.** `near/4` and `weighted_distance/4` each
  launch `tree_distance/3` for themselves. On the same rows the group can
  launch it once and give both the answer.

The last one matters most. With the walk as the shared step, two consumers
cost 5,740 ops plus about 11 each instead of 11,486. The bounded grammar work
saw the same on a larger scale: 55,034 ops written out, 465 shared
([BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md](BOUNDED_GRAMMAR_RELATIONS_PROPOSAL.md)
§2.1). A recursive helper written as clauses can't be a prior launch yet, only
a named one, so sharing the walk itself needs that proposal's staged
relations.

### What it leaves out

- A register budget, and launches on two streams, until §8's check.
- Automatic merging (§3).
- Compile time in seconds as the unit. It varies with the driver, the JIT
  level and the machine; ops are reproducible.
- Memory planning. The largest of these kernels is under 1 MB of code, and
  the tables are small beside 6 GB.

## 7. Slices, each its own PR

1. **Refuse unknown options** in `lowered(rows, Opts)`, and correct §9.1's
   spelling.
2. **Group and cap:** `ptx_group/3`, the planner and the export, in Prolog.
   CPU tests: the choice against every combination; a group that fits is all
   single passes; each refusal; each member's answers unchanged.
3. **Group object:** preload, one copy of each table, one launch of a shared
   prior. CPU tests for equal answers, then a parity check on the GPU.

Slice 3 doesn't need slice 2, and it is the one that removes work. If only one
gets built, I would pick slice 3's shared launch.

## 8. The GPU check that settles the main question

**Question:** do two of our kernels finish sooner on two streams than one
after the other? If not, a budget for room on the card has nothing to manage.

It would run on John's PC, with John's approval. **Not started.**

1. Load the 920-op walk loop and the 175-slot `findall`, and read
   `CU_FUNC_ATTRIBUTE_NUM_REGS` and `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` from
   the driver. No launch is needed, and this checks §2's table.
2. For walk with walk, walk with `findall` and `findall` with `findall`, at
   1,024, 4,096, 20,000 and 262,144 rows, time both launches on one stream
   and then on two, from the first start to the last finish.
3. Raise the clocks first, rotate the order, take medians of 7 rounds, and
   compare the outputs outside the timed part, as in §11.9 there.

**Decided in advance:** two streams must be at least 10% faster for some pair
at 20,000 rows or more to justify designing a register budget. A gain only at
1,024 or 4,096 rows is worth a note on small batches. Otherwise overlap is
dropped. I expect no gain at 20,000 rows and up, and a possible one below
about 2,800 rows, where a walk leaves half the card free **[conjecture]**.

**In the same session**, time the walk loop at 1, 2 and 4 levels a trip (241,
338 and 532 ops). They need fewer registers, so more rows fit at once, but
take more trips. If one keeps up with the 920-op body, it replaces
`max_ops(1000)` as the small form, and most caps would stop mattering.

## 9. John's choices

1. **Is a cap on cold start worth having,** or is sharing repeated work
   (slice 3) enough for now?
2. **When no row count is given, keep one pass first?** The design does, as
   John asked. The other way loops first and unrolls only above about 100
   million expected rows, which starts faster and takes about 1.5 times as long
   per batch until then.
3. **Run §8's check on the PC?**

## 10. Questions for dot

1. Is "in turn" the right reading of today's paths, including the JAX FFI one?
2. Is `rows × single-pass ops` a fair loss when only one recursion is timed?
3. Is one small form per member enough, or should the planner offer more?
4. Is the 10% line in §8 the right one, and does anything else there need
   controlling under WSL2?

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
  the function attributes in §8.
- [XLA, from HLO to thunks](https://openxla.org/xla/hlo_to_thunks): the linear
  sequence of launches.
- [Characterizing Concurrency Mechanisms for NVIDIA GPUs](https://ar5iv.labs.arxiv.org/html/2110.00459):
  how blocks from two streams are placed.
- [NVIDIA forum, concurrent kernel launches](https://forums.developer.nvidia.com/t/deep-dive-in-concurrent-kernel-launches/70090):
  the moderator's view.
