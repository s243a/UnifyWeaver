# Categories grouped by how many parents they have

**Same answers, and tables a third to a seventh of the size. Timed once on a GPU: the padding pays, a kernel for each
group mostly doesn't.** With `padding` alone, a single kernel was up to 5.6 times faster from host to host, with no material
slowdown seen at 262,144 rows. With kernels for the groups too, most calls got slower. So **for these programs on this card, try `padding` first, and add `widths`
only where a timing asks for it**, or where the compiler refuses the full width. That advice was read off the run afterwards. It is no general rule, and the
compiler's default hasn't changed. [The GPU run](#the-gpu-run) has the numbers.

Each group of categories can have its own padding in the tables, and its own kernel. The design is
[PTX_STEPPED_PADDING_DESIGN.md](../../docs/proposals/PTX_STEPPED_PADDING_DESIGN.md), and the groups are Prolog
directives: [groups_wide_simplewiki.pl](groups_wide_simplewiki.pl) and [groups_wide_enwiki.pl](groups_wide_enwiki.pl).
`neighbours.pl` itself didn't change.

```prolog
:- ptx_table(broader/4, [max_answers(27), ids([2]), padding([3, 7, 10])]).   % the tables

:- ptx_predicate(related/3, [methods([                                       % the kernels
       lowered(rows, [widths([broader/4-3])]),
       lowered(rows, [widths([broader/4-7])]),
       lowered(rows, [widths([broader/4-10])]),
       lowered(rows)])]).
```

Everything up to the GPU run is measured on a processor, in the cloud, unless it says expected.

## Answers

Every category, or a pair for each, and the rows picked for their edges: 52,203 questions for Simple English and 72,059 for
English over the five predicates. The batch simulator runs the kernels' own instructions. **No answer differs** from SWI-Prolog's
or the Python reference's, in any build. Each kernel was also run alone on every row: it is right, or ends
`incomplete` exactly where a category it looks up has more parents than its width.

## Sizes

`one` is a kernel and a padding for all, as before; `groups` has both new parts.

| | cells, one | cells, groups | ops, one | ops by kernel, groups | ops of the average row |
|---|---:|---:|---:|---|---:|
| **Simple English** | | | | 3 / 7 / 10 / all | |
| `closest/3` | 1,122,768 | 180,776 | 1,015 | 135 / 287 / 402 / 1,032 | 181 |
| `closest_agg/3` | 1,122,768 | 180,776 | 1,630 | 214 / 466 / 658 / 1,681 | 290 |
| `related/3` | 1,122,768 | 180,776 | 3,367 | 119 / 351 / 611 / 3,401 | 230 |
| `near/4` | 1,788,112 | 271,136 | 1,647 | 660 / 832 / 962 / 1,677 | 712 |
| `near3/8` | refused | 271,000 | refused | 5,183 / 11,531 / 19,014 / SWI-Prolog | 10,121 |
| **English** | | | | 2 / 4 / all | |
| `closest/3` | 517,248 | 159,440 | 349 | 98 / 176 / 362 | 120 |
| `closest_agg/3` | 517,248 | 159,440 | 550 | 154 / 286 / 589 | 191 |
| `related/3` | 517,248 | 159,440 | 487 | 83 / 171 / 513 | 135 |
| `near/4` | 1,436,800 | 257,198 | 891 | 618 / 706 / 917 | 643 |
| `near3/8` | 1,436,800 | 257,198 | 15,689 | 4,270 / 6,488 / 16,144 | 10,104 |

The average row is of `run.py`'s batch of 262,144, and each kernel it goes through counts.

- **The two parts are separate.** Padding alone makes the tables this small, and the kernel 1 to 7% longer. Widths alone make
  the kernels this short, and the tables a little bigger.
- **One table serves every kernel**, so the groups share one upload.
- **`near3/8` on Simple English is new.** The compiler refused it before. Its last rows, those of the two widest categories, are
  SWI-Prolog's: 7 of 10,433.

## Costs

| `one` to `groups` | kernels | PTX instructions, all kernels | lowering, s | `ptxas`, s |
|---|---:|---:|---:|---:|
| Simple English `related/3` | 1 to 4 | 19,610 to 27,521 | 3.0 to 3.8 | 0.58 to 0.76 |
| Simple English `near3/8` | none to 3 | none to 230,946 | none to 16.7 | none to 12.3 |
| English `related/3` | 1 to 3 | 3,410 to 5,644 | 1.9 to 2.8 | 0.07 to 0.13 |
| English `near3/8` | 1 to 3 | 99,318 to 177,645 | 5.4 to 16.4 | 4.7 to 10.2 |

So the code as a whole grows, by 1.4 to 2.5 times, though each row runs less of it. One run of each, so small
differences mean nothing. `ptxas` is the one on the cloud machine; John's driver compiles the PTX itself.

**Two categories of different groups** need no kernel of their own: the pair goes to the kernel of the wider one. Of the
262,144 pairs for Simple English, 148,061 go to 3, 104,818 to 7, 9,182 to 10 and 83 to the full width. A category found on the
way can't be sorted beforehand, so its row is tried and passed on. Only `near3/8` has those: for every 100 rows there are 56 more runs on English, and 24
on Simple English. That is why it gains least.

All rows: `width_groups.py report results/width_groups_sizes.jsonl results/width_groups_check.jsonl`.

## What a GPU run would settle

Ops are not time, so this is **expected**, written before any run. At 262,144 rows, end to end, against the times of
[GPU_TABLES.md](results/GPU_TABLES.md):

| | today, kernel / end to end, ms | expected of `groups`, end to end |
|---|---:|---|
| Simple English `related/3` | 6.2 / 8.8 | 1.5 times faster or more |
| Simple English `closest_agg/3` | 12.8 / 15.5 | 1.5 times faster or more |
| Simple English `closest/3`, `near/4` | 1.7 / 3.8 and 2.9 / 5.1 | within 1.3 times, either way |
| English, all but `near3/8` | 0.3 to 2.7 / 2.4 to 5.3 | the same or slower: little to gain, and the rows must be sorted |
| English `near3/8` | 24.5 / 28.7 | within 1.3 times, either way |
| Simple English `near3/8` | refused | about a second: SWI-Prolog starts and loads the facts for the last 150 rows (0.8 to 1.0 s on the cloud machine; see the stopped run below) |

At 16,384 rows I expect no gain anywhere, since every kernel takes under 2 ms and each launch has a fixed cost. Worth keeping as an option
if `related/3` or `closest_agg/3` on Simple English is 1.3 times faster or more, end to end at 262,144 rows. If neither is, the gain is
smaller tables only.

The run is `width_groups.py gpu --commit SHA --out FILE`, once to the end (the first try stopped, see below). Every build is timed from host to host by the same checked call, which answers every row. That reads
the statuses back, which the times in the table above don't, so the run's own `one` is what `groups` is compared with.

- It needs HEAD to be that commit with no changes, before and after, and a file that isn't there yet.
- All builds are made before the first timing. Only the two refusals above may happen. What every job has to show (builds, rows, hashes of the batches and the
  answers) is written down first.
- Each job checks every row in every build, and times nothing after a wrong one. It gives all trials, and lowering, PTX, table upload and JIT each apart.
- The first thing wrong or missing ends the run. `report` checks the whole receipt again, and says whether it's worth keeping for the default run only.
  No second try once a run has ended by itself, and no other workload after the times are seen.
- The time "on the card" is the wall time of the whole checked call with its inputs there, not the kernels' alone. The steps (sorting, each kernel,
  scattering, SWI-Prolog) are waited for one by one, to see where time goes, and don't add up to the call's time.
- `near3/8` on Simple English has nothing to be compared with: that it runs is the gain.

`--dry-run` goes through it on the simulator. It needs a GPU, and John's yes for his.

### The run that stopped

The run at `f97f573e6` on John's PC (2 January 2027) **stopped at the 900 s limit of its fifth job of ten**, Simple English `near3/8`. So it has no
result, by its own rule.

- **Why:** the host tier loaded all facts again for every row, about 0.14 s each. So the 150 host rows took about 22 s a call, and the job makes
  about 82 such calls. The expectation here ("most of a second") was wrong: it came from the dry run, not from a full batch.
- **The fix:** one batch now loads the facts once (`ptx_row_oracle_rows/6`): 0.8 to 1.0 s for the 150 rows, with the same answers. No other job has
  host rows, and no kernel, table, batch, limit, expectation or decision rule was changed.
- **The times of the four jobs that finished were not read** before the next run. They don't count, and nothing is added to them: the next run does all ten jobs
  again. That Claude session's word is all there is for "not read": the PC's own log held them.
- **One difference of the batch mode:** SWI-Prolog counts a module's first calls a little higher, now on the batch's first row only (142 inferences on
  `near/4`). So a row close to a custom `inference_limit` can end `incomplete` in one mode and not in the other. The default limit is 10,000,000.

## The GPU run

One whole default run at `4c252e540`, on 2 January 2027: 562 s, all ten jobs, **0 wrong in every build**. It is a single amendment that John allowed
and dot cleared, after the first run stopped for the reason above; nothing else was changed. GTX 1660 SUPER, driver 591.74, torch 2.13.0. 15 trials, median ms of
the checked call from host to host, at 262,144 rows. In brackets, how many times faster than `one`:

| | `one` | `padding` | `widths` | `groups` |
|---|---:|---:|---:|---:|
| Simple English `closest/3` | 3.80 | 3.75 (1.01) | 7.06 (0.54) | 7.01 (0.54) |
| Simple English `closest_agg/3` | 15.05 | **2.67 (5.64)** | 6.79 (2.22) | 6.97 (2.16) |
| Simple English `related/3` | 8.47 | 8.04 (1.05) | 7.27 (1.16) | 7.29 (1.16) |
| Simple English `near/4` | 4.81 | 4.14 (1.16) | 7.65 (0.63) | 7.07 (0.68) |
| Simple English `near3/8` | refused | refused | 883 | 879 |
| English `closest/3` | 2.25 | 2.26 (1.00) | 5.92 (0.38) | 5.91 (0.38) |
| English `closest_agg/3` | 3.46 | **2.31 (1.50)** | 5.90 (0.59) | 5.96 (0.58) |
| English `related/3` | 2.60 | 2.45 (1.06) | 6.45 (0.40) | 6.45 (0.40) |
| English `near/4` | 4.97 | **2.69 (1.85)** | 7.30 (0.68) | 6.14 (0.81) |
| English `near3/8` | 27.70 | 26.41 (1.05) | 27.54 (1.01) | 27.37 (1.01) |

- **By the rule written before, it's worth keeping:** `groups` on Simple English is 2.16 times faster for `closest_agg/3`, and 1.16 for `related/3`; 1.3 for either was
  asked. But the rule compares with `one`, and for `closest_agg/3` `padding` alone is 2.6 times faster than `groups`. Only for `related/3` on Simple English were the kernels
  the better part, 1.10 times over `padding`. Trying `padding` first, where both compile, is advice after the fact for these
  programs on this card. It is no proven default, and the compiler's own hasn't changed.
- **Where the time goes:** these are wall times of steps, each one waited for, so not the cost of a launch by itself. Sorting the rows takes 1.3 to 2.5 ms, putting the answers
  back 1.1 to 1.8 in all, and no kernel's step is under 0.8, however few its rows. The ops saved seem worth less than that, except where `one` is slow. At 16,384 rows `widths` and `groups` take 2 to 4.4 times as long as `one`, in every predicate that has a `one`.
- **Why `padding` helps** isn't shown. The kernel still has all the slots. The tables are smaller, which would fit the slow launches of [#4683](results/SPLIT_TABLES.md), but
  nothing here measured the card's memory.
- **`padding` on English `closest/3`** was 0.4% slower (2.258 ms to 2.249), which is the same for this run.
- **`near3/8` on Simple English is no GPU speedup.** At the full width the compiler refuses it, so there is nothing to compare with. It answers now, in 0.9 s a batch, and nearly all
  of that is SWI-Prolog on the processor, starting and loading the facts for 150 rows.

What I expected, against what came:

| expected of `groups` | came |
|---|---|
| Simple English `related/3` at least 1.5 times faster | **wrong**, 1.16 |
| Simple English `closest_agg/3` at least 1.5 times faster | right, 2.16 |
| Simple English `closest/3`, `near/4` within 1.3 times | **wrong**, 1.8 and 1.5 times slower |
| English, all but `near3/8`, the same or slower | right, 0.38 to 0.81 |
| English `near3/8` within 1.3 times | right, 1.01 |
| Simple English `near3/8` about a second | right, 0.88 s |
| no gain at 16,384 rows | right |

Raw files: [width_groups_gpu.jsonl](results/width_groups_gpu.jsonl) (SHA-256 `96b59474…ab6e3c`), and the stopped run,
[width_groups_gpu_stopped.jsonl](results/width_groups_gpu_stopped.jsonl) (`d7a5df0f…ba79309`), which counts for nothing here. `report` checks either again.
