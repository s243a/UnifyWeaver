# Padding per group: rows grouped by how many facts their keys have

**Status:** built as designed, January 2 2027, and not run on a GPU. Results:
[WIDTH_GROUPS.md](../../examples/ptx_category_neighbours/WIDTH_GROUPS.md). §8 says what the build settled. The idea is John's
**[John]**: group the categories by how many parents they have, and give each group a table with its own padding. dot had
suggested grouping rows by a proven width, with a fallback to the processor for the very wide ones **[dot]**. In §1 to §7,
written before any code, numbers marked *measured* are from the compiler of `6b308bc29` on a processor, with the facts cut by hand.

## 1. The problem

A scan of a fact table gets one slot per fact that *any* key may have. So the category with the most parents sets
the table's padding and the size of every row's code. In Simple English, `September_11_attacks` has 27 parents,
one category has 13, and the other 10,394 have 10 or fewer.

IR ops of the kernels when the widest key has this many facts, *measured*:

| Simple English | 3 | 7 | 27 (today) |
|---|---:|---:|---:|
| `closest/3` | 127 | 275 | 1,015 |
| `closest_agg/3` | 190 | 430 | 1,630 |
| `related/3` | 103 | 327 | 3,367 |
| `near/4` | 639 | 807 | 1,647 |
| `near3/8` | 4,835 | 11,047 | refused: 71,049 list items, limit 8,192 |

Two things are padded, and they are separate: the **table**, and the **code**, which has a slot for each place.

## 2. What someone writes

```prolog
:- ptx_table(broader/4, [max_answers(27), ids([2]), padding([3, 7, 10])]).

:- ptx_predicate(related/3, [methods([
       lowered(rows, [widths([broader/4-3])]),
       lowered(rows, [widths([broader/4-7])]),
       lowered(rows, [widths([broader/4-10])]),
       host(swi)])]).
```

- **`padding(Steps)`** is about the table only: keys with up to 3 facts are padded to 3, up to 7 to 7, and so on.
  Wider keys are padded to the widest. It changes no answer and no kernel's slots.
- **`widths([PI-W, ..])`** is about one kernel: each scan of `PI` has `W` slots. A row with a live scan of a key that
  has more than `W` facts ends `incomplete`. It is never cut short.
- **The method list is the one there is** (PTX_PREDICATE_BODIES.md §4): a row that one method leaves `incomplete` goes
  to the next. Today it takes one `lowered` method. It would take several. So the groups, and which of them
  the processor gets, are declared in Prolog **[John]**, and plain SWI-Prolog still runs the clauses as they stand.

Either works without the other.

## 3. The stepped table

Slots are already stored one place at a time: slot 4 of every key lies together. So order the keys by their number of
facts, most first, and store each slot only for the keys of its step and wider:

```
            keys, most facts first ->
slots 8-10  ###
slots 4-7   ##############
slots 1-3   ##################################################
```

That has exactly the cells of John's groups: 27 or 10 places for the widest, 7 for the middle ones, 3 for the rest.
But it is one table, not one for each group, and this is what makes the awkward cases easy:

- **Two categories of different groups.** A kernel with 7 slots reads any key with 7 facts or fewer. `related(X, Y)` goes to the
  kernel of the wider of the two. Three kernels cover all nine pairs.
- **A key found on the way.** `near3/8` scans the parents of each candidate, and they can be of any group.
- **No second copy.** The narrow kernels' tables are the first tables of the wide one's, so one upload can serve all.

The cost is a column with each key's place in that order, one cell per ID, and one more read per key. Numbering the
categories by width would save both, but only for one table, and it changes the IDs people see. Not proposed.

In the kernel, for a live key with place `r` (1 for the widest):

- `r =< n(W)`, the number of keys with over `W` facts: the row is `incomplete`. This is also what protects the
  answers if the sorting of rows were wrong.
- A slot of a later step is read only if `r =< length of the step`; else it is as if there is no fact. That is one comparison
  a step, not one a slot.

Cells, counted from the data, all columns and the place column included:

| | today | 3 steps | 4 steps |
|---|---:|---:|---:|
| Simple English `broader/4` | 1,122,768 | 193,492 (3, 7, 27) | 180,776 (3, 7, 10, 27) |
| Simple English `narrower/2` | 665,344 | 90,360 (2, 8, 32) | 74,650 (1, 4, 11, 32) |
| English `broader/4` | 517,248 | 159,440 (2, 4, 9) | 139,276 (1, 2, 4, 9) |
| English `narrower/2` | 919,552 | 97,758 (3, 10, 32) | 82,670 (2, 5, 12, 32) |

With a step for every count there is no padding left. That is the limit of the idea, and a few steps come close.

## 4. Sending each row to its kernel

For a key that is a head input, the facts say the width before anything runs. So the chain makes a small array per
head input, ID to first method that is wide enough, and a row takes the latest of its inputs' methods. Where no kernel is wide
enough the row still goes to the last one, never straight to the processor: its scan may not run at all (§8). The rows are
sorted by method on the card, each kernel gets its stretch, and the results go back to their places. The sizes of the
stretches are read back once. `checked(x)` does this. `op(x)`, which never waits, stays the first method's kernel alone.

For a key found on the way there are two choices:

1. **Try and pass on.** The narrow kernel says `incomplete`, and the row goes to the next method.
2. **A bound worked out beforehand** for every ID. For `near3/8` this costs about as much as answering in SWI.

I propose 1. It needs no second statement of what a predicate visits, and a wrong bound can't happen.

How many rows would fall where, *measured* on the rows of the earlier benchmark (262,144; every second pair are
children of one parent):

| `related/3`, Simple English | rows | ops |
|---|---:|---:|
| both with 3 parents or fewer | 148,061 | 103 |
| the wider with 4 to 7 | 104,818 | 327 |
| the wider with over 7 | 9,265 | 3,367; 579 at 10 slots **[derived]** |

That is 308 ops for the average row against 3,367. A kernel for each pair of widths (3 by 7 takes 179 ops, 3 by 27 takes
559) would bring it to 192, for nine kernels in place of three. Not proposed at first.

For `near3/8`, 5,221 of 10,396 categories have at most 3 parents and only candidates with at most 3, and 185 have a
category with over 7 on both sides.

## 5. What could go wrong

- **Ops are not time.** For a large batch the cells' layout matters too (#4626, #4683), and the place column adds a read
  that the next ones wait for. Each launch has a fixed cost, and so has sorting the rows.
- **The gain may be small end to end.** At 262,144 rows the English `related/3` takes 0.37 ms in the kernel and 2.5 from
  host to host. Simple English takes 6.2 and 8.9. So I expect something to gain on Simple English, and next to nothing on English.
- **Compile time.** Three kernels are lowered and compiled in place of one. The widest is the slowest of them.
- **One-input questions on a fixed graph can be cached**, as dot said. Pairs can't, so `related/3` is the fair test.
- **Not for the descendant counts.** Each row there has its own length already ([comparison](CLOSURE_WAYS_COMPARED.md)).

## 6. Slices and checks

1. **`widths/1`**, in the classifier and the lowering. 2. **`padding/1`**. 3. **Several `lowered` methods**, the sorting of rows, and one
   upload. 4. **The example**, with a table of cells, ops, PTX, compile times and rows per method, old against new.

Checks, all in the cloud:

- Every category, and a pair for each, on both slices: the chain, plain SWI-Prolog and the Python reference agree.
- Each kernel alone: right, or `incomplete` exactly where a visited key has more facts than its width.
- Keys with `W - 1`, `W` and `W + 1` facts for every step; no facts at all; one key that is wider than all; ties in the order; an unknown ID in
  either place; repeated facts; a scan that doesn't run (an untaken branch) over a wide key, which must not end the row.
- Random small programs and graphs: padded and unpadded tables give the same four buffers.
- A row sent to the wrong kernel on purpose ends `incomplete`, and the chain still answers it.
- Planted faults: a slot dropped, a step's comparison off by one, the order reversed, results put back in the wrong place.
- Without the two options, every existing export stays the same, byte for byte.

No GPU run and no merge without John's yes to each.

## 7. Questions for dot

1. One stepped table that all the kernels read, in place of a table for each group: same cells, no copies for pairs. Agreed?
2. Several `lowered` methods in the list that exists, in place of a new directive?
3. `incomplete` for a key found on the way, in place of a bound worked out beforehand?
4. Three kernels by the wider key, and no kernels for pairs of widths, at first?
5. What else would you pin?

dot agreed to 1 to 4 on January 2, and pinned what §8 lists.

## 8. As built

- **The table's contract.** With `padding`, the export has `stepped`, version 1: the table, its key, the number of IDs, the widest key, the kernel's
  slots, the padding, the steps (first slot, last slot, length) and the tables' name. `ptx_widths.py` checks it when the kernel is made: the slots are the
  kernel's width, the steps follow from the padding, there is a table for each slot and column and no other, the place column is a permutation, and each
  step is as long as the number of keys that reach it. A missing or partial description is refused. **This is the structure only.** It doesn't show
  that the cells are the facts'; that is the compiler's part, and the comparisons with SWI-Prolog test it.
- **The guard is at the live scan.** A too-wide key ends the row `incomplete` only if its scan runs, and no part of an answer comes out of that row.
- **Only `incomplete` rows move on**, with their original inputs, and each row gets one result, in its place.
- **Sorting decides only where a row starts.** The results are those of the unsorted chain, method after method. Two things make that so, both pinned by
  dot's review. A wide key never skips the last kernel: a row whose scan doesn't run gets its answer there, where the processor's limit could have cost it.
  And the methods differ in width alone: with the plan's options merged in, each is wider than the one before, and only options that change a kernel's size and
  no result may differ (`max_items`, `list_pack`, `list_reads`). `loop(max_ops(_))` is refused with several widths, since what it gives a kernel depends on its size.
- **A group's shared launch** needs one lowered method, on the simulator and on tensors alike.
- **Refused:** a width below 1 or over `max_answers`, one given twice, one for a predicate that the kernel has no scan of, steps that don't rise, and a
  method that is no wider than the one before it. A method with no `widths` has every slot.
- **Without the two options** the exports and the PTX are the ones of main, byte for byte.
- **The groups of the example** are 3, 7, 10 and all for Simple English. The 308 ops of §4 are for 3, 7 and 27; with a kernel of 10 slots it is 216, and 230 with the
  padded tables. `near3/8` with 10 slots goes over 10,036 list items, a little over the limit of 8,192, so its method raises the limit to just that.
- **Timed once on a GPU** (2 January 2027): `padding` alone is the part that pays, up to 5.6 times from host to host, with no material slowdown seen at 262,144 rows.
  Kernels for each group made most predicates slower. This is for the example's programs on one card. So §5's second worry held for the kernels, not for the tables. Numbers:
  [WIDTH_GROUPS.md](../../examples/ptx_category_neighbours/WIDTH_GROUPS.md#the-gpu-run).
