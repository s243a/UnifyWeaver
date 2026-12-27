# Finding the most specific Wikipedia parent with Prolog on a GPU

This worked example accompanies the [category-neighbour benchmark](README.md).
It exercises UnifyWeaver's bounded lists of pairs on real Wikipedia category
links. The goal is to understand how keeping two related values together
changes the shape of a computation, and when that change helps on a GPU.

## Why choose a parent?

Wikipedia categories form a graph. A category may be filed under several
parents. A broad parent can contain many unrelated categories; a smaller
parent may be a useful place to look for close neighbours.

For a cheap initial measure of specificity, select the parent with the fewest
**immediate children**. For finding neighbours, require at least two children
(including the starting category), and search the selected parent's children
only if its size is at most a cap (32 here).

This is a graph heuristic, not a claim about meaning. Wikipedia links include
maintenance and other non-taxonomic relationships. Counts refer to the data
slice, not the whole of Wikipedia or the number of articles in a category.

## 1. Understand the facts

Each generated fact has this shape:

```prolog
broader(X, P, W, V).
```

| Argument | Meaning |
|---|---|
| X | Child category ID |
| P | An immediate parent category ID |
| W | Number of immediate children of P |
| V | Integer weight, calculated as 5040 // W |

The name `broader` describes the relationship from a category towards a broader
category. It does not perform a recursive walk. The query
`broader(X, P, W, _)` enumerates parents of X with their sizes; the anonymous
variable ignores the weight. The inverse lookup, `narrower(P, Y)`, enumerates
children of P, and is generated only for parents within the cap.

The weight is based on the resource allocation index: a shared parent
contributes $1/W$. A shared parent with seven children carries more weight
under this rule than one with hundreds. The fact generator precomputes

$
V(P)=\left\lfloor\frac{5040}{W(P)}\right\rfloor.
$

5040 is divisible by every integer from 1 through 10, so those small
denominators are represented exactly in units of 1/5040. Other denominators
are rounded down. This is a useful scale, not a unique or learned constant.
Increasing the scale reduces rounding but leaves less headroom when adding
scores. Binary32 represents every integer through $2^{24}$ exactly, not
every 32-bit integer. Using the maximum integer as the scale could therefore
lose precision or exceed the compiler's exact-integer bounds on sums.
Division is done when preparing facts, not inside the kernel.

## 2. Make pairs and pick the parent

Start from Machine learning. In the English data slice the two parents are
Categories requiring diffusion (624 children) and Artificial intelligence
engineering (7 children). Here is the first part of `near3/8`, taken from
[neighbours.pl](neighbours.pl):

```prolog
findall(P1-W1,
        (broader(X, P1, W1, _), W1 >= 2),
        L)
```

In Prolog, `P1-W1` is a two-argument term whose functor is `-`. It is not
subtraction unless evaluated as arithmetic. With shortened names for clarity,
the list is:

```prolog
[diffusion-624, ai_engineering-7]
```

Keep each name and number together, so comparing the numbers does not lose
the identity of the winning parent.

```prolog
nth0(0, L, P0-W0),
foldl(closer, L, P0-W0, P-W)
```

`nth0(0, ...)` gets the first pair as the starting accumulator.
`foldl/4` walks the list from left to right. It passes the next item and
the current accumulator to `closer/3`, and takes its third argument as the
new accumulator:

```prolog
closer(P-W, _-W0, P-W)     :- W < W0.
closer(_-W, P0-W0, P0-W0)  :- W >= W0.
```

| Step | Pair examined | Pair kept |
|---|---|---|
| Start | diffusion-624 | diffusion-624 |
| First item | diffusion-624 | diffusion-624 |
| Second item | ai_engineering-7 | ai_engineering-7 |

The final pair gives `P = ai_engineering`, `W = 7`. The first link in
fact order wins a tie because the comparison is strict. The actual GPU
program uses numeric IDs instead of these illustrative names.

Note the distinction between `closest/3` and the neighbour predicates:
`closest/3` picks the smallest parent even if it has just one child.
`near/4` and `near3/8` require a parent with another child. They then check
the cap: code 1 means found, code 0 means no shared parent, and code 2 means
the selected shared parent is over the cap and was not searched.

## 3. Find and score the neighbours

Use the winning parent ID as the next lookup key. Collect its other children
and the weighted parent list of X:

```prolog
findall(P2-V2, broader(X, P2, _, V2), LX),
findall(Y, (narrower(P, Y), Y =\= X), Ys)
```

For each candidate Y, sum the weight of each parent it shares with X:

```prolog
findall(Y1-S1,
        ( member(Y1, Ys),
          aggregate_all(sum(V),
              (broader(Y1, Q, _, _),
               member(Q-V, LX)), S1) ),
        Scored)
```

The score is

$
S(X,Y)=\sum_{Q\in\operatorname{Parents}(X)\cap
\operatorname{Parents}(Y)} V(Q).
$

Artificial intelligence engineering contributes 720 (5040 // 7), and the
diffusion category contributes 8 (5040 // 624). Computer vision shares the
first parent and receives 720 (about 0.143 after dividing by 5040).
Neural networks and Multi-agent systems share both and receive 728
(about 0.144). A final fold keeps the top three candidate-score pairs,
inserting an item if its score beats one already kept. See `top3/3` in
[neighbours.pl](neighbours.pl).

Run the example from the repository root:

```bash
python3 examples/ptx_category_neighbours/run.py show Machine_learning
```

This three-neighbour search is an **approximation** to searching all parents.
Candidates come from one parent, but their score still uses every shared
parent. On English, the first returned candidate ties for the best score
in the all-parents exact $1/W$ reference for 98.5% of categories where
the capped algorithm finds a neighbour, or 84.8% of all categories with
a neighbour. This measures agreement with a graph score, not human judgments
of relevance.

## 4. Why use pairs on a GPU?

The actual `closest_agg/3` control works without lists: the precomputed
`ranked/4` table carries the scalar key `32*W + place`, where place is the
link's position in fact order. It finds the minimum key, then scans to recover
the parent ID and size. This produces the same output and tie order for these
data (fewer than 32 parent positions). A plain minimum over W alone would not
retrieve the winning parent ID. The pair lets the fold carry both directly.

The `near_join/4` control enumerates parent-child paths and folds
candidate-size pairs instead. It returns the same single-neighbour answer,
but the circuit has a different shape:

- English has at most 9 parents per category and child lookup is capped at
  32. A join has room for $9\times32=288$ parent-child combinations.
- The two-stage form examines up to 9 parents, then up to 32 children of
  just one parent. The selected parent retains its compiler-tracked ID
  status and can be used as the next lookup key.
- Smaller circuits can reduce GPU compilation time and execution time.

UnifyWeaver specializes bounded fact lookups, list slots, comparisons and folds
into a row circuit and lowers it to PTX. Rows can run in parallel. This is not
a general Prolog engine executing arbitrary lists on the GPU: finite facts
and bounds are part of the compiled kernel.

## 5. What was measured

[PR #4639](https://github.com/s243a/UnifyWeaver/pull/4639) introduced this
benchmark. The English slice has 14,368 categories and 27,860 links; Simple
English has 10,396 categories and 29,818 links. Independent Python, plain
SWI-Prolog, simulator and GPU correctness checks are described in the
[benchmark README](README.md). No incorrect rows were recorded in the 25
GPU records.

English, GTX 1660 SUPER, 262,144 prepared rows:

| Operation | IR ops: list / alternative | Launch ms: list / alternative | Host-to-host ms: list / alternative |
|---|---:|---:|---:|
| Closest parent | 349 / 550 | 0.29 / 1.57 | 2.4 / 3.8 |
| Relatedness | 487 / 1,426 | 0.45 / 1.40 | 2.5 / 3.6 |
| One neighbour | 891 / 12,179 | 2.70 / 39.1 | 5.3 / 42.7 |
| Three neighbours | 15,689 / not run | 24.5 / not run | 28.7 / not run |

These are medians on one PC. The launch wrapper measured by CUDA events
includes output-buffer allocation. The two-stage one-neighbour kernel is
about 14 times faster than the GPU join at that boundary; GPU compilation
took about 0.4 seconds rather than 25 seconds. Both versions ran on the same
GPU. This comparison isolates formulation, rather than confusing it with
a CPU-versus-GPU comparison.

For the separate CPU comparison, one-core SWI-Prolog times measured for
14,368 English rows were scaled up to 262,144. The four list forms had
estimated warm host-to-host throughput gains of 137 to 273 times against
recomputing every row in SWI. These are **not** measurements of that many
distinct categories and not comparisons with an optimized native CPU.
Large batches repeat categories, so a CPU could cache answers while facts
remain unchanged.

Preparing the kernel (including lowering and compilation) costs about as
much as evaluating 0.9 to 1.4 million rows in SWI for these forms.
For one pass over the actual graph SWI wins; for small batches transfer
and launch costs matter. Kernels are useful when many new queries amortize
preparation, especially category pairs. Changing facts can require
preparation again.

Real data also reveal a limitation of static widths. One Simple English
category has 27 parents, while every other category has at most 13. The
widest key sets the kernel width, and the three-neighbour form exceeds the
compiler's item bound. Bucketing by a proven width bound on every visited
key, with explicit fallback for wide rows, is a possible follow-up, not
a measured improvement.

## 6. Would descendants be a better measure of specificity?

Immediate child count is a cheap baseline. The number of **distinct
descendants** may be more informative: a category with only a few children
can nevertheless contain large subtrees.

For instance, in the English graph slice:

| Parent of Computer vision | Immediate children | Distinct downstream categories |
|---|---:|---:|
| Vision | 6 | 1,442 |
| Artificial intelligence engineering | 7 | 601 |

Child count picks Vision; descendant count picks Artificial intelligence
engineering. For a tree we could compute the counts bottom-up by summing
each child's count plus one. Wikipedia is not a tree: it has multiple
parents, so shared descendants must count only once, and it has cycles.

For a graph-only baseline, collapse each strongly connected component (SCC)
into a vertex for counting purposes. The component graph is acyclic.
Process it children-first, taking unions of downstream sets and counting
distinct original nodes outside the starting SCC. All members of a cyclic
component have the same downstream span. This does not merge categories in
the original facts or assert that they are semantically equivalent.

An exploratory computation on the same two slices holds the original
candidate eligibility (2 to 32 children) and tie order fixed:

| | English | Simple English |
|---|---:|---:|
| Categories with an eligible parent | 11,562 | 9,105 |
| Categories with multiple eligible parents | 5,482 | 5,513 |
| Different chosen parent | 1,205 | 1,090 |
| Same choice among multiple eligible parents | 78.0% | 80.2% |

The approximately nine-in-ten agreement across all eligible cases partly
reflects categories with just one eligible parent. Restricting to genuine
choices is more informative. These are descriptive agreement rates, not
semantic accuracy or an independent statistical sample. A separate
[descendant baseline PR #4655](https://github.com/s243a/UnifyWeaver/pull/4655)
reproduces these values; its GPU timings are not part of the measurements above.

### Future work: cycles and semantic specificity

Large SCCs can be problematic if the objective is a semantic hierarchy.
An alternative is to remove a minimum number of links to obtain an acyclic
graph, then count descendants. The graph alone may not distinguish between
equally small sets of links to remove. A possible later experiment would
prefer cutting semantically distant or weak containment links at the same
deletion budget. Entropy of semantic groups among retained children could
help quantify diversity and guard against deleting rare branches. This needs
independent semantic judgments and controlled comparisons; it is not an
established improvement. Preserve the original graph and use any
cycle-broken version as a derived view.

## Further reading

- [Benchmark README](README.md): exact predicates, coverage, limitations,
  reproduction commands and timing definitions.
- [Prolog source](neighbours.pl): actual pair, fold and lookup rules.
- [GPU tables](results/GPU_TABLES.md): original recorded measurements.
- [PTX predicate bodies proposal](../../docs/proposals/PTX_PREDICATE_BODIES.md):
  bounded lists and the general compilation model.
- [Descendant baseline PR #4655](https://github.com/s243a/UnifyWeaver/pull/4655):
  graph-only follow-up.
