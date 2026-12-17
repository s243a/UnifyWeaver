# Re-ranking a student's folder scores with the folder tree: theory and results

**Status:** design note on a prototype. Everything here was run on public
data (WordNet nouns, MiniLM vectors) in
`prototypes/embedding_student_sweep/`. Nothing is wired into the compiler
or the training loop yet.

**Full numbers:** the prototype's
[README](../../prototypes/embedding_student_sweep/README.md) has every
table, each plan as it was committed before its run, and the commands to
reproduce. This note gives the model, the reasoning and the headline
results, and says plainly where the reasoning did not hold.

**Related documents, not repeated here:**

- [Embedding student predicates](../proposals/EMBEDDING_STUDENT_PREDICATES_PROPOSAL.md):
  the Prolog declarations for the student whose scores are re-ranked here.
- [Expected tree distance](../proposals/EXPECTED_TREE_DISTANCE_PROPOSAL.md):
  hop distance in the folder tree as a training and abstention signal.
- [Leaky graph diffusion](LEAKY_GRAPH_DIFFUSION.md) and
  [Local grounded diffusion](LOCAL_GROUNDED_DIFFUSION.md): the general
  leaky-Laplacian operator, its algebra and its bounded local form. The
  re-ranker below is one small use of that operator.
- [Kernel smoothing theory](../proposals/KERNEL_SMOOTHING_THEORY.md):
  graph-Laplacian smoothing and Green's functions.
- [Declarative model status](../DECLARATIVE_MODEL_STATUS.md): how a
  Prolog-specified model is compiled and trained.

## The problem

A student scores every folder for an item and we show the top N. The
student sees text, not the tree. When it is wrong it is often *near*:
about half of the items missed at 120 folders have a top-10 pick within
two hops of the right folder. A re-ranker uses the tree to move score
from where the student put it to nearby folders.

Setup used throughout: 6,174 folders and 21,283 items from WordNet
nouns, each item filed under its first hypernym, so the folders form a
tree; 141 further hypernym edges exist and are used only where stated.
The student is a top-k mixing layer over frozen MiniLM vectors (64
heads, 12 mixed per item). Three training losses are compared: KL to a
hop-distance teacher ("KL only"), a top-10 margin loss ("margin only"),
and both.

## Theory

### A re-ranker is a kernel on the tree

Let `q` be the student's probabilities over folders. Every re-ranker
here is linear:

    score(f) = Σ_f' q(f') · K(f | f')

`K(f | f')` says how much of the weight at `f'` is passed to `f`. Two
families were tried.

**Hop kernel.** `K ∝ r^hops(f, f')` with `r = exp(-1/T)`: a fixed decay
per hop and nothing else. It needs no all-pairs table. Two passes over
the tree (leaves to root, root to leaves) give the exact sum in time
linear in the number of folders.

**Leaky network.** Treat the tree as a resistor network. Each edge has
a conductance `c`, each folder a leak `g` to ground. Inject `q` as
current and read the voltage:

    (L(c) + g·I) v = q,      score = g · v

The score of a folder is the current that leaks out there, so the
scores sum to 1 and nothing is thrown away. A large leak keeps weight
close (short range); a small leak lets it travel (long range).

### The per-hop factor

On the network, the weight that survives one hop into a folder is close
to

    factor ≈ c / (g + Σc)

where `Σc` is the sum of conductances at the folder entered. This
estimate reproduces the measured factors on the learned network to a
root-mean-square log error of 0.06. Two things follow:

- with unit conductances the factor falls as `1 / (g + n)` for a folder
  with `n` neighbours, so busy folders pass less per edge already;
- the leak is 60 to 89% of the denominator on the learned network, so
  the factor is set mostly by the conductance itself, not by the sum.

The hop kernel has an exact equivalent in these terms: it is a network
whose leak at a folder with `d` neighbours is `(1 - r)(1/r - (d - 1))`.
At a busy folder that leak is negative, which no passive network can
have. That is the precise sense in which the hop kernel and the leaky
network are different objects, and why one cannot be tuned into the
other.

### Resistance from degree

The form John proposed makes an edge's resistance grow with the degrees
of its two ends:

    R = sqrt((n1² + n2²) / E[n²])

and, with a semantic term from the folders' glosses (TF-IDF cosine `s`),

    c = ((n1² + n2²) / E[n²])^(-α/2) · (0.1 + s)^β

with α = β = 1 for the fixed form, scaled so the mean conductance is 1.
The degree term stops a hub from broadcasting: where the hop kernel
keeps 3% of the weight on the 167-neighbour folder, this form keeps 36
to 80%.

### The exponent is learned to be about 2

Training α, β and the leak through the solve (an adjoint solve gives
the gradient; checked against finite differences) moved them the same
way in every run, on every student and on both graphs:

| Parameter | Start | Where training goes |
| --- | --- | --- |
| Degree exponent α | 1 | 2.0 to 2.2 |
| Gloss exponent β | 1 | about 0 (-0.3 to +0.2) |
| Leak | 3 or 10 | 4 to 7, when fitted on items the student has not seen |

So training wants hubs penalized much harder than the square-root form,
and has no use for the gloss weights. Measured directly on one learned
network, the per-hop factor falls with the degree term at a slope of
**-2.04** (the conductance alone gives -2.18; the leak takes a little
back).

### Why 2? It is not a law

The idea was two factors of `1/n`: *splitting* (a parent's weight is
shared among its `n` children) and *specificity* (the more children a
parent has, the less likely the right folder is one of them).

This was checked on items the students had never trained on. For each
parent, take the student's weight there and ask what share belongs to
items whose true folder is one of its children.

| Child folders n | 2.0 | 3.7 | 7.3 | 13.4 | 22.4 | 41.2 | 73.5 | 139.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Share that belongs to the children, % (KL only) | 2.2 | 4.1 | 6.0 | 6.9 | 10.1 | 15.1 | 10.3 | 15.5 |
| Per child, % | 1.09 | 1.11 | 0.83 | 0.52 | 0.45 | 0.37 | 0.14 | 0.11 |

| Student | Slope of the total share | Per child | Per edge, against the network's degree term |
| --- | --- | --- | --- |
| KL only | +0.60 [+0.50, +0.72] | -0.40 | +0.07 [+0.01, +0.13] |
| margin only | +0.65 [+0.55, +0.77] | -0.35 | -0.08 [-0.13, -0.02] |
| KL + margin | +0.59 [+0.49, +0.70] | -0.41 | -0.07 [-0.13, -0.02] |

Specificity runs the other way: the share rises with `n`. Per child the
ideal transfer falls only as about `n^-0.4`, and per edge it is flat.
The learned `n^-2` is far steeper than the share of weight that truly
belongs across an edge.

![Per-child transfer against the number of children](../../prototypes/embedding_student_sweep/plots/degree_exponent.png)

**A second proposed reason, oversampling, also fails.** The idea: an
unadjusted random walk visits a folder in proportion to its degree, so
current piles up on busy folders and one factor of `1/n` is needed to
undo it. Measured per folder on the same unseen items:

| Slope against ln n | KL only | margin only | KL + margin |
| --- | --- | --- | --- |
| b: how often a folder of degree n is the true folder | +0.90 | +0.90 | +0.90 |
| a: weight on it, student scores | +0.29 | +0.30 | +0.35 |
| a: weight on it after the unit network (leak 5) | +0.11 | +0.07 | +0.11 |
| b - a, the adjustment needed | +0.79 | +0.83 | +0.79 |

The operator `L + gI` is symmetric, not the random-walk operator: a
uniform source gives exactly uniform scores. It does not pile weight on
busy folders; it carries weight *away* from them. And busy folders are
the true folder almost in proportion to their degree, because folders
with many child folders also hold many items. After the unit network a
folder in the busiest group is the right answer 45 to 50 times more
often than its weight says. The adjustment needed is toward busy
folders (+0.8), the opposite sign from the hypothesis.

**What the penalty does instead: it protects busy folders.** With the
degree form at α = 0, 1, 2 the slope of the landed weight goes
+0.11 → +0.19 → +0.25 for the KL-only student, back toward the
student's own +0.29 (and likewise for the others). Without the penalty
the network drains a busy folder into its many neighbours; with it the
folder keeps what the student gave it. On this reading the exponent is
not a law with a value of 2. It only has to be large enough to close
the edges at hubs. Whether the fit is flat above about 2 has not been
measured, and this last table was run after seeing the result above,
so it is a lead, not a finding.

**A third reason, counting per path, holds in part.** John's point
against the second check: its statistics are per folder, but a
correction travels along a route, and a folder with `n` neighbours
joins `n(n-1)/2` pairs of them. Parallel paths add conductance, so
with unit edges the total conductance through a folder grows as about
`n²`, and holding it fixed needs about `n^-2` per edge.

Measured on the same unseen items, as routes on the tree from the
student's top folder to the true folder:

| Slope against ln n | Value |
| --- | --- |
| Neighbour pairs joined by a folder (supply, unit edges) | +2.28 |
| How often a folder is crossed (demand) | +1.41 [+1.38, +1.44] |
| Crossings per neighbour pair | -0.72 |
| Through-conductance with the degree form at α = 1 / 2 / 2.2 | +1.66 / +0.98 / +0.84 |

- Busy folders *are* crossed far more often: ten times the neighbours,
  about 25 times the crossings. Per-folder statistics hide that.
- But the paths through them grow faster still. The supply outruns the
  demand by a factor of about `n^0.7` to `n^0.9`, and that excess is
  what a penalty should remove.
- By the rule fixed before the run (exponent = 2 minus the crossing
  slope) this gives a penalty of about 0.6. Allowing for the way the
  degree form spreads its penalty over both ends of an edge (each unit
  of α lowers the through-conductance slope by 0.65, not 1), matching
  supply to demand takes α of about 1.3. That refinement was made
  after seeing the numbers.
- Either way, path counting explains a penalty in the right direction
  and up to about two thirds of the learned 2.0 to 2.2. It does not
  give 2.

**What settles it: the penalty was standing in for a prior.** Three
further runs on the fresh-split students:

- *The exponent fixed at 0 to 4.* A penalty is needed (none at all
  gains nothing at hit@50), but from 1.5 to 4 recall moves by 0.1 to
  0.4 points. 2 sits on a plateau.
- *A per-folder prior*, `log(1 + training items at the folder)`, as a
  feature beside the leaky score. Without it the model wants α of 2 to
  3. With it the best α is 0 for two students and the curve is flat
  from 0 to 3 for the third.
- *A leak that grows with degree*, `leak(f) = λ·n^γ` (John's
  suggestion: hidden links should be more numerous at busy folders).
  γ = 0.5 is best at every α for every student, and with it the best
  edge exponent falls to 0 to 0.6.

| Held-out hit@50, % | α = 0 | α = 0.6 | α = 1.3 | α = 2 |
| --- | --- | --- | --- | --- |
| KL only, uniform leak | 84.05 | 85.54 | 86.28 | 86.48 |
| KL only, leak ∝ n^0.5 | 88.36 | 87.97 | 87.71 | 87.05 |
| margin only, uniform leak | 91.11 | 91.81 | 92.34 | 92.45 |
| margin only, leak ∝ n^0.5 | 93.35 | 93.34 | 93.18 | 92.96 |

**Routes and landing are separable (dot's check).** A degree leak
changes both how far scores travel and where they land. Applying the
same degree factor to the scores with no diffusion at all, or after a
uniform-leak solve, tells them apart:

| Reliable 90% list, folders | KL only | margin only | KL + margin |
| --- | --- | --- | --- |
| No re-ranker | 114 | 44 | 48 |
| Degree prior only, no diffusion | 104 | 41 | 48 |
| Uniform leak | 92 | 34 | 39 |
| Uniform leak, then degree prior (n^0.25) | 83 | 31 | 34 |
| Degree leak (n^0.5) | 73 | 31 | 34 |

The prior alone does little: the routes are needed. Given the routes,
a prior on where weight lands matches the degree leak on the margin
students (and is 0.5 to 0.7 ahead at hit@10); only on the KL-only
student does the degree leak keep an edge. So on the students that
matter the degree leak is a prior written into the leak, not a change
to the hops.

**The pull is a learned adjustment, about half of a real base rate.**
The readout is `log(score) + γ·log(degree)`. The circuit is untouched
and still conserves current; only the reweighted scores outside it are
renormalized. Is γ = 0.25 correcting a base rate? Measured on held-out
items: a folder is the true folder as about n^0.85, the scores give it
n^0.25 to n^0.35, and the γ that closes the gap is 0.50 to 0.62 by
three measures that agree (the gap in slopes, the γ that matches the
slopes, and the γ that maximizes likelihood). Selection by hit@50
chose 0.25, and every interval excludes it. So the base rate is real
and the direction is right, but ranking wants about half of the
correction that likelihood wants. The term should be called a learned
adjustment, not a prior or a likelihood correction.

**Items as leaves.** John's structural version: an item is a node with
one edge that absorbs current, so a folder's leak is proportional to
its item count, with no exponent and one scale. That network, with
unit edges, beats the uniform leak at hit@10 on every student (+2.4,
+0.7, +1.5) and is the best single solve at hit@10 on the KL-only
student. On the margin students it is behind the degree prior at
hit@50 and on the reliable list (36 and 39 folders against 31 and 34).
The count at full strength works in the leak but not in the readout
(-13 points of hit@10 there), because the leak's scale damps it; the
scale does the job the exponent does in the readout.

A second, unscored path to ground at each folder (item shunts scored,
a uniform loss not scored) was tried to let the range and the landing
be set apart. Selection put the loss at 0 for every student, so the
model fell back to the single scale, and the share of current lost was
nearly the same for every item (it did not tell found items from
missed ones). With the count in the readout at full strength, loss
only moves the model toward the overshooting case. Range and landing
are set apart by giving the readout its own strength, as in the
default.

**Voltage or collected current (dot's check).** For a fixed network
there is one solution: the voltages that minimize the resistor energy
minus the work supplied by the injected currents. It can be read as
voltage `V_f` or as collected current `g_f·V_f`. With equal shunts the
two rank identically (checked: no item differs). With unequal shunts
they are different rankings: the top-10 sets differ on 97 to 100% of
items. On a network tuned for current, reading voltage costs 12 to 24
points of hit@10. Retuned for voltage, the degree-leak family comes
back to within a point by inverting itself: shunts that *shrink* with
degree (γ = -1) and an edge penalty of 2. So two opposite networks
reach the same ranking, one per readout, and a fitted exponent means
nothing without the readout it was fitted under. The items-as-leaves
model picks collected current as the readout that matches it, and
current is ahead or level on every row.

The degree leak does not rebuild a penalty of 2 by another route: the
effective per-hop slope of the best networks is -0.45 to -0.8, not -2.
What it does is make busy folders better places for weight to land,
since a folder's score is the current that leaks out there.

So the account is:

| Piece | Size | Source |
| --- | --- | --- |
| Penalty per hop | about 0.5 to 0.8 | path counting gives 0.6 to 1.3 |
| Pull toward busy folders | leak ∝ n^0.5, or a folder prior | they are the true folder as n^0.9; the student gives them n^0.3 |
| The learned 2.0 to 2.2 | not a separate effect | with a uniform leak and no prior, a steep edge penalty was the only way to keep weight on busy folders |

### Two ranges, and a division of labour

The miss rate against list size is not one exponential (see the recall
curve below); two decay ranges of about 3 and 50 to 75 folders fit
well. A single leak gives one range. Two results follow from giving the
re-ranker two:

- **Two-leak mix:** `score = (1 - w)·short + w·long`, two solves on the
  same network. Held-out selection chose a mix for every student, at
  `w = 0.5`, short leak 10 to 30 and long leak 0.003 to 0.01.
- **Hop and Laplacian together:** when both are offered as features,
  the model keeps both, and the Laplacian feature is chosen at the
  smallest leak offered. The hop kernel covers the short range and the
  network the long one.

### The combined model

The current best re-ranker is a softmax over three features per item
and folder, each the log of a score that sums to 1 over folders:

    z(f) = w1·log q(f) + w2·log hop(f) + w3·log laplace(f)
    P(f) = softmax_f z(f)

with standardized features, no intercept, cross-entropy to a target
spread evenly over the item's parent folders, and an L2 penalty of
0.01. This is the selection model form of the companion project
auto-search-grammar, re-implemented from its definition. It is convex,
has three weights, and is fitted on held-out items because the student
has already seen its training items. Fitted weights per unit of log
score: 0.8 to 1.0 for the student, 0.8 to 1.05 for hop, about 0.7 for
the Laplacian.

## Results

Hits are the percent of test items whose folder is in the top N.
Differences are paired, with 95% intervals over test items. Unless
stated, results are on a fresh split whose held-out and test items were
never used for an earlier choice, with five seeds per student.

### The student: mixing layer and loss

- The first sweeps fixed the layer at 64 heads with 12 mixed per item.
  A routing temperature of 0.1 gives the best KL; 0.3 to 1.0 gives
  better recall at 50 and 120. A learned temperature runs to its lower
  bound.
- **The loss matters more than anything done afterwards.** A top-10
  margin loss cuts the list needed for 90% reliable recall from 128
  folders to about 45 on the original split.

Fresh split, no re-ranker:

| Student | hit@10 | hit@50 | hit@120 | List for 90% reliable recall |
| --- | --- | --- | --- | --- |
| KL only | 70.3 | 85.8 | 91.4 | 114 |
| margin only | 83.1 | 91.7 | 94.5 | 44 |
| KL + margin | 82.3 | 91.4 | 94.6 | 48 |

### Fixed re-rankers

| Re-ranker | KL only: gain at 10 / 50 / 120 | margin only | KL + margin |
| --- | --- | --- | --- |
| Hop kernel, T = 0.5 | +1.0 / +2.3 / +1.9 | -1.8 / +0.7 / +1.2 | -0.9 / +1.3 / +1.4 |
| Single leak, degree × gloss | +0.1 / +0.7 / +0.9 | -1.2 / +0.9 / +1.0 | -1.2 / +1.1 / +1.0 |

- Both help at 50 and 120. On the margin students both *cost* about a
  point at hit@10.
- Among fixed edge forms, only the degree form helps; unit and
  gloss-only conductances do not.

### Learned edge weights

- Fitted on items the student trained on, the fit helped the KL-only
  student and was rejected on the margin students (the leak ran to
  about 24, the re-ranker switching itself off).
- **Fitted on items the student never saw**, the margin students gain
  about a point at hit@10 over the fixed form (+1.0 to +1.2) and are
  0.9 to 1.8 ahead of the hop kernel there.
- A correction per edge, on the KL-only student, reaches the hop
  kernel but does not pass it (-0.2 [-1.1, +0.8] at hit@10). An earlier
  lead of one point came from a fit on seen items and should not be
  relied on.
- A loss that accepts any valid parent changes nothing measurable: 33
  of the 2,128 fit items have two parents.

### The recall curve and the background node

![Miss rate against list size](../../prototypes/embedding_student_sweep/plots/recall_curve.png)

- A single exponential misses the curve by 4 to 6 points; a
  two-parameter log-logistic curve fits to about 1.
- It is not a flat floor. A uniform floor of the fitted size would
  leave 3 to 4.5% of items missed at 2,048 folders; 0.1 to 0.6% are.
- Sending leaked weight to a background node does not help. Spread
  evenly it changes no ranking at all (a provable identity, checked);
  spread by folder size it lowers recall by up to 6 points.

### Two-leak mix

| Student | Mix minus single leak at hit@10 | Mix minus hop kernel at hit@10 | Miss at 120: single → mix |
| --- | --- | --- | --- |
| KL only | -0.5 [-0.9, -0.1] | -1.4 [-2.3, -0.4] | 7.6 → 7.3 |
| margin only | +0.8 [+0.4, +1.2] | +1.5 [+0.8, +2.2] | 4.5 → 4.2 |
| KL + margin | +1.3 [+0.8, +1.7] | +1.0 [+0.4, +1.7] | 4.3 → 4.2 |

The mix gives back the hit@10 that a single leak costs on the margin
students. It does not shorten the tail, and extending the long leak
well below 0.03 moves the misses at 120 and 2,048 by at most 0.1 point.

### The combined softmax: current best

![Re-rankers compared](../../prototypes/embedding_student_sweep/plots/rerankers.png)

| Student | None: hit@10 / 50 / 120 | Combined | Over hop kernel at hit@10 | Over two-leak mix at hit@10 |
| --- | --- | --- | --- | --- |
| KL only | 70.3 / 85.8 / 91.4 | 71.8 / 87.6 / 93.3 | +0.5 [-0.2, +1.2] | +1.8 [+1.2, +2.4] |
| margin only | 83.1 / 91.7 / 94.5 | 83.5 / 93.1 / 95.7 | +2.1 [+1.5, +2.8] | +0.7 [+0.3, +1.1] |
| KL + margin | 82.3 / 91.4 / 94.6 | 82.8 / 93.0 / 96.0 | +1.4 [+0.9, +2.0] | +0.5 [+0.1, +0.8] |

- It is the only re-ranker here that does not cost hit@10 on the margin
  students (+0.3 and +0.5 against none) while keeping 1.2 to 1.6 points
  at 50 and 120.
- On the KL-only student it does not clearly beat the hop kernel.
- The hop feature carries the head of the list: student + hop with a
  fitted weight already beats the fixed hop kernel at hit@10 on all
  three students. The Laplacian feature adds 0.2 to 0.9 points at 50
  and 0.3 to 0.6 at 120, and nothing measurable at 10.

### A degree leak, and a folder prior

| Student | None | Combined softmax | Combined + folder prior | One leaky solve, leak ∝ n^0.5 |
| --- | --- | --- | --- | --- |
| KL only | 70.3 / 85.8 / 91.4 | 71.8 / 87.6 / 93.3 | 72.6 / 87.9 / 93.5 | 72.3 / 88.7 / 93.8 |
| margin only | 83.1 / 91.7 / 94.5 | 83.5 / 93.1 / 95.7 | 84.1 / 93.1 / 96.1 | 83.3 / 93.3 / 96.4 |
| KL + margin | 82.3 / 91.4 / 94.6 | 82.8 / 93.0 / 96.0 | 82.9 / 93.0 / 96.0 | 82.2 / 93.2 / 96.1 |

(hit@10 / 50 / 120 on test.)

- Adding the prior to the combined softmax, with nothing searched,
  gains 0.8 [0.1, 1.5] and 0.7 [0.1, 1.3] at hit@10 on two students
  and nothing on the third.
- A single leaky solve with a degree leak (edge exponent 0 to 0.6,
  three numbers, no fitted weights, no hop kernel) is level with the
  combined softmax and ahead of it on the KL-only student. Against the
  best uniform-leak network it is +0.6 to +2.1 at hit@10 and +0.4 to
  +1.9 at hit@50. Its comparison with the softmax is unpaired, so
  differences of a few tenths are level.

### What to take forward

1. Train the student with the top-10 margin loss. It is worth about 12
   points of hit@10, far more than any re-ranker.
2. Re-rank with a leaky solve plus a mild pull toward busy folders:
   a degree prior on the scores (about n^0.25), a leak that grows as
   about n^0.5, or a folder prior in the combined softmax. These are
   level on the margin students; the prior on the scores is the
   simplest and leaves the routes alone.
3. Fit anything that reads the student's scores on items the student
   did not train on.

## Open questions

1. **Combining what now works.** The degree leak, the folder prior
   and the combined softmax were each tested alone. The degree leak
   has not been put into the softmax, nor combined with the prior, and
   γ was searched only in steps of 0.5.
2. **Where the fat tail comes from.** The log-logistic shape fits and
   is unexplained. Five changes failed to shorten it: a uniform floor,
   a background node, a second long-range leak, a flattened input, and
   a leak that grows faster than voltage (solved exactly by Newton's
   method on the tree; no gain at hit@120 or on the reliable list).
   What did shorten the list was the student's loss and getting the
   landing right. The items found late are far, on the tree, from
   anything the student scored well, so redistributing the student's
   own scores along the tree does not reach them. The remaining tail
   looks like a limit of what the student sees in the text.
3. **Multi-parent structure.** This tree has 141 extra parent edges
   among 6,174 folders, and no gain from them was found. The claim that
   the Laplacian captures the other parents needs a graph with far more
   of them.
4. **A mix weight per item.** One weight serves every item today. If
   only some items need the long range, the weight should depend on the
   item (for example on the entropy of the student's scores).
5. **An any-parent loss in the student.** Scoring any parent as correct
   is worth 11 to 14 points of hit@10 on two-parent items; training the
   student that way has not been tried.
6. **The Prolog side.** The student, the objectives, the re-ranker's
   network and readouts, the combined softmax and the two joined are
   written in Prolog as chains of array goals (`prolog/model_spec.pl`
   in the prototype), run exactly in SWI-Prolog, and lowered to one
   Python module that runs on JAX or PyTorch. All three agree with the
   hand-written student and the test scripts to rounding, on the
   trained checkpoint and the real tree. The solve and the hop kernel
   are also written in the spec, as declared sweeps over the tree's
   levels, and match the hand-written kernels to rounding, gradients
   included; only conjugate gradients stays a hand-written kernel. Still to do: move it into the compiler beside
   the declarative-model targets, declare parameters and the training
   loop, the remaining objectives, and GPU runs. The prototype README
   lists what is generated and what is still hand-written.

## Limits

- One public dataset, one embedding model, one student architecture.
- Selection used held-out hit@50 throughout; the hit@10 gains reported
  were measured on test but were not what was selected for.
- The test items were scored more than once across these runs (each
  time with settings fixed on held-out first). Differences of a few
  tenths between runs should not be read as findings.
