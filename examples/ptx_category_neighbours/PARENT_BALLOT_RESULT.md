# Fewest descendants or fewest children: what the blind test showed

**It can't be judged this way.** That is the plan's own wording for what happened: one judge gave the same answer twice on 13 of
20 repeated categories, and [the plan](../../docs/proposals/CATEGORY_PARENT_TEST_PLAN.md) asks for 14. So `closest/3`, the parent with
the fewest children, stays the default, and nothing here says which parent is better.

That limit is there because a judge who changes its mind this often isn't reliable enough on such pairs, so it stands. Leaving it
out wouldn't change what we do: the fewest descendants won 133 of 228, and two in three would be 152. None of this shows that the
two rules are equally good.

## The numbers

300 categories, read once by Claude and once by Gemini on 1 January 2027, and scored once.

| | |
|---|---:|
| both judges gave the same answer | 78% (kappa 0.60) |
| the same answer again, of 20: Claude | **13** |
| the same answer again, of 20: Gemini | 17 |
| decided: both name the same parent | 228 |
| .. for the fewest descendants | 133 (58.3%) |
| .. for the fewest children | 95 |
| the judges name opposite parents | 45 |
| one says "same" | 21 |
| both say "same" | 6 |
| share of all 300 for the fewest descendants, if every undecided one had gone against it, or for it | 44% to 68% |

**Only described.** The plan fixed before the reading that these decide nothing:

- There is a lean towards the fewest descendants: a sign test gives p = 0.014, and the lead is 38 where 36 would be needed if near
  items go together. In made-up cases with answers that hang together, that sign test finds a difference that isn't there in up to
  37% of tries. That isn't an error rate for this test.
- The lean is there in most splits: 23 to 15 with a housekeeping title, 110 to 80 without; 35 to 21 where a count is tied, 98 to 74
  where none is; 23 to 12 where one parent is below the other, 110 to 83 where neither is.
- Claude alone names the fewest descendants 155 times and the fewest children 132 times, Gemini 168 and 112.

**Seen after the score, so only a hint:** all 7 of Claude's changed answers have the same letter both times, though A and B had been
swapped. That fits a judge who goes by the place on the line in a close call, but it doesn't prove it: a new session can also just
choose differently. *Marine propulsion* under *Shipbuilding* or *Ships* is one.

## How it was read

[PARENT_BALLOT_READING.md](PARENT_BALLOT_READING.md) has the steps. Two things differ from the plan as it was frozen:

- **Claude's first eight readings don't count.** Its sessions had been given the project's notes, which name the test. Nobody
  opened the answers, and they weren't compared with these. [Their hashes](results/parent_ballot_void.json) are kept. The same lists
  were then read once more by sessions given nothing but the list and the account's email address.
- **Gemini's sessions held one global note on git commits and a list of tools.** Its logs show no tool call.

Every list took one try. The answers were locked in a commit before anyone opened them.

| file in [`results/`](results) | SHA-256 |
|---|---|
| `parent_ballot_frozen.json`: the ballot, before any answer | `b268f28d0314b6a07a572cbeab7b9ea172d7106755bf5274323e0afb54d2d700` |
| `parent_ballot_answers.json`: the answers, before the score | `a93d219e64828dd6729353e95153f360cb3bdc6fd9cfcaee1c3e358a7854d794` |
| `parent_ballot_result.json`: the score | `74cc4acd83da8367401a384ab82bc4b78d9072d6f9752027908af12cb22ab2d2` |

`parent_ballot_judges.json` says who read what, with the model as far as it can be given there. The logs, and Claude's exact
model, are kept privately because the logs hold account details. In the folder, `parent_ballot/` has the answers and the key. The plan itself is left as it was frozen,
with its first status line, because its hash is part of the ballot.

## Limits

- This draw is spent. It isn't read or scored again, and a larger one wouldn't cure answers that change. Anyone who comes back to this
  should first find a way of judging that doesn't depend on the order, on other items, and then freeze a new test.
- The judges rate titles, not articles or neighbours. They are two language models that know Wikipedia and may share a taste.
- It covers the one category in ten where the rules differ, in one slice of English Wikipedia.
