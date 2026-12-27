# Who did what

Does Prolog's check of who did what help a ready-made model on searches where direction matters, such as "countries that occupied Afghanistan" and "countries that Afghanistan occupied"? **No, not in this form.** The model already ranked nearly all reversed sentences below the right ones, and adding Prolog made the order slightly worse. The rules of the test were checked and frozen before any new sentence was judged or scored ([PLAN.md](PLAN.md)), and it was run once on 2026-12-27.

## Result: 60 new pairs of searches, the same 30 sentences both ways round

46 of the 120 searches have a right sentence among their 30, and the averages are over those.

| Arm | Average precision | First one is right | Reversed ones in the top 5 | A right one stands above a reversed one |
|---|---|---|---|---|
| Words | 0.341 | 24% | 0.30 | 0.48 |
| Words + Prolog | 0.386 | 30% | 0.20 | 0.58 |
| **Model** | 0.714 | 67% | 0.15 | 0.92 |
| Model asked both ways | **0.718** | **72%** | **0.07** | 0.97 |
| Model + Prolog, only lifting | 0.674 | 61% | 0.15 | 0.92 |
| Model + Prolog | 0.676 | 61% | 0.11 | 0.93 |
| Model asked both ways + Prolog | 0.669 | 61% | 0.07 | 0.97 |

| Planned comparison, average precision | Difference (95% interval) | Better / worse / same | Decision |
|---|---|---|---|
| **Primary:** model + Prolog − model | **−0.039 (−0.080 to −0.004)** | 7 / 10 / 29 | no useful gain |
| Second: model + Prolog − model asked both ways | −0.042 (−0.109 to +0.021) | 15 / 18 / 13 | inconclusive |
| Third: model asked both ways + Prolog − model asked both ways | −0.049 (−0.094 to −0.009) | 7 / 9 / 30 | no useful gain |

- **It holds however the labels are read:** counting *unsure* as right (−0.033), each reader alone (−0.039 both times), and drawing names instead of actions. Each time the primary interval lies below 0. The second comparison moves between inconclusive and no useful gain.
- **Where both directions have a right sentence** (10 pairs, 20 searches) the primary difference is −0.018 (−0.057 to +0.020).
- **Asking the model both ways** is level with asking it once (+0.003, −0.061 to +0.064).
- **Practice said the opposite** (+0.091 on 28 searches). Those numbers had picked the settings, so they flattered Prolog, and practice had many more right sentences to lift.

Two blind readers agreed on 97.9% of the 1,800 sentences (kappa 0.88), and a third settled 43. All three are one model family. No human has checked these labels.

## Why

**The model mostly knows the direction once sentences compete.** It *accepts* 103 of the 146 reversed statements, as in [other_wordings](../other_wordings/README.md), so a yes from it says little about direction. But it scores the sentence higher for the right search than for the reversed one in 141 of 146. Prolog had little left to fix: it turned one more to the right side.

**Prolog read the direction well and still did harm.** Of the 148 right statements it answered 24, all the right way round. Of the 146 reversed ones it answered 24, all as reversed. The harm came from sentences that are neither:

| What Prolog lifted | Practice | Test |
|---|---|---|
| Right | 53 | 24 |
| Neither right nor reversed | 16 | 44 |
| Unsure | 2 | 2 |

In 25 of those 44, the other side is a different kind of thing from the one asked for. "South Korea has banned at least 65 sites" has South Korea banning something, but the search wants banned *countries*. The rule leaves the kind to the model, which was right on practice more often (13 of 23) than here (9 of 35). Most of the other 19 have the name in the right role and nothing suitable on the other side ("Ukrainian forces liberated Petropavlivka", "extradited to Mexico"), or another sense of the action word ("defending world champions").

These counts look back at a spent test. They suggest what to repair and don't show that a repair would help.

## What it doesn't show

- That Prolog can't help. It speaks for these rules, this weight (±1.75) and this way of adding them.
- How often direction matters in real searches. The pairs were built so that it could.
- Much about the hard case. Only 19 of the 46 searches have a right and a reversed sentence together.

## What follows

- For ranking a search list, use the model alone.
- Direction from Prolog fits better where one statement gets a yes or a no, because there the model accepts reversed ones and has nothing to compare them with.
- Before Prolog lifts a sentence again, it should check that the other side is the kind of thing asked for. That needs new pairs. These are spent.
- **Still open:** a blind check of 60 sentences by someone outside this model family. They were drawn before scoring (`run/audit.sha256`). Their answers would stand beside the result and change no label.

## Files

| File | What it does |
|---|---|
| `relations.py` | the actions, their words and both statements, and the names |
| `pick_pairs.py` | picks the pairs by a fixed rule (`test.json`, `practice.json`, `counts.json`) |
| `gather.py` | the 30 closest sentences for each pair |
| `codebook.md`, `judge.py` | the readers' rules, their packets, and their votes put together |
| `read.py` | what each arm needs to order the sentences, read without labels |
| `freeze.py` | records every input (`frozen.json`) and stops a run on anything else |
| `result.py` | the measures and the decision |
| `run/` | ids, scores, raw votes and output, for practice and test. No Wikipedia text |
