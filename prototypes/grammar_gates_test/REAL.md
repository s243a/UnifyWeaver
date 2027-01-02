# How the test itself is read and scored

Two readers each read all 53 packets once: 2,365 clauses from Wikipedia in 48 packets (2,225 that are scored and 140 that only train, mixed in, with nothing that says which) and 200 written sentences in five. **A is Claude, B is Gemini, and Kimi settles what they differ on**, as in practice. Then one scoring. Nobody opens, counts or compares an answer before the votes are committed.

The rules of [READING.md](READING.md) hold here, with these files in place of practice's:

| Practice | The test |
|---|---|
| `reading.py`, `practice.py collect`, `rebuild.py` | `real.py`: the same code, loaded as it is, with five names swapped and the swaps counted. Those three files are pinned by practice and weren't touched |
| `packets.json`, `places.json` | `real_packets.json`, `real_places.json` |
| a script on John's PC that went through Gemini's packets | `drive.py`, which is that script, cleaned up, in the rehearsal and pinned |
| `vectors.py` | `score_once.py`, which uses `vectors.py` and practice's numbers as they are |
| `run/ready.json` | `run/real_ready.json` |

Practice's votes, receipts, penalties and calibration are pinned too, so nothing of them can change. The three programs are the ones that read practice: their setups are taken over with the logs that show them, and every step compares the programs with those setups, file by file. **If a program was updated, nothing is sent.** Then its setup has to be shown again on throwaway messages, with a new commit for dot.

## The reading, on John's PC

WORK is a new folder, OLD is practice's.

1. `python3 real.py rebuild CORPUS WORK` makes the 53 packets from the public corpus and compares them with their pins.
2. `python3 real.py prepare OLD WORK` takes the setups over.
3. `python3 real.py start WORK COMMIT`, with the commit that dot looked at checked out and nothing changed.
4. `python3 drive.py WORK`. Gemini reads everything first, then Claude, then Kimi what they differ on, then every log is read again (the audit). It prints no answer.
5. Back come `setup/`, `replies/`, `receipts/`, `start.json`, `audit.json` and the packets for the third reader. Logs stay on the PC.
6. In the cloud, `python3 real.py collect WORK` checks every receipt and writes `run/test_votes.json` and `run/test_receipts.json`. They are committed before anybody looks.

- **To pause:** a file `WORK/PAUSE` stops it before the next packet. Without it, `drive.py` goes on from there.
- **A reply in another form** goes once to one more new session, as in practice. Twice stops everything.
- **A session that fails**, for instance at a usage limit, stops everything, as in practice. What a log of such a failure looks like isn't known for all three programs, so nothing here decides by itself that no answer was lost. dot and John then decide. As nobody has seen an answer, a new reading from the start would be clean, with a new commit and a new mark.
- **Anything else that is odd stops everything** too: a tool call, a log that is cut short or missing, another system text or model. `WORK/STOPPED` then says why, and nothing more can be sent, audited or collected.
- **It begins once.** `start` leaves a mark on the machine outside WORK, and only the WORK and the commit that it names can go on.
- **Gemini's program** is the very file that its setup was shown with, compared before each packet. No setting can name another one.

## The one scoring, later, with its own yes

On the PC, because practice's numbers and the model are there, and only once the votes are committed:

1. `python3 score_once.py numbers WORK COMMIT`: the sentences' numbers (e5-small-v2, made as for practice) and how well each of the two fits the blank (bert-base-uncased, 240 pairs). Nothing is trained, and nothing comes from the network.
2. `python3 score_once.py score WORK COMMIT`: `score.py`'s and `score_pairs.py`'s reports, as they were calibrated, in `run/real_result.json`.

Each step leaves a mark on the machine before it begins and never begins twice. `settings.json` stops a part that can't be used: too few usable readings, or readers who agree too little. The result then says so, and that part has no score.

The main claim, that the microtheories help, needs both FIRST and SECOND above zero ([PLAN.md](PLAN.md)). In the calibration a strong effect was found in 176 of 200 planted runs, a middling one in 77, and none was claimed in 198 of 200 without one. **So an unclear result wouldn't mean that they don't matter.** FIRST and SECOND use neither model, so dot can work them out again from the votes alone.

**Fixed here, because the plan left it open:** the kinds of the 120 nouns in Part B (`noun_kinds.json`) come from WordNet's first meaning, as for the verbs and nouns of Part A. That makes a beaver a substance, a mole a quantity and a tanner a possession. They stay so, since a rule that is mended by hand could be mended towards a result.

## Checked before this was locked

- `python3 test_real.py` rehearses all of it in a copy with made-up sentences, stand-ins for the three programs and small untrained models: each way to stop, a second start, another program, a pause, a wrong form, the votes, and both steps of the scoring.
- The 53 packets came out of the public corpus again, byte for byte.
- `score_once.py`'s way into BERT gives the same pieces as the usual tokenizer on practice's 40 pairs, and the same numbers in two versions of the library. Only that was looked at, not what the numbers say. It hasn't been run on the test's pairs.
- The scoring takes seconds on random votes for the real items.
