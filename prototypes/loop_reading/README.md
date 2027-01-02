# Two models read the real loops

The code for [this plan](../../docs/proposals/REAL_LOOPS_READING_PLAN.md). **It has only run on made-up loops, with stand-ins for
both readers and for Wikipedia.** Nothing has been sent or fetched, and each step below needs John's yes.

| File | What it does | Where |
|---|---|---|
| `questions.py` | turns the knots of the full graph into questions, and freezes them by hash | John's PC, offline |
| `readers.py` | `probe`: one harmless word from each reader. `read`: all questions, once. `audit`: the answers again, from the logs alone | John's PC, on his plans |
| `editors.py` | `ids`: April's page numbers from the dump, offline. `fetch`: today's parents from Wikipedia, once | John's PC |
| `cuts.py` | from the answers to the links that go, once | the cloud |
| `test_loop_reading.py` | the tests, with a whole rehearsal from graph to list | anywhere |

    python3 -m pytest -q prototypes/loop_reading

- **The plain cases** are 32 pairs with one category under the other and 9 with neither. The first 24 and 6 that are in the graph
  and in no knot are used. The file isn't here until the answers are in. Its hash is
  `273e8bc17cfde58ee15152bb658c118d6dfe0784f98bfbc9c060cfe8d8fd4374`.
- **What stops a reading:** a tool, a log that isn't whole, another model or version than in the probe, an error, or a session
  that was used before. Only a clean answer in another form gets one more session. What was sent and heard is kept in
  `~/loop-reading-1`, and a second run is refused.
- **Codex** doesn't say in its output which model answered. So its own record of each session is read too, and the sessions stay
  in its history on John's PC. The names of its switches come from OpenAI's documentation and haven't been tried. The probe shows
  whether they work, before any question is sent.
- **The bar for the editors' check** goes by the one cut that was chosen, and only by knots whose categories are all known by
  April's page number. How often another cut that's just as good fits, and the knots without a number, are shown apart.
- **A made-up graph of the real size,** 2.6 million categories, took 7 seconds and 0.7 GB once it was read. It gave about 950
  questions and 34 sessions for each reader.
