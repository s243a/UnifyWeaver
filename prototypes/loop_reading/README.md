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

- **The plain cases** are 35 pairs where one category is a kind of the other, and 9 with neither. The first 24 and 6 that are in
  the graph and in no knot are used, half of the 24 each way round. They only show that a reader can do this at all. The file
  isn't here until the answers are in. Its hash is `c95246a967d72934528e5b721c5e3f32abe650e52c3810fc3203bd586e77f7ee`.
- **Each step is frozen by itself.** The questions hold the hash of the code that made them, so a fix to the readers leaves them
  as they are. Every step needs a clean checkout of an approved commit and writes each file once.
- **What stops a reading:** a tool, a second turn, another message, a log that isn't whole, an error, a session that was used
  before, or anything else that isn't as in the probe. Only a clean answer in another form gets one more session. What was sent
  and heard is kept in `~/loop-reading-1`, and a second run is refused. `audit` follows the same rules again from the logs alone,
  and allows no other file in the folder.
- **The probe** asks each reader for one harmless word, twice. It fixes the program's file and version, and a hash of everything
  that a session holds before the message. All later sessions have to have the same.
- **Codex** doesn't say in its output which model answered. So its own record of each session is read too, and the sessions stay
  in its history on John's PC. The names of its switches come from OpenAI's documentation, and the form of its record hasn't been
  seen yet. If the probe shows another form, the code is changed and checked before any question is sent.
- **The editors' check** goes by the one cut that was chosen, and only by knots whose categories are all known by April's page
  number and still have April's name. After a renaming an old name can stay behind in a page, so a link can look removed when it
  isn't. Such knots are shown apart. The page numbers have to come from the dump behind the graph: it has to hold every category
  of every knot, and be older than the graph file.
- **A made-up graph of the real size,** 2.6 million categories, took 7 seconds and 0.7 GB once it was read. It gave about 950
  questions and 34 sessions for each reader.
