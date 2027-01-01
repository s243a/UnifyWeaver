# How the readers are run

Two readers each read every packet once, in a new session for each packet that is given the packet and nothing else. A is Claude, B is Gemini, and C is a new Claude that gets only the items on which A and B differ. The setup follows [the one that dot reviewed for the parent ballot](https://github.com/s243a/UnifyWeaver/pull/4676). It needs John's PC, because both programs are signed in there.

**What counts is the setup that the programs' own logs show, not what a reader says about itself.** Nobody opens, counts or compares an answer before all votes are committed.

## What a session may have been given besides the packet

- **Claude:** the account's email address, the date and the program's own built-in text. No tool, server, skill, note, memory or setting.
- **Gemini:** the program's own text, the list of its tools, and John's one global note on how to write git commits, because `agy` 1.6.0 can't leave these out for one session. First it has to be shown from the program's files that this is all, that nothing is searched, remembered or carried over by itself, and that the log has every tool call, asked for or run. If that was shown for the parent ballot with the same version and settings, that is enough.

None of it says anything about this test. The two surroundings are not the same, and the result will say so. If this can't be shown for Gemini, nothing is sent, and another judge is chosen with John before anybody reads.

## Steps

WORK is a folder outside any repository, with `packets/` in it. Use this commit's `reading.py`, which needs only Python.

1. `python3 reading.py check WORK`: the packets are the frozen ones, by hash.
2. **Gemini first, one packet after the other.** Each of `q000`, `q001`, ... goes as the whole and only message of a new `agy` conversation, started in a new empty folder, with the model it uses by default. Approve no tool. Save the reply as it came, and the whole log of that session. Then write `said.json` with `reply_file`, `log_file`, `version`, `model`, `session`, `started`, `tools_offered`, `tool_calls` and `also_given`, and run `python3 reading.py file WORK q000 B said.json`.
3. **If a log shows a tool call, asked for or run, or is missing or cut short, Gemini's part ends there.** No second try for that reason, and no answer filled in. Then everything stops, and Claude's packets are not sent.
4. When all of Gemini's are in: `python3 reading.py claude WORK q000 A`, and so on, one after the other.
5. Send back `replies/` and `receipts/`, with the commands used and what shows step 2's conditions. `logs/` stays on the PC, because it holds account details.
6. `result.py third` makes the packets for C. `python3 reading.py claude WORK t000 C`, and so on.

- **Form:** one line for each item, in order, like `12 yes`, and nothing else. `reading.py` checks only that. A reply in another form is kept, and the packet goes once to one more new session. Never a third time, and never because of what an answer says.
- **A program that fails** before it gives a reply, for instance because it isn't signed in: its log is kept, and nothing is sent again before dot and John have been told.
- Nobody corrects, completes or explains an answer. No setting or profile is changed.

`run/receipts.json` will have for each reply the program, its version, the session, the time, and the hashes of the packet, the reply and the log. The model that each program shows is kept with the logs, and all packets of one program must show the same one.
