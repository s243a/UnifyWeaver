# How the readers are run

Two readers each read every packet once, in a new session for each packet that is given the packet and nothing else. A is Claude, B is Gemini, and C is a new Claude that gets only the items on which A and B differ. The setup follows [the one that dot reviewed for the parent ballot](https://github.com/s243a/UnifyWeaver/pull/4676). It needs John's PC, because both programs are signed in there.

**What counts is the setup that the programs' own logs show, not what a reader says about itself.** Nobody opens, counts or compares an answer before all votes are committed.

## What a session may have been given besides the packet

- **Claude:** the account's email address, the date and the program's own built-in text. No tool, server, skill, note, memory or setting.
- **Gemini:** the program's own text, the list of its tools, and John's one global note on how to write git commits, because `agy` 1.6.0 can't leave these out for one session. First it has to be shown from the program's files that this is all, that nothing is searched, remembered or carried over by itself, and that the log has every tool call, asked for or run. If that was shown for the parent ballot with the same version and settings, that is enough.

None of it says anything about this test. The two surroundings are not the same, and the result will say so. If this can't be shown for Gemini, nothing is sent, and another judge is chosen with John before anybody reads.

## Steps

WORK is a folder outside any repository, with `packets/` in it. Use this commit's `reading.py`, which needs only Python. It writes every try down before anything is sent, checks the packet by hash each time, and never sends a packet that has a try without a receipt.

1. `python3 reading.py check WORK`: the packets are the frozen ones.
2. `python3 reading.py setup WORK claude`: one throwaway session, to see that Claude Code is signed in and starts clean. Its version and model bind all later ones.
3. **Gemini's setup.** One throwaway session in `agy`, started in a new empty folder exactly as the packets will be, with a message that has nothing to do with the test. Use a second one if it takes that to show that a tool call is logged. Copy what shows the setup into `WORK/logs/` under plain names. Write `setup.json` with exactly:
   - `program` (`gemini`), `version`, `model`, `session`, `command`, `tools_offered` (a number), and `given`: what a session gets besides the packet, in words;
   - `evidence`: each file and its SHA-256;
   - `attest`: the sentence `BY_READER_OF_SETUP` in `packets.py`, and only if it is true;
   - `probe_log`, `probe_sent`, `probe_reply`: that session's log, message and reply, to see that later logs can be checked by machine.

   Then `python3 reading.py setup WORK gemini setup.json`. Nothing in it may name the account or its address. **If this can't be shown, stop.**
4. **Gemini first, one packet after the other.** `python3 reading.py send WORK q000` names the file. Send it whole, as the only message of a new `agy` conversation in a new empty folder, with the same model. Approve no tool. Save the reply as it came and the whole log (`transcript_full.jsonl`), and **read that log to its end**. Write `said.json` with exactly `reply_file`, `log_file`, `log_sha256`, `version`, `model`, `session`, `tools_offered`, `tool_calls` and `attest`, the sentence `BY_READER_OF_LOG` in `packets.py`, if it is true. Then `python3 reading.py file WORK q000 said.json`.
5. **If a log shows a tool call, asked for or run, or is missing or cut short, file it as it is. Everything stops there**, with no second try and no answer filled in, and Claude's packets are not sent.
6. When all of Gemini's are in: `python3 reading.py claude WORK q000 A`, and so on, one after the other.
7. Send back `setup/`, `replies/` and `receipts/`. `logs/` stays on the PC, because it holds account details.
8. `result.py third` makes the packets for C. `python3 reading.py claude WORK t000 C`, and so on. The script makes them again from the first two replies and sends nothing else.

- **Form:** one line for each item, in order, like `12 yes`, and nothing else. `reading.py` checks only that. A reply in another form is kept, and the packet goes once to one more new session, by the same command. Never a third time, and never because of what an answer says.
- **A try without a receipt**, for instance because a program failed or took more than 30 minutes, is never sent again. It stops the whole reading, not just that packet, and so does a setup that fails: nothing more is sent before dot and John have been told. No other judge takes over once a packet was sent.
- Nobody corrects, completes or explains an answer. No setting or profile is changed.

`run/receipts.json` will have what each setup was, and for each try the program, its version, the session, the time, and the hashes of the packet, the reply and the log. The names of the models are kept with the logs, and the setup's hash binds them.
