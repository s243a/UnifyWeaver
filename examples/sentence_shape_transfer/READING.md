# How the two readers are run

**Done once for the first reading (`shapes1` to `shapes6`, Jan 1, 2027). The second reading has only the two packets `added1` and `added2`;** the last section says what differs.

Gemini and Claude each read all packets once, in a new session for each packet that is given the packet and nothing else. The setup is the one that dot reviewed for [the durations test](https://github.com/s243a/UnifyWeaver/pull/4753) and [the parent ballot](https://github.com/s243a/UnifyWeaver/pull/4676). It needs John's PC, because both programs are signed in there, and John's yes.

**What counts is the setup that the programs' own logs show, not what a reader says about itself.** Nobody opens, counts or compares an answer before all replies are filed. Neither reader sees the other's answers or the earlier ones in `shape_review_v1_development.jsonl`.

## What a session may have been given besides the packet

- **Claude:** the account's email address, the date and the program's own built-in text. No tool, server, skill, note, memory or setting.
- **Gemini:** the program's own text, the list of its tools, and John's one global note on how to write git commits, because `agy` (1.6.7 in the first reading) can't leave these out for one session. First it has to be shown from the program's files that this is all, that nothing is searched, remembered or carried over by itself, and that the log has every tool call, asked for or run. If that was shown for the parent ballot or the durations test with the same version and settings, that is enough.

None of it says anything about this test. If this can't be shown for Gemini, nothing is sent, and dot and John are asked.

## Steps

WORK is a new folder outside any repository. `shape_read.py` needs only Python. It writes every try down before anything is sent, checks the packet by hash each time, and never sends a packet that has a try without a receipt.

1. `python3 shape_review.py make WORK/packets`, then `python3 shape_read.py check WORK`: the packets are the pinned ones.
2. **Gemini's setup.** One throwaway session in `agy`, started in a new empty folder exactly as the packets will be, with a message that has nothing to do with the test. Use a second one if it takes that to show that a tool call is logged. Copy what shows the setup into `WORK/logs/` under plain names. Write `setup.json` with exactly:
   - `program` (`gemini`), `version`, `model`, `session`, `command`, `tools_offered` (a number), and `given`: what a session gets besides the packet, in words;
   - `evidence`: each file and its SHA-256;
   - `attest`: the sentence `BY_READER_OF_SETUP` in `shape_read.py`, and only if it is true;
   - `probe_log`, `probe_sent`, `probe_reply`: that session's log, message and reply.

   Then `python3 shape_read.py setup WORK gemini setup.json`. Nothing in it may name the account or its address. **If this can't be shown, stop.**
3. `python3 shape_read.py setup WORK claude`: one throwaway session, to see that Claude Code is signed in and starts clean. Its version and model bind all later ones.
4. **Gemini first, one packet after the other.** `python3 shape_read.py send WORK shapes1` names the file. Send it whole, as the only message of a new `agy` conversation in a new empty folder, with the same model. Approve no tool. Save the reply as it came and the whole log, and **read that log to its end**. Write `said.json` with exactly `reply_file`, `log_file`, `log_sha256`, `version`, `model`, `session`, `tools_offered`, `tool_calls` and `attest`, the sentence `BY_READER_OF_LOG` in `shape_read.py`, if it is true. Then `python3 shape_read.py file WORK shapes1 said.json`.
5. **If a log shows a tool call, asked for or run, or is missing or cut short, file it as it is. Everything stops there**, with no second try and no answer filled in, and Claude's packets are not sent.
6. When all of Gemini's are in: `python3 shape_read.py claude WORK shapes1`, and so on, one after the other.
7. `python3 shape_read.py finish WORK` checks every file again, the logs too, and writes `manifest.json`. If it refuses, nothing is repaired: dot and John are asked. Then send back `packets/`, `setup/`, `receipts/`, `replies/` and `manifest.json`. `logs/` stays on the PC, because it holds account details.
8. Where the results are counted: `python3 shape_review.py import WORK`, then `gate`. The import makes the same checks with the manifest in place of the logs: every packet, try, receipt and reply, a different session for every try and setup, no file too many, and no stop. It takes both readers or none, and never writes over answers that are there.

- **Form:** the whole table in one reply and nothing else; one code block around it is fine. A reply in another form, a partial one included, is kept, and the packet goes once to one more new session, by the same command. Never a third time, never a continuation, and never because of what an answer says.
- **A try without a receipt, or a second reply in a wrong form, blocks every later packet.** It may be there, for instance because a program failed or took more than 30 minutes. Nothing more is sent before dot and John have been told.
- Nobody corrects, completes or explains an answer. No setting or profile is changed.

## The second reading

It reads the two kinds that replace the awkward ones (`README.md`, the amendment). Everything above holds, with these differences:

- WORK is another new folder. Step 1 is `python3 shape_review.py make WORK/packets v2`, and the packets are `added1` and `added2`. That makes four sessions, besides the throwaway ones for the setup.
- The setup is shown again for both programs, with new throwaway sessions, and both setups are filed before anything is sent. What was found for Gemini in the first reading is enough if its settings are the same.
- Versions, models, number of tools and commands are fixed in `shape_packets_v2.json`: those of the first reading. If a program has updated itself and the fixed version is still installed, that one may be put first in `PATH` for these commands only, with no setting changed. Otherwise **nothing is sent**, and dot and John are told what changed.
- No session of the first reading may come back. `finish` and the import check that.
- Where the results are counted: `python3 shape_review.py import WORK`, then `amended`.
