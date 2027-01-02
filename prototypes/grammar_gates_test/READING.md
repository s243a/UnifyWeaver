# How the practice reading is run

Two readers each read all 11 packets of practice once, in a new session for each packet that is given the packet and nothing else. **A is Claude and B is Gemini. C is Kimi or Grok**, as John picks, and gets only the items that A and B differ on. It needs John's PC, because the programs are signed in there. `reading.py` is the runner of [#4753](https://github.com/s243a/UnifyWeaver/pull/4753), which dot reviewed there, with this test's packets and a third program in it.

**What counts is what the programs' own logs show, not what a reader says about itself.** Nobody opens, counts or compares an answer before the votes are committed.

Practice only: 498 clauses in ten packets and 40 written sentences in one. The packets of the test can't be written yet.

## What a session may have been given besides the packet

| | Given | How that is shown |
|---|---|---|
| Claude | the account's email address, the date, the program's own text | its log lists tools, servers and skills: all must be empty |
| Gemini | the program's own text, the list of its tools, John's one global note on commit messages | from its files and logs, by whoever runs it, as for #4753 |
| Kimi, in `pi` | one line of system prompt and the name of the empty folder | its log holds the system message, which must be just that, the one message it got, which must be the packet, and any tool that was used. It does **not** list the tools on offer, so the receipt says -1, not seen: the command turns all of them off. What its provider's own server adds, if anything, can't be seen |
| Grok, in its own program | what it adds by itself, such as the date and the folder's name | its log lists tools, servers and skills: all must be empty. It does **not** hold the message it got |

Kimi and Grok run in an empty folder, with an empty home folder, with nothing of John's settings, and with a sign-in folder of their own. Each of the two has one thing that its log can't show, and the result will say which.

**Kimi was tried on the PC on Jan 1 with one throwaway message**, in `pi` 1.3.0 with the plugin `pi-provider-kimi-code` 0.6.14 and Kimi K3. It got the system line, the folder's name and the message, and answered `ready` with no tool and no second try. The script of that day then stopped, because it took the system message in the log for a tool call. That is mended, and the log's shape is now in the tests. The plugin asks for `pi` 1.5.0 or newer, and it worked on 1.3.0. Nothing was updated. Later that day all three readers were set up as below, each the first time, and 35 logs of the last two readings (19 of Claude's, 16 of Gemini's) passed the checks. Grok's command is written from [its documentation](https://docs.x.ai/build/cli/headless-scripting) and was never run.

**A version's number isn't taken on trust.** Each setup has a hash of all of the program's files, and for Kimi also of Node, the plugin, every package beside it, and everything in its own folder but the sign-in, and the command itself with its model, region and folders. They are worked out again before every packet, and a difference stops the reading. So nothing may be updated on the PC while it runs.

**A log has to be whole.** Claude's opens with what the session was given and closes with its one result. `pi`'s has one exact order of events. Gemini's is two records, the message and the answer. Anything more, such as a second turn or a silent second try by the program, is a stop.

## Steps

WORK is a folder outside any repository, with `packets/` in it. `reading.py` needs only Python. It writes every try down before anything is sent, checks all that is pinned each time, and sends nothing more once a try has no receipt.

1. `python3 rebuild.py CORPUS WORK` makes the 11 packets again from the public corpus (`data/corpus` of [relever](https://github.com/airbagdeer/relever) at ed075c6, 675 MB), since no sentence is in this repository, and `python3 reading.py check WORK` says that they are the pinned ones.
2. `python3 reading.py setup WORK claude`: two throwaway sessions. They have to answer `ready` and `none`, exactly.
3. **The third reader's setup.** `WORK/local.json` says where things are on this PC, and is never committed:

   ```
   {"kimi": {"folder": "pi's own folder for this", "model": "kimi-coding/...", "extension": "folder of the Kimi plugin", "region": "global"},
    "grok": {"folder": "Grok's own folder for this", "model": "..."}}
   ```

   Only the one that John picked is needed. The folder holds the program's sign-in, and any new sign-in is John's to do. Then `python3 reading.py setup WORK kimi`, or `grok`.
4. **Gemini's setup**, by hand as in step 3 of [#4753's instructions](../how_long/READING.md), with the two sentences `BY_READER_OF_SETUP` and `BY_READER_OF_LOG` of this folder's `reading.py`, with `sessions` (a list) in place of `session`, and with the evidence in `WORK/logs/`, named from WORK (`logs/...`). Then `python3 reading.py setup WORK gemini setup.json`.
5. `python3 reading.py pin WORK kimi` (or `grok`) writes `run/ready.json`: who the three readers are, each program's version, and the hashes of each setup (which names the model and its files), the 11 packets, the settings, the codebooks, the items and this code. **Commit it, and dot looks at it.**
6. `python3 reading.py start WORK COMMIT`, with the whole hash of the commit that dot looked at. It has to be the one that is checked out, with nothing changed. Nothing can be sent without this, or from any other commit.
7. **Gemini first, one packet after the other.** `python3 reading.py send WORK practice_a000` names the file. Send it whole, as the only message of a new conversation in a new empty folder. Approve no tool. Save the reply as it came and the whole log, and **read that log to its end**. Write `said.json`, then `python3 reading.py file WORK practice_a000 said.json`.
8. Then Claude: `python3 reading.py ask WORK practice_a000 A`, and so on.
9. `python3 reading.py third WORK` checks all of A's and B's receipts and replies, makes the packets for C by machine and prints only how many: the clauses that A and B answer differently, and the sentences where they are more than 30 points apart. `python3 reading.py ask WORK practice_ta000 C`, and so on. Each time, everything of A and B is checked again first.
10. `python3 reading.py audit WORK` hashes every log and reads it again, those of the setups and of a wrong first reply too. Each has to give its receipt and reply again. It writes `audit.json`, which has hashes only.
11. Send back `setup/`, `replies/`, `receipts/`, `packets/`, `start.json` and `audit.json`. `logs/` and `local.json` stay on the PC.
12. `python3 practice.py collect WORK` checks every receipt again, and that the audit is of these files, and writes the votes and receipts. Commit them. The world answers of Part B (common, odd, impossible) are kept beside the votes, and no score uses them.
13. `python3 practice.py settle WORK vectors.json` picks the penalties once, and ties them by hash to those votes, receipts and settings in `run/settled.json`. It stops by itself where `settings.json` says so. That file is committed before any verb of the test is judged. **It is a later step with its own yes**, because it needs the sentences' numbers from BERT.

- **Form:** one line for each item, in order, and nothing else. A reply in another form is kept, and the packet goes once to one more new session. Never a third time, and never because of what an answer says.
- **A tool call, or a log that is missing or cut short, stops everything**, with no second try.
- **A try without a receipt**, for instance because a program failed or took more than 30 minutes, stops everything too, until dot and John have been told.
- Nobody corrects, completes or explains an answer. No setting or profile of John's is changed.
- No other program takes over by itself, before or after a packet was sent. Kimi can also be reached through Slack, as in the test of amounts, but only if John and dot say so.

`python3 test_reading.py` rehearses all of this in a copy, with made-up sentences, replies and stand-ins for the programs.

## What dot looks at, before the first packet

1. `reading.py` and `practice.py`, since [#4753](https://github.com/s243a/UnifyWeaver/pull/4753).
2. `run/ready.json`, once the setups are shown on the PC.
