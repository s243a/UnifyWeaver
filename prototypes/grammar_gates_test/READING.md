# How the practice reading is run

Two readers each read all 11 packets of practice once, in a new session for each packet that is given the packet and nothing else. **A is Claude and B is Gemini. C is Kimi or Grok**, as John picks, and gets only the items that A and B differ on. It needs John's PC, because the programs are signed in there. `reading.py` is the runner of [#4753](https://github.com/s243a/UnifyWeaver/pull/4753), which dot reviewed there, with this test's packets and a third program in it.

**What counts is what the programs' own logs show, not what a reader says about itself.** Nobody opens, counts or compares an answer before the votes are committed.

Practice only: 498 clauses in ten packets and 40 written sentences in one. The packets of the test can't be written yet.

## What a session may have been given besides the packet

| | Given | How that is shown |
|---|---|---|
| Claude | the account's email address, the date, the program's own text | its log lists tools, servers and skills: all must be empty |
| Gemini | the program's own text, the list of its tools, John's one global note on commit messages | from its files and logs, by whoever runs it, as for #4753 |
| Kimi, in `pi` | what `pi` adds by itself, such as the date and the folder's name | its log holds the one message it got, which must be the packet, and any tool that was used. It does **not** list the tools on offer: the command turns all of them off |
| Grok, in its own program | what it adds by itself, such as the date and the folder's name | its log lists tools, servers and skills: all must be empty. It does **not** hold the message it got |

Kimi and Grok run in an empty folder, with an empty home folder, with nothing of John's settings, and with a sign-in folder of their own. Each of the two has one thing that its log can't show, and the result will say which.

The commands for Kimi and Grok were written from the two programs' documentation ([pi](https://unpkg.com/@earendil-works/pi-coding-agent@1.5.2/docs/cli.md), [Grok](https://docs.x.ai/build/cli/headless-scripting)). **Neither has been run as a reader.** `pi` with John's Kimi subscription did run once on the PC, on Dec 19, as a coding agent with tools. So step 3 is where it shows whether they start clean. If one doesn't, nothing has been sent yet, and John picks again.

## Steps

WORK is a folder outside any repository, with `packets/` in it. `reading.py` needs only Python. It writes every try down before anything is sent, checks all that is pinned each time, and sends nothing more once a try has no receipt.

1. `python3 reading.py check WORK`: the 11 packets are the pinned ones.
2. `python3 reading.py setup WORK claude`: two throwaway sessions, to see that it is signed in and starts clean.
3. **The third reader's setup.** `WORK/local.json` says where things are on this PC, and is never committed:

   ```
   {"kimi": {"folder": "pi's own folder for this", "model": "kimi-coding/...", "extension": "folder of the Kimi plugin", "region": "global"},
    "grok": {"folder": "Grok's own folder for this", "model": "..."}}
   ```

   Only the one that John picked is needed. The folder holds the program's sign-in, and any new sign-in is John's to do. Then `python3 reading.py setup WORK kimi`, or `grok`.
4. **Gemini's setup**, by hand as in step 3 of [#4753's instructions](../how_long/READING.md), with the two sentences `BY_READER_OF_SETUP` and `BY_READER_OF_LOG` of this folder's `reading.py`. Then `python3 reading.py setup WORK gemini setup.json`.
5. `python3 reading.py pin WORK kimi` (or `grok`) writes `run/ready.json`: who the three readers are, each program's version, and the hashes of each setup (which names the model), the 11 packets, the settings, the codebooks, the items and this code. **Commit it, and dot looks at it. Only then is the first packet sent.** From here on nothing in it can change, or nothing more is sent.
6. **Gemini first, one packet after the other.** `python3 reading.py send WORK practice_a000` names the file. Send it whole, as the only message of a new conversation in a new empty folder. Approve no tool. Save the reply as it came and the whole log, and **read that log to its end**. Write `said.json`, then `python3 reading.py file WORK practice_a000 said.json`.
7. Then Claude: `python3 reading.py ask WORK practice_a000 A`, and so on.
8. `python3 reading.py third WORK` makes the packets for C by machine and prints only how many: the clauses that A and B answer differently, and the sentences where they are more than 30 points apart. `python3 reading.py ask WORK practice_ta000 C`, and so on.
9. Send back `setup/`, `replies/`, `receipts/` and `packets/`. `logs/` and `local.json` stay on the PC.
10. `python3 practice.py collect WORK` checks every receipt again and writes the votes and receipts. Commit them. The world answers of Part B (common, odd, impossible) are kept beside the votes, and no score uses them.
11. `python3 practice.py settle WORK vectors.json` picks the penalties once, and ties them by hash to those votes, receipts and settings in `run/settled.json`. It stops by itself where `settings.json` says so. That file is committed before any verb of the test is judged. It needs the sentences' numbers from BERT, which are a later step with its own yes.

- **Form:** one line for each item, in order, and nothing else. A reply in another form is kept, and the packet goes once to one more new session. Never a third time, and never because of what an answer says.
- **A tool call, or a log that is missing or cut short, stops everything**, with no second try.
- **A try without a receipt**, for instance because a program failed or took more than 30 minutes, stops everything too, until dot and John have been told.
- Nobody corrects, completes or explains an answer. No setting or profile of John's is changed.
- No other program takes over once a packet was sent.

`python3 test_reading.py` rehearses all of this in a copy, with made-up sentences, replies and stand-ins for the programs.

## What dot is asked to look at, before the first packet

1. `reading.py` and `practice.py`: what changed since #4753 is the third program, `run/ready.json`, the two kinds of packet and the tie to the penalties.
2. Is it enough for Kimi that the command turns the tools off and any use would show, since `pi`'s log doesn't list them? And for Grok that the log doesn't hold the message?
3. Once the setups are shown on the PC: `run/ready.json`.
