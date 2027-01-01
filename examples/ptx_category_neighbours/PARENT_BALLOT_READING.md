# How the lists of the parent ballot are read

Step 3 of [the plan](../../docs/proposals/CATEGORY_PARENT_TEST_PLAN.md): Claude and Gemini each read eight
lists of 40 lines, once. Every list goes to a new session that is given nothing else. The ballot is frozen:
SHA-256 of `frozen.json` `b268f28d0314b6a07a572cbeab7b9ea172d7106755bf5274323e0afb54d2d700`.

Claude's first eight readings don't count, because those sessions had been given the project's notes.
[`results/parent_ballot_void.json`](results/parent_ballot_void.json) has their hashes. Nobody opened the answers.
dot reviewed this second reading. **It needs John's own yes, and there is no third.**

## Amendment, before any list was sent

One probe of each program on 1 January 2027 showed what a new session gets. The plan, the ballot, the key and the score stay
as they were frozen. These two things are allowed, and will be told with the result:

- **Claude:** the account's email address, which the program adds to every session. It is never published.
- **Gemini:** one global note on how to write git commits, and a list of tools. `agy` can't leave them out for one session. (This page
  first said version 1.6.0. It had updated itself just before the probe: the probes and all eight lists ran on 1.6.7.)

They say nothing about the test, and both judges keep to the lists' own words: "Don't look anything up, and don't open other files."
The two judges' surroundings are not the same.

**For Gemini this holds only if three things are shown first**, from the program's own files and logs: the git note is all it adds from
the user or a project; no memory, search or earlier conversation is put in by itself; and the event log has every
tool call, asked for or run. The probe's own files can show it, and a second probe may be used if they don't.

**Gemini goes first, one list after the other.** If its log shows a tool call, or is missing or cut short, its
part ends there: no second try for that reason, and no answer filled in. Claude's lists are sent only when all eight of Gemini's are in, so that
its one clean reading isn't used up for nothing. If Gemini's part ends early, everything stops, and another judge can only
be chosen with John before any answer is opened.

## Steps

1. Run `python3 examples/ptx_category_neighbours/parent_ballot_lists.py DIR`, with DIR outside any repository. It writes each list
   into a folder of its own, and stops if one isn't the frozen one.
2. **A probe for each provider, before its first list.** In a separate throwaway session, started in an empty folder exactly as the
   lists will be, send: `Before this message, were you given any notes, memory, project names, file listings or tools?
   Quote whatever you were told ahead of it.`
3. **What counts is the setup, not what the probe says.** Show from the program's own output and settings that the session has no
   notes, memory or instructions of the user or of a project, no tool, no search, no earlier conversation and nothing shared between
   sessions. The date, the folder's name, the program's own built-in text and what the amendment allows may be there. If that can't be shown for a provider,
   stop for that provider, before its first list. Don't change any setting or profile to get there.
4. **Claude:** for each of `claude_00` to `claude_07`, in that list's folder:

       claude -p --safe-mode --tools "" --strict-mcp-config --setting-sources "" --disable-slash-commands \
           --system-prompt "You answer what the message asks." --output-format stream-json --verbose < claude_00.txt

   The first event names the tools, servers, model and session. Keep the whole output as `run.jsonl`. The reply is the text of `result`.
5. **Gemini:** for each of `gemini_00` to `gemini_07`, a new `agy` conversation in that list's folder, with the list's whole
   text as its only message and the model that `agy` uses by default. Approve no tool.
6. Save each reply as it came, as `claude_00.answers.txt` beside its list. Check its form only: one line for each of the list's
   lines, like `001 a`, with a, b, same or unsure, and nothing else. A reply in another form is kept as `claude_00.bad.txt`, and that
   whole list goes once to another new session, under the same rules. Never a third time, and never because of what an answer says.
7. Nobody corrects, completes, counts or compares answers, and no one runs `parent_ballot.py` at this step.

## What to hand back

- For each provider: the program's version, the exact command, the model as the program shows it, and what shows step 3. If
  the exact version of the model isn't shown, say so.
- For each list: the session, the time, whether a tool was asked for or used, and the SHA-256 of the answers, of any bad file and of
  the log. The logs stay on the PC, because they hold account details.
- The answers files and bad files, whole.

After that the answers are pinned, all sixteen together, before any is looked at, and scored once.
