# How the readers are run

Three readers, each packet in a new session that is given the packet and nothing else. A is Claude and B is Gemini, on John's PC, where both programs are signed in. C is Kimi, in Slack, and gets only the items on which A and B differ, without what they said. Nobody opens, counts or compares an answer before all votes are committed.

## A and B

Everything in [../how_long/READING.md](../how_long/READING.md) holds, up to its step 7, with the `reading.py` of this folder: what a session may have been given, what the logs must show, Gemini first, one more try only after a reply in a wrong form, and a full stop after anything else that goes wrong. The setup file, the evidence and the sentences to attest are the same.

## C, in Slack

John can ask Kimi to answer a thread in #dot-notes. **Nobody can see there which tools Kimi has, what else it was given or what else it read.** That is weaker than what the logs of A and B show, and the result will say so. What is done about it:

- The packet is a thread of its own. Nothing about this test, such as a prediction or another reader's answer, is posted in that channel from the freeze until the votes are committed. Kimi is asked to read nothing but the thread.
- C decides only what A and B differ on, and only if its answer is one of theirs. The result is given again with all unsettled statements counted as right, and as not right.
- The result says how often C sides with each.

Before the freeze, a practice thread has to show that Kimi answers in the asked form. If it doesn't, or John would rather not, Grok or another reader of another family takes its place, and dot looks at how it is run first. **Without one, the work stops and John decides.** No other judge takes over once a packet was sent.

1. `python3 reading.py setup WORK kimi setup.json`, before the first packet of anybody. `setup.json` has exactly `program` (`kimi`), `version` and `model` (as it names itself, which nobody can check), `session` (the practice thread's timestamp), `command` (how it was asked), `given` (what is known of what it gets, in words), `tools_offered` (-1, for not shown), `evidence` (the saved practice thread and its SHA-256) and `attest`: the sentence `SLACK_SETUP` in `packets.py`.
2. `python3 reading.py post WORK t000` checks the packet, writes the try down and puts its messages in `WORK/slack/t000/`. Post the first as a new thread and the others under it, in order, unchanged. Then John asks Kimi to answer there.
3. Save the whole thread as the Slack tool gives it back, and the reply as it came. Write `said.json` with exactly `reply_file`, `log_file`, `version`, `model`, `session` (the thread's timestamp) and `attest`, the sentence `SLACK_SESSION` in `packets.py`, if it is true. Then `python3 reading.py thread WORK t000 said.json`. It checks that the thread has the packet's own words, in order, and then the reply's.
4. dot compares the filed reply with the thread in Slack, line by line, and says only whether they are the same.

- **Form:** as for A and B. After a reply in another form, the packet goes once to one more new thread. Never because of what an answer says.
- If the thread holds anything else about the items, such as somebody's remark, everything stops and John is told.
