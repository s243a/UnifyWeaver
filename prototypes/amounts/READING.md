# How the readers are run

Three readers, each packet in a new session that is given the packet and nothing else. A is Claude and B is Gemini, on John's PC, where both programs are signed in. C is Kimi, in Slack, and gets only the items on which A and B differ, without what they said. Nobody opens, counts or compares an answer before all votes are committed.

## A and B

Everything in [../how_long/READING.md](../how_long/READING.md) holds, up to its step 7, with the `reading.py` of this folder: what a session may have been given, what the logs must show, Gemini first, one more try only after a reply in a wrong form, and a full stop after anything else that goes wrong. The setup file, the evidence and the sentences to attest are the same.

## C, in Slack

John can ask Kimi to answer a thread in #dot-notes. **Nobody can see there which tools Kimi has, what else it was given or what else it read.** That is weaker than what the logs of A and B show, and the result will say so. What is done about it:

- The packet is a thread of its own. Nothing about this test, such as a prediction or another reader's answer, is posted in that channel from the freeze until the votes are committed. Kimi is asked to read nothing but the thread.
- C decides only what A and B differ on, and only if its answer is one of theirs. The result says how often C sides with each.
- The result also says what comes out with A alone, with B alone and only where they agree, and whether the answer depends on C.

Before the freeze, a practice thread has to show that Kimi answers in the asked form. If it doesn't, or John would rather not, Grok or another reader of another family takes its place, and dot looks at how it is run first. **Without one, the work stops and John decides.** No other judge takes over once a packet was sent.

1. `python3 reading.py setup WORK kimi setup.json`, before the first packet of anybody. `setup.json` has exactly:
   - `program` (`kimi`), and `version` and `model`, each starting with "as it calls itself: ", because nobody can check them;
   - `session` (the practice thread's timestamp), `command` (how it was asked), `given` (what is known of what it gets, in words), `tools_offered` (-1, for not shown);
   - `poster` and `reader`: the Slack ids of who posts the packet and who answers. `signed`: the last line with which a tool signs the reader's posts, or nothing. `dispatch`: the one other message that is allowed in a thread, word for word, or nothing;
   - `evidence` (the saved practice thread and its SHA-256) and `attest`: the sentence `SLACK_SETUP` in `packets.py`.

   It stops unless the practice thread ends with a reply of that reader in the asked form. John's account posts both the packet and the reply, because Kimi has a plugin and no bot of its own. Claude's posts are signed by the tool that makes them, and in the practice thread Kimi's reply was not. So the script can tell that the reply isn't another post of Claude's. **That it is Kimi's rests on John, who asked for it**, and the result will say so.
2. `python3 reading.py post WORK t000` checks the packet, writes the try down and puts its messages in `WORK/slack/t000.1/`. Post the first as a new thread and the others under it, in order, unchanged. It also prints the prompt that John gives Kimi, in a new chat. It is the one from practice. What Kimi tells John at its step 4 goes into `said.json`, as what it calls itself.
3. Save the whole thread as the Slack tool gives it back (its JSON, detailed), and the reply without its signature. Save what Kimi told John at step 4, in its own words. **If it says that it read anything else or used another tool, everything stops.** Write `said.json` with exactly `reply_file`, `log_file`, `told_file`, `address` (the thread's link), `version`, `model`, `session` (the thread's timestamp) and `attest`, the sentence `SLACK_SESSION` in `packets.py`, if it is true. Then `python3 reading.py thread WORK t000 said.json`.
4. The script takes the thread apart into messages, each with who wrote it and when. They must be the packet's messages, in order, from the poster, maybe the one allowed message, and then one reply from the reader with its signature. Words, numbers and punctuation must be the same. Only what Slack changes by itself is set aside: marks for bold, lists, headings and tables, links that it adds, and white space. **Anything else stops everything:** another number, a remark, a second answer, another writer, or a cut thread. The same is checked again from the saved thread when the votes are collected and when they are scored.
5. After all votes are committed and before scoring, dot compares the filed reply with the thread in Slack, and says only whether they are the same. Nobody writes in the thread.

- **Form:** as for A and B. After a reply in another form, the packet goes once to one more new thread. Never because of what an answer says.
