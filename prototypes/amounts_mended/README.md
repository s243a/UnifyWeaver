# One change to ../amounts after the freeze

It has a folder of its own, because that one is frozen. The freeze is `074ef8aa5a624429d59fa50358751c6b8e70e9a9`. No item, packet, score, rule, weight or line of the codebook changes, and no frozen file.

**What happened.** On January 1, 2027, at 23:16 UTC, the reading stopped at its first packet, `q000` for Gemini. Gemini had answered. `../amounts/reading.py` refused to file the answer, because the message in Gemini's log was not exactly the packet. Three characters were missing from one sentence: U+FEFF, which has no width and no ink, in the coordinates of a place. `agy` leaves it out of what it logs. We can't tell whether it also left it out of what the model got. Everything that can be seen was the same, the log was whole and no tool was used. Nothing else was sent to anybody. Nobody had looked at the answers when this page was written.

Six of the ten packets have that character: `q000` (3), `q001` (6), `q004` (3), `q006` (9), `q007` (3) and `q008` (3). So the same thing would have happened again each time.

**What changes.** `mended.py` compares a packet with its log as before. If they differ and the packet has U+FEFF, it compares them once more with that one character left out of both. Anything else that differs still stops everything, other invisible characters too. The reply itself must be in the log as it is.

- `q000` isn't sent again. The reply that is there gets filed with its log, in the form in which it came, and only if it passes this check.
- For each packet that needed it, `WORK/mended/` has how many characters were missing and the log's hash. `STOPPED` is kept as `STOPPED.mended`.
- The Slack thread for C is compared in the same way, because Slack may leave the character out too.
- All other rules of `../amounts/READING.md` stand: one try for each packet, Gemini first, no tool, and a stop after anything else.

The result will say that this change was made after the freeze and before anybody read an answer.
