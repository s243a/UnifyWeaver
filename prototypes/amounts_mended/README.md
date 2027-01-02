# One change to ../amounts after the freeze

It has a folder of its own, because that one is frozen. The freeze is `074ef8aa5a624429d59fa50358751c6b8e70e9a9`. No item, packet, score, rule, weight or line of the codebook changes, and no frozen file.

**What happened.** On January 1, 2027, at 23:16 UTC, the reading stopped at its first packet, `q000` for Gemini. Gemini had answered. `../amounts/reading.py` refused to file the answer, because the message in Gemini's log was not exactly the packet. Three characters were missing from one sentence: U+FEFF, which has no width and no ink, in the coordinates of a place. `agy` leaves it out of what it logs. We can't tell whether it also left it out of what the model got. Everything that can be seen was the same, the log was whole and no tool was used. Nothing else was sent to anybody. Nobody had looked at the answers when this page was written.

Six of the ten packets have that character: `q000` (3), `q001` (6), `q004` (3), `q006` (9), `q007` (3) and `q008` (3). So the same thing would have happened again each time.

**What changes.** `mended.py` does what the frozen scripts do, with these differences:

- **Only that character, and only missing.** If a log doesn't have the packet as it was sent, `mended.py` looks for the packet without some of its U+FEFF, at the places where the packet has them. Anything else that differs still stops everything: a U+FEFF somewhere else, one more of them, or any other invisible character.
- **The reply** is compared with the log as it always was.
- **`q000` isn't sent again.** `mended.py first` files the reply that is there. It works once, and only with the very files of that stop. The hashes of the packet, the try, the log and `STOPPED` are in the script. They come from what the PC printed a few minutes after the stop, before anybody thought of a change: two hashes, and the other two files in full. The reply must be a whole text of that log, in the right form. If it isn't, the stop stays. The audit checks once more that `q000` has the log and the try of that stop. `STOPPED` is kept as `STOPPED.mended`. No other stop can be lifted.
- **The audit.** For each of Gemini's replies, `mended/` in WORK has how many of these characters the packet has and how many were missing. `mended.py audit` reads all the logs again on the PC, where they stay, and must come to the same numbers. Without it, no votes can be collected. The thread for C is read again from its saved copy.
- **C's thread** may also lack only that character, and only in the messages of the packet. Kimi's reply, the writers, the order and the signatures are checked as before.
- **The result says all this by itself**, with the numbers. `mended.py score` adds it, and the audit is committed with the votes.

All other rules of `../amounts/READING.md` stand: one try for each packet, Gemini first, no tool, and a stop after anything else.
