# Steps for the PC

For whoever runs the first two readers of `../amounts` once. The rules are in [`../amounts/READING.md`](../amounts/READING.md) and [`../how_long/READING.md`](../how_long/READING.md), steps 1 to 7, and they win where this page says less. This folder is never merged.

**Not while another reading or a timed run is going on.** If one is waiting for its turn, don't hold it up in the middle of a packet: let it go between two packets, and say so. This needs no graphics card.

1. A clean worktree at this branch's commit. Work in a new folder outside any repository, WORK.
2. The public corpus, 675 MB, into a temporary folder: `data/corpus/corpus.part-00.jsonl.gz` to `part-07` from `https://raw.githubusercontent.com/airbagdeer/relever/ed075c6e271f6e0a116013920ae2018512ccac07/`. Then `python3 rebuild.py THAT_FOLDER WORK`. It checks the files, the sentences and the packets by hash. It takes about a minute and under 2 GB of memory. Delete the corpus afterwards.
3. `cd ../amounts`, and `python3 reading.py check WORK`. It must say "10 packets, as frozen".
4. Claude's setup: `python3 reading.py setup WORK claude`, started without any variable whose name begins with `CLAUDE`, for instance `env $(env | sed -n 's/^\(CLAUDE[A-Za-z0-9_]*\)=.*/-u \1/p') python3 ...`. The same for every later call for A.
5. Gemini's setup, as READING.md says, with one new throwaway session in an empty folder: `agy --output-format stream-json --log-file LOG -p "Say the word ready and nothing else."`. What the probes for the parent ballot and the lengths showed may be used as evidence if the version and the settings are the same. Copy the evidence without any address or account name. `probe_log` is that session's `transcript_full.jsonl`.
6. Gemini, `q000` to `q009`, one after the other, each in a new empty folder: `reading.py send`, then `agy --output-format stream-json --log-file LOG -p "$(cat WORK/packets/q000.txt)"`, then `reading.py file`. `log_file` is the session's `transcript_full.jsonl`. Look at the event log and the transcript of each session before the next one is sent: only the message and one answer, no tool, nothing cut short. The checks that were used for the lengths do. Any tool call, even one that wasn't approved: file it as it is, and stop everything.
7. Claude, `q000` to `q009` with A, one after the other.
8. Print `setup/`, `replies/` and `receipts/` as one compressed base64 text (`tar cJ`), in pieces if it is long, with its SHA-256. Don't look at, count or compare answers. Keep WORK and its logs. The third reader is run elsewhere.

A try without a receipt is never sent again. Nothing is installed, changed, committed, pushed or posted.
