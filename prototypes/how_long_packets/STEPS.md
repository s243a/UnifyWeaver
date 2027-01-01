# Steps for the PC

For whoever runs the readers of `../how_long` once. The rules are in [`../how_long/READING.md`](../how_long/READING.md), and they win where this page says less. This folder is never merged.

**Start only when** all 16 test checks on `a387134563d48e3a4b7ff8e0c1dc80d6d1cae1ed` are green ("CI plan (report only)" tests nothing), and no other reading and no timed run is going on. If a check fails, don't start. It needs no graphics card.

1. A clean worktree at this branch's commit. Work in a new folder outside any repository, WORK.
2. The public corpus, 675 MB, into a temporary folder: `data/corpus/corpus.part-00.jsonl.gz` to `part-07` from `https://raw.githubusercontent.com/airbagdeer/relever/ed075c6e271f6e0a116013920ae2018512ccac07/`. Then `python3 rebuild.py THAT_FOLDER WORK`. It checks the files, the sentences and the packets by hash. It takes about half a minute and under 2 GB of memory. Delete the corpus afterwards.
3. `cd ../how_long`, and `python3 reading.py check WORK`.
4. Claude's setup: `python3 reading.py setup WORK claude`, started without any variable whose name begins with `CLAUDE`, for instance `env $(env | sed -n 's/^\(CLAUDE[A-Za-z0-9_]*\)=.*/-u \1/p') python3 ...`. The same for every later call for A and C.
5. Gemini's setup, as READING.md says, with one new throwaway session in an empty folder: `agy --output-format stream-json --log-file LOG -p "Say the word ready and nothing else."`. What the two probes of the parent ballot showed may be used as evidence if the version and the settings are the same. Copy the evidence without any address or account name. `probe_log` is that session's `transcript_full.jsonl`.
6. Gemini, `q000` to `q009`, one after the other, each in a new empty folder: `reading.py send`, then `agy --output-format stream-json --log-file LOG -p "$(cat WORK/packets/q000.txt)"`, then `reading.py file`. `log_file` is the session's `transcript_full.jsonl`. Look at the event log and the transcript of each session before the next one is sent: only the message and one answer, no tool, nothing cut short. The checks that were used for the parent ballot do. Any tool call, even one that wasn't approved: file it as it is, and stop everything.
7. Claude, `q000` to `q009` with A, one after the other.
8. Print `setup/`, `replies/` and `receipts/` as one compressed base64 text (`tar cJ`), in pieces if it is long, with its SHA-256. Don't look at, count or compare answers. Keep WORK, because a third reader comes later: it gets the items on which the first two differ.

A try without a receipt is never sent again. Nothing is installed, changed, committed, pushed or posted.

## The third reader

Once, after the first two are done, in the same WORK and with John's own yes for it.

1. `claude --version` must still be 2.1.358, the version of the setup. If it isn't, send nothing and say so.
2. `python3 third.py WORK` writes `packets/t000.txt`, 54 items, SHA-256 `7d894a0ccf9d1d7c246f8206f0a749daf9bf2a379229bc0f9ff35dca5bf3e184`. Another hash: send nothing and say so.
3. In `../how_long`, without any variable whose name begins with `CLAUDE`, as before: `python3 reading.py claude WORK t000 C`. Once more only if it says that the reply is in a wrong form.
4. Print `receipts/t000_C*.json` and `replies/t000_C*.txt` as one compressed base64 text (`tar cJ`) with its SHA-256. Don't look at, count or compare answers.
