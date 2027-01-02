# Steps for the PC, after the stop on January 1

Why, and what may be different now, is in [`../amounts_mended/README.md`](../amounts_mended/README.md). The rules and steps of [`STEPS.md`](STEPS.md) stand but for that. The same turn-taking too: never beside another reading or a timed run.

1. A clean worktree at this branch's new commit. The same WORK as before, with its packets, setups, log and reply. Nothing in it is deleted. `claude --version` and `agy --version` must be those of the setups. If one isn't, send nothing and say so.
2. In `../amounts`, `python3 reading.py check WORK`: "10 packets, as frozen".
3. **`q000` for Gemini is not sent again.** Write its `said.json` for the reply and the whole log that are there, as it would have been, and only if its `attest` is true. Then, in `../amounts_mended`, `python3 mended.py file WORK q000 said.json`. It must say "q000_B filed" or that the form is wrong. Anything else: stop and say so.
4. Gemini, `q001` to `q009`, as in step 6 of `STEPS.md`, but file each with `mended.py file` in place of `reading.py file`. Any check of your own that compares the transcript with the packet may also leave out U+FEFF, and nothing else.
5. Claude, `q000` to `q009` with A, with `reading.py claude`, as in step 7.
6. Print as in step 8, and add `mended/` and `STOPPED.mended`.
