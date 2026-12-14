# Qwen encoder student: harness for phases 1–5

Code for the initial plan in
[`QWEN_CODER_ENCODER_STUDENT_PROPOSAL.md`](../../docs/proposals/QWEN_CODER_ENCODER_STUDENT_PROPOSAL.md)
(#4485). It builds on the designs in #4474 (resident training loop) and
#4478 (embedding-student predicates). Those two PRs contain design
documents only, so this harness stubs the pieces they have not built
yet. They are listed under [Pending](#pending-waits-on-4474--4478).

Everything here runs on CPU with tiny random models and synthetic data,
and the test suite covers it. The real-model paths
(`Qwen/Qwen2.5-Coder-0.5B`, `sentence-transformers/all-MiniLM-L6-v2`)
appear only in the `*_colab.yaml` configs. They are **untested in this
repository**, because the development sandbox has no access to the
model hub.

## Phases

One entry point and one config per phase. Every entry point takes the
same arguments:

```
python phaseN_*.py --config configs/phaseN_<cpu_tiny|colab>.yaml \
                   [--device gpu|cpu] [--data PATH] [--output-dir DIR] \
                   [--allow-private-local]
bash run_all.sh <cpu_tiny|colab> [same arguments]     # phases 1-5, stops at the first failure
```

`--device` is the existing `--device gpu|cpu` runner option. There is
no other placement option.

| Phase | Entry point | What it does | Status |
| --- | --- | --- | --- |
| 1 | `phase1_frozen_compare.py` | MiniLM fp16-vs-fp32 control, then the Qwen fp16 health check (max \|hidden\| per layer vs 65,504, fp16/fp32 cosine ≥ threshold, non-finite sets the sticky flag). Picks the dtype (fp16 if healthy, else fp32). Reports cosine spread with and without centering. Runs the contract ablation within a trial budget, chosen on validation KL. Compares frozen Qwen with frozen MiniLM on held-out KL using the win rule, with secondary metrics alongside. Writes `delta.json` (δ = 2 % of frozen fp16 Qwen's validation KL, or an absolute value) | built, CPU-tested |
| 2 | `phase2_quant_grid.py` | {fp16, NF4} query encoder × {fp16, NF4} folder table. Each cell is tested for non-inferiority against fp16/fp16 (upper bound of the paired-bootstrap 95 % CI on the KL increase < δ). Secondary metrics are reported separately. Recommends QLoRA's candidate table | built, CPU-tested (bitsandbytes NF4 runs on CPU here) |
| 3 | `phase3_slot_layer.py` | Step B or the slot layer: **not run**. Writes `not_run` with pointers | stub (#4478) |
| 4 | `phase4_runner_checks.py` | Sampler export; runner parity against a minimal reference; `report_every` invariance; determinism (spread measured, fails beyond a declared tolerance); step 0 equals frozen and frozen-table parity in every dtype phase 5 trains in, the table checked against an independent path (one text at a time, the library's own hidden states, NumPy pooling); LoRA gradient order (B first, then A); checkpointing with the input-gradient hook plus a negative control without it; QLoRA step 0, table parity and gradient order in phase 5's compute dtype; CPU baseline (GPU only). Statuses are passed / failed / skipped / pending; it passes only if every required check ran and passed | built, CPU-tested |
| 5 | `phase5_tuning.py` | Frozen baselines rerun in the runner under AdamW. Then LoRA-fp16 at rank 8 on q/v, and the matched LoRA on MiniLM. Then QLoRA, tested for non-inferiority. Then rank 8 vs rank 64 on q/v (win rule). Rank 64 on all seven projections runs only if rank 64 wins. The 5.5 variants are pending | built, CPU-tested at tiny scale |
| 6 | — | **Deferred.** Full fine-tune, shared tower with full gradient. No code | deferred (needs dot's agreement) |

**Phases build on each other** (`from_previous: true`, the default):
phase 2 takes the selected contract, the dtype and δ from this run's
phase 1 outputs; phase 5 takes those plus QLoRA's candidate table from
phase 2. A missing output fails the phase, so nothing depends on hand
edits. δ is locked: phase 1 refuses to overwrite an existing
`delta.json`, and the sha256 of `delta.json` goes into every phase 2
and phase 5 record. `from_previous: false` takes `delta.absolute`,
`dtype` and `tuning.qlora_table` from the config instead.

**Exit status.** A phase exits non-zero if a required check fails, if
NF4 cannot run and `allow_standin` is false, if its inputs from an
earlier phase are missing, or if the sticky error flag is set. Phase 1
falling back to fp32 after a failed fp16 health check is a recorded
outcome (`fallback` and `fp16_health_flag` in `result.json`), not a
failure, so it exits 0; forcing `dtype: fp16` with a failed check
exits 1.

**Rank changes hold alpha/r fixed** when `lora.alpha_over_rank` is set
(the configs use 2, so rank 8 gets alpha 16 as in #4478's sketch, and
rank 64 gets alpha 128); the record's `tune.held_fixed` says which was
held. A contract with a middle layer `k` adapts only blocks 1..k (the
forward stops at k), so no adapter is dead weight.

**Fitted tensors** (student strengths, and for tuned runs the adapter)
are written as safetensors under `phaseN/fitted/<run>_s<seed>/`, with
their sha256 in the run record's `fitted` field.

## Data, privacy and Colab

**The default is synthetic data**, generated in-process from a seed.
The `data:` section of every config defaults to it.

**A dataset file** (for example the public Pearltrees subset John
supplies) is passed with `--data PATH` or `data: {kind: json, path: ...}`.
The file is in the format `qes.data.Fixture.to_json()` writes, with this
top-level manifest field:

```json
{ "visibility": "public", "folders": [...], "queries": [...], "source": {...} }
```

- `visibility` is `"public"` or `"private"`. A separate agent on John's
  PC builds the dataset and sets this field after it has verified what
  is actually public. The runner only takes a path.
- **The guard** (`qes/privacy.py`) reads only this declared flag. It
  does **not** scan the content: earlier automated privacy flagging
  produced many false positives. It **fails closed**:
  - `"visibility": "public"`: allowed everywhere;
  - anything else (private, missing, misspelt): refused, unless the run
    passes `--allow-private-local` (or `QES_ALLOW_PRIVATE_LOCAL=1`)
    **and** no hosted notebook is detected. On Colab or Kaggle it is
    refused even with the opt-in.
  - `QES_ASSUME_COLAB=1` forces the hosted behaviour (a dry run).
- The dataset hash covers folders, queries, splits and visibility, not
  the file path; the raw file's sha256 is recorded separately
  (`fixture.file_sha256`).
- **Public and private runs are separate.** Outputs, and the cache of
  tiny test models whose tokenizers are trained on the dataset's texts,
  go to `<output_dir>/<visibility>/`. A marker file pins each
  directory's visibility, and writing a run of the other visibility
  there is refused. Every frozen table and the teacher-distance table
  carry the dataset's hash and visibility, and a run refuses tables
  built from another dataset. In a public run, the folder labels,
  centroids and teacher tables therefore all come from the same public
  dataset.
- The same code trains **two models**: a public-only one that can be
  shared, and a full-data one that stays private.
- **The run record shows which inputs were used. It does not by itself
  make a checkpoint safe to publish.**

**Google Drive.** By default nothing is mounted: copy just the dataset
file into the Colab VM by explicit path (step 3 below). The scripts
never mount Drive themselves (a mount made from a `!python` subprocess
cannot reach the notebook). If John wants Drive, he sets
`colab.mount_drive: true` in the configs and mounts it in a notebook
cell:

```python
from google.colab import drive
drive.mount("/content/drive")
```

With a mount, **any code in the notebook, including the agent driving
it, can read all of Drive.** Every run records whether
`/content/drive` is mounted, and refuses to run while it is mounted
and `mount_drive` is false. Optionally, set `colab.dataset_sha256` to
the dataset file's sha256; the run then checks it.

**Sharing a notebook can share its saved outputs.** Clear all outputs
before sharing a notebook, or do not share it.

### Running on Colab

No logic lives in the notebook. Every step is a shell command:

1. **Runtime:** GPU (T4 or better). Each phase is one command.
2. **Install** (the code is on branch `claude/qwen-student-impl` until
   it merges; better, check out the exact commit you were given):
   ```
   !git clone --branch claude/qwen-student-impl https://github.com/s243a/UnifyWeaver.git
   %cd UnifyWeaver/examples/qwen_encoder_student
   !git checkout <commit>        # optional: pin the exact commit
   !pip install -q -r requirements-colab.txt
   ```
   `requirements-colab.txt` leaves Colab's own torch in place. The torch
   version used is written to every run record.
3. **Data (optional; the default is synthetic).** Copy in only the
   prepared file, for example upload it with the file browser and
   `!mkdir -p /content/data && mv <file> /content/data/`, or
   `!wget -O /content/data/subset.json <url John gives>`.
   Its manifest must say `"visibility": "public"`.
4. **Run all phases**, stopping at the first failure, then archive:
   ```
   !bash run_all.sh colab                                  # synthetic data
   !bash run_all.sh colab --data /content/data/subset.json # John's public subset
   ```
   `run_all.sh` uses `set -euo pipefail`. Separate `!python` lines would
   not stop on a failure, so do not use them for an unattended run.
5. **Outputs:** `outputs/<visibility>/phaseN/`:
   - `result.json`: verdicts and intervals;
   - `runs/*.json`: one run record per training run;
   - `fitted/`: student and adapter tensors (safetensors);
   - `tables/*.npy` with `*.manifest.json`: frozen tables;
   - `sampler/`: phase 4's export;
   - `config_used.json`.

   `run_all.sh` ends by writing `outputs/qes_<visibility>_<time>.tgz`
   (without the model cache). Download it before the VM goes away, and
   do not keep the notebook's outputs in a shared notebook.

Things to check in the Colab configs before a real run:

- `revision: main` is accepted so the run needs no hands-on step. The
  record then stores the resolved commit, with `revision_pinned: false`.
  Pin a 40-character commit once one is chosen.
- `sha256: null` means the weight hash is computed and recorded but not
  verified.
- `tolerance_fp32`, `tolerance_fp16` and `determinism_tolerance` in
  `phase4_colab.yaml` are placeholders. Measure them, then write the
  values down (#4474's rule). Phase 4 records the measured spreads.
- Phase 4 holds at most two model copies at once (encoders are released
  after each check). Whether it fits the local 6 GB card with the real
  model is unmeasured.

## Local runs and tests

```
pip install -r requirements.txt     # CPU torch is enough (PyPI torch pulls CUDA wheels)
cd examples/qwen_encoder_student
python -m pytest -q tests           # about 1-2 min on CPU; no downloads
python phase4_runner_checks.py --config configs/phase4_cpu_tiny.yaml
```

The tests build tiny random Qwen2 and BERT models from configs, with
tokenizers trained on the synthetic texts, cached under `$QES_CACHE`.
Without torch, transformers and peft installed, the model tests skip
and the NumPy tests still run.

## Layout

`qes/` holds the library. The phase scripts are thin wrappers around
`qes/harness.py`.

| Module | Contents |
| --- | --- |
| `contract.py` | The encoder contract. Forward hooks on the chosen layer only, with every block's \|max\| optional for the health check. `final_norm` handling, `last_token` and `mean` pooling, left and right padding with position IDs, the end-of-text rule, truncation, prefix and template. Pooling, centering and L2 run in fp32 |
| `tables.py` | Frozen encoders. One centering vector per role, from training texts only. Tables with manifests (dataset hash and visibility, contract hash including the centering hashes, quantization, truncation fraction, token-table hash). Cosine spread |
| `models.py` | Model sources: `checkpoint` (hub or local) or `tiny_random`. Loads the base model only, never a language-model head. Weight and tokenizer hashes |
| `quantize.py` | bitsandbytes NF4, and a labelled **stand-in** (fake NF4 codebook quantization), which a test checks bit-exact against bitsandbytes without double quantization |
| `health.py` | The fp16 health check |
| `data.py` | Fixtures with a three-way split made by the provider, exact int32 tree distances (super-root rule of `anc_spec_dist/4`), the teacher |
| `sampler.py` | The sampler-only export, `[steps, B]` int32, hashed |
| `runner.py` | The PyTorch runner: frozen, LoRA or QLoRA, query side only. SGD or AdamW with per-group learning rates. Evaluation at `eval_at`. Sticky error flag |
| `reference.py` | A **minimal** NumPy reference of #4474's SGD step, used for the parity check |
| `adapters.py`, `lora_checks.py` | LoRA via PEFT (`roles: [query]` only), and the gradient-order check |
| `stats.py` | Paired bootstrap, the non-inferiority rule, the win rule, δ |
| `record.py` | The run record (every field in the proposal) |
| `privacy.py`, `cli.py` | The data guard (fails closed), per-visibility outputs and model cache, the Drive-mount check, the spec hash, reading earlier phases' outputs |
| `stubs.py` | What waits on #4474 or #4478 (below) |

## Pending (waits on #4474 / #4478)

Each raises `NotImplementedError` or is reported as pending, with a
pointer (`qes/stubs.py`):

- **Parity with #4474's JAX loop.** The loop is not built. Parity is
  checked against `qes/reference.py`, a minimal NumPy reference written
  for this purpose.
- **The JAX sampler draw** (`prng: jax_threefry`). #4474 has not
  specified the key split and draw. The export uses NumPy PCG64 and
  records that.
- **SWI replay** after the encoder (#4478, "What SWI can still check").
  There is no `frozen_vector/2` reader or lowered step A yet.
- **Step B, `node_vec` and the slot layer** (#4478, "Options for the
  mixing layer"). None of them is chosen yet, and the tensor parameters
  do not exist.
- **Tensor `fitted/3` facts.** Run results are JSON for now.
- **`dm_spec_hash/2`.** It does not cover the new terms. The record
  hashes the phase config instead and labels it as a stand-in.
- **Shared tower** (`roles` other than `[query]`). Gated by the
  proposal.
- **Full fine-tune.** Phase 6, deferred.
