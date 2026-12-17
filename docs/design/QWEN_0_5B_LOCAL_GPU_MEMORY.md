# Qwen2.5-Coder-0.5B on a 6 GB consumer GPU: measured memory and options

**Measured** · 2026-12-14 · Synthetic text only. Context: the Qwen encoder
student proposal (#4485) and its implementation (#4486).

## Summary

- **It fits.** On a GTX 1660 SUPER (6 GB, about 4.1 GiB usable under
  Windows), Qwen2.5-Coder-0.5B runs fp16 inference at a 1.08 GB peak
  and fp16 LoRA training at 1.9–4.3 GiB, with no out-of-memory errors
  and falling loss. No Colab is needed at this model size.
- **fp16 matches fp32.** The fp16 forward check passed for both models:
  lowest cosine 0.999999 (MiniLM) and 0.999970 (Qwen), with no
  non-finite layers.
- **What kept memory low:**
  - LoRA, which trains adapters only (8.8 M of about 494 M parameters);
  - at most about 1,000 tokens per step without gradient checkpointing
    (measured: 4 × 256 and 2 × 512 at 4.3 GiB);
  - gradient checkpointing for larger steps;
  - loading straight to the GPU;
  - checking free GPU memory and RAM before each run.
- **QLoRA 4-bit saved nothing at 0.5B.** About a quarter of the
  parameters are the token embedding, which is not quantized. Use fp16
  LoRA by default, with QLoRA only as a comparison arm.
- **Throughput is flat at about 230 tokens/s from batch 1 up** (fp16
  LoRA r16, no checkpointing). Bigger batches only add memory.

**Definitions used throughout.**
- **Tokens per step** = batch × sequence length: padded tokens in one
  forward/backward pass. No run used gradient accumulation.
- Sweep memory figures are **GiB** (2³⁰ bytes) from
  `torch.cuda.max_memory_allocated/reserved`, measured after the model
  loads. The fp16-check table reports **GB** (10⁹ bytes), as #4486's
  record does.
- Unless a row says otherwise: LoRA rank 16 on all seven projections,
  fp16 base weights, no gradient checkpointing.
- **Too-large runs do not fail; they slow down.** Past the card's
  memory, Windows spills into shared system memory and steps run 2–3×
  slower.
- **Loading straight to the GPU** (`device_map="cuda"`,
  `low_cpu_mem_usage=True`) lowered peak **host RAM** from 2.81 to
  2.50 GiB. GPU memory was unchanged.

## Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1660 SUPER, 6 GB, compute capability 7.5 (Turing; no bf16, no tensor cores) |
| Usable GPU memory | about 4.1 GiB. Windows held about 1.9 GiB, which cannot be freed from WSL. |
| Driver / CUDA | 591.74 / CUDA 13.1 driver; torch built for CUDA 13.2 |
| Host | Windows + WSL2, 9.7 GiB RAM visible to WSL, 5 GiB swap |
| Python | 3.12.16, installed with `uv` beside the system 3.10. #4486's pins need Python 3.11 or newer. |
| Libraries | torch 2.15.0+cu132, transformers 5.27.1, peft 0.22.0, bitsandbytes 0.51.0, accelerate 1.16.0 |
| Model | `Qwen/Qwen2.5-Coder-0.5B` @ `8123ea2e…`: hidden 896, 24 layers, vocab 151,936, tied embeddings |

Two setup notes:
- **`torch.cuda.init()` quirk.** In torch 2.15,
  `torch.cuda.reset_peak_memory_stats(cuda:0)` fails with "Invalid
  device argument" if CUDA has not been initialised in the process yet.
  The same call with no device argument works. #4486's
  `qes/record.py:reset_peak` hits this on its first call. The local run
  worked around it by calling `torch.cuda.init()` first.
- **Hub kernels.** transformers 5 tries to download a rotary kernel from
  the Hugging Face hub. `USE_HUB_KERNELS=0` keeps the built-in code.

## 1. fp16 forward check (#4486 `local_fp16_check`)

256 synthetic texts. fp16 is compared with fp32 by cosine; the
threshold is 0.999.

| Model | Passed | Lowest cos | Mean cos | Max \|hidden\| | Non-finite layers |
|---|---|---|---|---|---|
| MiniLM-L6 (control) | yes | 0.999999 | 0.999999 | 10.5 | none |
| Qwen2.5-Coder-0.5B | yes | 0.999970 | 0.999996 | 1564 | none |

| Model, dtype | Peak allocated | Peak reserved | Load | Encode |
|---|---|---|---|---|
| MiniLM fp16 | 62 MB | 84 MB | 5.0 s | 0.96 s |
| MiniLM fp32 | 121 MB | 157 MB | 0.5 s | 0.14 s |
| Qwen fp16 | **1.08 GB** | 1.15 GB | 14.7 s | 7.4 s |
| Qwen fp32 | 2.10 GB | 2.28 GB | 19.8 s | 2.2 s |

- Phase 1 would pick fp16. The whole check took 56 s.
- fp16 encodes more slowly than fp32 on this card, which is expected
  for the GTX 16 series. It halves the memory.

## 2. LoRA training sweep

**Setup:**
- LoRA rank 16, alpha 32, on all seven projections (q, k, v, o, gate,
  up, down): 8,798,208 trainable parameters.
- Base weights fp16; adapters fp32; fp16 autocast with a GradScaler.
- AdamW, learning rate 2e-4.
- Synthetic text: a fixed set of 32 templated Python snippets. Falling
  loss shows training works, not model quality.
- One configuration per fresh process, run in sequence. Peaks are
  measured after the model loads.
- 40 steps for LoRA and 20 for QLoRA.
- The 1 × 256 row comes from an earlier smoke run.

### fp16 LoRA

| Batch × seq. length | Grad. ckpt | Peak alloc / reserved (GiB) | Step (s) | Tokens/s | Loss first → last |
|---|---|---|---|---|---|
| 1 × 256 | no | 1.87 / 2.00 | 1.14 | 225 | 0.38 → 0.06 |
| 2 × 256 | no | 2.68 / 2.91 | 2.27 | 226 | 0.28 → 0.06 |
| 4 × 256 | no | 4.32 / 4.73 | 4.37 | 234 | 0.26 → 0.04 |
| 2 × 512 | no | 4.34 / 4.73 | 4.45 | 230 | 0.25 → 0.06 |
| 4 × 512 | no | 7.59 / 8.43 ⚠ | 10.2 | 200 | 0.23 → 0.04 |
| 2 × 1024 | no | 7.63 / 8.53 ⚠ | 10.6 | 194 | 0.25 → 0.06 |
| 4 × 512 | yes | 4.60 / 5.39 | 12.3 | 166 | 0.23 → 0.04 |
| 8 × 512 | yes | 8.16 / 9.67 ⚠ | 25.1 | 163 | 0.22 → 0.03 |
| 4 × 1024 | yes | not measured: cut off by the job's time limit | | | |

⚠ means more than the card's 6 GiB. Windows spilled the overflow into
shared system memory: there was no error, but steps ran 2–3× slower.

![Peak GPU memory vs tokens per step](qwen_0_5b_lora_memory_fit.png)

**Measured and predicted.**
- **Measured:** every point in the plot. The fp16 LoRA r16 points are
  without checkpointing: 1 × 256, 2 × 256, 4 × 256, 2 × 512, 4 × 512
  and 2 × 1024. The triangle is 4 × 512 with checkpointing.
- **Predicted:** the line. It is a straight-line fit to the six fp16
  points without checkpointing: about **1.05 GiB + 3.2 GiB per 1,000
  tokens per step**. To stay within the ~4.1 GiB free at the start, it
  predicts about **940 tokens per step without checkpointing**. That is
  a prediction for one pass, not a measured run.
- **The batch 8 × 512 run is not a contradiction.** It was measured
  **with gradient checkpointing** (4,096 tokens per step). It peaked at
  8.16 GiB, above the 6 GiB card, so it spilled into shared memory and
  took 25.1 s per step. It ran, but slowly. It is outside the plot's
  range, and the line does not apply to it because the line is for
  runs without checkpointing.

The plot comes from
[`qwen_0_5b_lora_memory_fit.py`](qwen_0_5b_lora_memory_fit.py).

### QLoRA 4-bit (NF4, fp16 compute, double quantization)

| Batch × seq. length | Grad. ckpt | Peak alloc / reserved (GiB) | Step (s) | Loss first → last | fp16 LoRA, same setting |
|---|---|---|---|---|---|
| 1 × 256 | no | 2.02 / 2.30 | 1.17 | 0.65 → 0.04 | 1.87 GiB, 1.14 s |
| 2 × 256 | no | 3.01 / 3.25 | 2.29 | 0.44 → 0.05 | 2.68 GiB, 2.27 s |
| 2 × 512 | no | 4.99 / 5.36 | 4.51 | 0.41 → 0.05 | 4.34 GiB, 4.45 s |
| 4 × 512 | yes | 4.69 / 5.51 | 12.3 | 0.34 → 0.05 | 4.60 GiB, 12.3 s |

After loading, the model took 0.93 GiB in 4-bit against 0.96 GiB in fp16.

Why QLoRA gave no saving here:
- The token embedding (151,936 × 896 = 136 M parameters, about 28 % of
  the model) is not quantized.
- `prepare_model_for_kbit_training` upcasts the embedding and norm
  layers to fp32.
- At 0.5B, the quantized share is too small to matter. This changes for
  larger models, where the transformer blocks dominate.

### Loading method (host RAM)

fp16 LoRA, 1 × 256, 12 steps. Each method was run twice, alternating,
in fresh processes; the repeats agreed to within 0.02 GiB.

| Load | Peak RSS before load | Peak RSS after load | GPU after load | Training peak (GPU) | Step | Loss |
|---|---|---|---|---|---|---|
| CPU, then `.to("cuda")` | 0.96 GiB | **2.81 GiB** | 0.96 GiB | 1.87 GiB | 1.148 s | 0.834 → 0.065 |
| `device_map="cuda"`, `low_cpu_mem_usage=True` | 0.96 GiB | **2.50 GiB** | 0.95 GiB | 1.85 GiB | 1.148 s | 0.834 → 0.065 |

- The saving is **host RAM**, not GPU memory.
- Most of the remaining ~1.5 GiB above torch's 0.96 GiB startup cost is
  the CUDA libraries, not the model.
- Available RAM before every run was 7.9–8.5 GiB, so RAM was never the
  limit at this size.

## What kept memory low

| Measure | Effect here |
|---|---|
| LoRA: only adapters train | No gradients or optimizer state for about 485 M frozen parameters |
| Batch and sequence size | Activations grow with tokens per step: measured 4.3 GiB at 1,024 tokens without checkpointing |
| Gradient checkpointing | 4 × 512: 7.59 → 4.60 GiB (measured), for about 20 % slower steps |
| fp16 base weights (Turing has no bf16) | Halves weight memory against fp32; adapters stay fp32 under autocast and loss scaling |
| Load straight to the GPU | Host RAM peak 2.81 → 2.50 GiB (measured, fp16 LoRA, 1 × 256) |
| Check before each run | GPU memory in use (`nvidia-smi`) and RAM available (`free`). Kill nothing you did not start. |

**Suggested defaults on this card:**
- fp16 LoRA r16, no checkpointing, up to about 940–1,000 tokens per
  step. Measured: 4 × 256 and 2 × 512, both 4.3 GiB. Predicted by the
  line, not run: batch 16 at the contract's 64 tokens.
- With gradient checkpointing, about 2,000 tokens per step (measured:
  4 × 512 at 4.60 GiB).
- QLoRA only as a comparison arm.
- Watch step time, not out-of-memory errors: spilling shows up as a
  slowdown.

## Going further: a bigger model or a smaller card (untested)

None of the options below were run here. The numbers are arithmetic
estimates, before activations, for about 494 M parameters.

**Full fine-tune with Adam, all in fp32:**

| Part | Bytes per parameter | 0.5B |
|---|---|---|
| Weights | 4 | 1.84 GiB |
| Gradients | 4 | 1.84 GiB |
| Adam first + second moment | 8 | 3.68 GiB |
| **Total** | 16 | **7.36 GiB** |

Mixed precision (fp16 weights and gradients plus fp32 master weights)
does not reduce this total. That is why a full fine-tune does not fit
on this card and LoRA does.

Options, roughly in order of how much they change the training:

| Option | What it saves | Estimate at 0.5B (before activations) | Cost / caveat |
|---|---|---|---|
| 8-bit Adam (bitsandbytes) | Moments 8 → 2 B/param | ~4.6 GiB with fp32 weights and gradients | Small accuracy risk; well established |
| Adafactor | No first moment; factored second moment | ~3.7 GiB | Needs learning-rate care |
| Lion | One moment instead of two | ~5.5 GiB | Different hyperparameters from Adam |
| Fused per-layer update (LOMO, or GaLore's per-layer mode) | Update each layer as its gradient arrives, so the full gradient is never stored | Weights plus one layer's gradient (fp16 weights ~0.9 GiB) | Hooks into backward; LOMO is SGD-like, with no optimizer state |
| GaLore low-rank projection | Optimizer state kept in a low-rank projection of the gradient | Moments shrink with the rank | Periodic SVD cost; full-rank weights still updated |
| Zeroth-order (MeZO) | No backward pass: two forward passes with a shared random perturbation | About inference memory (~1 GiB fp16) | Many more steps; noisy |
| Sparse updates | Train a chosen subset of weights | Proportional to the subset | Choosing the subset |
| CPU offload (optimizer state or weights) | Moves state to host RAM | GPU limited to weights and activations | **Host RAM is the tighter limit here** (9.7 GiB visible to WSL); offload is slower |
| QLoRA for larger models | 4-bit transformer blocks | Pays off once the blocks dominate (≥1.5B) | Embedding stays unquantized; slightly slower steps |
| fp16 weights with loss scaling | Halves weights and gradients | Already used for LoRA here | Overflow risk without a scaler; no bf16 on Turing |

LoRA, sparse and low-rank methods cut **training state**. They do not
cut the **forward pass**: the full model still runs every step, so
weight memory plus activations stay the floor. For a smaller card, the
first levers are fewer tokens per step, gradient checkpointing and
loading straight to the GPU. After that come 4-bit weights for models
whose blocks dominate, or a smaller model.

## Reproducing

- #4486's `examples/qwen_encoder_student/local_fp16_check.sh`, with the
  `torch.cuda.init()` workaround until `reset_peak` is fixed, run under
  Python 3.11 or newer with the PR's pinned requirements.
- The LoRA sweep used a standalone script outside the repo: Hugging Face
  `AutoModelForCausalLM` plus peft `LoraConfig`, synthetic snippets, one
  configuration per process, `torch.cuda.max_memory_allocated/reserved`
  and `/proc/self/status` `VmHWM`. It was not committed.
