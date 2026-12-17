"""Peak GPU memory vs tokens per step for Qwen2.5-Coder-0.5B LoRA r16 on a
GTX 1660 SUPER (measured 2026-12-14, synthetic text). Data from
QWEN_0_5B_LOCAL_GPU_MEMORY.md. Writes qwen_0_5b_lora_memory_fit.png.

    python qwen_0_5b_lora_memory_fit.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# (tokens per step, peak allocated GiB): fp16 LoRA, no checkpointing
LORA = [(256, 1.87), (512, 2.68), (1024, 4.32), (1024, 4.34), (2048, 7.59), (2048, 7.63)]
QLORA = [(256, 2.02), (512, 3.01), (1024, 4.99)]          # 4-bit NF4, no checkpointing
LORA_CKPT = [(2048, 4.60)]                                # fp16 LoRA + gradient checkpointing
CARD_GIB = 6144 / 1024                                    # 6 GiB physical
FREE_AT_START_GIB = (6144 - 1986) / 1024                  # Windows held ~1.9 GiB at the start


def main():
    x = np.array([a for a, _ in LORA], float)
    y = np.array([b for _, b in LORA], float)
    k, c = np.polyfit(x, y, 1)
    fit_tokens = (FREE_AT_START_GIB - c) / k
    print(f"fit: {c:.3f} GiB + {k * 1000:.3f} GiB per 1000 tokens")
    print(f"tokens per step under {FREE_AT_START_GIB:.2f} GiB free: {fit_tokens:.0f}")

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    xs = np.linspace(0, 2300, 50)
    ax.plot(xs, c + k * xs, color="#4a6fa5", lw=1.5,
            label=f"fit: {c:.2f} GiB + {k * 1000:.2f} GiB per 1k tokens")
    ax.scatter(x, y, color="#4a6fa5", zorder=3, label="fp16 LoRA (measured)")
    ax.scatter(*zip(*QLORA), color="#d08a2c", marker="s", zorder=3, label="4-bit QLoRA (measured)")
    ax.scatter(*zip(*LORA_CKPT), color="#5a9e6f", marker="^", zorder=3,
               label="fp16 LoRA + grad. checkpointing")
    ax.axhline(CARD_GIB, color="#777", ls="-", lw=1)
    ax.text(40, CARD_GIB + 0.12, "6 GiB card; runs above this spilled to shared memory (2–3× slower)",
            fontsize=7.5, color="#555")
    ax.axhline(FREE_AT_START_GIB, color="#999", ls="--", lw=1)
    ax.text(1180, FREE_AT_START_GIB - 0.55,
            f"~{FREE_AT_START_GIB:.1f} GiB free at the start\n(Windows held 0.4–1.9 GiB during the runs)",
            fontsize=7.5, color="#555")
    ax.set_xlabel("tokens per step (batch × sequence length)")
    ax.set_ylabel("peak GPU memory allocated (GiB)")
    ax.set_title("Qwen2.5-Coder-0.5B LoRA r16 on GTX 1660 SUPER")
    ax.set_xlim(0, 2300)
    ax.set_ylim(0, 8.6)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    out = Path(__file__).with_suffix(".png")
    fig.savefig(out)
    print("wrote", out.name)


if __name__ == "__main__":
    main()
