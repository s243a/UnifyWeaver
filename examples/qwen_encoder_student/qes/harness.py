# SPDX-License-Identifier: MIT OR Apache-2.0
"""Shared steps of the phase entry points: build encoders and tables,
train the frozen student over seeds, run a tuned (LoRA/QLoRA) run, and
write run records. The phase scripts are thin wrappers around these.
"""

import time
from pathlib import Path

import numpy as np

from . import record as R
from .adapters import attach_lora, lora_spec_from_config, trainable_count
from .common import StickyErrorFlag, sha256_json, write_json
from .contract import Contract
from .privacy import check_same_dataset
from .quantize import bnb_nf4_available, quant_manifest
from .runner import FrozenQueries, RunConfig, Runner, TunedQueries, teacher_table
from .sampler import make_export
from .tables import FrozenEncoder


def all_texts(fx):
    return list(fx.query_texts) + list(fx.folder_titles) + list(fx.folder_contents)


def build_encoder(name, enc_cfg, fx, dtype, device, quantization=None, contract_overrides=None,
                  cache_dir=None):
    c = dict(enc_cfg["contract"])
    c.update(contract_overrides or {})
    enc = FrozenEncoder(name, enc_cfg["source"], Contract(**c), dtype=dtype,
                        quantization=quantization, device=device,
                        texts_for_tiny=all_texts(fx), cache_dir=cache_dir)
    train = [fx.query_texts[i] for i in fx.rows("train")]
    enc.fit_centering({"query": train,
                       "document": list(fx.folder_titles) + list(fx.folder_contents)})
    return enc


def build_tables(fx, q_enc, doc_enc=None):
    doc_enc = doc_enc or q_enc
    ds = fx.dataset_ref()
    fids = list(range(1, fx.n_folders + 1))
    t = {"query": q_enc.table(fx.query_ids, fx.query_texts, "query", ds),
         "title": doc_enc.table(fids, fx.folder_titles, "document", ds),
         "contents": doc_enc.table(fids, fx.folder_contents, "document", ds)}
    return t


def resolve_quant(kind, qcfg, device, allow_standin):
    """'fp16' -> None; 'nf4' -> bitsandbytes if it runs here, else the
    labelled stand-in if allowed, else (None, skip reason)."""
    if kind in (None, "none", "fp16", "fp32"):
        return {"type": "none"}, None
    if kind != "nf4":
        raise ValueError(kind)
    ok, why = bnb_nf4_available(str(device))
    if ok:
        return dict(qcfg or {}, type="nf4"), None
    if allow_standin:
        return dict(qcfg or {}, type="standin_nf4"), f"bitsandbytes NF4 unavailable ({why}); using the STAND-IN"
    return None, f"SKIPPED: bitsandbytes NF4 unavailable here ({why})"


def run_config(cfg, optimizer=None):
    r = cfg["run"]
    return RunConfig(experts=tuple(r.get("experts", ("title", "contents"))), tau=float(r["tau"]),
                     l2=float(r["l2"]), init=float(r.get("init", 1.0)),
                     optimizer=optimizer or r["optimizer"], eval_at=tuple(r["eval_at"]),
                     report_every=int(r["report_every"]),
                     student_dtype=r.get("student_dtype", "float64"),
                     deterministic=bool(r.get("deterministic", True)))


def exports(cfg, fx):
    r = cfg["run"]
    return {s: make_export(fx, s, int(r["batch"]), int(r["steps"]), r.get("prng", "numpy_pcg64"))
            for s in cfg["seeds"]}


def collect(runner, step, split="heldout"):
    ev = runner.evals.get(step)
    if ev is None or ev.get(split) is None:
        raise ValueError(f"no {split} evaluation at step {step}; add it to eval_at")
    return ev[split]


def train_frozen(fx, tables, cfg, device, exps, optimizer=None):
    """One frozen-mode run per seed on the same tables. Returns runners."""
    check_same_dataset(fx.dataset_ref(), {k: t.manifest for k, t in tables.items()})
    teacher = teacher_table(fx)
    check_same_dataset(fx.dataset_ref(), {"teacher": teacher["manifest"]})
    rc = run_config(cfg, optimizer)
    out = {}
    for seed, ex in exps.items():
        cand = {e: tables[e].vectors for e in rc.experts}
        out[seed] = Runner(fx, ex, cand, FrozenQueries(tables["query"].vectors, device), rc,
                           device, teacher=teacher).run()
    return out


def stack(runners, step, split, metric="kl"):
    """[seeds, queries] array of one metric."""
    return np.stack([collect(r, step, split)[metric] for r in runners.values()])


def tuned_run(fx, enc, doc_tables, cfg, device, export, seed, lora_cfg, optimizer,
              gradient_checkpointing=False, input_requires_grad=True, use_reentrant=True):
    """One LoRA/QLoRA run, query side only, on a freshly loaded encoder."""
    import torch
    spec = lora_spec_from_config(lora_cfg)
    torch.manual_seed(int(seed))          # LoRA's A init is random: the run's seed picks it
    kbit = enc.quantization.get("type") == "nf4"
    peft_model = attach_lora(enc.model, spec, gradient_checkpointing, input_requires_grad,
                             use_reentrant, kbit=kbit)
    enc.model = peft_model
    tok = enc.tokens(fx.query_texts, "query")
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    q = TunedQueries(peft_model, enc.contract, tok, enc.centers.get("query"), torch.device(device),
                     trainable)
    teacher = teacher_table(fx)
    check_same_dataset(fx.dataset_ref(), {**{k: t.manifest for k, t in doc_tables.items()},
                                          "teacher": teacher["manifest"]})
    rc = run_config(cfg, optimizer)
    cand = {e: doc_tables[e].vectors for e in rc.experts}
    runner = Runner(fx, export, cand, q, rc, device, teacher=teacher)
    return runner, peft_model, spec, tok, trainable_count(peft_model)


def make_record(*, fx, enc, tables, runner, export, seed, cfg, tune, comparison, device,
                dtype, timer, runner_flags=None, notes=()):
    tbl = {k: {"manifest_sha256": t.manifest_hash(), "quantization": t.manifest["quantization"],
               "sha256": t.manifest["sha256"], "token_table_sha256": t.manifest["token_table_sha256"]}
           for k, t in tables.items()}
    tbl["teacher_distances"] = runner.teacher_manifest
    trunc = {k: t.manifest["truncation_fraction"] for k, t in tables.items()}
    return R.build_record(
        encoder=R.encoder_fields(enc), contract=R.contract_fields(enc), tables=tbl,
        truncation_fraction=trunc, tune=tune, quantize=enc.quantization,
        optimizer=runner.cfg.optimizer, comparison=comparison,
        sampler=dict(export.meta(), sha256=export.export_hash()),
        hardware=R.hardware(runner.device),
        dtype={"model": dtype, "student": runner.cfg.student_dtype,
               "loss_scaling": runner.loss_scaling_desc(),
               "mixed_precision": "fp16 base, fp32 adapters and pooling" if dtype == "fp16" else dtype},
        runner_flags=dict({"attention_kernel": getattr(getattr(enc.model, "config", None),
                                                       "_attn_implementation", None),
                           "gradient_checkpointing": False,
                           "deterministic_algorithms": runner.cfg.deterministic,
                           "report_every": runner.cfg.report_every}, **(runner_flags or {})),
        library_versions=R.library_versions(),
        measured={"peak_memory": R.peak_memory(runner.device), "wall_time_s": dict(timer.phases)},
        spec_hash={"value": sha256_json(cfg), "kind": "phase config hash (stand-in for "
                   "dm_spec_hash/2, see stubs.PENDING['spec_hash'])"},
        fixture={"sha256": fx.fixture_hash(), "visibility": fx.visibility,
                 "source": fx.source, "query_order": fx.query_order()},
        seed=int(seed), steps=export.steps, start="init",
        run_config=runner.cfg.to_dict(), result=runner.summary(),
        notes=list(notes) + ["The run record shows which inputs were used; it does not "
                             "by itself make a checkpoint safe to publish."])
