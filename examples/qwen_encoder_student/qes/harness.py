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
from .cli import spec_hash
from .common import StickyErrorFlag, sha256_json, write_json
from .contract import Contract
from .privacy import check_same_dataset
from .quantize import bnb_nf4_available, quant_manifest
from .runner import FrozenQueries, RunConfig, Runner, TunedQueries, teacher_table
from .sampler import make_export
from .tables import FrozenEncoder


def all_texts(fx):
    return list(fx.query_texts) + list(fx.folder_titles) + list(fx.folder_contents)


class _NoTimer:
    def __call__(self, name):
        import contextlib
        return contextlib.nullcontext()


def build_encoder(name, enc_cfg, fx, dtype, device, quantization=None, contract_overrides=None,
                  cache_dir=None, timer=None):
    """Load an encoder ("load" time) and fit its centering ("encode" time).

    The query centering vector is fitted on train_query texts only; the
    document one on the folder texts (titles and contents).
    """
    timer = timer or _NoTimer()
    c = dict(enc_cfg["contract"])
    c.update(contract_overrides or {})
    with timer("load"):
        enc = FrozenEncoder(name, enc_cfg["source"], Contract(**c), dtype=dtype,
                            quantization=quantization, device=device,
                            texts_for_tiny=all_texts(fx), cache_dir=cache_dir,
                            encode_batch=enc_cfg.get("encode_batch", 64))
    with timer("encode"):
        fit_centering(enc, fx)
    return enc


def fit_centering(enc, fx):
    """Query centre from train_query texts only; document centre from the
    folder texts. Validation and held-out texts never enter."""
    train = [fx.query_texts[i] for i in fx.rows("train")]
    return enc.fit_centering({"query": train,
                              "document": list(fx.folder_titles) + list(fx.folder_contents)})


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
        # run, then release: the runner keeps CPU results only (no GPU arrays)
        out[seed] = Runner(fx, ex, cand, FrozenQueries(tables["query"].vectors, device), rc,
                           device, teacher=teacher).run().release()
    return out


def cuda_allocated(device):
    """torch.cuda.memory_allocated after gc and empty_cache; None off CUDA."""
    import gc
    import torch
    if getattr(device, "type", str(device)) != "cuda":
        return None
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    return int(torch.cuda.memory_allocated(device))


class ArmMemory:
    """GPU memory must return to its level before an arm once the arm is
    released (dot, review 2 of #4486). Skipped on CPU-only runs."""

    def __init__(self, device, slack_bytes=1 << 20):
        self.device, self.slack, self.arms = device, int(slack_bytes), {}

    def start(self, tag):
        self.arms[tag] = {"before": cuda_allocated(self.device)}

    def end(self, tag):
        a = self.arms[tag]
        a["after"] = cuda_allocated(self.device)
        if a["before"] is None:
            a["status"] = "skipped (not a CUDA run)"
        else:
            a["status"] = "passed" if a["after"] <= a["before"] + self.slack else "failed"

    @property
    def failed(self):
        return sorted(t for t, a in self.arms.items() if a.get("status") == "failed")


def stack(runners, step, split, metric="kl"):
    """[seeds, queries] array of one metric."""
    return np.stack([collect(r, step, split)[metric] for r in runners.values()])


def tuned_run(fx, enc, doc_tables, cfg, device, export, seed, lora_cfg, optimizer,
              gradient_checkpointing=False, input_requires_grad=True, use_reentrant=True):
    """One LoRA/QLoRA run, query side only, on a freshly loaded encoder."""
    import torch
    from .contract import resolve_layer
    spec = lora_spec_from_config(lora_cfg)
    torch.manual_seed(int(seed))          # LoRA's A init is random: the run's seed picks it
    k = resolve_layer(enc.contract, enc.model)
    peft_model = attach_lora(enc.model, spec, gradient_checkpointing, input_requires_grad,
                             use_reentrant, layer_k=k)
    spec = dict(spec, layers_adapted=k)
    enc.model = peft_model
    tok = enc.tokens(fx.query_texts, "query")
    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    q = TunedQueries(peft_model, enc.contract, tok, enc.centers.get("query"), torch.device(device),
                     trainable)
    teacher = teacher_table(fx)
    check_same_dataset(fx.dataset_ref(), {**{k: t.manifest for k, t in doc_tables.items()},
                                          "teacher": teacher["manifest"]})
    rc = run_config(cfg, optimizer)
    if enc.dtype == "fp16" and torch.device(device).type == "cuda":
        rc.loss_scaling = "dynamic"
    cand = {e: doc_tables[e].vectors for e in rc.experts}
    runner = Runner(fx, export, cand, q, rc, device, teacher=teacher)
    return runner, peft_model, spec, tok, trainable_count(peft_model)


def save_fitted(out_dir, runner, peft_model=None):
    """Write the fitted adapter and student tensors (safetensors, which cannot
    run code when read) and return {file: {sha256, shapes}} for the record.

    These are #4478's `tensor(File, [shape, dtype, sha256])` references in
    JSON form; the fitted/3 facts themselves wait on #4478 (stubs)."""
    from safetensors.torch import save_file
    from .common import sha256_file
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    w = runner.student.w.detach().cpu().contiguous()
    student = out / "student.safetensors"
    save_file({"w": w}, str(student), metadata={"experts": ",".join(runner.student.experts)})
    files["student.safetensors"] = {"sha256": sha256_file(student), "shapes": {"w": list(w.shape)},
                                    "dtype": str(w.dtype), "experts": list(runner.student.experts)}
    if peft_model is not None:
        peft_model.save_pretrained(str(out / "adapter"), safe_serialization=True)
        ad = out / "adapter" / "adapter_model.safetensors"
        shapes = {n: list(p.shape) for n, p in peft_model.named_parameters() if p.requires_grad}
        files["adapter/adapter_model.safetensors"] = {"sha256": sha256_file(ad), "shapes": shapes}
        cfgf = out / "adapter" / "adapter_config.json"
        files["adapter/adapter_config.json"] = {"sha256": sha256_file(cfgf)}
    return {"dir": str(out), "files": files}


def make_record(*, fx, enc, tables, runner, export, seed, cfg, tune, comparison, device,
                dtype, timer, runner_flags=None, notes=(), fitted=None):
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
        runner_flags=dict({"attention_kernel": enc.attn_implementation,
                           "gradient_checkpointing": False,
                           "deterministic_algorithms": runner.cfg.deterministic,
                           "report_every": runner.cfg.report_every}, **(runner_flags or {})),
        library_versions=R.library_versions(),
        measured={"peak_memory": R.peak_memory(runner.device),
                  "wall_time_s": dict(timer.phases, **{f"run_{k}": v for k, v in runner.timing.items()}),
                  "note": "load/encode per encoder build; run_train_s excludes run_eval_s"},
        spec_hash={"value": spec_hash(cfg), "kind": "hash of the config keys that change fitted "
                   "values (qes.cli.SPEC_*_KEYS); stand-in for dm_spec_hash/2, see "
                   "stubs.PENDING['spec_hash']"},
        fixture={"sha256": fx.fixture_hash(), "file_sha256": fx.file_sha256,
                 "split_sha256": fx.split_hashes(),
                 "visibility": fx.visibility, "source": fx.source, "query_order": fx.query_order()},
        fitted=fitted,
        seed=int(seed), steps=export.steps, start="init",
        run_config=runner.cfg.to_dict(), result=runner.summary(),
        notes=list(notes) + ["The run record shows which inputs were used; it does not "
                             "by itself make a checkpoint safe to publish."])


class HandoffRefused(SystemExit):
    pass


def check_handoff(what, found, fx):
    """An earlier phase's output must come from this run's dataset and splits."""
    want = fx.handoff_ref()
    if found != want:
        def short(r):
            return None if not r else {"sha256": str(r.get("sha256"))[:12],
                                       "visibility": r.get("visibility"),
                                       "split_sha256": {k: str(v)[:12] for k, v in
                                                        (r.get("split_sha256") or {}).items()}}
        raise HandoffRefused(f"refusing {what}: it was made for dataset {short(found)}, this run's "
                             f"dataset is {short(want)}. Rerun the earlier phase on this dataset "
                             f"(or use another --output-dir).")


def inherit(cfg, fx, phase2=False):
    """One change at a time without hand edits (review 3.4).

    With `from_previous: true` (the default) a later phase takes from this
    run's own earlier outputs, and fails if they are missing:
      phase 1 result.json: the selected contract of each encoder, the dtype;
      phase 1 delta.json : delta (its sha256 goes into every record);
      phase 2 result.json: QLoRA's candidate table (when phase2=True).
    With `from_previous: false` the config must declare delta.absolute,
    dtype and (for phase 5) tuning.qlora_table itself.
    Returns {'delta', 'delta_sha256', 'delta_source', 'dtype', 'qlora_table'}.
    """
    from .cli import previous
    if not cfg.get("from_previous", True):
        d = cfg.get("delta", {})
        if d.get("absolute") is None:
            raise SystemExit("from_previous: false needs delta.absolute in the config")
        return {"delta": float(d["absolute"]), "delta_sha256": None,
                "delta_source": "config delta.absolute",
                "dtype": cfg.get("dtype") or cfg.get("tuning", {}).get("base_dtype", "fp16"),
                "qlora_table": cfg.get("tuning", {}).get("qlora_table", "nf4"),
                "inherited": False}
    res1, _ = previous(cfg, 1)
    dj, dsha = previous(cfg, 1, "delta.json")
    check_handoff("phase1/result.json (selected contract, dtype)", res1.get("dataset"), fx)
    check_handoff("phase1/delta.json", dj.get("dataset"), fx)
    for name, contract in res1["selected_contract"].items():
        if name in cfg.get("encoders", {}):
            cfg["encoders"][name]["contract"] = contract
    info = {"delta": float(dj["delta"]), "delta_sha256": dsha,
            "delta_source": "phase1/delta.json", "dtype": res1["dtype"],
            "selected_contract": res1["selected_contract"], "inherited": True,
            "qlora_table": None}
    if phase2:
        res2, sha2 = previous(cfg, 2)
        check_handoff("phase2/result.json (QLoRA table)", res2.get("dataset"), fx)
        if res2.get("qlora_table") is None:
            raise SystemExit("phase 2 chose no QLoRA candidate table "
                             f"({res2.get('qlora_candidate_table')}); phase 5 QLoRA has nothing to use")
        info.update(qlora_table=res2["qlora_table"], phase2_result_sha256=sha2)
    return info
