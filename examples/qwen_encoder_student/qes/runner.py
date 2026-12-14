# SPDX-License-Identifier: MIT OR Apache-2.0
"""The PyTorch runner (proposal, "Sampling in the tuned runner").

Reads a sampler export and trains the step A student, with the query
vectors from either a frozen table (mode `frozen`) or the encoder with a
LoRA adapter inside the step (modes `lora`, `qlora`; query side only).
Candidate tables stay frozen in every mode.

#4474's rules carried over:
- the teacher is log_softmax(-d/tau) over exact int32 distances;
- the sampler indexes training rows only; validation and held-out KL
  (no L2 term) are evaluated at `eval_at` step counts, with no state
  change, so they cannot alter the update sequence;
- `report_every` is a readback interval only: it must not change the
  updates (a test asserts it); `steps` and every `eval_at` must be
  multiples of it (no remainder chunk, as #4474's first slice);
- a non-finite loss or pooled vector sets the sticky error flag, and
  the run fails at the next readback.
"""

from dataclasses import dataclass, field

import numpy as np

from . import contract as C
from .common import StickyErrorFlag, sha256_array, sha256_json
from .data import SPLITS, teacher_log_probs
from .student import Student, loss as student_loss, per_query_kl, secondary, true_columns


def teacher_table(fixture):
    """The fixed int32 [Q, K] distance table, with its manifest."""
    dist = fixture.distances()
    cands = fixture.candidates()
    ref = fixture.dataset_ref()
    return {"dist": dist, "cands": cands,
            "manifest": {"kind": "teacher_distances", "sha256": sha256_array(dist),
                         "candidates_sha256": sha256_array(cands),
                         "dataset_sha256": ref["sha256"],
                         "dataset_visibility": ref["visibility"]}}


@dataclass
class RunConfig:
    experts: tuple = ("title", "contents")
    tau: float = 1.0
    l2: float = 0.01
    init: float = 1.0
    optimizer: dict = field(default_factory=lambda: {"name": "sgd", "lr": 0.1})
    eval_at: tuple = ()
    report_every: int = 1
    student_dtype: str = "float64"
    deterministic: bool = True
    loss_scaling: str = "auto"     # "dynamic" (GradScaler, CUDA only) or "auto" = none; tuned_run sets dynamic for an fp16 base on CUDA

    def to_dict(self):
        from dataclasses import asdict
        d = asdict(self)
        d["experts"] = list(self.experts)
        d["eval_at"] = list(self.eval_at)
        return d


class FrozenQueries:
    """q_vec from a frozen table [Q, D] (global query rows)."""

    trainable = ()

    def __init__(self, vectors, device):
        import torch
        self.v = torch.as_tensor(np.asarray(vectors), device=device)

    def vectors(self, rows, grad):
        return self.v[rows]

    def train(self, on):
        pass


class TunedQueries:
    """q_vec from the encoder (with adapters) inside the step.

    Uses the frozen token table and the fixed base-model centering vector
    for the query role, through the same contract code as the table
    builder (contract.forward_pooled / normalize).
    """

    def __init__(self, model, contract, token_table, center, device, trainable):
        self.model, self.contract, self.tok = model, contract, token_table
        self.center, self.device = center, device
        self.trainable = tuple(trainable)

    def vectors(self, rows, grad):
        import torch
        ids, mask, pos = C.batch_tensors(self.contract, self.tok, np.asarray(rows), self.device)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            pooled, _ = C.forward_pooled(self.contract, self.model, ids, mask, pos)
            return C.normalize(self.contract, pooled, self.center)

    def train(self, on):
        # Dropout is 0 by contract; train() only switches on checkpointing.
        self.model.train(on)


def make_optimizer(cfg, adapter_params, student_params):
    import torch
    o = dict(cfg)
    name = o.get("name", "sgd")
    if name == "sgd":
        lr = float(o.get("lr", 0.1))
        groups = [{"params": list(student_params), "lr": float(o.get("lr_student", lr)), "name": "student"}]
        if adapter_params:
            groups.append({"params": list(adapter_params), "lr": float(o.get("lr_adapter", lr)), "name": "adapter"})
        return torch.optim.SGD(groups, lr=lr, momentum=0.0)
    if name == "adamw":
        betas = tuple(o.get("betas", (0.9, 0.999)))
        groups = [{"params": list(student_params), "lr": float(o["lr_student"]),
                   "weight_decay": float(o.get("weight_decay_student", 0.0)), "name": "student"}]
        if adapter_params:
            groups.append({"params": list(adapter_params), "lr": float(o["lr_adapter"]),
                           "weight_decay": float(o.get("weight_decay_adapter", 0.0)), "name": "adapter"})
        return torch.optim.AdamW(groups, betas=betas, eps=float(o.get("eps", 1e-8)))
    raise ValueError(f"optimizer must be sgd or adamw, got {name!r}")


class Runner:
    def __init__(self, fixture, export, cand_tables, queries, cfg, device, teacher=None,
                 flag=None, step_hook=None):
        import torch
        if export.fixture_hash != fixture.fixture_hash():
            raise ValueError("sampler export was made for another fixture")
        self.fx, self.export, self.cfg, self.device = fixture, export, cfg, torch.device(device)
        self.flag = flag or StickyErrorFlag()
        self.step_hook = step_hook
        teacher = teacher or teacher_table(fixture)
        self.teacher_manifest = teacher["manifest"]
        self.split_rows = {s: fixture.rows(s) for s in SPLITS}
        if len(self.split_rows["train"]) != export.q_train:
            raise ValueError("sampler export q_train does not match the training split")
        self.cands = torch.as_tensor(teacher["cands"], device=self.device)
        self.dist = torch.as_tensor(teacher["dist"], device=self.device)
        self.teacher_logp = torch.as_tensor(teacher_log_probs(teacher["dist"], cfg.tau),
                                            device=self.device)
        self.true_col = torch.as_tensor(true_columns(teacher["cands"], fixture.true_folder),
                                        device=self.device)
        self.tables = {e: torch.as_tensor(np.asarray(cand_tables[e]), device=self.device)
                       for e in cfg.experts}
        self.q = queries
        self.student = Student(cfg.experts, cfg.init, cfg.student_dtype, self.device)
        self.opt = make_optimizer(cfg.optimizer, queries.trainable, self.student.parameters())
        self._validate_schedule()
        # auto: dynamic loss scaling when an fp16 model is in the step on CUDA
        # (set by harness.tuned_run); it protects gradients, not forward values.
        use_scaler = self.device.type == "cuda" and cfg.loss_scaling == "dynamic"
        self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        self.losses, self.evals, self.readbacks = [], {}, 0
        self.step = 0

    def _validate_schedule(self):
        r = self.cfg.report_every
        if r < 1 or self.export.steps % r:
            raise ValueError(f"steps ({self.export.steps}) must be a multiple of report_every ({r})")
        for e in self.cfg.eval_at:
            if e % r or not 0 <= e <= self.export.steps:
                raise ValueError(f"eval_at {e} must be a multiple of report_every in 0..steps")

    def loss_scaling_desc(self):
        return "dynamic GradScaler (gradients only; forward values unprotected)" \
            if self.scaler else "none"

    # -- evaluation: no PRNG, no state change ----------------------------
    def evaluate(self, split):
        import torch
        rows = self.split_rows[split]
        if len(rows) == 0:
            return None
        self.q.train(False)
        with torch.no_grad():
            q = self.q.vectors(rows, grad=False)
            self.flag.check_finite(f"pooled[{split}]", q)
            logits = self.student.logits(q, self.tables, self.cands[rows])
            kl = per_query_kl(logits, self.teacher_logp[rows], self.cfg.tau)
            sec = secondary(logits, self.dist[rows], self.cfg.tau, self.true_col[rows])
        self.q.train(True)
        out = {"kl": kl.double().cpu().numpy(), **sec}
        out["mean"] = {k: float(np.mean(v)) for k, v in out.items()}
        return out

    def _eval_point(self):
        if self.step in self.cfg.eval_at:
            self.evals[self.step] = {s: self.evaluate(s) for s in ("validation", "heldout")}

    def step_logits(self, step):
        """Logits and loss for the batch of `step` at the current parameters."""
        g = self.split_rows["train"][self.export.rows[step]]
        q = self.q.vectors(g, grad=True)
        logits = self.student.logits(q, self.tables, self.cands[g])
        total, kl = student_loss(self.student, logits, self.teacher_logp[g], self.cfg.tau, self.cfg.l2)
        return g, q, logits, total

    def run(self, steps=None):
        import torch
        torch.use_deterministic_algorithms(bool(self.cfg.deterministic), warn_only=False)
        steps = self.export.steps if steps is None else steps
        self.q.train(True)
        self._eval_point()
        while self.step < steps:
            _, q, _, total = self.step_logits(self.step)
            self.flag.check_finite("pooled[train]", q)
            self.flag.check_finite("loss", total)
            self.opt.zero_grad(set_to_none=True)
            if self.scaler:
                self.scaler.scale(total).backward()
                self.scaler.step(self.opt)
                self.scaler.update()
            else:
                total.backward()
                if self.step_hook:
                    self.step_hook(self, "after_backward")
                self.opt.step()
            self.student.project_()
            self.losses.append(float(total.detach()))
            self.step += 1
            if self.step_hook:
                self.step_hook(self, "after_step")
            if self.step % self.cfg.report_every == 0:
                self.readbacks += 1
                self.flag.check()          # the host fails the run on a set flag
                self._eval_point()
        return self

    def summary(self):
        return {"losses": self.losses, "student": self.student.state(),
                "evals": {str(k): {s: (None if v is None else v["mean"]) for s, v in ev.items()}
                          for k, ev in self.evals.items()},
                "readbacks": self.readbacks, "sticky_error": self.flag.reasons}
