# SPDX-License-Identifier: MIT OR Apache-2.0
"""The student above the encoder: #4478 step A, the demo's rule.

    S = sum_e  w_e * clip_log(cosine(q_vec(Q), table_e(C)))
    clip_log(c) = log(max(1e-6, (1 + c) / 2))       (declarative_model_builtins.pl)

with one nonneg strength per frozen candidate table (title, contents),
clamped after every update (#4452's project_). The loss is #4474's: KL
of the teacher log_softmax(-d/tau) against the student
log_softmax(S/tau), summed over candidates, mean over the batch, plus
l2 * sum w^2. Held-out and validation KL omit the L2 term.

Only the source of q_vec changes between modes (frozen table, or the
encoder with an adapter in the step); the rule is the same code.
"""

import numpy as np

CLIP_EPS = 1.0e-6


def clip_log(cos):
    import torch
    return torch.log(torch.clamp((1 + cos) / 2, min=CLIP_EPS))


class Student:
    def __init__(self, experts, init=1.0, dtype="float64", device="cpu"):
        import torch
        self.experts = list(experts)
        self.dtype = getattr(torch, dtype)
        self.w = torch.nn.Parameter(torch.full((len(self.experts),), float(init),
                                               dtype=self.dtype, device=device))

    def parameters(self):
        return [self.w]

    def project_(self):
        """nonneg: clamp at zero after each update."""
        import torch
        with torch.no_grad():
            self.w.clamp_(min=0.0)

    def logits(self, q, tables, cands):
        """q [B, D]; tables {expert: [F, D] tensor}; cands [B, K] folder ids (1-based)."""
        import torch
        q = q.to(self.dtype)
        qn = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-300)
        idx = cands.long() - 1
        terms = []
        for e in self.experts:
            t = tables[e].to(self.dtype)                             # [F, D]
            tn = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-300)
            cos = (qn @ tn.T).gather(1, idx)                         # [B, F] -> [B, K]
            terms.append(clip_log(cos))
        return (self.w[:, None, None] * torch.stack(terms)).sum(0)

    def state(self):
        return {e: float(v) for e, v in zip(self.experts, self.w.detach().cpu().tolist())}


def per_query_kl(student_logits, teacher_logp, tau):
    import torch
    sp = torch.log_softmax(student_logits / tau, dim=-1)
    tl = teacher_logp.to(sp.dtype)
    return (tl.exp() * (tl - sp)).sum(-1)


def loss(student, student_logits, teacher_logp, tau, l2):
    kl = per_query_kl(student_logits, teacher_logp, tau)
    return kl.mean() + l2 * (student.w ** 2).sum(), kl


def secondary(student_logits, dist, tau, true_col):
    """Per query: top-1 correct, expected hops sum p*d, argmax hops."""
    import torch
    p = torch.softmax(student_logits / tau, dim=-1)
    d = dist.to(p.dtype)
    arg = student_logits.argmax(-1)
    return {"top1": (arg == true_col).double().cpu().numpy(),
            "expected_hops": (p * d).sum(-1).double().detach().cpu().numpy(),
            "argmax_hops": d.gather(-1, arg[:, None])[:, 0].double().detach().cpu().numpy()}


def true_columns(cands, true_folder):
    """Column of the true folder in each candidate row."""
    c = np.asarray(cands)
    g = np.asarray(true_folder)[:, None]
    hit = c == g
    if not hit.any(1).all():
        raise ValueError("a true folder is missing from its candidate list")
    return hit.argmax(1)
