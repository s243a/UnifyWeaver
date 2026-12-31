# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""The bounded grammar's parser as a row kernel (step G3).

``src/unifyweaver/grammar/grammar_chart.pl`` compiles the DCG to a Circuit
IR chart; this module runs it. One row is one sentence::

    [K, length, word 1 .. word 16]      word numbers, 1 past the end

and one answer is::

    status, position, trees, derivations, refused     (counts)
    pattern, tag 1 .. tag 16                          (parse number K)

``GrammarChart.run_cpu`` runs the PTX instruction list on NumPy.
``GrammarChart.op`` is the PyTorch op: the kernel on CUDA tensors.
``GrammarChart.parse_all`` asks for every parse: once with K = 0 for every
sentence, then once more with the sentences that have several.

``lower``, ``encode`` and ``compare`` call ``scripts/grammar_chart.pl``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .ptx_batch_sim import simulate_rows
from .ptx_codegen import ROW_OK
from .ptx_rows import REPO_ROOT, Refused, RowPredicate

SCRIPT = REPO_ROOT / "scripts" / "grammar_chart.pl"
COUNT_COLUMNS = 5


def _swipl(command: str, request: Mapping[str, Any]) -> Dict[str, Any]:
    swipl = shutil.which("swipl")
    if swipl is None:
        raise RuntimeError("the grammar chart needs swipl on PATH")
    done = subprocess.run([swipl, str(SCRIPT), command], input=json.dumps(request),
                          capture_output=True, text=True, cwd=str(REPO_ROOT))
    if done.returncode != 0 or done.stderr.strip():
        raise RuntimeError(f"grammar_chart.pl {command} failed: {done.stderr.strip()[-2000:]}")
    return json.loads(done.stdout)


def whole_numbers(out: Any) -> np.ndarray:
    """A kernel's float outputs as integers. Raises if one isn't whole, which
    a plain cast would hide."""
    out = np.asarray(out)
    if not (np.isfinite(out) & (out == np.trunc(out))).all():
        raise ValueError("the kernel gave a number that is not whole")
    return out.astype(np.int64)


def quoted(sentence: str) -> str:
    """A sentence as the text of a Prolog string."""
    return json.dumps(sentence, ensure_ascii=False)


def _request(options: str, rules: Optional[str], **more: Any) -> Dict[str, Any]:
    return dict(more, options=options, **({} if rules is None else {"rules": rules}))


def grammar_id(made: Mapping[str, Any]) -> str:
    """Which grammar an export or a reader's tables belong to: ``"full"``, or
    the hash of its rules."""
    return str((made.get("grammar") or {}).get("sha256", "full"))


def _reading(command: str, export: Optional[Mapping[str, Any]], options: Optional[str],
             rules: Optional[str], **more: Any) -> Dict[str, Any]:
    """A command that gives meaning to a kernel's numbers. With ``export`` the
    options default to that kernel's own grammar, and options that make another
    one are refused."""
    if options is None:
        own = (export or {}).get("grammar") or {}
        parts = [f"without([{', '.join(own['without'])}])"] if own.get("without") else []
        options = f"[{', '.join(parts + ['nested(true)'] * bool(own.get('nested')))}]"
    if export is not None:
        more["read_with"] = grammar_id(export)
    out = _swipl(command, _request(options, rules, **more))
    if "refused" in out:
        raise Refused(out["refused"])
    return out


def rules(options: str = "[]") -> List[str]:
    """The grammar's rules, one text each. ``[without([passive])]`` leaves
    rules out."""
    return _swipl("rules", _request(options, None))["rules"]


def rule_names(options: str = "[]") -> Tuple[List[str], List[str]]:
    """What each clause of ``sentence//1`` and of ``unsupported//1`` is
    called, in order. A refused construction may have several clauses."""
    out = _swipl("rules", _request(options, None))
    return out["patterns"], out["refusals"]


def lower(options: str = "[]", rules: Optional[str] = None) -> Dict[str, Any]:
    """The compiled chart. ``options`` is a Prolog list, as text, and
    ``rules`` a whole grammar to use in place of the repository's."""
    out = _swipl("lower", _request(options, rules))
    if "refused" in out:
        raise Refused(out["refused"])
    return out


def encode(inputs: Sequence[str], options: str = "[]") -> List[Optional[List[int]]]:
    """``[length, word, ...]`` per input (Prolog terms as text), or None for
    broken input, which the host refuses."""
    return _swipl("encode", {"inputs": list(inputs), "options": options})["rows"]


def compare(inputs: Sequence[str], answers: Sequence[Optional[List[List[int]]]],
            options: Optional[str] = None, rules: Optional[str] = None,
            export: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Hold decoded answers against ``parse_sentence/3``, whole result terms.

    The numbers don't say which grammar they come from. Give the kernel's
    ``export``, or use ``GrammarChart.compare``, and the grammar is checked.
    Without it, ``options`` and ``rules`` must be the ones the kernel was made
    with: patterns and refusals are numbered by clause, so another grammar
    would misread them."""
    return _reading("compare", export, options, rules, inputs=list(inputs),
                    rows=[a or [] for a in answers])


def show(inputs: Sequence[str], answers: Sequence[Optional[List[List[int]]]],
         options: Optional[str] = None, rules: Optional[str] = None,
         export: Optional[Mapping[str, Any]] = None) -> List[str]:
    """The decoded results as text. ``export`` as in ``compare``."""
    return _reading("show", export, options, rules, inputs=list(inputs),
                    rows=[a or [] for a in answers])["results"]


class GrammarChart:
    """The kernel of one compiled chart.

    ``grammar`` is None for the full grammar. For any other it says which rules
    are left out, whether relative clauses are read (``nested``), what its
    patterns and refusals are called, and the hash of its rules. Look at it
    before you rely on ``complete``: a smaller grammar says so of sentences
    that the full one refuses."""

    def __init__(self, export: Optional[Mapping[str, Any]] = None, options: str = "[]",
                 rules: Optional[str] = None, **kw: Any) -> None:
        self.export = lower(options, rules) if export is None else export
        self.rp = RowPredicate(self.export, **kw)
        self.max_rank = int(self.export["max_rank"])
        self.max_words = int(self.export["max_words"])
        self.names: List[str] = list(self.export["output_names"])
        self.grammar: Optional[Mapping[str, Any]] = self.export.get("grammar")
        self._op = None

    def compare(self, inputs: Sequence[str], answers: Sequence[Optional[List[List[int]]]],
                options: Optional[str] = None, rules: Optional[str] = None) -> Dict[str, Any]:
        """``compare`` with this kernel's own grammar. ``options`` are needed
        only for what the export doesn't hold, such as ``extra_words``."""
        return compare(inputs, answers, options, rules, self.export)

    def show(self, inputs: Sequence[str], answers: Sequence[Optional[List[List[int]]]],
             options: Optional[str] = None, rules: Optional[str] = None) -> List[str]:
        """``show`` with this kernel's own grammar."""
        return show(inputs, answers, options, rules, self.export)

    @property
    def ptx(self) -> str:
        return self.rp.ptx

    def run_cpu(self, rows: np.ndarray, chunk: int = 4096) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(outputs, bad, status)`` for ``[batch, 2 + max_words]`` integers,
        as the PyTorch op gives them."""
        rows = np.asarray(rows, dtype=np.int64)
        words = rows[:, 2:2 + self.max_words]
        wrong = (words < 1) | (words > self.rp.ids)
        bad = np.where(wrong.any(axis=1), wrong.argmax(axis=1) + 3, 0)
        safe = np.where(wrong, 1, words)
        rows = np.concatenate([rows[:, :2], safe, rows[:, 2 + self.max_words:]], axis=1)
        outs, stats = [], []
        for at in range(0, len(rows), chunk):
            out, status, _viol = simulate_rows(
                self.rp.prog, inputs=self.rp.kernel_inputs, rows=rows[at:at + chunk],
                outputs=self.rp.kernel_outputs, init=self.rp.init, tables=self.rp.host_tables)
            out[status != ROW_OK] = 0
            outs.append(whole_numbers(out[:, :-1]))
            stats.append(status)
        out = np.concatenate(outs) if outs else np.zeros((0, len(self.names)), np.int64)
        status = np.concatenate(stats) if stats else np.zeros(0, np.int32)
        status = np.where(bad != 0, ROW_OK, status)
        out[(status != ROW_OK) | (bad != 0)] = 0
        return out, bad, status

    @property
    def op(self):
        """The PyTorch op (``ptx_rows.RowPredicateOp``)."""
        if self._op is None:
            from .ptx_rows import RowPredicateOp

            self._op = RowPredicateOp(self.export)
        return self._op

    def run_torch(self, device: str) -> Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The op on ``device``, taking and giving NumPy arrays."""
        import torch

        def run(rows: np.ndarray):
            x = torch.as_tensor(np.asarray(rows, dtype=np.int64)).to(device)
            return tuple(t.cpu().numpy().astype(np.int64) for t in self.op(x))

        return run

    def rows(self, codes: Sequence[Optional[Sequence[int]]]) -> Tuple[List[int], np.ndarray]:
        """The inputs that reach the kernel, and their rows with K = 0."""
        kept = [i for i, c in enumerate(codes) if c is not None]
        rows = np.ones((len(kept), 2 + self.max_words), dtype=np.int64)
        rows[:, 0] = 0
        for j, i in enumerate(kept):
            rows[j, 1:] = codes[i]
        return kept, rows

    def parse_all(self, codes: Sequence[Optional[Sequence[int]]],
                  run: Optional[Callable[..., Any]] = None) -> List[Optional[List[List[int]]]]:
        """Every parse of every input: its answers for K = 0, 1, ...  Raises
        if the kernel reports a row as bad or not ok, or if a sentence has
        more parses than can be asked for (``max_rank``)."""
        run = run or self.run_cpu
        kept, first = self.rows(codes)
        out, bad, status = run(first)
        self._all_ok(bad, status)
        answers: List[Optional[List[List[int]]]] = [None] * len(codes)
        for j, i in enumerate(kept):
            answers[i] = [out[j].tolist()]
        trees = out[:, self.names.index("trees")]
        self._not_too_many(int(trees.max(initial=0)))
        more = np.repeat(np.arange(len(kept)), np.maximum(trees - 1, 0))
        if "pattern" in self.names and len(more):
            again = first[more].copy()
            starts = np.concatenate([[True], more[1:] != more[:-1]])
            at = np.arange(len(more))
            again[:, 0] = at - np.maximum.accumulate(np.where(starts, at, 0)) + 1
            out2, bad2, status2 = run(again)
            self._all_ok(bad2, status2)
            for j, row in zip(more.tolist(), out2.tolist()):
                answers[kept[j]].append(row)
        return answers

    def enumerate(self, x, op=None):
        """Every parse of ``[batch, 2 + max_words]`` rows with K = 0, on
        ``x``'s device: ``(first, sentence, k, more)``. ``first`` is each
        sentence's answer; ``more`` holds one answer for every further parse,
        all from one launch, with its sentence and parse number.

        Complete or an error: like ``parse_all`` it raises if a row is bad or
        not ok, or if a sentence has more than ``max_rank`` parses. It reads
        back those checks and the number of further parses, so it syncs with
        the host (``op`` doesn't). ``op`` takes the place of ``self.op``, for
        the same kernel run some other way."""
        import torch

        op = op or self.op
        first, bad, status = op(x)
        trees = first[:, self.names.index("trees")].to(torch.int64)
        wrong = ((bad != 0) | (status != ROW_OK)).any()
        most = trees.max() if len(x) else trees.sum()
        wrong, most = torch.stack([wrong.to(torch.int64), most]).tolist()
        if wrong:
            self._all_ok(bad.cpu().numpy(), status.cpu().numpy())
        self._not_too_many(most)
        extra = (trees - 1).clamp(min=0)
        sentence = torch.repeat_interleave(torch.arange(len(x), device=x.device), extra)
        starts = torch.cumsum(extra, 0) - extra
        k = torch.arange(len(sentence), device=x.device) - starts[sentence] + 1
        again = x[sentence]
        again[:, 0] = k
        more, bad, status = op(again)
        if bool(((bad != 0) | (status != ROW_OK)).any()):
            self._all_ok(bad.cpu().numpy(), status.cpu().numpy())
        return first, sentence, k, more

    def _not_too_many(self, trees: int) -> None:
        if trees > self.max_rank:
            raise ValueError(f"a sentence has {trees} parses, and parse numbers stop at "
                             f"{self.max_rank}: lower with a larger max_rank")

    @staticmethod
    def _all_ok(bad: np.ndarray, status: np.ndarray) -> None:
        if (np.asarray(bad) != 0).any() or (np.asarray(status) != ROW_OK).any():
            row = int(np.flatnonzero((np.asarray(bad) != 0) | (np.asarray(status) != ROW_OK))[0])
            raise ValueError(f"row {row}: bad {int(bad[row])}, status {int(status[row])}")
