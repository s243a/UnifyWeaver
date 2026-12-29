#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Which CI checks can a change affect? Report only: nothing is skipped.

Every job in test.yml still runs. After they finish, the `ci_plan_report` job
runs this script, which works out the checks a path-based plan would have run,
reads the real results of the same run, and records any check that failed
although the plan would have skipped it (a "miss").

The rules are an allowlist. A path that no rule claims selects every check, and
so does a deleted or renamed file, a symlink, a submodule, and a diff that
cannot be read. So a wrong guess costs machine time, not a missed check.

    python3 scripts/ci/ci_plan.py plan BASE HEAD     # try it on two commits
    python3 scripts/ci/ci_plan.py report             # what CI runs
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

LEGS = ["haskell", "python", "go", "rust", "c", "cpp", "wat", "scala", "elixir"]

# check -> the job in test.yml that runs it. `core` and `kernels` share a job:
# `kernels` is the one step named by KERNEL_STEP, `core` is every other step.
KERNEL_STEP = "Run F# WAM target tests"
CHECKS = {
    "core": "test",
    "kernels": "test",
    "circuit_native": "WAM Circuit native SWI",
    "circuit_backends": "WAM Circuit backend parity",
    "circuit_torch": "WAM Circuit PyTorch parity",
    "c_fact_table": "WAM C fact-table regressions",
    "r": "WAM R Conformance (interpreter + functions)",
    "csharp": "C# Query Runtime Smoke",
    **{f"leg_{t}": f"WAM Conformance Smoke ({t})" for t in LEGS},
}

EVERYTHING = frozenset(CHECKS)
# Scala and C# stay on until their file reads have been traced.
ALWAYS = frozenset({"core", "leg_scala", "csharp"})
CIRCUIT = frozenset({"circuit_native", "circuit_backends", "circuit_torch"})
# What reads the code that only WAM targets share, or the conformance harness.
WAM = frozenset({"kernels", "r", "c_fact_table"} | {f"leg_{t}" for t in LEGS})
# The harness loads all 13 WAM targets in one process. The Python leg is the
# cheapest one, so it stands guard against a target that breaks the load.
LOADS_ALL_TARGETS = "leg_python"

# Experiments that nothing in CI names (test_ci_plan.py checks that).
STANDALONE = [
    "bounded_grammar_probe", "embedding_student_sweep", "fuller_frames",
    "gating_topk_coverage", "noun_rules", "other_party", "other_wordings",
    "parser_comparison", "related_words", "role_voice_scoring", "rule_gates",
    "sentence_claims", "trainable_gate", "tree_distance_potentials",
    "who_did_what",
]


def _target(name, *checks):
    """Everything named after one WAM target: compiler, templates, tests."""
    return (
        rf"src/unifyweaver/targets/wam_{name}_"
        rf"|templates/targets/{name}_wam/"
        rf"|src/unifyweaver/bindings/{name}_wam_bindings\.pl$"
        rf"|tests/(core/)?test_wam_{name}_",
        {LOADS_ALL_TARGETS, *checks},
    )


# (pattern matched at the start of the path, checks). All matches are joined.
RULES = [
    # One WAM target. The step named after F# also tests the kernels of C,
    # Rust, Go, Scala, R, Haskell, Elixir and LLVM.
    *[_target(t, f"leg_{t}", "kernels") for t in LEGS if t != "c"],
    _target("c", "leg_c", "kernels", "c_fact_table"),
    _target("r", "r", "kernels"),
    _target("fsharp", "kernels"),
    _target("llvm", "kernels"),
    _target("javascript"),
    _target("kotlin"),
    # The kernel step's own runner, contracts and fixtures.
    (r"tests/run_wam_fsharp_tests\.pl$"
     r"|tests/test_wam_\w+_contract_parity\.pl$"
     r"|tests/core/test_wam_lmdb_cross_target_conformance\.pl$"
     r"|tests/fixtures/(\w+_contract_oracle\.pl$|wam_fsharp_|fsharp_redo_answers/)"
     r"|docs/design/WAM_\w+_CONTRACT\.md$"
     r"|docs/WAM_LLVM_STATUS\.md$", {"kernels"}),
    # Code that only WAM targets share, and the conformance harness.
    (r"src/unifyweaver/targets/wam_(clause_chain|ite_structurer|ir_mode"
     r"|runtime_parser_capability)\.pl$"
     r"|tests/test_wam_cross_target_conformance\.pl$"
     r"|tests/wam_conformance_fixtures\.pl$"
     r"|tests/test_wam_(clause_cut_answers|clause_cut_scope|aggregate_answers)\.pl$"
     r"|tests/fixtures/(aggregate_answers/|haskell_conformance_driver\.hs$)",
     WAM),
    # Circuits, PTX row kernels, the grammar and the word-sense experiments.
    (r"src/unifyweaver/targets/(wam_circuit_|ptx_)"
     r"|src/unifyweaver/grammar/"
     r"|tests/(test_)?(wam_circuit|ptx)_"
     r"|tests/test_(bounded_grammar|nested_grammar|grammar_chart|grammar_nested"
     r"|role_voice_pairs|masked_sense|observed_word_sense|visible_word)"
     r"|tests/grammar_chart_cases\.pl$"
     r"|tests/fixtures/(bounded_grammar_fixtures|role_voice_pairs"
     r"|soft_verdict_thresholds|wcc_mod_)"
     r"|scripts/(ptx_rows|grammar_chart|anc_tree_dist_row_case)\.pl$"
     r"|examples/(ptx_|wam_circuit_|masked_sense_mapping/|observed_word_sense/"
     r"|visible_word_sense/)"
     r"|benchmarks/(ptx_|wam_circuit_)"
     r"|prototypes/(one_model|clause_rules|missing_rules|attention_links"
     r"|trained_heads|fallback_rules"
     r"|sentence_structure_test|wam_circuit_numbers)/", CIRCUIT),
    # Only the core steps read these.
    (r"src/unifyweaver/targets/rattle_|templates/targets/rattle_wam/"
     r"|tests/test_rattle_|tests/fixtures/rattle|tests/rattle_check/", ()),
    (r"src/unifyweaver/targets/csharp_|tests/(core/)?test_csharp_", ()),
    (r"prototypes/mu_cosine/", ()),
    (rf"prototypes/({'|'.join(STANDALONE)})/", ()),
    (r"docs/.+\.md$|[^/]+\.md$", ()),
]
RULES = [(re.compile(p), frozenset(c)) for p, c in RULES]

REGULAR_FILE = {"100644", "100755"}


def checks_for(path, status="M", mode="100644"):
    """(checks, reason) for one changed path."""
    if status not in ("A", "M"):
        return EVERYTHING, f"status {status}"
    if mode not in REGULAR_FILE:
        return EVERYTHING, "symlink or submodule"
    hits = [checks for pattern, checks in RULES if pattern.match(path)]
    if not hits:
        return EVERYTHING, "no rule claims it"
    return ALWAYS.union(*hits), "claimed"


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def changed_paths(base, head):
    """[(path, status, mode)] between two trees, or None if git cannot say."""
    try:
        raw = git("diff", "--raw", "-z", "--no-renames", "--no-abbrev", base, head, "--")
        fields = raw.decode("utf-8", "surrogateescape").split("\0")[:-1]
        changes = []
        for meta, path in zip(fields[::2], fields[1::2], strict=True):
            old_mode, new_mode, _, _, status = meta.split(" ")
            # A symlink that becomes a file is a change of type, status T.
            changes.append((path, status, old_mode if status == "D" else new_mode))
        return changes
    except (subprocess.CalledProcessError, OSError, ValueError):
        return None


def plan(changes):
    """The checks a set of changes selects, and why."""
    if not changes:  # None (unreadable) or empty: both are a reason to run all
        return {"selected": sorted(EVERYTHING), "files": [],
                "everything_because": ["the diff is missing or empty"]}
    selected, files, why = set(ALWAYS), [], []
    for path, status, mode in changes:
        checks, reason = checks_for(path, status, mode)
        selected |= checks
        files.append({"path": path, "status": status, "checks": sorted(checks)})
        if reason != "claimed":
            why.append(f"{path}: {reason}")
    return {"selected": sorted(selected), "files": files, "everything_because": why}


def event_range(event_name, event):
    """(base, head) of the tree CI tested, or None when it is not certain."""
    if event_name == "pull_request":
        # CI checks out the merge of the pull request into its base branch.
        # Its first parent is that base, its second must be the PR's own head.
        try:
            parents = git("rev-parse", "HEAD^1", "HEAD^2").decode().split()
        except (subprocess.CalledProcessError, OSError):
            return None
        if parents[1] != event["pull_request"]["head"]["sha"]:
            return None
        return parents[0], "HEAD"
    if event_name == "push":
        before = event.get("before", "")
        if not re.fullmatch(r"[0-9a-f]{40}", before) or set(before) == {"0"}:
            return None
        try:
            git("fetch", "--quiet", "--depth=1", "origin", before)
        except (subprocess.CalledProcessError, OSError):
            return None
        return before, "HEAD"
    return None


def results_by_check(jobs):
    """check -> success, failure, ... or `absent` when no such job reported."""
    by_name = {job["name"]: job for job in jobs}
    results = {}
    for check, name in CHECKS.items():
        job = by_name.get(name)
        if job is None:
            results[check] = "absent"
        elif name == "test":
            kernel = [s for s in job["steps"] if s["name"].startswith(KERNEL_STEP)]
            rest = [s for s in job["steps"] if not s["name"].startswith(KERNEL_STEP)]
            results[check] = worst(kernel if check == "kernels" else rest)
        else:
            results[check] = job["conclusion"] or "unfinished"
    return results


def worst(steps):
    found = {s["conclusion"] or "unfinished" for s in steps}
    for conclusion in ("failure", "timed_out", "cancelled", "unfinished"):
        if conclusion in found:
            return conclusion
    # No step ran, or the step was never reached because an earlier one failed.
    return "success" if "success" in found else "skipped" if found else "absent"


def compare(planned, results):
    """What skipping would have meant for this run."""
    skipped = sorted(EVERYTHING - set(planned["selected"]))
    return {
        "would_skip": skipped,
        # A real failure in a check the plan would have skipped.
        "missed": [c for c in skipped if results[c] in ("failure", "timed_out")],
        # Not evidence either way: the check has no real result in this run.
        "no_result": sorted(c for c, r in results.items()
                            if r not in ("success", "failure", "timed_out")),
        "results": results,
    }


def summary(report):
    everything = report["everything_because"]
    lines = ["## CI plan (report only: every check ran)", ""]
    if report["missed"]:
        lines.append(f"**Would have missed a failure in: {', '.join(report['missed'])}**")
    elif report["would_skip"]:
        lines.append(f"- Would have skipped: {', '.join(report['would_skip'])}")
        lines.append("- No failure in any of them")
    else:
        lines.append("- Would have run everything")
    if report["no_result"]:
        lines.append(f"- No result to compare for: {', '.join(report['no_result'])}")
    if everything:
        lines += ["", f"Everything was selected by {len(everything)} path(s):", ""]
        lines += [f"- `{reason}`" for reason in everything[:20]]
    return "\n".join(lines) + "\n"


def report():
    event_name = os.environ["GITHUB_EVENT_NAME"]
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    base_head = event_range(event_name, event)
    planned = plan(changed_paths(*base_head) if base_head else None)
    run = f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    jobs = json.loads(subprocess.run(
        ["gh", "api", f"{run}/attempts/{attempt}/jobs?per_page=100"],
        check=True, stdout=subprocess.PIPE).stdout)["jobs"]
    out = {
        "run_id": os.environ["GITHUB_RUN_ID"], "attempt": attempt,
        "event": event_name, "sha": os.environ["GITHUB_SHA"],
        "pull_request": event.get("number"),
        **planned, **compare(planned, results_by_check(jobs)),
    }
    Path("ci_plan_report.json").write_text(json.dumps(out, indent=1) + "\n")
    text = summary(out)
    print(text)
    with open(os.environ.get("GITHUB_STEP_SUMMARY", os.devnull), "a") as f:
        f.write(text)


def main(argv):
    if argv[:1] == ["report"] and len(argv) == 1:
        report()
    elif argv[:1] == ["plan"] and len(argv) == 3:
        print(json.dumps(plan(changed_paths(argv[1], argv[2])), indent=1))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
