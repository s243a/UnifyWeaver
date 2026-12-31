#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Which CI checks can a change affect? Report only: nothing is skipped.

Every job in test.yml still runs. After they finish, the `ci_plan_report` job
runs this script, which works out the checks a path-based plan would have run,
reads the real results of the same run, and records any check that failed
although the plan would have skipped it (a "miss").

The rules are an allowlist. A path that no rule claims selects every check, and
so does a deleted or renamed file, a symlink, a submodule, a new build file, and a
diff that cannot be read. Only pull requests are ever narrowed: main, manual,
nightly and release runs select every check.

The rules rest on file reads traced in December 2026, which show what was read,
not what never can be. The trial is there to test them.

    python3 scripts/ci/ci_plan.py plan BASE HEAD     # try it on two commits
    python3 scripts/ci/ci_plan.py report             # what CI runs
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OWN_JOB = "CI plan (report only)"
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

# Experiments that no CI job runs. Once any other file names one, a change to
# that one selects everything (see named_elsewhere).
STANDALONE = [
    "bounded_grammar_probe", "embedding_student_sweep", "fuller_frames",
    "gating_topk_coverage", "noun_rules", "other_party", "other_wordings",
    "parser_comparison", "related_words", "role_voice_scoring", "rule_gates",
    "sentence_claims", "trainable_gate", "tree_distance_potentials",
    "who_did_what",
]


COMPILERS = [*LEGS, "r", "fsharp", "llvm", "javascript", "kotlin"]


def _target(name, *checks):
    """What belongs to one WAM target: templates, runtime, tests.

    The Python leg comes along as the cheapest one that loads every compiler.
    """
    return (
        rf"src/unifyweaver/targets/wam_{name}_"
        rf"|templates/targets/{name}_wam/"
        rf"|tests/(core/)?test_wam_{name}_",
        {"leg_python", *checks},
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
    # The harness loads the compilers of 13 WAM targets into one process, in
    # every leg and in the R job. So any of them can break any of those.
    (rf"src/unifyweaver/targets/wam_({'|'.join(COMPILERS)})_.+\.pl$"
     rf"|src/unifyweaver/bindings/({'|'.join(COMPILERS)})_wam_bindings\.pl$",
     WAM),
    # The kernel step's own runner, contracts and fixtures.
    (r"tests/run_wam_fsharp_tests\.pl$"
     r"|tests/test_wam_\w+_contract_parity\.pl$"
     r"|tests/core/test_wam_lmdb_cross_target_conformance\.pl$"
     r"|tests/fixtures/(\w+_contract_oracle\.pl$|wam_fsharp_|fsharp_redo_answers/)"
     # The contract tests read documents in these two folders.
     r"|docs/design/.+\.md$|docs/[^/]+\.md$", {"kernels"}),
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
    (r"docs/(proposals|reports|handoff|development|guides|targets|tutorials)/.+\.md$"
     r"|(README|CHANGELOG|CONTRIBUTING|FUTURE_WORK)\.md$", ()),
]
RULES = [(re.compile(p), frozenset(c)) for p, c in RULES]

REGULAR_FILE = {"100644", "100755"}
# A new one of these can change how files around it are built or loaded.
BUILD_FILE = re.compile(
    r"(.*/)?(package(-lock)?\.json|requirements[^/]*\.txt|setup\.py|conftest\.py"
    r"|__(init|main)__\.py|(init|load|pack)\.pl|Makefile|CMakeLists\.txt|Dockerfile"
    r"|go\.(mod|sum)|build\.sbt|mix\.exs|\.git\w+"
    r"|[^/]+\.(csproj|fsproj|sln|props|targets|cabal|lock|ya?ml|toml|cfg|ini))"
    r"(\.mustache)?$")


def checks_for(path, status="M", mode="100644", tree="HEAD"):
    """(checks, reason) for one changed path."""
    if status not in ("A", "M"):
        return EVERYTHING, f"status {status}"
    if mode not in REGULAR_FILE:
        return EVERYTHING, "symlink or submodule"
    if status == "A" and BUILD_FILE.match(path):
        return EVERYTHING, "new build or loader file"
    experiment = re.match(rf"prototypes/({'|'.join(STANDALONE)})/", path)
    if experiment and named_elsewhere(experiment[1], tree):
        return EVERYTHING, "another file names this experiment"
    hits = [checks for pattern, checks in RULES if pattern.match(path)]
    if not hits:
        return EVERYTHING, "no rule claims it"
    return ALWAYS.union(*hits), "claimed"


@functools.cache
def named_elsewhere(name, tree):
    """Does any other file in this tree name the experiment, or can git not say?

    Another experiment counts too, because a CI job may come to load that one.
    Documents don't: that is a judgement, not proof that nothing follows them.
    """
    try:
        return subprocess.run(
            ["git", "grep", "-qw", "-e", name, tree, "--", ".", ":!*.md",
             ":!scripts/ci/ci_plan.py", ":!tests/test_ci_plan.py", f":!prototypes/{name}"],
            capture_output=True).returncode != 1  # 1 is "no match"
    except OSError:
        return True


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


def plan(changes, tree="HEAD"):
    """The checks that a set of changes ending in `tree` selects, and why."""
    if not changes:  # None (unreadable) or empty: both are a reason to run all
        return {"selected": sorted(EVERYTHING), "files": [],
                "everything_because": ["the diff is missing or empty"]}
    selected, files, why = set(ALWAYS), [], []
    for path, status, mode in changes:
        checks, reason = checks_for(path, status, mode, tree)
        selected |= checks
        files.append({"path": path, "status": status, "checks": sorted(checks)})
        if reason != "claimed":
            why.append(f"{path}: {reason}")
    return {"selected": sorted(selected), "files": files, "everything_because": why}


def pull_request_range(event):
    """(base, head) commits of the tree CI tested, or None if not certain.

    CI checks out the merge of the pull request into its base branch. Its first
    parent is that base, and its second must be the pull request's own head.
    """
    try:
        head, base, own = git("rev-parse", "HEAD", "HEAD^1", "HEAD^2").decode().split()
    except (subprocess.CalledProcessError, OSError):
        return None
    return (base, head) if own == event["pull_request"]["head"]["sha"] else None


def workflow_steps(text):
    """Job name as GitHub shows it -> the named steps that must succeed in it."""
    parts = re.split(r"(?m)^  (\w+):\n", text[text.index("\njobs:\n"):])
    required = {}
    for job, body in zip(parts[1::2], parts[2::2]):
        name = re.search(r"(?m)^    name: (.+)$", body)
        name = name[1] if name else job
        for leg in LEGS if "${{ matrix.target }}" in name else [None]:
            steps = []
            for step in re.split(r"(?m)^      - ", body)[1:]:
                title = re.match(r"name: (.+)", step)
                condition = re.search(r"(?m)^        if: (.+)$", step)
                condition = condition[1] if condition else ""
                legs = re.findall(r"matrix\.target == '(\w+)'", condition)
                if title and "always()" not in condition and "failure()" not in condition \
                        and (not legs or leg in legs):
                    steps.append(title[1])
            required[name.replace("${{ matrix.target }}", str(leg))] = steps
    return required


def check_result(check, jobs, required):
    """success or failure, or else why this run says nothing about the check."""
    if len(jobs) != 1:
        return "ambiguous" if jobs else "absent"
    job = jobs[0]
    if job["status"] != "completed" or not job["conclusion"]:
        return "unfinished"
    ended = {}
    for step in job["steps"]:
        ended.setdefault(step["name"], []).append(step["conclusion"])
    bad = {"failure", "timed_out"}
    if job["conclusion"] == "timed_out":
        bad.add("cancelled")  # how the step that the timeout hit may be marked
    kernel = {s for s in required if s.startswith(KERNEL_STEP)}
    failed = {s for s in required if bad & set(ended.get(s, []))}
    mine = kernel if check == "kernels" else set(required) - kernel
    if failed & mine:
        return "failure"
    # Bad for a reason that no step shows. A job with one check answers for it.
    # In the shared job a timeout could belong to either, so neither gets it.
    if check != "kernels" and not failed and (
            job["conclusion"] == "failure" or job["conclusion"] == "timed_out" and not kernel):
        return "failure"
    if job["conclusion"] in ("success", "failure", "timed_out") and mine \
            and all(ended.get(s) == ["success"] for s in mine):
        return "success"
    # Cancelled, or a step that should have run did not.
    if job["conclusion"] in ("success", "failure") or failed:
        return "incomplete"
    return job["conclusion"]


def results_by_check(jobs, workflow):
    required = workflow_steps(workflow)
    return {check: check_result(check, [j for j in jobs if j["name"] == name],
                                required.get(name, []))
            for check, name in CHECKS.items()}


def compare(planned, results, attempt=1, unexpected=()):
    """What skipping would have meant for this run."""
    skipped = sorted(EVERYTHING - set(planned["selected"]))
    missed = [c for c in skipped if results[c] == "failure"]
    no_result = sorted(c for c, r in results.items() if r not in ("success", "failure"))
    # A re-run repeats only part of a run, so it is never counted as evidence.
    complete = not no_result and not unexpected and attempt == 1
    return {
        "would_skip": skipped,
        "missed": missed,
        "no_result": no_result,
        "unexpected_jobs": sorted(unexpected),
        "complete": complete,
        # Only `clean` counts towards the trial, and only `miss` against it.
        "verdict": "miss" if missed else "nothing skipped" if not skipped
                   else "clean" if complete else "incomplete",
        "results": results,
    }


def summary(report):
    everything = report["everything_because"]
    lines = ["## CI plan (report only: every check ran)", ""]
    if report["would_skip"]:
        lines.append(f"- Would have skipped: {', '.join(report['would_skip'])}")
    lines.append({
        "miss": f"- **Would have missed a failure in: {', '.join(report['missed'])}**",
        "clean": "- All of them passed",
        "incomplete": "- No observed misses, but incomplete: not counted as evidence",
        "nothing skipped": "- Would have run everything",
    }[report["verdict"]])
    if report["no_result"]:
        lines.append("- No result for: " + ", ".join(
            f"{c} ({report['results'][c]})" for c in report["no_result"]))
    if report["unexpected_jobs"]:
        lines.append(f"- Jobs the plan does not know: {', '.join(report['unexpected_jobs'])}")
    if everything:
        lines += ["", "Everything was selected because of:", ""]
        lines += [f"- `{reason}`" for reason in everything[:20]]
    return "\n".join(lines) + "\n"


def report():
    env = os.environ
    event = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text())
    base_head = None
    if env["GITHUB_EVENT_NAME"] == "pull_request":
        base_head = pull_request_range(event)
        planned = plan(changed_paths(*base_head), base_head[1]) if base_head else plan(None)
    else:
        planned = {"selected": sorted(EVERYTHING), "files": [],
                   "everything_because": ["only pull requests are narrowed"]}
    attempt = int(env["GITHUB_RUN_ATTEMPT"])
    url = (f"repos/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}"
           f"/attempts/{attempt}/jobs?per_page=100")
    jobs = json.loads(subprocess.run(
        ["gh", "api", url], check=True, stdout=subprocess.PIPE).stdout)["jobs"]
    workflow = (ROOT / ".github/workflows/test.yml").read_text()
    out = {
        "run_id": env["GITHUB_RUN_ID"], "attempt": attempt,
        "event": env["GITHUB_EVENT_NAME"], "pull_request": event.get("number"),
        "pull_request_head": event.get("pull_request", {}).get("head", {}).get("sha"),
        "base": base_head and base_head[0], "tested": env["GITHUB_SHA"],
        "policy": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12],
        **planned,
        **compare(planned, results_by_check(jobs, workflow), attempt,
                  {j["name"] for j in jobs} - {*CHECKS.values(), OWN_JOB}),
    }
    Path("ci_plan_report.json").write_text(json.dumps(out, indent=1) + "\n")
    text = summary(out)
    print(text)
    with open(env.get("GITHUB_STEP_SUMMARY", os.devnull), "a") as f:
        f.write(text)


def main(argv):
    if argv[:1] == ["report"] and len(argv) == 1:
        report()
    elif argv[:1] == ["plan"] and len(argv) == 3:
        print(json.dumps(plan(changed_paths(argv[1], argv[2]), argv[2]), indent=1))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
