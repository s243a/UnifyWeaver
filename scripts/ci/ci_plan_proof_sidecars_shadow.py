#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Offline parallel-shadow experiment. It never changes or activates CI policy.

Read the same diff as ci_plan.py, adding only the opt-in Lean/AnTT sidecar
namespaces after the original safety fallbacks. Keep the original seven-day
trial separate: this experiment has its own policy hash and evidence window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import ci_plan

# Deliberately no proof-wide, target-wide, fixture-wide or prototype-wide rule.
PATHS = re.compile(
    r"src/unifyweaver/targets/(?:lean_sidecars|antt_sidecars)\.pl$"
    r"|src/unifyweaver/targets/lean_sidecar_assets/"
    r"|tests/(?:lean_sidecar|antt_sidecar)/"
    r"|tests/fixtures/antt/"
)
# Besides the baseline's build/loader names, recognize proof-toolchain and
# build markers that do not have a generic configuration-file suffix.
PROOF_BUILD_FILE = re.compile(
    r"(?:.*/)?(?:lean-toolchain|lakefile\.lean|lake-manifest\.json"
    r"|rust-toolchain|BUILD(?:\.bazel)?|WORKSPACE(?:\.bazel)?|MODULE\.bazel"
    r"|[^/]+\.bzl|\.bazelrc)$"
)
REFS = r"lean_sidecars|antt_sidecars|lean_sidecar_assets|tests/(lean_sidecar|antt_sidecar)|fixtures/antt"
EXCLUDE = (
    ":(top,exclude)*.md", ":(top,exclude)src/unifyweaver/targets/lean_sidecars.pl",
    ":(top,exclude)src/unifyweaver/targets/antt_sidecars.pl",
    ":(top,exclude)src/unifyweaver/targets/lean_sidecar_assets", ":(top,exclude)tests/lean_sidecar",
    ":(top,exclude)tests/antt_sidecar", ":(top,exclude)tests/fixtures/antt",
    ":(top,exclude)scripts/ci/ci_plan_proof_sidecars_shadow.py",
    ":(top,exclude)tests/test_ci_plan_proof_sidecars_shadow.py",
)


def externally_named(tree):
    """Any external literal reference, including one in a new test, fails full.

    Literal reference scans are conservative evidence, not a proof against
    dynamically constructed paths. An unreadable tree or git error fails full.
    """
    try:
        p = subprocess.run(
            ["git", "grep", "-qE", "-e", REFS, tree, "--", ":/", *EXCLUDE],
            capture_output=True,
        )
        return p.returncode != 1
    except OSError:
        return True


def plan(changes, tree="HEAD", *, event="pull_request"):
    baseline = ci_plan.plan(changes, tree)
    selected, files, why = set(ci_plan.ALWAYS), [], []
    # Scan at most once per plan; never reuse a mutable ref or a repository
    # result across calls (the caller can change repository or move HEAD).
    external_refs = None
    if event != "pull_request" or not changes:
        selected = set(ci_plan.EVERYTHING)
        why = ["only readable, nonempty pull-request diffs are candidates"]
    else:
        for path, status, mode in changes:
            checks, reason = ci_plan.checks_for(path, status, mode, tree)
            if PATHS.match(path) and (ci_plan.BUILD_FILE.match(path) or PROOF_BUILD_FILE.match(path)):
                checks, reason = ci_plan.EVERYTHING, "proof-sidecar build or loader file"
            elif reason == "no rule claims it" and PATHS.match(path):
                if external_refs is None:
                    external_refs = externally_named(tree)
                if external_refs:
                    reason = "proof sidecar is named elsewhere, or git cannot say"
                else:
                    checks, reason = ci_plan.ALWAYS, "candidate isolated proof sidecar"
            selected.update(checks)
            files.append({"path": path, "status": status, "checks": sorted(checks), "reason": reason})
            if reason not in ("claimed", "candidate isolated proof sidecar"):
                why.append(f"{path}: {reason}")
    policy = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    baseline_policy = hashlib.sha256(Path(ci_plan.__file__).read_bytes()).hexdigest()
    return {
        "experiment": "proof_sidecars_parallel_shadow_v1", "policy_sha256": policy,
        "baseline_policy_sha256": baseline_policy, "tree": tree, "event": event,
        "selected": sorted(selected), "baseline_selected": baseline["selected"],
        "additional_would_skip": sorted(set(baseline["selected"]) - selected),
        "files": files, "everything_because": why,
        "activation": "none; offline report only",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("head")
    p.add_argument("--event", default="unknown")
    args = p.parse_args()
    print(json.dumps(plan(ci_plan.changed_paths(args.base, args.head), args.head, event=args.event), indent=2))


if __name__ == "__main__":
    main()
