#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests of the report-only CI plan (scripts/ci/ci_plan.py)."""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))
import ci_plan  # noqa: E402
from ci_plan import ALWAYS, CHECKS, CIRCUIT, EVERYTHING, LEGS, WAM  # noqa: E402

WORKFLOW = (ROOT / ".github/workflows/test.yml").read_text()


def selected(*paths):
    return set(ci_plan.plan([(p, "M", "100644") for p in paths])["selected"])


class Rules(unittest.TestCase):
    def test_one_target(self):
        self.assertEqual(selected("src/unifyweaver/targets/wam_go_target.pl"),
                         ALWAYS | {"leg_go", "leg_python", "kernels"})

    def test_c_target_selects_its_fact_table_job(self):
        self.assertLessEqual({"leg_c", "c_fact_table", "kernels"},
                             selected("src/unifyweaver/targets/wam_c_runtime/wam_runtime.h"))
        self.assertNotIn("leg_cpp", selected("src/unifyweaver/targets/wam_c_target.pl"))

    def test_two_targets_are_joined(self):
        both = selected("src/unifyweaver/targets/wam_go_target.pl",
                        "templates/targets/rust_wam/cell.rs.mustache")
        self.assertLessEqual({"leg_go", "leg_rust"}, both)
        self.assertNotIn("leg_haskell", both)

    def test_target_and_circuit_are_joined(self):
        self.assertLessEqual(CIRCUIT | {"r", "kernels"},
                             selected("src/unifyweaver/targets/wam_r_target.pl",
                                      "src/unifyweaver/targets/ptx_group.pl"))

    def test_shared_code_selects_everything(self):
        for path in ("src/unifyweaver/core/template_system.pl",
                     "src/unifyweaver/core/advanced/new_module.pl",
                     "src/unifyweaver/targets/wam_target.pl",
                     "src/unifyweaver/targets/wam_text_parser.pl",
                     "src/unifyweaver/targets/r_target.pl",
                     "src/unifyweaver/targets/common_generator.pl",
                     "src/unifyweaver/bindings/r_bindings.pl",
                     "tests/helpers/smoke_paths.pl",
                     "scripts/ci/install_swi_prolog.sh", "scripts/ci/ci_plan.py",
                     "scripts/setup_local.sh", ".github/workflows/test.yml",
                     "init.pl", ".gitmodules", "package.json",
                     "examples/benchmark/effective_distance.pl"):
            with self.subTest(path):
                self.assertEqual(selected(path), EVERYTHING)

    def test_unknown_paths_select_everything(self):
        for path in ("brand_new_dir/x.pl", "src/unifyweaver/targets/wam_newlang_target.pl",
                     "tests/fixtures/unknown.json", "tests/test_something_new.pl",
                     "prototypes/new_experiment/run.py", "docs/data.json"):
            with self.subTest(path):
                self.assertEqual(selected(path), EVERYTHING)

    def test_one_unknown_path_is_enough(self):
        self.assertEqual(selected("docs/README.md", "unknown.cfg"), EVERYTHING)

    def test_wam_shared_code_and_harness(self):
        for path in ("src/unifyweaver/targets/wam_ite_structurer.pl",
                     "tests/wam_conformance_fixtures.pl",
                     "tests/test_wam_cross_target_conformance.pl"):
            with self.subTest(path):
                self.assertEqual(selected(path), ALWAYS | WAM)

    def test_docs(self):
        self.assertEqual(selected("docs/proposals/X.md", "CHANGELOG.md"), ALWAYS)
        # The kernel tests check that these exist and say what they should.
        self.assertIn("kernels", selected("docs/design/WAM_TRANSITIVE_CLOSURE2_CONTRACT.md"))
        self.assertIn("kernels", selected("docs/WAM_LLVM_STATUS.md"))

    def test_new_file_in_a_claimed_place(self):
        # The JAX suites are discovered by glob, so a new one must count.
        path = "tests/test_wam_circuit_jax_new.py"
        self.assertEqual(ci_plan.checks_for(path, "A")[0], ALWAYS | CIRCUIT)

    def test_status_and_mode(self):
        path = "src/unifyweaver/targets/wam_go_target.pl"
        self.assertEqual(ci_plan.checks_for(path, "D")[0], EVERYTHING)
        self.assertEqual(ci_plan.checks_for(path, "T")[0], EVERYTHING)
        self.assertEqual(ci_plan.checks_for(path, "M", "120000")[0], EVERYTHING)
        self.assertEqual(ci_plan.checks_for("tests/rattle_check/maraca-pl", "M", "160000")[0],
                         EVERYTHING)

    def test_missing_or_empty_diff(self):
        self.assertEqual(set(ci_plan.plan(None)["selected"]), EVERYTHING)
        self.assertEqual(set(ci_plan.plan([])["selected"]), EVERYTHING)

    def test_nothing_else_names_a_standalone_experiment(self):
        ours = [f":!prototypes/{n}" for n in ci_plan.STANDALONE]
        for name in ci_plan.STANDALONE:
            with self.subTest(name):
                self.assertTrue((ROOT / "prototypes" / name).is_dir())
                found = subprocess.run(
                    ["git", "grep", "-lw", name, "--", ".", ":!*.md",
                     ":!scripts/ci/ci_plan.py", *ours],
                    cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(found.stdout, "")


class Workflow(unittest.TestCase):
    """The rules and test.yml must describe the same jobs."""

    def setUp(self):
        body = WORKFLOW[WORKFLOW.index("\njobs:\n"):]
        parts = re.split(r"(?m)^  (\w+):\n", body)
        self.jobs = dict(zip(parts[1::2], parts[2::2]))

    def test_report_needs_every_other_job(self):
        report = self.jobs.pop("ci_plan_report")
        self.assertEqual(set(re.findall(r"(?m)^      - (\w+)$", report)), set(self.jobs))

    def test_every_job_is_a_known_check(self):
        self.jobs.pop("ci_plan_report")
        names = set()
        for job, text in self.jobs.items():
            name = re.search(r"(?m)^    name: (.+)$", text)
            name = name[1] if name else job
            if "${{ matrix.target }}" in name:
                targets = re.search(r"(?m)^        target: \[(.+)\]$", text)[1].split(", ")
                self.assertEqual(targets, LEGS)
                names |= {name.replace("${{ matrix.target }}", t) for t in targets}
            else:
                names.add(name)
        self.assertEqual(names, set(CHECKS.values()))
        self.assertIn(f"- name: {ci_plan.KERNEL_STEP}", self.jobs["test"])

    def test_every_named_test_selects_the_job_that_runs_it(self):
        self.jobs.pop("ci_plan_report")
        one_check = {"wam_circuit_native": "circuit_native",
                     "wam_circuit_backend_parity": "circuit_backends",
                     "wam_circuit_torch_parity": "circuit_torch",
                     "wam_c_fact_table": "c_fact_table",
                     "wam_r_conformance": "r", "csharp_query_runtime_smoke": "csharp"}
        found = 0
        for job, text in self.jobs.items():
            for step in re.split(r"(?m)^      - ", text):
                paths = re.findall(r"[\w./-]+\.(?:pl|py|mjs|ps1)\b", step)
                paths += [m.replace(".", "/") + ".py"
                          for m in re.findall(r"(?<=\s)tests\.test_\w+", step)]
                if job == "test":
                    checks = {"kernels" if ci_plan.KERNEL_STEP in step else "core"}
                elif job == "wam_conformance_smoke":
                    # A step may name the legs it runs in.
                    legs = re.findall(r"matrix\.target == '(\w+)'", step.split("run:")[0])
                    checks = {f"leg_{t}" for t in legs or LEGS}
                else:
                    checks = {one_check[job]}
                for path in {p for p in paths if (ROOT / p).is_file()}:
                    found += 1
                    with self.subTest(job=job, path=path):
                        self.assertLessEqual(checks, selected(path))
        self.assertGreater(found, 100)

    def test_every_kernel_test_selects_the_kernel_step(self):
        runner = (ROOT / "tests/run_wam_fsharp_tests.pl").read_text()
        paths = re.findall(r"(?m)^fsharp_test\('([^']+)'", runner)
        self.assertGreater(len(paths), 15)
        for path in paths:
            with self.subTest(path):
                self.assertIn("kernels", selected(path))


class Diffs(unittest.TestCase):
    """changed_paths and event_range, on a small repository of their own."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.repo)
        self.git("init", "-q", "-b", "main")
        for path in ("docs/a.md", "docs/old name.md", "docs/gone.md"):
            self.write(path, path * 20)
        self.base = self.commit("base")

    def git(self, *args):
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
             "-c", "commit.gpgsign=false", *args],
            check=True, capture_output=True, text=True).stdout.strip()

    def write(self, path, text):
        (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / path).write_text(text)

    def commit(self, message):
        self.git("add", "-A")
        self.git("commit", "-qm", message)
        return self.git("rev-parse", "HEAD")

    def changed(self):
        return {p: (s, m) for p, s, m in ci_plan.changed_paths(self.base, "HEAD")}

    def test_edit_and_add(self):
        self.write("docs/a.md", "new")
        self.write("docs/añ b.md", "new")
        self.commit("edit")
        self.assertEqual(self.changed(), {"docs/a.md": ("M", "100644"),
                                          "docs/añ b.md": ("A", "100644")})
        self.assertEqual(set(ci_plan.plan(ci_plan.changed_paths(self.base, "HEAD"))["selected"]),
                         ALWAYS)

    def test_rename_delete_and_symlink_select_everything(self):
        for name, change in {
            "rename": lambda: self.git("mv", "docs/old name.md", "docs/new name.md"),
            "delete": lambda: self.git("rm", "-q", "docs/gone.md"),
            "symlink": lambda: (self.repo / "docs/link.md").symlink_to("a.md"),
        }.items():
            with self.subTest(name):
                self.git("reset", "-q", "--hard", self.base)
                change()
                self.commit(name)
                planned = ci_plan.plan(ci_plan.changed_paths(self.base, "HEAD"))
                self.assertEqual(set(planned["selected"]), EVERYTHING)

    def test_missing_history(self):
        self.assertIsNone(ci_plan.changed_paths("0" * 40, "HEAD"))
        self.assertIsNone(ci_plan.event_range("push", {"before": "0" * 40}))
        self.assertIsNone(ci_plan.event_range("push", {"before": "1" * 40}))
        self.assertIsNone(ci_plan.event_range("push", {}))
        self.assertIsNone(ci_plan.event_range("workflow_dispatch", {}))

    def test_pull_request_must_be_the_merge_of_its_own_head(self):
        self.git("checkout", "-qb", "topic")
        self.write("docs/a.md", "topic")
        head = self.commit("topic")
        self.git("checkout", "-q", "main")
        self.write("docs/b.md", "main moved on")
        base = self.commit("main")
        self.git("merge", "-q", "--no-ff", "-m", "merge", "topic")
        event = {"pull_request": {"head": {"sha": head}}}
        self.assertEqual(ci_plan.event_range("pull_request", event), (base, "HEAD"))
        # Only the pull request's own change, not what landed on main.
        self.assertEqual([c[0] for c in ci_plan.changed_paths(base, "HEAD")], ["docs/a.md"])
        event["pull_request"]["head"]["sha"] = base
        self.assertIsNone(ci_plan.event_range("pull_request", event))
        self.git("checkout", "-q", "topic")  # not a merge commit
        self.assertIsNone(ci_plan.event_range("pull_request", event))


class Comparison(unittest.TestCase):
    def jobs(self, **changes):
        ok = {"conclusion": "success"}
        jobs = {name: {"name": name, "conclusion": "success",
                       "steps": [{"name": "Install", **ok},
                                 {"name": ci_plan.KERNEL_STEP + " (all)", **ok}]}
                for name in CHECKS.values()}
        for check, conclusion in changes.items():
            job = jobs[CHECKS[check]]
            if conclusion is None:
                del jobs[CHECKS[check]]
            elif check in ("core", "kernels"):
                job["steps"][check == "kernels"]["conclusion"] = conclusion
            else:
                job["conclusion"] = conclusion
        return list(jobs.values())

    def compare(self, path, **changes):
        planned = ci_plan.plan([(path, "M", "100644")])
        out = ci_plan.compare(planned, ci_plan.results_by_check(self.jobs(**changes)))
        return out, ci_plan.summary({**planned, **out})

    def test_all_green(self):
        out, text = self.compare("docs/a.md")
        self.assertEqual((out["missed"], out["no_result"]), ([], []))
        self.assertEqual(set(out["would_skip"]), EVERYTHING - ALWAYS)
        self.assertIn("No failure in any of them", text)

    def test_failure_in_a_skipped_check_is_a_miss(self):
        out, text = self.compare("docs/a.md", leg_go="failure")
        self.assertEqual(out["missed"], ["leg_go"])
        self.assertIn("Would have missed a failure in: leg_go", text)

    def test_failure_in_a_selected_check_is_not(self):
        out, _ = self.compare("src/unifyweaver/targets/wam_go_target.pl", leg_go="failure")
        self.assertEqual(out["missed"], [])

    def test_kernel_step_is_told_apart_from_the_rest_of_its_job(self):
        out, _ = self.compare("docs/a.md", kernels="failure")
        self.assertEqual(out["missed"], ["kernels"])
        out, _ = self.compare("docs/a.md", core="failure", kernels="skipped")
        self.assertEqual((out["missed"], out["no_result"]), ([], ["kernels"]))

    def test_absent_and_cancelled_jobs_are_not_evidence(self):
        out, text = self.compare("docs/a.md", leg_go=None, r="cancelled")
        self.assertEqual(out["no_result"], ["leg_go", "r"])
        self.assertEqual(out["results"]["leg_go"], "absent")
        self.assertIn("No result to compare for: leg_go, r", text)

    def test_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            event = Path(tmp, "event.json")
            event.write_text('{"number": 7}')
            env = {"GITHUB_EVENT_NAME": "pull_request", "GITHUB_EVENT_PATH": str(event),
                   "GITHUB_REPOSITORY": "o/r", "GITHUB_RUN_ID": "1",
                   "GITHUB_RUN_ATTEMPT": "2", "GITHUB_SHA": "abc",
                   "GITHUB_STEP_SUMMARY": str(Path(tmp, "summary.md"))}
            api = mock.Mock(stdout=__import__("json").dumps({"jobs": self.jobs()}))
            self.addCleanup(os.chdir, os.getcwd())
            os.chdir(tmp)
            with mock.patch.dict(os.environ, env), \
                    mock.patch.object(ci_plan, "event_range", return_value=None), \
                    mock.patch.object(ci_plan.subprocess, "run", return_value=api) as run:
                ci_plan.report()
            self.assertIn("runs/1/attempts/2/jobs", run.call_args[0][0][2])
            self.assertIn("Would have run everything", Path(tmp, "summary.md").read_text())
            self.assertIn('"pull_request": 7', Path(tmp, "ci_plan_report.json").read_text())


if __name__ == "__main__":
    unittest.main()
