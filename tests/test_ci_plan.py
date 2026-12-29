#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Tests of the report-only CI plan (scripts/ci/ci_plan.py)."""
import json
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
        for path in ("templates/targets/go_wam/state.go.mustache",
                     "tests/test_wam_go_effective_distance_smoke.pl"):
            with self.subTest(path):
                self.assertEqual(selected(path), ALWAYS | {"leg_go", "leg_python", "kernels"})

    def test_a_compiler_selects_every_leg(self):
        # The harness loads all of them into one process.
        for path in ("src/unifyweaver/targets/wam_go_target.pl",
                     "src/unifyweaver/targets/wam_kotlin_target.pl",
                     "src/unifyweaver/targets/wam_c_runtime/nested/part.pl",
                     "src/unifyweaver/bindings/rust_wam_bindings.pl"):
            with self.subTest(path):
                self.assertEqual(selected(path), ALWAYS | WAM)

    def test_c_target_selects_its_fact_table_job(self):
        self.assertLessEqual({"leg_c", "c_fact_table", "kernels"},
                             selected("src/unifyweaver/targets/wam_c_runtime/wam_runtime.h"))
        self.assertNotIn("leg_cpp",
                         selected("src/unifyweaver/targets/wam_c_runtime/wam_runtime.h"))

    def test_two_targets_are_joined(self):
        both = selected("templates/targets/go_wam/state.go.mustache",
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
                     "prototypes/new_experiment/run.py", "docs/data.json",
                     "docs/new_folder/x.md", "docs/proposals/data.json", "NOTES.md"):
            with self.subTest(path):
                self.assertEqual(selected(path), EVERYTHING)

    def test_one_unknown_path_is_enough(self):
        self.assertEqual(selected("docs/proposals/X.md", "unknown.cfg"), EVERYTHING)

    def test_wam_shared_code_and_harness(self):
        for path in ("src/unifyweaver/targets/wam_ite_structurer.pl",
                     "tests/wam_conformance_fixtures.pl",
                     "tests/test_wam_cross_target_conformance.pl"):
            with self.subTest(path):
                self.assertEqual(selected(path), ALWAYS | WAM)

    def test_docs(self):
        self.assertEqual(selected("docs/proposals/X.md", "CHANGELOG.md"), ALWAYS)
        # The kernel tests read documents in these two folders, so a new file
        # there counts as well.
        for path in ("docs/design/WAM_TRANSITIVE_CLOSURE2_CONTRACT.md",
                     "docs/WAM_LLVM_STATUS.md", "docs/design/BRAND_NEW.md", "docs/NEW.md"):
            with self.subTest(path):
                self.assertEqual(ci_plan.checks_for(path, "A")[0], ALWAYS | {"kernels"})

    def test_new_file_in_a_claimed_place(self):
        # The JAX suites are discovered by glob, so a new one must count.
        path = "tests/test_wam_circuit_jax_new.py"
        self.assertEqual(ci_plan.checks_for(path, "A")[0], ALWAYS | CIRCUIT)

    def test_new_build_or_loader_file_selects_everything(self):
        for path in ("templates/targets/go_wam/go.mod.mustache",
                     "templates/targets/rust_wam/Cargo.toml.mustache",
                     "src/unifyweaver/targets/wam_circuit_py/__init__.py",
                     "prototypes/noun_rules/conftest.py",
                     "prototypes/mu_cosine/requirements.txt"):
            with self.subTest(path):
                self.assertEqual(ci_plan.checks_for(path, "A")[0], EVERYTHING)

    def test_status_and_mode(self):
        path = "templates/targets/go_wam/state.go.mustache"
        self.assertEqual(ci_plan.checks_for(path, "D")[0], EVERYTHING)
        self.assertEqual(ci_plan.checks_for(path, "T")[0], EVERYTHING)
        self.assertEqual(ci_plan.checks_for(path, "M", "120000")[0], EVERYTHING)
        self.assertEqual(ci_plan.checks_for("tests/rattle_check/maraca-pl", "M", "160000")[0],
                         EVERYTHING)

    def test_missing_or_empty_diff(self):
        self.assertEqual(set(ci_plan.plan(None)["selected"]), EVERYTHING)
        self.assertEqual(set(ci_plan.plan([])["selected"]), EVERYTHING)

    def test_named_elsewhere_when_git_fails(self):
        for outcome in (mock.Mock(return_value=mock.Mock(returncode=128)),
                        mock.Mock(side_effect=OSError)):
            with mock.patch.object(ci_plan.subprocess, "run", outcome):
                self.assertTrue(ci_plan.named_elsewhere.__wrapped__("noun_rules", "HEAD"))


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

    def test_documents_named_by_a_test_select_its_job(self):
        """A test in CI that names a file under docs/ must run when it changes."""
        runner = (ROOT / "tests/run_wam_fsharp_tests.pl").read_text()
        kernel_tests = re.findall(r"(?m)^fsharp_test\('([^']+)'", runner)
        found = 0
        for test in kernel_tests:
            code = re.sub(r"(?m)^\s*%.*$", "", (ROOT / test).read_text())
            for doc in re.findall(r"docs/[\w/-]+\.md", code):
                found += 1
                with self.subTest(test=test, doc=doc):
                    self.assertIn("kernels", selected(doc))
        self.assertGreater(found, 5)

    def test_required_steps(self):
        steps = ci_plan.workflow_steps(WORKFLOW)
        self.assertLessEqual(set(CHECKS.values()), set(steps))
        self.assertTrue(all(len(steps[name]) >= 3 for name in CHECKS.values()))
        self.assertGreater(len(steps["test"]), 30)
        self.assertNotIn("Test summary", steps["test"])
        go, elixir = (steps[f"WAM Conformance Smoke ({t})"] for t in ("go", "elixir"))
        self.assertNotIn("Install Elixir and Erlang/OTP", go)
        self.assertIn("Install Elixir and Erlang/OTP", elixir)
        # With it, a step that failed would be reported as a success.
        self.assertNotIn("continue-on-error", WORKFLOW)

    def test_every_kernel_test_selects_the_kernel_step(self):
        runner = (ROOT / "tests/run_wam_fsharp_tests.pl").read_text()
        paths = re.findall(r"(?m)^fsharp_test\('([^']+)'", runner)
        self.assertGreater(len(paths), 15)
        for path in paths:
            with self.subTest(path):
                self.assertIn("kernels", selected(path))


class Diffs(unittest.TestCase):
    """changed_paths and pull_request_range, on a small repository of their own."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.repo)
        self.git("init", "-q", "-b", "main")
        for path in ("docs/guides/a.md", "docs/guides/old name.md", "docs/guides/gone.md"):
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
        self.write("docs/guides/a.md", "new")
        self.write("docs/guides/añ b.md", "new")
        self.commit("edit")
        self.assertEqual(self.changed(), {"docs/guides/a.md": ("M", "100644"),
                                          "docs/guides/añ b.md": ("A", "100644")})
        self.assertEqual(set(ci_plan.plan(ci_plan.changed_paths(self.base, "HEAD"))["selected"]),
                         ALWAYS)

    def test_rename_delete_and_symlink_select_everything(self):
        for name, change in {
            "rename": lambda: self.git("mv", "docs/guides/old name.md", "docs/guides/new name.md"),
            "delete": lambda: self.git("rm", "-q", "docs/guides/gone.md"),
            "symlink": lambda: (self.repo / "docs/guides/link.md").symlink_to("a.md"),
        }.items():
            with self.subTest(name):
                self.git("reset", "-q", "--hard", self.base)
                change()
                self.commit(name)
                planned = ci_plan.plan(ci_plan.changed_paths(self.base, "HEAD"))
                self.assertEqual(set(planned["selected"]), EVERYTHING)

    def test_experiment_named_by_another_file(self):
        """A change to an experiment, in trees where different files name it."""
        def chosen(path, text):
            self.git("reset", "-q", "--hard", start)
            self.write(path, text)
            self.write("prototypes/noun_rules/run.py", "changed")
            head = self.commit("change")
            self.git("checkout", "-q", "--detach", start)  # not the tree in question
            planned = ci_plan.plan(ci_plan.changed_paths(start, head), head)
            self.git("checkout", "-q", "main")
            return set(planned["selected"])

        self.write("prototypes/noun_rules/run.py", "import noun_rules")
        self.write("prototypes/rule_gates/run.py", "")
        self.write("examples/ptx_x/run.py", "")
        start = self.commit("start")
        name = "sys.path.insert(0, 'prototypes/noun_rules')"
        self.assertEqual(chosen("prototypes/noun_rules/other.py", name), ALWAYS)
        self.assertEqual(chosen("docs/guides/a.md", name), ALWAYS)
        self.assertEqual(chosen("examples/ptx_x/run.py", "import noun_rules2"), ALWAYS | CIRCUIT)
        # From a file that CI may read, and from another experiment.
        self.assertEqual(chosen("examples/ptx_x/run.py", name), EVERYTHING)
        self.assertEqual(chosen("prototypes/rule_gates/run.py", name), EVERYTHING)

    def test_plan_command_reads_the_requested_tree(self):
        self.write("prototypes/noun_rules/run.py", "")
        old = self.commit("old")
        self.write("prototypes/noun_rules/run.py", "changed")
        self.write("examples/ptx_x.py", "noun_rules")
        new = self.commit("new")
        self.git("checkout", "-q", "--detach", old)  # it does not name the experiment
        out = subprocess.run([sys.executable, ci_plan.__file__, "plan", old, new],
                             check=True, capture_output=True, text=True).stdout
        self.assertEqual(json.loads(out)["everything_because"],
                         ["prototypes/noun_rules/run.py: another file names this experiment"])

    def test_missing_history(self):
        self.assertIsNone(ci_plan.changed_paths("0" * 40, "HEAD"))
        event = {"pull_request": {"head": {"sha": self.base}}}
        self.assertIsNone(ci_plan.pull_request_range(event))

    def test_pull_request_must_be_the_merge_of_its_own_head(self):
        self.git("checkout", "-qb", "topic")
        self.write("docs/guides/a.md", "topic")
        head = self.commit("topic")
        self.git("checkout", "-q", "main")
        self.write("docs/guides/b.md", "main moved on")
        base = self.commit("main")
        self.git("merge", "-q", "--no-ff", "-m", "merge", "topic")
        event = {"pull_request": {"head": {"sha": head}}}
        merge = self.git("rev-parse", "HEAD")
        self.assertEqual(ci_plan.pull_request_range(event), (base, merge))
        # Only the pull request's own change, not what landed on main.
        self.assertEqual([c[0] for c in ci_plan.changed_paths(base, "HEAD")], ["docs/guides/a.md"])
        event["pull_request"]["head"]["sha"] = base
        self.assertIsNone(ci_plan.pull_request_range(event))
        self.git("checkout", "-q", "topic")  # not a merge commit
        self.assertIsNone(ci_plan.pull_request_range(event))


class Comparison(unittest.TestCase):
    """What a run's jobs and steps say about each check."""

    def jobs(self):
        """A run in which everything passed, as the jobs API reports it."""
        required = ci_plan.workflow_steps(WORKFLOW)
        return {name: {"name": name, "status": "completed", "conclusion": "success",
                       "steps": [{"name": s, "conclusion": "success"} for s in
                                 ["Set up job", *required[name], "Complete job"]]}
                for name in CHECKS.values()}

    def fail_step(self, job, title, conclusion="failure"):
        """End a job at one step: later ones are skipped, always() ones run."""
        job["conclusion"] = conclusion
        reached = False
        for step in job["steps"]:
            if reached:
                step["conclusion"] = "skipped"
            if step["name"].startswith(title):
                step["conclusion"], reached = conclusion, True
        self.assertTrue(reached)
        job["steps"].append({"name": "Test summary", "conclusion": "success"})

    def compare(self, jobs, path="docs/proposals/X.md", **more):
        planned = ci_plan.plan([(path, "M", "100644")])
        out = ci_plan.compare(planned, ci_plan.results_by_check(jobs, WORKFLOW), **more)
        return out, ci_plan.summary({**planned, **out})

    def test_all_green(self):
        out, text = self.compare(list(self.jobs().values()))
        self.assertEqual((out["missed"], out["no_result"]), ([], []))
        self.assertEqual(set(out["would_skip"]), EVERYTHING - ALWAYS)
        self.assertEqual((out["complete"], out["verdict"]), (True, "clean"))
        self.assertIn("All of them passed", text)

    def test_failure_in_a_skipped_check_is_a_miss(self):
        jobs = self.jobs()
        self.fail_step(jobs[CHECKS["leg_go"]], "Run sampled WAM conformance")
        out, text = self.compare(list(jobs.values()))
        self.assertEqual((out["missed"], out["verdict"]), (["leg_go"], "miss"))
        self.assertIn("Would have missed a failure in: leg_go", text)
        out, _ = self.compare(list(jobs.values()), "templates/targets/go_wam/state.go.mustache")
        self.assertEqual(out["missed"], [])

    def test_setup_and_summary_alone_are_not_a_pass(self):
        jobs = self.jobs()
        self.fail_step(jobs["test"], "Install SWI-Prolog", "cancelled")
        out, text = self.compare(list(jobs.values()))
        self.assertEqual(out["no_result"], ["core", "kernels"])
        self.assertEqual(out["verdict"], "incomplete")
        self.assertNotIn("All of them passed", text)
        self.assertIn("not counted as evidence", text)

    def test_failure_before_the_kernel_step(self):
        jobs = self.jobs()
        self.fail_step(jobs["test"], "Run stream compiler tests")
        out, _ = self.compare(list(jobs.values()))
        self.assertEqual((out["results"]["core"], out["results"]["kernels"]),
                         ("failure", "incomplete"))
        self.assertEqual((out["missed"], out["verdict"]), ([], "incomplete"))

    def test_failure_in_the_kernel_step(self):
        jobs = self.jobs()
        self.fail_step(jobs["test"], ci_plan.KERNEL_STEP)
        out, _ = self.compare(list(jobs.values()))
        # The steps after it never ran, so the core tests have no result.
        self.assertEqual(out["missed"], ["kernels"])
        self.assertEqual(out["no_result"], ["core"])

    def test_timeout_in_the_shared_job(self):
        def results(title, step_conclusion):
            jobs = self.jobs()
            self.fail_step(jobs["test"], title, step_conclusion)
            jobs["test"]["conclusion"] = "timed_out"
            return self.compare(list(jobs.values()))[0]

        # During the kernel step, however GitHub marks the step it stopped.
        for conclusion in ("timed_out", "cancelled", "failure"):
            with self.subTest(conclusion):
                out = results(ci_plan.KERNEL_STEP, conclusion)
                self.assertEqual((out["missed"], out["verdict"]), (["kernels"], "miss"))
                self.assertEqual(out["no_result"], ["core"])
        # Before it: the core tests failed, the kernels never ran.
        out = results("Run stream compiler tests", "cancelled")
        self.assertEqual((out["results"]["core"], out["no_result"]), ("failure", ["kernels"]))
        # No step shows where: neither check gets the blame or a pass.
        out = results(ci_plan.KERNEL_STEP, None)
        self.assertEqual(out["no_result"], ["core", "kernels"])
        self.assertEqual((out["missed"], out["verdict"]), ([], "incomplete"))

    def test_skipped_kernel_step_in_a_green_job(self):
        jobs = self.jobs()
        for step in jobs["test"]["steps"]:
            if step["name"].startswith(ci_plan.KERNEL_STEP):
                step["conclusion"] = "skipped"
        out, _ = self.compare(list(jobs.values()))
        self.assertEqual((out["no_result"], out["verdict"]), (["kernels"], "incomplete"))

    def test_jobs_without_a_result(self):
        leg = CHECKS["leg_go"]
        for expected, change in {
            "absent": lambda jobs: jobs.pop(leg),
            "cancelled": lambda jobs: self.fail_step(jobs[leg], "Install SWI", "cancelled"),
            "timed_out": lambda jobs: jobs[leg].update(conclusion="timed_out"),
            "skipped": lambda jobs: jobs[leg].update(conclusion="skipped", steps=[]),
            "unfinished": lambda jobs: jobs[leg].update(status="in_progress", conclusion=None),
            "incomplete": lambda jobs: jobs[leg]["steps"].pop(3),
            "ambiguous": lambda jobs: jobs.update(twin=dict(jobs[leg])),
        }.items():
            with self.subTest(expected):
                jobs = self.jobs()
                change(jobs)
                out, text = self.compare(list(jobs.values()))
                if expected == "timed_out":  # it may well be a real failure
                    self.assertEqual(out["missed"], ["leg_go"])
                    continue
                self.assertEqual(out["results"]["leg_go"], expected)
                self.assertEqual((out["complete"], out["verdict"]), (False, "incomplete"))
                self.assertIn(f"No result for: leg_go ({expected})", text)

    def test_re_run_and_unknown_job_are_not_evidence(self):
        jobs = list(self.jobs().values())
        self.assertEqual(self.compare(jobs, attempt=2)[0]["verdict"], "incomplete")
        self.assertEqual(self.compare(jobs, unexpected={"new job"})[0]["verdict"], "incomplete")

    def report(self, event_name, attempt):
        with tempfile.TemporaryDirectory() as tmp:
            event = Path(tmp, "event.json")
            event.write_text('{"number": 7, "pull_request": {"head": {"sha": "abc"}}}')
            env = {"GITHUB_EVENT_NAME": event_name, "GITHUB_EVENT_PATH": str(event),
                   "GITHUB_REPOSITORY": "o/r", "GITHUB_RUN_ID": "1",
                   "GITHUB_RUN_ATTEMPT": attempt, "GITHUB_SHA": "def",
                   "GITHUB_STEP_SUMMARY": str(Path(tmp, "summary.md"))}
            own = {"name": ci_plan.OWN_JOB, "status": "in_progress", "conclusion": None}
            api = mock.Mock(stdout=json.dumps({"jobs": [*self.jobs().values(), own]}))
            here = os.getcwd()
            os.chdir(tmp)
            try:
                with mock.patch.dict(os.environ, env), \
                        mock.patch.object(ci_plan, "pull_request_range",
                                          return_value=("b", "h")), \
                        mock.patch.object(ci_plan, "changed_paths", return_value=[
                            ("docs/proposals/X.md", "M", "100644")]), \
                        mock.patch.object(ci_plan.subprocess, "run", return_value=api) as run:
                    ci_plan.report()
            finally:
                os.chdir(here)
            self.assertIn(f"runs/1/attempts/{attempt}/jobs", run.call_args[0][0][2])
            return json.loads(Path(tmp, "ci_plan_report.json").read_text())

    def test_report(self):
        out = self.report("pull_request", "1")
        self.assertEqual((out["verdict"], out["pull_request"], out["base"]), ("clean", 7, "b"))
        self.assertEqual((out["pull_request_head"], out["tested"]), ("abc", "def"))
        self.assertRegex(out["policy"], r"^[0-9a-f]{12}$")
        self.assertEqual(self.report("pull_request", "2")["verdict"], "incomplete")

    def test_only_pull_requests_are_narrowed(self):
        for event_name in ("push", "workflow_dispatch", "schedule"):
            with self.subTest(event_name):
                out = self.report(event_name, "1")
                self.assertEqual(set(out["selected"]), EVERYTHING)
                self.assertEqual(out["verdict"], "nothing skipped")


if __name__ == "__main__":
    unittest.main()
