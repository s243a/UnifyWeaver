#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Subprocess isolation/failure controls for the opt-in loader, no workflow edit.

SWIPL=/path/to/swipl python3 -m unittest tests/test_wam_conformance_loading.py -v
Every subprocess has its own loader state. Faults replace files only in a disposable
copy. No compiler file in the checkout is changed; no native backend is required
except Python for the one real selected conformance smoke.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ['scala', 'elixir', 'wat', 'haskell', 'python', 'javascript', 'go',
            'rust', 'c', 'cpp', 'kotlin', 'fsharp', 'r']


class Loading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.swipl = os.environ.get('SWIPL') or shutil.which('swipl')
        if not cls.swipl:
            raise unittest.SkipTest('native SWI-Prolog is required')
        cls.temp = tempfile.TemporaryDirectory(prefix='uw-loader-')
        cls.root = Path(cls.temp.name)
        # Real files, not symlinks: mutation cannot reach the checkout.
        # copy2 avoids shared writable hardlinks even if a tool edits in-place.
        for name in ('src', 'templates'):
            shutil.copytree(ROOT / name, cls.root / name)
        (cls.root / 'tests/helpers').mkdir(parents=True)
        for name in ('init.pl', 'tests/test_wam_cross_target_conformance.pl',
                     'tests/wam_conformance_fixtures.pl', 'tests/check_wam_conformance_loads.pl',
                     'tests/helpers/wam_conformance_loader.pl', 'tests/helpers/smoke_paths.pl'):
            shutil.copy2(ROOT / name, cls.root / name)
        shutil.copytree(ROOT / 'tests/fixtures', cls.root / 'tests/fixtures')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_swi(self, target='python', mode='selected', goal='true', checker=False):
        env = os.environ.copy()
        for key in ('CONFORMANCE_TARGETS', 'CONFORMANCE_LOAD_MODE', 'CONFORMANCE_PROGRAMS',
                    'CONFORMANCE_SAMPLE', 'CONFORMANCE_SEED'):
            env.pop(key, None)
        if target is not None:
            env['CONFORMANCE_TARGETS'] = target
        if mode is not None:
            env['CONFORMANCE_LOAD_MODE'] = mode
        env['CONFORMANCE_PROGRAMS'] = 'member'
        env['CONFORMANCE_SEED'] = '7'
        env['UW_SMOKE_TMPDIR'] = str(self.root / 'generated')
        args = [self.swipl, '-q', '-f', 'init.pl', '-s']
        args += (['tests/check_wam_conformance_loads.pl'] if checker else
                 ['tests/test_wam_cross_target_conformance.pl', '-g',
                  f'(({goal})->halt(0);halt(1))'])
        return subprocess.run(args, cwd=self.root, env=env, text=True,
                              capture_output=True, timeout=120)

    @staticmethod
    def loaded(result):
        return re.findall(r'^\[conformance-load\] (\w+) ', result.stderr, re.M)

    def good(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn('ERROR:', result.stderr)

    def bad(self, result, text=None):
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        if text:
            self.assertIn(text, result.stderr)

    @contextmanager
    def corrupt(self, name, suffix=None, missing=False):
        path = self.root / 'src/unifyweaver/targets' / name
        original = path.read_bytes()
        try:
            if missing:
                path.unlink()
            else:
                path.write_bytes(original + suffix.encode())
            yield
        finally:
            path.write_bytes(original)

    def test_selected_python_does_not_load_unrelated_compilers(self):
        r = self.run_swi(goal="\\+ current_module(wam_haskell_target), \\+ current_module(wam_rust_target)")
        self.good(r)
        self.assertEqual(self.loaded(r), ['python'])

    def test_aliases_share_one_compiler(self):
        for aliases, family in [('r,r_functions', 'r'), ('fsharp,fsharp_functions', 'fsharp'),
                                ('kotlin,kotlin_functions', 'kotlin')]:
            with self.subTest(aliases):
                r = self.run_swi(target=aliases)
                self.good(r)
                self.assertEqual(self.loaded(r), [family])

    def test_selected_multiple_use_historical_order(self):
        r = self.run_swi(target=' c, python,python ')
        self.good(r)
        self.assertEqual(self.loaded(r), ['python', 'c'])

    def test_whitespace_target_runs_member_program(self):
        # A compiler load receipt alone is not proof of execution: the loader
        # and plunit condition must interpret the same target string. Require
        # a passed Python test, not merely exit 0 from zero tests. The member
        # fixture's real compiler/run output is captured by PLUnit on success.
        for mode in ('selected', 'all'):
            with self.subTest(mode):
                r = self.run_swi(target=' \tpython\r\n', mode=mode,
                                 goal='run_tests(wam_cross_target_conformance)')
                self.good(r)
                self.assertRegex(r.stderr + r.stdout,
                                 r'(?m)^% .*wam_cross_target_conformance:python .*passed')
                self.assertEqual(self.loaded(r), ['python'] if mode == 'selected' else FAMILIES)

    def test_temporary_selection_uses_same_normalization(self):
        r = self.run_swi(target='c', goal=(
            "ct_with_targets('\\t python\\r\\n', "
            "(ct_enabled(python),ct_explicitly_requested(python),\\+ct_enabled(c))),"
            "ct_enabled(c),ct_explicitly_requested(c),\\+ct_enabled(python),"
            "ct_with_targets('\\t ct_missing_probe\\r\\n',ct_explicit_missing_fails),"
            "ct_enabled(c)"))
        self.good(r)

    def test_empty_setting_still_means_defaults(self):
        r = self.run_swi(target='', goal='ct_enabled(scala),ct_enabled(elixir),\\+ ct_enabled(python)')
        self.good(r)
        self.assertEqual(self.loaded(r), ['scala', 'elixir'])

    def test_default_mode_still_loads_all_13(self):
        r = self.run_swi(mode=None)
        self.good(r)
        self.assertEqual(self.loaded(r), FAMILIES)

    def test_default_target_selection_still_scala_and_elixir(self):
        r = self.run_swi(target=None, goal='ct_enabled(scala),ct_enabled(elixir),\\+ ct_enabled(python)')
        self.good(r)
        self.assertEqual(self.loaded(r), ['scala', 'elixir'])

    def test_all_load_check_ignores_target_filter(self):
        r = self.run_swi(checker=True)
        self.good(r)
        self.assertEqual(self.loaded(r), FAMILIES)

    def test_registered_targets_all_have_an_explicit_loader(self):
        r = self.run_swi(goal='findall(T,conformance_target(T),Ts),ct_load_compilers(selected,Ts)')
        self.good(r)
        self.assertEqual(set(self.loaded(r)), set(FAMILIES))

    def test_unknown_target_is_not_zero_tests_green(self):
        for target in ('pythno', 'python,pythno', 'python,,c', 'python, \t ,c',
                       '\t\r\n ', ',python', 'python,'):
            with self.subTest(target):
                self.bad(self.run_swi(target=target), 'conformance_target')

    def test_unknown_load_mode_is_refused(self):
        self.bad(self.run_swi(mode='selectd'), 'conformance_load_mode')

    def test_temporary_invalid_selection_is_not_silently_skipped(self):
        for spec, reason in [('python,pythno', 'pythno'), ('python,,c', None), ('\\t \\n', None)]:
            with self.subTest(spec):
                expected = f'E = error(domain_error(conformance_target,{reason}),_)' if reason else 'E = error(domain_error(conformance_target,_),_)'
                r = self.run_swi(goal=(f"catch(ct_with_targets('{spec}',ct_enabled(python)),E,true),"
                                       f"nonvar(E),{expected},ct_enabled(python)"))
                self.good(r)

    def test_unselected_syntax_error_does_not_break_python(self):
        with self.corrupt('wam_haskell_target.pl', '\nnot_valid(.\n'):
            r = self.run_swi(goal='run_tests(wam_cross_target_conformance)')
            self.good(r)
            self.assertEqual(self.loaded(r), ['python'])

    def test_selected_syntax_error_is_nonzero(self):
        with self.corrupt('wam_python_target.pl', '\nnot_valid(.\n'):
            self.bad(self.run_swi(), 'conformance_compiler_load_error')

    def test_default_full_load_catches_unselected_syntax_error(self):
        with self.corrupt('wam_haskell_target.pl', '\nnot_valid(.\n'):
            self.bad(self.run_swi(mode=None), 'conformance_compiler_load_error')

    def test_standalone_full_check_catches_unselected_error(self):
        with self.corrupt('wam_haskell_target.pl', '\nnot_valid(.\n'):
            self.bad(self.run_swi(checker=True), 'conformance_compiler_load_error')

    def test_selected_missing_compiler_is_nonzero(self):
        with self.corrupt('wam_python_target.pl', missing=True):
            self.bad(self.run_swi())

    def test_shared_compiler_syntax_error_is_nonzero(self):
        with self.corrupt('wam_target.pl', '\nnot_valid(.\n'):
            self.bad(self.run_swi(), 'conformance_compiler_load_error')

    def test_imported_selected_emitter_error_is_nonzero(self):
        with self.corrupt('wam_python_lowered_emitter.pl', '\nnot_valid(.\n'):
            self.bad(self.run_swi(), 'conformance_compiler_load_error')

    def test_directive_and_initialization_failures_are_nonzero(self):
        for suffix in ('\n:- fail.\n', '\n:- initialization(fail).\n',
                       '\n:- initialization(throw(loader_negative_control)).\n'):
            with self.subTest(suffix), self.corrupt('wam_python_target.pl', suffix):
                self.bad(self.run_swi(), 'conformance_compiler_load_error')

    def test_later_explicit_target_call_loads_its_family(self):
        r = self.run_swi(goal='ct_load_target_compiler(c),current_module(wam_c_target)')
        self.good(r)
        self.assertEqual(self.loaded(r), ['python', 'c'])

    def test_xfail_policy_unchanged(self):
        self.good(self.run_swi(goal='run_tests(wam_cross_target_xfail_policy)'))


if __name__ == '__main__':
    unittest.main()
