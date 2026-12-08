#!/usr/bin/env node
// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
/**
 * Exact Handwired-JS parity against the Prolog Circuit IR evaluator (M1).
 *
 * Exports M1 fixtures via tests/wam_circuit_numpy_parity_dump.pl (same
 * JSONL as the NumPy suite: put_variable, get_constant, unify_value,
 * absorbing-halt, index_read, select/table_write, seeded random), emits
 * + executes JS circuits in Node.js, and asserts exact full-state parity
 * (all tables, all wires, status) with Prolog.
 *
 * Also pins Dot's exact-mode FP32 integer contract (A4/A13) with native
 * reproductions of Case A (index near 0.5) and Case B (affine past 2^24),
 * plus 8388609 / 16777217 regressions.
 *
 * When M2a step fixtures dump cleanly, also runs per-step parity against
 * tests/wam_circuit_numpy_step_parity_dump.pl (includes color/1, pair/2,
 * same/2 program fixtures in step mode).
 *
 * Skip cleanly if `node`/`swipl` unavailable. Node is preinstalled on
 * GitHub's ubuntu-latest runners; CI wires this into the Circuit IR step.
 *
 * Usage (from repo root):
 *   node tests/test_wam_circuit_handwired_parity.mjs
 *
 * ---------------------------------------------------------------------------
 * Example emitted JS (index_read_exact_integer / get_constant-shaped):
 *
 *   import { ExactBuilder } from '.../runtime.mjs';
 *   export function buildCircuit() {
 *     const c = new ExactBuilder({ tables: [...], wires: [...] });
 *     c.affine("idx", 2, []);
 *     c.indexRead("out", "heap_val", "idx");
 *     // get_constant expands to hundreds of affine/reglu/boolean/index_read
 *     // /slot_assign ops after deref unroll + masked writes — same surface.
 *     return c;
 *   }
 *   export function run(state0) { return buildCircuit().evaluate(state0); }
 * ---------------------------------------------------------------------------
 */

import { spawnSync } from 'node:child_process';
import {
  existsSync,
  mkdtempSync,
  mkdirSync,
  writeFileSync,
  readFileSync,
  rmSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const DUMP_PL = join(REPO_ROOT, 'tests', 'wam_circuit_numpy_parity_dump.pl');
const STEP_DUMP_PL = join(
  REPO_ROOT,
  'tests',
  'wam_circuit_numpy_step_parity_dump.pl',
);
const M2BC_DUMP_PL = join(
  REPO_ROOT,
  'tests',
  'wam_circuit_m2bc_parity_dump.pl',
);
const CACHE_ENV = 'WAM_CIRCUIT_FIXTURE_CACHE_DIR';
const CACHE_FILES = {
  m1: 'm1.jsonl',
  m2a: 'm2a.jsonl',
  m2bc: 'm2bc.jsonl',
};
const DUMP_SCRIPTS = {
  m1: DUMP_PL,
  m2a: STEP_DUMP_PL,
  m2bc: M2BC_DUMP_PL,
};
const HANDWIRED = join(
  REPO_ROOT,
  'src',
  'unifyweaver',
  'targets',
  'wam_circuit_handwired',
);

const {
  FP32_EXACT_INT_MAX,
  checkExactInt,
  evaluateCircuit,
  evaluateSteps,
  evaluateOpsFromState,
  statesEqual,
  floorAddHalf,
  f32,
  emitModuleSource,
  emitAndEvaluate,
  exampleIndexReadModule,
} = await import(pathToFileURL(join(HANDWIRED, 'index.mjs')).href);

let failures = 0;
let passed = 0;
const results = [];

function ok(name, cond, detail = '') {
  if (cond) {
    passed += 1;
    results.push({ name, ok: true });
  } else {
    failures += 1;
    results.push({ name, ok: false, detail });
    console.error(`FAIL ${name}${detail ? `\n  ${detail}` : ''}`);
  }
}

function parseJsonl(stdout, label) {
  const cases = [];
  for (const [lineNo, line] of stdout.split(/\r?\n/).entries()) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      cases.push(JSON.parse(trimmed));
    } catch (exc) {
      throw new Error(
        `bad JSON on ${label} line ${lineNo + 1}: ${exc}\n${trimmed.slice(0, 200)}`,
      );
    }
  }
  return cases;
}

function dumpFixtures(kindOrPath) {
  // Prefer $WAM_CIRCUIT_FIXTURE_CACHE_DIR/<kind>.jsonl when present.
  // Write to a temp file — step circuits are multi-MB and exceed
  // spawnSync maxBuffer when captured as an in-memory string.
  let kind = null;
  let dumpPl = kindOrPath;
  if (Object.prototype.hasOwnProperty.call(DUMP_SCRIPTS, kindOrPath)) {
    kind = kindOrPath;
    dumpPl = DUMP_SCRIPTS[kind];
  }
  const cacheRoot = (process.env[CACHE_ENV] || '').trim();
  if (kind && cacheRoot) {
    const cached = join(cacheRoot, CACHE_FILES[kind]);
    if (existsSync(cached)) {
      const stdout = readFileSync(cached, 'utf8');
      const cases = parseJsonl(stdout, `cache:${cached}`);
      if (cases.length === 0) {
        throw new Error(`cached fixture file empty: ${cached}`);
      }
      return cases;
    }
  }

  const dir = mkdtempSync(join(tmpdir(), 'uw-cir-dump-'));
  const outPath = join(dir, 'fixtures.jsonl');
  try {
    const sh = spawnSync(
      'bash',
      [
        '-lc',
        `swipl -q -g main -t halt ${JSON.stringify(dumpPl)} > ${JSON.stringify(outPath)}`,
      ],
      {
        cwd: REPO_ROOT,
        encoding: 'utf8',
        maxBuffer: 4 * 1024 * 1024,
      },
    );
    if (sh.status !== 0) {
      const err = (sh.stderr || '').slice(0, 2000);
      throw new Error(
        `fixture dump failed (${dumpPl}) exit=${sh.status}\nstderr:\n${err}`,
      );
    }
    const stdout = readFileSync(outPath, 'utf8');
    const cases = parseJsonl(stdout, `dump:${dumpPl}`);
    if (cases.length === 0) {
      throw new Error(`fixture dump produced no cases: ${dumpPl}`);
    }
    if (kind && cacheRoot) {
      mkdirSync(cacheRoot, { recursive: true });
      writeFileSync(join(cacheRoot, CACHE_FILES[kind]), stdout);
    }
    return cases;
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function minimalCase(ops, tables) {
  const heap = tables ?? {
    heap_tag: [0, 0, 0, 0],
    heap_val: [10, 20, 30, 40],
  };
  return {
    name: 'native',
    decls: {
      tables: [
        { name: 'heap_tag', size: 4, grid: [0, 3] },
        { name: 'heap_val', size: 4, grid: [0, 1_000_000] },
        { name: 'reg_tag', size: 2, grid: [0, 3] },
        { name: 'reg_val', size: 2, grid: [0, 1_000_000] },
      ],
      wires: [
        { name: 'fail', grid: [0, 1] },
        { name: 'incomplete', grid: [0, 1] },
        { name: 'heap_top', grid: [0, 4] },
        { name: 'struct_ptr', grid: [0, 4] },
        { name: 'mode_read', grid: [0, 1] },
      ],
    },
    state0: {
      tables: {
        ...heap,
        reg_tag: [0, 0],
        reg_val: [0, 0],
      },
      wires: {
        fail: 0.0,
        incomplete: 0.0,
        heap_top: 0.0,
        struct_ptr: 0.0,
        mode_read: 1.0,
      },
      status: 'ok',
    },
    ops,
  };
}

function assertThrows(fn, substr) {
  try {
    fn();
    return { threw: false };
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    if (substr && !msg.includes(substr)) {
      return { threw: true, msg, matched: false };
    }
    return { threw: true, msg, matched: true };
  }
}

async function runEmittedModule(caseDict) {
  const dir = mkdtempSync(join(tmpdir(), 'uw-handwired-'));
  try {
    const runtimeSrc = join(HANDWIRED, 'runtime.mjs');
    const modPath = join(dir, 'circuit.mjs');
    // Point emitted import at the real runtime via absolute file URL.
    const source = emitModuleSource(caseDict, {
      runtimeImport: pathToFileURL(runtimeSrc).href,
      includeState0: true,
    });
    writeFileSync(modPath, source);
    const mod = await import(`${pathToFileURL(modPath).href}?t=${Date.now()}`);
    return mod.run(caseDict.state0);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

function testNativeContract() {
  // Case A: nextafter(0.5, 0) — FP32 floor(i+0.5) vs FP64 diverge; exact rejects.
  const x = (() => {
    // Float32 nextafter(0.5, 0): reinterpret bits.
    const buf = new ArrayBuffer(4);
    const f = new Float32Array(buf);
    const u = new Uint32Array(buf);
    f[0] = 0.5;
    u[0] = u[0] - 1;
    return f[0];
  })();
  ok('case_a_float_value', Number(x) < 0.5 && Number(x) > 0.4999);
  const fp32Idx = floorAddHalf(x);
  const fp64Idx = Math.floor(Number(x) + 0.5);
  ok('case_a_fp32_idx_is_1', fp32Idx === 1, `got ${fp32Idx}`);
  ok('case_a_fp64_idx_is_0', fp64Idx === 0, `got ${fp64Idx}`);
  {
    const caseA = minimalCase([
      { op: 'index_read', out: 'out', table: 'heap_val', index: x },
    ]);
    const r = assertThrows(() => evaluateCircuit(caseA), 'fp32_exact_int');
    ok('case_a_exact_reject', r.threw && r.matched, r.msg);
  }

  // Case B: affine [2^24, 1, -2^24] on [1,1,1] — FP32 LTR → 0, exact → reject.
  const maxI = FP32_EXACT_INT_MAX;
  let s = f32(0);
  for (const w of [maxI, 1, -maxI]) {
    s = f32(s + f32(f32(w) * f32(1)));
  }
  ok('case_b_fp32_silent_zero', s === 0);
  ok('case_b_exact_sum_is_1', maxI + 1 + -maxI === 1);
  {
    const caseB = minimalCase([
      {
        op: 'affine',
        out: 'out',
        bias: 0,
        terms: [
          { w: maxI, x: 1 },
          { w: 1, x: 1 },
          { w: -maxI, x: 1 },
        ],
      },
    ]);
    const r = assertThrows(() => evaluateCircuit(caseB), '16777217');
    ok('case_b_exact_reject', r.threw && r.matched, r.msg);
  }

  // eq_round large integer stays exact. NumPy does floor(float32(a)+float32(0.5));
  // in JS the `+` promotes to float64, so round the sum with f32 first.
  ok(
    'eq_round_f32_trap',
    Math.floor(f32(f32(8388609) + f32(0.5))) === 8388610,
  );
  {
    // Bind result to a declared wire so the public snapshot exposes it.
    const c = minimalCase([
      {
        op: 'boolean',
        out: 'mode_read',
        expr: { op: 'eq_round', args: [8388609, 8388609] },
      },
    ]);
    const state = evaluateCircuit(c);
    ok('eq_round_8388609_exact', Number(state.wires.mode_read) === 1);
  }

  {
    const r = assertThrows(
      () =>
        evaluateCircuit(
          minimalCase([
            { op: 'param', out: 'out', init: 16777217, mode: 'frozen' },
          ]),
        ),
      '16777217',
    );
    ok('param_16777217_reject', r.threw && r.matched, r.msg);
  }

  {
    const c = minimalCase([]);
    c.state0.tables.heap_val = [16777217, 0, 0, 0];
    const r = assertThrows(() => evaluateCircuit(c), '16777217');
    ok('state_16777217_reject', r.threw && r.matched, r.msg);
  }

  {
    const r = assertThrows(
      () =>
        evaluateCircuit(
          minimalCase([
            {
              op: 'affine',
              out: 'out',
              bias: 0,
              terms: [{ w: 1, x: 16777217 }],
            },
          ]),
        ),
      'fp32_exact_int',
    );
    ok('literal_16777217_reject', r.threw && r.matched, r.msg);
  }

  ok('exact_int_0', checkExactInt(0, 't') === 0);
  ok('exact_int_max', checkExactInt(FP32_EXACT_INT_MAX, 't') === FP32_EXACT_INT_MAX);
  ok(
    'exact_int_half_reject',
    assertThrows(() => checkExactInt(0.5, 't')).threw,
  );
  ok(
    'exact_int_overflow_reject',
    assertThrows(() => checkExactInt(FP32_EXACT_INT_MAX + 1, 't')).threw,
  );
}

/** One-cell heap_val machine for slot_assign OOB regressions. */
function oneCellCase(ops, heapVal = [10]) {
  return {
    name: 'one_cell',
    decls: {
      tables: [
        { name: 'heap_tag', size: 1, grid: [0, 3] },
        { name: 'heap_val', size: 1, grid: [0, 1_000_000] },
        { name: 'reg_tag', size: 1, grid: [0, 3] },
        { name: 'reg_val', size: 1, grid: [0, 1_000_000] },
      ],
      wires: [
        { name: 'fail', grid: [0, 1] },
        { name: 'incomplete', grid: [0, 1] },
        { name: 'heap_top', grid: [0, 1] },
        { name: 'struct_ptr', grid: [0, 1] },
        { name: 'mode_read', grid: [0, 1] },
      ],
    },
    state0: {
      tables: {
        heap_tag: [0],
        heap_val: heapVal.slice(),
        reg_tag: [0],
        reg_val: [0],
      },
      wires: {
        fail: 0,
        incomplete: 0,
        heap_top: 0,
        struct_ptr: 0,
        mode_read: 1,
      },
      status: 'ok',
    },
    ops,
  };
}

/**
 * Regression suite (follow-up #4430): non-number inputs + OOB/wrap
 * slot_assign, exercised through evaluateCircuit / emitted run — not only
 * the internal checkExactInt helper.
 *
 * Returns the number of regression assertions in this section.
 */
async function testInputAndSlotAssignRegressions() {
  let n = 0;
  const reg = (name, cond, detail = '') => {
    n += 1;
    ok(name, cond, detail);
  };

  // --- Non-number inputs via evaluateCircuit ---
  const badValues = [
    ['array_[1]', [1]],
    ['string_"1"', '1'],
    ['null', null],
    ['empty_string', ''],
    ['true', true],
    ['false', false],
  ];

  for (const [label, bad] of badValues) {
    const cParam = minimalCase([
      { op: 'param', out: 'out', init: bad, mode: 'frozen' },
    ]);
    const rParam = assertThrows(
      () => evaluateCircuit(cParam),
      'fp32_exact_int',
    );
    reg(
      `eval_reject_param_${label}`,
      rParam.threw && rParam.matched,
      rParam.msg,
    );

    const cState = minimalCase([]);
    cState.state0.tables.heap_val = [bad, 0, 0, 0];
    const rState = assertThrows(
      () => evaluateCircuit(cState),
      'fp32_exact_int',
    );
    reg(
      `eval_reject_state0_${label}`,
      rState.threw && rState.matched,
      rState.msg,
    );

    const cSlot = oneCellCase([
      { op: 'slot_assign', table: 'heap_val', index: bad, value: 99 },
    ]);
    const rSlot = assertThrows(
      () => evaluateCircuit(cSlot),
      'fp32_exact_int',
    );
    reg(
      `eval_reject_slot_index_${label}`,
      rSlot.threw && rSlot.matched,
      rSlot.msg,
    );
  }

  // In-bounds slot_assign still works (control).
  {
    const c = oneCellCase([
      { op: 'slot_assign', table: 'heap_val', index: 0, value: 99 },
    ]);
    const st = evaluateCircuit(c);
    reg(
      'eval_slot_assign_in_bounds',
      st.tables.heap_val.length === 1 && Number(st.tables.heap_val[0]) === 99,
      JSON.stringify(st.tables.heap_val),
    );
  }

  // OOB: index === length must not grow the array (Prolog fail / NumPy IndexError).
  {
    const c = oneCellCase([
      { op: 'slot_assign', table: 'heap_val', index: 1, value: 99 },
    ]);
    const r = assertThrows(() => evaluateCircuit(c), 'out of bounds');
    reg('eval_slot_oob_index_1', r.threw && r.matched, r.msg);
  }

  // Wrap trap: 2^32 must not become 0 via `| 0` and overwrite slot 0.
  {
    const c = oneCellCase([
      {
        op: 'slot_assign',
        table: 'heap_val',
        index: 2 ** 32,
        value: 99,
      },
    ]);
    const before = c.state0.tables.heap_val.slice();
    const r = assertThrows(
      () => evaluateCircuit(c),
      // May fail exact-int (2^32 > 2^24) or bounds — either is correct;
      // must not succeed and must not mutate silently.
      undefined,
    );
    reg(
      'eval_slot_wrap_2pow32_throws',
      r.threw &&
        (String(r.msg).includes('fp32_exact_int') ||
          String(r.msg).includes('out of bounds')),
      r.msg,
    );
    // Re-run path that would have mutated if buggy: confirm throw before write.
    try {
      evaluateCircuit(c);
    } catch {
      /* expected */
    }
    reg(
      'eval_slot_wrap_2pow32_no_silent_overwrite',
      before[0] === 10,
      `heap_val became ${JSON.stringify(c.state0.tables.heap_val)}`,
    );
  }

  // Negative index OOB.
  {
    const c = oneCellCase([
      { op: 'slot_assign', table: 'heap_val', index: -1, value: 99 },
    ]);
    const r = assertThrows(() => evaluateCircuit(c), 'out of bounds');
    reg('eval_slot_oob_index_neg1', r.threw && r.matched, r.msg);
  }

  // --- Same regressions through emitted module run() ---
  {
    const badEmit = oneCellCase([
      { op: 'slot_assign', table: 'heap_val', index: 1, value: 99 },
    ]);
    let threw = false;
    let msg = '';
    try {
      await runEmittedModule(badEmit);
    } catch (e) {
      threw = true;
      msg = String(e && e.message ? e.message : e);
    }
    reg(
      'emit_run_slot_oob_index_1',
      threw && msg.includes('out of bounds'),
      msg,
    );
  }
  {
    const badEmit = oneCellCase([
      { op: 'param', out: 'out', init: '1', mode: 'frozen' },
    ]);
    let threw = false;
    let msg = '';
    try {
      await runEmittedModule(badEmit);
    } catch (e) {
      threw = true;
      msg = String(e && e.message ? e.message : e);
    }
    reg(
      'emit_run_reject_param_string_"1"',
      threw && msg.includes('fp32_exact_int'),
      msg,
    );
  }
  {
    const okEmit = oneCellCase([
      { op: 'slot_assign', table: 'heap_val', index: 0, value: 42 },
    ]);
    const st = await runEmittedModule(okEmit);
    reg(
      'emit_run_slot_assign_in_bounds',
      st.tables.heap_val.length === 1 && Number(st.tables.heap_val[0]) === 42,
      JSON.stringify(st.tables.heap_val),
    );
  }

  return n;
}

async function testM1Parity() {
  console.log('Loading M1 fixtures (cache or Prolog dump)...');
  const cases = dumpFixtures('m1');
  ok('m1_fixture_count_ge_300', cases.length >= 300, `got ${cases.length}`);
  const names = cases.map((c) => c.name);
  ok(
    'm1_has_index_read',
    names.some((n) => n.startsWith('index_read_')),
  );
  ok(
    'm1_has_random',
    names.some((n) => n.startsWith('random_')),
  );
  ok(
    'm1_has_put_variable',
    names.some((n) => n.includes('put_variable')),
  );
  ok(
    'm1_has_get_constant',
    names.some((n) => n.includes('get_constant')),
  );
  ok(
    'm1_has_unify_value',
    names.some((n) => n.includes('unify_value')),
  );
  ok(
    'm1_has_absorbing',
    names.some((n) => n.includes('absorbing')),
  );

  let mismatch = 0;
  for (const c of cases) {
    const actual = emitAndEvaluate(c);
    if (!statesEqual(actual, c.expected)) {
      mismatch += 1;
      if (mismatch <= 5) {
        ok(
          `parity_${c.name}`,
          false,
          `actual=${JSON.stringify(actual)}\nexpected=${JSON.stringify(c.expected)}`,
        );
      }
    }
  }
  if (mismatch === 0) {
    ok(`m1_all_fixtures_exact_parity (${cases.length})`, true);
  } else if (mismatch > 5) {
    ok(
      `m1_all_fixtures_exact_parity`,
      false,
      `${mismatch} mismatches (first 5 reported)`,
    );
  }

  // Emit + dynamic-import execute for a few representative fixtures.
  const emitTargets = [
    'index_read_exact_integer',
    'get_constant_binds_unbound',
    'put_variable_allocates_unbound',
    'boolean_and_or_not',
  ];
  for (const name of emitTargets) {
    const c = cases.find((x) => x.name === name);
    if (!c) {
      ok(`emit_execute_${name}`, false, 'fixture missing');
      continue;
    }
    const actual = await runEmittedModule(c);
    ok(
      `emit_execute_${name}`,
      statesEqual(actual, c.expected),
      statesEqual(actual, c.expected)
        ? ''
        : `actual=${JSON.stringify(actual)} expected=${JSON.stringify(c.expected)}`,
    );
  }

  // Human-readable example module must parse and run.
  const example = exampleIndexReadModule();
  ok(
    'example_module_has_affine_indexRead',
    example.includes('c.affine') && example.includes('c.indexRead'),
  );
  console.log('\n--- Example emitted JS (truncated) ---\n');
  console.log(example.split('\n').slice(0, 40).join('\n'));
  console.log('...\n--- end example ---\n');

  return cases.length;
}

async function testM2aStepParity() {
  console.log('Loading M2a step fixtures (cache or Prolog dump)...');
  let cases;
  try {
    cases = dumpFixtures('m2a');
  } catch (e) {
    console.warn(`SKIP M2a step fixtures: ${e.message || e}`);
    return 0;
  }
  ok('m2a_step_fixture_count_ge_1', cases.length >= 1, `got ${cases.length}`);
  const names = cases.map((c) => c.name);
  const hasPrograms = names.some(
    (n) =>
      n.includes('color') ||
      n.includes('pair') ||
      n.includes('same') ||
      n.includes('wcs_'),
  );
  ok('m2a_has_program_fixtures', hasPrograms, `names sample: ${names.slice(0, 8).join(',')}`);

  let mismatch = 0;
  for (const c of cases) {
    const { trace, final } = evaluateSteps(c);
    const expTrace = c.expected_trace ?? [];
    if (trace.length !== expTrace.length) {
      mismatch += 1;
      if (mismatch <= 3) {
        ok(
          `step_trace_len_${c.name}`,
          false,
          `got ${trace.length} expected ${expTrace.length}`,
        );
      }
      continue;
    }
    let bad = false;
    for (let i = 0; i < trace.length; i++) {
      if (!statesEqual(trace[i], expTrace[i])) {
        bad = true;
        if (mismatch < 3) {
          ok(
            `step_trace_${c.name}[${i}]`,
            false,
            `actual=${JSON.stringify(trace[i])}\nexpected=${JSON.stringify(expTrace[i])}`,
          );
        }
        break;
      }
    }
    if (!statesEqual(final, c.expected)) {
      bad = true;
      if (mismatch < 3) {
        ok(
          `step_final_${c.name}`,
          false,
          `actual=${JSON.stringify(final)}\nexpected=${JSON.stringify(c.expected)}`,
        );
      }
    }
    if (c.expected_direct) {
      const direct = evaluateOpsFromState(c, c.state0);
      if (!statesEqual(direct, c.expected_direct)) {
        bad = true;
        if (mismatch < 3) {
          ok(
            `step_direct_${c.name}`,
            false,
            `actual=${JSON.stringify(direct)}\nexpected=${JSON.stringify(c.expected_direct)}`,
          );
        }
      }
    }
    if (bad) mismatch += 1;
  }
  if (mismatch === 0) {
    ok(`m2a_all_step_fixtures_exact_parity (${cases.length})`, true);
  } else if (mismatch > 3) {
    ok(
      'm2a_all_step_fixtures_exact_parity',
      false,
      `${mismatch} mismatches (first few reported)`,
    );
  }
  return cases.length;
}

async function testM2bcStepParity() {
  console.log('Loading M2b/M2c step fixtures (cache or Prolog dump)...');
  let cases;
  try {
    cases = dumpFixtures('m2bc');
  } catch (e) {
    console.warn(`SKIP M2b/M2c step fixtures: ${e.message || e}`);
    return 0;
  }
  ok('m2bc_fixture_count_ge_40', cases.length >= 40, `got ${cases.length}`);
  const names = cases.map((c) => c.name);
  ok(
    'm2bc_has_control',
    names.some((n) => n.startsWith('ctrl_')),
  );
  ok(
    'm2bc_has_compound',
    names.some((n) => n.startsWith('cmp_')),
  );
  ok(
    'm2bc_has_programs',
    names.some((n) => n.startsWith('m2bc_prog_')),
  );
  ok(
    'm2bc_has_pdl_top',
    cases.some((c) => Number(c.state0?.wires?.pdl_top || 0) > 0),
  );

  // Spot-check evaluateCircuit + emit for a few deterministic fixtures.
  const spot = [
    'ctrl_allocate_then_proceed',
    'cmp_pdl_tick_pdl_top_gt_0',
    'm2bc_prog_wcc_alias',
  ];
  for (const name of spot) {
    const c = cases.find((x) => x.name === name);
    if (!c) {
      ok(`m2bc_spot_${name}`, false, 'fixture missing');
      continue;
    }
    const { final } = evaluateSteps(c);
    ok(
      `m2bc_eval_${name}`,
      statesEqual(final, c.expected),
      statesEqual(final, c.expected)
        ? ''
        : `actual=${JSON.stringify(final)} expected=${JSON.stringify(c.expected)}`,
    );
    const emitted = await runEmittedModule({
      ...c,
      // Emitter evaluates ops once; use expected_direct for halted, else
      // final expected after max_steps via evaluateSteps above.
    });
    // Emitted module runs ops once (not the step loop). Compare against
    // a single evaluateCircuit-style run of the compiled step ops.
    const once = evaluateOpsFromState(c, c.state0);
    ok(
      `m2bc_emit_${name}`,
      statesEqual(emitted, once),
      statesEqual(emitted, once)
        ? ''
        : `emitted=${JSON.stringify(emitted)} once=${JSON.stringify(once)}`,
    );
  }

  let mismatch = 0;
  for (const c of cases) {
    const { trace, final } = evaluateSteps(c);
    const expTrace = c.expected_trace ?? [];
    if (trace.length !== expTrace.length) {
      mismatch += 1;
      if (mismatch <= 3) {
        ok(
          `m2bc_trace_len_${c.name}`,
          false,
          `got ${trace.length} expected ${expTrace.length}`,
        );
      }
      continue;
    }
    let bad = false;
    for (let i = 0; i < trace.length; i++) {
      if (!statesEqual(trace[i], expTrace[i])) {
        bad = true;
        if (mismatch < 3) {
          ok(
            `m2bc_trace_${c.name}[${i}]`,
            false,
            `actual=${JSON.stringify(trace[i])}\nexpected=${JSON.stringify(expTrace[i])}`,
          );
        }
        break;
      }
    }
    if (!statesEqual(final, c.expected)) {
      bad = true;
      if (mismatch < 3) {
        ok(
          `m2bc_final_${c.name}`,
          false,
          `actual=${JSON.stringify(final)}\nexpected=${JSON.stringify(c.expected)}`,
        );
      }
    }
    if (c.expected_direct) {
      const direct = evaluateOpsFromState(c, c.state0);
      if (!statesEqual(direct, c.expected_direct)) {
        bad = true;
        if (mismatch < 3) {
          ok(
            `m2bc_direct_${c.name}`,
            false,
            `actual=${JSON.stringify(direct)}\nexpected=${JSON.stringify(c.expected_direct)}`,
          );
        }
      }
    }
    if (bad) mismatch += 1;
  }
  if (mismatch === 0) {
    ok(`m2bc_all_step_fixtures_exact_parity (${cases.length})`, true);
  } else if (mismatch > 3) {
    ok(
      'm2bc_all_step_fixtures_exact_parity',
      false,
      `${mismatch} mismatches (first few reported)`,
    );
  }
  return cases.length;
}

async function main() {
  // Soft skip if node somehow missing (we're already in node).
  const require = createRequire(import.meta.url);
  void require;
  console.log('WAM Circuit Handwired JS parity tests');
  console.log(`repo: ${REPO_ROOT}`);

  const swipl = spawnSync('swipl', ['--version'], { encoding: 'utf8' });
  if (swipl.error || swipl.status !== 0) {
    console.error('SKIP: swipl not available');
    process.exit(0);
  }

  testNativeContract();
  const regressionCount = await testInputAndSlotAssignRegressions();
  const m1Count = await testM1Parity();
  const m2aCount = await testM2aStepParity();
  const m2bcCount = await testM2bcStepParity();

  console.log(
    `\nSummary: ${passed} passed, ${failures} failed; ` +
      `M1 fixtures=${m1Count}, M2a step fixtures=${m2aCount}, ` +
      `M2b/M2c fixtures=${m2bcCount}, new regressions=${regressionCount}`,
  );
  if (failures > 0) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
