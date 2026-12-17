#!/usr/bin/env node
// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// Eval one capacity JSON case via Handwired JS. Prints {ok, ms, wires, status}.
// Usage: node scripts/wam_circuit_capacity_handwired_eval.mjs <case.json>

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = join(__dirname, '..');
const HW = join(
  REPO_ROOT,
  'src',
  'unifyweaver',
  'targets',
  'wam_circuit_handwired',
  'index.mjs',
);

const casePath = process.argv[2];
if (!casePath) {
  console.error('usage: node scripts/wam_circuit_capacity_handwired_eval.mjs <case.json>');
  process.exit(2);
}

const { evaluateCircuit, statesEqual } = await import(pathToFileURL(HW).href);
const c = JSON.parse(readFileSync(casePath, 'utf8'));
const t0 = performance.now();
const got = evaluateCircuit(c);
const t1 = performance.now();
const snap = {
  tables: Object.fromEntries(
    Object.entries(got.tables).map(([k, v]) => [k, Array.from(v)]),
  ),
  wires: Object.fromEntries(
    Object.entries(got.wires).map(([k, v]) => [k, Number(v)]),
  ),
  status: String(got.status),
};
const ok = statesEqual(snap, c.expected);
process.stdout.write(
  JSON.stringify({ ok, ms: t1 - t0, wires: snap.wires, status: snap.status }),
);
