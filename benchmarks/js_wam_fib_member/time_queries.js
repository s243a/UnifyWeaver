// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// In-process warmed timer for a compiled JavaScript WAM project.
// Profiling must stay off: this script refuses to run if UW_PROFILE is set.
//
//   node time_queries.js <js-dir> <pred/arity> <warmup> <iters> <expect:true|false> [arg ...]

"use strict";

if (process.env.UW_PROFILE) {
  process.stderr.write("time_queries.js: UW_PROFILE is set; timing runs require profiling off\n");
  process.exit(2);
}

const path = require("path");

const jsDir = process.argv[2];
const predArity = process.argv[3];
const warmup = Number(process.argv[4]);
const iters = Number(process.argv[5]);
const expectOk = process.argv[6] !== "false";
const rawArgs = process.argv.slice(7);

if (!jsDir || !predArity || !Number.isFinite(warmup) || !Number.isFinite(iters)) {
  process.stderr.write("usage: node time_queries.js <js-dir> <pred/arity> <warmup> <iters> <expect:true|false> [arg ...]\n");
  process.exit(2);
}

const M = require(path.join(path.resolve(jsDir), "generated_program.js"));
const Runtime = M.Runtime;
const program = M.program;
const startPc = program.labels[predArity];
if (startPc === undefined) {
  process.stderr.write("unknown predicate: " + predArity + "\n");
  process.exit(1);
}

function parseArg(text) {
  return Runtime.parse_cli_atom_or_int(program, text);
}

const parsed = rawArgs.map(parseArg);
const slash = String(predArity).lastIndexOf("/");
const arity = slash >= 0 ? Number(predArity.slice(slash + 1)) : parsed.length;

function runOnce() {
  const state = Runtime.new_state();
  for (let i = 0; i < parsed.length; i++) Runtime.put_reg(state, i + 1, parsed[i]);
  for (let i = parsed.length; i < arity; i++) {
    Runtime.put_reg(state, i + 1, Runtime.new_var(state));
  }
  state.program = program;
  state.pc = startPc;
  return Runtime.run(program, state) === true;
}

for (let i = 0; i < warmup; i++) {
  if (runOnce() !== expectOk) {
    process.stderr.write("warmup query unexpected result: " + predArity + "\n");
    process.exit(1);
  }
}

const t0 = process.hrtime.bigint();
for (let i = 0; i < iters; i++) {
  if (runOnce() !== expectOk) {
    process.stderr.write("timed query unexpected result: " + predArity + "\n");
    process.exit(1);
  }
}
const t1 = process.hrtime.bigint();
const ms = Number(t1 - t0) / 1e6;
const msPerQuery = ms / iters;
process.stdout.write(JSON.stringify({
  pred: predArity,
  warmup: warmup,
  iters: iters,
  total_ms: ms,
  ms_per_query: msPerQuery
}) + "\n");
