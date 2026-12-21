// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// In-process warmed timer that enumerates every answer of a compiled
// JavaScript WAM predicate. Profiling must stay off.
//
//   node time_enum.js <js-dir> <pred/arity> <warmup> <iters> <ans1|ans2|...> [arg ...]

"use strict";

if (process.env.UW_PROFILE) {
  process.stderr.write("time_enum.js: UW_PROFILE is set; timing runs require profiling off\n");
  process.exit(2);
}

const path = require("path");

const jsDir = process.argv[2];
const predArity = process.argv[3];
const warmup = Number(process.argv[4]);
const iters = Number(process.argv[5]);
const expectJoined = process.argv[6];
const rawArgs = process.argv.slice(7);

if (!jsDir || !predArity || !Number.isFinite(warmup) || !Number.isFinite(iters) || !expectJoined) {
  process.stderr.write("usage: node time_enum.js <js-dir> <pred/arity> <warmup> <iters> <ans1|ans2|...> [arg ...]\n");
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
const expect = expectJoined.split("|");

function runOnce() {
  const state = Runtime.new_state();
  for (let i = 0; i < parsed.length; i++) Runtime.put_reg(state, i + 1, parsed[i]);
  for (let i = parsed.length; i < arity; i++) {
    Runtime.put_reg(state, i + 1, Runtime.new_var(state));
  }
  state.program = program;
  state.pc = startPc;
  const answers = [];
  Runtime.collect_run(program, state, function (st) {
    const vals = [];
    for (let i = 1; i <= arity; i++) {
      vals.push(Runtime.term_to_string(program, st, Runtime.get_reg(st, i)));
    }
    answers.push(vals.join(","));
  });
  return answers;
}

function sameAnswers(got) {
  if (got.length !== expect.length) return false;
  for (let i = 0; i < got.length; i++) {
    if (got[i] !== expect[i]) return false;
  }
  return true;
}

for (let i = 0; i < warmup; i++) {
  const got = runOnce();
  if (!sameAnswers(got)) {
    process.stderr.write("warmup enum unexpected: " + got.join("|") + "\n");
    process.exit(1);
  }
}

const t0 = process.hrtime.bigint();
for (let i = 0; i < iters; i++) {
  const got = runOnce();
  if (!sameAnswers(got)) {
    process.stderr.write("timed enum unexpected: " + got.join("|") + "\n");
    process.exit(1);
  }
}
const t1 = process.hrtime.bigint();
const ms = Number(t1 - t0) / 1e6;
process.stdout.write(JSON.stringify({
  pred: predArity,
  warmup: warmup,
  iters: iters,
  answers: expect,
  total_ms: ms,
  ms_per_query: ms / iters
}) + "\n");
