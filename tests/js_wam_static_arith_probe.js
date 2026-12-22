// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
//
// Test-only probe for tests/test_wam_javascript_static_arith.pl.
// Inspects resolved BuiltinCall instructions and counts specialized
// versus generic execution. Not a runtime module.
//
//   node tests/js_wam_static_arith_probe.js <js-dir> <static-print/0> <dynamic-print/0>

"use strict";

const path = require("path");

const jsDir = process.argv[2];
const staticPred = process.argv[3];
const dynamicPred = process.argv[4];
if (!jsDir || !staticPred || !dynamicPred) {
  process.stderr.write("usage: node js_wam_static_arith_probe.js <js-dir> <static-print/0> <dynamic-print/0>\n");
  process.exit(2);
}

const M = require(path.join(path.resolve(jsDir), "generated_program.js"));
const Runtime = M.Runtime;
const program = M.program;

function predName(p) {
  const s = String(p || "");
  const slash = s.lastIndexOf("/");
  if (slash > 0 && /^[0-9]+$/.test(s.slice(slash + 1))) return s.slice(0, slash);
  return s;
}

function isStaticArith(inst) {
  if (!inst || inst.op !== "BuiltinCall") return false;
  const name = predName(inst.pred);
  return (name === "is" || name === ">") && Number(inst.arity) === 2;
}

const inspect = {
  specialized_is2: 0,
  specialized_gt2: 0,
  unspecialized_is2: 0,
  unspecialized_gt2: 0,
  generic_builtin_call: 0,
  specialized_handler_is2: [],
  specialized_handler_gt2: []
};

for (let i = 1; i < program.instructions.length; i++) {
  const inst = program.instructions[i];
  if (!inst || inst.op !== "BuiltinCall") continue;
  const name = predName(inst.pred);
  const specialized = typeof inst.arith === "function";
  if (name === "is" && Number(inst.arity) === 2) {
    if (specialized) {
      inspect.specialized_is2 += 1;
      inspect.specialized_handler_is2.push(inst.arith.name || "anonymous");
    } else {
      inspect.unspecialized_is2 += 1;
    }
  } else if (name === ">" && Number(inst.arity) === 2) {
    if (specialized) {
      inspect.specialized_gt2 += 1;
      inspect.specialized_handler_gt2.push(inst.arith.name || "anonymous");
    } else {
      inspect.unspecialized_gt2 += 1;
    }
  } else if (specialized) {
    process.stderr.write("non-arith BuiltinCall was specialized: " + inst.pred + "\n");
    process.exit(1);
  } else {
    inspect.generic_builtin_call += 1;
  }
}

if (inspect.specialized_is2 < 1 || inspect.specialized_gt2 < 1) {
  process.stderr.write("resolved program is missing specialized is/2 or >/2 BuiltinCall\n");
  process.exit(1);
}
if (inspect.unspecialized_is2 !== 0 || inspect.unspecialized_gt2 !== 0) {
  process.stderr.write("static is/2 or >/2 BuiltinCall was not specialized\n");
  process.exit(1);
}
if (inspect.specialized_handler_is2.some(function (n) { return n !== "builtin_is2"; })) {
  process.stderr.write("is/2 specialized handler is not builtin_is2\n");
  process.exit(1);
}
if (inspect.specialized_handler_gt2.some(function (n) { return n !== "builtin_gt2"; })) {
  process.stderr.write(">/2 specialized handler is not builtin_gt2\n");
  process.exit(1);
}

function wrapArithHandlers() {
  for (let i = 1; i < program.instructions.length; i++) {
    const inst = program.instructions[i];
    if (!isStaticArith(inst) || typeof inst.arith !== "function") continue;
    const orig = inst.arith;
    inst.arith = function (program, state) {
      const name = predName(inst.pred);
      if (name === "is") counts.specialized_is2 += 1;
      if (name === ">") counts.specialized_gt2 += 1;
      return orig(program, state);
    };
  }
}

let counts = emptyCounts();
function emptyCounts() {
  return {
    specialized_is2: 0,
    specialized_gt2: 0,
    generic_is2: 0,
    generic_gt2: 0,
    generic_call1: 0,
    generic_other: 0
  };
}

const origBuiltin = Runtime.builtin_call;
Runtime.builtin_call = function (program, state, inst) {
  const name = predName(inst && inst.pred);
  const arity = inst && inst.arity;
  if (name === "is" && Number(arity) === 2) counts.generic_is2 += 1;
  else if (name === ">" && Number(arity) === 2) counts.generic_gt2 += 1;
  else if (name === "call" && Number(arity) === 1) counts.generic_call1 += 1;
  else counts.generic_other += 1;
  return origBuiltin.call(this, program, state, inst);
};

wrapArithHandlers();

function runPrint(predArity) {
  const startPc = program.labels[predArity];
  if (startPc === undefined) {
    process.stderr.write("unknown predicate: " + predArity + "\n");
    process.exit(1);
  }
  const state = Runtime.new_state();
  state.program = program;
  state.pc = startPc;
  const answers = [];
  const origWrite = process.stdout.write;
  let buf = "";
  process.stdout.write = function (chunk, enc, cb) {
    buf += String(chunk);
    if (typeof enc === "function") enc();
    else if (typeof cb === "function") cb();
    return true;
  };
  const ok = Runtime.run(program, state) === true;
  process.stdout.write = origWrite;
  const lines = buf.split(/\n/).map(function (s) { return s.replace(/^\s+|\s+$/g, ""); }).filter(Boolean);
  for (let i = 0; i < lines.length; i++) answers.push(lines[i]);
  return { ok: ok, answers: answers };
}

counts = emptyCounts();
const staticRun = runPrint(staticPred);
const staticCounts = counts;

counts = emptyCounts();
const dynamicRun = runPrint(dynamicPred);
const dynamicCounts = counts;

if (!staticRun.ok || !dynamicRun.ok) {
  process.stderr.write("printer predicate failed\n");
  process.exit(1);
}
if (staticCounts.specialized_is2 < 1 || staticCounts.specialized_gt2 < 1) {
  process.stderr.write("static printer did not execute specialized is/2 and >/2 handlers\n");
  process.exit(1);
}
if (staticCounts.generic_is2 !== 0 || staticCounts.generic_gt2 !== 0) {
  process.stderr.write("static printer reached generic is/2 or >/2 path\n");
  process.exit(1);
}
if (dynamicCounts.specialized_is2 !== 0 || dynamicCounts.specialized_gt2 !== 0) {
  process.stderr.write("dynamic call(G) reached specialized is/2 or >/2 path\n");
  process.exit(1);
}
if (dynamicCounts.generic_is2 < 1 || dynamicCounts.generic_gt2 < 1) {
  process.stderr.write("dynamic call(G) did not reach generic is/2 and >/2 path\n");
  process.exit(1);
}
if (dynamicCounts.generic_call1 < 1) {
  process.stderr.write("dynamic printer did not execute generic call/1\n");
  process.exit(1);
}

process.stdout.write(JSON.stringify({
  inspect: inspect,
  static: { answers: staticRun.answers, counts: staticCounts },
  dynamic: { answers: dynamicRun.answers, counts: dynamicCounts }
}) + "\n");
