// SPDX-License-Identifier: MIT OR Apache-2.0
// Enumerate every answer of a compiled JavaScript WAM predicate.
//   node enum_js.js <js-dir> <pred/arity> [arg ...]
// Unbound outputs are passed as _. Printed answers are the dereferenced
// output variables, because A registers can be overwritten before halt.
"use strict";

const path = require("path");
const jsDir = process.argv[2];
const predArity = process.argv[3];
const rawArgs = process.argv.slice(4);
const M = require(path.join(path.resolve(jsDir), "generated_program.js"));
const Runtime = M.Runtime;
const program = M.program;
const startPc = program.labels[predArity];
if (startPc === undefined) {
  process.stderr.write("unsupported_or_unknown " + predArity + "\n");
  process.exit(3);
}
const slash = predArity.lastIndexOf("/");
const arity = Number(predArity.slice(slash + 1));
const state = Runtime.new_state();
const outputs = [];
for (let i = 0; i < arity; i++) {
  const text = rawArgs[i];
  if (text === undefined || text === "_") {
    const v = Runtime.new_var(state);
    Runtime.put_reg(state, i + 1, v);
    outputs.push(v);
  } else {
    Runtime.put_reg(state, i + 1, Runtime.parse_cli_atom_or_int(program, text));
  }
}
state.program = program;
state.pc = startPc;
Runtime.collect_run(program, state, function (st) {
  const vals = outputs.map(function (v) {
    return Runtime.term_to_string(program, st, Runtime.deref(st, v));
  });
  process.stdout.write(vals.join(" ") + "\n");
});
