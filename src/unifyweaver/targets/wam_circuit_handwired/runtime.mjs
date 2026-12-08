// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
/**
 * Tiny Handwired-compatible exact-mode Circuit IR runtime (Node / browser).
 *
 * Mirrors chenglou/handwired's FP32 primitive surface (affine, reglu,
 * boolean, indexRead) plus Circuit IR table writes / sticky status, under
 * the A4/A13 ±2^24 exact-integer contract. Checks run in exact integer
 * arithmetic *before* Math.fround, matching Prolog and NumPy on Dot's
 * Case A/B and the 8388609 / 16777217 regressions.
 *
 * Zero npm dependencies. When Handwired is present, emitted builder calls
 * use the same primitive names; this runtime is the standalone evaluator
 * used by CI and local Node.js parity tests.
 */

export const FP32_EXACT_INT_MAX = 1 << 24;

/** Round to IEEE float32 (Handwired's `f(x)`). */
export function f32(x) {
  return Math.fround(x);
}

/**
 * Raise unless value is an actual JS integer number in [-2^24, 2^24].
 *
 * Requires `typeof value === 'number' && Number.isInteger(value)`.
 * Rejects arrays (`[1]`), numeric strings (`"1"`), `null`, `""`, booleans,
 * bigints, and other coercible junk — those must not silently become ints.
 * Returns the value unchanged (still a JS number).
 */
export function checkExactInt(value, context) {
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    throw new Error(
      `fp32_exact_int(${context}) violated by ${formatBad(value)} ` +
        `(exact mode requires a JS integer number in ` +
        `[-${FP32_EXACT_INT_MAX}, ${FP32_EXACT_INT_MAX}])`,
    );
  }
  if (Math.abs(value) > FP32_EXACT_INT_MAX) {
    throw new Error(
      `fp32_exact_int(${context}) violated by ${value} ` +
        `(exact mode requires a JS integer number in ` +
        `[-${FP32_EXACT_INT_MAX}, ${FP32_EXACT_INT_MAX}])`,
    );
  }
  return value;
}

function formatBad(value) {
  if (typeof value === 'string') return JSON.stringify(value);
  if (typeof value === 'bigint') return `${value}n`;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

/**
 * ExactBuilder: named-SSA circuit over decls + prepared primitive ops.
 *
 * Builder methods append ops (Handwired-shaped). evaluate(state0) runs them
 * under the exact-mode contract and returns {tables, wires, status}.
 */
export class ExactBuilder {
  /**
   * @param {{tables: Array<{name:string,size:number,grid:number[]}>, wires: Array<{name:string,grid:number[]}>}} decls
   * @param {Array<object>} [ops]
   */
  constructor(decls, ops = []) {
    this.decls = decls;
    this.ops = ops.slice();
    this.grids = Object.create(null);
    for (const t of decls.tables) {
      this.grids[t.name] = [Number(t.grid[0]), Number(t.grid[1])];
    }
    for (const w of decls.wires) {
      this.grids[w.name] = [Number(w.grid[0]), Number(w.grid[1])];
    }
  }

  /** Handwired-compatible: affine(out, bias, [[w,x]|{w,x}, ...]) */
  affine(out, bias, terms = []) {
    this.ops.push({
      op: 'affine',
      out,
      bias,
      terms: terms.map((t) =>
        Array.isArray(t) ? { w: t[0], x: t[1] } : { w: t.w, x: t.x },
      ),
    });
    return out;
  }

  /** Handwired-compatible: reglu(out, gate, val) — relu(gate)*val */
  reglu(out, gate, val) {
    this.ops.push({ op: 'reglu', out, gate, val });
    return out;
  }

  /**
   * Exact boolean: Circuit IR expr object, or a simple Handwired-style
   * score wire/number (nonzero → 1).
   */
  boolean(out, expr) {
    this.ops.push({ op: 'boolean', out, expr });
    return out;
  }

  /** Handwired-compatible: indexRead(out, table, index) */
  indexRead(out, table, index) {
    this.ops.push({ op: 'index_read', out, table, index });
    return out;
  }

  param(out, init, mode = 'frozen') {
    this.ops.push({ op: 'param', out, init, mode });
    return out;
  }

  /** Materialized masked table write: slot_assign(table, i, valueWire) */
  slotAssign(table, index, value) {
    this.ops.push({ op: 'slot_assign', table, index, value });
    return table;
  }

  /**
   * Run prepared ops against state0.
   * @param {{tables: Object<string,number[]>, wires: Object<string,number>, status: string}} state0
   */
  evaluate(state0) {
    return evaluateOps(this.decls, this.ops, state0);
  }
}

/**
 * Evaluate a JSON export case (decls + state0 + prepared ops).
 * @param {{decls: object, state0: object, ops: object[]}} caseDict
 */
export function evaluateCircuit(caseDict) {
  return evaluateOps(caseDict.decls, caseDict.ops, caseDict.state0);
}

export function evaluateOps(decls, ops, state0) {
  const grids = Object.create(null);
  for (const t of decls.tables) {
    grids[t.name] = [Number(t.grid[0]), Number(t.grid[1])];
  }
  for (const w of decls.wires) {
    grids[w.name] = [Number(w.grid[0]), Number(w.grid[1])];
  }

  const tables = Object.create(null);
  for (const [name, values] of Object.entries(state0.tables)) {
    tables[name] = values.map((v) =>
      f32(checkExactInt(v, `state0_table(${name})`)),
    );
  }
  const wires = Object.create(null);
  for (const [name, value] of Object.entries(state0.wires)) {
    wires[name] = f32(checkExactInt(value, `state0_wire(${name})`));
  }
  let status = String(state0.status);
  const env = Object.create(null);

  const state = { tables, wires, status, grids, env };

  for (const op of ops) {
    evalOne(state, op);
  }
  finalizeStatus(state);
  return snapshot(state);
}

function snapshot(state) {
  const tables = Object.create(null);
  for (const [name, vec] of Object.entries(state.tables)) {
    tables[name] = vec.map((x) => Number(x));
  }
  const wires = Object.create(null);
  for (const [name, val] of Object.entries(state.wires)) {
    wires[name] = Number(val);
  }
  return { tables, wires, status: state.status };
}

function bind(state, name, value) {
  state.env[name] = value;
  if (Object.prototype.hasOwnProperty.call(state.wires, name)) {
    checkGrid(state, name, value);
    state.wires[name] = value;
  }
}

function lookup(state, nameOrNum) {
  if (typeof nameOrNum === 'number') {
    return f32(checkExactInt(nameOrNum, `literal(${nameOrNum})`));
  }
  if (Object.prototype.hasOwnProperty.call(state.wires, nameOrNum)) {
    return state.wires[nameOrNum];
  }
  if (Object.prototype.hasOwnProperty.call(state.env, nameOrNum)) {
    return state.env[nameOrNum];
  }
  throw new Error(`circuit_name: ${nameOrNum}`);
}

function checkGrid(state, name, value) {
  const [lo, hi] = state.grids[name];
  const v = checkExactInt(Number(value), `grid(${name})`);
  if (!(lo <= v && v <= hi)) {
    throw new Error(
      `grid(${name}, ${lo}, ${hi}) violated by ${v} ` +
        `(FP32 exact-int max ±${FP32_EXACT_INT_MAX})`,
    );
  }
}

function setIncomplete(state) {
  state.wires.incomplete = f32(1);
  state.status = 'incomplete';
}

function finalizeStatus(state) {
  const fail = Number(state.wires.fail);
  const inc = Number(state.wires.incomplete);
  const status0 = state.status;
  let status;
  if (status0 === 'fail' && fail === 1) {
    status = 'fail';
  } else if (status0 === 'incomplete' && inc === 1) {
    status = 'incomplete';
  } else if (fail === 1) {
    status = 'fail';
  } else if (inc === 1) {
    status = 'incomplete';
  } else if (status0 === 'fail') {
    status = 'fail';
  } else if (status0 === 'incomplete') {
    status = 'incomplete';
  } else {
    status = 'ok';
  }
  state.status = status;
}

function evalOne(state, op) {
  const kind = op.op;
  if (kind === 'affine') {
    const out = op.out;
    let total = checkExactInt(op.bias, `affine_bias(${out})`);
    for (const term of op.terms) {
      const xv = lookup(state, term.x);
      const wI = checkExactInt(term.w, `affine_weight(${out},${term.x})`);
      const xI = checkExactInt(Number(xv), `affine_input(${out},${term.x})`);
      const prod = wI * xI;
      checkExactInt(prod, `affine_product(${out},${term.w},${term.x})`);
      total = total + prod;
      checkExactInt(total, `affine_partial(${out})`);
    }
    // Store via Math.fround after exact-int validation (Handwired FP32 cell).
    bind(state, out, f32(total));
  } else if (kind === 'reglu') {
    const out = op.out;
    const g = lookup(state, op.gate);
    const v = lookup(state, op.val);
    const gI = checkExactInt(Number(g), `reglu_gate(${out})`);
    const vI = checkExactInt(Number(v), `reglu_val(${out})`);
    let r;
    if (gI > 0) {
      const rI = gI * vI;
      checkExactInt(rI, `reglu_product(${out})`);
      r = f32(rI);
    } else {
      r = f32(0);
    }
    bind(state, out, r);
  } else if (kind === 'boolean') {
    const bit = evalBool(state, op.expr) ? 1 : 0;
    bind(state, op.out, f32(bit));
  } else if (kind === 'index_read') {
    const iRaw = lookup(state, op.index);
    const idx = checkExactInt(Number(iRaw), `index_read(${op.index})`);
    const table = state.tables[op.table];
    const n = table.length;
    let val;
    let incomplete = 0;
    if (idx >= 0 && idx < n) {
      val = table[idx];
      checkExactInt(Number(val), `index_read_value(${op.table})`);
    } else {
      val = f32(0);
      const fail0 = Number(state.wires.fail);
      if (fail0 !== 1) {
        incomplete = 1;
      }
    }
    bind(state, op.out, val);
    if (incomplete === 1) {
      setIncomplete(state);
    }
  } else if (kind === 'param') {
    const init = f32(checkExactInt(op.init, `param(${op.out})`));
    bind(state, op.out, init);
  } else if (kind === 'slot_assign') {
    const newVal = lookup(state, op.value);
    const tableName = op.table;
    checkGrid(state, tableName, newVal);
    // Validate the raw index as an exact JS integer *before* any
    // numeric/bitwise conversion. `| 0` would wrap 2^32 → 0 and silently
    // overwrite slot 0; plain assignment would grow the array past length.
    // Match Prolog (cir_list_set fails) / NumPy (IndexError) on OOB.
    const idx = checkExactInt(
      op.index,
      `slot_assign_index(${tableName})`,
    );
    const table = state.tables[tableName];
    if (!(idx >= 0 && idx < table.length)) {
      throw new Error(
        `slot_assign(${tableName}) index ${idx} out of bounds ` +
          `for size ${table.length}`,
      );
    }
    const next = table.slice();
    next[idx] = f32(Number(newVal));
    state.tables[tableName] = next;
  } else {
    throw new Error(`unsupported circuit op: ${JSON.stringify(kind)}`);
  }
}

function boolOperand(state, spec) {
  const v = Number(lookup(state, spec));
  checkExactInt(v, `boolean_operand(${spec})`);
  return v;
}

function evalBool(state, expr) {
  if (typeof expr === 'number') {
    checkExactInt(expr, 'boolean_literal');
    return expr !== 0;
  }
  if (typeof expr === 'string') {
    return boolOperand(state, expr) !== 0;
  }
  if (expr == null || typeof expr !== 'object') {
    throw new TypeError(`bad boolean expr: ${expr}`);
  }
  const op = expr.op;
  const args = expr.args;
  switch (op) {
    case 'eq':
    case 'eq_round':
      // Exact mode: validated integers compare directly (8388609 stays exact;
      // float32(a)+0.5 would round 8388609 → 8388610).
      return boolOperand(state, args[0]) === boolOperand(state, args[1]);
    case 'neq':
      return boolOperand(state, args[0]) !== boolOperand(state, args[1]);
    case 'ge':
      return boolOperand(state, args[0]) >= boolOperand(state, args[1]);
    case 'gt':
      return boolOperand(state, args[0]) > boolOperand(state, args[1]);
    case 'le':
      return boolOperand(state, args[0]) <= boolOperand(state, args[1]);
    case 'lt':
      return boolOperand(state, args[0]) < boolOperand(state, args[1]);
    case 'not':
      return !evalBool(state, args[0]);
    case 'and':
      return evalBool(state, args[0]) && evalBool(state, args[1]);
    case 'or':
      return evalBool(state, args[0]) || evalBool(state, args[1]);
    default:
      throw new Error(`unsupported boolean op: ${op}`);
  }
}

/** Exact public-state equality (tables, wires, status). */
export function statesEqual(actual, expected) {
  if (actual.status !== expected.status) return false;
  const at = Object.keys(actual.tables).sort();
  const et = Object.keys(expected.tables).sort();
  if (at.length !== et.length || at.some((k, i) => k !== et[i])) return false;
  const aw = Object.keys(actual.wires).sort();
  const ew = Object.keys(expected.wires).sort();
  if (aw.length !== ew.length || aw.some((k, i) => k !== ew[i])) return false;
  for (const name of et) {
    const got = actual.tables[name];
    const vals = expected.tables[name];
    if (got.length !== vals.length) return false;
    for (let i = 0; i < vals.length; i++) {
      if (Number(got[i]) !== Number(vals[i])) return false;
    }
  }
  for (const name of ew) {
    if (Number(actual.wires[name]) !== Number(expected.wires[name])) return false;
  }
  return true;
}

/**
 * Step-mode runner matching Prolog cir_run_steps_ops / NumPy evaluate_steps.
 * Returns {trace, final} where trace is a snapshot after each live step.
 */
export function evaluateSteps(caseDict) {
  const ops = caseDict.ops;
  const maxSteps = Number(caseDict.max_steps ?? 1);
  let state = loadMutableState(caseDict);
  const trace = [];
  let left = maxSteps;
  for (;;) {
    if (stepHalted(state)) {
      latchHaltStatus(state);
      break;
    }
    if (left <= 0) {
      setIncomplete(state);
      break;
    }
    state = evaluateOpsMutable(caseDict.decls, ops, state);
    trace.push(snapshot(state));
    left -= 1;
  }
  return { trace, final: snapshot(state) };
}

/** Direct evaluate_ops bypass (halted-on-entry expected_direct). */
export function evaluateOpsFromState(caseDict, state0) {
  return evaluateOps(caseDict.decls, caseDict.ops, state0);
}

function loadMutableState(caseDict) {
  const decls = caseDict.decls;
  const state0 = caseDict.state0;
  const grids = Object.create(null);
  for (const t of decls.tables) {
    grids[t.name] = [Number(t.grid[0]), Number(t.grid[1])];
  }
  for (const w of decls.wires) {
    grids[w.name] = [Number(w.grid[0]), Number(w.grid[1])];
  }
  const tables = Object.create(null);
  for (const [name, values] of Object.entries(state0.tables)) {
    tables[name] = values.map((v) =>
      f32(checkExactInt(v, `state0_table(${name})`)),
    );
  }
  const wires = Object.create(null);
  for (const [name, value] of Object.entries(state0.wires)) {
    wires[name] = f32(checkExactInt(value, `state0_wire(${name})`));
  }
  return {
    tables,
    wires,
    status: String(state0.status),
    grids,
    env: Object.create(null),
  };
}

function evaluateOpsMutable(decls, ops, stateIn) {
  // Fresh SSA env; copy tables/wires so prior snapshots stay stable.
  const tables = Object.create(null);
  for (const [name, vec] of Object.entries(stateIn.tables)) {
    tables[name] = vec.slice();
  }
  const wires = Object.create(null);
  for (const [name, val] of Object.entries(stateIn.wires)) {
    wires[name] = val;
  }
  const state = {
    tables,
    wires,
    status: String(stateIn.status),
    grids: stateIn.grids,
    env: Object.create(null),
  };
  for (const op of ops) {
    evalOne(state, op);
  }
  finalizeStatus(state);
  return state;
}

function stepHalted(state) {
  const fail = Number(state.wires.fail);
  const inc = Number(state.wires.incomplete);
  const done = Number(state.wires.done ?? 0);
  return fail === 1 || inc === 1 || done === 1;
}

function latchHaltStatus(state) {
  const fail = Number(state.wires.fail);
  const inc = Number(state.wires.incomplete);
  if (fail === 1) state.status = 'fail';
  else if (inc === 1) state.status = 'incomplete';
  else state.status = 'ok';
}

/**
 * A3 smoothed-mode helper (not used for exact parity).
 * floor(i + 0.5) in float32 — diverges from FP64 near 0.5 (Case A).
 */
export function floorAddHalf(index) {
  return Math.floor(f32(f32(index) + f32(0.5)));
}
