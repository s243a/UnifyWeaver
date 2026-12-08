// SPDX-License-Identifier: MIT OR Apache-2.0
// Copyright (c) 2026 John William Creighton (@s243a)
/**
 * WAM Circuit IR → Handwired JS backend (exact-mode M1 slice).
 *
 * Consumes JSON from wam_circuit_json.pl; does not modify the Prolog IR.
 */

export {
  FP32_EXACT_INT_MAX,
  ExactBuilder,
  checkExactInt,
  evaluateCircuit,
  evaluateOps,
  evaluateSteps,
  evaluateOpsFromState,
  statesEqual,
  floorAddHalf,
  f32,
} from './runtime.mjs';

export {
  emitModuleSource,
  buildFromJson,
  emitAndEvaluate,
  exampleIndexReadModule,
} from './emit.mjs';
