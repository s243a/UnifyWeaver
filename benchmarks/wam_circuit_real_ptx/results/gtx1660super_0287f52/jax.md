
## The same on JAX 0.6.2, cuda:0

Values only, compiled, inputs on the device: the median time in ms from the call to `block_until_ready`, which includes JAX's dispatch.

| circuit | `real_circuit.py` | `relaxed_logic.py` |
|---|---:|---:|
| gate, 100,000 candidates | 0.233 | 0.207 |
| context mix, 10,000 x 32 | 1.404 | 0.208 |
| k3 exactly(2) p, 200 x 500 | 0.118 | 0.112 |
2026-12-24 14:20:05.191566: E external/xla/xla/service/slow_operation_alarm.cc:73] Constant folding an instruction is taking > 1s:

  %reduce.434 = pred[20000]{0} reduce(%broadcast.682, %constant.98), dimensions={1}, to_apply=%region_14.433, metadata={op_name="jit(circuit)/jit(main)/reduce_or" source_file="src/unifyweaver/targets/wam_circuit_py/real_circuit.py" source_line=402}

This isn't necessarily a bug; constant-folding is inherently a trade-off between compilation time and speed at runtime. XLA has some guards that attempt to keep constant folding from taking too long, but fundamentally you'll always be able to come up with an input program that takes a long time.

If you'd like to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
2026-12-24 14:20:06.712465: E external/xla/xla/service/slow_operation_alarm.cc:140] The operation took 2.524544539s
Constant folding an instruction is taking > 1s:

  %reduce.434 = pred[20000]{0} reduce(%broadcast.682, %constant.98), dimensions={1}, to_apply=%region_14.433, metadata={op_name="jit(circuit)/jit(main)/reduce_or" source_file="src/unifyweaver/targets/wam_circuit_py/real_circuit.py" source_line=402}

This isn't necessarily a bug; constant-folding is inherently a trade-off between compilation time and speed at runtime. XLA has some guards that attempt to keep constant folding from taking too long, but fundamentally you'll always be able to come up with an input program that takes a long time.

If you'd like to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
2026-12-24 14:20:08.715560: E external/xla/xla/service/slow_operation_alarm.cc:73] Constant folding an instruction is taking > 2s:

  %reduce.297 = pred[20000]{0} reduce(%broadcast.680, %constant.98), dimensions={1}, to_apply=%region_6.296, metadata={op_name="jit(circuit)/jit(main)/reduce_or" source_file="src/unifyweaver/targets/wam_circuit_py/real_circuit.py" source_line=402}

This isn't necessarily a bug; constant-folding is inherently a trade-off between compilation time and speed at runtime. XLA has some guards that attempt to keep constant folding from taking too long, but fundamentally you'll always be able to come up with an input program that takes a long time.

If you'd like to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
2026-12-24 14:20:09.193390: E external/xla/xla/service/slow_operation_alarm.cc:140] The operation took 2.479230347s
Constant folding an instruction is taking > 2s:

  %reduce.297 = pred[20000]{0} reduce(%broadcast.680, %constant.98), dimensions={1}, to_apply=%region_6.296, metadata={op_name="jit(circuit)/jit(main)/reduce_or" source_file="src/unifyweaver/targets/wam_circuit_py/real_circuit.py" source_line=402}

This isn't necessarily a bug; constant-folding is inherently a trade-off between compilation time and speed at runtime. XLA has some guards that attempt to keep constant folding from taking too long, but fundamentally you'll always be able to come up with an input program that takes a long time.

If you'd like to file a bug, run with envvar XLA_FLAGS=--xla_dump_to=/tmp/foo and attach the results.
| k3 exactly(2) p, 20,000 x 500 | 1.526 | 1.285 |
| k3 exactly(2) p, 1 x 100,000 | 0.402 | 0.251 |

REAL_PTX_GPU_CHECK engine=jax only PASS
wall 16.05 s
