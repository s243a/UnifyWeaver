# Real circuits on a GPU: accuracy, status and cost

The PTX lowering of the real circuits (`exp`, `log`, `sigmoid`, `logsumexp` and
friends) is `src/unifyweaver/targets/wam_circuit_py/ptx_real.py`, step 3 of
[`WAM_CIRCUIT_EXP_LOG_PROPOSAL.md`](../../docs/proposals/WAM_CIRCUIT_EXP_LOG_PROPOSAL.md)
(section 2.8 has the design and the results).

## Without a GPU

```bash
python3 -m unittest tests.test_wam_circuit_real_ptx -v            # the CPU simulator
python3 benchmarks/wam_circuit_real_ptx/exhaustive.py             # every float32 operand, needs gcc
python3 benchmarks/wam_circuit_real_ptx/gpu_check.py --dry-run-sim --stride 4099
```

## On a CUDA machine

```bash
pip install numpy cuda-python          # cuda-bindings alone is enough
export WAM_CIRCUIT_FIXTURE_CACHE_DIR=$(mktemp -d)
swipl -q -g main -t halt tests/wam_circuit_real_parity_dump.pl > "$WAM_CIRCUIT_FIXTURE_CACHE_DIR/real.jsonl"
swipl -q -g main -t halt tests/wam_circuit_relaxed_parity_dump.pl > "$WAM_CIRCUIT_FIXTURE_CACHE_DIR/relaxed.jsonl"

WAM_REAL_REPORT=1 WAM_CIRCUIT_PTX_ENGINE=cuda python3 -m unittest tests.test_wam_circuit_real_ptx -v
XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python3 benchmarks/wam_circuit_real_ptx/gpu_check.py --json real_ptx.json
# If JAX lives in another Python environment, its part runs there alone:
XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python3 benchmarks/wam_circuit_real_ptx/gpu_check.py --only jax --json real_jax.json
```

The first command checks every circuit of the two dumps on the GPU: status, op
and cause against the Prolog reference, values against the declared limits, and
at full accuracy the bits against the CPU simulator. The second prints tables
of what the instructions do, the error of each function, its cost, and the time
of whole circuits, also on JAX where it is installed. It ends with `REAL_PTX_GPU_CHECK engine=cuda PASS`.
`--stride 1` takes every float32 operand and a good deal longer.

Results are in `results/`, one folder for each GPU and commit.
