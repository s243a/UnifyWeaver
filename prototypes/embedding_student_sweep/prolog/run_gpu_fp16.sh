#!/bin/bash
# The 16-bit checks on a GPU, on the real tree with the trained student.
#
#   prolog/run_gpu_fp16.sh /path/to/fixture.npz [output-directory]
#
# Run from prototypes/embedding_student_sweep. Each step writes one JSON
# into the output directory (default: the prototype folder) and its text
# to <name>.log beside it; a step that fails does not stop the others.
# DEVICE=cpu and the sizes below can be overridden from the environment.
set -u
DATA=${1:?path to fixture.npz}
OUT=${2:-.}
DEVICE=${DEVICE:-cuda}
SUFFIX=${SUFFIX:-gpu}
ITEMS=${ITEMS:-512}
EPOCHS=${EPOCHS:-10}
SEEDS=${SEEDS:-"1 2 3"}
HERE=$(cd "$(dirname "$0")" && pwd)
CKPT=$HERE/../checkpoints/h64_k12_m10kl_sel10_lam1.0_s1.npz
mkdir -p "$OUT"
status=0
step() {            # step NAME command...
    local name=$1; shift
    echo "== $name"
    if "$@" > "$OUT/$name.log" 2>&1; then echo "   ok: $(tail -1 "$OUT/$name.log" | cut -c1-100)"
    else echo "   FAILED (see $OUT/$name.log): $(tail -1 "$OUT/$name.log" | cut -c1-100)"; status=1; fi
}

# 0. is this the fixture the student was trained on?
step fixture_check python3 - "$DATA" "$HERE/../checkpoints/fixture_fingerprint.json" <<'PY'
import json, sys
import numpy as np
z, fp = np.load(sys.argv[1]), json.load(open(sys.argv[2]))
same_text = str(z["text_sha256"]) == fp["text_sha256"]
same_tree = int(z["parent"].astype(np.int64).sum()) == fp["parent_sum"] and \
    int(z["true_folder"].astype(np.int64).sum()) == fp["true_folder_sum"]
dt = max(abs(float(z["title_vec"][i, j]) - v) for i, j, v in fp["title_samples"])
dq = max(abs(float(z["q_vec"][i, j]) - v) for i, j, v in fp["item_samples"])
print(f"same text: {same_text}; same tree: {same_tree}; largest difference in 32 sampled vector values: {max(dt, dq):.1e}")
sys.exit(0 if same_text and same_tree and max(dt, dq) < 1e-3 else 1)
PY

# 1. the network's numbers in a 16-bit context (the NaN fix)
step results_prolog_fp16_network_$SUFFIX python3 "$HERE/check_fp16_network.py" --data "$DATA" \
    --torch-device "$DEVICE" --out "$OUT/results_prolog_fp16_network_$SUFFIX.json"

# 2. inference: hit@k per precision, trained student, real tree
step results_prolog_precision_real_$SUFFIX python3 "$HERE/check_precision.py" --data "$DATA" --ckpt "$CKPT" \
    --items "$ITEMS" --torch-device "$DEVICE" --out "$OUT/results_prolog_precision_real_$SUFFIX.json"

# 3. inference: the largest batch per precision as the tree grows
if [ "${SKIP_SCALE:-0}" != 1 ]; then
step results_prolog_precision_scale_$SUFFIX python3 "$HERE/check_precision.py" --scale \
    --torch-device "$DEVICE" --out "$OUT/results_prolog_precision_scale_$SUFFIX.json"
fi

# 4. training: float64, float32 and mixed fp16, hit@k after training, one run per seed
for seed in $SEEDS; do
step results_prolog_training_precision_${SUFFIX}_seed$seed python3 "$HERE/check_training_precision.py" --data "$DATA" \
    --epochs "$EPOCHS" --seed "$seed" --torch-device "$DEVICE" \
    --out "$OUT/results_prolog_training_precision_${SUFFIX}_seed$seed.json"
done

# 5. training: the largest batch per precision
if [ "${SKIP_SCALE:-0}" != 1 ]; then
step results_prolog_training_largest_batch_$SUFFIX python3 "$HERE/check_training_precision.py" --data "$DATA" \
    --largest-batch --backends torch --torch-device "$DEVICE" \
    --out "$OUT/results_prolog_training_largest_batch_$SUFFIX.json"
fi

# 6. training: peak memory by part
step results_prolog_training_memory_$SUFFIX python3 "$HERE/measure_training_memory.py" --data "$DATA" \
    --torch-device "$DEVICE" --out "$OUT/results_prolog_training_memory_$SUFFIX.json"

echo; [ $status = 0 ] && echo "all steps ran" || echo "some steps failed"
exit $status
