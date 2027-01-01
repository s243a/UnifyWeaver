#!/usr/bin/env bash
# Run phases 1-5 in order and stop at the first failure, then archive the
# outputs of this run's visibility for download (the Colab VM is ephemeral).
#
#   bash run_all.sh <colab|cpu_tiny> [--data PATH] [--device gpu|cpu] [--output-dir DIR]
#
# Extra arguments are passed to every phase. The archive excludes the
# model cache. Clear notebook outputs before sharing a notebook.
set -euo pipefail
cd "$(dirname "$0")"
kind="${1:?usage: run_all.sh <colab|cpu_tiny> [phase args...]}"
shift
outdir="outputs"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  if [[ "${args[i]}" == "--output-dir" ]]; then outdir="${args[i+1]}"; fi
done
for n in 1 2 3 4 5; do
  script=$(ls phase${n}_*.py)
  echo "=== phase ${n}: ${script}"
  python "${script}" --config "configs/phase${n}_${kind}.yaml" "$@"
done
stamp=$(date -u +%Y%m%dT%H%M%SZ)
for vis in public private synthetic; do
  if [[ -d "${outdir}/${vis}" ]]; then
    tar --exclude=model_cache -czf "${outdir}/qes_${vis}_${stamp}.tgz" -C "${outdir}" "${vis}"
    echo "archive: ${outdir}/qes_${vis}_${stamp}.tgz"
  fi
done
