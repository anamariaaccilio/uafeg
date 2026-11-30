#!/usr/bin/env bash
# Pipeline final v2 (modo rápido). Ejecutar desde uafeg/ cuando terminen los kernels uafeg-v2-visual y uafeg-v2-trufor.
#   bash scripts/v2_final_pipeline.sh prepare   # descarga salidas, packets v2 definitivos, entrenamiento (3 semillas), congelado, reporte de desarrollo
# La apertura del test final se hace aparte, después del commit del preregistro.
set -euo pipefail
A="$(cd .. && pwd)/vehicle-claim-verification-baselines"
B="$(pwd)"
PY() { env -u PYTHONPATH OMP_NUM_THREADS=1 "$B/.venv/bin/python" "$@"; }
K() { "$A/.venv/bin/kaggle" "$@"; }
export UAFEG_ENCODE_VERSION=3

prepare() {
  mkdir -p "$A/artifacts/specialists_v2/visual" "$A/artifacts/specialists_v2/kernel_trufor"
  K kernels output anamaria203/uafeg-v2-visual -p "$A/artifacts/specialists_v2/kernel_visual" -q
  cp "$A/artifacts/specialists_v2/kernel_visual/visual/"{visual.jsonl,visual.provenance.json,best.pt} "$A/artifacts/specialists_v2/visual/"
  K kernels output anamaria203/uafeg-v2-trufor -p "$A/artifacts/specialists_v2/kernel_trufor" -q
  cp "$A/artifacts/specialists_v2/kernel_trufor/test_final/"{forensic.jsonl,forensic.provenance.json} "$A/artifacts/specialists_v2/test_final/"
  tar xzf "$A/artifacts/specialists_v2/kernel_trufor/test_final/forensic_maps.tar.gz" -C "$A/artifacts/specialists_v2/test_final/"
  rm -rf "$A/artifacts/specialists_v2/kernel_visual" "$A/artifacts/specialists_v2/kernel_trufor"
  (cd "$A" && UAFEG_V2_VISUAL=artifacts/specialists_v2/visual UAFEG_V2_PACKETS_OUT=artifacts/packets/v2 \
     UAFEG_V2_NARRATIVE="$A/artifacts/specialists_v2/nli" PY scripts/build_evidence_packets_v2.py reliability && \
   UAFEG_V2_VISUAL=artifacts/specialists_v2/visual UAFEG_V2_PACKETS_OUT=artifacts/packets/v2 \
     UAFEG_V2_NARRATIVE="$A/artifacts/specialists_v2/nli" PY scripts/build_evidence_packets_v2.py packets)
  PY -m experiments.v2_train train --systems UAFEG_v2 UAFEG_sin_gate DS_v2 B1 B2 B3 --seeds 0 --threads 3
  PY -m experiments.v2_freeze
  :  # reporte de desarrollo: después del test final (modo ultra rápido)
}

"$@"
