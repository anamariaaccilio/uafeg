#!/usr/bin/env bash
# Cola post hoc del cierre (CPU, secuencial). Ejecutar desde uafeg/ cuando terminen las semillas 1 y 2.
set -euo pipefail
B="$(pwd)"
PY() { env -u PYTHONPATH OMP_NUM_THREADS=1 "$B/.venv/bin/python" "$@"; }
export UAFEG_ENCODE_VERSION=3
PY -m experiments.v2_train train --systems A_gate_fijo A_sin_monotonia A_sin_forense_v2 A_sin_grafo --seeds 0 --threads 3
UAFEG_V2_SEEDS=0 UAFEG_NBOOT=1000 UAFEG_V2_SYSTEMS=UAFEG_v2,UAFEG_sin_gate,DS_v2,A_gate_fijo,A_sin_monotonia,A_sin_forense_v2,A_sin_grafo \
  PY -m experiments.v2_report dev
UAFEG_UNSEAL_TEST_FINAL="diagnóstico post hoc: resultados completos (sin elegir nada)" PY -m experiments.v2_completo
UAFEG_UNSEAL_TEST_FINAL="diagnóstico post hoc: oracle v2 (sin elegir nada)" PY -m experiments.v2_oracle
echo COLA_OK
