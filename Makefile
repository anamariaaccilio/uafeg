# Versión final (v2):
#   make reproduce   regenera tablas LaTeX, PARA_INFORME_V2.md, model card y diagnóstico desde results/ (sin reentrenar
#                    y sin volver a abrir el test final); verifica antes los locks del benchmark y del test final
#   make figuras     figuras (presentacion/figuras_v2/) y diagramas (docs/diagramas/) desde results/
#   make test        tests de ambos repositorios
#   make demo        demo web local (Streamlit)
#   make hitl-app    herramienta de revisión humana (Streamlit)
#   make hitl        analiza las respuestas de review/v2/respuestas/ (o escribe «pendiente de revisión humana»)
#   make verify-example  ejecuta la CLI con examples/ejemplo_reclamo_00123
#   make demo-capturas  prueba la demo de punta a punta con el ejemplo 00123 y guarda 3 capturas en docs/demo/
#   make latencia    mide tiempo y memoria por reclamo de la CLI (results/v2/latencia.json)
#   make posthoc     recalcula los análisis post hoc (lee el test final como diagnóstico registrado, no elige nada)
# Pipeline completo de la versión preliminar (escala reducida, CPU). Cada paso falla con un mensaje
# claro si falta su prerrequisito. Ejecutar desde uafeg/.
#   make all     verify-lock -> packets -> train -> calibrate/evaluate -> hypotheses -> tables
#   make smoke   versión rápida con fixtures (tests + smoke run sintético)
SHELL := /bin/bash
A := ../vehicle-claim-verification-baselines
PY := env -u PYTHONPATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(CURDIR)/.venv/bin/python"
PACKETS := $(A)/artifacts/packets/v3/packets_manifest.json
SEEDS := 0 1 2 3 4
MAIN := B1 B2 B3 B4 B7 B6
AGG := G1 G0 A2 A4 A5 G1_oracleN G1_oracleVF G1_oracleNVF G0_oracleNVF

.PHONY: figuras demo-capturas reproduce demo hitl hitl-app verify-example latencia posthoc all smoke test verify-lock specialists packets search train evaluate hypotheses tables require-%

all: verify-lock packets train evaluate tables

verify-lock:
	$(PY) scripts/pin_benchmark.py --check
	cd $(A) && $(PY) scripts/apply_v3_validity_criteria.py --check

require-yolo:
	@test -f $(A)/artifacts/damage/weights/best.pt || { echo "FALTA artifacts/damage/weights/best.pt: corre 'cd $(A) && python scripts/train_damage_specialist.py'"; exit 1; }

specialists: require-yolo
	cd $(A) && test -f artifacts/specialists/narrative.jsonl || $(PY) scripts/run_specialists.py narrative --threads 3
	cd $(A) && test -f artifacts/specialists/quality.jsonl || $(PY) scripts/run_specialists.py quality
	cd $(A) && test -f artifacts/specialists/visual.jsonl || $(PY) scripts/run_specialists.py visual --threads 3
	@echo "forense: ver src/forensic/trufor_adapter.py (NOT_RUN si no se autoriza ejecutar TruFor)"

packets: specialists
	cd $(A) && $(PY) scripts/build_evidence_packets.py reliability
	cd $(A) && $(PY) scripts/build_evidence_packets.py packets

require-packets:
	@test -f $(PACKETS) || { echo "FALTAN los EvidencePackets reales ($(PACKETS)): corre 'make packets'"; exit 1; }

search: verify-lock require-packets
	test -f results/hparam_search.json || $(PY) -m experiments.thesis_train search

train: search
	$(PY) -m experiments.thesis_train train --systems $(MAIN) --seeds $(SEEDS)
	test -f results/hparam_search_aggregator.json || $(PY) -m experiments.thesis_aggregator search
	$(PY) -m experiments.thesis_aggregator train --systems $(AGG) --seeds $(SEEDS)

require-runs:
	@ls artifacts/thesis/runs/G1/seed4/record.json >/dev/null 2>&1 || { echo "FALTAN corridas entrenadas: corre 'make train'"; exit 1; }

# calibración (T*), umbrales (tau_U, tau_c), test una sola vez, bootstrap y H1-H3 en un paso
evaluate: verify-lock require-runs
	test -f results/evaluation.json || $(PY) -m experiments.thesis_evaluate

hypotheses: evaluate
	$(PY) -c "import json; print(json.dumps(json.load(open('results/evaluation.json'))['hypotheses'], indent=1))"

tables: evaluate
	$(PY) -m experiments.thesis_tables

test:
	$(PY) -m pytest -q
	cd $(A) && $(PY) -m pytest -q -p no:cacheprovider

smoke:
	$(PY) -m pytest -q tests/test_batched_models.py tests/test_thesis_loader.py tests/test_graph.py
	$(PY) -m experiments.train --system P2 --config configs/p2_uafeg.yaml --data smoke --epochs 1 \
	  --checkpoint-out artifacts/checkpoints/p2-smoke.pt
	$(PY) -m experiments.evaluate --system P2 --config configs/p2_uafeg.yaml --data smoke \
	  --checkpoint artifacts/checkpoints/p2-smoke.pt

# ------------------------------------------------------------------ versión final (v2)
reproduce:
	$(PY) scripts/pin_benchmark.py --check
	cd $(A) && $(PY) scripts/build_test_final_externo.py check
	UAFEG_ENCODE_VERSION=3 $(PY) -m experiments.v2_reproduce

figuras:
	$(PY) -m experiments.v2_figures --figuras
	$(PY) -m experiments.v2_diagrams

demo:
	env -u PYTHONPATH UAFEG_ENCODE_VERSION=3 "$(CURDIR)/.venv/bin/python" -m streamlit run demo_app/app.py

demo-capturas:
	env -u PYTHONPATH python3 scripts/capturar_demo.py

hitl-app:
	env -u PYTHONPATH "$(CURDIR)/.venv/bin/python" -m streamlit run review_app/app.py

hitl:
	$(PY) -m experiments.analizar_revision

verify-example:
	mkdir -p docs/ejemplo_salida
	cd examples/ejemplo_reclamo_00123 && UAFEG_ENCODE_VERSION=3 $(PY) -m uafeg.cli verify --relato relato.txt --foto foto.jpg \
	  --meta meta.json --salida ../../docs/ejemplo_salida/reporte_ejemplo_00123.html --sin-trufor \
	  | tee ../../docs/ejemplo_salida/salida_ejemplo_00123.json

latencia:
	UAFEG_ENCODE_VERSION=3 $(PY) -m experiments.v2_latencia

# Análisis post hoc (CPU, secuencial). Cada lectura del test final queda en results/test_access_log.json.
posthoc:
	UAFEG_ENCODE_VERSION=3 UAFEG_NBOOT=1000 UAFEG_UNSEAL_TEST_FINAL="diagnóstico post hoc: late fusion (no elige nada)" \
	  $(PY) -m experiments.v2_diag_lf
	UAFEG_ENCODE_VERSION=3 UAFEG_NBOOT=1000 UAFEG_UNSEAL_TEST_FINAL="diagnóstico post hoc: resultados completos (no elige nada)" \
	  $(PY) -m experiments.v2_completo
	UAFEG_ENCODE_VERSION=3 UAFEG_NBOOT=1000 UAFEG_V2_SEEDS=0 \
	  UAFEG_V2_SYSTEMS=UAFEG_v2,UAFEG_sin_gate,DS_v2,A_gate_fijo,A_sin_monotonia,A_sin_forense_v2,A_sin_grafo \
	  $(PY) -m experiments.v2_report dev
	UAFEG_ENCODE_VERSION=3 UAFEG_UNSEAL_TEST_FINAL="diagnóstico post hoc: oracle v2 (no elige nada)" \
	  $(PY) -m experiments.v2_oracle
