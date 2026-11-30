# UAFEG: objetivos del sistema final. Ejecutar desde uafeg/.
#   make reproduce       tablas (results/final/latex/ y presentacion/final/tablas/), RESULTADOS_FINALES.md, model card y
#                        diagnóstico de late fusion desde results/final/, sin reentrenar ni abrir el test final; verifica
#                        antes los locks del benchmark y del test final
#   make figuras         diapositivas, gráficos, diagramas, tablas y animaciones de presentacion/final/
#   make test            tests de ambos repositorios
#   make demo            demo web local (Streamlit)
#   make demo-capturas   prueba la demo de punta a punta con el ejemplo 00123 y guarda 3 capturas en docs/demo/
#   make verify-example  ejecuta la CLI con examples/ejemplo_reclamo_00123
#   make hitl-app        herramienta de revisión humana (Streamlit)
#   make hitl            analiza las respuestas de review/respuestas/ (o deja la revisión como pendiente)
#   make latencia        mide tiempo y memoria por reclamo de la CLI (results/final/latencia.json)
#   make diagnosticos    recalcula los resultados completos, el diagnóstico de late fusion, la percepción perfecta y
#                        los datos de las figuras; cada lectura del test final queda en results/test_access_log.json
SHELL := /bin/bash
A := ../vehicle-claim-verification-baselines
PY := env -u PYTHONPATH OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 UAFEG_ENCODE_VERSION=3 "$(CURDIR)/.venv/bin/python"

.PHONY: reproduce figuras test demo demo-capturas verify-example hitl-app hitl latencia diagnosticos

reproduce:
	$(PY) scripts/pin_benchmark.py --check
	cd $(A) && $(PY) scripts/build_test_final_externo.py check
	$(PY) -m experiments.reproducir

figuras:
	$(PY) -m experiments.presentacion.diapositivas
	$(PY) -m experiments.presentacion.diagramas
	$(PY) -m experiments.presentacion.tablas
	$(PY) -m experiments.presentacion.animaciones

test:
	$(PY) -m pytest -q
	cd $(A) && $(PY) -m pytest -q -p no:cacheprovider

demo:
	env -u PYTHONPATH UAFEG_ENCODE_VERSION=3 "$(CURDIR)/.venv/bin/python" -m streamlit run demo_app/app.py

demo-capturas:
	env -u PYTHONPATH python3 scripts/capturar_demo.py

verify-example:
	mkdir -p docs/ejemplo_salida
	cd examples/ejemplo_reclamo_00123 && $(PY) -m uafeg.cli verify --relato relato.txt --foto foto.jpg \
	  --meta meta.json --salida ../../docs/ejemplo_salida/reporte_ejemplo_00123.html --sin-trufor \
	  | tee ../../docs/ejemplo_salida/salida_ejemplo_00123.json

hitl-app:
	env -u PYTHONPATH "$(CURDIR)/.venv/bin/python" -m streamlit run review_app/app.py

hitl:
	$(PY) -m experiments.analizar_revision

latencia:
	$(PY) -m experiments.latencia

# CPU, secuencial. No eligen nada; cada lectura del test final queda registrada.
diagnosticos:
	UAFEG_NBOOT=1000 UAFEG_UNSEAL_TEST_FINAL="diagnóstico de late fusion (no elige nada)" $(PY) -m experiments.diagnostico_late_fusion
	UAFEG_NBOOT=1000 UAFEG_UNSEAL_TEST_FINAL="resultados completos (no elige nada)" $(PY) -m experiments.resultados_completos
	UAFEG_UNSEAL_TEST_FINAL="percepción perfecta (no elige nada)" $(PY) -m experiments.oraculo
	UAFEG_UNSEAL_TEST_FINAL="datos para figuras (no elige nada)" $(PY) -m experiments.figuras_datos
