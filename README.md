# UAFEG: grafo de evidencia con gate de confiabilidad para verificar reclamos vehiculares

Repositorio de modelos de la tesis de Ana María Accilio Villanueva (UTEC, 2026). UAFEG recibe un reclamo de seguro vehicular, formado por el relato del asegurado y una foto del vehículo. Lo convierte en un grafo de evidencia y responde **Respaldado**, **Sospechoso** o **Evidencia insuficiente**. Junto con la respuesta entrega una incertidumbre U y un reporte HTML que explica qué evidencia pesó. Si U es alta, deriva el caso a un analista.

Los datos, los contratos de datos, los especialistas y las métricas están en el repositorio hermano [vehicle-claim-verification-baselines](../vehicle-claim-verification-baselines/README.md). Las fotos son reales; los relatos y las manipulaciones se generan por programa con etiqueta conocida. **Sospechoso no significa fraude**: significa que el caso merece revisión humana.

## Qué hace

![Arquitectura](docs/diagramas/arquitectura.png)

1. Cuatro especialistas leen el reclamo: un NLI ajustado (xlm-roberta-large) que extrae afirmaciones del relato, un detector de daño YOLO11l-seg, dos forenses (TruFor y un detector ligero de inpainting) y un medidor de calidad de la foto.
2. Cada pieza de evidencia es un nodo del grafo. Las aristas dicen si una observación apoya, contradice o no cubre una afirmación.
3. Un gate aprendido y monótono da a cada pieza un peso g según su confianza, la calidad de la foto, la confiabilidad del especialista y su incertidumbre.
4. Una cabeza de gradient boosting combina la rama con gate, los rasgos sin gate y los rasgos del grafo. La salida se calibra en validación y la abstención se fija con Learn then Test (α = 0.10).

Otros diagramas: [secuencia de un reclamo](docs/diagramas/secuencia_reclamo.png), [despliegue](docs/diagramas/despliegue.png) y [flujo human-in-the-loop](docs/diagramas/flujo_hitl.png).

## Resultados finales

Test final externo con 349 fotos de CarDD y 4 461 reclamos, nunca usado para elegir nada. Todas las cifras, con su archivo y campo de origen, están en [`docs/PARA_INFORME_V2.md`](docs/PARA_INFORME_V2.md).

| Sistema | PR-AUC Sospechoso [IC 95 %] | ECE | Falsas acusaciones en legítimos | Cobertura con abstención |
|---|---|---|---|---|
| **UAFEG** | **0.873** [0.865, 0.881] | 0.037 | 0.218 | 0.606 |
| UAFEG sin gate | 0.871 [0.864, 0.879] | 0.043 | 0.220 | 0.587 |
| late fusion corregida (post hoc) | 0.866 [0.859, 0.873] | 0.035 | 0.251 | 0.708 |
| DeepSets | 0.835 [0.826, 0.843] | 0.049 | 0.082 | 0.773 |
| late fusion preregistrada | 0.669 [0.661, 0.679] | 0.131 | 0.456 | 0.786 |
| solo forense | 0.743 [0.729, 0.757] | 0.043 | 0.585 | 0 |
| reglas fijas | 0.558 [0.553, 0.563] | 0.021 | 0.913 | 0 |

Fuente `results/v2/resultados_completos.json` (análisis post hoc, ensemble de 3 semillas). Hipótesis preregistradas, evaluadas una vez con una semilla (`results/v2/evaluacion_final.json`, Holm con α = 0.05):

- **H1** aceptada. UAFEG no es inferior a late fusion en PR-AUC, y es superior.
- **H2** aceptada. UAFEG acusa menos a los reclamos legítimos.
- **H3** rechazada. U no detecta la manipulación no vista mejor que late fusion.
- **H4** rechazada. El riesgo en lo aceptado queda bajo 0.10, pero la cobertura no llega a 0.80.
- **H5** aceptada. El forense combinado mejora a TruFor en inpainting.

UAFEG logra el mejor PR-AUC de Sospechoso, buena calibración y menos falsas acusaciones que late fusion. La ventaja en H1 es mucho menor frente a un late fusion corregido: el late fusion preregistrado tenía un error de estandarización que lo rompe en el test final ([diagnóstico](docs/diagnostico_late_fusion.md)). UAFEG no tiene ese problema porque su cabeza de boosting no usa columnas que en train son constantes. Con la abstención fijada en validación, UAFEG y UAFEG sin gate son los únicos que mantienen el riesgo en lo aceptado bajo 0.10 en el test final (0.080 y 0.072); late fusion corregida llega a 0.122 y DeepSets a 0.163. Sus límites están en la foto de otro vehículo (C2), el inpainting (C4) y la manipulación no vista (C10). Detalles en la [model card](docs/model_card.md).

## Cómo instalar

```bash
# desde la carpeta que contiene los dos repositorios
python3.11 -m venv vehicle-claim-verification-baselines/.venv
ln -s ../vehicle-claim-verification-baselines/.venv uafeg/.venv     # un solo entorno para los dos
vehicle-claim-verification-baselines/.venv/bin/python -m pip install -r uafeg/requirements-lock.txt   # o: conda env create -f uafeg/environment.yml
vehicle-claim-verification-baselines/.venv/bin/python -m pip install -e vehicle-claim-verification-baselines -e uafeg --no-deps
```

Los pesos de los especialistas, los EvidencePackets y los modelos entrenados no están en git (`artifacts/`). Se generan con los kernels de Kaggle de `../vehicle-claim-verification-baselines/scripts/kaggle/` y con `scripts/v2_final_pipeline.sh`. Cada archivo se verifica por SHA-256 contra `configs/uafeg_v2_frozen.yaml` y los locks del benchmark.

## Cómo reproducir

```bash
cd uafeg
make reproduce   # tablas LaTeX (results/v2/latex/), informe, model card y diagnóstico, desde results/
make figuras     # figuras (presentacion/figuras_v2/) y diagramas (docs/diagramas/)
make test        # tests de los dos repositorios
make posthoc     # recalcula los análisis post hoc (cada lectura del test final queda en results/test_access_log.json)
make latencia    # tiempo y memoria por reclamo de la CLI
```

`make reproduce` no reentrena ni vuelve a abrir el test final; primero verifica los locks del benchmark y del test final. El entrenamiento completo de la versión final está en `scripts/v2_final_pipeline.sh` y `experiments/v2_train.py`. El test final está sellado: solo se lee con `UAFEG_UNSEAL_TEST_FINAL=<motivo>` y cada lectura se registra.

## Cómo usar la CLI y la demo

```bash
cd examples/ejemplo_reclamo_00123
uafeg verify --relato relato.txt --foto foto.jpg --meta meta.json --salida reporte.html   # agregue --sin-trufor en CPU
cd ../.. && make demo        # demo web local en http://localhost:8501
```

La salida del ejemplo está en [`docs/ejemplo_salida/`](docs/ejemplo_salida/) y las capturas de la demo en [`docs/demo/`](docs/demo/). El tiempo por reclamo en CPU, con TruFor y sin él, está en `results/v2/latencia.json`.

## Cómo hacer la revisión humana

La revisión con personas queda como trabajo futuro y esta versión no reporta resultados de ella. Todo está listo para hacerla:

1. Cada revisor lee [`review/v2/INSTRUCCIONES_REVISORES.md`](review/v2/INSTRUCCIONES_REVISORES.md) (60 a 90 minutos).
2. `make hitl-app` abre la herramienta con los 60 casos del test final. El revisor marca su etiqueta y su confianza antes de ver la decisión de UAFEG. Sus respuestas quedan en `review/v2/respuestas/<revisor>.csv` (fuera de git) y puede retomar donde se quedó.
3. `make hitl` calcula el acuerdo con la verdad y con UAFEG, el kappa de Cohen entre revisores, la utilidad de la explicación y el tiempo por caso. Escribe `results/v2/revision_humana.json`, una tabla LaTeX, una figura y la sección "Revisión humana" de `PARA_INFORME_V2.md`. Sin respuestas, escribe "pendiente de revisión humana".

Las imágenes del paquete (`review/v2/paquete/img/`, CarDD con licencia CC BY-NC) no se versionan; se regeneran con `python -m experiments.v2_review_package`.

## Organización

- `src/uafeg/v2/`: grafo, codificación, modelo con gate, calibración y abstención de la versión final. `src/uafeg/cli.py`: CLI y reporte HTML.
- `experiments/v2_*.py`: entrenamiento (`v2_train`), congelado (`v2_freeze`), evaluación confirmatoria (`v2_report`), análisis post hoc (`v2_completo`, `v2_diag_lf`, `v2_oracle`), latencia, figuras, diagramas e informe. `experiments/analizar_revision.py`: análisis de la revisión humana.
- `demo_app/`, `review_app/`: demo web y herramienta de revisión (Streamlit).
- `configs/uafeg_v2_frozen.yaml`: modelo congelado (su SHA-256 está en `results/v2/preregistro.json`).
- `results/v2/`: JSON de resultados, tablas LaTeX y rondas de mejora. `results/test_access_log.json`: cada lectura de un test.
- `docs/`: decisiones (`decisiones_v2.md`), auditoría, model card, data card, diagramas, diagnóstico de late fusion e informe.
- **Versión preliminar (v1).** `experiments/thesis_*.py`, `results/evaluation.json` y `results/final/`. Su pipeline se reproduce con `make all`, y sus resultados están en `../PARA_INFORME.md`.

## Licencias

- Código: los repositorios todavía no declaran una licencia; elegirla le corresponde a la autora.
- Datos: Humans in the Loop *Car Parts and Car Damages* (CC0) y CarDD (CC BY-NC 4.0, solo uso no comercial).
- Modelos de terceros: Ultralytics YOLO11 (AGPL-3.0), TruFor (licencia de investigación no comercial de GRIP-UNINA), xlm-roberta-large-xnli (MIT) y Qwen2.5-VL-7B-Instruct (Apache-2.0, solo en la auditoría automática).

## Cómo citar

```bibtex
@misc{accilio2026uafeg,
  author       = {Accilio Villanueva, Ana María},
  title        = {{UAFEG}: Uncertainty-Aware Forensic Evidence Graph para la verificación de reclamos vehiculares},
  howpublished = {Tesis, Universidad de Ingeniería y Tecnología (UTEC)},
  year         = {2026},
  note         = {Título y tipo de tesis por confirmar con la versión depositada}
}
```

Referencias principales: CarDD (Wang, Li y Wu, IEEE T-ITS 2023), TruFor (Guillaro et al., CVPR 2023), Learn then Test (Angelopoulos et al., 2021), DeepSets (Zaheer et al., NeurIPS 2017), Ultralytics YOLO11 y XLM-R (Conneau et al., ACL 2020). Bibliografía completa en `docs/referencias.bib`.
