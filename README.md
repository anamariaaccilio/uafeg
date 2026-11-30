# UAFEG: grafo de evidencia con gate de confiabilidad para verificar reclamos vehiculares

Repositorio de modelos de la tesis de Ana María Accilio Villanueva (UTEC, 2026). UAFEG recibe un reclamo de seguro vehicular, formado por el relato del asegurado y una foto del vehículo. Lo convierte en un grafo de evidencia y responde **Respaldado**, **Sospechoso** o **Evidencia insuficiente**. Junto con la respuesta entrega una incertidumbre U y un reporte HTML que explica qué evidencia pesó. Si U es alta, deriva el caso a un analista.

Los datos, los contratos de datos, los especialistas y las métricas están en el repositorio hermano [vehicle-claim-verification-baselines](../vehicle-claim-verification-baselines/README.md). Las fotos son reales; los relatos y las manipulaciones se generan por programa con etiqueta conocida. **Sospechoso no significa fraude**: significa que el caso merece revisión humana.

## Qué hace

![Arquitectura](presentacion/final/diagramas/dia_02_arquitectura.png)

1. Cuatro especialistas leen el reclamo: un NLI ajustado (xlm-roberta-large) que extrae afirmaciones del relato, un detector de daño YOLO11l-seg, dos forenses (TruFor y un detector ligero de inpainting) y un medidor de calidad de la foto.
2. Cada pieza de evidencia es un nodo del grafo. Las aristas dicen si una observación apoya, contradice o no cubre una afirmación.
3. Un gate aprendido y monótono da a cada pieza un peso g según su confianza, la calidad de la foto, la confiabilidad del especialista y su incertidumbre.
4. Una cabeza de gradient boosting combina la rama con gate, los rasgos sin gate y los rasgos del grafo. La salida se calibra en validación y la abstención se fija con Learn then Test (α = 0.10).

Otros diagramas: [problema](presentacion/final/diagramas/dia_01_problema.png), [EvidencePacket](presentacion/final/diagramas/dia_03_evidence_packet.png), [taxonomía del grafo](presentacion/final/diagramas/dia_04_taxonomia.png), [diseño experimental](presentacion/final/diagramas/dia_05_diseno_experimental.png), [revisión humana](presentacion/final/diagramas/dia_06_flujo_hitl.png) y [despliegue](presentacion/final/diagramas/dia_07_despliegue.png). La presentación completa, con diapositivas, tablas y animaciones, está en [`presentacion/final/`](presentacion/final/LEEME.md).

## Resultados finales

Test final externo con 349 fotos de CarDD y 4 461 reclamos, sellado y nunca usado para elegir nada. Todas las cifras, con su archivo y campo de origen, están en [`docs/RESULTADOS_FINALES.md`](docs/RESULTADOS_FINALES.md).

| Sistema | PR-AUC Sospechoso [IC 95 %] | ECE | Falsas acusaciones en legítimos | Cobertura con abstención |
|---|---|---|---|---|
| **UAFEG** | **0.873** [0.865, 0.881] | 0.037 | 0.218 | 0.606 |
| UAFEG sin gate | 0.871 [0.864, 0.879] | 0.043 | 0.220 | 0.587 |
| late fusion corregida | 0.866 [0.859, 0.873] | 0.035 | 0.251 | 0.708 |
| DeepSets | 0.835 [0.826, 0.843] | 0.049 | 0.082 | 0.773 |
| late fusion | 0.669 [0.661, 0.679] | 0.131 | 0.456 | 0.786 |
| solo forense | 0.743 [0.729, 0.757] | 0.043 | 0.585 | 0 |
| reglas fijas | 0.558 [0.553, 0.563] | 0.021 | 0.913 | 0 |

Fuente `results/final/resultados_completos.json` (ensemble de 3 semillas). Late fusion corregida es late fusion con sus entradas recortadas al rango de train, una corrección aplicada después de la evaluación confirmatoria que no reentrena nada. Las hipótesis se registraron antes de abrir el test y se evaluaron una vez con una semilla (`results/final/evaluacion_final.json`, Holm con α = 0.05):

- **H1** se cumple. UAFEG no es inferior a late fusion en PR-AUC, y es superior.
- **H2** se cumple. UAFEG acusa menos a los reclamos legítimos.
- **H3** no se cumple. U no detecta la edición nunca vista mejor que late fusion.
- **H4** no se cumple. El riesgo en lo decidido queda bajo 0.10, pero la cobertura no llega a 0.80.
- **H5** se cumple. El forense combinado mejora a TruFor en inpainting.

UAFEG logra el mejor PR-AUC de Sospechoso, buena calibración y menos falsas acusaciones que late fusion. La ventaja en H1 es mucho menor frente a late fusion corregida: late fusion tenía un error de estandarización que lo rompe en el test final ([diagnóstico](docs/diagnostico_late_fusion.md)). UAFEG no tiene ese problema porque su cabeza de boosting no usa columnas que en train son constantes. Con la abstención fijada en validación, UAFEG y UAFEG sin gate son los únicos que mantienen el riesgo en lo decidido bajo 0.10 en el test final (0.080 y 0.072); late fusion corregida llega a 0.122 y DeepSets a 0.163. Sus límites están en la foto de otro vehículo, el inpainting y la edición nunca vista. Detalles en la [model card](docs/model_card.md).

## Cómo instalar

```bash
# desde la carpeta que contiene los dos repositorios
python3.11 -m venv vehicle-claim-verification-baselines/.venv
ln -s ../vehicle-claim-verification-baselines/.venv uafeg/.venv     # un solo entorno para los dos
vehicle-claim-verification-baselines/.venv/bin/python -m pip install -r uafeg/requirements-lock.txt   # o: conda env create -f uafeg/environment.yml
vehicle-claim-verification-baselines/.venv/bin/python -m pip install -e vehicle-claim-verification-baselines -e uafeg --no-deps
```

Los pesos de los especialistas, los EvidencePackets y los modelos entrenados no están en git (`artifacts/`). Se generan con los kernels de Kaggle de `../vehicle-claim-verification-baselines/scripts/kaggle/` y con `scripts/pipeline_final.sh`. Cada archivo se verifica por SHA-256 contra `configs/uafeg_congelado.yaml` y los locks del benchmark.

## Cómo reproducir

```bash
cd uafeg
make reproduce     # tablas, informe, model card y diagnóstico, desde results/final/
make figuras       # diapositivas, diagramas, tablas y animaciones de presentacion/final/
make test          # tests de los dos repositorios
make diagnosticos  # recalcula los resultados completos y los diagnósticos (cada lectura del test final queda en results/test_access_log.json)
make latencia      # tiempo y memoria por reclamo de la CLI
```

`make reproduce` no reentrena ni vuelve a abrir el test final; primero verifica los locks del benchmark y del test final. El entrenamiento completo está en `scripts/pipeline_final.sh` y `experiments/entrenamiento.py`. El test final está sellado: solo se lee con `UAFEG_UNSEAL_TEST_FINAL=<motivo>` y cada lectura se registra.

## Cómo usar la CLI y la demo

```bash
cd examples/ejemplo_reclamo_00123
uafeg verify --relato relato.txt --foto foto.jpg --meta meta.json --salida reporte.html   # agregue --sin-trufor en CPU
cd ../.. && make demo        # demo web local en http://localhost:8501
```

La salida del ejemplo está en [`docs/ejemplo_salida/`](docs/ejemplo_salida/) y las capturas de la demo en [`docs/demo/`](docs/demo/). El tiempo por reclamo en CPU, con TruFor y sin él, está en `results/final/latencia.json`.

## Cómo hacer la revisión humana

La evaluación con usuarios reales queda como trabajo futuro. Todo está listo para hacerla:

1. Cada revisor lee [`review/INSTRUCCIONES_REVISORES.md`](review/INSTRUCCIONES_REVISORES.md) (60 a 90 minutos).
2. `make hitl-app` abre la herramienta con los 60 casos del test final. El revisor marca su etiqueta y su confianza antes de ver la decisión de UAFEG. Sus respuestas quedan en `review/respuestas/<revisor>.csv` (fuera de git) y puede retomar donde se quedó.
3. `make hitl` calcula el acuerdo con la verdad y con UAFEG, el kappa de Cohen entre revisores, la utilidad de la explicación y el tiempo por caso. Escribe `results/final/revision_humana.json`, una tabla LaTeX, una figura y la sección "Revisión humana" de `RESULTADOS_FINALES.md`. Sin respuestas, deja la sección como pendiente.

Las imágenes del paquete (`review/paquete/img/`) vienen de CarDD y conservan su licencia CC BY-NC 4.0 (sección «Licencias»); se regeneran con `python -m experiments.paquete_revision`.

## Organización

- `src/uafeg/v2/`: grafo, codificación, modelo con gate, calibración y abstención. `src/uafeg/cli.py`: CLI y reporte HTML.
- `experiments/`: datos (`datos`), entrenamiento (`entrenamiento`), congelado (`congelar`), evaluación confirmatoria (`evaluacion`, `metricas`), resultados completos y diagnósticos (`resultados_completos`, `diagnostico_late_fusion`, `oraculo`, `figuras_datos`), latencia, tablas, informe y revisión humana (`analizar_revision`, `paquete_revision`). `experiments/presentacion/`: figuras, diagramas, tablas y animaciones.
- `demo_app/`, `review_app/`: demo web y herramienta de revisión (Streamlit).
- `configs/uafeg_congelado.yaml`: modelo congelado (su SHA-256 está en `results/final/preregistro.json`). La ruta local del NLI que aparece en ese archivo se conserva porque el archivo forma parte del registro previo con hash; la versión registrada es la del commit `00d6a94`.
- `results/final/`: JSON de resultados y tablas LaTeX. `results/test_access_log.json`: cada lectura de un test.
- `docs/`: hipótesis registradas (`hipotesis_finales.md`), auditoría del dataset, model card, data card, diagnóstico de late fusion, estado del arte e informe (`RESULTADOS_FINALES.md`).
- `presentacion/final/`: guion de la presentación (`LEEME.md`), diapositivas, gráficos, diagramas, tablas y animaciones.

## Licencias

- Código: licencia MIT (`LICENSE`), © 2026 Ana María Accilio Villanueva.
- Datos: conservan su licencia original y no quedan cubiertos por la licencia MIT.
  - Humans in the Loop, *Car Parts and Car Damages* (CC0 1.0): fotos de train y validación (https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/).
  - CarDD (CC BY-NC 4.0, solo uso no comercial y con atribución): fotos del test final. Cita: Wang, X., Li, W. y Wu, Z. (2023). CarDD: A New Dataset for Vision-Based Car Damage Detection. *IEEE Transactions on Intelligent Transportation Systems*, 24(7). https://doi.org/10.1109/TITS.2023.3258480
- Imágenes de CarDD en git: el repositorio y su historial contienen 116 imágenes del paquete de revisión (`review/paquete/img/`: 58 fotos de casos del test final y sus 58 versiones con máscaras), derivadas de CarDD. Se distribuyen bajo CC BY-NC 4.0, solo para uso no comercial y con la atribución de arriba.
- Modelos de terceros: Ultralytics YOLO11 (AGPL-3.0), TruFor (licencia de investigación no comercial de GRIP-UNINA), xlm-roberta-large-xnli (MIT) y Qwen2.5-VL-7B-Instruct (Apache-2.0, solo en la auditoría automática).

## Cómo citar

Accilio Villanueva, A. M. (2026). *Grafos de evidencia multimodal conscientes de incertidumbre para la verificación robusta de reclamos de seguros vehiculares*. Tesis de bachiller, Universidad de Ingeniería y Tecnología (UTEC), Lima. Asesora: Ariana Villegas Suárez.

```bibtex
@thesis{accilio2026uafeg,
  author      = {Accilio Villanueva, Ana María},
  title       = {Grafos de evidencia multimodal conscientes de incertidumbre para la verificación robusta de reclamos de seguros vehiculares},
  type        = {Tesis de bachiller},
  institution = {Universidad de Ingeniería y Tecnología (UTEC)},
  address     = {Lima},
  year        = {2026},
  note        = {Asesora: Ariana Villegas Suárez}
}
```

Referencias principales: CarDD (Wang, Li y Wu, IEEE T-ITS 2023), TruFor (Guillaro et al., CVPR 2023), Learn then Test (Angelopoulos et al., 2021), DeepSets (Zaheer et al., NeurIPS 2017), Ultralytics YOLO11 y XLM-R (Conneau et al., ACL 2020). Bibliografía completa en `docs/referencias.bib`.
