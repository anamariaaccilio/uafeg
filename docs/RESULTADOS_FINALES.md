# Resultados finales de UAFEG

Todas las cifras salen de los JSON de `uafeg/results/final/` y cada tabla indica su archivo y su campo. `make reproduce` regenera este archivo. El test final externo (349 fotos de CarDD y 4 461 reclamos) se abrió para la evaluación confirmatoria de la sección 4; cada lectura posterior es un diagnóstico que no eligió nada y queda registrada en `uafeg/results/test_access_log.json`. Las figuras están en `uafeg/presentacion/final/`.

## 1. Datos

- **Train y validación.** Benchmark propio con fotos de Humans in the Loop (CC0): 6 428 reclamos de 568 fotos fuente en train y 1 232 reclamos de 108 fotos fuente en validación, sin fotos fuente repetidas entre particiones (`vehicle-claim-verification-baselines/artifacts/packets/v2/`, archivos `train.jsonl` y `validation.jsonl`).
- **Test final externo.** 349 fotos del split de test de CarDD (Wang et al., 2023) y 4 461 reclamos con relatos de plantillas nuevas, sellado con hash (`benchmark_v2_test.lock.json`). Se abrió para la evaluación confirmatoria y cada lectura posterior queda registrada en `results/test_access_log.json`.
- **Condiciones.** Cada foto fuente genera reclamos en 11 condiciones: original, relato que contradice la foto, foto de otro vehículo, copiar y pegar, inpainting, edición combinada, sin relato, sin foto, control benigno (compresión, redimensión o recorte), foto borrosa y una edición nunca vista en train (inversión de color local).
- **Auditoría automática** (`docs/auditoria_dataset.md`). No cuenta como revisión humana. Encontró 2 pares del mismo vehículo entre validación y train, que se sacaron de validación; un atajo de contenedor que ningún sistema lee y que el test final cierra por construcción; una tasa estimada de anotaciones faltantes de 0.37 %, y relatos muy plantillados.

## 2. Especialistas

Fuente `results/final/especialistas.json`. Una corrida por especialista.

| Especialista | Modelo | Métrica | Valor | Campo |
|---|---|---|---|---|
| Detector de daño | YOLO11l-seg, 640 px, con aumentos | mAP50 de máscara, validación | 0.153 | `visual.validacion.mask_map50` |
| Detector de daño | | mAP50 de caja, validación | 0.178 | `visual.validacion.box_map50` |
| NLI del relato | XLM-R ajustado en train | tipo de daño exacto, relatos con frases nuevas (n = 198) | 1.000 | `narrativo.tipo_exacto` |
| NLI del relato | | familia de daño | 1.000 | `narrativo.familia` |
| NLI del relato | | polaridad | 1.000 | `narrativo.polaridad` |
| TruFor | pesos públicos | AUROC de edición local, validación | 0.711 | `forense.trufor_auroc_edicion_local_validacion` |
| Detector de inpainting | boosting sobre ruido local | AUROC de inpainting de regiones frente al original, validación | 0.812 | `forense.inpainting_validacion.val_auroc.CAJA` |

El detector de daño se eligió entre cuatro YOLO11 (m y l, 640 y 1024 px) por mAP50 de máscara en validación; sus curvas de entrenamiento salen de los logs de Kaggle (`presentacion/final/diapositivas/res_10_entrenamiento`). Su mAP50 sigue siendo bajo. El NLI acierta todo en relatos con frases nuevas, pero esos relatos comparten el vocabulario de daños de train, así que ese 1.000 sobreestima lo que haría con relatos reales.

## 3. Resultados en el test final

Ensemble de 3 semillas por sistema entrenado (1 en reglas fijas), calibrado en validación. IC 95 % por bootstrap agrupado por foto fuente (1 000 réplicas). Falsas acusaciones es la tasa de reclamos legítimos (original y control benigno) marcados como Sospechoso con el umbral de igual recall fijado en validación. Cobertura es la fracción de reclamos que el sistema decide con la abstención Learn then Test. Fuente `results/final/resultados_completos.json`, campos `sistemas.<sistema>.ic95_final.<métrica>` y `sistemas.<sistema>.por_semilla`.

| Sistema | PR-AUC Sospechoso | Media ± desv. entre semillas | Macro-F1 | Brier | NLL | ECE | AURC | Falsas acusaciones | Cobertura |
|---|---|---|---|---|---|---|---|---|---|
| UAFEG | 0.873 [0.865, 0.881] | 0.869 ± 0.002 (n = 3) | 0.654 [0.641, 0.669] | 0.266 | 0.394 | 0.037 | 0.068 | 0.218 [0.188, 0.247] | 0.606 |
| UAFEG sin gate | 0.871 [0.864, 0.879] | 0.872 ± 0.004 (n = 3) | 0.650 [0.637, 0.664] | 0.267 | 0.399 | 0.043 | 0.068 | 0.220 [0.190, 0.251] | 0.587 |
| late fusion | 0.669 [0.661, 0.679] | 0.650 ± 0.017 (n = 3) | 0.638 [0.624, 0.655] | 0.417 | 2.695 | 0.131 | 0.179 | 0.456 [0.412, 0.495] | 0.786 |
| late fusion corregida | 0.866 [0.859, 0.873] | 0.864 ± 0.002 (n = 3) | 0.667 [0.654, 0.682] | 0.278 | 0.484 | 0.035 | 0.073 | 0.251 [0.219, 0.281] | 0.708 |
| DeepSets | 0.835 [0.826, 0.843] | 0.834 ± 0.001 (n = 3) | 0.701 [0.688, 0.712] | 0.289 | 0.422 | 0.049 | 0.081 | 0.082 [0.065, 0.102] | 0.773 |
| solo texto | 0.513 [0.503, 0.526] | 0.514 ± 0.001 (n = 3) | 0.505 [0.494, 0.514] | 0.617 | 4.055 | 0.144 | 0.424 | 0.512 [0.462, 0.564] | 0.430 |
| solo imagen | 0.515 [0.505, 0.529] | 0.514 ± 0.005 (n = 3) | 0.513 [0.500, 0.525] | 0.531 | 0.967 | 0.075 | 0.291 | 0.332 [0.295, 0.370] | 0.000 |
| solo forense | 0.743 [0.729, 0.757] | 0.741 ± 0.007 (n = 3) | 0.630 [0.619, 0.642] | 0.443 | 0.733 | 0.043 | 0.172 | 0.585 [0.544, 0.621] | 0.000 |
| reglas fijas | 0.558 [0.553, 0.563] | 0.558 ± 0.000 (n = 1) | 0.606 [0.594, 0.619] | 0.386 | 0.607 | 0.021 | 0.189 | 0.913 [0.886, 0.937] | 0.000 |

UAFEG logra el mayor PR-AUC de Sospechoso (0.873) con un ECE de 0.037. Late fusion corregida queda cerca (0.866) y sus intervalos se solapan, así que frente a una fusión tardía bien construida la ventaja en detección es pequeña. La distancia con late fusion (0.669) viene sobre todo del error de entradas de la sección 9. DeepSets acusa a menos legítimos (0.082), pero casi no detecta la foto de otro vehículo ni el inpainting (sección 5).

Late fusion corregida es late fusion con sus entradas recortadas al rango visto en train. La corrección se aplicó después de la evaluación confirmatoria, no reentrena nada y no cambia ningún veredicto (sección 9).

## 4. Hipótesis H1 a H5

Evaluación confirmatoria única en el test final, con una semilla por sistema y las hipótesis registradas antes de abrirlo (`docs/hipotesis_finales.md`, hash en `results/final/preregistro.json`). Holm sobre H1 a H5 con α = 0.05 y p unilaterales por bootstrap agrupado (1 000 réplicas). Fuente `results/final/evaluacion_final.json`, campo `hipotesis.H<k>`.

| | Contraste | Diferencia | IC 95 % | p de Holm | Veredicto |
|---|---|---|---|---|---|
| H1 | PR-AUC de Sospechoso, UAFEG menos late fusion (no inferioridad con margen 0.01) | +0.2046 | [+0.1920, +0.2152] | < 0.001 | se cumple |
| H2 | Falsas acusaciones, late fusion menos UAFEG | +0.2466 | [+0.1899, +0.2973] | < 0.001 | se cumple |
| H3 | AUROC de U para la edición nunca vista, UAFEG menos late fusion | -0.0004 | [-0.0206, +0.0224] | 0.968 | no se cumple |
| H4 | Learn then Test: riesgo ≤ 0.10 con cobertura ≥ 0.80 | riesgo 0.070, cobertura 0.587 | riesgo [0.059, 0.081], cobertura [0.575, 0.599] | 1.000 | no se cumple |
| H5 | AUROC de inpainting frente al original, forense combinado menos TruFor | +0.0165 | [+0.0093, +0.0248] | < 0.001 | se cumple |

H1 y H2 se cumplen. H3 no se cumple: la incertidumbre de UAFEG no separa la edición nunca vista mejor que la de late fusion (AUROC 0.585 frente a 0.586). H4 no se cumple: el riesgo queda bajo 0.10, pero la cobertura no llega a 0.80. H5 se cumple con una mejora pequeña (AUROC 0.823 frente a 0.806).

**Alcance de H1 y H2.** Frente a late fusion corregida, la diferencia de PR-AUC es +0.007 y la de falsas acusaciones +0.033 (ensembles de 3 semillas, `resultados_completos.json`). Los veredictos no cambian, pero la ventaja de UAFEG en detección viene sobre todo de que tolera entradas que no vio en train sin ninguna corrección. Donde sigue adelante es en mantener el riesgo de la abstención bajo control (sección 7).

## 5. Acierto por condición

Acierto de la clase más probable antes de la abstención. Fuente `resultados_completos.json`, campo `sistemas.<sistema>.ensemble_final.por_condicion.<C>.acierto`. La edición nunca vista no tiene etiqueta y se mide con la AUROC de U (sección 7).

| Sistema | original | relato contradice | foto de otro vehículo | copiar y pegar | inpainting | edición combinada | sin relato | sin foto | control benigno | foto borrosa |
|---|---|---|---|---|---|---|---|---|---|---|
| UAFEG | 0.593 | 0.946 | 0.413 | 0.766 | 0.540 | 0.979 | 1.000 | 1.000 | 0.732 | 0.997 |
| UAFEG sin gate | 0.625 | 0.946 | 0.410 | 0.719 | 0.499 | 0.973 | 1.000 | 1.000 | 0.749 | 0.997 |
| late fusion | 0.444 | 0.966 | 0.536 | 0.861 | 0.578 | 0.982 | 0.994 | 1.000 | 0.575 | 0.756 |
| late fusion corregida | 0.628 | 0.960 | 0.390 | 0.775 | 0.367 | 0.979 | 0.991 | 1.000 | 0.788 | 0.997 |
| DeepSets | 0.980 | 0.937 | 0.017 | 0.506 | 0.106 | 0.953 | 1.000 | 1.000 | 0.944 | 1.000 |
| solo texto | 0.748 | 0.937 | 0.252 | 0.257 | 0.255 | 0.935 | 1.000 | 0.000 | 0.748 | 0.000 |
| solo imagen | 0.384 | 0.613 | 0.547 | 0.710 | 0.507 | 0.710 | 0.003 | 1.000 | 0.424 | 0.997 |
| solo forense | 0.347 | 0.653 | 0.673 | 0.905 | 0.768 | 0.905 | 0.000 | 1.000 | 0.533 | 0.994 |
| reglas fijas | 0.083 | 0.960 | 0.963 | 0.926 | 0.868 | 0.962 | 1.000 | 1.000 | 0.076 | 1.000 |

UAFEG acierta casi siempre con relato que contradice, edición combinada, sin relato, sin foto y foto borrosa, y detecta copiar y pegar (0.766) mucho mejor que DeepSets (0.506). Falla en la foto de otro vehículo (0.413), porque no hay una foto de referencia del vehículo, y en inpainting (0.540). El precio es acusar más a los legítimos (original 0.593, control benigno 0.732). Las reglas fijas aciertan en las ediciones porque marcan casi todo como Sospechoso.

## 6. Calibración

ECE, Brier y NLL del ensemble en el test final (`resultados_completos.json`, campo `sistemas.<sistema>.ic95_final`). Los diagramas de fiabilidad salen de `results/final/figuras_datos.json`, campo `fiabilidad`.

| Sistema | ECE | Brier | NLL | Calibrador elegido en validación |
|---|---|---|---|---|
| UAFEG | 0.037 [0.027, 0.047] | 0.266 | 0.394 | dirichlet |
| UAFEG sin gate | 0.043 [0.033, 0.053] | 0.267 | 0.399 | dirichlet |
| late fusion | 0.131 [0.115, 0.153] | 0.417 | 2.695 | vector |
| late fusion corregida | 0.035 [0.028, 0.047] | 0.278 | 0.484 | vector |
| DeepSets | 0.049 [0.043, 0.058] | 0.289 | 0.422 | temperature |
| solo texto | 0.144 [0.124, 0.165] | 0.617 | 4.055 | vector |
| solo imagen | 0.075 [0.062, 0.088] | 0.531 | 0.967 | temperature |
| solo forense | 0.043 [0.032, 0.057] | 0.443 | 0.733 | temperature |
| reglas fijas | 0.021 [0.014, 0.029] | 0.386 | 0.607 | vector |

UAFEG tiene el menor Brier de los nueve sistemas. Late fusion se confía de más (ECE 0.131); la versión corregida queda bien calibrada.

## 7. Abstención e incertidumbre

Fuente `resultados_completos.json`, campos `sistemas.<sistema>.ensemble_final.abstencion_ltt`, `.abstencion_cobertura80` (umbral que deja el 80 % de validación) y `.auroc_U_C10`. Las curvas riesgo-cobertura están en `.curva_riesgo_cobertura`.

| Sistema | Cobertura (Learn then Test) | Riesgo en lo decidido | Cobertura (umbral del 80 %) | Riesgo (umbral del 80 %) | AUROC de U, edición nunca vista |
|---|---|---|---|---|---|
| UAFEG | 0.606 | 0.080 | 0.767 | 0.135 | 0.576 |
| UAFEG sin gate | 0.587 | 0.072 | 0.762 | 0.137 | 0.577 |
| late fusion | 0.786 | 0.219 | 0.847 | 0.231 | 0.587 |
| late fusion corregida | 0.708 | 0.122 | 0.790 | 0.152 | 0.629 |
| DeepSets | 0.773 | 0.163 | 0.863 | 0.189 | 0.641 |
| solo texto | 0.430 | 0.290 | 0.791 | 0.409 | 0.560 |
| solo imagen | 0.000 | 0.000 | 0.860 | 0.430 | 0.596 |
| solo forense | 0.000 | 0.000 | 0.928 | 0.334 | 0.398 |
| reglas fijas | 0.000 | 0.000 | 1.000 | 0.338 | 0.626 |

Solo UAFEG y UAFEG sin gate mantienen el riesgo en lo decidido bajo 0.10 con el umbral fijado en validación. Late fusion, late fusion corregida, DeepSets y solo texto lo superan, porque su incertidumbre de validación no se traslada al cambio de fuente. El control tiene un precio: UAFEG decide el 60.6 % de los reclamos y deriva el resto. Solo imagen, solo forense y reglas fijas no alcanzan el riesgo objetivo en validación y derivan todo.

La incertidumbre U separa poco la edición nunca vista: ningún agregador pasa de 0.65 de AUROC, aunque TruFor por sí solo la separa con 0.945 (sección 10). U refleja la duda entre clases conocidas y no la novedad de la imagen.

## 8. Costo operativo

Matriz de costos declarada antes de abrir el test (`experiments/metricas.py`, `COSTS`), en unidades relativas por reclamo: falsa acusación 5, fraude no detectado 10, derivación 1 y otro error 2. Sensibilidad con 27 matrices (falsa acusación 2, 5 o 10; fraude no detectado 5, 10 o 20; derivación 0.5, 1 o 2). Fuente `resultados_completos.json`, campos `sistemas.<sistema>.ensemble_final.costo_esperado` y `.costo_sensibilidad`.

| Sistema | Costo esperado | Mínimo | Máximo | Matrices en que es el más barato |
|---|---|---|---|---|
| UAFEG | 0.701 | 0.333 | 1.401 | 7 de 27 |
| UAFEG sin gate | 0.688 | 0.330 | 1.375 | 12 de 27 |
| late fusion | 1.241 | 0.586 | 2.442 | 1 de 27 |
| late fusion corregida | 1.032 | 0.506 | 2.060 | 1 de 27 |
| DeepSets | 1.462 | 0.728 | 2.923 | 1 de 27 |
| solo texto | 1.075 | 0.535 | 2.071 | 0 de 27 |
| solo imagen | 1.000 | 0.500 | 2.000 | 5 de 27 |
| solo forense | 1.000 | 0.500 | 2.000 | 0 de 27 |
| reglas fijas | 1.000 | 0.500 | 2.000 | 0 de 27 |

Con la matriz declarada, los más baratos son UAFEG sin gate y UAFEG. Los sistemas que derivan todo cuestan exactamente lo que cuesta derivar, y por eso ganan cuando la derivación es barata.

## 9. Diagnóstico de late fusion

Diagnóstico sobre salidas del test final, registrado en `results/test_access_log.json`. No elige nada y no cambia los veredictos. Detalle en `docs/diagnostico_late_fusion.md`.

**Qué pasó.** Cada modelo de una sola fuente estandariza sus entradas con (x − media de train) / (desviación de train + 1e-6). Tres columnas del relato (polaridad indeterminada, parte y circunstancia) son constantes en train. En el test final, las plantillas nuevas mencionan circunstancias y la columna circunstancia vale 1 en el 23.3 % de los reclamos (`diagnostico_late_fusion.json`, campo `fuera_de_rango_train.B1.circunstancia`). El modelo de solo texto recibe entonces un valor estandarizado del orden de 10⁶. En validación esa columna nunca se activa.

Por eso solo texto pasa de NLL 0.752 en validación a 4.054 en el test final (campo `unimodales.B1`). Late fusion combina las probabilidades de los tres modelos con pesos elegidos en validación (semilla 0: relato 1.00, imagen 0.75, forense 1.00; semilla 1: relato 1.00, imagen 0.75, forense 1.00; semilla 2: relato 1.00, imagen 1.00, forense 1.00; campo `pesos_late_fusion_validacion`). El relato pesa lo máximo en todas las semillas, así que la fusión hereda el error.

**Corrección.** Recortar las entradas al rango visto en train antes de estandarizar (`UAFEG_FLAT_CLIP`, `experiments/entrenamiento.py`). No se reentrena nada. Solo texto vuelve a NLL 0.807 en el test final y queda igual en validación (0.752; campo `unimodales_corregidos.B1`).

| Late fusion | PR-AUC Sospechoso | NLL | ECE | Falsas acusaciones |
|---|---|---|---|---|
| original | 0.669 [0.661, 0.679] | 2.695 | 0.131 | 0.456 |
| corregida | 0.866 [0.859, 0.873] | 0.484 | 0.035 | 0.251 |

Fuente `resultados_completos.json`, campos `sistemas.LF_v2` y `sistemas.LF_v2_corregida`. UAFEG recibe las mismas columnas y no se rompe, porque su cabeza de boosting no usa columnas que en train son constantes.

## 10. Forenses por condición

AUROC de cada edición frente al original en el test final. Fuente `resultados_completos.json`, campo `forense_por_condicion_final`.

| Edición | n | TruFor | Detector de inpainting | Combinado |
|---|---|---|---|---|
| copiar y pegar | 338 | 0.815 | 0.496 | 0.804 |
| inpainting | 341 | 0.806 | 0.936 | 0.823 |
| edición combinada | 338 | 0.815 | 0.496 | 0.804 |
| edición nunca vista | 349 | 0.945 | 0.494 | 0.926 |

El detector de inpainting es el mejor en inpainting, donde fue entrenado, y no sirve en copiar y pegar ni en la inversión de color. La combinación por rangos promedia los dos y queda bajo el mejor de cada edición; elegir por edición exigiría conocer la edición.

## 11. Fidelidad de la explicación

Se quita del grafo la observación visual con mayor g o una al azar y se vuelve a decidir. 3517 reclamos del test final con al menos dos observaciones visuales. Fuente `resultados_completos.json`, campo `fidelidad_final`.

| Se quita | Cambia la decisión | Cambio medio de P(Sospechoso) |
|---|---|---|
| la observación con mayor g | 5.9 % | 0.030 |
| una observación al azar | 4.8 % | 0.027 |

Quitar la evidencia de mayor g cambia algo más la decisión, así que g señala piezas que el modelo usa. La diferencia es chica porque la rama sin gate y los rasgos del grafo también sostienen la decisión.

## 12. Dentro del gate

Mediana de g por especialista y condición en el test final (media de las 3 semillas de UAFEG). Fuente `results/final/figuras_datos.json`, campo `gate.por_tipo.<tipo>.<condición>.cuantiles`.

| Especialista | original | copiar y pegar | inpainting | control benigno | foto borrosa |
|---|---|---|---|---|---|
| afirmación | 0.531 | 0.531 | 0.531 | 0.531 | 0.531 |
| observación visual | 0.504 | 0.500 | 0.502 | 0.502 | 0.480 |
| TruFor | 0.649 | 0.672 | 0.580 | 0.602 | 0.477 |
| detector de inpainting | 0.708 | 0.708 | 0.704 | 0.702 | 0.637 |

En la foto borrosa el detector casi no ve daño (1 observaciones visuales frente a 2344 en las originales) y el gate baja el peso de los forenses. En el resto de las condiciones g cambia poco: el gate corrige poco por sí solo.

## 13. Percepción perfecta

PR-AUC de Sospechoso en el test final si los especialistas fueran perfectos (se reentrena la configuración congelada con semilla 0 y evidencias oráculo en train y validación). Fuente `results/final/oraculo.json`.

| Sistema | Percepción real | Relato perfecto | Imagen y forense perfectos | Todo perfecto |
|---|---|---|---|---|
| UAFEG | 0.873 | 0.882 | 0.975 | 0.977 |
| late fusion | 0.668 | 0.870 | 0.712 | 0.942 |

Con imagen y forense perfectos UAFEG sube mucho más que con relato perfecto, así que el margen que queda está en el detector de daño y en los forenses. UAFEG aprovecha la percepción visual perfecta mejor que late fusion porque el grafo cruza cada afirmación con cada observación.

## 14. Auditoría automática con un MLLM

Auditoría automática, no revisión humana. Qwen/Qwen2.5-VL-7B-Instruct etiquetó los 60 casos del paquete de revisión. Acuerdo con la etiqueta verdadera 0.500 y con UAFEG 0.283 (`results/final/auditoria_mllm.json`). Nunca respondió Evidencia insuficiente (campo `distribucion_etiquetas_mllm`: SUSPICIOUS 28, SUPPORTED 32), así que no sustituye a un analista.

## 15. Latencia y costo de cómputo

CPU de 4 núcleos, sin GPU, con otras aplicaciones abiertas durante la medición. Fuente `results/final/latencia.json`.

| Configuración | Reclamos | Segundos por reclamo (media) | Percentil 95 | Horas de CPU por 1 000 reclamos |
|---|---|---|---|---|
| sin TruFor | 20 | 31.3 | 39.6 | 8.7 |
| con TruFor | 5 | 51.0 | 66.1 | 14.2 |

Sin TruFor, el relato toma 20.8 s, el detector 4.9 s, el detector de inpainting 0.35 s y el agregador 0.32 s (campo `cpu_sin_trufor.desglose_medio_s`). La memoria máxima fue 4.4 GB. En una GPU T4 el detector tarda 0.24 s por imagen (campo `gpu_T4_kaggle`).

## 16. Producto

- **CLI.** `uafeg verify --relato relato.txt --foto foto.jpg --meta meta.json` devuelve la decisión, las probabilidades, U y un reporte HTML. `make verify-example` la corre con `examples/ejemplo_reclamo_00123` y guarda la salida en `docs/ejemplo_salida/`.
- **Demo web.** `make demo` abre una página local en Streamlit con el mismo modelo congelado. `make demo-capturas` la prueba de punta a punta y guarda tres capturas en `docs/demo/`.
- **Reproducibilidad.** `requirements-lock.txt` y `environment.yml` fijan versiones. `make reproduce` regenera tablas, este informe, la model card y el diagnóstico desde `results/final/`, sin reentrenar ni abrir el test. `make figuras` regenera figuras, diagramas, tablas y animaciones de `presentacion/final/`. `make test` corre los tests de los dos repositorios.
- **Revisión humana.** `make hitl-app` abre la herramienta y `make hitl` analiza las respuestas (sección 17).

## 17. Revisión humana

<!-- REVISION_HUMANA_INICIO -->
Pendiente de revisión humana. La revisión con personas queda como trabajo futuro y esta tesis no reporta ningún resultado de ella. Están listos la herramienta (`make hitl-app`), las instrucciones (`uafeg/review/INSTRUCCIONES_REVISORES.md`), el paquete de 60 casos del test final y el análisis (`make hitl`). Cuando dos personas completen la revisión, `make hitl` llenará esta sección con el acuerdo, el kappa de Cohen, la utilidad de la explicación y el tiempo por caso. La auditoría automática con MLLM (`results/final/auditoria_mllm.json`) no reemplaza a esta revisión.
<!-- REVISION_HUMANA_FIN -->

## 18. Limitaciones

- **Una semilla en lo confirmatorio.** Las hipótesis se probaron con una semilla por sistema. La variación entre 3 semillas es pequeña (sección 3).
- **Late fusion registrada con un error.** Buena parte de la ventaja de UAFEG en H1 y H2 viene de ese error (secciones 4 y 9). Los veredictos se mantienen por protocolo y la sección 4 acota su alcance.
- **Datos sintéticos.** Las ediciones son simples y los relatos son plantillas; no hay expedientes reales.
- **Sin consistencia de vehículo.** La foto de otro vehículo solo se detecta de forma indirecta.
- **Detector de daño débil.** mAP50 de máscara de 0.15 en validación.
- **Incertidumbre y novedad.** U no detecta bien la edición nunca vista (H3).
- **Cobertura.** UAFEG deriva cerca del 40 % de los reclamos para mantener el riesgo bajo (H4).
- **Latencia en CPU.** El NLI domina el tiempo por reclamo.

## 19. Trabajo futuro

- **Revisión con usuarios reales.** Medir con analistas el tiempo de revisión y el acuerdo con y sin el reporte, con la herramienta y el paquete de 60 casos que ya están listos.
- **Consistencia de vehículo.** Comparar la foto con fotos de referencia del vehículo asegurado.
- **Ediciones más realistas.** Inpainting por difusión y edición con IA generativa.
- **Segmentación.** Afinar las máscaras del detector y de los forenses con SAM 2.
- **Incertidumbre de novedad.** Sumar a U una señal de fuera de distribución, como el propio TruFor.

## 20. Referencias

La bibliografía completa está en `docs/referencias.bib`.

- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. y Lei, L. (2021). Learn then Test: calibrating predictive algorithms to achieve risk control. arXiv:2110.01052.
- Guillaro, F., Cozzolino, D., Sud, A., Dufour, N. y Verdoliva, L. (2023). TruFor: leveraging all-round clues for trustworthy image forgery detection and localization. CVPR.
- Wang, X., Li, W. y Wu, Z. (2023). CarDD: a new dataset for vision-based car damage detection. IEEE T-ITS.
- Zaheer, M. et al. (2017). Deep Sets. NeurIPS.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics.
- Kull, M. et al. (2019). Beyond temperature scaling: obtaining well-calibrated multiclass probabilities with Dirichlet calibration. NeurIPS.
- Conneau, A. et al. (2020). Unsupervised cross-lingual representation learning at scale (XLM-R). ACL.
- Jocher, G. et al. Ultralytics YOLO11 (software).

