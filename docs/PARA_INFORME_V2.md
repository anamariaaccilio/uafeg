# Para el informe: versión final (v2)

Resultados finales de UAFEG. Las cifras salen de los JSON de `uafeg/results/` y cada tabla indica su archivo y campo; `make reproduce` regenera este archivo. El test final externo (349 fotos de CarDD y 4 461 reclamos) se abrió una vez para la evaluación confirmatoria (sección 4). Las lecturas posteriores son diagnósticos post hoc registrados en `uafeg/results/test_access_log.json`, que no eligieron nada. Las decisiones están en `uafeg/docs/decisiones_v2.md`.

## 1. Auditoría del dataset

La auditoría es automática y no cuenta como revisión humana. El detalle está en `uafeg/docs/auditoria_dataset_v2.md`, con sus archivos en `vehicle-claim-verification-baselines/data/qa/auditoria_v2/`.

- **Fugas entre particiones.** De 10 pares candidatos, 2 son el mismo vehículo en la misma escena (validación con train). Sus 24 reclamos salen de validación en la v4 (`fugas.json` e `inspeccion_automatica.json`, campo `fugas_pares_entre_particiones`). Ningún par toca el test.
- **Atajo de contenedor.** El tamaño y el formato del archivo separan editada de original con exactitud 1.000 (`atajos.json`, campo `dirigida_editada_vs_original`). Ningún sistema lee esos campos; en la v4 quedan en nulo y el test final usa un solo contenedor.
- **Anotaciones faltantes.** La tasa estimada es 0.37 % de los objetos, una cota inferior (`inspeccion_automatica.json`, campo `tasa_estimada_anotacion_faltante`).
- **Máscaras de C4 diminutas en la v3.** Tienen una mediana de 86 píxeles. Eso explica la AUROC de 0.544 de TruFor en C4 de validación y se declara como cambio de distribución frente al test final, donde las regiones son cajas de CarDD.
- **Relatos plantillados.** El test final usa plantillas nuevas; el diagnóstico de late fusion (sección 10) muestra su efecto en las entradas del relato.

## 2. Especialistas de la versión preliminar frente a la final

Fuente `uafeg/results/v2/especialistas_v2.json`; cada bloque indica su archivo original.

| Especialista | Métrica | Versión preliminar | Versión final |
|---|---|---|---|
| Detector de daño | mAP50 de máscara en validación (HITL) | 0.118 (YOLOv8n-seg, 640 px) | 0.153 (YOLO11l-seg, 640 px, con aumentos) |
| Detector de daño | mAP50 de caja en validación | 0.128 | 0.178 |
| Detector de daño | mAP50 de máscara en el test de desarrollo | 0.096 | 0.093 |
| NLI del relato | tipo exacto, validación de generalización (n = 198) | 0.338 | 1.000 |
| NLI del relato | familia de daño | 0.591 | 1.000 |
| NLI del relato | polaridad | 1.000 | 1.000 |
| TruFor | AUROC de edición local en validación | 0.709 | 0.711 (mismos pesos; cambia la validación v4) |
| Inpainting v2 (nuevo) | AUROC en validación, inpainting de cajas frente a C0 | no existía | 0.812 |
| Inpainting v2 (nuevo) | AUROC en validación, C4 de la v3 frente a C0 | no existía | 0.529 |

El detector de daño mejora en validación, no en el test de desarrollo, y sigue bajo en términos absolutos. El NLI v2 lee bien relatos con frases nuevas, pero comparte el vocabulario de daños de train, así que su 1.000 sobreestima lo que haría con relatos reales. El detector de inpainting v2 aporta en inpainting de regiones grandes y casi nada en las máscaras diminutas de la v3.

## 3. Tabla principal en el test final

Análisis post hoc sobre el test final ya abierto (no elige nada). Ensemble de las semillas disponibles (3 por sistema entrenado, 1 en reglas fijas), calibrado en validación. IC 95 % por bootstrap agrupado por imagen fuente (1 000 réplicas). Fuente `uafeg/results/v2/resultados_completos.json`, campos `sistemas.<sistema>.ic95_final.<métrica>` y `sistemas.<sistema>.por_semilla`. Falsas acusaciones es la tasa de reclamos legítimos (C0 y C8) marcados como Sospechoso con el umbral de igual recall de validación (recall objetivo 0.611). Cobertura es la fracción de casos que decide la abstención Learn then Test.

| Sistema | PR-AUC Sospechoso | Media ± desv. entre semillas | Macro-F1 | Brier | NLL | ECE | AURC | Falsas acusaciones | Cobertura |
|---|---|---|---|---|---|---|---|---|---|
| UAFEG | 0.873 [0.865, 0.881] | 0.869 ± 0.002 (n = 3) | 0.654 [0.641, 0.669] | 0.266 | 0.394 | 0.037 | 0.068 | 0.218 [0.188, 0.247] | 0.606 |
| UAFEG sin gate | 0.871 [0.864, 0.879] | 0.872 ± 0.004 (n = 3) | 0.650 [0.637, 0.664] | 0.267 | 0.399 | 0.043 | 0.068 | 0.220 [0.190, 0.251] | 0.587 |
| late fusion | 0.669 [0.661, 0.679] | 0.650 ± 0.017 (n = 3) | 0.638 [0.624, 0.655] | 0.417 | 2.695 | 0.131 | 0.179 | 0.456 [0.412, 0.495] | 0.786 |
| late fusion corregida (post hoc) | 0.866 [0.859, 0.873] | 0.864 ± 0.002 (n = 3) | 0.667 [0.654, 0.682] | 0.278 | 0.484 | 0.035 | 0.073 | 0.251 [0.219, 0.281] | 0.708 |
| DeepSets | 0.835 [0.826, 0.843] | 0.834 ± 0.001 (n = 3) | 0.701 [0.688, 0.712] | 0.289 | 0.422 | 0.049 | 0.081 | 0.082 [0.065, 0.102] | 0.773 |
| solo relato | 0.513 [0.503, 0.526] | 0.514 ± 0.001 (n = 3) | 0.505 [0.494, 0.514] | 0.617 | 4.055 | 0.144 | 0.424 | 0.512 [0.462, 0.564] | 0.430 |
| solo imagen | 0.515 [0.505, 0.529] | 0.514 ± 0.005 (n = 3) | 0.513 [0.500, 0.525] | 0.531 | 0.967 | 0.075 | 0.291 | 0.332 [0.295, 0.370] | 0.000 |
| solo forense | 0.743 [0.729, 0.757] | 0.741 ± 0.007 (n = 3) | 0.630 [0.619, 0.642] | 0.443 | 0.733 | 0.043 | 0.172 | 0.585 [0.544, 0.621] | 0.000 |
| reglas fijas | 0.558 [0.553, 0.563] | 0.558 ± 0.000 (n = 1) | 0.606 [0.594, 0.619] | 0.386 | 0.607 | 0.021 | 0.189 | 0.913 [0.886, 0.937] | 0.000 |

UAFEG logra el mayor PR-AUC de Sospechoso (0.873) y una de las calibraciones más bajas en ECE (0.037). Late fusion corregida queda cerca (0.866) y sus intervalos se solapan, así que la ventaja de UAFEG sobre una fusión tardía bien construida es pequeña. La gran distancia frente a late fusion original (0.669) viene sobre todo del error de estandarización descrito en la sección 10. DeepSets acusa menos a los legítimos, pero detecta mucho menos C2, C3 y C4 (sección 5). Los unimodales y las reglas fijas quedan lejos.

Referencia confirmatoria (una semilla, preregistrada; `uafeg/results/v2/evaluacion_final.json`, campo `sistemas.<sistema>.ic95.pr_auc_suspicious`): UAFEG 0.873 [0.865, 0.880], late fusion 0.668 [0.660, 0.679], UAFEG sin gate 0.869 [0.861, 0.877], DeepSets 0.836 [0.827, 0.844].

## 4. Hipótesis H1 a H5

Evaluación confirmatoria única con una semilla por sistema. Fuente `uafeg/results/v2/evaluacion_final.json`, campo `hipotesis.H<k>`. Holm sobre H1 a H5 con α = 0.05 y p unilaterales por bootstrap agrupado (1 000 réplicas). Los veredictos son los preregistrados y no cambian con ningún análisis posterior.

| | Contraste | Diferencia | IC 95 % | p de Holm | Veredicto |
|---|---|---|---|---|---|
| H1 | PR-AUC de Sospechoso, UAFEG menos late fusion (no inferioridad con margen 0.01) | +0.2046 | [+0.1920, +0.2152] | 0.0000 | no inferioridad aceptada, superioridad aceptada |
| H2 | Falsas acusaciones en legítimos, late fusion menos UAFEG | +0.2466 | [+0.1899, +0.2973] | 0.0000 | aceptada |
| H3 | AUROC de U para C10, UAFEG menos late fusion | -0.0004 | [-0.0206, +0.0224] | 0.9680 | rechazada |
| H4 | Abstención Learn then Test (α = 0.10) con cobertura de al menos 0.80 | riesgo 0.070, cobertura 0.587 | riesgo [0.059, 0.081], cobertura [0.575, 0.599] | 1.0000 | rechazada |
| H5 | AUROC de C4 frente a C0, forense combinado menos TruFor | +0.0165 | [+0.0093, +0.0248] | 0.0000 | aceptada |

H1 y H2 se aceptan frente al late fusion preregistrado. H3 se rechaza porque la incertidumbre de UAFEG no separa C10 mejor que la de late fusion (AUROC 0.585 frente a 0.586). H4 se rechaza porque el riesgo queda bajo 0.10 pero la cobertura no llega a 0.80. H5 se acepta con una mejora pequeña (AUROC de C4 0.823 frente a 0.806).

**Lectura post hoc de H1 y H2.** Frente a late fusion corregida, la diferencia de PR-AUC baja a +0.007 y la de falsas acusaciones a +0.033 (ensembles de 3 semillas; `resultados_completos.json`). Esto no cambia los veredictos, pero acota su alcance. UAFEG gana sobre todo porque tolera entradas que no vio en train sin corrección manual. Frente a una fusión tardía corregida, su ventaja en PR-AUC es pequeña; donde sigue adelante es en mantener el riesgo de la abstención bajo control (sección 7).

## 5. Acierto y ΔM por condición en el test final

Acierto de la clase más probable antes de la abstención; ΔM es el acierto de la condición menos el de C0 del mismo sistema. Fuente `uafeg/results/v2/resultados_completos.json`, campos `sistemas.<sistema>.ensemble_final.por_condicion.<C>.acierto` y `.delta_M_vs_C0`. C10 no tiene etiqueta y se mide con la AUROC de U (sección 7).

| Sistema | C0 control | C1 relato contradice | C2 foto de otro vehículo | C3 copy-move | C4 inpainting | C5 combinada | C6 sin relato | C7 sin foto | C8 control benigno | C9 foto borrosa |
|---|---|---|---|---|---|---|---|---|---|---|
| UAFEG | 0.593 | 0.946 | 0.413 | 0.766 | 0.540 | 0.979 | 1.000 | 1.000 | 0.732 | 0.997 |
| UAFEG sin gate | 0.625 | 0.946 | 0.410 | 0.719 | 0.499 | 0.973 | 1.000 | 1.000 | 0.749 | 0.997 |
| late fusion | 0.444 | 0.966 | 0.536 | 0.861 | 0.578 | 0.982 | 0.994 | 1.000 | 0.575 | 0.756 |
| late fusion corregida (post hoc) | 0.628 | 0.960 | 0.390 | 0.775 | 0.367 | 0.979 | 0.991 | 1.000 | 0.788 | 0.997 |
| DeepSets | 0.980 | 0.937 | 0.017 | 0.506 | 0.106 | 0.953 | 1.000 | 1.000 | 0.944 | 1.000 |
| solo relato | 0.748 | 0.937 | 0.252 | 0.257 | 0.255 | 0.935 | 1.000 | 0.000 | 0.748 | 0.000 |
| solo imagen | 0.384 | 0.613 | 0.547 | 0.710 | 0.507 | 0.710 | 0.003 | 1.000 | 0.424 | 0.997 |
| solo forense | 0.347 | 0.653 | 0.673 | 0.905 | 0.768 | 0.905 | 0.000 | 1.000 | 0.533 | 0.994 |
| reglas fijas | 0.083 | 0.960 | 0.963 | 0.926 | 0.868 | 0.962 | 1.000 | 1.000 | 0.076 | 1.000 |

ΔM respecto de C0:

| Sistema | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 |
|---|---|---|---|---|---|---|---|---|---|
| UAFEG | +0.352 | -0.181 | +0.173 | -0.054 | +0.386 | +0.407 | +0.407 | +0.139 | +0.404 |
| UAFEG sin gate | +0.321 | -0.215 | +0.094 | -0.126 | +0.349 | +0.375 | +0.375 | +0.124 | +0.372 |
| late fusion | +0.521 | +0.092 | +0.417 | +0.134 | +0.538 | +0.550 | +0.556 | +0.131 | +0.312 |
| late fusion corregida (post hoc) | +0.332 | -0.238 | +0.148 | -0.261 | +0.352 | +0.364 | +0.372 | +0.161 | +0.369 |
| DeepSets | -0.043 | -0.963 | -0.474 | -0.874 | -0.027 | +0.020 | +0.020 | -0.036 | +0.020 |
| solo relato | +0.189 | -0.496 | -0.490 | -0.493 | +0.187 | +0.252 | -0.748 | +0.000 | -0.748 |
| solo imagen | +0.229 | +0.163 | +0.326 | +0.123 | +0.326 | -0.381 | +0.616 | +0.040 | +0.613 |
| solo forense | +0.307 | +0.327 | +0.559 | +0.422 | +0.559 | -0.347 | +0.653 | +0.186 | +0.647 |
| reglas fijas | +0.877 | +0.880 | +0.843 | +0.785 | +0.878 | +0.917 | +0.917 | -0.007 | +0.917 |

UAFEG acierta casi siempre en C1, C5, C6, C7 y C9, y detecta copy-move (C3 0.766) mucho mejor que DeepSets (0.506). Donde falla es en C2 (0.413), porque no hay foto de referencia del vehículo, y en C4 (0.540). El precio es acusar más a los legítimos (C0 0.593, C8 0.732), mientras que DeepSets casi no acusa (C0 0.980) porque marca Sospechoso pocas veces en C2 y C4 y la mitad de las veces en C3. Las reglas fijas marcan Sospechoso casi siempre, de ahí su acierto alto en C2 a C5 y casi nulo en C0 y C8.

## 6. Costo operativo

Matriz de costos declarada antes de abrir el test (`experiments/v2_eval.py`, `COSTS`), en unidades relativas por reclamo: falsa acusación a un legítimo 5, fraude no detectado 10, derivación a un analista 1 y otro error 2. La decisión usa la abstención Learn then Test y el umbral de igual recall. Fuente `resultados_completos.json`, campos `sistemas.<sistema>.ensemble_final.costo_esperado` y `.costo_sensibilidad` (27 matrices: falsa acusación 2, 5 o 10; fraude no detectado 5, 10 o 20; derivación 0.5, 1 o 2).

| Sistema | Costo esperado (matriz declarada) | Mínimo en la sensibilidad | Máximo en la sensibilidad | Matrices en que es el más barato |
|---|---|---|---|---|
| UAFEG | 0.701 | 0.333 | 1.401 | 7 de 27 |
| UAFEG sin gate | 0.688 | 0.330 | 1.375 | 12 de 27 |
| late fusion | 1.241 | 0.586 | 2.442 | 1 de 27 |
| late fusion corregida (post hoc) | 1.032 | 0.506 | 2.060 | 1 de 27 |
| DeepSets | 1.462 | 0.728 | 2.923 | 1 de 27 |
| solo relato | 1.075 | 0.535 | 2.071 | 0 de 27 |
| solo imagen | 1.000 | 0.500 | 2.000 | 5 de 27 |
| solo forense | 1.000 | 0.500 | 2.000 | 5 de 27 |
| reglas fijas | 1.000 | 0.500 | 2.000 | 5 de 27 |

Con la matriz declarada, los más baratos son UAFEG sin gate (0.688) y UAFEG (0.701).

Solo imagen, solo forense y reglas fijas no logran el riesgo objetivo en validación y derivan todo, así que su costo es exactamente el de derivar cada reclamo. Por eso ganan cuando la derivación es barata. Entre los sistemas que sí deciden, el orden depende de cuánto cuesta una falsa acusación frente a un fraude no detectado.

## 7. Abstención e incertidumbre

Fuente `resultados_completos.json`, campos `sistemas.<sistema>.ensemble_final.abstencion_ltt`, `.abstencion_tau_v1` (umbral de la versión preliminar, cuantil 0.80 de U en validación), `.auroc_U_C10` y `.curva_riesgo_cobertura` (figura `presentacion/figuras_v2/04_riesgo_cobertura_final`).

| Sistema | Cobertura LTT | Riesgo en lo aceptado (LTT) | Cobertura con τ de la v1 | Riesgo con τ de la v1 | AUROC de U para C10 |
|---|---|---|---|---|---|
| UAFEG | 0.606 | 0.080 | 0.767 | 0.135 | 0.576 |
| UAFEG sin gate | 0.587 | 0.072 | 0.762 | 0.137 | 0.577 |
| late fusion | 0.786 | 0.219 | 0.847 | 0.231 | 0.587 |
| late fusion corregida (post hoc) | 0.708 | 0.122 | 0.790 | 0.152 | 0.629 |
| DeepSets | 0.773 | 0.163 | 0.863 | 0.189 | 0.641 |
| solo relato | 0.430 | 0.290 | 0.791 | 0.409 | 0.560 |
| solo imagen | 0.000 | 0.000 | 0.860 | 0.430 | 0.596 |
| solo forense | 0.000 | 0.000 | 0.928 | 0.334 | 0.398 |
| reglas fijas | 0.000 | 0.000 | 1.000 | 0.338 | 0.626 |

En el test final, solo UAFEG y UAFEG sin gate mantienen el riesgo en lo aceptado bajo el objetivo de 0.10 con el umbral fijado en validación. Lo superan late fusion (0.219), late fusion corregida (0.122), DeepSets (0.163) y solo relato (0.290), porque su incertidumbre de validación no se traslada al cambio de fuente. Ese control tiene un precio en cobertura. UAFEG decide el 60.6 % de los casos y deriva el resto, por debajo del 0.80 que pedía H4.

La incertidumbre U detecta poco la manipulación no vista (C10). Ningún agregador pasa de 0.65 de AUROC, aunque TruFor por sí solo la separa bien (sección 11). U refleja la duda entre clases conocidas y no la novedad de la imagen.

## 8. Fidelidad de la explicación

Deletion test en el test final. Se quita del grafo la observación visual con mayor g o una al azar, y el caso se vuelve a codificar. Fuente `uafeg/results/v2/resultados_completos.json`, campo `fidelidad_final` (3 semillas); 3517 reclamos con al menos dos observaciones visuales.

| Se quita | Cambia la decisión | Cambio medio de P(Sospechoso) |
|---|---|---|
| la observación con mayor g | 5.9 % | 0.030 |
| una observación al azar | 4.8 % | 0.027 |

Quitar la evidencia con mayor g cambia algo más la decisión que quitar una al azar, así que g señala piezas que el modelo usa. La diferencia es chica porque la rama sin gate y los rasgos del grafo también sostienen la decisión.

## 9. Latencia y costo de cómputo

Fuente `uafeg/results/v2/latencia.json`. CLI `uafeg verify` en esta máquina (4 núcleos, sin GPU), sobre 20 reclamos del test de desarrollo.

| Modo | Reclamos medidos | Segundos por reclamo (media) | Percentil 95 | Horas de CPU por 1 000 reclamos |
|---|---|---|---|---|
| CPU sin TruFor | 20 | 31.3 | 39.6 | 8.7 |
| CPU con TruFor | 5 | 51.0 | 66.1 | 14.2 |

Memoria máxima del proceso: 4490 MB (`memoria_maxima_mb`).
Desglose medio sin TruFor (`cpu_sin_trufor.desglose_medio_s`): relato 20.83 s, visual 4.87 s, inpainting 0.35 s, agregador 0.32 s.
En GPU T4 (Kaggle, procedencia de los especialistas; `gpu_T4_kaggle`): visual 0.24 s por imagen, trufor 0.93 s por imagen.
El costo en dinero depende del proveedor; se reporta en horas de cómputo para que cada lector aplique su tarifa.

## 10. Diagnóstico de late fusion en el test final

Diagnóstico post hoc, registrado en `uafeg/results/test_access_log.json`. Detalle completo en `uafeg/docs/diagnostico_late_fusion.md`.

**Resultado.** Hay un error de pipeline en late fusion. Cada unimodal estandariza sus entradas planas con (x − media de train) / (desviación de train + 1e-6). Tres columnas del relato (polaridad indeterminada, parte y circunstancia) son constantes en train, así que su desviación es 1e-6. En el test final, las plantillas nuevas mencionan circunstancias y la columna circunstancia vale 1 en el 23.3 % de los reclamos (`diagnostico_late_fusion.json`, campo `fuera_de_rango_train.B1.circunstancia`). El MLP de solo relato recibe entonces un valor estandarizado del orden de 10⁶, muy fuera de lo que vio. En validación y en el test de desarrollo esa columna nunca se activa.

Por eso solo relato pasa de NLL 0.752 en validación a 4.054 en el test final, con PR-AUC de Sospechoso 0.514 (campo `unimodales.B1`). Late fusion multiplica las probabilidades de los unimodales con pesos elegidos en validación por semilla (semilla 0: relato 1.00, imagen 0.75, forense 1.00; semilla 1: relato 1.00, imagen 0.75, forense 1.00; semilla 2: relato 1.00, imagen 1.00, forense 1.00; campo `pesos_late_fusion_validacion`). El relato pesa lo máximo en todas, así que la fusión hereda el error.

**Corrección.** Se recortan las entradas planas al rango visto en train antes de estandarizar (`UAFEG_FLAT_CLIP`, `experiments/v2_train.py`). No se reentrena nada ni se cambia ningún peso. Con eso, solo relato vuelve a NLL 0.807 y PR-AUC 0.733 en el test final, y queda igual en validación (NLL 0.752; campo `unimodales_corregidos.B1`).

| Late fusion | PR-AUC Sospechoso | NLL | ECE | Falsas acusaciones |
|---|---|---|---|---|
| original | 0.669 [0.661, 0.679] | 2.695 | 0.131 | 0.456 |
| corregida (post hoc) | 0.866 [0.859, 0.873] | 0.484 | 0.035 | 0.251 |

Fuente `resultados_completos.json`, campos `sistemas.LF_v2` y `sistemas.LF_v2_corregida` (ensembles de 3 semillas). Los veredictos preregistrados de H1 a H5 se mantienen con late fusion original.

## 11. Análisis post hoc

Todo lo de esta sección es post hoc. No se usó para elegir nada y no cambia ningún veredicto.

### Detector de inpainting solo frente a combinado con TruFor

AUROC de cada condición frente a C0 en el test final. Fuente `resultados_completos.json`, campo `forense_por_condicion_final`.

| Condición | n | TruFor | Inpainting v2 solo | Combinado |
|---|---|---|---|---|
| C3 copy-move | 338 | 0.815 | 0.496 | 0.804 |
| C4 inpainting | 341 | 0.806 | 0.936 | 0.823 |
| C5 combinada | 338 | 0.815 | 0.496 | 0.804 |
| C10 manipulación no vista | 349 | 0.945 | 0.494 | 0.926 |

El detector de inpainting solo es el mejor en C4, donde fue entrenado, y no sirve en copy-move ni en la inversión de color. La combinación por rangos promedia los dos y por eso queda por debajo del mejor de cada condición; una combinación que eligiera por condición necesitaría saber la condición.

### Oracle v2

PR-AUC de Sospechoso en el test final con percepción perfecta. Se reentrena la configuración congelada con semilla 0 y packets oráculo de train y validación. Fuente `uafeg/results/v2/oraculo_v2.json`.

| Sistema | Percepción real | Relato perfecto | Imagen y forense perfectos | Todo perfecto |
|---|---|---|---|---|
| UAFEG | 0.873 | 0.882 | 0.975 | 0.977 |
| late fusion | 0.668 | 0.870 | 0.712 | 0.942 |

Con imagen y forense perfectos, UAFEG sube de 0.873 a 0.975; con relato perfecto, solo a 0.882. El margen que queda está en el detector de daño y los forenses, no en el NLI, que ya acierta casi todo en relatos plantillados. UAFEG aprovecha mejor la percepción visual perfecta que late fusion (0.712), porque el grafo cruza cada afirmación con cada observación. Late fusion sube a 0.870 con relato perfecto porque el relato oráculo no activa la columna circunstancia, lo que confirma por otra vía el error descrito en la sección 10.

### Ablaciones de UAFEG en el test de desarrollo

Semilla 0 en todas las variantes, con la configuración congelada de UAFEG y sin búsqueda propia. Fuente `uafeg/results/v2/evaluacion_desarrollo.json`, campos `sistemas.<variante>.evaluada`.

| Variante | PR-AUC Sospechoso | NLL | ECE | Falsas acusaciones | AUROC de U para C10 |
|---|---|---|---|---|---|
| UAFEG completo | 0.893 | 0.358 | 0.018 | 0.048 | 0.592 |
| gate fijo de la versión preliminar | 0.887 | 0.361 | 0.016 | 0.054 | 0.581 |
| gate sin monotonía | 0.890 | 0.357 | 0.013 | 0.058 | 0.577 |
| sin forense de inpainting | 0.888 | 0.361 | 0.013 | 0.066 | 0.581 |
| sin rasgos del grafo | 0.894 | 0.357 | 0.009 | 0.068 | 0.598 |
| UAFEG sin gate | 0.890 | 0.358 | 0.014 | 0.066 | 0.584 |

Todas las variantes quedan a 0.006 o menos de UAFEG completo en PR-AUC. La que más pierde es gate fijo de la versión preliminar (-0.006). Quitar los rasgos del grafo no empeora (+0.001), así que en el test de desarrollo esos rasgos no aportan por sí solos. Con una semilla, diferencias de este tamaño están dentro de la variación entre semillas (sección 3), así que ningún componente aislado del agregador explica el resultado. La comparación siguiente muestra cuánto cambió cada sistema entre la versión preliminar y la final.

### Versión preliminar frente a versión final en el test de desarrollo

PR-AUC de Sospechoso en el mismo test de desarrollo (v3). Versión preliminar: `uafeg/results/evaluation.json`, campo `systems.<G1|G0|B5|B6>.test.pr_auc_suspicious.ensemble` (5 semillas). Versión final: `evaluacion_desarrollo.json`, campo `sistemas.<sistema>.evaluada.global.pr_auc_suspicious` (semilla 0).

| Sistema | Versión preliminar | Versión final |
|---|---|---|
| UAFEG | 0.851 | 0.893 |
| UAFEG sin gate | 0.871 | 0.890 |
| late fusion | 0.878 | 0.883 |
| DeepSets | 0.870 | 0.882 |

### Auditoría automática con MLLM

Auditoría automática, no revisión humana. Qwen/Qwen2.5-VL-7B-Instruct etiquetó los 60 casos del paquete de revisión (60 respuestas válidas). Acuerdo con la etiqueta verdadera 0.500 y con UAFEG 0.283 (`uafeg/results/v2/auditoria_mllm.json`). El MLLM nunca respondió Evidencia insuficiente (campo `distribucion_etiquetas_mllm`, 28 Sospechoso y 32 Respaldado), así que no sirve como sustituto de un analista en los casos sin relato o sin foto.

## 12. Producto

- **CLI.** `uafeg verify --relato relato.txt --foto foto.jpg --meta meta.json` produce la decisión, las probabilidades, U y un reporte HTML. La salida y el reporte del ejemplo `examples/ejemplo_reclamo_00123` están en `uafeg/docs/ejemplo_salida/` (`make verify-example`); `tests/test_cli.py` lo ejecuta en cada `make test`. Con el ejemplo, un reclamo C0 del test de desarrollo, la decisión es abstención (derivar a un analista), con U = 0.595 y P(Respaldado) = 0.718 (`uafeg/docs/ejemplo_salida/salida_ejemplo_00123.json`, campos `decision`, `incertidumbre_U` y `probabilidades`).
- **Demo web.** `make demo` abre una página local en Streamlit con el mismo modelo congelado que la CLI. `make demo-capturas` la prueba de punta a punta con el ejemplo y guarda tres capturas en `uafeg/docs/demo/`.
- **Reproducibilidad.** `requirements-lock.txt` y `environment.yml` con versiones fijas. `make reproduce` regenera las tablas LaTeX, este informe, la model card y el diagnóstico desde `results/`, sin reentrenar ni abrir el test final. `make test` corre los tests de los dos repositorios. `make posthoc` recalcula los análisis post hoc y deja registro de cada lectura del test final. `make figuras` regenera figuras y diagramas.
- **Revisión humana.** `make hitl-app` y `make hitl` (sección 13).
- **Documentación.** `uafeg/docs/model_card.md`, `uafeg/docs/data_card.md`, `uafeg/docs/diagnostico_late_fusion.md` y los diagramas de `uafeg/docs/diagramas/` (arquitectura, secuencia de un reclamo, despliegue y flujo human-in-the-loop).

## 13. Revisión humana

<!-- REVISION_HUMANA_INICIO -->
Pendiente de revisión humana. La revisión con personas queda como trabajo futuro y esta tesis no reporta ningún resultado de ella. Están listos la herramienta (`make hitl-app`), las instrucciones (`uafeg/review/v2/INSTRUCCIONES_REVISORES.md`), el paquete de 60 casos del test final y el análisis (`make hitl`). Cuando dos personas completen la revisión, `make hitl` llenará esta sección con el acuerdo, el kappa de Cohen, la utilidad de la explicación y el tiempo por caso. La auditoría automática con MLLM (`results/v2/auditoria_mllm.json`) no reemplaza a esta revisión.
<!-- REVISION_HUMANA_FIN -->

## 14. Limitaciones

- **Una semilla en lo confirmatorio.** Las hipótesis se probaron con una semilla por sistema por falta de tiempo. La variación entre 3 semillas es pequeña (sección 3), pero se midió después de abrir el test.
- **El late fusion preregistrado tenía un error.** La ventaja de UAFEG en H1 y H2 depende en buena parte de ese error (secciones 4 y 10). Los veredictos se mantienen por protocolo y la lectura post hoc acota su alcance.
- **Test no completamente ciego.** La auditoría automática revisó el test de desarrollo durante el desarrollo.
- **Datos sintéticos.** Las manipulaciones son simples y los relatos son plantillas; no hay expedientes reales.
- **Sin consistencia de vehículo.** C2 se detecta solo de forma indirecta.
- **Detector de daño débil.** mAP50 de máscara de 0.15 en validación.
- **Incertidumbre y novedad.** U no detecta bien la manipulación no vista (H3 rechazada).
- **Revisión humana.** No se hizo; queda como trabajo futuro (sección 13).
- **SAM 2.** No se implementó; queda como trabajo futuro (model card).

## 15. Referencias

La bibliografía completa está en `uafeg/docs/referencias.bib`. Las que sostienen los métodos de esta versión son:

- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. y Lei, L. (2021). Learn then Test: calibrating predictive algorithms to achieve risk control. arXiv:2110.01052.
- Guillaro, F., Cozzolino, D., Sud, A., Dufour, N. y Verdoliva, L. (2023). TruFor: leveraging all-round clues for trustworthy image forgery detection and localization. CVPR.
- Wang, X., Li, W. y Wu, Z. (2023). CarDD: a new dataset for vision-based car damage detection. IEEE T-ITS.
- Zaheer, M. et al. (2017). Deep Sets. NeurIPS.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics.
- Kull, M. et al. (2019). Beyond temperature scaling: obtaining well-calibrated multiclass probabilities with Dirichlet calibration. NeurIPS.
- Conneau, A. et al. (2020). Unsupervised cross-lingual representation learning at scale (XLM-R). ACL.
- Jocher, G. et al. Ultralytics YOLO11 (software).

