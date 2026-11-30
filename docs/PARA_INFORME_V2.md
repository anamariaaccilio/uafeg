# Para el informe: versión final (v2)

Versión corta, generada en modo ultra rápido para tener primero los veredictos. Todas las cifras salen de `uafeg/results/v2/evaluacion_final.json`; cada tabla indica el campo. El test final externo (349 fotos de CarDD, 4 461 reclamos) se abrió una sola vez (`uafeg/results/test_access_log.json`). Las decisiones y recortes están en `uafeg/docs/decisiones_v2.md`.

## 1. Tabla principal en el test final externo

Campo: `sistemas.<sistema>.ic95.<métrica>` (valor e IC 95 % por bootstrap agrupado por imagen fuente, 1 000 réplicas).

| Sistema | PR-AUC Sospechoso | Macro-F1 | Brier | NLL | ECE | AURC |
|---|---|---|---|---|---|---|
| UAFEG | 0.873 [0.865, 0.880] | 0.650 [0.637, 0.664] | 0.265 | 0.390 | 0.044 | 0.067 |
| late fusion | 0.668 [0.660, 0.679] | 0.639 [0.625, 0.655] | 0.416 | 2.691 | 0.130 | 0.183 |
| UAFEG sin gate | 0.869 [0.861, 0.877] | 0.653 [0.639, 0.666] | 0.267 | 0.390 | 0.041 | 0.067 |
| DeepSets | 0.836 [0.827, 0.844] | 0.702 [0.689, 0.714] | 0.293 | 0.425 | 0.053 | 0.081 |

Falsas acusaciones en reclamos legítimos (C0 y C8) a igual recall de Sospechoso (campo `sistemas.<sistema>.evaluada.falsas_acusaciones_legitimos`): UAFEG 21.8 %, late fusion 46.4 %, UAFEG sin gate 21.7 %, DeepSets 7.1 %.

AUROC de la incertidumbre U para detectar C10 (campo `sistemas.<sistema>.evaluada.auroc_U_C10`): UAFEG 0.585, late fusion 0.586, UAFEG sin gate 0.591, DeepSets 0.669.

## 2. Hipótesis finales

Campo: `hipotesis.H<k>`. Holm sobre H1 a H5 con α = 0.05; p unilaterales por bootstrap (1 000 réplicas).

| | Contraste | Diferencia | IC 95 % | p de Holm | Veredicto |
|---|---|---|---|---|---|
| H1 | PR-AUC: UAFEG − late fusion (no inferioridad, margen 0.01) | +0.2046 | [+0.1920, +0.2152] | 0.0000 | no inferioridad aceptada; superioridad aceptada |
| H2 | Falsas acusaciones en legítimos: late fusion − UAFEG | +0.2466 | [+0.1899, +0.2973] | 0.0000 | aceptada |
| H3 | AUROC de U para C10: UAFEG − late fusion | -0.0004 | [-0.0206, +0.0224] | 0.9680 | rechazada |
| H4 | Abstención Learn then Test (α = 0.10): riesgo 0.070, cobertura 0.587 | riesgo − (0.10 + tolerancia) = -0.0396 | riesgo [0.059, 0.081]; cobertura [0.575, 0.599] | 1.0000 | rechazada |
| H5 | AUROC de C4: forense combinado − TruFor | +0.0165 | [+0.0093, +0.0248] | 0.0000 | aceptada |

Detalle: H2 usa los umbrales de igual recall fijados en validación (FPR de UAFEG 0.218, de late fusion 0.464). H3: AUROC de UAFEG 0.585, de late fusion 0.586. H5: AUROC de C4 frente a C0 del forense combinado 0.823, de TruFor 0.806 y del detector de inpainting solo 0.936 (341 C4 y 349 C0).

## 3. Acierto por condición en el test final

Campo: `sistemas.<sistema>.evaluada.por_condicion.<C>.acierto` (clase más probable antes de la abstención).

| Condición | UAFEG | late fusion | UAFEG sin gate | DeepSets |
|---|---|---|---|---|
| C0 control | 0.596 | 0.444 | 0.676 | 0.974 |
| C1 relato contradice | 0.946 | 0.968 | 0.940 | 0.937 |
| C2 foto de otro vehículo | 0.415 | 0.533 | 0.347 | 0.017 |
| C3 copy-move | 0.746 | 0.852 | 0.707 | 0.509 |
| C4 inpainting | 0.525 | 0.598 | 0.460 | 0.106 |
| C5 combinada | 0.976 | 0.982 | 0.970 | 0.953 |
| C6 sin relato | 1.000 | 1.000 | 1.000 | 1.000 |
| C7 sin foto | 1.000 | 1.000 | 1.000 | 1.000 |
| C8 control benigno | 0.730 | 0.565 | 0.772 | 0.953 |
| C9 foto borrosa | 0.997 | 0.756 | 0.997 | 1.000 |

## Pendiente (se completa después)

Paquete de 60 casos y herramienta de revisión, figuras, comparación entre la versión preliminar y la final en el test de desarrollo, tests, merge y push. Revisión humana: pendiente. NOT_RUN: auditoría automática con MLLM, oracle v2 (UAFEG y late fusion), ablaciones en el test final.
