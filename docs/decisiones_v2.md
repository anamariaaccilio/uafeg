# Decisiones de la etapa final del desarrollo (versión 2)

Una línea por decisión, con fecha y motivo. El criterio es elegir la opción más defendible ante un jurado. La versión preliminar (`results/evaluation.json`, `results/final/`, `results/posthoc/`) no se modifica. Todo lo nuevo va en `results/v2/`. El test v3 pasa a llamarse **test de desarrollo**, y las hipótesis finales se contrastan solo en `test_final_externo`.

## Organización

- 2026-11-29. Una sola sesión de Claude Code ejecuta el encargo. Otra sesión había empezado la Fase A, y Ana la cerró. Se conserva lo que dejó hecho: `scripts/audit_dataset_v2.py`, `data/qa/auditoria_v2/` y los kernels `k_yolo_sweep_*`. Uno de los dos procesos duplicados de la auditoría de fugas se detuvo, y el otro sigue corriendo.
- 2026-11-29. Kaggle T4 queda autorizado por Ana para enviar y monitorear kernels. La autenticación usa el token que ya existe en `~/.kaggle/` y nunca se escribe en archivos ni en logs.

## Presupuesto de GPU (estimado antes de lanzar)

Al 29-11, la cuota semanal de Kaggle (`kaggle quota`) tenía 0.09 h usadas de 30 h y se renueva el 2026-12-05. Las estimaciones toman como referencia la corrida previa de yolo11m-seg (59 épocas a 640 px en 1 525 s, unos 26 s por época con 568 imágenes de train).

| Kernel | Contenido | Horas T4 estimadas | Tope dentro del kernel |
|---|---|---|---|
| `uafeg-v2-yolo-sweep-a` | yolo11m-seg a 640 y a 1024 px, con aumentos, hasta 250 épocas, paciencia 50 | 3.5 | 2.75 h por configuración |
| `uafeg-v2-yolo-sweep-b` | yolo11l-seg a 640 y a 1024 px, con aumentos | 4.5 | 2.75 h por configuración |
| Inferencia visual v2 | detector elegido sobre las 5 240 imágenes de v3 y las del test final | 0.7 | 1.5 h |
| TruFor en el test final | mismas reglas que en v3 | 1.5 | 3 h |
| Forense v2 (inpainting) | detector ligero entrenado con las variantes C4 de train, más inferencia | 1.5 | 3 h |
| NLI más grande | ajuste en las afirmaciones de train | 1.0 | 2 h |
| Auditoría automática con MLLM | 60 casos | 0.5 | 1 h |
| **Total** | | **13.2** | Por debajo de las 29.9 h disponibles. Ningún entrenamiento pasa de 6 h. |

Si la cuota restante baja de 6 h, se corta en el orden inverso de la sección 9 del encargo.

## Fase A

- 2026-11-29. Fugas: de los 10 pares candidatos entre particiones, 2 son el mismo vehículo en la misma escena (validación con train). En la v4 sus 24 reclamos salen de validación. No se mueven a train, para no tocar el entrenamiento del detector. Ningún par toca el test.
- 2026-11-29. Atajo de contenedor: el tamaño y el formato del archivo predicen editada frente a original con exactitud 1.00, pero ningún sistema los lee. En la v4 quedan en nulo en los packets, y el test final usa un solo contenedor (PNG con compresión 9, sin metadatos, incluida la original).
- 2026-11-29. Etiquetas: no se corrigen anotaciones de la v3. La tasa estimada de anotaciones faltantes es 0.37 %, una cota inferior hecha con inspección automática, no humana.
- 2026-11-29. Relatos: el test final usa plantillas nuevas. Las paráfrasis por reglas se usan solo para ajustar el NLI en train.
- 2026-11-29. Las máscaras C4 de la v3 son diminutas (mediana de 86 píxeles), lo que explica el AUROC de 0.544 de TruFor en C4. Se declara como cambio de distribución frente al test final, donde las cajas son mucho más grandes.

## Fase B

- 2026-11-29. Fuente del test final: el split de test de CarDD, del espejo de Kaggle ya registrado (CC BY-NC 4.0, confirmado en el metadato del dataset al descargarlo). Los SHA-256 de las 374 imágenes coinciden con el hash de `EXTERNAL_DATA.md`. No se encontró otra fuente con licencia clara y más cercana a fotos de aseguradoras: las alternativas de Kaggle declaran licencia "unknown".
- 2026-11-29. Quedan 349 fuentes. 25 se excluyen por no tener clases mapeables (solo tire flat o sin etiqueta). Ninguna fuente es casi duplicada de una foto HITL (DINOv2 ≥ 0.95 o dHash ≤ 12; `leakage_vs_hitl.json`).
- 2026-11-29. Las regiones de daño son las cajas de CarDD rasterizadas, porque el espejo con licencia clara no trae máscaras. Se usan los mismos operadores y parámetros que en la v3. C10 se genera para todas las fuentes, porque todo el test final es test.
- 2026-11-29. Generación paralela por fuente (3 hilos), con orden de salida fijo y resultado determinista.
- 2026-11-29. H4 se implementa con Learn then Test (Angelopoulos et al., 2021), de la familia de control de riesgo conforme. Conformal risk control (2022) controla una pérdida esperada monótona, como el riesgo conjunto P(aceptado y error), y no el riesgo dentro de lo aceptado que pide H4. Se reporta además el umbral τU de la v1.

## Fase C

- 2026-11-29. Forense v2: detector ligero de inpainting por inconsistencia de ruido local, con gradient boosting por bloques de 16 px, en CPU. Se entrena solo con train: las variantes C4 y además inpaintings Telea de cajas de 2 polígonos por foto, generados en memoria con el mismo operador, porque las máscaras C4 de la v3 casi no dejan huella. Selección en validación: media del AUROC de C4 frente a C0 y del AUROC de inpainting de cajas en fotos C0 de validación frente a C0.
- 2026-11-29. Consistencia de vehículo (C4 del encargo): el benchmark no trae foto de referencia ni metadatos del vehículo asegurado. Queda como limitación (NOT_APPLICABLE) y no se inventa una referencia.
- 2026-11-29. No existe `ejemplo_reclamo_00123` en los repositorios. Se crea `examples/ejemplo_reclamo_00123/` a partir de un reclamo C0 del test de desarrollo (v3), nunca del test final, elegido con una regla fija.

## Rondas de mejora (indicación de Ana del 2026-11-29)

Regla: se hacen rondas de mejora antes de congelar y abrir el test final, eligiendo siempre en validación (el test de desarrollo es solo referencia). Se para cuando haya 3 rondas seguidas sin mejorar más de 0.005 en PR-AUC de Sospechoso en validación de UAFEG-v2, o cuando se acabe la cuota de GPU. Cada ronda se registra abajo con su resultado en validación.

- Forense v2 (ronda 0, selección interna): de 4 configuraciones se elige lr 0.1 con 31 hojas. AUROC en validación: inpainting de cajas 0.812, C4 de la v3 0.529, C3 0.503 (`artifacts/specialists_v2/forensic_inpaint/record.json`).
- Ronda r0 (base, packets provisionales con el detector yolo11m post hoc, NLI v1, forense v2). PR-AUC de Sospechoso en validación, ensemble de 5 semillas sin calibrar: UAFEG-v2 0.851, UAFEG sin gate 0.854, DeepSets 0.861, late fusion 0.870. Referencia de la versión preliminar en validación (`results/evaluation.json`, `systems.<id>.val_pr_auc_suspicious`): UAFEG 0.842, late fusion 0.871.
- Ronda r1: cabeza de gradient boosting sobre las mismas entradas de UAFEG-v2 (gate aprendido antes con la cabeza lineal; 4 configuraciones; árboles elegidos por NLL de validación). PR-AUC de Sospechoso en validación: 0.860 (+0.009 frente a r0). Su NLL de validación es peor (0.407 frente a 0.393), lo que se anota como posible sobreajuste a la forma de las curvas. Cuenta como mejora (> 0.005).
- Ronda r2: 11 rasgos del grafo nuevos (`ENCODE_VERSION = 2`: clase y familia afirmadas vistas, margen apoyo-contradicción, p de la afirmación principal, estadísticos de confianza y calidad visual, áreas forenses). PR-AUC de Sospechoso en validación: UAFEG-v2 con boosting 0.865 (+0.0052 frente a r1), con cabeza lineal 0.853 y UAFEG sin gate 0.855. Cuenta como mejora.
- Ronda r3: train más paráfrasis por reglas de los relatos de train (753 textos y 5 834 packets nuevos, misma imagen y etiqueta; ninguna paráfrasis contiene las plantillas del test final). PR-AUC de Sospechoso en validación: boosting 0.860 (−0.005 frente a r2), lineal 0.855. No mejora y se descarta. Primera ronda seguida sin mejora.
- Ronda r4: rejilla ampliada de cabezas (boosting con profundidad 3 o 4 y tasa 0.03 o 0.05; MLP de 64). PR-AUC de Sospechoso en validación: boosting 0.8655 (+0.0003 frente a r2), lineal 0.853. No mejora y se mantiene la rejilla de r2. Segunda ronda seguida sin mejora.
- Ronda r5: promedio de las cabezas lineal y de boosting de r2 (pesos 0 a 1, paso 0.25). Mejor PR-AUC en validación: 0.8651, con peso 0 (solo boosting). No mejora. Tercera ronda seguida sin mejora en el agregador.
- 2026-11-29. Interpretación de la regla de parada: el detector del barrido YOLO11 (C1) y el NLI v2 (C2) son pasos obligatorios de la Fase C, así que se integran igual y cuentan como rondas. Si alguno mejora más de 0.005 el PR-AUC de Sospechoso de UAFEG-v2 en validación, el contador vuelve a cero y siguen las rondas mientras quede cuota de GPU. Si no, se congela. Configuración vigente: rasgos del grafo v2 (r2), cabeza de boosting, sin paráfrasis.
