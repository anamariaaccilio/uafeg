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
- Barrido YOLO11 A (kernel `uafeg-v2-yolo-sweep-a`, unas 3.6 h de T4): yolo11m-seg con aumentos fuertes. A 640 px, mAP50 de máscara en validación 0.123 (170 épocas). A 1024 px, 0.1475 (146 épocas; test de desarrollo 0.1076, solo referencia). Los aumentos fuertes empeoran a 640 px frente al yolo11m post hoc sin aumentos (0.1406).
- NLI v2 (kernel `uafeg-v2-nli`; las licencias declaradas de los 3 candidatos son MIT). En la validación original (198 relatos), media de familia y polaridad: mDeBERTa base de la v1 0.758, mDeBERTa base 2mil7 0.806, xlm-roberta-large-xnli 0.836, xlm-roberta-large ajustado en train 1.000. El 1.000 refleja memorización, porque validación comparte plantillas con train y el test final no. Por eso la elección se hace en una **validación de generalización**: los mismos relatos de validación reescritos con reglas nuevas, distintas de las paráfrasis del ajuste y de las plantillas del test final (`scripts/nli_generalizacion_v2.py`).
- Barrido YOLO11 C (ronda extra): yolo11m-seg a 1024 px con los aumentos por defecto de Ultralytics, hasta 250 épocas con paciencia 50 y tope de 2.75 h. Al lanzarlo se habían usado 7.44 h de GPU de las 30.
- NLI v2, validación de generalización (relatos de validación reescritos con frases nuevas; `artifacts/specialists_v2/nli/generalizacion.json`). Media de familia y polaridad: mDeBERTa de la v1 0.795, mDeBERTa 2mil7 0.765, xlm-roberta-large zero-shot 0.891, xlm-roberta-large ajustado 1.000 (tipo exacto 1.000). Se elige el ajustado: generaliza a frases que no vio. Limitación: el vocabulario de daños es el mismo en todas las plantillas.
- Ronda r6: packets con el NLI v2 ajustado. PR-AUC de Sospechoso en validación: UAFEG-v2 0.881 (+0.016 frente a r2), late fusion 0.885. Hay mejora y el contador vuelve a cero.
- Barrido YOLO11 B (kernel `uafeg-v2-yolo-sweep-b`): yolo11l-seg con aumentos fuertes. mAP50 de máscara en validación: 0.1528 a 640 px (185 épocas) y 0.1515 a 1024 px (123 épocas). Es el mejor en validación hasta ahora. Se lanza el barrido D: yolo11l a 640 px con los aumentos por defecto.
- Ronda r7: gate aprendido con una cabeza MLP(32) antes del boosting. PR-AUC de Sospechoso en validación: 0.879 (−0.002 frente a r6). No mejora (primera ronda sin mejora tras el reinicio).
- Ronda r8: la rama residual incluye además los vectores planos por modalidad (relato, visual con fuente y forense) que usa late fusion (`ENCODE_VERSION = 3`). PR-AUC de Sospechoso en validación: UAFEG-v2 0.889 (+0.008 frente a r6). Hay mejora y el contador vuelve a cero.
- Depuración del reporte con packets provisionales (NLI v1, codificación v2; `results/v2/rondas/dev_prov/`): el pipeline de la Fase E corre completo. Esos números son de depuración y no se reportan.

## Limpieza de disco (pedido de Ana, 2026-11-29)

Antes había 4.1 GB libres; después, 5.4 GB. Se borró lo siguiente:
- caché de pip (`pip cache purge`, 367 directorios);
- caché de Hugging Face completa (0.67 GB: mDeBERTa de la v1 y DINOv2, que se vuelven a descargar solos); antes ya se habían quitado los NLI zero-shot descartados (2mil7 y xlm-roberta-large sin ajustar, unos 2.6 GB) que llenaron el disco durante la validación de generalización del NLI;
- checkpoints intermedios del yolo11m post hoc: `last.pt`, la copia de `best.pt` dentro de `runs/` (mismo SHA-256 que `posthoc_11m/best.pt`, que se conserva), los pesos base `yolo11m-seg.pt` y `yolo26n.pt` (se vuelven a descargar);
- `artifacts/specialists/forensic_maps_cpu_partial_512_OBSOLETE` (corrida parcial de TruFor en CPU, nunca usada en resultados);
- `uafeg/artifacts/v2/dev_prov` (modelos de la corrida de depuración);
- `_kaggle_stage` (staging de los datasets privados, ya subidos a Kaggle);
- las carpetas `artifacts/v2/r0_prov`, `r3_prov`, `r4_prov` y `r7_prov`, y las cachés de `r2_prov` y `r6_prov` (sus resultados de validación están en este documento y en `results/v2/rondas/`).

**No se alcanzan los 15 GB libres pedidos sin borrar algo protegido.** El proyecto ocupa unos 12 GB: datos crudos y benchmark (6.5 GB, incluidos los 3.0 GB del test final sellado), `.venv` (2.3 GB), TruFor (0.36 GB), los EvidencePackets y el NLI elegido (1.1 GB, que necesitan la CLI y la demo). El resto de `/home` (unos 43 GB) está fuera del proyecto y no se tocó; por ejemplo, las cachés de Chrome y Playwright. Si Ana quiere más espacio, las opciones son mover el test final o `data/processed/benchmark_v2` a un disco externo (los dos se verifican por SHA-256), o limpiar cachés personales fuera del proyecto.

## Modo rápido (pedido de Ana, 2026-11-29 cerca de las 21:30)

- **La regla de parada de las rondas se adelantó por tiempo.** No se llegó a 3 rondas seguidas sin mejora después de r8. La ronda r9 (variantes del gate: gate fijo de la v1 y gate sin monotonía) se cortó durante su entrenamiento, así que no tiene resultado de PR-AUC en validación. Los barridos YOLO11 C (yolo11m a 1024 px con aumentos por defecto) y D (yolo11l a 640 px con aumentos por defecto) se cancelaron en Kaggle sin resultados. Cuota de GPU usada hasta ese momento: 10.74 h de 30.
- Detector final: yolo11l-seg a 640 px con aumentos (barrido B), el mejor en validación entre los terminados (mAP50 de máscara 0.1528).
- UAFEG-v2 final, la configuración de r8: NLI v2 ajustado; codificación v3 (rasgos del grafo v2 y vectores planos por modalidad en la rama residual); gate aprendido monótono (lr 0.01, cabeza lineal) y cabeza de boosting (profundidad 2, tasa 0.05).
- Sin nueva búsqueda de hiperparámetros. UAFEG-v2 usa la configuración elegida en r8 (`results/v2/rondas/r8_prov/hparam_search_v2.json`). UAFEG sin gate, B1 a B3 (late fusion) y DeepSets usan las elegidas en validación en la búsqueda de depuración (`results/v2/rondas/dev_prov/hparam_search_v2.json`).
- Entrenamiento final con 3 semillas en vez de 5, y solo los 4 sistemas principales: UAFEG-v2, late fusion v2, UAFEG sin gate v2 y DeepSets v2. Las ablaciones quedan NOT_RUN en el test final, por tiempo.
- Bootstrap de H1 a H5 y de los IC: 1 000 réplicas en vez de 2 000. Se fija en el preregistro antes de abrir el test final.
- TruFor sobre la v3 no se vuelve a correr (son los mismos pesos y las mismas imágenes, `artifacts/specialists/forensic.jsonl`); solo se corre sobre el test final, en un kernel aparte que trabaja en paralelo con el visual.
- NOT_RUN por tiempo: auditoría automática con MLLM (G2) y oracle v2 de late fusion. El oracle v2 de UAFEG también queda NOT_RUN, porque requiere reentrenar con packets oráculo.
- Modo ultra rápido (pedido de Ana): 1 semilla por sistema en vez de 3; sin búsqueda nueva. Con una sola semilla no hay ensemble ni varianza entre semillas: la incertidumbre U es la entropía de la predicción calibrada de un modelo. Orden de prioridad: veredictos de H1 a H5, después un `PARA_INFORME_V2.md` corto con su commit, y recién entonces el paquete de 60 casos, las figuras, los tests, el merge y el push. El reporte del test de desarrollo se corre después del test final.
- 2026-11-29. `benchmark.lock.json` se volvió a fijar (`scripts/pin_benchmark.py --write`). Solo cambiaron los hashes de `src/schemas/evidence.py` y `src/schemas/packet.py`, por la extensión compatible del contrato: `file_size_bytes` y `file_format` pasan a ser opcionales y se agrega el campo opcional `forensic_inpaint`. Los hashes del manifiesto, los splits y los packets de la v3 no cambian. Los 9 275 packets de la v1 se validan con el esquema nuevo. Tests: uafeg 126 de 126; repo A 163 aprobados y 5 omitidos.
- 2026-11-29. Paquete de revisión: 60 casos del test final, estratificados por condición y tipo de decisión (`review/v2/paquete/casos.json`). Las imágenes (`review/v2/paquete/img/`, CC BY-NC) no se versionan. Revisión humana: pendiente (`results/v2/revision_humana.json`).

## Cierre final (2026-11-29 y 2026-11-30)

- **Diagnóstico de late fusion.** Hay un error de pipeline. Cada unimodal plano estandariza con (x − media) / (desv. + 1e-6), y tres columnas del relato son constantes en train. En el test final, la columna circunstancia se activa en cerca de una cuarta parte de los reclamos y entra al MLP de solo relato con un valor de orden 10⁶. Se corrige recortando las entradas al rango de train antes de estandarizar (`UAFEG_FLAT_CLIP`), sin reentrenar. Se reportan los dos resultados (original y corregido) y los veredictos de H1 a H5 no cambian (`docs/diagnostico_late_fusion.md`).
- **Lectura post hoc de H1 y H2.** Frente a late fusion corregida, la ventaja de UAFEG en PR-AUC y en falsas acusaciones es pequeña. Se dice así en el informe, en la model card y en los README. Los veredictos se mantienen porque así lo fija el preregistro.
- **Semillas.** Lo confirmatorio usa una semilla (la 0). Las semillas 1 y 2 se entrenaron después de abrir el test final, con la configuración congelada y sin búsqueda, solo para la media y la desviación entre semillas y el ensemble post hoc. Las ablaciones se comparan con UAFEG de semilla 0 (`UAFEG_V2_SEEDS=0`), para que todas las variantes tengan el mismo presupuesto.
- **Lecturas del test final en el cierre.** Todas se registran en `results/test_access_log.json` con el propósito "diagnóstico post hoc ... (no elige nada)". Una corrida de resultados completos se cortó a mano a los 2.5 minutos para corregir la semilla de las ablaciones. Su lectura quedó registrada y no produjo resultados.
- **Auditoría automática con MLLM.** Se corrió en Kaggle (Qwen2.5-VL-7B-Instruct) sobre los 60 casos del paquete de revisión, que son del test final. Se reporta siempre como auditoría automática, nunca como revisión humana.
- **Revisión humana (indicación de Ana del 2026-11-29).** Queda como trabajo futuro. La herramienta, las instrucciones, el paquete y el análisis están listos y probados (`tests/test_hitl.py`, con CSV al azar en una carpeta temporal de pytest). Ningún resultado humano se reporta.
- **Configuración congelada.** `configs/uafeg_v2_frozen.yaml` guarda una ruta local absoluta del NLI y su descripción dice "5 semillas". No se edita, porque su SHA-256 está en el preregistro. La CLI no expone esa ruta en su salida y la documentación dice "1 semilla".
- **Licencia del código.** Ninguno de los dos repositorios tenía `LICENSE`. Elegirla es una decisión legal de la autora, así que no se agrega ninguna y se dice en los README y en la model card.
- **Limpieza.** Se quitaron `experiments/thesis_val_report.py` (reporte preliminar ya superado), `scripts/v2_cierre_cola.sh` (reemplazado por `make posthoc`) y los kernels de los barridos YOLO11 C y D (cancelados sin resultados; `make_yolo_sweep.py` los regenera). Los scripts que produjeron artefactos reportados se conservan aunque ningún módulo los importe, porque documentan la procedencia. Los archivos `PROMPT_*.md` de la carpeta padre no están en ningún repositorio y no se tocaron.
- **SAM 2.** No se implementa. Queda como trabajo futuro en la model card.
