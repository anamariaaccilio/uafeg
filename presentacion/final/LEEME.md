# Presentación final de UAFEG

Guion de 22 diapositivas con sus figuras, animaciones y números. Todo sale de los resultados del test final y de los especialistas finales en `uafeg/results/final/`. Cada número indica su archivo y su campo. `make figuras` regenera esta carpeta.

## Contenido de la carpeta

| Carpeta | Qué hay | Formato |
|---|---|---|
| `diapositivas/` | 12 diapositivas de resultado completas (etiqueta, título-hallazgo, hipótesis, gráfico, tarjetas y veredicto) | PNG 1920×1080 a 300 dpi y SVG |
| `graficos/` | el gráfico solo de cada diapositiva de resultado | PNG 300 dpi y SVG |
| `diagramas/` | problema, arquitectura, EvidencePacket, taxonomía, diseño experimental, revisión humana y despliegue | PNG 1920×1080 a 300 dpi y SVG |
| `tablas/` | tabla principal, hipótesis, condiciones y especialistas, estilo booktabs (el LaTeX está en `results/final/latex/`) | PNG 300 dpi y SVG |
| `animaciones/` | 6 animaciones con casos reales del test final | MP4 1080p, GIF en bucle (menos de 8 MB) y tira PNG de 5 fotogramas clave para el PDF |
| `fuentes/` | Source Serif 4 e Inter (licencia OFL) | TTF |

Los casos de las animaciones salen de una sola foto fuente del test final, `cardd:001926`, elegida con un criterio fijo escrito en `experiments/figuras_datos.py`: original decidido como Respaldado, inpainting decidido como Sospechoso y al menos una condición derivada a revisión; entre las que cumplen, la de mayor P(Respaldado en el original) + P(Sospechoso en inpainting). Sus valores (g, c, q, r, u, S_apoyo, probabilidades, U, τ, detecciones y máscaras) están en `results/final/figuras_datos.json`, campo `casos`.

## Principios de diseño

Antes de diseñar se revisaron cuatro guías:
- Rougier, Droettboom y Bourne (2014), *Ten Simple Rules for Better Figures*, PLoS Computational Biology 10(9): e1003833;
- Wilke (2019), *Fundamentals of Data Visualization*, capítulos 16 (incertidumbre) y 17 (tinta proporcional);
- Heer y Robertson (2007), *Animated Transitions in Statistical Data Graphics*, IEEE InfoVis (congruencia y aprehensión);
- Peyton Jones, *How to Give a Great Research Talk* (Microsoft Research): una idea por diapositiva y el ejemplo antes que lo general.

Cómo se aplicaron:
- **Una idea por figura** (Rougier, reglas 1 y 3). El título de cada diapositiva es el hallazgo en una frase y el gráfico muestra solo lo que lo sostiene.
- **Un solo color de énfasis** (Rougier, regla 5). Todo va en gris y UAFEG o el hallazgo clave va en naranja, con un marco y una etiqueta.
- **Colores con significado fijo.** Azul es el relato, turquesa la imagen, morado el forense, gris la fuente y los rivales; verde, rojo y ámbar son Respaldado, Sospechoso y Evidencia insuficiente. Son iguales en todas las figuras.
- **Incertidumbre siempre** (Wilke, cap. 16). Las barras llevan IC 95 % por bootstrap agrupado. Las curvas de entrenamiento llevan bandas de ±1 desviación en una ventana móvil, y los diagramas de fiabilidad y la fidelidad llevan IC de Wilson.
- **Tinta proporcional** (Wilke, cap. 17). Las barras de PR-AUC empiezan en un eje común y las de AUROC salen de 0.5, la línea del azar, que se marca.
- **Animar solo procesos** (Heer y Robertson). Las animaciones muestran cómo se arma el grafo, cómo actúa el gate y cómo se decide. Cada elemento conserva su posición y su color de un paso al siguiente, y los pasos avanzan uno a uno.
- **El ejemplo primero** (Peyton Jones). El método se cuenta con un reclamo real antes que con la fórmula.

| Figura | Principio principal |
|---|---|
| `anim_01_motivacion` | ejemplo primero; cada punto es un reclamo real |
| `dia_01_problema`, `dia_02_arquitectura` | una idea por figura; frase clave en cursiva |
| `anim_02_pipeline`, `anim_03_grafo_3d`, `anim_04_gate`, `anim_05_decision` | animar procesos, congruencia de posición y color |
| `res_01` a `res_05` (H1 a H5) | énfasis único, IC 95 %, veredicto explícito |
| `res_06_condiciones`, `anim_06_condiciones` | small multiples con escala común |
| `res_07_calibracion` | small multiples; IC de Wilson y tamaño del punto proporcional a n |
| `res_08_gate` | distribuciones completas en vez de medias |
| `res_09_fidelidad` | comparación directa con IC |
| `res_10_entrenamiento` | bandas de variación y el modelo elegido resaltado |
| `res_11_diagnostico_late_fusion` | causa y efecto lado a lado |
| `res_12_costo_latencia` | punto más rango de sensibilidad |

## Guion

Fuentes abreviadas: `rc` = `results/final/resultados_completos.json`, `ev` = `results/final/evaluacion_final.json`, `fd` = `results/final/figuras_datos.json`, `dg` = `results/final/diagnostico_late_fusion.json`, `esp` = `results/final/especialistas.json`, `lat` = `results/final/latencia.json`.

### 1. Motivación
- **Etiqueta:** MOTIVACIÓN.
- **Título:** Cada reclamo cae en una de tres decisiones.
- **Archivo:** `animaciones/anim_01_motivacion` (MP4 o GIF).
- **Tarjetas:**
  - 4 461 reclamos en el test final (`vehicle-claim-verification-baselines/artifacts/packets/v2/test_final.jsonl`; `docs/RESULTADOS_FINALES.md`, sección 1).
  - 349 fotos reales de CarDD (misma fuente).
  - 900 reclamos dibujados, posición según UAFEG y color según la etiqueta verdadera (`fd`, campo `nube`).
- **Decir:** "Una aseguradora recibe un relato y una foto y tiene que decidir. Cada punto es un reclamo real de nuestro test final. Al final se agrupan en tres decisiones, y los puntos mezclados son los errores."

### 2. Problema
- **Etiqueta:** PROBLEMA.
- **Título:** El analista decide sin saber cuánto confiar en cada pieza.
- **Archivo:** `diagramas/dia_01_problema`.
- **Decir:** "Cada pieza llega con una calidad distinta: un relato, una foto a veces borrosa, a veces de otro auto o editada. Hoy nadie le dice al analista cuánto vale cada pieza."

### 3. Método: arquitectura
- **Etiqueta:** MÉTODO · ARQUITECTURA.
- **Título:** UAFEG pesa cada evidencia antes de combinarla.
- **Archivo:** `diagramas/dia_02_arquitectura`.
- **Tarjetas:**
  - 4 especialistas: NLI del relato, YOLO11l-seg, TruFor y detector de inpainting, y calidad de la foto (`esp`).
  - g = σ(wᵀ[c, q, r, 1−u] + b), un peso por evidencia (`src/uafeg/v2/model.py`).
  - Abstención Learn then Test con riesgo ≤ 0.10 (`ev`, campo `sistemas.UAFEG_v2.tau_ltt`).
- **Decir:** "Cuatro especialistas convierten el reclamo en fichas con su propia confianza. El grafo las cruza, el gate las pesa y la abstención decide si el sistema responde o deriva."

### 4. Método: un reclamo real
- **Etiqueta:** MÉTODO · PASO 1 DE 5.
- **Título:** Un reclamo real recorre el sistema.
- **Archivo:** `animaciones/anim_02_pipeline` (reclamo `ext_c28d757c614cff0cbe295441`, inpainting).
- **Tarjetas:**
  - TruFor 0.897 y detector de inpainting 1.000 sobre la región editada (`fd`, campo `casos.por_condicion.C4.trufor.score` e `.inpainting.score`).
  - P(Sospechoso) 0.892 (`fd`, `casos.por_condicion.C4.probabilidades.SUSPICIOUS`).
  - U 0.342 ≤ τ 0.595, así que decide (`fd`, `casos.por_condicion.C4.U` y `.tau_ltt`).
- **Decir:** "El relato dice 'rayones'. El detector ve rayones, pero los dos forenses marcan la misma región como editada. El sistema dice Sospechoso con 0.89 y con poca duda."

### 5. Método: EvidencePacket
- **Etiqueta:** MÉTODO · EVIDENCEPACKET.
- **Título:** Cada especialista entrega una ficha con su confianza.
- **Archivo:** `diagramas/dia_03_evidence_packet`.
- **Tarjetas:** los campos reales del mismo reclamo (`fd`, `casos.por_condicion.C4`): afirmación scratch con u 0.018; detección scratch con confianza 0.600; TruFor con confiabilidad 0.571; g de 0.53 (afirmación) a 0.70 (inpainting).
- **Decir:** "La ficha es el contrato entre especialistas y agregador. Cada valor trae su cobertura, su calidad, su confiabilidad y su incertidumbre."

### 6. Método: el grafo
- **Etiqueta:** MÉTODO · EL GRAFO DE EVIDENCIA.
- **Título:** La evidencia se conecta, se pesa y se suma.
- **Archivo:** `animaciones/anim_03_grafo_3d` (principal) y `diagramas/dia_04_taxonomia` como respaldo.
- **Tarjetas:**
  - S_apoyo 2.02 y S_contra 0.00 para la afirmación (`fd`, `casos.por_condicion.C4.por_afirmacion`).
  - g de TruFor 0.668 y del detector de inpainting 0.699 (`fd`, `casos.por_condicion.C4.nodos`).
  - Decisión Sospechoso (`fd`, `casos.por_condicion.C4.decision`).
- **Decir:** "Los nodos son afirmaciones, observaciones, forenses y la fuente. Las aristas dicen si algo apoya, contradice o descalifica. El gate decide cuánto pesa cada nodo antes de sumar."

### 7. Método: el gate
- **Etiqueta:** MÉTODO · EL GATE.
- **Título:** La misma escena pesa distinto si la foto es mala.
- **Archivo:** `animaciones/anim_04_gate` (original frente a foto borrosa de `cardd:001926`).
- **Tarjetas:**
  - g de TruFor 0.571 en la foto nítida y 0.457 en la borrosa (`fd`, `casos.por_condicion.C0.nodos` y `.C9.nodos`).
  - Calidad de la foto 0.695 frente a 0.002 (`fd`, `casos.por_condicion.<C>.calidad_q`).
  - 5 observaciones visuales frente a 0 (`fd`, `casos.por_condicion.<C>.detecciones`).
- **Decir:** "Con la foto borrosa la calidad cae casi a cero, el detector no ve nada y el forense pierde peso. El sistema pasa de Respaldado a Evidencia insuficiente, que es lo correcto."

### 8. Método: decisión y abstención
- **Etiqueta:** MÉTODO · DECISIÓN Y ABSTENCIÓN.
- **Título:** Si la duda es alta, el caso va a un analista.
- **Archivo:** `animaciones/anim_05_decision` (reclamo `ext_008fdfcaa8ff7ca9bd100f03`, foto de otro vehículo).
- **Tarjetas:**
  - P(Respaldado) 0.603 y P(Sospechoso) 0.397 (`fd`, `casos.por_condicion.C2.probabilidades`).
  - U 0.672 > τ 0.595 (`fd`, `casos.por_condicion.C2.U` y `.tau_ltt`).
  - Decisión: derivado a revisión (`fd`, `casos.por_condicion.C2.decision`).
- **Decir:** "Aquí la foto es de otro auto. El sistema duda entre Respaldado y Sospechoso, la incertidumbre pasa el umbral y el caso va a un analista con un reporte."

### 9. Diseño experimental
- **Etiqueta:** DISEÑO EXPERIMENTAL.
- **Título:** Un test externo sellado y abierto una sola vez.
- **Archivo:** `diagramas/dia_05_diseno_experimental`.
- **Tarjetas:**
  - Train con 6 428 reclamos y validación con 1 232, sin fotos fuente compartidas (`docs/RESULTADOS_FINALES.md`, sección 1).
  - Test final con 4 461 reclamos de 349 fotos de CarDD, sellado con hash (`benchmark_v2_test.lock.json`).
  - 9 sistemas y 5 hipótesis con corrección de Holm (`ev`, campo `hipotesis`).
- **Decir:** "Todo se ajustó en validación. El test externo es de otra fuente y otras plantillas, y cada lectura quedó registrada."

### 10. Especialistas
- **Etiqueta:** ESPECIALISTAS · DETECTOR DE DAÑO.
- **Título:** El detector de daño aprende, pero llega bajo.
- **Archivo:** `diapositivas/res_10_entrenamiento` y `tablas/tab_04_especialistas`.
- **Tarjetas:**
  - mAP50 de máscara 0.153 en validación (`esp`, campo `visual.validacion.mask_map50`).
  - mAP50 de caja 0.178 (`esp`, `visual.validacion.box_map50`).
  - NLI con tipo de daño exacto 1.000 en relatos con frases nuevas (`esp`, `narrativo.tipo_exacto`).
- **Veredicto:** descriptivo.
- **Decir:** "Probamos cuatro detectores y elegimos el de mejor validación. Aprende, pero su mAP sigue bajo. El texto, en cambio, se lee casi perfecto porque las plantillas son simples."

### 11. Resultado principal (H1)
- **Etiqueta:** PRINCIPAL · H1.
- **Título:** UAFEG detecta mejor los reclamos sospechosos.
- **Archivo:** `diapositivas/res_01_h1_prauc`.
- **Tarjetas:**
  - +0.205 de PR-AUC frente a late fusion, IC [+0.192, +0.215] (`ev`, campo `hipotesis.H1.diferencia` e `.ic95`).
  - NLL 0.394 frente a 2.695 (`rc`, `sistemas.UAFEG_v2.ic95_final.nll` y `sistemas.LF_v2.ic95_final.nll`).
  - +0.007 frente a late fusion corregida, con intervalos que se solapan (`rc`, `ic95_final.pr_auc_suspicious` de los dos).
- **Veredicto:** Se cumple (p de Holm < 0.001).
- **Decir:** "UAFEG es el primero de nueve. La ventaja grande frente a late fusion viene de un error de late fusion; frente a la versión corregida, la ventaja es pequeña."

### 12. H2
- **Etiqueta:** H2 · FALSAS ACUSACIONES.
- **Título:** UAFEG acusa a menos legítimos que late fusion.
- **Archivo:** `diapositivas/res_02_h2_falsas_acusaciones`.
- **Tarjetas:**
  - +0.247 menos falsas acusaciones, IC [+0.190, +0.297] (`ev`, `hipotesis.H2`).
  - 0.218 frente a 0.464 (`ev`, `hipotesis.H2.fpr_uafeg` y `.fpr_lf`).
  - DeepSets acierta 0.02 en foto de otro vehículo y 0.11 en inpainting (`rc`, `sistemas.DS_v2.ensemble_final.por_condicion.C2.acierto` y `.C4.acierto`).
- **Veredicto:** Se cumple (p de Holm < 0.001).
- **Decir:** "Con el mismo recall, UAFEG marca a la mitad de legítimos que late fusion. DeepSets acusa menos todavía, pero porque casi no ve las ediciones."

### 13. H3
- **Etiqueta:** H3 · INCERTIDUMBRE.
- **Título:** La incertidumbre no avisa de ediciones nuevas.
- **Archivo:** `diapositivas/res_03_h3_incertidumbre`.
- **Tarjetas:**
  - −0.0004 de AUROC, IC [−0.021, +0.022] (`ev`, `hipotesis.H3`).
  - 0.585 frente a 0.586 (`ev`, `hipotesis.H3.auroc_uafeg` y `.auroc_lf`).
  - TruFor solo llega a 0.945 en la misma edición (`rc`, `forense_por_condicion_final.C10.trufor`).
- **Veredicto:** No se cumple (p de Holm 0.968).
- **Decir:** "La incertidumbre mide la duda entre clases conocidas, no la novedad. Para eso sirve más el propio forense."

### 14. H4
- **Etiqueta:** H4 · ABSTENCIÓN.
- **Título:** UAFEG controla el riesgo, pero deriva demasiado.
- **Archivo:** `diapositivas/res_04_h4_riesgo_cobertura`.
- **Tarjetas:**
  - Riesgo 0.070 en lo decidido, IC [0.059, 0.081] (`ev`, `hipotesis.H4.riesgo_aceptados` e `.ic95_riesgo`).
  - Cobertura 0.587, IC [0.575, 0.599] (`ev`, `hipotesis.H4.cobertura` e `.ic95_cobertura`).
  - Late fusion corregida con riesgo 0.122 (`rc`, `sistemas.LF_v2_corregida.ensemble_final.abstencion_ltt.riesgo_aceptados`).
- **Veredicto:** No se cumple.
- **Decir:** "El riesgo queda bajo el 10 % que pedimos, y solo UAFEG lo logra en el test externo. El precio es que deriva cerca del 40 % de los casos."

### 15. H5
- **Etiqueta:** H5 · FORENSE.
- **Título:** Sumar el detector de inpainting ayuda poco a TruFor.
- **Archivo:** `diapositivas/res_05_h5_forense`.
- **Tarjetas:**
  - +0.017 de AUROC, IC [+0.009, +0.025] (`ev`, `hipotesis.H5`).
  - Detector de inpainting solo 0.936 en inpainting (`ev`, `hipotesis.H5.auroc_inpainting_solo`).
  - El mismo detector 0.496 en copiar y pegar (`rc`, `forense_por_condicion_final.C3.inpainting_v2`).
- **Veredicto:** Se cumple (p de Holm < 0.001).
- **Decir:** "La combinación mejora a TruFor, pero poco: promedia un detector muy bueno en inpainting con otro mejor en todo lo demás."

### 16. Robustez por condición
- **Etiqueta:** ROBUSTEZ · CONDICIONES.
- **Título:** UAFEG falla donde falta una foto de referencia.
- **Archivo:** `diapositivas/res_06_condiciones` y `animaciones/anim_06_condiciones`.
- **Tarjetas:**
  - 0.41 de acierto con foto de otro vehículo (`rc`, `sistemas.UAFEG_v2.ensemble_final.por_condicion.C2.acierto`).
  - 0.77 frente a 0.51 en copiar y pegar, UAFEG y DeepSets (`rc`, `.por_condicion.C3.acierto`).
  - 0.59 en los originales (`rc`, `.por_condicion.C0.acierto`).
- **Veredicto:** descriptivo.
- **Decir:** "Con el mismo relato y cinco fotos, el grafo cambia y la decisión lo sigue. Falla en la foto de otro auto y en copiar y pegar de este caso, y lo mostramos."

### 17. Calibración
- **Etiqueta:** CALIBRACIÓN.
- **Título:** Las probabilidades de UAFEG significan lo que dicen.
- **Archivo:** `diapositivas/res_07_calibracion`.
- **Tarjetas:**
  - ECE 0.037 (`rc`, `sistemas.UAFEG_v2.ic95_final.ece`).
  - ECE 0.131 de late fusion (`rc`, `sistemas.LF_v2.ic95_final.ece`).
  - Brier 0.266, el menor de los nueve (`rc`, `.ic95_final.brier`).
- **Veredicto:** descriptivo.
- **Decir:** "Cuando UAFEG dice 80 %, acierta cerca del 80 %. Late fusion se confía de más."

### 18. Dentro del gate
- **Etiqueta:** DENTRO DEL GATE.
- **Título:** En fotos borrosas el gate baja el peso de los forenses.
- **Archivo:** `diapositivas/res_08_gate`.
- **Tarjetas:**
  - Mediana de g de TruFor de 0.649 a 0.477 (`fd`, `gate.por_tipo.trufor.C0.cuantiles` y `.C9.cuantiles`).
  - Detector de inpainting de 0.708 a 0.637 (`fd`, `gate.por_tipo.inpainting`).
  - 1 de 2 344 observaciones visuales en fotos borrosas (`fd`, `gate.por_tipo.visual.C9.n` y `.C0.n`).
- **Veredicto:** descriptivo.
- **Decir:** "El gate reacciona cuando la foto es mala. En el resto de las condiciones cambia poco, y eso explica por qué UAFEG y UAFEG sin gate quedan tan cerca."

### 19. Fidelidad de la explicación
- **Etiqueta:** FIDELIDAD DE LA EXPLICACIÓN.
- **Título:** La evidencia con mayor g pesa algo más en la decisión.
- **Archivo:** `diapositivas/res_09_fidelidad`.
- **Tarjetas:**
  - 5.9 % de decisiones cambian al quitar la observación de mayor g (`rc`, `fidelidad_final.cambio_decision_top_g`).
  - 4.8 % al quitar una al azar (`rc`, `fidelidad_final.cambio_decision_azar`).
  - 0.030 frente a 0.027 de cambio en P(Sospechoso) (`rc`, `fidelidad_final.delta_p_sus_top_g` y `.delta_p_sus_azar`).
- **Veredicto:** Parcial.
- **Decir:** "Quitar lo que el gate marca como importante cambia más decisiones que quitar algo al azar, pero la diferencia es chica."

### 20. Diagnóstico de late fusion
- **Etiqueta:** DIAGNÓSTICO · LATE FUSION.
- **Título:** Late fusion falla por una columna constante en train.
- **Archivo:** `diapositivas/res_11_diagnostico_late_fusion`.
- **Tarjetas:**
  - 23.3 % de los relatos del test final activan la columna circunstancia (`dg`, `fuera_de_rango_train.B1.circunstancia.frac_fuera_final`).
  - PR-AUC de 0.669 a 0.866 al recortar las entradas al rango de train (`rc`, `sistemas.LF_v2` y `sistemas.LF_v2_corregida`).
  - UAFEG 0.873 sin ninguna corrección (`rc`, `sistemas.UAFEG_v2.ic95_final.pr_auc_suspicious`).
- **Veredicto:** Diagnóstico.
- **Decir:** "Encontramos por qué late fusion se rompe: una columna que nunca vio en train. La corregimos sin reentrenar y queda cerca de UAFEG. Los veredictos se mantienen, pero lo contamos."

### 21. Costo y latencia
- **Etiqueta:** PRODUCTO · COSTO Y LATENCIA.
- **Título:** UAFEG es de los más baratos de operar.
- **Archivo:** `diapositivas/res_12_costo_latencia` y `diagramas/dia_07_despliegue`.
- **Tarjetas:**
  - Costo 0.701 por reclamo; UAFEG sin gate 0.688 (`rc`, `sistemas.<s>.ensemble_final.costo_esperado`).
  - 31 s por reclamo en CPU sin TruFor, 21 s de ellos en el relato (`lat`, `cpu_sin_trufor.segundos_por_reclamo_media` y `.desglose_medio_s.relato_s`).
  - 51 s con TruFor (`lat`, `cpu_con_trufor.segundos_por_reclamo_media`).
- **Veredicto:** descriptivo.
- **Decir:** "Con los costos declarados antes del test, UAFEG y su versión sin gate son los más baratos. La CLI y la demo usan el mismo modelo congelado. En CPU, el relato domina el tiempo."

### 22. Cierre y trabajo futuro
- **Etiqueta:** CONCLUSIÓN.
- **Título:** Una decisión que sabe cuándo no decidir.
- **Archivo:** `diagramas/dia_06_flujo_hitl`.
- **Tarjetas:**
  - 3 de 5 hipótesis se cumplen (`ev`, campo `hipotesis.H<k>.veredicto`).
  - Riesgo 0.080 en lo decidido con el ensemble (`rc`, `sistemas.UAFEG_v2.ensemble_final.abstencion_ltt.riesgo_aceptados`).
  - 60 casos listos para la evaluación con analistas (`review/paquete/casos.json`).
- **Decir:** "UAFEG pesa la evidencia, se calibra y deriva lo dudoso con el riesgo bajo control. Falta lo más importante: probarlo con analistas reales, y la herramienta para hacerlo ya está lista."

## Tablas para el informe

- `tablas/tab_01_principal`: todos los sistemas, con IC 95 % y media ± desviación entre semillas (`rc`).
- `tablas/tab_02_hipotesis`: H1 a H5 con diferencia, IC, p de Holm y veredicto (`ev`).
- `tablas/tab_03_condiciones`: acierto por condición (`rc`).
- `tablas/tab_04_especialistas`: especialistas finales (`esp`).

Las versiones LaTeX están en `results/final/latex/` (`tab_principal.tex`, `tab_hipotesis.tex`, `tab_condiciones.tex` y `tab_especialistas.tex`, más las tablas completas de costo, forenses, percepción perfecta, diagnóstico y latencia).
