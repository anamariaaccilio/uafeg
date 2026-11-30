# Hipótesis finales de la tesis (preregistro)

Este documento fija las hipótesis finales antes de abrir el test final externo. El commit que lo contiene y su hash quedan registrados en `results/final/preregistro.json`. Después de ese commit no se cambia ninguna definición, umbral, métrica ni sistema.

## Origen de las hipótesis

Algunas hipótesis nacen de observaciones de los experimentos preliminares (la versión v1, evaluada en el test v3).
- En la v1, UAFEG acertó más que late fusion en los reclamos legítimos C0: 0.674 frente a 0.372.
- Su incertidumbre separó mejor la manipulación no vista C10: AUROC de 0.646 frente a 0.571.
- En C4 (inpainting), TruFor casi no detectó nada (AUROC 0.544).

Esas observaciones fueron exploratorias, porque ese test ya se había consultado. El test final externo nunca se consultó y sirve para confirmarlas o refutarlas.

## Datos

- **Test final externo** (`test_final_externo`):
  - Contenido: reclamos C0 a C10 generados con los mismos operadores de la v3 sobre 349 fotos del split de test de CarDD, con licencia CC BY-NC 4.0.
  - Uso previo de esas fotos: solo para medir el detector, nunca para verificar reclamos.
  - Integridad: SHA-256 de todos los archivos en `benchmark_v2_test.lock.json`.
  - Se evalúa una sola vez, en la Fase F.
- **Entrenamiento y selección:** train y validación del benchmark v4 (la v3 con las correcciones de la auditoría).
- **Referencia secundaria:** el test v3 se usa como test de desarrollo.

## Sistemas

Todos los sistemas usan los mismos EvidencePackets v2, con los mismos especialistas y 1 semilla.

- **Candidato UAFEG-v2.** Definido en `configs/uafeg_congelado.yaml`:
  - gate aprendido monótono por tipo de especialista;
  - agregación residual (puntajes con gate, puntajes sin gate y vectores planos por modalidad);
  - rasgos del grafo;
  - cabeza de gradient boosting;
  - 1 semilla (modo ultra rápido);
  - calibración elegida en validación.
  - Especialistas: yolo11l-seg a 640 px, xlm-roberta-large ajustado, TruFor y detector de inpainting v2.
- **Rivales:**
  - **late fusion v2:** B1 relato, B2 visual y fuente, B3 TruFor e inpainting, con pesos en validación;
  - **UAFEG sin gate v2;**
  - **DeepSets v2.**

## Hipótesis

Todas se contrastan sobre el test final externo. El bootstrap está agrupado por imagen fuente, con 1 000 réplicas (modo rápido; ver `docs/decisiones_v2.md`) y semilla 42. Holm se aplica sobre la familia H1 a H5 con α = 0.05. Los p-valores son unilaterales y se calculan como la fracción de réplicas en el lado de la hipótesis nula.

| | Hipótesis | Métrica y prueba | Dirección |
|---|---|---|---|
| **H1** (rendimiento) | UAFEG-v2 no es inferior a late fusion v2 en PR-AUC de Suspicious sobre todo el test final etiquetado (sin C10). | Diferencia Δ = PR-AUC(UAFEG-v2) − PR-AUC(late fusion v2). No inferioridad con margen δ = 0.01: p = P*(Δ* ≤ −0.01). Si la no inferioridad pasa (p de Holm ≤ 0.05), se prueba la superioridad en secuencia fija con p = P*(Δ* ≤ 0), al mismo α y fuera de la familia de Holm. | Δ > −0.01 |
| **H2** (falsas acusaciones) | A igual recall de Suspicious, UAFEG-v2 tiene menor tasa de falsos positivos en reclamos legítimos (C0 y C8) que late fusion v2. | El umbral de Suspicious de cada sistema se fija en validación para igualar el recall de late fusion v2 en validación (su recall con la decisión por argmax). Métrica: FPR = fracción de C0 y C8 marcados Suspicious. Δ = FPR(late fusion) − FPR(UAFEG-v2). p = P*(Δ* ≤ 0). | Δ > 0 |
| **H3** (detectar lo desconocido) | La incertidumbre de UAFEG-v2 separa C10 del resto mejor que la de late fusion v2. | AUROC de U (entropía de la predicción calibrada) para C10 frente a todos los reclamos etiquetados. Δ = AUROC(UAFEG-v2) − AUROC(late fusion v2). p = P*(Δ* ≤ 0). | Δ > 0 |
| **H4** (abstención con garantía) | Con abstención Learn then Test calibrada en validación al nivel α_riesgo = 0.10 (δ = 0.10), el riesgo en lo aceptado de UAFEG-v2 es ≤ 0.10 más la tolerancia de muestreo, y la cobertura es ≥ 0.75. | Riesgo = fracción de errores (argmax ≠ etiqueta) entre los aceptados, sin C10. Tolerancia = 1.645 · √(0.10 · 0.90 / n_aceptados). Se acepta si (a) riesgo ≤ 0.10 + tolerancia y (b) cobertura ≥ 0.75. Para Holm, p = máx(p_a, p_b), con p_a = P*(riesgo* > 0.10 + tolerancia) y p_b = P*(cobertura* < 0.75). | ambas |
| **H5** (forense para inpainting) | El especialista forense v2 mejora el AUROC de C4 frente a TruFor solo. | Puntaje forense combinado = media de los rangos (percentiles en validación) de TruFor y del detector de inpainting v2. AUROC de C4 frente a C0 en el test final. Δ = AUROC(combinado) − AUROC(TruFor). p = P*(Δ* ≤ 0). | Δ > 0 |

## Métricas secundarias

Van fuera de la familia de Holm y se reportan para los 4 sistemas principales (las ablaciones quedan NOT_RUN en modo rápido):
- PR-AUC de Suspicious, Macro-F1, Brier, NLL, ECE y AURC, con IC 95 %;
- por condición (C0 a C10): acierto, PR-AUC frente a los legítimos y ΔM respecto de C0;
- costo operativo: tasa de falsas acusaciones a igual recall, y costo esperado con la matriz declarada en `experiments/metricas.py` (falsa acusación 5, fraude no detectado 10, derivación 1, otro error 2), con sensibilidad sobre una rejilla de 27 matrices;
- abstención: curvas riesgo-cobertura, LTT frente al umbral τU de la v1;
- AUROC de U para C10;
- fidelidad de la explicación (deletion test): cambio de la decisión al quitar la evidencia visual con mayor g frente a quitar una al azar;
- eficiencia: latencia por reclamo, memoria y costo por cada 1 000 reclamos;
- oracle v2: NOT_RUN en modo rápido.

## Reglas

- Los veredictos se reportan tal como salgan. Si una hipótesis se rechaza, se explica con evidencia (oracle v2, análisis por condición) y no se reformula.
- El test de desarrollo (v3) solo sirve como referencia secundaria y para la tabla de versión preliminar frente a versión final.
