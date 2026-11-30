# Data card: benchmark de reclamos vehiculares (v3, v4 y test final externo)

## Qué es

Es un benchmark de reclamos de seguro vehicular controlados. Cada reclamo combina el relato del asegurado y una foto, y viene de una foto real de un vehículo dañado, a la que se aplica una intervención experimental (condiciones C0 a C10). Las etiquetas Supported, Suspicious, Insufficient y OOD indican qué intervención se aplicó. **No son verdad de fraude** ni decisiones de una aseguradora.

## Composición

| Conjunto | Fotos fuente | Origen | Licencia | Uso |
|---|---|---|---|---|
| v3 (congelado) | 807 | Humans in the Loop, *Car Parts and Car Damages* (versión 2) | CC0 | train, validación y test de desarrollo |
| v4 | 805 | v3 sin las 2 fuentes de validación con gemelo en train | CC0 | train y validación de la versión final |
| Test final externo | 349 | Split de test de CarDD (Wang et al., T-ITS 2023), espejo de Kaggle con etiquetas de cajas | CC BY-NC 4.0 | evaluación confirmatoria única |

Condiciones:
- C0: control.
- C1: el relato niega un daño anotado.
- C2: foto de otro vehículo.
- C3: copy-move de 24 px.
- C4: inpainting Telea.
- C5: C3 más relato contradictorio.
- C6: sin relato.
- C7: sin foto.
- C8: controles benignos (JPEG 95, redimensionado 1.25 y recorte del 5 %).
- C9: desenfoque fuerte.
- C10: inversión de color local, nunca vista en entrenamiento.

Los conteos por condición y partición están en `vehicle-claim-verification-baselines/data/qa/auditoria_v2/balance.json` (v3) y en `data/manifests/test_final_externo/qa.json` (test final).

## Cómo se construyó

- Los operadores y parámetros son los de `src/data/benchmark_v3.py` y `src/data/benchmark_external.py`, con semillas fijas.
- El SHA-256 de cada archivo está en `benchmark.lock.json` (v3) y en `benchmark_v2_test.lock.json` (test final).
- En el test final, las regiones de daño son las cajas de CarDD, todas las imágenes se guardan como PNG con compresión 9 y sin metadatos, y los relatos usan plantillas nuevas.

## Calidad y auditoría

La auditoría está en `docs/auditoria_dataset_v2.md`. Es automática y no cuenta como revisión humana. Sus hallazgos:
- 2 fugas entre validación y train, corregidas en la v4;
- un atajo de contenedor que ningún sistema lee, cerrado por construcción en la v4;
- una tasa estimada de anotaciones faltantes de 0.37 %;
- relatos muy plantillados;
- máscaras C4 diminutas en la v3.

## Sesgos y límites

- Las fotos vienen de sitios de subastas y de la web, no de expedientes reales de aseguradoras. Predominan los autos europeos y los fondos de estudio.
- Las manipulaciones son sintéticas y simples (Telea, copy-move e inversión de color). No incluyen inpainting por difusión.
- Los relatos son plantillas en español, sin la variedad del lenguaje real.
- Las plantillas del test final son distintas de las de la v3. Tienen una sola afirmación, no mencionan severidad y sí mencionan circunstancias, algo que nunca aparece en train. Un sistema que no tolera entradas fuera del rango de train puede romperse por eso (`docs/diagnostico_late_fusion.md`).
- En CarDD solo hay cajas. La clase `tire flat` se excluye y `glass shatter` y `lamp broken` se mapean a `broken_part`.

## Usos previstos y no previstos

- **Previsto:** investigación académica sobre la verificación multimodal con incertidumbre.
- **No previsto:** el uso comercial (CarDD es NC) y cualquier decisión sobre reclamos reales sin revisión humana.
