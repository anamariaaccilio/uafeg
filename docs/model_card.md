# Model card de UAFEG

## Qué es

UAFEG verifica reclamos de seguro vehicular que traen un relato del asegurado y una foto del vehículo. Cuatro especialistas convierten el reclamo en un grafo de evidencia:
- un NLI que extrae afirmaciones del relato;
- un detector de daño YOLO11-seg;
- TruFor y un detector ligero de inpainting como forenses;
- un medidor de calidad de la foto.

Cada pieza de evidencia recibe un peso g aprendido y monótono en su confianza, su calidad, su confiabilidad y su certeza. Una cabeza de gradient boosting combina la rama con gate, los rasgos sin gate y los rasgos del grafo. La salida son las probabilidades de Respaldado, Sospechoso y Evidencia insuficiente, una incertidumbre U y una decisión que puede ser derivar a un analista. La decisión se acompaña de un reporte HTML que explica qué evidencia pesó y por qué.

- Versión congelada: `configs/uafeg_congelado.yaml`, con su SHA-256 en `results/final/preregistro.json`.
- Modelo usado en producto y en las hipótesis: una semilla (la 0), calibrada en validación. Los resultados completos usan el ensemble de 3 semillas.
- Abstención: el umbral de U se elige con Learn then Test (α = 0.10, δ = 0.10) en validación.
- Autora: Ana María Accilio Villanueva (UTEC), 2026.

## Uso previsto

- Investigación académica sobre la verificación multimodal con incertidumbre y abstención.
- Apoyo a un analista humano. UAFEG ordena y explica la evidencia, y deriva los casos inciertos. La decisión final siempre es de una persona.

## Usos no previstos

- Decidir de forma automática el pago o el rechazo de reclamos reales, sin revisión humana.
- Acusar de fraude a una persona. Las etiquetas del benchmark indican qué intervención se aplicó a la foto o al relato, no si hubo fraude.
- Uso comercial. El test final usa CarDD con licencia CC BY-NC 4.0.
- Fotos o relatos muy distintos de los del benchmark, como otros idiomas, motos o videos, sin una nueva validación.
- Manipulaciones por difusión o generadas con IA. UAFEG no se entrenó ni se evaluó con ellas.

## Datos

Los detalles están en `docs/data_card.md`.
- Entrenamiento y validación: benchmark propio con fotos de Humans in the Loop (CC0) y relatos en español generados por plantillas (568 fotos fuente en train y 108 en validación).
- Test final externo: 349 fotos del split de test de CarDD (CC BY-NC 4.0), 4 461 reclamos y plantillas de relato nuevas. Se abrió para la evaluación confirmatoria; cada lectura posterior es un diagnóstico que no eligió nada y queda registrada en `results/test_access_log.json`.

## Métricas

Las cifras de esta sección se regeneran con `make reproduce` desde los JSON de `results/final/`.

<!-- METRICAS_INICIO -->
Test final externo, ensemble de 3 semillas (`results/final/resultados_completos.json`). Los veredictos de las hipótesis son los de la evaluación confirmatoria con una semilla (`results/final/evaluacion_final.json`).

- PR-AUC de Sospechoso 0.873 [0.865, 0.881]; Macro-F1 0.654 [0.641, 0.669]; ECE 0.037; NLL 0.394.
- Falsas acusaciones en legítimos 0.218 [0.188, 0.247]; cobertura de la abstención 0.606 con riesgo en lo decidido 0.080.
- AUROC de U para la edición nunca vista 0.576.

| Condición | original | relato contradice | foto de otro vehículo | copiar y pegar | inpainting | edición combinada | sin relato | sin foto | control benigno | foto borrosa |
|---|---|---|---|---|---|---|---|---|---|---|
| Acierto | 0.593 | 0.946 | 0.413 | 0.766 | 0.540 | 0.979 | 1.000 | 1.000 | 0.732 | 0.997 |

Hipótesis: H1 se cumple, H2 se cumple, H3 no se cumple, H4 no se cumple, H5 se cumple. La sección 4 de `RESULTADOS_FINALES.md` acota el alcance de H1 y H2.
<!-- METRICAS_FIN -->

## Límites

- **Edición nunca vista.** La incertidumbre U separa poco la inversión de color local que no aparece en train (AUROC cercana a 0.58), así que H3 no se cumple.
- **Abstención.** El riesgo en lo aceptado queda por debajo de 0.10 en el test final, algo que late fusion y DeepSets no logran, pero la cobertura es de cerca de 0.60, menor que la buscada. H4 no se cumple.
- **Relatos.** Son plantillas en español, con un vocabulario de daños limitado. Las plantillas del test final son distintas de las de train y cambian las entradas del relato. El diagnóstico de late fusion (`docs/diagnostico_late_fusion.md`) muestra cuánto afecta eso a un sistema que no lo tolera.
- **Consistencia de vehículo.** El benchmark no trae una foto de referencia del vehículo asegurado. Por eso la foto de otro vehículo se detecta solo de forma indirecta.
- **Una semilla.** Las hipótesis usan una semilla por sistema. La variación entre 3 semillas es pequeña y se reporta en `RESULTADOS_FINALES.md`.
- **Latencia.** En CPU, el NLI y TruFor dominan el tiempo por reclamo (`results/final/latencia.json`).

## Sesgos

- Las fotos vienen de sitios de subastas y de la web, no de expedientes de aseguradoras.
- Las manipulaciones son sintéticas y simples: copiar y pegar, inpainting Telea e inversión de color.
- El detector de daño tiene un mAP50 de máscara bajo (0.15 en validación). En clases poco frecuentes falla más, y eso se propaga a las afirmaciones apoyadas o contradichas.
- Un reclamo legítimo con una foto de poca calidad recibe más derivaciones. Eso es deseable para la seguridad, pero cuesta tiempo de un analista.

## Trabajo futuro

- **SAM 2.** La segmentación de las zonas dañadas con SAM 2, para afinar las máscaras del detector y de los forenses, no se implementó y queda como trabajo futuro.
- **Revisión con usuarios reales.** Están listos la herramienta, las instrucciones y el paquete de 60 casos (`make hitl-app`, `make hitl`). La evaluación con analistas queda como trabajo futuro. La auditoría automática con un MLLM (`results/final/auditoria_mllm.json`) no la reemplaza.
- **Consistencia de vehículo.** Comparar la foto con fotos de referencia del vehículo asegurado.
- **Manipulaciones más realistas.** Inpainting por difusión y edición con IA generativa.

## Licencias

- Código: los repositorios todavía no declaran una licencia (no hay archivo `LICENSE`). Elegirla le corresponde a la autora. Hasta entonces, el código se comparte solo para la evaluación académica de la tesis.
- Datos: Humans in the Loop (CC0) para la v3 y la v4, y CarDD (CC BY-NC 4.0) para el test final.
- Modelos de terceros:
  - Ultralytics YOLO11 (AGPL-3.0);
  - TruFor (licencia de investigación de GRIP-UNINA, no comercial);
  - xlm-roberta-large-xnli (MIT, ajustado en train);
  - Qwen2.5-VL-7B-Instruct (Apache-2.0, solo para la auditoría automática).

## Cómo citar

Ver la sección "Cómo citar" del `README.md`.
