# Model card de UAFEG (versión final, v2)

## Qué es

UAFEG verifica reclamos de seguro vehicular que traen un relato del asegurado y una foto del vehículo. Cuatro especialistas convierten el reclamo en un grafo de evidencia:
- un NLI que extrae afirmaciones del relato;
- un detector de daño YOLO11-seg;
- TruFor y un detector ligero de inpainting como forenses;
- un medidor de calidad de la foto.

Cada pieza de evidencia recibe un peso g aprendido y monótono en su confianza, su calidad, su confiabilidad y su certeza. Una cabeza de gradient boosting combina la rama con gate, los rasgos sin gate y los rasgos del grafo. La salida son las probabilidades de Respaldado, Sospechoso y Evidencia insuficiente, una incertidumbre U y una decisión que puede ser derivar a un analista. La decisión se acompaña de un reporte HTML que explica qué evidencia pesó y por qué.

- Versión congelada: `configs/uafeg_v2_frozen.yaml`, con su SHA-256 en `results/v2/preregistro.json`.
- Modelo usado en producto y en las hipótesis: una semilla (la 0), calibrada en validación.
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
- Entrenamiento y validación: benchmark v4, derivado de la v3, con 805 fotos fuente de Humans in the Loop (CC0) y relatos en español generados por plantillas.
- Test de desarrollo: test de la v3, usado solo como referencia durante el desarrollo.
- Test final externo: 349 fotos del split de test de CarDD (CC BY-NC 4.0), 4 461 reclamos y plantillas de relato nuevas. Se abrió una sola vez para la evaluación confirmatoria (`results/test_access_log.json`). Los análisis posteriores son diagnósticos post hoc registrados en el mismo archivo y no eligieron nada.

## Métricas

Las cifras de esta sección se regeneran con `make reproduce` desde los JSON de `results/v2/`.

<!-- METRICAS_INICIO -->
Test final externo, análisis post hoc con ensemble de 3 semillas (`results/v2/resultados_completos.json`). Los veredictos confirmatorios de una semilla están en `results/v2/evaluacion_final.json`.

- PR-AUC de Sospechoso 0.873 [0.865, 0.881]; Macro-F1 0.654 [0.641, 0.669]; ECE 0.037; NLL 0.394.
- Falsas acusaciones en legítimos (C0 y C8) 21.8 %; cobertura de la abstención 0.606 con riesgo en lo aceptado 0.080.
- AUROC de U para la manipulación no vista (C10) 0.576.

| Condición | C0 | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | C9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Acierto | 0.593 | 0.946 | 0.413 | 0.766 | 0.540 | 0.979 | 1.000 | 1.000 | 0.732 | 0.997 |

Hipótesis preregistradas: H1 aceptada, H2 aceptada, H3 rechazada, H4 rechazada, H5 aceptada. La sección 4 de `PARA_INFORME_V2.md` explica por qué la ventaja frente a late fusion es menor de lo que sugiere H1.
<!-- METRICAS_FIN -->

## Límites

- **Imagen y forense.** UAFEG detecta bien la inversión de color local nunca vista (C10) solo en parte. La AUROC de U para C10 queda lejos de 1, y H3 se rechazó.
- **Abstención.** El riesgo en lo aceptado queda por debajo de 0.10 en el test final, algo que late fusion y DeepSets no logran, pero la cobertura es de cerca de 0.60, menor que la buscada. H4 se rechazó.
- **Relatos.** Son plantillas en español, con un vocabulario de daños limitado. El cambio de plantillas entre la v3 y el test final cambia las entradas del relato. El diagnóstico de late fusion (`docs/diagnostico_late_fusion.md`) muestra cuánto afecta eso a un sistema que no lo tolera.
- **Consistencia de vehículo.** El benchmark no trae una foto de referencia del vehículo asegurado. Por eso C2 (foto de otro vehículo) se detecta solo de forma indirecta.
- **Una semilla.** Las hipótesis usan una semilla por sistema. La variación entre semillas se reporta aparte como análisis post hoc con 3 semillas.
- **Latencia.** En CPU, el NLI y TruFor dominan el tiempo por reclamo (`results/v2/latencia.json`).

## Sesgos

- Las fotos vienen de sitios de subastas y de la web, no de expedientes de aseguradoras.
- Las manipulaciones son sintéticas y simples: copy-move, inpainting Telea e inversión de color.
- El detector de daño tiene un mAP50 de máscara bajo (0.15 en validación). En clases poco frecuentes falla más, y eso se propaga a las afirmaciones apoyadas o contradichas.
- Un reclamo legítimo con una foto de poca calidad recibe más derivaciones. Eso es deseable para la seguridad, pero cuesta tiempo de un analista.

## Trabajo futuro

- **SAM 2.** La segmentación de las zonas dañadas con SAM 2, para afinar las máscaras del detector y de los forenses, no se implementó y queda como trabajo futuro.
- **Revisión humana.** Están listos la herramienta, las instrucciones y el paquete de 60 casos (`make hitl-app`, `make hitl`). La revisión con dos personas no se hizo y esta versión no reporta resultados de ella. La auditoría automática con un MLLM (`results/v2/auditoria_mllm.json`) no la reemplaza.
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
