# Estado del arte 2022–2026 (Fase A2)

Hay 25 referencias nuevas, todas en `docs/referencias.bib`. Cada una se verificó en su página de arXiv o de las actas, comprobando título, autores, año e identificador. Las fichas se escribieron a partir del resumen. Los textos completos no se revisaron línea por línea, así que antes de citar resultados numéricos de un paper hay que leer su PDF. No se incluyó ninguna referencia que no se haya encontrado.

## 1. Verificación multimodal de afirmaciones y de reclamos de seguros

| Referencia | Qué aporta | Qué deja abierto |
|---|---|---|
| Yao et al., SIGIR 2023, Mocheg (arXiv:2205.12487) | Verificación multimodal de extremo a extremo con recuperación de evidencia, etiqueta (support, refute, NEI) y explicación, anotada por periodistas. | El dominio es de noticias. Las explicaciones son textos generados, sin una medida de su fidelidad al modelo. |
| Liu et al., ICLR 2025, MMFakeBench (arXiv:2406.08772) | Benchmark con fuentes mezcladas de distorsión: textual, visual y de consistencia entre modalidades. Muestra que 15 LVLM y 6 detectores fallan cuando no se conoce la fuente. | No modela la confiabilidad por pieza de evidencia ni ofrece abstención con garantías. |
| Asgarian et al., 2023, AutoFraudNet (arXiv:2301.07526) | Fusión multimodal (imágenes, texto y metadatos) para fraude en seguros de auto sobre datos reales, con mejoras en PR-AUC. | Los datos son privados y no reproducibles. La fusión no explica qué evidencia pesa ni cuándo derivar el caso a un humano. |

## 2. Grafos de evidencia

| Referencia | Qué aporta | Qué deja abierto |
|---|---|---|
| MultiKE-GAT, 2024 (arXiv:2407.10474) | Grafo heterogéneo con conocimiento externo multimodal y atención de grafo para verificar hechos. | No incluye incertidumbre por nodo ni calibración. |
| Evidence-Grounded GNN, 2025 (arXiv:2505.18221) | Grafos de evidencia textual y del pie de foto, comparados con un clasificador GAT. | No cubre la integridad de la imagen (forense) ni la calidad de la fuente. |

## 3. Fusión con conciencia de confiabilidad o incertidumbre

| Referencia | Qué aporta | Qué deja abierto |
|---|---|---|
| Han et al., TPAMI 2023, TMC (arXiv:2204.11423) | Fusión de vistas a nivel de evidencia (Dirichlet y Dempster-Shafer) que estima la confiabilidad por muestra y por vista. | La confiabilidad se aprende de extremo a extremo, sin relaciones explícitas entre piezas de evidencia. |
| Discounted Belief Fusion, 2024 (arXiv:2412.18024) | Descuenta modalidades conflictivas o poco confiables dentro de la fusión de creencias. | Se evalúa con ruido sintético en las modalidades, no con manipulación deliberada. |
| Cao et al., ICML 2024, Predictive Dynamic Fusion (arXiv:2406.04802) | Pesos de fusión dinámicos con garantía sobre la cota del error de generalización (Co-Belief). | No aborda abstención ni detección fuera de distribución. |
| Gao et al., 2024, revisión de EDL (arXiv:2409.04720) | Panorama de evidential deep learning y de la cuantificación de incertidumbre: ensembles, bayesianos y métodos aplicados después del entrenamiento. | Señala que la incertidumbre evidencial suele estar mal calibrada sin ajustes adicionales. |

## 4. Forense de imágenes, inpainting y difusión

| Referencia | Qué aporta | Qué deja abierto |
|---|---|---|
| Guillaro et al., CVPR 2023, TruFor (arXiv:2212.10957) | Noiseprint++ y RGB con un mapa de localización, un puntaje global y un mapa de confiabilidad. | No detecta imágenes generadas por completo. En esta tesis rinde poco en el inpainting clásico (AUROC de C4 = 0.544 en validación). |
| Kwon et al., IJCV 2022, CAT-Net v2 (arXiv:2108.12947) | Usa artefactos de compresión JPEG para localizar splicing y copy-move. | Depende de que haya historia JPEG. Las PNG sin recompresión le quitan señal. |
| Ma et al., 2023, IML-ViT (arXiv:2307.14863) | Un ViT puro como referencia para localizar manipulaciones. | Requiere datos de manipulación etiquetados del dominio. |
| Wang et al., ICCV 2023, DIRE (arXiv:2303.09295) | Error de reconstrucción por difusión para detectar imágenes generadas. | Está pensado para imágenes completas generadas, no para ediciones locales pequeñas. |
| Ojha et al., CVPR 2023, UniversalFakeDetect (arXiv:2302.10174) | Un espacio de rasgos fijo (CLIP) con vecino más cercano generaliza a generadores no vistos. | Opera a nivel de imagen completa y no localiza. |
| TGIF, 2024 (arXiv:2407.11566) | Unas 75 000 falsificaciones con inpainting guiado por texto (SD2, SDXL, Firefly) para localización y detección. | Las licencias y el dominio no son vehiculares. |
| COCO-Inpaint, 2025 (arXiv:2504.18361) | Benchmark de detección y localización de inpainting con 258 266 imágenes y 6 modelos. | Muestra que la generalización entre inpainters sigue abierta. |

## 5. Detección de daño vehicular y percepción

| Referencia | Qué aporta | Qué deja abierto |
|---|---|---|
| Wang et al., T-ITS 2023, CarDD (arXiv:2211.00945) | 4 000 imágenes y más de 9 000 instancias en 6 clases de daño elegidas según estadísticas de seguros. Los métodos del estado del arte rinden poco. | Licencia CC BY-NC 4.0. No trae relatos ni reclamos. |
| Khanam y Hussain, 2024, YOLO11 (arXiv:2410.17725) | Describe la arquitectura de YOLO11 (C3k2, C2PSA) para detección y segmentación. | Es una descripción técnica, sin evaluación en daño vehicular. |
| Ravi et al., ICLR 2025, SAM 2 (arXiv:2408.00714) | Segmentación guiada por puntos o cajas, más precisa y 6 veces más rápida que SAM en imágenes. | Segmenta objetos. No sabe qué es daño si no se le indica dónde mirar. |
| Oquab et al., 2023, DINOv2 (arXiv:2304.07193) | Rasgos visuales autosupervisados útiles sin ajuste (aquí se usan para auditar fugas). | — |
| Bai et al., 2025, Qwen2.5-VL (arXiv:2502.13923) | MLLM abierto de 3B, 7B y 72B (aquí se usa para la auditoría automática). | Ningún MLLM cuenta como revisión humana. |

## 6. Predicción conforme, abstención y human-in-the-loop

| Referencia | Qué aporta | Qué deja abierto |
|---|---|---|
| Angelopoulos et al., ICLR 2024, Conformal Risk Control (arXiv:2208.02814) | Controla el valor esperado de una pérdida monótona con un umbral calibrado, con garantía en muestra finita. | Supone intercambiabilidad: bajo cambio de distribución (como el test externo) la garantía no es automática. |
| Hendrickx et al., revisión de clasificación con rechazo (arXiv:2107.11277, revisada en 2024) | Taxonomía de modelos que se abstienen cuando probablemente se equivocan. | Sin estándar para el costo de derivar el caso a un humano. |
| Leitão et al., 2022 (arXiv:2206.13202) | Revisa las limitaciones de learning to defer en la colaboración humano-IA. | Faltan estudios con revisores reales y medidas de carga de trabajo. |
| Lyu et al., Computational Linguistics 2024 (arXiv:2209.11326) | Revisión de más de 110 métodos de explicación desde la fidelidad y de cómo evaluarla (por ejemplo, con pruebas contrafácticas). | La fidelidad de explicaciones basadas en grafos de evidencia multimodal está poco estudiada. |

## Tabla de brecha actualizada

| Capacidad | Mocheg / MMFakeBench | AutoFraudNet | TMC / PDF / DBF | TruFor / IML-ViT | Conformal Risk Control | UAFEG-v2 (esta tesis) |
|---|---|---|---|---|---|---|
| Dominio de reclamos vehiculares | No | Sí (privado) | No | No | No | Sí (benchmark abierto y controlado) |
| Relato + imagen + forense en una sola decisión | Parcial | Sí | Genérico | Solo forense | No | Sí |
| Relaciones explícitas afirmación ↔ observación | Parcial | No | No | No | No | Sí (grafo de evidencia) |
| Confiabilidad por pieza de evidencia | No | No | Sí (por vista) | Mapa de confianza | No | Sí (gate aprendido por nodo) |
| Abstención con garantía de riesgo | No | No | No | No | Sí | Sí (calibrada en validación, H4) |
| Detección de manipulaciones no vistas (OOD) | No | No | Parcial | Parcial | No | Medida (C10, H3) |
| Evaluación en un test externo sellado | No | No | No | Sí | — | Sí (CarDD, Fase F) |
| Revisión humana de las explicaciones | Periodistas (etiquetas) | No | No | No | No | Herramienta lista; respuestas pendientes |
