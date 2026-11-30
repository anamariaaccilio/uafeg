# Experimentos

Se ejecutan como módulos desde la raíz de `uafeg` (`.venv/bin/python -m experiments.<módulo>`) o con los objetivos del `Makefile`.

| Módulo | Función |
|---|---|
| `datos` | Carga los EvidencePackets, construye y codifica los grafos y mantiene sellado el test final (cada lectura se registra). |
| `entrenamiento` | Entrena UAFEG, UAFEG sin gate, DeepSets y los modelos de una sola fuente con varias semillas. |
| `congelar` | Congela la configuración de UAFEG en `configs/uafeg_congelado.yaml` (solo validación). |
| `metricas` | Calibración, incertidumbre, abstención Learn then Test, métricas, costo y bootstrap agrupado. |
| `evaluacion` | Evaluación confirmatoria de H1 a H5 en el test final y late fusion. |
| `resultados_completos` | Todos los sistemas en el test final con ensemble de 3 semillas, fidelidad y forenses por edición. |
| `diagnostico_late_fusion` | Diagnóstico de las entradas de late fusion y corrección por recorte al rango de train. |
| `oraculo` | Percepción perfecta: techo de UAFEG y de late fusion. |
| `figuras_datos` | Datos por caso para las figuras y animaciones (fiabilidad, gate, casos reales). |
| `especialistas` | Resumen versionado de los especialistas. |
| `latencia` | Tiempo y memoria por reclamo de la CLI. |
| `tablas_latex`, `informe`, `reproducir` | Tablas, `RESULTADOS_FINALES.md`, model card y diagnóstico (`make reproduce`). |
| `paquete_revision`, `analizar_revision` | Paquete de 60 casos y análisis de la revisión humana. |
| `presentacion/` | Diapositivas, diagramas, tablas y animaciones de `presentacion/final/` (`make figuras`). |
