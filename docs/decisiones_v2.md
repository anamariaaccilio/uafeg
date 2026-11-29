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
