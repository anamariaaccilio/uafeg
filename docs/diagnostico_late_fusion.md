# Diagnóstico de late fusion en el test final

Diagnóstico sobre salidas ya calculadas del test final. No elige nada y no cambia los veredictos de H1 a H5. Cada lectura del test queda en `results/test_access_log.json`. Fuente `results/final/diagnostico_late_fusion.json`.

## Qué se revisó

- La distribución de cada entrada de los tres modelos de una sola fuente (texto, imagen y forense) en validación y en el test final (campo `entradas`).
- NaN, valores por defecto, escalas, columnas vacías y especialistas que no corrieron.
- Cada modelo por separado, calibrado en validación (campo `unimodales`), y su acierto por condición.
- Los valores fuera del rango de train de cada columna (campo `fuera_de_rango_train`).

**Qué pasó.** Cada modelo de una sola fuente estandariza sus entradas con (x − media de train) / (desviación de train + 1e-6). Tres columnas del relato (polaridad indeterminada, parte y circunstancia) son constantes en train. En el test final, las plantillas nuevas mencionan circunstancias y la columna circunstancia vale 1 en el 23.3 % de los reclamos (`diagnostico_late_fusion.json`, campo `fuera_de_rango_train.B1.circunstancia`). El modelo de solo texto recibe entonces un valor estandarizado del orden de 10⁶. En validación esa columna nunca se activa.

Por eso solo texto pasa de NLL 0.752 en validación a 4.054 en el test final (campo `unimodales.B1`). Late fusion combina las probabilidades de los tres modelos con pesos elegidos en validación (semilla 0: relato 1.00, imagen 0.75, forense 1.00; semilla 1: relato 1.00, imagen 0.75, forense 1.00; semilla 2: relato 1.00, imagen 1.00, forense 1.00; campo `pesos_late_fusion_validacion`). El relato pesa lo máximo en todas las semillas, así que la fusión hereda el error.

**Corrección.** Recortar las entradas al rango visto en train antes de estandarizar (`UAFEG_FLAT_CLIP`, `experiments/entrenamiento.py`). No se reentrena nada. Solo texto vuelve a NLL 0.807 en el test final y queda igual en validación (0.752; campo `unimodales_corregidos.B1`).

| Late fusion | PR-AUC Sospechoso | NLL | ECE | Falsas acusaciones |
|---|---|---|---|---|
| original | 0.669 [0.661, 0.679] | 2.695 | 0.131 | 0.456 |
| corregida | 0.866 [0.859, 0.873] | 0.484 | 0.035 | 0.251 |

Fuente `resultados_completos.json`, campos `sistemas.LF_v2` y `sistemas.LF_v2_corregida`. UAFEG recibe las mismas columnas y no se rompe, porque su cabeza de boosting no usa columnas que en train son constantes.

## Calibración y acierto de cada modelo

Campo `unimodales.<modelo>.<partición>` (temperatura de validación, semilla 0).

| Modelo | Partición | PR-AUC Sospechoso | NLL | Acierto |
|---|---|---|---|---|
| solo texto | validación | 0.765 | 0.752 | 0.614 |
| solo texto | test final | 0.514 | 4.054 | 0.557 |
| solo imagen | validación | 0.609 | 0.803 | 0.602 |
| solo imagen | test final | 0.515 | 0.986 | 0.563 |
| solo forense | validación | 0.746 | 0.734 | 0.616 |
| solo forense | test final | 0.732 | 0.743 | 0.649 |

Solo imagen y solo forense bajan algo en el test final, en la medida que se espera de un cambio de fuente de fotos, y su NLL sigue cerca de la de validación. Solo texto es el único que se rompe.

## Acierto de solo texto por condición

| Condición | Validación | Test final |
|---|---|---|
| original | 1.000 | 0.748 |
| relato contradice | 1.000 | 0.937 |
| foto de otro vehículo | 0.000 | 0.252 |
| copiar y pegar | 0.000 | 0.257 |
| inpainting | 0.000 | 0.255 |
| edición combinada | 1.000 | 0.935 |
| sin relato | 1.000 | 1.000 |
| sin foto | 0.000 | 0.000 |
| control benigno | 1.000 | 0.748 |
| foto borrosa | 0.000 | 0.000 |

En validación, solo texto acierta todos los originales y controles benignos y nunca acierta la foto de otro vehículo, copiar y pegar ni inpainting, como se espera de un modelo que no ve la foto. En el test final pierde una cuarta parte de los legítimos y gana una cuarta parte de las ediciones. No aprendió nada nuevo: cambia de clase en los reclamos cuya columna circunstancia se activó.

