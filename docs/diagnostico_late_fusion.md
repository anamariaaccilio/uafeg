# Diagnóstico de late fusion en el test final

Diagnóstico post hoc sobre salidas ya calculadas del test final. No elige nada y no cambia los veredictos preregistrados de H1 a H5. Cada lectura del test final quedó en `results/test_access_log.json` como diagnóstico post hoc. Las cifras salen de `results/v2/diagnostico_late_fusion.json` (`make posthoc` lo regenera) y de `results/v2/resultados_completos.json`.

## Qué se revisó

- La distribución de cada entrada de los tres unimodales (relato, imagen y forense) en validación, test de desarrollo y test final (campo `entradas`).
- NaN, valores por defecto, escalas, columnas vacías y especialistas que no corrieron.
- Cada unimodal por separado, calibrado en validación (campo `unimodales`), y su acierto por condición.
- Los valores fuera del rango de train de cada columna (campo `fuera_de_rango_train`).

**Resultado.** Hay un error de pipeline en late fusion. Cada unimodal estandariza sus entradas planas con (x − media de train) / (desviación de train + 1e-6). Tres columnas del relato (polaridad indeterminada, parte y circunstancia) son constantes en train, así que su desviación es 1e-6. En el test final, las plantillas nuevas mencionan circunstancias y la columna circunstancia vale 1 en el 23.3 % de los reclamos (`diagnostico_late_fusion.json`, campo `fuera_de_rango_train.B1.circunstancia`). El MLP de solo relato recibe entonces un valor estandarizado del orden de 10⁶, muy fuera de lo que vio. En validación y en el test de desarrollo esa columna nunca se activa.

Por eso solo relato pasa de NLL 0.752 en validación a 4.054 en el test final, con PR-AUC de Sospechoso 0.514 (campo `unimodales.B1`). Late fusion multiplica las probabilidades de los unimodales con pesos elegidos en validación por semilla (semilla 0: relato 1.00, imagen 0.75, forense 1.00; semilla 1: relato 1.00, imagen 0.75, forense 1.00; semilla 2: relato 1.00, imagen 1.00, forense 1.00; campo `pesos_late_fusion_validacion`). El relato pesa lo máximo en todas, así que la fusión hereda el error.

**Corrección.** Se recortan las entradas planas al rango visto en train antes de estandarizar (`UAFEG_FLAT_CLIP`, `experiments/v2_train.py`). No se reentrena nada ni se cambia ningún peso. Con eso, solo relato vuelve a NLL 0.807 y PR-AUC 0.733 en el test final, y queda igual en validación (NLL 0.752; campo `unimodales_corregidos.B1`).

| Late fusion | PR-AUC Sospechoso | NLL | ECE | Falsas acusaciones |
|---|---|---|---|---|
| original | 0.669 [0.661, 0.679] | 2.695 | 0.131 | 0.456 |
| corregida (post hoc) | 0.866 [0.859, 0.873] | 0.484 | 0.035 | 0.251 |

Fuente `resultados_completos.json`, campos `sistemas.LF_v2` y `sistemas.LF_v2_corregida` (ensembles de 3 semillas). Los veredictos preregistrados de H1 a H5 se mantienen con late fusion original.

**Lo que se descartó.** No hay NaN en ninguna entrada (campo `entradas.<parte>.<columna>.<partición>.nan`). Los especialistas corrieron en todos los reclamos que tienen su entrada. La fracción con relato, con TruFor y con inpainting es casi la misma en las tres particiones (`hay_relato` 0.912, 0.919 y 0.922; `hay_trufor` y `hay_inpaint` iguales). La fracción con al menos una detección de daño baja de 0.869 a 0.832 (`hay_visual`), porque el detector encuentra daño en menos fotos de CarDD, no porque no haya corrido: la calidad de la fuente se midió en el 92.2 % de los reclamos del test final, igual que el relato. Las escalas son las mismas, con todas las entradas entre 0 y 1.

**Otros cambios de distribución, sin error de pipeline.** Los relatos del test final tienen una sola afirmación (columna `n_afirmaciones/4`, máximo 0.25 frente a 0.5 en validación) y no mencionan severidad. Las regiones de inpainting son mucho más grandes (columna `inpaint_area`, media 0.316 frente a 0.087). UAFEG absorbe estos cambios porque su cabeza de boosting no puede usar una columna que en train es constante.

## Calibración y acierto por unimodal

Campo `unimodales.<unimodal>.<partición>` (temperatura de validación, semilla 0).

| Unimodal | Partición | PR-AUC Sospechoso | NLL | Acierto |
|---|---|---|---|---|
| solo relato | validación | 0.765 | 0.752 | 0.614 |
| solo relato | test de desarrollo | 0.767 | 0.745 | 0.618 |
| solo relato | test final | 0.514 | 4.054 | 0.557 |
| solo imagen | validación | 0.609 | 0.803 | 0.602 |
| solo imagen | test de desarrollo | 0.583 | 0.827 | 0.586 |
| solo imagen | test final | 0.515 | 0.986 | 0.563 |
| solo forense | validación | 0.746 | 0.734 | 0.616 |
| solo forense | test de desarrollo | 0.758 | 0.729 | 0.616 |
| solo forense | test final | 0.732 | 0.743 | 0.649 |

Solo imagen y solo forense bajan algo en el test final, en la medida que se espera de un cambio de fuente de fotos, y su NLL sigue cerca de la de validación. Solo relato es el único que se rompe.

## Acierto de solo relato por condición

| Condición | Validación | Test de desarrollo | Test final |
|---|---|---|---|
| C0 control | 1.000 | 1.000 | 0.748 |
| C1 relato contradice | 1.000 | 1.000 | 0.937 |
| C2 foto de otro vehículo | 0.000 | 0.000 | 0.252 |
| C3 copy-move | 0.000 | 0.000 | 0.257 |
| C4 inpainting | 0.000 | 0.000 | 0.255 |
| C5 combinada | 1.000 | 1.000 | 0.935 |
| C6 sin relato | 1.000 | 1.000 | 1.000 |
| C7 sin foto | 0.000 | 0.000 | 0.000 |
| C8 control benigno | 1.000 | 1.000 | 0.748 |
| C9 foto borrosa | 0.000 | 0.000 | 0.000 |

En validación, solo relato acierta todo C0 y C8 y nunca acierta C2, C3 ni C4, como se espera de un modelo que no ve la foto. En el test final pierde una cuarta parte de C0 y C8 y gana una cuarta parte de C2 a C4. No aprendió nada nuevo. Cambia de clase en los reclamos cuya columna circunstancia se activó, que son cerca de una cuarta parte.

