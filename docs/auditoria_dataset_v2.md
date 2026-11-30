# Auditoría del benchmark v3 (Fase A1)

Esta auditoría es automática. Ninguna parte cuenta como revisión humana. Los números salen de los archivos de `vehicle-claim-verification-baselines/data/qa/auditoria_v2/` (repo A), generados por `scripts/audit_dataset_v2.py`. La inspección visual de recortes y pares la hizo el asistente de IA, y así se declara en `inspeccion_automatica.json`. La v3 no se modificó. Las correcciones van en la v4 (sección final).

## 1. Fugas entre particiones

**Método** (`fugas.json`):
- Se compararon las 807 fotos fuente con pHash de 64 bits (umbral de Hamming ≤ 10), dHash de 128 bits (≤ 12) y coseno entre embeddings DINOv2-small (token CLS, umbral ≥ 0.95).
- Un par es candidato si cumple cualquiera de los tres criterios.

**Resultados:**
- 20 pares candidatos, de los cuales 10 cruzan particiones (`pares_entre_particiones`).
- Mediana del vecino más cercano en otra partición: coseno 0.795. Percentil 99: 0.919 (`vecino_mas_cercano_otra_particion`).

**Inspección visual de los 10 pares** (`inspeccion_automatica.json`, campo `fugas_pares_entre_particiones`):
- **2 son fugas reales.** Es el mismo vehículo, en la misma escena y con otra toma: `Car damages 1180` (validación) con `495` (train), y `1160` (validación) con `1188` (train).
- Los otros 8 son vehículos distintos fotografiados sobre el mismo fondo de estudio.
- **Ningún par toca la partición de test.**

**Consecuencia.** La selección de modelos en validación de la versión preliminar pudo beneficiarse levemente de esas 2 fuentes, que aportan 24 de los 1 256 reclamos de validación. El test de desarrollo no está afectado.

## 2. Calidad de etiquetas

**Método** (`etiquetas.json`):
- Se cruzó cada anotación con las detecciones del detector yolo11m post hoc.
- Se consideran fuera de muestra las 239 fotos de validación y test, con 2 715 objetos anotados.
- Señales:
  - objeto anotado sin detección de su clase con IoU ≥ 0.3;
  - detección con confianza ≥ 0.6 sin ningún objeto anotado con IoU ≥ 0.3;
  - conflicto de clase con confianza alta.
- Se generó una muestra de 24 fotos para inspección (`inspeccion/`), mitad con más señales y mitad al azar.

**Resultados:**
- El 81 % de los objetos anotados fuera de muestra no tiene detección de su misma clase (`fuera_de_muestra.frac_gt_sin_deteccion_misma_clase` = 0.814). Esto refleja sobre todo la debilidad del detector: en las fotos inspeccionadas, los polígonos anotados coinciden con daños visibles.
- **Detecciones confiadas sin anotación.** Son 55 y se inspeccionaron una por una sobre recortes (`inspeccion_automatica.json`, campo `detecciones_confiadas_sin_anotacion`):
  - 26 son falsos positivos del detector: rueda, parrilla, patente, línea de carrocería, ventana;
  - 19 caen sobre una zona ya anotada con otra granularidad, por ejemplo una caja que cubre todo el frente frente a polígonos por pieza;
  - 10 parecen daños reales sin anotar, casi todos rayones finos.
- **Tasa estimada de anotaciones faltantes:** 10 / 2 715 = **0.37 %** de los objetos (`tasa_estimada_anotacion_faltante`). Es una cota inferior, porque el detector solo propone parte de los daños.
- **Conflictos de clase confiados:** 14 en validación y test (`fuera_de_muestra.conflictos_de_clase_confiados`). Se reportan sin juicio.
- **Por qué no cleanlab:** se descartó por falta de probabilidades fuera de muestra por objeto para train. Las pérdidas por ejemplo del detector no se guardaron en Kaggle.

**Consecuencia.** El ruido de anotación detectable es bajo y no explica el mAP bajo del detector (0.118 a 0.141 en validación). La causa principal es la dificultad de la tarea: 8 clases finas, objetos pequeños y 568 fotos de train.

## 3. Atajos (shortcut audit)

**Método** (`atajos.json`):
- Se entrenaron modelos triviales (gradient boosting) solo con metadatos y se evaluaron en validación, prediciendo la condición (10 clases sin C10) y la clase (3).
- Grupos de rasgos:
  - contenedor: tamaño, bytes por píxel, extensión, chunks PNG, EXIF;
  - geometría;
  - longitud del relato;
  - presencia de modalidades.

| Rasgos | Exactitud balanceada para la condición (azar 0.10) | Exactitud balanceada para la clase (azar 0.33) |
|---|---|---|
| Contenedor | 0.435 | 0.665 |
| Geometría | 0.209 | 0.581 |
| Longitud del relato | 0.215 | 0.495 |
| Presencia de modalidades | 0.300 | 0.609 |
| Todos los metadatos | 0.599 | 0.844 |

**Pruebas dirigidas:**
- **Editada (C3 a C5) frente a original (C0, C1, C6), solo con el contenedor:** exactitud 1.000 (`dirigida_editada_vs_original`). Las fotos editadas se guardaron como PNG con compresión 9, con una mediana de 1.41 bytes por píxel. Las originales tienen una mediana de 2.08 bytes por píxel y 81 de ellas son JPEG (`contenedor_por_condicion`).
- **C8 frente a original:** 0.970.

**Hay un atajo real en el contenedor.** Que el sistema lo pueda usar depende de lo que lea:
- El tamaño y el formato del archivo se guardan en `ImageQuality` del EvidencePacket.
- El grafo (`uafeg.thesis_graph`), los baselines planos (`flat_features`) y las reglas B0 no los leen (`consumo_por_sistemas`, y `b0_usa_tamano` = false).
- Los especialistas ven solo píxeles decodificados.
- Por lo tanto, ningún resultado de la versión preliminar depende de este atajo. Aun así, el canal estaba abierto.

**Presencia de modalidades.** Su señal (0.609 para la clase) es parte del diseño. C6 y C7 quitan una modalidad y su etiqueta es Insufficient. No es un atajo.

**Geometría.** El 0.73 de exactitud para C8 frente a original es inherente al control benigno: recortar y redimensionar cambia el tamaño. En el grafo, el sistema solo ve la resolución como factor de calidad q.

## 4. Balance

Fuente: `balance.json`.

- **Clases por partición:**
  - train: 2 272 Supported, 2 840 Suspicious y 1 316 Insufficient;
  - validación: 440, 550 y 266;
  - test: 516, 645 y 301, más 129 OOD.
- **Condiciones:** las particiones son equilibradas por diseño. C8 tiene el triple de reclamos (JPEG, redimensionado y recorte). C9 solo tiene las fotos que pasan el criterio de desenfoque: 180, 46 y 43.
- **Tipos de daño de las fuentes:** son homogéneos entre particiones (χ² = 6.04, gl = 14, p = 0.965).
- **Objetos por clase:** no son homogéneos (χ² = 55.8, p < 10⁻⁶). El test tiene proporcionalmente más `scratch` y menos `paint_chip`. Se reporta como limitación para el mAP por clase.
- **`crack` es escaso:** 51 objetos en train, 14 en validación y 11 en test.

## 5. Relatos

Fuente: `relatos.json`.

- 8 468 relatos, 960 textos únicos, 128 plantillas y 256 esqueletos. Hay 46 tipos de daño expresados.
- La razón tipo/token es 0.00035.
- 120 de los 240 textos únicos de test, y 102 de los 200 de validación, aparecen literalmente en train.
- **Los relatos están muy plantillados.** El especialista narrativo de la versión preliminar es NLI zero-shot (no entrenado en estas plantillas), así que no pudo memorizarlas. Un especialista ajustado sí podría.

## 5b. Tamaño de las manipulaciones locales

Las regiones editadas de C4 y C10 son el polígono anotado más pequeño de cada foto (`mask_selection` en `manifest.jsonl`). En C4, la máscara tiene una mediana de 86 píxeles (percentiles 10 y 90: 16 y 894), es decir, unos 9 × 9 píxeles. La fracción de la imagen que cambia tiene una mediana de 0.00027. Ese tamaño explica en buena parte que TruFor no detecte el inpainting de C4 (AUROC 0.544 en validación): el inpainting de v3 casi no deja huella. En el test final externo, las regiones son cajas de CarDD, que son mucho más grandes, así que C4 es más visible ahí. Este cambio de distribución se declara en la tesis.

## 6. Correcciones en la v4 (sin tocar la v3)

La v4 se define en `vehicle-claim-verification-baselines/configs/benchmark_v4.yaml` y la aplica la construcción de los EvidencePackets v2.

1. **Fugas.** Las 2 fuentes de validación con gemelo en train (`Car damages 1180` y `1160`) y todos sus reclamos salen de validación. No se mueven a train, para no cambiar el entrenamiento del detector.
2. **Contenedor.**
   - Los campos `file_size_bytes` y `file_format` de `ImageQuality` quedan en nulo en los packets v2, así que el canal se cierra por construcción.
   - Un test verifica que ningún rasgo del grafo v2 dependa del contenedor.
   - El test final externo se genera con un contenedor único: PNG con compresión 9, sin metadatos, incluida la foto original de C0.
3. **Relatos.**
   - Las afirmaciones de train se amplían con paráfrasis controladas, generadas por reglas (sinónimos de verbo, orden y conectores), para el ajuste del NLI.
   - El test final usa plantillas nuevas (prefijos, sufijos y formas de negación) que no aparecen en train, validación ni el test de desarrollo. Así se mide si el especialista generaliza más allá de las plantillas.
4. **Etiquetas.** No se corrigen anotaciones de la v3: la tasa estimada de error es baja (0.37 %) y corregirla requeriría revisión humana. Las 10 posibles anotaciones faltantes quedan listadas para la autora.
