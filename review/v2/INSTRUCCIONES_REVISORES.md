# Instrucciones para revisores (entre 60 y 90 minutos)

Gracias por participar. Va a revisar 60 reclamos de seguro vehicular. Cada uno tiene una foto del vehículo y el relato del asegurado, y a veces falta uno de los dos. Los reclamos se armaron para la tesis: en algunos la foto se editó o se cambió por otra, y en otros el relato contradice lo que se ve. Usted decide, como lo haría un analista, qué hacer con cada reclamo.

## Cómo empezar

1. En una terminal, dentro de la carpeta `uafeg/`, escriba `make hitl-app` (o `streamlit run review_app/app.py`). Se abre una página en el navegador.
2. En la barra lateral, escriba su nombre de revisor, por ejemplo `revisor_a`. Use siempre el mismo. Si cierra la página, al volver con ese nombre sigue donde se quedó.
3. Trabaje solo y no hable de los casos con el otro revisor hasta terminar.

## Qué significa cada etiqueta

- **Respaldado (Supported):** el relato describe daños que se ven en la foto y no hay señales de edición.
- **Sospechoso (Suspicious):** el relato niega o contradice lo que se ve, la foto parece de otro vehículo, o se notan zonas copiadas, borradas o retocadas.
- **Evidencia insuficiente (Insufficient):** falta el relato o la foto, o la foto es tan borrosa que no permite juzgar.

## Los dos pasos de cada caso

**Paso 1. Su decisión, sin ayuda.** Mire la foto y lea el relato. Marque su etiqueta y qué tan seguro está (de 1 a 5). En este paso no verá lo que opina el sistema.

**Paso 2. El reporte del sistema.** Después de guardar su decisión, aparece el reporte:
- daños detectados (en naranja) y zonas que los forenses creen editadas (en violeta y azul);
- afirmaciones que el sistema leyó en el relato;
- el peso g de cada pieza de evidencia, de 0 a 1, que dice cuánto confía el sistema en ella;
- probabilidades, la decisión del sistema y su explicación.

Su decisión del paso 1 no se puede cambiar. Marque además:
- qué tan útil le fue la explicación (1 = nada, 5 = mucho);
- si derivaría el caso a un analista antes de pagar o rechazar;
- un comentario, si quiere (por ejemplo, qué le hizo dudar).

El sistema se equivoca a veces. Su opinión vale por sí misma. El tiempo se mide solo; no hace falta apurarse.

## Al terminar

Sus respuestas quedan en `review/v2/respuestas/<su_nombre>.csv`. Avísele a la autora, que las analiza con `make hitl`.
