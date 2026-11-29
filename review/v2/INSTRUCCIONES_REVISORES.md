# Instrucciones para revisores (unos 60 a 90 minutos)

Gracias por participar. Va a revisar 60 reclamos de seguro vehicular. Cada uno tiene un relato del asegurado y una foto, y a veces falta uno de los dos. Los reclamos se construyeron de forma controlada para la tesis: algunas fotos fueron editadas o cambiadas por otras, y algunos relatos contradicen lo que muestra la foto. Su trabajo es decidir, como lo haría un analista, si el reclamo está respaldado, si es sospechoso o si la evidencia no alcanza.

## Antes de empezar

1. En una terminal, dentro de la carpeta `uafeg/`, ejecute `streamlit run review_app/app.py`. Se abre una página en el navegador.
2. En la barra lateral, escriba su identificador de revisor, por ejemplo `revisor_a`. Use siempre el mismo. Si cierra la página, al volver con el mismo identificador continúa donde se quedó.
3. Trabaje solo y no comente los casos con el otro revisor hasta terminar.

## Qué decidir en cada caso

- **Respaldado (Supported):** el relato describe daños que se ven en la foto y no hay señales de edición.
- **Sospechoso (Suspicious):** el relato niega o contradice lo que se ve, la foto parece de otro vehículo o de otro siniestro, o la foto muestra señales de edición (zonas copiadas, borradas o retocadas).
- **Evidencia insuficiente (Insufficient):** falta el relato o la foto, o la foto es tan borrosa que no permite juzgar.

Además:
- **Utilidad de la explicación (1 a 5):** cuánto le ayudó el reporte del sistema (máscaras, mapa forense, afirmaciones, pesos g y explicación) para decidir. 1 = nada, 5 = mucho.
- **¿Derivar a un analista?:** responda «sí» si, en un proceso real, enviaría este caso a una persona antes de pagar o rechazar.
- **Comentario:** opcional. Sirve, por ejemplo, para anotar qué le hizo dudar o qué faltó en la explicación.

## Cómo leer el reporte del sistema

- **Máscaras:** muestran los daños que detectó el sistema. Pueden faltar daños o aparecer detecciones falsas.
- **Mapa forense:** las zonas claras son las que el sistema cree que pudieron editarse.
- **Peso g:** dice cuánto confía el sistema en cada pieza de evidencia (de 0 a 1). Depende de la calidad de la foto, de la confiabilidad medida del especialista y de su incertidumbre.
- **Decisión:** el sistema también puede abstenerse y derivar el caso cuando su incertidumbre es alta.

El sistema se equivoca a veces. Decida con su propio criterio.

## Variante sin reporte (solo si se le pide)

Si la coordinadora se lo indica, haga los primeros 30 casos con la casilla «Mostrar el reporte del sistema» desactivada y los últimos 30 con la casilla activada. Así se puede medir el tiempo con y sin reporte.

## Al terminar

Su archivo queda en `review/v2/respuestas/<su_identificador>.csv`. Envíeselo a la autora, que lo analiza con `python -m experiments.analizar_revision`.
