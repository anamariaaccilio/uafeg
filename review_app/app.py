"""Herramienta local de revisión human-in-the-loop (Fase G1).

    streamlit run review_app/app.py

Lee el paquete de casos `review/v2/paquete/casos.json` (generado por experiments.v2_review_package) y, por caso,
muestra la foto con las máscaras del detector, el mapa forense, el relato con sus afirmaciones, el grafo con el
peso g de cada pieza de evidencia, las probabilidades, la decisión o abstención y su explicación.
El revisor marca su etiqueta, la utilidad de la explicación (1 a 5), si está de acuerdo con derivar el caso y un
comentario; el tiempo por caso se mide solo. Cada revisor tiene su CSV en `review/v2/respuestas/<revisor>.csv`.
Ningún modelo cuenta como revisor humano.
"""
from __future__ import annotations

import csv
import json
import re
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "review/v2/paquete"
OUT = ROOT / "review/v2/respuestas"
FIELDS = ["revisor", "case_id", "etiqueta_revisor", "utilidad_explicacion", "acuerdo_derivar", "segundos",
          "comentario", "con_reporte", "utc"]
LABELS = {"SUPPORTED": "Respaldado (Supported)", "SUSPICIOUS": "Sospechoso (Suspicious)",
          "INSUFFICIENT": "Evidencia insuficiente (Insufficient)"}

st.set_page_config(page_title="Revisión de reclamos", layout="wide")


@st.cache_data
def load_cases():
    p = PKG / "casos.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def done_ids(path: Path) -> set:
    if not path.exists():
        return set()
    with path.open() as fh:
        return {r["case_id"] for r in csv.DictReader(fh)}


def save(path: Path, row: dict):
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


cases = load_cases()
st.title("Revisión de reclamos vehiculares")
if cases is None:
    st.error("No existe review/v2/paquete/casos.json. Genere el paquete con `python -m experiments.v2_review_package`.")
    st.stop()

with st.sidebar:
    name = st.text_input("Su identificador de revisor (sin espacios)", key="rev")
    con_reporte = st.checkbox("Mostrar el reporte del sistema", value=True,
                              help="Las instrucciones indican cuándo desactivarlo (primera mitad sin reporte, si se pide).")
    st.caption("Las respuestas se guardan en review/v2/respuestas/<revisor>.csv")
if not name or not re.fullmatch(r"[A-Za-z0-9_\-]{2,32}", name):
    st.info("Escriba su identificador de revisor para empezar (letras, números, guion o guion bajo).")
    st.stop()
path = OUT / f"{name}.csv"
done = done_ids(path)
pending = [c for c in cases["casos"] if c["case_id"] not in done]
st.sidebar.progress(len(done) / len(cases["casos"]), text=f"{len(done)} de {len(cases['casos'])} casos")
if not pending:
    st.success("Terminó todos los casos. Gracias.")
    st.stop()
case = pending[0]
if st.session_state.get("case") != case["case_id"]:
    st.session_state["case"], st.session_state["t0"] = case["case_id"], time.time()

st.subheader(f"Caso {case['case_id']}")
left, right = st.columns([3, 2])
with left:
    if case.get("foto"):
        st.image(str(PKG / case["foto"]), caption="Foto del reclamo" + (" con las máscaras del detector" if con_reporte else ""))
        if con_reporte and case.get("foto_mascaras"):
            st.image(str(PKG / case["foto_mascaras"]), caption="Daños detectados (máscaras)")
        if con_reporte and case.get("mapa_forense"):
            st.image(str(PKG / case["mapa_forense"]), caption="Mapa forense (zonas posiblemente editadas)")
    else:
        st.warning("El reclamo no trae foto.")
with right:
    st.markdown("**Relato del asegurado**")
    st.write(case.get("relato") or "_El reclamo no trae relato._")
    if con_reporte:
        st.markdown("**Afirmaciones extraídas del relato**")
        for a in case.get("afirmaciones", []):
            st.write(f"- {a['tipo']} ({a['polaridad']}), certeza {a['certeza']:.2f}")
        st.markdown("**Evidencia y su peso g en la decisión**")
        st.dataframe(case.get("evidencia", []), hide_index=True)
        if case.get("grafo"):
            st.image(str(PKG / case["grafo"]), caption="Grafo de evidencia (grosor = peso g)")
        st.markdown("**Probabilidades**")
        st.bar_chart(case["probabilidades"])
        st.markdown(f"**Decisión del sistema:** {case['decision']}")
        st.info(case["explicacion"])

st.divider()
with st.form("respuesta", clear_on_submit=True):
    etiqueta = st.radio("Su decisión sobre el reclamo", list(LABELS), format_func=LABELS.get, horizontal=True)
    utilidad = st.slider("¿Qué tan útil fue la explicación del sistema? (1 = nada, 5 = mucho)", 1, 5, 3,
                         disabled=not con_reporte)
    derivar = st.radio("¿Estaría de acuerdo con derivar este caso a un analista?", ["sí", "no"], horizontal=True)
    comentario = st.text_area("Comentario (opcional)")
    if st.form_submit_button("Guardar y pasar al siguiente"):
        save(path, {"revisor": name, "case_id": case["case_id"], "etiqueta_revisor": etiqueta,
                    "utilidad_explicacion": utilidad if con_reporte else "", "acuerdo_derivar": derivar,
                    "segundos": round(time.time() - st.session_state["t0"], 1), "comentario": comentario.replace("\n", " "),
                    "con_reporte": int(con_reporte), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        st.rerun()
