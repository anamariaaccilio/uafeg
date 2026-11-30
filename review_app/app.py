"""Herramienta local de revisión human-in-the-loop.

    streamlit run review_app/app.py        (o: make hitl-app)

Lee el paquete `review/v2/paquete/casos.json` (60 casos del test final, estratificados por condición y por acierto,
error o abstención de UAFEG-v2). Cada caso tiene dos pasos:
  1. El revisor ve solo la foto y el relato, y marca su etiqueta y su confianza (1 a 5). No ve la etiqueta verdadera
     ni la decisión de UAFEG.
  2. Recién entonces ve el reporte del sistema (máscaras, zonas forenses, afirmaciones, peso g de cada pieza,
     probabilidades, decisión y explicación) y marca la utilidad de la explicación (1 a 5), si derivaría el caso y un
     comentario.
El tiempo se mide solo (paso 1 y total). Cada revisor tiene su CSV en `review/v2/respuestas/<revisor>.csv`; al volver
con el mismo nombre, sigue donde se quedó. Ningún modelo cuenta como revisor humano.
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
FIELDS = ["revisor", "case_id", "etiqueta_revisor", "confianza", "utilidad_explicacion", "derivaria", "segundos_etiqueta",
          "segundos_total", "comentario", "utc"]
LABELS = {"SUPPORTED": "Respaldado (Supported)", "SUSPICIOUS": "Sospechoso (Suspicious)",
          "INSUFFICIENT": "Evidencia insuficiente (Insufficient)"}

st.set_page_config(page_title="Revisión de reclamos", layout="wide")


@st.cache_data
def load_cases():
    p = PKG / "casos.json"
    return json.loads(p.read_text()) if p.exists() else None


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
    st.error("No existe review/v2/paquete/casos.json. Genérelo con `python -m experiments.v2_review_package`.")
    st.stop()
with st.sidebar:
    name = st.text_input("Su nombre de revisor (sin espacios)", key="rev")
    st.caption("Las respuestas se guardan en review/v2/respuestas/<nombre>.csv")
if not name or not re.fullmatch(r"[A-Za-z0-9_\-]{2,32}", name):
    st.info("Escriba su nombre de revisor para empezar (letras, números, guion o guion bajo).")
    st.stop()
path = OUT / f"{name}.csv"
done = done_ids(path)
pending = [c for c in cases["casos"] if c["case_id"] not in done]
st.sidebar.progress(len(done) / len(cases["casos"]), text=f"{len(done)} de {len(cases['casos'])} casos")
if not pending:
    st.success("Terminó todos los casos. Gracias.")
    st.stop()
case = pending[0]
ss = st.session_state
if ss.get("case") != case["case_id"]:
    ss.update(case=case["case_id"], t0=time.time(), paso=1, etiqueta=None, confianza=None, t_etiqueta=None)

st.subheader(f"Caso {case['case_id']}")
left, right = st.columns([3, 2])
with left:
    if case.get("foto"):
        st.image(str(PKG / case["foto"]), caption="Foto del reclamo")
    else:
        st.warning("El reclamo no trae foto.")
with right:
    st.markdown("**Relato del asegurado**")
    st.write(case.get("relato") or "_El reclamo no trae relato._")

if ss.paso == 1:
    st.divider()
    with st.form("paso1"):
        etiqueta = st.radio("Paso 1. Su decisión sobre el reclamo", list(LABELS), format_func=LABELS.get, horizontal=True)
        confianza = st.slider("¿Qué tan seguro está? (1 = nada, 5 = totalmente)", 1, 5, 3)
        if st.form_submit_button("Guardar mi decisión y ver el reporte del sistema"):
            ss.update(paso=2, etiqueta=etiqueta, confianza=confianza, t_etiqueta=round(time.time() - ss.t0, 1))
            st.rerun()
    st.stop()

st.divider()
st.markdown(f"Su decisión: **{LABELS[ss.etiqueta]}** (confianza {ss.confianza}). Ahora puede ver el reporte del sistema.")
c1, c2 = st.columns([3, 2])
with c1:
    if case.get("foto_mascaras"):
        st.image(str(PKG / case["foto_mascaras"]),
                 caption="Naranja: daños detectados. Violeta y azul: zonas que los forenses marcan como posiblemente editadas.")
with c2:
    st.markdown("**Afirmaciones extraídas del relato**")
    for a in case.get("afirmaciones", []):
        st.write(f"- {a['tipo']} ({a['polaridad']}), certeza {a['certeza']:.2f}")
    st.markdown("**Evidencia y su peso g en la decisión**")
    st.dataframe(case.get("evidencia", []), hide_index=True)
    st.markdown("**Probabilidades**")
    st.bar_chart(case["probabilidades"])
    st.markdown(f"**Decisión del sistema:** {case['decision']}")
    st.info(case["explicacion"])
with st.form("paso2", clear_on_submit=True):
    utilidad = st.slider("Paso 2. ¿Qué tan útil fue la explicación del sistema? (1 = nada, 5 = mucho)", 1, 5, 3)
    derivar = st.radio("¿Derivaría este caso a un analista antes de pagar o rechazar?", ["sí", "no"], horizontal=True)
    comentario = st.text_area("Comentario (opcional)")
    if st.form_submit_button("Guardar y pasar al siguiente caso"):
        save(path, {"revisor": name, "case_id": case["case_id"], "etiqueta_revisor": ss.etiqueta, "confianza": ss.confianza,
                    "utilidad_explicacion": utilidad, "derivaria": derivar, "segundos_etiqueta": ss.t_etiqueta,
                    "segundos_total": round(time.time() - ss.t0, 1), "comentario": comentario.replace("\n", " "),
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        ss.case = None
        st.rerun()
