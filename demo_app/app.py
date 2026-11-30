"""Demo web local de UAFEG, versión final (Fase G4).

    streamlit run demo_app/app.py

Sube un relato y una foto, muestra el pipeline paso a paso (especialistas, grafo, gate, decisión) y permite
descargar el reporte HTML. Usa exactamente el modelo congelado (configs/uafeg_v2_frozen.yaml) y la misma lógica que la
CLI (`uafeg verify`).
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uafeg import cli  # noqa: E402

st.set_page_config(page_title="UAFEG: verificación de reclamos", layout="wide")
st.title("Verificación de un reclamo vehicular con UAFEG")
st.caption("Sistema de apoyo a la decisión. La decisión final es de un analista.")

relato = st.text_area("Relato del asegurado", height=100,
                      placeholder="Por ejemplo: Tras el choque, mi vehículo quedó con abolladuras en la puerta.")
foto = st.file_uploader("Foto del vehículo", type=["jpg", "jpeg", "png"])
usar_trufor = st.checkbox("Ejecutar TruFor (en CPU tarda entre 5 y 15 s)", value=False)

if st.button("Verificar", type="primary", disabled=not (relato.strip() or foto)):
    frozen = cli.load_frozen()
    timings = {}
    with tempfile.TemporaryDirectory() as d:
        path = None
        if foto is not None:
            path = Path(d) / foto.name
            path.write_bytes(foto.getvalue())
        with st.status("Ejecutando el pipeline", expanded=True) as status:
            st.write("1. Especialistas: relato (NLI), calidad, detector de daño, forense")
            t0 = time.time()
            packet, rgb = cli.build_packet(relato or None, path, frozen, usar_trufor, timings)
            st.write(f"   listo en {time.time() - t0:.1f} s: {json.dumps(timings)}")
            st.write("2. Grafo de evidencia, gate aprendido y UAFEG (modelo congelado, 1 semilla)")
            out = cli.decide(packet, frozen)
            st.write("3. Calibración y abstención")
            status.update(label="Listo", state="complete")
        c1, c2 = st.columns([3, 2])
        with c1:
            if rgb is not None:
                import base64
                st.image(base64.b64decode(cli.overlay_png(rgb, packet)),
                         caption="Naranja: daños detectados. Violeta: inpainting. Azul: TruFor.")
        with c2:
            dec = out["decision"]
            st.metric("Decisión", "Abstención (derivar)" if dec == "ABSTENCION" else cli.LABEL_ES[dec])
            st.metric("Incertidumbre U", f"{out['incertidumbre_U']:.3f}", help=f"Umbral de abstención τ = {out['tau_U']}")
            st.bar_chart({cli.LABEL_ES[k]: v for k, v in out["probabilidades"].items()})
            st.markdown("**Afirmaciones del relato**")
            for a in (packet.narrative.assertions if packet.narrative else []):
                st.write(f"- {a.damage_type} ({a.polarity}), certeza {1 - a.u:.2f}")
        st.markdown("**Explicación**")
        for line in cli.explain(packet, out):
            st.write("- " + line)
        meta = None
        html_report = cli.report_html(packet, out, rgb, meta, timings)
        st.download_button("Descargar el reporte HTML", html_report, file_name="reporte_uafeg.html", mime="text/html")
