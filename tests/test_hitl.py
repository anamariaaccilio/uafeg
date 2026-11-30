"""Revisión humana: el análisis (`make hitl`) y la app de revisión.

Los CSV de prueba se generan al azar en una carpeta temporal de pytest y se borran solos. Nunca se escriben en
review/v2/respuestas/.
"""
import csv
import json
import random
from pathlib import Path

import pytest

from experiments import analizar_revision as A

ROOT = Path(__file__).resolve().parents[1]
RESP = ROOT / "review/v2/respuestas"
LABELS = ["SUPPORTED", "SUSPICIOUS", "INSUFFICIENT"]
needs_pkg = pytest.mark.skipif(not A.PKG.exists(), reason="falta review/v2/paquete/casos.json")


def _snapshot():
    return sorted(p.name for p in RESP.glob("*")) if RESP.exists() else []


def test_kappa_basico():
    assert A.kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert abs(A.kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"])) < 1e-9


def test_sin_csv_queda_pendiente(tmp_path):
    informe = tmp_path / "informe.md"
    informe.write_text("# Informe\n")
    res = A.analyze(tmp_path / "vacio", tmp_path / "out", tmp_path / "fig", [informe])
    assert res["estado"] == "pendiente de revisión humana"
    assert set(res) == {"estado", "nota"}  # sin números
    assert not (tmp_path / "out/latex/tab_revision_humana.tex").exists()
    assert not list((tmp_path).glob("fig/*"))
    texto = informe.read_text()
    assert "Pendiente de revisión humana" in texto and "trabajo futuro" in texto
    # idempotente: la sección se reemplaza, no se duplica
    A.analyze(tmp_path / "vacio", tmp_path / "out", tmp_path / "fig", [informe])
    assert informe.read_text().count(A.BEGIN) == 1


@needs_pkg
def test_csv_al_azar_en_carpeta_temporal(tmp_path):
    antes = _snapshot()
    casos = json.loads(A.PKG.read_text())["casos"]
    rng = random.Random(0)
    resp = tmp_path / "respuestas"
    resp.mkdir()
    for rev in ("prueba_a", "prueba_b"):
        with (resp / f"{rev}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["revisor", "case_id", "etiqueta_revisor", "confianza",
                                               "utilidad_explicacion", "derivaria", "segundos_etiqueta",
                                               "segundos_total", "comentario", "utc"])
            w.writeheader()
            for c in casos:
                w.writerow({"revisor": rev, "case_id": c["case_id"], "etiqueta_revisor": rng.choice(LABELS),
                            "confianza": rng.randint(1, 5), "utilidad_explicacion": rng.randint(1, 5),
                            "derivaria": rng.choice(["sí", "no"]), "segundos_etiqueta": rng.uniform(10, 60),
                            "segundos_total": rng.uniform(60, 120), "comentario": "", "utc": ""})
    informe = tmp_path / "informe.md"
    informe.write_text("# Informe\n")
    res = A.analyze(resp, tmp_path / "out", tmp_path / "fig", [informe])
    assert res["estado"] == "con respuestas humanas"
    assert set(res["por_revisor"]) == {"prueba_a", "prueba_b"}
    for v in res["por_revisor"].values():
        assert v["n_casos"] == len(casos)
        assert 0 <= v["acuerdo_con_verdad"] <= 1 and 0 <= v["acuerdo_con_uafeg_v2"] <= 1
        assert 1 <= v["utilidad_media_explicacion"] <= 5
    assert "prueba_a y prueba_b" in res["entre_revisores"]
    assert -1 <= res["entre_revisores"]["prueba_a y prueba_b"]["kappa_cohen"] <= 1
    assert res["discrepancias_con_uafeg"]
    assert (tmp_path / "out/latex/tab_revision_humana.tex").exists()
    assert (tmp_path / "fig/09_revision_humana.png").exists() and (tmp_path / "fig/09_revision_humana.svg").exists()
    assert "Kappa de Cohen" in informe.read_text()
    assert _snapshot() == antes  # nada se escribió en review/v2/respuestas/


@needs_pkg
def test_app_no_muestra_verdad_ni_decision_en_el_paso_1():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    antes = _snapshot()
    at = AppTest.from_file(str(ROOT / "review_app/app.py"), default_timeout=60).run()
    assert not at.exception
    at.text_input(key="rev").input("zz_prueba_pytest").run()
    assert not at.exception
    caso = json.loads(A.PKG.read_text())["casos"][0]
    visible = " ".join([*(m.value for m in at.markdown), *(m.value for m in at.info), *(m.value for m in at.subheader)])
    assert caso["case_id"] in visible
    assert "Decisión del sistema" not in visible
    assert caso["explicacion"] not in visible
    assert caso["etiqueta_verdadera"] not in visible
    assert len(at.radio) == 1 and len(at.slider) == 1  # solo etiqueta y confianza
    assert _snapshot() == antes
