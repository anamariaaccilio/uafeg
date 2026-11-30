"""Lectura de los resultados finales (solo lectura; no recalcula ninguna métrica)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from experiments.presentacion.estilo import ROOT

RES = ROOT / "results/final"
A = ROOT.parent / "vehicle-claim-verification-baselines"
ORDEN = ("UAFEG_v2", "UAFEG_sin_gate", "LF_v2_corregida", "LF_v2", "DS_v2", "B3", "B2", "B1", "B0")


@lru_cache(None)
def j(nombre: str) -> dict:
    p = RES / nombre
    return json.loads(p.read_text()) if p.exists() else {}


def completos() -> dict:
    return j("resultados_completos.json")


def final() -> dict:
    return j("evaluacion_final.json")


def sistema(s: str) -> dict:
    return completos()["sistemas"][s]


def ic(s: str, m: str):
    d = sistema(s)["ic95_final"][m]
    return d["valor"], d["ic95"][0], d["ic95"][1]


def figuras_datos() -> dict:
    return j("figuras_datos.json")


def latencia() -> dict:
    return j("latencia.json")


def ruta_a(rel: str) -> Path:
    return A / rel
