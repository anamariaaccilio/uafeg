"""Análisis de la revisión humana (Fase G3).

    python -m experiments.analizar_revision

Lee review/v2/respuestas/*.csv (un archivo por revisor humano) y el paquete review/v2/paquete/casos.json.
Calcula kappa de Cohen entre revisores, acuerdo de cada revisor con la etiqueta verdadera y con UAFEG-v2,
utilidad media de las explicaciones y tiempo por caso con y sin reporte. Si no hay respuestas humanas, escribe
"pendiente de revisión humana" y no genera ningún número. Las respuestas de modelos (auditoría automática) viven
en review/v2/auditoria_automatica/ y nunca se leen aquí.
"""
from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESP = ROOT / "review/v2/respuestas"
PKG = ROOT / "review/v2/paquete/casos.json"
OUT = ROOT / "results/v2/revision_humana.json"


def cohen_kappa(a: list, b: list) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def main() -> int:
    files = sorted(RESP.glob("*.csv")) if RESP.exists() else []
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if not files:
        OUT.write_text(json.dumps({"estado": "pendiente de revisión humana",
                                   "nota": "no hay CSV de revisores humanos en review/v2/respuestas/"}, indent=1,
                                  ensure_ascii=False) + "\n")
        print("pendiente de revisión humana")
        return 0
    cases = {c["case_id"]: c for c in json.loads(PKG.read_text())["casos"]}
    answers = {}
    for f in files:
        with f.open() as fh:
            answers[f.stem] = {r["case_id"]: r for r in csv.DictReader(fh)}
    out = {"estado": "con respuestas humanas", "revisores": sorted(answers), "por_revisor": {}, "entre_revisores": {}}
    for rev, rows in answers.items():
        ids = [i for i in rows if i in cases]
        verdad = [cases[i]["etiqueta_verdadera"] for i in ids]
        sistema = [cases[i]["decision_codigo"] for i in ids]
        mine = [rows[i]["etiqueta_revisor"] for i in ids]
        util = [int(rows[i]["utilidad_explicacion"]) for i in ids if rows[i]["utilidad_explicacion"]]
        t_con = [float(rows[i]["segundos"]) for i in ids if rows[i]["con_reporte"] == "1"]
        t_sin = [float(rows[i]["segundos"]) for i in ids if rows[i]["con_reporte"] == "0"]
        out["por_revisor"][rev] = {
            "n_casos": len(ids),
            "acuerdo_con_verdad": sum(a == b for a, b in zip(mine, verdad)) / len(ids) if ids else None,
            "kappa_con_verdad": cohen_kappa(mine, verdad) if ids else None,
            "acuerdo_con_uafeg_v2": sum(a == b for a, b in zip(mine, sistema)) / len(ids) if ids else None,
            "utilidad_media_explicacion": sum(util) / len(util) if util else None,
            "segundos_por_caso_con_reporte": sum(t_con) / len(t_con) if t_con else None,
            "segundos_por_caso_sin_reporte": sum(t_sin) / len(t_sin) if t_sin else None,
            "acuerdo_derivar_frac": sum(rows[i]["acuerdo_derivar"] == "sí" for i in ids) / len(ids) if ids else None}
    for a, b in combinations(sorted(answers), 2):
        common = sorted(set(answers[a]) & set(answers[b]) & set(cases))
        if common:
            out["entre_revisores"][f"{a}~{b}"] = {
                "n_comunes": len(common),
                "kappa_cohen": cohen_kappa([answers[a][i]["etiqueta_revisor"] for i in common],
                                           [answers[b][i]["etiqueta_revisor"] for i in common])}
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
