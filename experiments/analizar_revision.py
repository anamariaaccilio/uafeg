"""Análisis de la revisión humana (lo llama `make hitl`).

    python -m experiments.analizar_revision [--respuestas DIR] [--salida DIR]

Lee los CSV de revisores humanos (por defecto review/respuestas/*.csv) y el paquete review/paquete/casos.json.
Calcula, por revisor: acuerdo y kappa con la etiqueta verdadera, acuerdo con UAFEG, confianza media, utilidad
media de la explicación, tiempo por caso (hasta la etiqueta y total) y fracción de casos que derivaría; entre
revisores: kappa de Cohen (si hay 2 o más); y la lista de casos en que humanos y sistema discrepan.
Escribe results/final/revision_humana.json, results/final/latex/tab_revision_humana.tex,
presentacion/final/graficos/revision_humana.{png,svg} y actualiza la sección «Revisión humana» de RESULTADOS_FINALES.md
(carpeta padre y uafeg/docs). Sin CSV humanos escribe «pendiente de revisión humana» y no genera números.
La auditoría automática con MLLM vive aparte (results/final/auditoria_mllm.json) y nunca se lee aquí.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "review/paquete/casos.json"
BEGIN, END = "<!-- REVISION_HUMANA_INICIO -->", "<!-- REVISION_HUMANA_FIN -->"
ES = {"SUPPORTED": "Respaldado", "SUSPICIOUS": "Sospechoso", "INSUFFICIENT": "Insuficiente"}


def kappa(a: list, b: list) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


def mean(v):
    return sum(v) / len(v) if v else None


def update_report(section: str, informes: list[Path]):
    for p in informes:
        if not p.exists():
            continue
        s = p.read_text()
        block = f"{BEGIN}\n{section}\n{END}"
        if BEGIN in s and END in s:
            s = s[: s.index(BEGIN)] + block + s[s.index(END) + len(END):]
        else:
            s = s.rstrip() + "\n\n## Revisión humana\n\n" + block + "\n"
        p.write_text(s)


def analyze(resp_dir: Path, out_dir: Path, fig_dir: Path, informes: list[Path]) -> dict:
    files = sorted(resp_dir.glob("*.csv")) if resp_dir.exists() else []
    out_dir.mkdir(parents=True, exist_ok=True)
    if not files:
        res = {"estado": "pendiente de revisión humana", "nota": f"no hay CSV de revisores humanos en {resp_dir.name}/"}
        (out_dir / "revision_humana.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
        update_report("Pendiente de revisión humana. La revisión con personas queda como trabajo futuro y esta tesis no "
                      "reporta ningún resultado de ella. Están listos la herramienta (`make hitl-app`), las "
                      "instrucciones (`uafeg/review/INSTRUCCIONES_REVISORES.md`), el paquete de 60 casos del test "
                      "final y el análisis (`make hitl`). Cuando dos personas completen la revisión, `make hitl` "
                      "llenará esta sección con el acuerdo, el kappa de Cohen, la utilidad de la explicación y el "
                      "tiempo por caso. La auditoría automática con MLLM (`results/final/auditoria_mllm.json`) no "
                      "reemplaza a esta revisión.", informes)
        print("pendiente de revisión humana")
        return res
    cases = {c["case_id"]: c for c in json.loads(PKG.read_text())["casos"]}
    ans = {}
    for f in files:
        with f.open() as fh:
            ans[f.stem] = {r["case_id"]: r for r in csv.DictReader(fh) if r["case_id"] in cases}
    res = {"estado": "con respuestas humanas", "revisores": sorted(ans), "por_revisor": {}, "entre_revisores": {},
           "discrepancias_con_uafeg": []}
    for rev, rows in ans.items():
        ids = sorted(rows)
        mine = [rows[i]["etiqueta_revisor"] for i in ids]
        truth = [cases[i]["etiqueta_verdadera"] for i in ids]
        system = [cases[i]["decision_codigo"] for i in ids]
        res["por_revisor"][rev] = {
            "n_casos": len(ids),
            "acuerdo_con_verdad": mean([a == b for a, b in zip(mine, truth)]),
            "kappa_con_verdad": kappa(mine, truth),
            "acuerdo_con_uafeg_v2": mean([a == b for a, b in zip(mine, system)]),
            "kappa_con_uafeg_v2": kappa(mine, system),
            "confianza_media": mean([int(rows[i]["confianza"]) for i in ids]),
            "utilidad_media_explicacion": mean([int(rows[i]["utilidad_explicacion"]) for i in ids]),
            "segundos_hasta_etiqueta_media": mean([float(rows[i]["segundos_etiqueta"]) for i in ids]),
            "segundos_por_caso_media": mean([float(rows[i]["segundos_total"]) for i in ids]),
            "frac_derivaria": mean([rows[i]["derivaria"] == "sí" for i in ids])}
        for i, a, s, t in zip(ids, mine, system, truth):
            if a != s:
                res["discrepancias_con_uafeg"].append({"revisor": rev, "case_id": i, "condicion": cases[i]["condicion"],
                                                       "humano": a, "uafeg_v2": s, "verdad": t,
                                                       "acierta": "humano" if a == t else "sistema" if s == t else "ninguno"})
    for a, b in combinations(sorted(ans), 2):
        common = sorted(set(ans[a]) & set(ans[b]))
        if common:
            res["entre_revisores"][f"{a} y {b}"] = {"n_comunes": len(common), "kappa_cohen": kappa(
                [ans[a][i]["etiqueta_revisor"] for i in common], [ans[b][i]["etiqueta_revisor"] for i in common])}
    (out_dir / "revision_humana.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    # tabla LaTeX
    rows_tex = [f"{r} & {v['n_casos']} & {v['acuerdo_con_verdad']:.3f} & {v['kappa_con_verdad']:.3f} & "
                f"{v['acuerdo_con_uafeg_v2']:.3f} & {v['utilidad_media_explicacion']:.2f} & {v['segundos_por_caso_media']:.0f} \\\\"
                for r, v in res["por_revisor"].items()]
    (out_dir / "latex").mkdir(parents=True, exist_ok=True)
    (out_dir / "latex/tab_revision_humana.tex").write_text(
        "\\begin{table}[t]\\centering\\small\n\\caption{Revisión humana de 60 casos del test final.}\\label{tab:revision_humana}\n"
        "\\begin{tabular}{lcccccc}\\toprule\nRevisor & Casos & Acuerdo con la verdad & $\\kappa$ con la verdad & "
        "Acuerdo con UAFEG & Utilidad media & Segundos por caso \\\\\\midrule\n" + "\n".join(rows_tex) +
        "\n\\bottomrule\\end{tabular}\\end{table}\n")
    # figura
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 2.4 + 0.4 * len(ans)))
    names = list(res["por_revisor"])
    vals = [(res["por_revisor"][n]["acuerdo_con_verdad"], res["por_revisor"][n]["acuerdo_con_uafeg_v2"]) for n in names]
    for k, n in enumerate(names):
        ax.barh(k - 0.18, vals[k][0], height=0.34, color="#2a78d6", label="con la etiqueta verdadera" if k == 0 else None)
        ax.barh(k + 0.18, vals[k][1], height=0.34, color="#eb6834", label="con UAFEG" if k == 0 else None)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Acuerdo del revisor")
    ax.legend(frameon=False, fontsize=8)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / "revision_humana.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "revision_humana.svg", bbox_inches="tight")
    plt.close(fig)
    lines = ["Fuente: `uafeg/results/final/revision_humana.json`.", "",
             "| Revisor | Casos | Acuerdo con la verdad | Kappa con la verdad | Acuerdo con UAFEG | Utilidad media (1 a 5) | Segundos por caso |",
             "|---|---|---|---|---|---|---|"]
    for r, v in res["por_revisor"].items():
        lines.append(f"| {r} | {v['n_casos']} | {v['acuerdo_con_verdad']:.3f} | {v['kappa_con_verdad']:.3f} | "
                     f"{v['acuerdo_con_uafeg_v2']:.3f} | {v['utilidad_media_explicacion']:.2f} | {v['segundos_por_caso_media']:.0f} |")
    for pair, v in res["entre_revisores"].items():
        lines.append(f"\nKappa de Cohen entre {pair}: {v['kappa_cohen']:.3f} ({v['n_comunes']} casos en común).")
    lines.append(f"\nCasos en que el revisor y UAFEG discrepan: {len(res['discrepancias_con_uafeg'])} "
                 "(detalle en `discrepancias_con_uafeg`).")
    update_report("\n".join(lines), informes)
    print(json.dumps(res["por_revisor"], indent=1, ensure_ascii=False))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--respuestas", default=str(ROOT / "review/respuestas"))
    ap.add_argument("--salida", default=str(ROOT / "results/final"))
    ap.add_argument("--figuras", default=str(ROOT / "presentacion/final/graficos"))
    ap.add_argument("--sin-informe", action="store_true", help="no toca RESULTADOS_FINALES.md (para pruebas)")
    a = ap.parse_args()
    informes = [] if a.sin_informe else [ROOT.parent / "RESULTADOS_FINALES.md", ROOT / "docs/RESULTADOS_FINALES.md"]
    analyze(Path(a.respuestas), Path(a.salida), Path(a.figuras), informes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
