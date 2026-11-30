"""Figuras (presentacion/figuras_v2/, PNG 300 dpi y SVG) y tablas LaTeX (results/v2/latex/) de la versión final.

    python -m experiments.v2_figures

Lee results/v2/evaluacion_final.json, evaluacion_desarrollo.json, oraculo_v2.json, especialistas_v2.json y
results/evaluation.json (versión preliminar). Etiquetas en español, sin códigos internos.
Paleta categórica fija (validada): UAFEG azul, late fusion naranja, UAFEG sin gate aqua, DeepSets amarillo.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "results/v2"
FIG = ROOT / "presentacion/figuras_v2"
TEX = R2 / "latex"
SYS = ["UAFEG_v2", "LF_v2", "UAFEG_sin_gate", "DS_v2"]
NAME = {"UAFEG_v2": "UAFEG", "LF_v2": "late fusion", "UAFEG_sin_gate": "UAFEG sin gate", "DS_v2": "DeepSets",
        "A_gate_fijo": "gate fijo (versión preliminar)", "A_sin_monotonia": "gate sin monotonía",
        "A_sin_forense_v2": "sin forense de inpainting", "A_sin_grafo": "sin rasgos del grafo",
        "A_sin_residual": "sin agregación residual"}
COLOR = {"UAFEG_v2": "#2a78d6", "LF_v2": "#eb6834", "UAFEG_sin_gate": "#1baf7a", "DS_v2": "#eda100"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COND = {"C0": "C0\ncontrol", "C1": "C1 relato\ncontradice", "C2": "C2\notra foto", "C3": "C3\ncopy-move",
        "C4": "C4\ninpainting", "C5": "C5\ncombinada", "C6": "C6\nsin relato", "C7": "C7\nsin foto",
        "C8": "C8 control\nbenigno", "C9": "C9\nborrosa", "C10": "C10 no vista"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def load(name):
    p = R2 / name
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def f3(x):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def fig_principal(ev, tag):
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for i, s in enumerate(SYS):
        m = ev["sistemas"][s]["ic95"]["pr_auc_suspicious"]
        lo, hi = m["ic95"]
        ax.barh(i, m["valor"], height=0.55, color=COLOR[s])
        ax.errorbar(m["valor"], i, xerr=[[m["valor"] - lo], [hi - m["valor"]]], color=INK, capsize=3, lw=1)
        ax.text(hi + 0.005, i, f"{m['valor']:.3f}", va="center", color=INK)
    ax.set_yticks(range(len(SYS)), [NAME[s] for s in SYS])
    ax.invert_yaxis()
    vals = [ev["sistemas"][s]["ic95"]["pr_auc_suspicious"]["ic95"][0] for s in SYS]
    ax.set_xlim(max(0, min(vals) - 0.05), 1.0)
    ax.set_xlabel("PR-AUC de Sospechoso (IC 95 %)")
    ax.grid(axis="y", visible=False)
    save(fig, f"01_prauc_{tag}")


def fig_condicion(ev, tag):
    conds = [c for c in COND if c != "C10" and c in ev["sistemas"]["UAFEG_v2"]["evaluada"]["por_condicion"]]
    fig, ax = plt.subplots(figsize=(9.5, 3.4))
    w = 0.2
    for j, s in enumerate(SYS):
        pc = ev["sistemas"][s]["evaluada"]["por_condicion"]
        ax.bar(np.arange(len(conds)) + (j - 1.5) * w, [pc[c]["acierto"] for c in conds], width=w - 0.02,
               color=COLOR[s], label=NAME[s])
    ax.set_xticks(range(len(conds)), [COND[c] for c in conds], fontsize=8)
    ax.set_ylabel("Acierto")
    ax.set_ylim(0, 1)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.grid(axis="x", visible=False)
    save(fig, f"02_acierto_por_condicion_{tag}")


def fig_falsas(ev, tag):
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for i, s in enumerate(SYS):
        v = ev["sistemas"][s]["evaluada"]["falsas_acusaciones_legitimos"]
        ax.barh(i, v, height=0.55, color=COLOR[s])
        ax.text(v + 0.004, i, f"{100 * v:.1f} %", va="center", color=INK)
    ax.set_yticks(range(len(SYS)), [NAME[s] for s in SYS])
    ax.invert_yaxis()
    ax.set_xlabel("Falsas acusaciones en reclamos legítimos (C0 y C8), a igual recall de Sospechoso")
    ax.grid(axis="y", visible=False)
    save(fig, f"03_falsas_acusaciones_{tag}")


def fig_riesgo(ev, tag):
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for s in SYS:
        c = ev["sistemas"][s]["evaluada"]["curva_riesgo_cobertura"]
        ax.plot([x["cobertura"] for x in c], [x["riesgo"] for x in c], color=COLOR[s], lw=2, label=NAME[s])
    a = ev["sistemas"]["UAFEG_v2"]["evaluada"]["abstencion_ltt"]
    ax.scatter([a["cobertura"]], [a["riesgo_aceptados"]], s=60, color=COLOR["UAFEG_v2"], edgecolor="white", lw=2,
               zorder=5)
    ax.annotate("UAFEG con abstención\nLearn then Test", (a["cobertura"], a["riesgo_aceptados"]), xytext=(10, 12),
                textcoords="offset points", fontsize=8, color=INK)
    ax.axhline(0.10, color=MUTED, ls="--", lw=1)
    ax.text(0.12, 0.105, "riesgo objetivo 0.10", color=MUTED, fontsize=8)
    ax.set_xlabel("Cobertura (fracción de casos decididos)")
    ax.set_ylabel("Riesgo en lo aceptado")
    ax.legend(frameon=False, fontsize=8)
    save(fig, f"04_riesgo_cobertura_{tag}")


def fig_hipotesis(ev):
    H = ev["hipotesis"]
    rows = [("H1 PR-AUC (UAFEG − late fusion)", H["H1"]["diferencia"], H["H1"]["ic95"], -0.01),
            ("H2 falsas acusaciones (late fusion − UAFEG)", H["H2"]["diferencia_fpr_lf_menos_uafeg"], H["H2"]["ic95"], 0),
            ("H3 AUROC de U para C10 (UAFEG − late fusion)", H["H3"]["diferencia_auroc"], H["H3"]["ic95"], 0),
            ("H5 AUROC de C4 (forense combinado − TruFor)", H["H5"]["diferencia_auroc_C4"], H["H5"]["ic95"], 0)]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    for i, (lab, d, ci, ref) in enumerate(rows):
        ax.errorbar(d, i, xerr=[[d - ci[0]], [ci[1] - d]], fmt="o", color=COLOR["UAFEG_v2"], capsize=3, ms=6)
        ax.text(ci[1] + 0.005, i, f"{d:+.3f}", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.axvline(-0.01, color=MUTED, lw=1, ls=":")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Diferencia con IC 95 % (bootstrap agrupado); línea punteada: margen de no inferioridad de H1")
    ax.grid(axis="y", visible=False)
    save(fig, "05_hipotesis")


def fig_costo(ev):
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    for i, s in enumerate(SYS):
        v = ev["sistemas"][s]["evaluada"]["costo_esperado"]
        ax.barh(i, v, height=0.55, color=COLOR[s])
        ax.text(v * 1.01, i, f"{v:.2f}", va="center", color=INK)
    ax.set_yticks(range(len(SYS)), [NAME[s] for s in SYS])
    ax.invert_yaxis()
    ax.set_xlabel("Costo esperado por reclamo (falsa acusación 5, fraude no detectado 10, derivación 1)")
    ax.grid(axis="y", visible=False)
    save(fig, "06_costo_esperado")


def fig_oraculo(orc):
    if not orc:
        return
    keys = [("real", "percepción real"), ("relato", "relato perfecto"), ("imagen_forense", "imagen y forense perfectos"),
            ("todo", "todo perfecto")]
    fig, ax = plt.subplots(figsize=(7, 2.8))
    w = 0.38
    for j, s in enumerate(("UAFEG_v2", "LF_v2")):
        vals = [orc[s].get(k) for k, _ in keys]
        ax.bar(np.arange(4) + (j - 0.5) * w, vals, width=w - 0.02, color=COLOR[s], label=NAME[s])
        for x, v in zip(np.arange(4) + (j - 0.5) * w, vals):
            if v is not None:
                ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(4), [k[1] for k in keys])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("PR-AUC de Sospechoso")
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "07_oraculo")


def fig_preliminar_vs_final(dev, prelim):
    pairs = [("UAFEG", prelim["UAFEG"], dev["sistemas"]["UAFEG_v2"]["evaluada"]["global"]["pr_auc_suspicious"]),
             ("late fusion", prelim["late fusion"], dev["sistemas"]["LF_v2"]["evaluada"]["global"]["pr_auc_suspicious"]),
             ("UAFEG sin gate", prelim["UAFEG sin gate"], dev["sistemas"]["UAFEG_sin_gate"]["evaluada"]["global"]["pr_auc_suspicious"]),
             ("DeepSets", prelim["DeepSets"], dev["sistemas"]["DS_v2"]["evaluada"]["global"]["pr_auc_suspicious"])]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for i, (n, a, b) in enumerate(pairs):
        ax.plot([a, b], [i, i], color=GRID, lw=3, zorder=1)
        ax.scatter([a], [i], color="#9a988f", s=50, zorder=2, label="versión preliminar" if i == 0 else None)
        ax.scatter([b], [i], color=COLOR["UAFEG_v2"], s=50, zorder=3, label="versión final" if i == 0 else None)
        ax.text(max(a, b) + 0.004, i, f"{a:.3f} → {b:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(pairs)), [p[0] for p in pairs])
    ax.invert_yaxis()
    ax.set_xlabel("PR-AUC de Sospechoso en el test de desarrollo (v3)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(axis="y", visible=False)
    save(fig, "08_preliminar_vs_final")


def tex_main(ev, name, caption):
    rows = []
    for s in SYS:
        c = ev["sistemas"][s]["ic95"]
        cell = lambda k: f"{c[k]['valor']:.3f} [{c[k]['ic95'][0]:.3f}, {c[k]['ic95'][1]:.3f}]"  # noqa: E731
        rows.append(f"{NAME[s]} & {cell('pr_auc_suspicious')} & {cell('macro_f1')} & {c['brier']['valor']:.3f} & "
                    f"{c['nll']['valor']:.3f} & {c['ece']['valor']:.3f} & {c['aurc']['valor']:.3f} \\\\")
    body = "\n".join(rows)
    return (f"\\begin{{table}}[t]\\centering\\small\n\\caption{{{caption}}}\\label{{tab:{name}}}\n"
            "\\begin{tabular}{lcccccc}\\toprule\nSistema & PR-AUC Sospechoso & Macro-F1 & Brier & NLL & ECE & AURC \\\\\\midrule\n"
            f"{body}\n\\bottomrule\\end{{tabular}}\\end{{table}}\n")


def tex_hyp(ev):
    H = ev["hipotesis"]
    def row(h, desc, d, ci):
        return f"{h} & {desc} & {d:+.4f} & [{ci[0]:+.4f}, {ci[1]:+.4f}] & {H[h]['p_holm']:.4f} & {H[h]['veredicto']} \\\\"
    rows = [row("H1", "PR-AUC: UAFEG $-$ late fusion (no inferioridad, $\\delta=0.01$)", H["H1"]["diferencia"], H["H1"]["ic95"]),
            row("H2", "falsas acusaciones: late fusion $-$ UAFEG", H["H2"]["diferencia_fpr_lf_menos_uafeg"], H["H2"]["ic95"]),
            row("H3", "AUROC de $U$ para C10: UAFEG $-$ late fusion", H["H3"]["diferencia_auroc"], H["H3"]["ic95"]),
            f"H4 & riesgo en lo aceptado {H['H4']['riesgo_aceptados']:.3f}, cobertura {H['H4']['cobertura']:.3f} & -- & "
            f"[{H['H4']['ic95_riesgo'][0]:.3f}, {H['H4']['ic95_riesgo'][1]:.3f}] & {H['H4']['p_holm']:.4f} & {H['H4']['veredicto']} \\\\",
            row("H5", "AUROC de C4: forense combinado $-$ TruFor", H["H5"]["diferencia_auroc_C4"], H["H5"]["ic95"])]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Hipótesis finales en el test final externo (bootstrap agrupado por imagen "
            "fuente, 2\\,000 réplicas, Holm con $\\alpha=0.05$).}\\label{tab:hipotesis_v2}\n"
            "\\begin{tabular}{llcccc}\\toprule\n & Contraste & Diferencia & IC 95\\,\\% & $p$ Holm & Veredicto \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_cond(ev):
    conds = [c for c in COND if c in ev["sistemas"]["UAFEG_v2"]["evaluada"]["por_condicion"] and c != "C10"]
    lines = []
    for c in conds:
        vals = [ev["sistemas"][s]["evaluada"]["por_condicion"][c] for s in SYS]
        lines.append(f"{c} & " + " & ".join(f"{v['acierto']:.3f}" for v in vals) + " \\\\")
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Acierto por condición en el test final externo.}\\label{tab:condicion_v2}\n"
            "\\begin{tabular}{lcccc}\\toprule\nCondición & " + " & ".join(NAME[s] for s in SYS) + " \\\\\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_ablations(ev):
    abl = ["UAFEG_v2"] + [s for s in NAME if s.startswith("A_") and s in ev["sistemas"]]
    lines = [f"{NAME[s]} & {ev['sistemas'][s]['evaluada']['global']['pr_auc_suspicious']:.3f} & "
             f"{ev['sistemas'][s]['evaluada']['global']['brier']:.3f} & "
             f"{ev['sistemas'][s]['evaluada']['falsas_acusaciones_legitimos']:.3f} & "
             f"{f3(ev['sistemas'][s]['evaluada'].get('auroc_U_C10'))} \\\\" for s in abl]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Ablaciones de UAFEG en el test final externo.}\\label{tab:ablaciones_v2}\n"
            "\\begin{tabular}{lcccc}\\toprule\nVariante & PR-AUC Sospechoso & Brier & Falsas acusaciones & AUROC $U$ (C10) \\\\\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def preliminar():
    """Versión preliminar: results/evaluation.json, campo systems.<id>.test.pr_auc_suspicious.ensemble."""
    s = json.loads((ROOT / "results/evaluation.json").read_text())["systems"]
    get = lambda k: s[k]["test"]["pr_auc_suspicious"]["ensemble"]  # noqa: E731
    return {"UAFEG": get("G1"), "late fusion": get("B5"), "UAFEG sin gate": get("G0"), "DeepSets": get("B6")}


def main():
    TEX.mkdir(parents=True, exist_ok=True)
    fin, dev, orc = load("evaluacion_final.json"), load("evaluacion_desarrollo.json"), load("oraculo_v2.json")
    if dev:
        fig_principal(dev, "desarrollo")
        try:
            fig_preliminar_vs_final(dev, preliminar())
        except Exception as e:  # la estructura de la v1 se valida en v2_informe
            print("preliminar vs final: ", e)
        (TEX / "tab_principal_desarrollo.tex").write_text(tex_main(dev, "principal_desarrollo",
                                                                   "Resultados en el test de desarrollo (v3)."))
    if fin:
        fig_principal(fin, "final"); fig_condicion(fin, "final"); fig_falsas(fin, "final"); fig_riesgo(fin, "final")
        fig_hipotesis(fin); fig_costo(fin); fig_oraculo(orc)
        (TEX / "tab_principal_final.tex").write_text(tex_main(fin, "principal_final", "Resultados en el test final externo (IC 95\\,\\%)."))
        (TEX / "tab_hipotesis_final.tex").write_text(tex_hyp(fin))
        (TEX / "tab_condicion_final.tex").write_text(tex_cond(fin))
        (TEX / "tab_ablaciones_final.tex").write_text(tex_ablations(fin))
    print(sorted(p.name for p in FIG.iterdir()) if FIG.exists() else [], sorted(p.name for p in TEX.iterdir()))


if __name__ == "__main__":
    main()
