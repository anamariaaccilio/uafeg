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
            "fuente, 1\\,000 réplicas, una semilla, Holm con $\\alpha=0.05$).}\\label{tab:hipotesis_v2}\n"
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
    abl = ["UAFEG_v2"] + [s for s in NAME if s.startswith("A_") and s in ev["sistemas"]] + ["UAFEG_sin_gate"]
    lines = [f"{'UAFEG completo' if s == 'UAFEG_v2' else NAME[s]} & {ev['sistemas'][s]['evaluada']['global']['pr_auc_suspicious']:.3f} & "
             f"{ev['sistemas'][s]['evaluada']['global']['brier']:.3f} & "
             f"{ev['sistemas'][s]['evaluada']['falsas_acusaciones_legitimos']:.3f} & "
             f"{f3(ev['sistemas'][s]['evaluada'].get('auroc_U_C10'))} \\\\" for s in abl]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Ablaciones de UAFEG en el test de desarrollo (semilla 0, análisis post hoc).}\\label{tab:ablaciones_v2}\n"
            "\\begin{tabular}{lcccc}\\toprule\nVariante & PR-AUC Sospechoso & Brier & Falsas acusaciones & AUROC $U$ (C10) \\\\\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def preliminar():
    """Versión preliminar: results/evaluation.json, campo systems.<id>.test.pr_auc_suspicious.ensemble."""
    s = json.loads((ROOT / "results/evaluation.json").read_text())["systems"]
    get = lambda k: s[k]["test"]["pr_auc_suspicious"]["ensemble"]  # noqa: E731
    return {"UAFEG": get("G1"), "late fusion": get("B5"), "UAFEG sin gate": get("G0"), "DeepSets": get("B6")}


# ------------------------------------------------------------------ resultados completos (post hoc, 9 sistemas)
SYS_ALL = ["UAFEG_v2", "UAFEG_sin_gate", "LF_v2_corregida", "LF_v2", "DS_v2", "B3", "B0", "B2", "B1"]
NAME.update({"LF_v2_corregida": "late fusion corregida", "LF_v2": "late fusion original", "B1": "solo relato",
             "B2": "solo imagen", "B3": "solo forense", "B0": "reglas fijas"})
# Resaltado: 9 series superan la paleta categórica, así que solo se colorean UAFEG y late fusion; el resto va en gris.
HILITE = {"UAFEG_v2": COLOR["UAFEG_v2"], "LF_v2_corregida": COLOR["LF_v2"], "LF_v2": COLOR["LF_v2"]}
GRAY = "#a9a79f"


def as_ev(rc):
    """Adapta resultados_completos.json a la forma de evaluacion_final.json (evaluada, ic95)."""
    return {"sistemas": {s: {"evaluada": v["ensemble_final"], "ic95": v["ic95_final"]} for s, v in rc["sistemas"].items()}}


def fig_completa(rc):
    S = rc["sistemas"]
    sys_ = [s for s in SYS_ALL if s in S]
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for i, s in enumerate(sys_):
        m = S[s]["ic95_final"]["pr_auc_suspicious"]
        lo, hi = m["ic95"]
        ax.barh(i, m["valor"], height=0.6, color=HILITE.get(s, GRAY), hatch="////" if s == "LF_v2" else None,
                edgecolor="white", lw=0)
        ax.errorbar(m["valor"], i, xerr=[[m["valor"] - lo], [hi - m["valor"]]], color=INK, capsize=2.5, lw=0.9)
        ax.text(hi + 0.006, i, f"{m['valor']:.3f}", va="center", color=INK, fontsize=8)
    ax.set_yticks(range(len(sys_)), [NAME[s] for s in sys_])
    ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("PR-AUC de Sospechoso en el test final (IC 95 %, ensemble de 3 semillas)")
    ax.grid(axis="y", visible=False)
    save(fig, "10_tabla_completa_prauc_final")


def fig_lf_diag(rc, dg):
    if not dg or "unimodales_corregidos" not in dg:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9))
    ax = axes[0]
    parts = [("val", "validación"), ("test", "test de\ndesarrollo"), ("final", "test final")]
    x = np.arange(3)
    a = [dg["unimodales"]["B1"][k]["nll"] for k, _ in parts]
    b = [dg["unimodales_corregidos"]["B1"][k]["nll"] for k, _ in parts]
    ax.bar(x - 0.19, a, 0.36, color=COLOR["LF_v2"], hatch="////", edgecolor="white", lw=0, label="original")
    ax.bar(x + 0.19, b, 0.36, color=COLOR["LF_v2"], label="corregido")
    for xi, v in zip(x - 0.19, a):
        ax.text(xi, v + 0.06, f"{v:.2f}", ha="center", fontsize=7, color=INK)
    for xi, v in zip(x + 0.19, b):
        ax.text(xi, v + 0.06, f"{v:.2f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, [p[1] for p in parts])
    ax.set_ylabel("NLL de solo relato")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    S = rc["sistemas"]
    rows = [("UAFEG", S["UAFEG_v2"]), ("late fusion\ncorregida", S["LF_v2_corregida"]), ("late fusion\noriginal", S["LF_v2"])]
    for i, (n, v) in enumerate(rows):
        m = v["ic95_final"]["pr_auc_suspicious"]
        col = COLOR["UAFEG_v2"] if i == 0 else COLOR["LF_v2"]
        ax.barh(i, m["valor"], 0.55, color=col, hatch="////" if i == 2 else None, edgecolor="white", lw=0)
        ax.errorbar(m["valor"], i, xerr=[[m["valor"] - m["ic95"][0]], [m["ic95"][1] - m["valor"]]], color=INK, capsize=2.5, lw=0.9)
        ax.text(m["ic95"][1] + 0.006, i, f"{m['valor']:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(3), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("PR-AUC de Sospechoso, test final")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "11_diagnostico_late_fusion")


def fig_forense(rc):
    fx = rc.get("forense_por_condicion_final")
    if not fx:
        return
    conds = [c for c in ("C3", "C4", "C10") if c in fx]
    keys = [("trufor", "TruFor", "#7f7d75"), ("inpainting_v2", "inpainting v2 solo", "#2a78d6"), ("combinado", "combinado", "#1baf7a")]
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    w = 0.26
    for j, (k, lab, col) in enumerate(keys):
        vals = [fx[c][k] for c in conds]
        ax.bar(np.arange(len(conds)) + (j - 1) * w, vals, w - 0.03, color=col, label=lab)
        for xi, v in zip(np.arange(len(conds)) + (j - 1) * w, vals):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=7, color=INK)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":")
    ax.set_xticks(range(len(conds)), [COND[c].replace("\n", " ") for c in conds])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("AUROC frente a C0, test final")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.16))
    ax.grid(axis="x", visible=False)
    save(fig, "12_forense_por_condicion")


def tex_completa(rc):
    S = rc["sistemas"]
    rows = []
    for s in [x for x in SYS_ALL if x in S]:
        c, ps = S[s]["ic95_final"], S[s]["por_semilla"]
        cell = lambda k: f"{c[k]['valor']:.3f} [{c[k]['ic95'][0]:.3f}, {c[k]['ic95'][1]:.3f}]"  # noqa: E731
        rows.append(f"{NAME[s]} & {cell('pr_auc_suspicious')} & {ps['media']['pr_auc_suspicious']:.3f} $\\pm$ "
                    f"{ps['desv']['pr_auc_suspicious']:.3f} & {c['macro_f1']['valor']:.3f} & {c['brier']['valor']:.3f} & "
                    f"{c['nll']['valor']:.3f} & {c['ece']['valor']:.3f} & {c['aurc']['valor']:.3f} & "
                    f"{c['falsas_acusaciones']['valor']:.3f} & {c['cobertura_ltt']['valor']:.3f} \\\\")
    return ("\\begin{table*}[t]\\centering\\scriptsize\n\\caption{Todos los sistemas en el test final externo (análisis post hoc; "
            "ensemble de 3 semillas, IC 95\\,\\% por bootstrap agrupado, 1\\,000 réplicas).}\\label{tab:completa_v2}\n"
            "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lccccccccc}\\toprule\nSistema & PR-AUC Sospechoso & Media $\\pm$ desv. & "
            "Macro-F1 & Brier & NLL & ECE & AURC & Falsas acusaciones & Cobertura \\\\\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\\end{tabular}}\\end{table*}\n")


def tex_cond_completa(rc, campo, caption, label):
    S = rc["sistemas"]
    conds = [c for c in COND if c != "C10"] if campo == "acierto" else [c for c in COND if c not in ("C0", "C10")]
    rows = []
    for s in [x for x in SYS_ALL if x in S]:
        pc = S[s]["ensemble_final"]["por_condicion"]
        fmt = (lambda v: f"{v:.3f}") if campo == "acierto" else (lambda v: f"{v:+.3f}")
        rows.append(f"{NAME[s]} & " + " & ".join(fmt(pc[c][campo]) for c in conds) + " \\\\")
    return (f"\\begin{{table*}}[t]\\centering\\scriptsize\n\\caption{{{caption}}}\\label{{tab:{label}}}\n"
            "\\resizebox{\\textwidth}{!}{\\begin{tabular}{l" + "c" * len(conds) + "}\\toprule\nSistema & " +
            " & ".join(conds) + " \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table*}\n")


def tex_costo(rc):
    S = rc["sistemas"]
    sys_ = [x for x in SYS_ALL if x in S]
    grids = {s: [g["costo"] for g in S[s]["ensemble_final"]["costo_sensibilidad"]] for s in sys_}
    n = len(grids[sys_[0]])
    rows = [f"{NAME[s]} & {S[s]['ensemble_final']['costo_esperado']:.3f} & {min(grids[s]):.3f} & {max(grids[s]):.3f} & "
            f"{sum(1 for i in range(n) if grids[s][i] == min(grids[t][i] for t in sys_))} \\\\" for s in sys_]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Costo esperado por reclamo en el test final (falsa acusación 5, "
            "fraude no detectado 10, derivación 1, otro error 2) y sensibilidad en 27 matrices.}\\label{tab:costo_v2}\n"
            "\\begin{tabular}{lcccc}\\toprule\nSistema & Costo & Mínimo & Máximo & Matrices donde es el más barato \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_forense(rc):
    fx = rc["forense_por_condicion_final"]
    rows = [f"{c} & {v['n']} & {v['trufor']:.3f} & {v['inpainting_v2']:.3f} & {v['combinado']:.3f} \\\\" for c, v in fx.items()]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{AUROC frente a C0 de los forenses en el test final (post hoc).}"
            "\\label{tab:forense_v2}\n\\begin{tabular}{lcccc}\\toprule\nCondición & $n$ & TruFor & Inpainting v2 & Combinado "
            "\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_oraculo(orc):
    rows = [f"{'UAFEG' if s == 'UAFEG_v2' else 'late fusion'} & " +
            " & ".join("--" if orc[s].get(k) is None else f"{orc[s][k]:.3f}" for k in ("real", "relato", "imagen_forense", "todo"))
            + " \\\\" for s in ("UAFEG_v2", "LF_v2")]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Oracle v2 en el test final: PR-AUC de Sospechoso con percepción "
            "perfecta (post hoc, semilla 0).}\\label{tab:oraculo_v2}\n\\begin{tabular}{lcccc}\\toprule\nSistema & Real & "
            "Relato perfecto & Imagen y forense perfectos & Todo perfecto \\\\\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_lf_diag(rc, dg):
    S = rc["sistemas"]
    rows = []
    for s, n in (("LF_v2", "original (preregistrada)"), ("LF_v2_corregida", "con recorte al rango de train (post hoc)")):
        c = S[s]["ic95_final"]
        rows.append(f"{n} & {c['pr_auc_suspicious']['valor']:.3f} [{c['pr_auc_suspicious']['ic95'][0]:.3f}, "
                    f"{c['pr_auc_suspicious']['ic95'][1]:.3f}] & {c['nll']['valor']:.3f} & {c['ece']['valor']:.3f} & "
                    f"{c['falsas_acusaciones']['valor']:.3f} \\\\")
    extra = ""
    if dg and "unimodales_corregidos" in dg:
        u, uc = dg["unimodales"]["B1"], dg["unimodales_corregidos"]["B1"]
        extra = (f"\\midrule\nsolo relato, original & {u['final']['pr_auc_sus']:.3f} & {u['final']['nll']:.3f} & -- & -- \\\\\n"
                 f"solo relato, con recorte & {uc['final']['pr_auc_sus']:.3f} & {uc['final']['nll']:.3f} & -- & -- \\\\\n")
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Late fusion en el test final antes y después de corregir la "
            "estandarización de las entradas planas (diagnóstico post hoc; veredictos sin cambios).}\\label{tab:lf_diag_v2}\n"
            "\\begin{tabular}{lcccc}\\toprule\nVariante & PR-AUC Sospechoso & NLL & ECE & Falsas acusaciones \\\\\\midrule\n"
            + "\n".join(rows) + "\n" + extra + "\\bottomrule\\end{tabular}\\end{table}\n")


def tex_prelim(dev, prelim):
    rows = [f"{n} & {prelim[n]:.3f} & {dev['sistemas'][s]['evaluada']['global']['pr_auc_suspicious']:.3f} \\\\"
            for s, n in (("UAFEG_v2", "UAFEG"), ("UAFEG_sin_gate", "UAFEG sin gate"), ("LF_v2", "late fusion"), ("DS_v2", "DeepSets"))
            if s in dev["sistemas"]]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{PR-AUC de Sospechoso en el test de desarrollo: versión preliminar "
            "(5 semillas) frente a versión final (semilla 0).}\\label{tab:preliminar_final}\n\\begin{tabular}{lcc}\\toprule\n"
            "Sistema & Versión preliminar & Versión final \\\\\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_latencia(lat):
    rows = []
    for k, n in (("cpu_sin_trufor", "CPU sin TruFor"), ("cpu_con_trufor", "CPU con TruFor")):
        x = lat.get(k)
        if x:
            rows.append(f"{n} & {x['n']} & {x['segundos_por_reclamo_media']:.1f} & {x['segundos_por_reclamo_p95']:.1f} & "
                        f"{x['horas_cpu_por_1000_reclamos']:.1f} \\\\")
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Latencia de la CLI por reclamo en CPU "
            f"({lat['maquina']['cpu_nucleos']} núcleos); memoria máxima {lat['memoria_maxima_mb']:.0f} MB.}}\\label{{tab:latencia_v2}}\n"
            "\\begin{tabular}{lcccc}\\toprule\nModo & Reclamos & Segundos (media) & Percentil 95 & Horas por 1\\,000 reclamos "
            "\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_especialistas(esp):
    v, n, fo = esp["visual"], esp["narrativo"], esp["forense"]
    rows = [f"Detector de daño & mAP50 de máscara, validación & {v['v1']['validacion']['mask_map50']:.3f} & {v['v2']['validacion']['mask_map50']:.3f} \\\\",
            f"Detector de daño & mAP50 de máscara, test de desarrollo & {v['v1']['test_desarrollo']['mask_map50']:.3f} & {v['v2']['test_desarrollo']['mask_map50']:.3f} \\\\",
            f"NLI del relato & tipo exacto (generalización) & {n['v1']['tipo_exacto']:.3f} & {n['v2']['tipo_exacto']:.3f} \\\\",
            f"NLI del relato & familia de daño & {n['v1']['familia']:.3f} & {n['v2']['familia']:.3f} \\\\",
            f"TruFor & AUROC de edición local, validación & {fo['auroc_edicion_local_validacion']['v1']:.3f} & {fo['auroc_edicion_local_validacion']['v2']:.3f} \\\\",
            f"Inpainting v2 & AUROC de inpainting de cajas, validación & -- & {fo['inpainting_v2_validacion']['val_auroc']['CAJA']:.3f} \\\\"]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Especialistas de la versión preliminar frente a la final.}"
            "\\label{tab:especialistas_v2}\n\\begin{tabular}{llcc}\\toprule\nEspecialista & Métrica & Preliminar & Final "
            "\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def completos(rc, dg, orc, figuras):
    if not rc:
        return
    if figuras:
        ev = as_ev(rc)
        fig_completa(rc)
        fig_lf_diag(rc, dg)
        fig_forense(rc)
        fig_riesgo(ev, "final")
        fig_costo(ev)
    (TEX / "tab_completa_final.tex").write_text(tex_completa(rc))
    (TEX / "tab_acierto_condicion_completa.tex").write_text(tex_cond_completa(
        rc, "acierto", "Acierto por condición de todos los sistemas en el test final (post hoc).", "acierto_completa_v2"))
    (TEX / "tab_delta_m_completa.tex").write_text(tex_cond_completa(
        rc, "delta_M_vs_C0", "$\\Delta M$ respecto de C0 por condición en el test final (post hoc).", "delta_m_v2"))
    (TEX / "tab_costo_final.tex").write_text(tex_costo(rc))
    (TEX / "tab_forense_final.tex").write_text(tex_forense(rc))
    (TEX / "tab_late_fusion_diagnostico.tex").write_text(tex_lf_diag(rc, dg))
    if orc:
        (TEX / "tab_oraculo_final.tex").write_text(tex_oraculo(orc))


def main(figuras: bool = False):
    """Tablas LaTeX siempre; figuras solo con figuras=True (`make figuras`)."""
    TEX.mkdir(parents=True, exist_ok=True)
    fin, dev, orc = load("evaluacion_final.json"), load("evaluacion_desarrollo.json"), load("oraculo_v2.json")
    if dev:
        if figuras:
            fig_principal(dev, "desarrollo")
            try:
                fig_preliminar_vs_final(dev, preliminar())
            except Exception as e:  # la estructura de la v1 se valida en v2_informe
                print("preliminar vs final: ", e)
        (TEX / "tab_principal_desarrollo.tex").write_text(tex_main(dev, "principal_desarrollo",
                                                                   "Resultados en el test de desarrollo (v3)."))
        (TEX / "tab_preliminar_vs_final.tex").write_text(tex_prelim(dev, preliminar()))
    if fin:
        if figuras:
            fig_principal(fin, "final"); fig_condicion(fin, "final"); fig_falsas(fin, "final"); fig_riesgo(fin, "final")
            fig_hipotesis(fin); fig_costo(fin); fig_oraculo(orc)
        (TEX / "tab_principal_final.tex").write_text(tex_main(fin, "principal_final", "Resultados en el test final externo (IC 95\\,\\%)."))
        (TEX / "tab_hipotesis_final.tex").write_text(tex_hyp(fin))
        (TEX / "tab_condicion_final.tex").write_text(tex_cond(fin))
    completos(load("resultados_completos.json"), load("diagnostico_late_fusion.json"), orc, figuras)
    if dev and any(k.startswith("A_") for k in dev["sistemas"]):
        (TEX / "tab_ablaciones_desarrollo.tex").write_text(tex_ablations(dev))
    if load("latencia.json"):
        (TEX / "tab_latencia.tex").write_text(tex_latencia(load("latencia.json")))
    if load("especialistas_v2.json"):
        (TEX / "tab_especialistas.tex").write_text(tex_especialistas(load("especialistas_v2.json")))
    print(sorted(p.name for p in TEX.iterdir()))

if __name__ == "__main__":
    import sys
    main(figuras="--figuras" in sys.argv)
