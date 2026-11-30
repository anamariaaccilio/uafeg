"""Tablas finales en PNG (estilo booktabs) y LaTeX: principal, hipótesis, condiciones y especialistas.

    python -m experiments.presentacion.tablas

PNG en presentacion/final/tablas/ y LaTeX en results/<final>/latex/. Solo leen resultados ya calculados.
"""
from __future__ import annotations

from experiments.presentacion import datos as D
from experiments.presentacion import estilo as S
from experiments.presentacion.estilo import ENFASIS, LINEA, TINTA, TINTA_2, TINTA_3

TEX = D.RES / "latex"


def _ic(v, lo, hi, d=3):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def png(nombre, titulo, grupos, columnas, filas, nota, enfasis=0, anchos=None, ancho_fig=6.4, fsize=5.6):
    """grupos: [(texto, col_ini, col_fin)]; filas: listas de str; enfasis: índice de fila en naranja (o None)."""
    n = len(columnas)
    anchos = anchos or [1.0] * n
    tot = sum(anchos)
    xs = [0.02]
    for w in anchos[:-1]:
        xs.append(xs[-1] + 0.96 * w / tot)
    alto = 1.05 + 0.22 * (len(filas) + 2) + 0.12 * nota.count("\n")
    fig = S.lienzo(ancho_fig, alto)
    y = 1 - 0.32 / alto
    fig.text(0.02, y, titulo, fontsize=8.5, family=S.SERIF, fontweight="semibold", color=TINTA, va="center")
    dy = 0.22 / alto
    y -= 0.32 / alto
    fig.add_artist(_linea(y + dy * 0.45, 1.0))
    if grupos:
        for t, a, b in grupos:
            x0 = xs[a]
            x1 = xs[b] + 0.96 * anchos[b] / tot
            fig.text((x0 + x1) / 2, y, t, ha="center", va="center", fontsize=fsize - 0.2, color=TINTA_2, fontweight="semibold")
            fig.add_artist(_linea(y - dy * 0.45, 0.5, x0 + 0.01, x1 - 0.01))
        y -= dy
    for k, c in enumerate(columnas):
        fig.text(xs[k] + (0 if k == 0 else 0.96 * anchos[k] / tot / 2), y, c, ha="left" if k == 0 else "center",
                 va="center", fontsize=fsize, color=TINTA, fontweight="semibold")
    fig.add_artist(_linea(y - dy * 0.5, 0.6))
    y -= dy
    for i, fila in enumerate(filas):
        col = ENFASIS if i == enfasis else TINTA
        for k, v in enumerate(fila):
            fig.text(xs[k] + (0 if k == 0 else 0.96 * anchos[k] / tot / 2), y, v, ha="left" if k == 0 else "center",
                     va="center", fontsize=fsize, color=col, fontweight="bold" if i == enfasis else "normal")
        y -= dy
    fig.add_artist(_linea(y + dy * 0.5, 1.0))
    fig.text(0.02, y - dy * 0.3, nota, fontsize=4.6, color=TINTA_3, va="top", linespacing=1.3)
    S.guardar(fig, nombre, "tablas")


def _linea(y, lw, x0=0.02, x1=0.98):
    from matplotlib.lines import Line2D
    return Line2D([x0, x1], [y, y], color=TINTA if lw >= 0.6 else LINEA, lw=lw)


def tex(nombre, caption, label, cols, encabezado, filas, grupos=None):
    out = ["\\begin{table}[t]\\centering\\small", f"\\caption{{{caption}}}\\label{{tab:{label}}}",
           f"\\begin{{tabular}}{{{cols}}}\\toprule"]
    if grupos:
        out.append(" & ".join(grupos) + " \\\\")
        out.append(grupos_cmidrule(grupos))
    out.append(" & ".join(encabezado) + " \\\\\\midrule")
    for f in filas:
        out.append(" & ".join(x.replace("%", "\\%").replace("±", "$\\pm$") for x in f) + " \\\\")
    out.append("\\bottomrule\\end{tabular}\\end{table}")
    TEX.mkdir(parents=True, exist_ok=True)
    (TEX / nombre).write_text("\n".join(out) + "\n")


def grupos_cmidrule(grupos):
    rules, col = [], 1
    for g in grupos:
        span = 1
        if g.startswith("\\multicolumn{"):
            span = int(g.split("{")[1].split("}")[0])
            rules.append(f"\\cmidrule(lr){{{col}-{col + span - 1}}}")
        col += span
    return " ".join(rules)


def principal():
    filas = []
    for s in D.ORDEN:
        x = D.sistema(s)
        ps = x["por_semilla"]
        pr = D.ic(s, "pr_auc_suspicious")
        fa = D.ic(s, "falsas_acusaciones")
        filas.append([S.SISTEMAS[s], _ic(*pr), f"{ps['media']['pr_auc_suspicious']:.3f} ± {ps['desv']['pr_auc_suspicious']:.3f} (n = {ps['n_semillas']})",
                      _ic(*D.ic(s, "macro_f1")), f"{D.ic(s, 'brier')[0]:.3f}", f"{D.ic(s, 'nll')[0]:.3f}",
                      f"{D.ic(s, 'ece')[0]:.3f}", _ic(*fa), f"{x['ensemble_final']['abstencion_ltt']['cobertura']:.3f}"])
    cols = ["Sistema", "PR-AUC Sospechoso", "media ± desv.", "Macro-F1", "Brier", "NLL", "ECE", "Falsas acusaciones", "Cobertura"]
    nota = ("Test final externo (4 461 reclamos, 349 fotos de CarDD). Ensemble de 3 semillas (1 en reglas fijas), calibrado en validación; "
            "IC 95 % por bootstrap agrupado por foto fuente (1 000 réplicas).\nMedia ± desv. entre semillas. Falsas acusaciones: legítimos marcados "
            "Sospechoso con el umbral de igual recall. Cobertura: fracción decidida por la abstención Learn then Test.\n"
            "Fuente: results/final/resultados_completos.json, campos sistemas.<s>.ic95_final, .por_semilla y .ensemble_final.abstencion_ltt.")
    png("tab_01_principal", "Resultados en el test final", [("detección", 1, 3), ("calibración", 4, 6), ("operación", 7, 8)],
        cols, filas, nota, anchos=[1.25, 1.6, 1.45, 1.45, 0.55, 0.55, 0.55, 1.45, 0.75], ancho_fig=8.0, fsize=5.0)
    tex("tab_principal.tex", "Resultados en el test final externo. Ensemble de 3 semillas; IC 95\\,\\% por bootstrap agrupado por foto fuente.",
        "principal", "lcccccccc", cols, filas,
        grupos=["", "\\multicolumn{3}{c}{detección}", "\\multicolumn{3}{c}{calibración}", "\\multicolumn{2}{c}{operación}"])


def _p(x):
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def hipotesis():
    H = D.final()["hipotesis"]
    ver = {"aceptada": "se cumple", "rechazada": "no se cumple"}
    filas = [
        ["H1", "PR-AUC de Sospechoso, UAFEG menos late fusion", S.signo(H["H1"]["diferencia"], 4),
         f"[{S.signo(H['H1']['ic95'][0], 4)}, {S.signo(H['H1']['ic95'][1], 4)}]", _p(H["H1"]["p_holm"]), ver[H["H1"]["veredicto"]]],
        ["H2", "falsas acusaciones, late fusion menos UAFEG", S.signo(H["H2"]["diferencia_fpr_lf_menos_uafeg"], 4),
         f"[{S.signo(H['H2']['ic95'][0], 4)}, {S.signo(H['H2']['ic95'][1], 4)}]", _p(H["H2"]["p_holm"]), ver[H["H2"]["veredicto"]]],
        ["H3", "AUROC de U para la edición nunca vista, UAFEG menos late fusion", S.signo(H["H3"]["diferencia_auroc"], 4),
         f"[{S.signo(H['H3']['ic95'][0], 4)}, {S.signo(H['H3']['ic95'][1], 4)}]", _p(H["H3"]["p_holm"]), ver[H["H3"]["veredicto"]]],
        ["H4", "riesgo ≤ 0.10 con cobertura ≥ 0.80 (Learn then Test)",
         f"riesgo {H['H4']['riesgo_aceptados']:.3f}; cobertura {H['H4']['cobertura']:.3f}",
         f"[{H['H4']['ic95_riesgo'][0]:.3f}, {H['H4']['ic95_riesgo'][1]:.3f}]; [{H['H4']['ic95_cobertura'][0]:.3f}, {H['H4']['ic95_cobertura'][1]:.3f}]",
         _p(H["H4"]["p_holm"]), ver[H["H4"]["veredicto"]]],
        ["H5", "AUROC de inpainting, forense combinado menos TruFor", S.signo(H["H5"]["diferencia_auroc_C4"], 4),
         f"[{S.signo(H['H5']['ic95'][0], 4)}, {S.signo(H['H5']['ic95'][1], 4)}]", _p(H["H5"]["p_holm"]), ver[H["H5"]["veredicto"]]],
    ]
    cols = ["", "Contraste", "Diferencia", "IC 95 %", "p de Holm", "Veredicto"]
    nota = ("Evaluación confirmatoria única en el test final, con una semilla por sistema y las hipótesis registradas antes de abrirlo. "
            "Holm sobre H1 a H5 (α = 0.05), p unilaterales por bootstrap agrupado.\nFuente: results/final/evaluacion_final.json, campo hipotesis.H<k>.")
    png("tab_02_hipotesis", "Hipótesis H1 a H5", None, cols, filas, nota, enfasis=None,
        anchos=[0.3, 3.2, 1.7, 2.1, 0.7, 0.9], ancho_fig=7.4, fsize=5.2)
    tex("tab_hipotesis.tex", "Hipótesis en el test final (Holm, $\\alpha = 0.05$).", "hipotesis", "llcccc", cols, filas)


def condiciones():
    conds = [f"C{i}" for i in range(10)]
    filas = [[S.SISTEMAS[s]] + [f"{D.sistema(s)['ensemble_final']['por_condicion'][c]['acierto']:.3f}" for c in conds]
             for s in D.ORDEN]
    cols = ["Sistema"] + [S.CONDICIONES[c] for c in conds]
    nota = ("Acierto de la clase más probable por condición del test final, antes de la abstención (ensemble de 3 semillas). "
            "La edición nunca vista no tiene etiqueta y se mide con la AUROC de U.\n"
            "Fuente: results/final/resultados_completos.json, campo sistemas.<s>.ensemble_final.por_condicion.<C>.acierto.")
    png("tab_03_condiciones", "Acierto por condición en el test final", [("legítimo y ediciones", 1, 6), ("faltantes y controles", 7, 10)],
        cols, filas, nota, anchos=[1.3] + [0.95] * 10, ancho_fig=8.6, fsize=4.9)
    tex("tab_condiciones.tex", "Acierto por condición en el test final (ensemble de 3 semillas).", "condiciones",
        "l" + "c" * 10, cols, filas)


def especialistas():
    E = D.j("especialistas.json")
    v, n, f = E["visual"], E["narrativo"], E["forense"]
    filas = [
        ["Detector de daño", v["modelo"], "mAP50 de máscara, validación", f"{v['validacion']['mask_map50']:.3f}"],
        ["", "", "mAP50 de caja, validación", f"{v['validacion']['box_map50']:.3f}"],
        ["", "", "mAP50-95 de máscara, validación", f"{v['validacion']['mask_map50_95']:.3f}"],
        ["NLI del relato", "XLM-R ajustado", "tipo de daño exacto, relatos nuevos (n = 198)", f"{n['tipo_exacto']:.3f}"],
        ["", "", "familia de daño", f"{n['familia']:.3f}"],
        ["", "", "polaridad", f"{n['polaridad']:.3f}"],
        ["TruFor", "pesos públicos, solo inferencia", "AUROC de edición local, validación", f"{f['trufor_auroc_edicion_local_validacion']:.3f}"],
        ["Detector de inpainting", "boosting sobre ruido local", "AUROC, inpainting de regiones frente al original, validación",
         f"{f['inpainting_validacion']['val_auroc']['CAJA']:.3f}"],
    ]
    cols = ["Especialista", "Modelo", "Métrica", "Valor"]
    nota = ("Una corrida por especialista (sin desviación entre semillas). El detector de daño se eligió entre cuatro YOLO11 por mAP50 de máscara en validación.\n"
            "Fuente: results/final/especialistas.json, campos visual, narrativo y forense.")
    png("tab_04_especialistas", "Especialistas finales", None, cols, filas, nota, enfasis=None,
        anchos=[1.3, 1.9, 3.2, 0.6], ancho_fig=7.0, fsize=5.4)
    tex("tab_especialistas.tex", "Especialistas finales.", "especialistas", "lllc", cols, filas)


def main():
    for f in (principal, hipotesis, condiciones, especialistas):
        f()
        print("ok", f.__name__)


if __name__ == "__main__":
    main()
