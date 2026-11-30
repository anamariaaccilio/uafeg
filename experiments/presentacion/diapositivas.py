"""Diapositivas de resultado (una figura compuesta por experimento) y sus gráficos solos.

    python -m experiments.presentacion.diapositivas

Cada diapositiva tiene etiqueta de sección, título-hallazgo, caja de hipótesis, gráfico, tarjetas con números reales y
píldora de veredicto. El gráfico solo se exporta además en presentacion/final/graficos/. Todo se lee de results/.
"""
from __future__ import annotations

import numpy as np

from experiments.presentacion import datos as D
from experiments.presentacion import estilo as S
from experiments.presentacion.estilo import ENFASIS, GRIS, GRIS_CLARO, TINTA, TINTA_2, TINTA_3

CHART = [0.17, 0.27, 0.45, 0.37]  # área del gráfico en la diapositiva (con caja de hipótesis)
CARD_X, CARD_W = 0.675, 0.28


def _cards(fig, cards, top=0.655, h=0.135, gap=0.022):
    for k, (numero, texto, color) in enumerate(cards):
        S.tarjeta(fig, CARD_X, top - (k + 1) * h - k * gap, CARD_W, h, numero, texto, color=color)


def _solo(dibujar, nombre, w=5.2, h=3.0):
    fig = S.lienzo(w, h)
    ax = fig.add_axes([0.24, 0.16, 0.70, 0.74])
    dibujar(ax, fig)
    S.guardar(fig, nombre, "graficos")


def _barras_ic(ax, sistemas, metrica, enfasis="UAFEG_v2", xlabel="", xlim=None, ref=None, etiqueta_enf=None,
               fmt=3):
    vals = [D.ic(s, metrica) for s in sistemas]
    y = np.arange(len(sistemas))[::-1]
    for yi, s, (v, lo, hi) in zip(y, sistemas, vals):
        c = ENFASIS if s == enfasis else GRIS_CLARO
        ax.barh(yi, v, height=0.62, color=c, zorder=2)
        ax.errorbar(v, yi, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=TINTA if s == enfasis else TINTA_2,
                    elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
        ax.text(hi + (xlim[1] - xlim[0]) * 0.012 if xlim else hi, yi, S.num(v, fmt), va="center", fontsize=5.6,
                color=ENFASIS if s == enfasis else TINTA_2, fontweight="bold" if s == enfasis else "normal")
    ax.set_yticks(y, [S.SISTEMAS[s] for s in sistemas])
    for t, s in zip(ax.get_yticklabels(), sistemas):
        if s == enfasis:
            t.set_color(ENFASIS)
            t.set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(xlabel)
    if xlim:
        ax.set_xlim(*xlim)
    if ref is not None:
        ax.axvline(ref[0], color=TINTA_3, lw=0.5, ls=(0, (2, 2)), zorder=1)
        ax.text(ref[0], y.max() + 0.75, ref[1], fontsize=5, color=TINTA_3, ha="center", va="bottom")
    ax.grid(axis="x", color=S.LINEA, lw=0.4, zorder=0)
    ax.set_ylim(-0.6, len(sistemas) - 0.2)
    if etiqueta_enf:
        k = sistemas.index(enfasis)
        yi = y[k]
        v = vals[k][2]
        S.marco_enfasis(ax, ax.get_xlim()[0], yi - 0.42, v + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.11, yi + 0.42,
                        etiqueta_enf)


def _orden(metrica, desc=True, sistemas=D.ORDEN):
    return sorted(sistemas, key=lambda s: D.ic(s, metrica)[0], reverse=desc)


# ---------------------------------------------------------------- 1. H1
def h1():
    H = D.final()["hipotesis"]["H1"]
    sis = _orden("pr_auc_suspicious")
    pos = sis.index("UAFEG_v2") + 1

    def chart(ax, fig):
        _barras_ic(ax, sis, "pr_auc_suspicious", xlabel="PR-AUC de Sospechoso en el test final (IC 95 %)",
                   xlim=(0.4, 1.0), etiqueta_enf=f"{pos}.º de {len(sis)}")
    fig, top = S.diapositiva("Principal · H1", "UAFEG detecta mejor los reclamos sospechosos",
                             "UAFEG supera a late fusion en PR-AUC de Sospechoso en el test final.")
    ax = fig.add_axes(CHART)
    chart(ax, fig)
    lf_c = D.ic("LF_v2_corregida", "pr_auc_suspicious")[0]
    u = D.ic("UAFEG_v2", "pr_auc_suspicious")[0]
    _cards(fig, [
        (S.signo(H["diferencia"]), f"PR-AUC frente a late fusion\nIC 95 % [{S.signo(H['ic95'][0])}, {S.signo(H['ic95'][1])}]", ENFASIS),
        (f"{S.num(D.ic('UAFEG_v2', 'nll')[0])} vs {S.num(D.ic('LF_v2', 'nll')[0], 2)}", "NLL de UAFEG y de late fusion\n(menor es mejor)", TINTA),
        (S.signo(u - lf_c), "frente a late fusion corregida,\nlos intervalos se solapan", GRIS),
    ])
    S.veredicto(fig, "Se cumple", f"p de Holm < 0.001. La ventaja grande viene de un error de late fusion; frente a la versión corregida es de {S.signo(u - lf_c)}.")
    S.pie(fig, "05 · Resultado principal", nota="Gráfico: ensemble de 3 semillas, IC 95 % por bootstrap agrupado por imagen. Tarjetas de la hipótesis: evaluación confirmatoria con 1 semilla.")
    S.guardar(fig, "res_01_h1_prauc", "diapositivas")
    _solo(chart, "res_01_h1_prauc")


# ---------------------------------------------------------------- 2. H2
def h2():
    H = D.final()["hipotesis"]["H2"]
    sis = _orden("falsas_acusaciones", desc=False)

    def chart(ax, fig):
        _barras_ic(ax, sis, "falsas_acusaciones", xlabel="Reclamos legítimos marcados como Sospechoso (IC 95 %)",
                   xlim=(0, 1.0))
        k = sis.index("DS_v2")
        y = len(sis) - 1 - k
        ax.annotate("acusa poco porque casi no detecta\nfoto de otro vehículo ni inpainting", xy=(D.ic("DS_v2", "falsas_acusaciones")[2] + 0.06, y),
                    xytext=(0.42, y + 0.15), fontsize=4.8, color=TINTA_2, va="center",
                    arrowprops=dict(arrowstyle="-", color=TINTA_3, lw=0.4))
    fig, top = S.diapositiva("H2 · Falsas acusaciones", "UAFEG acusa a menos legítimos que late fusion",
                             "Con el mismo recall de Sospechoso, UAFEG marca menos reclamos legítimos que late fusion.")
    ax = fig.add_axes(CHART)
    chart(ax, fig)
    pc = D.sistema("DS_v2")["ensemble_final"]["por_condicion"]
    _cards(fig, [
        (S.signo(H["diferencia_fpr_lf_menos_uafeg"]), f"menos falsas acusaciones que late fusion\nIC 95 % [{S.signo(H['ic95'][0])}, {S.signo(H['ic95'][1])}]", ENFASIS),
        (f"{S.num(H['fpr_uafeg'])} vs {S.num(H['fpr_lf'])}", "tasa de UAFEG y de late fusion\nen originales y controles benignos", TINTA),
        (f"{S.num(pc['C2']['acierto'], 2)} y {S.num(pc['C4']['acierto'], 2)}", "acierto de DeepSets en foto de otro\nvehículo y en inpainting", GRIS),
    ])
    S.veredicto(fig, "Se cumple", "p de Holm < 0.001. DeepSets acusa todavía menos, a costa de no ver las ediciones.")
    S.pie(fig, "06 · Hipótesis H2", nota="Gráfico: ensemble de 3 semillas, IC 95 % por bootstrap agrupado por imagen. Tarjetas de la hipótesis: evaluación confirmatoria con 1 semilla.")
    S.guardar(fig, "res_02_h2_falsas_acusaciones", "diapositivas")
    _solo(chart, "res_02_h2_falsas_acusaciones")


# ---------------------------------------------------------------- 3. H3
def h3():
    H = D.final()["hipotesis"]["H3"]
    sis = sorted(D.ORDEN, key=lambda s: D.sistema(s)["ensemble_final"]["auroc_U_C10"], reverse=True)
    tru = D.completos()["forense_por_condicion_final"]["C10"]["trufor"]

    def chart(ax, fig):
        y = np.arange(len(sis))[::-1]
        for yi, s in zip(y, sis):
            v = D.sistema(s)["ensemble_final"]["auroc_U_C10"]
            c = ENFASIS if s == "UAFEG_v2" else GRIS_CLARO
            ax.barh(yi, v - 0.5, left=0.5, height=0.62, color=c, zorder=2)
            ax.text(v + 0.008, yi, S.num(v), va="center", fontsize=5.6, color=ENFASIS if s == "UAFEG_v2" else TINTA_2)
        ax.set_yticks(y, [S.SISTEMAS[s] for s in sis])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.axvline(0.5, color=TINTA_3, lw=0.5)
        ax.axvline(tru, color=S.FORENSE, lw=0.8, ls=(0, (2, 1.5)))
        ax.text(tru - 0.005, y.max() + 0.7, f"TruFor solo {S.num(tru)}", color=S.FORENSE, fontsize=5.2, ha="right", va="bottom")
        ax.text(0.505, y.max() + 0.7, "azar", color=TINTA_3, fontsize=5, va="bottom")
        ax.set_xlim(0.35, 1.0)
        ax.set_ylim(-0.6, len(sis) + 0.2)
        ax.grid(axis="x", color=S.LINEA, lw=0.4, zorder=0)
        ax.set_xlabel("AUROC de la incertidumbre U para detectar la edición nunca vista")
    fig, top = S.diapositiva("H3 · Incertidumbre", "La incertidumbre no avisa de ediciones nuevas",
                             "La incertidumbre de UAFEG separa la edición nunca vista mejor que la de late fusion.")
    ax = fig.add_axes(CHART)
    chart(ax, fig)
    _cards(fig, [
        (S.signo(H["diferencia_auroc"], 4), f"AUROC de UAFEG menos late fusion\nIC 95 % [{S.signo(H['ic95'][0])}, {S.signo(H['ic95'][1])}]", ENFASIS),
        (f"{S.num(H['auroc_uafeg'])} vs {S.num(H['auroc_lf'])}", "AUROC de U en UAFEG y en late fusion,\ncerca del azar (0.5)", TINTA),
        (S.num(tru), "AUROC de TruFor solo en la\nmisma edición (inversión de color)", S.FORENSE),
    ])
    S.veredicto(fig, "No se cumple", f"p de Holm = {H['p_holm']:.3f}. U mide la duda entre clases conocidas, no la novedad de la imagen.")
    S.pie(fig, "07 · Hipótesis H3", nota="Gráfico: ensemble de 3 semillas, IC 95 % por bootstrap agrupado por imagen. Tarjetas de la hipótesis: evaluación confirmatoria con 1 semilla.")
    S.guardar(fig, "res_03_h3_incertidumbre", "diapositivas")
    _solo(chart, "res_03_h3_incertidumbre")


# ---------------------------------------------------------------- 4. H4
def h4():
    H = D.final()["hipotesis"]["H4"]
    sis = ["UAFEG_v2", "LF_v2_corregida", "LF_v2", "DS_v2"]

    def chart(ax, fig):
        for s in sis[::-1]:
            ef = D.sistema(s)["ensemble_final"]
            c = [p["cobertura"] for p in ef["curva_riesgo_cobertura"]]
            r = [p["riesgo"] for p in ef["curva_riesgo_cobertura"]]
            col = ENFASIS if s == "UAFEG_v2" else GRIS_CLARO
            lw = 1.4 if s == "UAFEG_v2" else 0.9
            ax.plot(c, r, color=col, lw=lw, zorder=3 if s == "UAFEG_v2" else 2)
            a = ef["abstencion_ltt"]
            ax.plot(a["cobertura"], a["riesgo_aceptados"], "o", ms=3.4 if s == "UAFEG_v2" else 2.6,
                    mfc=col, mec="white", mew=0.5, zorder=4)
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], color=ENFASIS, lw=1.4, marker="o", ms=3, mec="white", label="UAFEG")]
        hs.append(Line2D([], [], color=GRIS_CLARO, lw=0.9, marker="o", ms=2.6, mec="white",
                         label="late fusion, late fusion corregida y DeepSets"))
        ax.legend(handles=hs, loc="upper left", fontsize=5, handlelength=1.4, borderaxespad=0.2)
        ax.axhline(0.10, color=TINTA_3, lw=0.5, ls=(0, (2, 2)))
        ax.text(0.11, 0.104, "riesgo objetivo 0.10", fontsize=5, color=TINTA_3, va="bottom")
        ax.axvline(0.80, color=TINTA_3, lw=0.5, ls=(0, (2, 2)))
        ax.text(0.79, 0.36, "cobertura pedida 0.80", fontsize=5, color=TINTA_3, ha="right", va="top")
        a = D.sistema("UAFEG_v2")["ensemble_final"]["abstencion_ltt"]
        ax.annotate("punto de operación\nfijado en validación", xy=(a["cobertura"], a["riesgo_aceptados"]),
                    xytext=(0.30, 0.17), fontsize=5, color=ENFASIS,
                    arrowprops=dict(arrowstyle="-", color=ENFASIS, lw=0.5))
        ax.set_xlim(0.1, 1.0)
        ax.set_ylim(0, 0.37)
        ax.set_xlabel("Cobertura (fracción de reclamos que el sistema decide)")
        ax.set_ylabel("Riesgo en lo decidido")
        ax.grid(color=S.LINEA, lw=0.4, zorder=0)
    fig, top = S.diapositiva("H4 · Abstención", "UAFEG controla el riesgo, pero deriva demasiado",
                             "Con abstención Learn then Test, el riesgo queda bajo 0.10 y la cobertura llega a 0.80.")
    ax = fig.add_axes(CHART)
    chart(ax, fig)
    _cards(fig, [
        (S.num(H["riesgo_aceptados"]), f"riesgo en lo decidido, bajo 0.10\nIC 95 % [{S.num(H['ic95_riesgo'][0])}, {S.num(H['ic95_riesgo'][1])}]", S.VERDE),
        (S.num(H["cobertura"]), f"cobertura, por debajo de 0.80\nIC 95 % [{S.num(H['ic95_cobertura'][0])}, {S.num(H['ic95_cobertura'][1])}]", S.ROJO),
        (S.num(D.sistema("LF_v2_corregida")["ensemble_final"]["abstencion_ltt"]["riesgo_aceptados"]),
         "riesgo de late fusion corregida\ncon su umbral de validación", GRIS),
    ])
    S.veredicto(fig, "No se cumple", "El riesgo cumple, la cobertura no. Solo UAFEG y UAFEG sin gate quedan bajo 0.10 en el test final.")
    S.pie(fig, "08 · Hipótesis H4", nota="Gráfico: ensemble de 3 semillas, IC 95 % por bootstrap agrupado por imagen. Tarjetas de la hipótesis: evaluación confirmatoria con 1 semilla.")
    S.guardar(fig, "res_04_h4_riesgo_cobertura", "diapositivas")
    _solo(chart, "res_04_h4_riesgo_cobertura")


# ---------------------------------------------------------------- 5. H5
def h5():
    H = D.final()["hipotesis"]["H5"]
    fx = D.completos()["forense_por_condicion_final"]
    conds = ["C3", "C4", "C5", "C10"]
    met = [("trufor", "TruFor", "#B7AEDB"), ("inpainting_v2", "detector de inpainting", "#8E81C4"),
           ("combinado", "combinado", S.FORENSE)]

    def chart(ax, fig):
        x = np.arange(len(conds))
        w = 0.26
        for k, (m, nom, col) in enumerate(met):
            for i, c in enumerate(conds):
                v = fx[c][m]
                is_enf = (c == "C4" and m == "combinado")
                ax.bar(x[i] + (k - 1) * w, v - 0.4, bottom=0.4, width=w * 0.92, color=ENFASIS if is_enf else col, zorder=2)
                ax.text(x[i] + (k - 1) * w, v + 0.008, S.num(v, 2), ha="center", va="bottom", fontsize=4.6,
                        color=ENFASIS if is_enf else TINTA_2, fontweight="bold" if is_enf else "normal")
            ax.bar(0, 0, color=col, label=nom)
        ax.set_xticks(x, [f"{S.CONDICIONES[c]}" for c in conds])
        ax.set_ylim(0.4, 1.02)
        ax.axhline(0.5, color=TINTA_3, lw=0.5, ls=(0, (2, 2)))
        ax.set_ylabel("AUROC frente al original")
        ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.12), handlelength=0.9, columnspacing=1.0)
        ax.grid(axis="y", color=S.LINEA, lw=0.4, zorder=0)
        ax.tick_params(axis="x", length=0)
    fig, top = S.diapositiva("H5 · Forense", "Sumar el detector de inpainting ayuda poco a TruFor",
                             "Combinar el detector de inpainting con TruFor mejora la AUROC de inpainting frente al original.")
    ax = fig.add_axes([0.09, 0.27, 0.53, 0.33])
    chart(ax, fig)
    _cards(fig, [
        (S.signo(H["diferencia_auroc_C4"]), f"AUROC del combinado menos TruFor\nIC 95 % [{S.signo(H['ic95'][0])}, {S.signo(H['ic95'][1])}]", ENFASIS),
        (S.num(H["auroc_inpainting_solo"]), "detector de inpainting solo en\ninpainting, mejor que ambos", S.FORENSE),
        (S.num(fx["C3"]["inpainting_v2"]), "el mismo detector en copiar y pegar,\nal nivel del azar", GRIS),
    ])
    S.veredicto(fig, "Se cumple", "p de Holm < 0.001. La combinación promedia los dos y queda bajo el mejor en cada edición.")
    S.pie(fig, "09 · Hipótesis H5", nota="Gráfico: ensemble de 3 semillas, IC 95 % por bootstrap agrupado por imagen. Tarjetas de la hipótesis: evaluación confirmatoria con 1 semilla.")
    S.guardar(fig, "res_05_h5_forense", "diapositivas")
    _solo(chart, "res_05_h5_forense")


# ---------------------------------------------------------------- 6. condiciones
def condiciones():
    sis = list(D.ORDEN)
    conds = [f"C{i}" for i in range(10)]
    M = np.array([[D.sistema(s)["ensemble_final"]["por_condicion"][c]["acierto"] for c in conds] for s in sis])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("acierto", ["#FFFFFF", "#DDE5EE", "#7C93AC", "#2E4A66"])

    def chart(ax, fig):
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for k in range(M.shape[1]):
                v = M[i, k]
                ax.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=4.8,
                        color="white" if v > 0.62 else TINTA, fontweight="bold" if sis[i] == "UAFEG_v2" else "normal")
        ax.set_yticks(range(len(sis)), [S.SISTEMAS[s] for s in sis])
        ax.set_xticks(range(len(conds)), [S.CONDICIONES[c] for c in conds], rotation=35, ha="right", rotation_mode="anchor")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((-0.5, -0.5), len(conds), 1, fill=False, ec=ENFASIS, lw=1.2, zorder=5))
        ax.get_yticklabels()[0].set_color(ENFASIS)
        ax.get_yticklabels()[0].set_fontweight("bold")
        for k, c in enumerate(conds):
            if c in ("C0", "C8"):
                ax.text(k, -0.85, "legítimo", ha="center", fontsize=4.4, color=TINTA_3)
    fig, top = S.diapositiva("Robustez · Condiciones", "UAFEG falla donde falta una foto de referencia",
                             "Acierto de la clase más probable por condición del test final, antes de la abstención.",
                             rotulo_hipotesis="QUÉ SE MIDE")
    ax = fig.add_axes([0.17, 0.29, 0.47, 0.36])
    chart(ax, fig)
    pc = D.sistema("UAFEG_v2")["ensemble_final"]["por_condicion"]
    pd = D.sistema("DS_v2")["ensemble_final"]["por_condicion"]
    _cards(fig, [
        (S.num(pc["C2"]["acierto"], 2), "acierto de UAFEG con foto de otro\nvehículo, su peor condición", S.ROJO),
        (f"{S.num(pc['C3']['acierto'], 2)} vs {S.num(pd['C3']['acierto'], 2)}", "copiar y pegar en UAFEG y en DeepSets", ENFASIS),
        (S.num(pc["C0"]["acierto"], 2), "acierto en originales; el precio\nes acusar a más legítimos", GRIS),
    ])
    S.veredicto(fig, "Descriptivo", "Las reglas fijas aciertan en las ediciones porque marcan casi todo como Sospechoso.")
    S.pie(fig, "10 · Robustez por condición")
    S.guardar(fig, "res_06_condiciones", "diapositivas")
    _solo(chart, "res_06_condiciones", w=6.0, h=3.2)


# ---------------------------------------------------------------- 7. calibración
def calibracion():
    fd = D.figuras_datos()["fiabilidad"]
    pares = [("UAFEG", "UAFEG_v2", ENFASIS), ("late fusion", "LF_v2", GRIS), ("late fusion corregida", "LF_v2_corregida", GRIS)]

    def chart_multi(axs):
        for ax, (nom, s, col) in zip(axs, pares):
            b = [x for x in fd[nom] if x["n"] > 0]
            conf = np.array([x["confianza"] for x in b])
            acc = np.array([x["acierto"] for x in b])
            n = np.array([x["n"] for x in b])
            ax.plot([0, 1], [0, 1], color=TINTA_3, lw=0.5, ls=(0, (2, 2)))
            # IC 95 % de Wilson del acierto por bin
            z = 1.96
            den = 1 + z ** 2 / n
            cen = (acc + z ** 2 / (2 * n)) / den
            half = z * np.sqrt(acc * (1 - acc) / n + z ** 2 / (4 * n ** 2)) / den
            ax.vlines(conf, cen - half, cen + half, color=col, lw=0.6)
            ax.scatter(conf, acc, s=6 + 40 * n / n.max(), color=col, zorder=3, ec="white", lw=0.3)
            ax.plot(conf, acc, color=col, lw=0.8)
            e, br = S.num(D.ic(s, "ece")[0]), S.num(D.ic(s, "brier")[0])
            ax.set_title(nom, color=ENFASIS if s == "UAFEG_v2" else TINTA, fontsize=6.2)
            ax.text(0.04, 0.93, f"ECE {e}\nBrier {br}", fontsize=5.2, va="top", color=col if s == "UAFEG_v2" else TINTA_2,
                    transform=ax.transAxes)
            ax.set_xlim(0.3, 1)
            ax.set_ylim(0, 1.02)
            ax.set_aspect("auto")
            ax.grid(color=S.LINEA, lw=0.4)
            ax.set_xlabel("confianza")
        axs[0].set_ylabel("acierto observado")
        for ax in axs[1:]:
            ax.tick_params(labelleft=False)
    fig, top = S.diapositiva("Calibración", "Las probabilidades de UAFEG significan lo que dicen",
                             "Diagrama de fiabilidad en el test final; la diagonal es la calibración perfecta.",
                             rotulo_hipotesis="QUÉ SE MIDE")
    axs = [fig.add_axes([0.085 + k * 0.19, 0.29, 0.165, 0.31]) for k in range(3)]
    chart_multi(axs)
    fig.text(0.085, 0.163, "Tamaño del punto proporcional al número de reclamos del bin; barra = IC 95 % de Wilson.", fontsize=4.8, color=TINTA_3)
    _cards(fig, [
        (S.num(D.ic("UAFEG_v2", "ece")[0]), "ECE de UAFEG\n(error de calibración esperado)", ENFASIS),
        (S.num(D.ic("LF_v2", "ece")[0]), "ECE de late fusion, que\nse confía de más", GRIS),
        (S.num(D.ic("UAFEG_v2", "brier")[0]), "Brier de UAFEG, el menor\nde los nueve sistemas", TINTA),
    ])
    S.veredicto(fig, "Descriptivo", "Late fusion corregida también queda bien calibrada (ECE 0.035); la original no.")
    S.pie(fig, "11 · Calibración")
    S.guardar(fig, "res_07_calibracion", "diapositivas")
    fig = S.lienzo(6.0, 2.4)
    axs = [fig.add_axes([0.08 + k * 0.31, 0.2, 0.26, 0.66]) for k in range(3)]
    chart_multi(axs)
    S.guardar(fig, "res_07_calibracion", "graficos")


# ---------------------------------------------------------------- 8. gate
def gate():
    G = D.figuras_datos()["gate"]["por_tipo"]
    tipos = [("afirmacion", "afirmación", S.RELATO), ("visual", "observación visual", S.IMAGEN),
             ("trufor", "TruFor", S.FORENSE), ("inpainting", "detector de inpainting", S.FORENSE)]
    conds = [f"C{i}" for i in range(11)]

    def chart_multi(axs):
        for ax, (t, nom, col) in zip(axs, tipos):
            cs = [c for c in conds if c in G[t]]
            for k, c in enumerate(cs):
                q = G[t][c]["cuantiles"]
                enf = (t == "trufor" and c == "C9")
                cc = ENFASIS if enf else col
                ax.plot([q[0], q[4]], [k, k], color=cc, lw=0.5, alpha=0.7)
                ax.plot([q[1], q[3]], [k, k], color=cc, lw=2.6, solid_capstyle="butt", alpha=0.85)
                ax.plot(q[2], k, "|", color="white", ms=3, mew=0.8)
            ax.set_yticks(range(len(cs)), [S.CONDICIONES[c] for c in cs])
            ax.set_ylim(len(cs) - 0.4, -0.6)
            ax.set_xlim(0.3, 0.85)
            ax.set_xticks([0.4, 0.6, 0.8])
            ax.set_title(nom, color=col, fontsize=6.2)
            ax.grid(axis="x", color=S.LINEA, lw=0.4)
            ax.tick_params(axis="y", length=0, labelsize=4.8)
            ax.set_xlabel("g", fontsize=6)
        for ax in axs[1:]:
            ax.tick_params(labelleft=False)
    fig, top = S.diapositiva("Dentro del gate", "En fotos borrosas el gate baja el peso de los forenses",
                             "Distribución de g por especialista y condición; barra gruesa = cuartiles, fina = percentiles 5 a 95.",
                             rotulo_hipotesis="QUÉ SE MIDE")
    axs = [fig.add_axes([0.14 + k * 0.13, 0.25, 0.115, 0.37]) for k in range(4)]
    chart_multi(axs)
    tr, inp, v = G["trufor"], G["inpainting"], G["visual"]
    _cards(fig, [
        (f"{S.num(tr['C0']['cuantiles'][2])} a {S.num(tr['C9']['cuantiles'][2])}", "mediana de g de TruFor, de la foto\noriginal a la foto borrosa", ENFASIS),
        (f"{S.num(inp['C0']['cuantiles'][2])} a {S.num(inp['C9']['cuantiles'][2])}", "lo mismo en el detector de inpainting", S.FORENSE),
        (f"{v['C9']['n']} de {v['C0']['n']}", "observaciones visuales en fotos borrosas\nfrente a originales (el detector no ve)", S.IMAGEN),
    ])
    S.veredicto(fig, "Descriptivo", "Fuera de las fotos borrosas, g cambia poco entre condiciones; el gate corrige poco por sí solo.")
    S.pie(fig, "12 · Dentro del gate")
    S.guardar(fig, "res_08_gate", "diapositivas")
    fig = S.lienzo(6.4, 2.6)
    axs = [fig.add_axes([0.14 + k * 0.215, 0.17, 0.19, 0.72]) for k in range(4)]
    chart_multi(axs)
    S.guardar(fig, "res_08_gate", "graficos")


# ---------------------------------------------------------------- 9. fidelidad
def fidelidad():
    F = D.completos()["fidelidad_final"]
    n = F["n"]

    def wilson(p):
        z = 1.96
        den = 1 + z ** 2 / n
        c = (p + z ** 2 / (2 * n)) / den
        h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
        return c - h, c + h
    filas = [("la de mayor g", F["cambio_decision_top_g"], ENFASIS), ("una al azar", F["cambio_decision_azar"], GRIS_CLARO)]

    def chart(ax, fig):
        for k, (nom, p, col) in enumerate(filas):
            lo, hi = wilson(p)
            ax.barh(1 - k, p * 100, color=col, height=0.55, zorder=2)
            ax.errorbar(p * 100, 1 - k, xerr=[[p * 100 - lo * 100], [hi * 100 - p * 100]], fmt="none", ecolor=TINTA,
                        elinewidth=0.6, capsize=2)
            ax.text(hi * 100 + 0.15, 1 - k, f"{p * 100:.1f} %", va="center", fontsize=6, color=col if k == 0 else TINTA_2,
                    fontweight="bold" if k == 0 else "normal")
        ax.set_yticks([1, 0], [f[0] for f in filas])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 8)
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlabel("Reclamos cuya decisión cambia al quitar una observación visual (%)")
        ax.grid(axis="x", color=S.LINEA, lw=0.4, zorder=0)
    fig, top = S.diapositiva("Fidelidad de la explicación", "La evidencia con mayor g pesa algo más en la decisión",
                             "Se quita del grafo una observación visual (la de mayor g o una al azar) y se vuelve a decidir.",
                             rotulo_hipotesis="QUÉ SE MIDE")
    ax = fig.add_axes([0.17, 0.31, 0.45, 0.28])
    chart(ax, fig)
    fig.text(0.17, 0.185, f"{n} reclamos del test final con al menos dos observaciones visuales; barra = IC 95 % de Wilson.",
             fontsize=4.8, color=TINTA_3)
    _cards(fig, [
        (f"{F['cambio_decision_top_g'] * 100:.1f} %", "cambia la decisión al quitar\nla observación de mayor g", ENFASIS),
        (f"{F['cambio_decision_azar'] * 100:.1f} %", "cambia al quitar una al azar", GRIS),
        (f"{S.num(F['delta_p_sus_top_g'])} vs {S.num(F['delta_p_sus_azar'])}", "cambio medio de P(Sospechoso),\nmayor g frente a azar", TINTA),
    ])
    S.veredicto(fig, "Parcial", "g señala piezas que el modelo usa, pero la rama sin gate también sostiene la decisión.")
    S.pie(fig, "13 · Fidelidad de la explicación")
    S.guardar(fig, "res_09_fidelidad", "diapositivas")
    _solo(chart, "res_09_fidelidad", w=5.2, h=2.0)


# ---------------------------------------------------------------- 10. entrenamiento
def entrenamiento():
    from experiments.presentacion.yolo_logs import curvas
    C = curvas()
    elegido = "y11l_640_aug"
    nombres = {"y11m_640_aug": "YOLO11m, 640 px", "y11m_1024_aug": "YOLO11m, 1024 px", "y11l_640_aug": "YOLO11l, 640 px",
               "y11l_1024_aug": "YOLO11l, 1024 px"}

    def suav(v, w=9):
        v = np.asarray(v, float)
        pad = np.pad(v, (w // 2, w // 2), mode="edge")
        m = np.convolve(pad, np.ones(w) / w, mode="valid")
        sd = np.array([pad[i:i + w].std() for i in range(len(v))])
        return m, sd

    def panel(ax, key, ylabel, label_ends=True):
        for run in sorted(C, key=lambda r: r == elegido):
            r = C[run]
            e = np.array(r["epoca"])
            m, sd = suav(r[key])
            col = ENFASIS if run == elegido else GRIS_CLARO
            ax.fill_between(e, m - sd, m + sd, color=col, alpha=0.25 if run == elegido else 0.35, lw=0)
            ax.plot(e, m, color=col if run == elegido else GRIS, lw=1.2 if run == elegido else 0.7)
            ax.plot([], [], color=col if run == elegido else GRIS, lw=1.2 if run == elegido else 0.7,
                    label=nombres[run] + (" (elegido)" if run == elegido else ""))
        if label_ends:
            hs, ls = ax.get_legend_handles_labels()
            ax.legend(hs[::-1], ls[::-1], loc="lower right", fontsize=4.6, handlelength=1.2)
        ax.set_xlabel("época")
        ax.set_ylabel(ylabel)
        ax.grid(color=S.LINEA, lw=0.4)
        ax.set_xlim(0, 190)

    fig, top = S.diapositiva("Especialistas · Detector de daño", "El detector de daño aprende, pero llega bajo",
                             "Cuatro detectores YOLO11 con aumentos, entrenados en Kaggle (T4); se eligió el de mejor mAP50 de máscara en validación.",
                             rotulo_hipotesis="QUÉ SE MIDE")
    a1 = fig.add_axes([0.085, 0.29, 0.24, 0.31])
    a2 = fig.add_axes([0.39, 0.29, 0.22, 0.31])
    panel(a1, "seg_loss", "pérdida de máscara (train)", label_ends=False)
    panel(a2, "mask_map50", "mAP50 de máscara (validación)")
    a1.set_title("entrenamiento", fontsize=6.2)
    a2.set_title("validación", fontsize=6.2)
    fig.text(0.085, 0.172, "Línea = media móvil de 9 épocas; banda = ±1 desviación estándar en la misma ventana (una corrida por configuración).",
             fontsize=4.6, color=TINTA_3)
    E = D.j("especialistas.json")["visual"]
    nli = D.j("especialistas.json")["narrativo"]
    _cards(fig, [
        (S.num(E["validacion"]["mask_map50"]), f"mAP50 de máscara en validación\n(YOLO11l-seg, 640 px, {E['epocas']} épocas)", ENFASIS),
        (S.num(E["validacion"]["box_map50"]), "mAP50 de caja en validación", S.IMAGEN),
        (S.num(nli["tipo_exacto"]), "NLI del relato, tipo de daño exacto\nen relatos con frases nuevas", S.RELATO),
    ])
    S.veredicto(fig, "Descriptivo", "La percepción visual es el cuello de botella; con percepción perfecta UAFEG llegaría a 0.975.")
    S.pie(fig, "04 · Especialistas")
    S.guardar(fig, "res_10_entrenamiento", "diapositivas")
    fig = S.lienzo(6.4, 2.6)
    a1 = fig.add_axes([0.08, 0.18, 0.36, 0.72])
    a2 = fig.add_axes([0.53, 0.18, 0.36, 0.72])
    panel(a1, "seg_loss", "pérdida de máscara (train)", label_ends=False)
    panel(a2, "mask_map50", "mAP50 de máscara (validación)")
    S.guardar(fig, "res_10_entrenamiento", "graficos")


# ---------------------------------------------------------------- 11. diagnóstico de late fusion
def diagnostico_lf():
    Dg = D.j("diagnostico_late_fusion.json")
    circ = Dg["fuera_de_rango_train"]["B1"]["circunstancia"]
    b1, b1c = Dg["unimodales"]["B1"], Dg["unimodales_corregidos"]["B1"]

    def chart(a1, a2):
        parts = [("train", 0.0), ("validación", circ["frac_fuera_val"]), ("test final", circ["frac_fuera_final"])]
        for k, (nom, v) in enumerate(parts):
            col = ENFASIS if nom == "test final" else GRIS_CLARO
            a1.bar(k, v * 100, color=col, width=0.6, zorder=2)
            a1.text(k, v * 100 + 0.6, f"{v * 100:.1f} %", ha="center", fontsize=5.6, color=ENFASIS if nom == "test final" else TINTA_2)
        a1.set_xticks(range(3), [p[0] for p in parts])
        a1.set_ylabel("relatos con circunstancia (%)")
        a1.set_ylim(0, 28)
        a1.set_title("una entrada que train nunca vio", fontsize=6.2)
        a1.grid(axis="y", color=S.LINEA, lw=0.4, zorder=0)
        a1.tick_params(axis="x", length=0)
        rows = [("validación", b1["val"]["nll"], GRIS_CLARO), ("test final", b1["final"]["nll"], ENFASIS),
                ("test final\ncorregido", b1c["final"]["nll"], S.VERDE)]
        for k, (nom, v, col) in enumerate(rows):
            a2.bar(k, v, color=col, width=0.6, zorder=2)
            a2.text(k, v + 0.08, S.num(v), ha="center", fontsize=5.6, color=TINTA_2 if col == GRIS_CLARO else col)
        a2.set_xticks(range(3), [r[0] for r in rows])
        a2.set_ylabel("NLL del modelo de solo texto")
        a2.set_ylim(0, 4.9)
        a2.set_title("el modelo de solo texto se desborda", fontsize=6.2)
        a2.grid(axis="y", color=S.LINEA, lw=0.4, zorder=0)
        a2.tick_params(axis="x", length=0)
    fig, top = S.diapositiva("Diagnóstico · Late fusion", "Late fusion falla por una columna constante en train",
                             "La estandarización divide por la desviación de train; si es cero, un 1 nuevo se vuelve un número enorme.",
                             rotulo_hipotesis="QUÉ PASÓ")
    a1 = fig.add_axes([0.09, 0.27, 0.23, 0.32])
    a2 = fig.add_axes([0.40, 0.27, 0.23, 0.32])
    chart(a1, a2)
    lf, lfc = D.ic("LF_v2", "pr_auc_suspicious"), D.ic("LF_v2_corregida", "pr_auc_suspicious")
    _cards(fig, [
        (f"{circ['frac_fuera_final'] * 100:.1f} %", "relatos del test final que activan\nla columna circunstancia", ENFASIS),
        (f"{S.num(lf[0])} a {S.num(lfc[0])}", "PR-AUC de late fusion al recortar\nlas entradas al rango de train", S.VERDE),
        (S.num(D.ic("UAFEG_v2", "pr_auc_suspicious")[0]), "UAFEG con las mismas entradas,\nsin ninguna corrección", TINTA),
    ])
    S.veredicto(fig, "Diagnóstico", "La corrección no reentrena nada. Los veredictos de H1 y H2 se mantienen por protocolo.")
    S.pie(fig, "14 · Diagnóstico de late fusion")
    S.guardar(fig, "res_11_diagnostico_late_fusion", "diapositivas")
    fig = S.lienzo(5.6, 2.6)
    a1 = fig.add_axes([0.1, 0.17, 0.36, 0.7])
    a2 = fig.add_axes([0.6, 0.17, 0.36, 0.7])
    chart(a1, a2)
    S.guardar(fig, "res_11_diagnostico_late_fusion", "graficos")


# ---------------------------------------------------------------- 12. costo y latencia
def costo_latencia():
    L = D.latencia()
    sis = sorted(D.ORDEN, key=lambda s: D.sistema(s)["ensemble_final"]["costo_esperado"])

    def chart(ax, fig):
        y = np.arange(len(sis))[::-1]
        for yi, s in zip(y, sis):
            ef = D.sistema(s)["ensemble_final"]
            v = ef["costo_esperado"]
            cs = [c["costo"] for c in ef["costo_sensibilidad"]]
            col = ENFASIS if s == "UAFEG_v2" else GRIS_CLARO
            ax.plot([min(cs), max(cs)], [yi, yi], color=col if s == "UAFEG_v2" else GRIS, lw=0.6, alpha=0.7)
            ax.plot(v, yi, "o", color=col, ms=4, mec="white", mew=0.4, zorder=3)
            ax.text(max(cs) + 0.05, yi, S.num(v), va="center", fontsize=5.4,
                    color=ENFASIS if s == "UAFEG_v2" else TINTA_2)
        ax.set_yticks(y, [S.SISTEMAS[s] for s in sis])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.axvline(1.0, color=TINTA_3, lw=0.5, ls=(0, (2, 2)))
        ax.text(1.0, len(sis) - 0.35, "derivar todo", fontsize=4.8, color=TINTA_3, ha="center")
        ax.set_xlabel("Costo esperado por reclamo (punto = matriz declarada; línea = 27 matrices)")
        ax.grid(axis="x", color=S.LINEA, lw=0.4, zorder=0)
        ax.set_xlim(0, 3.3)
        ax.set_ylim(-0.6, len(sis) - 0.1)
    fig, top = S.diapositiva("Producto · Costo y latencia", "UAFEG es de los más baratos de operar",
                             "Costos declarados antes de abrir el test: falsa acusación 5, fraude no detectado 10, derivación 1.",
                             rotulo_hipotesis="QUÉ SE MIDE")
    ax = fig.add_axes(CHART)
    chart(ax, fig)
    cards = [(S.num(D.sistema("UAFEG_v2")["ensemble_final"]["costo_esperado"]), "costo esperado de UAFEG\n(UAFEG sin gate: "
              + S.num(D.sistema("UAFEG_sin_gate")["ensemble_final"]["costo_esperado"]) + ")", ENFASIS)]
    if L:
        st, ct = L["cpu_sin_trufor"], L["cpu_con_trufor"]
        cards.append((f"{st['segundos_por_reclamo_media']:.0f} s", f"por reclamo en CPU de 4 núcleos, sin\nTruFor (media de {st['n']}; {st['desglose_medio_s']['relato_s']:.0f} s son del relato)", TINTA))
        cards.append((f"{ct['segundos_por_reclamo_media']:.0f} s", f"por reclamo en CPU con TruFor\n(media de {ct['n']} reclamos)", S.FORENSE))
    _cards(fig, cards)
    S.veredicto(fig, "Descriptivo", "Solo imagen, solo forense y reglas fijas derivan todo, así que cuestan exactamente 1.")
    S.pie(fig, "15 · Costo y latencia")
    S.guardar(fig, "res_12_costo_latencia", "diapositivas")
    _solo(chart, "res_12_costo_latencia")


TODAS = (h1, h2, h3, h4, h5, condiciones, calibracion, gate, fidelidad, entrenamiento, diagnostico_lf, costo_latencia)


def main():
    for f in TODAS:
        if f in (calibracion, gate) and not D.figuras_datos():
            print("sin figuras_datos.json:", f.__name__)
            continue
        f()
        print("ok", f.__name__, flush=True)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        for name in sys.argv[1:]:
            globals()[name]()
    else:
        main()
