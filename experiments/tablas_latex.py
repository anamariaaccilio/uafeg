"""Tablas LaTeX del test final (results/final/latex/) desde los JSON de results/final/.

    python -m experiments.tablas_latex

Las cuatro tablas principales (principal, hipótesis, condiciones y especialistas) salen de experiments.presentacion.tablas,
que además las exporta en PNG. Este módulo agrega las tablas completas: todos los sistemas, acierto y ΔM por condición,
costo, forenses, percepción perfecta, diagnóstico de late fusion y latencia. Solo lee resultados ya calculados.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results/final"
TEX = R / "latex"
SYS_ALL = ["UAFEG_v2", "UAFEG_sin_gate", "LF_v2", "LF_v2_corregida", "DS_v2", "B1", "B2", "B3", "B0"]
NAME = {"UAFEG_v2": "UAFEG", "UAFEG_sin_gate": "UAFEG sin gate", "LF_v2": "late fusion", "LF_v2_corregida": "late fusion corregida",
        "DS_v2": "DeepSets", "B1": "solo texto", "B2": "solo imagen", "B3": "solo forense", "B0": "reglas fijas"}
COND = {"C0": "original", "C1": "relato contradice", "C2": "foto de otro vehículo", "C3": "copiar y pegar", "C4": "inpainting",
        "C5": "edición combinada", "C6": "sin relato", "C7": "sin foto", "C8": "control benigno", "C9": "foto borrosa",
        "C10": "edición nunca vista"}


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else {}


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
    return ("\\begin{table*}[t]\\centering\\scriptsize\n\\caption{Todos los sistemas en el test final externo ("
            "ensemble de 3 semillas, IC 95\\,\\% por bootstrap agrupado, 1\\,000 réplicas).}\\label{tab:completa}\n"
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
            " & ".join(COND[c] for c in conds) + " \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}}\\end{table*}\n")


def tex_costo(rc):
    S = rc["sistemas"]
    sys_ = [x for x in SYS_ALL if x in S]
    grids = {s: [g["costo"] for g in S[s]["ensemble_final"]["costo_sensibilidad"]] for s in sys_}
    n = len(grids[sys_[0]])
    rows = [f"{NAME[s]} & {S[s]['ensemble_final']['costo_esperado']:.3f} & {min(grids[s]):.3f} & {max(grids[s]):.3f} & "
            f"{sum(1 for i in range(n) if grids[s][i] == min(grids[t][i] for t in sys_))} \\\\" for s in sys_]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Costo esperado por reclamo en el test final (falsa acusación 5, "
            "fraude no detectado 10, derivación 1, otro error 2) y sensibilidad en 27 matrices.}\\label{tab:costo}\n"
            "\\begin{tabular}{lcccc}\\toprule\nSistema & Costo & Mínimo & Máximo & Matrices donde es el más barato \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_forense(rc):
    fx = rc["forense_por_condicion_final"]
    rows = [f"{c} & {v['n']} & {v['trufor']:.3f} & {v['inpainting_v2']:.3f} & {v['combinado']:.3f} \\\\" for c, v in fx.items()]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{AUROC de cada edición frente al original en el test final.}"
            "\\label{tab:forense}\n\\begin{tabular}{lcccc}\\toprule\nCondición & $n$ & TruFor & Detector de inpainting & Combinado "
            "\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_oraculo(orc):
    rows = [f"{'UAFEG' if s == 'UAFEG_v2' else 'late fusion'} & " +
            " & ".join("--" if orc[s].get(k) is None else f"{orc[s][k]:.3f}" for k in ("real", "relato", "imagen_forense", "todo"))
            + " \\\\" for s in ("UAFEG_v2", "LF_v2")]
    return ("\\begin{table}[t]\\centering\\small\n\\caption{PR-AUC de Sospechoso en el test final con percepción "
            "perfecta (semilla 0).}\\label{tab:oraculo}\n\\begin{tabular}{lcccc}\\toprule\nSistema & Real & "
            "Relato perfecto & Imagen y forense perfectos & Todo perfecto \\\\\\midrule\n" + "\n".join(rows) +
            "\n\\bottomrule\\end{tabular}\\end{table}\n")


def tex_lf_diag(rc, dg):
    S = rc["sistemas"]
    rows = []
    for s, n in (("LF_v2", "original (registrada antes del test)"), ("LF_v2_corregida", "con recorte al rango de train")):
        c = S[s]["ic95_final"]
        rows.append(f"{n} & {c['pr_auc_suspicious']['valor']:.3f} [{c['pr_auc_suspicious']['ic95'][0]:.3f}, "
                    f"{c['pr_auc_suspicious']['ic95'][1]:.3f}] & {c['nll']['valor']:.3f} & {c['ece']['valor']:.3f} & "
                    f"{c['falsas_acusaciones']['valor']:.3f} \\\\")
    extra = ""
    if dg and "unimodales_corregidos" in dg:
        u, uc = dg["unimodales"]["B1"], dg["unimodales_corregidos"]["B1"]
        extra = (f"\\midrule\nsolo texto, original & {u['final']['pr_auc_sus']:.3f} & {u['final']['nll']:.3f} & -- & -- \\\\\n"
                 f"solo texto, con recorte & {uc['final']['pr_auc_sus']:.3f} & {uc['final']['nll']:.3f} & -- & -- \\\\\n")
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Late fusion en el test final antes y después de corregir la "
            "estandarización de las entradas planas (diagnóstico; veredictos sin cambios).}\\label{tab:lf_diag}\n"
            "\\begin{tabular}{lcccc}\\toprule\nVariante & PR-AUC Sospechoso & NLL & ECE & Falsas acusaciones \\\\\\midrule\n"
            + "\n".join(rows) + "\n" + extra + "\\bottomrule\\end{tabular}\\end{table}\n")


def tex_latencia(lat):
    rows = []
    for k, n in (("cpu_sin_trufor", "CPU sin TruFor"), ("cpu_con_trufor", "CPU con TruFor")):
        x = lat.get(k)
        if x:
            rows.append(f"{n} & {x['n']} & {x['segundos_por_reclamo_media']:.1f} & {x['segundos_por_reclamo_p95']:.1f} & "
                        f"{x['horas_cpu_por_1000_reclamos']:.1f} \\\\")
    return ("\\begin{table}[t]\\centering\\small\n\\caption{Latencia de la CLI por reclamo en CPU "
            f"({lat['maquina']['cpu_nucleos']} núcleos); memoria máxima {lat['memoria_maxima_mb']:.0f} MB.}}\\label{{tab:latencia}}\n"
            "\\begin{tabular}{lcccc}\\toprule\nModo & Reclamos & Segundos (media) & Percentil 95 & Horas por 1\\,000 reclamos "
            "\\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def main():
    from experiments.presentacion import tablas
    TEX.mkdir(parents=True, exist_ok=True)
    tablas.main()
    rc, dg, orc, lat = (load(n) for n in ("resultados_completos.json", "diagnostico_late_fusion.json", "oraculo.json",
                                          "latencia.json"))
    if rc:
        (TEX / "tab_completa.tex").write_text(tex_completa(rc))
        (TEX / "tab_acierto_condicion.tex").write_text(tex_cond_completa(
            rc, "acierto", "Acierto por condición de todos los sistemas en el test final.", "acierto_condicion"))
        (TEX / "tab_delta_m.tex").write_text(tex_cond_completa(
            rc, "delta_M_vs_C0", "$\\Delta M$ respecto del original por condición en el test final.", "delta_m"))
        (TEX / "tab_costo.tex").write_text(tex_costo(rc))
        (TEX / "tab_forense.tex").write_text(tex_forense(rc))
        (TEX / "tab_late_fusion_diagnostico.tex").write_text(tex_lf_diag(rc, dg))
    if orc:
        (TEX / "tab_oraculo.tex").write_text(tex_oraculo(orc))
    if lat:
        (TEX / "tab_latencia.tex").write_text(tex_latencia(lat))
    print(sorted(p.name for p in TEX.iterdir()))


if __name__ == "__main__":
    main()
