"""Genera ../PARA_INFORME_V2.md (versión corta, modo ultra rápido) desde results/v2/evaluacion_final.json.

    python -m experiments.v2_informe

Cada cifra indica su archivo y campo de origen. Etiquetas en español, sin códigos internos.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = "uafeg/results/v2/evaluacion_final.json"
SYS = ["UAFEG_v2", "LF_v2", "UAFEG_sin_gate", "DS_v2"]
NAME = {"UAFEG_v2": "UAFEG", "LF_v2": "late fusion", "UAFEG_sin_gate": "UAFEG sin gate", "DS_v2": "DeepSets"}
COND = {"C0": "control", "C1": "relato contradice", "C2": "foto de otro vehículo", "C3": "copy-move", "C4": "inpainting",
        "C5": "combinada", "C6": "sin relato", "C7": "sin foto", "C8": "control benigno", "C9": "foto borrosa",
        "C10": "manipulación no vista"}


def f(x, d=3):
    return "--" if x is None else f"{x:.{d}f}"


def main():
    ev = json.loads((ROOT / "results/v2/evaluacion_final.json").read_text())
    S, H = ev["sistemas"], ev["hipotesis"]
    L = ["# Para el informe: versión final (v2)", "",
         "Versión corta, generada en modo ultra rápido para tener primero los veredictos. Todas las cifras salen de "
         f"`{SRC}`; cada tabla indica el campo. El test final externo (349 fotos de CarDD, 4 461 reclamos) se abrió una "
         "sola vez (`uafeg/results/test_access_log.json`). Las decisiones y recortes están en `uafeg/docs/decisiones_v2.md`.", "",
         "## 1. Tabla principal en el test final externo", "",
         "Campo: `sistemas.<sistema>.ic95.<métrica>` (valor e IC 95 % por bootstrap agrupado por imagen fuente, 1 000 réplicas).", "",
         "| Sistema | PR-AUC Sospechoso | Macro-F1 | Brier | NLL | ECE | AURC |", "|---|---|---|---|---|---|---|"]
    for s in SYS:
        c = S[s]["ic95"]
        cell = lambda k: f"{f(c[k]['valor'])} [{f(c[k]['ic95'][0])}, {f(c[k]['ic95'][1])}]"  # noqa: E731
        L.append(f"| {NAME[s]} | {cell('pr_auc_suspicious')} | {cell('macro_f1')} | {f(c['brier']['valor'])} | "
                 f"{f(c['nll']['valor'])} | {f(c['ece']['valor'])} | {f(c['aurc']['valor'])} |")
    L += ["", "Falsas acusaciones en reclamos legítimos (C0 y C8) a igual recall de Sospechoso "
          "(campo `sistemas.<sistema>.evaluada.falsas_acusaciones_legitimos`): " +
          ", ".join(f"{NAME[s]} {100 * S[s]['evaluada']['falsas_acusaciones_legitimos']:.1f} %" for s in SYS) + ".", "",
          "AUROC de la incertidumbre U para detectar C10 (campo `sistemas.<sistema>.evaluada.auroc_U_C10`): " +
          ", ".join(f"{NAME[s]} {f(S[s]['evaluada'].get('auroc_U_C10'))}" for s in SYS) + ".", "",
          "## 2. Hipótesis finales", "",
          "Campo: `hipotesis.H<k>`. Holm sobre H1 a H5 con α = 0.05; p unilaterales por bootstrap (1 000 réplicas).", "",
          "| | Contraste | Diferencia | IC 95 % | p de Holm | Veredicto |", "|---|---|---|---|---|---|"]
    h = H
    L.append(f"| H1 | PR-AUC: UAFEG − late fusion (no inferioridad, margen 0.01) | {h['H1']['diferencia']:+.4f} | "
             f"[{h['H1']['ic95'][0]:+.4f}, {h['H1']['ic95'][1]:+.4f}] | {h['H1']['p_holm']:.4f} | "
             f"no inferioridad {h['H1']['veredicto_no_inferioridad']}; superioridad {h['H1']['veredicto_superioridad']} |")
    L.append(f"| H2 | Falsas acusaciones en legítimos: late fusion − UAFEG | {h['H2']['diferencia_fpr_lf_menos_uafeg']:+.4f} | "
             f"[{h['H2']['ic95'][0]:+.4f}, {h['H2']['ic95'][1]:+.4f}] | {h['H2']['p_holm']:.4f} | {h['H2']['veredicto']} |")
    L.append(f"| H3 | AUROC de U para C10: UAFEG − late fusion | {h['H3']['diferencia_auroc']:+.4f} | "
             f"[{h['H3']['ic95'][0]:+.4f}, {h['H3']['ic95'][1]:+.4f}] | {h['H3']['p_holm']:.4f} | {h['H3']['veredicto']} |")
    L.append(f"| H4 | Abstención Learn then Test (α = 0.10): riesgo {h['H4']['riesgo_aceptados']:.3f}, cobertura "
             f"{h['H4']['cobertura']:.3f} | riesgo − (0.10 + tolerancia) = {h['H4']['riesgo_aceptados'] - 0.10 - h['H4']['tolerancia']:+.4f} | "
             f"riesgo [{h['H4']['ic95_riesgo'][0]:.3f}, {h['H4']['ic95_riesgo'][1]:.3f}]; cobertura "
             f"[{h['H4']['ic95_cobertura'][0]:.3f}, {h['H4']['ic95_cobertura'][1]:.3f}] | {h['H4']['p_holm']:.4f} | {h['H4']['veredicto']} |")
    L.append(f"| H5 | AUROC de C4: forense combinado − TruFor | {h['H5']['diferencia_auroc_C4']:+.4f} | "
             f"[{h['H5']['ic95'][0]:+.4f}, {h['H5']['ic95'][1]:+.4f}] | {h['H5']['p_holm']:.4f} | {h['H5']['veredicto']} |")
    L += ["", f"Detalle: H2 usa los umbrales de igual recall fijados en validación (FPR de UAFEG {f(h['H2']['fpr_uafeg'])}, "
          f"de late fusion {f(h['H2']['fpr_lf'])}). H3: AUROC de UAFEG {f(h['H3']['auroc_uafeg'])}, de late fusion "
          f"{f(h['H3']['auroc_lf'])}. H5: AUROC de C4 frente a C0 del forense combinado {f(h['H5']['auroc_combinado'])}, de TruFor "
          f"{f(h['H5']['auroc_trufor'])} y del detector de inpainting solo {f(h['H5']['auroc_inpainting_solo'])} "
          f"({h['H5']['n_C4']} C4 y {h['H5']['n_C0']} C0).", "",
          "## 3. Acierto por condición en el test final", "",
          "Campo: `sistemas.<sistema>.evaluada.por_condicion.<C>.acierto` (clase más probable antes de la abstención).", "",
          "| Condición | " + " | ".join(NAME[s] for s in SYS) + " |", "|---|" + "---|" * len(SYS)]
    for c, d in COND.items():
        if c == "C10":
            continue
        L.append(f"| {c} {d} | " + " | ".join(f(S[s]["evaluada"]["por_condicion"][c]["acierto"]) for s in SYS) + " |")
    L += ["", "## Pendiente (se completa después)", "",
          "Paquete de 60 casos y herramienta de revisión, figuras, comparación entre la versión preliminar y la final en el "
          "test de desarrollo, tests, merge y push. Revisión humana: pendiente. NOT_RUN: auditoría automática con MLLM, "
          "oracle v2 (UAFEG y late fusion), ablaciones en el test final."]
    (ROOT.parent / "PARA_INFORME_V2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
