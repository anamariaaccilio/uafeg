"""Genera PARA_INFORME_V2.md (carpeta padre y uafeg/docs/), el bloque de métricas de docs/model_card.md y
docs/diagnostico_late_fusion.md, solo desde los JSON de results/ (no reentrena ni abre ningún test).

    python -m experiments.v2_informe        (lo llama `make reproduce`)

Cada cifra indica su archivo y campo de origen. Etiquetas en español, sin códigos internos. Si un JSON falta, la
sección correspondiente dice NOT_RUN. La sección «Revisión humana» la escribe experiments.analizar_revision.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "results/v2"
NAME = {"UAFEG_v2": "UAFEG", "UAFEG_sin_gate": "UAFEG sin gate", "LF_v2": "late fusion",
        "LF_v2_corregida": "late fusion corregida (post hoc)", "DS_v2": "DeepSets", "B1": "solo relato",
        "B2": "solo imagen", "B3": "solo forense", "B0": "reglas fijas",
        "A_gate_fijo": "gate fijo de la versión preliminar", "A_sin_monotonia": "gate sin monotonía",
        "A_sin_forense_v2": "sin forense de inpainting", "A_sin_grafo": "sin rasgos del grafo"}
ORDER = ["UAFEG_v2", "UAFEG_sin_gate", "LF_v2", "LF_v2_corregida", "DS_v2", "B1", "B2", "B3", "B0"]
MAIN4 = ["UAFEG_v2", "LF_v2", "UAFEG_sin_gate", "DS_v2"]
COND = {"C0": "control", "C1": "relato contradice", "C2": "foto de otro vehículo", "C3": "copy-move", "C4": "inpainting",
        "C5": "combinada", "C6": "sin relato", "C7": "sin foto", "C8": "control benigno", "C9": "foto borrosa",
        "C10": "manipulación no vista"}
BEGIN_HR, END_HR = "<!-- REVISION_HUMANA_INICIO -->", "<!-- REVISION_HUMANA_FIN -->"
BEGIN_MC, END_MC = "<!-- METRICAS_INICIO -->", "<!-- METRICAS_FIN -->"


def load(name, base=R2):
    p = base / name
    return json.loads(p.read_text()) if p.exists() else None


def f(x, d=3):
    return "--" if x is None else f"{x:.{d}f}"


def pct(x):
    return "--" if x is None else f"{100 * x:.1f} %"


def pot10(x):
    import math
    e = int(round(math.log10(max(x, 1))))
    return "10" + "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d)] for d in str(e))


def ci(c):
    return f"{f(c['valor'])} [{f(c['ic95'][0])}, {f(c['ic95'][1])}]"


# ----------------------------------------------------------------------------------------------------- secciones
def sec_auditoria():
    return ["## 1. Auditoría del dataset", "",
            "La auditoría es automática y no cuenta como revisión humana. El detalle está en "
            "`uafeg/docs/auditoria_dataset_v2.md`, con sus archivos en `vehicle-claim-verification-baselines/data/qa/auditoria_v2/`.", "",
            "- **Fugas entre particiones.** De 10 pares candidatos, 2 son el mismo vehículo en la misma escena (validación con "
            "train). Sus 24 reclamos salen de validación en la v4 (`fugas.json` e `inspeccion_automatica.json`, campo "
            "`fugas_pares_entre_particiones`). Ningún par toca el test.",
            "- **Atajo de contenedor.** El tamaño y el formato del archivo separan editada de original con exactitud 1.000 "
            "(`atajos.json`, campo `dirigida_editada_vs_original`). Ningún sistema lee esos campos; en la v4 quedan en nulo y el "
            "test final usa un solo contenedor.",
            "- **Anotaciones faltantes.** La tasa estimada es 0.37 % de los objetos, una cota inferior "
            "(`inspeccion_automatica.json`, campo `tasa_estimada_anotacion_faltante`).",
            "- **Máscaras de C4 diminutas en la v3.** Tienen una mediana de 86 píxeles. Eso explica la AUROC de 0.544 de TruFor en "
            "C4 de validación y se declara como cambio de distribución frente al test final, donde las regiones son cajas de CarDD.",
            "- **Relatos plantillados.** El test final usa plantillas nuevas; el diagnóstico de late fusion (sección 10) muestra su "
            "efecto en las entradas del relato.", ""]


def sec_especialistas(esp):
    L = ["## 2. Especialistas de la versión preliminar frente a la final", ""]
    if not esp:
        return L + ["NOT_RUN (falta `uafeg/results/v2/especialistas_v2.json`).", ""]
    v, n, fo = esp["visual"], esp["narrativo"], esp["forense"]
    L += ["Fuente `uafeg/results/v2/especialistas_v2.json`; cada bloque indica su archivo original.", "",
          "| Especialista | Métrica | Versión preliminar | Versión final |", "|---|---|---|---|",
          f"| Detector de daño | mAP50 de máscara en validación (HITL) | {f(v['v1']['validacion']['mask_map50'])} ({v['v1']['modelo']}) | "
          f"{f(v['v2']['validacion']['mask_map50'])} ({v['v2']['modelo']}) |",
          f"| Detector de daño | mAP50 de caja en validación | {f(v['v1']['validacion']['box_map50'])} | {f(v['v2']['validacion']['box_map50'])} |",
          f"| Detector de daño | mAP50 de máscara en el test de desarrollo | {f(v['v1']['test_desarrollo']['mask_map50'])} | "
          f"{f(v['v2']['test_desarrollo']['mask_map50'])} |",
          f"| NLI del relato | tipo exacto, validación de generalización (n = 198) | {f(n['v1']['tipo_exacto'])} | {f(n['v2']['tipo_exacto'])} |",
          f"| NLI del relato | familia de daño | {f(n['v1']['familia'])} | {f(n['v2']['familia'])} |",
          f"| NLI del relato | polaridad | {f(n['v1']['polaridad'])} | {f(n['v2']['polaridad'])} |",
          f"| TruFor | AUROC de edición local en validación | {f(fo['auroc_edicion_local_validacion']['v1'])} | "
          f"{f(fo['auroc_edicion_local_validacion']['v2'])} (mismos pesos; cambia la validación v4) |",
          f"| Inpainting v2 (nuevo) | AUROC en validación, inpainting de cajas frente a C0 | no existía | "
          f"{f(fo['inpainting_v2_validacion']['val_auroc']['CAJA'])} |",
          f"| Inpainting v2 (nuevo) | AUROC en validación, C4 de la v3 frente a C0 | no existía | "
          f"{f(fo['inpainting_v2_validacion']['val_auroc']['C4'])} |", "",
          "El detector de daño mejora en validación, no en el test de desarrollo, y sigue bajo en términos absolutos. El NLI v2 lee bien relatos con frases nuevas, "
          "pero comparte el vocabulario de daños de train, así que su 1.000 sobreestima lo que haría con relatos reales. El "
          "detector de inpainting v2 aporta en inpainting de regiones grandes y casi nada en las máscaras diminutas de la v3.", ""]
    return L


def sec_principal(rc, ev):
    L = ["## 3. Tabla principal en el test final", ""]
    if not rc:
        return L + ["NOT_RUN (falta `uafeg/results/v2/resultados_completos.json`).", ""]
    S = rc["sistemas"]
    L += ["Análisis post hoc sobre el test final ya abierto (no elige nada). Ensemble de las semillas disponibles (3 por "
          "sistema entrenado, 1 en reglas fijas), calibrado en validación. IC 95 % por bootstrap agrupado por imagen fuente "
          "(1 000 réplicas). Fuente `uafeg/results/v2/resultados_completos.json`, campos `sistemas.<sistema>.ic95_final.<métrica>` "
          "y `sistemas.<sistema>.por_semilla`. Falsas acusaciones es la tasa de reclamos legítimos (C0 y C8) marcados como "
          f"Sospechoso con el umbral de igual recall de validación (recall objetivo {f(rc['recall_objetivo_val'])}). Cobertura es "
          "la fracción de casos que decide la abstención Learn then Test.", "",
          "| Sistema | PR-AUC Sospechoso | Media ± desv. entre semillas | Macro-F1 | Brier | NLL | ECE | AURC | Falsas acusaciones | Cobertura |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for s in ORDER:
        if s not in S:
            continue
        c, ps = S[s]["ic95_final"], S[s]["por_semilla"]
        L.append(f"| {NAME[s]} | {ci(c['pr_auc_suspicious'])} | {f(ps['media']['pr_auc_suspicious'])} ± "
                 f"{f(ps['desv']['pr_auc_suspicious'])} (n = {ps['n_semillas']}) | {ci(c['macro_f1'])} | {f(c['brier']['valor'])} | "
                 f"{f(c['nll']['valor'])} | {f(c['ece']['valor'])} | {f(c['aurc']['valor'])} | "
                 f"{ci(c['falsas_acusaciones'])} | {f(c['cobertura_ltt']['valor'])} |")
    u, lc, lo = (S[k]["ic95_final"] for k in ("UAFEG_v2", "LF_v2_corregida", "LF_v2"))
    L += ["", f"UAFEG logra el mayor PR-AUC de Sospechoso ({f(u['pr_auc_suspicious']['valor'])}) y una de las calibraciones "
          f"más bajas en ECE ({f(u['ece']['valor'])}). Late fusion corregida queda cerca ({f(lc['pr_auc_suspicious']['valor'])}) y "
          "sus intervalos se solapan, así que la ventaja de UAFEG sobre una fusión tardía bien construida es pequeña. La gran "
          f"distancia frente a late fusion original ({f(lo['pr_auc_suspicious']['valor'])}) viene sobre todo del error de "
          "estandarización descrito en la sección 10. DeepSets acusa menos a los legítimos, pero detecta mucho menos C2, C3 y C4 "
          "(sección 5). Los unimodales y las reglas fijas quedan lejos.", ""]
    if ev:
        e = ev["sistemas"]
        L += ["Referencia confirmatoria (una semilla, preregistrada; `uafeg/results/v2/evaluacion_final.json`, campo "
              "`sistemas.<sistema>.ic95.pr_auc_suspicious`): " +
              ", ".join(f"{NAME[s]} {ci(e[s]['ic95']['pr_auc_suspicious'])}" for s in MAIN4) + ".", ""]
    return L


def sec_hipotesis(ev, rc):
    L = ["## 4. Hipótesis H1 a H5", ""]
    if not ev:
        return L + ["NOT_RUN.", ""]
    h = ev["hipotesis"]
    L += ["Evaluación confirmatoria única con una semilla por sistema. Fuente `uafeg/results/v2/evaluacion_final.json`, campo "
          "`hipotesis.H<k>`. Holm sobre H1 a H5 con α = 0.05 y p unilaterales por bootstrap agrupado (1 000 réplicas). Los "
          "veredictos son los preregistrados y no cambian con ningún análisis posterior.", "",
          "| | Contraste | Diferencia | IC 95 % | p de Holm | Veredicto |", "|---|---|---|---|---|---|",
          f"| H1 | PR-AUC de Sospechoso, UAFEG menos late fusion (no inferioridad con margen 0.01) | {h['H1']['diferencia']:+.4f} | "
          f"[{h['H1']['ic95'][0]:+.4f}, {h['H1']['ic95'][1]:+.4f}] | {h['H1']['p_holm']:.4f} | no inferioridad "
          f"{h['H1']['veredicto_no_inferioridad']}, superioridad {h['H1']['veredicto_superioridad']} |",
          f"| H2 | Falsas acusaciones en legítimos, late fusion menos UAFEG | {h['H2']['diferencia_fpr_lf_menos_uafeg']:+.4f} | "
          f"[{h['H2']['ic95'][0]:+.4f}, {h['H2']['ic95'][1]:+.4f}] | {h['H2']['p_holm']:.4f} | {h['H2']['veredicto']} |",
          f"| H3 | AUROC de U para C10, UAFEG menos late fusion | {h['H3']['diferencia_auroc']:+.4f} | "
          f"[{h['H3']['ic95'][0]:+.4f}, {h['H3']['ic95'][1]:+.4f}] | {h['H3']['p_holm']:.4f} | {h['H3']['veredicto']} |",
          f"| H4 | Abstención Learn then Test (α = 0.10) con cobertura de al menos 0.80 | riesgo {h['H4']['riesgo_aceptados']:.3f}, "
          f"cobertura {h['H4']['cobertura']:.3f} | riesgo [{h['H4']['ic95_riesgo'][0]:.3f}, {h['H4']['ic95_riesgo'][1]:.3f}], "
          f"cobertura [{h['H4']['ic95_cobertura'][0]:.3f}, {h['H4']['ic95_cobertura'][1]:.3f}] | {h['H4']['p_holm']:.4f} | "
          f"{h['H4']['veredicto']} |",
          f"| H5 | AUROC de C4 frente a C0, forense combinado menos TruFor | {h['H5']['diferencia_auroc_C4']:+.4f} | "
          f"[{h['H5']['ic95'][0]:+.4f}, {h['H5']['ic95'][1]:+.4f}] | {h['H5']['p_holm']:.4f} | {h['H5']['veredicto']} |", "",
          f"H1 y H2 se aceptan frente al late fusion preregistrado. H3 se rechaza porque la incertidumbre de UAFEG no separa C10 "
          f"mejor que la de late fusion (AUROC {f(h['H3']['auroc_uafeg'])} frente a {f(h['H3']['auroc_lf'])}). H4 se rechaza "
          "porque el riesgo queda bajo 0.10 pero la cobertura no llega a 0.80. H5 se acepta con una mejora pequeña "
          f"(AUROC de C4 {f(h['H5']['auroc_combinado'])} frente a {f(h['H5']['auroc_trufor'])}).", ""]
    if rc and "LF_v2_corregida" in rc["sistemas"]:
        u, c = rc["sistemas"]["UAFEG_v2"]["ic95_final"], rc["sistemas"]["LF_v2_corregida"]["ic95_final"]
        L += [f"**Lectura post hoc de H1 y H2.** Frente a late fusion corregida, la diferencia de PR-AUC baja a "
              f"{u['pr_auc_suspicious']['valor'] - c['pr_auc_suspicious']['valor']:+.3f} y la de falsas acusaciones a "
              f"{c['falsas_acusaciones']['valor'] - u['falsas_acusaciones']['valor']:+.3f} (ensembles de 3 semillas; "
              "`resultados_completos.json`). Esto no cambia los veredictos, pero acota su alcance. UAFEG gana sobre todo porque "
              "tolera entradas que no vio en train sin corrección manual. Frente a una fusión tardía corregida, su ventaja en "
              "PR-AUC es pequeña; donde sigue adelante es en mantener el riesgo de la abstención bajo control (sección 7).", ""]
    return L


def sec_condiciones(rc):
    L = ["## 5. Acierto y ΔM por condición en el test final", ""]
    if not rc:
        return L + ["NOT_RUN.", ""]
    S = rc["sistemas"]
    sys_ = [s for s in ORDER if s in S]
    conds = [c for c in COND if c != "C10"]
    L += ["Acierto de la clase más probable antes de la abstención; ΔM es el acierto de la condición menos el de C0 del mismo "
          "sistema. Fuente `uafeg/results/v2/resultados_completos.json`, campos "
          "`sistemas.<sistema>.ensemble_final.por_condicion.<C>.acierto` y `.delta_M_vs_C0`. C10 no tiene etiqueta y se mide "
          "con la AUROC de U (sección 7).", "",
          "| Sistema | " + " | ".join(f"{c} {COND[c]}" for c in conds) + " |", "|---|" + "---|" * len(conds)]
    for s in sys_:
        pc = S[s]["ensemble_final"]["por_condicion"]
        L.append(f"| {NAME[s]} | " + " | ".join(f(pc[c].get("acierto")) for c in conds) + " |")
    L += ["", "ΔM respecto de C0:", "", "| Sistema | " + " | ".join(conds[1:]) + " |", "|---|" + "---|" * (len(conds) - 1)]
    for s in sys_:
        pc = S[s]["ensemble_final"]["por_condicion"]
        L.append(f"| {NAME[s]} | " + " | ".join(f"{pc[c].get('delta_M_vs_C0') + 0.0:+.3f}".replace("-0.000", "+0.000")
                                                 for c in conds[1:]) + " |")
    u = S["UAFEG_v2"]["ensemble_final"]["por_condicion"]
    d = S["DS_v2"]["ensemble_final"]["por_condicion"]
    L += ["", f"UAFEG acierta casi siempre en C1, C5, C6, C7 y C9, y detecta copy-move (C3 {f(u['C3']['acierto'])}) mucho mejor "
          f"que DeepSets ({f(d['C3']['acierto'])}). Donde falla es en C2 ({f(u['C2']['acierto'])}), porque no hay foto de "
          f"referencia del vehículo, y en C4 ({f(u['C4']['acierto'])}). El precio es acusar más a los legítimos (C0 "
          f"{f(u['C0']['acierto'])}, C8 {f(u['C8']['acierto'])}), mientras que DeepSets casi no acusa (C0 {f(d['C0']['acierto'])}) "
          "porque marca Sospechoso pocas veces en C2 y C4 y la mitad de las veces en C3. Las reglas fijas marcan Sospechoso casi siempre, de "
          "ahí su acierto alto en C2 a C5 y casi nulo en C0 y C8.", ""]
    return L


def sec_costo(rc):
    L = ["## 6. Costo operativo", ""]
    if not rc:
        return L + ["NOT_RUN.", ""]
    S = rc["sistemas"]
    sys_ = [s for s in ORDER if s in S]
    L += ["Matriz de costos declarada antes de abrir el test (`experiments/v2_eval.py`, `COSTS`), en unidades relativas por "
          "reclamo: falsa acusación a un legítimo 5, fraude no detectado 10, derivación a un analista 1 y otro error 2. La "
          "decisión usa la abstención Learn then Test y el umbral de igual recall. Fuente `resultados_completos.json`, campos "
          "`sistemas.<sistema>.ensemble_final.costo_esperado` y `.costo_sensibilidad` (27 matrices: falsa acusación 2, 5 o 10; "
          "fraude no detectado 5, 10 o 20; derivación 0.5, 1 o 2).", "",
          "| Sistema | Costo esperado (matriz declarada) | Mínimo en la sensibilidad | Máximo en la sensibilidad | Matrices en que es el más barato |",
          "|---|---|---|---|---|"]
    grids = {s: [g["costo"] for g in S[s]["ensemble_final"]["costo_sensibilidad"]] for s in sys_}
    n = len(next(iter(grids.values())))
    wins = {s: sum(1 for i in range(n) if grids[s][i] == min(grids[t][i] for t in sys_)) for s in sys_}
    for s in sys_:
        L.append(f"| {NAME[s]} | {f(S[s]['ensemble_final']['costo_esperado'])} | {f(min(grids[s]))} | {f(max(grids[s]))} | "
                 f"{wins[s]} de {n} |")
    cheap = sorted(sys_, key=lambda s: S[s]["ensemble_final"]["costo_esperado"])[:2]
    L += ["", "Con la matriz declarada, los más baratos son " + " y ".join(
        f"{NAME[s]} ({f(S[s]['ensemble_final']['costo_esperado'])})" for s in cheap) + ".", ""]
    L += ["Solo imagen, solo forense y reglas fijas no logran el riesgo objetivo en validación y derivan todo, así que su costo "
          "es exactamente el de derivar cada reclamo. Por eso ganan cuando la derivación es barata. Entre los sistemas que sí "
          "deciden, el orden depende de cuánto cuesta una falsa acusación frente a un fraude no detectado.", ""]
    return L


def sec_abstencion(rc, ev):
    L = ["## 7. Abstención e incertidumbre", ""]
    if not rc:
        return L + ["NOT_RUN.", ""]
    S = rc["sistemas"]
    L += ["Fuente `resultados_completos.json`, campos `sistemas.<sistema>.ensemble_final.abstencion_ltt`, "
          "`.abstencion_tau_v1` (umbral de la versión preliminar, cuantil 0.80 de U en validación), `.auroc_U_C10` y "
          "`.curva_riesgo_cobertura` (figura `presentacion/figuras_v2/04_riesgo_cobertura_final`).", "",
          "| Sistema | Cobertura LTT | Riesgo en lo aceptado (LTT) | Cobertura con τ de la v1 | Riesgo con τ de la v1 | AUROC de U para C10 |",
          "|---|---|---|---|---|---|"]
    for s in ORDER:
        if s not in S:
            continue
        e = S[s]["ensemble_final"]
        a, b = e["abstencion_ltt"], e["abstencion_tau_v1"]
        L.append(f"| {NAME[s]} | {f(a['cobertura'])} | {f(a['riesgo_aceptados'])} | {f(b['cobertura'])} | "
                 f"{f(b['riesgo_aceptados'])} | {f(e.get('auroc_U_C10'))} |")
    ok = [s for s in ORDER if s in S and S[s]["ensemble_final"]["abstencion_ltt"]["cobertura"] > 0
          and S[s]["ensemble_final"]["abstencion_ltt"]["riesgo_aceptados"] <= 0.10]
    over = [s for s in ORDER if s in S and S[s]["ensemble_final"]["abstencion_ltt"]["cobertura"] > 0 and s not in ok]
    u = S["UAFEG_v2"]["ensemble_final"]["abstencion_ltt"]
    L += ["", "En el test final, solo " + " y ".join(NAME[s] for s in ok) + " mantienen el riesgo en lo aceptado bajo el "
          "objetivo de 0.10 con el umbral fijado en validación. Lo superan " + ", ".join(
              f"{NAME[s].replace(' (post hoc)', '')} ({f(S[s]['ensemble_final']['abstencion_ltt']['riesgo_aceptados'])})"
              for s in over[:-1]) + f" y {NAME[over[-1]]} ({f(S[over[-1]]['ensemble_final']['abstencion_ltt']['riesgo_aceptados'])})"
          ", porque su incertidumbre de validación no se traslada al cambio de fuente. Ese control tiene un precio en "
          f"cobertura. UAFEG decide el {pct(u['cobertura'])} de los casos y deriva el resto, por debajo del 0.80 que pedía H4.", "",
          "La incertidumbre U detecta poco la manipulación no vista (C10). Ningún agregador pasa de 0.65 de AUROC, aunque "
          "TruFor por sí solo la separa bien (sección 11). U refleja la duda entre clases conocidas y no la novedad de la "
          "imagen.", ""]
    return L


def sec_fidelidad(rc, ev):
    L = ["## 8. Fidelidad de la explicación", ""]
    fi = (rc or {}).get("fidelidad_final") or (ev or {}).get("fidelidad")
    if not fi:
        return L + ["NOT_RUN.", ""]
    src = ("`uafeg/results/v2/resultados_completos.json`, campo `fidelidad_final` (3 semillas)" if rc else
           "`uafeg/results/v2/evaluacion_final.json`, campo `fidelidad`")
    L += [f"Deletion test en el test final. Se quita del grafo la observación visual con mayor g o una al azar, y el caso se "
          f"vuelve a codificar. Fuente {src}; {fi['n']} reclamos con al menos dos observaciones visuales.", "",
          "| Se quita | Cambia la decisión | Cambio medio de P(Sospechoso) |", "|---|---|---|",
          f"| la observación con mayor g | {pct(fi['cambio_decision_top_g'])} | {f(fi['delta_p_sus_top_g'])} |",
          f"| una observación al azar | {pct(fi['cambio_decision_azar'])} | {f(fi['delta_p_sus_azar'])} |", "",
          "Quitar la evidencia con mayor g cambia algo más la decisión que quitar una al azar, así que g señala piezas que el modelo "
          "usa. La diferencia es chica porque la rama sin gate y los rasgos del grafo también sostienen la decisión.", ""]
    return L


def sec_latencia(lat):
    L = ["## 9. Latencia y costo de cómputo", ""]
    if not lat:
        return L + ["NOT_RUN (falta `uafeg/results/v2/latencia.json`).", ""]
    a, b = lat.get("cpu_sin_trufor"), lat.get("cpu_con_trufor")
    L += [f"Fuente `uafeg/results/v2/latencia.json`. CLI `uafeg verify` en esta máquina ({lat['maquina']['cpu_nucleos']} "
          f"núcleos, sin GPU), sobre {lat['n_reclamos']} reclamos del test de desarrollo.", "",
          "| Modo | Reclamos medidos | Segundos por reclamo (media) | Percentil 95 | Horas de CPU por 1 000 reclamos |",
          "|---|---|---|---|---|"]
    for name, x in (("CPU sin TruFor", a), ("CPU con TruFor", b)):
        if x:
            L.append(f"| {name} | {x['n']} | {f(x['segundos_por_reclamo_media'], 1)} | {f(x['segundos_por_reclamo_p95'], 1)} | "
                     f"{f(x['horas_cpu_por_1000_reclamos'], 1)} |")
    L += ["", f"Memoria máxima del proceso: {f(lat['memoria_maxima_mb'], 0)} MB (`memoria_maxima_mb`)."]
    if a:
        L.append("Desglose medio sin TruFor (`cpu_sin_trufor.desglose_medio_s`): " +
                 ", ".join(f"{k.replace('_s', '')} {v:.2f} s" for k, v in a["desglose_medio_s"].items()) + ".")
    g = lat.get("gpu_T4_kaggle") or {}
    if g:
        L.append("En GPU T4 (Kaggle, procedencia de los especialistas; `gpu_T4_kaggle`): " +
                 ", ".join(f"{k} {v['segundos_por_imagen_T4']:.2f} s por imagen" for k, v in g.items()) + ".")
    L += ["El costo en dinero depende del proveedor; se reporta en horas de cómputo para que cada lector aplique su tarifa.", ""]
    return L


def sec_diag(dg, rc):
    L = ["## 10. Diagnóstico de late fusion en el test final", ""]
    if not dg:
        return L + ["NOT_RUN.", ""]
    L += ["Diagnóstico post hoc, registrado en `uafeg/results/test_access_log.json`. Detalle completo en "
          "`uafeg/docs/diagnostico_late_fusion.md`.", ""] + diag_body(dg, rc, short=True)
    return L


def diag_body(dg, rc, short=False):
    u1 = dg["unimodales"]["B1"]
    fr = dg.get("fuera_de_rango_train", {}).get("B1", {})
    circ = fr.get("circunstancia", {})
    corr = dg.get("unimodales_corregidos", {})
    L = ["**Resultado.** Hay un error de pipeline en late fusion. Cada unimodal estandariza sus entradas planas con "
         "(x − media de train) / (desviación de train + 1e-6). Tres columnas del relato (polaridad indeterminada, parte y "
         "circunstancia) son constantes en train, así que su desviación es 1e-6. En el test final, las plantillas nuevas "
         f"mencionan circunstancias y la columna circunstancia vale 1 en el {pct(circ.get('frac_fuera_final'))} de los reclamos "
         f"(`diagnostico_late_fusion.json`, campo `fuera_de_rango_train.B1.circunstancia`). El MLP de solo relato recibe "
         f"entonces un valor estandarizado del orden de {pot10(circ.get('z_max_final', 1))}, muy fuera de lo que vio. En validación y en el "
         "test de desarrollo esa columna nunca se activa.", "",
         f"Por eso solo relato pasa de NLL {f(u1['val']['nll'])} en validación a {f(u1['final']['nll'])} en el test final, con "
         f"PR-AUC de Sospechoso {f(u1['final']['pr_auc_sus'])} (campo `unimodales.B1`). Late fusion multiplica las "
         "probabilidades de los unimodales con pesos elegidos en validación por semilla (" + "; ".join(
             f"semilla {i}: relato {w['B1']:.2f}, imagen {w['B2']:.2f}, forense {w['B3']:.2f}"
             for i, w in enumerate(dg["pesos_late_fusion_validacion"])) +
         "; campo `pesos_late_fusion_validacion`). El relato pesa lo máximo en todas, así que la fusión hereda el error.", ""]
    if corr:
        c1 = corr["B1"]
        L += [f"**Corrección.** Se recortan las entradas planas al rango visto en train antes de estandarizar (`UAFEG_FLAT_CLIP`, "
              "`experiments/v2_train.py`). No se reentrena nada ni se cambia ningún peso. Con eso, solo relato vuelve a NLL "
              f"{f(c1['final']['nll'])} y PR-AUC {f(c1['final']['pr_auc_sus'])} en el test final, y queda igual en validación "
              f"(NLL {f(c1['val']['nll'])}; campo `unimodales_corregidos.B1`).", ""]
    if rc:
        S = rc["sistemas"]
        L += ["| Late fusion | PR-AUC Sospechoso | NLL | ECE | Falsas acusaciones |", "|---|---|---|---|---|"]
        for s in ("LF_v2", "LF_v2_corregida"):
            c = S[s]["ic95_final"]
            L.append(f"| {'original' if s == 'LF_v2' else 'corregida (post hoc)'} | {ci(c['pr_auc_suspicious'])} | "
                     f"{f(c['nll']['valor'])} | {f(c['ece']['valor'])} | {f(c['falsas_acusaciones']['valor'])} |")
        L += ["", "Fuente `resultados_completos.json`, campos `sistemas.LF_v2` y `sistemas.LF_v2_corregida` (ensembles de 3 "
              "semillas). Los veredictos preregistrados de H1 a H5 se mantienen con late fusion original.", ""]
    if not short:
        e = dg["entradas"]
        g = lambda part, col, k: e[part][col][k]["media"]  # noqa: E731
        L += ["**Lo que se descartó.** No hay NaN en ninguna entrada (campo `entradas.<parte>.<columna>.<partición>.nan`). "
              "Los especialistas corrieron en todos los reclamos que tienen su entrada. La fracción con relato, con TruFor y con "
              f"inpainting es casi la misma en las tres particiones (`hay_relato` {f(g('text', 'hay_relato', 'val'))}, "
              f"{f(g('text', 'hay_relato', 'test'))} y {f(g('text', 'hay_relato', 'final'))}; `hay_trufor` y `hay_inpaint` "
              "iguales). La fracción con al menos una detección de daño baja de "
              f"{f(g('visual', 'hay_visual', 'val'))} a {f(g('visual', 'hay_visual', 'final'))} (`hay_visual`), porque el "
              "detector encuentra daño en menos fotos de CarDD, no porque no haya corrido: la calidad de la fuente se midió en el "
              f"{pct(g('visual', 'hay_fuente', 'final'))} de los reclamos del test final, igual que el relato. Las escalas son "
              "las mismas, con todas las entradas entre 0 y 1.", "",
              "**Otros cambios de distribución, sin error de pipeline.** Los relatos del test final tienen una sola afirmación "
              "(columna `n_afirmaciones/4`, máximo 0.25 frente a 0.5 en validación) y no mencionan severidad. Las regiones "
              "de inpainting son mucho más grandes (columna `inpaint_area`, media 0.316 frente a 0.087). UAFEG absorbe estos "
              "cambios porque su cabeza de boosting no puede usar una columna que en train es constante.", ""]
    return L


def sec_posthoc(rc, orc, dev, prelim_dev, mllm):
    L = ["## 11. Análisis post hoc", "",
         "Todo lo de esta sección es post hoc. No se usó para elegir nada y no cambia ningún veredicto.", ""]
    if rc:
        fx = rc["forense_por_condicion_final"]
        L += ["### Detector de inpainting solo frente a combinado con TruFor", "",
              "AUROC de cada condición frente a C0 en el test final. Fuente `resultados_completos.json`, campo "
              "`forense_por_condicion_final`.", "",
              "| Condición | n | TruFor | Inpainting v2 solo | Combinado |", "|---|---|---|---|---|"]
        for c, v in fx.items():
            L.append(f"| {c} {COND[c]} | {v['n']} | {f(v['trufor'])} | {f(v['inpainting_v2'])} | {f(v['combinado'])} |")
        L += ["", "El detector de inpainting solo es el mejor en C4, donde fue entrenado, y no sirve en copy-move ni en la "
              "inversión de color. La combinación por rangos promedia los dos y por eso queda por debajo del mejor de cada "
              "condición; una combinación que eligiera por condición necesitaría saber la condición.", ""]
    L += ["### Oracle v2", ""]
    if orc:
        L += ["PR-AUC de Sospechoso en el test final con percepción perfecta. Se reentrena la configuración congelada con "
              "semilla 0 y packets oráculo de train y validación. Fuente `uafeg/results/v2/oraculo_v2.json`.", "",
              "| Sistema | Percepción real | Relato perfecto | Imagen y forense perfectos | Todo perfecto |", "|---|---|---|---|---|"]
        for s in ("UAFEG_v2", "LF_v2"):
            o = orc[s]
            L.append(f"| {NAME[s]} | {f(o.get('real'))} | {f(o.get('relato'))} | {f(o.get('imagen_forense'))} | {f(o.get('todo'))} |")
        u, l = orc["UAFEG_v2"], orc["LF_v2"]
        L += ["", f"Con imagen y forense perfectos, UAFEG sube de {f(u['real'])} a {f(u['imagen_forense'])}; con relato "
              f"perfecto, solo a {f(u['relato'])}. El margen que queda está en el detector de daño y los forenses, no en el "
              "NLI, que ya acierta casi todo en relatos plantillados. UAFEG aprovecha mejor la percepción visual perfecta que "
              f"late fusion ({f(l['imagen_forense'])}), porque el grafo cruza cada afirmación con cada observación. Late "
              f"fusion sube a {f(l['relato'])} con relato perfecto porque el relato oráculo no activa la columna "
              "circunstancia, lo que confirma por otra vía el error descrito en la sección 10.", ""]
    else:
        L += ["NOT_RUN (falta `uafeg/results/v2/oraculo_v2.json`).", ""]
    L += ["### Ablaciones de UAFEG en el test de desarrollo", ""]
    if dev:
        D = dev["sistemas"]
        abl = [s for s in ("UAFEG_v2", "A_gate_fijo", "A_sin_monotonia", "A_sin_forense_v2", "A_sin_grafo", "UAFEG_sin_gate") if s in D]
        L += ["Semilla 0 en todas las variantes, con la configuración congelada de UAFEG y sin búsqueda propia. Fuente "
              "`uafeg/results/v2/evaluacion_desarrollo.json`, campos `sistemas.<variante>.evaluada`.", "",
              "| Variante | PR-AUC Sospechoso | NLL | ECE | Falsas acusaciones | AUROC de U para C10 |", "|---|---|---|---|---|---|"]
        for s in abl:
            g = D[s]["evaluada"]
            L.append(f"| {NAME[s] if s != 'UAFEG_v2' else 'UAFEG completo'} | {f(g['global']['pr_auc_suspicious'])} | "
                     f"{f(g['global']['nll'])} | {f(g['global']['ece'])} | {f(g['falsas_acusaciones_legitimos'])} | "
                     f"{f(g.get('auroc_U_C10'))} |")
        base = D["UAFEG_v2"]["evaluada"]["global"]["pr_auc_suspicious"]
        diffs = {s: D[s]["evaluada"]["global"]["pr_auc_suspicious"] - base for s in abl if s != "UAFEG_v2"}
        worst = min(diffs, key=diffs.get)
        L += ["", f"Todas las variantes quedan a {max(abs(v) for v in diffs.values()):.3f} o menos de UAFEG completo en "
              f"PR-AUC. La que más pierde es {NAME[worst]} ({diffs[worst]:+.3f}). Quitar los rasgos del grafo no empeora "
              f"({diffs.get('A_sin_grafo', 0):+.3f}), así que en el test de desarrollo esos rasgos no aportan por sí solos. "
              "Con una semilla, diferencias de este tamaño están dentro de la variación entre semillas (sección 3), así que "
              "ningún componente aislado del agregador explica el resultado. La comparación siguiente muestra cuánto cambió "
              "cada sistema entre la versión preliminar y la final.", ""]
    else:
        L += ["NOT_RUN (falta `uafeg/results/v2/evaluacion_desarrollo.json`).", ""]
    L += ["### Versión preliminar frente a versión final en el test de desarrollo", ""]
    if dev and prelim_dev:
        D = dev["sistemas"]
        L += ["PR-AUC de Sospechoso en el mismo test de desarrollo (v3). Versión preliminar: `uafeg/results/evaluation.json`, "
              "campo `systems.<G1|G0|B5|B6>.test.pr_auc_suspicious.ensemble` (5 semillas). Versión final: "
              "`evaluacion_desarrollo.json`, campo `sistemas.<sistema>.evaluada.global.pr_auc_suspicious` (semilla 0).", "",
              "| Sistema | Versión preliminar | Versión final |", "|---|---|---|"]
        for s, k in (("UAFEG_v2", "UAFEG"), ("UAFEG_sin_gate", "UAFEG sin gate"), ("LF_v2", "late fusion"), ("DS_v2", "DeepSets")):
            if s in D:
                L.append(f"| {NAME[s]} | {f(prelim_dev[k])} | {f(D[s]['evaluada']['global']['pr_auc_suspicious'])} |")
        L += [""]
    else:
        L += ["NOT_RUN.", ""]
    L += ["### Auditoría automática con MLLM", ""]
    if mllm:
        L += [f"Auditoría automática, no revisión humana. {mllm['modelo']} etiquetó los {mllm['n_casos']} casos del paquete de "
              f"revisión ({mllm['respuestas_validas']} respuestas válidas). Acuerdo con la etiqueta verdadera "
              f"{f(mllm['acuerdo_con_etiqueta_verdadera'])} y con UAFEG {f(mllm['acuerdo_con_uafeg_v2'])} "
              "(`uafeg/results/v2/auditoria_mllm.json`). El MLLM nunca respondió Evidencia insuficiente (campo "
              f"`distribucion_etiquetas_mllm`, {mllm['distribucion_etiquetas_mllm'].get('SUSPICIOUS', 0)} Sospechoso y "
              f"{mllm['distribucion_etiquetas_mllm'].get('SUPPORTED', 0)} Respaldado), así que no sirve como sustituto "
              "de un analista en los casos sin relato o sin foto.", ""]
    else:
        L += ["NOT_RUN.", ""]
    return L


def sec_producto(lat):
    cli = load("salida_ejemplo_00123.json", ROOT / "docs/ejemplo_salida")
    L = ["## 12. Producto", ""]
    ej = ""
    if cli:
        dec = {"ABSTENCION": "abstención (derivar a un analista)", "SUPPORTED": "Respaldado", "SUSPICIOUS": "Sospechoso",
               "INSUFFICIENT": "Evidencia insuficiente"}.get(cli["decision"], cli["decision"])
        ej = (f" Con el ejemplo, un reclamo C0 del test de desarrollo, la decisión es {dec}, con U = "
              f"{f(cli['incertidumbre_U'])} y P(Respaldado) = {f(cli['probabilidades']['SUPPORTED'])} "
              f"(`uafeg/docs/ejemplo_salida/salida_ejemplo_00123.json`, campos `decision`, `incertidumbre_U` y `probabilidades`).")
    L += ["- **CLI.** `uafeg verify --relato relato.txt --foto foto.jpg --meta meta.json` produce la decisión, las "
          "probabilidades, U y un reporte HTML. La salida y el reporte del ejemplo `examples/ejemplo_reclamo_00123` están en "
          "`uafeg/docs/ejemplo_salida/` (`make verify-example`); `tests/test_cli.py` lo ejecuta en cada `make test`." + ej,
          "- **Demo web.** `make demo` abre una página local en Streamlit con el mismo modelo congelado que la CLI. "
          "`make demo-capturas` la prueba de punta a punta con el ejemplo y guarda tres capturas en `uafeg/docs/demo/`.",
          "- **Reproducibilidad.** `requirements-lock.txt` y `environment.yml` con versiones fijas. `make reproduce` "
          "regenera las tablas LaTeX, este informe, la model card y el diagnóstico desde `results/`, sin reentrenar ni abrir "
          "el test final. `make test` corre los tests de los dos repositorios. `make posthoc` recalcula los análisis post hoc "
          "y deja registro de cada lectura del test final. `make figuras` regenera figuras y diagramas.",
          "- **Revisión humana.** `make hitl-app` y `make hitl` (sección 13).",
          "- **Documentación.** `uafeg/docs/model_card.md`, `uafeg/docs/data_card.md`, `uafeg/docs/diagnostico_late_fusion.md` "
          "y los diagramas de `uafeg/docs/diagramas/` (arquitectura, secuencia de un reclamo, despliegue y flujo "
          "human-in-the-loop).", ""]
    return L


def sec_limitaciones():
    return ["## 14. Limitaciones", "",
            "- **Una semilla en lo confirmatorio.** Las hipótesis se probaron con una semilla por sistema por falta de tiempo. "
            "La variación entre 3 semillas es pequeña (sección 3), pero se midió después de abrir el test.",
            "- **El late fusion preregistrado tenía un error.** La ventaja de UAFEG en H1 y H2 depende en buena parte de ese "
            "error (secciones 4 y 10). Los veredictos se mantienen por protocolo y la lectura post hoc acota su alcance.",
            "- **Test no completamente ciego.** La auditoría automática revisó el test de desarrollo durante el desarrollo.",
            "- **Datos sintéticos.** Las manipulaciones son simples y los relatos son plantillas; no hay expedientes reales.",
            "- **Sin consistencia de vehículo.** C2 se detecta solo de forma indirecta.",
            "- **Detector de daño débil.** mAP50 de máscara de 0.15 en validación.",
            "- **Incertidumbre y novedad.** U no detecta bien la manipulación no vista (H3 rechazada).",
            "- **Revisión humana.** No se hizo; queda como trabajo futuro (sección 13).",
            "- **SAM 2.** No se implementó; queda como trabajo futuro (model card).", ""]


def sec_referencias():
    return ["## 15. Referencias", "",
            "La bibliografía completa está en `uafeg/docs/referencias.bib`. Las que sostienen los métodos de esta versión son:", "",
            "- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. y Lei, L. (2021). Learn then Test: calibrating "
            "predictive algorithms to achieve risk control. arXiv:2110.01052.",
            "- Guillaro, F., Cozzolino, D., Sud, A., Dufour, N. y Verdoliva, L. (2023). TruFor: leveraging all-round clues for "
            "trustworthy image forgery detection and localization. CVPR.",
            "- Wang, X., Li, W. y Wu, Z. (2023). CarDD: a new dataset for vision-based car damage detection. IEEE T-ITS.",
            "- Zaheer, M. et al. (2017). Deep Sets. NeurIPS.",
            "- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics.",
            "- Kull, M. et al. (2019). Beyond temperature scaling: obtaining well-calibrated multiclass probabilities with "
            "Dirichlet calibration. NeurIPS.",
            "- Conneau, A. et al. (2020). Unsupervised cross-lingual representation learning at scale (XLM-R). ACL.",
            "- Jocher, G. et al. Ultralytics YOLO11 (software).", ""]


# ----------------------------------------------------------------------------------------------------- salidas
def preliminar_dev():
    p = ROOT / "results/evaluation.json"
    if not p.exists():
        return None
    s = json.loads(p.read_text())["systems"]
    get = lambda k: s[k]["test"]["pr_auc_suspicious"]["ensemble"]  # noqa: E731
    return {"UAFEG": get("G1"), "late fusion": get("B5"), "UAFEG sin gate": get("G0"), "DeepSets": get("B6")}


def keep_block(path: Path, begin: str, end: str) -> str | None:
    if path.exists():
        s = path.read_text()
        if begin in s and end in s:
            return s[s.index(begin): s.index(end) + len(end)]
    return None


def model_card_metrics(rc, ev):
    p = ROOT / "docs/model_card.md"
    if not p.exists() or not rc:
        return
    S = rc["sistemas"]
    u = S["UAFEG_v2"]
    pc = u["ensemble_final"]["por_condicion"]
    L = ["Test final externo, análisis post hoc con ensemble de 3 semillas (`results/v2/resultados_completos.json`). "
         "Los veredictos confirmatorios de una semilla están en `results/v2/evaluacion_final.json`.", "",
         f"- PR-AUC de Sospechoso {ci(u['ic95_final']['pr_auc_suspicious'])}; Macro-F1 {ci(u['ic95_final']['macro_f1'])}; "
         f"ECE {f(u['ic95_final']['ece']['valor'])}; NLL {f(u['ic95_final']['nll']['valor'])}.",
         f"- Falsas acusaciones en legítimos (C0 y C8) {pct(u['ic95_final']['falsas_acusaciones']['valor'])}; cobertura de la "
         f"abstención {f(u['ic95_final']['cobertura_ltt']['valor'])} con riesgo en lo aceptado "
         f"{f(u['ensemble_final']['abstencion_ltt']['riesgo_aceptados'])}.",
         f"- AUROC de U para la manipulación no vista (C10) {f(u['ensemble_final'].get('auroc_U_C10'))}.", "",
         "| Condición | " + " | ".join(c for c in COND if c != "C10") + " |", "|---|" + "---|" * 10,
         "| Acierto | " + " | ".join(f(pc[c].get("acierto")) for c in COND if c != "C10") + " |", ""]
    if ev:
        h = ev["hipotesis"]
        L.append("Hipótesis preregistradas: " + ", ".join(
            f"H{k} {h[f'H{k}'].get('veredicto') or h[f'H{k}'].get('veredicto_no_inferioridad')}" for k in range(1, 6)) +
            ". La sección 4 de `PARA_INFORME_V2.md` explica por qué la ventaja frente a late fusion es menor de lo que "
            "sugiere H1.")
    s = p.read_text()
    s = s[: s.index(BEGIN_MC)] + BEGIN_MC + "\n" + "\n".join(L) + "\n" + END_MC + s[s.index(END_MC) + len(END_MC):]
    p.write_text(s)


def diag_doc(dg, rc):
    if not dg:
        return
    L = ["# Diagnóstico de late fusion en el test final", "",
         "Diagnóstico post hoc sobre salidas ya calculadas del test final. No elige nada y no cambia los veredictos "
         "preregistrados de H1 a H5. Cada lectura del test final quedó en `results/test_access_log.json` como diagnóstico "
         "post hoc. Las cifras salen de `results/v2/diagnostico_late_fusion.json` (`make posthoc` lo regenera) y de "
         "`results/v2/resultados_completos.json`.", "",
         "## Qué se revisó", "",
         "- La distribución de cada entrada de los tres unimodales (relato, imagen y forense) en validación, test de "
         "desarrollo y test final (campo `entradas`).",
         "- NaN, valores por defecto, escalas, columnas vacías y especialistas que no corrieron.",
         "- Cada unimodal por separado, calibrado en validación (campo `unimodales`), y su acierto por condición.",
         "- Los valores fuera del rango de train de cada columna (campo `fuera_de_rango_train`).", ""] + diag_body(dg, rc)
    u = dg["unimodales"]
    L += ["## Calibración y acierto por unimodal", "",
          "Campo `unimodales.<unimodal>.<partición>` (temperatura de validación, semilla 0).", "",
          "| Unimodal | Partición | PR-AUC Sospechoso | NLL | Acierto |", "|---|---|---|---|---|"]
    for k, n in (("B1", "solo relato"), ("B2", "solo imagen"), ("B3", "solo forense")):
        for part, pn in (("val", "validación"), ("test", "test de desarrollo"), ("final", "test final")):
            r = u[k][part]
            L.append(f"| {n} | {pn} | {f(r['pr_auc_sus'])} | {f(r['nll'])} | {f(r['acierto'])} |")
    L += ["", "Solo imagen y solo forense bajan algo en el test final, en la medida que se espera de un cambio de fuente de "
          "fotos, y su NLL sigue cerca de la de validación. Solo relato es el único que se rompe.", "",
          "## Acierto de solo relato por condición", "",
          "| Condición | Validación | Test de desarrollo | Test final |", "|---|---|---|---|"]
    for c in [c for c in COND if c != "C10"]:
        g = lambda part: u["B1"][part]["acierto_por_condicion"].get(c)  # noqa: E731
        L.append(f"| {c} {COND[c]} | {f(g('val'))} | {f(g('test'))} | {f(g('final'))} |")
    L += ["", "En validación, solo relato acierta todo C0 y C8 y nunca acierta C2, C3 ni C4, como se espera de un modelo que "
          "no ve la foto. En el test final pierde una cuarta parte de C0 y C8 y gana una cuarta parte de C2 a C4. No "
          "aprendió nada nuevo. Cambia de clase en los reclamos cuya columna circunstancia se activó, que son cerca de una cuarta parte.", ""]
    (ROOT / "docs/diagnostico_late_fusion.md").write_text("\n".join(L) + "\n")


def main():
    ev, rc = load("evaluacion_final.json"), load("resultados_completos.json")
    dev, orc, lat = load("evaluacion_desarrollo.json"), load("oraculo_v2.json"), load("latencia.json")
    dg, esp, mllm = load("diagnostico_late_fusion.json"), load("especialistas_v2.json"), load("auditoria_mllm.json")
    L = ["# Para el informe: versión final (v2)", "",
         "Resultados finales de UAFEG. Las cifras salen de los JSON de `uafeg/results/` y cada tabla indica su archivo y "
         "campo; `make reproduce` regenera este archivo. El test final externo (349 fotos de CarDD y 4 461 reclamos) se abrió "
         "una vez para la evaluación confirmatoria (sección 4). Las lecturas posteriores son diagnósticos post hoc "
         "registrados en `uafeg/results/test_access_log.json`, que no eligieron nada. Las decisiones están en "
         "`uafeg/docs/decisiones_v2.md`.", ""]
    L += sec_auditoria() + sec_especialistas(esp) + sec_principal(rc, ev) + sec_hipotesis(ev, rc) + sec_condiciones(rc)
    L += sec_costo(rc) + sec_abstencion(rc, ev) + sec_fidelidad(rc, ev) + sec_latencia(lat) + sec_diag(dg, rc)
    L += sec_posthoc(rc, orc, dev, preliminar_dev(), mllm) + sec_producto(lat)
    targets = [ROOT.parent / "PARA_INFORME_V2.md", ROOT / "docs/PARA_INFORME_V2.md"]
    hr = keep_block(targets[0], BEGIN_HR, END_HR) or keep_block(targets[1], BEGIN_HR, END_HR) or \
        f"{BEGIN_HR}\nPendiente de revisión humana. Correr `make hitl`.\n{END_HR}"
    L += ["## 13. Revisión humana", "", hr, ""]
    L += sec_limitaciones() + sec_referencias()
    text = "\n".join(L) + "\n"
    for t in targets:
        t.write_text(text)
    model_card_metrics(rc, ev)
    diag_doc(dg, rc)
    print(f"PARA_INFORME_V2.md: {len(L)} líneas")


if __name__ == "__main__":
    main()
