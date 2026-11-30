"""Genera RESULTADOS_FINALES.md (en docs/ y en la carpeta que contiene los dos repositorios), el bloque de métricas de
docs/model_card.md y docs/diagnostico_late_fusion.md desde los JSON de results/final/.

    python -m experiments.informe

Solo lee resultados ya calculados. Cada número indica su archivo y su campo.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/final"
NOMBRE = {"UAFEG_v2": "UAFEG", "UAFEG_sin_gate": "UAFEG sin gate", "LF_v2": "late fusion",
          "LF_v2_corregida": "late fusion corregida", "DS_v2": "DeepSets", "B1": "solo texto", "B2": "solo imagen",
          "B3": "solo forense", "B0": "reglas fijas"}
ORDEN = ("UAFEG_v2", "UAFEG_sin_gate", "LF_v2", "LF_v2_corregida", "DS_v2", "B1", "B2", "B3", "B0")
COND = {"C0": "original", "C1": "relato contradice", "C2": "foto de otro vehículo", "C3": "copiar y pegar",
        "C4": "inpainting", "C5": "edición combinada", "C6": "sin relato", "C7": "sin foto", "C8": "control benigno",
        "C9": "foto borrosa", "C10": "edición nunca vista"}
BEGIN_HR, END_HR = "<!-- REVISION_HUMANA_INICIO -->", "<!-- REVISION_HUMANA_FIN -->"
BEGIN_MC, END_MC = "<!-- METRICAS_INICIO -->", "<!-- METRICAS_FIN -->"
CORREGIDA = ("Late fusion corregida es late fusion con sus entradas recortadas al rango visto en train. La corrección se "
             "aplicó después de la evaluación confirmatoria, no reentrena nada y no cambia ningún veredicto (sección 9).")


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else {}


def f(x, d=3):
    return "n/d" if x is None else f"{x:.{d}f}"


def s(x, d=3):
    return ("+" if x >= 0 else "-") + f"{abs(x):.{d}f}"


def ci(m, d=3):
    return f"{m['valor']:.{d}f} [{m['ic95'][0]:.{d}f}, {m['ic95'][1]:.{d}f}]"


def p_holm(x):
    return "< 0.001" if x < 0.001 else f"{x:.3f}"


def sec_datos():
    return ["## 1. Datos", "",
            "- **Train y validación.** Benchmark propio con fotos de Humans in the Loop (CC0): 6 428 reclamos de 568 fotos "
            "fuente en train y 1 232 reclamos de 108 fotos fuente en validación, sin fotos fuente repetidas entre particiones "
            "(`vehicle-claim-verification-baselines/artifacts/packets/v2/`, archivos `train.jsonl` y `validation.jsonl`).",
            "- **Test final externo.** 349 fotos del split de test de CarDD (Wang et al., 2023) y 4 461 reclamos con "
            "relatos de plantillas nuevas, sellado con hash (`benchmark_v2_test.lock.json`). Se abrió para la evaluación "
            "confirmatoria y cada lectura posterior queda registrada en `results/test_access_log.json`.",
            "- **Condiciones.** Cada foto fuente genera reclamos en 11 condiciones: original, relato que contradice la foto, "
            "foto de otro vehículo, copiar y pegar, inpainting, edición combinada, sin relato, sin foto, control benigno "
            "(compresión, redimensión o recorte), foto borrosa y una edición nunca vista en train (inversión de color local).",
            "- **Auditoría automática** (`docs/auditoria_dataset.md`). No cuenta como revisión humana. Encontró 2 pares "
            "del mismo vehículo entre validación y train, que se sacaron de validación; un atajo de contenedor que ningún "
            "sistema lee y que el test final cierra por construcción; una tasa estimada de anotaciones faltantes de 0.37 %, "
            "y relatos muy plantillados.", ""]


def sec_especialistas(esp):
    v, n, fo = esp["visual"], esp["narrativo"], esp["forense"]
    return ["## 2. Especialistas", "",
            "Fuente `results/final/especialistas.json`. Una corrida por especialista.", "",
            "| Especialista | Modelo | Métrica | Valor | Campo |", "|---|---|---|---|---|",
            f"| Detector de daño | {v['modelo']} | mAP50 de máscara, validación | {f(v['validacion']['mask_map50'])} | `visual.validacion.mask_map50` |",
            f"| Detector de daño | | mAP50 de caja, validación | {f(v['validacion']['box_map50'])} | `visual.validacion.box_map50` |",
            f"| NLI del relato | XLM-R ajustado en train | tipo de daño exacto, relatos con frases nuevas (n = 198) | {f(n['tipo_exacto'])} | `narrativo.tipo_exacto` |",
            f"| NLI del relato | | familia de daño | {f(n['familia'])} | `narrativo.familia` |",
            f"| NLI del relato | | polaridad | {f(n['polaridad'])} | `narrativo.polaridad` |",
            f"| TruFor | pesos públicos | AUROC de edición local, validación | {f(fo['trufor_auroc_edicion_local_validacion'])} | `forense.trufor_auroc_edicion_local_validacion` |",
            f"| Detector de inpainting | boosting sobre ruido local | AUROC de inpainting de regiones frente al original, validación | {f(fo['inpainting_validacion']['val_auroc']['CAJA'])} | `forense.inpainting_validacion.val_auroc.CAJA` |",
            "",
            "El detector de daño se eligió entre cuatro YOLO11 (m y l, 640 y 1024 px) por mAP50 de máscara en validación; "
            "sus curvas de entrenamiento salen de los logs de Kaggle (`presentacion/final/diapositivas/res_10_entrenamiento`). "
            "Su mAP50 sigue siendo bajo. El NLI acierta todo en relatos con frases nuevas, pero esos relatos comparten el "
            "vocabulario de daños de train, así que ese 1.000 sobreestima lo que haría con relatos reales.", ""]


def sec_principal(rc):
    S = rc["sistemas"]
    L = ["## 3. Resultados en el test final", "",
         "Ensemble de 3 semillas por sistema entrenado (1 en reglas fijas), calibrado en validación. IC 95 % por bootstrap "
         "agrupado por foto fuente (1 000 réplicas). Falsas acusaciones es la tasa de reclamos legítimos (original y control "
         "benigno) marcados como Sospechoso con el umbral de igual recall fijado en validación. Cobertura es la fracción de "
         "reclamos que el sistema decide con la abstención Learn then Test. Fuente `results/final/resultados_completos.json`, "
         "campos `sistemas.<sistema>.ic95_final.<métrica>` y `sistemas.<sistema>.por_semilla`.", "",
         "| Sistema | PR-AUC Sospechoso | Media ± desv. entre semillas | Macro-F1 | Brier | NLL | ECE | AURC | Falsas acusaciones | Cobertura |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ORDEN:
        x = S[k]
        ic, ps = x["ic95_final"], x["por_semilla"]
        L.append(f"| {NOMBRE[k]} | {ci(ic['pr_auc_suspicious'])} | {f(ps['media']['pr_auc_suspicious'])} ± "
                 f"{f(ps['desv']['pr_auc_suspicious'])} (n = {ps['n_semillas']}) | {ci(ic['macro_f1'])} | "
                 f"{f(ic['brier']['valor'])} | {f(ic['nll']['valor'])} | {f(ic['ece']['valor'])} | {f(ic['aurc']['valor'])} | "
                 f"{ci(ic['falsas_acusaciones'])} | {f(ic['cobertura_ltt']['valor'])} |")
    u, lc, lf, ds = (S[k]["ic95_final"] for k in ("UAFEG_v2", "LF_v2_corregida", "LF_v2", "DS_v2"))
    L += ["", f"UAFEG logra el mayor PR-AUC de Sospechoso ({f(u['pr_auc_suspicious']['valor'])}) con un ECE de "
          f"{f(u['ece']['valor'])}. Late fusion corregida queda cerca ({f(lc['pr_auc_suspicious']['valor'])}) y sus intervalos "
          f"se solapan, así que frente a una fusión tardía bien construida la ventaja en detección es pequeña. La distancia con "
          f"late fusion ({f(lf['pr_auc_suspicious']['valor'])}) viene sobre todo del error de entradas de la sección 9. DeepSets "
          f"acusa a menos legítimos ({f(ds['falsas_acusaciones']['valor'])}), pero casi no detecta la foto de otro vehículo ni "
          "el inpainting (sección 5).", "", CORREGIDA, ""]
    return L


def sec_hipotesis(ev, rc):
    h = ev["hipotesis"]
    ver = {"aceptada": "se cumple", "rechazada": "no se cumple"}
    S = rc["sistemas"]
    L = ["## 4. Hipótesis H1 a H5", "",
         "Evaluación confirmatoria única en el test final, con una semilla por sistema y las hipótesis registradas antes de "
         "abrirlo (`docs/hipotesis_finales.md`, hash en `results/final/preregistro.json`). Holm sobre H1 a H5 con α = 0.05 y "
         "p unilaterales por bootstrap agrupado (1 000 réplicas). Fuente `results/final/evaluacion_final.json`, campo "
         "`hipotesis.H<k>`.", "",
         "| | Contraste | Diferencia | IC 95 % | p de Holm | Veredicto |", "|---|---|---|---|---|---|",
         f"| H1 | PR-AUC de Sospechoso, UAFEG menos late fusion (no inferioridad con margen 0.01) | {s(h['H1']['diferencia'], 4)} | "
         f"[{s(h['H1']['ic95'][0], 4)}, {s(h['H1']['ic95'][1], 4)}] | {p_holm(h['H1']['p_holm'])} | {ver[h['H1']['veredicto']]} |",
         f"| H2 | Falsas acusaciones, late fusion menos UAFEG | {s(h['H2']['diferencia_fpr_lf_menos_uafeg'], 4)} | "
         f"[{s(h['H2']['ic95'][0], 4)}, {s(h['H2']['ic95'][1], 4)}] | {p_holm(h['H2']['p_holm'])} | {ver[h['H2']['veredicto']]} |",
         f"| H3 | AUROC de U para la edición nunca vista, UAFEG menos late fusion | {s(h['H3']['diferencia_auroc'], 4)} | "
         f"[{s(h['H3']['ic95'][0], 4)}, {s(h['H3']['ic95'][1], 4)}] | {p_holm(h['H3']['p_holm'])} | {ver[h['H3']['veredicto']]} |",
         f"| H4 | Learn then Test: riesgo ≤ 0.10 con cobertura ≥ 0.80 | riesgo {f(h['H4']['riesgo_aceptados'])}, cobertura "
         f"{f(h['H4']['cobertura'])} | riesgo [{f(h['H4']['ic95_riesgo'][0])}, {f(h['H4']['ic95_riesgo'][1])}], cobertura "
         f"[{f(h['H4']['ic95_cobertura'][0])}, {f(h['H4']['ic95_cobertura'][1])}] | {p_holm(h['H4']['p_holm'])} | {ver[h['H4']['veredicto']]} |",
         f"| H5 | AUROC de inpainting frente al original, forense combinado menos TruFor | {s(h['H5']['diferencia_auroc_C4'], 4)} | "
         f"[{s(h['H5']['ic95'][0], 4)}, {s(h['H5']['ic95'][1], 4)}] | {p_holm(h['H5']['p_holm'])} | {ver[h['H5']['veredicto']]} |",
         "",
         f"H1 y H2 se cumplen. H3 no se cumple: la incertidumbre de UAFEG no separa la edición nunca vista mejor que la de "
         f"late fusion (AUROC {f(h['H3']['auroc_uafeg'])} frente a {f(h['H3']['auroc_lf'])}). H4 no se cumple: el riesgo queda "
         f"bajo 0.10, pero la cobertura no llega a 0.80. H5 se cumple con una mejora pequeña (AUROC {f(h['H5']['auroc_combinado'])} "
         f"frente a {f(h['H5']['auroc_trufor'])}).", ""]
    u, lc = S["UAFEG_v2"]["ic95_final"], S["LF_v2_corregida"]["ic95_final"]
    L += [f"**Alcance de H1 y H2.** Frente a late fusion corregida, la diferencia de PR-AUC es "
          f"{s(u['pr_auc_suspicious']['valor'] - lc['pr_auc_suspicious']['valor'])} y la de falsas acusaciones "
          f"{s(lc['falsas_acusaciones']['valor'] - u['falsas_acusaciones']['valor'])} (ensembles de 3 semillas, "
          "`resultados_completos.json`). Los veredictos no cambian, pero la ventaja de UAFEG en detección viene sobre todo de "
          "que tolera entradas que no vio en train sin ninguna corrección. Donde sigue adelante es en mantener el riesgo de la "
          "abstención bajo control (sección 7).", ""]
    return L


def sec_condiciones(rc):
    S = rc["sistemas"]
    cs = [c for c in COND if c != "C10"]
    L = ["## 5. Acierto por condición", "",
         "Acierto de la clase más probable antes de la abstención. Fuente `resultados_completos.json`, campo "
         "`sistemas.<sistema>.ensemble_final.por_condicion.<C>.acierto`. La edición nunca vista no tiene etiqueta y se mide "
         "con la AUROC de U (sección 7).", "",
         "| Sistema | " + " | ".join(COND[c] for c in cs) + " |", "|---|" + "---|" * len(cs)]
    for k in ORDEN:
        pc = S[k]["ensemble_final"]["por_condicion"]
        L.append(f"| {NOMBRE[k]} | " + " | ".join(f(pc[c]["acierto"]) for c in cs) + " |")
    pc, pd = S["UAFEG_v2"]["ensemble_final"]["por_condicion"], S["DS_v2"]["ensemble_final"]["por_condicion"]
    L += ["", f"UAFEG acierta casi siempre con relato que contradice, edición combinada, sin relato, sin foto y foto borrosa, "
          f"y detecta copiar y pegar ({f(pc['C3']['acierto'])}) mucho mejor que DeepSets ({f(pd['C3']['acierto'])}). Falla en "
          f"la foto de otro vehículo ({f(pc['C2']['acierto'])}), porque no hay una foto de referencia del vehículo, y en "
          f"inpainting ({f(pc['C4']['acierto'])}). El precio es acusar más a los legítimos (original {f(pc['C0']['acierto'])}, "
          f"control benigno {f(pc['C8']['acierto'])}). Las reglas fijas aciertan en las ediciones porque marcan casi todo "
          "como Sospechoso.", ""]
    return L


def sec_calibracion(rc, fd):
    S = rc["sistemas"]
    L = ["## 6. Calibración", "",
         "ECE, Brier y NLL del ensemble en el test final (`resultados_completos.json`, campo `sistemas.<sistema>.ic95_final`). "
         "Los diagramas de fiabilidad salen de `results/final/figuras_datos.json`, campo `fiabilidad`.", "",
         "| Sistema | ECE | Brier | NLL | Calibrador elegido en validación |", "|---|---|---|---|---|"]
    for k in ORDEN:
        ic = S[k]["ic95_final"]
        L.append(f"| {NOMBRE[k]} | {ci(ic['ece'])} | {f(ic['brier']['valor'])} | {f(ic['nll']['valor'])} | {S[k]['calibracion']} |")
    L += ["", "UAFEG tiene el menor Brier de los nueve sistemas. Late fusion se confía de más (ECE "
          f"{f(S['LF_v2']['ic95_final']['ece']['valor'])}); la versión corregida queda bien calibrada.", ""]
    return L


def sec_abstencion(rc):
    S = rc["sistemas"]
    L = ["## 7. Abstención e incertidumbre", "",
         "Fuente `resultados_completos.json`, campos `sistemas.<sistema>.ensemble_final.abstencion_ltt`, "
         "`.abstencion_cobertura80` (umbral que deja el 80 % de validación) y `.auroc_U_C10`. Las curvas riesgo-cobertura "
         "están en `.curva_riesgo_cobertura`.", "",
         "| Sistema | Cobertura (Learn then Test) | Riesgo en lo decidido | Cobertura (umbral del 80 %) | Riesgo (umbral del 80 %) | AUROC de U, edición nunca vista |",
         "|---|---|---|---|---|---|"]
    for k in ORDEN:
        e = S[k]["ensemble_final"]
        a, b = e["abstencion_ltt"], e["abstencion_cobertura80"]
        L.append(f"| {NOMBRE[k]} | {f(a['cobertura'])} | {f(a['riesgo_aceptados'])} | {f(b['cobertura'])} | "
                 f"{f(b['riesgo_aceptados'])} | {f(e.get('auroc_U_C10'))} |")
    u = S["UAFEG_v2"]["ensemble_final"]["abstencion_ltt"]
    L += ["", "Solo UAFEG y UAFEG sin gate mantienen el riesgo en lo decidido bajo 0.10 con el umbral fijado en validación. "
          "Late fusion, late fusion corregida, DeepSets y solo texto lo superan, porque su incertidumbre de validación no se "
          f"traslada al cambio de fuente. El control tiene un precio: UAFEG decide el {u['cobertura'] * 100:.1f} % de los "
          "reclamos y deriva el resto. Solo imagen, solo forense y reglas fijas no alcanzan el riesgo objetivo en validación "
          "y derivan todo.", "",
          "La incertidumbre U separa poco la edición nunca vista: ningún agregador pasa de 0.65 de AUROC, aunque TruFor por "
          f"sí solo la separa con {f(rc['forense_por_condicion_final']['C10']['trufor'])} (sección 10). U refleja la duda "
          "entre clases conocidas y no la novedad de la imagen.", ""]
    return L


def sec_costo(rc):
    S = rc["sistemas"]
    L = ["## 8. Costo operativo", "",
         "Matriz de costos declarada antes de abrir el test (`experiments/metricas.py`, `COSTS`), en unidades relativas por "
         "reclamo: falsa acusación 5, fraude no detectado 10, derivación 1 y otro error 2. Sensibilidad con 27 matrices "
         "(falsa acusación 2, 5 o 10; fraude no detectado 5, 10 o 20; derivación 0.5, 1 o 2). Fuente "
         "`resultados_completos.json`, campos `sistemas.<sistema>.ensemble_final.costo_esperado` y `.costo_sensibilidad`.", "",
         "| Sistema | Costo esperado | Mínimo | Máximo | Matrices en que es el más barato |", "|---|---|---|---|---|"]
    grids = {k: [c["costo"] for c in S[k]["ensemble_final"]["costo_sensibilidad"]] for k in ORDEN}
    n = len(next(iter(grids.values())))
    best = [min(ORDEN, key=lambda k: grids[k][i]) for i in range(n)]
    for k in ORDEN:
        L.append(f"| {NOMBRE[k]} | {f(S[k]['ensemble_final']['costo_esperado'])} | {f(min(grids[k]))} | {f(max(grids[k]))} | "
                 f"{best.count(k)} de {n} |")
    L += ["", "Con la matriz declarada, los más baratos son UAFEG sin gate y UAFEG. Los sistemas que derivan todo cuestan "
          "exactamente lo que cuesta derivar, y por eso ganan cuando la derivación es barata.", ""]
    return L


def diag_body(dg, rc):
    S = rc["sistemas"]
    circ = dg["fuera_de_rango_train"]["B1"]["circunstancia"]
    b1, b1c = dg["unimodales"]["B1"], dg["unimodales_corregidos"]["B1"]
    w = dg["pesos_late_fusion_validacion"]
    pesos = "; ".join(f"semilla {i}: relato {x['B1']:.2f}, imagen {x['B2']:.2f}, forense {x['B3']:.2f}" for i, x in enumerate(w))
    return [f"**Qué pasó.** Cada modelo de una sola fuente estandariza sus entradas con (x − media de train) / (desviación de "
            f"train + 1e-6). Tres columnas del relato (polaridad indeterminada, parte y circunstancia) son constantes en train. "
            f"En el test final, las plantillas nuevas mencionan circunstancias y la columna circunstancia vale 1 en el "
            f"{circ['frac_fuera_final'] * 100:.1f} % de los reclamos (`diagnostico_late_fusion.json`, campo "
            f"`fuera_de_rango_train.B1.circunstancia`). El modelo de solo texto recibe entonces un valor estandarizado del "
            f"orden de 10⁶. En validación esa columna nunca se activa.", "",
            f"Por eso solo texto pasa de NLL {f(b1['val']['nll'])} en validación a {f(b1['final']['nll'])} en el test final "
            f"(campo `unimodales.B1`). Late fusion combina las probabilidades de los tres modelos con pesos elegidos en "
            f"validación ({pesos}; campo `pesos_late_fusion_validacion`). El relato pesa lo máximo en todas las semillas, así "
            "que la fusión hereda el error.", "",
            f"**Corrección.** Recortar las entradas al rango visto en train antes de estandarizar (`UAFEG_FLAT_CLIP`, "
            f"`experiments/entrenamiento.py`). No se reentrena nada. Solo texto vuelve a NLL {f(b1c['final']['nll'])} en el "
            f"test final y queda igual en validación ({f(b1c['val']['nll'])}; campo `unimodales_corregidos.B1`).", "",
            "| Late fusion | PR-AUC Sospechoso | NLL | ECE | Falsas acusaciones |", "|---|---|---|---|---|",
            f"| original | {ci(S['LF_v2']['ic95_final']['pr_auc_suspicious'])} | {f(S['LF_v2']['ic95_final']['nll']['valor'])} | "
            f"{f(S['LF_v2']['ic95_final']['ece']['valor'])} | {f(S['LF_v2']['ic95_final']['falsas_acusaciones']['valor'])} |",
            f"| corregida | {ci(S['LF_v2_corregida']['ic95_final']['pr_auc_suspicious'])} | {f(S['LF_v2_corregida']['ic95_final']['nll']['valor'])} | "
            f"{f(S['LF_v2_corregida']['ic95_final']['ece']['valor'])} | {f(S['LF_v2_corregida']['ic95_final']['falsas_acusaciones']['valor'])} |",
            "", "Fuente `resultados_completos.json`, campos `sistemas.LF_v2` y `sistemas.LF_v2_corregida`. UAFEG recibe las "
            "mismas columnas y no se rompe, porque su cabeza de boosting no usa columnas que en train son constantes.", ""]


def sec_diag(dg, rc):
    return ["## 9. Diagnóstico de late fusion", "",
            "Diagnóstico sobre salidas del test final, registrado en `results/test_access_log.json`. No elige nada y no "
            "cambia los veredictos. Detalle en `docs/diagnostico_late_fusion.md`.", ""] + diag_body(dg, rc)


def sec_forense(rc):
    fx = rc["forense_por_condicion_final"]
    L = ["## 10. Forenses por condición", "",
         "AUROC de cada edición frente al original en el test final. Fuente `resultados_completos.json`, campo "
         "`forense_por_condicion_final`.", "",
         "| Edición | n | TruFor | Detector de inpainting | Combinado |", "|---|---|---|---|---|"]
    for c in ("C3", "C4", "C5", "C10"):
        L.append(f"| {COND[c]} | {fx[c]['n']} | {f(fx[c]['trufor'])} | {f(fx[c]['inpainting_v2'])} | {f(fx[c]['combinado'])} |")
    L += ["", "El detector de inpainting es el mejor en inpainting, donde fue entrenado, y no sirve en copiar y pegar ni en la "
          "inversión de color. La combinación por rangos promedia los dos y queda bajo el mejor de cada edición; elegir por "
          "edición exigiría conocer la edición.", ""]
    return L


def sec_fidelidad(rc):
    F = rc["fidelidad_final"]
    return ["## 11. Fidelidad de la explicación", "",
            f"Se quita del grafo la observación visual con mayor g o una al azar y se vuelve a decidir. {F['n']} reclamos del "
            "test final con al menos dos observaciones visuales. Fuente `resultados_completos.json`, campo `fidelidad_final`.", "",
            "| Se quita | Cambia la decisión | Cambio medio de P(Sospechoso) |", "|---|---|---|",
            f"| la observación con mayor g | {F['cambio_decision_top_g'] * 100:.1f} % | {f(F['delta_p_sus_top_g'])} |",
            f"| una observación al azar | {F['cambio_decision_azar'] * 100:.1f} % | {f(F['delta_p_sus_azar'])} |", "",
            "Quitar la evidencia de mayor g cambia algo más la decisión, así que g señala piezas que el modelo usa. La "
            "diferencia es chica porque la rama sin gate y los rasgos del grafo también sostienen la decisión.", ""]


def sec_gate(fd):
    if not fd:
        return []
    G = fd["gate"]["por_tipo"]
    md = lambda t, c: f(G[t][c]["cuantiles"][2]) if c in G[t] else "n/d"  # noqa: E731
    return ["## 12. Dentro del gate", "",
            "Mediana de g por especialista y condición en el test final (media de las 3 semillas de UAFEG). Fuente "
            "`results/final/figuras_datos.json`, campo `gate.por_tipo.<tipo>.<condición>.cuantiles`.", "",
            "| Especialista | original | copiar y pegar | inpainting | control benigno | foto borrosa |", "|---|---|---|---|---|---|"]+ [
            f"| {n} | " + " | ".join(md(t, c) for c in ("C0", "C3", "C4", "C8", "C9")) + " |"
            for t, n in (("afirmacion", "afirmación"), ("visual", "observación visual"), ("trufor", "TruFor"),
                         ("inpainting", "detector de inpainting"))] + [
            "", f"En la foto borrosa el detector casi no ve daño ({G['visual']['C9']['n']} observaciones visuales frente a "
            f"{G['visual']['C0']['n']} en las originales) y el gate baja el peso de los forenses. En el resto de las "
            "condiciones g cambia poco: el gate corrige poco por sí solo.", ""]


def sec_oraculo(orc):
    if not orc:
        return []
    def get(k, o):
        v = orc.get(k, {}).get(o)
        return v.get("pr_auc_suspicious") if isinstance(v, dict) else v
    L = ["## 13. Percepción perfecta", "",
         "PR-AUC de Sospechoso en el test final si los especialistas fueran perfectos (se reentrena la configuración "
         "congelada con semilla 0 y evidencias oráculo en train y validación). Fuente `results/final/oraculo.json`.", "",
         "| Sistema | Percepción real | Relato perfecto | Imagen y forense perfectos | Todo perfecto |", "|---|---|---|---|---|"]
    for k in ("UAFEG_v2", "LF_v2"):
        L.append(f"| {NOMBRE[k]} | " + " | ".join(f(get(k, o)) for o in ("real", "relato", "imagen_forense", "todo")) + " |")
    L += ["", "Con imagen y forense perfectos UAFEG sube mucho más que con relato perfecto, así que el margen que queda está "
          "en el detector de daño y en los forenses. UAFEG aprovecha la percepción visual perfecta mejor que late fusion "
          "porque el grafo cruza cada afirmación con cada observación.", ""]
    return L


def sec_mllm(mllm):
    if not mllm:
        return []
    d = mllm.get("distribucion_etiquetas_mllm", {})
    return ["## 14. Auditoría automática con un MLLM", "",
            f"Auditoría automática, no revisión humana. {mllm.get('modelo', 'Qwen2.5-VL-7B-Instruct')} etiquetó los 60 casos del "
            f"paquete de revisión. Acuerdo con la etiqueta verdadera {f(mllm.get('acuerdo_con_etiqueta_verdadera'))} y con UAFEG "
            f"{f(mllm.get('acuerdo_con_uafeg'))} (`results/final/auditoria_mllm.json`). Nunca respondió Evidencia insuficiente "
            f"(campo `distribucion_etiquetas_mllm`: {', '.join(f'{k} {v}' for k, v in d.items())}), así que no sustituye "
            "a un analista.", ""]


def sec_latencia(lat):
    if not lat:
        return ["## 15. Latencia", "", "Falta `results/final/latencia.json` (`make latencia`).", ""]
    st, ct = lat["cpu_sin_trufor"], lat["cpu_con_trufor"]
    dd = st["desglose_medio_s"]
    return ["## 15. Latencia y costo de cómputo", "",
            f"CPU de {lat['maquina']['cpu_nucleos']} núcleos, sin GPU, con otras aplicaciones abiertas durante la medición. "
            "Fuente `results/final/latencia.json`.", "",
            "| Configuración | Reclamos | Segundos por reclamo (media) | Percentil 95 | Horas de CPU por 1 000 reclamos |",
            "|---|---|---|---|---|",
            f"| sin TruFor | {st['n']} | {st['segundos_por_reclamo_media']:.1f} | {st['segundos_por_reclamo_p95']:.1f} | {st['horas_cpu_por_1000_reclamos']:.1f} |",
            f"| con TruFor | {ct['n']} | {ct['segundos_por_reclamo_media']:.1f} | {ct['segundos_por_reclamo_p95']:.1f} | {ct['horas_cpu_por_1000_reclamos']:.1f} |",
            "", f"Sin TruFor, el relato toma {dd['relato_s']:.1f} s, el detector {dd['visual_s']:.1f} s, el detector de "
            f"inpainting {dd['inpainting_s']:.2f} s y el agregador {dd['agregador_s']:.2f} s (campo `cpu_sin_trufor.desglose_medio_s`). "
            f"La memoria máxima fue {lat['memoria_maxima_mb'] / 1024:.1f} GB. En una GPU T4 el detector tarda "
            f"{lat['gpu_T4_kaggle']['visual']['segundos_por_imagen_T4']:.2f} s por imagen (campo `gpu_T4_kaggle`).", ""]


def sec_producto():
    return ["## 16. Producto", "",
            "- **CLI.** `uafeg verify --relato relato.txt --foto foto.jpg --meta meta.json` devuelve la decisión, las "
            "probabilidades, U y un reporte HTML. `make verify-example` la corre con `examples/ejemplo_reclamo_00123` y "
            "guarda la salida en `docs/ejemplo_salida/`.",
            "- **Demo web.** `make demo` abre una página local en Streamlit con el mismo modelo congelado. `make demo-capturas` "
            "la prueba de punta a punta y guarda tres capturas en `docs/demo/`.",
            "- **Reproducibilidad.** `requirements-lock.txt` y `environment.yml` fijan versiones. `make reproduce` regenera "
            "tablas, este informe, la model card y el diagnóstico desde `results/final/`, sin reentrenar ni abrir el test. "
            "`make figuras` regenera figuras, diagramas, tablas y animaciones de `presentacion/final/`. `make test` corre los "
            "tests de los dos repositorios.",
            "- **Revisión humana.** `make hitl-app` abre la herramienta y `make hitl` analiza las respuestas (sección 17).", ""]


def sec_limitaciones():
    return ["## 18. Limitaciones", "",
            "- **Una semilla en lo confirmatorio.** Las hipótesis se probaron con una semilla por sistema. La variación entre "
            "3 semillas es pequeña (sección 3).",
            "- **Late fusion registrada con un error.** Buena parte de la ventaja de UAFEG en H1 y H2 viene de ese error "
            "(secciones 4 y 9). Los veredictos se mantienen por protocolo y la sección 4 acota su alcance.",
            "- **Datos sintéticos.** Las ediciones son simples y los relatos son plantillas; no hay expedientes reales.",
            "- **Sin consistencia de vehículo.** La foto de otro vehículo solo se detecta de forma indirecta.",
            "- **Detector de daño débil.** mAP50 de máscara de 0.15 en validación.",
            "- **Incertidumbre y novedad.** U no detecta bien la edición nunca vista (H3).",
            "- **Cobertura.** UAFEG deriva cerca del 40 % de los reclamos para mantener el riesgo bajo (H4).",
            "- **Latencia en CPU.** El NLI domina el tiempo por reclamo.", "",
            "## 19. Trabajo futuro", "",
            "- **Revisión con usuarios reales.** Medir con analistas el tiempo de revisión y el acuerdo con y sin el reporte, "
            "con la herramienta y el paquete de 60 casos que ya están listos.",
            "- **Consistencia de vehículo.** Comparar la foto con fotos de referencia del vehículo asegurado.",
            "- **Ediciones más realistas.** Inpainting por difusión y edición con IA generativa.",
            "- **Segmentación.** Afinar las máscaras del detector y de los forenses con SAM 2.",
            "- **Incertidumbre de novedad.** Sumar a U una señal de fuera de distribución, como el propio TruFor.", ""]


def sec_referencias():
    return ["## 20. Referencias", "", "La bibliografía completa está en `docs/referencias.bib`.", "",
            "- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I. y Lei, L. (2021). Learn then Test: calibrating "
            "predictive algorithms to achieve risk control. arXiv:2110.01052.",
            "- Guillaro, F., Cozzolino, D., Sud, A., Dufour, N. y Verdoliva, L. (2023). TruFor: leveraging all-round clues "
            "for trustworthy image forgery detection and localization. CVPR.",
            "- Wang, X., Li, W. y Wu, Z. (2023). CarDD: a new dataset for vision-based car damage detection. IEEE T-ITS.",
            "- Zaheer, M. et al. (2017). Deep Sets. NeurIPS.",
            "- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics.",
            "- Kull, M. et al. (2019). Beyond temperature scaling: obtaining well-calibrated multiclass probabilities with "
            "Dirichlet calibration. NeurIPS.",
            "- Conneau, A. et al. (2020). Unsupervised cross-lingual representation learning at scale (XLM-R). ACL.",
            "- Jocher, G. et al. Ultralytics YOLO11 (software).", ""]


def keep_block(path: Path, begin: str, end: str) -> str | None:
    if path.exists():
        t = path.read_text()
        if begin in t and end in t:
            return t[t.index(begin): t.index(end) + len(end)]
    return None


def model_card_metrics(rc, ev):
    p = ROOT / "docs/model_card.md"
    if not p.exists() or not rc:
        return
    u = rc["sistemas"]["UAFEG_v2"]
    pc = u["ensemble_final"]["por_condicion"]
    cs = [c for c in COND if c != "C10"]
    ver = {"aceptada": "se cumple", "rechazada": "no se cumple"}
    L = ["Test final externo, ensemble de 3 semillas (`results/final/resultados_completos.json`). Los veredictos de las "
         "hipótesis son los de la evaluación confirmatoria con una semilla (`results/final/evaluacion_final.json`).", "",
         f"- PR-AUC de Sospechoso {ci(u['ic95_final']['pr_auc_suspicious'])}; Macro-F1 {ci(u['ic95_final']['macro_f1'])}; "
         f"ECE {f(u['ic95_final']['ece']['valor'])}; NLL {f(u['ic95_final']['nll']['valor'])}.",
         f"- Falsas acusaciones en legítimos {ci(u['ic95_final']['falsas_acusaciones'])}; cobertura de la abstención "
         f"{f(u['ic95_final']['cobertura_ltt']['valor'])} con riesgo en lo decidido {f(u['ensemble_final']['abstencion_ltt']['riesgo_aceptados'])}.",
         f"- AUROC de U para la edición nunca vista {f(u['ensemble_final'].get('auroc_U_C10'))}.", "",
         "| Condición | " + " | ".join(COND[c] for c in cs) + " |", "|---|" + "---|" * len(cs),
         "| Acierto | " + " | ".join(f(pc[c].get("acierto")) for c in cs) + " |", ""]
    if ev:
        h = ev["hipotesis"]
        L.append("Hipótesis: " + ", ".join(f"H{k} {ver[h[f'H{k}']['veredicto']]}" for k in range(1, 6)) +
                 ". La sección 4 de `RESULTADOS_FINALES.md` acota el alcance de H1 y H2.")
    t = p.read_text()
    t = t[: t.index(BEGIN_MC)] + BEGIN_MC + "\n" + "\n".join(L) + "\n" + END_MC + t[t.index(END_MC) + len(END_MC):]
    p.write_text(t)


def diag_doc(dg, rc):
    u = dg["unimodales"]
    L = ["# Diagnóstico de late fusion en el test final", "",
         "Diagnóstico sobre salidas ya calculadas del test final. No elige nada y no cambia los veredictos de H1 a H5. "
         "Cada lectura del test queda en `results/test_access_log.json`. Fuente `results/final/diagnostico_late_fusion.json`.", "",
         "## Qué se revisó", "",
         "- La distribución de cada entrada de los tres modelos de una sola fuente (texto, imagen y forense) en validación y "
         "en el test final (campo `entradas`).",
         "- NaN, valores por defecto, escalas, columnas vacías y especialistas que no corrieron.",
         "- Cada modelo por separado, calibrado en validación (campo `unimodales`), y su acierto por condición.",
         "- Los valores fuera del rango de train de cada columna (campo `fuera_de_rango_train`).", ""] + diag_body(dg, rc)
    L += ["## Calibración y acierto de cada modelo", "",
          "Campo `unimodales.<modelo>.<partición>` (temperatura de validación, semilla 0).", "",
          "| Modelo | Partición | PR-AUC Sospechoso | NLL | Acierto |", "|---|---|---|---|---|"]
    for k, n in (("B1", "solo texto"), ("B2", "solo imagen"), ("B3", "solo forense")):
        for part, pn in (("val", "validación"), ("final", "test final")):
            r = u[k][part]
            L.append(f"| {n} | {pn} | {f(r['pr_auc_sus'])} | {f(r['nll'])} | {f(r['acierto'])} |")
    L += ["", "Solo imagen y solo forense bajan algo en el test final, en la medida que se espera de un cambio de fuente de "
          "fotos, y su NLL sigue cerca de la de validación. Solo texto es el único que se rompe.", "",
          "## Acierto de solo texto por condición", "", "| Condición | Validación | Test final |", "|---|---|---|"]
    for c in [c for c in COND if c != "C10"]:
        g = lambda part: u["B1"][part]["acierto_por_condicion"].get(c)  # noqa: E731
        L.append(f"| {COND[c]} | {f(g('val'))} | {f(g('final'))} |")
    L += ["", "En validación, solo texto acierta todos los originales y controles benignos y nunca acierta la foto de otro "
          "vehículo, copiar y pegar ni inpainting, como se espera de un modelo que no ve la foto. En el test final pierde una "
          "cuarta parte de los legítimos y gana una cuarta parte de las ediciones. No aprendió nada nuevo: cambia de clase en "
          "los reclamos cuya columna circunstancia se activó.", ""]
    (ROOT / "docs/diagnostico_late_fusion.md").write_text("\n".join(L) + "\n")


def main():
    ev, rc = load("evaluacion_final.json"), load("resultados_completos.json")
    orc, lat, fd = load("oraculo.json"), load("latencia.json"), load("figuras_datos.json")
    dg, esp, mllm = load("diagnostico_late_fusion.json"), load("especialistas.json"), load("auditoria_mllm.json")
    L = ["# Resultados finales de UAFEG", "",
         "Todas las cifras salen de los JSON de `uafeg/results/final/` y cada tabla indica su archivo y su campo. `make "
         "reproduce` regenera este archivo. El test final externo (349 fotos de CarDD y 4 461 reclamos) se abrió para la "
         "evaluación confirmatoria de la sección 4; cada lectura posterior es un diagnóstico que no eligió nada y queda "
         "registrada en `uafeg/results/test_access_log.json`. Las figuras están en `uafeg/presentacion/final/`.", ""]
    L += sec_datos() + sec_especialistas(esp) + sec_principal(rc) + sec_hipotesis(ev, rc) + sec_condiciones(rc)
    L += sec_calibracion(rc, fd) + sec_abstencion(rc) + sec_costo(rc) + sec_diag(dg, rc) + sec_forense(rc)
    L += sec_fidelidad(rc) + sec_gate(fd) + sec_oraculo(orc) + sec_mllm(mllm) + sec_latencia(lat) + sec_producto()
    targets = [ROOT.parent / "RESULTADOS_FINALES.md", ROOT / "docs/RESULTADOS_FINALES.md"]
    hr = keep_block(targets[1], BEGIN_HR, END_HR) or keep_block(targets[0], BEGIN_HR, END_HR) or \
        f"{BEGIN_HR}\nLa revisión con analistas no se hizo; queda como trabajo futuro (sección 19). `make hitl` la analiza cuando existan respuestas.\n{END_HR}"
    L += ["## 17. Revisión humana", "", hr, ""]
    L += sec_limitaciones() + sec_referencias()
    text = "\n".join(L) + "\n"
    for t in targets:
        t.write_text(text)
    model_card_metrics(rc, ev)
    diag_doc(dg, rc)
    print(f"RESULTADOS_FINALES.md: {len(L)} líneas")


if __name__ == "__main__":
    main()
