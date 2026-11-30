"""Resultados completos en el test final y en el test de desarrollo (ANÁLISIS POST HOC; los veredictos de H1 a H5 son
los preregistrados en results/v2/evaluacion_final.json y no cambian).

    UAFEG_UNSEAL_TEST_FINAL="diagnóstico post hoc: resultados completos" python -m experiments.v2_completo

Sistemas: UAFEG, UAFEG sin gate, DeepSets, late fusion (original y con la corrección de rango del diagnóstico),
unimodales (solo relato, solo imagen, solo forense) y reglas fijas B0. Para cada uno: métricas por semilla (media y
desviación), ensemble de semillas con IC 95 % (bootstrap agrupado, 1 000 réplicas), tasa de falsas acusaciones en
legítimos y cobertura de la abstención Learn then Test, acierto y ΔM por condición, costo, curvas riesgo-cobertura y
AUROC de U para C10. También: fidelidad (deletion test) y forense de inpainting solo frente a combinado, por condición.
Salida: results/v2/resultados_completos.json.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from experiments import v2_eval as E
from experiments.v2_data import _read, load_split
from experiments.v2_report import deletion_test, ensemble, forensic_scores, late_fusion, seed_dicts
from src.evaluation.metrics import CLASS_ORDER

N_BOOT = int(os.environ.get("UAFEG_NBOOT", 1000))
KEYS = ("val", "test", "final")
NAMES = {"UAFEG_v2": "UAFEG", "UAFEG_sin_gate": "UAFEG sin gate", "DS_v2": "DeepSets", "LF_v2": "late fusion",
         "LF_v2_corregida": "late fusion (corrección de rango, post hoc)", "B1": "solo relato", "B2": "solo imagen",
         "B3": "solo forense", "B0": "reglas fijas"}


def b0_logits(splits):
    """Reglas B0 (src.fusion.rules) sobre los packets v2; P(y | regla) estimada en validación con Laplace."""
    from types import SimpleNamespace
    from src.fusion.features import build_feature_vector
    from src.fusion.rules import evaluate
    names = {"val": "validation", "test": "test", "final": "test_final"}
    ids = {}
    for k, split in names.items():
        out = []
        for p in _read(split):
            nr = None
            if p.narrative is not None:
                top = max(p.narrative.raw_scores, key=p.narrative.raw_scores.get)
                nr = SimpleNamespace(top_damage=top, top_confidence=p.narrative.raw_scores[top],
                                     normalized_scores=p.narrative.normalized_scores)
            fv = build_feature_vector(nr, p.visual, p.image_quality, visual_model_available=p.visual is not None)
            out.append(evaluate(fv).rule_id)
        ids[k] = np.array(out)
    yv = splits["val"].labels
    mv = yv >= 0
    counts = {}
    for rid, y in zip(ids["val"][mv], yv[mv]):
        counts.setdefault(rid, np.ones(3))[y] += 1
    prior = np.bincount(yv[mv], minlength=3) + 1.0
    table = {k: v / v.sum() for k, v in counts.items()}
    return {k: np.log(np.stack([table.get(r, prior / prior.sum()) for r in ids[k]])) for k in KEYS}


def per_seed(name, runs, splits, recall):
    rows = []
    for r in runs:
        p = E.Prepared(name, {k: r[k] for k in KEYS}, splits, recall_target=recall)
        ev = E.evaluate_split(p, splits["final"], "final")
        rows.append({**ev["global"], "falsas_acusaciones": ev["falsas_acusaciones_legitimos"],
                     "cobertura_ltt": ev["abstencion_ltt"]["cobertura"]})
    keys = rows[0].keys()
    return {"n_semillas": len(rows), "media": {k: float(np.mean([r[k] for r in rows])) for k in keys},
            "desv": {k: float(np.std([r[k] for r in rows])) for k in keys}}


def boot(prep, split, k):
    y, conds, groups = split.labels, split.conditions, split.groups
    m = y >= 0
    legit = np.isin(conds, E.LEGIT)
    pred, _ = prep.decisions(k, prep.tau_v1)
    wrong = prep.p[k].argmax(1) != y

    def fn(i):
        im = i[m[i]]
        g = E.core_metrics(prep.p[k][im], y[im], pred[im], prep.U[k][im])
        il = i[legit[i]]
        fpr = float((prep.p[k][il][:, E.SUS] >= prep.thr_sus).mean()) if len(il) else 0.0
        cov = float((prep.U[k][im] <= prep.tau_ltt).mean()) if prep.tau_ltt is not None else 0.0
        return np.array([g["pr_auc_suspicious"], g["macro_f1"], g["brier"], g["nll"], g["ece"], g["aurc"], fpr, cov])
    pt, reps = E.bootstrap(groups, fn, n=N_BOOT)
    names = ("pr_auc_suspicious", "macro_f1", "brier", "nll", "ece", "aurc", "falsas_acusaciones", "cobertura_ltt")
    return {n: {"valor": float(pt[j]), "ic95": E.ci(reps[:, j])} for j, n in enumerate(names)}


def main():
    t0 = time.time()
    sp = {"val": load_split("validation"), "test": load_split("test", purpose="post hoc: resultados completos y desarrollo"),
          "final": load_split("test_final")}
    runs = {s: seed_dicts(s, KEYS, sp) for s in ("UAFEG_v2", "UAFEG_sin_gate", "DS_v2", "B1", "B2", "B3")}
    lf, _ = late_fusion(sp, KEYS)
    os.environ["UAFEG_FLAT_CLIP"] = "1"
    from experiments import v2_train
    clipped = {}
    for s in ("B1", "B2", "B3"):
        clipped[s] = [{k: v2_train.apply(s, seed, sp[k]) for k in KEYS} for seed in E.seed_list(s)]
    import experiments.v2_report as R
    orig = R.seed_dicts
    R.seed_dicts = lambda name, keys, splits: clipped[name]
    lf_c, _ = late_fusion(sp, KEYS)
    R.seed_dicts = orig
    del os.environ["UAFEG_FLAT_CLIP"]
    allruns = {**runs, "LF_v2": lf, "LF_v2_corregida": lf_c, "B0": [b0_logits(sp)]}
    lf_prep = E.Prepared("LF_v2", ensemble(lf, KEYS), sp)
    recall = lf_prep.recall_val
    out = {"tipo": "ANÁLISIS POST HOC en el test final (abierto una vez en la Fase F); veredictos preregistrados sin cambios",
           "recall_objetivo_val": recall, "sistemas": {}}
    preps = {}
    for s, rr in allruns.items():
        prep = lf_prep if s == "LF_v2" else E.Prepared(s, ensemble(rr, KEYS), sp, recall_target=recall)
        preps[s] = prep
        res = {"nombre": NAMES[s], "calibracion": prep.cal.method, "tau_ltt": prep.tau_ltt,
               "por_semilla": per_seed(s, rr, sp, recall),
               "ensemble_final": E.evaluate_split(prep, sp["final"], "final"),
               "ensemble_desarrollo": E.evaluate_split(prep, sp["test"], "test"),
               "ic95_final": boot(prep, sp["final"], "final")}
        out["sistemas"][s] = res
        print(s, round(res["ic95_final"]["pr_auc_suspicious"]["valor"], 4), flush=True)
    out["fidelidad_final"] = deletion_test("UAFEG_v2", sp, "final", preps["UAFEG_v2"])
    tv, iv = forensic_scores(sp["val"])
    tf, if_ = forensic_scores(sp["final"])
    rank = lambda ref, x: np.searchsorted(np.sort(ref), x, side="right") / len(ref)  # noqa: E731
    comb = (rank(tv, tf) + rank(iv, if_)) / 2
    conds = sp["final"].conditions
    fx = {}
    for c in ("C3", "C4", "C5", "C10"):
        m = np.isin(conds, ("C0", c))
        y = conds[m] == c
        fx[c] = {"trufor": float(roc_auc_score(y, tf[m])), "inpainting_v2": float(roc_auc_score(y, if_[m])),
                 "combinado": float(roc_auc_score(y, comb[m])), "n": int(y.sum())}
    out["forense_por_condicion_final"] = fx
    out["segundos"] = round(time.time() - t0, 1)
    E.dump(out, "resultados_completos.json")


if __name__ == "__main__":
    main()
