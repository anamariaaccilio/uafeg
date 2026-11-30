"""Fases E y F: reporte v2.

    python -m experiments.v2_report dev      # validación + test de DESARROLLO (v3); no toca el test final
    UAFEG_UNSEAL_TEST_FINAL="Fase F ..." python -m experiments.v2_report final   # UNA vez, con todo congelado

Sistemas: UAFEG-v2, UAFEG sin gate v2, late fusion v2, DeepSets v2 y ablaciones (ensemble de 5 semillas).
Late fusion v2 = B1 (relato) + B2 (visual y fuente) + B3 (TruFor e inpainting): cada uno calibrado con temperatura en
validación; log p combinado con pesos de una rejilla 0..1 (paso 0.25) elegidos por NLL de validación, por semilla.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from experiments import v2_eval as E
from experiments.v2_data import RESULTS, load_split, verify_packets
from experiments.v2_train import FLAT_PARTS, UAFEG_SYSTEMS, apply
from uafeg.v2.selective import Calibrator, softmax

MAIN = ("UAFEG_v2", "LF_v2", "UAFEG_sin_gate", "DS_v2")
ABLATIONS = tuple(s for s in UAFEG_SYSTEMS if s.startswith("A_"))
SYSTEMS_EVAL = [s for s in UAFEG_SYSTEMS if s != "UAFEG_v2_gb"] + ["DS_v2"]
if os.environ.get("UAFEG_V2_SYSTEMS"):  # modo rápido: solo los sistemas principales
    SYSTEMS_EVAL = os.environ["UAFEG_V2_SYSTEMS"].split(",")
NAMES = {"A_cabeza_lineal": "cabeza lineal", "UAFEG_v2": "UAFEG", "LF_v2": "late fusion", "UAFEG_sin_gate": "UAFEG sin gate", "DS_v2": "DeepSets",
         "A_gate_fijo": "gate fijo (v1)", "A_sin_monotonia": "gate sin monotonía", "A_sin_forense_v2": "sin forense v2",
         "A_sin_grafo": "sin rasgos del grafo", "A_sin_residual": "sin agregación residual"}
N_BOOT = int(os.environ.get("UAFEG_NBOOT", 2000))


def seed_dicts(system, keys, splits):
    runs = E.seed_logits(system)
    for s, r in enumerate(runs):
        for k in keys:
            if k not in r:
                r[k] = apply(system, s, splits[k])
    return runs


def ensemble(runs, keys):
    return {k: np.log(np.mean([softmax(r[k]) for r in runs], 0) + 1e-12) for k in keys}


def late_fusion(splits, keys):
    yv = splits["val"].labels
    mv = yv >= 0
    parts = {p: seed_dicts(p, keys, splits) for p in FLAT_PARTS}
    grid = np.linspace(0, 1, 5)
    out, weights = [], []
    for s in range(min(len(v) for v in parts.values())):
        cal = {}
        for p, runs in parts.items():
            c = Calibrator("temperature").fit(runs[s]["val"][mv], yv[mv])
            cal[p] = {k: np.log(c(runs[s][k]) + 1e-12) for k in keys}
        names = list(cal)
        best, bw = np.inf, None
        for ws in np.array(np.meshgrid(*[grid] * 3)).T.reshape(-1, 3):
            if ws.sum() == 0:
                continue
            z = sum(w * cal[n]["val"][mv] for w, n in zip(ws, names))
            v = -np.log(softmax(z)[np.arange(mv.sum()), yv[mv]] + 1e-12).mean()
            if v < best:
                best, bw = v, ws
        weights.append(dict(zip(names, bw.tolist())))
        out.append({k: sum(w * cal[n][k] for w, n in zip(bw, names)) for k in keys})
    return out, weights


def forensic_scores(split):
    t = np.array([g.x[g.trufor_idx, 0] if g.trufor_idx is not None else np.nan for g in split.graphs])
    i = np.array([g.x[g.inpaint_idx, 0] if g.inpaint_idx is not None else np.nan for g in split.graphs])
    return t, i


def deletion_test(system, splits, k, prep, seeds=None, rng_seed=0):
    """Fidelidad: quitar la observación visual con mayor g (gate aprendido) frente a quitar una al azar."""
    from experiments.v2_train import load_uafeg, predict_enc, tens
    split = splits[k]
    T = tens(split.enc)
    idx = np.flatnonzero(T["vis_mask"].sum(1).numpy() >= 2)
    if len(idx) == 0:
        return {"n": 0}
    rng = np.random.default_rng(rng_seed)
    from experiments.v2_train import RUNS
    seeds = seeds or len(list((RUNS / system).glob("seed*/model.pt")))
    models = [load_uafeg(system, s, T["resid"].shape[1]) for s in range(seeds)]
    sub = {kk: v[idx] for kk, v in T.items()}

    def probs(b):
        z = np.log(np.mean([softmax(predict_enc(m, b)) for m in models], 0) + 1e-12)
        return prep.cal(z)

    import torch
    base = probs(sub)
    with torch.no_grad():
        g = np.mean([m[0].gates(1, sub["vis_in"]).numpy() for m in models], 0) * sub["vis_mask"].numpy()
    top = g.argmax(1)
    valid = sub["vis_mask"].numpy()
    rand = np.array([rng.choice(np.flatnonzero(v)) for v in valid])

    from uafeg.v2.encode import encode, stack
    from uafeg.v2.graph import VISUAL, remove_node

    def drop(which):
        enc = []
        for row, j in zip(idx, which):
            g = split.graphs[row]
            vis_nodes = np.flatnonzero(g.kind == VISUAL)[:10]
            enc.append(encode(remove_node(g, int(vis_nodes[j]))))
        return probs({kk: torch.tensor(v) for kk, v in stack(enc).items()})

    pt, pr = drop(top), drop(rand)
    return {"n": int(len(idx)), "cambio_decision_top_g": float((pt.argmax(1) != base.argmax(1)).mean()),
            "cambio_decision_azar": float((pr.argmax(1) != base.argmax(1)).mean()),
            "delta_p_sus_top_g": float(np.abs(pt[:, E.SUS] - base[:, E.SUS]).mean()),
            "delta_p_sus_azar": float(np.abs(pr[:, E.SUS] - base[:, E.SUS]).mean()),
            "nota": "la observación se quita del grafo y el caso se vuelve a codificar (rama con gate, rasgos sin gate y del grafo)"}


def boot_metrics(prep, split, k):
    y = split.labels
    m = y >= 0
    p, U = prep.p[k][m], prep.U[k][m]
    pred, _ = prep.decisions(k, prep.tau_v1)
    pred = pred[m]
    yy = y[m]
    keys = ("pr_auc_suspicious", "macro_f1", "brier", "nll", "ece", "aurc")
    point, reps = E.bootstrap(split.groups[m], lambda i: np.array([E.core_metrics(p[i], yy[i], pred[i], U[i])[q]
                                                                    for q in keys]), n=N_BOOT)
    return {q: {"valor": float(point[j]), "ic95": E.ci(reps[:, j])} for j, q in enumerate(keys)}


def hypotheses(P, splits, k):
    """H1–H5 sobre el test final (preregistro en docs/hipotesis_finales.md)."""
    from sklearn.metrics import average_precision_score
    sp = splits[k]
    y, conds, groups = sp.labels, sp.conditions, sp.groups
    U_, L_ = P["UAFEG_v2"], P["LF_v2"]
    lab = y >= 0
    out = {}
    # H1
    def prauc(prep):
        return lambda i: average_precision_score(y[i] == E.SUS, prep.p[k][i][:, E.SUS]) if (y[i] == E.SUS).any() else np.nan
    idx = np.flatnonzero(lab)
    d, reps = E.bootstrap(groups[idx], lambda i: prauc(U_)(idx[i]) - prauc(L_)(idx[i]), n=N_BOOT)
    out["H1"] = {"diferencia": float(d), "ic95": E.ci(reps), "p_no_inferioridad": float(np.mean(reps <= -0.01)),
                 "p_superioridad": float(np.mean(reps <= 0)), "margen": 0.01}
    # H2
    legit = np.isin(conds, E.LEGIT)
    def fpr(prep):
        return lambda i: float(((prep.p[k][i][:, E.SUS] >= prep.thr_sus) & legit[i]).sum() / max(1, legit[i].sum()))
    d, reps = E.bootstrap(groups, lambda i: fpr(L_)(i) - fpr(U_)(i), n=N_BOOT)
    out["H2"] = {"diferencia_fpr_lf_menos_uafeg": float(d), "ic95": E.ci(reps), "p": float(np.mean(reps <= 0)),
                 "fpr_uafeg": fpr(U_)(np.arange(len(y))), "fpr_lf": fpr(L_)(np.arange(len(y))),
                 "recall_objetivo_val": L_.recall_val, "umbral_uafeg": U_.thr_sus, "umbral_lf": L_.thr_sus}
    # H3
    mo = (conds == "C10") | lab
    io = np.flatnonzero(mo)
    def au(prep):
        return lambda i: roc_auc_score(conds[i] == "C10", prep.U[k][i]) if 0 < (conds[i] == "C10").sum() < len(i) else np.nan
    d, reps = E.bootstrap(groups[io], lambda i: au(U_)(io[i]) - au(L_)(io[i]), n=N_BOOT)
    out["H3"] = {"diferencia_auroc": float(d), "ic95": E.ci(reps), "p": float(np.mean(reps <= 0)),
                 "auroc_uafeg": au(U_)(io), "auroc_lf": au(L_)(io)}
    # H4
    wrong = U_.p[k].argmax(1) != y
    def risk_cov(i):
        i = i[lab[i]]
        acc = U_.U[k][i] <= U_.tau_ltt if U_.tau_ltt is not None else np.zeros(len(i), bool)
        n = acc.sum()
        risk = wrong[i][acc].mean() if n else 0.0
        tol = 1.645 * np.sqrt(0.1 * 0.9 / max(n, 1))
        return np.array([risk, acc.mean(), risk - (0.10 + tol)])
    pt, reps = E.bootstrap(groups, lambda i: risk_cov(i), n=N_BOOT)
    pa, pb = float(np.mean(reps[:, 2] > 0)), float(np.mean(reps[:, 1] < 0.75))
    out["H4"] = {"tau_ltt": U_.tau_ltt, "riesgo_aceptados": float(pt[0]), "cobertura": float(pt[1]),
                 "tolerancia": float(pt[0] - pt[2] - 0.10),
                 "ic95_riesgo": E.ci(reps[:, 0]), "ic95_cobertura": E.ci(reps[:, 1]),
                 "cumple_riesgo": bool(pt[2] <= 0), "cumple_cobertura": bool(pt[1] >= 0.75), "p": max(pa, pb),
                 "p_riesgo": pa, "p_cobertura": pb}
    # H5
    tv, iv = forensic_scores(splits["val"])
    tf, if_ = forensic_scores(sp)
    rank = lambda ref, x: np.searchsorted(np.sort(ref[~np.isnan(ref)]), x, side="right") / (~np.isnan(ref)).sum()  # noqa: E731
    comb = (rank(tv, tf) + rank(iv, if_)) / 2
    m5 = np.isin(conds, ("C0", "C4")) & ~np.isnan(tf) & ~np.isnan(if_)
    i5 = np.flatnonzero(m5)
    def au5(score):
        return lambda i: roc_auc_score(conds[i] == "C4", score[i]) if 0 < (conds[i] == "C4").sum() < len(i) else np.nan
    d, reps = E.bootstrap(groups[i5], lambda i: au5(comb)(i5[i]) - au5(tf)(i5[i]), n=N_BOOT)
    out["H5"] = {"diferencia_auroc_C4": float(d), "ic95": E.ci(reps), "p": float(np.mean(reps <= 0)),
                 "auroc_combinado": au5(comb)(i5), "auroc_trufor": au5(tf)(i5), "auroc_inpainting_solo": au5(if_)(i5),
                 "n_C4": int((conds[i5] == "C4").sum()), "n_C0": int((conds[i5] == "C0").sum())}
    # Holm
    from src.evaluation.statistics import holm_correction
    order = ["H1", "H2", "H3", "H4", "H5"]
    raw = [out["H1"]["p_no_inferioridad"], out["H2"]["p"], out["H3"]["p"], out["H4"]["p"], out["H5"]["p"]]
    adj = holm_correction(raw)
    for h, r, a in zip(order, raw, adj):
        out[h]["p_bruto"], out[h]["p_holm"] = float(r), float(a)
    out["H1"]["veredicto_no_inferioridad"] = "aceptada" if out["H1"]["p_holm"] <= 0.05 else "rechazada"
    out["H1"]["veredicto_superioridad"] = ("aceptada" if out["H1"]["veredicto_no_inferioridad"] == "aceptada"
                                           and out["H1"]["p_superioridad"] <= 0.05 else
                                           "rechazada" if out["H1"]["veredicto_no_inferioridad"] == "aceptada"
                                           else "no se prueba (secuencia fija)")
    for h in order[1:]:
        ok = out[h]["p_holm"] <= 0.05
        if h == "H4":
            ok = ok and out[h]["cumple_riesgo"] and out[h]["cumple_cobertura"]
        out[h]["veredicto"] = "aceptada" if ok else "rechazada"
    out["H1"]["veredicto"] = out["H1"]["veredicto_no_inferioridad"]
    return out


def run(mode):
    t0 = time.time()
    inputs = verify_packets()
    keys = ("val", "test") + (("final",) if mode == "final" else ())
    splits = {"val": load_split("validation"),
              "test": load_split("test", purpose=f"v2_report {mode}: test de desarrollo")}
    if mode == "final":
        splits["final"] = load_split("test_final")
    systems = SYSTEMS_EVAL
    logits = {s: ensemble(seed_dicts(s, keys, splits), keys) for s in systems}
    lf_runs, lf_w = late_fusion(splits, keys)
    logits["LF_v2"] = ensemble(lf_runs, keys)
    P = {"LF_v2": E.Prepared("LF_v2", logits["LF_v2"], splits)}
    for s in systems:
        P[s] = E.Prepared(s, logits[s], splits, recall_target=P["LF_v2"].recall_val)
    ev = "final" if mode == "final" else "test"
    res = {"modo": mode, "particion_evaluada": "test final externo" if mode == "final" else "test de desarrollo (v3)",
           "inputs": inputs, "pesos_late_fusion": lf_w, "sistemas": {}}
    for s, prep in P.items():
        r = {"nombre": NAMES.get(s, s), "calibracion": prep.cal.method, "calibracion_nll_cv": prep.cal_scores,
             "tau_ltt": prep.tau_ltt, "tau_v1": prep.tau_v1, "umbral_sus_igual_recall": prep.thr_sus,
             "validacion": E.evaluate_split(prep, splits["val"], "val"),
             "evaluada": E.evaluate_split(prep, splits[ev], ev)}
        if s in MAIN:
            r["ic95"] = boot_metrics(prep, splits[ev], ev)
        res["sistemas"][s] = r
        print(s, json.dumps(r["evaluada"]["global"]), flush=True)
    res["fidelidad"] = deletion_test("UAFEG_v2", splits, ev, P["UAFEG_v2"])
    tv, iv = forensic_scores(splits["val"])
    cv = splits["val"].conditions
    res["forense_validacion"] = {c: {"trufor": float(roc_auc_score(np.r_[np.zeros((cv == "C0").sum()), np.ones((cv == c).sum())],
                                                                   np.r_[tv[cv == "C0"], tv[cv == c]])),
                                     "inpainting_v2": float(roc_auc_score(np.r_[np.zeros((cv == "C0").sum()), np.ones((cv == c).sum())],
                                                                          np.r_[iv[cv == "C0"], iv[cv == c]]))}
                                 for c in ("C3", "C4", "C5")}
    if mode == "final":
        res["hipotesis"] = hypotheses(P, splits, "final")
    res["segundos"] = round(time.time() - t0, 1)
    E.dump(res, "evaluacion_final.json" if mode == "final" else "evaluacion_desarrollo.json")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["dev", "final"])
    run(ap.parse_args().mode)
