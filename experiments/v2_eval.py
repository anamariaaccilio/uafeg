"""Fase E: métricas v2 para todos los sistemas (validación, test de desarrollo y, en la Fase F, test final).

Protocolo por sistema (todo ajustado en VALIDACIÓN):
  1. ensemble de 5 semillas (media de probabilidades);
  2. calibración elegida por NLL de validación cruzada agrupada (temperatura, por clase o Dirichlet);
  3. U = entropía de la predicción calibrada;
  4. abstención: (a) Learn then Test con α_riesgo = 0.10, δ = 0.10 (H4); (b) umbral τU de la v1 (cobertura 0.80);
  5. umbral de Suspicious a igual recall (H2): el recall de Suspicious de late fusion v2 en validación.
Métricas: PR-AUC Suspicious, Macro-F1, Brier, NLL, ECE, AURC; por condición; costo operativo; abstención;
AUROC de U para C10; IC 95 % por bootstrap agrupado por imagen fuente.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from experiments.v2_data import ART, RESULTS
from src.evaluation.metrics import CLASS_ORDER
from uafeg.v2.selective import choose_calibrator, coverage_risk, entropy, ltt_threshold, softmax

SUS, SUP, INS = (CLASS_ORDER.index(c) for c in ("SUSPICIOUS", "SUPPORTED", "INSUFFICIENT"))
RUNS = ART / "runs"
ALPHA_RISK, DELTA = 0.10, 0.10
LEGIT = ("C0", "C8")
SUSPICIOUS_CONDS = ("C1", "C2", "C3", "C4", "C5")
# Matriz de costos declarada (unidades relativas): falsa acusación a un legítimo, fraude no detectado, derivación a humano.
COSTS = {"falsa_acusacion": 5.0, "fraude_no_detectado": 10.0, "derivacion": 1.0, "otro_error": 2.0}
COST_GRID = [{"falsa_acusacion": fa, "fraude_no_detectado": fn, "derivacion": d, "otro_error": 2.0}
             for fa in (2.0, 5.0, 10.0) for fn in (5.0, 10.0, 20.0) for d in (0.5, 1.0, 2.0)]


def seed_list(system):
    """Semillas usadas. UAFEG_V2_SEEDS="0" reproduce el resultado preregistrado (1 semilla); por defecto, todas."""
    import os
    want = os.environ.get("UAFEG_V2_SEEDS")
    seeds = sorted(int(p.parent.name[4:]) for p in (RUNS / system).glob("seed*/logits.npz"))
    return [s for s in seeds if want is None or str(s) in want.split(",")]


def seed_logits(system):
    return [dict(np.load(RUNS / system / f"seed{s}" / "logits.npz")) for s in seed_list(system)]


def ensemble_logits(system, keys=("val", "test"), extra: dict | None = None):
    runs = seed_logits(system)
    if extra:
        for r, e in zip(runs, extra):
            r.update(e)
    out = {}
    for k in keys:
        if all(k in r for r in runs):
            out[k] = np.log(np.mean([softmax(r[k]) for r in runs], 0) + 1e-12)
    return out, len(runs)


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def aurc(U, wrong):
    order = np.argsort(U)
    w = np.asarray(wrong, float)[order]
    return float(np.mean(np.cumsum(w) / np.arange(1, len(w) + 1)))


def core_metrics(p, y, pred, U):
    eye = np.eye(3)
    return {"pr_auc_suspicious": float(average_precision_score(y == SUS, p[:, SUS])),
            "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1, 2])),
            "brier": float(np.mean(np.sum((p - eye[y]) ** 2, 1))),
            "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()),
            "ece": ece(p, y), "aurc": aurc(U, p.argmax(1) != y)}


class Prepared:
    """Probabilidades calibradas, U, umbrales y decisiones de un sistema en cada partición disponible."""

    def __init__(self, name, logits: dict, splits: dict, recall_target: float | None = None):
        self.name = name
        yv, gv = splits["val"].labels, splits["val"].groups
        mv = yv >= 0
        self.cal, self.cal_scores = choose_calibrator(logits["val"][mv], yv[mv], gv[mv])
        self.p = {k: self.cal(z) for k, z in logits.items()}
        self.U = {k: entropy(p) for k, p in self.p.items()}
        pv, Uv = self.p["val"][mv], self.U["val"][mv]
        wrong_v = pv.argmax(1) != yv[mv]
        self.tau_ltt, self.ltt_trace = ltt_threshold(Uv, wrong_v, ALPHA_RISK, DELTA)
        self.tau_v1 = float(np.quantile(Uv, 0.80))
        # umbral de Suspicious: si se da un recall objetivo (el de late fusion en validación), se iguala
        s = pv[:, SUS]
        pos = yv[mv] == SUS
        own_recall = float((pv.argmax(1)[pos] == SUS).mean())
        self.recall_val = own_recall
        target = own_recall if recall_target is None else recall_target
        self.thr_sus = float(np.quantile(s[pos], 1 - target)) if pos.any() else 0.5
        self.recall_target = target

    def decisions(self, k, tau=None):
        p, U = self.p[k], self.U[k]
        tau = self.tau_ltt if tau is None else tau
        abst = U > tau if tau is not None else np.ones(len(U), bool)
        return np.where(abst, INS, p.argmax(1)), abst


def evaluate_split(prep: Prepared, split, k):
    y = split.labels
    m = y >= 0
    p, U = prep.p[k], prep.U[k]
    pred, abst = prep.decisions(k, prep.tau_v1)
    out = {"global": core_metrics(p[m], y[m], pred[m], U[m])}
    conds = split.conditions
    acc0 = None
    per = {}
    for c in [f"C{i}" for i in range(11)]:
        mc = conds == c
        if not mc.any():
            continue
        row = {"n": int(mc.sum())}
        if c != "C10":
            row["acierto"] = float((p[mc].argmax(1) == y[mc]).mean())
            if c in SUSPICIOUS_CONDS:
                ml = np.isin(conds, LEGIT) | mc
                row["pr_auc_vs_legitimos"] = float(average_precision_score(y[ml] == SUS, p[ml][:, SUS]))
        per[c] = row
    acc0 = per.get("C0", {}).get("acierto")
    for c, row in per.items():
        if "acierto" in row and acc0 is not None:
            row["delta_M_vs_C0"] = row["acierto"] - acc0
    out["por_condicion"] = per
    # costo operativo: tasa de falsas acusaciones en legítimos al umbral de igual recall
    legit = np.isin(conds, LEGIT)
    flagged = p[:, SUS] >= prep.thr_sus
    out["falsas_acusaciones_legitimos"] = float(flagged[legit].mean())
    out["recall_sus_umbral_igual_recall"] = float(flagged[y == SUS].mean())
    out["costo_esperado"] = expected_cost(prep, k, y, conds, COSTS)
    out["costo_sensibilidad"] = [{"costos": c, "costo": expected_cost(prep, k, y, conds, c)} for c in COST_GRID]
    # abstención
    wrong = p.argmax(1) != y
    for name, tau in (("ltt", prep.tau_ltt), ("tau_v1", prep.tau_v1)):
        cov, risk, _ = coverage_risk(U[m], wrong[m], tau)
        out[f"abstencion_{name}"] = {"tau": tau, "cobertura": cov, "riesgo_aceptados": risk}
    covs = np.linspace(0.1, 1, 19)
    order = np.argsort(U[m])
    w = wrong[m][order]
    out["curva_riesgo_cobertura"] = [{"cobertura": float(c), "riesgo": float(w[: max(1, int(c * len(w)))].mean())}
                                     for c in covs]
    # OOD
    if (conds == "C10").any():
        mo = (conds == "C10") | m
        out["auroc_U_C10"] = float(roc_auc_score(conds[mo] == "C10", U[mo]))
    return out


def expected_cost(prep, k, y, conds, costs):
    """Por reclamo: Suspicious decidido sobre legítimo = falsa acusación; Suspicious real no marcado ni derivado =
    fraude no detectado; abstención = derivación; otro error = otro_error. Decisión: abstención LTT y umbral de
    Suspicious de igual recall."""
    p = prep.p[k]
    m = y >= 0
    pred, abst = prep.decisions(k)
    flag = (p[:, SUS] >= prep.thr_sus) & ~abst
    pred = np.where(abst, -1, np.where(flag, SUS, np.where(p[:, SUP] >= p[:, INS], SUP, INS)))
    c = np.zeros(len(y))
    c[abst] = costs["derivacion"]
    c[(pred == SUS) & np.isin(conds, LEGIT)] = costs["falsa_acusacion"]
    c[(y == SUS) & (pred != SUS) & ~abst] = costs["fraude_no_detectado"]
    other = ~abst & (pred != y) & (c == 0)
    c[other] = costs["otro_error"]
    return float(c[m].mean())


def bootstrap(groups, fn, n=2000, seed=42):
    """fn(idx) -> float o array; devuelve el punto y las réplicas (remuestreo de imágenes fuente completas)."""
    g = np.asarray(groups)
    uniq = np.unique(g)
    idx_of = {u: np.flatnonzero(g == u) for u in uniq}
    rng = np.random.default_rng(seed)
    point = fn(np.arange(len(g)))
    reps = []
    for _ in range(n):
        s = rng.choice(uniq, size=len(uniq), replace=True)
        reps.append(fn(np.concatenate([idx_of[u] for u in s])))
    return point, np.asarray(reps)


def ci(reps):
    return [float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))]


def dump(obj, name):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float) + "\n")
