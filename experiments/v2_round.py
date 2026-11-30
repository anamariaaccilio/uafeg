"""Ronda de mejora (solo validación): búsqueda + 5 semillas + PR-AUC de Sospechoso del ensemble en validación.

    UAFEG_V2_PACKETS=<packets> UAFEG_V2_TAG=<ronda> python -m experiments.v2_round [--systems ...]

Escribe results/v2/rondas/<ronda>/ronda.json. El PR-AUC se calcula sobre las probabilidades del ensemble SIN
calibrar (la calibración se ajusta en validación y no debe premiarse a sí misma). No lee ningún test.
"""
from __future__ import annotations

import argparse
import json
import types

import numpy as np
from sklearn.metrics import average_precision_score

from experiments import v2_train as T
from experiments.v2_data import RESULTS, load_split, verify_packets
from experiments.v2_eval import SUS
from experiments.v2_report import ensemble, late_fusion, seed_dicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["UAFEG_v2", "UAFEG_sin_gate", "DS_v2", "B1", "B2", "B3"])
    ap.add_argument("--nota", default="")
    a = ap.parse_args()
    T.cmd_search(types.SimpleNamespace(systems=a.systems, threads=2))
    T.cmd_train(types.SimpleNamespace(systems=a.systems, seeds=list(T.SEEDS), force=True, threads=2))
    splits = {"val": load_split("validation")}
    y = splits["val"].labels
    m = y >= 0
    out = {"nota": a.nota, "inputs": verify_packets(), "pr_auc_sus_validacion": {}, "nll_validacion": {}}
    def score(name, z):
        p = np.exp(z["val"][m]); p /= p.sum(1, keepdims=True)
        out["pr_auc_sus_validacion"][name] = float(average_precision_score(y[m] == SUS, p[:, SUS]))
        out["nll_validacion"][name] = float(-np.log(p[np.arange(m.sum()), y[m]] + 1e-12).mean())
    for s in a.systems:
        if s not in T.FLAT_PARTS:
            score(s, ensemble(seed_dicts(s, ("val",), splits), ("val",)))
    if all(p in a.systems for p in T.FLAT_PARTS):
        lf, _ = late_fusion(splits, ("val",))
        score("LF_v2", ensemble(lf, ("val",)))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"ronda_{'_'.join(a.systems)}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out["pr_auc_sus_validacion"], indent=1))


if __name__ == "__main__":
    main()
