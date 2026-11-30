"""Diagnóstico post hoc de late fusion en el test final (no elige nada; los veredictos no cambian).

    UAFEG_UNSEAL_TEST_FINAL="diagnóstico post hoc: late fusion" python -m experiments.v2_diag_lf

Compara, entre validación, test de desarrollo y test final, la distribución de cada entrada de late fusion
(vectores de relato, visual y forense), busca NaN, constantes y columnas vacías, y mide cada unimodal (PR-AUC de
Sospechoso, NLL calibrada en validación, acierto por condición) y la contribución de cada uno a la fusión.
Salida: results/v2/diagnostico_late_fusion.json.
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import average_precision_score

from experiments import v2_eval as E
from experiments.v2_data import load_split
from experiments.v2_report import late_fusion, seed_dicts
from experiments.v2_train import FLAT_PARTS, flat
from uafeg.v2.selective import Calibrator, softmax

COLS = {"text": ["hay_relato", "n_afirmaciones/4"] + [f"tipo_{i}" for i in range(8)] + ["p_entail", "p_neutral", "p_contra",
                                                                                      "afirmada", "negada", "indeterminada",
                                                                                      "parte", "severidad", "circunstancia"],
        "visual": ["hay_visual", "n_det/10"] + [f"conf_max_{i}" for i in range(8)] + ["area_media", "res_region", "nitidez_region",
                                                                                     "exposicion_region", "hay_fuente",
                                                                                     "resolucion", "nitidez", "exposicion", "q", "s", "s_obs"],
        "forensic": ["hay_trufor", "trufor_score", "trufor_u", "trufor_area", "trufor_r",
                     "hay_inpaint", "inpaint_score", "inpaint_u", "inpaint_area", "inpaint_r"]}


def main():
    sp = {"val": load_split("validation"), "test": load_split("test", purpose="diagnóstico post hoc de late fusion"),
          "final": load_split("test_final")}
    out = {"tipo": "diagnóstico post hoc (no elige nada; veredictos H1 a H5 sin cambios)", "entradas": {}, "unimodales": {}}
    for part in FLAT_PARTS.values():
        X = {k: flat(v, part) for k, v in sp.items()}
        cols = {}
        for j, name in enumerate(COLS[part]):
            row = {}
            for k, x in X.items():
                v = x[:, j]
                row[k] = {"media": float(v.mean()), "desv": float(v.std()), "min": float(v.min()), "max": float(v.max()),
                          "nan": int(np.isnan(v).sum()), "frac_cero": float((v == 0).mean())}
            # desplazamiento estandarizado respecto de validación
            row["desplazamiento_final_en_desv_val"] = (row["final"]["media"] - row["val"]["media"]) / (row["val"]["desv"] + 1e-9)
            row["desplazamiento_test_en_desv_val"] = (row["test"]["media"] - row["val"]["media"]) / (row["val"]["desv"] + 1e-9)
            cols[name] = row
        out["entradas"][part] = cols
    keys = ("val", "test", "final")
    yv = sp["val"].labels
    mv = yv >= 0
    for name in FLAT_PARTS:
        runs = seed_dicts(name, keys, sp)
        r = runs[0]
        cal = Calibrator("temperature").fit(r["val"][mv], yv[mv])
        res = {"T": float(cal.params[0])}
        for k in keys:
            y = sp[k].labels
            m = y >= 0
            p = cal(r[k])[m]
            res[k] = {"pr_auc_sus": float(average_precision_score(y[m] == E.SUS, p[:, E.SUS])),
                      "nll": float(-np.log(np.clip(p[np.arange(m.sum()), y[m]], 1e-12, 1)).mean()),
                      "acierto": float((p.argmax(1) == y[m]).mean()),
                      "p_max_media": float(p.max(1).mean())}
            conds = sp[k].conditions[m]
            res[k]["acierto_por_condicion"] = {c: float((p.argmax(1)[conds == c] == y[m][conds == c]).mean())
                                               for c in sorted(set(conds), key=lambda c: int(c[1:]))}
        out["unimodales"][name] = res
    # causa: columnas constantes en train (sd = 1e-6 en la estandarización) que toman otros valores fuera de train
    import os
    from experiments.v2_train import train_range
    import json as _json
    from experiments.v2_train import RUNS
    out["fuera_de_rango_train"] = {}
    for name, part in FLAT_PARTS.items():
        lo, hi = train_range(part)
        sd = np.array(_json.loads((RUNS / name / "seed0" / "record.json").read_text())["training"]["standardization"]["sd"])
        cols = {}
        for j, cname in enumerate(COLS[part]):
            row = {"min_train": float(lo[j]), "max_train": float(hi[j]), "sd_train": float(sd[j])}
            for k in keys:
                x = flat(sp[k], part)[:, j]
                row[f"frac_fuera_{k}"] = float(((x < lo[j] - 1e-6) | (x > hi[j] + 1e-6)).mean())
                if sd[j] < 1e-5:  # columna constante en train: valor estandarizado máximo que ve el MLP
                    row[f"z_max_{k}"] = float(np.abs(x - lo[j]).max() / sd[j])
            if any(row[f"frac_fuera_{k}"] > 0 for k in keys) or sd[j] < 1e-5:
                cols[cname] = row
        out["fuera_de_rango_train"][name] = cols
    os.environ["UAFEG_FLAT_CLIP"] = "1"
    from experiments import v2_train
    for name in FLAT_PARTS:
        r = {k: v2_train.apply(name, 0, sp[k]) for k in keys}
        cal = Calibrator("temperature").fit(r["val"][mv], yv[mv])
        res = {"T": float(cal.params[0])}
        for k in keys:
            y = sp[k].labels
            m = y >= 0
            p = cal(r[k])[m]
            res[k] = {"pr_auc_sus": float(average_precision_score(y[m] == E.SUS, p[:, E.SUS])),
                      "nll": float(-np.log(np.clip(p[np.arange(m.sum()), y[m]], 1e-12, 1)).mean()),
                      "acierto": float((p.argmax(1) == y[m]).mean())}
        out.setdefault("unimodales_corregidos", {})[name] = res
    del os.environ["UAFEG_FLAT_CLIP"]
    lf, w = late_fusion(sp, keys)
    out["pesos_late_fusion_validacion"] = w
    z = lf[0]
    for k in keys:
        y = sp[k].labels
        m = y >= 0
        p = softmax(z[k][m])
        out.setdefault("late_fusion_sin_calibrar", {})[k] = {
            "pr_auc_sus": float(average_precision_score(y[m] == E.SUS, p[:, E.SUS])),
            "nll": float(-np.log(np.clip(p[np.arange(m.sum()), y[m]], 1e-12, 1)).mean())}
    E.dump(out, "diagnostico_late_fusion.json")
    top = sorted(((abs(r["desplazamiento_final_en_desv_val"]), part, n) for part, c in out["entradas"].items()
                  for n, r in c.items()), reverse=True)[:10]
    print("mayores desplazamientos:", top)
    print(json.dumps({n: {k: {kk: round(vv, 3) for kk, vv in out["unimodales"][n][k].items() if kk != "acierto_por_condicion"}
                          for k in keys} for n in FLAT_PARTS}, indent=1))
    print("pesos", w, out["late_fusion_sin_calibrar"])


if __name__ == "__main__":
    main()
