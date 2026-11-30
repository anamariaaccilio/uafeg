"""Oracle v2 (ANÁLISIS POST HOC): techo de UAFEG y de late fusion con percepción perfecta, en el test final.

    UAFEG_UNSEAL_TEST_FINAL="diagnóstico post hoc: oracle v2" python -m experiments.v2_oracle

Variantes: relato perfecto (10), imagen y forense perfectos (01), todo perfecto (11). Para cada una se entrena con
packets oráculo de train y validación la misma configuración congelada (semilla 0, sin búsqueda) de UAFEG y de
B1 a B3 (late fusion), y se mide el PR-AUC de Sospechoso en el test final con la misma percepción oráculo.
Salida: results/v2/oraculo_v2.json (la percepción real sale de results/v2/evaluacion_final.json).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_variant(code):
    env = dict(os.environ, UAFEG_V2_ORACLE=code, UAFEG_V2_TAG=f"oraculo_{code}")
    import shutil
    d = os.path.join(ROOT, "results/v2/rondas", f"oraculo_{code}")
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "results/v2/hparam_search_v2.json"), d)
    subprocess.run([sys.executable, "-m", "experiments.v2_train", "train", "--systems", "UAFEG_v2", "B1", "B2", "B3",
                    "--seeds", "0", "--threads", "3"], env=env, check=True, cwd=ROOT)
    code_py = f"""
import json, numpy as np
from sklearn.metrics import average_precision_score
from experiments import v2_eval as E
from experiments.v2_data import load_split
from experiments.v2_report import ensemble, late_fusion, seed_dicts
o=({code[0] == '1'}, {code[1] == '1'})
sp={{"val": load_split("validation", oracle=o), "final": load_split("test_final", oracle=o)}}
y=sp["final"].labels; m=y>=0
res={{}}
z=ensemble(seed_dicts("UAFEG_v2",("val","final"),sp),("val","final"))
pu=E.Prepared("UAFEG_v2",z,sp)
lf,_=late_fusion(sp,("val","final")); pl=E.Prepared("LF_v2",ensemble(lf,("val","final")),sp)
for n,p in (("UAFEG_v2",pu),("LF_v2",pl)):
    res[n]=float(average_precision_score(y[m]==E.SUS,p.p["final"][m][:,E.SUS]))
print("RES", json.dumps(res))
"""
    out = subprocess.run([sys.executable, "-c", code_py], env=env, cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads([l for l in out.stdout.splitlines() if l.startswith("RES")][0][4:])


def main():
    ev = json.load(open(os.path.join(ROOT, "results/v2/evaluacion_final.json")))
    out = {"tipo": "ANÁLISIS POST HOC (oracle v2, semilla 0, configuración congelada)",
           "UAFEG_v2": {"real": ev["sistemas"]["UAFEG_v2"]["evaluada"]["global"]["pr_auc_suspicious"]},
           "LF_v2": {"real": ev["sistemas"]["LF_v2"]["evaluada"]["global"]["pr_auc_suspicious"]},
           "fuente_real": "results/v2/evaluacion_final.json, sistemas.<s>.evaluada.global.pr_auc_suspicious"}
    for code, name in (("10", "relato"), ("01", "imagen_forense"), ("11", "todo")):
        r = run_variant(code)
        for s in ("UAFEG_v2", "LF_v2"):
            out[s][name] = r[s]
        print(code, r, flush=True)
    with open(os.path.join(ROOT, "results/v2/oraculo_v2.json"), "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
