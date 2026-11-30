"""congela UAFEG en configs/uafeg_congelado.yaml (solo validación; no lee ningún test).

    python -m experiments.congelar

Guarda: hashes de packets, especialistas y modelos de las 5 semillas; calibrador elegido y sus parámetros;
umbral de abstención Learn then Test; umbral de Suspicious a igual recall que late fusion en validación.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from experiments import metricas as E
from experiments.datos import REPO_B, load_split, packets_dir, verify_packets
from experiments.evaluacion import ensemble, late_fusion, seed_dicts
from uafeg.benchmark import canonical_repository

OUT = REPO_B / "configs/uafeg_congelado.yaml"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    A = canonical_repository()
    splits = {"val": load_split("validation")}
    lf, w = late_fusion(splits, ("val",))
    P_lf = E.Prepared("LF_v2", ensemble(lf, ("val",)), splits)
    P = E.Prepared("UAFEG_v2", ensemble(seed_dicts("UAFEG_v2", ("val",), splits), ("val",)), splits,
                   recall_target=P_lf.recall_val)
    from experiments.datos import ART
    runs = sorted((ART / "runs/UAFEG_v2").glob("seed*/model.pt"))
    man = json.loads((packets_dir() / "packets_manifest.json").read_text())
    vis_dir = A / man["visual_dir"]
    nli = man.get("narrative")
    def files(p):
        return {f.name: sha(f) for f in sorted(p.parent.iterdir()) if f.suffix in (".pt", ".joblib")}
    cfg = {
        "sistema": "UAFEG",
        "sistema_id": "UAFEG_v2",
        "runs_dir": str((ART / "runs").relative_to(REPO_B)),
        "cabeza": "gradient boosting sobre [rama con gate aprendido, rasgos sin gate, rasgos del grafo]",
        "descripcion": "gate aprendido monótono por tipo de especialista + agregación residual + rasgos del grafo; "
                       "ensemble de 5 semillas; calibración y umbrales en validación",
        "packets": {"dir": str(packets_dir().relative_to(A)), "manifest_sha256": verify_packets()["packets_manifest_sha256"]},
        "especialistas": {
            "visual_pesos": str((vis_dir / "best.pt").relative_to(A)),
            "visual_pesos_sha256": sha(vis_dir / "best.pt") if (vis_dir / "best.pt").exists() else None,
            "inpainting_modelo": "artifacts/specialists_v2/forensic_inpaint/model.joblib",
            "inpainting_sha256": sha(A / "artifacts/specialists_v2/forensic_inpaint/model.joblib"),
            "narrativo": nli,
            "confiabilidad": str((packets_dir() / "reliability_v2.json").relative_to(A)),
            "confiabilidad_sha256": sha(packets_dir() / "reliability_v2.json")},
        "modelos": [{"semilla": int(p.parent.name[4:]), "ruta": str(p.relative_to(REPO_B)), "sha256": files(p),
                     "config": json.loads((p.parent / "record.json").read_text())["config"]} for p in runs],
        "calibracion": {"metodo": P.cal.method, "parametros": [float(x) for x in P.cal.params],
                        "nll_cv_validacion": P.cal_scores},
        # nombre de clave del archivo registrado en results/final/preregistro.json (no se cambia)
        "abstencion": {"metodo": "Learn then Test, secuencia fija, cola binomial", "alpha_riesgo": E.ALPHA_RISK,
                       "delta": E.DELTA, "tau_U": P.tau_ltt, "tau_U_v1_cobertura_080": P.tau_cobertura80},
        "decision": {"umbral_p_suspicious": P.thr_sus, "recall_objetivo_validacion": P_lf.recall_val,
                     "regla": "abstención si U > tau_U; si no, Suspicious si p_sus >= umbral; si no, la mayor entre Supported e Insufficient"},
        "late_fusion_pesos_validacion": w,
    }
    OUT.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    print(OUT, sha(OUT))


if __name__ == "__main__":
    main()
