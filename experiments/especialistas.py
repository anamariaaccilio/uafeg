"""Especialistas finales, con el archivo y campo de cada cifra.

    python -m experiments.especialistas

Lee los registros de los especialistas en vehicle-claim-verification-baselines/artifacts (no versionados) y escribe
el resumen versionado results/final/especialistas.json, que es lo que leen el informe y `make reproduce`. Si faltan
los artefactos, conserva el JSON existente. No lee ningún test.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT.parent / "vehicle-claim-verification-baselines"
OUT = ROOT / "results/final/especialistas.json"


def _j(rel):
    return json.loads((A / rel).read_text())


def main():
    try:
        vis = _j("artifacts/specialists_v2/sweep_b/sweep_record.json")["runs"]["y11l_640_aug"]
        nli = _j("artifacts/specialists_v2/nli/generalizacion.json")
        inp = _j("artifacts/specialists_v2/forensic_inpaint/record.json")
        rel = _j("artifacts/packets/v2/reliability_v2.json")["forensic"]
    except FileNotFoundError as e:
        print("faltan artefactos de especialistas; se conserva", OUT.name, e)
        return
    modelo = nli["elegido"]
    out = {
        "tipo": "especialistas finales",
        "visual": {"modelo": "YOLO11l-seg, 640 px, con aumentos",
                   "validacion": {k: vis["hitl_eval"]["val"][k] for k in ("mask_map50", "mask_map50_95", "box_map50", "box_map50_95")},
                   "epocas": vis["epochs_run"],
                   "fuente": "artifacts/specialists_v2/sweep_b/sweep_record.json, runs.y11l_640_aug.hitl_eval.val"},
        "narrativo": {"criterio": "validación de generalización (relatos de validación reescritos con frases nuevas, n = 198)",
                      "modelo": modelo, **{k: nli["candidatos"][modelo][k] for k in ("tipo_exacto", "familia", "polaridad")},
                      "fuente": "artifacts/specialists_v2/nli/generalizacion.json, candidatos.<modelo>",
                      "nota": "se mide con frases nuevas, pero con el mismo vocabulario de daños que train"},
        "forense": {"trufor_auroc_edicion_local_validacion": rel["validation_auroc_local_edit"],
                    "fuente_trufor": "artifacts/packets/v2/reliability_v2.json, forensic.validation_auroc_local_edit",
                    "inpainting_validacion": {**inp["elegida"], "val_auroc": next(b["val_auroc"] for b in inp["busqueda"]
                                                                                  if b["config"] == inp["elegida"]),
                                              "fuente": "artifacts/specialists_v2/forensic_inpaint/record.json, busqueda[elegida].val_auroc"}},
    }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
