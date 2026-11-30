"""Especialistas de la versión preliminar (v1) frente a la versión final (v2), con el archivo y campo de cada cifra.

    python -m experiments.v2_especialistas

Lee los registros de los especialistas en vehicle-claim-verification-baselines/artifacts (no versionados) y escribe
el resumen versionado results/v2/especialistas_v2.json, que es lo que leen el informe y `make reproduce`. Si faltan
los artefactos, conserva el JSON existente. No lee ningún test.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT.parent / "vehicle-claim-verification-baselines"
OUT = ROOT / "results/v2/especialistas_v2.json"


def _j(rel):
    return json.loads((A / rel).read_text())


def main():
    try:
        v1_vis = _j("artifacts/specialists/visual.provenance.json")["train_record"]
        v2_vis = _j("artifacts/specialists_v2/sweep_b/sweep_record.json")["runs"]["y11l_640_aug"]
        nli = _j("artifacts/specialists_v2/nli/generalizacion.json")
        inp = _j("artifacts/specialists_v2/forensic_inpaint/record.json")
        rel1 = _j("data/specialists/reliability_v3.json")["forensic"]
        rel2 = _j("artifacts/packets/v2/reliability_v2.json")["forensic"]
    except FileNotFoundError as e:
        print("faltan artefactos de especialistas; se conserva", OUT.name, e)
        return
    ev = json.loads((ROOT / "results/v2/evaluacion_final.json").read_text())
    vis = lambda r, s: {k: r["hitl_eval"][s][k] for k in ("mask_map50", "mask_map50_95", "box_map50", "box_map50_95")}  # noqa: E731
    v1n, v2n = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", nli["elegido"]
    out = {
        "tipo": "métricas de especialistas en validación y test de desarrollo (HITL); no lee el test final",
        "visual": {
            "v1": {"modelo": "YOLOv8n-seg, 640 px", "validacion": vis(v1_vis, "val"), "test_desarrollo": vis(v1_vis, "test"),
                   "fuente": "artifacts/specialists/visual.provenance.json, train_record.hitl_eval.<val|test>"},
            "v2": {"modelo": "YOLO11l-seg, 640 px, con aumentos", "validacion": vis(v2_vis, "val"),
                   "test_desarrollo": vis(v2_vis, "test"), "epocas": v2_vis["epochs_run"],
                   "fuente": "artifacts/specialists_v2/sweep_b/sweep_record.json, runs.y11l_640_aug.hitl_eval.<val|test>"}},
        "narrativo": {
            "criterio": "validación de generalización (relatos de validación reescritos con frases nuevas, n = 198)",
            "v1": {"modelo": v1n, **{k: nli["candidatos"][v1n][k] for k in ("tipo_exacto", "familia", "polaridad")}},
            "v2": {"modelo": v2n, **{k: nli["candidatos"][v2n][k] for k in ("tipo_exacto", "familia", "polaridad")}},
            "fuente": "artifacts/specialists_v2/nli/generalizacion.json, candidatos.<modelo>",
            "nota": "el 1.000 de la v2 se mide con frases nuevas, pero con el mismo vocabulario de daños que train"},
        "forense": {
            "trufor_v1_y_v2": "mismos pesos y mismas imágenes en la v3 (artifacts/specialists/forensic.jsonl)",
            "auroc_edicion_local_validacion": {"v1": rel1["validation_auroc_score_local_edit"],
                                               "v2": rel2["validation_auroc_local_edit"],
                                               "fuente": "data/specialists/reliability_v3.json y artifacts/packets/v2/reliability_v2.json, forensic.validation_auroc_*"},
            "inpainting_v2_validacion": {**inp["elegida"], "val_auroc": next(b["val_auroc"] for b in inp["busqueda"]
                                                                              if b["config"] == inp["elegida"]),
                                         "fuente": "artifacts/specialists_v2/forensic_inpaint/record.json, busqueda[elegida].val_auroc"},
            "validacion_por_condicion": {**ev["forense_validacion"],
                                         "fuente": "results/v2/evaluacion_final.json, forense_validacion"}},
    }
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False)[:2500])


if __name__ == "__main__":
    main()
