"""Fase G1: paquete de 60 casos del test final para la revisión humana (después de la Fase F).

    UAFEG_UNSEAL_TEST_FINAL="G1: paquete de revisión (después de la Fase F)" python -m experiments.v2_review_package

Selección estratificada con semilla fija: por condición (C0 a C10) y por tipo de decisión de UAFEG-v2 (acierto,
error, abstención), en rondas hasta llegar a 60. Para cada caso: foto, foto con máscaras, mapa forense, relato,
afirmaciones, evidencia con su peso g, probabilidades, decisión y explicación (la misma de la CLI).
Salida: review/v2/paquete/casos.json e imágenes en review/v2/paquete/img/ (las imágenes no se versionan).
"""
from __future__ import annotations

import os

# El paquete se armó con la semilla 0 (la única que existía). Regenerarlo con otras semillas elegiría otros casos.
os.environ.setdefault("UAFEG_V2_SEEDS", "0")

import base64
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments import v2_eval as E
from experiments.v2_data import REPO_B, _read, load_split
from experiments.v2_report import ensemble, late_fusion, seed_dicts
from uafeg import cli
from uafeg.benchmark import canonical_repository

PKG = REPO_B / "review/v2/paquete"
N = 60


def main():
    splits = {"val": load_split("validation"), "final": load_split("test_final")}
    lf, _ = late_fusion(splits, ("val",))
    P_lf = E.Prepared("LF_v2", ensemble(lf, ("val",)), splits)
    P = E.Prepared("UAFEG_v2", ensemble(seed_dicts("UAFEG_v2", ("val", "final"), splits), ("val", "final")), splits,
                   recall_target=P_lf.recall_val)
    sp = splits["final"]
    pred, abst = P.decisions("final")
    flag = (P.p["final"][:, E.SUS] >= P.thr_sus) & ~abst
    y = sp.labels
    kind = np.where(abst, "abstencion", np.where((pred == y) | (flag & (y == E.SUS)), "acierto", "error"))
    rng = np.random.default_rng(2026)
    buckets = defaultdict(list)
    for i, (c, k) in enumerate(zip(sp.conditions, kind)):
        buckets[(c, k)].append(i)
    for v in buckets.values():
        rng.shuffle(v)
    chosen, keys = [], sorted(buckets)
    while len(chosen) < N and any(buckets.values()):
        for key in keys:
            if buckets[key] and len(chosen) < N:
                chosen.append(buckets[key].pop())
    packets = {p.claim.claim_id: p for p in _read("test_final")}
    frozen = cli.load_frozen()
    A = canonical_repository()
    (PKG / "img").mkdir(parents=True, exist_ok=True)
    casos = []
    for n, i in enumerate(sorted(chosen, key=lambda i: rng.random())):
        meta = sp.meta[i]
        pk = packets[meta["claim_id"]]
        out = cli.decide(pk, frozen)
        cid = f"caso_{n + 1:02d}"
        rec = {"case_id": cid, "relato": pk.claim.narrative_text, "etiqueta_verdadera": meta["label"],
               "condicion": meta["condition"], "tipo_decision": str(kind[i]),
               "decision_codigo": "INSUFFICIENT" if out["decision"] == "ABSTENCION" else out["decision"],
               "decision": ("Abstención: derivar a un analista" if out["decision"] == "ABSTENCION"
                            else cli.LABEL_ES[out["decision"]]),
               "probabilidades": {cli.LABEL_ES[k]: round(v, 3) for k, v in out["probabilidades"].items()},
               "explicacion": " ".join(cli.explain(pk, out)),
               "afirmaciones": [{"tipo": a.damage_type, "polaridad": a.polarity, "certeza": 1 - a.u}
                                for a in (pk.narrative.assertions if pk.narrative else [])],
               "evidencia": []}
        if pk.claim.image_path:
            from PIL import Image
            with Image.open(A / pk.claim.image_path) as im:
                rgb = np.asarray(im.convert("RGB"))
                im2 = im.convert("RGB")
                im2.thumbnail((900, 900))
                im2.save(PKG / "img" / f"{cid}.jpg", quality=90)
            rec["foto"] = f"img/{cid}.jpg"
            (PKG / "img" / f"{cid}_mascaras.png").write_bytes(base64.b64decode(cli.overlay_png(rgb, pk)))
            rec["foto_mascaras"] = f"img/{cid}_mascaras.png"
            dets = sorted(pk.visual.detections, key=lambda d: -(d.confidence or 0))[:10] if pk.visual else []
            for j, d in enumerate(dets):
                rec["evidencia"].append({"pieza": f"daño visto: {d.damage_class}", "confianza": round(d.confidence, 2),
                                         "g": round(float(out["gates"]["visual"][j]), 2)})
            for name, f in (("TruFor", pk.forensic), ("inpainting v2", pk.forensic_inpaint)):
                if f is not None and f.available:
                    rec["evidencia"].append({"pieza": f"forense {name}", "confianza": round(f.score, 2),
                                             "g": round(float(out["gates"]["trufor" if name == "TruFor" else "inpainting"]), 2)})
        for a, ga in zip(rec["afirmaciones"], out["gates"]["afirmacion"]):
            rec["evidencia"].append({"pieza": f"afirmación: {a['tipo']} ({a['polaridad']})", "confianza": round(a["certeza"], 2),
                                     "g": round(float(ga), 2)})
        casos.append(rec)
    (PKG / "casos.json").write_text(json.dumps({"n": len(casos), "seleccion": "estratificada por condición y tipo de decisión, semilla 2026",
                                                "casos": casos}, indent=1, ensure_ascii=False))
    print(len(casos), dict(zip(*np.unique([c["condicion"] for c in casos], return_counts=True))))


if __name__ == "__main__":
    main()
