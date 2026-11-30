"""Datos descriptivos para las figuras y animaciones de la presentación (test final, modelos congelados).

    UAFEG_UNSEAL_TEST_FINAL="descriptivo para figuras (no elige nada)" python -m experiments.figuras_datos

No entrena, no ajusta ni elige nada: aplica los modelos ya guardados (3 semillas, calibración de validación) y guarda
lo que las figuras necesitan y los JSON de resultados no tienen por caso:
  - fiabilidad: bins de confianza (n, confianza media, acierto) de UAFEG, late fusion y late fusion corregida;
  - gate: distribución de g por tipo de especialista y por condición (media de las 3 semillas de UAFEG);
  - nube: P(Respaldado, Sospechoso, Evidencia insuficiente) de una muestra fija de reclamos (para la motivación);
  - casos: una imagen fuente con sus condiciones C0, C2, C3, C4 y C9, con grafo, g, c, q, r, u, S_apoyo y S_contra
    por afirmación, probabilidades calibradas, U y decisión.
Criterio fijo para elegir la imagen fuente: C0 decidido como Respaldado, C4 decidido como Sospechoso y al menos una
de sus condiciones C2, C3 o C9 derivada a revisión (se prefiere C9 si alguna imagen lo cumple); entre las que cumplen,
la de mayor P(Respaldado en C0) + P(Sospechoso en C4).
Salida: results/final/figuras_datos.json.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from experiments import metricas as E
from experiments.datos import _read, load_split
from experiments.evaluacion import ensemble, late_fusion, seed_dicts
from experiments.entrenamiento import load_uafeg, tens
from src.evaluation.metrics import CLASS_ORDER
from uafeg.models.p1_graph import THESIS_RELATION_TYPES
from uafeg.thesis_graph import NODE_KINDS

KEYS = ("val", "final")
TYPES = ("afirmacion", "visual", "trufor", "inpainting")
CASE_CONDS = ("C0", "C2", "C3", "C4", "C9")


def reliability(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        out.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                    "confianza": float(conf[m].mean()) if m.any() else None,
                    "acierto": float((pred[m] == y[m]).mean()) if m.any() else None})
    return out


def gates_all(models, T):
    with torch.no_grad():
        g = {
            "afirmacion": np.mean([m[0].gates(0, T["claim_in"]).numpy() for m in models], 0) * T["claim_mask"].numpy(),
            "visual": np.mean([m[0].gates(1, T["vis_in"]).numpy() for m in models], 0) * T["vis_mask"].numpy(),
            "trufor": np.mean([m[0].gates(2, T["for_in"][:, 0]).numpy() for m in models], 0) * T["for_mask"][:, 0].numpy(),
            "inpainting": np.mean([m[0].gates(3, T["for_in"][:, 1]).numpy() for m in models], 0) * T["for_mask"][:, 1].numpy(),
        }
    masks = {"afirmacion": T["claim_mask"].numpy() > 0, "visual": T["vis_mask"].numpy() > 0,
             "trufor": T["for_mask"][:, 0].numpy() > 0, "inpainting": T["for_mask"][:, 1].numpy() > 0}
    return g, masks


def gate_distribution(g, masks, conds):
    bins = np.linspace(0, 1, 21)
    out = {}
    for t in TYPES:
        out[t] = {}
        for c in ["todas"] + [f"C{i}" for i in range(11)]:
            rows = np.ones(len(conds), bool) if c == "todas" else conds == c
            v = g[t][rows][masks[t][rows]]
            if not len(v):
                continue
            out[t][c] = {"n": int(len(v)), "media": float(v.mean()),
                         "cuantiles": [float(q) for q in np.quantile(v, (0.05, 0.25, 0.5, 0.75, 0.95))],
                         "hist": np.histogram(v, bins)[0].tolist()}
    return {"bins": bins.tolist(), "por_tipo": out}


def case(i, split, packet, prep, g, models, T):
    gr = split.graphs[i]
    kinds = [NODE_KINDS[k] for k in gr.kind]
    cl = [j for j, k in enumerate(gr.kind) if NODE_KINDS[k] == "claim"][:4]
    vis = [j for j, k in enumerate(gr.kind) if NODE_KINDS[k] == "visual"][:10]
    gnode = {}
    for a, j in enumerate(cl):
        gnode[j] = float(g["afirmacion"][i, a])
    for v, j in enumerate(vis):
        gnode[j] = float(g["visual"][i, v])
    if gr.trufor_idx is not None:
        gnode[gr.trufor_idx] = float(g["trufor"][i])
    if gr.inpaint_idx is not None:
        gnode[gr.inpaint_idx] = float(g["inpainting"][i])
    tipo = {}
    for j in cl:
        tipo[j] = "afirmacion"
    for j in vis:
        tipo[j] = "visual"
    if gr.trufor_idx is not None:
        tipo[gr.trufor_idx] = "trufor"
    if gr.inpaint_idx is not None:
        tipo[gr.inpaint_idx] = "inpainting"
    nodes = []
    for j, k in enumerate(kinds):
        c, q, r, u = (float(x) for x in gr.gate[j])
        nodes.append({"id": j, "tipo": tipo.get(j, k), "c": c, "q": q, "r": r, "u": u, "g": gnode.get(j)})
    edges = [{"de": int(s), "a": int(d), "relacion": THESIS_RELATION_TYPES[r],
              "p_apoyo": float(a[0]), "p_contra": float(a[1]), "iou": float(a[4])}
             for s, d, r, a in gr.edges if s < d or THESIS_RELATION_TYPES[r] == "evidence_for"]
    e = T["edge"][i].numpy()
    gv = g["visual"][i]
    per_claim = [{"S_apoyo": float((gv * e[a, :, 0]).sum()), "S_contra": float((gv * e[a, :, 1]).sum())}
                 for a in range(len(cl))]
    n = packet.narrative
    vdet = sorted(packet.visual.detections, key=lambda d: -(d.confidence or 0.0))[:10] if packet.visual else []
    p = prep.p["final"][i]
    U = float(prep.U["final"][i])
    abst = U > prep.tau_ltt
    c = packet.claim
    return {
        "claim_id": c.claim_id, "condicion": c.condition, "etiqueta": c.expected_label.value,
        "image_path": c.image_path, "source_image_path": c.provenance.source_image_path if c.provenance else None,
        "relato": c.narrative_text,
        "afirmaciones": [{"texto": a.text, "tipo": a.damage_type, "polaridad": a.polarity, "p": list(a.p), "u": a.u,
                          "cobertura": a.coverage, "parte": a.part, "circunstancia": a.circumstance}
                         for a in ((n.assertions or []) if n else [])[:4]],
        "detecciones": [{"clase": d.damage_class, "confianza": d.confidence, "bbox_norm": list(d.bbox_norm or []),
                         "mask_64x48": d.mask_64x48, "calidad_region": d.region_quality} for d in vdet],
        "trufor": None if packet.forensic is None else {"score": packet.forensic.score, "u": packet.forensic.uncertainty,
                                                        "r": packet.forensic.reliability, "mask_64x48": packet.forensic.mask_64x48},
        "inpainting": None if packet.forensic_inpaint is None else {
            "score": packet.forensic_inpaint.score, "u": packet.forensic_inpaint.uncertainty,
            "r": packet.forensic_inpaint.reliability, "mask_64x48": packet.forensic_inpaint.mask_64x48},
        "calidad_q": packet.image_quality.quality_q if packet.image_quality else None,
        "nodos": nodes, "aristas": edges, "por_afirmacion": per_claim,
        "probabilidades": {cls: float(p[k]) for k, cls in enumerate(CLASS_ORDER)}, "U": U,
        "tau_ltt": float(prep.tau_ltt), "derivado": bool(abst),
        "decision": "derivado a revisión" if abst else CLASS_ORDER[int(p.argmax())],
    }


def main():
    sp = {"val": load_split("validation"), "final": load_split("test_final")}
    fin = sp["final"]
    y, conds = fin.labels, fin.conditions
    m = y >= 0
    runs = seed_dicts("UAFEG_v2", KEYS, sp)
    lf, _ = late_fusion(sp, KEYS)
    lf_prep = E.Prepared("LF_v2", ensemble(lf, KEYS), sp)
    recall = lf_prep.recall_val
    prep = E.Prepared("UAFEG_v2", ensemble(runs, KEYS), sp, recall_target=recall)
    os.environ["UAFEG_FLAT_CLIP"] = "1"
    from experiments import entrenamiento
    import experiments.evaluacion as R
    clipped = {s: [{k: entrenamiento.apply(s, seed, sp[k]) for k in KEYS} for seed in E.seed_list(s)] for s in ("B1", "B2", "B3")}
    orig = R.seed_dicts
    R.seed_dicts = lambda name, keys, splits: clipped[name]
    lf_c, _ = late_fusion(sp, KEYS)
    R.seed_dicts = orig
    del os.environ["UAFEG_FLAT_CLIP"]
    lfc_prep = E.Prepared("LF_v2_corregida", ensemble(lf_c, KEYS), sp, recall_target=recall)

    out = {"tipo": "descriptivo para figuras sobre el test final (modelos congelados; no elige nada)",
           "fiabilidad": {name: reliability(pp.p["final"][m], y[m])
                          for name, pp in (("UAFEG", prep), ("late fusion", lf_prep), ("late fusion corregida", lfc_prep))}}

    T = tens(fin.enc)
    models = [load_uafeg("UAFEG_v2", s, T["resid"].shape[1]) for s in E.seed_list("UAFEG_v2")]
    g, masks = gates_all(models, T)
    out["gate"] = gate_distribution(g, masks, conds)
    out["gate"]["pesos_por_semilla"] = [mm[0].gate_summary() for mm in models]

    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(np.flatnonzero(m), size=900, replace=False))
    out["nube"] = {"clases": list(CLASS_ORDER), "p": prep.p["final"][pick].round(4).tolist(),
                   "etiqueta": y[pick].tolist(), "condicion": conds[pick].tolist()}

    pred, abst = prep.decisions("final")
    sus, sup = CLASS_ORDER.index("SUSPICIOUS"), CLASS_ORDER.index("SUPPORTED")
    groups = fin.groups
    by = {}
    for i, (gid, c) in enumerate(zip(groups, conds)):
        by.setdefault(gid, {})[c] = i
    best = None
    for derivadas in (("C9",), ("C2", "C3", "C9")):
        score = -1
        for gid, d in by.items():
            if not all(c in d for c in CASE_CONDS):
                continue
            i0, i4 = d["C0"], d["C4"]
            if (pred[i0] == sup and y[i0] == sup and pred[i4] == sus and y[i4] == sus
                    and any(abst[d[c]] for c in derivadas)):
                s = prep.p["final"][i0, sup] + prep.p["final"][i4, sus]
                if s > score:
                    best, score = gid, s
        if best is not None:
            break
    if best is None:
        raise SystemExit("ninguna imagen fuente cumple el criterio")
    packets = _read("test_final")
    out["casos"] = {"source_image_id": best, "criterio": __doc__.split("Criterio fijo")[1].split("Salida")[0].strip(),
                    "por_condicion": {c: case(by[best][c], fin, packets[by[best][c]], prep, g, models, T)
                                      for c in CASE_CONDS}}
    E.dump(out, "figuras_datos.json")
    print("caso", best, {c: out["casos"]["por_condicion"][c]["decision"] for c in CASE_CONDS})


if __name__ == "__main__":
    main()
