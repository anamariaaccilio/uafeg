"""Codificación de un GraphV2 en tensores de tamaño fijo para el agregador UAFEG.

Por reclamo:
  claim_in   (A, 4)   c, q, r, 1-u de cada afirmación (A <= 4)        claim_mask (A,)
  vis_in     (V, 4)   c, q, r, 1-u de cada observación visual (V <= 10) vis_mask   (V,)
  edge       (A, V, 6) p_support, p_contradiction, p_unknown, sim_sem, IoU con TruFor, IoU con inpainting
  for_in     (2, 4)   c, q, r, 1-u de TruFor y del detector de inpainting  for_mask (2,)
  for_score  (2,)     puntaje global de cada forense
  resid      (R,)     rasgos SIN gate (los 26 del agregador base con g = 1) + 3 del detector de inpainting
  graph      (G,)     rasgos del grafo: conteos y pesos de aristas apoya/contradice/descalifica por afirmación,
                      consistencia entre especialistas e incertidumbre agregada U
Todo sale del grafo, que solo ve la evidencia.
"""
from __future__ import annotations

import os

import numpy as np

from uafeg.aggregator import claim_features
from uafeg.models.p1_graph import THESIS_RELATION_INDEX as R
from uafeg.v2.graph import CLAIM, SOURCE, VISUAL, GraphV2

A_MAX, V_MAX = 4, 10
ENCODE_VERSION = int(os.environ.get("UAFEG_ENCODE_VERSION", 3))
GRAPH_FEATURES = ("n_apoya", "n_contradice", "n_desconoce", "w_apoya_max", "w_contradice_max", "w_descalifica_max",
                  "frac_afirm_sin_apoyo", "afirmada_x_apoyo", "negada_x_apoyo", "negada_x_contradice",
                  "acuerdo_forenses", "max_forense", "iou_vis_forense_max", "U_media", "U_max", "u_relato",
                  "cobertura", "q_fuente", "sin_imagen", "sin_relato",
                  # coincidencia de clase y familia afirmada con lo visto, márgenes y estadísticos visuales
                  "clase_afirmada_vista", "familia_afirmada_vista", "margen_apoyo_contra", "p_contra_principal",
                  "p_apoyo_principal", "n_visual", "conf_visual_max", "conf_visual_media", "q_visual_min",
                  "area_trufor", "area_inpainting")
RESID_EXTRA = ("inpaint_score", "inpaint_area", "inpaint_present")


def _one_minus_u(gate_row):
    c, q, r, u = gate_row
    return [c, q, r, 1.0 - u]


def encode(g: GraphV2) -> dict:
    kind = g.kind
    cl = np.flatnonzero(kind == CLAIM)[:A_MAX]
    vis = np.flatnonzero(kind == VISUAL)[:V_MAX]
    claim_in = np.zeros((A_MAX, 4), np.float32)
    vis_in = np.zeros((V_MAX, 4), np.float32)
    edge = np.zeros((A_MAX, V_MAX, 6), np.float32)
    claim_mask = np.zeros(A_MAX, np.float32)
    vis_mask = np.zeros(V_MAX, np.float32)
    for a, i in enumerate(cl):
        claim_in[a] = _one_minus_u(g.gate[i])
        claim_mask[a] = 1
    for v, j in enumerate(vis):
        vis_in[v] = _one_minus_u(g.gate[j])
        vis_mask[v] = 1
    a_of = {int(i): a for a, i in enumerate(cl)}
    v_of = {int(j): v for v, j in enumerate(vis)}
    iou_t, iou_i = {}, {}
    n_rel = {"support": 0, "contradiction": 0, "unknown": 0}
    for s, d, rel, attr in g.edges:
        if s in a_of and d in v_of:
            edge[a_of[s], v_of[d], :4] = attr[:4]
            for k in n_rel:
                n_rel[k] += int(rel == R[k])
        if rel == R["overlap"] and s in v_of:
            if d == g.trufor_idx:
                iou_t[s] = attr[4]
            if d == g.inpaint_idx:
                iou_i[s] = attr[4]
    for j, v in v_of.items():
        edge[:, v, 4] = iou_t.get(j, 0.0)
        edge[:, v, 5] = iou_i.get(j, 0.0)
    for_in = np.zeros((2, 4), np.float32)
    for_mask = np.zeros(2, np.float32)
    for_score = np.zeros(2, np.float32)
    for k, idx in enumerate((g.trufor_idx, g.inpaint_idx)):
        if idx is not None:
            for_in[k] = _one_minus_u(g.gate[idx])
            for_mask[k] = 1
            for_score[k] = g.x[idx, 0]
    # residual: rasgos del agregador base con g = 1 (solo TruFor) y el nodo del detector de inpainting, sin gate
    resid = np.concatenate([claim_features(g, gate=False), [for_score[1], g.x[g.inpaint_idx, 2] if g.inpaint_idx is not None else 0.0,
                                                           for_mask[1]], _flat(g) if ENCODE_VERSION >= 3 else []]).astype(np.float32)
    # graph features (ungated weights; the gate acts only in the gated branch)
    ps, pc = edge[..., 0], edge[..., 1]
    m2 = claim_mask[:, None] * vis_mask[None, :]
    w_sup = (ps * m2).sum(1)
    w_con = (pc * m2).sum(1)
    w_dis = np.max(np.maximum(edge[..., 4] * for_score[0], edge[..., 5] * for_score[1]) * m2, initial=0.0)
    pol = g.x[cl, 11:14] if len(cl) else np.zeros((0, 3))
    aff, den = (pol[:, 0].mean() if len(cl) else 0.0), (pol[:, 1].mean() if len(cl) else 0.0)
    sup_max = float(w_sup.max()) if len(cl) else 0.0
    con_max = float(w_con.max()) if len(cl) else 0.0
    frac_aff_no_sup = float(np.mean([(pol[a, 0] > 0) and (w_sup[a] < 0.5) for a in range(len(cl))])) if len(cl) else 0.0
    ev = np.flatnonzero(kind != SOURCE)
    U = g.gate[ev, 3] if len(ev) else np.zeros(1)
    src = np.flatnonzero(kind == SOURCE)
    graph = np.array([
        n_rel["support"], n_rel["contradiction"], n_rel["unknown"], sup_max, con_max, w_dis,
        frac_aff_no_sup, aff * sup_max, den * sup_max, den * con_max,
        (1.0 - abs(for_score[0] - for_score[1])) if for_mask.all() else 0.0, float(for_score.max()),
        float(max(list(iou_t.values()) + list(iou_i.values()), default=0.0)),
        float(U.mean()), float(U.max()), float(g.gate[cl, 3].mean()) if len(cl) else 1.0,
        g.coverage_bar, float(g.gate[src[0], 1]) if len(src) else 0.0, float(len(src) == 0), float(len(cl) == 0),
    ] + (_extra(g, cl, vis) if ENCODE_VERSION >= 2 else []), dtype=np.float32)
    return {"claim_in": claim_in, "claim_mask": claim_mask, "vis_in": vis_in, "vis_mask": vis_mask, "edge": edge,
            "for_in": for_in, "for_mask": for_mask, "for_score": for_score, "resid": resid, "graph": graph}


def _flat(g: GraphV2) -> np.ndarray:
    """Codificación 3: los mismos vectores por modalidad que usa late fusion (relato, visual + fuente, forense)."""
    from uafeg.thesis_graph import KIND_INDEX
    x, kind = g.x, g.kind
    c = x[kind == KIND_INDEX["claim"]]
    text = np.concatenate([[float(len(c) > 0), len(c) / 4.0], c[:, :17].mean(0) if len(c) else np.zeros(17)])
    v, s = x[kind == KIND_INDEX["visual"]], x[kind == KIND_INDEX["source"]]
    best = np.zeros(8)
    for r in v:
        k = int(np.argmax(r[:8]))
        best[k] = max(best[k], r[8])
    vis = np.concatenate([[1.0, len(v) / 10.0], best, [v[:, 9].mean()], v[:, 14:17].mean(0)]) if len(v) else np.zeros(14)
    src = np.concatenate([[float(len(s) > 0)], s[0, :6] if len(s) else np.zeros(6)])
    fo = []
    for idx in (g.trufor_idx, g.inpaint_idx):
        fo += [1.0, *x[idx, :4]] if idx is not None else [0.0] * 5
    return np.concatenate([text, vis, src, fo])


def _extra(g: GraphV2, cl, vis) -> list[float]:
    from uafeg.thesis_graph import DAMAGE_FAMILIES
    fam = {c: k for k, v in DAMAGE_FAMILIES.items() for c in v}
    from src.schemas.evidence import CANONICAL_DAMAGE_CLASSES as C
    vcls = [C[int(np.argmax(g.x[j, :8]))] for j in vis]
    vconf = [float(g.x[j, 8]) for j in vis]
    same = fam_same = 0.0
    for i in cl:
        if g.x[i, :8].max() == 0:
            continue
        t = C[int(np.argmax(g.x[i, :8]))]
        same = max(same, max([c for k, c in zip(vcls, vconf) if k == t], default=0.0))
        fam_same = max(fam_same, max([c for k, c in zip(vcls, vconf) if fam.get(k) == fam.get(t)], default=0.0))
    main = max(cl, key=lambda i: g.x[i, 8] + g.x[i, 10]) if len(cl) else None
    pc = float(g.x[main, 10]) if main is not None else 0.0
    pe = float(g.x[main, 8]) if main is not None else 0.0
    sup = max([float(a[0]) for s_, d, r, a in g.edges if s_ in set(cl.tolist()) and d in set(vis.tolist())], default=0.0)
    con = max([float(a[1]) for s_, d, r, a in g.edges if s_ in set(cl.tolist()) and d in set(vis.tolist())], default=0.0)
    q = [float(g.gate[j, 1]) for j in vis]
    at = float(g.x[g.trufor_idx, 2]) if g.trufor_idx is not None else 0.0
    ai = float(g.x[g.inpaint_idx, 2]) if g.inpaint_idx is not None else 0.0
    return [same, fam_same, sup - con, pc, pe, len(vis) / 10.0, max(vconf, default=0.0),
            float(np.mean(vconf)) if vconf else 0.0, min(q, default=0.0), at, ai]


def stack(encoded: list[dict]) -> dict:
    return {k: np.stack([e[k] for e in encoded]) for k in encoded[0]}
