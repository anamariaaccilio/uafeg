"""Grafo de evidencia v2: la taxonomía de la tesis más un segundo nodo forense (detector de inpainting).

Se reutiliza ``uafeg.thesis_graph.build_thesis_graph`` sin cambios (claim, visual, forensic = TruFor,
source) y se agrega, si existe, un nodo ``forensic`` más para el especialista detector de inpainting, con aristas
``overlap`` (IoU de máscaras) hacia los nodos visuales y hacia TruFor, y ``evidence_for`` desde la fuente.
Ninguna etiqueta, condición ni identificador entra aquí: solo la evidencia del paquete.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from uafeg.models.p1_graph import THESIS_RELATION_INDEX as R
from uafeg.relations import EDGE_ATTRIBUTE_DIM
from uafeg.thesis_graph import (KIND_INDEX, F_MAX, GraphTensors, build_thesis_graph, decode_mask, evidence_view,
                                jaccard)

CLAIM, VISUAL, FORENSIC, SOURCE = (KIND_INDEX[k] for k in ("claim", "visual", "forensic", "source"))


@dataclass
class GraphV2(GraphTensors):
    trufor_idx: int | None = None
    inpaint_idx: int | None = None
    masks: dict = field(default_factory=dict)


def _pad(v):
    return list(v) + [0.0] * (F_MAX - len(v))


def build_graph_v2(packet, use_trufor: bool = True, use_inpaint: bool = True) -> GraphV2:
    view = evidence_view(packet, use_forensic=use_trufor)
    g = build_thesis_graph(view)
    kind, x, gate, edges = list(g.kind), [list(r) for r in g.x], [list(r) for r in g.gate], list(g.edges)
    trufor_idx = next((i for i, k in enumerate(kind) if k == FORENSIC), None)
    source_idx = next((i for i, k in enumerate(kind) if k == SOURCE), None)
    masks = {}
    if view.visual is not None:
        dets = sorted(view.visual.detections, key=lambda d: -(d.confidence or 0.0))[:10]
        vis_nodes = [i for i, k in enumerate(kind) if k == VISUAL]
        for i, d in zip(vis_nodes, dets):
            masks[i] = decode_mask(d.mask_64x48)
    if trufor_idx is not None:
        masks[trufor_idx] = decode_mask(view.forensic.mask_64x48)
    inpaint_idx = None
    fi = getattr(packet, "forensic_inpaint", None)
    if use_inpaint and fi is not None and fi.available:
        q = gate[source_idx][1] if source_idx is not None else 1.0
        inpaint_idx = len(kind)
        kind.append(FORENSIC)
        x.append(_pad([fi.score or 0.0, fi.uncertainty or 0.0, fi.localization_area or 0.0, fi.reliability or 0.0]))
        gate.append([1.0, float(q), float(fi.reliability if fi.reliability is not None else 1.0),
                     float(fi.uncertainty if fi.uncertainty is not None else 0.5)])
        masks[inpaint_idx] = decode_mask(fi.mask_64x48)
        others = [i for i, k in enumerate(kind[:-1]) if k in (VISUAL, FORENSIC)]
        for j in others:
            ov = jaccard(masks[inpaint_idx], masks.get(j))
            if ov:
                a = (0.0, 0.0, 0.0, 0.0, ov) + (0, 0, 0, 0, 1)
                edges += [(inpaint_idx, j, R["overlap"], a), (j, inpaint_idx, R["overlap"], a)]
        if source_idx is not None:
            edges.append((source_idx, inpaint_idx, R["evidence_for"], (0.0,) * (2 * EDGE_ATTRIBUTE_DIM)))
    return GraphV2(kind=np.array(kind, dtype=np.int64), x=np.array(x, dtype=np.float32),
                   gate=np.array(gate, dtype=np.float32), edges=edges, coverage_bar=g.coverage_bar,
                   trufor_idx=trufor_idx, inpaint_idx=inpaint_idx, masks=masks)


def remove_node(g: GraphV2, idx: int) -> GraphV2:
    """El mismo grafo sin el nodo ``idx`` (y sin sus aristas); se usa en la prueba de fidelidad por borrado."""
    keep = [i for i in range(g.n) if i != idx]
    new = {old: k for k, old in enumerate(keep)}
    edges = [(new[s], new[d], r, a) for s, d, r, a in g.edges if s != idx and d != idx]
    re = lambda i: None if i is None or i == idx else new[i]  # noqa: E731
    return GraphV2(kind=g.kind[keep], x=g.x[keep], gate=g.gate[keep], edges=edges, coverage_bar=g.coverage_bar,
                   trufor_idx=re(g.trufor_idx), inpaint_idx=re(g.inpaint_idx),
                   masks={new[k]: v for k, v in g.masks.items() if k != idx})
