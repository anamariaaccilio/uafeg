"""Oráculo v2: el protocolo de ``uafeg.thesis_oracle`` (relato perfecto; imagen + forense perfectos, juntos),
extendido a las fuentes del test final externo (cajas de CarDD) y al segundo nodo forense.

La percepción oráculo sale de la PROCEDENCIA del benchmark (anotaciones y operación de la transformación),
nunca de ``expected_label`` ni de ``condition``.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from src.data.benchmark_external import CARDD_TO_HITL
from src.schemas.evidence import DamageAnnotation, ForensicResult, VisualEvidence
from uafeg.benchmark import canonical_repository
from uafeg.thesis_oracle import (GRID, LOCAL_EDITS, _encode, _raster, oracle_narrative, oracle_visual_forensic)


@lru_cache(maxsize=1)
def _external_sources() -> dict:
    p = canonical_repository() / "data/manifests/test_final_externo/sources.json"
    return {s["source_image_id"]: s for s in json.loads(p.read_text())}


def _boxes(src) -> list[tuple[str | None, list[tuple[float, float]]]]:
    out = []
    for b in src["boxes"]:
        cx, cy, w, h = b["cxcywh"]
        x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        out.append((CARDD_TO_HITL[b["cardd_class"]], [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
    return out


def _external_visual_forensic(packet):
    claim = packet.claim
    if not claim.image_path or packet.image_quality is None:
        return None, None
    t = claim.transformation
    p = t.parameters
    shown = t.donor_source_image_ids[0] if t.operation == "same_split_image_substitution" else claim.source_image_id
    src = _external_sources()[shown]
    W, H = src["width"], src["height"]
    x0 = y0 = 0.0
    ow, oh = W, H
    if t.operation == "benign_crop":
        x0, y0, x1, y1 = p["crop_box"]
        ow, oh = x1 - x0, y1 - y0
    removed = p.get("annotation_object_index") if t.operation == "damage_mask_inpainting" else None
    dets = []
    for i, (cls, pts) in enumerate(_boxes(src)):
        if i == removed or cls is None:
            continue
        q = [(min(max((x * W - x0) / ow, 0), 1), min(max((y * H - y0) / oh, 0), 1)) for x, y in pts]
        xs, ys = [a for a, _ in q], [b for _, b in q]
        dets.append(DamageAnnotation(damage_class=cls, confidence=1.0, bbox_norm=(min(xs), min(ys), max(xs), max(ys)),
                                     area_fraction=min(1.0, (max(xs) - min(xs)) * (max(ys) - min(ys))), uncertainty=0.0,
                                     reliability=1.0, coverage=1.0, mask_64x48=_encode(_raster(q))))
    visual = VisualEvidence(detections=dets, model_name="oracle-provenance",
                            image_width=packet.image_quality.width, image_height=packet.image_quality.height)
    if t.operation in LOCAL_EDITS:
        mask = np.zeros(GRID, dtype=bool)
        if "destination_box" in p:
            a, b, c, d = p["destination_box"]
            iw, ih = packet.image_quality.width, packet.image_quality.height
            mask[int(b / ih * GRID[0]):max(int(b / ih * GRID[0]) + 1, int(d / ih * GRID[0])),
                 int(a / iw * GRID[1]):max(int(a / iw * GRID[1]) + 1, int(c / iw * GRID[1]))] = True
        else:
            idx = p.get("annotation_object_index")
            if idx is not None:
                mask = _raster(_boxes(src)[idx][1])
        forensic = ForensicResult(available=True, method="oracle-provenance", score=1.0, reliability=1.0, uncertainty=0.0,
                                  localization_area=float(mask.mean()), mask_64x48=_encode(mask))
    else:
        forensic = ForensicResult(available=True, method="oracle-provenance", score=0.0, reliability=1.0,
                                  uncertainty=0.0, localization_area=0.0)
    return visual, forensic


def oracle_packet(packet, narrative: bool, visual_forensic: bool):
    updates = {}
    if narrative:
        updates["narrative"] = oracle_narrative(packet)
    if visual_forensic:
        fn = _external_visual_forensic if packet.claim.source_image_id.startswith("cardd:") else oracle_visual_forensic
        updates["visual"], updates["forensic"] = fn(packet)
        updates["forensic_inpaint"] = updates["forensic"]
    return packet.model_copy(update=updates) if updates else packet
