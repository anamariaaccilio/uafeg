"""CLI de UAFEG-v2 (Fase G4): verifica un reclamo de punta a punta y escribe un reporte HTML para el analista.

    uafeg verify --relato relato.txt --foto foto.jpg [--meta meta.json] [--salida reporte.html] [--sin-trufor]

Pipeline: relato -> NLI por afirmación; foto -> calidad q, detector de daño (YOLO-seg), TruFor (opcional en CPU,
lento) y detector de inpainting v2 -> EvidencePacket -> grafo de evidencia v2 -> UAFEG-v2 (1 semilla congelada, gate
aprendido) -> calibración -> abstención (Learn then Test) -> decisión, probabilidades, incertidumbre y explicación.
Todo lo congelado se lee de configs/uafeg_v2_frozen.yaml. Los metadatos (--meta) solo se muestran en el reporte.
"""
from __future__ import annotations

import argparse
import base64
import bisect
import hashlib
import html
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_B = Path(__file__).resolve().parents[2]
LABEL_ES = {"SUPPORTED": "Respaldado", "SUSPICIOUS": "Sospechoso", "INSUFFICIENT": "Evidencia insuficiente"}


def _repo_a():
    from uafeg.benchmark import canonical_repository
    return canonical_repository()


def load_frozen():
    import yaml
    return yaml.safe_load((REPO_B / "configs/uafeg_v2_frozen.yaml").read_text())


def build_packet(relato: str | None, foto: Path | None, frozen: dict, use_trufor: bool, timings: dict):
    A = _repo_a()
    sys.path.insert(0, str(A))
    from scripts.build_evidence_packets import binary_entropy
    from scripts.run_specialists import quality_factors
    from src.schemas.claim import ClaimRecord
    from src.schemas.evidence import (CANONICAL_DAMAGE_CLASSES, BoundingBox, DamageAnnotation, ForensicResult,
                                      ImageQuality, NarrativeAssertion, NarrativeEvidence, VisualEvidence)
    from src.schemas.packet import EvidencePacket
    rel = json.loads((A / frozen["especialistas"]["confiabilidad"]).read_text())
    narrative = None
    if relato and relato.strip():
        t0 = time.time()
        from src.narrative.assertions import SentenceNLI
        nli_name = frozen["especialistas"].get("narrativo") or "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
        if Path(nli_name).is_absolute():  # el YAML congelado guarda una ruta local; nunca se expone en la salida
            nli_name = "artifacts/specialists_v2/nli (NLI v2 ajustado)"
        local = A / "artifacts/specialists_v2/nli/nli_model"
        nli = SentenceNLI(str(local) if local.exists() else "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli", threads=2)
        asr = nli.extract(relato)
        raw = {k: max([a.class_nli[k][0] for a in asr] or [0.0]) for k in CANONICAL_DAMAGE_CLASSES}
        tot = sum(raw.values())
        narrative = NarrativeEvidence(raw_scores=raw, normalized_scores={k: (v / tot if tot else 0.0) for k, v in raw.items()},
                                      model_name=str(nli_name), device="cpu",
                                      assertions=[NarrativeAssertion(**a.as_dict(), reliability=rel["narrative"]["r"][a.damage_type])
                                                  for a in asr])
        timings["relato_s"] = round(time.time() - t0, 2)
    quality = visual = forensic = inpaint = None
    rgb = None
    if foto is not None:
        from PIL import Image
        with Image.open(foto) as im:
            rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]
        q = quality_factors(rgb)
        quality = ImageQuality(width=w, height=h, aspect_ratio=w / h, laplacian_variance=q["laplacian_variance"],
                               quality_q=q["q"], quality_factors={k: q[k] for k in ("resolution", "sharpness", "exposure")},
                               source_s=None, source_s_status="NOT_OBSERVABLE_NO_EXIF")
        t0 = time.time()
        import cv2
        from ultralytics import YOLO
        model = YOLO(str(A / frozen["especialistas"]["visual_pesos"]))
        r = model.predict(np.ascontiguousarray(rgb[:, :, ::-1]), conf=0.25, imgsz=640, verbose=False, max_det=10, device="cpu")[0]
        dets = []
        if r.boxes is not None:
            masks = r.masks.data.numpy() if r.masks is not None else None
            for k in range(len(r.boxes)):
                x1, y1, x2, y2 = [float(v) for v in r.boxes.xyxy[k].tolist()]
                conf = float(r.boxes.conf[k])
                cls = model.names[int(r.boxes.cls[k])]
                region = rgb[int(max(0, y1)):max(int(y1) + 1, int(min(h, y2))), int(max(0, x1)):max(int(x1) + 1, int(min(w, x2)))]
                rq = quality_factors(region) if region.size and min(region.shape[:2]) >= 3 else None
                if rq:
                    rq["resolution"] = min(1.0, math.sqrt(region.shape[0] * region.shape[1]) / 64.0)
                    rq["q"] = rq["resolution"] * rq["sharpness"] * rq["exposure"]
                ms = None
                if masks is not None:
                    m = cv2.resize(masks[k].astype(np.uint8), (64, 48), interpolation=cv2.INTER_NEAREST) > 0
                    ms = base64.b64encode(np.packbits(m.astype(np.uint8), axis=None).tobytes()).decode()
                dets.append(DamageAnnotation(damage_class=cls, confidence=conf,
                                             bbox=BoundingBox(x_min=x1, y_min=y1, x_max=x2, y_max=y2),
                                             bbox_norm=(x1 / w, y1 / h, x2 / w, y2 / h),
                                             area_fraction=min(1.0, max(0.0, (x2 - x1) * (y2 - y1)) / (w * h)),
                                             uncertainty=binary_entropy(conf), reliability=rel["visual"]["r"][cls],
                                             region_quality=rq["q"] if rq else None,
                                             region_quality_factors={k: rq[k] for k in ("resolution", "sharpness", "exposure")} if rq else None,
                                             coverage=1.0, mask_64x48=ms))
        visual = VisualEvidence(detections=dets, model_name="detector v2", image_width=w, image_height=h)
        timings["visual_s"] = round(time.time() - t0, 2)
        t0 = time.time()
        import joblib
        from src.forensic.inpaint_detector import block_features, image_score, mask_64x48
        clf = joblib.load(A / frozen["especialistas"]["inpainting_modelo"])
        f, grid = block_features(rgb, 16)
        pr = clf.predict_proba(f)[:, 1]
        sc = image_score(pr)
        enc, area = mask_64x48(pr, grid)
        inpaint = ForensicResult(available=True, method="detector de inpainting v2", score=sc,
                                 reliability=rel["forensic_inpaint"]["r"], uncertainty=binary_entropy(sc),
                                 localization_area=area, mask_64x48=enc, status="MEASURED")
        timings["inpainting_s"] = round(time.time() - t0, 2)
        if use_trufor:
            t0 = time.time()
            try:
                from src.forensic.trufor_adapter import TruForSpecialist
                tf = TruForSpecialist(max_side=512, threads=2)
                out = tf.predict(foto)
                loc, conf = out["localization"].astype(np.float32), out["confidence"].astype(np.float32)
                ref = rel["forensic"]["validation_conf_mean_sorted"]
                small = cv2.resize(loc, (64, 48), interpolation=cv2.INTER_AREA) > 0.5
                forensic = ForensicResult(available=True, method="TruFor (CPU, lado mayor 512)", score=out["score"],
                                          reliability=bisect.bisect_right(ref, float(conf.mean())) / len(ref),
                                          uncertainty=binary_entropy(out["score"]), localization_area=float(small.mean()),
                                          mask_64x48=base64.b64encode(np.packbits(small.astype(np.uint8), axis=None).tobytes()).decode(),
                                          status="MEASURED")
            except Exception as e:  # TruFor no disponible: se declara, no se simula
                forensic = ForensicResult(available=False, status=f"NOT_RUN: {type(e).__name__}")
            timings["trufor_s"] = round(time.time() - t0, 2)
        else:
            forensic = ForensicResult(available=False, status="NOT_RUN: --sin-trufor")
    key = hashlib.sha256(((relato or "") + (str(foto) if foto else "")).encode()).hexdigest()[:16]
    claim = ClaimRecord(claim_id=f"cli_{key}", narrative_text=relato, image_path=str(foto) if foto else None)
    return EvidencePacket(claim=claim, narrative=narrative, visual=visual, image_quality=quality, forensic=forensic,
                          forensic_inpaint=inpaint), rgb


def decide(packet, frozen):
    import torch
    from uafeg.v2.encode import GRAPH_FEATURES, encode, stack
    from uafeg.v2.graph import build_graph_v2
    from uafeg.v2.selective import Calibrator, entropy, softmax
    g = build_graph_v2(packet)
    e = {k: torch.tensor(v) for k, v in stack([encode(g)]).items()}
    sys.path.insert(0, str(REPO_B))
    from experiments.v2_train import load_uafeg, predict_enc
    probs, gates = [], []
    runs_dir = REPO_B / frozen["runs_dir"]
    for m in frozen["modelos"]:
        loaded = load_uafeg(frozen["sistema_id"], m["semilla"], e["resid"].shape[1], runs_dir=runs_dir)
        model = loaded[0]
        probs.append(softmax(predict_enc(loaded, e)))
        with torch.no_grad():
            gates.append({"visual": model.gates(1, e["vis_in"]).numpy()[0], "afirmacion": model.gates(0, e["claim_in"]).numpy()[0],
                          "trufor": float(model.gates(2, e["for_in"][:, 0])[0]), "inpainting": float(model.gates(3, e["for_in"][:, 1])[0])})
    cal = Calibrator(frozen["calibracion"]["metodo"])
    cal.params = np.array(frozen["calibracion"]["parametros"])
    p = cal(np.log(np.mean(probs, 0) + 1e-12))[0]
    U = float(entropy(p[None])[0])
    from src.evaluation.metrics import CLASS_ORDER
    sus, sup, ins = (CLASS_ORDER.index(c) for c in ("SUSPICIOUS", "SUPPORTED", "INSUFFICIENT"))
    tau = frozen["abstencion"]["tau_U"]
    if tau is not None and U > tau:
        decision = "ABSTENCION"
    elif p[sus] >= frozen["decision"]["umbral_p_suspicious"]:
        decision = "SUSPICIOUS"
    else:
        decision = CLASS_ORDER[sup] if p[sup] >= p[ins] else CLASS_ORDER[ins]
    g_mean = {k: (np.mean([x[k] for x in gates], 0)) for k in gates[0]}
    return {"probabilidades": {c: float(p[i]) for i, c in enumerate(CLASS_ORDER)}, "incertidumbre_U": U,
            "tau_U": tau, "decision": decision, "gates": g_mean, "encoding": {k: v.numpy()[0] for k, v in e.items()}}


def explain(packet, out):
    lines = []
    enc, g = out["encoding"], out["gates"]
    if packet.narrative is None:
        lines.append("El reclamo no trae relato, así que no hay afirmaciones que contrastar con la foto.")
    else:
        for a in packet.narrative.assertions:
            pol = {"affirmed": "afirma", "denied": "niega", "undetermined": "no deja claro"}[a.polarity]
            lines.append(f"El relato {pol} «{a.damage_type}» (certeza {1 - a.u:.2f}).")
    if packet.visual is not None:
        dets = sorted(packet.visual.detections, key=lambda d: -(d.confidence or 0))[:10]
        if not dets:
            lines.append("El detector no encontró daños en la foto.")
        for j, d in enumerate(dets[:3]):
            sup, con = float(enc["edge"][:, j, 0].max()), float(enc["edge"][:, j, 1].max())
            rel = "apoya" if sup >= con else "contradice"
            lines.append(f"Daño visto: {d.damage_class} (confianza {d.confidence:.2f}); peso g = {g['visual'][j]:.2f}; {rel} al relato.")
    if packet.forensic_inpaint is not None:
        lines.append(f"Forense de inpainting: puntaje {packet.forensic_inpaint.score:.2f} con peso g = {g['inpainting']:.2f}.")
    if packet.forensic is not None and packet.forensic.available:
        lines.append(f"TruFor: puntaje {packet.forensic.score:.2f} con peso g = {g['trufor']:.2f}.")
    if out["decision"] == "ABSTENCION":
        lines.append(f"La incertidumbre U = {out['incertidumbre_U']:.2f} supera el umbral τ = {out['tau_U']:.2f} calibrado "
                     "para que el riesgo en los casos aceptados no pase de 10 %: el caso se deriva a un analista.")
    return lines


def overlay_png(rgb, packet):
    from PIL import Image, ImageDraw
    from uafeg.thesis_graph import decode_mask
    im = Image.fromarray(rgb).convert("RGB")
    w, h = im.size
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(over)
    if packet.visual is not None:
        for d in packet.visual.detections:
            x1, y1, x2, y2 = d.bbox_norm
            dr.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=(255, 140, 0, 255), width=3)
            dr.text((x1 * w + 3, y1 * h + 3), f"{d.damage_class} {d.confidence:.2f}", fill=(255, 140, 0, 255))
    for f, color in ((packet.forensic_inpaint, (200, 0, 200, 90)), (packet.forensic, (0, 120, 255, 90))):
        if f is not None and f.available and f.mask_64x48:
            m = decode_mask(f.mask_64x48)
            mm = Image.fromarray((m * 255).astype(np.uint8)).resize(im.size, Image.NEAREST)
            layer = Image.new("RGBA", im.size, color)
            over.paste(layer, (0, 0), mm)
    out = Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")
    out.thumbnail((900, 900))
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def report_html(packet, out, rgb, meta, timings):
    dec = out["decision"]
    dec_es = "Abstención: derivar a un analista" if dec == "ABSTENCION" else LABEL_ES[dec]
    rows = "".join(f"<tr><td>{LABEL_ES[k]}</td><td>{v:.3f}</td></tr>" for k, v in out["probabilidades"].items())
    img = f'<img src="data:image/png;base64,{overlay_png(rgb, packet)}" alt="foto con máscaras">' if rgb is not None else "<p>Sin foto.</p>"
    expl = "".join(f"<li>{html.escape(x)}</li>" for x in explain(packet, out))
    meta_html = f"<pre>{html.escape(json.dumps(meta, ensure_ascii=False, indent=1))}</pre>" if meta else ""
    return f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reporte UAFEG</title><style>
:root{{--bg:#fff;--fg:#1b1b1f;--muted:#5c5c66;--card:#f4f4f6;--acc:#2a5bd7}}
@media (prefers-color-scheme:dark){{:root{{--bg:#141417;--fg:#ececf0;--muted:#a4a4ad;--card:#202026;--acc:#7ea2ff}}}}
body{{font-family:system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:960px;margin:0 auto;padding:16px}}
.card{{background:var(--card);border-radius:10px;padding:12px 16px;margin:12px 0}} img{{max-width:100%;border-radius:8px}}
td{{padding:2px 12px}} .dec{{font-size:1.4em;color:var(--acc)}} .muted{{color:var(--muted);font-size:.9em}}</style></head><body>
<h1>Reporte de verificación del reclamo</h1>
<div class="card"><div class="dec">{dec_es}</div><p>Incertidumbre U = {out['incertidumbre_U']:.3f} (umbral de abstención τ = {out['tau_U']})</p>
<table>{rows}</table></div>
<div class="card"><h2>Relato</h2><p>{html.escape(packet.claim.narrative_text or 'Sin relato.')}</p></div>
<div class="card"><h2>Foto y evidencia</h2>{img}<p class="muted">Naranja: daños detectados. Violeta: zona marcada por el detector de inpainting. Azul: zona marcada por TruFor.</p></div>
<div class="card"><h2>Explicación</h2><ul>{expl}</ul></div>
<div class="card"><h2>Metadatos</h2>{meta_html or '<p>Sin metadatos.</p>'}<p class="muted">Tiempos (s): {html.escape(json.dumps(timings))}</p></div>
<p class="muted">UAFEG, versión final. Sistema de apoyo a la decisión; no reemplaza la revisión de un analista.</p></body></html>"""


def verify(args):
    frozen = load_frozen()
    timings = {}
    t0 = time.time()
    relato = Path(args.relato).read_text(encoding="utf-8") if args.relato else None
    foto = Path(args.foto) if args.foto else None
    meta = json.loads(Path(args.meta).read_text()) if args.meta else None
    packet, rgb = build_packet(relato, foto, frozen, not args.sin_trufor, timings)
    t1 = time.time()
    out = decide(packet, frozen)
    timings["agregador_s"] = round(time.time() - t1, 3)
    timings["total_s"] = round(time.time() - t0, 2)
    salida = Path(args.salida)
    salida.write_text(report_html(packet, out, rgb, meta, timings), encoding="utf-8")
    res = {"decision": out["decision"], "probabilidades": out["probabilidades"], "incertidumbre_U": out["incertidumbre_U"],
           "reporte_html": str(salida), "tiempos_s": timings}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="uafeg", description="Verificación de reclamos vehiculares con UAFEG")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify", help="verifica un reclamo (relato y/o foto)")
    v.add_argument("--relato")
    v.add_argument("--foto")
    v.add_argument("--meta")
    v.add_argument("--salida", default="reporte_uafeg.html")
    v.add_argument("--sin-trufor", action="store_true", help="omite TruFor (en CPU tarda entre 5 y 15 s)")
    a = ap.parse_args(argv)
    if not a.relato and not a.foto:
        ap.error("se necesita al menos --relato o --foto")
    verify(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
