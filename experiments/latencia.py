"""Latencia, memoria y costo de cómputo por reclamo de la CLI de UAFEG (CPU de esta máquina).

    python -m experiments.latencia

Mide sobre 20 reclamos del test de desarrollo con relato y foto (los primeros por claim_id), con TruFor y sin TruFor.
GPU: no hay GPU local; se reporta el tiempo por imagen medido en los kernels T4 de Kaggle (procedencia de los
especialistas). El costo se expresa en horas de cómputo por 1 000 reclamos; el precio depende del proveedor.
Salida: results/final/latencia.json.
"""
from __future__ import annotations

import json
import os
import platform
import resource
import time
from pathlib import Path

import numpy as np

from uafeg import cli
from uafeg.benchmark import canonical_repository

ROOT = Path(__file__).resolve().parents[1]


def main():
    A = canonical_repository()
    frozen = cli.load_frozen()
    rows = [json.loads(linea) for linea in open(A / "data/manifests/benchmark_v3/manifest.jsonl")]
    claims = sorted([c for c in rows if c["split"] == "test" and c.get("image_path") and c.get("narrative_text")],
                    key=lambda c: c["claim_id"])[:20]
    out = {"maquina": {"cpu_nucleos": os.cpu_count(), "python": platform.python_version(), "sistema": platform.system()},
           "n_reclamos": len(claims), "origen": "test de desarrollo (v3), primeros 20 por claim_id con relato y foto"}
    cli.build_packet(claims[0]["narrative_text"], A / claims[0]["image_path"], frozen, False, {})  # calentamiento
    for trufor in (False, True):
        times, parts = [], []
        for c in claims[: (5 if trufor else 20)]:
            t = {}
            t0 = time.time()
            pk, _ = cli.build_packet(c["narrative_text"], A / c["image_path"], frozen, trufor, t)
            t1 = time.time()
            cli.decide(pk, frozen)
            t["agregador_s"] = time.time() - t1
            times.append(time.time() - t0)
            parts.append(t)
        key = "cpu_con_trufor" if trufor else "cpu_sin_trufor"
        out[key] = {"n": len(times), "segundos_por_reclamo_media": float(np.mean(times)),
                    "segundos_por_reclamo_p95": float(np.quantile(times, 0.95)),
                    "desglose_medio_s": {k: float(np.mean([p.get(k, 0.0) for p in parts])) for k in parts[0]},
                    "horas_cpu_por_1000_reclamos": float(np.mean(times) * 1000 / 3600)}
    out["memoria_maxima_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    gpu = {}
    for name, rel in (("visual", "artifacts/specialists_v2/visual/visual.provenance.json"),
                      ("trufor", "artifacts/specialists_v2/test_final/forensic.provenance.json")):
        p = A / rel
        if p.exists():
            d = json.loads(p.read_text())
            gpu[name] = {"segundos_por_imagen_T4": d["wall_seconds"] / max(1, d["n_rows"]), "fuente": rel}
    out["gpu_T4_kaggle"] = gpu
    (ROOT / "results/final").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/final/latencia.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
