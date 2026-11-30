"""Curvas de entrenamiento de los detectores YOLO probados, leídas de los logs reales de los kernels de Kaggle.

Cada log (artifacts/specialists_v2/sweep_<a|b>/uafeg-v2-yolo-sweep-<a|b>.log) es la salida de Ultralytics con dos
configuraciones seguidas. Por época se toma la última línea de progreso de entrenamiento (pérdidas medias de la
época) y la fila «all» de validación (P, R, mAP50 y mAP50-95 de caja y de máscara).
"""
from __future__ import annotations

import json
import re

from experiments.presentacion.datos import A

LOGS = {"sweep_a": "uafeg-v2-yolo-sweep-a.log", "sweep_b": "uafeg-v2-yolo-sweep-b.log"}
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
EPOCH = re.compile(r"^\s*(\d+)/(\d+)\s+\S+G?\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
ALL = re.compile(r"^\s+all\s+\d+\s+\d+\s+" + r"\s+".join([r"([\d.]+)"] * 8))


def _texto(path):
    raw = path.read_text()
    try:
        arr = json.loads(raw)
    except json.JSONDecodeError:
        arr = [json.loads(x.lstrip(",[").rstrip("]")) for x in raw.splitlines() if x.strip().lstrip(",[").startswith("{")]
    return ANSI.sub("", "".join(x.get("data", "") for x in arr))


def curvas() -> dict:
    out = {}
    for sweep, f in LOGS.items():
        p = A / "artifacts/specialists_v2" / sweep / f
        if not p.exists():
            continue
        run, ep_loss = None, None
        for raw in _texto(p).replace("\r", "\n").splitlines():
            m = re.search(r"Logging results to .*?runs/(\w+)", raw)
            if m:
                run = m.group(1)
                out[run] = {"epoca": [], "seg_loss": [], "box_loss": [], "mask_map50": [], "box_map50": []}
                continue
            if run is None:
                continue
            m = EPOCH.match(raw)
            if m:
                ep_loss = (int(m.group(1)), float(m.group(3)), float(m.group(4)))
                continue
            m = ALL.match(raw)
            if m and ep_loss is not None:
                r = out[run]
                if r["epoca"] and r["epoca"][-1] == ep_loss[0]:
                    continue  # evaluación final del mejor peso, no es una época nueva
                r["epoca"].append(ep_loss[0])
                r["box_loss"].append(ep_loss[1])
                r["seg_loss"].append(ep_loss[2])
                r["box_map50"].append(float(m.group(3)))
                r["mask_map50"].append(float(m.group(7)))
    return out


if __name__ == "__main__":
    for k, v in curvas().items():
        print(k, len(v["epoca"]), v["epoca"][:3], v["epoca"][-1], max(v["mask_map50"]))
