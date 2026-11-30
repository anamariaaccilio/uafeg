"""Cargador de datos: EvidencePackets del benchmark y test final externo SELLADO.

Particiones:
  train, validation   selección de modelos, hiperparámetros, calibración y umbrales
  test                test de desarrollo del benchmark v3: solo para la latencia
  test_final          test final externo (CarDD). Sellado: solo se lee con UAFEG_UNSEAL_TEST_FINAL=<motivo>,
                      y cada lectura se registra en results/test_access_log.json.
Cada acceso a test o test_final se registra (registro en results/test_access_log.json).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.evaluation.metrics import CLASS_ORDER
from src.schemas.packet import EvidencePacket
from uafeg.benchmark import canonical_repository
from uafeg.v2.encode import encode, stack
from uafeg.v2.graph import build_graph_v2

REPO_B = Path(__file__).resolve().parents[1]
_TAG = os.environ.get("UAFEG_V2_TAG", "")  # corridas de percepción perfecta: resultados aparte, en results/final/oraculo/<tag>
RESULTS = REPO_B / "results/final" / ("oraculo/" + _TAG if _TAG else "")
ART = REPO_B / "artifacts/v2" / _TAG
ACCESS_LOG = REPO_B / "results/test_access_log.json"
LOCK_FINAL = REPO_B / "benchmark_v2_test.lock.json"
LABEL_INDEX = {c: i for i, c in enumerate(CLASS_ORDER)}
DEV_SPLITS = ("train", "validation", "test")


def packets_dir() -> Path:
    return Path(os.environ.get("UAFEG_V2_PACKETS", canonical_repository() / "artifacts/packets/v2"))


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def log_access(split: str, purpose: str, extra: dict | None = None) -> None:
    log = json.loads(ACCESS_LOG.read_text()) if ACCESS_LOG.exists() else []
    if isinstance(log, dict):
        log = log.get("accesses", [log])
    log.append({"utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "version": "v2",
                "split": split, "nombre": "test de desarrollo (v3)" if split == "test" else "test final externo",
                "proposito": purpose, **(extra or {})})
    ACCESS_LOG.write_text(json.dumps(log, indent=1, ensure_ascii=False) + "\n")


def verify_packets() -> dict:
    man = json.loads((packets_dir() / "packets_manifest.json").read_text())
    for name, info in man["files"].items():
        if sha256(packets_dir() / name) != info["sha256"]:
            raise ValueError(f"packet file changed since it was built: {name}")
    return {"packets_manifest_sha256": sha256(packets_dir() / "packets_manifest.json"),
            "files": {k: v["sha256"] for k, v in man["files"].items()}}


@dataclass
class SplitV2:
    name: str
    graphs: list
    labels: np.ndarray
    meta: list[dict] = field(default_factory=list)
    enc: dict = field(default_factory=dict)

    def subset(self, keep) -> "SplitV2":
        idx = np.flatnonzero(keep)
        return SplitV2(self.name, [self.graphs[i] for i in idx], self.labels[idx], [self.meta[i] for i in idx],
                       {k: v[idx] for k, v in self.enc.items()})

    @property
    def conditions(self) -> np.ndarray:
        return np.array([m["condition"] for m in self.meta])

    @property
    def groups(self) -> np.ndarray:
        return np.array([m["source_image_id"] for m in self.meta])


def _read(split: str) -> list[EvidencePacket]:
    return [EvidencePacket.model_validate_json(linea) for linea in (packets_dir() / f"{split}.jsonl").read_text().splitlines()]


def load_split(split: str, use_trufor: bool = True, use_inpaint: bool = True, oracle: tuple[bool, bool] = (False, False),
               purpose: str | None = None) -> SplitV2:
    if split == "test_final":
        reason = os.environ.get("UAFEG_UNSEAL_TEST_FINAL")
        if not reason:
            raise PermissionError("test_final está sellado: solo se abre con un motivo explícito (UAFEG_UNSEAL_TEST_FINAL=<motivo>)")
        log_access("test_final", reason, {"lock_sha256": sha256(LOCK_FINAL)})
    elif split == "test":
        log_access("test", purpose or "comparación en el test de desarrollo")
    elif split not in DEV_SPLITS + ("train_aug",):
        raise ValueError(split)
    info = verify_packets()
    if split == "train_aug":
        info["files"]["train_aug.jsonl"] = sha256(packets_dir() / "train_aug.jsonl")
    from uafeg.v2.encode import ENCODE_VERSION
    key = f"{split}_e{ENCODE_VERSION}_t{int(use_trufor)}_i{int(use_inpaint)}_o{int(oracle[0])}{int(oracle[1])}_{info['files'][split + '.jsonl'][:12]}"
    cache = ART / "cache" / f"{key}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    graphs, labels, meta = [], [], []
    for p in _read(split):
        if oracle != (False, False):
            from uafeg.v2.oracle import oracle_packet
            p = oracle_packet(p, *oracle)
        graphs.append(build_graph_v2(p, use_trufor=use_trufor, use_inpaint=use_inpaint))
        c = p.claim
        labels.append(LABEL_INDEX.get(c.expected_label.value, -1))
        meta.append({"claim_id": c.claim_id, "source_image_id": c.source_image_id, "condition": c.condition,
                     "label": c.expected_label.value,
                     "subtype": (c.transformation.parameters or {}).get("subtype") if c.transformation else None})
    out = SplitV2(split, graphs, np.array(labels), meta, stack([encode(g) for g in graphs]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(out))
    return out


def concat(a: SplitV2, b: SplitV2) -> SplitV2:
    return SplitV2(a.name, a.graphs + b.graphs, np.concatenate([a.labels, b.labels]), a.meta + b.meta,
                   {k: np.concatenate([a.enc[k], b.enc[k]]) for k in a.enc})


def supervised(split: SplitV2) -> SplitV2:
    """Filas con etiqueta supervisada (sin C10)."""
    return split.subset(split.labels >= 0)
