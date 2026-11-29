"""Fase D: entrenamiento y selección en VALIDACIÓN de UAFEG-v2, sus rivales y sus ablaciones.

    python -m experiments.v2_train search          # rejilla por sistema, criterio NLL de validación (semilla 0)
    python -m experiments.v2_train train           # 5 semillas por sistema con la config elegida; guarda modelos
                                                   # y logits de validación y del test de DESARROLLO

Sistemas (todos con los mismos packets v2):
  UAFEG_v2        gate aprendido monótono + residual + rasgos del grafo
  UAFEG_sin_gate  sin rama con gate (residual + grafo)                          (rival "UAFEG sin gate v2")
  LF_v2           late fusion: B1 (relato), B2 (visual + fuente), B3 (TruFor + inpainting), pesos en validación
  DS_v2           DeepSets sobre los nodos del grafo v2 (B6 v2)
  Ablaciones: A_gate_fijo (g de la v1), A_sin_monotonia, A_sin_forense_v2, A_sin_grafo, A_sin_residual.
  (Sin consistencia de vehículo: NOT_APPLICABLE, el benchmark no trae foto de referencia.)
El test final NO se toca aquí: los modelos se guardan y solo experiments.v2_final los aplica.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.v2_data import ART, RESULTS, load_split, supervised, verify_packets
from uafeg.v2.encode import GRAPH_FEATURES
from uafeg.v2.model import UAFEGv2

RUNS = ART / "runs"
SEEDS = (0, 1, 2, 3, 4)
MAX_EPOCHS, PATIENCE, BATCH, WD = 150, 12, 256, 1e-4
UAFEG_SYSTEMS = {
    "UAFEG_v2": {},
    "UAFEG_sin_gate": {"gate": "none"},
    "A_gate_fijo": {"gate": "fixed"},
    "A_sin_monotonia": {"monotone": False},
    "A_sin_forense_v2": {"use_inpaint": False},
    "A_sin_grafo": {"graph": False},
    "A_sin_residual": {"residual": False},
}
UAFEG_GRID = [{"lr": lr, "hidden": h, "dropout": 0.1} for lr, h in itertools.product((1e-2, 3e-3), (0, 32))]
FLAT_GRID = [{"dropout": d, "lr": lr, "hidden": h} for d, lr, h in itertools.product((0.1, 0.3), (1e-3, 2e-3), (64, 128))]
DS_GRID = [{"dropout": d, "heads": 2, "pooling": "mean", "lr": lr, "dim": 64, "hidden": 64, "layers": 2}
           for d, lr in itertools.product((0.1, 0.3), (1e-3, 2e-3))]
FLAT_PARTS = {"B1": "text", "B2": "visual", "B3": "forensic"}


def set_seed(s):
    torch.manual_seed(s)
    np.random.seed(s)


def tens(enc: dict) -> dict:
    return {k: torch.tensor(v) for k, v in enc.items()}


def fit(model, fwd_train, n, y_tr, fwd_val, y_val, lr, seed):
    set_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WD)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
    best, state, bad, hist = float("inf"), None, 0, []
    gen = torch.Generator().manual_seed(seed)
    for _ in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=gen)
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            opt.zero_grad()
            loss = F.cross_entropy(fwd_train(idx), y_tr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(F.cross_entropy(fwd_val(), y_val))
        sched.step(v)
        hist.append(round(v, 5))
        if v < best - 1e-4:
            best, state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return model, {"best_val_nll": best, "epochs_run": len(hist), "val_nll_history": hist}


# ------------------------------------------------------------------ data
_CACHE: dict = {}


def data(use_inpaint=True, with_test=False):
    key = (use_inpaint, with_test)
    if key not in _CACHE:
        d = {"train": supervised(load_split("train", use_inpaint=use_inpaint)),
             "val": supervised(load_split("validation", use_inpaint=use_inpaint))}
        if with_test:
            d["test"] = load_split("test", use_inpaint=use_inpaint, purpose="v2: logits del test de desarrollo")
        _CACHE[key] = d
    return _CACHE[key]


# ------------------------------------------------------------------ UAFEG-v2 family
def run_uafeg(system, cfg, seed, with_test=False):
    spec = UAFEG_SYSTEMS[system]
    d = data(spec.get("use_inpaint", True), with_test)
    T = {k: tens(v.enc) for k, v in d.items()}
    set_seed(seed)
    model = UAFEGv2(n_resid=T["train"]["resid"].shape[1], n_graph=len(GRAPH_FEATURES), gate=spec.get("gate", "learned"),
                    monotone=spec.get("monotone", True), residual=spec.get("residual", True),
                    graph=spec.get("graph", True), hidden=cfg["hidden"], dropout=cfg["dropout"])
    model.set_standardization(T["train"])
    y_tr, y_val = torch.tensor(d["train"].labels), torch.tensor(d["val"].labels)
    sub = lambda b, idx: {k: v[idx] for k, v in b.items()}  # noqa: E731
    model, info = fit(model, lambda idx: model(sub(T["train"], idx)), len(y_tr), y_tr, lambda: model(T["val"]), y_val,
                      cfg["lr"], seed)
    info["gate"] = model.gate_summary()
    with torch.no_grad():
        logits = {k: model(T[k]).numpy() for k in T if k != "train"}
    return model, info, logits


# ------------------------------------------------------------------ flat baselines (late fusion v2)
def flat(split, part):
    from uafeg.thesis_graph import KIND_INDEX
    rows = []
    for g in split.graphs:
        x, kind = g.x, g.kind
        if part == "text":
            c = x[kind == KIND_INDEX["claim"]]
            rows.append(np.concatenate([[float(len(c) > 0), len(c) / 4.0], c[:, :17].mean(0) if len(c) else np.zeros(17)]))
        elif part == "visual":
            v, s = x[kind == KIND_INDEX["visual"]], x[kind == KIND_INDEX["source"]]
            best = np.zeros(8)
            for r in v:
                k = int(np.argmax(r[:8])); best[k] = max(best[k], r[8])
            vis = (np.concatenate([[1.0, len(v) / 10.0], best, [v[:, 9].mean()], v[:, 14:17].mean(0)]) if len(v)
                   else np.zeros(14))
            rows.append(np.concatenate([vis, [float(len(s) > 0)], s[0, :6] if len(s) else np.zeros(6)]))
        else:
            out = []
            for idx in (g.trufor_idx, g.inpaint_idx):
                out += [1.0, *x[idx, :4]] if idx is not None else [0.0] * 5
            rows.append(np.array(out))
    return np.stack(rows).astype(np.float32)


def run_flat(name, cfg, seed, with_test=False):
    from uafeg.models.batched import MLP
    d = data(True, with_test)
    X = {k: torch.tensor(flat(v, FLAT_PARTS[name])) for k, v in d.items()}
    mu, sd = X["train"].mean(0), X["train"].std(0) + 1e-6
    X = {k: (v - mu) / sd for k, v in X.items()}
    set_seed(seed)
    model = MLP(X["train"].shape[1], cfg["hidden"], cfg["dropout"])
    y_tr, y_val = torch.tensor(d["train"].labels), torch.tensor(d["val"].labels)
    model, info = fit(model, lambda idx: model(X["train"][idx]), len(y_tr), y_tr, lambda: model(X["val"]), y_val,
                      cfg["lr"], seed)
    model.eval()
    with torch.no_grad():
        logits = {k: model(X[k]).numpy() for k in X if k != "train"}
    info["standardization"] = {"mu": mu.tolist(), "sd": sd.tolist()}
    return model, info, logits


def run_ds(cfg, seed, with_test=False):
    from uafeg.models.batched import EvidenceModel, collate
    from uafeg.thesis_graph import NODE_KINDS
    d = data(True, with_test)
    full = {k: collate(v.graphs, use_edge_attributes=True) for k, v in d.items()}
    set_seed(seed)
    model = EvidenceModel("B6", n_kinds=len(NODE_KINDS), dim=cfg["dim"], hidden=cfg["hidden"], heads=cfg["heads"],
                          layers=cfg["layers"], dropout=cfg["dropout"], pooling=cfg["pooling"])
    y_tr, y_val = torch.tensor(d["train"].labels), torch.tensor(d["val"].labels)
    sub = lambda b, idx: {k: v[idx] for k, v in b.items()}  # noqa: E731
    model, info = fit(model, lambda idx: model(sub(full["train"], idx)), len(y_tr), y_tr, lambda: model(full["val"]),
                      y_val, cfg["lr"], seed)
    model.eval()
    with torch.no_grad():
        logits = {k: model(full[k]).numpy() for k in full if k != "train"}
    return model, info, logits


def run(system, cfg, seed, with_test=False):
    if system in UAFEG_SYSTEMS:
        return run_uafeg(system, cfg, seed, with_test)
    if system in FLAT_PARTS:
        return run_flat(system, cfg, seed, with_test)
    if system == "DS_v2":
        return run_ds(cfg, seed, with_test)
    raise ValueError(system)


GRIDS = {**{s: UAFEG_GRID for s in UAFEG_SYSTEMS}, **{s: FLAT_GRID for s in FLAT_PARTS}, "DS_v2": DS_GRID}


def cmd_search(args):
    torch.set_num_threads(args.threads)
    inputs = verify_packets()
    path = RESULTS / "hparam_search_v2.json"
    out = json.loads(path.read_text()) if path.exists() else {"all": {}, "selected": {}}
    for system in args.systems:
        rows = []
        for cfg in GRIDS[system]:
            t0 = time.time()
            _, info, _ = run(system, cfg, 0)
            rows.append({"config": cfg, "best_val_nll": info["best_val_nll"], "epochs": info["epochs_run"]})
            print(system, cfg, round(info["best_val_nll"], 4), f"{time.time() - t0:.0f}s", flush=True)
        out["all"][system] = rows
        out["selected"][system] = min(rows, key=lambda r: r["best_val_nll"])["config"]
    out.update({"criterio": "mínima NLL de validación (semilla 0)", "inputs": inputs})
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


def cmd_train(args):
    torch.set_num_threads(args.threads)
    sel = json.loads((RESULTS / "hparam_search_v2.json").read_text())["selected"]
    inputs = verify_packets()
    for system in args.systems:
        for seed in args.seeds:
            d = RUNS / system / f"seed{seed}"
            if (d / "record.json").exists() and not args.force:
                continue
            t0 = time.time()
            model, info, logits = run(system, sel[system], seed, with_test=True)
            d.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), d / "model.pt")
            np.savez(d / "logits.npz", **logits)
            (d / "record.json").write_text(json.dumps({"system": system, "seed": seed, "config": sel[system],
                                                        "training": info, "inputs": inputs,
                                                        "wall_seconds": round(time.time() - t0, 1)}, indent=1))
            print(system, seed, round(info["best_val_nll"], 4), f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    every = list(UAFEG_SYSTEMS) + list(FLAT_PARTS) + ["DS_v2"]
    for name in ("search", "train"):
        p = sub.add_parser(name)
        p.add_argument("--systems", nargs="+", default=every)
        p.add_argument("--threads", type=int, default=2)
        if name == "train":
            p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
            p.add_argument("--force", action="store_true")
    a = ap.parse_args()
    {"search": cmd_search, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------ aplicar modelos guardados a otra partición
def apply(system: str, seed: int, split) -> np.ndarray:
    """Logits de un modelo ya entrenado (artifacts/v2/runs) sobre una partición cargada con v2_data.load_split.
    No reentrena nada; lo usan experiments.v2_final (test final) y la CLI."""
    rec = json.loads((RUNS / system / f"seed{seed}" / "record.json").read_text())
    cfg, state = rec["config"], torch.load(RUNS / system / f"seed{seed}" / "model.pt", weights_only=True)
    if system in UAFEG_SYSTEMS:
        spec = UAFEG_SYSTEMS[system]
        T = tens(split.enc)
        model = UAFEGv2(n_resid=T["resid"].shape[1], n_graph=len(GRAPH_FEATURES), gate=spec.get("gate", "learned"),
                        monotone=spec.get("monotone", True), residual=spec.get("residual", True),
                        graph=spec.get("graph", True), hidden=cfg["hidden"], dropout=cfg["dropout"])
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            return model(T).numpy()
    if system in FLAT_PARTS:
        from uafeg.models.batched import MLP
        st = rec["training"]["standardization"]
        X = (torch.tensor(flat(split, FLAT_PARTS[system])) - torch.tensor(st["mu"])) / torch.tensor(st["sd"])
        model = MLP(X.shape[1], cfg["hidden"], cfg["dropout"])
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            return model(X).numpy()
    if system == "DS_v2":
        from uafeg.models.batched import EvidenceModel, collate
        from uafeg.thesis_graph import NODE_KINDS
        model = EvidenceModel("B6", n_kinds=len(NODE_KINDS), dim=cfg["dim"], hidden=cfg["hidden"], heads=cfg["heads"],
                              layers=cfg["layers"], dropout=cfg["dropout"], pooling=cfg["pooling"])
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            return model(collate(split.graphs, use_edge_attributes=True)).numpy()
    raise ValueError(system)
