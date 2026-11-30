"""UAFEG-v2: gate aprendido por tipo de especialista + agregación residual + rasgos del grafo.

Gate (D1): g_j = σ(w_tᵀ [c, q, r, 1-u] + b_t), un (w_t, b_t) por tipo de especialista t ∈ {afirmación,
visual, TruFor, inpainting}. Con ``monotone=True`` se usa w_t = softplus(ω_t) >= 0, de modo que más
cobertura, calidad, confiabilidad o certeza nunca bajan g. Se inicializa cerca de g ≈ 0.5.

Rama con gate, por afirmación i y observaciones visuales j:
  S_apoyo = Σ_j g_j p_support,  S_contra = Σ_j g_j p_contradiction,  S_desc = Σ_j g_j p_unknown,
  S_sim = Σ_j g_j sim_sem,  F_t = max_j g_T s_T IoU_T(j),  F_i = max_j g_I s_I IoU_I(j)
  y a nivel de reclamo: max y media (sobre afirmaciones presentes, ponderada por g de la afirmación),
  más g_T s_T y g_I s_I globales.
Agregación residual (D2): el clasificador recibe [rama con gate, rasgos sin gate, rasgos del grafo], así
que el gate solo puede sumar información (si g no ayuda, el clasificador usa la rama sin gate).

Variantes (ablaciones): gate="learned" | "fixed" (g = clip(c q r (1-u)), el de la v1) | "none" (sin rama
con gate); residual on/off; graph on/off; inpaint on/off (se apaga en los datos).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

N_GATED = 14


class UAFEGv2(nn.Module):
    def __init__(self, n_resid: int, n_graph: int, gate: str = "learned", monotone: bool = True,
                 residual: bool = True, graph: bool = True, hidden: int = 0, dropout: float = 0.0):
        super().__init__()
        self.gate_mode, self.monotone, self.use_resid, self.use_graph = gate, monotone, residual, graph
        if gate == "learned":
            self.w = nn.Parameter(torch.full((4, 4), -1.0))  # tipos x [c, q, r, 1-u]; softplus(-1) ≈ 0.31
            self.b = nn.Parameter(torch.full((4,), -0.6))
        d = (N_GATED if gate != "none" else 0) + (n_resid if residual else 0) + (n_graph if graph else 0)
        if d == 0:
            raise ValueError("el clasificador no tiene entradas")
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.head = (nn.Linear(d, 3) if hidden == 0 else
                     nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 3)))

    def gates(self, t: int, z: torch.Tensor) -> torch.Tensor:
        if self.gate_mode == "fixed":
            return (z[..., 0] * z[..., 1] * z[..., 2] * z[..., 3]).clamp(0, 1)
        w = F.softplus(self.w[t]) if self.monotone else self.w[t]
        return torch.sigmoid(z @ w + self.b[t])

    def gated_features(self, b: dict) -> torch.Tensor:
        gc = self.gates(0, b["claim_in"]) * b["claim_mask"]            # (B, A)
        gv = self.gates(1, b["vis_in"]) * b["vis_mask"]                # (B, V)
        gf = torch.stack([self.gates(2, b["for_in"][:, 0]), self.gates(3, b["for_in"][:, 1])], 1) * b["for_mask"]
        e = b["edge"]                                                  # (B, A, V, 6)
        gvv = gv[:, None, :]
        per = [(gvv * e[..., k]).sum(-1) for k in range(4)]            # S_apoyo, S_contra, S_desc, S_sim: (B, A)
        per.append((gvv * e[..., 4] * (gf[:, 0] * b["for_score"][:, 0])[:, None, None]).amax(-1))
        per.append((gvv * e[..., 5] * (gf[:, 1] * b["for_score"][:, 1])[:, None, None]).amax(-1))
        m = b["claim_mask"]
        w = gc / gc.sum(1, keepdim=True).clamp_min(1e-6)
        feats = []
        for s in per:
            feats.append((s * m - (1 - m) * 1e3).amax(1).clamp_min(0) * (m.sum(1) > 0))
            feats.append((s * w).sum(1))
        feats += [gf[:, 0] * b["for_score"][:, 0], gf[:, 1] * b["for_score"][:, 1]]
        return torch.stack(feats, 1)

    def inputs(self, b: dict) -> torch.Tensor:
        parts = []
        if self.gate_mode != "none":
            parts.append(self.gated_features(b))
        if self.use_resid:
            parts.append(b["resid"])
        if self.use_graph:
            parts.append(b["graph"])
        return torch.cat(parts, 1)

    def set_standardization(self, b: dict) -> None:
        with torch.no_grad():
            z = self.inputs(b)
            self.mu.copy_(z.mean(0))
            self.sd.copy_(z.std(0) + 1e-3)

    def forward(self, b: dict) -> torch.Tensor:
        return self.head((self.inputs(b) - self.mu) / self.sd)

    def gate_summary(self) -> dict:
        if self.gate_mode != "learned":
            return {"gate": self.gate_mode}
        w = F.softplus(self.w) if self.monotone else self.w
        names = ("afirmacion", "visual", "trufor", "inpainting")
        w = w.detach()
        return {n: {"w_c": float(w[i, 0]), "w_q": float(w[i, 1]), "w_r": float(w[i, 2]), "w_1mu": float(w[i, 3]),
                    "b": float(self.b[i].detach())} for i, n in enumerate(names)}
