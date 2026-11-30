"""Diagramas de la tesis en docs/diagramas/ (SVG y PNG a 300 dpi): arquitectura, secuencia de un reclamo,
despliegue y flujo human-in-the-loop. Etiquetas en español, sin códigos internos.

    python -m experiments.v2_diagrams
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs/diagramas"
INK, MUTED = "#1f2430", "#5b6170"
FILL = {"entrada": "#e8eef9", "especialista": "#eaf5ec", "grafo": "#fdf1e3", "decision": "#f6e8f3", "humano": "#eef0f2"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def box(ax, x, y, w, h, text, kind, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=FILL[kind], ec=INK, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=INK, fontweight="bold" if bold else "normal",
            wrap=True)


def arrow(ax, a, b, text=None, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, color=INK, lw=0.9))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, ha="center", va="bottom", color=MUTED, fontsize=8,
                bbox=dict(fc="white", ec="none", pad=1.5))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def arquitectura():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.2); ax.axis("off")
    box(ax, 0.2, 3.6, 1.6, 0.8, "Relato del\nasegurado", "entrada")
    box(ax, 0.2, 1.2, 1.6, 0.8, "Foto del\nvehículo", "entrada")
    sp = [(4.3, "Narrativo (NLI)\nafirmaciones, polaridad, u"), (3.2, "Calidad de la fuente q\n(resolución, nitidez,\nexposición)"),
          (2.1, "Detector de daño\n(YOLO11-seg)\nclase, máscara, confianza"), (1.0, "Forense (TruFor e\ninpainting v2)\npuntaje y mapa")]
    for y, t in sp:
        box(ax, 2.4, y - 0.35, 2.4, 0.75, t, "especialista")
    arrow(ax, (1.8, 4.0), (2.4, 4.3))
    for y in (3.2, 2.1, 1.0):
        arrow(ax, (1.8, 1.6), (2.4, y))
    box(ax, 5.3, 1.0, 2.2, 3.4, "Grafo de evidencia\n\nNodos\nafirmaciones,\nobservaciones, forense,\nfuente\n\nAristas\napoya, contradice,\ndesconoce, solapa\n(descalifica)", "grafo")
    for y, _ in sp:
        arrow(ax, (4.8, y), (5.3, min(max(y, 1.2), 4.2)))
    box(ax, 8.0, 3.2, 2.8, 1.1, "Gate aprendido por pieza\ng = σ(wᵀ[c, q, r, 1−u] + b)\ncon w ≥ 0 (monótono)", "grafo")
    box(ax, 8.0, 1.75, 2.8, 1.1, "Agregación residual\n(con gate, sin gate y\nrasgos del grafo)\ncabeza de boosting", "decision")
    box(ax, 8.0, 0.25, 2.8, 1.1, "Calibración y abstención\n(Learn then Test, α = 0.10)\nSupported / Suspicious /\nInsufficient / derivar", "decision")
    arrow(ax, (7.5, 3.4), (8.0, 3.7)); arrow(ax, (9.4, 3.2), (9.4, 2.85)); arrow(ax, (9.4, 1.75), (9.4, 1.35))
    arrow(ax, (7.5, 2.3), (8.0, 2.3))
    ax.text(5.5, 5.0, "Arquitectura de UAFEG", ha="center", fontsize=12, fontweight="bold", color=INK)
    save(fig, "arquitectura")


def secuencia():
    actors = ["Asegurado", "CLI o demo", "Especialistas", "Grafo y UAFEG", "Analista"]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    xs = [1 + 2 * i for i in range(5)]
    for x, a in zip(xs, actors):
        box(ax, x - 0.75, 5.3, 1.5, 0.5, a, "entrada", bold=True)
        ax.plot([x, x], [0.2, 5.3], color=MUTED, lw=0.7, ls="--")
    steps = [(0, 1, "relato + foto"), (1, 2, "texto e imagen"), (2, 1, "EvidencePacket (z, p, u, r, q, c, ℓ)"),
             (1, 3, "packet"), (3, 3, "grafo, gate g, agregación"), (3, 1, "probabilidades, U, decisión"),
             (1, 4, "reporte HTML (o derivación si U > τ)"), (4, 1, "decisión final del analista")]
    y = 4.9
    for a, b, t in steps:
        if a == b:
            ax.add_patch(FancyArrowPatch((xs[a], y), (xs[a] + 0.01, y - 0.35), connectionstyle="arc3,rad=-2.5",
                                         arrowstyle="-|>", mutation_scale=10, color=INK, lw=0.9))
            ax.text(xs[a] + 0.55, y - 0.18, t, fontsize=8, color=MUTED, va="center")
        else:
            arrow(ax, (xs[a], y), (xs[b], y), t)
        y -= 0.58
    ax.text(5, 5.95, "Secuencia de un reclamo", ha="center", fontsize=12, fontweight="bold", color=INK)
    save(fig, "secuencia_reclamo")


def despliegue():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.7); ax.axis("off")
    box(ax, 0.2, 0.3, 4.5, 3.6, "", "humano")
    ax.text(2.45, 3.65, "Equipo local del analista (CPU)", ha="center", fontweight="bold", color=INK)
    box(ax, 0.5, 2.5, 1.9, 0.8, "CLI `uafeg verify`", "decision")
    box(ax, 2.6, 2.5, 1.9, 0.8, "Demo web local\n(Streamlit)", "decision")
    box(ax, 0.5, 1.35, 4.0, 0.85, "Modelo congelado con especialistas, 1 semilla,\ncalibrador y umbrales (uafeg_v2_frozen.yaml)", "grafo")
    box(ax, 0.5, 0.45, 4.0, 0.7, "Herramienta de revisión (Streamlit)\ny un CSV por revisor", "humano")
    box(ax, 5.4, 0.3, 4.3, 3.6, "", "humano")
    ax.text(7.55, 3.65, "Entrenamiento (Kaggle, GPU T4)", ha="center", fontweight="bold", color=INK)
    box(ax, 5.7, 2.5, 3.7, 0.8, "Detector de daño (YOLO11-seg)\ny TruFor (inferencia)", "especialista")
    box(ax, 5.7, 1.4, 3.7, 0.8, "NLI del relato y auditoría\nautomática con MLLM", "especialista")
    box(ax, 5.7, 0.5, 3.7, 0.6, "Pesos y JSONL con SHA-256", "entrada")
    arrow(ax, (5.7, 0.8), (4.5, 1.75))
    ax.text(5.05, 1.05, "artefactos\nverificados", ha="center", va="center", color=MUTED, fontsize=8,
            bbox=dict(fc="white", ec="none", pad=1.5))
    ax.text(5.0, 4.4, "Despliegue", ha="center", fontsize=12, fontweight="bold", color=INK)
    save(fig, "despliegue")


def hitl():
    fig, ax = plt.subplots(figsize=(10.5, 3.8))
    ax.set_xlim(0, 10.5); ax.set_ylim(-0.75, 3.8); ax.axis("off")
    box(ax, 0.2, 1.4, 1.7, 1.0, "Reclamo\n(relato + foto)", "entrada")
    box(ax, 2.4, 1.4, 1.9, 1.0, "UAFEG calcula\nprobabilidades\ny U", "grafo")
    box(ax, 4.9, 2.4, 2.2, 0.9, "Si U ≤ τ, decisión\nautomática con\nexplicación", "decision")
    box(ax, 4.9, 0.4, 2.2, 0.9, "Si U > τ, se deriva\na un analista", "decision")
    box(ax, 7.7, 1.4, 2.5, 1.0, "El analista marca\netiqueta, utilidad de la\nexplicación y tiempo", "humano")
    arrow(ax, (1.9, 1.9), (2.4, 1.9)); arrow(ax, (4.3, 2.1), (4.9, 2.8)); arrow(ax, (4.3, 1.7), (4.9, 0.9))
    arrow(ax, (7.1, 0.85), (7.7, 1.6)); arrow(ax, (7.1, 2.85), (7.7, 2.2)); ax.text(7.75, 2.75, "muestreo para\nauditoría", color=MUTED, fontsize=8)
    ax.add_patch(FancyArrowPatch((8.95, 1.4), (3.35, 1.4), connectionstyle="arc3,rad=-0.38", arrowstyle="-|>",
                                 mutation_scale=11, color=INK, lw=0.9))
    ax.text(6.15, -0.62, "Las respuestas permiten medir acuerdo y kappa y ajustar τ en una versión futura", ha="center", color=MUTED, fontsize=8)
    ax.text(5.25, 3.6, "Flujo human-in-the-loop", ha="center", fontsize=12, fontweight="bold", color=INK)
    save(fig, "flujo_hitl")


if __name__ == "__main__":
    arquitectura(); secuencia(); despliegue(); hitl()
    print(sorted(p.name for p in OUT.iterdir()))
