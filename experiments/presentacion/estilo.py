"""Estilo común: paleta con significado fijo, tipografía, diapositiva de resultado y guardado.

Colores (iguales en todas las figuras): azul = relato, turquesa = imagen, morado = forense, gris = fuente y sistemas
rivales, naranja = énfasis (un solo elemento por figura), verde, rojo y ámbar = Respaldado, Sospechoso y Evidencia
insuficiente. Títulos en Source Serif 4 y textos en Inter (presentacion/final/fuentes, licencia OFL).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "presentacion/final"
FONTS = OUT / "fuentes"

FONDO = "#FAF8F4"
TINTA = "#1F2328"
TINTA_2 = "#4A5560"
TINTA_3 = "#8A949E"
LINEA = "#D9D4CB"
CAJA = "#EFEBE4"

RELATO = "#4A7AB5"
IMAGEN = "#0F8B9E"
FORENSE = "#6A5AA6"
GRIS = "#8A949E"
GRIS_CLARO = "#C9CED3"
ENFASIS = "#E8590C"
VERDE = "#2F9E44"
ROJO = "#D6336C"
AMBAR = "#F2A100"

CLASE_COLOR = {"SUPPORTED": VERDE, "SUSPICIOUS": ROJO, "INSUFFICIENT": AMBAR}
CLASE_NOMBRE = {"SUPPORTED": "Respaldado", "SUSPICIOUS": "Sospechoso", "INSUFFICIENT": "Evidencia insuficiente"}
TIPO_COLOR = {"afirmacion": RELATO, "visual": IMAGEN, "trufor": FORENSE, "inpainting": FORENSE, "source": GRIS}
TIPO_NOMBRE = {"afirmacion": "afirmación", "visual": "observación visual", "trufor": "TruFor",
               "inpainting": "detector de inpainting", "source": "fuente"}

SISTEMAS = {"UAFEG_v2": "UAFEG", "UAFEG_sin_gate": "UAFEG sin gate", "LF_v2": "late fusion",
            "LF_v2_corregida": "late fusion corregida", "DS_v2": "DeepSets", "B1": "solo texto",
            "B2": "solo imagen", "B3": "solo forense", "B0": "reglas fijas"}
CONDICIONES = {"C0": "original", "C1": "relato contradice", "C2": "foto de otro vehículo", "C3": "copiar y pegar",
               "C4": "inpainting", "C5": "edición combinada", "C6": "sin relato", "C7": "sin foto",
               "C8": "control benigno", "C9": "foto borrosa", "C10": "edición nunca vista"}

SERIF = "Source Serif 4"
SANS = "Inter"
W_IN, H_IN, DPI = 6.4, 3.6, 300  # 1920 x 1080 px


def _fonts():
    for f in FONTS.glob("*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update({
        "font.family": [SANS, "DejaVu Sans"], "font.size": 6.5, "axes.titlesize": 7, "axes.labelsize": 6.5,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "axes.edgecolor": TINTA_3,
        "axes.labelcolor": TINTA_2, "xtick.color": TINTA_2, "ytick.color": TINTA_2, "text.color": TINTA,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
        "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
        "mathtext.fontset": "stix", "svg.fonttype": "none", "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titleweight": "semibold", "axes.titlecolor": TINTA,
    })


_fonts()


def num(x, d=3):
    """Número con punto decimal y signo menos tipográfico."""
    s = f"{x:.{d}f}"
    return s.replace("-", "−")


def signo(x, d=3):
    return ("+" if x >= 0 else "−") + f"{abs(x):.{d}f}"


def lienzo(w=W_IN, h=H_IN):
    fig = plt.figure(figsize=(w, h), dpi=DPI)
    return fig


def guardar(fig, nombre: str, carpeta: str = "") -> Path:
    d = OUT / carpeta if carpeta else OUT
    d.mkdir(parents=True, exist_ok=True)
    p = d / nombre
    fig.savefig(p.with_suffix(".png"), dpi=DPI)
    fig.savefig(p.with_suffix(".svg"))
    plt.close(fig)
    return p


def etiqueta(fig, texto, x=0.045, y=0.925, color=ENFASIS):
    fig.text(x, y, texto.upper(), fontsize=6.2, color=color, fontweight="semibold", family=SANS,
             va="center", ha="left")


def titulo(fig, texto, x=0.045, y=0.855, size=15):
    fig.text(x, y, texto, fontsize=size, family=SERIF, fontweight="semibold", color=TINTA, va="center", ha="left")


def pie(fig, seccion, n=None, nota=None):
    fig.text(0.045, 0.035, seccion, fontsize=5.2, color=TINTA_3, va="center")
    if nota:
        fig.text(0.045, 0.07, nota, fontsize=4.6, color=TINTA_3, va="center")
    if n is not None:
        fig.text(0.955, 0.035, str(n), fontsize=5.2, color=TINTA_3, va="center", ha="right")


def caja_hipotesis(fig, texto, rotulo="HIPÓTESIS", x=0.045, y=0.715, w=0.91, h=0.075):
    ax = fig.add_axes([x, y, w, h])
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.08", fc="white", ec=LINEA,
                                lw=0.5, transform=ax.transAxes, mutation_aspect=0.08))
    ax.text(0.012, 0.70, rotulo, fontsize=5.2, color=RELATO, fontweight="bold", va="center", transform=ax.transAxes)
    ax.text(0.012, 0.32, texto, fontsize=6.4, color=TINTA, va="center", transform=ax.transAxes)
    return ax


def tarjeta(fig, x, y, w, h, numero, texto, color=ENFASIS, fuente=None):
    ax = fig.add_axes([x, y, w, h])
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.05", fc=CAJA, ec="none",
                                transform=ax.transAxes, mutation_aspect=w / h * 0.56))
    ax.text(0.07, 0.74, numero, fontsize=12, color=color, fontweight="bold", va="center", transform=ax.transAxes)
    ax.text(0.07, 0.47, texto, fontsize=5.3, color=TINTA_2, va="top", transform=ax.transAxes, linespacing=1.25)
    if fuente:
        ax.text(0.07, 0.08, fuente, fontsize=3.6, color=TINTA_3, va="center", transform=ax.transAxes,
                family="DejaVu Sans Mono")
    return ax


VEREDICTO_COLOR = {"Se cumple": VERDE, "Parcial": AMBAR, "No se cumple": ROJO, "Diagnóstico": GRIS,
                   "Descriptivo": GRIS}


def veredicto(fig, rotulo, frase, x=0.045, y=0.115):
    c = VEREDICTO_COLOR.get(rotulo, GRIS)
    t = fig.text(x, y, f"  {rotulo}  ", fontsize=6.4, color="white", fontweight="bold", va="center",
                 bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc=c, ec="none"))
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text(bb.x1 + 0.012, y, frase, fontsize=6.4, color=TINTA, va="center")


def diapositiva(seccion_corta, titulo_hallazgo, hipotesis=None, rotulo_hipotesis="HIPÓTESIS"):
    """Lienzo 16:9 con etiqueta, título-hallazgo y caja de hipótesis. Devuelve (fig, y_top del área libre)."""
    fig = lienzo()
    etiqueta(fig, seccion_corta)
    titulo(fig, titulo_hallazgo)
    top = 0.80
    if hipotesis:
        caja_hipotesis(fig, hipotesis, rotulo_hipotesis)
        top = 0.69
    return fig, top


def marco_enfasis(ax, x0, y0, x1, y1, texto=None, lado="arriba"):
    """Borde naranja alrededor del caso clave, con una etiqueta corta."""
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=ENFASIS, lw=1.0, zorder=5, clip_on=False))
    if texto:
        if lado == "arriba":
            ax.text(x1, y1, f" {texto} ", fontsize=5.6, color="white", fontweight="bold", ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.5", fc=ENFASIS, ec="none"), zorder=6,
                    clip_on=False)
        else:
            ax.text(x1, (y0 + y1) / 2, f"  {texto}", fontsize=5.6, color=ENFASIS, fontweight="bold", ha="left",
                    va="center", zorder=6, clip_on=False)
