"""Animaciones de la presentación con casos reales del test final (results/final/figuras_datos.json).

    python -m experiments.presentacion.animaciones [anim_01_motivacion ...]

Cada animación se dibuja cuadro a cuadro con matplotlib y se codifica con ffmpeg en MP4 1080p, GIF en bucle
(hasta 8 MB) y una tira PNG de fotogramas clave para el informe en PDF. Todos los valores (g, c, q, r, u, S_apoyo,
probabilidades, U, τ, detecciones y máscaras) son los del caso real; no se inventa ninguno.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from PIL import Image

from experiments.presentacion import datos as D
from experiments.presentacion import estilo as S
from experiments.presentacion.estilo import (AMBAR, CAJA, ENFASIS, FORENSE, GRIS, IMAGEN, LINEA, RELATO, ROJO, TINTA,
                                             TINTA_2, TINTA_3, VERDE)
from uafeg.thesis_graph import decode_mask

FPS = 20
CARPETA = S.OUT / "animaciones"
OSCURO = "#0F1626"


# ---------------------------------------------------------------- utilidades
def ease(x):
    x = float(np.clip(x, 0, 1))
    return x * x * (3 - 2 * x)


def fase(t, a, b):
    return ease((t - a) / (b - a)) if b > a else float(t >= a)


def casos():
    return D.figuras_datos()["casos"]["por_condicion"]


_IMG = {}


def foto(caso, borrosa=False):
    key = (caso["claim_id"], borrosa)
    if key not in _IMG:
        _IMG[key] = np.asarray(Image.open(D.ruta_a(caso["image_path"])).convert("RGB"))
    return _IMG[key]


def mascara(enc):
    m = decode_mask(enc)
    return None if m is None else m


def render(nombre, dibujar, dur, claves, fondo=S.FONDO):
    """Dibuja `dur` segundos a FPS y escribe MP4, GIF y la tira de fotogramas clave."""
    import os
    if os.environ.get("ANIM_PREVIEW"):  # solo los fotogramas clave en una carpeta temporal, para revisar el diseño
        out = Path(os.environ["ANIM_PREVIEW"])
        out.mkdir(parents=True, exist_ok=True)
        fig = S.lienzo()
        ims = []
        for k in claves:
            fig.clf()
            fig.set_facecolor(fondo)
            dibujar(fig, k)
            fig.canvas.draw()
            ims.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        w, h = 960, 540
        hoja = Image.new("RGB", (w * 2, h * ((len(ims) + 1) // 2)), "white")
        for k, im in enumerate(ims):
            hoja.paste(im.resize((w, h)), ((k % 2) * w, (k // 2) * h))
        hoja.save(out / f"{nombre}.jpg", quality=85)
        return
    CARPETA.mkdir(parents=True, exist_ok=True)
    mp4 = CARPETA / f"{nombre}.mp4"
    fig = S.lienzo()
    fig.set_facecolor(fondo)
    W, H = int(S.W_IN * S.DPI), int(S.H_IN * S.DPI)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                           "-preset", "medium", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    n = int(dur * FPS)
    keys = {int(round(k * FPS)): k for k in claves}
    frames_clave = []
    for i in range(n):
        fig.clf()
        fig.set_facecolor(fondo)
        dibujar(fig, i / FPS)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        ff.stdin.write(buf.tobytes())
        if i in keys:
            frames_clave.append(Image.fromarray(buf[..., :3].copy()))
    ff.stdin.close()
    ff.wait()
    import matplotlib.pyplot as plt
    plt.close(fig)
    # GIF: paleta propia, 960 px, 12 fps; si pasa de 8 MB se baja a 800 px y 10 fps
    gif = CARPETA / f"{nombre}.gif"
    for ancho, fps in ((960, 12), (800, 10), (720, 8)):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                        f"fps={fps},scale={ancho}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
                        f"[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0", str(gif)], check=True)
        if gif.stat().st_size <= 8 * 1024 * 1024:
            break
    # tira de fotogramas clave
    if frames_clave:
        w, h = 960, 540
        tira = Image.new("RGB", (w * len(frames_clave) + 24 * (len(frames_clave) - 1), h), "white")
        for k, im in enumerate(frames_clave):
            tira.paste(im.resize((w, h), Image.LANCZOS), (k * (w + 24), 0))
        tira.save(CARPETA / f"{nombre}_tira.png")
    print(nombre, f"{n} cuadros", f"gif {gif.stat().st_size / 1e6:.1f} MB", flush=True)


def encabezado(fig, etq, tit, color=ENFASIS, oscuro=False):
    S.etiqueta(fig, etq, color=color)
    fig.text(0.045, 0.855, tit, fontsize=15, family=S.SERIF, fontweight="semibold",
             color="white" if oscuro else TINTA, va="center")


def pildora(fig_or_ax, x, y, texto, color, size=6.4, alpha=1.0, transform=None, ha="left"):
    kw = dict(fontsize=size, color="white", fontweight="bold", va="center", ha=ha, alpha=alpha,
              bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc=color, ec="none", alpha=alpha))
    if transform is not None:
        kw["transform"] = transform
    return fig_or_ax.text(x, y, texto, **kw)


DEC_COLOR = {"SUPPORTED": VERDE, "SUSPICIOUS": ROJO, "INSUFFICIENT": AMBAR, "derivado a revisión": GRIS}
DEC_NOMBRE = {"SUPPORTED": "Respaldado", "SUSPICIOUS": "Sospechoso", "INSUFFICIENT": "Evidencia insuficiente",
              "derivado a revisión": "derivado a revisión"}


# ---------------------------------------------------------------- 1. motivación
def anim_01_motivacion():
    nube = D.figuras_datos()["nube"]
    P = np.array(nube["p"])
    y = np.array(nube["etiqueta"])
    clases = nube["clases"]
    rng = np.random.default_rng(1)
    centros = {"SUPPORTED": np.array([5.0, 5.0]), "SUSPICIOUS": np.array([5.3, 3.05]), "INSUFFICIENT": np.array([5.0, 1.1])}
    C = np.stack([centros[c] for c in clases])
    w = P ** 3
    w = w / w.sum(1, keepdims=True)
    fin = w @ C + rng.normal(0, 0.23, (len(P), 2))
    ini = np.array([1.0, 3.1]) + rng.normal(0, [0.35, 0.65], (len(P), 2))
    ctrl = np.c_[np.full(len(P), 3.0), ini[:, 1] * 0.4 + fin[:, 1] * 0.6 + rng.normal(0, 0.8, len(P))]
    retraso = rng.uniform(0, 3.5, len(P))
    col = np.array([S.CLASE_COLOR[clases[k]] for k in y])
    cuenta = {c: int((P.argmax(1) == k).sum()) for k, c in enumerate(clases)}

    def icono(ax, x, yy, tipo, alpha):
        ax.add_patch(FancyBboxPatch((x, yy - 0.42), 1.2, 0.84, boxstyle="round,pad=0,rounding_size=0.08", fc="white",
                                    ec=S.CLASE_COLOR[tipo], lw=0.8, alpha=alpha))
        cx, cy = x + 0.6, yy - 0.05
        a = alpha * (0.35 if tipo == "INSUFFICIENT" else 1)
        ax.add_patch(FancyBboxPatch((cx - 0.4, cy - 0.1), 0.8, 0.2, boxstyle="round,pad=0,rounding_size=0.04", fc=IMAGEN,
                                    ec="none", alpha=a))
        ax.add_patch(Rectangle((cx - 0.2, cy + 0.08), 0.42, 0.14, fc=IMAGEN, ec="none", alpha=a))
        for dx in (-0.24, 0.24):
            ax.add_patch(Circle((cx + dx, cy - 0.12), 0.06, fc="white", ec=IMAGEN, lw=0.5, alpha=a))
        if tipo == "SUPPORTED":
            ax.plot([cx + 0.05, cx + 0.15, cx + 0.1, cx + 0.22], [cy, cy + 0.05, cy - 0.02, cy + 0.04], color=ROJO, lw=0.8, alpha=alpha)
        if tipo == "SUSPICIOUS":
            ax.add_patch(Rectangle((cx - 0.05, cy - 0.1), 0.3, 0.2, fc=FORENSE, ec="none", alpha=0.75 * alpha))

    def dibujar(fig, t):
        encabezado(fig, "Motivación", "Cada reclamo cae en una de tres decisiones")
        ax = fig.add_axes([0.02, 0.07, 0.62, 0.72])
        ax.set_xlim(0, 9.5)
        ax.set_ylim(0, 6.2)
        ax.set_axis_off()
        ax.add_patch(Circle((1.0, 3.1), 1.0, fc="#E3E8F4", ec="none", alpha=0.8))
        ax.text(1.0, 1.75, "reclamos que llegan\n(relato y foto)", ha="center", fontsize=5.4, color=TINTA_2, va="top")
        # trayectorias de fondo
        if t < 9:
            for k in range(0, len(P), 45):
                s = np.linspace(0, 1, 30)
                pts = ((1 - s) ** 2)[:, None] * ini[k] + (2 * (1 - s) * s)[:, None] * ctrl[k] + (s ** 2)[:, None] * fin[k]
                ax.plot(pts[:, 0], pts[:, 1], color=TINTA_3, lw=0.3, alpha=0.25)
        u = np.clip((t - 0.8 - retraso) / 3.2, 0, 1)
        u = u * u * (3 - 2 * u)
        pos = ((1 - u) ** 2)[:, None] * ini + (2 * (1 - u) * u)[:, None] * ctrl + (u ** 2)[:, None] * fin
        c = np.where(u[:, None] > 0.6, 1, 0)
        colores = [col[k] if c[k] else "#8C7AA0" for k in range(len(P))]
        ax.scatter(pos[:, 0], pos[:, 1], s=2.2, c=colores, lw=0, alpha=0.85)
        a = fase(t, 7.2, 8.4)
        for k, cl in enumerate(clases):
            x0, y0 = centros[cl]
            ax.add_patch(Circle((x0, y0), 0.75, fc=S.CLASE_COLOR[cl], ec="none", alpha=0.07 * a))
            icono(ax, x0 + 1.0, y0, cl, a)
            ax.text(x0 + 2.35, y0 + 0.15, S.CLASE_NOMBRE[cl], fontsize=6.2, color=S.CLASE_COLOR[cl], alpha=a,
                    fontweight="bold", va="center")
            ax.text(x0 + 2.35, y0 - 0.2, f"{cuenta[cl]} de {len(P)}", fontsize=5.2, color=TINTA_2, alpha=a, va="center")
        ax.text(3.2, 6.05, "cada punto es un reclamo real del test final", fontsize=5.2, color=ENFASIS, alpha=fase(t, 1, 2))
        # texto lateral
        b = fase(t, 0.3, 1.3)
        fig.text(0.665, 0.70, "EL PROBLEMA", fontsize=5.6, color=RELATO, fontweight="bold", alpha=b)
        fig.text(0.665, 0.655, "Una aseguradora recibe relatos y fotos\ny debe decidir si el reclamo se sostiene.",
                 fontsize=6.2, color=TINTA, va="top", alpha=b, linespacing=1.35)
        b = fase(t, 3.5, 4.5)
        fig.text(0.665, 0.53, "LA DIFICULTAD", fontsize=5.6, color=RELATO, fontweight="bold", alpha=b)
        fig.text(0.665, 0.485, "Las fotos pueden ser de otro auto, estar\neditadas o verse mal, y el relato puede\nno coincidir con lo que se ve.",
                 fontsize=6.2, color=TINTA, va="top", alpha=b, linespacing=1.35)
        b = fase(t, 7.5, 8.5)
        fig.text(0.665, 0.33, "LO QUE MUESTRA", fontsize=5.6, color=RELATO, fontweight="bold", alpha=b)
        fig.text(0.665, 0.285, "Posición según las probabilidades de UAFEG;\ncolor según la etiqueta verdadera. Los\npuntos mezclados son los errores.",
                 fontsize=6.2, color=TINTA, va="top", alpha=b, linespacing=1.35)
        S.pie(fig, "01 · Motivación")

    render("anim_01_motivacion", dibujar, 12, [0.6, 2.6, 4.4, 8.2, 11.5])


# ---------------------------------------------------------------- 2. pipeline
def _mostrar_foto(ax, caso, dets_alpha=0.0, tru_alpha=0.0, inp_alpha=0.0, borrosa=False):
    img = foto(caso)
    ax.imshow(img)
    ax.set_axis_off()
    Hh, Ww = img.shape[:2]
    if dets_alpha > 0:
        for d in caso["detecciones"]:
            m = mascara(d["mask_64x48"])
            if m is not None:
                ax.imshow(np.ma.masked_where(~m, m), cmap=_cmap(IMAGEN), alpha=0.55 * dets_alpha, extent=(0, Ww, Hh, 0),
                          interpolation="nearest")
            x0, y0, x1, y1 = d["bbox_norm"]
            ax.add_patch(Rectangle((x0 * Ww, y0 * Hh), (x1 - x0) * Ww, (y1 - y0) * Hh, fill=False, ec=IMAGEN, lw=0.9,
                                   alpha=dets_alpha))
            ax.text(x0 * Ww + 4, y0 * Hh + 4, f"{d['clase']} {d['confianza']:.2f}", fontsize=4.2, color="white",
                    va="top", alpha=dets_alpha, bbox=dict(fc=IMAGEN, ec="none", pad=0.8, alpha=0.85 * dets_alpha))
    for key, a in (("trufor", tru_alpha), ("inpainting", inp_alpha)):
        if a > 0 and caso[key]:
            m = mascara(caso[key]["mask_64x48"])
            if m is not None:
                ax.imshow(np.ma.masked_where(~m, m), cmap=_cmap(FORENSE), alpha=0.6 * a, extent=(0, Ww, Hh, 0),
                          interpolation="nearest")


def _cmap(color):
    from matplotlib.colors import ListedColormap
    return ListedColormap([color])


def anim_02_pipeline():
    caso = casos()["C4"]
    a0 = caso["afirmaciones"][0]
    d0 = caso["detecciones"][0]
    nodo = {n["tipo"]: n for n in caso["nodos"]}
    p = caso["probabilidades"]

    def ficha(fig, x, y, titulo, color, campos, alpha):
        ax = fig.add_axes([x, y, 0.2, 0.034 + 0.03 * len(campos)])
        ax.set_axis_off()
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.06", fc="white", ec=color, lw=0.8,
                                    alpha=alpha, transform=ax.transAxes, mutation_aspect=0.3))
        n = len(campos) + 1
        ax.text(0.05, 1 - 0.5 / n, titulo, fontsize=5.2, color=color, fontweight="bold", va="center", alpha=alpha,
                family="DejaVu Sans Mono", transform=ax.transAxes)
        for i, (k, v) in enumerate(campos):
            yy = 1 - (i + 1.5) / n
            ax.text(0.05, yy, k, fontsize=4.6, color=TINTA_2, va="center", alpha=alpha, family="DejaVu Sans Mono",
                    transform=ax.transAxes)
            ax.text(0.95, yy, v, fontsize=4.6, color=TINTA, va="center", ha="right", alpha=alpha,
                    family="DejaVu Sans Mono", transform=ax.transAxes)

    def dibujar(fig, t):
        pasos = ["relato", "detecciones", "mapa forense", "fichas", "decisión"]
        k = min(4, int(t // 2.4))
        encabezado(fig, f"Método · Paso {k + 1} de 5", "Un reclamo real recorre el sistema")
        for i, nom in enumerate(pasos):
            on = i <= k
            fig.text(0.045 + i * 0.13, 0.755, f"{i + 1}  {nom}", fontsize=5.4, color=ENFASIS if i == k else (TINTA if on else TINTA_3),
                     fontweight="bold" if i == k else "normal")
        # relato
        fig.text(0.045, 0.69, "Relato", fontsize=5.4, color=TINTA_3)
        texto = caso["relato"]
        a1 = fase(t, 0.3, 1.5)
        palabra = "rayones"
        i0 = texto.find(palabra)
        fig.text(0.045, 0.645, "«" + texto + "»", fontsize=7.5, family=S.SERIF, style="italic", color=TINTA)
        if i0 >= 0 and a1 > 0:
            fig.text(0.045, 0.595, f"afirmación: {a0['tipo']}, {a0['polaridad']}, u = {a0['u']:.3f}", fontsize=5.4,
                     color="white", alpha=a1, va="baseline",
                     bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.6", fc=RELATO, ec="none", alpha=a1))
        ax = fig.add_axes([0.045, 0.10, 0.40, 0.46])
        _mostrar_foto(ax, caso, dets_alpha=fase(t, 2.4, 3.6), tru_alpha=fase(t, 4.8, 5.8) * (1 - 0.6 * fase(t, 6.2, 7.0)),
                      inp_alpha=fase(t, 5.6, 6.6))
        if t > 4.8:
            fig.text(0.045, 0.072, f"morado = región editada según TruFor ({caso['trufor']['score']:.2f}) e inpainting ({caso['inpainting']['score']:.2f})",
                     fontsize=4.8, color=FORENSE, alpha=fase(t, 4.8, 5.8))
        elif t > 2.4:
            fig.text(0.045, 0.072, f"turquesa = {len(caso['detecciones'])} detecciones de YOLO11 con su clase y confianza",
                     fontsize=4.8, color=IMAGEN, alpha=fase(t, 2.4, 3.4))
        # fichas
        f = [fase(t, 7.2 + 0.35 * i, 7.9 + 0.35 * i) for i in range(4)]
        ficha(fig, 0.48, 0.41, "afirmación", RELATO, [("tipo", a0["tipo"]), ("p_entail", f"{a0['p'][0]:.3f}"),
                                                       ("u", f"{a0['u']:.3f}"), ("g", f"{nodo['afirmacion']['g']:.3f}")], f[0])
        ficha(fig, 0.72, 0.41, "observación visual", IMAGEN, [("clase", d0["clase"]), ("confianza", f"{d0['confianza']:.3f}"),
                                                              ("q región", f"{d0['calidad_region']:.3f}" if d0["calidad_region"] is not None else "n/d"),
                                                              ("g", f"{max(n['g'] for n in caso['nodos'] if n['tipo'] == 'visual'):.3f}")], f[1])
        ficha(fig, 0.48, 0.215, "TruFor", FORENSE, [("score", f"{caso['trufor']['score']:.3f}"), ("u", f"{caso['trufor']['u']:.3f}"),
                                                   ("r", f"{caso['trufor']['r']:.3f}"), ("g", f"{nodo['trufor']['g']:.3f}")], f[2])
        ficha(fig, 0.72, 0.215, "inpainting", FORENSE, [("score", f"{caso['inpainting']['score']:.3f}"), ("u", f"{caso['inpainting']['u']:.3f}"),
                                                       ("r", f"{caso['inpainting']['r']:.3f}"), ("g", f"{nodo['inpainting']['g']:.3f}")], f[3])
        # decisión
        d = fase(t, 9.8, 10.8)
        if d > 0:
            ax2 = fig.add_axes([0.62, 0.065, 0.18, 0.13])
            ax2.set_xlim(0, 1)
            ax2.set_ylim(-0.5, 2.6)
            ax2.set_axis_off()
            for i, cl in enumerate(("SUPPORTED", "SUSPICIOUS", "INSUFFICIENT")):
                v = p[cl] * d
                ax2.barh(2 - i, v, color=S.CLASE_COLOR[cl], height=0.6)
                ax2.text(-0.01, 2 - i, S.CLASE_NOMBRE[cl], ha="right", va="center", fontsize=5, color=TINTA_2)
                ax2.text(v + 0.01, 2 - i, f"{p[cl]:.3f}", va="center", fontsize=5, color=TINTA, alpha=d)
            pildora(fig, 0.875, 0.15, DEC_NOMBRE[caso["decision"]], DEC_COLOR[caso["decision"]], alpha=fase(t, 10.8, 11.4), size=7, ha="center")
            fig.text(0.875, 0.095, f"U = {caso['U']:.3f} ≤ τ = {caso['tau_ltt']:.3f}", fontsize=5.4, color=TINTA_2, ha="center",
                     alpha=fase(t, 10.8, 11.4))
        S.pie(fig, f"03 · Método · reclamo {caso['claim_id']} (inpainting) del test final")

    render("anim_02_pipeline", dibujar, 14, [1.5, 3.8, 6.4, 9.0, 12.5])


# ---------------------------------------------------------------- 3. grafo 3D
def _layout3d(caso, seed=0):
    import networkx as nx
    G = nx.Graph()
    for n in caso["nodos"]:
        G.add_node(n["id"])
    for e in caso["aristas"]:
        G.add_edge(e["de"], e["a"])
    pos = nx.spring_layout(G, dim=3, seed=seed, k=0.9)
    P = np.array([pos[n["id"]] for n in caso["nodos"]])
    P = (P - P.mean(0)) / np.abs(P).max()
    return P


def anim_03_grafo_3d():
    caso = casos()["C4"]
    nodos = caso["nodos"]
    P = _layout3d(caso)
    idx = {n["id"]: k for k, n in enumerate(nodos)}
    tcol = {"afirmacion": RELATO, "visual": "#17B3C7", "trufor": "#8E7DD6", "inpainting": "#8E7DD6", "source": "#9AA4AE"}
    ecol = {"support": "#3FCB63", "contradiction": "#FF4D7A", "overlap": "#B8BEC6", "unknown": "#5B6573", "evidence_for": "#3A4556"}
    S_ap = caso["por_afirmacion"][0]["S_apoyo"]
    S_co = caso["por_afirmacion"][0]["S_contra"]
    p = caso["probabilidades"]
    pasos = ["1 · nodos", "2 · relaciones", "3 · gate", "4 · agregación", "5 · decisión"]

    def dibujar(fig, t):
        k = min(4, int(t // 2.6))
        encabezado(fig, "Método · El grafo de evidencia", "La evidencia se conecta, se pesa y se suma")
        panel = fig.add_axes([0.045, 0.30, 0.91, 0.50])
        panel.set_axis_off()
        panel.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.03", fc=OSCURO, ec="none",
                                       transform=panel.transAxes, mutation_aspect=0.5))
        ax = fig.add_axes([0.17, 0.305, 0.45, 0.49], projection="3d")
        ax.set_facecolor((0, 0, 0, 0))
        ax.patch.set_alpha(0)
        ax.set_axis_off()
        ax.view_init(elev=18, azim=25 + t * 9)
        ax.set_xlim(-0.75, 0.75)
        ax.set_ylim(-0.75, 0.75)
        ax.set_zlim(-0.75, 0.75)
        ax.set_box_aspect((1, 1, 0.8))
        a_n = fase(t, 0.2, 1.6)
        a_e = fase(t, 2.6, 3.8)
        a_g = fase(t, 5.2, 6.6)
        for e in caso["aristas"]:
            i, j = idx[e["de"]], idx[e["a"]]
            rel = e["relacion"]
            ls = (0, (3, 2)) if rel == "overlap" else "-"
            lw = 1.4 if rel in ("support", "contradiction") else (1.0 if rel == "overlap" else 0.5)
            ax.plot(*zip(P[i], P[j]), color=ecol[rel], lw=lw, ls=ls, alpha=a_e)
        if k >= 3:
            pulse = fase(t, 7.8, 9.4)
            ci = next(q for q, n in enumerate(nodos) if n["tipo"] == "afirmacion")
            for q, n in enumerate(nodos):
                if n["tipo"] == "visual":
                    x = P[q] + (P[ci] - P[q]) * pulse
                    ax.scatter(*x, s=8, color="#3FCB63", alpha=1 - 0.6 * pulse, depthshade=False)
        for q, n in enumerate(nodos):
            g = n["g"] if n["g"] is not None else 0.35
            size = 90 * (1 - a_g) + (40 + 260 * g ** 2) * a_g if n["tipo"] != "source" else 60
            ax.scatter(*P[q], s=size * a_n, color=tcol[n["tipo"]], edgecolor="white", linewidth=0.4, alpha=a_n,
                       depthshade=False)
            if a_g > 0.5 and n["g"] is not None and n["tipo"] != "visual":
                ax.text(*(P[q] + np.array([0.05, 0.05, 0.16])), f"g {n['g']:.2f}", color="white", fontsize=4.6, alpha=a_g)
        fig.text(0.33, 0.325, pasos[k], color="white", fontsize=7, fontweight="bold", ha="center")
        # leyenda en el panel
        ly = 0.74
        for tipo, nom in (("afirmacion", "afirmación"), ("visual", "observación visual"), ("trufor", "forense"), ("source", "fuente")):
            fig.text(0.075, ly, "●", color=tcol[tipo], fontsize=7, alpha=a_n, va="center")
            fig.text(0.09, ly, nom, color="white", fontsize=5.2, alpha=a_n, va="center")
            ly -= 0.04
        ly -= 0.02
        for rel, nom in (("support", "apoya"), ("contradiction", "contradice"), ("overlap", "descalifica")):
            fig.text(0.075, ly, "—" if rel != "overlap" else "‒ ‒", color=ecol[rel], fontsize=7, alpha=a_e, va="center",
                     fontweight="bold")
            fig.text(0.098, ly, nom, color="white", fontsize=5.2, alpha=a_e, va="center")
            ly -= 0.04
        # panel derecho: valores del paso
        x0 = 0.66
        if k >= 2:
            fig.text(x0, 0.74, "gate de cada nodo", color="#C7CDD6", fontsize=5.4, alpha=a_g)
            gv = [n["g"] for n in nodos if n["tipo"] == "visual"]
            filas = [("afirmación", "afirmacion", f"{next(n['g'] for n in nodos if n['tipo'] == 'afirmacion'):.3f}"),
                     (f"observaciones visuales ({len(gv)})", "visual", f"{min(gv):.3f} a {max(gv):.3f}"),
                     ("TruFor", "trufor", f"{next(n['g'] for n in nodos if n['tipo'] == 'trufor'):.3f}"),
                     ("detector de inpainting", "inpainting", f"{next(n['g'] for n in nodos if n['tipo'] == 'inpainting'):.3f}")]
            for i, (nom, tp, v) in enumerate(filas):
                fig.text(x0, 0.70 - i * 0.04, nom, color=tcol[tp], fontsize=5.4, alpha=a_g)
                fig.text(x0 + 0.27, 0.70 - i * 0.04, v, color="white", fontsize=5.4, alpha=a_g, ha="right")
        if k >= 3:
            a = fase(t, 7.8, 9.0)
            fig.text(x0, 0.50, f"S_apoyo = {S_ap * a:.2f}    S_contra = {S_co * a:.2f}", color="#3FCB63", fontsize=6, alpha=a)
        if k >= 4:
            a = fase(t, 10.4, 11.4)
            fig.text(x0, 0.45, f"P(Sospechoso) = {p['SUSPICIOUS']:.3f}", color="white", fontsize=6, alpha=a)
            pildora(fig, x0, 0.39, DEC_NOMBRE[caso["decision"]], DEC_COLOR[caso["decision"]], alpha=a, size=6.4)
            fig.text(x0 + 0.10, 0.39, "los forenses marcan la región editada", color="#C7CDD6", fontsize=4.8, alpha=a,
                     va="center")
        # ecuaciones
        fig.text(0.09, 0.21, r"$g_j=\sigma\left(w_t^\top\,[\,c_j,\ q_j,\ r_j,\ 1-u_j\,]+b_t\right)$", fontsize=9.5, color=TINTA)
        fig.text(0.47, 0.21, "cobertura, calidad, confiabilidad y certeza", fontsize=5.2, color=TINTA_3, va="center")
        fig.text(0.09, 0.135, r"$S^{\,\mathrm{apoyo}}_i=\sum_j g_j\,p^{\,\mathrm{apoya}}_{ij}\qquad S^{\,\mathrm{contra}}_i=\sum_j g_j\,p^{\,\mathrm{contradice}}_{ij}$",
                 fontsize=9.5, color=TINTA)
        fig.text(0.62, 0.135, "agregación por afirmación", fontsize=5.2, color=TINTA_3, va="center")
        S.pie(fig, f"03 · Método · reclamo {caso['claim_id']} (inpainting); tamaño del nodo = g real")

    render("anim_03_grafo_3d", dibujar, 14, [1.5, 4.0, 6.8, 9.4, 12.8])


# ---------------------------------------------------------------- 4. gate
def anim_04_gate():
    nit, bor = casos()["C0"], casos()["C9"]

    def columna(fig, x, caso, titulo, t):
        fig.text(x, 0.75, titulo, fontsize=7, fontweight="semibold", color=TINTA)
        ax = fig.add_axes([x, 0.47, 0.20, 0.25])
        ax.imshow(foto(caso))
        ax.set_axis_off()
        fig.text(x, 0.445, f"calidad de la foto q = {caso['calidad_q']:.3f}", fontsize=5, color=GRIS)
        fig.text(x, 0.42, f"observaciones visuales: {sum(n['tipo'] == 'visual' for n in caso['nodos'])}", fontsize=5,
                 color=IMAGEN)
        tru = next(n for n in caso["nodos"] if n["tipo"] == "trufor")
        bx = fig.add_axes([x + 0.205, 0.47, 0.20, 0.25])
        bx.set_xlim(-0.28, 1.15)
        bx.set_ylim(-0.7, 4.6)
        bx.set_axis_off()
        vals = [("c", tru["c"]), ("q", tru["q"]), ("r", tru["r"]), ("1 − u", 1 - tru["u"])]
        a = fase(t, 1.0, 3.0)
        bx.text(0, 4.35, "entradas del gate de TruFor", fontsize=5, color=FORENSE)
        for i, (n, v) in enumerate(vals):
            bx.barh(3.3 - i * 0.8, v * a, height=0.5, color="#B7AEDB")
            bx.text(-0.03, 3.3 - i * 0.8, n, ha="right", va="center", fontsize=5, color=TINTA_2)
            bx.text(v * a + 0.03, 3.3 - i * 0.8, f"{v:.2f}", va="center", fontsize=4.8, color=TINTA_2, alpha=a)
        b = fase(t, 3.6, 5.2)
        bx.barh(-0.2, tru["g"] * b, height=0.55, color=ENFASIS if caso is bor else FORENSE)
        bx.text(-0.03, -0.2, "g", ha="right", va="center", fontsize=6, color=TINTA, fontweight="bold")
        bx.text(tru["g"] * b + 0.03, -0.2, f"{tru['g']:.3f}", va="center", fontsize=5.6, alpha=b,
                color=ENFASIS if caso is bor else FORENSE, fontweight="bold")
        # nodos con tamaño g
        nx_ = fig.add_axes([x, 0.13, 0.385, 0.22])
        nx_.set_xlim(0, 10)
        nx_.set_ylim(0, 3)
        nx_.set_axis_off()
        c = fase(t, 5.6, 7.6)
        nodos = [n for n in caso["nodos"] if n["g"] is not None]
        for i, n in enumerate(nodos):
            xx = 0.5 + i * 1.15
            r = 0.18 + (0.55 * n["g"] - 0.18) * c
            nx_.add_patch(Circle((xx, 1.7), r, fc=S.TIPO_COLOR[n["tipo"]], ec="white", lw=0.5))
            nx_.text(xx, 0.75, f"{n['g']:.2f}", ha="center", fontsize=4.6, color=TINTA_2, alpha=c)
        nx_.text(0, 2.85, "nodos del grafo con tamaño g", fontsize=5, color=TINTA_3)
        if not any(n["tipo"] == "visual" for n in caso["nodos"]):
            nx_.text(4.0, 1.7, "sin observaciones visuales:\nel detector no ve daño en la foto borrosa", fontsize=5, color=IMAGEN,
                     va="center", alpha=c)

    def dibujar(fig, t):
        encabezado(fig, "Método · El gate", "La misma escena pesa distinto si la foto es mala")
        columna(fig, 0.045, nit, "Foto nítida (original)", t)
        columna(fig, 0.53, bor, "Foto borrosa", t)
        a = fase(t, 8.2, 9.2)
        tn = next(n for n in nit["nodos"] if n["tipo"] == "trufor")["g"]
        tb = next(n for n in bor["nodos"] if n["tipo"] == "trufor")["g"]
        fig.text(0.045, 0.085, f"El g de TruFor baja de {tn:.3f} a {tb:.3f}; la decisión pasa de {DEC_NOMBRE[nit['decision']]} a {DEC_NOMBRE[bor['decision']]}.",
                 fontsize=6.4, color=TINTA, alpha=a)
        S.pie(fig, f"03 · Método · imagen fuente {D.figuras_datos()['casos']['source_image_id']} del test final")

    render("anim_04_gate", dibujar, 12, [0.5, 2.8, 5.0, 7.6, 11.0])


# ---------------------------------------------------------------- 5. decisión
def anim_05_decision():
    caso = casos()["C2"]
    vis = [n for n in caso["nodos"] if n["tipo"] == "visual"]
    ar = {(e["de"], e["a"]): e for e in caso["aristas"]}
    ci = next(n["id"] for n in caso["nodos"] if n["tipo"] == "afirmacion")
    contrib = []
    for n in vis:
        e = ar.get((ci, n["id"])) or ar.get((n["id"], ci))
        pa = e["p_apoyo"] if e else 0.0
        pc = e["p_contra"] if e else 0.0
        contrib.append((n["g"] * pa, n["g"] * pc))
    p = caso["probabilidades"]

    def dibujar(fig, t):
        encabezado(fig, "Método · Decisión y abstención", "Si la duda es alta, el caso va a un analista")
        ax = fig.add_axes([0.12, 0.45, 0.33, 0.25])
        nvis = len(contrib)
        dur = 3.2
        sa = sc = 0.0
        for i, (a, c) in enumerate(contrib):
            f = fase(t, 0.6 + i * dur / nvis, 0.6 + (i + 1) * dur / nvis)
            if f > 0:
                ax.barh(1, a * f, left=sa, color=VERDE, height=0.5, ec="white", lw=0.6)
                ax.barh(0, c * f, left=sc, color=ROJO, height=0.5, ec="white", lw=0.3)
            sa += a * f
            sc += c * f
        ax.set_yticks([1, 0], ["S_apoyo", "S_contra"])
        ax.set_xlim(0, max(3.2, sa * 1.15))
        ax.set_ylim(-0.6, 1.8)
        ax.text(sa + 0.05, 1, f"{sa:.2f}", va="center", fontsize=6, color=VERDE, fontweight="bold")
        ax.text(sc + 0.05, 0, f"{sc:.2f}", va="center", fontsize=6, color=ROJO, fontweight="bold")
        ax.set_title(f"suma sobre {nvis} observaciones (tramo = g·p)", fontsize=5.6, loc="left")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=LINEA, lw=0.4)
        # probabilidades
        a = fase(t, 4.4, 5.6)
        bx = fig.add_axes([0.19, 0.12, 0.26, 0.20])
        for i, cl in enumerate(("SUPPORTED", "SUSPICIOUS", "INSUFFICIENT")):
            bx.barh(2 - i, p[cl] * a, color=S.CLASE_COLOR[cl], height=0.6)
            bx.text(p[cl] * a + 0.01, 2 - i, f"{p[cl]:.3f}", va="center", fontsize=5.4, alpha=a)
        bx.set_yticks([2, 1, 0], [S.CLASE_NOMBRE[c] for c in ("SUPPORTED", "SUSPICIOUS", "INSUFFICIENT")])
        bx.set_xlim(0, 1)
        bx.tick_params(axis="y", length=0)
        bx.set_title("probabilidades calibradas (Dirichlet)", fontsize=5.6, loc="left")
        # U frente a τ
        u = fase(t, 6.4, 8.0)
        gx = fig.add_axes([0.52, 0.52, 0.42, 0.13])
        gx.set_xlim(0, 1.1)
        gx.set_ylim(0, 1)
        gx.set_axis_off()
        gx.add_patch(Rectangle((0, 0.35), 1.0, 0.3, fc=CAJA, ec="none"))
        gx.add_patch(Rectangle((0, 0.35), caso["U"] * u, 0.3, fc=AMBAR if caso["U"] * u > caso["tau_ltt"] else VERDE, ec="none"))
        gx.plot([caso["tau_ltt"]] * 2, [0.2, 0.8], color=TINTA, lw=0.8)
        gx.text(caso["tau_ltt"], 0.88, f"τ = {caso['tau_ltt']:.3f}", ha="center", fontsize=5.4, color=TINTA)
        gx.text(0, 0.05, f"incertidumbre U = {caso['U'] * u:.3f}", fontsize=6, color=TINTA, fontweight="bold")
        fig.text(0.52, 0.72, f"Reclamo {caso['claim_id']} del test final:\nel relato dice «rayones» y la foto es de otro vehículo.",
                 fontsize=5.6, color=TINTA_2)
        # derivación y reporte
        d = fase(t, 8.6, 9.6)
        if d > 0:
            pildora(fig, 0.52, 0.45, "derivado a revisión", GRIS, alpha=d, size=7)
            rx = fig.add_axes([0.52, 0.10, 0.42, 0.29])
            rx.set_axis_off()
            r = fase(t, 9.6, 10.8)
            rx.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.04", fc="white", ec=LINEA,
                                        alpha=r, transform=rx.transAxes, mutation_aspect=0.6))
            rx.text(0.04, 0.88, "reporte HTML para el analista", fontsize=5.8, fontweight="bold", alpha=r, transform=rx.transAxes)
            ix = fig.add_axes([0.53, 0.12, 0.15, 0.20])
            ix.imshow(foto(caso), alpha=r)
            ix.set_axis_off()
            lines = [f"decisión: derivar (U {caso['U']:.3f} > τ {caso['tau_ltt']:.3f})",
                     f"P(Respaldado) {p['SUPPORTED']:.3f}, P(Sospechoso) {p['SUSPICIOUS']:.3f}",
                     f"afirmación «{caso['afirmaciones'][0]['tipo']}» con S_apoyo {caso['por_afirmacion'][0]['S_apoyo']:.2f}",
                     f"TruFor {caso['trufor']['score']:.2f} (g {next(n for n in caso['nodos'] if n['tipo'] == 'trufor')['g']:.2f}), "
                     f"inpainting {caso['inpainting']['score']:.2f}",
                     f"{len(vis)} observaciones visuales; clases distintas a la afirmada"]
            for i, linea in enumerate(lines):
                rx.text(0.40, 0.72 - i * 0.14, linea, fontsize=4.8, color=TINTA_2, alpha=r, transform=rx.transAxes)
        S.pie(fig, "03 · Método · caso derivado del test final")

    render("anim_05_decision", dibujar, 13, [2.0, 4.8, 7.6, 9.4, 12.0])


# ---------------------------------------------------------------- 6. condiciones
def anim_06_condiciones():
    cs = casos()
    orden = ["C0", "C2", "C3", "C4", "C9"]
    pos_tipo = {"afirmacion": (0.15, 0.5), "source": (0.5, 0.9), "trufor": (0.75, 0.15), "inpainting": (0.92, 0.35)}

    def layout(caso):
        P = {}
        vis = [n for n in caso["nodos"] if n["tipo"] == "visual"]
        for k, n in enumerate(vis):
            ang = np.pi * (0.75 - 1.5 * k / max(len(vis) - 1, 1))
            P[n["id"]] = (0.55 + 0.28 * np.cos(ang), 0.5 + 0.32 * np.sin(ang))
        for n in caso["nodos"]:
            if n["tipo"] != "visual":
                P[n["id"]] = pos_tipo[n["tipo"]]
        return P

    ecol = {"support": VERDE, "contradiction": ROJO, "overlap": TINTA_3, "unknown": GRIS_CLARO_(), "evidence_for": "#D5D9DE"}

    def dibujar(fig, t):
        encabezado(fig, "Robustez · Un mismo relato, cinco fotos", "El grafo cambia con la foto y la decisión lo sigue")
        fig.text(0.045, 0.765, f"Relato: «{cs['C0']['relato']}»   ·   imagen fuente {D.figuras_datos()['casos']['source_image_id']} del test final",
                 fontsize=5.4, color=RELATO)
        for r, nom in enumerate(["foto", "grafo", "pesos g", "decisión"]):
            fig.text(0.045, [0.63, 0.43, 0.24, 0.11][r], nom, fontsize=5.6, color=TINTA_3, fontweight="bold", va="center")
        for j, c in enumerate(orden):
            a = fase(t, 0.4 + j * 1.9, 1.4 + j * 1.9)
            if a <= 0:
                continue
            caso = cs[c]
            x = 0.12 + j * 0.172
            fig.text(x + 0.08, 0.725, S.CONDICIONES[c], fontsize=6, fontweight="semibold", ha="center", alpha=a)
            ax = fig.add_axes([x, 0.55, 0.16, 0.16])
            ax.imshow(foto(caso), alpha=a)
            ax.set_axis_off()
            gx = fig.add_axes([x, 0.34, 0.16, 0.19])
            gx.set_xlim(0, 1)
            gx.set_ylim(0, 1)
            gx.set_aspect("equal", adjustable="datalim")
            gx.set_axis_off()
            P = layout(caso)
            for e in caso["aristas"]:
                if e["de"] in P and e["a"] in P:
                    (x0, y0), (x1, y1) = P[e["de"]], P[e["a"]]
                    gx.plot([x0, x1], [y0, y1], color=ecol[e["relacion"]], lw=0.7 if e["relacion"] != "evidence_for" else 0.3,
                            ls=(0, (2, 1.5)) if e["relacion"] == "overlap" else "-", alpha=a)
            for n in caso["nodos"]:
                gsz = n["g"] if n["g"] is not None else 0.3
                gx.add_patch(Circle(P[n["id"]], 0.03 + 0.06 * gsz, fc=S.TIPO_COLOR[n["tipo"]], ec="white", lw=0.4, alpha=a))
            bx = fig.add_axes([x, 0.17, 0.16, 0.14])
            nn = [n for n in caso["nodos"] if n["g"] is not None]
            bx.bar(range(len(nn)), [n["g"] for n in nn], color=[S.TIPO_COLOR[n["tipo"]] for n in nn], width=0.75, alpha=a)
            bx.set_ylim(0, 0.8)
            bx.set_xlim(-0.8, 14)
            bx.set_xticks([])
            bx.tick_params(labelsize=4.4, length=1.5)
            if j:
                bx.set_yticks([])
                bx.spines["left"].set_visible(False)
            d = fase(t, 10.0 + j * 0.25, 10.8 + j * 0.25)
            if d > 0:
                dec = caso["decision"]
                pildora(fig, x + 0.08, 0.11, DEC_NOMBRE[dec], DEC_COLOR[dec], alpha=d, size=5.2, ha="center")
                ok = (dec == caso["etiqueta"])
                txt = "correcto" if ok else ("error: era " + S.CLASE_NOMBRE[caso["etiqueta"]] if dec != "derivado a revisión"
                                             else "era " + S.CLASE_NOMBRE[caso["etiqueta"]])
                fig.text(x + 0.08, 0.075, txt, fontsize=4.6, ha="center", color=VERDE if ok else (ROJO if dec != "derivado a revisión" else TINTA_2), alpha=d)
        S.pie(fig, "10 · Robustez por condición · tamaño del nodo = g")

    render("anim_06_condiciones", dibujar, 14, [1.5, 5.3, 9.0, 11.2, 13.5])


def GRIS_CLARO_():
    return S.GRIS_CLARO


TODAS = ["anim_01_motivacion", "anim_02_pipeline", "anim_03_grafo_3d", "anim_04_gate", "anim_05_decision",
         "anim_06_condiciones"]


if __name__ == "__main__":
    for nombre in sys.argv[1:] or TODAS:
        globals()[nombre]()
