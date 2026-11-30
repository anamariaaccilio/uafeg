"""Diagramas de la presentación: problema, arquitectura, EvidencePacket, taxonomía, diseño experimental,
flujo con revisión humana y despliegue.

    python -m experiments.presentacion.diagramas

Los números salen de los packets y de results/ (figuras_datos.json para el EvidencePacket de ejemplo).
"""
from __future__ import annotations


from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from experiments.presentacion import datos as D
from experiments.presentacion import estilo as S
from experiments.presentacion.estilo import (AMBAR, CAJA, ENFASIS, FORENSE, GRIS, IMAGEN, LINEA, RELATO, ROJO, TINTA,
                                             TINTA_2, TINTA_3, VERDE)

CARPETA = "diagramas"


def _lienzo(etq, tit, n_pie, seccion):
    fig = S.lienzo()
    S.etiqueta(fig, etq)
    S.titulo(fig, tit)
    S.pie(fig, seccion)
    ax = fig.add_axes([0.03, 0.08, 0.94, 0.70])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7)
    ax.set_axis_off()
    return fig, ax


def caja(ax, x, y, w, h, titulo, sub=None, color=TINTA_2, fondo="white", tsize=6.4, ssize=4.8, lw=0.7, ls="-",
         simbolo=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fondo, ec=color, lw=lw,
                                ls=ls))
    if simbolo:
        ax.text(x + 0.18, y + h - 0.2, simbolo, fontsize=10, color=color, family=S.SERIF, style="italic",
                va="top", ha="left")
    nl = sub.count("\n") + 1 if sub else 0
    total = 0.26 + nl * 0.2
    top = y + h / 2 + total / 2
    ax.text(x + w / 2, top if sub else y + h / 2, titulo, ha="center", va="top" if sub else "center", fontsize=tsize,
            color=TINTA, fontweight="semibold")
    if sub:
        ax.text(x + w / 2, top - 0.3, sub, ha="center", va="top", fontsize=ssize, color=TINTA_2, linespacing=1.3)


def flecha(ax, p, q, color=TINTA_3, lw=0.7, ls="-", rad=0.0, texto=None, tcolor=None, tsize=4.6):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, color=color, lw=lw, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1)
    ax.add_patch(a)
    if texto:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.14, texto, ha="center", va="bottom", fontsize=tsize,
                color=tcolor or TINTA_2)


def icono_doc(ax, x, y, s=0.6, color=RELATO):
    ax.add_patch(Polygon([(x, y), (x + s * 0.75, y), (x + s * 0.75, y + s * 0.8), (x + s * 0.55, y + s),
                          (x, y + s)], closed=True, fc="white", ec=color, lw=0.7))
    for k in range(3):
        ax.plot([x + s * 0.12, x + s * 0.6], [y + s * (0.68 - 0.18 * k)] * 2, color=color, lw=0.6)


def icono_foto(ax, x, y, s=0.6, color=IMAGEN, dano=True, borrosa=False):
    ax.add_patch(FancyBboxPatch((x, y), s * 1.3, s, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=color,
                                lw=0.7))
    # silueta de auto
    cx, cy = x + s * 0.65, y + s * 0.42
    alpha = 0.35 if borrosa else 1
    ax.add_patch(FancyBboxPatch((cx - s * 0.45, cy - s * 0.12), s * 0.9, s * 0.22, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=color, ec="none", alpha=alpha))
    ax.add_patch(Polygon([(cx - s * 0.25, cy + s * 0.1), (cx - s * 0.12, cy + s * 0.27), (cx + s * 0.15, cy + s * 0.27),
                          (cx + s * 0.3, cy + s * 0.1)], closed=True, fc=color, ec="none", alpha=alpha))
    for dx in (-0.27, 0.27):
        ax.add_patch(Circle((cx + s * dx, cy - s * 0.13), s * 0.07, fc=S.FONDO, ec=color, lw=0.6, alpha=alpha))
    if dano:
        ax.plot([cx + s * 0.05, cx + s * 0.13, cx + s * 0.09, cx + s * 0.2], [cy, cy + s * 0.05, cy - s * 0.02, cy + s * 0.04],
                color=ROJO, lw=0.8)


def icono_persona(ax, x, y, s=0.6, color=TINTA_2):
    ax.add_patch(Circle((x, y + s * 0.75), s * 0.18, fc="white", ec=color, lw=0.7))
    ax.add_patch(FancyBboxPatch((x - s * 0.3, y), s * 0.6, s * 0.45, boxstyle="round,pad=0,rounding_size=0.12",
                                fc="white", ec=color, lw=0.7))


def nota(ax, x, y, texto, size=7.5):
    ax.text(x, y, texto, fontsize=size, family=S.SERIF, style="italic", color=TINTA, ha="left", va="center")


# ---------------------------------------------------------------- problema
def problema():
    fig, ax = _lienzo("Problema", "El analista decide sin saber cuánto confiar en cada pieza", None, "02 · Problema")
    ax.text(0.3, 6.55, "Lo que recibe", fontsize=6.4, fontweight="semibold", color=TINTA)
    icono_doc(ax, 0.4, 4.9, 0.9)
    ax.text(1.6, 5.45, "relato del asegurado", fontsize=5.6, color=RELATO, va="center")
    ax.text(1.6, 5.15, "«Declaro que el auto sufrió rayones.»", fontsize=5, color=TINTA_2, va="center", style="italic")
    icono_foto(ax, 0.3, 3.1, 0.8)
    icono_foto(ax, 1.5, 3.1, 0.8, borrosa=True)
    ax.text(0.3, 2.95, "fotos del vehículo, a veces borrosas,\nde otro auto o editadas", fontsize=5.4, color=IMAGEN, va="top")
    # preguntas
    preg = [("¿El relato dice lo mismo que la foto?", RELATO), ("¿La foto es de este vehículo?", IMAGEN),
            ("¿Alguien editó la imagen?", FORENSE), ("¿La foto se ve lo bastante bien?", GRIS)]
    for k, (t, c) in enumerate(preg):
        y = 5.9 - k * 0.95
        ax.add_patch(FancyBboxPatch((5.4, y - 0.32), 4.6, 0.64, boxstyle="round,pad=0,rounding_size=0.12", fc="white",
                                    ec=c, lw=0.7))
        ax.text(5.6, y, t, fontsize=5.8, color=TINTA, va="center")
        flecha(ax, (3.9, 4.6), (5.35, y), color=LINEA, rad=0.0)
    icono_persona(ax, 11.6, 3.9, 1.0)
    ax.text(11.6, 3.55, "analista", ha="center", fontsize=5.6, color=TINTA_2)
    for k in range(4):
        flecha(ax, (10.05, 5.9 - k * 0.95), (11.15, 4.4), color=LINEA)
    # decisiones
    for k, (t, c) in enumerate([("Respaldado", VERDE), ("Sospechoso", ROJO), ("Evidencia insuficiente", AMBAR)]):
        y = 5.3 - k * 0.8
        ax.add_patch(FancyBboxPatch((13.2, y - 0.25), 2.5, 0.5, boxstyle="round,pad=0,rounding_size=0.25", fc=c, ec="none"))
        ax.text(14.45, y, t, ha="center", va="center", fontsize=5.6, color="white", fontweight="bold")
        flecha(ax, (12.2, 4.4), (13.15, y), color=TINTA_3)
    ax.text(13.2, 2.35, "?", fontsize=22, color=ENFASIS, family=S.SERIF, fontweight="bold")
    ax.text(13.8, 2.55, "¿cuánto pesa cada pieza?", fontsize=5.6, color=ENFASIS, va="center")
    nota(ax, 0.3, 1.2, "Cada pieza de evidencia llega con una calidad distinta, y nadie le dice al analista cuánto vale.")
    S.guardar(fig, "dia_01_problema", CARPETA)


# ---------------------------------------------------------------- arquitectura
def arquitectura():
    fig, ax = _lienzo("Método · Arquitectura", "UAFEG pesa cada evidencia antes de combinarla", None, "03 · Método")
    # entradas
    icono_doc(ax, 0.25, 4.6, 0.7)
    ax.text(0.6, 4.35, "relato", ha="center", fontsize=5.2, color=RELATO)
    icono_foto(ax, 0.1, 2.1, 0.6)
    ax.text(0.5, 1.85, "foto", ha="center", fontsize=5.2, color=IMAGEN)
    # especialistas
    esp = [(5.4, "NLI del relato", "XLM-R ajustado\nafirmaciones, polaridad", RELATO),
           (4.05, "Detector de daño", "YOLO11l-seg\nclase, máscara, confianza", IMAGEN),
           (2.7, "Forenses", "TruFor y detector\nde inpainting", FORENSE),
           (1.35, "Calidad de la foto", "resolución, nitidez,\nexposición", GRIS)]
    for y, t, sub, c in esp:
        caja(ax, 1.9, y - 0.58, 2.6, 1.16, t, sub, color=c, ssize=4.6)
        flecha(ax, (1.0, 4.95) if c == RELATO else (0.9, 2.4), (1.88, y), color=LINEA)
        flecha(ax, (4.52, y), (5.18, 3.4), color=LINEA)
    caja(ax, 5.2, 2.6, 2.0, 1.6, "EvidencePacket", "salida tipada de\ncada especialista\ncon c, q, r, u", color=TINTA_2,
         fondo=CAJA, tsize=5.8)
    flecha(ax, (7.22, 3.4), (7.6, 3.4))
    # grafo
    caja(ax, 7.65, 2.2, 2.4, 2.4, "", None, color=TINTA_2)
    ax.text(8.85, 4.35, "grafo de evidencia", ha="center", fontsize=6.2, fontweight="semibold", color=TINTA)
    pts = {"a": (8.1, 3.6, RELATO), "o1": (9.4, 3.8, IMAGEN), "o2": (9.5, 3.0, IMAGEN), "f": (8.3, 2.6, FORENSE),
           "s": (8.9, 2.45, GRIS)}
    for u, v, c in (("a", "o1", VERDE), ("a", "o2", ROJO), ("f", "o2", TINTA_3), ("s", "o1", LINEA), ("s", "a", LINEA)):
        ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color=c, lw=0.8, ls=(0, (2, 1.5)) if c == TINTA_3 else "-")
    for x, y, c in pts.values():
        ax.add_patch(Circle((x, y), 0.15, fc=c, ec="white", lw=0.5, zorder=3))
    flecha(ax, (10.07, 3.4), (10.55, 3.4))
    # gate y agregación
    caja(ax, 10.6, 3.55, 2.3, 1.25, "gate g", "g = σ(wᵀ[c, q, r, 1−u] + b)\nun peso por evidencia", color=ENFASIS, lw=1.0)
    caja(ax, 10.6, 1.85, 2.3, 1.45, "agregación", "S_apoyo y S_contra\npor afirmación, rama sin\ngate y rasgos del grafo",
         color=TINTA_2)
    flecha(ax, (11.75, 3.53), (11.75, 3.28), color=TINTA_3)
    flecha(ax, (12.92, 2.7), (13.35, 2.7))
    caja(ax, 13.4, 2.1, 2.4, 1.2, "calibración", "Dirichlet en validación\n→ probabilidades y U", color=TINTA_2)
    flecha(ax, (14.6, 2.08), (14.6, 1.55))
    caja(ax, 13.4, 0.25, 2.4, 1.25, "abstención", "U > τ → derivar\n(Learn then Test)", color=AMBAR)
    flecha(ax, (14.6, 3.32), (14.6, 3.95))
    for k, (t, c) in enumerate([("Respaldado", VERDE), ("Sospechoso", ROJO), ("Ev. insuficiente", AMBAR)]):
        ax.add_patch(FancyBboxPatch((13.45, 4.0 + k * 0.5), 2.3, 0.4, boxstyle="round,pad=0,rounding_size=0.2", fc=c, ec="none"))
        ax.text(14.6, 4.2 + k * 0.5, t, ha="center", va="center", fontsize=5.2, color="white", fontweight="bold")
    ax.text(14.6, 5.75, "+ reporte HTML con la evidencia", ha="center", fontsize=4.8, color=TINTA_2)
    nota(ax, 0.2, 0.35, "Una foto borrosa o un forense poco fiable pesan menos antes de que se combine nada.", size=7)
    S.guardar(fig, "dia_02_arquitectura", CARPETA)


# ---------------------------------------------------------------- EvidencePacket
def evidence_packet():
    caso = D.figuras_datos()["casos"]["por_condicion"]["C4"]
    fig, ax = _lienzo("Método · EvidencePacket", "Cada especialista entrega una ficha con su confianza",
                      None, "03 · Método")
    from PIL import Image
    img = Image.open(D.ruta_a(caso["image_path"])).convert("RGB")
    iax = fig.add_axes([0.035, 0.22, 0.28, 0.42])
    iax.imshow(img)
    iax.set_axis_off()
    W, H = img.size
    for d in caso["detecciones"]:
        x0, y0, x1, y1 = d["bbox_norm"]
        iax.add_patch(Rectangle((x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H, fill=False, ec=IMAGEN, lw=0.8))
    fig.text(0.035, 0.18, f"Reclamo real del test final ({caso['claim_id']}), condición inpainting.", fontsize=4.8, color=TINTA_3)
    fig.text(0.035, 0.15, f"Relato: «{caso['relato']}»", fontsize=5.2, color=RELATO, style="italic")
    a = caso["afirmaciones"][0]
    d0 = caso["detecciones"][0]
    tr, ip = caso["trufor"], caso["inpainting"]
    nodo = {n["tipo"]: n for n in caso["nodos"]}
    bloques = [
        ("narrative.assertions[0]", RELATO, [("damage_type", a["tipo"]), ("polarity", a["polaridad"]),
                                              ("p (ent, neu, con)", " ".join(f"{x:.3f}" for x in a["p"])),
                                              ("u", f"{a['u']:.3f}"), ("coverage", f"{a['cobertura']:.2f}")]),
        ("visual.detections[0]", IMAGEN, [("damage_class", d0["clase"]), ("confidence", f"{d0['confianza']:.3f}"),
                                           ("bbox_norm", "[" + ", ".join(f"{x:.2f}" for x in d0["bbox_norm"]) + "]"),
                                           ("n detecciones", str(len(caso["detecciones"])))]),
        ("forensic (TruFor)", FORENSE, [("score", f"{tr['score']:.3f}"), ("uncertainty", f"{tr['u']:.3f}"),
                                        ("reliability", f"{tr['r']:.3f}")]),
        ("forensic_inpaint", FORENSE, [("score", f"{ip['score']:.3f}"), ("uncertainty", f"{ip['u']:.3f}"),
                                       ("reliability", f"{ip['r']:.3f}")]),
        ("image_quality", GRIS, [("quality_q", f"{caso['calidad_q']:.3f}")]),
    ]
    x, y = 5.6, 6.7
    col_w = 5.0
    for k, (t, c, campos) in enumerate(bloques):
        if k == 2:
            x, y = 10.9, 6.7
        h = 0.36 + 0.3 * len(campos)
        ax.add_patch(FancyBboxPatch((x, y - h), col_w, h, boxstyle="round,pad=0,rounding_size=0.1", fc="white", ec=c, lw=0.7))
        ax.add_patch(Rectangle((x, y - h), 0.07, h, fc=c, ec="none"))
        ax.text(x + 0.25, y - 0.2, t, fontsize=5.6, color=c, fontweight="bold", family="DejaVu Sans Mono", va="center")
        for i, (kk, vv) in enumerate(campos):
            ax.text(x + 0.3, y - 0.52 - 0.3 * i, kk, fontsize=5.0, color=TINTA_2, family="DejaVu Sans Mono", va="center")
            ax.text(x + col_w - 0.2, y - 0.52 - 0.3 * i, vv, fontsize=5.0, color=TINTA, family="DejaVu Sans Mono",
                    va="center", ha="right")
        y -= h + 0.25
    ax.text(10.9, 1.35, "En el grafo, cada nodo recibe su peso g del gate:", fontsize=5.4, color=TINTA_2)
    gs = [("afirmación", nodo["afirmacion"]["g"], RELATO), ("visual (mayor)", max(n["g"] for n in caso["nodos"] if n["tipo"] == "visual"), IMAGEN),
          ("TruFor", nodo["trufor"]["g"], FORENSE), ("inpainting", nodo["inpainting"]["g"], FORENSE)]
    for i, (t, g, c) in enumerate(gs):
        ax.text(10.9 + i * 1.28, 0.85, f"{g:.2f}", fontsize=9, color=c, fontweight="bold")
        ax.text(10.9 + i * 1.28, 0.45, t, fontsize=4.6, color=TINTA_2)
    S.guardar(fig, "dia_03_evidence_packet", CARPETA)


# ---------------------------------------------------------------- taxonomía
def taxonomia():
    fig, ax = _lienzo("Método · Grafo", "Cuatro tipos de nodo y las relaciones que los unen", None, "03 · Método")
    nodos = [("afirmación", "una por frase del relato\n(tipo de daño, polaridad)", RELATO),
             ("observación visual", "una por detección de YOLO\n(clase, máscara, confianza)", IMAGEN),
             ("forense", "TruFor y detector de inpainting\n(puntaje, mapa, confiabilidad)", FORENSE),
             ("fuente", "la foto como archivo\n(calidad q)", GRIS)]
    ax.text(0.4, 6.5, "NODOS", fontsize=5.6, color=TINTA_3, fontweight="bold")
    for k, (t, s, c) in enumerate(nodos):
        y = 5.7 - k * 1.3
        ax.add_patch(Circle((0.8, y), 0.32, fc=c, ec="white", lw=0.8))
        ax.text(1.4, y + 0.15, t, fontsize=6.6, fontweight="semibold", color=TINTA, va="center")
        ax.text(1.4, y - 0.3, s, fontsize=5, color=TINTA_2, va="center", linespacing=1.2)
    ax.text(0.4, 0.5, "Cada nodo lleva c (cobertura), q (calidad), r (confiabilidad) y u (incertidumbre).",
            fontsize=5.2, color=TINTA_2)
    ax.text(6.4, 6.5, "RELACIONES", fontsize=5.6, color=TINTA_3, fontweight="bold")
    rels = [("apoya", "la afirmación coincide con lo que se ve (NLI)", VERDE, "-"),
            ("contradice", "la afirmación niega lo que se ve", ROJO, "-"),
            ("descalifica", "un forense marca editada esa región", TINTA_3, (0, (3, 2))),
            ("sin relación clara", "el NLI no decide", GRIS, (0, (1, 1.5))),
            ("evidencia de", "la fuente sostiene a cada nodo de su foto", "#BFC5CB", "-")]
    for k, (t, s, c, ls) in enumerate(rels):
        y = 5.8 - k * 0.95
        ax.add_patch(Circle((6.6, y), 0.14, fc=TINTA_3, ec="none"))
        ax.add_patch(Circle((8.0, y), 0.14, fc=TINTA_3, ec="none"))
        ax.plot([6.75, 7.85], [y, y], color=c, lw=1.4, ls=ls)
        ax.text(8.4, y + 0.13, t, fontsize=6.4, fontweight="semibold", color=c if c not in ("#BFC5CB",) else TINTA_2, va="center")
        ax.text(8.4, y - 0.22, s, fontsize=5, color=TINTA_2, va="center")
    # ejemplo pequeño
    ax.text(13.0, 6.5, "EJEMPLO", fontsize=5.6, color=TINTA_3, fontweight="bold")
    P = {"a": (13.4, 5.2), "o1": (15.2, 5.6), "o2": (15.3, 4.3), "f": (14.4, 3.4), "s": (13.2, 3.6)}
    for u, v, c, ls in (("a", "o1", VERDE, "-"), ("a", "o2", ROJO, "-"), ("f", "o2", TINTA_3, (0, (3, 2))),
                        ("s", "a", "#BFC5CB", "-"), ("s", "o1", "#BFC5CB", "-"), ("s", "f", "#BFC5CB", "-")):
        ax.plot([P[u][0], P[v][0]], [P[u][1], P[v][1]], color=c, lw=1.0, ls=ls)
    for n, c in (("a", RELATO), ("o1", IMAGEN), ("o2", IMAGEN), ("f", FORENSE), ("s", GRIS)):
        ax.add_patch(Circle(P[n], 0.25, fc=c, ec="white", lw=0.8, zorder=3))
    nota(ax, 12.6, 2.4, "«rayones» se ve en una región\ny la otra región está editada.", size=6)
    S.guardar(fig, "dia_04_taxonomia", CARPETA)


# ---------------------------------------------------------------- diseño experimental
def diseno():
    fig, ax = _lienzo("Diseño experimental", "Un test externo sellado y abierto una sola vez", None, "04 · Diseño experimental")
    cnt = {"train": (6428, 568), "validación": (1232, 108), "test final": (4461, 349)}
    ax.text(0.3, 6.5, "PARTICIÓN POR IMAGEN FUENTE", fontsize=5.6, color=TINTA_3, fontweight="bold")
    x = 0.3
    tot = sum(v[0] for v in cnt.values())
    for nom, (n, f) in cnt.items():
        w = 7.2 * n / tot
        c = ENFASIS if nom == "test final" else (GRIS if nom == "train" else "#B4BBC2")
        ax.add_patch(Rectangle((x, 5.75), w - 0.06, 0.4, fc=c, ec="none"))
        k = list(cnt).index(nom)
        ax.add_patch(Rectangle((0.3, 5.42 - k * 0.27 - 0.08), 0.16, 0.16, fc=c, ec="none"))
        ax.text(0.6, 5.42 - k * 0.27, f"{nom}: {n:,} reclamos de {f} fotos fuente".replace(",", " "), fontsize=5.2,
                color=ENFASIS if nom == "test final" else TINTA, va="center")
        x += w
    ax.text(0.3, 4.27, "train y validación vienen de un benchmark propio (CC0), sin fotos fuente repetidas entre\nparticiones. El test final usa fotos de CarDD (Wang et al., 2023) con relatos de plantillas\nnuevas y está sellado con hash.",
            fontsize=4.6, color=TINTA_2, va="center", linespacing=1.3)
    ax.text(0.3, 3.56, "11 CONDICIONES POR FOTO FUENTE", fontsize=5.6, color=TINTA_3, fontweight="bold")
    lab = {"C0": VERDE, "C1": ROJO, "C2": ROJO, "C3": ROJO, "C4": ROJO, "C5": ROJO, "C6": AMBAR, "C7": AMBAR,
           "C8": VERDE, "C9": AMBAR, "C10": GRIS}
    for k, (c, col) in enumerate(lab.items()):
        r, q = divmod(k, 3)
        xx, yy = 0.3 + q * 2.45, 3.2 - r * 0.45
        ax.add_patch(FancyBboxPatch((xx, yy - 0.19), 2.35, 0.38, boxstyle="round,pad=0,rounding_size=0.2", fc=col, ec="none",
                                    alpha=0.9))
        ax.text(xx + 1.175, yy, S.CONDICIONES[c], ha="center", va="center", fontsize=4.8, color="white", fontweight="bold")
    for k, (t, c) in enumerate([("Respaldado", VERDE), ("Sospechoso", ROJO), ("Evidencia insuficiente", AMBAR),
                                ("sin etiqueta (solo para U)", GRIS)]):
        ax.add_patch(Circle((0.45 + (k % 2) * 3.0, 1.35 - (k // 2) * 0.32), 0.09, fc=c, ec="none"))
        ax.text(0.62 + (k % 2) * 3.0, 1.35 - (k // 2) * 0.32, t, fontsize=4.8, color=TINTA_2, va="center")
    # sistemas y métricas
    ax.text(8.4, 6.5, "SISTEMAS COMPARADOS", fontsize=5.6, color=TINTA_3, fontweight="bold")
    sis = ["UAFEG", "UAFEG sin gate", "late fusion", "late fusion corregida", "DeepSets", "solo texto", "solo imagen",
           "solo forense", "reglas fijas"]
    for k, s in enumerate(sis):
        r, q = divmod(k, 3)
        ax.text(8.4 + q * 2.5, 6.0 - r * 0.42, s, fontsize=5.6, color=ENFASIS if s == "UAFEG" else TINTA,
                fontweight="bold" if s == "UAFEG" else "normal")
    ax.text(8.4, 4.5, "MÉTRICAS E HIPÓTESIS", fontsize=5.6, color=TINTA_3, fontweight="bold")
    hs = [("H1", "PR-AUC de Sospechoso frente a late fusion"), ("H2", "falsas acusaciones en legítimos"),
          ("H3", "AUROC de U para la edición nunca vista"), ("H4", "riesgo ≤ 0.10 con cobertura ≥ 0.80"),
          ("H5", "forense combinado frente a TruFor en inpainting")]
    for k, (h, t) in enumerate(hs):
        ax.text(8.4, 4.0 - k * 0.42, h, fontsize=5.8, color=ENFASIS, fontweight="bold")
        ax.text(9.0, 4.0 - k * 0.42, t, fontsize=5.6, color=TINTA)
    ax.text(8.4, 1.55, "Holm sobre H1 a H5 (α = 0.05); IC 95 % por bootstrap\nagrupado por foto fuente (1 000 réplicas).",
            fontsize=5.0, color=TINTA_2)
    nota(ax, 0.3, 0.3, "Todo se ajustó en validación; el test final se abrió una vez y cada lectura queda registrada.", size=6.8)
    S.guardar(fig, "dia_05_diseno_experimental", CARPETA)


# ---------------------------------------------------------------- HITL
def hitl():
    H = D.final()["hipotesis"]["H4"]
    fig, ax = _lienzo("Producto · Revisión humana", "Lo que el sistema no decide va a un analista", None, "16 · Revisión humana")
    caja(ax, 0.3, 3.0, 2.2, 1.2, "reclamo", "relato y fotos", color=TINTA_2)
    flecha(ax, (2.52, 3.6), (3.2, 3.6))
    caja(ax, 3.25, 3.0, 2.2, 1.2, "UAFEG", "probabilidades y U", color=ENFASIS, lw=1.0)
    flecha(ax, (5.47, 3.6), (6.2, 3.6))
    ax.add_patch(Polygon([(6.25, 3.6), (7.25, 4.4), (8.25, 3.6), (7.25, 2.8)], closed=True, fc="white", ec=AMBAR, lw=0.9))
    ax.text(7.25, 3.6, "U ≤ τ ?", ha="center", va="center", fontsize=6.6, fontweight="semibold")
    flecha(ax, (7.25, 4.42), (7.25, 5.3), texto=None)
    ax.text(7.4, 4.8, "sí", fontsize=5.4, color=TINTA_2)
    caja(ax, 6.0, 5.35, 2.5, 0.9, "decide", f"{H['cobertura'] * 100:.1f} % de los reclamos", color=VERDE)
    flecha(ax, (8.27, 3.6), (9.2, 3.6))
    ax.text(8.6, 3.75, "no", fontsize=5.4, color=TINTA_2)
    caja(ax, 9.25, 3.0, 2.4, 1.2, "deriva", f"{(1 - H['cobertura']) * 100:.1f} % de los reclamos", color=AMBAR)
    flecha(ax, (11.67, 3.6), (12.3, 3.6))
    caja(ax, 12.35, 3.0, 2.0, 1.2, "reporte HTML", "evidencia, g y\nmapas", color=TINTA_2)
    flecha(ax, (14.37, 3.6), (14.8, 3.6))
    icono_persona(ax, 15.3, 3.3, 0.9)
    ax.text(15.3, 2.95, "revisor", ha="center", fontsize=5.4, color=TINTA_2)
    caja(ax, 9.25, 0.9, 5.1, 1.1, "evaluación con usuarios reales", "trabajo futuro: tiempo de revisión y acuerdo\ncon y sin el reporte",
         color=TINTA_3, ls=(0, (3, 2)))
    flecha(ax, (15.3, 2.9), (14.4, 1.5), color=TINTA_3, ls=(0, (3, 2)), rad=-0.2)
    ax.text(0.3, 1.5, f"τ se fija en validación con Learn then Test (riesgo ≤ 0.10).\nEn el test final el riesgo en lo decidido fue {H['riesgo_aceptados']:.3f}.",
            fontsize=5.4, color=TINTA_2, linespacing=1.3)
    nota(ax, 0.3, 0.55, "El sistema apoya la decisión; la decisión final es de una persona.", size=7)
    S.guardar(fig, "dia_06_flujo_hitl", CARPETA)


# ---------------------------------------------------------------- despliegue
def despliegue():
    L = D.latencia()
    fig, ax = _lienzo("Producto · Despliegue", "El mismo modelo congelado en la terminal y en la web", None, "16 · Producto")
    caja(ax, 5.8, 2.6, 4.4, 1.8, "modelo congelado", "especialistas + UAFEG (3 semillas)\ncalibración y τ de validación", color=ENFASIS, lw=1.0)
    caja(ax, 0.4, 4.6, 4.2, 1.5, "CLI", "uafeg verify --relato relato.txt\n--foto foto.jpg --meta meta.json", color=TINTA_2)
    caja(ax, 0.4, 1.0, 4.2, 1.5, "demo web", "Streamlit local (make demo)\nsubir relato y foto, ver la decisión", color=TINTA_2)
    caja(ax, 11.4, 4.6, 4.2, 1.5, "salida JSON", "decisión, probabilidades, U\ny evidencia por nodo", color=TINTA_2)
    caja(ax, 11.4, 1.0, 4.2, 1.5, "reporte HTML", "foto con máscaras y mapa forense,\npesos g y explicación", color=TINTA_2)
    flecha(ax, (4.62, 5.35), (5.78, 4.0))
    flecha(ax, (4.62, 1.75), (5.78, 3.0))
    flecha(ax, (10.22, 4.0), (11.38, 5.35))
    flecha(ax, (10.22, 3.0), (11.38, 1.75))
    if L:
        st = L["cpu_sin_trufor"]
        ax.text(8.0, 6.5, f"CPU de 4 núcleos: {st['segundos_por_reclamo_media']:.0f} s por reclamo sin TruFor; memoria máxima {L['memoria_maxima_mb'] / 1024:.1f} GB",
                ha="center", fontsize=5.0, color=TINTA_2)
    nota(ax, 0.4, 0.35, "make reproduce, make test, make demo y make verify-example reconstruyen todo desde el repositorio.", size=6.6)
    S.guardar(fig, "dia_07_despliegue", CARPETA)


def main():
    for f in (problema, arquitectura, evidence_packet, taxonomia, diseno, hitl, despliegue):
        f()
        print("ok", f.__name__, flush=True)


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or []:
        globals()[name]()
    if len(sys.argv) == 1:
        main()
