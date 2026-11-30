"""`make reproduce`: regenera tablas LaTeX, figuras, diagramas y PARA_INFORME_V2.md desde los JSON de results/v2/.

No reentrena ni vuelve a abrir el test final: solo lee resultados ya calculados (evaluacion_final.json,
resultados_completos.json, oraculo_v2.json, diagnostico_late_fusion.json, latencia.json, revision_humana.json,
evaluacion_desarrollo.json).
"""
from experiments import analizar_revision, v2_diagrams, v2_figures, v2_informe


def main():
    v2_diagrams.arquitectura(); v2_diagrams.secuencia(); v2_diagrams.despliegue(); v2_diagrams.hitl()
    v2_figures.main()
    v2_informe.main()
    analizar_revision.main()


if __name__ == "__main__":
    main()
