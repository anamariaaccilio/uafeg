"""`make reproduce`: regenera las tablas LaTeX (results/v2/latex/), PARA_INFORME_V2.md, la model card, el diagnóstico de
late fusion y la sección de revisión humana desde los JSON de results/v2/.

No reentrena ni vuelve a abrir el test final: solo lee resultados ya calculados (evaluacion_final.json,
resultados_completos.json, evaluacion_desarrollo.json, oraculo_v2.json, diagnostico_late_fusion.json, latencia.json,
especialistas_v2.json, auditoria_mllm.json y revision_humana.json). Las figuras y los diagramas se regeneran aparte con
`make figuras`.
"""
from experiments import analizar_revision, v2_figures, v2_informe


def main():
    v2_figures.main(figuras=False)
    v2_informe.main()
    analizar_revision.main()


if __name__ == "__main__":
    main()
