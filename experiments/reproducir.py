"""`make reproduce`: regenera las tablas (results/final/latex/ y presentacion/final/tablas/), RESULTADOS_FINALES.md, la
model card, el diagnóstico de late fusion y la sección de revisión humana desde los JSON de results/final/.

No reentrena ni vuelve a abrir el test final: solo lee resultados ya calculados (evaluacion_final.json,
resultados_completos.json, oraculo.json, diagnostico_late_fusion.json, latencia.json, especialistas.json,
auditoria_mllm.json, figuras_datos.json y revision_humana.json). Las figuras, los diagramas y las animaciones se
regeneran aparte con `make figuras`.
"""
from experiments import analizar_revision, informe, tablas_latex


def main():
    tablas_latex.main()
    informe.main()
    analizar_revision.main()


if __name__ == "__main__":
    main()
