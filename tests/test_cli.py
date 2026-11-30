"""La CLI `uafeg verify` corre de punta a punta con el ejemplo 00123 (se omite si faltan los artefactos congelados)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples/ejemplo_reclamo_00123"


def _ready():
    try:
        from uafeg import cli
        frozen = cli.load_frozen()
        a = cli._repo_a()
        return (a / frozen["especialistas"]["visual_pesos"]).exists() and (ROOT / frozen["modelos"][0]["ruta"]).exists()
    except Exception:
        return False


@pytest.mark.skipif(not _ready(), reason="faltan los artefactos congelados (pesos y modelos fuera de git)")
def test_cli_verify_example(tmp_path, capsys):
    from uafeg import cli
    out = tmp_path / "reporte.html"
    cli.main(["verify", "--relato", str(EX / "relato.txt"), "--foto", str(EX / "foto.jpg"), "--meta", str(EX / "meta.json"),
              "--salida", str(out), "--sin-trufor"])
    html = out.read_text()
    assert "Reporte de verificación del reclamo" in html and "Explicación" in html
