"""Prueba de punta a punta de la demo web con el ejemplo 00123 y tres capturas en docs/demo/.

    python3 scripts/capturar_demo.py            (necesita playwright de Python y su Chromium; lo llama `make demo-capturas`)

Lanza `streamlit run demo_app/app.py` con el entorno del proyecto, espera a que cargue, escribe el relato del ejemplo,
sube su foto, pulsa Verificar y espera la decisión. Falla si la página muestra una excepción o si no aparece la decisión.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples/ejemplo_reclamo_00123"
OUT = ROOT / "docs/demo"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    port = free_port()
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["UAFEG_ENCODE_VERSION"] = "3"
    proc = subprocess.Popen([str(ROOT / ".venv/bin/python"), "-m", "streamlit", "run", "demo_app/app.py",
                             "--server.headless", "true", "--server.port", str(port),
                             "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        with sync_playwright() as p:
            b = p.chromium.launch()
            page = b.new_page(viewport={"width": 1400, "height": 1000})
            for _ in range(60):
                try:
                    page.goto(f"http://127.0.0.1:{port}", timeout=5000)
                    break
                except Exception:
                    time.sleep(1)
            page.get_by_text("Relato del asegurado").wait_for(timeout=120_000)
            page.wait_for_timeout(1500)
            page.screenshot(path=str(OUT / "01_inicio.png"))
            page.locator("textarea").first.fill((EX / "relato.txt").read_text().strip())
            page.locator("input[type=file]").set_input_files(str(EX / "foto.jpg"))
            page.get_by_text("foto.jpg").wait_for(timeout=30_000)
            page.wait_for_timeout(1000)
            page.screenshot(path=str(OUT / "02_entrada.png"))
            page.get_by_role("button", name="Verificar").click()
            page.get_by_text("Decisión", exact=True).first.wait_for(timeout=600_000)
            page.wait_for_timeout(3000)
            if page.locator("[data-testid=stException]").count():
                raise RuntimeError("la demo mostró una excepción")
            page.screenshot(path=str(OUT / "03_resultado.png"), full_page=True)
            b.close()
        print("capturas en", OUT)
        return 0
    finally:
        proc.terminate()
        proc.wait(timeout=30)


if __name__ == "__main__":
    sys.exit(main())
