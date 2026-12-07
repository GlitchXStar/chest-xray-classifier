"""
scripts/capture_app_screenshot.py — Captures headless browser screenshot of running Gradio app.
"""

import os
import sys
import time
import subprocess
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUT_IMG = ROOT_DIR / "outputs" / "evaluation" / "app_phase4" / "gradio_app_screenshot.png"
CHROME_PATH = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
PORT = 7865

def capture():
    print(f"Launching app.py on port {PORT}...")
    proc = subprocess.Popen(
        [sys.executable, "app.py"],
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    ready = False
    for _ in range(25):
        time.sleep(2)
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/")
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.getcode() == 200:
                    ready = True
                    break
        except Exception:
            pass

    if not ready:
        proc.terminate()
        raise RuntimeError("App did not start in time.")

    print(f"Server is ready. Capturing screenshot via Chrome to {OUT_IMG}...")
    time.sleep(3)
    chrome_cmd = [
        CHROME_PATH,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--virtual-time-budget=8000",
        "--run-all-compositor-stages-before-draw",
        f"--screenshot={str(OUT_IMG)}",
        "--window-size=1280,1024",
        f"http://127.0.0.1:{PORT}/"
    ]
    subprocess.run(chrome_cmd, timeout=25)

    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()

    assert OUT_IMG.exists() and OUT_IMG.stat().st_size > 1000, "Screenshot failed!"
    print(f"✓ Successfully captured Gradio UI screenshot: {OUT_IMG} ({OUT_IMG.stat().st_size} bytes)")

if __name__ == '__main__':
    capture()
