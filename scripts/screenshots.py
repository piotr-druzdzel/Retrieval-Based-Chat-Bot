"""Ask the running assistant some questions and photograph the page (needs Chrome and the model).

python scripts/screenshots.py [path of Chrome]
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from PIL import Image

IMAGES = Path(__file__).resolve().parents[1] / "images"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PORT = 8765


def photograph(chrome: str, profile: str, size: str, company: str, questions: list[str]) -> Path:
    """Open the page with a company and its questions, and save what a visitor sees."""
    query = urlencode([("firma", company), *(("q", question) for question in questions)])
    target = Path(profile) / f"{company}-{size}.png"
    options = [
        "--headless",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        "--virtual-time-budget=10000",
        f"--user-data-dir={profile}/chrome",
        f"--window-size={size}",
        f"--screenshot={target}",
        f"http://127.0.0.1:{PORT}/?{query}",
    ]
    subprocess.run([chrome, *options], check=True, capture_output=True, timeout=120)
    return target


def wait_for_the_service() -> None:
    for _ in range(120):
        try:
            urlopen(f"http://127.0.0.1:{PORT}/api/health", timeout=1).close()
            return
        except (URLError, TimeoutError):
            time.sleep(0.5)
    raise SystemExit("the service did not start")


def save(image: Image.Image, name: str) -> None:
    image.convert("RGB").quantize(256).save(IMAGES / name, optimize=True)


if __name__ == "__main__":
    browser = sys.argv[1] if len(sys.argv) > 1 else CHROME
    with tempfile.TemporaryDirectory() as folder:
        command = [sys.executable, "-m", "kadry.cli", "serve", "--port", str(PORT)]
        service = subprocess.Popen([*command, "--log", f"{folder}/gaps.jsonl"])
        try:
            wait_for_the_service()
            conversation = [
                "przepadnie mi zalegly urlop?",
                "dziecko ma goraczke, moge zostac w domu?",
                "czy dostane trzynastke?",
            ]
            hero = photograph(browser, folder, "1100,1035", "zawias", conversation)
            save(Image.open(hero), "conversation.png")

            same = ["czy moge pracowac zdalnie?"]
            shots = [
                Image.open(photograph(browser, folder, "560,625", company, same))
                for company in ("zawias", "latarnia")
            ]
            gap = 40
            pair = Image.new("RGB", (2 * shots[0].width + gap, shots[0].height), "white")
            pair.paste(shots[0], (0, 0))
            pair.paste(shots[1], (shots[0].width + gap, 0))
            save(pair, "two-companies.png")
        finally:
            service.terminate()
            service.wait()
