"""Download the 24 Kodak photos used by stress_test.py into data/kodak/.
Usage: python fetch_kodak.py
"""
from __future__ import annotations
import urllib.request
from pathlib import Path
from PIL import Image
URL = "https://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"
OUT = Path("data/kodak")
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for i in range(1, 25):
        dst = OUT / f"kodim{i:02d}.png"
        if not dst.exists():
            with urllib.request.urlopen(URL.format(i), timeout=60) as r:
                dst.write_bytes(r.read())
        Image.open(dst).load()          # fail loudly on a truncated download
    print(f"24 Kodak photos ready in {OUT}")
if __name__ == "__main__":
    main()
