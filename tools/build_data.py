"""Build the web data (metadata, 64 px thumbnails, 256 and 128 px sheets) from the collected NGA sample.

    python tools/build_data.py <path to data/nga> [<path to outputs/nga/works.json>]
"""
import json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SRC = Path(sys.argv[1])
OUT = Path(__file__).resolve().parents[1] / "web" / "data"
COLS = 10


def donor(credit):
    credit = (credit or "").strip()
    if "Rosenwald" in credit:
        return "Rosenwald"
    if credit.startswith("Corcoran Collection"):
        return "Corcoran Collection"
    return credit or "Not recorded"


def year(text):
    text = text or ""
    found = re.search(r"\b(1[2-9]\d\d|20[0-2]\d)\b", text)
    if found:
        return int(found[1])
    found = re.search(r"\b(1[2-9]|20)(?:th|st)[ -]century", text)
    return (int(found[1]) - 1) * 100 + 50 if found else None


def tile(record):
    image = ImageOps.exif_transpose(Image.open(SRC / "images" / record["localfile"])).convert("RGB")
    return ImageOps.fit(image, (256, 256), Image.Resampling.LANCZOS)


def sheet(tiles, size, cols, name, quality):
    rows = -(-len(tiles) // cols)
    canvas = Image.new("RGB", (cols * size, rows * size))
    for i, t in enumerate(tiles):
        canvas.paste(t if t.width == size else t.resize((size, size), Image.Resampling.LANCZOS), (i % cols * size, i // cols * size))
    canvas.save(OUT / name, quality=quality, optimize=True, progressive=True)


records = [json.loads(line) for line in open(SRC / "records.jsonl", encoding="utf-8") if line.strip()]
with ThreadPoolExecutor(12) as pool:
    tiles = list(pool.map(tile, records))

works = []
for record, t in zip(records, tiles):
    small = np.asarray(t.resize((96, 96), Image.Resampling.LANCZOS), np.float32) / 255
    grey = small.mean(2)
    works.append({
        "id": record["objectid"], "title": record["title"] or "Untitled", "artist": record["attribution"] or "Unknown",
        "date": record["displaydate"] or "", "year": year(record["displaydate"]), "kind": record["classification"],
        "medium": record["medium"] or "", "credit": record["creditline"] or "", "donor": donor(record["creditline"]),
        "text": (record.get("assistivetext") or "").strip(), "iiif": record["iiifurl"],
        "f": [float((small[..., 0] - small[..., 2]).mean()), float(grey.mean()),
              float((np.abs(np.diff(grey, axis=0)).mean() + np.abs(np.diff(grey, axis=1)).mean()) / 2)],
    })
F = np.array([w["f"] for w in works])
F = np.clip((F - F.mean(0)) / F.std(0), -2.5, 2.5) / 2.5
for w, f in zip(works, F):
    w["f"] = [round(float(v), 3) for v in f]

(OUT / "works.json").write_text(json.dumps(works, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
sheet(tiles, 64, 40, "thumbs.jpg", 82)
for s in range(0, len(tiles), 100):
    sheet(tiles[s:s + 100], 256, COLS, f"256-{s // 100}.jpg", 82)
    sheet(tiles[s:s + 100], 128, COLS, f"128-{s // 100}.jpg", 84)
print(len(works), "works;", sum(w["year"] is None for w in works), "without a year;",
      round(sum(p.stat().st_size for p in OUT.glob("256-*.jpg")) / 1e6, 1), "MB at 256;",
      round(sum(p.stat().st_size for p in OUT.glob("128-*.jpg")) / 1e6, 1), "MB at 128")
