"""Collect finished builds into showroom/, the static data behind the hosted page.

    uv run python scripts/make_showroom.py
"""
import json
import shutil
from pathlib import Path

from PIL import Image

from garagesplat.customise import WHEEL_STYLES, wheel_face

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "showroom"
COMMONS = "https://commons.wikimedia.org/wiki/File:"
CARS = [
    # id, name, build folder, cover photo, author, licence, file page
    ("z", "Nissan Fairlady Z", "demo_z3_triposr", "z_left_front", "Kazyakuruma", "CC BY-SA 4.0", "Nissan_FAIRLADY_Z_(Z34)_Version_ST,_2022,_left-front.jpg"),
    ("gtr", "Nissan GT-R T-spec", "demo_gtr_sf3d", "gtr_left_front", "Kazyakuruma", "CC BY-SA 4.0", "Nissan_GT-R_T-spec_(R35),_2021,_left-front.jpg"),
    ("tesla", "Tesla Model 3", "tesla", "tesla_front_left", "Kazyakuruma", "CC0", "Tesla_Model_3_(2023),_long_range,_Japan,_left-front.jpg"),
    ("mx5", "Mazda MX-5", "mx5", "mx5_front_right", "DieselFordMondeo", "CC BY-SA 4.0", "2001_Mazda_MX-5_S_(NB)_-_1.8_(140PS)_petrol_manual_-_2025-05-05,_front_right.jpg"),
]

index = []
for cid, name, build, cover, author, licence, page in CARS:
    src, dst = ROOT / "data" / build, OUT / cid
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("initial.glb", "refined.glb", "masks.png", "provenance.png", "report.json"):
        shutil.copy(src / f, dst / f)
    im = Image.open(ROOT / f"examples/photos/{cover}.jpg").convert("RGB")
    im.thumbnail((900, 900))
    im.save(dst / "photo.jpg", quality=84)
    photos = len(json.loads((src / "report.json").read_text())["views"])
    index.append({"id": cid, "name": name, "photos": photos, "credit": author, "licence": licence, "source": COMMONS + page})
(OUT / "wheels").mkdir(exist_ok=True)
for style in WHEEL_STYLES[1:]:
    Image.fromarray((wheel_face(style) * 255).astype("uint8")).save(OUT / f"wheels/{style}.png")
(OUT / "cars.json").write_text(json.dumps(index, indent=1))
