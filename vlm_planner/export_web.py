import argparse
import base64
import io
import json
import os

import numpy as np
from PIL import Image

from people_memory import PeopleMemory
from slam_rescue import ENTRY, build_scene
from slam_tour import PALETTE, SCALE, crossed_regions

OVERLAY_ALPHA = 120
TEMPLATE = os.path.join("web", "template.html")
TOKEN = "__DATA__"


def data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def map_images(gray: np.ndarray, labels: np.ndarray, regions: list[int]) -> tuple[str, str]:
    height, width = gray.shape
    size = (width * SCALE, height * SCALE)
    base = Image.fromarray(gray).convert("RGB").resize(size, Image.NEAREST)
    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    for region in regions:
        overlay[labels == region] = (*PALETTE[(region - 1) % len(PALETTE)], OVERLAY_ALPHA)
    return data_uri(base), data_uri(Image.fromarray(overlay, "RGBA").resize(size, Image.NEAREST))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("map", nargs="?", default="slam_map.png")
    parser.add_argument("--memory", default="people_memory.json")
    parser.add_argument("--entry", help="entry point as x,y pixels in the map image")
    parser.add_argument("--live", action="store_true", help="data is real, not simulated: hides the badge")
    parser.add_argument("--resolution", type=float, help="map resolution in meters per pixel")
    parser.add_argument("--out", default=os.path.join("web", "index.html"))
    args = parser.parse_args()

    scene = build_scene(args.map, args.entry)
    seen = PeopleMemory.load(args.memory).by_region(scene.labels)
    height, width = scene.gray.shape
    base, overlay = map_images(scene.gray, scene.labels, scene.regions)
    total = int((scene.labels > 0).sum())

    paths = {}
    for (a, b), cells in scene.paths.items():
        origin = scene.entry_region if a == ENTRY else a
        target = scene.entry_region if b == ENTRY else b
        via = [r for r in crossed_regions(cells, scene.labels) if r not in (origin, target)]
        paths[f"{a}>{b}"] = {"pts": [[int(x), int(y)] for y, x in cells], "via": via}

    nodes = [ENTRY, *scene.regions]
    data = {
        "source": {"map": os.path.basename(args.map), "simulated": not args.live, "resolution": args.resolution},
        "map": {"w": int(width), "h": int(height), "scale": SCALE, "base": base, "overlay": overlay},
        "entry": {"x": int(scene.entry[1]), "y": int(scene.entry[0]), "region": scene.entry_region},
        "regions": [{"id": r, "area": round(float((scene.labels == r).sum()) / total, 3),
                     "x": int(scene.nodes[r][1]), "y": int(scene.nodes[r][0]),
                     "color": list(PALETTE[(r - 1) % len(PALETTE)]),
                     "count": seen[r]["count"] if r in seen else None,
                     "last_seen": seen[r]["seen_at"] if r in seen else None} for r in scene.regions],
        "costs": {str(a): {str(b): (round(scene.costs[a][b], 2) if np.isfinite(scene.costs[a][b]) else None)
                           for b in nodes} for a in nodes},
        "paths": paths,
    }
    with open(TEMPLATE) as handle:
        template = handle.read()
    if TOKEN not in template:
        raise SystemExit(f"{TEMPLATE} has no {TOKEN} placeholder")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as handle:
        handle.write(template.replace(TOKEN, json.dumps(data, separators=(",", ":"))))
    size_kb = os.path.getsize(args.out) / 1024
    print(f"{len(scene.regions)} regions, {len(paths)} routes exported; wrote {args.out} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
