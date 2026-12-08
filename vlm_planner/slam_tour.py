import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.graph import MCP_Geometric
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from plan_tour import best_tour

FREE_MIN = 250
SCALE = 6
WALL_PENALTY = 6.0
FRAME_STEP = 4
PALETTE = [(230, 80, 80), (80, 140, 230), (90, 190, 110), (240, 190, 60), (170, 100, 220),
           (70, 200, 200), (240, 130, 60), (150, 150, 150), (220, 100, 170), (120, 170, 60),
           (60, 90, 160), (190, 120, 90)]


def load_free(path: str) -> tuple[np.ndarray, np.ndarray]:
    gray = np.array(Image.open(path).convert("L"))
    free = gray >= FREE_MIN
    components, count = ndimage.label(free, structure=np.ones((3, 3)))
    if count == 0:
        sys.exit("no free space found in the map")
    sizes = ndimage.sum(free, components, range(1, count + 1))
    return components == 1 + int(np.argmax(sizes)), gray


def dominant_neighbor(labels: np.ndarray, region: int) -> int | None:
    mask = labels == region
    ring = ndimage.binary_dilation(mask, structure=np.ones((3, 3))) & ~mask & (labels > 0)
    if not ring.any():
        return None
    values, counts = np.unique(labels[ring], return_counts=True)
    return int(values[np.argmax(counts)])


def merge_small(labels: np.ndarray, min_region: int) -> np.ndarray:
    while True:
        ids, counts = np.unique(labels[labels > 0], return_counts=True)
        small = [(count, region) for region, count in zip(ids, counts) if count < min_region]
        if not small:
            return labels
        for count, region in sorted(small):
            neighbor = dominant_neighbor(labels, int(region))
            if neighbor is not None:
                labels[labels == region] = neighbor
                break
        else:
            return labels


def merge_wide(labels: np.ndarray, dist: np.ndarray, ratio: float) -> np.ndarray:
    while True:
        borders = find_openings(labels)
        width = {int(r): 2 * float(dist[labels == r].max()) for r in np.unique(labels[labels > 0])}
        worst = None
        for (a, b), cells in borders.items():
            score = len(cells) / min(width[a], width[b])
            if score > ratio and (worst is None or score > worst[0]):
                worst = (score, a, b)
        if worst is None:
            return labels
        print(f"merging r{worst[2]} into r{worst[1]}: opening is {worst[0]:.1f}x as wide as the narrower side")
        labels[labels == worst[2]] = worst[1]


def segment(free: np.ndarray, prominence: float, min_region: int, ratio: float) -> tuple[np.ndarray, np.ndarray]:
    dist = ndimage.distance_transform_edt(free)
    markers, _ = ndimage.label(h_maxima(dist, prominence))
    labels = watershed(-dist, markers, mask=free)
    labels = merge_small(labels, min_region)
    labels = merge_wide(labels, dist, ratio)
    ids = np.unique(labels[labels > 0])
    renumbered = np.zeros_like(labels)
    for new, old in enumerate(ids, start=1):
        renumbered[labels == old] = new
    return renumbered, dist


def find_openings(labels: np.ndarray) -> dict[tuple[int, int], list[tuple[float, float]]]:
    borders: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for dy, dx in ((0, 1), (1, 0)):
        a = labels[: labels.shape[0] - dy, : labels.shape[1] - dx]
        b = labels[dy:, dx:]
        ys, xs = np.nonzero((a > 0) & (b > 0) & (a != b))
        for y, x in zip(ys, xs):
            key = (int(min(a[y, x], b[y, x])), int(max(a[y, x], b[y, x])))
            borders.setdefault(key, []).append((y + dy / 2, x + dx / 2))
    return borders


def interior_points(labels: np.ndarray, dist: np.ndarray) -> dict[int, tuple[int, int]]:
    points = {}
    for region in np.unique(labels[labels > 0]):
        masked = np.where(labels == region, dist, -1)
        y, x = np.unravel_index(np.argmax(masked), masked.shape)
        points[int(region)] = (int(y), int(x))
    return points


def walking_paths(free: np.ndarray, dist: np.ndarray, points: dict[int, tuple[int, int]]):
    cost = np.where(free, 1.0 + WALL_PENALTY / np.maximum(dist, 1.0), np.inf)
    costs: dict[int, dict[int, float]] = {}
    paths: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for region, start in points.items():
        mcp = MCP_Geometric(cost, fully_connected=True)
        cumulative, _ = mcp.find_costs([start])
        costs[region] = {}
        for other, end in points.items():
            costs[region][other] = float(cumulative[end])
            if other != region:
                paths[(region, other)] = [tuple(p) for p in mcp.traceback(end)]
    return costs, paths


def crossed_regions(path: list[tuple[int, int]], labels: np.ndarray) -> list[int]:
    sequence: list[int] = []
    for y, x in path:
        region = int(labels[y, x])
        if region > 0 and (not sequence or sequence[-1] != region):
            sequence.append(region)
    return sequence


def tinted(gray: np.ndarray, labels: np.ndarray | None) -> Image.Image:
    rgb = np.stack([gray] * 3, axis=-1).astype(float)
    if labels is not None:
        for region in np.unique(labels[labels > 0]):
            color = np.array(PALETTE[(int(region) - 1) % len(PALETTE)], dtype=float)
            mask = labels == region
            rgb[mask] = 0.55 * rgb[mask] + 0.45 * color
    picture = Image.fromarray(rgb.astype(np.uint8))
    return picture.resize((picture.width * SCALE, picture.height * SCALE), Image.NEAREST)


def to_canvas(point: tuple[float, float]) -> tuple[float, float]:
    return (point[1] + 0.5) * SCALE, (point[0] + 0.5) * SCALE


def draw_layout(gray, labels, points, area, openings) -> Image.Image:
    picture = tinted(gray, labels)
    draw = ImageDraw.Draw(picture)
    font = ImageFont.load_default(size=15)
    for region, point in points.items():
        x, y = to_canvas(point)
        draw.text((x, y), f"r{region} {area[region]:.0%}", fill="black", font=font, anchor="mm",
                  stroke_width=3, stroke_fill="white")
    for number, (pair, info) in enumerate(openings.items(), start=1):
        x, y = to_canvas(info["at"])
        draw.polygon([(x, y - 9), (x + 9, y), (x, y + 9), (x - 9, y)], fill=(210, 30, 30), outline="white")
        draw.text((x + 11, y - 12), f"o{number}", fill=(210, 30, 30), font=font, stroke_width=3, stroke_fill="white")
    return picture


def main() -> None:
    source = sys.argv[1] if len(sys.argv) > 1 else "slam_map.png"
    prefix = sys.argv[2] if len(sys.argv) > 2 else "slam"
    prominence = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    min_region = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    ratio = float(sys.argv[5]) if len(sys.argv) > 5 else 1.2

    free, gray = load_free(source)
    labels, dist = segment(free, prominence, min_region, ratio)
    regions = [int(r) for r in np.unique(labels[labels > 0])]
    total = int((labels > 0).sum())
    area = {r: float((labels == r).sum()) / total for r in regions}
    points = interior_points(labels, dist)
    borders = find_openings(labels)
    openings = {pair: {"at": tuple(np.mean(cells, axis=0)), "width_px": len(cells)} for pair, cells in borders.items()}
    costs, paths = walking_paths(free, dist, points)

    start = max(area, key=lambda r: area[r])
    others = [r for r in regions if r != start]
    tour = [start] + best_tour(start, others, costs, area, labels.shape[1] * 2) + [start]

    steps, legs, seen = [], [], set()
    for rank, region in enumerate(tour, start=1):
        path = [points[region]] if rank == 1 else paths[(tour[rank - 2], region)]
        crossed = [] if rank == 1 else crossed_regions(path, labels)[1:-1]
        steps.append({"rank": rank, "region": f"r{region}", "area": round(area[region], 3),
                      "cost": None if rank == 1 else round(costs[tour[rank - 2]][region], 1),
                      "passes_through": [f"r{r}" for r in crossed], "revisits": [f"r{r}" for r in crossed if r in seen]})
        legs.append(path)
        seen.add(region)

    draw_layout(gray, labels, points, area, openings).save(f"{prefix}_layout.png")
    base = tinted(gray, labels)
    font = ImageFont.load_default(size=15)

    def frame(reached: int, pointer: tuple[float, float]) -> Image.Image:
        picture = base.copy()
        draw = ImageDraw.Draw(picture)
        for leg in legs[1 : reached + 1]:
            draw.line([to_canvas(p) for p in leg], fill=(20, 90, 220), width=4)
        drawn = set()
        for number, region in enumerate(tour[: reached + 1], start=1):
            if region in drawn:
                continue
            drawn.add(region)
            x, y = to_canvas(points[region])
            draw.ellipse([x - 12, y - 12, x + 12, y + 12], fill=(20, 90, 220), outline="white", width=2)
            draw.text((x, y), str(number), fill="white", font=font, anchor="mm")
        x, y = to_canvas(pointer)
        draw.ellipse([x - 19, y - 19, x + 19, y + 19], outline=(215, 30, 30), width=5)
        return picture

    frame(len(tour) - 1, points[start]).save(f"{prefix}_tour.png")
    frames, durations = [frame(0, points[start])], [800]
    for reached in range(1, len(tour)):
        leg = legs[reached]
        for index in list(range(FRAME_STEP, len(leg), FRAME_STEP)) + [len(leg) - 1]:
            frames.append(frame(reached - 1 if index < len(leg) - 1 else reached, leg[index]))
            durations.append(90 if index < len(leg) - 1 else 700)
    frames[0].save(f"{prefix}_tour.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0)

    result = {"image": source, "regions": {f"r{r}": {"area": round(area[r], 3), "interior": points[r]} for r in regions},
              "openings": [{"id": f"o{n}", "between": [f"r{a}", f"r{b}"], "at": [round(float(v), 1) for v in info["at"]],
                            "width_px": info["width_px"]} for n, ((a, b), info) in enumerate(openings.items(), start=1)],
              "tour": steps}
    with open(f"{prefix}_tour.json", "w") as handle:
        json.dump(result, handle, indent=2)
    print(f"{len(regions)} regions, {len(openings)} openings")
    for r in sorted(regions, key=lambda r: -area[r]):
        print(f"  r{r}: {area[r]:.0%} of the free space")
    for number, ((a, b), info) in enumerate(openings.items(), start=1):
        print(f"  o{number}: r{a} <-> r{b}, {info['width_px']} px wide")
    for step in steps:
        extra = f"  via {', '.join(step['passes_through'])}" if step["passes_through"] else ""
        again = f"  (REVISITS {', '.join(step['revisits'])})" if step["revisits"] else ""
        print(f"{step['rank']}. {step['region']}{extra}{again}")
    print(f"saved {prefix}_layout.png, {prefix}_tour.png, {prefix}_tour.gif, {prefix}_tour.json")


if __name__ == "__main__":
    main()
