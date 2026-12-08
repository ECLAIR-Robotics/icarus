import argparse
import json
import os
from dataclasses import dataclass

import numpy as np
from PIL import ImageDraw, ImageFont
from scipy import ndimage
from skimage.graph import MCP_Geometric

from people_memory import PeopleMemory
from slam_tour import FRAME_STEP, WALL_PENALTY, crossed_regions, interior_points, load_free, segment, tinted, to_canvas

FRONTIER_PENALTY = 3.0
FRONTIER_REACH_PX = 2
ENTRY_INSET_ROWS = 6
ENTRY = 0
URGENT = (215, 40, 40)
LEAST_URGENT = (235, 185, 30)
CLEAR_GRAY = (110, 110, 110)
ROUTE_BLUE = (20, 90, 220)


def default_entry(free: np.ndarray) -> tuple[int, int]:
    row = int(np.nonzero(free)[0].min()) + ENTRY_INSET_ROWS
    return row, int(np.median(np.nonzero(free[row])[0]))


def snap(mask: np.ndarray, point: tuple[int, int]) -> tuple[int, int]:
    _, (rows, cols) = ndimage.distance_transform_edt(~mask, return_indices=True)
    return int(rows[point]), int(cols[point])


def safe_cost(free: np.ndarray, dist: np.ndarray, unknown: np.ndarray) -> np.ndarray:
    near_unknown = ndimage.binary_dilation(unknown, iterations=FRONTIER_REACH_PX)
    cost = 1.0 + WALL_PENALTY / np.maximum(dist, 1.0) + FRONTIER_PENALTY * near_unknown
    return np.where(free, cost, np.inf)


def routes(cost: np.ndarray, nodes: dict[int, tuple[int, int]]):
    costs: dict[int, dict[int, float]] = {}
    paths: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for a, start in nodes.items():
        mcp = MCP_Geometric(cost, fully_connected=True)
        cumulative, _ = mcp.find_costs([start])
        costs[a] = {b: float(cumulative[end]) for b, end in nodes.items()}
        for b, end in nodes.items():
            if a != b and np.isfinite(cumulative[end]):
                paths[(a, b)] = [tuple(p) for p in mcp.traceback(end)]
    return costs, paths


def priority_order(people: dict[int, int], costs: dict[int, dict[int, float]]) -> list[int]:
    remaining, order, current = set(people), [], ENTRY
    while remaining:
        fewest = min(people[r] for r in remaining)
        current = min((r for r in remaining if people[r] == fewest), key=lambda r: costs[current][r])
        order.append(current)
        remaining.discard(current)
    return order


def urgency_color(rank: int, total: int) -> tuple[int, int, int]:
    mix = 0.0 if total <= 1 else (rank - 1) / (total - 1)
    return tuple(round(a + (b - a) * mix) for a, b in zip(URGENT, LEAST_URGENT))


@dataclass
class Scene:
    gray: np.ndarray
    labels: np.ndarray
    regions: list[int]
    entry: tuple[int, int]
    entry_region: int
    nodes: dict[int, tuple[int, int]]
    costs: dict[int, dict[int, float]]
    paths: dict[tuple[int, int], list[tuple[int, int]]]


def build_scene(map_path: str, entry_arg: str | None) -> Scene:
    free, gray = load_free(map_path)
    labels, dist = segment(free, 2.0, 60, 2.0)
    labeled = labels > 0
    regions = [int(r) for r in np.unique(labels[labeled])]
    wanted = (int(entry_arg.split(",")[1]), int(entry_arg.split(",")[0])) if entry_arg else default_entry(free)
    entry = snap(free, wanted)
    entry_region = int(labels[snap(labeled, entry)])
    nodes = {ENTRY: entry, **interior_points(labels, dist)}
    costs, paths = routes(safe_cost(free, dist, gray == 205), nodes)
    return Scene(gray, labels, regions, entry, entry_region, nodes, costs, paths)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("map", nargs="?", default="slam_map.png")
    parser.add_argument("--prefix", default="rescue")
    parser.add_argument("--memory", default="people_memory.json")
    parser.add_argument("--entry", help="entry point as x,y pixels in the map image")
    parser.add_argument("--no-return", action="store_true")
    args = parser.parse_args()
    if not os.path.exists(args.memory):
        raise SystemExit(f"no memory file {args.memory}; make test data with: "
                         f"python people_memory.py simulate {args.map}")

    scene = build_scene(args.map, args.entry)
    gray, labels, regions = scene.gray, scene.labels, scene.regions
    entry, entry_region = scene.entry, scene.entry_region
    nodes, costs, paths = scene.nodes, scene.costs, scene.paths
    seen = PeopleMemory.load(args.memory).by_region(labels)

    status = {r: ("unsurveyed" if r not in seen else "clear" if seen[r]["count"] == 0 else "people") for r in regions}
    unreachable = [r for r in regions if r != entry_region and (ENTRY, r) not in paths]
    ranked_input = {r: seen[r]["count"] for r in regions if status[r] == "people" and r not in unreachable}
    order = priority_order(ranked_input, costs)
    rank = {region: number for number, region in enumerate(order, start=1)}
    tour = [ENTRY] + order + ([] if args.no_return or not order else [ENTRY])

    steps, legs, touched = [], [], {entry_region}
    for index, node in enumerate(tour):
        if index == 0:
            legs.append([entry])
            continue
        previous = tour[index - 1]
        path = paths[(previous, node)]
        sequence = crossed_regions(path, labels)
        target = entry_region if node == ENTRY else node
        origin = entry_region if previous == ENTRY else previous
        passed = [r for r in sequence if r != target and r != origin]
        steps.append({"visit": index, "stop": "ENTRY" if node == ENTRY else f"r{node}",
                      "priority": None if node == ENTRY else rank[node],
                      "people": None if node == ENTRY else ranked_input[node],
                      "walking_cost": round(costs[previous][node], 1),
                      "passes_through": [f"r{r}" for r in passed],
                      "back_through_already_seen": [f"r{r}" for r in passed if r in touched]})
        legs.append(path)
        touched |= set(passed) | ({node} if node != ENTRY else set())

    base = tinted(gray, labels)
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)

    def marker(draw: ImageDraw.ImageDraw, region: int) -> None:
        x, y = to_canvas(nodes[region])
        if status[region] == "people":
            color, symbol = urgency_color(rank[region], len(order)), f"P{rank[region]}"
            caption = f"{ranked_input[region]} {'person' if ranked_input[region] == 1 else 'people'}"
        elif status[region] == "clear":
            color, symbol, caption = CLEAR_GRAY, "0", "clear (empty)"
        else:
            color, symbol, caption = (255, 255, 255), "?", "not surveyed"
        draw.ellipse([x - 16, y - 16, x + 16, y + 16], fill=color, outline="black", width=2)
        draw.text((x, y), symbol, fill="black" if status[region] == "unsurveyed" else "white", font=font, anchor="mm")
        draw.text((x, y + 27), f"r{region}: {caption}", fill="black", font=small, anchor="mm",
                  stroke_width=3, stroke_fill="white")

    def frame(reached: int, pointer: tuple[float, float]):
        picture = base.copy()
        draw = ImageDraw.Draw(picture)
        for leg in legs[1 : reached + 1]:
            draw.line([to_canvas(p) for p in leg], fill=ROUTE_BLUE, width=4)
        for region in regions:
            marker(draw, region)
        x, y = to_canvas(entry)
        draw.rectangle([x - 11, y - 11, x + 11, y + 11], fill=(20, 150, 60), outline="white", width=2)
        draw.text((x + 16, y - 14), "ENTRY", fill=(20, 150, 60), font=font, stroke_width=3, stroke_fill="white")
        px, py = to_canvas(pointer)
        draw.ellipse([px - 22, py - 22, px + 22, py + 22], outline=(215, 30, 30), width=4)
        for line, text in enumerate(("P1 = fewest people = most urgent (red)", "higher P = more people, less urgent",
                                     "0 = surveyed, empty     ? = not surveyed")):
            draw.text((8, 8 + 18 * line), text, fill="black", font=small, stroke_width=2, stroke_fill="white")
        return picture

    frame(len(tour) - 1, entry).save(f"{args.prefix}.png")
    frames, durations = [frame(0, entry)], [800]
    for reached in range(1, len(tour)):
        leg = legs[reached]
        for index in list(range(FRAME_STEP, len(leg), FRAME_STEP)) + [len(leg) - 1]:
            last = index == len(leg) - 1
            frames.append(frame(reached if last else reached - 1, leg[index]))
            durations.append(700 if last else 90)
    frames[0].save(f"{args.prefix}.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0)

    result = {"image": args.map, "memory": args.memory, "entry_pixel": [entry[1], entry[0]],
              "entry_region": f"r{entry_region}",
              "regions": {f"r{r}": {"status": status[r], "people": seen[r]["count"] if r in seen else None,
                                    "last_seen": seen[r]["seen_at"] if r in seen else None,
                                    "priority": rank.get(r)} for r in regions},
              "unreachable": [f"r{r}" for r in unreachable], "tour": steps}
    with open(f"{args.prefix}.json", "w") as handle:
        json.dump(result, handle, indent=2)
    print(f"entry at pixel (x={entry[1]}, y={entry[0]}), region r{entry_region}")
    for region in regions:
        info = seen.get(region)
        detail = "not surveyed" if info is None else f"{info['count']} people (last seen {info['sightings']} sighting(s))"
        priority = f"  -> priority P{rank[region]}" if region in rank else ""
        print(f"  r{region}: {detail}{priority}")
    for step in steps:
        who = "" if step["people"] is None else f" (P{step['priority']}, {step['people']} people)"
        via = f"  via {', '.join(step['passes_through'])}" if step["passes_through"] else ""
        again = f"  [back through {', '.join(step['back_through_already_seen'])}]" if step["back_through_already_seen"] else ""
        print(f"{step['visit']}. {step['stop']}{who}{via}{again}")
    print(f"saved {args.prefix}.png, {args.prefix}.gif, {args.prefix}.json")


if __name__ == "__main__":
    main()
