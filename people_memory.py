import argparse
import json
import os
import time

import numpy as np

from slam_tour import load_free, segment


class PeopleMemory:
    def __init__(self, sightings: list[dict] | None = None) -> None:
        self.sightings = sightings or []

    @classmethod
    def load(cls, path: str) -> "PeopleMemory":
        if not os.path.exists(path):
            return cls()
        with open(path) as handle:
            return cls(json.load(handle)["sightings"])

    def save(self, path: str) -> None:
        with open(path, "w") as handle:
            json.dump({"note": "x,y are pixels in the map image; use map-frame meters on the real robot",
                       "sightings": self.sightings}, handle, indent=2)

    def add(self, x: int, y: int, count: int, seen_at: float | None = None) -> None:
        self.sightings.append({"x": int(x), "y": int(y), "count": int(count),
                               "seen_at": time.time() if seen_at is None else seen_at})

    def by_region(self, labels: np.ndarray) -> dict[int, dict]:
        latest: dict[int, dict] = {}
        for sighting in self.sightings:
            region = int(labels[sighting["y"], sighting["x"]])
            if region == 0:
                continue
            entry = latest.setdefault(region, {"count": 0, "seen_at": -1.0, "sightings": 0})
            entry["sightings"] += 1
            if sighting["seen_at"] >= entry["seen_at"]:
                entry["count"], entry["seen_at"] = sighting["count"], sighting["seen_at"]
        return latest


def simulate(map_path: str, seed: int, out_path: str) -> None:
    free, _ = load_free(map_path)
    labels, _ = segment(free, 2.0, 60, 2.0)
    rng = np.random.default_rng(seed)
    memory = PeopleMemory()
    start = time.time()
    for order, region in enumerate(np.unique(labels[labels > 0])):
        ys, xs = np.nonzero(labels == region)
        pick = int(rng.integers(len(ys)))
        memory.add(xs[pick], ys[pick], int(rng.integers(0, 5)), seen_at=start + order)
    memory.save(out_path)
    print(f"saved {len(memory.sightings)} simulated sightings to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sim = sub.add_parser("simulate", help="make fake exploration sightings for testing")
    sim.add_argument("map")
    sim.add_argument("--seed", type=int, default=7)
    sim.add_argument("--out", default="people_memory.json")
    add = sub.add_parser("add", help="record one sighting")
    add.add_argument("--memory", default="people_memory.json")
    add.add_argument("--x", type=int, required=True)
    add.add_argument("--y", type=int, required=True)
    add.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    if args.command == "simulate":
        simulate(args.map, args.seed, args.out)
    else:
        memory = PeopleMemory.load(args.memory)
        memory.add(args.x, args.y, args.count)
        memory.save(args.memory)
        print(f"recorded {args.count} people at pixel ({args.x}, {args.y}); {len(memory.sightings)} sightings stored")


if __name__ == "__main__":
    main()
