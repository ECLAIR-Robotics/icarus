import json
import math
import sys

from PIL import Image

from map_graph import adjacency

INF = float("inf")
PRIORITY_WEIGHT = 1.0


def edge_lengths(graph: dict, size: tuple[int, int]) -> dict[tuple[str, str], float]:
    centers = {p["id"]: (p["center"][0] * size[0], p["center"][1] * size[1]) for p in graph["places"]}
    lengths = {}
    for connection in graph["connections"]:
        a, b = centers[connection["a"]], centers[connection["b"]]
        if connection.get("at"):
            door = (connection["at"][0] * size[0], connection["at"][1] * size[1])
            lengths[(connection["a"], connection["b"])] = math.dist(a, door) + math.dist(door, b)
        else:
            lengths[(connection["a"], connection["b"])] = math.dist(a, b)
    return lengths


def all_pairs(ids: list[str], lengths: dict[tuple[str, str], float]):
    dist = {a: {b: 0.0 if a == b else INF for b in ids} for a in ids}
    step = {a: {b: None for b in ids} for a in ids}
    for (a, b), length in lengths.items():
        if length < dist[a][b]:
            dist[a][b] = dist[b][a] = length
            step[a][b], step[b][a] = b, a
    for k in ids:
        for i in ids:
            for j in ids:
                if dist[i][k] + dist[k][j] < dist[i][j]:
                    dist[i][j] = dist[i][k] + dist[k][j]
                    step[i][j] = step[i][k]
    return dist, step


def route(step: dict, a: str, b: str) -> list[str]:
    path = [a]
    while a != b:
        a = step[a][b]
        path.append(a)
    return path


def component(start: str, neighbors: dict[str, list[str]]) -> set[str]:
    seen, stack = {start}, [start]
    while stack:
        for neighbor in neighbors[stack.pop()]:
            if neighbor not in seen:
                seen.add(neighbor)
                stack.append(neighbor)
    return seen


def best_tour(start: str, others: list[str], dist: dict, area: dict[str, float], width: int) -> list[str]:
    count = len(others)
    if count == 0:
        return []
    weight = PRIORITY_WEIGHT * width
    best: dict[tuple[int, int], tuple[float, int | None]] = {}
    for j in range(count):
        best[(1 << j, j)] = (dist[start][others[j]] + weight * area[others[j]], None)
    for mask in range(1, 1 << count):
        visited = bin(mask).count("1")
        for j in range(count):
            if (mask, j) not in best:
                continue
            cost = best[(mask, j)][0]
            for k in range(count):
                if mask & (1 << k):
                    continue
                grown = mask | (1 << k)
                total = cost + dist[others[j]][others[k]] + weight * area[others[k]] * (visited + 1)
                if (grown, k) not in best or total < best[(grown, k)][0]:
                    best[(grown, k)] = (total, j)
    full = (1 << count) - 1
    last = min(range(count), key=lambda j: best[(full, j)][0] + dist[others[j]][start])
    order, mask, current = [], full, last
    while current is not None:
        order.append(others[current])
        mask, current = mask ^ (1 << current), best[(mask, current)][1]
    return order[::-1]


def main() -> None:
    graph_path, out_path = sys.argv[1], sys.argv[2]
    with open(graph_path) as handle:
        graph = json.load(handle)
    size = Image.open(graph["image"]).size
    places = {place["id"]: place for place in graph["places"]}
    area = {place_id: place["area"] for place_id, place in places.items()}
    neighbors = adjacency(graph)

    start = max(area, key=lambda place_id: area[place_id])
    reachable = component(start, neighbors)
    excluded = sorted(set(places) - reachable)
    ids = [place_id for place_id in places if place_id in reachable]
    dist, step = all_pairs(ids, {k: v for k, v in edge_lengths(graph, size).items() if k[0] in reachable})
    others = [place_id for place_id in ids if place_id != start]
    tour = [start] + best_tour(start, others, dist, area, size[0]) + [start]

    steps, seen, total = [], set(), 0.0
    for rank, place_id in enumerate(tour, start=1):
        path = [place_id] if rank == 1 else route(step, tour[rank - 2], place_id)
        total += 0.0 if rank == 1 else dist[tour[rank - 2]][place_id]
        passed = [p for p in path[1:-1] if p in seen]
        seen.add(place_id)
        reason = ("start: the largest place" if rank == 1 else
                  "return to the start" if rank == len(tour) else "next on the tour")
        steps.append({"rank": rank, "id": place_id, "reason": reason, "route": path, "hops": len(path) - 1,
                      "passes_through_visited": passed, "center": places[place_id]["center"]})
    dead_ends = sorted(p for p in ids if len(neighbors[p]) == 1)
    result = {"image": graph["image"], "graph": graph_path, "scenario": "closed tour", "start": start,
              "order": steps, "excluded_unreachable": excluded, "dead_ends": dead_ends,
              "total_length_px": round(total), "problems": []}
    with open(out_path, "w") as handle:
        json.dump(result, handle, indent=2)
    for item in steps:
        extra = f"  (passes back through {', '.join(item['passes_through_visited'])})" if item["passes_through_visited"] else ""
        print(f"{item['rank']}. {item['id']}{extra}")
    print(f"dead-end places (one door): {dead_ends or 'none'}")
    print(f"not reachable from the start, left out: {excluded or 'none'}")
    print(f"total walking length: {round(total)} px; saved to {out_path}")


if __name__ == "__main__":
    main()
