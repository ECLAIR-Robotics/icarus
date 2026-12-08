from collections import deque

Point = list[float]


def clean_graph(places: list[dict], connections: list[dict], uncertain: list[dict]) -> dict:
    ids = [place["id"] for place in places]
    known = set(ids)
    kept: dict[frozenset[str], dict] = {}
    dropped: list[dict] = []
    for connection in connections:
        pair = frozenset((connection.get("a"), connection.get("b")))
        if len(pair) != 2 or not pair <= known:
            dropped.append({"connection": connection, "reason": "unknown place or self-loop"})
        elif pair in kept:
            dropped.append({"connection": connection, "reason": "duplicate"})
        else:
            kept[pair] = connection
    numbered = [{"id": f"c{number}", **connection} for number, connection in enumerate(kept.values(), start=1)]
    return {
        "places": places,
        "connections": numbered,
        "uncertain": uncertain,
        "dropped": dropped,
    }


def adjacency(graph: dict) -> dict[str, list[str]]:
    neighbors: dict[str, list[str]] = {place["id"]: [] for place in graph["places"]}
    for connection in graph["connections"]:
        neighbors[connection["a"]].append(connection["b"])
        neighbors[connection["b"]].append(connection["a"])
    return neighbors


def shortest_route(neighbors: dict[str, list[str]], start: str, goal: str) -> list[str] | None:
    parents: dict[str, str | None] = {start: None}
    queue = deque([start])
    while queue:
        current = queue.popleft()
        if current == goal:
            route = []
            while current is not None:
                route.append(current)
                current = parents[current]
            return route[::-1]
        for neighbor in neighbors[current]:
            if neighbor not in parents:
                parents[neighbor] = current
                queue.append(neighbor)
    return None


def all_routes(graph: dict) -> dict:
    neighbors = adjacency(graph)
    ids = [place["id"] for place in graph["places"]]
    routes: dict[str, list[str]] = {}
    unreachable: list[list[str]] = []
    for index, start in enumerate(ids):
        for goal in ids[index + 1 :]:
            route = shortest_route(neighbors, start, goal)
            if route is None:
                unreachable.append([start, goal])
            else:
                routes[f"{start}->{goal}"] = route
    return {"routes": routes, "unreachable": unreachable}
