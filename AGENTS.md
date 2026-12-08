# AGENTS.md

Guide for AI agents and developers working on the rescue-priority tooling in this repo (ECLAIR Robotics "icarus", MARS robot, `innate-os` submodule).

## What this is

A pipeline that turns a SLAM occupancy-grid map plus a memory of how many people were seen in each area into a **rescue visit order and a safe route**, with a web page to view and play it.

Priority rule (approved by the user, do not change without asking):
- The robot starts at an **entry point**. Each region has a remembered people count (0-4, simulated for now).
- **Fewest people (>= 1) = most urgent (P1)**: isolated people are more likely to be in distress.
- Count 0 = surveyed and clear (gray marker, not visited). No sighting = unsurveyed "?" (not ranked, not visited).
- Ties go to the nearest region first. The route returns to the entry at the end.
- Routes only use mapped free space, keep away from walls and avoid cells next to unknown space.

## Layout

| File | Role |
|---|---|
| `slam_map.png` | Input SLAM map (138x187). Pixel values: 254 free, 0 occupied, 205 unknown. |
| `slam_tour.py` | Shared helpers: `load_free`, `segment` (watershed rooms), `interior_points`, `crossed_regions`, `tinted`, `to_canvas`; constants `SCALE`, `PALETTE`, `WALL_PENALTY`. Also its own CLI for layout/tour output. |
| `slam_rescue.py` | Main script. `build_scene(map, entry)` returns a `Scene` (labels, regions, entry, costs, paths); `priority_order`; CLI writes `rescue.png/.gif/.json`. |
| `people_memory.py` | `PeopleMemory` (sightings as `{x, y, count, seen_at}` in map pixels). `simulate` gives every region a random 0-4. `add` records a sighting. |
| `export_web.py` | Builds `web/index.html` from `web/template.html` by replacing `__DATA__` with map images, regions, costs and all pairwise paths. |
| `web/template.html` | The page source (HTML/CSS/JS). Edit this, never `web/index.html`. |
| `web/index.html` | Generated output. Overwritten on every export. |
| `vlm_client.py` | `ask_vlm(image_path, prompt)`: Claude via headless Claude Code (no API key) or the Anthropic API (`VLM_BACKEND`). For future people-counting from camera frames. Not used by the pipeline yet. |
| `image_tools.py` | `upscale`, `crop_region` helpers. |
| `plan_tour.py`, `map_graph.py` | Only `best_tour` and `adjacency` are used, and `slam_tour.py` imports `plan_tour`, which imports `map_graph`. Keep both files. |
| `people_memory.json` | Simulated sightings (seed 7). Replace with real data later. |
| `icarus/` | The user's own ROS package and stubs (`icarus_node.py`, `map_utils.py`). Do not modify without being asked. |

## Run it

Use the repo venv (`.venv`: anthropic, pillow, numpy, scipy, scikit-image).

```bash
# fake sightings for every region
.venv/bin/python people_memory.py simulate slam_map.png --seed 7 --out people_memory.json

# record a real sighting
.venv/bin/python people_memory.py add --x 47 --y 64 --count 2

# static outputs: rescue.png, rescue.gif, rescue.json
.venv/bin/python slam_rescue.py slam_map.png --memory people_memory.json [--entry x,y] [--no-return]

# web page (add --live to hide the "Simulated data" badge, --resolution m_per_px for meters)
.venv/bin/python export_web.py slam_map.png [--memory ...] [--entry x,y]

# serve locally, then open http://localhost:8000/
cd web && python3 -m http.server 8000 --bind 127.0.0.1
```

Segmentation is slow-ish and prints "merging rX into rY" lines; that is normal.

## Things to know before changing code

- **Coordinates:** map pixels, `x` = column, `y` = row. Python paths are `(row, col)`; the exported JSON uses `[x, y]`.
- **Store sightings as coordinates, not region IDs.** Region IDs change when segmentation changes; `by_region` re-assigns sightings each run. Latest sighting per region wins.
- **Segmentation settings:** `segment(free, prominence=2.0, min_region=60, ratio=2.0)`. A ratio of 1.2 over-merged the pillar hall, so 2.0 is deliberate.
- **Entry point:** the PNG has no real entry. The default is the topmost free row + 6, at the median column (about x=50, y=6, region r1). This is an assumption; real deployments should pass `--entry`.
- **Two implementations of the ordering:** `priority_order` in `slam_rescue.py` and `computeOrder` in `web/template.html`. Keep them identical. Current expected result for the simulated data: r4, r5, r3, r1, r2, then ENTRY. After any ordering change, compare against `rescue.json`.
- **The page's data is precomputed.** Editing counts in the browser re-ranks live, but a new map or entry needs `export_web.py` again.
- **`slam_rescue.py` still prints "? = not surveyed" in the PNG legend**, and unsurveyed rooms are never visited. Whether they should be visited is an open question for the user.
- The page works as a local file and over localhost. Counts persist in the browser's localStorage, keyed by map name.

## Not built yet

- Real people detection: run the VLM on camera frames and convert detections to map-frame sightings.
- Sweep or coverage plan inside each room.
- Frontier exploration targets.
- Live map updates from `mars_nav` (`/nav/change_mode`, `/nav/save_map`) on the robot.

## Working rules for this user

- **Never commit or push** unless explicitly asked. All of this work is local and untracked.
- **Never use, print or commit an API key.** There is no key; use the headless Claude Code backend. Do not touch the user's college Claude subscription settings.
- **Deletions:** list the exact filenames first and delete only after explicit consent. `test_map.jpg`, `answer_key.json` and `stage1_result.json` are leftovers from the old floor-plan tests, and the user has not decided on them.
- Verify any connection or route the user calls "false" before removing it; an earlier "false" door turned out to be real.
- Geometry on the SLAM map is exact; use the VLM for perception (counting, naming), not for route finding.
