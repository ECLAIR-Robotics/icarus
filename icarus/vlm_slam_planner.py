"""SLAM + VLM high-level waypoint planner (bridges sri/slam-navigation and nidhi-vlm).

Takes a top-down view of the live ROS 2 `/map` (nav_msgs/OccupancyGrid) — or a saved SLAM map
PNG in offline demo mode — segments rooms/regions, annotates robot pose and people-memory
status, queries Claude Vision (ANTHROPIC_API_KEY) with the configured prompt and priority order,
converts the selected waypoint to ROS `map`-frame meters, and publishes it to `/goal_pose`
for `icarus_slam_navigation` (Nav2).

Run as a ROS 2 node:
    ros2 run icarus vlm_slam_planner

Or import `VlmSlamPlannerEngine` directly from `icarus.demo_orchestrator` without ROS 2.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vlm_planner.vlm_client import DEFAULT_MODEL, VlmError, ask_vlm  # noqa: E402

DEFAULT_PROMPT = (
    "You are the high-level search-and-rescue mission planner for the MARS ground robot. "
    "Examine the annotated top-down SLAM map. Free space is light, walls are dark, unknown "
    "areas are gray, and segmented rooms are labeled r1..rN with their current people count "
    "and status. Choose the SINGLE best next room and free-space entry waypoint for the robot "
    "to navigate to next according to the priority order so the local distress-RL / YOLO "
    "person finder can search that room."
)

PRIORITY_MODES = {
    "fewest_people_first": (
        "Priority 1 (highest urgency): rooms with the FEWEST confirmed people (>= 1) first "
        "(isolated victims have highest priority), breaking ties by shortest distance from the robot; "
        "then unsurveyed rooms nearest to the robot; skip rooms marked clear/visited."
    ),
    "nearest_unvisited": (
        "Visit the nearest unvisited room (with people or unsurveyed) to minimize travel time, "
        "skipping rooms already marked clear or visited."
    ),
    "most_people_first": (
        "Prioritize rooms with the MOST reported people first, breaking ties by shortest distance, "
        "then unsurveyed rooms."
    ),
    "custom": "Follow the custom room priority list and mission instructions provided below.",
}

REGION_PALETTE = [
    (96, 165, 250),   # blue
    (52, 211, 153),   # emerald
    (251, 191, 36),   # amber
    (244, 114, 182),  # pink
    (167, 139, 250),  # violet
    (248, 113, 113),  # red
    (45, 212, 191),   # teal
    (251, 146, 60),   # orange
]


@dataclass
class MapGrid:
    """Unified representation of a 2D SLAM occupancy grid (ROS /map or PNG)."""

    gray: np.ndarray          # (H, W) uint8, top-left origin: 254=free, 0=occupied, 205=unknown
    resolution: float = 0.05  # meters per pixel
    origin_x: float = 0.0     # world X of bottom-left cell (ROS convention)
    origin_y: float = 0.0     # world Y of bottom-left cell (ROS convention)

    @property
    def height(self) -> int:
        return int(self.gray.shape[0])

    @property
    def width(self) -> int:
        return int(self.gray.shape[1])

    def px_to_world(self, px: float, py: float) -> tuple[float, float]:
        """Convert image pixel (px, py) with top-left origin to ROS map meters (x, y)."""
        wx = self.origin_x + (px + 0.5) * self.resolution
        wy = self.origin_y + (self.height - 1.0 - py + 0.5) * self.resolution
        return float(wx), float(wy)

    def world_to_px(self, wx: float, wy: float) -> tuple[float, float]:
        """Convert ROS map meters (x, y) to image pixel (px, py) with top-left origin."""
        px = (wx - self.origin_x) / self.resolution - 0.5
        py = self.height - 1.0 - ((wy - self.origin_y) / self.resolution - 0.5)
        return float(px), float(py)

    @classmethod
    def from_png(cls, path: Path, resolution: float = 0.05) -> MapGrid:
        gray = np.array(Image.open(path).convert("L"), dtype=np.uint8)
        h, w = gray.shape
        return cls(
            gray=gray,
            resolution=resolution,
            origin_x=-0.5 * w * resolution,
            origin_y=-0.5 * h * resolution,
        )

    @classmethod
    def from_occupancy_grid(
        cls,
        width: int,
        height: int,
        resolution: float,
        origin_x: float,
        origin_y: float,
        data: list[int] | np.ndarray,
    ) -> MapGrid:
        """Convert ROS nav_msgs/OccupancyGrid (row-major bottom-left, -1/0..100) to MapGrid."""
        arr = np.asarray(data, dtype=np.int16).reshape(height, width)
        # Flip vertically so row 0 is north (top of image)
        arr = np.flipud(arr)
        gray = np.full((height, width), 205, dtype=np.uint8)
        gray[(arr >= 0) & (arr < 50)] = 254
        gray[arr >= 50] = 0
        return cls(gray=gray, resolution=float(resolution), origin_x=float(origin_x), origin_y=float(origin_y))


@dataclass
class RegionInfo:
    region_id: str
    center_px: tuple[int, int]
    center_m: tuple[float, float]
    area_m2: float
    people: int | None = None
    status: str = "unsurveyed"  # "people" | "clear" | "unsurveyed"
    visited: bool = False
    distress_found: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.region_id,
            "center_px": [self.center_px[0], self.center_px[1]],
            "center_m": [round(self.center_m[0], 3), round(self.center_m[1], 3)],
            "area_m2": round(self.area_m2, 2),
            "people": self.people,
            "status": self.status,
            "visited": self.visited,
            "distress_found": self.distress_found,
        }


@dataclass
class PlannerDecision:
    target_region: str | None
    target_px: tuple[int, int] | None
    target_m: tuple[float, float] | None
    reasoning: str
    priority_rank: int | None
    action: str  # "navigate" | "done"
    planner_source: str  # "claude_vlm" | "deterministic_fallback"
    model: str | None = None
    timestamp: float = field(default_factory=time.time)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_region": self.target_region,
            "target_px": list(self.target_px) if self.target_px else None,
            "target_m": [round(self.target_m[0], 3), round(self.target_m[1], 3)] if self.target_m else None,
            "reasoning": self.reasoning,
            "priority_rank": self.priority_rank,
            "action": self.action,
            "planner_source": self.planner_source,
            "model": self.model,
            "timestamp": self.timestamp,
            "error": self.error,
        }


def _segment_regions(grid: MapGrid) -> tuple[np.ndarray, dict[str, tuple[int, int]], dict[str, float]]:
    """Segment free space into labeled rooms using nidhi-vlm's watershed if available,
    falling back to a lightweight grid-cluster partition if scikit-image is absent."""
    free = grid.gray >= 240
    if not np.any(free):
        return np.zeros_like(grid.gray, dtype=np.int32), {}, {}

    try:
        from vlm_planner import slam_tour

        labels = slam_tour.segment(free)
        pts = slam_tour.interior_points(labels, free)
        centers = {f"r{rid}": (int(xy[0]), int(xy[1])) for rid, xy in sorted(pts.items())}
        areas = {
            f"r{rid}": float(np.sum(labels == rid)) * (grid.resolution ** 2)
            for rid in sorted(pts)
        }
        if centers:
            return labels.astype(np.int32), centers, areas
    except Exception:
        pass

    # Pure-NumPy fallback: partition free-space bounding box into a 2x3 or 2x2 room grid.
    ys, xs = np.nonzero(free)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    ny, nx = (3, 2) if (y1 - y0) >= (x1 - x0) else (2, 3)
    labels = np.zeros_like(grid.gray, dtype=np.int32)
    centers: dict[str, tuple[int, int]] = {}
    areas: dict[str, float] = {}
    rid = 0
    for iy in range(ny):
        ry0 = y0 + (iy * (y1 - y0)) // ny
        ry1 = y0 + ((iy + 1) * (y1 - y0)) // ny
        for ix in range(nx):
            rx0 = x0 + (ix * (x1 - x0)) // nx
            rx1 = x0 + ((ix + 1) * (x1 - x0)) // nx
            cell_free = np.zeros_like(free)
            cell_free[ry0:ry1, rx0:rx1] = free[ry0:ry1, rx0:rx1]
            count = int(cell_free.sum())
            if count < 25:
                continue
            rid += 1
            labels[cell_free] = rid
            cys, cxs = np.nonzero(cell_free)
            mx, my = float(cxs.mean()), float(cys.mean())
            idx = int(np.argmin((cxs - mx) ** 2 + (cys - my) ** 2))
            centers[f"r{rid}"] = (int(cxs[idx]), int(cys[idx]))
            areas[f"r{rid}"] = count * (grid.resolution ** 2)
    return labels, centers, areas


def _snap_to_free(grid: MapGrid, px: int, py: int) -> tuple[int, int]:
    """Snap (px, py) to the nearest free pixel in grid."""
    px = max(0, min(grid.width - 1, int(px)))
    py = max(0, min(grid.height - 1, int(py)))
    if grid.gray[py, px] >= 240:
        return px, py
    ys, xs = np.nonzero(grid.gray >= 240)
    if len(xs) == 0:
        return px, py
    idx = int(np.argmin((xs - px) ** 2 + (ys - py) ** 2))
    return int(xs[idx]), int(ys[idx])


class VlmSlamPlannerEngine:
    """Stateful SLAM + VLM planner usable both inside ROS 2 and in standalone demo mode."""

    def __init__(self, map_png: Path | None = None, people_memory_path: Path | None = None) -> None:
        self.grid: MapGrid | None = None
        self.labels: np.ndarray | None = None
        self.regions: dict[str, RegionInfo] = {}
        self.robot_m: tuple[float, float, float] = (0.0, 0.0, 0.0)  # x, y, yaw
        self.prompt: str = DEFAULT_PROMPT
        self.priority_mode: str = "fewest_people_first"
        self.custom_priority_order: list[str] = []
        self.model: str = os.environ.get("VLM_MODEL", DEFAULT_MODEL)
        self.last_decision: PlannerDecision | None = None
        self.history: list[dict[str, Any]] = []

        vlm_data_dir = REPO_ROOT / "vlm_planner"
        if not (vlm_data_dir / "slam_map.png").exists():
            try:
                from ament_index_python.packages import get_package_share_directory

                vlm_data_dir = Path(get_package_share_directory("icarus")) / "vlm_planner"
            except Exception:
                pass
        default_png = map_png or (vlm_data_dir / "slam_map.png")
        if default_png.exists():
            self.load_map_grid(MapGrid.from_png(default_png, resolution=0.05))
            mem_path = people_memory_path or (vlm_data_dir / "people_memory.json")
            if mem_path.exists():
                self._load_people_memory(mem_path)

    def load_map_grid(self, grid: MapGrid) -> None:
        prev_regions = self.regions
        self.grid = grid
        labels, centers, areas = _segment_regions(grid)
        self.labels = labels

        new_regions: dict[str, RegionInfo] = {}
        for rid, (cx, cy) in centers.items():
            wx, wy = grid.px_to_world(cx, cy)
            old = prev_regions.get(rid)
            new_regions[rid] = RegionInfo(
                region_id=rid,
                center_px=(cx, cy),
                center_m=(wx, wy),
                area_m2=areas.get(rid, 0.0),
                people=old.people if old else None,
                status=old.status if old else "unsurveyed",
                visited=old.visited if old else False,
                distress_found=old.distress_found if old else False,
            )
        self.regions = new_regions

        # Place default robot pose near the first free cell if currently out of free space
        rx, ry = grid.world_to_px(self.robot_m[0], self.robot_m[1])
        if not (0 <= rx < grid.width and 0 <= ry < grid.height and grid.gray[int(ry), int(rx)] >= 240):
            spx, spy = _snap_to_free(grid, grid.width // 2, max(6, grid.height // 8))
            wx, wy = grid.px_to_world(spx, spy)
            self.robot_m = (wx, wy, 0.0)

    def _load_people_memory(self, path: Path) -> None:
        if self.labels is None or self.grid is None:
            return
        try:
            raw = json.loads(path.read_text())
        except Exception:
            return
        for s in raw.get("sightings", []):
            x, y = int(s["x"]), int(s["y"])
            if not (0 <= y < self.grid.height and 0 <= x < self.grid.width):
                continue
            lid = int(self.labels[y, x])
            rid = f"r{lid}"
            if rid in self.regions:
                cnt = int(s["count"])
                self.regions[rid].people = cnt
                self.regions[rid].status = "people" if cnt > 0 else "clear"

    def set_robot_pose(self, x: float, y: float, yaw: float) -> None:
        self.robot_m = (float(x), float(y), float(yaw))

    def set_region_people(self, region_id: str, count: int | None, visited: bool | None = None) -> None:
        reg = self.regions.get(region_id)
        if not reg:
            return
        if count is None:
            reg.people = None
            reg.status = "unsurveyed"
        else:
            reg.people = max(0, int(count))
            reg.status = "people" if reg.people > 0 else "clear"
        if visited is not None:
            reg.visited = bool(visited)

    def mark_region_visited(self, region_id: str, distress_found: bool = False) -> None:
        reg = self.regions.get(region_id)
        if not reg:
            return
        reg.visited = True
        if distress_found:
            reg.distress_found = True
            if not reg.people:
                reg.people = 1
            reg.status = "people"
        elif reg.status == "unsurveyed":
            reg.status = "clear"
            reg.people = 0

    def reset_visits(self) -> None:
        for reg in self.regions.values():
            reg.visited = False
            reg.distress_found = False
        self.last_decision = None

    def render_annotated_png(self, scale: int = 4) -> bytes:
        """Render top-down SLAM map with colored rooms, labels, robot pose, and current VLM goal."""
        if self.grid is None or self.labels is None:
            img = Image.new("RGB", (400, 300), (15, 23, 42))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()

        h, w = self.grid.height, self.grid.width
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :] = (30, 41, 59)                # unknown: dark slate
        rgb[self.grid.gray >= 240] = (236, 242, 248)  # free: crisp light
        rgb[self.grid.gray <= 20] = (15, 23, 42)      # walls: near-black

        # Tint each segmented region
        for idx, (rid, reg) in enumerate(sorted(self.regions.items())):
            lid = int(rid[1:])
            mask = self.labels == lid
            color = np.array(REGION_PALETTE[idx % len(REGION_PALETTE)], dtype=np.float32)
            alpha = 0.20 if reg.visited else 0.34
            rgb[mask] = (rgb[mask] * (1.0 - alpha) + color * alpha).astype(np.uint8)

        img = Image.fromarray(rgb, mode="RGB").resize((w * scale, h * scale), Image.Resampling.NEAREST)
        draw = ImageDraw.Draw(img)

        # Draw region badges
        for rid, reg in sorted(self.regions.items()):
            cx, cy = reg.center_px[0] * scale, reg.center_px[1] * scale
            badge = f"{rid}"
            if reg.status == "people" and reg.people is not None:
                badge += f" ({reg.people}p)"
            elif reg.status == "clear":
                badge += " (0)"
            else:
                badge += " (?)"
            if reg.visited:
                badge += " ✓"
            fill = (220, 38, 38) if (reg.status == "people" and not reg.visited) else (
                (22, 163, 74) if reg.visited else (51, 65, 85)
            )
            r = 10
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fill, outline=(255, 255, 255), width=2)
            draw.rectangle((cx + 12, cy - 9, cx + 12 + len(badge) * 6 + 6, cy + 9), fill=(15, 23, 42))
            draw.text((cx + 15, cy - 6), badge, fill=(248, 250, 252))

        # Draw current VLM target if any
        if self.last_decision and self.last_decision.target_px:
            tx, ty = self.last_decision.target_px[0] * scale, self.last_decision.target_px[1] * scale
            draw.ellipse((tx - 16, ty - 16, tx + 16, ty + 16), outline=(250, 204, 21), width=3)
            draw.line((tx - 20, ty, tx + 20, ty), fill=(250, 204, 21), width=2)
            draw.line((tx, ty - 20, tx, ty + 20), fill=(250, 204, 21), width=2)

        # Draw robot pose
        rpx, rpy = self.grid.world_to_px(self.robot_m[0], self.robot_m[1])
        rx, ry = rpx * scale, rpy * scale
        yaw = self.robot_m[2]
        draw.ellipse((rx - 9, ry - 9, rx + 9, ry + 9), fill=(14, 165, 233), outline=(255, 255, 255), width=2)
        draw.line((rx, ry, rx + 18 * math.cos(yaw), ry - 18 * math.sin(yaw)), fill=(255, 255, 255), width=3)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def _deterministic_pick(self) -> PlannerDecision:
        """Deterministic fallback matching nidhi-vlm's priority order."""
        assert self.grid is not None
        candidates = [r for r in self.regions.values() if not r.visited and r.status != "clear"]
        if not candidates:
            return PlannerDecision(
                target_region=None,
                target_px=None,
                target_m=None,
                reasoning="All prioritized rooms have been visited or cleared.",
                priority_rank=None,
                action="done",
                planner_source="deterministic_fallback",
            )

        rx, ry = self.robot_m[0], self.robot_m[1]
        dist = lambda r: math.hypot(r.center_m[0] - rx, r.center_m[1] - ry)  # noqa: E731

        if self.priority_mode == "custom" and self.custom_priority_order:
            order_idx = {rid: i for i, rid in enumerate(self.custom_priority_order)}
            candidates.sort(key=lambda r: (order_idx.get(r.region_id, 999), dist(r)))
        elif self.priority_mode == "nearest_unvisited":
            candidates.sort(key=dist)
        elif self.priority_mode == "most_people_first":
            candidates.sort(key=lambda r: (0 if r.status == "people" else 1, -(r.people or 0), dist(r)))
        else:  # fewest_people_first (nidhi-vlm default)
            candidates.sort(key=lambda r: (0 if r.status == "people" else 1, r.people if r.people is not None else 999, dist(r)))

        chosen = candidates[0]
        px, py = _snap_to_free(self.grid, chosen.center_px[0], chosen.center_px[1])
        wx, wy = self.grid.px_to_world(px, py)
        return PlannerDecision(
            target_region=chosen.region_id,
            target_px=(px, py),
            target_m=(wx, wy),
            reasoning=(
                f"Selected {chosen.region_id} ({chosen.status}, people={chosen.people}, "
                f"dist={dist(chosen):.2f} m) via priority mode '{self.priority_mode}'."
            ),
            priority_rank=1,
            action="navigate",
            planner_source="deterministic_fallback",
        )

    def plan_next(
        self,
        *,
        prompt: str | None = None,
        priority_mode: str | None = None,
        custom_priority_order: list[str] | None = None,
        use_vlm: bool = True,
        api_key: str | None = None,
        model: str | None = None,
    ) -> PlannerDecision:
        """Ask Claude Vision (or deterministic fallback) for the next room/waypoint on the SLAM map."""
        if prompt is not None:
            self.prompt = prompt
        if priority_mode is not None:
            self.priority_mode = priority_mode
        if custom_priority_order is not None:
            self.custom_priority_order = list(custom_priority_order)
        if model:
            self.model = model

        if self.grid is None or not self.regions:
            decision = PlannerDecision(
                target_region=None,
                target_px=None,
                target_m=None,
                reasoning="No SLAM map loaded yet.",
                priority_rank=None,
                action="done",
                planner_source="deterministic_fallback",
            )
            self.last_decision = decision
            return decision

        key = (api_key or os.environ.get("ANTHROPIC_API_KEY", "")).strip()
        if not use_vlm or not key:
            decision = self._deterministic_pick()
            if use_vlm and not key:
                decision.reasoning += " (ANTHROPIC_API_KEY not set — used deterministic priority planner.)"
            self.last_decision = decision
            self.history.append(decision.to_dict())
            return decision

        png_bytes = self.render_annotated_png(scale=4)
        priority_rule = PRIORITY_MODES.get(self.priority_mode, PRIORITY_MODES["fewest_people_first"])
        if self.custom_priority_order:
            priority_rule += f" Custom order: {self.custom_priority_order}."

        region_summary = [r.to_dict() for r in sorted(self.regions.values(), key=lambda x: x.region_id)]
        full_prompt = (
            f"{self.prompt}\n\n"
            f"Priority order ({self.priority_mode}): {priority_rule}\n"
            f"Map size: {self.grid.width}x{self.grid.height} px (resolution {self.grid.resolution:.3f} m/px). "
            f"Robot current pose in map meters: ({self.robot_m[0]:.2f}, {self.robot_m[1]:.2f}).\n"
            f"Rooms JSON:\n{json.dumps(region_summary, indent=2)}\n\n"
            "Return ONLY a JSON object with keys:\n"
            '  "action": "navigate" or "done",\n'
            '  "target_region": region id like "r1" (or null if done),\n'
            '  "target_pixel": [px, py] in original map pixel coordinates (or null if done),\n'
            '  "priority_rank": integer starting at 1 (or null),\n'
            '  "reasoning": concise 1-2 sentence explanation of why this room/point was chosen.'
        )

        try:
            reply = ask_vlm(
                None,
                full_prompt,
                image_bytes=png_bytes,
                media_type="image/png",
                api_key=key,
                model=self.model,
            )
            action = str(reply.get("action", "navigate")).lower()
            target_region = reply.get("target_region")
            raw_px = reply.get("target_pixel")
            reasoning = str(reply.get("reasoning", "Selected by Claude Vision."))

            if action == "done" or (target_region is None and raw_px is None):
                decision = PlannerDecision(
                    target_region=None,
                    target_px=None,
                    target_m=None,
                    reasoning=reasoning,
                    priority_rank=None,
                    action="done",
                    planner_source="claude_vlm",
                    model=self.model,
                )
            else:
                if raw_px and len(raw_px) == 2:
                    px, py = _snap_to_free(self.grid, int(raw_px[0]), int(raw_px[1]))
                elif target_region in self.regions:
                    cpx, cpy = self.regions[target_region].center_px
                    px, py = _snap_to_free(self.grid, cpx, cpy)
                else:
                    fallback = self._deterministic_pick()
                    fallback.reasoning = f"Claude reply had unknown target ({target_region!r}); fallback: {fallback.reasoning}"
                    decision = fallback
                    self.last_decision = decision
                    self.history.append(decision.to_dict())
                    return decision
                wx, wy = self.grid.px_to_world(px, py)
                decision = PlannerDecision(
                    target_region=target_region if target_region in self.regions else None,
                    target_px=(px, py),
                    target_m=(wx, wy),
                    reasoning=reasoning,
                    priority_rank=reply.get("priority_rank", 1),
                    action="navigate",
                    planner_source="claude_vlm",
                    model=self.model,
                )
        except (VlmError, Exception) as exc:
            decision = self._deterministic_pick()
            decision.error = str(exc)
            decision.reasoning = f"Claude VLM call failed ({exc}); fell back to deterministic planner: {decision.reasoning}"

        self.last_decision = decision
        self.history.append(decision.to_dict())
        return decision

    def state_dict(self, include_map_b64: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "has_map": self.grid is not None,
            "map_meta": (
                {
                    "width": self.grid.width,
                    "height": self.grid.height,
                    "resolution": self.grid.resolution,
                    "origin_x": self.grid.origin_x,
                    "origin_y": self.grid.origin_y,
                }
                if self.grid
                else None
            ),
            "robot_m": [round(v, 3) for v in self.robot_m],
            "prompt": self.prompt,
            "priority_mode": self.priority_mode,
            "custom_priority_order": self.custom_priority_order,
            "model": self.model,
            "has_api_key": bool(os.environ.get("ANTHROPIC_API_KEY", "").strip()),
            "regions": [r.to_dict() for r in sorted(self.regions.values(), key=lambda x: x.region_id)],
            "last_decision": self.last_decision.to_dict() if self.last_decision else None,
            "history_len": len(self.history),
        }
        if include_map_b64:
            payload["annotated_map_b64"] = base64.b64encode(self.render_annotated_png(scale=4)).decode("ascii")
        return payload


def main(args=None) -> None:
    """ROS 2 node entry point: subscribes to /map, queries VLM on command, publishes /goal_pose."""
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import OccupancyGrid
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformListener

    class VlmSlamPlannerNode(Node):
        def __init__(self) -> None:
            super().__init__("icarus_vlm_slam_planner")
            self.declare_parameter("goal_topic", "/goal_pose")
            self.declare_parameter("use_vlm", True)
            self.engine = VlmSlamPlannerEngine()

            map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(OccupancyGrid, "/map", self._on_map, map_qos)
            self.create_subscription(String, "/icarus/vlm_planner/command", self._on_command, 10)

            self.goal_pub = self.create_publisher(PoseStamped, self.get_parameter("goal_topic").value, 10)
            self.status_pub = self.create_publisher(String, "/icarus/vlm_planner/status", map_qos)
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.create_timer(1.0, self._publish_status)
            self.get_logger().info("icarus_vlm_slam_planner ready (listening on /map and /icarus/vlm_planner/command)")

        def _update_pose(self) -> None:
            try:
                tf = self.tf_buffer.lookup_transform("map", "base_link", rclpy.time.Time())
                t = tf.transform.translation
                q = tf.transform.rotation
                yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
                self.engine.set_robot_pose(t.x, t.y, yaw)
            except Exception:
                pass

        def _on_map(self, msg: OccupancyGrid) -> None:
            grid = MapGrid.from_occupancy_grid(
                msg.info.width,
                msg.info.height,
                msg.info.resolution,
                msg.info.origin.position.x,
                msg.info.origin.position.y,
                msg.data,
            )
            self.engine.load_map_grid(grid)

        def _publish_goal(self, x: float, y: float, yaw: float = 0.0) -> None:
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.header.stamp.sec = 0
            pose.header.stamp.nanosec = 0
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.z = math.sin(yaw * 0.5)
            pose.pose.orientation.w = math.cos(yaw * 0.5)
            self.goal_pub.publish(pose)
            self.get_logger().info(f"Published VLM goal ({x:.2f}, {y:.2f}) to /goal_pose")

        def _on_command(self, msg: String) -> None:
            try:
                cmd = json.loads(msg.data)
            except json.JSONDecodeError:
                return
            self._update_pose()
            action = cmd.get("action")
            if action == "plan_next":
                decision = self.engine.plan_next(
                    prompt=cmd.get("prompt"),
                    priority_mode=cmd.get("priority_mode"),
                    custom_priority_order=cmd.get("custom_priority_order"),
                    use_vlm=bool(cmd.get("use_vlm", self.get_parameter("use_vlm").value)),
                    api_key=cmd.get("api_key"),
                    model=cmd.get("model"),
                )
                if cmd.get("send_goal", True) and decision.target_m is not None:
                    self._publish_goal(decision.target_m[0], decision.target_m[1])
            elif action == "send_goal" and self.engine.last_decision and self.engine.last_decision.target_m:
                self._publish_goal(*self.engine.last_decision.target_m)
            elif action == "mark_visited" and cmd.get("region_id"):
                self.engine.mark_region_visited(cmd["region_id"], bool(cmd.get("distress_found", False)))
            elif action == "set_people" and cmd.get("region_id"):
                self.engine.set_region_people(cmd["region_id"], cmd.get("count"))
            elif action == "reset":
                self.engine.reset_visits()
            self._publish_status()

        def _publish_status(self) -> None:
            self._update_pose()
            out = String()
            out.data = json.dumps(self.engine.state_dict(include_map_b64=False))
            self.status_pub.publish(out)

    rclpy.init(args=args)
    node = VlmSlamPlannerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
