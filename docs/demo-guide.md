# Icarus Unified Demo Guide (`demo` branch)

This branch integrates five feature branches into a single unified robot stack and browser-based Demo Hub UI (`web/index.html`):

| Module | Source Branch | Key Files |
|---|---|---|
| **SLAM Mapping & Nav2** | `sri/slam-navigation` | `icarus/slam_navigation.py`, `icarus/mapping_adapter.py`, `launch/slam_navigation.launch.py`, `web/slam/index.html` |
| **VLM High-Level Planner** | `nidhi-vlm` + new bridge | `vlm_planner/`, `icarus/vlm_slam_planner.py`, `web/vlm_static/index.html` |
| **Vision Distress RL** | `vision-rl-distress` | `icarus/distress_node.py`, `launch/distress.launch.py`, `mjwarp/vision_env.py`, `mjwarp/export_vision.py` |
| **MVP Person Approach** | `mvp` | `mvp/approach_person.py`, `person_detection/` (YOLO26s-Pose + Nav2) |
| **Cart-Pole Balancer** | `Lalith-MjWarp-Test` | `mjwarp/pole.py`, `mjwarp/policy.py`, `mjwarp/Checkpoint_Saves/cartpole_ppo.pt`, `mjwarp/web_ui.py` |
| **Unified Demo Hub** | `demo` | `icarus/demo_orchestrator.py`, `launch/demo.launch.py`, `web/index.html` |

---

## Architecture

```mermaid
flowchart LR
    UI["Browser Demo Hub<br/>web/index.html (:8090)"] <-->|HTTP / JSON| ORCH["demo_orchestrator.py"]
    ORCH <-->|/map, /tf| SLAM["slam_navigation.py<br/>(SLAM Toolbox + Nav2)"]
    ORCH <-->|Top-down PNG + Prompt + Priority| VLM["vlm_slam_planner.py<br/>(Claude Vision API)"]
    VLM -->|/goal_pose| SLAM
    ORCH -->|Room Handoff| RL["distress_node.py<br/>(OWL-ViT + GRU RL)"]
    ORCH -->|Room Handoff| MVP["mvp/approach_person.py<br/>(YOLO26s-Pose + Nav2)"]
    ORCH <-->|Kick / Push / Reset| CP["Cart-Pole Balancer<br/>(cartpole_ppo.pt / mjwarp/web_ui.py)"]
```

### How SLAM + VLM Work Together (`icarus/vlm_slam_planner.py`)
1. **Top-Down Map Capture:** Subscribes to ROS 2 `/map` (`nav_msgs/OccupancyGrid`) — or loads `vlm_planner/slam_map.png` in standalone demo mode.
2. **Room Segmentation & Annotation:** Segments free space into labeled rooms (`r1..rN`), tracks people counts and visited status, and renders an annotated top-down PNG showing free space, walls, unknown frontier, room badges, and the robot's current pose.
3. **Claude Vision Query (`vlm_planner/vlm_client.py`):** Sends the annotated PNG along with the configured **mission prompt**, **priority order** (`fewest_people_first`, `nearest_unvisited`, `most_people_first`, or `custom`), and room table to the Anthropic Messages API (`ANTHROPIC_API_KEY`). If no API key is set, it falls back deterministically to the same priority rules.
4. **Coordinate Conversion & Nav2 Dispatch:** Converts the VLM's chosen pixel `(px, py)` back into ROS `map`-frame meters `(x, y)` using `/map`'s `origin`, `resolution`, and `height`, snaps to the nearest free cell, and publishes `geometry_msgs/PoseStamped` to `/goal_pose` (which `icarus_slam_navigation` relays to Nav2 with `behavior_tree="navigation"`).

### How High-Level Planning Works in Tandem with Distress RL / MVP
In **Full Mission (Tandem)** mode (`IDLE → VLM_PLANNING → NAVIGATING_TO_ROOM → LOCAL_SEARCH → COMPLETE`):
1. The VLM + SLAM planner picks the next room and drives the robot to that room's waypoint via Nav2.
2. Upon arrival, the orchestrator hands control to the selected local person finder:
   - **Vision Distress RL** (`vision-rl-distress`): OWL-ViT + GRU policy (`policy.onnx`, head at `+15°`) sweeps the room, approaches a lying person, and holds still for `1.0 s` within `0.5 m`.
   - **MVP** (`mvp`): YOLO26s-Pose + stereo depth + Nav2 (`mvp/approach_person.py`, head at `-5°`) scans with `12°` turns, confirms over 3 frames, plays an alert, and approaches to `0.30 m` stand-off.
3. Once the person is confirmed (or the room is clear), the room is marked visited in memory and the VLM is queried for the next prioritized room.

Each subsystem can also be demonstrated **completely independently** using the tabs in the Demo Hub UI.

---

## Quick Start

### 1. Set your Claude API Key (optional; deterministic fallback works without it)
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
# Optional: override model (default: claude-sonnet-4-20250514)
export VLM_MODEL="claude-sonnet-4-20250514"
```
You can also paste the key directly into the **SLAM + VLM Planner** tab in the browser UI (kept in browser memory only).

### 2. Run Standalone Browser Demo (Laptop / Stampede3 / No Robot Required)
```bash
python3 icarus/demo_orchestrator.py --port 8090
```
Open `http://localhost:8090` in your browser. All four tabs work immediately:
- **Tab 1 — Full Mission (Tandem):** End-to-end VLM → Nav2 → RL/MVP room search pipeline.
- **Tab 2 — SLAM + VLM Planner:** Click-to-navigate map, manual teleop, prompt & priority editor, live room memory, and links to Sri's full SLAM monitor (`/slam/index.html`) and Nidhi's static viewer (`/vlm_static/index.html`).
- **Tab 3 — Distress RL & MVP:** Switch between Vision RL, MVP, or Both; inspect the 16-bin angular prior, arrival hold bar, and the **RL Policy Cost & Reward Function** card (exact weights & formulas from `mjwarp/nav_env.py` and `mjwarp/vision_env.py`).
- **Tab 4 — Cart-Pole Balancer:** Interactive rod perturbation pad (Kick tilt `4°–40°` or Push force `0.2–3.0 N`), top-down pole compass, tilt trace, and stabilizer toggle.

### 3. Run on the MARS Robot (ROS 2)
Build the package and launch the unified stack:
```bash
./scripts/build.sh
source install/setup.bash
export ANTHROPIC_API_KEY="sk-ant-..."
ros2 launch icarus demo.launch.py enable_slam:=true enable_distress:=true port:=8090
```
For the MVP YOLO26s-Pose approach node alongside the Demo Hub:
```bash
person_detection/.venv/bin/python mvp/approach_person.py --drive --stream-host 0.0.0.0
```

### 4. Connect the Live MuJoCo Warp Cart-Pole Policy (`cartpole_ppo.pt`)
On a GPU machine running `mjwarp/ros_bridge.py` + `mjwarp/web_ui.py` (port `8080`):
```bash
CHECKPOINT=mjwarp/Checkpoint_Saves/cartpole_ppo.pt ./mjwarp/run.sh -p
# Then point the Demo Hub at it:
python3 icarus/demo_orchestrator.py --port 8090 --cartpole-url http://localhost:8080
```
When `--cartpole-url` is set, the Cart-Pole tab forwards all Kick/Push/Reset commands directly to `mjwarp/web_ui.py`. Without it, the Demo Hub runs a built-in real-time inverted pendulum simulation so the perturbation UI always works out of the box.

---

## ROS 2 Interface Reference

| Topic / Action | Type | Direction | Owner |
|---|---|---|---|
| `/map` | `nav_msgs/OccupancyGrid` | Sub | `slam_navigation`, `vlm_slam_planner`, `demo_orchestrator` |
| `/goal_pose` | `geometry_msgs/PoseStamped` | Pub/Sub | Published by `vlm_slam_planner` & `demo_orchestrator`; relayed to Nav2 by `slam_navigation` |
| `/icarus/slam_navigation/status` | `std_msgs/String` | Pub | `slam_navigation` |
| `/icarus/vlm_planner/command` | `std_msgs/String` (JSON) | Sub | `vlm_slam_planner` |
| `/icarus/vlm_planner/status` | `std_msgs/String` (JSON) | Pub | `vlm_slam_planner` |
| `/icarus/distress/detections` | `std_msgs/String` (JSON) | Pub | `distress_node` |
| `/icarus/distress/prior` | `std_msgs/Float32MultiArray` | Pub | `distress_node` |
| `/icarus/mvp/person_xyz` | `geometry_msgs/PointStamped` | Pub | `mvp/approach_person.py` |
| `/mars/head/set_position` | `std_msgs/Int32` | Pub | `+15°` (`distress_node`), `-5°` (`mvp/approach_person.py`) |
| `/cmd_vel_teleop` | `geometry_msgs/Twist` | Pub | `demo_orchestrator` / `web/slam/index.html` |
