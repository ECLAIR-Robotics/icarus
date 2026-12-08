"""Find a person lying on the floor from the frozen VLM's view of rendered camera frames.

The actor sees what the robot will have: the binned lidar, wheel odometry, its last actions, and
the frozen OWL-ViT's output on the (grayscale) head-camera image, compressed per image column.
Nothing hand-coded decides what is a person in distress: the policy learns that from the encoder's
output. Rewards (ground truth, sim only):
- until the target has been seen (enough of its pixels in a rendered frame), the share of the
  room's floor the camera has newly covered;
- once seen, progress toward the person, and a bonus for arriving next to them, facing them;
- collisions (walls, obstacles, and the people themselves) end the episode with a penalty.
Some episodes have nobody lying down: there the only reward is exploration.

Scene: realistic people (Isaac People characters retargeted to lying / sitting / standing poses
by distress_tests/tools/build_people.py) as mocap bodies; each world shows one lying target and
up to MAX_DISTRACTORS upright people, the rest are parked under the floor.

Domain randomization, per episode unless noted:
- scene: room size, walls, obstacles (nav_env), floor / wall / ceiling materials and tints,
  obstacle colours, lights (count, position, direction, intensity), which people, their pose,
  place, heading and clothing tint;
- camera: head pitch (around HEAD_ANGLE_DEG) and height, mounting roll, zoom / shift;
- image: grayscale weights, exposure, gamma, contrast, black level, vignetting, defocus blur,
  motion blur from the turn rate, shot / read noise (per frame), 8-bit quantization;
- encoder timing: a frame every ENCODE_EVERY control steps, delivered ENCODE_LATENCY_STEPS later,
  sometimes dropped;
- dynamics, lidar and odometry noise: as nav_env.
"""

import json
import math
import os
import shutil
import sys
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import torch.nn.functional as F
import warp as wp
from tensordict import TensorDict

import nav_env
from nav_env import (
    CONTROL_DT,
    LIDAR_BEAMS,
    LIDAR_MAX_RANGE,
    PARK_X,
    ROBOT_RADIUS,
    SPAWN_MARGIN,
    WALL_HALF_SIZES,
    MarsNavEnv,
    _scene_xml,
    _wrap,
)
from robot_env import HEAD_CAMERA

REPO = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("SCRATCH", "/tmp"))
PEOPLE_DIR = Path(os.environ.get("ICARUS_PEOPLE_DIR", SCRATCH / "icarus_humans/people"))
REAL_CAPTURES_DIR = Path(os.environ.get("ICARUS_REAL_CAPTURES", REPO.parent / "distress_tests/data"))
TEXTURE_CACHE = SCRATCH / "icarus_humans/textures"

# Task.
EPISODE_SECONDS = 60.0
NO_PERSON_PROB = 0.2
MAX_DISTRACTORS = 3
DISTRACTOR_COUNT_PROBS = (0.3, 0.3, 0.25, 0.15)  # 0..MAX_DISTRACTORS upright people
TARGET_MIN_DISTANCE = 2.0  # robot spawn to target centre
SEEN_MIN_PIXELS = 400  # of 640x480: the target counts as seen
SEEN_MAX_DISTANCE = 4.5
ARRIVE_CLEARANCE = 0.5  # m between the robot's footprint and the person's
ARRIVE_BEARING = 0.7  # rad: the person must be roughly in front
REWARD_EXPLORE_TOTAL = 5.0  # for covering the whole room's floor
REWARD_FIRST_SEEN = 1.0
# Stopping is "found them": the policy commands (near) zero forward and turn speed. Success (+the
# base REWARD_GOAL, episode ends) needs HOLD_SECONDS of that while arrived (within
# ARRIVE_CLEARANCE, facing the target); each such step pays REWARD_HOLD. Holding still anywhere
# else costs REWARD_FALSE_STOP per step. No extra action: on the robot, the same condition (the
# policy's command below STILL_ACTION for HOLD_SECONDS) raises the alarm.
STILL_ACTION = 0.1  # |normalized command| on both axes
HOLD_SECONDS = 1.0
HOLD_STEPS = round(HOLD_SECONDS * nav_env.CONTROL_HZ)
REWARD_HOLD = 0.3
REWARD_FALSE_STOP = -0.03
EXPLORE_CELL = 0.25
EXPLORE_RANGE = (0.55, 3.5)  # m of floor the camera resolves (0.55: the nearest floor in view at +15 deg)
FOV_LEFT, FOV_RIGHT = 0.925, 0.789  # rad, from the rectified camera (distress_tests fit)

# Camera and encoder.
HEAD_ANGLE_DEG = 15.0
HEAD_PITCH_JITTER_DEG = 2.5
ENCODE_EVERY = 5  # control steps: 2 Hz (the encoder dominates training time; the Jetson manages ~2-3 Hz)
ENCODE_LATENCY_STEPS = 3
FRAME_DROP_PROB = 0.05
MODEL_ID = "google/owlvit-base-patch32"
PROMPTS = (
    "a person lying on the floor",
    "a person collapsed on the ground",
    "a person",
    "a person sitting",
    "a person standing",
    "a pile of clothes on the floor",
)
PERSON_PROMPT = 2
GRID = 24  # OWL-ViT B/32 patches per side at 768 px
PCA_DIMS = 8
VISION_FEATURES = GRID * (len(PROMPTS) + PCA_DIMS + 1) + len(PROMPTS) + 1

# Image randomization ranges.
IMG_GAIN = (0.6, 1.6)  # log-uniform
IMG_GAMMA = (0.75, 1.33)
IMG_CONTRAST = (0.8, 1.2)
IMG_BLACK = (0.0, 0.04)
IMG_VIGNETTE = (0.0, 0.35)
IMG_BLUR_SIGMA = (0.0, 1.2)
IMG_EXPOSURE_S = (0.004, 0.03)  # motion blur from the turn rate
IMG_SHOT = (0.0, 0.004)
IMG_READ = (0.002, 0.02)
IMG_ZOOM = (1.0, 1.06)
IMG_SHIFT = 0.03
IMG_ROLL_DEG = 1.5
GRAY_WEIGHT_JITTER = 0.08

N_FLOOR_TEX, N_WALL_TEX = 8, 5
N_POINT_LIGHTS = 3
LIDAR_PROXY_GROUP = 3  # not rendered by the camera (groups 0, 1)
DEBUG_ENVS = 4
DEBUG_EVERY_STEPS = 32 * 15
DEBUG_KEEP = 12


# ---------------------------------------------------------------- textures


def _make_textures(out: Path) -> tuple[list[Path], list[Path]]:
    """Procedural floor (stripe carpet like the lab's, speckle carpet, tiles, planks, concrete...)
    and wall textures, written once."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    floors, walls = [], []

    def save(img: np.ndarray, name: str) -> Path:
        from PIL import Image

        p = out / name
        if not p.exists():
            Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(p)
        return p

    n = 512
    yy, xx = np.mgrid[0:n, 0:n] / n
    # 0-1: high-contrast random stripes (the real carpet), along x, at two pitches.
    for k, pitch in enumerate((3, 6)):
        stripes = rng.random(n // pitch + 1).repeat(pitch)[:n]
        img = 60 + 150 * stripes[None, :].repeat(n, 0) + rng.normal(0, 25, (n, n))
        floors.append(save(np.stack([img] * 3, -1), f"floor_stripes{k}.png"))
    # 2: speckle carpet.
    img = 110 + rng.normal(0, 40, (n, n))
    floors.append(save(np.stack([img] * 3, -1), "floor_speckle.png"))
    # 3: tiles.
    img = 170 + rng.normal(0, 8, (n, n))
    img[(np.arange(n) % 128) < 4, :] = 90
    img[:, (np.arange(n) % 128) < 4] = 90
    floors.append(save(np.stack([img] * 3, -1), "floor_tiles.png"))
    # 4: wood planks.
    plank = (yy * 8).astype(int)
    grain = np.sin(xx * 60 + rng.random(8)[plank] * 20 + np.sin(yy * 40) * 2) * 18
    img = 120 + rng.normal(0, 18, 8)[plank] + grain
    img[((yy * 8) % 1) < 0.015] = 60
    floors.append(save(np.stack([img * 1.0, img * 0.8, img * 0.6], -1), "floor_wood.png"))
    # 5: concrete; 6: dark rubber; 7: light linoleum with marks.
    from scipy.ndimage import gaussian_filter

    img = 140 + gaussian_filter(rng.normal(0, 30, (n, n)), 6) + rng.normal(0, 6, (n, n))
    floors.append(save(np.stack([img] * 3, -1), "floor_concrete.png"))
    img = 50 + rng.normal(0, 10, (n, n))
    floors.append(save(np.stack([img] * 3, -1), "floor_rubber.png"))
    img = 200 + gaussian_filter(rng.normal(0, 25, (n, n)), 2)
    floors.append(save(np.stack([img] * 3, -1), "floor_lino.png"))
    # Walls: plain paint, textured plaster, panels, brick-ish, glass-ish office partition.
    walls.append(save(np.full((64, 64, 3), 220.0) + rng.normal(0, 2, (64, 64, 1)), "wall_paint.png"))
    walls.append(save(np.stack([200 + gaussian_filter(rng.normal(0, 20, (n, n)), 3)] * 3, -1), "wall_plaster.png"))
    img = 180 + np.zeros((n, n))
    img[:, (np.arange(n) % 128) < 3] = 120
    walls.append(save(np.stack([img] * 3, -1), "wall_panels.png"))
    img = 150 + rng.normal(0, 12, (n, n))
    img[(np.arange(n) % 32) < 3, :] = 200
    img[:, (np.arange(n) % 64) < 3] = 200
    walls.append(save(np.stack([img, img * 0.75, img * 0.6], -1), "wall_brick.png"))
    img = 235 - 60 * (((xx * 4) % 1) < 0.03)
    walls.append(save(np.stack([img] * 3, -1), "wall_partition.png"))
    return floors, walls


# ---------------------------------------------------------------- scene


def _load_people() -> list[dict]:
    manifest = PEOPLE_DIR / "manifest.json"
    if not manifest.exists():
        sys.exit(f"{manifest} missing: run distress_tests/tools/build_people.py first")
    return json.loads(manifest.read_text())["variants"]


def _vision_scene_xml(people: list[dict], floors: list[Path], walls: list[Path]) -> str:
    xml = _scene_xml()
    # Taller visual walls (the 1 m collision walls stay as they are) so the camera, pitched up,
    # sees a room, plus a far "outer room" and ceiling for when walls are missing.
    for i, (hx, hy) in enumerate(WALL_HALF_SIZES):
        old = f'<body name="wall_{i}" mocap="true" pos="{PARK_X} 0 0.5"><geom type="box" size="{hx} {hy} 0.5" rgba="0.7 0.7 0.75 1"/>'
        assert old in xml, old
        xml = xml.replace(
            old,
            old + f'<geom name="wall_vis_{i}" type="box" size="{hx} {hy} 1.4" pos="0 0 0.9" material="wall_0" contype="0" conaffinity="0"/>',
        )
    xml = xml.replace(
        '<light type="directional" pos="0 0 3" dir="0.3 0.5 -1" diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35"/>',
        '<light name="sun" type="directional" pos="0 0 3" dir="0.3 0.5 -1" diffuse="0.4 0.4 0.4" ambient="0.3 0.3 0.3" castshadow="false"/>'
        + "".join(
            f'<light name="lamp_{k}" pos="{k - 1} 0 2.5" dir="0 0 -1" diffuse="0.5 0.5 0.5" castshadow="{"true" if k == 0 else "false"}" attenuation="1 0.05 0.02"/>'
            for k in range(N_POINT_LIGHTS)
        ),
    )
    xml = xml.replace('<geom name="ground" type="plane" size="60 60 0.1" friction="0.9 0.01 0.001" rgba="0.35 0.35 0.35 1"/>',
                      '<geom name="ground" type="plane" size="60 60 0.1" friction="0.9 0.01 0.001" material="floor_0"/>')  # fmt: skip
    assets = []
    for k, p in enumerate(floors):
        assets.append(f'<texture name="floor_tex_{k}" type="2d" file="{p}"/>')
        assets.append(f'<material name="floor_{k}" texture="floor_tex_{k}" texrepeat="{[6, 3, 10, 4, 3, 2, 8, 3][k % 8]} {[6, 3, 10, 4, 3, 2, 8, 3][k % 8]}" texuniform="true" specular="0.1" reflectance="0"/>')
    for k, p in enumerate(walls):
        assets.append(f'<texture name="wall_tex_{k}" type="2d" file="{p}"/>')
        assets.append(f'<material name="wall_{k}" texture="wall_tex_{k}" texrepeat="1 1" texuniform="true" specular="0.05"/>')
    chars = sorted({v["character"] for v in people})
    for c in chars:
        tex = next(v["texture"] for v in people if v["character"] == c)
        assets.append(f'<texture name="person_tex_{c}" type="2d" file="{tex}"/>')
        # Transparent material + opaque geom rgba: the renderer uses the geom's rgba with the
        # material's texture, while rays (the lidar) skip geoms whose material is transparent, so
        # the lidar sees the cheap footprint proxies below instead of ~20k triangles per person.
        assets.append(f'<material name="person_{c}" texture="person_tex_{c}" rgba="1 1 1 0" specular="0.15" shininess="0.2"/>')
    bodies = []
    for k, v in enumerate(people):
        assets.append(f'<mesh name="person_mesh_{k}" file="{v["obj"]}" inertia="shell"/>')
        chair = ""
        if v.get("chair"):
            cx, cy, cz = v["chair"]
            chair = (
                f'<geom name="chair_{k}" type="box" size="0.22 0.22 {cz / 2:.3f}" pos="{cx:.3f} {cy:.3f} {cz / 2:.3f}" rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0"/>'
            )
        hx, hy = v["half_extents"]
        hz = min(v["height"], 1.0) / 2
        proxy = f'<geom name="person_proxy_{k}" type="box" size="{hx:.3f} {hy:.3f} {hz:.3f}" pos="0 0 {hz:.3f}" group="{LIDAR_PROXY_GROUP}" rgba="0.8 0.2 0.2 1" contype="0" conaffinity="0"/>'
        bodies.append(
            f'<body name="person_{k}" mocap="true" pos="0 0 -20"><geom name="person_geom_{k}" type="mesh" mesh="person_mesh_{k}" material="person_{v["character"]}" rgba="1 1 1 1" contype="0" conaffinity="0"/>{chair}{proxy}</body>'
        )
    room = (
        '<geom name="outer_0" type="box" size="0.1 14 2" pos="12 0 2" material="wall_0" contype="0" conaffinity="0"/>'
        '<geom name="outer_1" type="box" size="0.1 14 2" pos="-12 0 2" material="wall_0" contype="0" conaffinity="0"/>'
        '<geom name="outer_2" type="box" size="14 0.1 2" pos="0 12 2" material="wall_0" contype="0" conaffinity="0"/>'
        '<geom name="outer_3" type="box" size="14 0.1 2" pos="0 -12 2" material="wall_0" contype="0" conaffinity="0"/>'
        '<geom name="ceiling" type="box" size="14 14 0.05" pos="0 0 2.85" rgba="0.9 0.9 0.9 1" contype="0" conaffinity="0"/>'
    )
    xml = xml.replace("<worldbody>", "<asset>" + "".join(assets) + "</asset>\n    <worldbody>", 1)
    xml = xml.replace("</worldbody>", room + "".join(bodies) + "</worldbody>", 1)
    return xml


# ---------------------------------------------------------------- encoder


class FrozenEncoder:
    """OWL-ViT image tower + class head, fp16, with cached prompt embeddings; and the fixed PCA
    of patch embeddings (fitted on the real robot captures) that compresses them for the policy."""

    def __init__(self, device: str) -> None:
        from transformers import OwlViTForObjectDetection, OwlViTProcessor

        self.device = device
        self.model = OwlViTForObjectDetection.from_pretrained(MODEL_ID, dtype=torch.float16).to(device).eval()
        proc = OwlViTProcessor.from_pretrained(MODEL_ID)
        with torch.inference_mode():
            tok = proc(text=list(PROMPTS), return_tensors="pt").to(device)
            q = self.model.owlvit.get_text_features(**tok)
            self.queries = (q / q.norm(dim=-1, keepdim=True)).to(torch.float16)[None]
        self.mean = torch.tensor(proc.image_processor.image_mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(proc.image_processor.image_std, device=device).view(1, 3, 1, 1)
        self.pca_mean = torch.zeros(512, device=device)
        self.pca_basis = torch.eye(512, PCA_DIMS, device=device)

    @torch.inference_mode()
    def __call__(self, gray: torch.Tensor, chunk: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
        """gray (n, H, W) in [0, 1] -> logits (n, 576, prompts), class embeddings (n, 576, 512)."""
        logits, embs = [], []
        for s in range(0, gray.shape[0], chunk):
            x = gray[s : s + chunk, None].expand(-1, 3, -1, -1)
            x = F.interpolate(x, size=(768, 768), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
            x = ((x - self.mean) / self.std).to(torch.float16)
            fm = self.model.image_embedder(pixel_values=x)[0]
            b = fm.shape[0]
            lg, emb = self.model.class_predictor(fm.reshape(b, -1, fm.shape[-1]), self.queries.expand(b, -1, -1), None)
            logits.append(lg.float())
            embs.append(emb.float())
        return torch.cat(logits), torch.cat(embs)

    def fit_pca(self, captures_dir: Path) -> dict:
        """PCA of every patch embedding in the real captures (frames.npz) found under captures_dir."""
        frames = []
        for npz in sorted(captures_dir.glob("*/frames.npz")):
            z = np.load(npz)
            frames.append(z["gray"])
        if not frames:
            print(f"vision_env: no real captures under {captures_dir}; PCA = first {PCA_DIMS} dims", flush=True)
            return {"captures": [], "n_patches": 0}
        gray = torch.from_numpy(np.concatenate(frames)).to(self.device).float() / 255.0
        _, emb = self(gray)
        e = emb.reshape(-1, emb.shape[-1])
        self.pca_mean = e.mean(0)
        _, s, v = torch.linalg.svd(e - self.pca_mean, full_matrices=False)
        self.pca_basis = v[:PCA_DIMS].T.contiguous()
        var = (s**2) / (s**2).sum()
        return {
            "captures": [p.parent.name for p in sorted(captures_dir.glob("*/frames.npz"))],
            "n_frames": int(gray.shape[0]),
            "n_patches": int(e.shape[0]),
            "explained_variance": [round(float(x), 4) for x in var[:PCA_DIMS]],
        }

    def features(self, logits: torch.Tensor, emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per image column: max logit per prompt, the PCA embedding and row of the most
        person-like patch; plus the global max logit per prompt. Returns (features, pca per patch)."""
        n = logits.shape[0]
        L = logits.view(n, GRID, GRID, -1)  # (n, row, col, prompts)
        pca = ((emb - self.pca_mean) @ self.pca_basis).view(n, GRID, GRID, PCA_DIMS)
        colmax = L.max(dim=1).values  # (n, col, prompts)
        row = L[..., PERSON_PROMPT].argmax(dim=1)  # (n, col)
        best = pca.gather(1, row[:, None, :, None].expand(-1, 1, -1, PCA_DIMS)).squeeze(1)  # (n, col, PCA)
        per_col = torch.cat((colmax / 10.0, best, row[..., None].float() / (GRID - 1)), dim=-1)
        glob = L.flatten(1, 2).max(dim=1).values / 10.0
        return torch.cat((per_col.flatten(1), glob), dim=1), pca


# ---------------------------------------------------------------- env


class VisionDistressEnv(MarsNavEnv):
    goal_min_distance = TARGET_MIN_DISTANCE
    goal_obstacle_clearance = 1.2

    def __init__(self, num_envs: int, device: str = "cuda:0") -> None:
        self.people = _load_people()
        self.floor_tex, self.wall_tex = _make_textures(TEXTURE_CACHE)
        self.lying_ids = [k for k, v in enumerate(self.people) if v["cls"] == "lying"]
        self.upright_ids = [k for k, v in enumerate(self.people) if v["cls"] != "lying"]
        self.debug_dir: Path | None = None
        self.global_step = 0
        super().__init__(num_envs, device)
        self.max_episode_length = int(EPISODE_SECONDS / CONTROL_DT)
        self.cfg.update({k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float, tuple, str))})
        self.cfg["PEOPLE"] = len(self.people)
        self._init_render()
        self._reset_mask.fill_(True)
        self._randomize_appearance(lambda new, old: new)  # skipped during the first reset (no model views yet)
        self._reset_mask.fill_(False)
        self.encoder = FrozenEncoder(device)
        self.pca_info = self.encoder.fit_pca(REAL_CAPTURES_DIR)
        self._obs = self._compute_obs()

    # ---- model

    def _scene_xml(self) -> str:
        return _vision_scene_xml(self.people, self.floor_tex, self.wall_tex)

    def _model_batch_sizes(self) -> dict[str, int]:
        n = self.num_envs
        return {f: n for f in ("geom_matid", "geom_rgba", "mat_rgba", "light_active", "light_pos", "light_pos0",
                               "light_dir", "light_dir0", "light_diffuse")}  # fmt: skip

    def _init_constants(self, m: mujoco.MjModel) -> None:
        super()._init_constants(m)
        dev, n = self.device, self.num_envs
        self.mjm = m
        self._person_mocap = torch.tensor([m.body_mocapid[m.body(f"person_{k}").id] for k in range(len(self.people))], device=dev)
        self._person_geom = torch.tensor([m.geom(f"person_geom_{k}").id for k in range(len(self.people))], device=dev)
        half = torch.tensor([v["half_extents"] for v in self.people], device=dev)
        self._variant_half = half
        chars = sorted({v["character"] for v in self.people})
        self._person_mat = torch.tensor([m.material(f"person_{c}").id for c in chars], device=dev)
        self._variant_char = torch.tensor([chars.index(v["character"]) for v in self.people], device=dev)
        self._floor_mats = torch.tensor([m.material(f"floor_{k}").id for k in range(len(self.floor_tex))], device=dev)
        self._wall_mats = torch.tensor([m.material(f"wall_{k}").id for k in range(len(self.wall_tex))], device=dev)
        self._ground_geom = m.geom("ground").id
        self._wall_geoms = torch.tensor([m.geom(f"wall_vis_{i}").id for i in range(len(WALL_HALF_SIZES))]
                                        + [m.geom(f"outer_{i}").id for i in range(4)], device=dev)  # fmt: skip
        self._obstacle_geoms = torch.tensor(
            [m.body(name).geomadr[0] for name in nav_env._shape_names()[len(WALL_HALF_SIZES):]], device=dev
        )
        self._lamp_ids = [m.light(f"lamp_{k}").id for k in range(N_POINT_LIGHTS)]
        self._sun_id = m.light("sun").id
        self._head_qpos = m.joint("robot_joint_head").qposadr[0]
        self._head_ctrl = m.actuator("joint_head").id
        base_q, base_c = self._home_qpos.clone(), self._home_ctrl.clone()
        base_q[self._head_qpos] = math.radians(HEAD_ANGLE_DEG)
        base_c[self._head_ctrl] = math.radians(HEAD_ANGLE_DEG)
        self._home_qpos = base_q.expand(n, -1).clone()  # per world: the head pitch is randomized
        self._home_ctrl = base_c.expand(n, -1).clone()
        cells = torch.arange(-4.6 + EXPLORE_CELL / 2, 4.6, EXPLORE_CELL, device=dev)
        gx, gy = torch.meshgrid(cells, cells, indexing="ij")
        self._cells = torch.stack((gx.flatten(), gy.flatten()), dim=1)
        self.head_cam = m.camera(HEAD_CAMERA).id
        self.cam_w, self.cam_h = (int(x) for x in m.cam_resolution[self.head_cam])

    def _init_state(self) -> None:
        super()._init_state()
        n, dev, P = self.num_envs, self.device, 1 + MAX_DISTRACTORS
        zeros = lambda *shape: torch.zeros(n, *shape, device=dev)  # noqa: E731
        self.room_half = torch.full((n, 2), 3.0, device=dev)
        self.has_person = torch.zeros(n, dtype=torch.bool, device=dev)
        self.people_xy = torch.full((n, P, 2), 100.0, device=dev)  # slot 0: target; then distractors
        self.people_yaw = zeros(P)
        self.people_half = torch.full((n, P, 2), 0.1, device=dev)
        self.people_active = torch.zeros(n, P, dtype=torch.bool, device=dev)
        self.people_variant = torch.zeros(n, P, dtype=torch.long, device=dev)
        self.seen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hold = torch.zeros(n, dtype=torch.long, device=dev)
        self._in_zone = torch.zeros(n, dtype=torch.bool, device=dev)
        self._still = torch.zeros(n, dtype=torch.bool, device=dev)
        self.false_stop_steps = zeros()
        self.visible_px = zeros()
        self.covered = torch.zeros(n, self._cells.shape[0], dtype=torch.bool, device=dev)
        self.room_cells = torch.ones(n, device=dev)
        self.vision_obs = zeros(VISION_FEATURES - 1)
        self.vision_age = torch.ones(n, device=dev)
        self.pending_obs = zeros(VISION_FEATURES - 1)
        self.pending_valid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pending_countdown = -1
        self.step_reward_terms = {k: zeros() for k in ("explore", "first_seen", "hold", "false_stop")}
        self._newly_seen = torch.zeros(n, dtype=torch.bool, device=dev)
        # Image randomization, per episode.
        self.img = {k: zeros() for k in ("gain", "gamma", "contrast", "black", "vignette", "blur", "exposure", "shot", "read", "zoom", "shift_x", "shift_y", "roll")}  # fmt: skip
        self.gray_w = zeros(3)
        self.dr_scene = {k: torch.zeros(n, dtype=torch.long, device=dev) for k in ("floor", "wall", "lights")}
        self.head_pitch = torch.full((n,), HEAD_ANGLE_DEG, device=dev)

    def _init_render(self) -> None:
        m = self.mjm
        self.render_ctx = mjw.create_render_context(
            m, self.num_envs, render_rgb=[True], render_depth=False, render_seg=[True], cam_active=[self.head_cam],
            enabled_geom_groups=[0, 1], use_shadows=True,
        )  # fmt: skip
        self._rgb_wp = wp.zeros((self.num_envs, self.cam_h, self.cam_w), dtype=wp.vec3)
        self._seg_wp = wp.zeros((self.num_envs, self.cam_h, self.cam_w), dtype=wp.vec2i)
        self._rgb = wp.to_torch(self._rgb_wp)
        self._seg = wp.to_torch(self._seg_wp)
        self._model_views()

    def _model_views(self) -> None:
        mod = self.sim.model
        self.v_geom_matid = wp.to_torch(mod.geom_matid)
        self.v_geom_rgba = wp.to_torch(mod.geom_rgba)
        self.v_mat_rgba = wp.to_torch(mod.mat_rgba)
        self.v_light_active = wp.to_torch(mod.light_active)
        self.v_light_pos = wp.to_torch(mod.light_pos)
        self.v_light_pos0 = wp.to_torch(mod.light_pos0)
        self.v_light_dir = wp.to_torch(mod.light_dir)
        self.v_light_dir0 = wp.to_torch(mod.light_dir0)
        self.v_light_diffuse = wp.to_torch(mod.light_diffuse)

    # ---- layout and randomization

    def _sample_layout(self) -> tuple[torch.Tensor, ...]:
        out = super()._sample_layout()
        self._sampled_room_half = out[0]
        return out

    def _on_reset(self, keep) -> None:  # noqa: ANN001
        n, dev, mask = self.num_envs, self.device, self._reset_mask
        rand = lambda *shape: torch.rand(n, *shape, device=dev)  # noqa: E731
        self.room_half = keep(self._sampled_room_half, self.room_half)
        has = rand() >= NO_PERSON_PROB
        P = 1 + MAX_DISTRACTORS

        # Target: a random lying variant at the sampled goal, kept inside the room.
        lying = torch.tensor(self.lying_ids, device=dev)
        upright = torch.tensor(self.upright_ids, device=dev)
        tv = lying[torch.randint(len(lying), (n,), device=dev)]
        t_yaw = (rand() * 2 - 1) * math.pi
        t_half = self._variant_half[tv]
        c, s = t_yaw.cos().abs(), t_yaw.sin().abs()
        aabb = torch.stack((c * t_half[:, 0] + s * t_half[:, 1], s * t_half[:, 0] + c * t_half[:, 1]), 1)
        lim = (self._sampled_room_half - aabb - 0.05).clamp(min=0.0)
        t_xy = torch.maximum(torch.minimum(self.goal, lim), -lim)

        # Distractors: upright people, distinct variants, clear of the robot, target and obstacles.
        robot_xy = self._pose()[:, :2]
        count = torch.multinomial(torch.tensor(DISTRACTOR_COUNT_PROBS, device=dev), n, replacement=True)
        perm = torch.argsort(rand(len(upright)), dim=1)[:, :MAX_DISTRACTORS]
        dv = upright[perm]
        d_xy = torch.full((n, MAX_DISTRACTORS, 2), 100.0, device=dev)
        d_ok = torch.zeros(n, MAX_DISTRACTORS, dtype=torch.bool, device=dev)
        spawn_half = self._sampled_room_half - SPAWN_MARGIN
        for k in range(MAX_DISTRACTORS):
            want = count > k
            for _ in range(8):
                cand = (rand(2) * 2 - 1) * spawn_half
                r = self._variant_half[dv[:, k]].norm(dim=1)
                ok = (cand - robot_xy).norm(dim=1) > r + 0.7
                ok &= ~has | ((cand - t_xy).norm(dim=1) > r + 1.2)
                ok &= self._shape_distance(cand).min(dim=1).values > r + 0.1
                for j in range(k):
                    ok &= ~d_ok[:, j] | ((cand - d_xy[:, j]).norm(dim=1) > 1.2)
                take = want & ok & ~d_ok[:, k]
                d_xy[:, k] = torch.where(take[:, None], cand, d_xy[:, k])
                d_ok[:, k] |= take
        d_yaw = (rand(MAX_DISTRACTORS) * 2 - 1) * math.pi

        variant = torch.cat((tv[:, None], dv), 1)
        active = torch.cat((has[:, None], d_ok), 1)
        xy = torch.where(active[..., None], torch.cat((t_xy[:, None], d_xy), 1), 100.0)
        yaw = torch.cat((t_yaw[:, None], d_yaw), 1)
        self.has_person = keep(has, self.has_person)
        self.people_variant = keep(variant, self.people_variant)
        self.people_active = keep(active, self.people_active)
        self.people_xy = keep(xy, self.people_xy)
        self.people_yaw = keep(yaw, self.people_yaw)
        self.people_half = keep(self._variant_half[variant], self.people_half)
        far = torch.full_like(self.goal, 100.0)
        self.goal = keep(torch.where(has[:, None], t_xy, far), self.goal)
        self._mocap_pos[:, self._goal_mocap, 2] = -20.0  # nav_env's green goal disc would give the target away

        # Obstacles overlapping a person's footprint are parked.
        pts = self._footprint_points(self.people_xy, self.people_yaw, self.people_half)  # (n, P, 5, 2)
        is_obstacle = torch.arange(nav_env.N_SHAPES, device=dev) >= len(WALL_HALF_SIZES)
        hit = torch.zeros(n, nav_env.N_SHAPES, dtype=torch.bool, device=dev)
        for p in range(P):
            for j in range(pts.shape[2]):
                hit |= (self._shape_distance(pts[:, p, j]) < 0.15) & self.people_active[:, p, None]
        park = hit & is_obstacle & mask[:, None]
        self.shape_xy = torch.where(park[..., None], self._park_xy, self.shape_xy)
        self._mocap_pos[:, self._shape_mocap, :2] = self.shape_xy

        # People mocaps: every variant parked under the floor, the chosen ones placed.
        pos = torch.zeros(n, len(self.people), 3, device=dev)
        pos[..., 2] = -20.0
        quat = torch.zeros(n, len(self.people), 4, device=dev)
        quat[..., 0] = 1.0
        for p in range(P):
            v = self.people_variant[:, p]
            on = self.people_active[:, p]
            place = torch.cat((self.people_xy[:, p], torch.zeros(n, 1, device=dev)), 1)
            place = torch.where(on[:, None], place, pos[torch.arange(n), v])
            pos[torch.arange(n), v] = place
            hy = self.people_yaw[:, p] / 2
            q = torch.stack((hy.cos(), torch.zeros_like(hy), torch.zeros_like(hy), hy.sin()), 1)
            quat[torch.arange(n), v] = torch.where(on[:, None], q, quat[torch.arange(n), v])
        cur_pos = self._mocap_pos[:, self._person_mocap]
        cur_quat = self._mocap_quat[:, self._person_mocap]
        self._mocap_pos[:, self._person_mocap] = keep(pos, cur_pos)
        self._mocap_quat[:, self._person_mocap] = keep(quat, cur_quat)

        # Task state.
        self.seen = keep(torch.zeros_like(self.seen), self.seen)
        self.hold = keep(torch.zeros_like(self.hold), self.hold)
        self.false_stop_steps = keep(torch.zeros_like(self.false_stop_steps), self.false_stop_steps)
        self.visible_px = keep(torch.zeros_like(self.visible_px), self.visible_px)
        inside = (self._cells[None].abs() < self._sampled_room_half[:, None] - 0.05).all(-1)
        self.covered = keep(~inside, self.covered)  # cells outside the room count as covered
        self.room_cells = keep(inside.sum(1).float().clamp(min=1), self.room_cells)
        self.vision_obs = keep(torch.zeros_like(self.vision_obs), self.vision_obs)
        self.vision_age = keep(torch.ones_like(self.vision_age), self.vision_age)
        self.pending_valid &= ~mask
        self._randomize_appearance(keep)
        if hasattr(self, "recorder"):
            self.recorder.on_reset(mask)

    def _footprint_points(self, xy: torch.Tensor, yaw: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
        f = torch.tensor([-0.9, -0.45, 0.0, 0.45, 0.9], device=self.device)
        along = torch.stack((yaw.cos(), yaw.sin()), -1)
        return xy[..., None, :] + along[..., None, :] * (half[..., 0:1, None] * f[:, None])

    def _randomize_appearance(self, keep) -> None:  # noqa: ANN001
        n, dev, mask = self.num_envs, self.device, self._reset_mask
        rand = lambda *shape: torch.rand(n, *shape, device=dev)  # noqa: E731

        def U(lo_hi: tuple, *shape: int) -> torch.Tensor:
            return lo_hi[0] + (lo_hi[1] - lo_hi[0]) * rand(*shape)

        if not hasattr(self, "v_geom_matid"):
            return  # first reset runs before the render context exists; __init__ re-randomizes all
        # Materials.
        fl = torch.randint(len(self._floor_mats), (n,), device=dev)
        wl = torch.randint(len(self._wall_mats), (n,), device=dev)
        self.dr_scene["floor"] = keep(fl, self.dr_scene["floor"])
        self.dr_scene["wall"] = keep(wl, self.dr_scene["wall"])
        matid = self.v_geom_matid.clone()
        matid[:, self._ground_geom] = self._floor_mats[fl].int()
        matid[:, self._wall_geoms] = self._wall_mats[wl].int()[:, None]
        self.v_geom_matid.copy_(keep(matid, self.v_geom_matid))
        mat_rgba = self.v_mat_rgba.clone()
        tint = lambda lo, hi, k: torch.cat((U((lo, hi), k, 1).expand(-1, -1, 3) * U((0.9, 1.0), k, 3), torch.ones(n, k, 1, device=dev)), -1)  # noqa: E731
        mat_rgba[:, self._floor_mats] = tint(0.45, 1.0, len(self._floor_mats))
        mat_rgba[:, self._wall_mats] = tint(0.55, 1.0, len(self._wall_mats))
        self.v_mat_rgba.copy_(keep(mat_rgba, self.v_mat_rgba))
        rgba = self.v_geom_rgba.clone()
        rgba[:, self._obstacle_geoms, :3] = rand(len(self._obstacle_geoms), 3) * 0.8 + 0.1
        # Clothing/skin tint: one per character per world, on the person geoms' own rgba (see the scene).
        n_char = len(self._person_mat)
        char_tint = tint(0.6, 1.0, n_char)
        char_tint[..., 3] = 1.0
        rgba[:, self._person_geom] = char_tint[:, self._variant_char]
        self.v_geom_rgba.copy_(keep(rgba, self.v_geom_rgba))
        # Lights: a dim sun-like fill plus 1-3 ceiling lamps over the room.
        n_on = torch.randint(1, N_POINT_LIGHTS + 1, (n,), device=dev)
        self.dr_scene["lights"] = keep(n_on, self.dr_scene["lights"])
        active = self.v_light_active.clone()
        lp, lp0 = self.v_light_pos.clone(), self.v_light_pos0.clone()
        diffuse = self.v_light_diffuse.clone()
        for k, lid in enumerate(self._lamp_ids):
            active[:, lid] = n_on > k
            p = torch.cat(((rand(2) * 2 - 1) * self._sampled_room_half * 0.8, U((2.2, 2.7), 1)), 1)
            lp[:, lid], lp0[:, lid] = p, p
            diffuse[:, lid] = U((0.25, 0.8), 1).expand(-1, 3) * U((0.9, 1.0), 3)
        diffuse[:, self._sun_id] = U((0.1, 0.5), 1).expand(-1, 3)
        d = torch.cat(((rand(2) * 2 - 1) * 0.6, -torch.ones(n, 1, device=dev)), 1)
        d = d / d.norm(dim=1, keepdim=True)
        ld, ld0 = self.v_light_dir.clone(), self.v_light_dir0.clone()
        ld[:, self._sun_id], ld0[:, self._sun_id] = d, d
        self.v_light_active.copy_(keep(active, self.v_light_active))
        self.v_light_pos.copy_(keep(lp, self.v_light_pos))
        self.v_light_pos0.copy_(keep(lp0, self.v_light_pos0))
        self.v_light_dir.copy_(keep(ld, self.v_light_dir))
        self.v_light_dir0.copy_(keep(ld0, self.v_light_dir0))
        self.v_light_diffuse.copy_(keep(diffuse, self.v_light_diffuse))
        # Head pitch.
        pitch = HEAD_ANGLE_DEG + (rand() * 2 - 1) * HEAD_PITCH_JITTER_DEG
        self.head_pitch = keep(pitch, self.head_pitch)
        hq = self._home_qpos.clone()
        hq[:, self._head_qpos] = torch.deg2rad(self.head_pitch)
        self._home_qpos = hq
        hc = self._home_ctrl.clone()
        hc[:, self._head_ctrl] = torch.deg2rad(self.head_pitch)
        self._home_ctrl = hc
        self._qpos[:, self._head_qpos] = torch.where(mask, torch.deg2rad(self.head_pitch), self._qpos[:, self._head_qpos])
        # Image pipeline.
        for k, rng in (("gamma", IMG_GAMMA), ("contrast", IMG_CONTRAST), ("black", IMG_BLACK), ("vignette", IMG_VIGNETTE),
                       ("blur", IMG_BLUR_SIGMA), ("exposure", IMG_EXPOSURE_S), ("shot", IMG_SHOT), ("read", IMG_READ),
                       ("zoom", IMG_ZOOM)):  # fmt: skip
            self.img[k] = keep(U(rng), self.img[k])
        self.img["gain"] = keep(torch.exp(U((math.log(IMG_GAIN[0]), math.log(IMG_GAIN[1])))), self.img["gain"])
        for k in ("shift_x", "shift_y"):
            self.img[k] = keep((rand() * 2 - 1) * IMG_SHIFT, self.img[k])
        self.img["roll"] = keep((rand() * 2 - 1) * math.radians(IMG_ROLL_DEG), self.img["roll"])
        w = torch.tensor([0.299, 0.587, 0.114], device=dev) + (rand(3) * 2 - 1) * GRAY_WEIGHT_JITTER
        self.gray_w = keep(w.clamp(min=0.02) / w.clamp(min=0.02).sum(1, keepdim=True), self.gray_w)

    # ---- people geometry

    def _people_distance(self, points: torch.Tensor) -> torch.Tensor:
        """Signed distance (n, P) from one point per world to each person's footprint box."""
        d = points[:, None, :] - self.people_xy
        cos, sin = self.people_yaw.cos(), self.people_yaw.sin()
        local = torch.stack((cos * d[..., 0] + sin * d[..., 1], -sin * d[..., 0] + cos * d[..., 1]), -1)
        q = local.abs() - self.people_half
        dist = torch.linalg.norm(q.clamp(min=0.0), dim=-1) + q.max(dim=-1).values.clamp(max=0.0)
        return torch.where(self.people_active, dist, 100.0)

    def _clearance(self, center: torch.Tensor) -> torch.Tensor:
        base = super()._clearance(center)
        return torch.minimum(base, self._people_distance(center).min(dim=1).values - ROBOT_RADIUS)

    def _target_clearance(self) -> torch.Tensor:
        return self._people_distance(self._robot_center())[:, 0] - ROBOT_RADIUS

    def _target_bearing(self) -> torch.Tensor:
        pose = self._pose()
        d = self.people_xy[:, 0] - pose[:, :2]
        return _wrap(torch.atan2(d[:, 1], d[:, 0]) - pose[:, 2])

    # ---- rewards (hooks from MarsNavEnv.step)

    def _goal_distance(self) -> torch.Tensor:
        """Progress toward the target only counts once it has been seen."""
        d = self._target_clearance()
        return torch.where(self.seen & self.has_person, d, self.prev_goal_dist)

    def _reached(self, goal_dist: torch.Tensor) -> torch.Tensor:
        """Arrived next to the target, facing it, and held still there for HOLD_STEPS."""
        self._in_zone = self.has_person & self.seen & (self._target_clearance() < ARRIVE_CLEARANCE) & (self._target_bearing().abs() < ARRIVE_BEARING)
        self._still = (self.action_history[:, 0].abs() < STILL_ACTION).all(1)
        self.hold = torch.where(self._in_zone & self._still, self.hold + 1, 0)
        return self.hold >= HOLD_STEPS

    def _extra_reward(self) -> torch.Tensor:
        explore = self._update_coverage()
        false_stop = self._still & ~self._in_zone
        self.false_stop_steps += false_stop.float()
        r = explore + REWARD_FIRST_SEEN * self._newly_seen + REWARD_HOLD * (self._still & self._in_zone) + REWARD_FALSE_STOP * false_stop
        self.step_reward_terms["hold"] = REWARD_HOLD * (self._still & self._in_zone)
        self.step_reward_terms["false_stop"] = REWARD_FALSE_STOP * false_stop
        self.step_reward_terms["explore"] = explore
        self.step_reward_terms["first_seen"] = REWARD_FIRST_SEEN * self._newly_seen
        self._newly_seen = torch.zeros_like(self._newly_seen)
        if hasattr(self, "recorder"):
            self.recorder.on_step(self)
        return r

    def _extra_log(self, dones: torch.Tensor) -> dict[str, torch.Tensor]:
        has = self.has_person[dones]
        cov = 1.0 - (~self.covered[dones]).sum(1).float() / self.room_cells[dones]
        return {
            "Episode/has_person": has.float(),
            "Episode/seen_target": self.seen[dones][has].float() if has.any() else torch.zeros(0, device=self.device),
            "Episode/coverage": cov,
            "Episode/distractors": self.people_active[dones][:, 1:].sum(1).float(),
            "Episode/false_stop_s": self.false_stop_steps[dones] * nav_env.CONTROL_DT,
        }

    def _update_coverage(self) -> torch.Tensor:
        """Floor cells newly in the camera's view (in the FOV, in range, not behind what the lidar
        sees); pays out only until the target has been seen."""
        pose = self._pose()
        d = self._cells[None] - pose[:, None, :2]
        dist = d.norm(dim=-1)
        bearing = _wrap(torch.atan2(d[..., 1], d[..., 0]) - pose[:, 2:3])
        in_view = (bearing < FOV_LEFT) & (bearing > -FOV_RIGHT) & (dist > EXPLORE_RANGE[0]) & (dist < EXPLORE_RANGE[1])
        beam = ((bearing + math.pi) / (2 * math.pi / LIDAR_BEAMS)).long().clamp(0, LIDAR_BEAMS - 1)
        free = self._scan_ranges().gather(1, beam) >= dist - 0.15
        new = in_view & free & ~self.covered
        self.covered |= new
        paying = ~(self.seen & self.has_person)
        return REWARD_EXPLORE_TOTAL * new.sum(1).float() / self.room_cells * paying

    # ---- vision

    def _render(self) -> None:
        mjw.refit_bvh(self.sim.model, self.sim.data, self.render_ctx)
        mjw.render(self.sim.model, self.sim.data, self.render_ctx)
        mjw.get_rgb(self.render_ctx, 0, self._rgb_wp)
        mjw.get_segmentation(self.render_ctx, 0, self._seg_wp)

    def _augment(self, rgb: torch.Tensor) -> torch.Tensor:
        """Randomized camera pipeline: rgb (n, H, W, 3) linear-ish in [0, 1] -> gray (n, H, W)."""
        n, H, W = rgb.shape[:3]
        im = self.img
        x = (rgb.clamp(0, 1) * self.gray_w[:, None, None]).sum(-1, keepdim=True).permute(0, 3, 1, 2)  # (n,1,H,W)
        # Zoom, shift and roll (mounting).
        cos, sin = im["roll"].cos() / im["zoom"], im["roll"].sin() / im["zoom"]
        theta = torch.stack((torch.stack((cos, -sin * H / W, im["shift_x"]), 1), torch.stack((sin * W / H, cos, im["shift_y"]), 1)), 1)
        grid = F.affine_grid(theta, (n, 1, H, W), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        # Defocus + motion blur (turn rate x exposure x focal length, horizontal).
        k = 9
        t = torch.arange(k, device=self.device) - k // 2
        g = torch.exp(-0.5 * (t[None] / im["blur"].clamp(min=0.05)[:, None]) ** 2)
        g = g / g.sum(1, keepdim=True)
        fx = self.cam_w / 2 / math.tan(FOV_LEFT)  # ~274 px
        L = self._qvel[:, self._base_dofs[2]].abs() * im["exposure"] * fx
        box = ((t[None].abs() <= (L[:, None] / 2)) | (t[None] == 0)).float()
        box = box / box.sum(1, keepdim=True)
        hk = F.conv1d(box[None], g.flip(1)[:, None], padding=k // 2, groups=n)[0]
        hk = hk / hk.sum(1, keepdim=True)
        xr = x.permute(1, 0, 2, 3)  # (1, n, H, W) for grouped conv
        xr = F.conv2d(F.pad(xr, (k // 2, k // 2, 0, 0), mode="replicate"), hk[:, None, None, :], groups=n)
        xr = F.conv2d(F.pad(xr, (0, 0, k // 2, k // 2), mode="replicate"), g[:, None, :, None], groups=n)
        x = xr.permute(1, 0, 2, 3)[:, 0]  # (n, H, W)
        # Photometric.
        b = lambda v: v[:, None, None]  # noqa: E731
        x = (x * b(im["gain"])).clamp(0, 1) ** b(im["gamma"])
        x = (x - 0.5) * b(im["contrast"]) + 0.5 + b(im["black"])
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=self.device), torch.linspace(-1, 1, W, device=self.device), indexing="ij")
        x = x * (1 - b(im["vignette"]) * ((xx**2 + yy**2) / 2)[None])
        sigma = torch.sqrt(b(im["shot"]) * x.clamp(min=0) + b(im["read"]) ** 2)
        x = x + torch.randn_like(x) * sigma
        return (x.clamp(0, 1) * 255).round() / 255

    def _encode(self) -> None:
        self._render()
        rgb = self._rgb.clone()
        seg = self._seg[..., 0]
        target_geom = self._person_geom[self.people_variant[:, 0]]
        self.visible_px = (seg == target_geom[:, None, None].int()).flatten(1).sum(1).float() * self.has_person
        dist = (self.people_xy[:, 0] - self._pose()[:, :2]).norm(dim=1)
        now_seen = self.has_person & (self.visible_px >= SEEN_MIN_PIXELS) & (dist <= SEEN_MAX_DISTANCE)
        newly = now_seen & ~self.seen
        self.seen |= now_seen
        self._newly_seen |= newly
        # Progress is measured from where the robot was when it first saw the target.
        self.prev_goal_dist = torch.where(newly, self._target_clearance(), self.prev_goal_dist)
        gray = self._augment(rgb)
        logits, emb = self.encoder(gray)
        feats, pca = self.encoder.features(logits, emb)
        self.pending_obs = feats
        self.pending_valid = torch.rand(self.num_envs, device=self.device) >= FRAME_DROP_PROB
        self.pending_countdown = ENCODE_LATENCY_STEPS
        if hasattr(self, "recorder"):
            self.recorder.on_frame(self, rgb, gray, seg, logits, pca)

    def _actor_task_obs(self) -> torch.Tensor:
        return torch.cat((self.vision_obs, self.vision_age[:, None]), 1)

    def _critic_task_obs(self, pose: torch.Tensor) -> torch.Tensor:
        d = self.people_xy[:, 0] - pose[:, :2]
        cos, sin = pose[:, 2].cos(), pose[:, 2].sin()
        body = torch.stack((cos * d[:, 0] + sin * d[:, 1], -sin * d[:, 0] + cos * d[:, 1]), 1)
        body = torch.where(self.has_person[:, None], body, 0.0) / 5.0
        rel_yaw = self.people_yaw[:, 0] - pose[:, 2]
        cov = 1.0 - (~self.covered).sum(1).float() / self.room_cells
        priv = torch.cat(
            (
                self.has_person[:, None].float(),
                self.seen[:, None].float(),
                body,
                body.norm(dim=1, keepdim=True),
                rel_yaw.cos()[:, None],
                rel_yaw.sin()[:, None],
                (self.visible_px / 5000.0).clamp(max=2.0)[:, None],
                cov[:, None],
                self.room_half / 4.0,
                (self.episode_length_buf.float() / self.max_episode_length)[:, None],
            ),
            1,
        )
        return torch.cat((priv, self._actor_task_obs()), 1)

    def _compute_obs(self) -> TensorDict:
        if not hasattr(self, "encoder"):  # during MarsNavEnv.__init__
            self.vision_obs = torch.zeros(self.num_envs, VISION_FEATURES - 1, device=self.device)
            return super()._compute_obs()
        self.vision_age = (self.vision_age + CONTROL_DT / 1.0).clamp(max=1.0)
        if self.pending_countdown == 0:
            self.vision_obs = torch.where(self.pending_valid[:, None], self.pending_obs, self.vision_obs)
            self.vision_age = torch.where(self.pending_valid, ENCODE_LATENCY_STEPS * CONTROL_DT, self.vision_age)
        if self.pending_countdown >= 0:
            self.pending_countdown -= 1
        if self.global_step % ENCODE_EVERY == 0:
            self._encode()
        self.global_step += 1
        if self.debug_dir is not None and self.global_step % DEBUG_EVERY_STEPS == 0:
            self.recorder.dump(self, self.debug_dir)
        return super()._compute_obs()

    # ---- saving

    def save_artifacts(self, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        np.savez(log_dir / "vision_pca.npz", mean=self.encoder.pca_mean.cpu().numpy(), basis=self.encoder.pca_basis.cpu().numpy())
        spec = {"prompts": PROMPTS, "model_id": MODEL_ID, "grid": GRID, "pca_dims": PCA_DIMS, "pca": self.pca_info,
                "encode_every_steps": ENCODE_EVERY, "head_angle_deg": HEAD_ANGLE_DEG, "features": VISION_FEATURES,
                "cfg": {k: v for k, v in self.cfg.items() if isinstance(v, (int, float, str, tuple))}}  # fmt: skip
        (log_dir / "vision_spec.json").write_text(json.dumps(spec, indent=1, default=str))
        self.debug_dir = log_dir / "debug"
        self.recorder = DebugRecorder(self)
        self._write_real_debug(log_dir / "real_debug")
        self._write_people_gallery(log_dir / "people_gallery")

    @torch.inference_mode()
    def _write_real_debug(self, out: Path) -> None:
        """The real robot captures through the same encoder + compression, for debug_ui's real-vs-sim view."""
        from PIL import Image

        out.mkdir(parents=True, exist_ok=True)
        frames = []
        for npz in sorted(REAL_CAPTURES_DIR.glob("*/frames.npz")):
            cap = npz.parent.name
            gray = np.load(npz)["gray"]
            labels_file = REAL_CAPTURES_DIR.parent / cap / "labels.json"
            labels = json.loads(labels_file.read_text()) if labels_file.exists() else {}
            label_of = {i: k for k in ("lying", "ambiguous", "not_lying") for i in labels.get(k, [])}
            g = torch.from_numpy(gray).to(self.device).float() / 255.0
            logits, emb = self.encoder(g)
            feats, pca = self.encoder.features(logits, emb)
            probs = torch.sigmoid(logits).view(-1, GRID, GRID, len(PROMPTS)).cpu().numpy().astype(np.float16)
            best = pca.flatten(1, 2)[torch.arange(len(gray)), logits[..., PERSON_PROMPT].argmax(1)].cpu().numpy()
            for i in range(len(gray)):
                name = f"{cap}_{i:03d}.jpg"
                Image.fromarray(gray[i]).resize((320, 240)).save(out / name, quality=85)
                frames.append({"capture": cap, "index": i, "image": name, "label": label_of.get(i, "unlabelled"),
                               "pca_best": best[i].round(4).tolist(), "max_probs": probs[i].reshape(-1, len(PROMPTS)).max(0).astype(float).round(4).tolist()})  # fmt: skip
            np.savez_compressed(out / f"{cap}.npz", probs=probs, features=feats.cpu().numpy().astype(np.float16))
        (out / "index.json").write_text(json.dumps({"prompts": PROMPTS, "frames": frames}))

    @torch.inference_mode()
    def _write_people_gallery(self, out: Path) -> None:
        """Every people variant once, 2 m in front of the robot at 45 deg, rendered and scored."""
        from PIL import Image

        out.mkdir(parents=True, exist_ok=True)
        m, k = self.mjm, len(self.people)
        data = mjw.make_data(m, nworld=k, nconmax=nav_env.NCONMAX, njmax=nav_env.NJMAX)
        qpos = wp.to_torch(data.qpos)
        qpos.copy_(self._home_qpos[:1].expand(k, -1))
        qpos[:, self._head_qpos] = math.radians(HEAD_ANGLE_DEG)
        mpos, mquat = wp.to_torch(data.mocap_pos), wp.to_torch(data.mocap_quat)
        mpos[:, :, 2] = -20.0
        mpos[:, self._shape_mocap, :2] = self._park_xy
        mquat.zero_()
        mquat[..., 0] = 1.0
        ar = torch.arange(k, device=self.device)
        mpos[ar, self._person_mocap[ar]] = torch.tensor([2.0, 0.0, 0.0], device=self.device)
        mquat[ar, self._person_mocap[ar]] = torch.tensor([math.cos(math.pi / 8), 0, 0, math.sin(math.pi / 8)], device=self.device)
        mjw.forward(self.sim.model, data)
        ctx = mjw.create_render_context(m, k, render_rgb=[True], render_depth=False, cam_active=[self.head_cam], enabled_geom_groups=[0, 1], use_shadows=True)
        mjw.refit_bvh(self.sim.model, data, ctx)
        mjw.render(self.sim.model, data, ctx)
        rgb = wp.zeros((k, self.cam_h, self.cam_w), dtype=wp.vec3)
        mjw.get_rgb(ctx, 0, rgb)
        img = wp.to_torch(rgb).clamp(0, 1)
        gray = (img * torch.tensor([0.299, 0.587, 0.114], device=self.device)).sum(-1)
        logits, _ = self.encoder(gray)
        probs = torch.sigmoid(logits).max(1).values.cpu().numpy()
        items = []
        for i, v in enumerate(self.people):
            Image.fromarray((img[i].cpu().numpy() * 255).astype(np.uint8)).resize((320, 240)).save(out / f"{i:03d}.jpg", quality=85)
            items.append({"index": i, "name": v["name"], "cls": v["cls"], "character": v["character"], "action": v["action"],
                          "frame": v["frame"], "image": f"{i:03d}.jpg", "max_probs": probs[i].round(4).tolist()})  # fmt: skip
        (out / "index.json").write_text(json.dumps({"prompts": PROMPTS, "items": items}))


# ---------------------------------------------------------------- debug recording


class DebugRecorder:
    """Keeps the current and last finished episode of DEBUG_ENVS worlds (every step: pose, action,
    reward terms; every encoded frame: render, augmented image, target mask, prompt heatmaps, the
    policy's vision features) and dumps them, with the layout and every randomized parameter, for
    the browser UI (debug_ui/)."""

    def __init__(self, env: VisionDistressEnv) -> None:
        self.env = env
        self.ids = list(range(min(DEBUG_ENVS, env.num_envs)))
        self.current = {i: self._new_episode(env, i) for i in self.ids}
        self.last: dict[int, dict] = {}
        self.episode_counter = 0

    def _new_episode(self, env: VisionDistressEnv, i: int) -> dict:
        self.episode_counter = getattr(self, "episode_counter", 0) + 1
        P = env.people_active.shape[1]
        people = []
        for p in range(P):
            if not bool(env.people_active[i, p]):
                continue
            v = env.people[int(env.people_variant[i, p])]
            people.append({"role": "target" if p == 0 else "distractor", "variant": v["name"], "cls": v["cls"],
                           "xy": env.people_xy[i, p].tolist(), "yaw": float(env.people_yaw[i, p]),
                           "half": env.people_half[i, p].tolist()})  # fmt: skip
        shapes = []
        for s in range(nav_env.N_SHAPES):
            xy = env.shape_xy[i, s].tolist()
            if xy[0] >= PARK_X - 1:
                continue
            shapes.append({"xy": xy, "yaw": float(env.shape_yaw[i, s]), "half": list(nav_env.SHAPE_HALF[s]), "round": nav_env.SHAPE_ROUND[s]})
        dr = {k: round(float(v[i]), 4) for k, v in env.img.items()}
        dr.update({"gray_w": [round(float(x), 3) for x in env.gray_w[i]], "head_pitch_deg": round(float(env.head_pitch[i]), 2),
                   "floor": Path(env.floor_tex[int(env.dr_scene["floor"][i])]).stem, "wall": Path(env.wall_tex[int(env.dr_scene["wall"][i])]).stem,
                   "lamps_on": int(env.dr_scene["lights"][i]), "latency_s": round(float(env.latency[i]), 3),
                   "motor_gain": [round(float(x), 3) for x in env.motor_gain[i]], "motor_tau": [round(float(x), 3) for x in env.motor_tau[i]],
                   "lidar_dropout": round(float(env.lidar_dropout[i]), 3), "scan_period": round(float(env.scan_period[i]), 3)})  # fmt: skip
        return {"id": self.episode_counter, "env": i, "global_step_start": env.global_step, "room_half": env.room_half[i].tolist(),
                "has_person": bool(env.has_person[i]), "people": people, "shapes": shapes, "dr": dr,
                "steps": [], "frames": [], "outcome": None}  # fmt: skip

    def on_reset(self, mask: torch.Tensor) -> None:
        env = self.env
        for i in self.ids:
            if bool(mask[i]):
                ep = self.current.get(i)
                if ep is not None and ep["steps"]:
                    self.last[i] = ep
                self.current[i] = self._new_episode(env, i)

    def on_step(self, env: VisionDistressEnv) -> None:
        pose, est = env._pose(), env.est_pose
        for i in self.ids:
            self.current[i]["steps"].append({
                "pose": [round(float(x), 3) for x in pose[i]], "est": [round(float(x), 3) for x in est[i]],
                "action": [round(float(x), 3) for x in env.action_history[i, 0]],
                "explore": round(float(env.step_reward_terms["explore"][i]), 4), "first_seen": round(float(env._newly_seen[i]), 2),
                "seen": bool(env.seen[i]), "visible_px": int(env.visible_px[i]), "target_clearance": round(float(env._target_clearance()[i]), 3),
                "clearance": round(float(env._clearance(env._robot_center())[i]), 3),
                "in_zone": bool(env._in_zone[i]), "still": bool(env._still[i]), "hold": int(env.hold[i]),
            })  # fmt: skip

    def on_frame(self, env: VisionDistressEnv, rgb, gray, seg, logits, pca) -> None:  # noqa: ANN001
        for i in self.ids:
            ep = self.current[i]
            target = int(env._person_geom[env.people_variant[i, 0]])
            ep["frames"].append({
                "step": len(ep["steps"]),
                "rgb": (rgb[i, ::2, ::2].clamp(0, 1) * 255).byte().cpu().numpy(),
                "gray": (gray[i, ::2, ::2] * 255).byte().cpu().numpy(),
                "mask": (seg[i, ::2, ::2] == target).cpu().numpy() if ep["has_person"] else None,
                "probs": torch.sigmoid(logits[i]).view(GRID, GRID, -1).cpu().numpy().astype(np.float16),
                "features": env.pending_obs[i].cpu().numpy().astype(np.float16),
                "visible_px": int(env.visible_px[i]),
            })  # fmt: skip
        self._sim_feature_sample = (pca, logits, env.visible_px.clone())

    def _contact_sheet(self, env: VisionDistressEnv):  # noqa: ANN202
        """One row per tracked world, latest frame: raw render | encoder input + target mask (green) |
        p("a person lying on the floor") heatmap | top-down map (target red, distractors orange,
        obstacles grey, robot path blue, camera FOV wedge, green once the target has been seen)."""
        from PIL import Image, ImageDraw

        W, H, M = 320, 240, 240
        rows = []
        for i in self.ids:
            ep = self.current[i] if self.current[i]["frames"] else self.last.get(i, self.current[i])
            row = Image.new("RGB", (3 * W + M, H), (17, 20, 24))
            d = ImageDraw.Draw(row)
            if ep["frames"]:
                fr = ep["frames"][-1]
                row.paste(Image.fromarray(fr["rgb"]), (0, 0))
                g = np.stack([fr["gray"]] * 3, -1).astype(np.float32)
                if fr["mask"] is not None:
                    g[fr["mask"]] = 0.5 * g[fr["mask"]] + np.array([0, 110, 0])
                row.paste(Image.fromarray(g.clip(0, 255).astype(np.uint8)), (W, 0))
                pr = fr["probs"][..., 0].astype(np.float32)
                hm = np.kron(pr / max(0.2, float(pr.max())), np.ones((10, 14)))[:H, :W]
                base = np.stack([fr["gray"]] * 3, -1).astype(np.float32) * 0.5
                col = np.stack([hm * 255, hm * 120, 40 * (1 - hm)], -1)
                row.paste(Image.fromarray((base + col * 0.6).clip(0, 255).astype(np.uint8)), (2 * W, 0))
                d.text((2 * W + 4, H - 14), f"max p(lying) {pr.max():.2f}", fill=(255, 255, 255))
                d.text((W + 4, H - 14), f"target {fr['visible_px']} px", fill=(255, 255, 255))
            # Map.
            ox, s = 3 * W, M / 10.4
            X = lambda x: ox + M / 2 + x * s  # noqa: E731
            Y = lambda y: H / 2 - y * s  # noqa: E731
            hx, hy = ep["room_half"]
            d.rectangle([X(-hx), Y(hy), X(hx), Y(-hy)], outline=(80, 90, 110))

            def obb(xy, yaw, half, fill):  # noqa: ANN001, ANN202
                c, sn = math.cos(yaw), math.sin(yaw)
                pts = [(xy[0] + c * a * half[0] - sn * b * half[1], xy[1] + sn * a * half[0] + c * b * half[1]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                d.polygon([(X(px), Y(py)) for px, py in pts], fill=fill)

            for sh in ep["shapes"]:
                if sh["round"] > 0:
                    r = sh["round"] * s
                    d.ellipse([X(sh["xy"][0]) - r, Y(sh["xy"][1]) - r, X(sh["xy"][0]) + r, Y(sh["xy"][1]) + r], fill=(108, 122, 137))
                else:
                    obb(sh["xy"], sh["yaw"], sh["half"], (108, 122, 137))
            for pp in ep["people"]:
                obb(pp["xy"], pp["yaw"], pp["half"], (230, 80, 80) if pp["role"] == "target" else (240, 150, 60))
            st = ep["steps"]
            if st:
                d.line([(X(q["pose"][0]), Y(q["pose"][1])) for q in st], fill=(79, 163, 255), width=2)
                x, y, th = st[-1]["pose"]
                seen = st[-1]["seen"]
                for a in (FOV_LEFT, -FOV_RIGHT):
                    d.line([(X(x), Y(y)), (X(x + 3.0 * math.cos(th + a)), Y(y + 3.0 * math.sin(th + a)))], fill=(76, 217, 100) if seen else (79, 163, 255))
                d.ellipse([X(x) - 4, Y(y) - 4, X(x) + 4, Y(y) + 4], fill=(255, 255, 255))
            tgt = next((pp["cls"] for pp in ep["people"] if pp["role"] == "target"), "nobody lying")
            d.text((ox + 4, 4), f"env {i} ep {ep['id']} step {len(st)}", fill=(220, 220, 220))
            d.text((ox + 4, 16), f"target: {tgt}  seen: {st[-1]['seen'] if st else False}", fill=(220, 220, 220))
            d.text((4, 4), "render", fill=(255, 255, 255))
            d.text((W + 4, 4), "encoder input + target mask", fill=(255, 255, 255))
            d.text((2 * W + 4, 4), 'p("a person lying on the floor")', fill=(255, 255, 255))
            rows.append(row)
        sheet = Image.new("RGB", (rows[0].width, H * len(rows)))
        for k, r in enumerate(rows):
            sheet.paste(r, (0, k * H))
        return sheet

    def dump(self, env: VisionDistressEnv, root: Path) -> None:
        from PIL import Image

        out = root / f"step_{env.global_step:09d}"
        tmp = root / f".tmp_{env.global_step:09d}"
        tmp.mkdir(parents=True, exist_ok=True)
        index = {"global_step": env.global_step, "episodes": []}
        for which, eps in (("last", self.last), ("current", self.current)):
            for i, ep in eps.items():
                name = f"{which}_env{i}"
                d = tmp / name
                d.mkdir()
                frames = []
                for k, fr in enumerate(ep["frames"]):
                    Image.fromarray(fr["rgb"]).save(d / f"rgb_{k:04d}.jpg", quality=85)
                    Image.fromarray(fr["gray"]).save(d / f"gray_{k:04d}.jpg", quality=85)
                    if fr["mask"] is not None:
                        Image.fromarray(fr["mask"].astype(np.uint8) * 255).save(d / f"mask_{k:04d}.png")
                    frames.append({"step": fr["step"], "visible_px": fr["visible_px"], "has_mask": fr["mask"] is not None})
                if ep["frames"]:
                    np.savez_compressed(d / "frames.npz", probs=np.stack([f["probs"] for f in ep["frames"]]),
                                        features=np.stack([f["features"] for f in ep["frames"]]))  # fmt: skip
                meta = {k: v for k, v in ep.items() if k != "frames"}
                meta["frames"] = frames
                (d / "episode.json").write_text(json.dumps(meta))
                index["episodes"].append({"name": name, "env": i, "id": ep["id"], "steps": len(ep["steps"]), "frames": len(frames),
                                          "has_person": ep["has_person"], "outcome": "finished" if which == "last" else "running"})  # fmt: skip
        # A sample of sim features for the real-vs-sim comparison: the most person-like patch per world.
        if hasattr(self, "_sim_feature_sample"):
            pca, logits, vis = self._sim_feature_sample
            n = min(512, pca.shape[0])
            flat = pca[:n].reshape(n, -1, PCA_DIMS)
            j = logits[:n, :, PERSON_PROMPT].argmax(1)
            best = flat[torch.arange(n), j]
            np.savez_compressed(tmp / "sim_features.npz", pca=best.cpu().numpy(), probs=torch.sigmoid(logits[:n].max(1).values).cpu().numpy(),
                                visible_px=vis[:n].cpu().numpy())  # fmt: skip
        index["prompts"] = PROMPTS
        (tmp / "index.json").write_text(json.dumps(index))
        try:
            sheet = self._contact_sheet(env)
            sheet.save(tmp / "visuals.png")
            sheet.save(root.parent / "latest_visuals.tmp.png", format="PNG")
            (root.parent / "latest_visuals.tmp.png").replace(root.parent / "latest_visuals.png")
        except Exception as e:  # a debug picture must never stop training
            print("contact sheet failed:", e, flush=True)
        if out.exists():
            shutil.rmtree(out)
        tmp.rename(out)
        dumps = sorted(root.glob("step_*"))
        for old in dumps[:-DEBUG_KEEP]:
            if int(old.name.split("_")[1]) % (DEBUG_EVERY_STEPS * 10) != 0:
                shutil.rmtree(old, ignore_errors=True)
