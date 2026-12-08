"""Find and approach a person lying on the floor, steered by a frozen open-vocabulary VLM prior.

On the robot (icarus/distress/prior.py + distress_node.py), a frozen OWL-ViT scores the grayscale
head-camera image against "a person lying on the floor". A box is accepted when its score passes
the threshold and its shape says lying: at least MIN_ASPECT times wider than tall, or, within
depth range, its top low above the floor. The policy's prior vector paints each accepted box's
angular span with its score, into PRIOR_BINS fixed sectors; every other bin is 0. The best box
also gives a position (depth within 2 m, the floor plane beyond), kept in odometry as the
last-seen estimate.

MuJoCo's ray tracer draws primitives that OWL-ViT would not call a person, so this env does not
render images: it simulates the detector's *output*, as nav_env simulates the lidar. The model
follows what the robot showed on 2026-12-07 (distress_tests/):

- The camera's view is asymmetric (+53 / -45 deg from the rectified P matrix); bins outside it
  are always 0.
- Seated, kneeling and standing people are the false positives that matter: the raw patch map
  lit up for them in 65% of frames, and the shape gate removed all of them (0/34 frames). Here
  they are DECOYS: upright, collidable cylinders that block the view, which the detector
  accepts at a small per-episode rate.
- The real target is missed when seen end-on beyond depth range (a narrow box fails the gate).

Per episode it draws the detector quality (hit rate, score level, range, false-positive rates,
latency, field-of-view edges). Fitted values come from prior_model.json next to this file
(written by distress_tests/tools/fit_prior_model.py) when it exists; the constants below are the
defaults. The person is a collidable box at lidar height, so the lidar sees it and touching them
ends the episode as a collision.

The prior biases the policy in two ways: it is the actor's only view of the target, and a
potential-based shaping term rewards turning toward and closing on strong responses
(Phi = PRIOR_SHAPING * max_k score_k * cos(angle_k)). Potential-based shaping does not change the
optimal policy, so a false positive can attract exploration but not the converged behaviour.
"""

import json
import math
from pathlib import Path

import torch

import nav_env
from nav_env import (
    CONTROL_DT,
    GOAL_OBS_SCALE,
    PARK_X,
    ROBOT_RADIUS,
    MarsNavEnv,
    _scene_xml,
)

# The person: a box lying flat, 1.74 x 0.44 m and 0.22 m tall (the lidar sits at 0.17 m).
PERSON_HALF = (0.87, 0.22)
PERSON_HALF_HEIGHT = 0.11
# Head and feet sit this far from the centre along the body; with the centre they are the
# three points tested for visibility.
PERSON_ENDS = 0.7
STANDOFF = 0.5  # m between the robot's footprint and the person when it stops
REACH_TOLERANCE = 0.25
REACH_MAX_BEARING = math.radians(35.0)  # must end up looking at them
PERSON_MIN_SPAWN_DISTANCE = 2.0

# Upright people who are not the target: seated, kneeling, standing.
N_DECOYS = 3
DECOY_RADIUS = 0.25
DECOY_HALF_HEIGHT = 0.6
DECOY_PRESENT_PROB = 0.6  # each, per episode
DECOY_CLEARANCE = 1.0  # m from the robot's spawn and the person

# Camera and detector geometry (mirrored on the robot through deploy_spec()).
# Head pitch, held by distress_node on the robot (/mars/head/set_position, degrees, + = up). 0 is
# the servo centre (level in the URDF); 15 looks up. Check the real pitch from TF before trusting it.
HEAD_ANGLE_DEG = 15
CAMERA_HEIGHT = 0.26  # m, optical centre above the floor
PRIOR_BINS = 16
PRIOR_FOV_HALF = 1.0  # rad; the bins' layout. The camera covers less (PRIOR_FOV_LEFT/RIGHT).
PRIOR_FOV_LEFT = 0.92  # rad, atan2(cx, fx) of the rectified left image (cx 363.7, fx 274.2)
PRIOR_FOV_RIGHT = 0.79  # rad, atan2(width - cx, fx)
PRIOR_FOV_JITTER = 0.05  # rad, per episode, each edge
SCORE_THRESHOLD = 0.4  # distress_node's score_threshold: weaker boxes never reach the policy
MIN_ASPECT = 1.5  # distress_node's min_aspect
PERSON_BOX_HEIGHT = 0.25  # m of body above the floor, for the box's apparent aspect
PRIOR_MEMORY_MAX_AGE = 20.0  # s; age is reported clipped to this
DEPTH_MAX_RANGE = 2.0  # innate-os clamps stereo depth to 2 m; beyond it range comes from the floor plane

# Simulated detector quality, drawn per episode (overridden by prior_model.json).
PRIOR_PERIOD_RANGE = (0.15, 0.6)  # s between results; each is one period stale. Not yet measured.
PRIOR_HIT_RATE_RANGE = (0.7, 0.98)  # chance the target is detected when fully visible and close
PRIOR_SCORE_RANGE = (0.5, 0.95)  # score level of the target when close
PRIOR_SCORE_NOISE = 0.1
PRIOR_RANGE_RANGE = (3.5, 6.5)  # m beyond which the person is too small to detect
PRIOR_FULL_RANGE = 1.5  # m within which range does not lower the hit rate
DECOY_HIT_RATE_RANGE = (0.0, 0.07)  # chance per result that a visible decoy is accepted
DECOY_SCORE_RANGE = (0.4, 0.55)
PRIOR_FALSE_POSITIVE_RANGE = (0.0, 0.02)  # per result, a box at a random bearing
PRIOR_BEARING_NOISE = math.radians(2.0)
PRIOR_DEPTH_RANGE_NOISE = 0.05  # relative
PRIOR_FLOOR_RANGE_NOISE = 0.25  # relative; a 26 cm high camera sees the floor at a grazing angle
OCCLUSION_SAMPLES = 12

PRIOR_SHAPING = 2.0
SHAPING_GAMMA = 0.99  # TRAIN_CFG's gamma; shaping is only policy-invariant when they match

TASK_OBS = PRIOR_BINS + 1 + 2 + 1 + 2 + 1 + 1

PRIOR_MODEL_PATH = Path(__file__).resolve().parent / "prior_model.json"
_FITTED_KEYS = (
    "PRIOR_FOV_LEFT",
    "PRIOR_FOV_RIGHT",
    "PRIOR_HIT_RATE_RANGE",
    "PRIOR_SCORE_RANGE",
    "PRIOR_SCORE_NOISE",
    "DECOY_HIT_RATE_RANGE",
    "DECOY_SCORE_RANGE",
    "PRIOR_FALSE_POSITIVE_RANGE",
    "PRIOR_PERIOD_RANGE",
    "SCORE_THRESHOLD",
    "MIN_ASPECT",
)


def _load_prior_model() -> dict:
    """Overrides the defaults above with fitted values, if prior_model.json exists."""
    if not PRIOR_MODEL_PATH.exists():
        return {}
    fitted = json.loads(PRIOR_MODEL_PATH.read_text())
    applied = {}
    for key, value in fitted.get("constants", {}).items():
        if key not in _FITTED_KEYS:
            raise KeyError(f"{PRIOR_MODEL_PATH.name}: {key} is not a fitted constant")
        globals()[key] = tuple(value) if isinstance(value, list) else value
        applied[key] = value
    return applied


PRIOR_MODEL = _load_prior_model()
SEEN_THRESHOLD = SCORE_THRESHOLD  # any accepted box updates the last-seen estimate


def deploy_spec() -> dict:
    spec = nav_env.deploy_spec()
    spec["task"] = "distress_approach"
    spec["standoff"] = STANDOFF
    spec["reach_tolerance"] = REACH_TOLERANCE
    spec["head_angle_deg"] = HEAD_ANGLE_DEG
    spec["prior"] = {
        "bins": PRIOR_BINS,
        "fov_half": PRIOR_FOV_HALF,
        "score_threshold": SCORE_THRESHOLD,
        "min_aspect": MIN_ASPECT,
        "seen_threshold": SEEN_THRESHOLD,
        "memory_max_age": PRIOR_MEMORY_MAX_AGE,
        "fitted": PRIOR_MODEL,
        "binning": "bin centres are -fov_half + (k + 0.5) * 2 fov_half / bins (rad, CCW positive, 0 = optical "
        "axis). For each accepted box (score >= score_threshold and width/height >= min_aspect, or top within "
        "max_top_height of the floor by depth), its edges x0, x1 map to angles atan2(cx - x, fx) (rectified P); "
        "bins whose centre lies between them take max(bin, score), or the single bin nearest the box centre "
        "if none does. All other bins are 0",
    }
    obs = [o for o in spec["observation"] if not o[0].startswith("goal_")]
    task = [
        ["prior_bins", PRIOR_BINS, "angular bins, 0-1, bin 0 is the rightmost sector"],
        ["prior_max", 1, "max of prior_bins"],
        ["last_seen_body_xy", 2, "last-seen estimate in base frame from odometry, m / goal_obs_scale; 0 if never"],
        ["last_seen_distance", 1, "m / goal_obs_scale; 0 if never"],
        ["last_seen_heading_cos_sin", 2, "cos, sin of its bearing; 1, 0 if never"],
        ["seen", 1, "1 once a box was accepted this run"],
        ["last_seen_age", 1, "s since the estimate was updated / memory_max_age, clipped to 1"],
    ]
    spec["observation"] = obs[:1] + task + obs[1:]
    return spec


class DistressEnv(MarsNavEnv):
    goal_min_distance = PERSON_MIN_SPAWN_DISTANCE
    goal_obstacle_clearance = PERSON_HALF[0] + 0.3

    def __init__(self, num_envs: int, device: str = "cuda:0") -> None:
        dev = device
        self._person_half = torch.tensor(PERSON_HALF, device=dev)
        k = torch.arange(PRIOR_BINS, device=dev)
        self._bin_width = 2 * PRIOR_FOV_HALF / PRIOR_BINS
        self._bin_angle = -PRIOR_FOV_HALF + (k + 0.5) * self._bin_width
        self._seg = torch.linspace(0.05, 0.92, OCCLUSION_SAMPLES, device=dev)
        n = num_envs
        zeros = lambda *shape: torch.zeros(n, *shape, device=dev)  # noqa: E731
        self.person_yaw = zeros()
        self.prior_bins = zeros(PRIOR_BINS)
        self.pending_bins = zeros(PRIOR_BINS)
        self.prior_age = zeros()
        self.prior_period = torch.full((n,), 0.3, device=dev)
        self.memory = zeros(2)  # last-seen estimate, odometry frame
        self.memory_age = torch.full((n,), PRIOR_MEMORY_MAX_AGE, device=dev)
        self.seen = torch.zeros(n, dtype=torch.bool, device=dev)
        self.pending_memory = zeros(2)
        self.pending_memory_valid = torch.zeros(n, dtype=torch.bool, device=dev)
        self.hit_rate = zeros()
        self.score_level = zeros()
        self.detect_range = zeros()
        self.false_positive = zeros()
        self.fov_left = torch.full((n,), PRIOR_FOV_LEFT, device=dev)
        self.fov_right = torch.full((n,), PRIOR_FOV_RIGHT, device=dev)
        self.decoy_xy = torch.full((n, N_DECOYS, 2), PARK_X, device=dev)
        self.decoy_on = torch.zeros(n, N_DECOYS, dtype=torch.bool, device=dev)
        self.decoy_hit_rate = zeros()
        self.decoy_score = zeros(N_DECOYS)
        self.potential = zeros()
        super().__init__(num_envs, device)
        self.potential = self._potential()

    # Scene and layout.

    def _scene_xml(self) -> str:
        hx, hy = PERSON_HALF
        bodies = [
            f'<body name="person" mocap="true" pos="{PARK_X} 5 {PERSON_HALF_HEIGHT}">'
            f'<geom type="box" size="{hx} {hy} {PERSON_HALF_HEIGHT}" rgba="0.85 0.2 0.2 1"/></body>'
        ] + [
            # No physical contacts: 1.2 m tall, they would touch the arm and head at many points and
            # overflow njmax. Touching one still ends the episode through _clearance, and the lidar
            # (a rangefinder ignores contype) still sees them.
            f'<body name="decoy_{i}" mocap="true" pos="{PARK_X} {-8 - 2 * i} {DECOY_HALF_HEIGHT}">'
            f'<geom type="cylinder" size="{DECOY_RADIUS} {DECOY_HALF_HEIGHT}" contype="0" conaffinity="0" '
            f'rgba="0.9 0.75 0.3 1"/></body>'
            for i in range(N_DECOYS)
        ]
        xml = _scene_xml()
        anchor = '<body name="goal"'
        assert anchor in xml
        return xml.replace(anchor, "\n        ".join(bodies) + "\n        " + anchor, 1)

    def _init_constants(self, m) -> None:  # noqa: ANN001 -- mujoco.MjModel
        super()._init_constants(m)
        self._person_mocap = m.body_mocapid[m.body("person").id]
        head = math.radians(HEAD_ANGLE_DEG)
        self._home_qpos[m.joint("robot_joint_head").qposadr[0]] = head
        self._home_ctrl[m.actuator("joint_head").id] = head
        self._decoy_mocap = [m.body_mocapid[m.body(f"decoy_{i}").id] for i in range(N_DECOYS)]
        self._decoy_park = torch.tensor([[PARK_X, -8.0 - 2 * i] for i in range(N_DECOYS)], device=self.device)

    def _on_reset(self, keep) -> None:  # noqa: ANN001
        n, dev = self.num_envs, self.device
        rand = lambda *shape: torch.rand(n, *shape, device=dev)  # noqa: E731
        uniform = lambda lo_hi, *shape: lo_hi[0] + (lo_hi[1] - lo_hi[0]) * rand(*shape)  # noqa: E731
        self.person_yaw = keep(rand() * math.pi, self.person_yaw)
        self._mocap_pos[:, self._person_mocap, :2] = self.goal
        half = self.person_yaw / 2
        zero = torch.zeros_like(half)
        self._mocap_quat[:, self._person_mocap] = torch.stack((half.cos(), zero, zero, half.sin()), dim=-1)

        self.hit_rate = keep(uniform(PRIOR_HIT_RATE_RANGE), self.hit_rate)
        self.score_level = keep(uniform(PRIOR_SCORE_RANGE), self.score_level)
        self.detect_range = keep(uniform(PRIOR_RANGE_RANGE), self.detect_range)
        self.false_positive = keep(uniform(PRIOR_FALSE_POSITIVE_RANGE), self.false_positive)
        jitter = lambda: (rand() * 2 - 1) * PRIOR_FOV_JITTER  # noqa: E731
        self.fov_left = keep(PRIOR_FOV_LEFT + jitter(), self.fov_left)
        self.fov_right = keep(PRIOR_FOV_RIGHT + jitter(), self.fov_right)
        period = uniform(PRIOR_PERIOD_RANGE)
        self.prior_period = keep(period, self.prior_period)
        # The first result arrives at a random phase; _actor_task_obs advances the age first.
        self.prior_age = keep(rand() * period - CONTROL_DT, self.prior_age)

        # Decoys somewhere in the room, clear of the robot and the person.
        room = self._room_half_estimate()
        decoys = (rand(N_DECOYS, 2) * 2 - 1) * room[:, None]
        robot = self._pose()[:, None, :2]
        clear = (torch.linalg.norm(decoys - robot, dim=-1) > DECOY_CLEARANCE + ROBOT_RADIUS) & (
            torch.linalg.norm(decoys - self.goal[:, None], dim=-1) > DECOY_CLEARANCE + PERSON_HALF[0]
        )
        on = (rand(N_DECOYS) < DECOY_PRESENT_PROB) & clear
        decoys = torch.where(on[..., None], decoys, self._decoy_park)
        self.decoy_xy = keep(decoys, self.decoy_xy)
        self.decoy_on = keep(on, self.decoy_on)
        self.decoy_hit_rate = keep(uniform(DECOY_HIT_RATE_RANGE), self.decoy_hit_rate)
        self.decoy_score = keep(uniform(DECOY_SCORE_RANGE, N_DECOYS), self.decoy_score)
        for i, mocap in enumerate(self._decoy_mocap):
            self._mocap_pos[:, mocap, :2] = self.decoy_xy[:, i]

        for name in ("prior_bins", "pending_bins", "memory", "pending_memory"):
            setattr(self, name, keep(torch.zeros_like(getattr(self, name)), getattr(self, name)))
        self.memory_age = keep(torch.full_like(self.memory_age, PRIOR_MEMORY_MAX_AGE), self.memory_age)
        self.seen = keep(torch.zeros_like(self.seen), self.seen)
        self.pending_memory_valid = keep(torch.zeros_like(self.pending_memory_valid), self.pending_memory_valid)

    def _room_half_estimate(self) -> torch.Tensor:
        """Half-size of the room from where its walls were placed (parked walls count as 4 m)."""
        walls = self.shape_xy[:, : nav_env.N_WALLS]
        hy = walls[:, 0, 1].abs().where(walls[:, 0, 0].abs() < PARK_X - 1, torch.full_like(walls[:, 0, 1], 4.0))
        hx = walls[:, 2, 0].abs().where(walls[:, 2, 0] < PARK_X - 1, torch.full_like(walls[:, 2, 0], 4.0))
        return torch.stack((hx, hy), dim=1) - 0.3

    # Task: distance, success, collisions with the person and the decoys.

    def _person_distance(self, points: torch.Tensor) -> torch.Tensor:
        """Signed distance (n,) from one point per world to the person's outline."""
        d = points - self.goal
        cos, sin = self.person_yaw.cos(), self.person_yaw.sin()
        local = torch.stack((cos * d[:, 0] + sin * d[:, 1], -sin * d[:, 0] + cos * d[:, 1]), dim=-1)
        q = local.abs() - self._person_half
        return torch.linalg.norm(q.clamp(min=0.0), dim=-1) + q.max(dim=-1).values.clamp(max=0.0)

    def _clearance(self, center: torch.Tensor) -> torch.Tensor:
        decoys = (torch.linalg.norm(center[:, None] - self.decoy_xy, dim=-1) - DECOY_RADIUS).min(dim=1).values
        person = self._person_distance(center)
        return torch.minimum(super()._clearance(center), torch.minimum(person, decoys) - ROBOT_RADIUS)

    def _goal_distance(self) -> torch.Tensor:
        gap = self._person_distance(self._robot_center()) - ROBOT_RADIUS
        return (gap - STANDOFF).clamp(min=0.0)

    def _person_bearing(self, pose: torch.Tensor) -> torch.Tensor:
        delta = self.goal - pose[:, :2]
        return nav_env._wrap(torch.atan2(delta[:, 1], delta[:, 0]) - pose[:, 2])

    def _reached(self, goal_dist: torch.Tensor) -> torch.Tensor:
        facing = self._person_bearing(self._pose()).abs() < REACH_MAX_BEARING
        return (goal_dist < REACH_TOLERANCE) & facing

    def _extra_log(self, dones: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "Episode/seen": self.seen[dones].float(),
            "Episode/decoys": self.decoy_on[dones].float().sum(dim=1),
        }

    # Potential-based shaping on the prior.

    def _potential(self) -> torch.Tensor:
        return PRIOR_SHAPING * (self.prior_bins * self._bin_angle.cos()).max(dim=1).values

    def step(self, actions: torch.Tensor):  # noqa: ANN201 -- VecEnv's tuple
        obs, rewards, dones, extras = super().step(actions)
        # obs is already the next state's (or, for done worlds, the new episode's): terminal Phi = 0.
        new_potential = self._potential()
        rewards = rewards + torch.where(dones, 0.0, SHAPING_GAMMA * new_potential) - self.potential
        self.potential = new_potential
        return obs, rewards, dones, extras

    # The simulated detector.

    def _bearing(self, points: torch.Tensor, pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Body-frame bearing and forward distance of points (n, P, 2)."""
        delta = points - pose[:, None, :2]
        cos, sin = pose[:, 2:3].cos(), pose[:, 2:3].sin()
        forward = cos * delta[..., 0] + sin * delta[..., 1]
        bearing = nav_env._wrap(torch.atan2(delta[..., 1], delta[..., 0]) - pose[:, 2:3])
        return bearing, forward

    def _visible(self, targets: torch.Tensor, pose: torch.Tensor, decoy_blocks: torch.Tensor) -> torch.Tensor:
        """(n, P) whether each target point (n, P, 2) is inside this episode's field of view and range
        and not hidden behind a wall, obstacle or decoy (all taller than the camera).
        `decoy_blocks` (P, N_DECOYS) says which decoys can hide which point (not themselves)."""
        delta = targets - pose[:, None, :2]
        bearing, _ = self._bearing(targets, pose)
        in_view = (bearing < self.fov_left[:, None]) & (bearing > -self.fov_right[:, None])
        in_view &= torch.linalg.norm(delta, dim=-1) < self.detect_range[:, None]
        samples = pose[:, None, None, :2] + self._seg[None, None, :, None] * delta[:, :, None, :]  # n, P, S, 2
        d = samples[:, :, :, None, :] - self.shape_xy[:, None, None]  # n, P, S, N_SHAPES, 2
        cos, sin = self.shape_yaw.cos()[:, None, None], self.shape_yaw.sin()[:, None, None]
        local = torch.stack((cos * d[..., 0] + sin * d[..., 1], -sin * d[..., 0] + cos * d[..., 1]), dim=-1)
        q = local.abs() - self._shape_half
        sdf = torch.linalg.norm(q.clamp(min=0.0), dim=-1) + q.max(dim=-1).values.clamp(max=0.0) - self._shape_round
        blocked = (sdf < 0.0).any(dim=-1).any(dim=-1)
        decoy_sdf = torch.linalg.norm(samples[:, :, :, None, :] - self.decoy_xy[:, None, None], dim=-1) - DECOY_RADIUS
        blocked |= ((decoy_sdf < 0.0).any(dim=2) & decoy_blocks).any(dim=-1)
        return in_view & ~blocked

    def _paint(self, bins: torch.Tensor, left: torch.Tensor, right: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
        """distress_node's angular_bins for one box per world: bins whose centre lies in [right, left]
        take max(bin, score), else the bin nearest the box centre. score 0 paints nothing."""
        centres = self._bin_angle
        covered = (centres >= right[:, None]) & (centres <= left[:, None])
        nearest = (centres - ((left + right) / 2)[:, None]).abs() <= self._bin_width / 2
        covered = torch.where(covered.any(dim=1, keepdim=True), covered, nearest)
        # Nothing outside the camera's view, whatever the box says.
        covered &= (centres < self.fov_left[:, None]) & (centres > -self.fov_right[:, None])
        return torch.where(covered, torch.maximum(bins, score[:, None]), bins)

    def _person_box_aspect(self, bearings: torch.Tensor, forward: torch.Tensor, visible: torch.Tensor) -> torch.Tensor:
        """Width / height of the person's image box from the visible body points: the angular
        width (plus the body's thickness) over the vertical angle from the nearest floor contact
        to the top of the body at the far end."""
        lo = torch.where(visible, bearings, math.inf).min(dim=1).values
        hi = torch.where(visible, bearings, -math.inf).max(dim=1).values
        near = torch.where(visible, forward, math.inf).min(dim=1).values.clamp(min=0.3)
        far = torch.where(visible, forward, -math.inf).max(dim=1).values.clamp(min=0.3)
        width = (hi - lo) + 2 * torch.atan(PERSON_HALF[1] / near)
        height = torch.atan(CAMERA_HEIGHT / near) - torch.atan((CAMERA_HEIGHT - PERSON_BOX_HEIGHT) / far)
        return width / height.clamp(min=1e-3)

    def _measure(self, pose: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Odometry-frame estimate of a target point from a noisy bearing and range."""
        n, dev = self.num_envs, self.device
        delta = target - pose[:, :2]
        dist = torch.linalg.norm(delta, dim=1)
        bearing = nav_env._wrap(torch.atan2(delta[:, 1], delta[:, 0]) - pose[:, 2])
        bearing = bearing + PRIOR_BEARING_NOISE * torch.randn(n, device=dev)
        rel_noise = torch.where(dist < DEPTH_MAX_RANGE, PRIOR_DEPTH_RANGE_NOISE, PRIOR_FLOOR_RANGE_NOISE)
        dist = dist * (1 + rel_noise * torch.randn(n, device=dev)).clamp(min=0.3)
        heading = self.est_pose[:, 2] + bearing
        return self.est_pose[:, :2] + dist[:, None] * torch.stack((heading.cos(), heading.sin()), dim=1)

    def _vlm_result(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One simulated detector result for every world: the prior bins, and the best accepted
        box's odometry-frame position estimate with whether there was one."""
        n, dev = self.num_envs, self.device
        pose = self._pose()
        along = torch.stack((self.person_yaw.cos(), self.person_yaw.sin()), dim=1)
        offsets = torch.tensor([-PERSON_ENDS, 0.0, PERSON_ENDS], device=dev)
        points = self.goal[:, None] + offsets[None, :, None] * along[:, None]  # n, 3, 2
        targets = torch.cat((points, self.decoy_xy), dim=1)  # n, 3 + N_DECOYS, 2
        blocks = torch.ones(3 + N_DECOYS, N_DECOYS, dtype=torch.bool, device=dev)
        blocks[3:] = ~torch.eye(N_DECOYS, dtype=torch.bool, device=dev)
        visible = self._visible(targets, pose, blocks)
        bearings, forward = self._bearing(targets, pose)
        bins = torch.zeros(n, PRIOR_BINS, device=dev)

        # The person.
        p_visible, p_bearing, p_forward = visible[:, :3], bearings[:, :3], forward[:, :3]
        dist = torch.linalg.norm(self.goal - pose[:, :2], dim=1)
        fraction = p_visible.float().mean(dim=1)
        range_factor = (1 - (dist - PRIOR_FULL_RANGE) / (self.detect_range - PRIOR_FULL_RANGE)).clamp(0.15, 1.0)
        p_hit = self.hit_rate * range_factor * (0.5 + 0.5 * fraction) * (fraction > 0)
        score = self.score_level * (1 - 0.3 * dist / self.detect_range) + PRIOR_SCORE_NOISE * torch.randn(n, device=dev)
        # The posture gate: a narrow (end-on) box passes only where depth can measure its height.
        lying_shape = self._person_box_aspect(p_bearing, p_forward, p_visible) >= MIN_ASPECT
        gate = lying_shape | (dist < DEPTH_MAX_RANGE)
        hit = (torch.rand(n, device=dev) < p_hit) & gate & (score >= SCORE_THRESHOLD)
        score = torch.where(hit, score.clamp(max=1.0), 0.0)
        noise = PRIOR_BEARING_NOISE * torch.randn(n, device=dev)
        lo = torch.where(p_visible, p_bearing, math.inf).min(dim=1).values
        hi = torch.where(p_visible, p_bearing, -math.inf).max(dim=1).values
        half_thickness = torch.atan(PERSON_HALF[1] / dist.clamp(min=0.3))
        left = torch.where(hit, hi + half_thickness + noise, 0.0)
        right = torch.where(hit, lo - half_thickness + noise, 0.0)
        bins = self._paint(bins, left, right, score)

        # Decoys: accepted rarely, at a weaker score.
        best_score, best_xy = score, self.goal
        for i in range(N_DECOYS):
            j = 3 + i
            d_dist = torch.linalg.norm(self.decoy_xy[:, i] - pose[:, :2], dim=1).clamp(min=0.3)
            d_hit = self.decoy_on[:, i] & visible[:, j] & (torch.rand(n, device=dev) < self.decoy_hit_rate)
            d_score = torch.where(d_hit, self.decoy_score[:, i], 0.0)
            # Its box is as wide as a person on the floor would need to be to pass the gate.
            half = MIN_ASPECT * torch.atan(CAMERA_HEIGHT / d_dist) / 2
            bins = self._paint(bins, bearings[:, j] + half, bearings[:, j] - half, d_score)
            better = d_score > best_score
            best_score = torch.where(better, d_score, best_score)
            best_xy = torch.where(better[:, None], self.decoy_xy[:, i], best_xy)

        # Rare boxes with no stable source.
        fp = torch.rand(n, device=dev) < self.false_positive
        fp_bearing = -self.fov_right + torch.rand(n, device=dev) * (self.fov_left + self.fov_right)
        fp_score = torch.where(fp, SCORE_THRESHOLD + 0.15 * torch.rand(n, device=dev), 0.0)
        bins = self._paint(bins, fp_bearing + self._bin_width / 2, fp_bearing - self._bin_width / 2, fp_score)

        estimate = self._measure(pose, best_xy)
        return bins, estimate, best_score >= SEEN_THRESHOLD

    def _actor_task_obs(self) -> torch.Tensor:
        self.prior_age += CONTROL_DT
        self.memory_age = (self.memory_age + CONTROL_DT).clamp(max=PRIOR_MEMORY_MAX_AGE)
        fresh = self.prior_age >= self.prior_period
        self.prior_age = torch.where(fresh, self.prior_age - self.prior_period, self.prior_age)
        # Each result is published one period after its image was taken.
        self.prior_bins = torch.where(fresh[:, None], self.pending_bins, self.prior_bins)
        update = fresh & self.pending_memory_valid
        self.memory = torch.where(update[:, None], self.pending_memory, self.memory)
        self.memory_age = torch.where(update, 0.0, self.memory_age)
        self.seen |= update
        bins, estimate, valid = self._vlm_result()
        self.pending_bins = torch.where(fresh[:, None], bins, self.pending_bins)
        self.pending_memory = torch.where(fresh[:, None], estimate, self.pending_memory)
        self.pending_memory_valid = torch.where(fresh, valid, self.pending_memory_valid)
        return self._task_features(self.prior_bins, self.memory, self.seen, self.memory_age, self.est_pose)

    def _task_features(
        self, bins: torch.Tensor, memory: torch.Tensor, seen: torch.Tensor, age: torch.Tensor, pose: torch.Tensor
    ) -> torch.Tensor:
        cos, sin = pose[:, 2].cos(), pose[:, 2].sin()
        delta = memory - pose[:, :2]
        body = torch.stack((cos * delta[:, 0] + sin * delta[:, 1], -sin * delta[:, 0] + cos * delta[:, 1]), dim=1)
        heading = torch.atan2(body[:, 1], body[:, 0])
        distance = torch.linalg.norm(body, dim=1, keepdim=True)
        s = seen[:, None].float()
        never = torch.tensor([1.0, 0.0], device=self.device)
        return torch.cat(
            (
                bins,
                bins.max(dim=1, keepdim=True).values,
                s * body / GOAL_OBS_SCALE,
                s * distance / GOAL_OBS_SCALE,
                torch.where(seen[:, None], torch.stack((heading.cos(), heading.sin()), dim=1), never),
                s,
                (age / PRIOR_MEMORY_MAX_AGE)[:, None],
            ),
            dim=1,
        )

    def _critic_task_obs(self, pose: torch.Tensor) -> torch.Tensor:
        gap = self._person_distance(self._robot_center()) - ROBOT_RADIUS
        return torch.cat(
            (
                self._goal_features(pose),
                (gap / GOAL_OBS_SCALE)[:, None],
                torch.stack((self.person_yaw.cos(), self.person_yaw.sin()), dim=1),
                self._task_features(self.prior_bins, self.memory, self.seen, self.memory_age, self.est_pose),
                self.decoy_on.float(),
            ),
            dim=1,
        )
