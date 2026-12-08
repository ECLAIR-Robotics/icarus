"""The balancing pole: an unactuated rod on a ball joint above the robot's head, plus the
numpy helpers for observing and scoring it. Upright is the unstable equilibrium; the base
drive (see MarsWarpEnv.drive) is what's meant to keep it there. policy.py is the learned
controller's network; it consumes OBS_DIM observations and emits ACTION_DIM actions."""

import mujoco
import numpy as np

POLE_BODY = "pole"
ROBOT_POLE_BODY = f"robot_{POLE_BODY}"  # the name once attached to the robot (prefix="robot_")
# Above the head (head origin is z=0.26). The capsule runs POLE_LENGTH up from the pivot.
POLE_PIVOT_Z = 0.32
POLE_LENGTH = 0.7
POLE_RADIUS = 0.015

_RESET_TILT = 0.05
# 5 steps of the 2 ms integrator: one 10 ms drive command.
N_SUBSTEPS = 5
# Pole past this angle from vertical has fallen.
_POLE_DONE = 0.5

_LEAN_PENALTY = 0.8
_LEAN_SCALE = 0.12

_YAW_PENALTY = 0.5
_SPEED_PENALTY = 0.3
_ACTION_CHANGE_PENALTY = 0.05

BASE_YAW_SCALE = 6.0
BASE_SPEED_SCALE = 2.0

# obs: pole axis x, y in the base frame (0 when upright), then its angular velocity x, y, z. The z (spin)
# can't change the lean, but removing it made trained policies spin the base: it is not redundant.
OBS_DIM = 7
# The policy sees the last HISTORY observations (oldest first, flattened). Differences between
# frames give the pole's angular acceleration and show how the base's recent commands have
# been acting on it, which no single frame can.
HISTORY = 4
STACKED_OBS_DIM = OBS_DIM * HISTORY
# action: normalized (forward, turn), scaled to the base's speed limits by MarsWarpEnv
ACTION_DIM = 2


def add_pole(robot_spec: mujoco.MjSpec) -> None:
    pole = robot_spec.body("base_link").add_body(
        name=POLE_BODY, pos=[0.0, 0.0, POLE_PIVOT_Z])
    joint = pole.add_joint()
    joint.name = POLE_BODY
    joint.type = mujoco.mjtJoint.mjJNT_BALL
    joint.damping[:] = [0.01, 0.01, 0.01]
    geom = pole.add_geom()
    geom.name = POLE_BODY
    geom.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    geom.fromto[:] = [0.0, 0.0, 0.0, 0.0, 0.0, POLE_LENGTH]
    geom.size[0] = POLE_RADIUS
    geom.mass = 0.15
    geom.rgba[:] = [0.95, 0.45, 0.1, 1.0]
    geom.contype = 0
    geom.conaffinity = 0


def hide_pole_from_cameras(model: mujoco.MjModel, hidden_group: int) -> None:
    model.geom_group[model.geom("robot_pole").id] = hidden_group


def joint_addrs(model: mujoco.MjModel, name: str) -> tuple[int, int]:
    """(qpos address, dof address) of a joint."""
    joint = model.joint(name)
    return int(joint.qposadr[0]), int(joint.dofadr[0])


def tilt_pole(
    qpos: np.ndarray, qadr: int, rng: np.random.Generator, mask: np.ndarray, max_tilt: float = _RESET_TILT
) -> None:
    """Start the masked worlds' poles a random angle (up to `max_tilt` rad) off vertical, in place."""
    idx = np.flatnonzero(mask)
    tilt = rng.uniform(0.0, max_tilt, size=idx.size)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=idx.size)
    half = 0.5 * tilt
    qpos[idx, qadr] = np.cos(half)
    qpos[idx, qadr + 1] = np.sin(half) * np.cos(phi)
    qpos[idx, qadr + 2] = np.sin(half) * np.sin(phi)
    qpos[idx, qadr + 3] = 0.0


def pole_axis(quat: np.ndarray) -> np.ndarray:
    """Pole +z axis in the base frame. Upright is (0, 0, 1)."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    return np.stack(
        (
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ),
        axis=1,
    )


def tilt_angle(axis: np.ndarray) -> np.ndarray:
    return np.arccos(np.clip(axis[:, 2], -1.0, 1.0))


def rotate(quat: np.ndarray, vec: np.ndarray) -> np.ndarray:
    """Rotate vec by the unit quaternions (w, x, y, z)."""
    w, u = quat[:, :1], quat[:, 1:4]
    t = 2.0 * np.cross(u, vec)
    return vec + w * t + np.cross(u, t)


def observe(qpos: np.ndarray, qvel: np.ndarray, qadr: int, dadr: int) -> np.ndarray:
    quat = qpos[:, qadr: qadr + 4]
    axis = pole_axis(quat)
    # A ball joint's angular velocity is in the pole's own frame; express it in the base frame
    # so it lines up with the axis (and with the base's forward/turn directions).
    omega = rotate(quat, qvel[:, dadr: dadr + 3])
    obs = np.empty((qpos.shape[0], OBS_DIM), dtype=np.float32)
    # lean direction and size: the sign says which way to push
    obs[:, 0:2] = axis[:, 0:2]
    obs[:, 2:5] = omega
    forward, yaw_rate = base_motion(qpos, qvel)
    obs[:, 5] = forward / BASE_SPEED_SCALE
    obs[:, 6] = yaw_rate / BASE_YAW_SCALE

    return obs


def base_motion(qpos: np.ndarray, qvel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yaw = qpos[:, 2]
    return np.cos(yaw) * qvel[:, 0] + np.sin(yaw) * qvel[:, 1], qvel[:, 2]


def tilt_radians(obs: np.ndarray) -> np.ndarray:
    return np.arcsin(np.clip(np.hypot(obs[:, 0], obs[:, 1]), 0.0, 1.0))


def score(
    obs: np.ndarray, action: np.ndarray, action_change, fall_tilt: float = _POLE_DONE
) -> tuple[np.ndarray, np.ndarray]:
    """(reward, done): 1 per step while the pole is up, 0 once it has fallen."""
    tilt = tilt_radians(obs)
    done = tilt > fall_tilt
    reward = (
        1.0
        - _LEAN_PENALTY * (1.0 - np.exp(-tilt / _LEAN_SCALE))
        - _SPEED_PENALTY * obs[:, 5] ** 2
        - _YAW_PENALTY * obs[:, 6] ** 2
        - _ACTION_CHANGE_PENALTY * np.sum(action_change**2, axis=1)
    )
    return np.where(done, np.float32(0.0), reward.astype(np.float32)), done
