import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

# put_model/make_data/step all run on Warp's current *global* device, not a per-call
# argument -- so this has to run once, before any MarsWarpEnv exists, not inside __init__.
if not wp.is_cuda_available():
    print("No CUDA-capable GPU found -- falling back to Warp's CPU backend (correct, much slower).")
    wp.set_device("cpu")

import pole as pole_lib
from robot_env import ARM_JOINTS, CAMERA_GEOM_GROUPS, HEAD_CAMERA, LIDAR_RAYS, WRIST_CAMERA, build_model
from mars_sim_driver import world  # noqa: I001 -- needs robot_env's sys.path setup first


CAMERAS = (HEAD_CAMERA, WRIST_CAMERA)
# get_depth normalises depth by this and clamps to [0, 1]; a miss renders as 0.
DEPTH_SCALE_M = 10.0


NJMAX = 256
# A random training disturbance lasts this many control steps (10 ms each), inclusive.
DISTURBANCE_STEPS = (5, 15)


class MarsWarpEnv:
    """`nworld` MARS robots simulated in parallel on the GPU. Commands take a scalar (all
    worlds) or one value per world; each `step()` advances one control period.

    `pole=True` mounts an unactuated pole on the robot that the base drive is meant to
    balance; see `pole_step()`. `seed` makes its random starting tilts reproducible. Without
    `pole` it is the plain loader/controller."""
    def __init__(
        self,
        nworld: int = 1,
        control_hz: float = 50.0,
        cameras: bool = False,
        mj_model: mujoco.MjModel | None = None,
        nconmax: int | None = None,
        njmax: int | None = None,
        batch_sizes: dict[str, int] | None = None,
        pole: bool = False,
        seed: int | None = None,
        history: int = pole_lib.HISTORY,
    ) -> None:
        self.pole = pole
        self.mj_model = mj_model if mj_model is not None else build_model(pole=pole)
        # batch_sizes: model fields with one copy per world (domain randomization), see mjw.put_model.
        self.model = mjw.put_model(self.mj_model, batch_sizes)
        # njmax is the per-world constraint buffer; pole contact needs at least NJMAX (256).
        effective_njmax = njmax if njmax is not None else (NJMAX if pole else None)
        self.data = mjw.make_data(self.mj_model, nworld=nworld, nconmax=nconmax, njmax=effective_njmax)
        self.nworld = nworld
        self.control_period = 1.0 / control_hz
        self.substeps = round(self.control_period / self.mj_model.opt.timestep)

        self.ctrl = np.zeros((nworld, self.mj_model.nu), dtype=np.float32)
        self._arm_ids = [self.mj_model.actuator(
            name).id for name in ARM_JOINTS]
        self._head_id = self.mj_model.actuator("joint_head").id
        self._forward_id = self.mj_model.actuator("base_forward").id
        self._yaw_id = self.mj_model.actuator("base_yaw").id
        first_beam = self.mj_model.sensor("lidar_0").adr[0]
        self.lidar_slice = slice(first_beam, first_beam + LIDAR_RAYS)

        if pole:
            self._rng = np.random.default_rng(seed)
            self._pole_qpos, self._pole_dof = pole_lib.joint_addrs(
                self.mj_model, "robot_pole")
            self._pole_graphs: dict[bool, wp.Graph] = {}
            self._pole_body = self.mj_model.body(pole_lib.ROBOT_POLE_BODY).id
            # Horizontal force (N, base frame) on the pole's centre, for a human to disturb it with.
            self._push = np.zeros((nworld, 2), dtype=np.float32)
            self._push_applied = False
            # Random pushes for training robustness, on top of the human's. Off unless
            # `disturbance_max_n` > 0: each step a world starts one with chance `disturbance_prob`,
            # a random direction, a force up to `disturbance_max_n`, and a random duration.
            self.fall_tilt = pole_lib._POLE_DONE  # rad from vertical past which a world counts as fallen
            self.reset_tilt = pole_lib._RESET_TILT  # rad: the largest random tilt a pole starts an episode at
            self.disturbance_max_n = 0.0
            self.disturbance_prob = 0.0
            self._disturbance = np.zeros((nworld, 2), dtype=np.float32)
            self._disturbance_steps = np.zeros(nworld, dtype=np.int32)
            self._history = np.zeros(
                (nworld, history, pole_lib.OBS_DIM), dtype=np.float32)
            self._prev_action = np.zeros(
                (nworld, pole_lib.ACTION_DIM), dtype=np.float32)

        self._step_graph: wp.Graph | None = None
        self._snapshot = mujoco.MjData(self.mj_model)
        self._render_context: mjw.RenderContext | None = None
        self._images: dict[str, tuple[wp.array, wp.array]] = {}
        if cameras:
            self._init_cameras()
        self.reset()

    def _init_cameras(self) -> None:
        self._render_context = mjw.create_render_context(
            self.mj_model, self.nworld, render_rgb=True, render_depth=True, enabled_geom_groups=CAMERA_GEOM_GROUPS
        )
        for name in CAMERAS:
            width, height = self.mj_model.cam_resolution[self.mj_model.camera(
                name).id]
            self._images[name] = (
                wp.zeros((self.nworld, height, width), dtype=wp.vec3),
                wp.zeros((self.nworld, height, width), dtype=float),
            )

    def reset(self) -> None:
        home = self.mj_model.key("home")
        mjw.reset_data_keyframe(self.model, self.data, home.id)
        self.ctrl[:] = home.ctrl
        if self.pole:
            qpos = self.data.qpos.numpy()
            pole_lib.tilt_pole(qpos, self._pole_qpos, self._rng,
                               np.ones(self.nworld, dtype=bool), self.reset_tilt)
            self.data.qpos.assign(qpos)
        mjw.forward(self.model, self.data)
        if self.pole:
            self._history[:] = self._observe()[:, None]
            self._prev_action[:] = 0.0
            self._disturbance[:] = 0.0
            self._disturbance_steps[:] = 0

    def _observe(self) -> np.ndarray:
        return pole_lib.observe(self.data.qpos.numpy(), self.data.qvel.numpy(), self._pole_qpos, self._pole_dof)

    def pole_observation(self) -> np.ndarray:
        """(nworld, history * pole.OBS_DIM): the last `history` observations, oldest first. Each is
        the pole axis x/y and angular velocity in the base frame. Right after a reset the
        history is the starting observation repeated."""
        self._require_pole()
        # a copy: callers may wrap it without copying
        return self._history.reshape(self.nworld, -1).copy()

    def pole_step(
        self, action: np.ndarray, sensors: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Hold one normalized (forward, turn) command, shape (nworld, pole.ACTION_DIM), for
        10 ms. Returns obs, reward, and which worlds fell; those worlds are reset in place.
        `sensors` evaluates the sensors on the last substep (odometry, lidar) for ROS use;
        training leaves it off."""
        self._require_pole()
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if action.shape != (self.nworld, pole_lib.ACTION_DIM):
            raise ValueError(
                f"action must have shape ({self.nworld}, {pole_lib.ACTION_DIM}), got {action.shape}")
        self.drive(action[:, 0] * world.MAX_BASE_LINEAR_SPEED,
                   action[:, 1] * world.MAX_BASE_ANGULAR_SPEED)
        self.data.ctrl.assign(self.ctrl)
        self._update_disturbances()
        self._apply_push()
        if sensors not in self._pole_graphs:
            self._pole_graphs[sensors] = self._capture_pole_step(sensors)
        wp.capture_launch(self._pole_graphs[sensors])

        qpos, qvel = self.data.qpos.numpy(), self.data.qvel.numpy()
        obs = pole_lib.observe(qpos, qvel, self._pole_qpos, self._pole_dof)
        # reward, done = pole_lib.score(obs, action)
        action_change = action - self._prev_action
        self._prev_action = action
        reward, done = pole_lib.score(obs, action, action_change, self.fall_tilt)
        self._history[:, :-1] = self._history[:, 1:]
        self._history[:, -1] = obs
        if np.any(done):
            qpos[done] = self.mj_model.key("home").qpos
            pole_lib.tilt_pole(qpos, self._pole_qpos, self._rng, done, self.reset_tilt)
            qvel[done] = 0.0
            self.data.qpos.assign(qpos)
            self.data.qvel.assign(qvel)
            # A fallen world's history belongs to the old episode: restart it from the new pole.
            self._history[done] = pole_lib.observe(
                qpos, qvel, self._pole_qpos, self._pole_dof)[done][:, None]
            self._prev_action[done] = 0.0
            self._disturbance[done] = 0.0
            self._disturbance_steps[done] = 0
        return self.pole_observation(), reward, done

    def push(self, forward: float | np.ndarray, left: float | np.ndarray) -> None:
        """Hold a horizontal force (N) on the pole, in the base's frame, until the next call;
        (0, 0) releases it. The policy isn't told: it only sees the pole move."""
        self._require_pole()
        self._push[:, 0] = forward
        self._push[:, 1] = left

    def kick_pole(self, tilt: float, forward: float, left: float) -> None:
        """Swing every world's pole to `tilt` rad from vertical, toward (forward, left) in the
        base's frame, and stop its rotation. The policy isn't told: it only sees the pole move."""
        self._require_pole()
        # the ball joint's quaternion is relative to the base, so this is in the base's frame
        phi = np.arctan2(forward, -left)
        half = 0.5 * tilt
        qpos, qvel = self.data.qpos.numpy(), self.data.qvel.numpy()
        qpos[:, self._pole_qpos: self._pole_qpos + 4] = (
            np.cos(half), np.sin(half) * np.cos(phi), np.sin(half) * np.sin(phi), 0.0)
        qvel[:, self._pole_dof: self._pole_dof + 3] = 0.0
        self.data.qpos.assign(qpos)
        self.data.qvel.assign(qvel)

    def _update_disturbances(self) -> None:
        if self.disturbance_max_n <= 0.0 and not self._disturbance_steps.any():
            return
        self._disturbance_steps = np.maximum(self._disturbance_steps - 1, 0)
        self._disturbance[self._disturbance_steps == 0] = 0.0
        if self.disturbance_max_n <= 0.0:
            return
        start = (self._disturbance_steps == 0) & (self._rng.random(self.nworld) < self.disturbance_prob)
        count = int(start.sum())
        if count == 0:
            return
        angle = self._rng.uniform(0.0, 2.0 * np.pi, size=count)
        force = self._rng.uniform(0.0, self.disturbance_max_n, size=count)
        self._disturbance[start] = np.stack((force * np.cos(angle), force * np.sin(angle)), axis=1)
        self._disturbance_steps[start] = self._rng.integers(DISTURBANCE_STEPS[0], DISTURBANCE_STEPS[1] + 1, size=count)

    def _apply_push(self) -> None:
        push = self._push + self._disturbance
        pushing = bool(np.any(push))
        if not pushing and not self._push_applied:
            return  # the common (training) case costs nothing
        yaw = self.data.qpos.numpy()[:, 2]
        cos, sin = np.cos(yaw), np.sin(yaw)
        xfrc = np.zeros((self.nworld, self.mj_model.nbody, 6), dtype=np.float32)
        xfrc[:, self._pole_body, 0] = cos * push[:, 0] - sin * push[:, 1]
        xfrc[:, self._pole_body, 1] = sin * push[:, 0] + cos * push[:, 1]
        # xfrc_applied acts at the pole's centre, where a horizontal force barely tilts it (the
        # pivot absorbs it and the base is dragged along). Moving the force to the tip adds the
        # torque (tip offset x force) about the centre, so the push visibly swings the top.
        axis = self.data.xmat.numpy()[:, self._pole_body, :, 2]
        xfrc[:, self._pole_body, 3:] = np.cross(0.5 * pole_lib.POLE_LENGTH * axis, xfrc[:, self._pole_body, :3])
        self.data.xfrc_applied.assign(xfrc)
        self._push_applied = pushing

    def _capture_pole_step(self, sensors: bool) -> wp.Graph:
        """One 10 ms command as a CUDA graph; launching kernels one by one from Python costs
        ~30x more than the physics itself. The pole observation reads joint state, so the
        lidar and other sensors are skipped, except on the last substep when `sensors`."""
        sensors_on = self.model.opt.disableflags
        with wp.ScopedCapture() as capture:
            self.model.opt.disableflags = sensors_on | mjw.DisableBit.SENSOR
            for substep in range(pole_lib.N_SUBSTEPS):
                if sensors and substep == pole_lib.N_SUBSTEPS - 1:
                    self.model.opt.disableflags = sensors_on
                mjw.step(self.model, self.data)
            self.model.opt.disableflags = sensors_on
        return capture.graph

    def _require_pole(self) -> None:
        if not self.pole:
            raise RuntimeError("MarsWarpEnv was created with pole=False")

    def drive(self, forward: float | np.ndarray, turn: float | np.ndarray) -> None:
        """Base velocity in m/s and rad/s, like /cmd_vel."""
        self.ctrl[:, self._forward_id] = forward
        self.ctrl[:, self._yaw_id] = turn

    def set_arm(self, angles: np.ndarray) -> None:
        """Joint targets (rad) for joint1..joint6, shape (6,) or (nworld, 6)."""
        self.ctrl[:, self._arm_ids] = angles

    def set_head(self, angle: float | np.ndarray) -> None:
        self.ctrl[:, self._head_id] = angle

    def step(self) -> None:
        self.data.ctrl.assign(self.ctrl)
        self.step_physics()

    def step_physics(self) -> None:
        """One control period with whatever `data.ctrl` already holds, for callers that write
        it on the GPU instead of through `self.ctrl`."""
        if self._step_graph is None:
            self._step_graph = self._capture_control_step()
        wp.capture_launch(self._step_graph)

    def _capture_control_step(self) -> wp.Graph:
        """Records one control period as a CUDA graph, removing per-kernel launch overhead.
        The lidar's rays cost several times the physics, so sensors run only on the last
        substep. The flag is read while recording, so the graph keeps both settings."""
        sensors_on = self.model.opt.disableflags
        with wp.ScopedCapture() as capture:
            self.model.opt.disableflags = sensors_on | mjw.DisableBit.SENSOR
            for _ in range(self.substeps - 1):
                mjw.step(self.model, self.data)
            self.model.opt.disableflags = sensors_on
            mjw.step(self.model, self.data)
        return capture.graph

    def snapshot(self, world_id: int = 0) -> mujoco.MjData:
        """Copy one world to the host, for MuJoCo's named accessors and the viewer. The
        returned MjData is reused by the next call."""
        mjw.get_data_into(self._snapshot, self.mj_model, self.data, world_id)
        return self._snapshot

    def render(self) -> None:
        if self._render_context is None:
            raise RuntimeError("MarsWarpEnv was created with cameras=False")
        mjw.render(self.model, self.data, self._render_context)
        for name, (rgb, depth) in self._images.items():
            camera_id = self.mj_model.camera(name).id
            mjw.get_rgb(self._render_context, camera_id, rgb)
            mjw.get_depth(self._render_context,
                          camera_id, DEPTH_SCALE_M, depth)

    def rgb(self, camera: str) -> np.ndarray:
        """uint8 images from the last `render()`, shape (nworld, height, width, 3)."""
        return (self._images[camera][0].numpy() * 255).astype(np.uint8)

    def depth(self, camera: str) -> np.ndarray:
        """Depth along the optical axis (m) from the last `render()`; NaN where nothing
        was hit within DEPTH_SCALE_M."""
        depth = self._images[camera][1].numpy()
        return np.where((depth > 0) & (depth < 1), depth * DEPTH_SCALE_M, np.nan)
