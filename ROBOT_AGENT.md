# ICARUS distress detection: guide for a coding agent on the robot

For an agent running on the MARS robot (Jetson Orin Nano 8 GB, ROS 2 Humble, Zenoh), working in
this repo (`~/icarus`, branch `vision-rl-distress`). Read `AGENTS.md` first for the build and
environment rules. Training happens on TACC, not here.

## Rules
- Give the user the exact commands and let them run anything that moves the robot, plays sound or
  starts nodes. Don't start nodes yourself without their OK.
- The Jetson has about 1 GiB free RAM: don't install packages or start extra nodes unless asked.
  Prefer adding to an existing node.
- `~/innate-os` is read-only. Put ICARUS code in this repo.
- Don't keep test data on the Jetson: stream results back to the user (they keep them on TACC).
- Build: `scripts/build.sh`, then `source ~/icarus_ws/install/setup.zsh`.

## What exists
| Piece | Where | State |
|---|---|---|
| Approach 1: detector | `icarus/distress_node.py`, `icarus/distress/prior.py`, `launch/distress.launch.py` | OWL-ViT "person lying on the floor" scores plus a fitted prior (`mjwarp/prior_model.json`), head tilted 15°. Publishes detections. |
| Approach 2: RL policy (sim) | `mjwarp/vision_env.py` | Trained on TACC (GRU policy). Robot runner **not written yet**. |
| Nav RL runner (reference) | `icarus/rl_nav_node.py`, `launch/rl_nav.launch.py` | Lidar binning, odometry, `cmd_vel` publishing to copy from. |

## Approach 2: contract the robot runner must match (from `mjwarp/vision_env.py`)
- Control at 10 Hz; actions are 2 numbers in [-1, 1]: forward and turn, scaled by the nav env's
  max speeds (`nav_env.deploy_spec()`).
- Camera: head at 15°. Grayscale, resized 768×768 bicubic, CLIP mean/std, OWL-ViT (fp16). The
  6 prompts, in order: see `PROMPTS` in `vision_env.py`.
- Encode a new frame every 5 control steps. The policy sees features about 3 steps late; pass
  `vision_age` like the sim does.
- Vision features (367 numbers): for each of 24 image columns, the max logit per prompt (6), PCA
  (8 dims, from `vision_pca.npz`) of the most person-like patch, and that patch's row; then the
  global prompt maxima (6) and `vision_age`. Copy `FrozenEncoder.features()` exactly.
- Actor input (415): binned noisy lidar + vision features + measured velocity / max speed + action
  history. The order is in `nav_env.MarsNavEnv._compute_obs`. Keep the GRU hidden state between
  steps, and reset it on start.
- **Stop = found someone:** the policy stops by commanding |forward| and |turn| < 0.1. When that
  lasts 1 s (10 steps) the runner should halt the base and raise the alarm (below). The sim rewards
  this only next to a lying person, facing them.

## Still to build
1. **Export** (on TACC): `mjwarp/play.py --export` handles MLP nav policies only. It needs a
   vision task path that exports the GRU actor plus normalizer with hidden state as input and
   output, with `vision_pca.npz`, `vision_spec.json` and `policy_io.json`.
2. **`icarus/vision_rl_node.py`** + `launch/vision_rl.launch.py` + a `setup.py` entry point:
   - reuse the OWL-ViT loading from `distress_node.py`;
   - reuse the lidar and odometry handling from `rl_nav_node.py`;
   - implement the contract above.
3. **Alarm:** on stop held for 1 s, halt and play a loud repeating tone until reset (a service or
   topic), with a `alarm_enabled` parameter. First check how innate-os plays audio (read-only
   look at `~/innate-os`). Otherwise use `aplay` with a generated WAV.
4. Check that OWL-ViT runs at 2 Hz or better on the Orin Nano. Measure it and report back; ask the
   user before running.

## Approach 1 commands (for reference)
```
ros2 launch icarus distress.launch.py        # ask the user first
```
