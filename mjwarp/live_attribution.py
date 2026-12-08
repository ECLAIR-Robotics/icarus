"""Live matplotlib window showing what the policy's inputs are doing while it balances the pole.

Left, a signed bar per (action, input channel) from attribution.py; right, the pole's tilt and
the two actions over the last few seconds.

By default it listens for the packets ros_bridge.py sends while it runs the policy (run.sh -p), so
the window follows the run you are watching in Foxglove. Run it on the host: the dev container
has no display.

    .venv/bin/python live_attribution.py [--port 9871]

With --simulate it runs its own pole sim instead, with no ROS or Foxglove involved.
"""

import argparse
import collections
import json
import socket
import time

import matplotlib.pyplot as plt
import numpy as np

from attribution import ACTIONS, CHANNELS

STEP_S = 0.01  # one policy command, for --simulate
WINDOW_S = 6.0
SMOOTHING = 0.3
COLORS = ("tab:blue", "tab:pink")
UDP_PORT = 9871


def load_policy(path: str):
    import __main__
    import torch

    from pole import OBS_DIM
    from policy import CartPoleActorCritic
    from train_ppo import PPOConfig

    # Old checkpoints pickled PPOConfig as __main__.PPOConfig.
    if not hasattr(__main__, "PPOConfig"):
        __main__.PPOConfig = PPOConfig
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    history = checkpoint["policy"]["actor.0.weight"].shape[1] // OBS_DIM
    policy = CartPoleActorCritic(history=history)
    policy.load_state_dict(checkpoint["policy"])
    return policy.eval(), history


def simulated_samples(checkpoint: str, steps_per_frame: int):
    """Yields lists of (time, attribution, tilt_deg, action), one list per redraw."""
    import torch

    from attribution import contributions
    from pole import OBS_DIM, tilt_radians
    from warp_env import MarsWarpEnv

    policy, history = load_policy(checkpoint)
    env = MarsWarpEnv(pole=True, history=history)
    obs = env.pole_observation()
    sim_time = 0.0
    while True:
        samples = []
        for _ in range(steps_per_frame):
            with torch.no_grad():
                action = policy(torch.as_tensor(obs, dtype=torch.float32)).numpy()
            obs, _, _ = env.pole_step(action)
            sim_time += STEP_S
            tilt = float(np.degrees(tilt_radians(obs[:, -OBS_DIM:])[0]))
            samples.append((sim_time, None, tilt, action[0]))
        t, _, tilt, action = samples[-1]
        samples[-1] = (t, contributions(policy, obs[0]), tilt, action)
        yield samples


def received_samples(port: int):
    """Yields lists of (time, attribution, tilt_deg, action): whatever has arrived since the last redraw."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    sock.setblocking(False)
    print(f"Waiting for ros_bridge.py packets on UDP port {port} (run `mjwarp/run.sh -p` in the container)...")
    while True:
        samples = []
        while True:
            try:
                data, _ = sock.recvfrom(65536)
            except BlockingIOError:
                break
            packet = json.loads(data)
            samples.append((packet["t"], np.array(packet["attribution"]), packet["tilt_deg"], packet["action"]))
        yield samples
        time.sleep(0.02)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=UDP_PORT, help="UDP port ros_bridge.py sends to")
    parser.add_argument("--simulate", action="store_true", help="run a pole sim here instead of listening")
    parser.add_argument("--checkpoint", default="checkpoints/cartpole_ppo.pt", help="for --simulate")
    parser.add_argument("--steps-per-frame", type=int, default=3, help="for --simulate: 10 ms steps per redraw")
    parser.add_argument("--frames", type=int, help="stop after N redraws and save live_attribution.png (smoke test)")
    args = parser.parse_args()

    source = simulated_samples(args.checkpoint, args.steps_per_frame) if args.simulate else received_samples(args.port)

    fig, (bar_ax, line_ax) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(CHANNELS))
    width = 0.38
    bars = [
        bar_ax.bar(x + (i - 0.5) * width, np.zeros(len(CHANNELS)), width, color=COLORS[i], label=f"-> {name}")
        for i, name in enumerate(ACTIONS)
    ]
    bar_ax.axhline(0, color="gray", lw=0.8)
    bar_ax.set_xticks(x, CHANNELS, rotation=25, ha="right")
    bar_ax.set_ylabel("contribution to action (gradient x input)")
    bar_ax.set_title("What each input is pushing")
    bar_ax.legend(loc="upper right")

    times = collections.deque()
    tilts = collections.deque()
    actions = [collections.deque() for _ in ACTIONS]
    (tilt_line,) = line_ax.plot([], [], color="tab:orange", label="pole tilt (deg)")
    action_lines = [line_ax.plot([], [], color=COLORS[i], label=f"action: {name}")[0] for i, name in enumerate(ACTIONS)]
    line_ax.set_xlabel("time (s)")
    line_ax.set_title("Pole and policy output")
    line_ax.legend(loc="upper right")
    fig.tight_layout()
    plt.show(block=False)

    smoothed = np.zeros((len(ACTIONS), len(CHANNELS)))
    frame = 0
    start = None
    for samples in source:
        if not plt.fignum_exists(fig.number):
            return
        if args.frames is not None and frame >= args.frames:
            fig.savefig("live_attribution.png", dpi=100)
            return
        frame += 1

        for t, attribution, tilt, action in samples:
            start = t if start is None else start
            times.append(t - start)
            tilts.append(tilt)
            for series, value in zip(actions, action):
                series.append(value)
            if attribution is not None:
                smoothed += SMOOTHING * (attribution - smoothed)
        if times:
            while times[0] < times[-1] - WINDOW_S:
                times.popleft()
                tilts.popleft()
                for series in actions:
                    series.popleft()

            limit = max(0.1, float(np.abs(smoothed).max()) * 1.15)
            bar_ax.set_ylim(-limit, limit)
            for container, values in zip(bars, smoothed):
                for rect, value in zip(container, values):
                    rect.set_height(value)

            tilt_line.set_data(times, tilts)
            for line, series in zip(action_lines, actions):
                line.set_data(times, series)
            line_ax.set_xlim(times[-1] - WINDOW_S, times[-1])
            peak = max(1.0, max(tilts))
            line_ax.set_ylim(-peak * 1.1, peak * 1.1)
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        plt.pause(0.001)


if __name__ == "__main__":
    main()
