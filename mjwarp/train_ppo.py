import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from policy import CartPoleActorCritic
from warp_env import MarsWarpEnv


@dataclass(frozen=True)
class PPOConfig:
    nworld: int = 512
    rollout_steps: int = 128
    iterations: int = 500
    update_epochs: int = 4
    minibatch_size: int = 4096
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_grad_norm: float = 0.5
    seed: int = 0
    # Random pushes on the pole during training; push_max_n = 0 disables them. The peak force
    # ramps from push_start_n to push_max_n over the first push_ramp_fraction of the iterations.
    push_prob: float = 0.02
    push_start_n: float = 0.1
    push_max_n: float = 0.6
    push_ramp_fraction: float = 0.5
    # Episodes start with the pole up to this far off vertical, ramped from tilt_start_deg over the first
    # tilt_ramp_fraction of the iterations. A world counts as fallen past fall_tilt_deg, which must exceed
    # the largest starting tilt or those episodes would end the moment they begin.
    tilt_start_deg: float = 3.0
    tilt_max_deg: float = 30.0
    tilt_ramp_fraction: float = 0.6
    fall_tilt_deg: float = 45.0


@dataclass
class Rollout:
    observations: torch.Tensor
    raw_actions: torch.Tensor
    old_log_probs: torch.Tensor
    old_values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    mean_reward: float
    done_rate: float


def collect_rollout(
    env: MarsWarpEnv,
    policy: CartPoleActorCritic,
    observation: torch.Tensor,
    config: PPOConfig,
) -> tuple[Rollout, torch.Tensor]:
    device = observation.device
    observations = []
    raw_actions = []
    log_probs = []
    values = []
    rewards = []
    dones = []

    for _ in range(config.rollout_steps):
        with torch.no_grad():
            action, raw_action, log_prob, value = policy.act(observation)
        next_observation, reward, done = env.pole_step(action.cpu().numpy())
        observations.append(observation)
        raw_actions.append(raw_action)
        log_probs.append(log_prob)
        values.append(value)
        rewards.append(torch.as_tensor(reward, device=device))
        dones.append(torch.as_tensor(done, device=device))
        observation = torch.as_tensor(
            next_observation, dtype=torch.float32, device=device
        )

    with torch.no_grad():
        next_value = policy.value(observation)

    reward_tensor = torch.stack(rewards)
    done_tensor = torch.stack(dones)
    value_tensor = torch.stack(values)
    advantages = torch.empty_like(reward_tensor)
    gae = torch.zeros(config.nworld, device=device)

    for step in reversed(range(config.rollout_steps)):
        not_done = (~done_tensor[step]).float()
        delta = (
            reward_tensor[step]
            + config.gamma * next_value * not_done
            - value_tensor[step]
        )
        gae = delta + config.gamma * config.gae_lambda * not_done * gae
        advantages[step] = gae
        next_value = value_tensor[step]

    rollout = Rollout(
        observations=torch.stack(observations).flatten(0, 1),
        raw_actions=torch.stack(raw_actions).flatten(0, 1),
        old_log_probs=torch.stack(log_probs).flatten(),
        old_values=value_tensor.flatten(),
        returns=(advantages + value_tensor).flatten(),
        advantages=advantages.flatten(),
        mean_reward=reward_tensor.mean().item(),
        done_rate=done_tensor.float().mean().item(),
    )
    return rollout, observation


def update_policy(
    policy: CartPoleActorCritic,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    config: PPOConfig,
) -> tuple[float, float]:
    advantages = (rollout.advantages - rollout.advantages.mean()) / (
        rollout.advantages.std() + 1e-8
    )
    sample_count = rollout.observations.shape[0]
    policy_losses = []
    value_losses = []

    for _ in range(config.update_epochs):
        for indices in torch.randperm(
            sample_count, device=rollout.observations.device
        ).split(config.minibatch_size):
            log_prob, entropy, value = policy.evaluate(
                rollout.observations[indices], rollout.raw_actions[indices]
            )
            ratio = (log_prob - rollout.old_log_probs[indices]).exp()
            unclipped = ratio * advantages[indices]
            clipped = ratio.clamp(1.0 - config.clip_ratio, 1.0 + config.clip_ratio)
            policy_loss = -torch.minimum(
                unclipped, clipped * advantages[indices]
            ).mean()

            value_loss = nn.functional.mse_loss(value, rollout.returns[indices])
            loss = (
                policy_loss
                + config.value_coefficient * value_loss
                - config.entropy_coefficient * entropy.mean()
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
            optimizer.step()
            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())

    return float(np.mean(policy_losses)), float(np.mean(value_losses))


def train(config: PPOConfig, checkpoint: Path, init_from: Path | None = None) -> None:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = MarsWarpEnv(nworld=config.nworld, pole=True, seed=config.seed)
    policy = CartPoleActorCritic().to(device)
    if init_from is not None:
        policy.load_state_dict(torch.load(init_from, map_location=device, weights_only=False)["policy"])
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    observation = torch.as_tensor(env.pole_observation(), dtype=torch.float32, device=device)
    env.disturbance_prob = config.push_prob
    env.fall_tilt = np.radians(max(config.fall_tilt_deg, config.tilt_max_deg + 10.0))

    for iteration in range(1, config.iterations + 1):
        ramp = min(1.0, iteration / max(1.0, config.push_ramp_fraction * config.iterations))
        tilt_ramp = min(1.0, iteration / max(1.0, config.tilt_ramp_fraction * config.iterations))
        env.reset_tilt = np.radians(config.tilt_start_deg + (config.tilt_max_deg - config.tilt_start_deg) * tilt_ramp)
        env.disturbance_max_n = config.push_start_n + (config.push_max_n - config.push_start_n) * ramp
        rollout, observation = collect_rollout(env, policy, observation, config)
        policy_loss, value_loss = update_policy(policy, optimizer, rollout, config)
        print(
            f"{iteration:04d} reward={rollout.mean_reward:.3f} "
            f"falls={rollout.done_rate:.4f} push_max={env.disturbance_max_n:.2f} "
            f"tilt_max={np.degrees(env.reset_tilt):.1f} "
            f"policy_loss={policy_loss:.4f} value_loss={value_loss:.4f}"
        )
        if iteration % 25 == 0:
            save_checkpoint(checkpoint, policy, optimizer, iteration, config)

    save_checkpoint(checkpoint, policy, optimizer, config.iterations, config)


def save_checkpoint(
    path: Path,
    policy: CartPoleActorCritic,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    config: PPOConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "policy": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "iteration": iteration,
            "config": asdict(config),  # a plain dict: a pickled dataclass only loads where __main__ has the class
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the MARS cartpole policy with PPO."
    )
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--nworld", type=int, default=512)
    parser.add_argument(
        "--push-max-n",
        type=float,
        default=PPOConfig.push_max_n,
        help="peak random push force (N) on the pole during training; 0 disables pushes",
    )
    parser.add_argument(
        "--tilt-max-deg",
        type=float,
        default=PPOConfig.tilt_max_deg,
        help="largest starting tilt (degrees) of the pole, ramped up over training",
    )
    parser.add_argument(
        "--init-from", type=Path, default=None, help="start from this checkpoint's policy weights (fine-tune)"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/cartpole_ppo.pt")
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        PPOConfig(
            iterations=args.iterations,
            nworld=args.nworld,
            push_max_n=args.push_max_n,
            push_start_n=min(PPOConfig.push_start_n, args.push_max_n),
            tilt_max_deg=args.tilt_max_deg,
            tilt_start_deg=min(PPOConfig.tilt_start_deg, args.tilt_max_deg),
        ),
        checkpoint=args.checkpoint,
        init_from=args.init_from,
    )
