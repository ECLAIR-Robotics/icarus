"""PPO (rsl_rl) on MarsNavEnv. One process per GPU; rsl_rl averages gradients across them.

    torchrun --standalone --nproc_per_node=2 train.py --num-envs 4096   # both GPUs
    python train.py --num-envs 4096                                      # one GPU

One-time setup (from mjwarp/; --system-site-packages reuses TACC's python/3.12 module):

    python3 -m venv --system-site-packages .venv && source .venv/bin/activate
    pip install "mujoco>=3.8" mujoco-warp warp-lang rsl-rl-lib tensorboard

Run via `mjwarp/train.sh`, which activates the venv. Logs and checkpoints go to
logs/nav/<timestamp>/ (TensorBoard: `tensorboard --logdir logs/nav`).
"""

import argparse
import os
from datetime import datetime
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from distress_env import DistressEnv
from nav_env import MarsNavEnv
from vision_env import VisionDistressEnv

TASKS = {"nav": MarsNavEnv, "distress": DistressEnv, "vision": VisionDistressEnv}

TRAIN_CFG = {
    "num_steps_per_env": 32,
    "save_interval": 100,
    "obs_groups": {"actor": ["policy"], "critic": ["critic"]},  # critic: clean state + hidden params
    "logger": "tensorboard",
    "algorithm": {
        "class_name": "PPO",
        "learning_rate": 1e-3,
        "schedule": "adaptive",
        "desired_kl": 0.01,
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "clip_param": 0.2,
        "gamma": 0.99,
        "lam": 0.95,
        "value_loss_coef": 1.0,
        "entropy_coef": 0.005,
        "max_grad_norm": 1.0,
    },
    "actor": {
        "class_name": "MLPModel",
        "hidden_dims": [256, 256, 128],
        "activation": "elu",
        "obs_normalization": True,
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8},
    },
    "critic": {
        "class_name": "MLPModel",
        "hidden_dims": [256, 256, 128],
        "activation": "elu",
        "obs_normalization": True,
    },
}


# The vision task's actor is recurrent: it has to remember what it saw (the encoder only sees
# what is in view) and where it has been.
TASK_CFG = {
    "vision": {
        "save_interval": 25,  # ~4 min: jobs on shared queues end abruptly
        "actor": {
            "class_name": "RNNModel",
            "rnn_type": "gru",
            "rnn_hidden_dim": 256,
            "rnn_num_layers": 1,
            "hidden_dims": [256, 128],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.8},
        },
        "critic": {
            "class_name": "RNNModel",
            "rnn_type": "gru",
            "rnn_hidden_dim": 256,
            "rnn_num_layers": 1,
            "hidden_dims": [256, 128],
            "activation": "elu",
            "obs_normalization": True,
        },
    },
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        choices=sorted(TASKS),
        default="nav",
        help="nav: goal reaching; distress: find a person via the VLM prior; vision: from rendered frames via the frozen VLM",
    )
    parser.add_argument("--num-envs", type=int, default=4096, help="worlds per GPU")
    parser.add_argument("--max-iterations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-dir", type=Path, default=None, help="default: logs/<task>")
    parser.add_argument("--resume", type=Path, default=None, help="checkpoint (model_*.pt) to continue from")
    args = parser.parse_args()

    # Set by torchrun; a plain `python train.py` is a single-GPU run.
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    rank = int(os.getenv("RANK", "0"))
    device = f"cuda:{local_rank}"
    torch.manual_seed(args.seed + rank)  # different worlds per GPU; rsl_rl syncs the weights

    env = TASKS[args.task](args.num_envs, device=device)
    log_dir = (args.log_dir or Path(__file__).resolve().parent / "logs" / args.task) / datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S"
    )
    if rank == 0 and hasattr(env, "save_artifacts"):  # vision: PCA, spec, and the debug dumps for debug_ui
        env.save_artifacts(log_dir)
    cfg = {**TRAIN_CFG, **TASK_CFG.get(args.task, {})}
    runner = OnPolicyRunner(env, cfg, log_dir=str(log_dir), device=device)
    if args.resume is not None:
        runner.load(str(args.resume), map_location=device)
    runner.learn(args.max_iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
    main()
