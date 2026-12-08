"""Which observation channels are driving the policy's actions right now.

The actor sees OBS_DIM channels over HISTORY frames. For each action the contribution of an input
is gradient x input: the first-order change that input makes to the (tanh-squashed) action,
relative to an all-zero observation, which is the upright, motionless pole. Summed over the
history frames this gives one signed number per (action, channel); positive pushes the action
positive. It is a local linearisation, so contributions add up to roughly the action only when
the network is close to linear there."""

import numpy as np
import torch

from pole import ACTION_DIM, OBS_DIM

CHANNELS = ("lean x", "lean y", "pole wx", "pole wy", "pole wz", "base fwd vel", "base yaw rate")
ACTIONS = ("forward", "turn")


def contributions(policy: torch.nn.Module, stacked_obs: np.ndarray) -> np.ndarray:
    """(ACTION_DIM, OBS_DIM) signed contribution of each channel to each action, for one world's
    stacked observation (history * OBS_DIM, oldest frame first)."""
    obs = torch.as_tensor(stacked_obs, dtype=torch.float32).reshape(1, -1).requires_grad_(True)
    action = policy(obs)[0]
    contribution = np.empty((ACTION_DIM, OBS_DIM), dtype=np.float64)
    for i in range(ACTION_DIM):
        (grad,) = torch.autograd.grad(action[i], obs, retain_graph=i < ACTION_DIM - 1)
        per_input = (grad * obs).detach().reshape(-1, OBS_DIM)  # (history, channel)
        contribution[i] = per_input.sum(dim=0).numpy()
    return contribution
