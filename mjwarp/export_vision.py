"""Export a trained vision distress policy (GRU actor) to ONNX on CPU.

No GPU, MuJoCo, or Warp is required. Reconstructs the rsl_rl RNNModel directly from the
checkpoint, exports a single self-contained ONNX file (weights inlined) with the observation
normalizer baked in, copies vision_pca.npz and vision_spec.json alongside it, and verifies
multi-step numerical parity against PyTorch via onnxruntime.

    python export_vision.py --checkpoint $SCRATCH/icarus_vision_runs/<run>/model_4050.pt
    python export_vision.py --checkpoint .../model_4050.pt --out-dir ./exported_4050 --jit

ONNX signature (1-layer GRU):
    Inputs:
        obs:   float32[1, obs_dim]                (415: 40 lidar + 2 vel + 6 action_hist + 367 vision)
        h_in:  float32[num_layers, 1, hidden_dim] (1, 1, 256)
    Outputs:
        actions: float32[1, action_dim]           (deterministic mean action; clip to [-1, 1] on robot)
        h_out:   float32[num_layers, 1, hidden_dim]
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from rsl_rl.models import RNNModel
from tensordict import TensorDict


class _GruOnnxWrapper(nn.Module):
    """Deterministic single-step GRU actor for ONNX export (returns (actions, h_out))."""

    def __init__(self, actor: RNNModel) -> None:
        super().__init__()
        self.obs_normalizer = copy.deepcopy(actor.obs_normalizer).eval()
        self.rnn = copy.deepcopy(actor.rnn.rnn).eval()
        self.mlp = copy.deepcopy(actor.mlp).eval()
        if actor.distribution is not None:
            self.deterministic_output = actor.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()

    def forward(self, obs: torch.Tensor, h_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.obs_normalizer(obs)
        x, h_out = self.rnn(x.unsqueeze(0), h_in)
        out = self.deterministic_output(self.mlp(x.squeeze(0)))
        return out, h_out


def _infer_actor_dims(state_dict: dict[str, torch.Tensor]) -> dict:
    """Infer obs_dim, action_dim, MLP hidden_dims, and GRU geometry from actor_state_dict."""
    w_ih = state_dict["rnn.rnn.weight_ih_l0"]
    w_hh = state_dict["rnn.rnn.weight_hh_l0"]
    obs_dim = int(w_ih.shape[1])
    rnn_hidden_dim = int(w_hh.shape[1])
    num_layers = sum(1 for k in state_dict if k.startswith("rnn.rnn.weight_ih_l"))

    linear_indices = sorted(
        int(k.split(".")[1]) for k in state_dict if k.startswith("mlp.") and k.endswith(".weight")
    )
    mlp_outs = [int(state_dict[f"mlp.{i}.weight"].shape[0]) for i in linear_indices]
    hidden_dims = mlp_outs[:-1]
    action_dim = mlp_outs[-1]

    has_norm = any(k.startswith("obs_normalizer.") for k in state_dict)
    has_dist = any(k.startswith("distribution.") for k in state_dict)
    return {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "rnn_hidden_dim": rnn_hidden_dim,
        "rnn_num_layers": num_layers,
        "hidden_dims": hidden_dims,
        "obs_normalization": has_norm,
        "has_distribution": has_dist,
    }


def load_actor(checkpoint: Path, activation: str = "elu") -> tuple[RNNModel, dict, int | None]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = ckpt["actor_state_dict"]
    dims = _infer_actor_dims(state_dict)

    dummy_obs = TensorDict({"policy": torch.zeros(1, dims["obs_dim"])}, batch_size=[1])
    dist_cfg = {"class_name": "GaussianDistribution", "init_std": 0.8} if dims["has_distribution"] else None
    actor = RNNModel(
        obs=dummy_obs,
        obs_groups={"actor": ["policy"]},
        obs_set="actor",
        output_dim=dims["action_dim"],
        hidden_dims=dims["hidden_dims"],
        activation=activation,
        obs_normalization=dims["obs_normalization"],
        distribution_cfg=dist_cfg,
        rnn_type="gru",
        rnn_hidden_dim=dims["rnn_hidden_dim"],
        rnn_num_layers=dims["rnn_num_layers"],
    )
    actor.load_state_dict(state_dict, strict=True)
    actor.eval()
    return actor, dims, ckpt.get("iter")


def _export_numpy(state_dict: dict[str, torch.Tensor], out_path: Path) -> None:
    """Export GRU actor weights in the exact numpy format expected by icarus/vision_rl_node.py."""
    def get(suffix: str) -> np.ndarray:
        keys = [k for k in state_dict if k.endswith(suffix)]
        if len(keys) != 1:
            raise RuntimeError(f"expected one '*{suffix}' in actor_state_dict, found {keys}")
        return state_dict[keys[0]].detach().cpu().float().numpy()

    layers = sorted({int(k.split(".")[1]) for k in state_dict if k.startswith("mlp.") and k.endswith(".weight")})
    arrays = {name: get(name) for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0")}
    arrays["obs_mean"] = get("obs_normalizer._mean").reshape(-1)
    arrays["obs_std"] = get("obs_normalizer._std").reshape(-1)
    for i, layer in enumerate(layers):
        arrays[f"w{i}"] = get(f"mlp.{layer}.weight")
        arrays[f"b{i}"] = get(f"mlp.{layer}.bias")
    arrays["n_layers"] = np.array(len(layers))
    np.savez(out_path, **arrays)


def _inline_onnx_weights(path: Path) -> None:
    model = onnx.load(str(path))
    data = path.with_name(path.name + ".data")
    onnx.save(model, str(path), save_as_external_data=False)
    data.unlink(missing_ok=True)


def verify_onnx(actor: RNNModel, onnx_path: Path, dims: dict, steps: int = 8) -> tuple[float, float]:
    """Compare multi-step recurrent outputs of PyTorch RNNModel vs onnxruntime."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    torch.manual_seed(0)

    actor.reset()
    h_ort = np.zeros((dims["rnn_num_layers"], 1, dims["rnn_hidden_dim"]), dtype=np.float32)
    max_act_diff = 0.0
    max_h_diff = 0.0

    with torch.inference_mode():
        for _ in range(steps):
            obs = torch.randn(1, dims["obs_dim"], dtype=torch.float32)
            act_pt = actor(TensorDict({"policy": obs}, batch_size=[1])).numpy()
            h_pt = actor.get_hidden_state().numpy()

            act_ort, h_ort = sess.run(["actions", "h_out"], {"obs": obs.numpy(), "h_in": h_ort})
            max_act_diff = max(max_act_diff, float(np.max(np.abs(act_pt - act_ort))))
            max_h_diff = max(max_h_diff, float(np.max(np.abs(h_pt - h_ort))))

    return max_act_diff, max_h_diff


def export_vision(
    checkpoint: Path,
    out_dir: Path,
    opset: int = 17,
    export_jit: bool = False,
) -> None:
    actor, dims, iteration = load_actor(checkpoint)
    out_dir.mkdir(parents=True, exist_ok=True)

    wrapper = _GruOnnxWrapper(actor).eval()
    dummy_obs = torch.zeros(1, dims["obs_dim"], dtype=torch.float32)
    dummy_h = torch.zeros(dims["rnn_num_layers"], 1, dims["rnn_hidden_dim"], dtype=torch.float32)

    onnx_path = out_dir / "policy.onnx"
    torch.onnx.export(
        wrapper,
        (dummy_obs, dummy_h),
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        input_names=["obs", "h_in"],
        output_names=["actions", "h_out"],
        dynamo=False,
    )
    _inline_onnx_weights(onnx_path)
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    max_act_diff, max_h_diff = verify_onnx(actor, onnx_path, dims)
    if max_act_diff > 1e-4 or max_h_diff > 1e-4:
        raise RuntimeError(f"ONNX parity check failed: act_diff={max_act_diff:.2e}, h_diff={max_h_diff:.2e}")

    copied = []
    for artifact in ("vision_pca.npz", "vision_spec.json"):
        src = checkpoint.parent / artifact
        if src.exists():
            shutil.copy2(src, out_dir / artifact)
            copied.append(artifact)

    if export_jit:
        jit_model = torch.jit.script(actor.as_jit())
        jit_model.save(str(out_dir / "policy.pt"))

    npz_path = out_dir / "policy.npz"
    _export_numpy(actor.state_dict(), npz_path)
    (out_dir / "source.txt").write_text(f"{checkpoint.parent.name}/{checkpoint.name}\n")

    meta = {
        "checkpoint": str(checkpoint.resolve()),
        "iteration": iteration,
        "rnn_type": "gru",
        "opset": opset,
        "inputs": {
            "obs": [1, dims["obs_dim"]],
            "h_in": [dims["rnn_num_layers"], 1, dims["rnn_hidden_dim"]],
        },
        "outputs": {
            "actions": [1, dims["action_dim"]],
            "h_out": [dims["rnn_num_layers"], 1, dims["rnn_hidden_dim"]],
        },
        "verify_max_action_diff": max_act_diff,
        "verify_max_hidden_diff": max_h_diff,
        "artifacts": copied,
    }
    (out_dir / "policy_io.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"Exported {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")
    if export_jit:
        print(f"Exported {out_dir / 'policy.pt'}")
    if copied:
        print(f"Copied {', '.join(copied)} -> {out_dir}")
    print(f"Verified 8-step ONNX vs PyTorch parity: max_act_diff={max_act_diff:.2e}, max_h_diff={max_h_diff:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a vision GRU policy checkpoint to ONNX on CPU.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model_*.pt checkpoint")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (default: <checkpoint_dir>/exported/<checkpoint_stem>)",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default: 17)")
    parser.add_argument("--jit", action="store_true", help="Also export stateful TorchScript policy.pt")
    args = parser.parse_args()

    out_dir = args.out_dir or (args.checkpoint.parent / "exported" / args.checkpoint.stem)
    export_vision(args.checkpoint, out_dir, opset=args.opset, export_jit=args.jit)


if __name__ == "__main__":
    main()
