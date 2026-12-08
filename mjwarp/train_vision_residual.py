"""Train a lightweight real-to-sim vision residual adapter for `vision_rl_node.py`.

Measures the sim-vs-real OWL-ViT feature distribution shift (where real frames have ~+1.3 sigma
higher prompt logits than MuJoCo Warp renders, causing false positives even in empty rooms) and
fits a compact, pure-NumPy residual adapter (`vision_residual.npz`) on labeled real robot captures:

  1. Per-channel affine alignment (`scale`, `bias`) mapping real negative & positive OWL-ViT
     column/global logits and PCA embeddings onto the sim policy's expected distribution.
  2. Regularized residual MLP (`366 -> 32 -> 6` global + per-column lying logit residual) trained
     with 5-fold cross-validation on labeled real captures (`lying` vs `not_lying`) so real
     negatives map down to sim-negative logit levels (~0.05 prob) and real positives map cleanly
     to sim-positive logit levels (~0.20+ prob).

Runs on CPU or GPU in a few seconds. Drop the resulting `vision_residual.npz` into
`~/icarus_models/vision/` on MARS; `vision_rl_node.py` loads it automatically.

Usage:
    python mjwarp/train_vision_residual.py \
        --run-dir $SCRATCH/icarus_vision_runs/2026-12-08_03-16-38 \
        --labels-dir ../distress_tests \
        --out $SCRATCH/icarus_vision_runs/2026-12-08_03-16-38/exported/model_4050/vision_residual.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = 24
PROMPTS = 6
PCA_DIMS = 8
COL_DIM = PROMPTS + PCA_DIMS + 1  # 15
FEAT_DIM = GRID * COL_DIM + PROMPTS  # 366


def _logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def load_real_dataset(run_dir: Path, labels_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load all labeled real frames (features: [N, 366], labels: [N] in {0,1}, all_unlabeled: [M, 366])."""
    real_dir = run_dir / "real_debug"
    all_feats = []
    X_list, y_list = [], []

    for npz_path in sorted(real_dir.glob("*.npz")):
        name = npz_path.stem
        feats = np.load(npz_path)["features"].astype(np.float32)
        all_feats.append(feats)
        lab_path = labels_dir / name / "labels.json"
        if not lab_path.exists():
            continue
        lab = json.loads(lab_path.read_text())
        lying = set(lab.get("lying", []))
        not_lying = set(lab.get("not_lying", []))
        for i in range(len(feats)):
            if i in lying:
                X_list.append(feats[i])
                y_list.append(1.0)
            elif i in not_lying:
                X_list.append(feats[i])
                y_list.append(0.0)

    return np.stack(X_list), np.array(y_list, dtype=np.float32), np.concatenate(all_feats, axis=0)


class ResidualClassifier(nn.Module):
    """Tiny regularized MLP predicting a scalar lying-logit residual from aligned 366-dim features."""

    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = 32) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.elu(self.fc1(x))).squeeze(-1)


def compute_affine_alignment(
    X_all: np.ndarray,
    X_neg: np.ndarray,
    sim_mean: np.ndarray,
    sim_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel (scale, bias) so real features match the sim normalizer's distribution.

    Uses negative (no-lying-person) real frames to anchor the prompt logit baseline to sim's
    non-target mean (eliminating the +1.3 sigma false-positive bias), while matching global
    variance across all real frames so signal contrast is preserved.
    """
    real_mean = X_all.mean(axis=0)
    real_std = X_all.std(axis=0) + 1e-3
    neg_mean = X_neg.mean(axis=0)

    # Smooth scale ratio clamped to [0.5, 1.5] so no channel explodes
    scale = np.clip(sim_std / real_std, 0.5, 1.5).astype(np.float32)

    # For prompt logit channels (indices 0..5 in each column + global 360..365), anchor real
    # negatives to sim_mean - 0.35 * sim_std (the sim non-target baseline). For PCA & row
    # channels, anchor overall real mean to sim_mean.
    target_mean = sim_mean.copy()
    anchor_mean = real_mean.copy()
    for c in range(GRID):
        base = c * COL_DIM
        anchor_mean[base : base + PROMPTS] = neg_mean[base : base + PROMPTS]
        target_mean[base : base + PROMPTS] = sim_mean[base : base + PROMPTS] - 0.35 * sim_std[base : base + PROMPTS]
    anchor_mean[360:366] = neg_mean[360:366]
    target_mean[360:366] = sim_mean[360:366] - 0.35 * sim_std[360:366]

    bias = (target_mean - scale * anchor_mean).astype(np.float32)
    return scale, bias


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (pos[:, None] == neg[None, :])
    return float(wins.mean())


def train_residual_mlp(
    X_aligned: np.ndarray,
    y: np.ndarray,
    sim_mean: np.ndarray,
    sim_std: np.ndarray,
    epochs: int = 250,
    lr: float = 3e-3,
    weight_decay: float = 0.08,
    seed: int = 0,
) -> tuple[ResidualClassifier, float, float]:
    """Train residual classifier with 5-fold CV and return full-data model + CV AUC & accuracy."""
    z = ((X_aligned - sim_mean) / (sim_std + 1e-2)).astype(np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, 5)
    oof_preds = np.zeros(len(y), dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit_one(tr_idx: np.ndarray, s: int) -> ResidualClassifier:
        torch.manual_seed(s)
        model = ResidualClassifier().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        xt = torch.from_numpy(z[tr_idx]).to(device)
        yt = torch.from_numpy(y[tr_idx]).to(device)
        pos_w = torch.tensor([(yt == 0).sum().item() / max(1.0, (yt == 1).sum().item())], device=device)
        for _ in range(epochs):
            # Light Gaussian feature jitter for regularization on small real datasets
            noise = 0.15 * torch.randn_like(xt)
            logits = model(xt + noise)
            loss = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pos_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        return model

    for fi, val_idx in enumerate(folds):
        tr_idx = np.concatenate([folds[j] for j in range(5) if j != fi])
        m = fit_one(tr_idx, seed + fi)
        with torch.no_grad():
            oof_preds[val_idx] = m(torch.from_numpy(z[val_idx]).to(device)).cpu().numpy()

    cv_auc = roc_auc(y, oof_preds)
    cv_acc = float(((oof_preds > 0.0) == (y == 1.0)).mean())

    full_model = fit_one(np.arange(len(y)), seed + 99).cpu()
    return full_model, cv_auc, cv_acc


def apply_adapter_np(feats: np.ndarray, adapter: dict[str, np.ndarray]) -> np.ndarray:
    """Reference pure-NumPy forward pass (identical to vision_rl_node.py)."""
    aligned = feats * adapter["scale"] + adapter["bias"]
    z = (aligned - adapter["sim_mean"]) / (adapter["sim_std"] + 1e-2)
    h = z @ adapter["w1"].T + adapter["b1"]
    h = np.where(h > 0, h, np.exp(np.clip(h, -20.0, 0.0)) - 1.0)
    score = (h @ adapter["w2"].T + adapter["b2"]).squeeze(-1)  # positive => lying, negative => not lying
    # Smoothly modulate lying_floor (idx 0) & collapsed (idx 1) logits in the top columns + global
    delta = np.tanh(score * 0.5) * float(adapter["residual_gain"])
    out = aligned.copy()
    if out.ndim == 1:
        out[360] += delta
        out[361] += delta
        for c in range(GRID):
            base = c * COL_DIM
            # Weight column residual by how person-like that column is relative to the frame max
            col_w = _sigmoid((out[base + 2] - out[362]) * 10.0 + 1.5)
            out[base + 0] += delta * col_w
            out[base + 1] += delta * col_w
    else:
        out[:, 360] += delta
        out[:, 361] += delta
        for c in range(GRID):
            base = c * COL_DIM
            col_w = _sigmoid((out[:, base + 2] - out[:, 362]) * 10.0 + 1.5)
            out[:, base + 0] += delta * col_w
            out[:, base + 1] += delta * col_w
    return out.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--policy-npz", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--residual-gain", type=float, default=0.12)
    args = parser.parse_args()

    policy_npz = args.policy_npz or (args.run_dir / "exported" / "model_4050" / "policy.npz")
    pol = np.load(policy_npz)
    sim_mean = pol["obs_mean"][40:406].astype(np.float32)
    sim_std = pol["obs_std"][40:406].astype(np.float32)

    X, y, X_all = load_real_dataset(args.run_dir, args.labels_dir)
    raw_auc = roc_auc(y, X[:, 360])
    raw_z = np.abs((X - sim_mean) / (sim_std + 1e-2)).mean()

    scale, bias = compute_affine_alignment(X_all, X[y == 0], sim_mean, sim_std)
    X_aligned = X * scale + bias
    model, cv_auc, cv_acc = train_residual_mlp(X_aligned, y, sim_mean, sim_std)

    adapter = {
        "scale": scale,
        "bias": bias,
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "w1": model.fc1.weight.detach().numpy().astype(np.float32),
        "b1": model.fc1.bias.detach().numpy().astype(np.float32),
        "w2": model.fc2.weight.detach().numpy().astype(np.float32),
        "b2": model.fc2.bias.detach().numpy().astype(np.float32),
        "residual_gain": np.array(args.residual_gain, dtype=np.float32),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **adapter)

    X_out = apply_adapter_np(X, adapter)
    out_z = np.abs((X_out - sim_mean) / (sim_std + 1e-2)).mean()
    p_before = _sigmoid(X[:, 360] * 10.0)
    p_after = _sigmoid(X_out[:, 360] * 10.0)

    print(f"Dataset: {len(y)} labeled real frames ({int(y.sum())} lying, {int((y==0).sum())} not_lying)")
    print(f"Raw OWL-ViT 'lying' logit AUC:        {raw_auc:.3f}")
    print(f"5-fold CV Residual Adapter AUC / Acc: {cv_auc:.3f} / {cv_acc*100:.1f}%")
    print(f"Mean |z-score| vs sim normalizer:     {raw_z:.2f} -> {out_z:.2f}")
    print(f"Real P(lying) BEFORE: lying={p_before[y==1].mean():.3f}, not_lying={p_before[y==0].mean():.3f}")
    print(f"Real P(lying) AFTER:  lying={p_after[y==1].mean():.3f}, not_lying={p_after[y==0].mean():.3f}")
    print(f"Saved adapter -> {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
