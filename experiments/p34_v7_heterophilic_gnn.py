"""
P5-A Column-B Benchmark — Heterophilic GNN & Deep Oversmoothing (p34).

Tests Mem4ristor's state-dependent signed coupling kernel tanh(pi*(0.5 - u)) + delta
on the controlled contextual Stochastic Block Model (cSBM, Deshpande 2018 / GPR-GNN 2021)
across homophily ratios h in {0.05, 0.15, 0.30, 0.50, 0.70, 0.90} and propagation
depths L in {2, 4, 8, 16, 32} using pure PyTorch CPU.

NOTE ON SCOPE: Synthetic cSBM graphs (N=400, C=4 classes, mean degree d=6, F=32
Gaussian features calibrated for ~68% MLP accuracy), not external WebKB downloads.

Models compared at matched hidden width d_h = 32:
  - MLP:              L=0 baseline (features only).
  - GCN_Plain:        Repeated W_mean propagation (oversmoothing control in Suite 2).
  - GCN_Res:          Residual attractive diffusion (identical params to MLP).
  - Mem4GNN_AntiSync: Literal V7 co-movement sign (u integrates +(cos - r_target)).
  - Mem4GNN_Signed:   Polarity-matched Mem4ristor signed diffusion (u integrates
                      disagreement -(cos) - r_target -> repulsive under heterophily,
                      attractive under homophily; ZERO extra learned parameters).
  - FAGCN_Learned:    Learned edge-attention signed GNN (+2*d_h = +64 extra params).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

SEEDS = [42, 123, 777, 17, 256]
N_NODES = 400
N_CLASSES = 4
DEG_AVG = 6.0
FEAT_DIM = 32
HID_DIM = 32
EPOCHS = 120
LR = 0.01
WEIGHT_DECAY = 5e-4
STEP_ALPHA = 0.30
HOMOPHILY_VALS = [0.05, 0.15, 0.30, 0.50, 0.70, 0.90]
DEPTH_VALS = [2, 4, 8, 16, 32]


def generate_csbm(
    *,
    n: int = N_NODES,
    c: int = N_CLASSES,
    h: float = 0.15,
    deg_avg: float = DEG_AVG,
    f_dim: int = FEAT_DIM,
    centroid_sigma: float = 0.36,
    noise_sigma: float = 1.0,
    seed: int = 42,
) -> dict[str, object]:
    """Generate a balanced cSBM graph with expected degree deg_avg and target homophily h."""
    rng = np.random.RandomState(seed)
    per_class = n // c
    y = np.repeat(np.arange(c), per_class)
    if len(y) < n:
        y = np.concatenate([y, np.arange(n - len(y))])
    rng.shuffle(y)

    # Exact edge probabilities matching expected degree deg_avg and edge homophily h
    n_same = max(per_class - 1, 1)
    n_diff = max(n - per_class, 1)
    p_in = min(max(h * deg_avg / n_same, 0.0), 0.95)
    p_out = min(max((1.0 - h) * deg_avg / n_diff, 0.0), 0.95)

    same_cls = y[:, None] == y[None, :]
    probs = np.where(same_cls, p_in, p_out)
    tri_mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    rand_mat = rng.rand(n, n)
    edges_upper = (rand_mat < probs) & tri_mask
    adj = (edges_upper | edges_upper.T).astype(float)

    # Ensure no isolated nodes (attach 1 node honoring homophily target)
    deg = adj.sum(axis=1)
    for i in np.where(deg == 0)[0]:
        want_same = rng.rand() < h
        cand = np.where((y == y[i]) if want_same else (y != y[i]))[0]
        cand = cand[cand != i]
        if len(cand) > 0:
            j = int(rng.choice(cand))
            adj[i, j] = 1.0
            adj[j, i] = 1.0

    src_idx, dst_idx = np.where(adj > 0)
    realized_h = float(np.mean(y[src_idx] == y[dst_idx])) if len(src_idx) > 0 else float(h)

    deg = adj.sum(axis=1)
    W_mean = adj / np.maximum(deg, 1.0)[:, None]
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1.0))
    W_sym = (adj * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]

    centroids = rng.normal(0.0, centroid_sigma, size=(c, f_dim))
    X = centroids[y] + rng.normal(0.0, noise_sigma, size=(n, f_dim))

    # Stratified 60 / 20 / 20 train / val / test split
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    for cls in range(c):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_tr = int(round(0.60 * len(idx)))
        n_va = int(round(0.20 * len(idx)))
        train_mask[idx[:n_tr]] = True
        val_mask[idx[n_tr : n_tr + n_va]] = True
        test_mask[idx[n_tr + n_va :]] = True

    return {
        "X": torch.tensor(X, dtype=torch.float32),
        "y": torch.tensor(y, dtype=torch.long),
        "W_mean": torch.tensor(W_mean, dtype=torch.float32),
        "W_sym": torch.tensor(W_sym, dtype=torch.float32),
        "edge_index": torch.tensor(np.vstack([src_idx, dst_idx]), dtype=torch.long),
        "d_inv_sqrt": torch.tensor(d_inv_sqrt, dtype=torch.float32),
        "train_mask": torch.tensor(train_mask, dtype=torch.bool),
        "val_mask": torch.tensor(val_mask, dtype=torch.bool),
        "test_mask": torch.tensor(test_mask, dtype=torch.bool),
        "realized_h": realized_h,
    }


def _dirichlet_energy(H: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> float:
    """Compute discrete Dirichlet energy 0.5 * sum_{(i,j) in E} ||H_i - H_j||^2."""
    diff = H[src] - H[dst]
    return float(0.5 * torch.sum(diff * diff).item())


class Mem4GraphModel(nn.Module):
    """Unified GNN family comparing MLP, GCN, Mem4ristor signed variants, and FAGCN."""

    def __init__(
        self,
        model_name: str,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        num_layers: int,
        *,
        alpha: float = STEP_ALPHA,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_layers = num_layers
        self.alpha = alpha
        self.dropout = nn.Dropout(dropout)
        self.enc = nn.Linear(in_dim, hid_dim)
        self.head = nn.Linear(hid_dim, out_dim)
        if model_name == "FAGCN_Learned":
            self.att_gate = nn.Linear(2 * hid_dim, 1, bias=False)
        else:
            self.att_gate = None

    def forward_features(
        self,
        X: torch.Tensor,
        W_mean: torch.Tensor,
        edge_index: torch.Tensor,
        d_inv_sqrt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        h0 = F.normalize(F.relu(self.enc(self.dropout(X))), p=2, dim=-1)
        h = h0
        src, dst = edge_index[0], edge_index[1]
        n = X.shape[0]
        mean_u = 0.0

        if self.model_name == "MLP":
            return h0, h, 0.0

        if self.model_name in ("Mem4GNN_AntiSync", "Mem4GNN_Signed"):
            # Graph-mean centered Pearson cosine removes the non-negative ReLU orthant bias
            # so heterophilic neighbors yield r_cos < 0 and homophilic neighbors r_cos > 0.
            u = torch.full((n, 1), 0.50, dtype=h.dtype, device=h.device)
            sign = 1.0 if self.model_name == "Mem4GNN_AntiSync" else -1.0
            for _ in range(self.num_layers):
                h_nb = W_mean @ h
                hc = h - h.mean(dim=0, keepdim=True)
                hc_nb = W_mean @ hc
                r_cos = torch.sum(
                    F.normalize(hc + 1e-8, p=2, dim=-1) * F.normalize(hc_nb + 1e-8, p=2, dim=-1),
                    dim=-1,
                    keepdim=True,
                )
                u = torch.clamp(u + 1.2 * (sign * r_cos), 0.0, 1.0)
                w_pol = torch.tanh(math.pi * (0.5 - u)) + 0.01
                h = F.normalize(h + self.alpha * w_pol * (h_nb - h), p=2, dim=-1)
            mean_u = float(u.mean().item())

        elif self.model_name == "GCN_Plain":
            for _ in range(self.num_layers):
                h = F.normalize(W_mean @ h, p=2, dim=-1)

        elif self.model_name == "GCN_Res":
            for _ in range(self.num_layers):
                h_nb = W_mean @ h
                h = F.normalize(h + self.alpha * (h_nb - h), p=2, dim=-1)

        elif self.model_name == "FAGCN_Learned":
            assert self.att_gate is not None
            norm_edge = d_inv_sqrt[src] * d_inv_sqrt[dst]
            for _ in range(self.num_layers):
                edge_feat = torch.cat([h[src], h[dst]], dim=-1)
                alpha_ij = torch.tanh(self.att_gate(edge_feat)).squeeze(-1) * norm_edge
                msg = torch.zeros_like(h)
                msg.index_add_(0, src, alpha_ij.unsqueeze(-1) * h[dst])
                h = F.normalize(h + self.alpha * msg, p=2, dim=-1)
        else:
            raise ValueError(f"Unknown model: {self.model_name}")

        return h0, h, mean_u

    def forward(
        self,
        X: torch.Tensor,
        W_mean: torch.Tensor,
        edge_index: torch.Tensor,
        d_inv_sqrt: torch.Tensor,
    ) -> torch.Tensor:
        _, h, _ = self.forward_features(X, W_mean, edge_index, d_inv_sqrt)
        return self.head(h)


def train_and_eval_one(
    data: dict[str, object],
    model_name: str,
    num_layers: int,
    seed: int,
    *,
    epochs: int = EPOCHS,
) -> dict[str, float]:
    torch.manual_seed(seed)
    X: torch.Tensor = data["X"]  # type: ignore[assignment]
    y: torch.Tensor = data["y"]  # type: ignore[assignment]
    W_mean: torch.Tensor = data["W_mean"]  # type: ignore[assignment]
    edge_index: torch.Tensor = data["edge_index"]  # type: ignore[assignment]
    d_inv_sqrt: torch.Tensor = data["d_inv_sqrt"]  # type: ignore[assignment]
    tr: torch.Tensor = data["train_mask"]  # type: ignore[assignment]
    va: torch.Tensor = data["val_mask"]  # type: ignore[assignment]
    te: torch.Tensor = data["test_mask"]  # type: ignore[assignment]

    model = Mem4GraphModel(model_name, X.shape[1], HID_DIM, N_CLASSES, num_layers)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val = -1.0
    best_state = None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(X, W_mean, edge_index, d_inv_sqrt)
        loss = F.cross_entropy(logits[tr], y[tr])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X, W_mean, edge_index, d_inv_sqrt)
            val_acc = float((val_logits[va].argmax(dim=-1) == y[va]).float().mean().item())
            if val_acc >= best_val:
                best_val = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        h0, h_fin, mean_u = model.forward_features(X, W_mean, edge_index, d_inv_sqrt)
        logits = model.head(h_fin)
        test_acc = float((logits[te].argmax(dim=-1) == y[te]).float().mean().item())
        src, dst = edge_index[0], edge_index[1]
        e0 = _dirichlet_energy(h0, src, dst)
        ef = _dirichlet_energy(h_fin, src, dst)
        dirichlet_ratio = ef / max(e0, 1e-12)

    return {
        "test_acc": test_acc,
        "val_acc": best_val,
        "dirichlet_ratio": dirichlet_ratio,
        "mean_u": mean_u,
        "n_params": float(n_params),
    }


def run_suite1_homophily_spectrum() -> list[dict]:
    models = ["MLP", "GCN_Res", "Mem4GNN_AntiSync", "Mem4GNN_Signed", "FAGCN_Learned"]
    rows: list[dict] = []

    for h in HOMOPHILY_VALS:
        per_model: dict[str, list[dict[str, float]]] = {m: [] for m in models}
        real_hs = []
        for seed in SEEDS:
            data = generate_csbm(h=h, seed=seed)
            real_hs.append(float(data["realized_h"]))
            for m in models:
                per_model[m].append(train_and_eval_one(data, m, num_layers=4, seed=seed))

        for m in models:
            accs = [d["test_acc"] for d in per_model[m]]
            dirs = [d["dirichlet_ratio"] for d in per_model[m]]
            us = [d["mean_u"] for d in per_model[m]]
            rows.append(
                {
                    "h_target": h,
                    "h_realized": round(float(np.mean(real_hs)), 4),
                    "model": m,
                    "n_params": int(per_model[m][0]["n_params"]),
                    "test_acc_mean": round(float(np.mean(accs)), 5),
                    "test_acc_std": round(float(np.std(accs, ddof=1)), 5),
                    "dirichlet_ratio_mean": round(float(np.mean(dirs)), 5),
                    "mean_u": round(float(np.mean(us)), 5),
                }
            )

    csv_path = FIG_DIR / "p34_gnn_homophily_spectrum.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_suite2_oversmoothing_depth() -> list[dict]:
    models = ["GCN_Plain", "GCN_Res", "Mem4GNN_AntiSync", "Mem4GNN_Signed", "FAGCN_Learned"]
    regimes = [("heterophilic", 0.10), ("homophilic", 0.85)]
    rows: list[dict] = []

    for reg_name, h in regimes:
        for depth in DEPTH_VALS:
            per_model: dict[str, list[dict[str, float]]] = {m: [] for m in models}
            for seed in SEEDS:
                data = generate_csbm(h=h, seed=seed)
                for m in models:
                    per_model[m].append(train_and_eval_one(data, m, num_layers=depth, seed=seed))

            for m in models:
                accs = [d["test_acc"] for d in per_model[m]]
                dirs = [d["dirichlet_ratio"] for d in per_model[m]]
                us = [d["mean_u"] for d in per_model[m]]
                rows.append(
                    {
                        "regime": reg_name,
                        "h_target": h,
                        "depth_L": depth,
                        "model": m,
                        "test_acc_mean": round(float(np.mean(accs)), 5),
                        "test_acc_std": round(float(np.std(accs, ddof=1)), 5),
                        "dirichlet_ratio_mean": round(float(np.mean(dirs)), 5),
                        "mean_u": round(float(np.mean(us)), 5),
                    }
                )

    csv_path = FIG_DIR / "p34_gnn_oversmoothing_depth.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def make_figure(spec_rows: list[dict], depth_rows: list[dict]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), dpi=220)
    plt.rcParams.update({"font.size": 9.3})

    styles = {
        "MLP": ("#7f8c8d", ":", "x"),
        "GCN_Plain": ("#8e44ad", "-.", "v"),
        "GCN_Res": ("#c0392b", "--", "s"),
        "Mem4GNN_AntiSync": ("#e67e22", "-.", "^"),
        "Mem4GNN_Signed": ("#1f6feb", "-", "o"),
        "FAGCN_Learned": ("#2e8b57", ":", "D"),
    }

    # Panel (a): Accuracy across homophily spectrum (L=4)
    ax = axes[0, 0]
    for m in ("MLP", "GCN_Res", "Mem4GNN_AntiSync", "Mem4GNN_Signed", "FAGCN_Learned"):
        sub = [r for r in spec_rows if r["model"] == m]
        col, ls, mk = styles[m]
        hs = [r["h_target"] for r in sub]
        ys = [r["test_acc_mean"] * 100.0 for r in sub]
        es = [r["test_acc_std"] * 100.0 for r in sub]
        ax.errorbar(hs, ys, yerr=es, color=col, ls=ls, marker=mk, lw=2.0, capsize=2.5, label=m)
    ax.set_xlabel("Graph edge homophily h")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("(a) cSBM homophily spectrum (L=4 layers, 5 seeds)")
    ax.set_ylim(30, 102)
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (b): Self-regulated mean doubt u (sign duality) & Dirichlet energy
    ax = axes[0, 1]
    sub_sig = [r for r in spec_rows if r["model"] == "Mem4GNN_Signed"]
    sub_anti = [r for r in spec_rows if r["model"] == "Mem4GNN_AntiSync"]
    sub_gcn = [r for r in spec_rows if r["model"] == "GCN_Res"]
    hs = [r["h_target"] for r in sub_sig]
    ax.plot(hs, [r["mean_u"] for r in sub_sig], "o-", color="#1f6feb", lw=2.1, label="Mem4GNN_Signed mean u")
    ax.plot(hs, [r["mean_u"] for r in sub_anti], "^-.", color="#e67e22", lw=1.9, label="Mem4GNN_AntiSync mean u")
    ax.axhline(0.5, color="#555", ls=":", lw=1.0, label="Polarity switch u=0.5")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Graph edge homophily h")
    ax.set_ylabel("Final mean doubt u", color="#1f6feb")
    ax.tick_params(axis="y", labelcolor="#1f6feb")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(hs, [r["dirichlet_ratio_mean"] for r in sub_sig], "s--", color="#2e8b57", lw=1.8, label="Mem4GNN_Signed E(H^L)/E(H^0)")
    ax2.plot(hs, [r["dirichlet_ratio_mean"] for r in sub_gcn], "d:", color="#c0392b", lw=1.8, label="GCN_Res E(H^L)/E(H^0)")
    ax2.set_ylabel("Normalized Dirichlet energy", color="#2e8b57")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.2, framealpha=0.92, ncol=2)
    ax.set_title("(b) Sign duality u(h) & feature energy")

    # Panel (c): Deep heterophilic accuracy vs depth L (h=0.10)
    ax = axes[1, 0]
    for m in ("GCN_Plain", "GCN_Res", "Mem4GNN_AntiSync", "Mem4GNN_Signed", "FAGCN_Learned"):
        sub = [r for r in depth_rows if r["regime"] == "heterophilic" and r["model"] == m]
        col, ls, mk = styles[m]
        ax.plot([r["depth_L"] for r in sub], [r["test_acc_mean"] * 100.0 for r in sub], color=col, ls=ls, marker=mk, lw=2.0, label=m)
    ax.set_xscale("log", base=2)
    ax.set_xticks(DEPTH_VALS)
    ax.set_xticklabels([str(d) for d in DEPTH_VALS])
    ax.set_ylim(20, 100)
    ax.set_xlabel("Propagation depth L")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("(c) Deep heterophilic propagation (h=0.10, L=2..32)")
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (d): Deep homophilic normalized Dirichlet energy vs depth L (h=0.85)
    ax = axes[1, 1]
    for m in ("GCN_Plain", "GCN_Res", "Mem4GNN_AntiSync", "Mem4GNN_Signed", "FAGCN_Learned"):
        sub = [r for r in depth_rows if r["regime"] == "homophilic" and r["model"] == m]
        col, ls, mk = styles[m]
        ax.plot([r["depth_L"] for r in sub], [max(r["dirichlet_ratio_mean"], 1e-6) for r in sub], color=col, ls=ls, marker=mk, lw=2.0, label=m)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(DEPTH_VALS)
    ax.set_xticklabels([str(d) for d in DEPTH_VALS])
    ax.set_xlabel("Propagation depth L")
    ax.set_ylabel("Normalized Dirichlet energy E(H^L)/E(H^0)")
    ax.set_title("(d) Oversmoothing resistance on homophilic cSBM (h=0.85)")
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.92)
    ax.grid(alpha=0.25)

    fig.tight_layout(pad=1.6)
    out_png = FIG_DIR / "p34_v7_heterophilic_gnn.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return out_png


def _load_csv(path: Path, float_cols: tuple[str, ...]) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in float_cols:
            if c in r and r[c] != "":
                r[c] = float(r[c])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="P34 cSBM Heterophilic GNN Benchmark")
    parser.add_argument("--replot", action="store_true", help="Regenerate figure from existing CSVs")
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if args.replot:
        spec_rows = _load_csv(
            FIG_DIR / "p34_gnn_homophily_spectrum.csv",
            ("h_target", "h_realized", "test_acc_mean", "test_acc_std", "dirichlet_ratio_mean", "mean_u"),
        )
        depth_rows = _load_csv(
            FIG_DIR / "p34_gnn_oversmoothing_depth.csv",
            ("h_target", "depth_L", "test_acc_mean", "test_acc_std", "dirichlet_ratio_mean", "mean_u"),
        )
    else:
        spec_rows = run_suite1_homophily_spectrum()
        depth_rows = run_suite2_oversmoothing_depth()

    png = make_figure(spec_rows, depth_rows)
    print(f"P34 complete. Figure saved to {png}")


if __name__ == "__main__":
    main()
