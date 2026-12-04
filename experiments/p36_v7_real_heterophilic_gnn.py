"""
P6 Real-World Heterophilic & Homophilic GNN Benchmark (p36).

Evaluates Mem4ristor's zero-parameter centered-cosine signed doubt propagation
against fair matched baselines on 8 standard real-world datasets spanning the
full real homophily spectrum (zero duplicate-node leakage):
  - WebKB (Pei et al. ICLR 2020, 10 official splits): texas, wisconsin, cornell
  - Actor (film, Geom-GCN 10 official splits): actor
  - Filtered Wikipedia (Platonov et al. ICLR 2023, 10 official splits):
    chameleon_filtered, squirrel_filtered
  - Homophilic Citation Controls (Shchur et al. npz, 10 stratified 48/32/20 splits):
    cora, citeseer

Models compared at matched hidden width d_h = 64 (zero per-dataset tuning):
  - MLP:              L=0 baseline (features only).
  - GCN_Plain:        Repeated mean neighbor aggregation without residual skip.
  - GCN_Res:          Residual attractive diffusion (identical params to MLP).
  - Mem4GNN_AntiSync: Literal V7 +cos sign on centered features (0 extra params).
  - Mem4GNN_Signed:   Polarity-matched Mem4ristor -cos switch (0 extra params).
  - Mem4GNN_Anchored: Mem4GNN_Signed + initial-feature anchor beta*h0 (0 extra params).
  - FAGCN_Learned:    Learned edge attention (+2*d_h = +128 extra params) + anchor beta*h0.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "real_graphs"
FIG_DIR = ROOT / "figures"

HID_DIM = 64
DROPOUT = 0.50
LR = 0.01
WEIGHT_DECAY = 5e-4
EPOCHS = 150
PATIENCE = 25
STEP_ALPHA = 0.30
ANCHOR_BETA = 0.30
DOUBT_KH = 1.2
DEFAULT_LAYERS = 4
DEPTH_VALS = [1, 2, 4, 8, 16]
DEPTH_DATASETS = ["wisconsin", "chameleon_filtered", "cora"]
DEPTH_SPLITS = 5

MODELS_SUITE1 = [
    "MLP",
    "GCN_Plain",
    "GCN_Res",
    "Mem4GNN_AntiSync",
    "Mem4GNN_Signed",
    "Mem4GNN_Anchored",
    "FAGCN_Learned",
]

MODELS_SUITE2 = [
    "GCN_Plain",
    "GCN_Res",
    "Mem4GNN_Signed",
    "Mem4GNN_Anchored",
    "FAGCN_Learned",
]

ALL_DATASETS = [
    "texas",
    "wisconsin",
    "actor",
    "cornell",
    "squirrel_filtered",
    "chameleon_filtered",
    "citeseer",
    "cora",
]

GEOM_GCN_RAW = "https://raw.githubusercontent.com/graphdml-uiuc-jlu/geom-gcn/master"
PLATONOV_RAW = "https://raw.githubusercontent.com/yandex-research/heterophilous-graphs/main/data"
SHCHUR_RAW = "https://github.com/shchur/gnn-benchmark/raw/master/data/npz"


def _download_file(url: str, dest: Path, timeout: int = 30) -> Path:
    """Download url to dest if missing and return dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = Request(url, headers={"User-Agent": "Mem4ristor-Benchmark/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        payload = resp.read()
    if not payload:
        raise RuntimeError(f"Empty response from {url}")
    dest.write_bytes(payload)
    return dest


def _symmetrize_edges(edges: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw edges (E, 2) to undirected unique edges without self-loops."""
    if edges.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    u = edges[:, 0].astype(np.int64)
    v = edges[:, 1].astype(np.int64)
    keep = (u != v) & (u >= 0) & (u < n_nodes) & (v >= 0) & (v < n_nodes)
    u, v = u[keep], v[keep]
    both = np.vstack([np.concatenate([u, v]), np.concatenate([v, u])]).T
    if both.shape[0] == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    uniq = np.unique(both, axis=0)
    return uniq[:, 0], uniq[:, 1]


def compute_homophily_metrics(
    src: np.ndarray,
    dst: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float]:
    """Compute edge homophily edge_h and Platonov degree-adjusted homophily adj_h."""
    if len(src) == 0:
        return 0.0, 0.0
    same = (labels[src] == labels[dst]).astype(np.float64)
    edge_h = float(np.mean(same))

    n_nodes = len(labels)
    deg = np.bincount(src, minlength=n_nodes).astype(np.float64)
    total_deg = float(np.sum(deg))
    if total_deg <= 0.0:
        return edge_h, 0.0
    n_classes = int(np.max(labels)) + 1
    p_cls = np.zeros(n_classes, dtype=np.float64)
    for k in range(n_classes):
        p_cls[k] = float(np.sum(deg[labels == k])) / total_deg
    denom = 1.0 - float(np.sum(p_cls ** 2))
    adj_h = (edge_h - float(np.sum(p_cls ** 2))) / denom if denom > 1e-12 else 0.0
    return edge_h, adj_h


def build_w_mean_csr(
    src: torch.Tensor,
    dst: torch.Tensor,
    deg_inv: torch.Tensor,
    n_nodes: int,
) -> torch.Tensor:
    """Build row-stochastic W_mean CSR tensor; isolated nodes get weight 1.0 on diagonal."""
    iso = torch.where(deg_inv == 0.0)[0]
    if src.numel() > 0 or iso.numel() > 0:
        r_idx = torch.cat([src, iso])
        c_idx = torch.cat([dst, iso])
        vals = torch.cat([deg_inv[src], torch.ones_like(iso, dtype=torch.float32)])
        coo = torch.sparse_coo_tensor(torch.stack([r_idx, c_idx]), vals, (n_nodes, n_nodes)).coalesce()
    else:
        coo = torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long),
            torch.zeros(0, dtype=torch.float32),
            (n_nodes, n_nodes),
        ).coalesce()
    return coo.to_sparse_csr()


def build_graph_dict(
    name: str,
    X_np: np.ndarray,
    y_np: np.ndarray,
    raw_edges: np.ndarray,
    train_masks: np.ndarray,
    val_masks: np.ndarray,
    test_masks: np.ndarray,
) -> dict[str, Any]:
    """Build normalized PyTorch tensors & homophily statistics from raw arrays."""
    n_nodes = int(X_np.shape[0])
    src_np, dst_np = _symmetrize_edges(raw_edges, n_nodes)
    edge_h, adj_h = compute_homophily_metrics(src_np, dst_np, y_np)

    deg_np = np.bincount(src_np, minlength=n_nodes).astype(np.float32)
    deg_inv_np = np.where(deg_np > 0.0, 1.0 / np.maximum(deg_np, 1.0), 0.0).astype(np.float32)
    d_inv_sqrt_np = np.where(deg_np > 0.0, 1.0 / np.sqrt(np.maximum(deg_np, 1.0)), 0.0).astype(np.float32)

    X_t = torch.tensor(X_np, dtype=torch.float32)
    row_norms = torch.linalg.norm(X_t, dim=-1, keepdim=True)
    X_t = torch.where(row_norms > 0.0, X_t / torch.clamp(row_norms, min=1e-12), X_t)

    edge_index = torch.tensor(np.vstack([src_np, dst_np]), dtype=torch.long)
    deg_inv_t = torch.tensor(deg_inv_np, dtype=torch.float32)
    w_mean_csr = build_w_mean_csr(edge_index[0], edge_index[1], deg_inv_t, n_nodes)
    x_csr = X_t.to_sparse_csr()

    if edge_index.numel() > 0:
        Xc = X_t - X_t.mean(dim=0, keepdim=True)
        Xn = F.normalize(Xc + 1e-8, p=2, dim=-1)
        feat_cos_h = float(torch.sum(Xn[edge_index[0]] * Xn[edge_index[1]], dim=-1).mean().item())
    else:
        feat_cos_h = 0.0

    return {
        "name": name,
        "X": X_t,
        "X_csr": x_csr,
        "W_mean_csr": w_mean_csr,
        "y": torch.tensor(y_np, dtype=torch.long),
        "edge_index": edge_index,
        "deg_np": deg_np,
        "deg_inv": deg_inv_t,
        "d_inv_sqrt": torch.tensor(d_inv_sqrt_np, dtype=torch.float32),
        "train_masks": train_masks.astype(bool),
        "val_masks": val_masks.astype(bool),
        "test_masks": test_masks.astype(bool),
        "n_nodes": n_nodes,
        "n_edges": int(len(src_np) // 2),
        "n_feats": int(X_np.shape[1]),
        "n_classes": int(np.max(y_np)) + 1,
        "edge_h": edge_h,
        "adj_h": adj_h,
        "feat_cos_h": feat_cos_h,
    }


def parse_geom_gcn_files(
    feat_label_path: Path,
    edges_path: Path,
    split_paths: list[Path],
    dataset_name: str,
) -> dict[str, Any]:
    """Parse Geom-GCN out1_node_feature_label.txt, out1_graph_edges.txt and split npzs."""
    records: list[tuple[int, str, int]] = []
    with open(feat_label_path, "r", encoding="utf-8") as f:
        header = f.readline()
        _ = header
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            nid = int(parts[0])
            feat_str = parts[1].strip()
            lbl = int(parts[2])
            records.append((nid, feat_str, lbl))

    records.sort(key=lambda r: r[0])
    n_nodes = len(records)
    id_to_idx = {r[0]: idx for idx, r in enumerate(records)}

    sample_tokens = records[0][1].split(",") if records[0][1] else []
    is_dense_binary = len(sample_tokens) > 20 and all(t in ("0", "1") for t in sample_tokens[:50])

    if is_dense_binary and all(len(r[1].split(",")) == len(sample_tokens) for r in records[:20]):
        X_np = np.zeros((n_nodes, len(sample_tokens)), dtype=np.float32)
        for i, (_, feat_str, _) in enumerate(records):
            X_np[i] = np.fromstring(feat_str, sep=",", dtype=np.float32)
    else:
        # Sparse feature index format (e.g. Actor / film): active feature indices listed per row
        parsed_indices: list[list[int]] = []
        max_col = 0
        for _, feat_str, _ in records:
            if not feat_str:
                cols: list[int] = []
            else:
                cols = [int(tok) for tok in feat_str.split(",") if tok != ""]
                if cols:
                    max_col = max(max_col, max(cols))
            parsed_indices.append(cols)
        X_np = np.zeros((n_nodes, max_col + 1), dtype=np.float32)
        for i, cols in enumerate(parsed_indices):
            if cols:
                X_np[i, cols] = 1.0

    y_np = np.array([r[2] for r in records], dtype=np.int64)

    raw_edges_list: list[tuple[int, int]] = []
    with open(edges_path, "r", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                parts = line.split()
            u_raw, v_raw = int(parts[0]), int(parts[1])
            if u_raw in id_to_idx and v_raw in id_to_idx:
                raw_edges_list.append((id_to_idx[u_raw], id_to_idx[v_raw]))
    raw_edges = np.array(raw_edges_list, dtype=np.int64) if raw_edges_list else np.zeros((0, 2), dtype=np.int64)

    tr_list, va_list, te_list = [], [], []
    for sp_path in split_paths:
        with np.load(sp_path) as d:
            tr_list.append(d["train_mask"].astype(bool))
            va_list.append(d["val_mask"].astype(bool))
            te_list.append(d["test_mask"].astype(bool))

    return build_graph_dict(
        dataset_name,
        X_np,
        y_np,
        raw_edges,
        np.stack(tr_list, axis=0),
        np.stack(va_list, axis=0),
        np.stack(te_list, axis=0),
    )


def parse_platonov_npz(npz_path: Path, dataset_name: str) -> dict[str, Any]:
    """Parse Yandex/Platonov deduplicated heterophilous .npz archive."""
    with np.load(npz_path) as d:
        X_np = d["node_features"].astype(np.float32)
        y_np = d["node_labels"].astype(np.int64)
        edges = d["edges"].astype(np.int64)
        tr_masks = d["train_masks"].astype(bool)
        va_masks = d["val_masks"].astype(bool)
        te_masks = d["test_masks"].astype(bool)
    if tr_masks.shape[0] != X_np.shape[0] and tr_masks.shape[1] == X_np.shape[0]:
        pass
    elif tr_masks.shape[0] == X_np.shape[0] and tr_masks.shape[1] < tr_masks.shape[0]:
        tr_masks = tr_masks.T
        va_masks = va_masks.T
        te_masks = te_masks.T
    return build_graph_dict(dataset_name, X_np, y_np, edges, tr_masks, va_masks, te_masks)


def make_stratified_splits(
    y: np.ndarray,
    n_splits: int = 10,
    train_frac: float = 0.48,
    val_frac: float = 0.32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic stratified splits matching 48/32/20 Geom-GCN proportions."""
    n = len(y)
    classes = np.unique(y)
    tr_masks = np.zeros((n_splits, n), dtype=bool)
    va_masks = np.zeros((n_splits, n), dtype=bool)
    te_masks = np.zeros((n_splits, n), dtype=bool)
    for s in range(n_splits):
        rng = np.random.RandomState(100 + s)
        for c in classes:
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            n_tr = max(1, int(round(train_frac * len(idx))))
            n_va = max(1, int(round(val_frac * len(idx))))
            if n_tr + n_va >= len(idx):
                n_va = max(1, len(idx) - n_tr - 1)
            tr_masks[s, idx[:n_tr]] = True
            va_masks[s, idx[n_tr : n_tr + n_va]] = True
            te_masks[s, idx[n_tr + n_va :]] = True
    return tr_masks, va_masks, te_masks


def parse_shchur_npz(npz_path: Path, dataset_name: str, n_splits: int = 10) -> dict[str, Any]:
    """Parse Shchur gnn-benchmark sparse CSR .npz archive with 48/32/20 stratified splits."""
    with np.load(npz_path, allow_pickle=True) as d:
        adj = sp.csr_matrix(
            (d["adj_data"], d["adj_indices"], d["adj_indptr"]),
            shape=tuple(d["adj_shape"]),
        )
        attr = sp.csr_matrix(
            (d["attr_data"], d["attr_indices"], d["attr_indptr"]),
            shape=tuple(d["attr_shape"]),
        )
        X_np = attr.toarray().astype(np.float32)
        y_np = d["labels"].astype(np.int64)
    coo = adj.tocoo()
    edges = np.vstack([coo.row, coo.col]).T.astype(np.int64)
    tr_masks, va_masks, te_masks = make_stratified_splits(y_np, n_splits=n_splits)
    return build_graph_dict(dataset_name, X_np, y_np, edges, tr_masks, va_masks, te_masks)


def ensure_and_load_dataset(name: str, data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Download if needed and load one of the 8 real-world benchmark graphs."""
    if name in ("texas", "wisconsin", "cornell", "actor"):
        remote_name = "film" if name == "actor" else name
        ds_dir = data_dir / "geom_gcn" / remote_name
        feat_path = _download_file(
            f"{GEOM_GCN_RAW}/new_data/{remote_name}/out1_node_feature_label.txt",
            ds_dir / "out1_node_feature_label.txt",
        )
        edge_path = _download_file(
            f"{GEOM_GCN_RAW}/new_data/{remote_name}/out1_graph_edges.txt",
            ds_dir / "out1_graph_edges.txt",
        )
        split_paths: list[Path] = []
        for s in range(10):
            sp_file = f"{remote_name}_split_0.6_0.2_{s}.npz"
            split_paths.append(
                _download_file(f"{GEOM_GCN_RAW}/splits/{sp_file}", ds_dir / "splits" / sp_file)
            )
        return parse_geom_gcn_files(feat_path, edge_path, split_paths, name)

    if name in ("chameleon_filtered", "squirrel_filtered"):
        npz_path = _download_file(
            f"{PLATONOV_RAW}/{name}.npz",
            data_dir / "platonov" / f"{name}.npz",
        )
        return parse_platonov_npz(npz_path, name)

    if name in ("cora", "citeseer"):
        npz_path = _download_file(
            f"{SHCHUR_RAW}/{name}.npz",
            data_dir / "shchur" / f"{name}.npz",
        )
        return parse_shchur_npz(npz_path, name)

    raise ValueError(f"Unknown dataset: {name}")


def sparse_mean_agg(
    h: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    deg_inv: torch.Tensor,
) -> torch.Tensor:
    """Compute neighbor mean (W_mean @ h) via sparse index_add_; isolated nodes keep self."""
    out = torch.zeros_like(h)
    if src.numel() > 0:
        out.index_add_(0, src, h[dst])
        out = out * deg_inv.unsqueeze(-1)
    # Isolated nodes (deg_inv == 0) fall back to self so (h_nb - h) == 0 cleanly.
    isolated = (deg_inv == 0.0).unsqueeze(-1)
    return torch.where(isolated, h, out)


def sparse_dirichlet_energy(H: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> float:
    """Compute discrete Dirichlet energy 0.5 * sum_{(i,j) in E} ||H_i - H_j||^2."""
    if src.numel() == 0:
        return 0.0
    diff = H[src] - H[dst]
    return float(0.5 * torch.sum(diff * diff).item())


class RealMem4GraphModel(nn.Module):
    """Sparse real-graph GNN family matching parameter budgets across baselines."""

    def __init__(
        self,
        model_name: str,
        in_dim: int,
        hid_dim: int,
        out_dim: int,
        num_layers: int,
        *,
        alpha: float = STEP_ALPHA,
        beta: float = ANCHOR_BETA,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.num_layers = num_layers
        self.alpha = alpha
        self.beta = beta
        self.dropout = nn.Dropout(dropout)
        self.enc = nn.Linear(in_dim, hid_dim)
        self.head = nn.Linear(hid_dim, out_dim)
        if model_name == "FAGCN_Learned":
            # Exact algebraic decomposition of Linear(2*hid_dim, 1, bias=False)([h_u, h_v])
            self.att_src = nn.Linear(hid_dim, 1, bias=False)
            self.att_dst = nn.Linear(hid_dim, 1, bias=False)
        else:
            self.att_src = None
            self.att_dst = None

    def forward_features(
        self,
        X: torch.Tensor,
        edge_index: torch.Tensor,
        deg_inv: torch.Tensor,
        d_inv_sqrt: torch.Tensor,
        *,
        X_csr: torch.Tensor | None = None,
        W_mean_csr: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        x_proj = (torch.sparse.mm(X_csr, self.enc.weight.t()) + self.enc.bias) if X_csr is not None else self.enc(X)
        h0 = F.normalize(self.dropout(F.relu(x_proj)), p=2, dim=-1)
        h = h0
        src, dst = edge_index[0], edge_index[1]
        n = X.shape[0]
        mean_u = 0.0
        frac_rep = 0.0

        def agg(z: torch.Tensor) -> torch.Tensor:
            if W_mean_csr is not None:
                return torch.sparse.mm(W_mean_csr, z)
            return sparse_mean_agg(z, src, dst, deg_inv)

        if self.model_name == "MLP":
            return h0, h, 0.0, 0.0

        if self.model_name in ("Mem4GNN_AntiSync", "Mem4GNN_Signed", "Mem4GNN_Anchored"):
            u = torch.full((n, 1), 0.50, dtype=h.dtype, device=h.device)
            sign = 1.0 if self.model_name == "Mem4GNN_AntiSync" else -1.0
            use_anchor = self.model_name == "Mem4GNN_Anchored"
            for _ in range(self.num_layers):
                h_nb = agg(h)
                # W_mean @ (h - h_mean) == (W_mean @ h) - h_mean since every row of W_mean sums to 1.
                h_mean = h.mean(dim=0, keepdim=True)
                hc = h - h_mean
                hc_nb = h_nb - h_mean
                r_cos = torch.sum(
                    F.normalize(hc + 1e-8, p=2, dim=-1) * F.normalize(hc_nb + 1e-8, p=2, dim=-1),
                    dim=-1,
                    keepdim=True,
                )
                u = torch.clamp(u + DOUBT_KH * (sign * r_cos), 0.0, 1.0)
                w_pol = torch.tanh(math.pi * (0.5 - u)) + 0.01
                h_prop = h + self.alpha * w_pol * (h_nb - h)
                if use_anchor:
                    h_prop = (1.0 - self.beta) * h_prop + self.beta * h0
                h = F.normalize(h_prop, p=2, dim=-1)
            mean_u = float(u.mean().item())
            frac_rep = float((u > 0.5).float().mean().item())

        elif self.model_name == "GCN_Plain":
            for _ in range(self.num_layers):
                h = F.normalize(agg(h), p=2, dim=-1)

        elif self.model_name == "GCN_Res":
            for _ in range(self.num_layers):
                h_nb = agg(h)
                h = F.normalize(h + self.alpha * (h_nb - h), p=2, dim=-1)

        elif self.model_name == "FAGCN_Learned":
            assert self.att_src is not None and self.att_dst is not None
            norm_edge = d_inv_sqrt[src] * d_inv_sqrt[dst]
            for _ in range(self.num_layers):
                msg = torch.zeros_like(h)
                if src.numel() > 0:
                    s_i = self.att_src(h).squeeze(-1)
                    t_j = self.att_dst(h).squeeze(-1)
                    alpha_ij = torch.tanh(s_i[src] + t_j[dst]) * norm_edge
                    msg.index_add_(0, src, alpha_ij.unsqueeze(-1) * h[dst])
                h_prop = (1.0 - self.beta) * (h + self.alpha * msg) + self.beta * h0
                h = F.normalize(h_prop, p=2, dim=-1)
        else:
            raise ValueError(f"Unknown model: {self.model_name}")

        return h0, h, mean_u, frac_rep

    def forward(
        self,
        X: torch.Tensor,
        edge_index: torch.Tensor,
        deg_inv: torch.Tensor,
        d_inv_sqrt: torch.Tensor,
        *,
        X_csr: torch.Tensor | None = None,
        W_mean_csr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, h, _, _ = self.forward_features(
            X,
            edge_index,
            deg_inv,
            d_inv_sqrt,
            X_csr=X_csr,
            W_mean_csr=W_mean_csr,
        )
        return self.head(h)


def train_and_eval_split(
    data: dict[str, Any],
    model_name: str,
    num_layers: int,
    split_idx: int,
    *,
    epochs: int = EPOCHS,
    patience: int = PATIENCE,
) -> dict[str, float]:
    """Train one model on a single official/stratified train-val-test split."""
    torch.manual_seed(42 + split_idx)
    X: torch.Tensor = data["X"]
    X_csr: torch.Tensor | None = data.get("X_csr")  # type: ignore[assignment]
    W_mean_csr: torch.Tensor | None = data.get("W_mean_csr")  # type: ignore[assignment]
    y: torch.Tensor = data["y"]
    edge_index: torch.Tensor = data["edge_index"]
    deg_inv: torch.Tensor = data["deg_inv"]
    d_inv_sqrt: torch.Tensor = data["d_inv_sqrt"]

    tr = torch.tensor(data["train_masks"][split_idx], dtype=torch.bool)
    va = torch.tensor(data["val_masks"][split_idx], dtype=torch.bool)
    te = torch.tensor(data["test_masks"][split_idx], dtype=torch.bool)

    model = RealMem4GraphModel(
        model_name,
        int(data["n_feats"]),
        HID_DIM,
        int(data["n_classes"]),
        num_layers,
    )
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_val = -1.0
    best_state = None
    no_improve_checks = 0
    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(X, edge_index, deg_inv, d_inv_sqrt, X_csr=X_csr, W_mean_csr=W_mean_csr)
        loss = F.cross_entropy(logits[tr], y[tr])
        loss.backward()
        opt.step()

        if epoch == 0 or (epoch + 1) % 3 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_logits = model(X, edge_index, deg_inv, d_inv_sqrt, X_csr=X_csr, W_mean_csr=W_mean_csr)
                val_acc = float((val_logits[va].argmax(dim=-1) == y[va]).float().mean().item())
                if val_acc > best_val:
                    best_val = val_acc
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    no_improve_checks = 0
                else:
                    no_improve_checks += 3
                    if no_improve_checks >= patience:
                        break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        h0, h_fin, mean_u, frac_rep = model.forward_features(
            X, edge_index, deg_inv, d_inv_sqrt, X_csr=X_csr, W_mean_csr=W_mean_csr
        )
        logits = model.head(h_fin)
        test_acc = float((logits[te].argmax(dim=-1) == y[te]).float().mean().item())
        src, dst = edge_index[0], edge_index[1]
        e0 = sparse_dirichlet_energy(h0, src, dst)
        ef = sparse_dirichlet_energy(h_fin, src, dst)
        dirichlet_ratio = ef / max(e0, 1e-12)

    return {
        "test_acc": test_acc,
        "val_acc": best_val,
        "dirichlet_ratio": dirichlet_ratio,
        "mean_u": mean_u,
        "frac_repulsive": frac_rep,
        "n_params": float(n_params),
    }


def run_suite1_real_benchmark(datasets: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ordered = sorted(datasets.values(), key=lambda d: float(d["edge_h"]))
    for ds in ordered:
        n_splits = min(10, int(ds["train_masks"].shape[0]))
        for m in MODELS_SUITE1:
            res_list = [
                train_and_eval_split(ds, m, DEFAULT_LAYERS, s) for s in range(n_splits)
            ]
            accs = [r["test_acc"] for r in res_list]
            vals = [r["val_acc"] for r in res_list]
            dirs = [r["dirichlet_ratio"] for r in res_list]
            us = [r["mean_u"] for r in res_list]
            reps = [r["frac_repulsive"] for r in res_list]
            row = {
                "dataset": ds["name"],
                "n_nodes": ds["n_nodes"],
                "n_edges": ds["n_edges"],
                "n_feats": ds["n_feats"],
                "n_classes": ds["n_classes"],
                "edge_h": round(float(ds["edge_h"]), 5),
                "adj_h": round(float(ds["adj_h"]), 5),
                "feat_cos_h": round(float(ds["feat_cos_h"]), 5),
                "model": m,
                "n_params": int(res_list[0]["n_params"]),
                "test_acc_mean": round(float(np.mean(accs)), 5),
                "test_acc_std": round(float(np.std(accs, ddof=1)), 5),
                "val_acc_mean": round(float(np.mean(vals)), 5),
                "dirichlet_ratio_mean": round(float(np.mean(dirs)), 5),
                "mean_u": round(float(np.mean(us)), 5),
                "frac_repulsive": round(float(np.mean(reps)), 5),
            }
            rows.append(row)
        print(f"[Suite 1] {ds['name']} (h={ds['edge_h']:.3f}, adj_h={ds['adj_h']:.3f}) done", flush=True)

    csv_path = FIG_DIR / "p36_real_graphs_benchmark.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_suite2_real_depth(datasets: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ds_name in DEPTH_DATASETS:
        ds = datasets[ds_name]
        n_splits = min(DEPTH_SPLITS, int(ds["train_masks"].shape[0]))
        for depth in DEPTH_VALS:
            for m in MODELS_SUITE2:
                res_list = [
                    train_and_eval_split(ds, m, depth, s) for s in range(n_splits)
                ]
                accs = [r["test_acc"] for r in res_list]
                dirs = [r["dirichlet_ratio"] for r in res_list]
                us = [r["mean_u"] for r in res_list]
                rows.append(
                    {
                        "dataset": ds_name,
                        "edge_h": round(float(ds["edge_h"]), 5),
                        "depth_L": depth,
                        "model": m,
                        "test_acc_mean": round(float(np.mean(accs)), 5),
                        "test_acc_std": round(float(np.std(accs, ddof=1)), 5),
                        "dirichlet_ratio_mean": round(float(np.mean(dirs)), 5),
                        "mean_u": round(float(np.mean(us)), 5),
                    }
                )
        print(f"[Suite 2] {ds_name} depth sweep done", flush=True)

    csv_path = FIG_DIR / "p36_real_graphs_depth.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def make_figure(spec_rows: list[dict[str, Any]], depth_rows: list[dict[str, Any]]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.8))

    # Extract ordered datasets
    ds_order: list[str] = []
    ds_h: dict[str, float] = {}
    for r in spec_rows:
        dn = str(r["dataset"])
        if dn not in ds_h:
            ds_order.append(dn)
            ds_h[dn] = float(r["edge_h"])

    # Panel (a): Grouped test accuracy across 8 real datasets (ordered by edge_h)
    ax = axes[0, 0]
    plot_models = [
        ("MLP", "#6b7280"),
        ("GCN_Res", "#b91c1c"),
        ("Mem4GNN_Signed", "#2563eb"),
        ("Mem4GNN_Anchored", "#0f766e"),
        ("FAGCN_Learned", "#7c3aed"),
    ]
    x = np.arange(len(ds_order), dtype=float)
    width = 0.155
    for idx, (m, col) in enumerate(plot_models):
        offset = (idx - 2.0) * width
        sub = {(r["dataset"], r["model"]): r for r in spec_rows}
        means = [100.0 * float(sub[(dn, m)]["test_acc_mean"]) for dn in ds_order]
        stds = [100.0 * float(sub[(dn, m)]["test_acc_std"]) for dn in ds_order]
        ax.bar(x + offset, means, width, yerr=stds, label=m, color=col, alpha=0.88, capsize=2)
    short_labels = {
        "texas": "Texas",
        "wisconsin": "Wisc.",
        "actor": "Actor",
        "cornell": "Cornell",
        "squirrel_filtered": "Squir.(f)",
        "chameleon_filtered": "Cham.(f)",
        "citeseer": "CiteSeer",
        "cora": "Cora",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([f"{short_labels.get(d, d)}\n(h={ds_h[d]:.2f})" for d in ds_order], fontsize=8)
    ax.set_ylabel("Test accuracy (%)", fontsize=10)
    ax.set_title("(a) Real-world heterophily-to-homophily accuracy (L=4, 10 splits)", fontsize=11, fontweight="bold")
    ax.set_ylim(20, 100)
    ax.legend(fontsize=7.5, loc="upper left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Sign duality u(h) across the 8 real graphs
    ax = axes[0, 1]
    u_models = [
        ("Mem4GNN_Signed", "#2563eb", "o-", "Mem4GNN_Signed mean u"),
        ("Mem4GNN_Anchored", "#0f766e", "s--", "Mem4GNN_Anchored mean u"),
        ("Mem4GNN_AntiSync", "#d97706", "^-.", "Mem4GNN_AntiSync mean u (V6)"),
    ]
    sub = {(r["dataset"], r["model"]): r for r in spec_rows}
    xs = [ds_h[d] for d in ds_order]
    for m, col, fmt, lbl in u_models:
        ys = [float(sub[(d, m)]["mean_u"]) for d in ds_order]
        ax.plot(xs, ys, fmt, color=col, linewidth=2.0, markersize=6.5, label=lbl)
    ax.axhline(0.50, color="black", linestyle=":", linewidth=1.2, label="Polarity switch u = 0.5")
    ann_offsets = {
        "texas": (0.015, -0.055),
        "wisconsin": (-0.09, -0.075),
        "actor": (0.015, 0.025),
        "squirrel_filtered": (0.02, -0.025),
        "cora": (-0.09, 0.05),
    }
    for d, (dx, dy) in ann_offsets.items():
        u_val = float(sub[(d, "Mem4GNN_Signed")]["mean_u"])
        ax.annotate(short_labels[d], (ds_h[d], u_val), xytext=(ds_h[d] + dx, u_val + dy), fontsize=8)
    ax.set_xlabel("Real edge homophily h", fontsize=10)
    ax.set_ylabel("Final mean doubt u", fontsize=10)
    ax.set_title("(b) Zero-param polarity switching across real graphs", fontsize=11, fontweight="bold")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(0.0, 0.90)
    ax.legend(fontsize=8, loc="center right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel (c): Depth robustness on real heterophily (wisconsin & chameleon_filtered)
    ax = axes[1, 0]
    depth_styles = {
        "GCN_Res": ("#b91c1c", "s--"),
        "Mem4GNN_Signed": ("#2563eb", "o-"),
        "Mem4GNN_Anchored": ("#0f766e", "D-"),
        "FAGCN_Learned": ("#7c3aed", "^:"),
    }
    for m, (col, fmt) in depth_styles.items():
        w_rows = sorted([r for r in depth_rows if r["dataset"] == "wisconsin" and r["model"] == m], key=lambda z: int(z["depth_L"]))
        c_rows = sorted([r for r in depth_rows if r["dataset"] == "chameleon_filtered" and r["model"] == m], key=lambda z: int(z["depth_L"]))
        ax.plot(
            [int(r["depth_L"]) for r in w_rows],
            [100.0 * float(r["test_acc_mean"]) for r in w_rows],
            fmt,
            color=col,
            linewidth=2.0,
            label=f"{m} (Wisc.)",
        )
        ax.plot(
            [int(r["depth_L"]) for r in c_rows],
            [100.0 * float(r["test_acc_mean"]) for r in c_rows],
            fmt,
            color=col,
            alpha=0.45,
            linewidth=1.5,
            markersize=4.5,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(DEPTH_VALS)
    ax.set_xticklabels([str(v) for v in DEPTH_VALS])
    ax.set_xlabel("Propagation depth L", fontsize=10)
    ax.set_ylabel("Test accuracy (%)", fontsize=10)
    ax.set_title("(c) Depth stability on Wisconsin (solid) & Chameleon-f (faint)", fontsize=11, fontweight="bold")
    ax.set_ylim(25, 92)
    ax.legend(fontsize=7.5, loc="lower left", ncol=2, frameon=True)
    ax.grid(alpha=0.25)

    # Panel (d): Depth accuracy & Dirichlet energy on Cora (h ~ 0.81)
    ax = axes[1, 1]
    cora_styles = {
        "GCN_Plain": ("#9333ea", "v-."),
        "GCN_Res": ("#b91c1c", "s--"),
        "Mem4GNN_Signed": ("#2563eb", "o-"),
        "Mem4GNN_Anchored": ("#0f766e", "D-"),
        "FAGCN_Learned": ("#7c3aed", "^:"),
    }
    ax2 = ax.twinx()
    for m, (col, fmt) in cora_styles.items():
        c_rows = sorted([r for r in depth_rows if r["dataset"] == "cora" and r["model"] == m], key=lambda z: int(z["depth_L"]))
        ls_x = [int(r["depth_L"]) for r in c_rows]
        ax.plot(ls_x, [100.0 * float(r["test_acc_mean"]) for r in c_rows], fmt, color=col, linewidth=2.0, label=m)
        if m in ("GCN_Plain", "Mem4GNN_Signed", "Mem4GNN_Anchored"):
            ax2.plot(
                ls_x,
                [float(r["dirichlet_ratio_mean"]) for r in c_rows],
                ":",
                color=col,
                alpha=0.55,
                linewidth=1.6,
            )
    ax.set_xscale("log", base=2)
    ax.set_xticks(DEPTH_VALS)
    ax.set_xticklabels([str(v) for v in DEPTH_VALS])
    ax.set_xlabel("Propagation depth L", fontsize=10)
    ax.set_ylabel("Cora test accuracy (%)", fontsize=10)
    ax2.set_ylabel("Normalized Dirichlet energy (dotted)", fontsize=9, color="#374151")
    ax2.set_yscale("log")
    ax.set_title("(d) Real homophilic control: Cora depth & Dirichlet energy", fontsize=11, fontweight="bold")
    ax.set_ylim(30, 95)
    ax.legend(fontsize=7.5, loc="lower left", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout(pad=1.6)
    out_png = FIG_DIR / "p36_v7_real_heterophilic_gnn.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return out_png


def _load_csv(path: Path, float_cols: tuple[str, ...]) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        rows: list[dict[str, Any]] = list(csv.DictReader(f))
    for r in rows:
        for c in float_cols:
            if c in r and r[c] != "":
                r[c] = float(r[c])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="P36 Real-World Heterophilic GNN Benchmark")
    parser.add_argument("--download-only", action="store_true", help="Fetch and validate all 8 real datasets")
    parser.add_argument("--replot", action="store_true", help="Regenerate figure from existing CSVs")
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if args.replot:
        spec_rows = _load_csv(
            FIG_DIR / "p36_real_graphs_benchmark.csv",
            ("edge_h", "adj_h", "feat_cos_h", "test_acc_mean", "test_acc_std", "val_acc_mean", "dirichlet_ratio_mean", "mean_u", "frac_repulsive"),
        )
        depth_rows = _load_csv(
            FIG_DIR / "p36_real_graphs_depth.csv",
            ("edge_h", "depth_L", "test_acc_mean", "test_acc_std", "dirichlet_ratio_mean", "mean_u"),
        )
        png = make_figure(spec_rows, depth_rows)
        print(f"P36 replot saved to {png}")
        return

    datasets = {name: ensure_and_load_dataset(name) for name in ALL_DATASETS}
    for name in ALL_DATASETS:
        ds = datasets[name]
        print(
            f"Loaded {name:18s} | N={ds['n_nodes']:4d} E={ds['n_edges']:5d} "
            f"F={ds['n_feats']:4d} C={ds['n_classes']} | edge_h={ds['edge_h']:.3f} adj_h={ds['adj_h']:.3f}"
        )
    if args.download_only:
        print("All 8 real datasets cached and verified.")
        return

    spec_rows = run_suite1_real_benchmark(datasets)
    depth_rows = run_suite2_real_depth(datasets)
    png = make_figure(spec_rows, depth_rows)
    print(f"P36 complete. Figure saved to {png}")


if __name__ == "__main__":
    main()
