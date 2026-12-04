"""
Offline unit & consistency tests for Mem4ristor P6 real-world heterophilic GNN benchmark (p36).

Zero network access: uses synthetic local fixtures and checks the generated p36 CSV artifacts.
"""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import p36_v7_real_heterophilic_gnn as p36


def test_sparse_mean_agg_matches_dense_and_handles_isolated() -> None:
    """sparse_mean_agg matches dense W_mean @ h and keeps isolated nodes equal to self."""
    raw_edges = np.array([[0, 1], [1, 2], [2, 0]], dtype=np.int64)
    # Node 3 is isolated
    src_np, dst_np = p36._symmetrize_edges(raw_edges, n_nodes=4)
    deg_np = np.bincount(src_np, minlength=4).astype(np.float32)
    deg_inv = torch.tensor(np.where(deg_np > 0, 1.0 / np.maximum(deg_np, 1.0), 0.0), dtype=torch.float32)

    adj = np.zeros((4, 4), dtype=np.float32)
    adj[src_np, dst_np] = 1.0
    W_mean = np.zeros_like(adj)
    for i in range(4):
        if deg_np[i] > 0:
            W_mean[i] = adj[i] / deg_np[i]
        else:
            W_mean[i, i] = 1.0

    torch.manual_seed(0)
    h = torch.randn(4, 8)
    edge_index = torch.tensor(np.vstack([src_np, dst_np]), dtype=torch.long)
    out_sparse = p36.sparse_mean_agg(h, edge_index[0], edge_index[1], deg_inv)
    out_csr = torch.sparse.mm(p36.build_w_mean_csr(edge_index[0], edge_index[1], deg_inv, 4), h)
    out_dense = torch.tensor(W_mean) @ h

    assert torch.allclose(out_sparse, out_dense, atol=1e-6)
    assert torch.allclose(out_csr, out_dense, atol=1e-6)
    assert torch.allclose(out_sparse[3], h[3], atol=1e-6)


def test_real_graph_parsers_geom_gcn_and_npz(tmp_path: Path) -> None:
    """Offline parsers handle dense WebKB, sparse Actor, Platonov npz, and Shchur CSR npz."""
    # 1. Dense WebKB format
    web_dir = tmp_path / "webkb"
    web_dir.mkdir()
    feat_file = web_dir / "out1_node_feature_label.txt"
    feat_rows = ["node_id\tfeature\tlabel"]
    for i in range(6):
        vec = ["0"] * 24
        vec[i * 3] = "1"
        feat_rows.append(f"{i}\t{','.join(vec)}\t{i % 2}")
    feat_file.write_text("\n".join(feat_rows) + "\n", encoding="utf-8")

    edge_file = web_dir / "out1_graph_edges.txt"
    edge_file.write_text(
        "from_node_id\tto_node_id\n0\t1\n1\t0\n1\t1\n2\t3\n4\t5\n",
        encoding="utf-8",
    )
    sp0 = web_dir / "split0.npz"
    np.savez(
        sp0,
        train_mask=np.array([1, 1, 0, 0, 0, 0], dtype=bool),
        val_mask=np.array([0, 0, 1, 1, 0, 0], dtype=bool),
        test_mask=np.array([0, 0, 0, 0, 1, 1], dtype=bool),
    )
    ds_web = p36.parse_geom_gcn_files(feat_file, edge_file, [sp0], "tiny_web")
    assert ds_web["n_nodes"] == 6
    assert ds_web["n_edges"] == 3  # self-loop (1,1) stripped; undirected unique edges = 3
    src, dst = ds_web["edge_index"][0].numpy(), ds_web["edge_index"][1].numpy()
    assert not np.any(src == dst)
    assert abs(ds_web["edge_h"] - 0.0) < 1e-9

    # 2. Sparse index format (Actor / film style)
    act_dir = tmp_path / "actor"
    act_dir.mkdir()
    act_feat = act_dir / "out1_node_feature_label.txt"
    act_feat.write_text(
        "node_id\tfeature\tlabel\n"
        "0\t0,5,12\t0\n"
        "1\t1,12\t1\n"
        "2\t5,30\t2\n"
        "3\t\t0\n",
        encoding="utf-8",
    )
    act_edge = act_dir / "out1_graph_edges.txt"
    act_edge.write_text("from_node_id\tto_node_id\n0\t1\n2\t3\n", encoding="utf-8")
    sp_a = act_dir / "split0.npz"
    np.savez(
        sp_a,
        train_mask=np.array([1, 1, 0, 0], dtype=bool),
        val_mask=np.array([0, 0, 1, 0], dtype=bool),
        test_mask=np.array([0, 0, 0, 1], dtype=bool),
    )
    ds_act = p36.parse_geom_gcn_files(act_feat, act_edge, [sp_a], "tiny_actor")
    assert ds_act["n_feats"] == 31
    assert torch.all(torch.isfinite(ds_act["X"]))

    # 3. Platonov npz format
    plat_npz = tmp_path / "cham.npz"
    np.savez(
        plat_npz,
        node_features=np.eye(6, dtype=np.float32),
        node_labels=np.array([0, 0, 1, 1, 2, 2], dtype=np.int64),
        edges=np.array([[0, 1], [2, 3], [4, 5]], dtype=np.int64),
        train_masks=np.ones((2, 6), dtype=bool),
        val_masks=np.zeros((2, 6), dtype=bool),
        test_masks=np.zeros((2, 6), dtype=bool),
    )
    ds_plat = p36.parse_platonov_npz(plat_npz, "tiny_cham")
    assert abs(ds_plat["edge_h"] - 1.0) < 1e-9

    # 4. Shchur CSR npz format
    adj_csr = sp.csr_matrix(np.array([
        [0, 1, 0, 0, 0, 0],
        [1, 0, 1, 0, 0, 0],
        [0, 1, 0, 1, 0, 0],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1],
        [0, 0, 0, 0, 1, 0],
    ], dtype=np.float32))
    attr_csr = sp.csr_matrix(np.eye(6, dtype=np.float32))
    sh_npz = tmp_path / "cora_tiny.npz"
    np.savez(
        sh_npz,
        adj_data=adj_csr.data,
        adj_indices=adj_csr.indices,
        adj_indptr=adj_csr.indptr,
        adj_shape=adj_csr.shape,
        attr_data=attr_csr.data,
        attr_indices=attr_csr.indices,
        attr_indptr=attr_csr.indptr,
        attr_shape=attr_csr.shape,
        labels=np.array([0, 0, 0, 1, 1, 1], dtype=np.int64),
    )
    ds_sh = p36.parse_shchur_npz(sh_npz, "tiny_cora", n_splits=3)
    assert ds_sh["train_masks"].shape == (3, 6)
    assert abs(ds_sh["edge_h"] - 0.8) < 1e-9


def test_mem4gnn_anchored_forward_zero_extra_params() -> None:
    """Mem4GNN_Anchored preserves identical parameter count vs MLP/GCN_Res/Mem4GNN_Signed."""
    in_dim, hid_dim, out_dim = 16, 32, 5
    p_mlp = sum(p.numel() for p in p36.RealMem4GraphModel("MLP", in_dim, hid_dim, out_dim, 4).parameters())
    p_gcn = sum(p.numel() for p in p36.RealMem4GraphModel("GCN_Res", in_dim, hid_dim, out_dim, 4).parameters())
    p_sig = sum(p.numel() for p in p36.RealMem4GraphModel("Mem4GNN_Signed", in_dim, hid_dim, out_dim, 4).parameters())
    m_anc = p36.RealMem4GraphModel("Mem4GNN_Anchored", in_dim, hid_dim, out_dim, 4)
    p_anc = sum(p.numel() for p in m_anc.parameters())
    p_fag = sum(p.numel() for p in p36.RealMem4GraphModel("FAGCN_Learned", in_dim, hid_dim, out_dim, 4).parameters())

    assert p_mlp == p_gcn == p_sig == p_anc
    assert p_fag == p_anc + 2 * hid_dim

    x = torch.randn(10, in_dim)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], dtype=torch.long)
    deg_inv = torch.tensor([1.0, 1.0, 1.0, 1.0] + [0.0] * 6, dtype=torch.float32)
    d_inv_sqrt = deg_inv.clone()
    logits = m_anc(x, edge_index, deg_inv, d_inv_sqrt)
    assert logits.shape == (10, out_dim)
    assert torch.all(torch.isfinite(logits))
    logits.sum().backward()
    assert all(p.grad is not None and torch.all(torch.isfinite(p.grad)) for p in m_anc.parameters())


def test_p36_real_benchmark_csvs_complete_and_consistent() -> None:
    """Generated p36 benchmark and depth CSVs exist cleanly with all 8 real datasets & valid ranges."""
    bench_csv = ROOT / "figures" / "p36_real_graphs_benchmark.csv"
    depth_csv = ROOT / "figures" / "p36_real_graphs_depth.csv"
    assert bench_csv.is_file(), f"Missing {bench_csv}"
    assert depth_csv.is_file(), f"Missing {depth_csv}"

    with open(bench_csv, "r", encoding="utf-8") as f:
        bench_rows = list(csv.DictReader(f))
    with open(depth_csv, "r", encoding="utf-8") as f:
        depth_rows = list(csv.DictReader(f))

    assert len(bench_rows) == 8 * 7  # 8 real graphs x 7 models
    datasets = {r["dataset"] for r in bench_rows}
    assert datasets == set(p36.ALL_DATASETS)
    hs = [float(r["edge_h"]) for r in bench_rows]
    assert min(hs) < 0.25 and max(hs) > 0.70
    for r in bench_rows:
        acc = float(r["test_acc_mean"])
        assert 0.0 <= acc <= 1.0

    assert len(depth_rows) == 3 * len(p36.DEPTH_VALS) * len(p36.MODELS_SUITE2)
