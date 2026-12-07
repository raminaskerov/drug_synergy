#!/usr/bin/env python3
"""
Reproducible 5-split 256-d Simplex NNLS evaluation for DeepSynBa models on locked_almanac_split_v1:
  - Normal DSB (40.9M)
  - OHE DSB (40.5M)
  - Pretrain+FT 40.9M (free & anchor)
  - Pretrain+FT 12.1M (MoLFormer)

Evaluates all 5 splits: LPO, LCO, LODO, LDO, and LDCO (explicit bilinear drug x cell NNLS),
plus the A->B->C->D sign-cancellation decomposition and 256-d biological alignment check.

Outputs:
  - results/locked_rep_approx_256d_results.csv
  - results/nnls_decomposition_summary.json
"""
import argparse
import importlib.util
import json
import math
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import nnls
from scipy.spatial.distance import cdist, pdist
from scipy.stats import pearsonr, spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compute_weights(X_all: np.ndarray, tr_idx: np.ndarray, query_idx: np.ndarray, method: str, param=None):
    Xtr_raw = X_all[tr_idx].astype(np.float64)
    Xq_raw = X_all[query_idx].astype(np.float64)
    mu = Xtr_raw.mean(axis=0, keepdims=True)
    Xtr_c = Xtr_raw - mu
    Xq_c = Xq_raw - mu
    Xtr_cn = Xtr_c / np.maximum(np.linalg.norm(Xtr_c, axis=1, keepdims=True), 1e-12)
    Xq_cn = Xq_c / np.maximum(np.linalg.norm(Xq_c, axis=1, keepdims=True), 1e-12)

    n_q, n_tr = len(query_idx), len(tr_idx)
    W = np.zeros((n_q, n_tr), dtype=np.float32)

    if method == "train_mean":
        W[:] = 1.0 / n_tr
    elif method == "nnls_simplex":
        # Shift-invariant simplex NNLS: min_{w>=0, sum(w)=1} ||Xtr^T w - xq||^2
        lam = 1e3 * float(np.sqrt(np.mean(Xtr_c ** 2)) * math.sqrt(Xtr_c.shape[1]))
        A = np.vstack([Xtr_c.T, np.full((1, n_tr), lam, dtype=np.float64)])
        for i in range(n_q):
            b = np.concatenate([Xq_c[i], [lam]])
            w, _ = nnls(A, b)
            s = float(w.sum())
            W[i] = (w / s) if s > 1e-12 else (1.0 / n_tr)
    elif method == "nnls_raw":
        for i in range(n_q):
            w, _ = nnls(Xtr_raw.T, Xq_raw[i])
            s = float(w.sum())
            W[i] = (w / s) if s > 1e-12 else (1.0 / n_tr)
    elif method == "softmax":
        tau = float(param)
        sims = Xq_cn @ Xtr_cn.T
        logits = (sims - sims.max(axis=1, keepdims=True)) / tau
        ex = np.exp(logits)
        W = (ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
    elif method == "topk":
        k = int(param)
        sims = Xq_cn @ Xtr_cn.T
        for i in range(n_q):
            top = np.argsort(sims[i])[::-1][:k]
            W[i, top] = 1.0 / k
    else:
        raise ValueError(f"Unknown method: {method}")
    return W


def apply_embedding_approx(
    H_native: np.ndarray,
    tr_d: np.ndarray,
    unseen_d: np.ndarray,
    tr_c: np.ndarray,
    unseen_c: np.ndarray,
    W_drug: np.ndarray,
    W_cell: np.ndarray,
) -> np.ndarray:
    """
    Build unified 101 x 60 x 256 grid covering all 5 splits:
      - (seen drug,   seen cell)   -> exact native H[d, c]                 (LPO)
      - (unseen drug, seen cell)   -> sum_t W_drug[q, t] * H[tr_d[t], c]   (LODO, LDO)
      - (seen drug,   unseen cell) -> sum_s W_cell[r, s] * H[d, tr_c[s]]   (LCO)
      - (unseen drug, unseen cell) -> bilinear sum_{t,s} W_drug[q,t]*W_cell[r,s]*H[tr_d[t], tr_c[s]] (LDCO)
    """
    H = H_native.copy()
    # Unseen drug x seen cell
    H[np.ix_(unseen_d, tr_c)] = np.einsum("qt,tsd->qsd", W_drug, H_native[np.ix_(tr_d, tr_c)])
    # Seen drug x unseen cell
    H[np.ix_(tr_d, unseen_c)] = np.einsum("rs,tsd->trd", W_cell, H_native[np.ix_(tr_d, tr_c)])
    # Unseen drug x unseen cell (bilinear interpolation)
    H[np.ix_(unseen_d, unseen_c)] = np.einsum("qt,rs,tsd->qrd", W_drug, W_cell, H_native[np.ix_(tr_d, tr_c)])
    return H


def calc_bliss_batch(M):
    s1 = M[:, 1:, 0:1] / 100.0
    s2 = M[:, 0:1, 1:] / 100.0
    return (s1 * s2 * 100.0 - M[:, 1:, 1:]).mean(axis=(1, 2))


def eval_metrics(yt, yp):
    yt_f = yt.ravel().astype(np.float64)
    yp_f = yp.ravel().astype(np.float64)
    mse = float(np.mean((yp_f - yt_f) ** 2))
    var = float(np.mean((yt_f - yt_f.mean()) ** 2))
    r2_4 = 1.0 - mse / max(var, 1e-12)
    pcc_4 = float(pearsonr(yt_f, yp_f)[0]) if np.std(yp_f) > 1e-8 else 0.0

    mt = np.concatenate([yt[:, 1:, 0], yt[:, 0, 1:]], axis=1).ravel().astype(np.float64)
    mp = np.concatenate([yp[:, 1:, 0], yp[:, 0, 1:]], axis=1).ravel().astype(np.float64)
    m_mse = float(np.mean((mp - mt) ** 2))
    m_var = float(np.mean((mt - mt.mean()) ** 2))
    mono_r2 = 1.0 - m_mse / max(m_var, 1e-12)
    mono_r = float(pearsonr(mt, mp)[0]) if np.std(mp) > 1e-8 else 0.0

    t3 = yt[:, 1:, 1:].ravel().astype(np.float64)
    p3 = yp[:, 1:, 1:].ravel().astype(np.float64)
    rmse_3 = math.sqrt(float(np.mean((p3 - t3) ** 2)))

    bt, bp = calc_bliss_batch(yt), calc_bliss_batch(yp)
    bliss_r = float(pearsonr(bt, bp)[0]) if np.std(bp) > 1e-8 else 0.0

    return {
        "n": int(len(yt)),
        "rmse_4x4": round(math.sqrt(mse), 3),
        "r2_4x4": round(r2_4, 4),
        "r_4x4": round(pcc_4, 4),
        "rmse_3x3": round(rmse_3, 3),
        "mono_rmse": round(math.sqrt(m_mse), 3),
        "mono_r2": round(mono_r2, 4),
        "mono_r": round(mono_r, 4),
        "bliss_r": round(bliss_r, 4),
    }


@torch.no_grad()
def build_H_grid(model, X_drug_in: np.ndarray, X_cell_in: np.ndarray):
    model.eval()
    N_d, N_c = X_drug_in.shape[0], X_cell_in.shape[0]
    Xd = torch.from_numpy(X_drug_in.astype(np.float32))
    Xc = torch.from_numpy(X_cell_in.astype(np.float32))
    H = np.empty((N_d, N_c, 256), dtype=np.float32)
    for ci in range(N_c):
        c_rep = Xc[ci].unsqueeze(0).expand(N_d, -1)
        # Official DeepSynBa concatenates [cell, drug]
        H[:, ci, :] = model.drug_cell_agg(torch.cat([c_rep, Xd], dim=1)).numpy()
    return H


@torch.no_grad()
def predict_from_H_12m(model, H_grid, d1_i, d2_i, c_i, x1_uM, x2_uM, batch_size=4096):
    model.eval()
    N = len(d1_i)
    preds = np.empty((N, 4, 4), dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        h1 = torch.from_numpy(H_grid[d1_i[s:e], c_i[s:e]])
        h2 = torch.from_numpy(H_grid[d2_i[s:e], c_i[s:e]])
        mv = torch.cat([h1, h2], dim=1)
        out = {k: model.predictors[k](mv).unsqueeze(2) for k in model.TARGET_ACTS}
        b = e - s
        x1_grid = x1_uM[s:e].reshape(b, 4, 1).expand(b, 4, 4)
        x2_grid = x2_uM[s:e].reshape(b, 1, 4).expand(b, 4, 4)
        y = model.synba_likelihood_2d(
            x1_grid, x2_grid,
            out["e1_mean"], out["e2_mean"], out["e3_mean"],
            out["logC1_mean"], out["logC2_mean"],
            out["h1_mean"], out["h2_mean"], out["alpha_mean"],
        )
        b1 = model.bias_predictor1(mv).reshape(b, 4, 1).expand(b, 4, 4)
        b2 = model.bias_predictor2(mv).reshape(b, 1, 4).expand(b, 4, 4)
        preds[s:e] = (y + b1 * x1_grid + b2 * x2_grid).numpy()
    return preds


@torch.no_grad()
def predict_from_H_40m(model, H_grid, d1_i, d2_i, c_i, x1_uM, x2_uM, batch_size=2048):
    model.eval()
    N = len(d1_i)
    preds = np.empty((N, 4, 4), dtype=np.float32)
    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        h1 = torch.from_numpy(H_grid[d1_i[s:e], c_i[s:e]])
        h2 = torch.from_numpy(H_grid[d2_i[s:e], c_i[s:e]])
        mv = torch.cat([h1, h2], dim=1)
        out = {k: model.predictors[k](mv) for k in model.target_keys}
        b = e - s
        x1_grid = x1_uM[s:e].reshape(b, 4, 1).expand(b, 4, 4)
        x2_grid = x2_uM[s:e].reshape(b, 1, 4).expand(b, 4, 4)
        b1 = model.bias_predictor1(mv).reshape(b, 4, 1).expand(b, 4, 4)
        b2 = model.bias_predictor2(mv).reshape(b, 1, 4).expand(b, 4, 4)
        bias = b1 * x1_grid + b2 * x2_grid
        e_0 = 100.0
        lx1 = (x1_grid + 1e-6).log()
        lx2 = (x2_grid + 1e-6).log()
        e1 = out["e1_mean"].unsqueeze(2)
        e2 = out["e2_mean"].unsqueeze(2)
        e3 = out["e3_mean"].unsqueeze(2)
        lc1 = out["logC1_mean"].unsqueeze(2)
        lc2 = out["logC2_mean"].unsqueeze(2)
        h_1 = out["h1_mean"].unsqueeze(2)
        h_2 = out["h2_mean"].unsqueeze(2)
        al = out["alpha_mean"].unsqueeze(2)
        tA = lc1 * h_1 + lc2 * h_2
        tB = lx1 * h_1 + lc2 * h_2
        tC = lc1 * h_1 + lx2 * h_2
        tD = lx1 * h_1 + lx2 * h_2
        m = torch.maximum(torch.maximum(tA, tB), torch.maximum(tC, tD))
        eA = torch.exp(tA - m)
        eB = torch.exp(tB - m)
        eC = torch.exp(tC - m)
        eD = torch.exp(tD - m) * al
        y = (eA * e_0 + eB * e1 * e_0 + eC * e2 * e_0 + eD * e3 * e_0) / (eA + eB + eC + eD)
        preds[s:e] = (y + bias).numpy()
    return preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=os.environ.get("SYN_DATA_DIR", str(REPO_ROOT.parent)))
    parser.add_argument("--dsb-repo", type=str, default=None)
    parser.add_argument("--ckpt-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "results"))
    parser.add_argument("--all-methods", action="store_true", help="Also run NNLS (Raw), Softmax tau=0.10, Top-5 kNN")
    args = parser.parse_args()

    t0 = time.time()
    data_dir = Path(args.data_dir)
    dsb_repo = Path(args.dsb_repo) if args.dsb_repo else (data_dir / "DeepSynBa")
    dsb_data = dsb_repo / "data/data"
    ckpt_dir = Path(args.ckpt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mod_ohe = load_module("train_dsb_40m_ohe", SCRIPTS_DIR / "05_train_dsb_40m_ohe.py")
    mod_12m = load_module("train_dsb_12m", SCRIPTS_DIR / "04b_train_dsb_12m.py")
    build_official_dsb = mod_ohe.build_official_dsb
    DeepSynBaSoftplus = mod_12m.DeepSynBaSoftplus

    with open(REPO_ROOT / "results/locked_almanac_split_v1.json") as f:
        man = json.load(f)
    split_df = pd.read_parquet(data_dir / "dsb_pretrain_study/locked_almanac_split_v1.parquet")

    master_emb_raw = np.load(data_dir / "all_drugs_molformer_master.npz")["embeddings"].astype(np.float32)
    gex_df = pd.read_csv(dsb_data / "features/NCI-60_landmark_gex.csv", index_col=0).fillna(0.0)

    all_drugs = sorted(man["entities"]["drug_to_master_idx"].keys())
    alm_master_idx = np.array([man["entities"]["drug_to_master_idx"][d] for d in all_drugs], dtype=np.int32)
    master2alm = {int(m): i for i, m in enumerate(alm_master_idx)}
    d2i = {d: i for i, d in enumerate(all_drugs)}

    all_cells = sorted(man["entities"]["cell_to_gex_col"].keys())
    c2i = {c: i for i, c in enumerate(all_cells)}

    X_drug_raw = master_emb_raw[alm_master_idx]
    X_cell_gex = np.stack([gex_df[man["entities"]["cell_to_gex_col"][c]].values.astype(np.float32) for c in all_cells])
    X_drug_ohe = np.eye(len(all_drugs), dtype=np.float32)
    X_cell_ohe = np.eye(len(all_cells), dtype=np.float32)

    tr_d = np.array([i for i, d in enumerate(all_drugs) if d in set(man["entities"]["train_drugs"])], dtype=np.int64)
    te_d = np.array([i for i, d in enumerate(all_drugs) if d in set(man["entities"]["test_drugs"])], dtype=np.int64)
    unseen_d = np.array([i for i, d in enumerate(all_drugs) if d not in set(man["entities"]["train_drugs"])], dtype=np.int64)
    tr_c = np.array([i for i, c in enumerate(all_cells) if c in set(man["entities"]["train_cells"])], dtype=np.int64)
    unseen_c = np.array([i for i, c in enumerate(all_cells) if c not in set(man["entities"]["train_cells"])], dtype=np.int64)

    with open(dsb_data / "nci_synergy_dose_response.pickle", "rb") as f:
        pkl = pickle.load(f)

    # Biological monotherapy matrix (101 x 60) for encoding geometry audit
    bio_sum = np.zeros((len(all_drugs), len(all_cells)), dtype=np.float64)
    bio_cnt = np.zeros((len(all_drugs), len(all_cells)), dtype=np.float64)
    for d1, d2, c in zip(split_df["drug1"], split_df["drug2"], split_df["cell"]):
        mat = pkl[f"{d1}_{d2}_{c}"]["matrix"]
        ci = c2i[c]
        bio_sum[d2i[d1], ci] += mat[1:, 0].mean()
        bio_cnt[d2i[d1], ci] += 1
        bio_sum[d2i[d2], ci] += mat[0, 1:].mean()
        bio_cnt[d2i[d2], ci] += 1
    Y_bio = np.where(bio_cnt > 0, bio_sum / np.maximum(bio_cnt, 1), np.nan)
    cm = np.nanmean(Y_bio, axis=0)
    inds = np.where(np.isnan(Y_bio))
    Y_bio[inds] = np.take(cm, inds[1])

    split_specs = [
        ("LPO",  "TestUnseenPair"),
        ("LCO",  "TestUnseenCell"),
        ("LODO", "TestUnseenDrug1"),
        ("LDO",  "TestUnseenDrugBoth"),
        ("LDCO", "TestUnseenDrugAndCell"),
    ]
    split_data = {}
    for short, tag in split_specs:
        sub = split_df[split_df["split_tag"] == tag].reset_index(drop=True)
        N = len(sub)
        d1_i = np.array([master2alm[int(m)] for m in sub["drug1_master_idx"].values], dtype=np.int64)
        d2_i = np.array([master2alm[int(m)] for m in sub["drug2_master_idx"].values], dtype=np.int64)
        ci_i = np.array([c2i[c] for c in sub["cell"].values], dtype=np.int64)
        y = np.empty((N, 4, 4), dtype=np.float32)
        x1 = np.empty((N, 4), dtype=np.float32)
        x2 = np.empty((N, 4), dtype=np.float32)
        for i, (a, b, c) in enumerate(zip(sub["drug1"], sub["drug2"], sub["cell"])):
            rec = pkl[f"{a}_{b}_{c}"]
            y[i] = rec["matrix"].astype(np.float32)
            x1[i] = np.asarray(rec["x1_dose"], dtype=np.float32) * 1e6
            x2[i] = np.asarray(rec["x2_dose"], dtype=np.float32) * 1e6
        split_data[short] = {
            "d1": d1_i, "d2": d2_i, "c": ci_i,
            "y": y, "x1": torch.from_numpy(x1), "x2": torch.from_numpy(x2),
        }
    del pkl

    methods = [
        ("Direct (native)",  "direct",       None),
        ("Train-Mean",       "train_mean",   None),
        ("NNLS (Simplex)",   "nnls_simplex", None),
    ]
    if args.all_methods:
        methods += [
            ("NNLS (Raw)",       "nnls_raw",     None),
            ("Softmax tau=0.10", "softmax",      0.10),
            ("Top-5 kNN",        "topk",         5),
        ]

    W_drug, W_cell = {}, {}
    for m_label, m_code, param in methods:
        if m_code != "direct":
            W_drug[m_label] = compute_weights(X_drug_raw, tr_d, unseen_d, m_code, param)
            W_cell[m_label] = compute_weights(X_cell_gex, tr_c, unseen_c, m_code, param)
            ne_d = float((1.0 / np.sum(W_drug[m_label] ** 2, axis=1)).mean())
            ne_c = float((1.0 / np.sum(W_cell[m_label] ** 2, axis=1)).mean())
            print(f"Weights {m_label:18s} | Drug N_eff={ne_d:5.1f}/71 | Cell N_eff={ne_c:4.1f}/44", flush=True)

    model_specs = [
        ("Normal DSB (40.9M)",         "40m_real", ckpt_dir / "dsb_40m/normal_dsb_best.pt"),
        ("OHE DSB (40.5M)",            "40m_ohe",  ckpt_dir / "dsb_40m/ohe_ohe_best_val_lodo.pt"),
        ("Pretrain+FT 40.9M (free)",   "40m_real", ckpt_dir / "dsb_40m/free_ft_best.pt"),
        ("Pretrain+FT 40.9M (anchor)", "40m_real", ckpt_dir / "dsb_40m/anchored_ft_best.pt"),
        ("Pretrain+FT 12.1M (ep05)",   "12m_real", ckpt_dir / "dsb_12m_and_decoupled/molformer_12m_ft.pt"),
    ]

    rows = []
    H_cache = {}
    model_norm = None

    for name, arch, ckpt_path in model_specs:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model_state"] if "model_state" in ck else ck
        ep = ck.get("best_epoch", ck.get("epoch", -1))

        if arch == "40m_real":
            model = build_official_dsb(dsb_repo, 768, 976)
            model.load_state_dict(sd)
            H_native = build_H_grid(model, X_drug_raw, X_cell_gex)
            pred_fn = predict_from_H_40m
            if name == "Normal DSB (40.9M)":
                model_norm = model
        elif arch == "40m_ohe":
            model = build_official_dsb(dsb_repo, len(all_drugs), len(all_cells))
            model.load_state_dict(sd)
            H_native = build_H_grid(model, X_drug_ohe, X_cell_ohe)
            pred_fn = predict_from_H_40m
        elif arch == "12m_real":
            model = DeepSynBaSoftplus(drug_dim=768, gene_dim=976)
            model.load_state_dict(sd)
            emb_mean = np.asarray(ck["emb_mean"], dtype=np.float32)
            emb_std = np.asarray(ck["emb_std"], dtype=np.float32)
            H_native = build_H_grid(model, ((X_drug_raw - emb_mean) / emb_std).astype(np.float32), X_cell_gex)
            pred_fn = predict_from_H_12m
        else:
            raise ValueError(arch)

        H_cache[name] = H_native
        print(f"\n=== {name} (ep={ep}) ===", flush=True)
        lpo_cached_met = None

        for m_label, m_code, _ in methods:
            if m_code == "direct":
                H_use = H_native
            else:
                H_use = apply_embedding_approx(
                    H_native, tr_d, unseen_d, tr_c, unseen_c, W_drug[m_label], W_cell[m_label]
                )
            summary_bits = []
            for short, _ in split_specs:
                sd_sp = split_data[short]
                if short == "LPO" and lpo_cached_met is not None:
                    assert np.array_equal(H_use[np.ix_(tr_d, tr_c)], H_native[np.ix_(tr_d, tr_c)])
                    met = dict(lpo_cached_met)
                else:
                    preds = pred_fn(model, H_use, sd_sp["d1"], sd_sp["d2"], sd_sp["c"], sd_sp["x1"], sd_sp["x2"])
                    met = eval_metrics(sd_sp["y"], preds)
                    if short == "LPO":
                        lpo_cached_met = dict(met)
                rows.append({"model": name, "epoch": ep, "split": short, "method": m_label, **met})
                summary_bits.append(f"{short}:{met['rmse_4x4']:.2f}/{met['r_4x4']:.3f}")
            print(f"  {m_label:18s} | " + " | ".join(summary_bits), flush=True)

    out_csv = out_dir / "locked_rep_approx_256d_results.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {len(rows)} rows -> {out_csv}", flush=True)

    # A->B->C->D decomposition on Normal DSB (40.9M) + 256-d geometry check
    mu = X_drug_raw[tr_d].mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(X_drug_raw[tr_d] - mu, full_matrices=False)
    V_span = Vt[: (S > 1e-5).sum()]
    Xc_proj = ((X_drug_raw[unseen_d] - mu) @ V_span.T) @ V_span

    X_span = X_drug_raw.copy()
    X_span[unseen_d] = (Xc_proj + mu).astype(np.float32)
    X_simp = X_drug_raw.copy()
    X_simp[unseen_d] = W_drug["NNLS (Simplex)"] @ X_drug_raw[tr_d]

    H_norm = H_cache["Normal DSB (40.9M)"]
    H_span = build_H_grid(model_norm, X_span, X_cell_gex)
    H_simp = build_H_grid(model_norm, X_simp, X_cell_gex)
    H_256 = apply_embedding_approx(
        H_norm, tr_d, unseen_d, tr_c, unseen_c, W_drug["NNLS (Simplex)"], W_cell["NNLS (Simplex)"]
    )

    ldo = split_data["LDO"]
    decomp = {}
    for key, H in [
        ("A_native", H_norm),
        ("B_input_70d_span", H_span),
        ("C_input_simplex", H_simp),
        ("D_256d_simplex", H_256),
    ]:
        p = predict_from_H_40m(model_norm, H, ldo["d1"], ldo["d2"], ldo["c"], ldo["x1"], ldo["x2"])
        decomp[key] = eval_metrics(ldo["y"], p)

    DX_tr = pdist(X_drug_raw[tr_d], "cosine")
    DX_te = pdist(X_drug_raw[te_d], "cosine")
    DY_tr = pdist(Y_bio[tr_d], "euclidean")
    DY_cr = cdist(Y_bio[te_d], Y_bio[tr_d], "euclidean").ravel()
    geom = {}
    for mname in ["Normal DSB (40.9M)", "OHE DSB (40.5M)", "Pretrain+FT 40.9M (free)"]:
        Z = H_cache[mname][:, tr_c, :].mean(axis=1)
        DZ_tr = pdist(Z[tr_d], "cosine")
        DZ_te = pdist(Z[te_d], "cosine")
        DZ_cr = cdist(Z[te_d], Z[tr_d], "cosine").ravel()
        geom[mname] = {
            "rho_Z_X_train": round(float(spearmanr(DZ_tr, DX_tr).statistic), 4),
            "rho_Z_X_test": round(float(spearmanr(DZ_te, DX_te).statistic), 4),
            "rho_Z_Bio_train": round(float(spearmanr(DZ_tr, DY_tr).statistic), 4),
            "rho_Z_Bio_cross": round(float(spearmanr(DZ_cr, DY_cr).statistic), 4),
        }

    out_json = out_dir / "nnls_decomposition_summary.json"
    with open(out_json, "w") as f:
        json.dump({"ldo_decomposition_normal_dsb_40m": decomp, "geometry_256d": geom}, f, indent=2)
    print(f"Saved decomposition + geometry -> {out_json} (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
