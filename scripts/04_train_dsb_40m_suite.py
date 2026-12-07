#!/usr/bin/env python3
"""
Exact Official DeepSynBa (40.94M) Unified Suite on Locked ALMANAC Split v1.

Zero silent modifications:
  - Imports official `DeepSynBa` verbatim from `hikuru/DeepSynBa/deepsynba.py`
  - Asserts exact parameter count == 40,944,401 (3-layer LayerNorm heads, final ReLU on bias heads)
  - Only architectural change: ReLU -> Softplus on ['h1_mean', 'h2_mean', 'sigma_mean', 'alpha_mean']
  - Raw unscaled Master MoLFormer embeddings (FP32, no z-scoring)
  - Official ALMANAC optimizer: AdamW(lr=1e-4, weight_decay=1e-5), LinearLR(1.0->0.5, 30), grad_norm_clip=5.0, bs=128

Experiments executed cleanly in one run:
  1. normal_dsb          : Official 40.94M DeepSynBa from scratch on ALMANAC
  2. pretrain            : Official 40.94M DeepSynBa pretrained on purged NCI-60 DTP (54,891 drugs, 44 TrainCells,
                           UNWEIGHTED MSE [kde_gamma=0], r=0.25) -> evaluated zero-shot + Bliss on ALMANAC
  3. synergy_only_nobias : Pretrained encoder + 6 mono heads FROZEN (.eval()); train ONLY e3_mean + alpha_mean (bias off)
  4. synergy_plus_bias   : Pretrained encoder + 6 mono heads FROZEN (.eval()); train e3_mean + alpha_mean + bias1 + bias2
  5. anchored_ft         : Pretrained 40.94M fine-tuned with decoupled L2-SP anchor toward pretrain weights (enc 1e-5, head 1e-4)
  6. free_ft             : Pretrained 40.94M fine-tuned freely (enc 1e-5, head 1e-4, no anchor)
"""

import argparse
import copy
import gc
import json
import math
import os
import pickle
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from scipy.spatial.distance import pdist
from scipy.stats import pearsonr, spearmanr

MONO_HEAD_KEYS = ["e1_mean", "e2_mean", "logC1_mean", "logC2_mean", "h1_mean", "h2_mean"]
SYN_HEAD_KEYS = ["e3_mean", "alpha_mean"]
SOFTPLUS_KEYS = ["h1_mean", "h2_mean", "sigma_mean", "alpha_mean"]
EXPECTED_PARAMS = 40_944_401


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_cell_key(s: str) -> str:
    s = str(s).strip().upper()
    s = s.replace("/ATCC", "").replace("(TB)", "")
    s = re.sub(r"[^A-Z0-9]", "", s)
    if s == "MDAMB468":
        return "MDAN"
    if s == "MDAMB435":
        return "MDAMB435"
    return s


def build_official_deepsynba(dsb_repo_dir: Path) -> nn.Module:
    repo_str = str(dsb_repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from deepsynba import DeepSynBa

    with open(dsb_repo_dir / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    model = DeepSynBa(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == EXPECTED_PARAMS, f"Expected {EXPECTED_PARAMS:,} params, got {n_params:,}!"

    # Verify LayerNorm inside official 3-layer heads and ReLU at end of bias heads
    for k in model.target_keys:
        seq = model.predictors[k].prediction_head
        assert any(isinstance(m, nn.LayerNorm) for m in seq.modules()), f"Missing LayerNorm in {k}"
    assert isinstance(model.bias_predictor1.prediction_head[-1], nn.ReLU), "bias_predictor1 must end in ReLU"
    assert isinstance(model.bias_predictor2.prediction_head[-1], nn.ReLU), "bias_predictor2 must end in ReLU"

    # ONLY modification: ReLU -> Softplus on ['h1_mean', 'h2_mean', 'sigma_mean', 'alpha_mean']
    patched = []
    for k in SOFTPLUS_KEYS:
        seq = model.predictors[k].prediction_head
        assert isinstance(seq[-1], nn.ReLU), f"Expected ReLU at end of {k}, got {type(seq[-1])}"
        seq[-1] = nn.Softplus()
        patched.append(k)
    assert patched == SOFTPLUS_KEYS
    return model


def encode_pair_official(model: nn.Module, d1: torch.Tensor, d2: torch.Tensor, cell_gex: torch.Tensor) -> torch.Tensor:
    # Exact match to DeepSynBa.forward lines 112-119: in1 = cat([gene_expr, drug1_features])
    in1 = torch.cat((cell_gex, d1), dim=1)
    in2 = torch.cat((cell_gex, d2), dim=1)
    h1 = model.drug_cell_agg(in1)
    h2 = model.drug_cell_agg(in2)
    return torch.cat((h1, h2), dim=1)


def hill_1d_notz_u(x_uM: torch.Tensor, e: torch.Tensor, logC: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    """Exact 1D reduction of DeepSynBa.synba_likelihood_2d at other_dose = 0 (with exact +1e-6 epsilon)."""
    lx = torch.log(x_uM + 1e-6)
    a = logC * h
    b = lx * h
    m = torch.maximum(a, b)
    ea = torch.exp(a - m)
    eb = torch.exp(b - m)
    return (ea + eb * e) / (ea + eb)


def notz_u_to_dtp_pg(u: torch.Tensor, r: float = 0.25) -> torch.Tensor:
    return torch.where(u >= r, 100.0 * (u - r) / (1.0 - r), 100.0 * (u - r) / r)


def forward_pretrain_mono(model: nn.Module, d1: torch.Tensor, d2: torch.Tensor, cell_gex: torch.Tensor,
                          doses1_uM: torch.Tensor, doses2_uM: torch.Tensor, r: float = 0.25):
    mv = encode_pair_official(model, d1, d2, cell_gex)
    e1 = model.predictors["e1_mean"](mv)
    logC1 = model.predictors["logC1_mean"](mv)
    h1 = model.predictors["h1_mean"](mv)
    e2 = model.predictors["e2_mean"](mv)
    logC2 = model.predictors["logC2_mean"](mv)
    h2 = model.predictors["h2_mean"](mv)

    u1 = hill_1d_notz_u(doses1_uM, e1, logC1, h1)
    u2 = hill_1d_notz_u(doses2_uM, e2, logC2, h2)
    return notz_u_to_dtp_pg(u1, r=r), notz_u_to_dtp_pg(u2, r=r), u1, u2


def forward_almanac_official(model: nn.Module, d1: torch.Tensor, d2: torch.Tensor,
                             cell_gex: torch.Tensor, x1_uM: torch.Tensor, x2_uM: torch.Tensor) -> torch.Tensor:
    # Call official DeepSynBa.forward verbatim with exact expected shapes:
    # drug1_smile: [B, 1, 768], drug2_smile: [B, 1, 768], gene_expr: [B, 976, 1], doses: [B, 4]
    out = model(d1.unsqueeze(1), d2.unsqueeze(1), cell_gex.unsqueeze(-1), x1_uM, x2_uM)
    return out["dose_response"]


# ---------------- Part A Representation Geometry Probes ---------------- #
def compute_sne_p_matrix(X: np.ndarray, target_perp: float = 15.0) -> np.ndarray:
    sq = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1)
    n = X.shape[0]
    P = np.zeros((n, n), dtype=np.float64)
    target_H = math.log(target_perp)
    for i in range(n):
        d = sq[i].copy()
        d[i] = np.inf
        lo, hi = 1e-6, 1e6
        for _ in range(40):
            beta = 0.5 * (lo + hi)
            v = -beta * d
            v -= np.max(v[np.isfinite(v)])
            p = np.exp(v)
            p[i] = 0.0
            s = p.sum()
            if s <= 1e-30:
                hi = beta
                continue
            p /= s
            H = -np.sum(p * np.log(np.maximum(p, 1e-30)))
            if H > target_H:
                lo = beta
            else:
                hi = beta
        P[i] = p
    P = 0.5 * (P + P.T)
    return np.maximum(P / np.maximum(P.sum(), 1e-30), 1e-12)


@torch.no_grad()
def run_geometry_probe(model: nn.Module, device: torch.device, alm_drug_emb: np.ndarray,
                       train_cell_gex: np.ndarray, alm_bio_vec: np.ndarray) -> dict:
    was_train = model.training
    model.eval()
    n_drugs = alm_drug_emb.shape[0]
    n_cells = train_cell_gex.shape[0]
    gex_t = torch.from_numpy(train_cell_gex).to(device)
    H = np.zeros((n_drugs, n_cells, 256), dtype=np.float32)
    for i in range(n_drugs):
        d_t = torch.from_numpy(alm_drug_emb[i : i + 1]).to(device).expand(n_cells, -1)
        h = model.drug_cell_agg(torch.cat((gex_t, d_t), dim=1))
        H[i] = h.cpu().numpy()
    if was_train:
        model.train()

    dead_relu_pct = float(100.0 * np.mean(np.all(H <= 0.0, axis=(0, 1))))
    # Drug centroids across 44 TrainCells
    E = H.mean(axis=1)  # (101, 256)
    Ec = E - E.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Ec, compute_uv=False)
    p = (s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
    eff_rank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-30)))))

    d_chem = pdist(alm_drug_emb, metric="cosine")
    d_bio = pdist(alm_bio_vec, metric="euclidean")
    d_enc = pdist(E, metric="cosine")
    rsa_chem = float(spearmanr(d_enc, d_chem).statistic) if np.std(d_enc) > 1e-8 else 0.0
    rsa_bio = float(spearmanr(d_enc, d_bio).statistic) if np.std(d_enc) > 1e-8 else 0.0

    C_n = alm_drug_emb / np.maximum(np.linalg.norm(alm_drug_emb, axis=1, keepdims=True), 1e-8)
    E_n = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    P_c = compute_sne_p_matrix(C_n, 15.0)
    P_e = compute_sne_p_matrix(E_n, 15.0)
    sne_kl = float(np.sum(P_c * np.log2(P_c / P_e)))
    return {
        "eff_rank": round(eff_rank, 2),
        "sne_kl_bits": round(sne_kl, 4),
        "rsa_chem": round(rsa_chem, 4),
        "rsa_bio": round(rsa_bio, 4),
        "dead_relu_pct": round(dead_relu_pct, 2),
    }


# ---------------- NCI-60 DTP Streaming Loader ---------------- #
def download_and_extract_doseresp(work_dir: Path) -> Path:
    raw_dir = work_dir / "raw" / "doseresp"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for cand in raw_dir.rglob("*.csv"):
        if "DOSERESP" in cand.name.upper() and cand.stat().st_size > 100_000_000:
            return cand
    zip_path = raw_dir / "DOSERESP.zip"
    if not zip_path.exists() or zip_path.stat().st_size < 10_000_000:
        url = "https://wiki.nci.nih.gov/download/attachments/147193864/DOSERESP.zip"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, zip_path)
        print(f"  Downloaded {zip_path.stat().st_size / 1e6:.1f} MB")
    print("Extracting DOSERESP.zip ...")
    try:
        import zipfile
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)
    except Exception:
        subprocess.check_call(["7z", "x", "-y", f"-o{raw_dir}", str(zip_path)], stdout=subprocess.DEVNULL)
    for cand in raw_dir.rglob("*.csv"):
        if "DOSERESP" in cand.name.upper():
            return cand
    raise FileNotFoundError(f"Could not find DOSERESP.csv under {raw_dir}")


def build_stage1_curves_from_doseresp(doseresp_csv: Path, nsc_to_master: dict, train_cell_norm_to_idx: dict, K: int = 5) -> dict:
    print(f"Streaming {doseresp_csv} ...")
    t0 = time.time()
    nsc_keys = set(nsc_to_master.keys())
    chunks = []
    for ch in pd.read_csv(
        doseresp_csv,
        usecols=["NSC", "CONCENTRATION_UNIT", "CONCENTRATION", "CELL_NAME", "AVERAGE_GIPRCNT"],
        chunksize=1_000_000,
        low_memory=False,
    ):
        ch = ch[ch["CONCENTRATION_UNIT"] == "M"]
        ch = ch[ch["NSC"].isin(nsc_keys)]
        if len(ch) == 0:
            continue
        ch["CONCENTRATION"] = pd.to_numeric(ch["CONCENTRATION"], errors="coerce")
        ch["AVERAGE_GIPRCNT"] = pd.to_numeric(ch["AVERAGE_GIPRCNT"], errors="coerce")
        ch = ch.dropna(subset=["NSC", "CONCENTRATION", "CELL_NAME", "AVERAGE_GIPRCNT"])
        if len(ch) == 0:
            continue
        c_idx = ch["CELL_NAME"].map(lambda s: train_cell_norm_to_idx.get(norm_cell_key(s), -1)).values
        m_cell = c_idx >= 0
        if not np.any(m_cell):
            continue
        ch = ch.iloc[m_cell]
        c_idx = c_idx[m_cell].astype(np.int16)
        log10_uM = ch["CONCENTRATION"].values.astype(np.float32) + 6.0
        pg = ch["AVERAGE_GIPRCNT"].values.astype(np.float32)
        ok = (log10_uM >= -6.0) & (log10_uM <= 4.0) & (pg >= -100.0) & (pg <= 150.0)
        if not np.any(ok):
            continue
        m_idx = np.fromiter((nsc_to_master[int(x)] for x in ch["NSC"].values[ok]), dtype=np.int32, count=int(ok.sum()))
        chunks.append(pd.DataFrame({
            "master_idx": m_idx,
            "cell_idx": c_idx[ok],
            "log10_uM": np.round(log10_uM[ok], 2).astype(np.float32),
            "pg": pg[ok],
        }))

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()
    df = df.groupby(["master_idx", "cell_idx", "log10_uM"], sort=True, as_index=False)["pg"].median()
    print(f"  Aggregated {len(df):,} unique (drug, cell, dose) points in {time.time() - t0:.1f}s")

    m_arr = df["master_idx"].values.astype(np.int32)
    c_arr = df["cell_idx"].values.astype(np.int16)
    d_arr = (10.0 ** df["log10_uM"].values.astype(np.float64)).astype(np.float32)
    p_arr = df["pg"].values.astype(np.float32)
    del df
    gc.collect()

    key = m_arr.astype(np.int64) * 100 + c_arr.astype(np.int64)
    starts = np.flatnonzero(np.concatenate(([True], key[1:] != key[:-1])))
    ends = np.concatenate((starts[1:], [len(key)]))
    n_curves = len(starts)

    curve_master = m_arr[starts]
    curve_cell = c_arr[starts]
    curve_doses = np.ones((n_curves, K), dtype=np.float32)
    curve_pg = np.zeros((n_curves, K), dtype=np.float32)
    curve_mask = np.zeros((n_curves, K), dtype=np.float32)

    for i in range(n_curves):
        s, e = starts[i], ends[i]
        L = e - s
        if L <= K:
            curve_doses[i, :L] = d_arr[s:e]
            curve_pg[i, :L] = p_arr[s:e]
            curve_mask[i, :L] = 1.0
        else:
            pick = np.linspace(0, L - 1, K).round().astype(np.int32)
            curve_doses[i] = d_arr[s + pick]
            curve_pg[i] = p_arr[s + pick]
            curve_mask[i] = 1.0

    print(f"  Built {n_curves:,} curves across {len(np.unique(curve_master)):,} purged drugs")
    return {
        "curve_master": curve_master,
        "curve_cell": curve_cell,
        "curve_doses": curve_doses,
        "curve_pg": curve_pg,
        "curve_mask": curve_mask,
    }


def make_epoch_pairs(curve_cell: np.ndarray, idx_pool: np.ndarray, rng: np.random.Generator):
    pA_list, pB_list = [], []
    cells_sub = curve_cell[idx_pool]
    for c in range(44):
        idx_c = idx_pool[cells_sub == c]
        if len(idx_c) < 2:
            continue
        perm = rng.permutation(idx_c)
        half = len(perm) // 2
        pA_list.append(perm[:half])
        pB_list.append(perm[half : 2 * half])
    pA = np.concatenate(pA_list)
    pB = np.concatenate(pB_list)
    order = rng.permutation(len(pA))
    return pA[order], pB[order]


# ---------------- Evaluation Helpers ---------------- #
@torch.no_grad()
def eval_almanac_splits(model: nn.Module, device: torch.device, drug_emb_t: torch.Tensor,
                        cell_gex_t: torch.Tensor, alm_d1: np.ndarray, alm_d2: np.ndarray,
                        alm_c: np.ndarray, alm_x1: np.ndarray, alm_x2: np.ndarray,
                        alm_y: np.ndarray, split_indices: dict, batch_size: int = 512,
                        bliss_from_pretrained_mono: bool = False) -> dict:
    was_train = model.training
    model.eval()
    results = {}
    for tag, idxs in split_indices.items():
        if len(idxs) == 0:
            continue
        preds = np.empty((len(idxs), 4, 4), dtype=np.float32)
        for s in range(0, len(idxs), batch_size):
            e = min(s + batch_size, len(idxs))
            sub = idxs[s:e]
            d1 = drug_emb_t[alm_d1[sub]].to(device, non_blocking=True)
            d2 = drug_emb_t[alm_d2[sub]].to(device, non_blocking=True)
            cg = cell_gex_t[alm_c[sub]].to(device, non_blocking=True)
            x1 = torch.from_numpy(alm_x1[sub]).to(device, non_blocking=True)
            x2 = torch.from_numpy(alm_x2[sub]).to(device, non_blocking=True)
            if bliss_from_pretrained_mono:
                # Pure pretrained monotherapy edges -> multiplicative Bliss (zero synergy!)
                _, _, u1, u2 = forward_pretrain_mono(model, d1, d2, cg, x1, x2)
                m1 = 100.0 * u1  # (B, 4)
                m2 = 100.0 * u2  # (B, 4)
                out = torch.empty((len(sub), 4, 4), device=device, dtype=torch.float32)
                out[:, 0, 0] = 100.0
                out[:, 1:, 0] = m1[:, 1:]
                out[:, 0, 1:] = m2[:, 1:]
                out[:, 1:, 1:] = (m1[:, 1:].unsqueeze(2) * m2[:, 1:].unsqueeze(1)) / 100.0
            else:
                out = forward_almanac_official(model, d1, d2, cg, x1, x2)
            preds[s:e] = out.cpu().numpy()

        yt = alm_y[idxs]
        rmse_4x4 = float(np.sqrt(np.mean((preds - yt) ** 2)))
        rmse_3x3 = float(np.sqrt(np.mean((preds[:, 1:, 1:] - yt[:, 1:, 1:]) ** 2)))
        pcc_4x4 = float(pearsonr(yt.ravel(), preds.ravel())[0]) if np.std(preds) > 1e-8 else 0.0
        results[tag] = {
            "n": int(len(idxs)),
            "rmse_4x4": round(rmse_4x4, 3),
            "rmse_3x3": round(rmse_3x3, 3),
            "pcc_4x4": round(pcc_4x4, 4),
        }
    if was_train:
        model.train()
    return results


@torch.no_grad()
def eval_pretrain_val(model: nn.Module, device: torch.device, drug_emb_t: torch.Tensor,
                      train_cell_gex_t: torch.Tensor, curves: dict, val_pA: np.ndarray,
                      val_pB: np.ndarray, r_notz: float, batch_size: int = 1024) -> dict:
    was_train = model.training
    model.eval()
    c_master = curves["curve_master"]
    c_cell = curves["curve_cell"]
    c_doses = curves["curve_doses"]
    c_pg = curves["curve_pg"]
    c_mask = curves["curve_mask"]

    se_sum, cnt = 0.0, 0.0
    for s in range(0, len(val_pA), batch_size):
        e = min(s + batch_size, len(val_pA))
        ia, ib = val_pA[s:e], val_pB[s:e]
        d1 = drug_emb_t[c_master[ia]].to(device, non_blocking=True)
        d2 = drug_emb_t[c_master[ib]].to(device, non_blocking=True)
        cg = train_cell_gex_t[c_cell[ia]].to(device, non_blocking=True)
        x1 = torch.from_numpy(c_doses[ia]).to(device, non_blocking=True)
        x2 = torch.from_numpy(c_doses[ib]).to(device, non_blocking=True)
        y1 = torch.from_numpy(c_pg[ia]).to(device, non_blocking=True)
        y2 = torch.from_numpy(c_pg[ib]).to(device, non_blocking=True)
        m1 = torch.from_numpy(c_mask[ia]).to(device, non_blocking=True)
        m2 = torch.from_numpy(c_mask[ib]).to(device, non_blocking=True)
        p1, p2, _, _ = forward_pretrain_mono(model, d1, d2, cg, x1, x2, r=r_notz)
        se_sum += float((((p1 - y1) ** 2) * m1).sum().item() + (((p2 - y2) ** 2) * m2).sum().item())
        cnt += float(m1.sum().item() + m2.sum().item())
    if was_train:
        model.train()
    return {"val_rmse_pg": round(math.sqrt(se_sum / max(cnt, 1.0)), 3)}


def train_almanac_arm(
    arm_name: str,
    model: nn.Module,
    device: torch.device,
    drug_emb_t: torch.Tensor,
    all_cell_gex_t: torch.Tensor,
    alm_d1: np.ndarray,
    alm_d2: np.ndarray,
    alm_c: np.ndarray,
    alm_x1: np.ndarray,
    alm_x2: np.ndarray,
    alm_y: np.ndarray,
    train_idxs: np.ndarray,
    val_splits: dict,
    test_splits: dict,
    alm_drug_emb_101: np.ndarray,
    train_cell_gex: np.ndarray,
    alm_bio_vec: np.ndarray,
    mode: str,
    epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    out_dir: Path,
    drift_rows: list,
    t_global_start: float,
    max_total_hours: float,
    anchor_wd: float = 1.0,
) -> dict:
    """
    mode in:
      - 'normal_dsb'          : official AdamW(1e-4, wd=1e-5) + LinearLR(1.0->0.5, 30) on all params
      - 'synergy_only_nobias' : freeze drug_cell_agg + 6 mono heads (.eval()); model.bias=False; train e3+alpha at 1e-4
      - 'synergy_plus_bias'   : freeze drug_cell_agg + 6 mono heads (.eval()); model.bias=True; train e3+alpha+bias1+bias2 at 1e-4
      - 'anchored_ft'         : enc lr=1e-5, head lr=1e-4, decoupled L2-SP pull toward pretrain weights on enc + 6 mono heads
      - 'free_ft'             : enc lr=1e-5, head lr=1e-4, no anchor
    """
    print(f"\n================ {arm_name} (mode={mode}) ================")
    set_seed(seed)
    model = model.to(device)
    freeze_mono = mode in ("synergy_only_nobias", "synergy_plus_bias")
    if mode == "synergy_only_nobias":
        model.bias = False
    else:
        model.bias = True

    # Configure trainable parameters & optional L2-SP reference
    anchor_refs = []
    if freeze_mono:
        for p in model.parameters():
            p.requires_grad = False
        train_params = []
        for k in SYN_HEAD_KEYS:
            for p in model.predictors[k].parameters():
                p.requires_grad = True
                train_params.append(p)
        if mode == "synergy_plus_bias":
            for p in model.bias_predictor1.parameters():
                p.requires_grad = True
                train_params.append(p)
            for p in model.bias_predictor2.parameters():
                p.requires_grad = True
                train_params.append(p)
        optimizer = torch.optim.AdamW(train_params, lr=1e-4, weight_decay=1e-5)
    elif mode == "normal_dsb":
        for p in model.parameters():
            p.requires_grad = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    else:
        # anchored_ft or free_ft
        for p in model.parameters():
            p.requires_grad = True
        enc_params = list(model.drug_cell_agg.parameters())
        enc_ids = {id(p) for p in enc_params}
        head_params = [p for p in model.parameters() if id(p) not in enc_ids]
        optimizer = torch.optim.AdamW(
            [
                {"params": enc_params, "lr": 1e-5, "weight_decay": 1e-5},
                {"params": head_params, "lr": 1e-4, "weight_decay": 1e-5},
            ]
        )
        if mode == "anchored_ft":
            # Decoupled L2-SP anchor on encoder (pull=1e-4/step at lr=1e-5 -> scale 10*anchor_wd)
            # and 6 mono heads (pull=1e-4/step at lr=1e-4 -> scale 1*anchor_wd)
            for p in model.drug_cell_agg.parameters():
                anchor_refs.append((p, p.detach().clone(), 10.0 * anchor_wd, 0))
            for k in MONO_HEAD_KEYS:
                for p in model.predictors[k].parameters():
                    anchor_refs.append((p, p.detach().clone(), 1.0 * anchor_wd, 1))

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {n_trainable:,} / {EXPECTED_PARAMS:,} | model.bias={model.bias}")
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.5, total_iters=30)

    rng = np.random.default_rng(seed)
    best_val = float("inf")
    best_ep = 0
    best_state = None
    no_improve = 0
    ep1_eval = None
    history = []

    for ep in range(1, epochs + 1):
        if (time.time() - t_global_start) / 3600.0 >= max_total_hours:
            print(f"  [{arm_name}] Wall-clock guard hit at ep {ep}; stopping cleanly.")
            break

        t_ep = time.time()
        model.train()
        if freeze_mono:
            model.drug_cell_agg.eval()  # Keep BatchNorm running stats frozen!
            for k in MONO_HEAD_KEYS:
                model.predictors[k].eval()

        perm = rng.permutation(train_idxs)
        loss_sum, n_steps = 0.0, 0
        for s in range(0, len(perm), batch_size):
            sub = perm[s : s + batch_size]
            if len(sub) < 2:
                continue
            d1 = drug_emb_t[alm_d1[sub]].to(device, non_blocking=True)
            d2 = drug_emb_t[alm_d2[sub]].to(device, non_blocking=True)
            cg = all_cell_gex_t[alm_c[sub]].to(device, non_blocking=True)
            x1 = torch.from_numpy(alm_x1[sub]).to(device, non_blocking=True)
            x2 = torch.from_numpy(alm_x2[sub]).to(device, non_blocking=True)
            y = torch.from_numpy(alm_y[sub]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = forward_almanac_official(model, d1, d2, cg, x1, x2)
            loss = nn.functional.mse_loss(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            if anchor_refs:
                with torch.no_grad():
                    for p, p0, mult, grp_idx in anchor_refs:
                        lr_g = optimizer.param_groups[grp_idx]["lr"]
                        p.add_(p0 - p, alpha=lr_g * mult)

            loss_sum += float(loss.item())
            n_steps += 1

        scheduler.step()
        val_res = eval_almanac_splits(
            model, device, drug_emb_t, all_cell_gex_t,
            alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y, val_splits, batch_size=512
        )
        v_lodo = val_res["ValUnseenDrug1"]["rmse_4x4"]
        v_lpo = val_res["ValUnseenPair"]["rmse_4x4"]
        v_lco = val_res["ValUnseenCell"]["rmse_4x4"]
        v_ldo = val_res["ValUnseenDrugBoth"]["rmse_4x4"]
        dt = time.time() - t_ep
        print(
            f"  [{arm_name} ep {ep:02d}] tr_rmse={math.sqrt(loss_sum / max(n_steps,1)):.2f} | "
            f"Val-LPO={v_lpo:.2f} Val-LCO={v_lco:.2f} Val-LODO={v_lodo:.2f} Val-LDO={v_ldo:.2f} ({dt:.1f}s)"
        )
        history.append({"epoch": ep, "tr_rmse": round(math.sqrt(loss_sum / max(n_steps, 1)), 3),
                        "val_lpo": v_lpo, "val_lco": v_lco, "val_lodo": v_lodo, "val_ldo": v_ldo})

        if ep in (1, 5, 15) or v_lodo < best_val:
            g = run_geometry_probe(model, device, alm_drug_emb_101, train_cell_gex, alm_bio_vec)
            drift_rows.append({"arm": arm_name, "epoch": ep, "val_lpo": v_lpo, "val_lodo": v_lodo, "val_ldo": v_ldo, **g})

        if ep == 1:
            ep1_eval = eval_almanac_splits(
                model, device, drug_emb_t, all_cell_gex_t,
                alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y, test_splits, batch_size=512
            )

        if v_lodo < best_val:
            best_val = v_lodo
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [{arm_name}] Early stop at ep {ep} (best ep {best_ep}, Val-LODO={best_val:.3f})")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save({"arm": arm_name, "mode": mode, "best_epoch": best_ep, "model_state": best_state}, out_dir / f"{arm_name}_best.pt")
    final_eval = eval_almanac_splits(
        model, device, drug_emb_t, all_cell_gex_t,
        alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y, test_splits, batch_size=512
    )
    print(f"  [{arm_name} BEST ep {best_ep}] Test 4x4 RMSE: " +
          " | ".join(f"{k}={v['rmse_4x4']:.2f}" for k, v in final_eval.items()))
    return {
        "best_epoch": best_ep,
        "best_val_lodo": best_val,
        "ep01_test": ep1_eval,
        "best_test": final_eval,
        "history": history,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=str, required=True)
    ap.add_argument("--dsb-repo-dir", type=str, required=True)
    ap.add_argument("--work-dir", type=str, default="/tmp/dsb_40m_work")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--doseresp-csv", type=str, default="")
    ap.add_argument("--pretrain-epochs", type=int, default=20)
    ap.add_argument("--pretrain-patience", type=int, default=5)
    ap.add_argument("--pretrain-batch-size", type=int, default=512)
    ap.add_argument("--pretrain-lr", type=float, default=2e-4)
    ap.add_argument("--almanac-epochs", type=int, default=45)
    ap.add_argument("--almanac-patience", type=int, default=10)
    ap.add_argument("--almanac-batch-size", type=int, default=128)
    ap.add_argument("--r-notz", type=float, default=0.25)
    ap.add_argument("--skip-normal-dsb", action="store_true")
    ap.add_argument("--drug-ohe", action="store_true", help="Replace 768-d MoLFormer with fixed random Gaussian drug IDs matched to MoLFormer per-dim mean/std (zero chemistry)")
    ap.add_argument("--skip-extra-arms", action="store_true", help="Run only normal_dsb, pretrain_bliss, and free_ft")
    ap.add_argument("--max-total-hours", type=float, default=10.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t_global_start = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Official 40.94M DeepSynBa Suite | device={device} | smoke_test={args.smoke_test} ===")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    bundle_dir = Path(args.bundle_dir)
    dsb_repo_dir = Path(args.dsb_repo_dir)
    dsb_data_dir = dsb_repo_dir / "data" / "data"
    work_dir = Path(args.work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load locked split, GEX, and RAW unscaled Master MoLFormer embeddings
    with open(bundle_dir / "locked_almanac_split_v1.json") as f:
        man = json.load(f)
    split_df = pd.read_parquet(bundle_dir / "locked_almanac_split_v1.parquet")
    nsc_map_df = pd.read_parquet(bundle_dir / "stage1_purged_nsc_to_master_v1.parquet")

    emb_fp16 = bundle_dir / "master_molformer_fp16.npz"
    emb_fp32 = Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[1].parent)) / "all_drugs_molformer_master.npz"
    emb_path = emb_fp16 if emb_fp16.exists() else emb_fp32
    master_emb_raw = np.load(emb_path)["embeddings"].astype(np.float32)  # RAW unscaled!
    master_emb_chem_ref = master_emb_raw  # keep real MoLFormer reference for RSA(Chem) probe
    if args.drug_ohe:
        rng_ohe = np.random.default_rng(args.seed + 1337)
        mu = master_emb_raw.mean(axis=0, keepdims=True)
        sd = master_emb_raw.std(axis=0, keepdims=True)
        master_emb_raw = (rng_ohe.standard_normal(master_emb_raw.shape).astype(np.float32) * sd + mu).astype(np.float32)
        print(f"DRUG-OHE ENABLED: Replaced MoLFormer with random 768-d Gaussian IDs (matched per-dim mean/std, ZERO chemistry)")
    else:
        print(f"Loaded RAW Master MoLFormer: {master_emb_raw.shape} from {emb_path.name} (NO z-scoring)")
    drug_emb_t = torch.from_numpy(master_emb_raw)

    gex_df = pd.read_csv(dsb_data_dir / "features" / "NCI-60_landmark_gex.csv", index_col=0).fillna(0.0)
    train_cells = man["entities"]["train_cells"]
    all_cells = sorted(man["entities"]["cell_to_gex_col"].keys())
    cell_to_gex_col = man["entities"]["cell_to_gex_col"]
    train_cell_gex = np.stack([gex_df[cell_to_gex_col[c]].values.astype(np.float32) for c in train_cells])
    all_cell_gex = np.stack([gex_df[cell_to_gex_col[c]].values.astype(np.float32) for c in all_cells])
    all_cell_to_idx = {c: i for i, c in enumerate(all_cells)}
    train_cell_norm_to_idx = {norm_cell_key(c): i for i, c in enumerate(train_cells)}
    train_cell_gex_t = torch.from_numpy(train_cell_gex)
    all_cell_gex_t = torch.from_numpy(all_cell_gex)

    alm_drugs = sorted(man["entities"]["drug_to_master_idx"].keys())
    alm_master_idx = np.array([man["entities"]["drug_to_master_idx"][d] for d in alm_drugs], dtype=np.int32)
    alm_drug_emb_101 = master_emb_raw[alm_master_idx]
    np.save(out_dir / "alm_drug_emb_101.npy", alm_drug_emb_101)
    if args.drug_ohe:
        d_rand = pdist(alm_drug_emb_101, metric="cosine")
        d_real = pdist(master_emb_chem_ref[alm_master_idx], metric="cosine")
        rsa_chk = float(spearmanr(d_rand, d_real).statistic)
        print(f"  Sanity check RSA(Random-ID, Real MoLFormer) = {rsa_chk:+.4f} (expected ~0.00)")
        assert abs(rsa_chk) < 0.15, f"Random drug IDs unexpectedly correlated with MoLFormer: {rsa_chk}"

    # 2. Load ALMANAC 4x4 matrices
    with open(dsb_data_dir / "nci_synergy_dose_response.pickle", "rb") as f:
        pkl = pickle.load(f)
    if args.smoke_test:
        split_df = pd.concat([g.head(48) for tag, g in split_df.groupby("split_tag") if tag != "Excluded_ValTestMix"], ignore_index=True)
        args.pretrain_epochs = 2
        args.almanac_epochs = 2
        args.pretrain_batch_size = 32
        args.almanac_batch_size = 16

    n_alm = len(split_df)
    alm_d1 = split_df["drug1_master_idx"].values.astype(np.int32)
    alm_d2 = split_df["drug2_master_idx"].values.astype(np.int32)
    alm_c = np.array([all_cell_to_idx[c] for c in split_df["cell"]], dtype=np.int32)
    alm_x1 = np.empty((n_alm, 4), dtype=np.float32)
    alm_x2 = np.empty((n_alm, 4), dtype=np.float32)
    alm_y = np.empty((n_alm, 4, 4), dtype=np.float32)
    for i, (d1, d2, c) in enumerate(zip(split_df["drug1"], split_df["drug2"], split_df["cell"])):
        rec = pkl[f"{d1}_{d2}_{c}"]
        alm_y[i] = rec["matrix"].astype(np.float32)
        alm_x1[i] = np.asarray(rec["x1_dose"], dtype=np.float32) * 1e6
        alm_x2[i] = np.asarray(rec["x2_dose"], dtype=np.float32) * 1e6
    del pkl
    gc.collect()

    # Build 101x(44*3) ALMANAC bio vector for RSA(Bio)
    tc_to_i = {c: i for i, c in enumerate(train_cells)}
    bio_acc = {}
    for i in range(n_alm):
        c = split_df["cell"].iat[i]
        if c not in tc_to_i:
            continue
        ci = tc_to_i[c]
        bio_acc.setdefault((split_df["drug1"].iat[i], ci), []).append(alm_y[i, 1:, 0])
        bio_acc.setdefault((split_df["drug2"].iat[i], ci), []).append(alm_y[i, 0, 1:])
    alm_bio_vec = np.full((len(alm_drugs), len(train_cells), 3), 85.0, dtype=np.float32)
    for di, d in enumerate(alm_drugs):
        for ci in range(len(train_cells)):
            if (d, ci) in bio_acc:
                alm_bio_vec[di, ci] = np.mean(bio_acc[(d, ci)], axis=0)
    alm_bio_vec = alm_bio_vec.reshape(len(alm_drugs), -1)

    tags = split_df["split_tag"].values
    train_idxs = np.flatnonzero(tags == "Train")
    val_splits = {t: np.flatnonzero(tags == t) for t in ["ValUnseenPair", "ValUnseenCell", "ValUnseenDrug1", "ValUnseenDrugBoth"]}
    test_splits = {t: np.flatnonzero(tags == t) for t in ["TestUnseenPair", "TestUnseenCell", "TestUnseenDrug1", "TestUnseenDrugBoth", "TestUnseenDrugAndCell"]}
    print(f"ALMANAC Train={len(train_idxs):,} | Test splits: " + ", ".join(f"{k}={len(v):,}" for k, v in test_splits.items()))

    summary = {
        "architecture": "Official DeepSynBa (hikuru/DeepSynBa/deepsynba.py)",
        "param_count": EXPECTED_PARAMS,
        "modifications": "ReLU -> Softplus on ['h1_mean', 'h2_mean', 'sigma_mean', 'alpha_mean'] ONLY",
        "embeddings": "DRUG-OHE (fixed random 768-d Gaussian IDs, matched mean/std, ZERO chemistry)" if args.drug_ohe else "Raw unscaled Master MoLFormer (no z-scoring)",
        "pretrain_loss": "Unweighted MSE (kde_gamma=0.0) on DTP %Growth with r=0.25",
        "seed": args.seed,
        "arms": {},
    }
    drift_rows = []

    # 3. Experiment 1: Normal DSB (exact official 40.94M from scratch)
    if not args.skip_normal_dsb:
        set_seed(args.seed)
        m_norm = build_official_deepsynba(dsb_repo_dir)
        summary["arms"]["normal_dsb"] = train_almanac_arm(
            "normal_dsb", m_norm, device, drug_emb_t, all_cell_gex_t,
            alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y, train_idxs, val_splits, test_splits,
            alm_drug_emb_101, train_cell_gex, alm_bio_vec,
            mode="normal_dsb", epochs=args.almanac_epochs, patience=args.almanac_patience,
            batch_size=args.almanac_batch_size, seed=args.seed, out_dir=out_dir,
            drift_rows=drift_rows, t_global_start=t_global_start, max_total_hours=args.max_total_hours,
        )
        del m_norm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 4. Experiment 2: Pretraining (exact official 40.94M, UNWEIGHTED MSE, purged NCI-60 DTP)
    if args.smoke_test:
        rng_s = np.random.default_rng(args.seed)
        cand = nsc_map_df["master_idx"].unique()[:80]
        n_c = 400
        curves = {
            "curve_master": rng_s.choice(cand, size=n_c).astype(np.int32),
            "curve_cell": rng_s.integers(0, len(train_cells), size=n_c, dtype=np.int16),
            "curve_doses": np.tile(np.array([0.01, 0.1, 1.0, 10.0, 100.0], dtype=np.float32), (n_c, 1)),
            "curve_pg": rng_s.uniform(-60.0, 105.0, size=(n_c, 5)).astype(np.float32),
            "curve_mask": np.ones((n_c, 5), dtype=np.float32),
        }
    else:
        doseresp_csv = Path(args.doseresp_csv) if args.doseresp_csv else download_and_extract_doseresp(work_dir)
        nsc_to_master = dict(zip(nsc_map_df["NSC"].values, nsc_map_df["master_idx"].values))
        curves = build_stage1_curves_from_doseresp(doseresp_csv, nsc_to_master, train_cell_norm_to_idx, K=5)

    # Hold out 1,000 purged NCI-60 drugs for pretraining early stopping (ZERO ALMANAC contact!)
    rng_pt = np.random.default_rng(args.seed)
    uniq_pt_drugs = np.unique(curves["curve_master"])
    perm_d = rng_pt.permutation(uniq_pt_drugs)
    n_val_d = min(1000, max(10, len(perm_d) // 10))
    val_pt_drugs = set(perm_d[:n_val_d].tolist())
    is_val_c = np.isin(curves["curve_master"], list(val_pt_drugs))
    tr_curve_idx = np.flatnonzero(~is_val_c)
    va_curve_idx = np.flatnonzero(is_val_c)
    val_pA, val_pB = make_epoch_pairs(curves["curve_cell"], va_curve_idx, np.random.default_rng(args.seed + 999))
    print(f"\n================ pretrain (UNWEIGHTED MSE, kde_gamma=0.0) ================")
    print(f"  Train curves={len(tr_curve_idx):,} ({len(uniq_pt_drugs)-n_val_d:,} drugs) | Val pairs={len(val_pA):,} ({n_val_d:,} drugs)")

    set_seed(args.seed)
    m_pt = build_official_deepsynba(dsb_repo_dir).to(device)
    g0 = run_geometry_probe(m_pt, device, alm_drug_emb_101, train_cell_gex, alm_bio_vec)
    drift_rows.append({"arm": "pretrain", "epoch": 0, "val_lpo": None, "val_lodo": None, "val_ldo": None, **g0})

    pt_params = list(m_pt.drug_cell_agg.parameters())
    for k in MONO_HEAD_KEYS:
        pt_params.extend(m_pt.predictors[k].parameters())
    opt_pt = torch.optim.AdamW(pt_params, lr=args.pretrain_lr, weight_decay=1e-5)
    sched_pt = torch.optim.lr_scheduler.CosineAnnealingLR(opt_pt, T_max=args.pretrain_epochs, eta_min=args.pretrain_lr * 0.1)

    c_master, c_cell, c_doses, c_pg, c_mask = (
        curves["curve_master"], curves["curve_cell"], curves["curve_doses"], curves["curve_pg"], curves["curve_mask"]
    )
    best_pt_val = float("inf")
    best_pt_ep = 0
    best_pt_state = None
    no_imp = 0
    pt_hist = []

    for ep in range(1, args.pretrain_epochs + 1):
        t_ep = time.time()
        m_pt.train()
        pA, pB = make_epoch_pairs(c_cell, tr_curve_idx, rng_pt)
        se_sum, cnt = 0.0, 0.0
        bs = args.pretrain_batch_size
        for s in range(0, len(pA), bs):
            e = min(s + bs, len(pA))
            if e - s < 2:
                continue
            ia, ib = pA[s:e], pB[s:e]
            d1 = drug_emb_t[c_master[ia]].to(device, non_blocking=True)
            d2 = drug_emb_t[c_master[ib]].to(device, non_blocking=True)
            cg = train_cell_gex_t[c_cell[ia]].to(device, non_blocking=True)
            x1 = torch.from_numpy(c_doses[ia]).to(device, non_blocking=True)
            x2 = torch.from_numpy(c_doses[ib]).to(device, non_blocking=True)
            y1 = torch.from_numpy(c_pg[ia]).to(device, non_blocking=True)
            y2 = torch.from_numpy(c_pg[ib]).to(device, non_blocking=True)
            m1 = torch.from_numpy(c_mask[ia]).to(device, non_blocking=True)
            m2 = torch.from_numpy(c_mask[ib]).to(device, non_blocking=True)

            opt_pt.zero_grad(set_to_none=True)
            pred1, pred2, _, _ = forward_pretrain_mono(m_pt, d1, d2, cg, x1, x2, r=args.r_notz)
            # UNWEIGHTED MSE (kde_gamma = 0.0)
            loss = ((((pred1 - y1) ** 2) * m1).sum() + (((pred2 - y2) ** 2) * m2).sum()) / torch.clamp(m1.sum() + m2.sum(), min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pt_params, 5.0)
            opt_pt.step()

            se_sum += float(loss.item() * (m1.sum().item() + m2.sum().item()))
            cnt += float(m1.sum().item() + m2.sum().item())

        sched_pt.step()
        vr = eval_pretrain_val(m_pt, device, drug_emb_t, train_cell_gex_t, curves, val_pA, val_pB, args.r_notz)
        tr_rmse = math.sqrt(se_sum / max(cnt, 1.0))
        dt = time.time() - t_ep
        print(f"  [pretrain ep {ep:02d}] tr_rmse_pg={tr_rmse:.2f} | val_rmse_pg={vr['val_rmse_pg']:.2f} ({dt:.1f}s)")
        pt_hist.append({"epoch": ep, "tr_rmse_pg": round(tr_rmse, 3), "val_rmse_pg": vr["val_rmse_pg"]})

        if ep in (1, 5, 10) or vr["val_rmse_pg"] < best_pt_val:
            g = run_geometry_probe(m_pt, device, alm_drug_emb_101, train_cell_gex, alm_bio_vec)
            drift_rows.append({"arm": "pretrain", "epoch": ep, "val_lpo": None, "val_lodo": None, "val_ldo": None, **g})

        if ep == 1:
            st1 = {k: v.detach().cpu().clone() for k, v in m_pt.state_dict().items()}
            torch.save({"arm": "pretrain", "epoch": 1, "model_state": st1}, out_dir / "pretrain_ep01.pt")

        if vr["val_rmse_pg"] < best_pt_val:
            best_pt_val = vr["val_rmse_pg"]
            best_pt_ep = ep
            best_pt_state = {k: v.detach().cpu().clone() for k, v in m_pt.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= args.pretrain_patience:
                print(f"  [pretrain] Early stop at ep {ep} (best ep {best_pt_ep}, val_rmse_pg={best_pt_val:.3f})")
                break

    del curves, tr_curve_idx, va_curve_idx, val_pA, val_pB
    gc.collect()

    assert best_pt_state is not None
    m_pt.load_state_dict(best_pt_state)
    torch.save({"arm": "pretrain", "best_epoch": best_pt_ep, "model_state": best_pt_state}, out_dir / "pretrain_best.pt")

    # Zero-shot pure Pretrained + Bliss evaluation on ALMANAC!
    pt_bliss_eval = eval_almanac_splits(
        m_pt, device, drug_emb_t, all_cell_gex_t,
        alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y, test_splits,
        batch_size=512, bliss_from_pretrained_mono=True,
    )
    print(f"  [pretrain_bliss ZERO-SHOT] Test 4x4 RMSE: " +
          " | ".join(f"{k}={v['rmse_4x4']:.2f}" for k, v in pt_bliss_eval.items()))
    summary["arms"]["pretrain_bliss"] = {
        "best_epoch": best_pt_ep,
        "best_val_rmse_pg": best_pt_val,
        "best_test": pt_bliss_eval,
        "history": pt_hist,
    }
    del m_pt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Downstream ALMANAC arms initialized from exact `best_pt_state`
    downstream_arms = [("free_ft", "free_ft")] if args.skip_extra_arms else [
        ("synergy_only_nobias", "synergy_only_nobias"),
        ("synergy_plus_bias", "synergy_plus_bias"),
        ("anchored_ft", "anchored_ft"),
        ("free_ft", "free_ft"),
    ]
    for arm_name, mode in downstream_arms:
        m_arm = build_official_deepsynba(dsb_repo_dir)
        m_arm.load_state_dict(best_pt_state)
        summary["arms"][arm_name] = train_almanac_arm(
            arm_name, m_arm, device, drug_emb_t, all_cell_gex_t,
            alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y, train_idxs, val_splits, test_splits,
            alm_drug_emb_101, train_cell_gex, alm_bio_vec,
            mode=mode, epochs=args.almanac_epochs, patience=args.almanac_patience,
            batch_size=args.almanac_batch_size, seed=args.seed, out_dir=out_dir,
            drift_rows=drift_rows, t_global_start=t_global_start, max_total_hours=args.max_total_hours,
        )
        del m_arm
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Save summary + drift CSV
    summary["total_elapsed_sec"] = round(time.time() - t_global_start, 1)
    with open(out_dir / "suite_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(drift_rows).to_csv(out_dir / "drift_trajectory.csv", index=False)

    print("\n================ FINAL 4x4 RMSE SUMMARY ================")
    header = f"{'Arm':22s} | {'LPO':>6s} | {'LCO':>6s} | {'LODO':>6s} | {'LDO':>6s} | {'LDCO':>6s}"
    print(header)
    print("-" * len(header))
    for arm, info in summary["arms"].items():
        te = info["best_test"]
        print(
            f"{arm:22s} | "
            f"{te['TestUnseenPair']['rmse_4x4']:6.2f} | "
            f"{te['TestUnseenCell']['rmse_4x4']:6.2f} | "
            f"{te['TestUnseenDrug1']['rmse_4x4']:6.2f} | "
            f"{te['TestUnseenDrugBoth']['rmse_4x4']:6.2f} | "
            f"{te['TestUnseenDrugAndCell']['rmse_4x4']:6.2f}"
        )
    print(f"Total elapsed: {summary['total_elapsed_sec']/60.0:.1f} min")


if __name__ == "__main__":
    main()
