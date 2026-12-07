#!/usr/bin/env python3
"""
Clean, minimal, leak-free Stage 1 (NCI-60 DTP monotherapy pretraining)
+ Arm B1 (Low-LR Stage 2 ALMANAC fine-tuning) for DeepSynBa (Softplus),
with built-in Part A representation drift probes (RSA(Chem), SNE KL, RSA(Bio), Dead-ReLU).

Design locked with user:
  - Single fixed random ALMANAC split (v1): LPO / LCO / LODO / LDO / LDCO
  - Stage 1: Purged NCI-60 DTP DOSERESP.csv (44 TrainCells only; ALL 101 ALMANAC drugs purged)
      * Unmodified DeepSynBa (Softplus), bias=False in Stage 1
      * Random (drugA_curve, drugB_curve, cell) pairing, K=5 padded doses + mask
      * Exact 1D Hill (in ALMANAC NOTZ u in (0, 1]) -> forward physics layer g(u; r=0.25) -> DTP %Growth
      * DD-PRiSM KDE density-weighted MSE: w(g) = 1 - 0.75 * p_kde(g) fit strictly on S1 train
      * Early stopping strictly on Stage1_ValUnseenDrug (1,000 held-out purged NCI-60 drugs)
  - Arm B1 (Stage 2): Load drug_cell_agg + 6 mono Hill heads (e1, logC1, h1, e2, logC2, h2)
      * Fresh combo heads (e3, alpha, sigma) + bias_predictor1/2 (bias=True)
      * Differential LR: drug_cell_agg = 1e-5 (0.1x), all heads = 1e-4 (official DSB LR)
      * Official DeepSynBa unweighted MSELoss on 4x4 NOTZ
      * Fair early stopping strictly on Val-LODO (4x4 RMSE)
"""
import argparse
import gc
import json
import math
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from scipy.spatial.distance import pdist, squareform
from scipy.stats import gaussian_kde, pearsonr, spearmanr

# Canonical short names matching user convention
SPLIT_SHORT_MAP = {
    "ValUnseenPair": "Val-LPO",
    "ValUnseenCell": "Val-LCO",
    "ValUnseenDrug1": "Val-LODO",
    "ValUnseenDrugBoth": "Val-LDO",
    "TestUnseenPair": "LPO",
    "TestUnseenCell": "LCO",
    "TestUnseenDrug1": "LODO",
    "TestUnseenDrugBoth": "LDO",
    "TestUnseenDrugAndCell": "LDCO",
}

DOSERESP_URL = (
    "https://wiki.nci.nih.gov/download/attachments/147193864/"
    "DOSERESP.zip?version=10&modificationDate=1704733010000&api=v2"
)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_cell_key(s: str) -> str:
    s = str(s).upper()
    s = re.sub(r"/ATCC|\(TB\)", "", s)
    return re.sub(r"[^A-Z0-9]", "", s)


# ---------------------------------------------------------------------------
# 1. Exact DeepSynBa (Softplus) Architecture
# ---------------------------------------------------------------------------
class PredictionHead(nn.Module):
    def __init__(self, in_channels: int, emb_size: int, final_act: str):
        super().__init__()
        layers = [
            nn.Linear(in_channels, emb_size),
            nn.BatchNorm1d(emb_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(emb_size, 1),
        ]
        if final_act == "sigmoid":
            layers.append(nn.Sigmoid())
        elif final_act == "softplus":
            layers.append(nn.Softplus())
        elif final_act == "none":
            pass
        else:
            raise ValueError(f"Unknown final_act: {final_act}")
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DoseResponseBiasHead(nn.Module):
    """Official DeepSynBa DoseResponsePredictor (4 grid bias weights)."""
    def __init__(self, in_channels: int, emb_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, emb_size),
            nn.BatchNorm1d(emb_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(emb_size, 4),
        )

    def forward(self, x):
        return self.net(x)


class DeepSynBaSoftplus(nn.Module):
    MONO_HEADS = ("e1_mean", "logC1_mean", "h1_mean", "e2_mean", "logC2_mean", "h2_mean")
    COMBO_HEADS = ("e3_mean", "alpha_mean", "sigma_mean")
    TARGET_ACTS = {
        "e1_mean": "sigmoid",
        "e2_mean": "sigmoid",
        "e3_mean": "sigmoid",
        "logC1_mean": "none",
        "logC2_mean": "none",
        "h1_mean": "softplus",
        "h2_mean": "softplus",
        "sigma_mean": "softplus",
        "alpha_mean": "softplus",
    }

    def __init__(self, gene_dim: int = 976, drug_dim: int = 768, gene_channel: int = 256, emb_size: int = 2048):
        super().__init__()
        in_channels = gene_dim + drug_dim
        self.drug_cell_agg = nn.Sequential(
            nn.Linear(in_channels, gene_channel),
            nn.BatchNorm1d(gene_channel),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.predictors = nn.ModuleDict(
            {
                k: PredictionHead(gene_channel * 2, emb_size, act)
                for k, act in self.TARGET_ACTS.items()
            }
        )
        self.bias_predictor1 = DoseResponseBiasHead(gene_channel * 2, emb_size)
        self.bias_predictor2 = DoseResponseBiasHead(gene_channel * 2, emb_size)

        for name, param in self.drug_cell_agg.named_parameters():
            if "weight" in name and param.ndim > 1:
                nn.init.kaiming_normal_(param.data)
            elif "bias" in name:
                nn.init.constant_(param.data, 0.0)

    def encode_pair(self, drug1_emb, drug2_emb, cell_gex):
        in1 = torch.cat((cell_gex, drug1_emb), dim=1)
        in2 = torch.cat((cell_gex, drug2_emb), dim=1)
        h1 = self.drug_cell_agg(in1)
        h2 = self.drug_cell_agg(in2)
        return torch.cat((h1, h2), dim=1)

    @staticmethod
    def hill_1d_notz_u(x_uM, e, logC, h):
        """
        Exact 1D reduction of synba_likelihood_2d at other_dose = 0.
        Returns u = T/C in (0, 1] (ALMANAC NOTZ / 100).
        """
        log_x = torch.log(torch.clamp(x_uM, min=1e-7))
        a = logC * h
        b = log_x * h
        m = torch.maximum(a, b)
        ea = torch.exp(a - m)
        eb = torch.exp(b - m)
        return (ea + eb * e) / (ea + eb)

    @staticmethod
    def notz_u_to_dtp_pg(u, r: float = 0.25):
        """Exact NCI-60 SRB assay forward physics layer: u = T/C in (0, 1] -> DTP %Growth in (-100, +100]."""
        return torch.where(u >= r, 100.0 * (u - r) / (1.0 - r), 100.0 * (u - r) / r)

    def forward_stage1_mono(self, drug1_emb, drug2_emb, cell_gex, doses1_uM, doses2_uM, r: float = 0.25):
        mv = self.encode_pair(drug1_emb, drug2_emb, cell_gex)
        e1 = self.predictors["e1_mean"](mv)
        logC1 = self.predictors["logC1_mean"](mv)
        h1 = self.predictors["h1_mean"](mv)
        e2 = self.predictors["e2_mean"](mv)
        logC2 = self.predictors["logC2_mean"](mv)
        h2 = self.predictors["h2_mean"](mv)

        u1 = self.hill_1d_notz_u(doses1_uM, e1, logC1, h1)
        u2 = self.hill_1d_notz_u(doses2_uM, e2, logC2, h2)
        pg1 = self.notz_u_to_dtp_pg(u1, r=r)
        pg2 = self.notz_u_to_dtp_pg(u2, r=r)
        return pg1, pg2, u1, u2

    @staticmethod
    def synba_likelihood_2d(x_1, x_2, e_1, e_2, e_3, logC_1, logC_2, h_1, h_2, alpha):
        e_0 = 100.0
        x_1 = x_1 + 1e-6
        x_2 = x_2 + 1e-6
        lx1 = torch.log(x_1)
        lx2 = torch.log(x_2)
        tA = logC_1 * h_1 + logC_2 * h_2
        tB = lx1 * h_1 + logC_2 * h_2
        tC = logC_1 * h_1 + lx2 * h_2
        tD = lx1 * h_1 + lx2 * h_2
        max_exp = torch.maximum(torch.maximum(tA, tB), torch.maximum(tC, tD))
        eA = torch.exp(tA - max_exp)
        eB = torch.exp(tB - max_exp)
        eC = torch.exp(tC - max_exp)
        eD = torch.exp(tD - max_exp)
        num = eA * e_0 + eB * e_1 * e_0 + eC * e_2 * e_0 + eD * e_3 * e_0 * alpha
        den = eA + eB + eC + eD * alpha
        return num / den

    def forward_stage2_4x4(self, drug1_emb, drug2_emb, cell_gex, d1_uM, d2_uM, use_bias: bool = True):
        b = drug1_emb.shape[0]
        mv = self.encode_pair(drug1_emb, drug2_emb, cell_gex)
        out = {k: self.predictors[k](mv).unsqueeze(2) for k in self.TARGET_ACTS}
        x1_grid = d1_uM.reshape(b, 4, 1).expand(b, 4, 4)
        x2_grid = d2_uM.reshape(b, 1, 4).expand(b, 4, 4)
        y = self.synba_likelihood_2d(
            x1_grid,
            x2_grid,
            out["e1_mean"],
            out["e2_mean"],
            out["e3_mean"],
            out["logC1_mean"],
            out["logC2_mean"],
            out["h1_mean"],
            out["h2_mean"],
            out["alpha_mean"],
        )
        if use_bias:
            b1 = self.bias_predictor1(mv).reshape(b, 4, 1).expand(b, 4, 4)
            b2 = self.bias_predictor2(mv).reshape(b, 1, 4).expand(b, 4, 4)
            y = y + b1 * x1_grid + b2 * x2_grid
        return y


# ---------------------------------------------------------------------------
# 2. Part A Representation Drift Probes (RSA(Chem), SNE KL, RSA(Bio), Dead-ReLU)
# ---------------------------------------------------------------------------
def _sne_affinities(D_sq: np.ndarray, perplexity: float = 15.0, n_iter: int = 40) -> np.ndarray:
    """Symmetric SNE joint probability matrix P from squared pairwise distances."""
    n = D_sq.shape[0]
    target_H = math.log(min(perplexity, max(2.0, (n - 1) / 3.0)))
    P = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        lo, hi = 1e-10, 1e6
        d_i = np.delete(D_sq[i], i)
        beta = 1.0
        for _ in range(n_iter):
            p = np.exp(-d_i * beta)
            s = p.sum()
            if s <= 1e-30:
                hi = beta
                beta = 0.5 * (lo + hi)
                continue
            p /= s
            H = -np.sum(p * np.log(np.maximum(p, 1e-30)))
            if abs(H - target_H) < 1e-4:
                break
            if H > target_H:
                lo = beta
                beta = beta * 2.0 if hi >= 1e6 else 0.5 * (lo + hi)
            else:
                hi = beta
                beta = 0.5 * (lo + hi)
        row = np.insert(p, i, 0.0)
        P[i] = row
    P = 0.5 * (P + P.T)
    P = np.maximum(P / np.maximum(P.sum(), 1e-30), 1e-12)
    return P


def compute_partA_probe(
    model: DeepSynBaSoftplus,
    device: torch.device,
    alm_drug_emb_std: np.ndarray,  # (101, 768) standardized MoLFormer
    alm_drug_emb_raw: np.ndarray,  # (101, 768) raw MoLFormer (exact Part A chem geometry)
    train_cell_gex: np.ndarray,    # (44, 976)
    alm_bio_vec: np.ndarray,       # (101, 44*3) ALMANAC mono viability profiles
    train_drug_idx: np.ndarray,
    test_drug_idx: np.ndarray,
) -> tuple[dict, np.ndarray]:
    """Extract cell-averaged 256-d drug_cell_agg representations and compute Part A geometry metrics."""
    model.eval()
    n_drugs = alm_drug_emb_std.shape[0]
    n_cells = train_cell_gex.shape[0]
    gex_t = torch.from_numpy(train_cell_gex).to(device)  # (44, 976)
    enc_mean = np.zeros((n_drugs, 256), dtype=np.float32)
    active_any = np.zeros(256, dtype=bool)
    with torch.no_grad():
        for i in range(n_drugs):
            d_t = torch.from_numpy(alm_drug_emb_std[i : i + 1]).to(device).expand(n_cells, -1)
            h = model.drug_cell_agg(torch.cat((gex_t, d_t), dim=1))  # (44, 256), eval mode (no dropout)
            h_np = h.cpu().numpy()
            enc_mean[i] = h_np.mean(axis=0)
            active_any |= (h_np > 0.0).any(axis=0)

    dead_relu_pct = float(100.0 * (1.0 - active_any.mean()))

    def subset_metrics(idx, prefix):
        E = enc_mean[idx]
        C = alm_drug_emb_raw[idx]
        B = alm_bio_vec[idx]
        d_enc = pdist(E, metric="cosine")
        d_chem = pdist(C, metric="cosine")
        d_bio = pdist(B, metric="euclidean")
        d_enc = np.nan_to_num(d_enc, nan=1.0)
        d_chem = np.nan_to_num(d_chem, nan=1.0)
        rsa_chem = float(spearmanr(d_enc, d_chem).statistic) if np.std(d_enc) > 1e-8 else 0.0
        rsa_bio = float(spearmanr(d_enc, d_bio).statistic) if np.std(d_enc) > 1e-8 else 0.0

        # SNE KL(P_chem || Q_enc) on L2-normalized vectors
        C_n = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)
        E_n = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
        P = _sne_affinities(squareform(pdist(C_n, "sqeuclidean")), perplexity=min(15.0, max(3.0, len(idx) / 4.0)))
        Q = _sne_affinities(squareform(pdist(E_n, "sqeuclidean")), perplexity=min(15.0, max(3.0, len(idx) / 4.0)))
        sne_kl = float(np.sum(P * np.log(P / Q)))
        return {
            f"{prefix}_rsa_chem": round(rsa_chem, 4),
            f"{prefix}_rsa_bio": round(rsa_bio, 4),
            f"{prefix}_sne_kl": round(sne_kl, 4),
        }

    metrics = {"dead_relu_pct": round(dead_relu_pct, 2)}
    metrics.update(subset_metrics(np.arange(n_drugs), "all101"))
    metrics.update(subset_metrics(train_drug_idx, "train71"))
    metrics.update(subset_metrics(test_drug_idx, "test20"))
    return metrics, enc_mean


# ---------------------------------------------------------------------------
# 3. Data Downloading & DOSERESP Curve Extraction
# ---------------------------------------------------------------------------
def download_and_extract_doseresp(work_dir: Path, retries: int = 3) -> Path:
    raw_dir = work_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "DOSERESP.zip"
    ext_dir = raw_dir / "doseresp"
    existing = [p for p in ext_dir.rglob("*.csv") if "__MACOSX" not in str(p)] if ext_dir.exists() else []
    if existing:
        existing.sort(key=lambda p: p.stat().st_size, reverse=True)
        print(f"  [cached] {existing[0]} ({existing[0].stat().st_size / 1e6:.1f} MB)")
        return existing[0]

    if not zip_path.exists() or zip_path.stat().st_size < 10_000_000:
        tmp = zip_path.with_suffix(".zip.part")
        last_err = None
        for attempt in range(1, retries + 1):
            try:
                t0 = time.time()
                print(f"  [downloading {attempt}/{retries}] DOSERESP.zip ...")
                req = urllib.request.Request(DOSERESP_URL, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                if tmp.stat().st_size < 10_000_000:
                    raise RuntimeError(f"DOSERESP.zip too small: {tmp.stat().st_size} bytes")
                tmp.rename(zip_path)
                print(f"    downloaded {zip_path.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s")
                last_err = None
                break
            except Exception as e:
                last_err = e
                print(f"    download attempt {attempt} failed: {e}")
                if tmp.exists():
                    tmp.unlink()
                time.sleep(5)
        if last_err is not None:
            raise last_err

    ext_dir.mkdir(parents=True, exist_ok=True)
    print(f"  [extracting] {zip_path.name} ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(ext_dir)
    except NotImplementedError:
        if shutil.which("unzip"):
            subprocess.check_call(["unzip", "-oq", str(zip_path), "-d", str(ext_dir)])
        elif shutil.which("7z"):
            subprocess.check_call(["7z", "x", "-y", f"-o{ext_dir}", str(zip_path)], stdout=subprocess.DEVNULL)
        else:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "zipfile-deflate64"])
            import zipfile_deflate64 as zf64
            with zf64.ZipFile(zip_path, "r") as zf:
                zf.extractall(ext_dir)

    found = [p for p in ext_dir.rglob("*.csv") if "__MACOSX" not in str(p)]
    assert found, f"No CSV found inside {zip_path}"
    found.sort(key=lambda p: p.stat().st_size, reverse=True)
    print(f"    extracted {found[0].name} ({found[0].stat().st_size / 1e6:.1f} MB)")
    return found[0]


def build_stage1_curves_from_doseresp(
    doseresp_csv: Path,
    nsc_to_master: dict,
    train_cell_norm_to_idx: dict,
    cache_path: Path,
    K: int = 5,
):
    """
    Stream DOSERESP.csv -> strictly purged (master_idx, cell_idx) curves padded to K=5.
    Zero ALMANAC drugs and zero Val/Test cells can ever enter this array.
    """
    if cache_path.exists():
        print(f"  [cached] Loading Stage-1 curves from {cache_path}")
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}

    t0 = time.time()
    print(f"  Streaming {doseresp_csv} ...")
    chunks = []
    n_raw = 0
    for ch in pd.read_csv(
        doseresp_csv,
        usecols=["NSC", "CONCENTRATION_UNIT", "CONCENTRATION", "CELL_NAME", "AVERAGE_GIPRCNT"],
        chunksize=500_000,
        low_memory=False,
    ):
        n_raw += len(ch)
        ch = ch[ch["CONCENTRATION_UNIT"] == "M"]
        if len(ch) == 0:
            continue
        ch["NSC"] = pd.to_numeric(ch["NSC"], errors="coerce")
        ch["CONCENTRATION"] = pd.to_numeric(ch["CONCENTRATION"], errors="coerce")
        ch["AVERAGE_GIPRCNT"] = pd.to_numeric(ch["AVERAGE_GIPRCNT"], errors="coerce")
        ch = ch.dropna(subset=["NSC", "CONCENTRATION", "CELL_NAME", "AVERAGE_GIPRCNT"])
        ch["NSC"] = ch["NSC"].astype(np.int64)
        ch["master_idx"] = ch["NSC"].map(nsc_to_master)
        ch = ch.dropna(subset=["master_idx"])
        if len(ch) == 0:
            continue
        ch["cell_idx"] = ch["CELL_NAME"].map(lambda s: train_cell_norm_to_idx.get(norm_cell_key(s), -1))
        ch = ch[ch["cell_idx"] >= 0]
        if len(ch) == 0:
            continue
        log10_uM = ch["CONCENTRATION"].values.astype(np.float32) + 6.0
        pg = ch["AVERAGE_GIPRCNT"].values.astype(np.float32)
        ok = (log10_uM >= -6.0) & (log10_uM <= 4.0) & (pg >= -100.0) & (pg <= 150.0)
        if not ok.any():
            continue
        chunks.append(
            pd.DataFrame(
                {
                    "master_idx": ch["master_idx"].values[ok].astype(np.int32),
                    "cell_idx": ch["cell_idx"].values[ok].astype(np.int16),
                    "log10_uM": np.round(log10_uM[ok], 2).astype(np.float32),
                    "pg": pg[ok].astype(np.float32),
                }
            )
        )

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()
    print(f"    Streamed {n_raw:,} raw rows -> {len(df):,} strictly purged (TrainCells-only) rows in {time.time()-t0:.1f}s")

    # Median aggregate replicates per (master_idx, cell_idx, log10_uM)
    df = df.groupby(["master_idx", "cell_idx", "log10_uM"], sort=True, as_index=False)["pg"].median()
    print(f"    After median replicate aggregation: {len(df):,} unique (drug, cell, dose) points")

    # Pack into padded (N_curves, K) arrays using fast numpy split on sorted (master_idx, cell_idx)
    m_arr = df["master_idx"].values
    c_arr = df["cell_idx"].values
    d_arr = (10.0 ** df["log10_uM"].values.astype(np.float64)).astype(np.float32)
    y_arr = df["pg"].values.astype(np.float32)
    keys = m_arr.astype(np.int64) * 1024 + c_arr.astype(np.int64)
    assert (np.diff(keys) >= 0).all(), "Curve keys not sorted after groupby!"
    boundaries = np.flatnonzero(np.diff(keys) != 0) + 1
    starts = np.concatenate([[0], boundaries])
    ends = np.concatenate([boundaries, [len(keys)]])
    lengths = ends - starts
    keep = lengths >= 2
    starts = starts[keep]
    ends = ends[keep]
    n_curves = len(starts)

    curve_master = np.empty(n_curves, dtype=np.int32)
    curve_cell = np.empty(n_curves, dtype=np.int16)
    curve_doses = np.ones((n_curves, K), dtype=np.float32)
    curve_pg = np.zeros((n_curves, K), dtype=np.float32)
    curve_mask = np.zeros((n_curves, K), dtype=np.float32)

    for i in range(n_curves):
        s, e = starts[i], ends[i]
        curve_master[i] = m_arr[s]
        curve_cell[i] = c_arr[s]
        L = e - s
        if L <= K:
            curve_doses[i, :L] = d_arr[s:e]
            curve_pg[i, :L] = y_arr[s:e]
            curve_mask[i, :L] = 1.0
        else:
            # Evenly span lowest-to-highest concentration
            pick = np.linspace(0, L - 1, K).round().astype(np.int64)
            curve_doses[i] = d_arr[s + pick]
            curve_pg[i] = y_arr[s + pick]
            curve_mask[i] = 1.0

    out = {
        "curve_master": curve_master,
        "curve_cell": curve_cell,
        "curve_doses": curve_doses,
        "curve_pg": curve_pg,
        "curve_mask": curve_mask,
    }
    np.savez_compressed(cache_path, **out)
    print(
        f"    Packed {n_curves:,} curves ({len(np.unique(curve_master)):,} unique purged drugs x "
        f"{len(np.unique(curve_cell))} TrainCells) in {time.time()-t0:.1f}s"
    )
    return out


# ---------------------------------------------------------------------------
# 4. Stage 1 Training & Evaluation
# ---------------------------------------------------------------------------
def build_kde_weight_lut(train_pg_values: np.ndarray, gamma: float = 0.75, seed: int = 42) -> np.ndarray:
    """DD-PRiSM exact KDE density weighting w(g) = 1 - gamma * p_kde_minmax(g) on integer bins [-110..+150]."""
    rng = np.random.default_rng(seed)
    n_sub = min(200_000, len(train_pg_values))
    sample = rng.choice(train_pg_values, size=n_sub, replace=False) if len(train_pg_values) > n_sub else train_pg_values
    kde = gaussian_kde(sample)
    grid = np.arange(-110, 151, 1, dtype=np.float64)
    dens = kde(grid)
    dens_mm = (dens - dens.min()) / max(dens.max() - dens.min(), 1e-12)
    weights = (1.0 - gamma * dens_mm).astype(np.float32)
    return weights  # index = clip(round(g), -110, 150) + 110


def lookup_kde_weights(pg_tensor: torch.Tensor, lut_t: torch.Tensor) -> torch.Tensor:
    idx = torch.clamp(torch.round(pg_tensor).long(), -110, 150) + 110
    return lut_t[idx]


def make_epoch_pairs_by_cell(curve_indices: np.ndarray, curve_cells: np.ndarray, curve_drugs: np.ndarray, rng: np.random.Generator):
    """Pair two random DIFFERENT purged drugs on the same cell c."""
    pA_list, pB_list = [], []
    for c in np.unique(curve_cells[curve_indices]):
        idx_c = curve_indices[curve_cells[curve_indices] == c]
        if len(idx_c) < 2:
            continue
        perm = rng.permutation(idx_c)
        half = len(perm) // 2
        a, b = perm[:half], perm[half : 2 * half]
        diff = curve_drugs[a] != curve_drugs[b]
        if diff.any():
            pA_list.append(a[diff])
            pB_list.append(b[diff])
    pA = np.concatenate(pA_list)
    pB = np.concatenate(pB_list)
    order = rng.permutation(len(pA))
    return pA[order], pB[order]


@torch.no_grad()
def eval_stage1(
    model: DeepSynBaSoftplus,
    device: torch.device,
    pA: np.ndarray,
    pB: np.ndarray,
    curves: dict,
    drug_emb_std_t: torch.Tensor,
    cell_gex_t: torch.Tensor,
    kde_lut_t: torch.Tensor,
    batch_size: int = 1024,
    r: float = 0.25,
) -> dict:
    model.eval()
    c_master = curves["curve_master"]
    c_cell = curves["curve_cell"]
    c_doses = curves["curve_doses"]
    c_pg = curves["curve_pg"]
    c_mask = curves["curve_mask"]

    sum_wmse = 0.0
    sum_mse = 0.0
    sum_cyto_mse = 0.0
    n_pts = 0.0
    n_cyto = 0.0
    preds_sample, trues_sample = [], []

    for s in range(0, len(pA), batch_size):
        ia, ib = pA[s : s + batch_size], pB[s : s + batch_size]
        d1 = drug_emb_std_t[c_master[ia]].to(device, non_blocking=True)
        d2 = drug_emb_std_t[c_master[ib]].to(device, non_blocking=True)
        cg = cell_gex_t[c_cell[ia]].to(device, non_blocking=True)
        x1 = torch.from_numpy(c_doses[ia]).to(device, non_blocking=True)
        x2 = torch.from_numpy(c_doses[ib]).to(device, non_blocking=True)
        y1 = torch.from_numpy(c_pg[ia]).to(device, non_blocking=True)
        y2 = torch.from_numpy(c_pg[ib]).to(device, non_blocking=True)
        m1 = torch.from_numpy(c_mask[ia]).to(device, non_blocking=True)
        m2 = torch.from_numpy(c_mask[ib]).to(device, non_blocking=True)

        pg1, pg2, _, _ = model.forward_stage1_mono(d1, d2, cg, x1, x2, r=r)
        for pred, targ, mask in ((pg1, y1, m1), (pg2, y2, m2)):
            err2 = (pred - targ) ** 2
            w = lookup_kde_weights(targ, kde_lut_t)
            sum_wmse += float((w * err2 * mask).sum().item())
            sum_mse += float((err2 * mask).sum().item())
            n_pts += float(mask.sum().item())
            cyto = (targ < 0.0) & (mask > 0.5)
            if cyto.any():
                sum_cyto_mse += float(err2[cyto].sum().item())
                n_cyto += float(cyto.sum().item())
            if len(preds_sample) < 64:
                vm = mask > 0.5
                preds_sample.append(pred[vm].cpu().numpy())
                trues_sample.append(targ[vm].cpu().numpy())

    yp = np.concatenate(preds_sample)
    yt = np.concatenate(trues_sample)
    pcc = float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-6 else 0.0
    return {
        "kde_wmse": round(sum_wmse / max(n_pts, 1.0), 3),
        "rmse": round(math.sqrt(sum_mse / max(n_pts, 1.0)), 3),
        "cyto_rmse": round(math.sqrt(sum_cyto_mse / max(n_cyto, 1.0)), 3) if n_cyto > 0 else float("nan"),
        "pcc": round(pcc, 4),
    }


@torch.no_grad()
def eval_stage1_zeroshot_almanac_mono(
    model: DeepSynBaSoftplus,
    device: torch.device,
    indices: np.ndarray,
    alm_d1_idx: np.ndarray,
    alm_d2_idx: np.ndarray,
    alm_c_idx: np.ndarray,
    alm_x1_uM: np.ndarray,
    alm_x2_uM: np.ndarray,
    alm_mats: np.ndarray,
    drug_emb_std_t: torch.Tensor,
    all_cell_gex_t: torch.Tensor,
    batch_size: int = 512,
) -> dict:
    """Zero-shot Stage-1 evaluation on ALMANAC monotherapy edges ONLY (NOTZ 0..100 scale)."""
    model.eval()
    preds_all, trues_all = [], []
    for s in range(0, len(indices), batch_size):
        sub = indices[s : s + batch_size]
        d1 = drug_emb_std_t[alm_d1_idx[sub]].to(device, non_blocking=True)
        d2 = drug_emb_std_t[alm_d2_idx[sub]].to(device, non_blocking=True)
        cg = all_cell_gex_t[alm_c_idx[sub]].to(device, non_blocking=True)
        x1 = torch.from_numpy(alm_x1_uM[sub, 1:]).to(device, non_blocking=True)  # 3 nonzero doses
        x2 = torch.from_numpy(alm_x2_uM[sub, 1:]).to(device, non_blocking=True)
        _, _, u1, u2 = model.forward_stage1_mono(d1, d2, cg, x1, x2, r=0.25)
        p1 = (u1 * 100.0).cpu().numpy()
        p2 = (u2 * 100.0).cpu().numpy()
        t1 = alm_mats[sub, 1:, 0]
        t2 = alm_mats[sub, 0, 1:]
        preds_all.append(np.concatenate([p1.ravel(), p2.ravel()]))
        trues_all.append(np.concatenate([t1.ravel(), t2.ravel()]))
    yp = np.concatenate(preds_all).astype(np.float64)
    yt = np.concatenate(trues_all).astype(np.float64)
    mse = float(np.mean((yp - yt) ** 2))
    var = float(np.mean((yt - yt.mean()) ** 2))
    r2 = 1.0 - mse / max(var, 1e-12)
    pcc = float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-8 else 0.0
    return {
        "n_mono_pts": int(len(yt)),
        "mono_rmse_notz": round(math.sqrt(mse), 3),
        "mono_r2_notz": round(r2, 4),
        "mono_pcc_notz": round(pcc, 4),
    }


@torch.no_grad()
def eval_stage1_zeroshot_bliss_4x4(
    model: DeepSynBaSoftplus,
    device: torch.device,
    indices: np.ndarray,
    alm_d1_idx: np.ndarray,
    alm_d2_idx: np.ndarray,
    alm_c_idx: np.ndarray,
    alm_x1_uM: np.ndarray,
    alm_x2_uM: np.ndarray,
    alm_mats: np.ndarray,
    drug_emb_std_t: torch.Tensor,
    all_cell_gex_t: torch.Tensor,
    batch_size: int = 512,
    r: float = 0.25,
) -> dict:
    """Zero-shot Stage-1 evaluation on full 4x4 ALMANAC matrices via Bliss independence (u1 * u2 * 100)."""
    model.eval()
    preds = np.empty((len(indices), 4, 4), dtype=np.float32)
    trues = alm_mats[indices]
    for s in range(0, len(indices), batch_size):
        sub = indices[s : s + batch_size]
        b = len(sub)
        d1 = drug_emb_std_t[alm_d1_idx[sub]].to(device, non_blocking=True)
        d2 = drug_emb_std_t[alm_d2_idx[sub]].to(device, non_blocking=True)
        cg = all_cell_gex_t[alm_c_idx[sub]].to(device, non_blocking=True)
        x1 = torch.from_numpy(alm_x1_uM[sub, 1:]).to(device, non_blocking=True)
        x2 = torch.from_numpy(alm_x2_uM[sub, 1:]).to(device, non_blocking=True)
        _, _, u1, u2 = model.forward_stage1_mono(d1, d2, cg, x1, x2, r=r)
        ones = torch.ones((b, 1), device=device, dtype=u1.dtype)
        u1_full = torch.cat([ones, u1], dim=1)  # (b, 4)
        u2_full = torch.cat([ones, u2], dim=1)  # (b, 4)
        y_bliss = 100.0 * u1_full.unsqueeze(2) * u2_full.unsqueeze(1)
        preds[s : s + b] = y_bliss.cpu().numpy()

    def _stats(yt, yp):
        yt_f = yt.ravel().astype(np.float64)
        yp_f = yp.ravel().astype(np.float64)
        mse = float(np.mean((yp_f - yt_f) ** 2))
        var = float(np.mean((yt_f - yt_f.mean()) ** 2))
        r2 = 1.0 - mse / max(var, 1e-12)
        pcc = float(pearsonr(yt_f, yp_f)[0]) if np.std(yp_f) > 1e-8 else 0.0
        return round(math.sqrt(mse), 3), round(r2, 4), round(pcc, 4)

    rmse4, r2_4, pcc4 = _stats(trues, preds)
    rmse3, r2_3, pcc3 = _stats(trues[:, 1:, 1:], preds[:, 1:, 1:])
    return {
        "n": int(len(indices)),
        "rmse_4x4": rmse4,
        "r2_4x4": r2_4,
        "pcc_4x4": pcc4,
        "rmse_3x3": rmse3,
        "r2_3x3": r2_3,
        "pcc_3x3": pcc3,
    }


# ---------------------------------------------------------------------------
# 5. Stage 2 (Arm B1) Evaluation Helper
# ---------------------------------------------------------------------------
@torch.no_grad()
def eval_stage2_split(
    model: DeepSynBaSoftplus,
    device: torch.device,
    indices: np.ndarray,
    alm_d1_idx: np.ndarray,
    alm_d2_idx: np.ndarray,
    alm_c_idx: np.ndarray,
    alm_x1_uM: np.ndarray,
    alm_x2_uM: np.ndarray,
    alm_mats: np.ndarray,
    drug_emb_std_t: torch.Tensor,
    all_cell_gex_t: torch.Tensor,
    batch_size: int = 512,
    use_bias: bool = True,
) -> dict:
    model.eval()
    preds = np.empty((len(indices), 4, 4), dtype=np.float32)
    trues = alm_mats[indices]
    for s in range(0, len(indices), batch_size):
        sub = indices[s : s + batch_size]
        d1 = drug_emb_std_t[alm_d1_idx[sub]].to(device, non_blocking=True)
        d2 = drug_emb_std_t[alm_d2_idx[sub]].to(device, non_blocking=True)
        cg = all_cell_gex_t[alm_c_idx[sub]].to(device, non_blocking=True)
        x1 = torch.from_numpy(alm_x1_uM[sub]).to(device, non_blocking=True)
        x2 = torch.from_numpy(alm_x2_uM[sub]).to(device, non_blocking=True)
        y_hat = model.forward_stage2_4x4(d1, d2, cg, x1, x2, use_bias=use_bias)
        preds[s : s + len(sub)] = y_hat.cpu().numpy()

    def _stats(yt, yp):
        yt_f = yt.ravel().astype(np.float64)
        yp_f = yp.ravel().astype(np.float64)
        mse = float(np.mean((yp_f - yt_f) ** 2))
        var = float(np.mean((yt_f - yt_f.mean()) ** 2))
        r2 = 1.0 - mse / max(var, 1e-12)
        pcc = float(pearsonr(yt_f, yp_f)[0]) if np.std(yp_f) > 1e-8 else 0.0
        return round(math.sqrt(mse), 3), round(r2, 4), round(pcc, 4)

    rmse4, r2_4, pcc4 = _stats(trues, preds)
    rmse3, r2_3, pcc3 = _stats(trues[:, 1:, 1:], preds[:, 1:, 1:])
    return {
        "n": int(len(indices)),
        "rmse_4x4": rmse4,
        "r2_4x4": r2_4,
        "pcc_4x4": pcc4,
        "rmse_3x3": rmse3,
        "r2_3x3": r2_3,
        "pcc_3x3": pcc3,
    }


# ---------------------------------------------------------------------------
# 6. Main Orchestrator
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle-dir", type=str, required=True, help="Dir with locked_almanac_split_v1.{json,parquet}, stage1_purged_nsc_to_master_v1.parquet, master_molformer_fp16.npz")
    parser.add_argument("--dsb-data-dir", type=str, required=True, help="Dir with nci_synergy_dose_response.pickle and features/NCI-60_landmark_gex.csv")
    parser.add_argument("--work-dir", type=str, default="/tmp/dsb_pretrain_work")
    parser.add_argument("--out-dir", type=str, default=str(Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[1].parent)) / "dsb_pretrain_study/outputs"))
    parser.add_argument("--doseresp-csv", type=str, default="", help="Optional path to already-extracted DOSERESP.csv")
    parser.add_argument("--s1-epochs", type=int, default=25)
    parser.add_argument("--s1-patience", type=int, default=6)
    parser.add_argument("--s1-batch-size", type=int, default=512)
    parser.add_argument("--s1-lr", type=float, default=3e-4)
    parser.add_argument("--s2-epochs", type=int, default=60)
    parser.add_argument("--s2-patience", type=int, default=10)
    parser.add_argument("--s2-batch-size", type=int, default=128)
    parser.add_argument("--s2-head-lr", type=float, default=1e-4)
    parser.add_argument("--s2-enc-lr", type=float, default=1e-5)
    parser.add_argument("--r-notz", type=float, default=0.25)
    parser.add_argument("--kde-gamma", type=float, default=0.75)
    parser.add_argument("--max-stage1-hours", type=float, default=6.0, help="Soft wall-clock cap for Stage 1 so Stage 2 always has plenty of time")
    parser.add_argument("--max-total-hours", type=float, default=10.5, help="Soft total wall-clock cap (safe inside Kaggle 12h CPU limit)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drug-features", type=str, default="molformer", choices=["molformer", "ecfp4"], help="Drug input representation: molformer (768-d) or ecfp4 (2048-d log1p ECFP4 counts)")
    parser.add_argument("--ecfp4-dir", type=str, default="", help="Dir containing ecfp4_counts_csr.npz and ecfp4_binary_packed.npz (required if --drug-features ecfp4)")
    parser.add_argument("--drug-ohe", action="store_true", help="Replace drug embeddings with z-scored random 768-d Gaussian IDs (keeps real 976-d GEX)")
    parser.add_argument("--run-normal-scratch", action="store_true", help="Also train matched 12.1M from-scratch ALMANAC control using real MoLFormer")
    parser.add_argument("--smoke-test", action="store_true", help="Fast local CPU dry-run on synthetic S1 + mini ALMANAC")
    args = parser.parse_args()

    t_global_start = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        n_cpu = os.cpu_count() or 4
        torch.set_num_threads(n_cpu)
        print(f"CPU mode: using {torch.get_num_threads()} PyTorch threads (os.cpu_count={n_cpu})")
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = Path(args.bundle_dir)
    dsb_data_dir = Path(args.dsb_data_dir)

    print(
        f"=== DeepSynBa 12M KDE Pretraining + Fine-tuning | device={device} | "
        f"drug_features={args.drug_features} | drug_ohe={args.drug_ohe} | "
        f"run_normal_scratch={args.run_normal_scratch} | smoke_test={args.smoke_test} ==="
    )

    # 1. Load locked manifest, split parquet, GEX, and drug features
    with open(bundle_dir / "locked_almanac_split_v1.json") as f:
        man = json.load(f)
    split_df = pd.read_parquet(bundle_dir / "locked_almanac_split_v1.parquet")
    nsc_map_df = pd.read_parquet(bundle_dir / "stage1_purged_nsc_to_master_v1.parquet")

    drug_valid_mask = None
    if args.drug_features == "ecfp4":
        assert args.ecfp4_dir, "--ecfp4-dir is required when --drug-features ecfp4"
        ecfp4_dir = Path(args.ecfp4_dir)
        cnt_csr = sp.load_npz(ecfp4_dir / "ecfp4_counts_csr.npz").astype(np.float32)
        bin_npz = np.load(ecfp4_dir / "ecfp4_binary_packed.npz")
        drug_valid_mask = bin_npz["rdkit_valid"].astype(bool)
        assert np.array_equal(bin_npz["row_idx"], np.arange(len(drug_valid_mask))), "ECFP4 row_idx mismatch!"
        real_master_emb_raw = np.log1p(cnt_csr.toarray()).astype(np.float32)  # (63695, 2048)
        del cnt_csr
        gc.collect()
        print(
            f"Loaded master log1p(ECFP4-Count) features: {real_master_emb_raw.shape} "
            f"(rdkit_valid={int(drug_valid_mask.sum()):,}/{len(drug_valid_mask):,}) from {ecfp4_dir}"
        )
    else:
        emb_path_fp16 = bundle_dir / "master_molformer_fp16.npz"
        emb_path_fp32 = Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[1].parent)) / "all_drugs_molformer_master.npz"
        emb_path = emb_path_fp16 if emb_path_fp16.exists() else emb_path_fp32
        real_master_emb_raw = np.load(emb_path)["embeddings"].astype(np.float32)  # (63695, 768)
        print(f"Loaded master MoLFormer embeddings: {real_master_emb_raw.shape} from {emb_path.name}")

    if args.drug_ohe:
        rng_ohe = np.random.default_rng(args.seed + 77777)
        master_emb_raw = rng_ohe.standard_normal(real_master_emb_raw.shape).astype(np.float32)
        print(
            f"[ABLATION: --drug-ohe] Replaced drug embeddings with independent N(0,1) random IDs "
            f"{master_emb_raw.shape} (real 976-d GEX kept unchanged)"
        )
    else:
        master_emb_raw = real_master_emb_raw

    gex_df = pd.read_csv(dsb_data_dir / "features" / "NCI-60_landmark_gex.csv", index_col=0).fillna(0.0)
    train_cells = man["entities"]["train_cells"]
    all_cells = sorted(man["entities"]["cell_to_gex_col"].keys())
    cell_to_gex_col = man["entities"]["cell_to_gex_col"]

    train_cell_gex = np.stack([gex_df[cell_to_gex_col[c]].values.astype(np.float32) for c in train_cells])  # (44, 976)
    all_cell_gex = np.stack([gex_df[cell_to_gex_col[c]].values.astype(np.float32) for c in all_cells])        # (60, 976)
    all_cell_to_idx = {c: i for i, c in enumerate(all_cells)}
    train_cell_norm_to_idx = {norm_cell_key(c): i for i, c in enumerate(train_cells)}

    # ALMANAC drug ordering for Part A probe (101 drugs)
    alm_drugs = sorted(man["entities"]["drug_to_master_idx"].keys())
    alm_master_idx = np.array([man["entities"]["drug_to_master_idx"][d] for d in alm_drugs], dtype=np.int32)
    if drug_valid_mask is not None:
        assert drug_valid_mask[alm_master_idx].all(), "Some ALMANAC drugs have invalid RDKit ECFP4!"
        before_nsc = len(nsc_map_df)
        nsc_map_df = nsc_map_df[drug_valid_mask[nsc_map_df["master_idx"].values]].reset_index(drop=True)
        print(f"Filtered Stage-1 NSC map by rdkit_valid: {len(nsc_map_df):,}/{before_nsc:,} rows kept")
    train_drug_set = set(man["entities"]["train_drugs"])
    test_drug_set = set(man["entities"]["test_drugs"])
    probe_tr_idx = np.array([i for i, d in enumerate(alm_drugs) if d in train_drug_set], dtype=np.int32)
    probe_te_idx = np.array([i for i, d in enumerate(alm_drugs) if d in test_drug_set], dtype=np.int32)

    # 2. Load Stage-1 NCI-60 DTP curves (strictly purged, TrainCells only!)
    if args.smoke_test:
        print("  [smoke-test] Generating synthetic purged Stage-1 curves...")
        rng_sm = np.random.default_rng(args.seed)
        cand_rows = nsc_map_df["master_idx"].unique()[:120]
        n_c = 600
        curves = {
            "curve_master": rng_sm.choice(cand_rows, size=n_c).astype(np.int32),
            "curve_cell": rng_sm.integers(0, len(train_cells), size=n_c, dtype=np.int16),
            "curve_doses": np.tile(np.array([0.01, 0.1, 1.0, 10.0, 100.0], dtype=np.float32), (n_c, 1)),
            "curve_pg": rng_sm.uniform(-80.0, 105.0, size=(n_c, 5)).astype(np.float32),
            "curve_mask": np.ones((n_c, 5), dtype=np.float32),
        }
        args.s1_epochs = 2
        args.s2_epochs = 2
        args.s1_batch_size = 64
        args.s2_batch_size = 64
    else:
        doseresp_csv = Path(args.doseresp_csv) if args.doseresp_csv else download_and_extract_doseresp(work_dir)
        nsc_to_master = dict(zip(nsc_map_df["NSC"].values, nsc_map_df["master_idx"].values))
        curves = build_stage1_curves_from_doseresp(
            doseresp_csv=doseresp_csv,
            nsc_to_master=nsc_to_master,
            train_cell_norm_to_idx=train_cell_norm_to_idx,
            cache_path=work_dir / "stage1_purged_curves_v1.npz",
            K=5,
        )

    # Final hard anti-leakage assertion on Stage-1 curves!
    purge_rows_set = set(man["stage1_purge"]["purge_master_rows"])
    alm_rows_set = set(int(x) for x in alm_master_idx)
    s1_drugs_all = np.unique(curves["curve_master"])
    assert len(set(int(x) for x in s1_drugs_all) & purge_rows_set) == 0, "LEAKAGE: ALMANAC purge row found in Stage 1!"
    assert len(set(int(x) for x in s1_drugs_all) & alm_rows_set) == 0, "LEAKAGE: ALMANAC drug found in Stage 1!"
    assert int(curves["curve_cell"].max()) < len(train_cells), "LEAKAGE: non-TrainCell found in Stage 1!"

    # Stage-1 strict drug-level Train / Val split
    rng = np.random.default_rng(args.seed)
    s1_perm = rng.permutation(s1_drugs_all)
    n_s1_val = min(1000, max(10, len(s1_perm) // 10))
    s1_val_drugs = set(int(x) for x in s1_perm[:n_s1_val])
    s1_tr_drugs = np.array([int(x) for x in s1_perm[n_s1_val:]], dtype=np.int32)

    is_s1_val = np.isin(curves["curve_master"], list(s1_val_drugs))
    s1_val_idx = np.flatnonzero(is_s1_val)
    s1_tr_idx = np.flatnonzero(~is_s1_val)
    print(
        f"Stage-1 split (ZERO ALMANAC overlap verified): "
        f"Train={len(s1_tr_drugs):,} drugs ({len(s1_tr_idx):,} curves) | "
        f"ValUnseenDrug={len(s1_val_drugs):,} drugs ({len(s1_val_idx):,} curves)"
    )

    # Fit feature scaling STRICTLY on Stage-1 Train drugs!
    s1_tr_emb = master_emb_raw[s1_tr_drugs]
    emb_mean = s1_tr_emb.mean(axis=0, keepdims=True).astype(np.float32)
    if args.drug_features == "ecfp4" and not args.drug_ohe:
        # Center + single global RMS scalar matched to sqrt(768) (~27.7, balanced 1:1 with 976-d GEX ~26.7)
        # Avoids rare-bit variance blow-up while preserving exact Euclidean/cosine geometry of log1p(ECFP4-Count)
        tr_rms = float(np.sqrt(np.mean(np.sum((s1_tr_emb - emb_mean) ** 2, axis=1))))
        emb_std = np.array([[max(tr_rms / math.sqrt(768.0), 1e-6)]], dtype=np.float32)
        print(f"ECFP4 scaling (Stage-1 train only): centered_rms={tr_rms:.3f}, divisor={float(emb_std[0, 0]):.4f} (target L2=27.71)")
    else:
        emb_std = np.maximum(s1_tr_emb.std(axis=0, keepdims=True), 1e-6).astype(np.float32)
    master_emb_std = ((master_emb_raw - emb_mean) / emb_std).astype(np.float32)
    drug_emb_std_t = torch.from_numpy(master_emb_std)
    train_cell_gex_t = torch.from_numpy(train_cell_gex)
    all_cell_gex_t = torch.from_numpy(all_cell_gex)

    # Fit KDE weight LUT strictly on Stage-1 Train valid targets
    s1_tr_pg_flat = curves["curve_pg"][s1_tr_idx][curves["curve_mask"][s1_tr_idx] > 0.5]
    kde_lut = build_kde_weight_lut(s1_tr_pg_flat, gamma=args.kde_gamma, seed=args.seed)
    kde_lut_t = torch.from_numpy(kde_lut).to(device)
    print(
        f"Stage-1 KDE weight LUT (gamma={args.kde_gamma}): "
        f"w(-80)={kde_lut[-80+110]:.3f}, w(0)={kde_lut[0+110]:.3f}, w(+99)={kde_lut[99+110]:.3f}"
    )

    # 3. Load ALMANAC 4x4 response matrices & doses once into RAM
    print("Loading ALMANAC 4x4 pickle once into RAM ...")
    with open(dsb_data_dir / "nci_synergy_dose_response.pickle", "rb") as f:
        pkl = pickle.load(f)

    if args.smoke_test:
        # Keep small stratified subset per split tag for 5s CPU smoke test
        keep_parts = []
        for tag, grp in split_df.groupby("split_tag"):
            if tag == "Excluded_ValTestMix":
                continue
            keep_parts.append(grp.head(64))
        split_df = pd.concat(keep_parts, ignore_index=True)

    n_alm = len(split_df)
    alm_d1_idx = split_df["drug1_master_idx"].values.astype(np.int32)
    alm_d2_idx = split_df["drug2_master_idx"].values.astype(np.int32)
    alm_c_idx = np.array([all_cell_to_idx[c] for c in split_df["cell"]], dtype=np.int32)
    alm_x1_uM = np.empty((n_alm, 4), dtype=np.float32)
    alm_x2_uM = np.empty((n_alm, 4), dtype=np.float32)
    alm_mats = np.empty((n_alm, 4, 4), dtype=np.float32)
    for i, (d1, d2, c) in enumerate(zip(split_df["drug1"], split_df["drug2"], split_df["cell"])):
        rec = pkl[f"{d1}_{d2}_{c}"]
        alm_mats[i] = rec["matrix"].astype(np.float32)
        alm_x1_uM[i] = np.asarray(rec["x1_dose"], dtype=np.float32) * 1e6
        alm_x2_uM[i] = np.asarray(rec["x2_dose"], dtype=np.float32) * 1e6
    del pkl
    gc.collect()

    # Build ALMANAC true monotherapy bio profile (101, 44*3) for Part A RSA(Bio) probe
    alm_bio_accum = {}
    tc_to_i = {c: i for i, c in enumerate(train_cells)}
    for i in range(n_alm):
        c = split_df["cell"].iat[i]
        if c not in tc_to_i:
            continue
        ci = tc_to_i[c]
        d1 = split_df["drug1"].iat[i]
        d2 = split_df["drug2"].iat[i]
        alm_bio_accum.setdefault((d1, ci), []).append(alm_mats[i, 1:, 0])
        alm_bio_accum.setdefault((d2, ci), []).append(alm_mats[i, 0, 1:])
    alm_bio_vec = np.full((len(alm_drugs), len(train_cells), 3), 90.0, dtype=np.float32)
    for di, d in enumerate(alm_drugs):
        for ci in range(len(train_cells)):
            if (d, ci) in alm_bio_accum:
                alm_bio_vec[di, ci] = np.mean(alm_bio_accum[(d, ci)], axis=0)
    alm_bio_vec = alm_bio_vec.reshape(len(alm_drugs), -1)

    alm_drug_emb_std = master_emb_std[alm_master_idx]
    alm_drug_emb_raw = real_master_emb_raw[alm_master_idx]  # always real MoLFormer for Part A chem geometry reference
    np.save(out_dir / "alm_drug_emb_std_101.npy", alm_drug_emb_std)
    with open(out_dir / "alm_drugs_101.json", "w") as f:
        json.dump(alm_drugs, f)

    # 4. Initialize model + Epoch-0 runnable checkpoint & Part A drift snapshot
    drug_dim = int(master_emb_raw.shape[1])
    model = DeepSynBaSoftplus(drug_dim=drug_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized DeepSynBaSoftplus(gene_dim=976, drug_dim={drug_dim}): {n_params:,} parameters")
    drift_log = []
    enc_snapshots = {}

    def save_runnable_ckpt(path: Path, stage: str, epoch: int, extra: dict = None):
        payload = {
            "model_state": model.state_dict(),
            "drug_features": args.drug_features,
            "drug_dim": drug_dim,
            "emb_mean": emb_mean,
            "emb_std": emb_std,
            "stage": stage,
            "epoch": epoch,
            "r_notz": args.r_notz,
            "kde_gamma": args.kde_gamma,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    save_runnable_ckpt(out_dir / "init.pt", stage="init", epoch=0)
    m0, enc0 = compute_partA_probe(
        model, device, alm_drug_emb_std, alm_drug_emb_raw, train_cell_gex, alm_bio_vec, probe_tr_idx, probe_te_idx
    )
    drift_log.append({"stage": "init", "epoch": 0, **m0})
    enc_snapshots["init"] = enc0
    print(f"[Probe init] {m0}")

    # Fixed validation pairs for Stage 1 early stopping
    val_pA, val_pB = make_epoch_pairs_by_cell(
        s1_val_idx, curves["curve_cell"], curves["curve_master"], np.random.default_rng(args.seed + 999)
    )

    # -----------------------------------------------------------------------
    # STAGE 1: Purged NCI-60 DTP Pretraining
    # -----------------------------------------------------------------------
    print(f"\n=== STAGE 1: Purged NCI-60 DTP Pretraining (max {args.s1_epochs} ep, bs={args.s1_batch_size}, r={args.r_notz}) ===")
    s1_params = list(model.drug_cell_agg.parameters())
    for k in DeepSynBaSoftplus.MONO_HEADS:
        s1_params += list(model.predictors[k].parameters())
    opt_s1 = torch.optim.AdamW(s1_params, lr=args.s1_lr, weight_decay=1e-5)
    sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=max(args.s1_epochs, 1), eta_min=args.s1_lr * 0.1)

    best_s1_val = float("inf")
    best_s1_epoch = -1
    no_imp = 0
    s1_history = []
    s1_ckpt_path = out_dir / "stage1_best.pt"
    s1_probe_epochs = {1, 2, 5, 10, 12, 15, 20, args.s1_epochs}
    # Symmetric runnable mid-training milestones for Stage 1 (+ best + last)
    s1_save_epochs = {1, 5, 12} if not args.smoke_test else {1}

    c_master = curves["curve_master"]
    c_cell = curves["curve_cell"]
    c_doses = curves["curve_doses"]
    c_pg = curves["curve_pg"]
    c_mask = curves["curve_mask"]

    for ep in range(1, args.s1_epochs + 1):
        t_ep = time.time()
        model.train()
        tr_pA, tr_pB = make_epoch_pairs_by_cell(
            s1_tr_idx, c_cell, c_master, np.random.default_rng(args.seed + ep)
        )
        ep_loss_sum = 0.0
        n_steps = 0
        for s in range(0, len(tr_pA), args.s1_batch_size):
            ia = tr_pA[s : s + args.s1_batch_size]
            ib = tr_pB[s : s + args.s1_batch_size]
            if len(ia) < 2:
                continue
            d1 = drug_emb_std_t[c_master[ia]].to(device, non_blocking=True)
            d2 = drug_emb_std_t[c_master[ib]].to(device, non_blocking=True)
            cg = train_cell_gex_t[c_cell[ia]].to(device, non_blocking=True)
            x1 = torch.from_numpy(c_doses[ia]).to(device, non_blocking=True)
            x2 = torch.from_numpy(c_doses[ib]).to(device, non_blocking=True)
            y1 = torch.from_numpy(c_pg[ia]).to(device, non_blocking=True)
            y2 = torch.from_numpy(c_pg[ib]).to(device, non_blocking=True)
            m1 = torch.from_numpy(c_mask[ia]).to(device, non_blocking=True)
            m2 = torch.from_numpy(c_mask[ib]).to(device, non_blocking=True)

            opt_s1.zero_grad(set_to_none=True)
            pg1, pg2, _, _ = model.forward_stage1_mono(d1, d2, cg, x1, x2, r=args.r_notz)
            w1 = lookup_kde_weights(y1, kde_lut_t)
            w2 = lookup_kde_weights(y2, kde_lut_t)
            num = (w1 * (pg1 - y1) ** 2 * m1).sum() + (w2 * (pg2 - y2) ** 2 * m2).sum()
            den = (m1.sum() + m2.sum()).clamp(min=1.0)
            loss = num / den
            assert torch.isfinite(loss), f"Non-finite Stage-1 loss at ep {ep} step {n_steps}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1_params, 5.0)
            opt_s1.step()
            ep_loss_sum += float(loss.item())
            n_steps += 1

        sched_s1.step()
        val_m = eval_stage1(
            model, device, val_pA, val_pB, curves, drug_emb_std_t, train_cell_gex_t, kde_lut_t, r=args.r_notz
        )
        tr_wmse = round(ep_loss_sum / max(n_steps, 1), 3)
        rec = {
            "epoch": ep,
            "steps": n_steps,
            "train_kde_wmse": tr_wmse,
            "val_kde_wmse": val_m["kde_wmse"],
            "val_rmse": val_m["rmse"],
            "val_cyto_rmse": val_m["cyto_rmse"],
            "val_pcc": val_m["pcc"],
            "sec": round(time.time() - t_ep, 1),
        }
        s1_history.append(rec)
        print(
            f"  [S1 ep {ep:02d}] steps={n_steps} | tr_wmse={tr_wmse:.2f} | "
            f"val_wmse={val_m['kde_wmse']:.2f} val_rmse={val_m['rmse']:.2f} "
            f"val_cyto={val_m['cyto_rmse']:.2f} val_pcc={val_m['pcc']:.4f} ({rec['sec']}s)"
        )

        if val_m["kde_wmse"] < best_s1_val:
            best_s1_val = val_m["kde_wmse"]
            best_s1_epoch = ep
            no_imp = 0
            save_runnable_ckpt(s1_ckpt_path, stage="stage1_best", epoch=ep, extra={"best_epoch": ep, "val_metrics": val_m})
        else:
            no_imp += 1

        if ep in s1_save_epochs:
            save_runnable_ckpt(out_dir / f"stage1_ep{ep:02d}.pt", stage="stage1", epoch=ep, extra={"val_metrics": val_m})

        if ep in s1_probe_epochs:
            mp, _ = compute_partA_probe(
                model, device, alm_drug_emb_std, alm_drug_emb_raw, train_cell_gex, alm_bio_vec, probe_tr_idx, probe_te_idx
            )
            drift_log.append({"stage": "stage1", "epoch": ep, **mp})
            print(f"    [Probe S1 ep {ep:02d}] {mp}")

        if no_imp >= args.s1_patience:
            print(f"  Stage-1 early stop at ep {ep} (best ep {best_s1_epoch}, val_wmse={best_s1_val:.3f})")
            break

        elapsed_h = (time.time() - t_global_start) / 3600.0
        if elapsed_h >= args.max_stage1_hours:
            print(f"  Stage-1 soft wall-clock cap reached ({elapsed_h:.2f}h >= {args.max_stage1_hours}h) at ep {ep}; proceeding cleanly to Stage 2.")
            break

    save_runnable_ckpt(out_dir / "stage1_last.pt", stage="stage1_last", epoch=ep, extra={"val_metrics": val_m})

    # Load best Stage-1 checkpoint & record Stage-1 best Part A snapshot
    s1_ckpt = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(s1_ckpt["model_state"])
    ms1, enc_s1 = compute_partA_probe(
        model, device, alm_drug_emb_std, alm_drug_emb_raw, train_cell_gex, alm_bio_vec, probe_tr_idx, probe_te_idx
    )
    drift_log.append({"stage": "stage1_best", "epoch": best_s1_epoch, **ms1})
    enc_snapshots["stage1_best"] = enc_s1
    print(f"[Probe stage1_best (ep {best_s1_epoch})] {ms1}")

    # Free Stage-1 curve arrays before Stage 2
    del curves
    gc.collect()

    # Build split index maps + Zero-shot Stage-1 ALMANAC monotherapy check (before Stage 2!)
    split_indices = {}
    for raw_tag, short_tag in SPLIT_SHORT_MAP.items():
        idxs = np.flatnonzero((split_df["split_tag"] == raw_tag).values)
        if len(idxs) > 0:
            split_indices[short_tag] = idxs
    tr_alm_idx = np.flatnonzero((split_df["split_tag"] == "Train").values)
    val_lodo_idx = split_indices["Val-LODO"]

    s1_zeroshot_mono = {}
    s1_zeroshot_bliss = {}
    print("\n=== ZERO-SHOT PRETRAINING CHECK ON ALMANAC MONO & 4x4 BLISS (ZERO ALMANAC TRAINING) ===")
    for ztag in ["Val-LODO", "Val-LDO", "LPO", "LCO", "LODO", "LDO", "LDCO"]:
        if ztag in split_indices:
            zm = eval_stage1_zeroshot_almanac_mono(
                model, device, split_indices[ztag], alm_d1_idx, alm_d2_idx, alm_c_idx,
                alm_x1_uM, alm_x2_uM, alm_mats, drug_emb_std_t, all_cell_gex_t
            )
            zb = eval_stage1_zeroshot_bliss_4x4(
                model, device, split_indices[ztag], alm_d1_idx, alm_d2_idx, alm_c_idx,
                alm_x1_uM, alm_x2_uM, alm_mats, drug_emb_std_t, all_cell_gex_t, r=args.r_notz
            )
            s1_zeroshot_mono[ztag] = zm
            s1_zeroshot_bliss[ztag] = zb
            print(
                f"  [Zero-shot {ztag:8s}] mono RMSE={zm['mono_rmse_notz']:.2f} PCC={zm['mono_pcc_notz']:.4f} | "
                f"Bliss 4x4 RMSE={zb['rmse_4x4']:.2f} R2={zb['r2_4x4']:+.4f} PCC={zb['pcc_4x4']:.4f}"
            )

    # -----------------------------------------------------------------------
    # STAGE 2 (Arm B1): Low-LR Fine-Tune on Locked ALMANAC Split
    # -----------------------------------------------------------------------
    print(
        f"\n=== STAGE 2 (Arm B1): ALMANAC Fine-Tune (enc_lr={args.s2_enc_lr}, head_lr={args.s2_head_lr}, "
        f"max {args.s2_epochs} ep, bs={args.s2_batch_size}, early-stop=Val-LODO) ==="
    )

    # Differential LR: 0.1x on drug_cell_agg, 1.0x on all predictors + bias heads
    enc_params = list(model.drug_cell_agg.parameters())
    head_params = (
        list(model.predictors.parameters())
        + list(model.bias_predictor1.parameters())
        + list(model.bias_predictor2.parameters())
    )
    opt_s2 = torch.optim.AdamW(
        [
            {"params": enc_params, "lr": args.s2_enc_lr, "weight_decay": 1e-5},
            {"params": head_params, "lr": args.s2_head_lr, "weight_decay": 1e-5},
        ]
    )
    sched_s2 = torch.optim.lr_scheduler.LinearLR(opt_s2, start_factor=1.0, end_factor=0.5, total_iters=30)
    mse_fn = nn.MSELoss()

    best_s2_rmse = float("inf")
    best_s2_epoch = -1
    no_imp2 = 0
    s2_history = []
    armB1_ckpt_path = out_dir / "armB1_best.pt"
    s2_probe_epochs = {1, 2, 5, 10, 15, 20, 40, args.s2_epochs}
    # Symmetric runnable mid-training milestones for Stage 2 Arm B1 (+ best + last)
    s2_save_epochs = {1, 5, 15} if not args.smoke_test else {1}

    for ep in range(1, args.s2_epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(tr_alm_idx)
        tr_mse_sum = 0.0
        n_steps = 0
        for s in range(0, len(perm), args.s2_batch_size):
            sub = perm[s : s + args.s2_batch_size]
            if len(sub) < 2:
                continue
            d1 = drug_emb_std_t[alm_d1_idx[sub]].to(device, non_blocking=True)
            d2 = drug_emb_std_t[alm_d2_idx[sub]].to(device, non_blocking=True)
            cg = all_cell_gex_t[alm_c_idx[sub]].to(device, non_blocking=True)
            x1 = torch.from_numpy(alm_x1_uM[sub]).to(device, non_blocking=True)
            x2 = torch.from_numpy(alm_x2_uM[sub]).to(device, non_blocking=True)
            yt = torch.from_numpy(alm_mats[sub]).to(device, non_blocking=True)

            opt_s2.zero_grad(set_to_none=True)
            yp = model.forward_stage2_4x4(d1, d2, cg, x1, x2, use_bias=True)
            loss = mse_fn(yp, yt)
            assert torch.isfinite(loss), f"Non-finite Stage-2 loss at ep {ep} step {n_steps}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt_s2.step()
            tr_mse_sum += float(loss.item())
            n_steps += 1

        sched_s2.step()
        tr_rmse = round(math.sqrt(tr_mse_sum / max(n_steps, 1)), 3)
        vl_lodo = eval_stage2_split(
            model, device, val_lodo_idx, alm_d1_idx, alm_d2_idx, alm_c_idx, alm_x1_uM, alm_x2_uM, alm_mats,
            drug_emb_std_t, all_cell_gex_t, use_bias=True
        )
        vl_lpo = eval_stage2_split(
            model, device, split_indices["Val-LPO"], alm_d1_idx, alm_d2_idx, alm_c_idx, alm_x1_uM, alm_x2_uM, alm_mats,
            drug_emb_std_t, all_cell_gex_t, use_bias=True
        )
        rec = {
            "epoch": ep,
            "steps": n_steps,
            "train_rmse_4x4": tr_rmse,
            "val_lodo_rmse_4x4": vl_lodo["rmse_4x4"],
            "val_lodo_r2_4x4": vl_lodo["r2_4x4"],
            "val_lodo_rmse_3x3": vl_lodo["rmse_3x3"],
            "val_lpo_rmse_4x4": vl_lpo["rmse_4x4"],
            "sec": round(time.time() - t_ep, 1),
        }
        s2_history.append(rec)
        print(
            f"  [B1 ep {ep:02d}] tr_rmse={tr_rmse:.2f} | "
            f"Val-LODO 4x4={vl_lodo['rmse_4x4']:.2f} (R2={vl_lodo['r2_4x4']:+.4f}) "
            f"3x3={vl_lodo['rmse_3x3']:.2f} | Val-LPO 4x4={vl_lpo['rmse_4x4']:.2f} ({rec['sec']}s)"
        )

        if vl_lodo["rmse_4x4"] < best_s2_rmse:
            best_s2_rmse = vl_lodo["rmse_4x4"]
            best_s2_epoch = ep
            no_imp2 = 0
            save_runnable_ckpt(
                armB1_ckpt_path,
                stage="armB1_best",
                epoch=ep,
                extra={"best_epoch": ep, "val_lodo": vl_lodo, "stage1_best_epoch": best_s1_epoch},
            )
        else:
            no_imp2 += 1

        if ep in s2_save_epochs:
            save_runnable_ckpt(
                out_dir / f"armB1_ep{ep:02d}.pt",
                stage="armB1",
                epoch=ep,
                extra={"val_lodo": vl_lodo, "stage1_best_epoch": best_s1_epoch},
            )

        if ep in s2_probe_epochs:
            mp, _ = compute_partA_probe(
                model, device, alm_drug_emb_std, alm_drug_emb_raw, train_cell_gex, alm_bio_vec, probe_tr_idx, probe_te_idx
            )
            drift_log.append({"stage": "armB1", "epoch": ep, **mp})
            print(f"    [Probe B1 ep {ep:02d}] {mp}")

        if no_imp2 >= args.s2_patience:
            print(f"  Arm B1 early stop at ep {ep} (best ep {best_s2_epoch}, Val-LODO 4x4 RMSE={best_s2_rmse:.3f})")
            break

        elapsed_h = (time.time() - t_global_start) / 3600.0
        if elapsed_h >= args.max_total_hours:
            print(f"  Arm B1 soft wall-clock cap reached ({elapsed_h:.2f}h >= {args.max_total_hours}h) at ep {ep}; finalizing evaluation cleanly.")
            break

    save_runnable_ckpt(
        out_dir / "armB1_last.pt",
        stage="armB1_last",
        epoch=ep,
        extra={"val_lodo": vl_lodo, "stage1_best_epoch": best_s1_epoch},
    )

    # 5. Final evaluation of best Arm B1 checkpoint across ALL locked Val & Test axes
    b1_ckpt = torch.load(armB1_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(b1_ckpt["model_state"])
    mb1, enc_b1 = compute_partA_probe(
        model, device, alm_drug_emb_std, alm_drug_emb_raw, train_cell_gex, alm_bio_vec, probe_tr_idx, probe_te_idx
    )
    drift_log.append({"stage": "armB1_best", "epoch": best_s2_epoch, **mb1})
    enc_snapshots["armB1_best"] = enc_b1
    print(f"\n[Probe armB1_best (ep {best_s2_epoch})] {mb1}")

    final_eval = {}
    print("\n=== FINAL LOCKED EVALUATION: Arm B1 (Best Val-LODO Checkpoint) ===")
    print(f"{'Split':10s} {'N':>6s} | {'4x4 RMSE':>8s} {'4x4 R2':>8s} {'4x4 PCC':>8s} | {'3x3 RMSE':>8s} {'3x3 R2':>8s} {'3x3 PCC':>8s}")
    print("-" * 74)
    for tag in ["Val-LPO", "Val-LCO", "Val-LODO", "Val-LDO", "LPO", "LCO", "LODO", "LDO", "LDCO"]:
        if tag not in split_indices:
            continue
        res = eval_stage2_split(
            model, device, split_indices[tag], alm_d1_idx, alm_d2_idx, alm_c_idx, alm_x1_uM, alm_x2_uM, alm_mats,
            drug_emb_std_t, all_cell_gex_t, use_bias=True
        )
        final_eval[tag] = res
        print(
            f"{tag:10s} {res['n']:6d} | "
            f"{res['rmse_4x4']:8.2f} {res['r2_4x4']:+8.4f} {res['pcc_4x4']:8.4f} | "
            f"{res['rmse_3x3']:8.2f} {res['r2_3x3']:+8.4f} {res['pcc_3x3']:8.4f}"
        )

    # 6. Optional matched 12.1M from-scratch ALMANAC control (real MoLFormer, zero pretraining)
    normal_12m_summary = None
    if args.run_normal_scratch:
        print("\n=== MATCHED 12.1M FROM-SCRATCH CONTROL (Real MoLFormer, Zero Pretraining) ===")
        tr_drug_master_idx = np.array(
            [man["entities"]["drug_to_master_idx"][d] for d in man["entities"]["train_drugs"]], dtype=np.int32
        )
        n_emb_mean = real_master_emb_raw[tr_drug_master_idx].mean(axis=0, keepdims=True).astype(np.float32)
        n_emb_std = np.maximum(real_master_emb_raw[tr_drug_master_idx].std(axis=0, keepdims=True), 1e-6).astype(np.float32)
        real_master_emb_std = ((real_master_emb_raw - n_emb_mean) / n_emb_std).astype(np.float32)
        real_drug_emb_std_t = torch.from_numpy(real_master_emb_std)

        set_seed(args.seed)
        model_ns = DeepSynBaSoftplus(drug_dim=drug_dim).to(device)
        opt_ns = torch.optim.AdamW(model_ns.parameters(), lr=args.s2_head_lr, weight_decay=1e-5)
        sched_ns = torch.optim.lr_scheduler.LinearLR(opt_ns, start_factor=1.0, end_factor=0.5, total_iters=30)
        rng_ns = np.random.default_rng(args.seed)
        best_ns_rmse = float("inf")
        best_ns_ep = -1
        no_imp_ns = 0
        ns_history = []
        ns_ckpt_path = out_dir / "normal_12m_best.pt"

        for ep_ns in range(1, args.s2_epochs + 1):
            t_ep = time.time()
            model_ns.train()
            perm = rng_ns.permutation(tr_alm_idx)
            tr_mse_sum = 0.0
            n_steps = 0
            for s in range(0, len(perm), args.s2_batch_size):
                sub = perm[s : s + args.s2_batch_size]
                if len(sub) < 2:
                    continue
                d1 = real_drug_emb_std_t[alm_d1_idx[sub]].to(device, non_blocking=True)
                d2 = real_drug_emb_std_t[alm_d2_idx[sub]].to(device, non_blocking=True)
                cg = all_cell_gex_t[alm_c_idx[sub]].to(device, non_blocking=True)
                x1 = torch.from_numpy(alm_x1_uM[sub]).to(device, non_blocking=True)
                x2 = torch.from_numpy(alm_x2_uM[sub]).to(device, non_blocking=True)
                yt = torch.from_numpy(alm_mats[sub]).to(device, non_blocking=True)

                opt_ns.zero_grad(set_to_none=True)
                yp = model_ns.forward_stage2_4x4(d1, d2, cg, x1, x2, use_bias=True)
                loss = mse_fn(yp, yt)
                assert torch.isfinite(loss), f"Non-finite normal_12m loss at ep {ep_ns}"
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_ns.parameters(), 5.0)
                opt_ns.step()
                tr_mse_sum += float(loss.item())
                n_steps += 1

            sched_ns.step()
            tr_rmse = round(math.sqrt(tr_mse_sum / max(n_steps, 1)), 3)
            vl_lodo = eval_stage2_split(
                model_ns, device, val_lodo_idx, alm_d1_idx, alm_d2_idx, alm_c_idx, alm_x1_uM, alm_x2_uM, alm_mats,
                real_drug_emb_std_t, all_cell_gex_t, use_bias=True
            )
            vl_lpo = eval_stage2_split(
                model_ns, device, split_indices["Val-LPO"], alm_d1_idx, alm_d2_idx, alm_c_idx, alm_x1_uM, alm_x2_uM, alm_mats,
                real_drug_emb_std_t, all_cell_gex_t, use_bias=True
            )
            rec_ns = {
                "epoch": ep_ns,
                "train_rmse_4x4": tr_rmse,
                "val_lodo_rmse_4x4": vl_lodo["rmse_4x4"],
                "val_lpo_rmse_4x4": vl_lpo["rmse_4x4"],
                "sec": round(time.time() - t_ep, 1),
            }
            ns_history.append(rec_ns)
            print(
                f"  [Normal-12M ep {ep_ns:02d}] tr_rmse={tr_rmse:.2f} | "
                f"Val-LODO={vl_lodo['rmse_4x4']:.2f} | Val-LPO={vl_lpo['rmse_4x4']:.2f} ({rec_ns['sec']}s)"
            )
            if vl_lodo["rmse_4x4"] < best_ns_rmse:
                best_ns_rmse = vl_lodo["rmse_4x4"]
                best_ns_ep = ep_ns
                no_imp_ns = 0
                torch.save(
                    {
                        "model_state": model_ns.state_dict(),
                        "emb_mean": n_emb_mean,
                        "emb_std": n_emb_std,
                        "stage": "normal_12m_best",
                        "epoch": ep_ns,
                        "val_lodo": vl_lodo,
                    },
                    ns_ckpt_path,
                )
            else:
                no_imp_ns += 1
            if no_imp_ns >= args.s2_patience:
                print(f"  Normal-12M early stop at ep {ep_ns} (best ep {best_ns_ep}, Val-LODO={best_ns_rmse:.3f})")
                break

        ns_ckpt = torch.load(ns_ckpt_path, map_location=device, weights_only=False)
        model_ns.load_state_dict(ns_ckpt["model_state"])
        m_ns, _ = compute_partA_probe(
            model_ns, device, real_master_emb_std[alm_master_idx], alm_drug_emb_raw,
            train_cell_gex, alm_bio_vec, probe_tr_idx, probe_te_idx
        )
        ns_eval = {}
        print(f"\n=== FINAL LOCKED EVALUATION: Normal-12M From-Scratch (Best ep {best_ns_ep}) ===")
        for tag in ["Val-LPO", "Val-LCO", "Val-LODO", "Val-LDO", "LPO", "LCO", "LODO", "LDO", "LDCO"]:
            if tag not in split_indices:
                continue
            res = eval_stage2_split(
                model_ns, device, split_indices[tag], alm_d1_idx, alm_d2_idx, alm_c_idx, alm_x1_uM, alm_x2_uM, alm_mats,
                real_drug_emb_std_t, all_cell_gex_t, use_bias=True
            )
            ns_eval[tag] = res
            print(
                f"  {tag:10s} {res['n']:6d} | "
                f"4x4 RMSE={res['rmse_4x4']:6.2f} R2={res['r2_4x4']:+.4f} PCC={res['pcc_4x4']:.4f} | "
                f"3x3 RMSE={res['rmse_3x3']:6.2f}"
            )
        normal_12m_summary = {
            "best_epoch": best_ns_ep,
            "history": ns_history,
            "final_eval": ns_eval,
            "probe": m_ns,
        }

    # Save all structured artifacts
    pd.DataFrame(drift_log).to_csv(out_dir / "drift_trajectory.csv", index=False)
    np.savez_compressed(out_dir / "drug_cell_agg_snapshots.npz", alm_drugs=np.array(alm_drugs), **enc_snapshots)
    summary = {
        "config": vars(args),
        "stage1_best_epoch": best_s1_epoch,
        "stage1_best_val": s1_ckpt["val_metrics"],
        "stage1_zeroshot_almanac_mono": s1_zeroshot_mono,
        "stage1_zeroshot_bliss_4x4": s1_zeroshot_bliss,
        "stage1_history": s1_history,
        "armB1_best_epoch": best_s2_epoch,
        "armB1_history": s2_history,
        "armB1_final_eval": final_eval,
        "normal_12m_control": normal_12m_summary,
        "drift_log": drift_log,
    }
    with open(out_dir / "stage1_and_armB1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved all outputs cleanly to {out_dir}")


if __name__ == "__main__":
    main()
