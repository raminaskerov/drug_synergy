#!/usr/bin/env python3
"""
Decoupled 5-Head DeepSynBa:
  - Drug features: MoLFormer (768-d) + log1p(ECFP4-Count) (2048-d) = 2,816-d
    (each block centered & RMS-scaled strictly on Stage-1 Train drugs to equal L2 = sqrt(768/2) = 19.60,
     so concat L2 = 27.71 matches 976-d GEX L2 ~ 26.7 balanced 1:1).
  - Exact NCI-60 DTP biophysics conversion: r_c = 2^(-48 / t_d(c)) using all 60 official
    NCI DTP cell-line doubling times -> converts DTP %Growth directly into exact physical NOTZ (100*u).
  - Stage 1 (Unified Monotherapy Pretraining):
      * Pool = Purged NCI-60 DTP (~54k drugs x 44 TrainCells, ALL 101 ALMANAC drugs purged, physical NOTZ)
               + Deduplicated ALMANAC Train-only mono curves (71 Train drugs x 44 TrainCells, exact NOTZ).
      * Zero Val/Test ALMANAC drug or cell leakage.
      * 3 shared single-drug mono heads: (e, logC, h) = MonoHeads(h) taking ONLY 256-d h (ZERO partner leakage!).
      * DD-PRiSM KDE-weighted MSE on physical NOTZ (gamma=0.75); early-stop on purged DTP ValUnseenDrug.
  - Stage 2 (Frozen-Mono 3x3 Bliss-Residual Synergy Fine-Tuning):
      * Freeze drug_cell_agg + all 3 mono heads permanently in .eval() mode (0.000 mono drift!).
      * Drop dead sigma head and bias_predictor1/2 (bias=False).
      * Train ONLY 2 symmetric synergy heads (Delta_e3, Delta_alpha) taking [h1+h2, |h1-h2|] (512-d),
        zero-initialized around exact Bliss independence (alpha=1, e3=e1*e2).
      * MSE loss strictly on 3x3 interior ([:, 1:, 1:]); early-stop strictly on Val-LODO 3x3 RMSE.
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
import torch.nn.functional as F
from scipy.spatial.distance import pdist
from scipy.stats import gaussian_kde, pearsonr, spearmanr

# Official NCI-60 DTP doubling times (hours) from https://dtp.cancer.gov/discovery_development/nci-60/cell_list.htm
NCI60_DOUBLING_HOURS = {
    # Leukemia
    "CCRF-CEM": 26.7, "HL-60(TB)": 28.6, "K-562": 19.6, "MOLT-4": 27.9, "RPMI-8226": 33.5, "SR": 28.7,
    # NSCLC
    "A549/ATCC": 22.9, "EKVX": 43.6, "HOP-62": 39.0, "HOP-92": 79.5, "NCI-H226": 61.0,
    "NCI-H23": 33.4, "NCI-H322M": 35.3, "NCI-H460": 17.8, "NCI-H522": 38.2,
    # Colon
    "COLO 205": 23.8, "HCC-2998": 31.5, "HCT-116": 17.4, "HCT-15": 20.6, "HT29": 19.5, "KM12": 23.7, "SW-620": 20.4,
    # CNS
    "SF-268": 33.1, "SF-295": 29.5, "SF-539": 35.4, "SNB-19": 34.6, "SNB-75": 62.8, "U251": 23.8,
    # Melanoma
    "LOX IMVI": 20.5, "MALME-3M": 46.2, "M14": 26.3, "MDA-MB-435": 25.8, "SK-MEL-2": 45.5,
    "SK-MEL-28": 35.1, "SK-MEL-5": 25.2, "UACC-257": 38.5, "UACC-62": 31.3,
    # Ovarian
    "IGROV1": 31.0, "OVCAR-3": 34.7, "OVCAR-4": 41.4, "OVCAR-5": 48.8, "OVCAR-8": 26.1,
    "NCI/ADR-RES": 34.0, "SK-OV-3": 48.7,
    # Renal
    "786-0": 22.4, "A498": 66.8, "ACHN": 27.5, "CAKI-1": 39.0, "RXF 393": 62.9,
    "SN12C": 29.5, "TK-10": 51.3, "UO-31": 41.7,
    # Prostate
    "PC-3": 27.1, "DU-145": 32.3,
    # Breast
    "MCF7": 25.4, "MDA-MB-231/ATCC": 41.9, "HS 578T": 53.8, "BT-549": 53.9, "T-47D": 45.5, "MDA-MB-468": 62.0,
}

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

SOFTPLUS_INV_1 = math.log(math.e - 1.0)  # softplus(SOFTPLUS_INV_1) == 1.0 exactly


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def norm_cell_key(s: str) -> str:
    s = str(s).upper()
    s = re.sub(r"/ATCC|\(TB\)", "", s)
    return re.sub(r"[^A-Z0-9]", "", s)


def dtp_pg_to_notz(pg: np.ndarray, r_c: np.ndarray) -> np.ndarray:
    """
    Exact inverse of 48-hour NCI-60 SRB %Growth formula using cell-specific r_c = 2^(-48/t_d):
      pg >= 0: u = r_c + (pg/100) * (1 - r_c)
      pg <  0: u = r_c * (1 + pg/100)
    Returns NOTZ = 100 * u, clipped to [0, 130].
    """
    pg_c = np.clip(pg, -100.0, 130.0)
    u = np.where(pg_c >= 0.0, r_c + (pg_c / 100.0) * (1.0 - r_c), r_c * (1.0 + pg_c / 100.0))
    return np.clip(100.0 * u, 0.0, 130.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Decoupled 5-Head Symmetric DeepSynBa Architecture
# ---------------------------------------------------------------------------
class ScalarMLPHead(nn.Module):
    def __init__(self, in_channels: int, emb_size: int = 2048, final_act: str = "none", zero_init_out: bool = False):
        super().__init__()
        fc2 = nn.Linear(emb_size, 1)
        if zero_init_out:
            nn.init.zeros_(fc2.weight)
            nn.init.zeros_(fc2.bias)
        layers = [
            nn.Linear(in_channels, emb_size),
            nn.BatchNorm1d(emb_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            fc2,
        ]
        if final_act == "sigmoid":
            layers.append(nn.Sigmoid())
        elif final_act == "softplus":
            layers.append(nn.Softplus())
        elif final_act != "none":
            raise ValueError(f"Unknown final_act: {final_act}")
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DecoupledDeepSynBa(nn.Module):
    """
    5-head decoupled symmetric DeepSynBa:
      - drug_cell_agg: (gene_dim + drug_dim) -> 256
      - 3 shared mono heads (256-d input ONLY): e_mono, logC_mono, h_mono
      - 2 symmetric Bliss-residual synergy heads ([h1+h2, |h1-h2|], 512-d input): delta_e3, delta_alpha
    """
    def __init__(self, gene_dim: int = 976, drug_dim: int = 2816, gene_channel: int = 256, emb_size: int = 2048):
        super().__init__()
        self.drug_cell_agg = nn.Sequential(
            nn.Linear(gene_dim + drug_dim, gene_channel),
            nn.BatchNorm1d(gene_channel),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        # 3 shared single-drug mono heads (ZERO partner leakage!)
        self.e_mono = ScalarMLPHead(gene_channel, emb_size, final_act="sigmoid")
        self.logC_mono = ScalarMLPHead(gene_channel, emb_size, final_act="none")
        self.h_mono = ScalarMLPHead(gene_channel, emb_size, final_act="softplus")

        # 2 symmetric Bliss-residual synergy heads (zero-initialized -> exact Bliss at step 0!)
        self.delta_e3 = ScalarMLPHead(gene_channel * 2, emb_size, final_act="none", zero_init_out=True)
        self.delta_alpha = ScalarMLPHead(gene_channel * 2, emb_size, final_act="none", zero_init_out=True)

        for name, param in self.drug_cell_agg.named_parameters():
            if "weight" in name and param.ndim > 1:
                nn.init.kaiming_normal_(param.data)
            elif "bias" in name:
                nn.init.constant_(param.data, 0.0)

    def encode_single(self, drug_emb: torch.Tensor, cell_gex: torch.Tensor) -> torch.Tensor:
        return self.drug_cell_agg(torch.cat((cell_gex, drug_emb), dim=1))

    def predict_mono_params(self, h: torch.Tensor):
        return self.e_mono(h), self.logC_mono(h), self.h_mono(h)

    @staticmethod
    def hill_1d_notz(x_uM: torch.Tensor, e: torch.Tensor, logC: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Exact 1D Hill curve in NOTZ [0, 100]."""
        lx = torch.log(torch.clamp(x_uM, min=1e-6))
        a = logC * h
        b = lx * h
        m = torch.maximum(a, b)
        ea = torch.exp(a - m)
        eb = torch.exp(b - m)
        return 100.0 * (ea + eb * e) / (ea + eb)

    def forward_mono(self, drug_emb: torch.Tensor, cell_gex: torch.Tensor, doses_uM: torch.Tensor) -> torch.Tensor:
        h = self.encode_single(drug_emb, cell_gex)
        e, logC, hs = self.predict_mono_params(h)
        return self.hill_1d_notz(doses_uM, e, logC, hs)

    @staticmethod
    def synba_2d_notz(x1, x2, e1, e2, e3, logC1, logC2, h1, h2, alpha):
        """Exact DeepSynBa 2D survival equation in NOTZ [0, 100], exact zero masking at x1=0 or x2=0."""
        pos1 = x1 > 0
        pos2 = x2 > 0
        lx1 = torch.log(torch.clamp(x1, min=1e-12))
        lx2 = torch.log(torch.clamp(x2, min=1e-12))
        tA = logC1 * h1 + logC2 * h2
        tB = torch.where(pos1, lx1 * h1 + logC2 * h2, torch.full_like(tA, -1e9))
        tC = torch.where(pos2, logC1 * h1 + lx2 * h2, torch.full_like(tA, -1e9))
        tD = torch.where(pos1 & pos2, lx1 * h1 + lx2 * h2, torch.full_like(tA, -1e9))
        m = torch.maximum(torch.maximum(tA, tB), torch.maximum(tC, tD))
        eA = torch.exp(tA - m)
        eB = torch.where(pos1, torch.exp(tB - m), torch.zeros_like(eA))
        eC = torch.where(pos2, torch.exp(tC - m), torch.zeros_like(eA))
        eD = torch.where(pos1 & pos2, torch.exp(tD - m), torch.zeros_like(eA))
        num = 100.0 * (eA + eB * e1 + eC * e2 + eD * e3 * alpha)
        den = eA + eB + eC + eD * alpha
        return num / den

    def forward_4x4(
        self,
        drug1_emb: torch.Tensor,
        drug2_emb: torch.Tensor,
        cell_gex: torch.Tensor,
        d1_uM: torch.Tensor,
        d2_uM: torch.Tensor,
        exact_bliss_only: bool = False,
    ) -> torch.Tensor:
        b = drug1_emb.shape[0]
        h1 = self.encode_single(drug1_emb, cell_gex)
        h2 = self.encode_single(drug2_emb, cell_gex)
        e1, logC1, hs1 = self.predict_mono_params(h1)
        e2, logC2, hs2 = self.predict_mono_params(h2)

        if exact_bliss_only:
            e3 = e1 * e2
            alpha = torch.ones_like(e1)
        else:
            pair_sym = torch.cat((h1 + h2, torch.abs(h1 - h2)), dim=1)
            d_e3 = self.delta_e3(pair_sym)
            d_alpha = self.delta_alpha(pair_sym)
            p_bliss = torch.clamp(e1 * e2, min=1e-4, max=1.0 - 1e-4)
            e3 = torch.sigmoid(torch.logit(p_bliss) + d_e3)
            alpha = F.softplus(SOFTPLUS_INV_1 + d_alpha)

        x1_g = d1_uM.reshape(b, 4, 1).expand(b, 4, 4)
        x2_g = d2_uM.reshape(b, 1, 4).expand(b, 4, 4)
        return self.synba_2d_notz(
            x1_g, x2_g,
            e1.unsqueeze(2), e2.unsqueeze(2), e3.unsqueeze(2),
            logC1.unsqueeze(2), logC2.unsqueeze(2),
            hs1.unsqueeze(2), hs2.unsqueeze(2),
            alpha.unsqueeze(2),
        )

    def freeze_mono_backbone(self):
        """Freeze drug_cell_agg + all 3 mono heads permanently in eval mode."""
        for mod in (self.drug_cell_agg, self.e_mono, self.logC_mono, self.h_mono):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        # If mono backbone is frozen, ALWAYS keep its BN/Dropout locked in .eval()!
        if not any(p.requires_grad for p in self.drug_cell_agg.parameters()):
            self.drug_cell_agg.eval()
            self.e_mono.eval()
            self.logC_mono.eval()
            self.h_mono.eval()
        return self


def run_architecture_unit_tests():
    """Verify 3 mathematical invariants of DecoupledDeepSynBa before any training."""
    torch.manual_seed(0)
    m = DecoupledDeepSynBa(gene_dim=976, drug_dim=64, gene_channel=32, emb_size=64)
    m.eval()
    d1 = torch.randn(8, 64)
    d2 = torch.randn(8, 64)
    d2_alt = torch.randn(8, 64)
    cg = torch.randn(8, 976)
    x1 = torch.tensor([[0.0, 0.1, 1.0, 10.0]]).expand(8, 4)
    x2 = torch.tensor([[0.0, 0.05, 0.5, 5.0]]).expand(8, 4)

    with torch.no_grad():
        y_12 = m.forward_4x4(d1, d2, cg, x1, x2)
        y_12_alt = m.forward_4x4(d1, d2_alt, cg, x1, x2)
        y_21 = m.forward_4x4(d2, d1, cg, x2, x1)
        y_bliss = m.forward_4x4(d1, d2, cg, x1, x2, exact_bliss_only=True)

    # 1. Zero partner leakage on Drug 1 mono edge (x2 = 0)
    leak_diff = float((y_12[:, :, 0] - y_12_alt[:, :, 0]).abs().max())
    assert leak_diff < 1e-4, f"Partner leakage on mono edge: {leak_diff}"

    # 2. Exact permutation symmetry f(d1, d2) == f(d2, d1)^T (within FP32 ULP at 100.0)
    sym_diff = float((y_12 - y_21.transpose(1, 2)).abs().max())
    assert sym_diff < 1e-4, f"Permutation asymmetry: {sym_diff}"

    # 3. Exact Bliss at step 0 (zero-init delta heads)
    bliss_diff = float((y_12 - y_bliss).abs().max())
    assert bliss_diff < 1e-3, f"Init does not match exact Bliss: {bliss_diff}"
    print(f"[Unit Tests OK] partner_leak={leak_diff:.2e} | sym_diff={sym_diff:.2e} | init_bliss_diff={bliss_diff:.2e}", flush=True)


# ---------------------------------------------------------------------------
# 2. Data Loading, Exact Doubling-Time Conversion & Unified Mono Pool
# ---------------------------------------------------------------------------
def download_and_extract_doseresp(work_dir: Path, retries: int = 3) -> Path:
    raw_dir = work_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "DOSERESP.zip"
    ext_dir = raw_dir / "doseresp"
    existing = [p for p in ext_dir.rglob("*.csv") if "__MACOSX" not in str(p)] if ext_dir.exists() else []
    if existing:
        existing.sort(key=lambda p: p.stat().st_size, reverse=True)
        print(f"  [cached] {existing[0]} ({existing[0].stat().st_size / 1e6:.1f} MB)", flush=True)
        return existing[0]
    if not zip_path.exists() or zip_path.stat().st_size < 10_000_000:
        for attempt in range(1, retries + 1):
            try:
                print(f"Downloading DOSERESP.zip (attempt {attempt}/{retries}) ...", flush=True)
                req = urllib.request.Request(DOSERESP_URL, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=300) as resp, open(zip_path, "wb") as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                if zip_path.stat().st_size > 10_000_000:
                    break
            except Exception as e:
                print(f"  Download error: {e}", flush=True)
                if attempt == retries:
                    raise
                time.sleep(3)
    ext_dir.mkdir(parents=True, exist_ok=True)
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
    csvs = [p for p in ext_dir.rglob("*.csv") if "__MACOSX" not in str(p)]
    csvs.sort(key=lambda p: p.stat().st_size, reverse=True)
    return csvs[0]


def build_dtp_notz_curves(
    doseresp_csv: Path,
    nsc_to_master: dict,
    train_cell_norm_to_idx: dict,
    train_cell_rc: np.ndarray,
    cache_path: Path,
    K: int = 5,
) -> dict:
    if cache_path.exists():
        print(f"Loading cached DTP NOTZ curves from {cache_path} ...", flush=True)
        z = np.load(cache_path)
        return {k: z[k] for k in z.files}

    print(f"Streaming {doseresp_csv.name} into physical NOTZ curves (exact r_c per cell) ...", flush=True)
    t0 = time.time()
    nsc_keys = set(nsc_to_master.keys())
    chunks = []
    usecols = ["NSC", "CELL_NAME", "CONCENTRATION_UNIT", "CONCENTRATION", "AVERAGE_GIPRCNT"]
    for chunk in pd.read_csv(doseresp_csv, usecols=usecols, chunksize=500_000, low_memory=False):
        chunk = chunk[chunk["CONCENTRATION_UNIT"].astype(str).str.upper().str.strip() == "M"]
        chunk["NSC_INT"] = pd.to_numeric(chunk["NSC"], errors="coerce")
        chunk = chunk.dropna(subset=["NSC_INT", "CONCENTRATION", "AVERAGE_GIPRCNT"])
        chunk["NSC_INT"] = chunk["NSC_INT"].astype(np.int64)
        chunk = chunk[chunk["NSC_INT"].isin(nsc_keys)]
        if len(chunk) == 0:
            continue
        cn_norm = chunk["CELL_NAME"].map(norm_cell_key)
        c_idx = cn_norm.map(train_cell_norm_to_idx)
        keep = c_idx.notna()
        if not keep.any():
            continue
        sub = pd.DataFrame({
            "master_idx": chunk.loc[keep, "NSC_INT"].map(nsc_to_master).astype(np.int32).values,
            "cell_idx": c_idx.loc[keep].astype(np.int16).values,
            "log10_M": pd.to_numeric(chunk.loc[keep, "CONCENTRATION"], errors="coerce").astype(np.float32).values,
            "pg": pd.to_numeric(chunk.loc[keep, "AVERAGE_GIPRCNT"], errors="coerce").astype(np.float32).values,
        })
        sub = sub.dropna()
        sub = sub[(sub["log10_M"] >= -12.0) & (sub["log10_M"] <= -1.0) & (sub["pg"] >= -120.0) & (sub["pg"] <= 160.0)]
        if len(sub) > 0:
            chunks.append(sub)

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    gc.collect()
    df["log10_M_r"] = np.round(df["log10_M"] * 4.0) / 4.0
    agg = df.groupby(["master_idx", "cell_idx", "log10_M_r"], sort=True)["pg"].mean().reset_index()
    del df
    gc.collect()

    m_arr = agg["master_idx"].values.astype(np.int32)
    c_arr = agg["cell_idx"].values.astype(np.int16)
    dose_uM = (10.0 ** (agg["log10_M_r"].values.astype(np.float64) + 6.0)).astype(np.float32)
    pg_arr = agg["pg"].values.astype(np.float32)
    notz_arr = dtp_pg_to_notz(pg_arr, train_cell_rc[c_arr])
    del agg

    keys = (m_arr.astype(np.int64) << 16) | c_arr.astype(np.int64)
    uniq_idx = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
    starts = uniq_idx
    ends = np.concatenate((uniq_idx[1:], [len(keys)]))
    n_curves = len(starts)

    curve_master = np.empty(n_curves, dtype=np.int32)
    curve_cell = np.empty(n_curves, dtype=np.int16)
    curve_doses = np.ones((n_curves, K), dtype=np.float32)
    curve_notz = np.zeros((n_curves, K), dtype=np.float32)
    curve_mask = np.zeros((n_curves, K), dtype=np.float32)

    for i in range(n_curves):
        s, e = int(starts[i]), int(ends[i])
        curve_master[i] = m_arr[s]
        curve_cell[i] = c_arr[s]
        cnt = e - s
        if cnt <= K:
            curve_doses[i, :cnt] = dose_uM[s:e]
            curve_notz[i, :cnt] = notz_arr[s:e]
            curve_mask[i, :cnt] = 1.0
        else:
            sel = np.linspace(s, e - 1, K).round().astype(np.int64)
            curve_doses[i] = dose_uM[sel]
            curve_notz[i] = notz_arr[sel]
            curve_mask[i] = 1.0

    out = {
        "curve_master": curve_master,
        "curve_cell": curve_cell,
        "curve_doses": curve_doses,
        "curve_notz": curve_notz,
        "curve_mask": curve_mask,
    }
    np.savez_compressed(cache_path, **out)
    print(f"Built {n_curves:,} DTP physical-NOTZ curves ({len(np.unique(curve_master)):,} drugs) in {time.time()-t0:.1f}s", flush=True)
    return out


def extract_almanac_train_mono_curves(
    split_df: pd.DataFrame,
    alm_d1_master: np.ndarray,
    alm_d2_master: np.ndarray,
    alm_c_idx: np.ndarray,
    alm_x1_uM: np.ndarray,
    alm_x2_uM: np.ndarray,
    alm_mats: np.ndarray,
    train_cell_idx_map: dict,
    K: int = 5,
) -> dict:
    """
    Extract deduplicated monotherapy curves STRICTLY from ALMANAC Train rows only!
    Groups identical (master_drug, train_cell, rounded_3_doses) replicates and averages NOTZ.
    """
    train_rows = np.flatnonzero(split_df["split_tag"].values == "Train")
    acc = {}
    for i in train_rows:
        ci_all = int(alm_c_idx[i])
        assert ci_all in train_cell_idx_map, "Non-TrainCell found in ALMANAC Train row!"
        ci_tr = train_cell_idx_map[ci_all]
        # Drug 1 mono edge: col 0, rows 1..3
        d1_key = (int(alm_d1_master[i]), ci_tr, tuple(np.round(np.log10(np.maximum(alm_x1_uM[i, 1:], 1e-7)), 3)))
        acc.setdefault(d1_key, []).append((alm_x1_uM[i, 1:], alm_mats[i, 1:, 0]))
        # Drug 2 mono edge: row 0, cols 1..3
        d2_key = (int(alm_d2_master[i]), ci_tr, tuple(np.round(np.log10(np.maximum(alm_x2_uM[i, 1:], 1e-7)), 3)))
        acc.setdefault(d2_key, []).append((alm_x2_uM[i, 1:], alm_mats[i, 0, 1:]))

    n_c = len(acc)
    curve_master = np.empty(n_c, dtype=np.int32)
    curve_cell = np.empty(n_c, dtype=np.int16)
    curve_doses = np.ones((n_c, K), dtype=np.float32)
    curve_notz = np.zeros((n_c, K), dtype=np.float32)
    curve_mask = np.zeros((n_c, K), dtype=np.float32)
    for idx, ((m_id, ci_tr, _), recs) in enumerate(acc.items()):
        doses = np.mean([r[0] for r in recs], axis=0)
        notz = np.mean([r[1] for r in recs], axis=0)
        curve_master[idx] = m_id
        curve_cell[idx] = ci_tr
        curve_doses[idx, :3] = doses
        curve_notz[idx, :3] = np.clip(notz, 0.0, 130.0)
        curve_mask[idx, :3] = 1.0

    print(
        f"Extracted {n_c:,} deduplicated ALMANAC Train mono curves "
        f"({len(np.unique(curve_master))} Train drugs x {len(np.unique(curve_cell))} Train cells)",
        flush=True,
    )
    return {
        "curve_master": curve_master,
        "curve_cell": curve_cell,
        "curve_doses": curve_doses,
        "curve_notz": curve_notz,
        "curve_mask": curve_mask,
    }


def build_kde_weight_lut_notz(notz_values: np.ndarray, gamma: float = 0.75, seed: int = 42) -> np.ndarray:
    """KDE density weights w(y) = 1 - gamma * p(y)/max(p) for NOTZ in [0, 130]."""
    grid = np.arange(0, 131, dtype=np.float64)
    if gamma <= 0.0:
        return np.ones_like(grid, dtype=np.float32)
    rng = np.random.default_rng(seed)
    vals = np.clip(notz_values.astype(np.float64), 0.0, 130.0)
    if len(vals) > 200_000:
        vals = rng.choice(vals, size=200_000, replace=False)
    kde = gaussian_kde(vals, bw_method="scott")
    dens = kde(grid)
    dens = dens / max(float(dens.max()), 1e-12)
    w = 1.0 - gamma * dens
    return np.clip(w, 0.1, 1.0).astype(np.float32)


def lookup_notz_weights(y_notz: torch.Tensor, lut_t: torch.Tensor) -> torch.Tensor:
    idx = torch.clamp(torch.round(y_notz).long(), 0, lut_t.shape[0] - 1)
    return lut_t[idx]


# ---------------------------------------------------------------------------
# 3. Evaluation Helpers (RMSE, R^2, Pearson r on 4x4 & 3x3)
# ---------------------------------------------------------------------------
def metric_dict(pred: np.ndarray, true: np.ndarray) -> dict:
    p = pred.reshape(-1).astype(np.float64)
    t = true.reshape(-1).astype(np.float64)
    mse = float(np.mean((p - t) ** 2))
    rmse = math.sqrt(mse)
    var = float(np.var(t))
    r2 = 1.0 - mse / var if var > 1e-12 else float("nan")
    pc = p - p.mean()
    tc = t - t.mean()
    den = float(math.sqrt(np.sum(pc ** 2) * np.sum(tc ** 2)))
    r = float(np.sum(pc * tc) / den) if den > 1e-12 else 0.0
    return {"rmse": round(rmse, 3), "r2": round(r2, 4), "r": round(r, 4)}


@torch.no_grad()
def eval_stage1_val(model, device, val_idx, curves, drug_emb_t, train_cell_gex_t, kde_lut_t, batch_size=2048):
    model.eval()
    c_m, c_c, c_d, c_y, c_mk = curves["curve_master"], curves["curve_cell"], curves["curve_doses"], curves["curve_notz"], curves["curve_mask"]
    wse_sum, se_sum, act_se, act_cnt, tot_cnt = 0.0, 0.0, 0.0, 0.0, 0.0
    preds_all, trues_all = [], []
    for s in range(0, len(val_idx), batch_size):
        sl = val_idx[s : s + batch_size]
        d = drug_emb_t[c_m[sl]].to(device, non_blocking=True)
        cg = train_cell_gex_t[c_c[sl]].to(device, non_blocking=True)
        x = torch.from_numpy(c_d[sl]).to(device, non_blocking=True)
        y = torch.from_numpy(c_y[sl]).to(device, non_blocking=True)
        mk = torch.from_numpy(c_mk[sl]).to(device, non_blocking=True)
        pred = model.forward_mono(d, cg, x)
        w = lookup_notz_weights(y, kde_lut_t)
        err2 = (pred - y) ** 2
        wse_sum += float((w * err2 * mk).sum().item())
        se_sum += float((err2 * mk).sum().item())
        tot_cnt += float(mk.sum().item())
        act = (y < 50.0) & (mk > 0.5)
        if act.any():
            act_se += float(err2[act].sum().item())
            act_cnt += float(act.sum().item())
        valid = mk > 0.5
        preds_all.append(pred[valid].cpu().numpy())
        trues_all.append(y[valid].cpu().numpy())
    pa = np.concatenate(preds_all)
    ta = np.concatenate(trues_all)
    md = metric_dict(pa, ta)
    return {
        "kde_wmse": round(wse_sum / max(tot_cnt, 1.0), 3),
        "rmse": md["rmse"],
        "r2": md["r2"],
        "r": md["r"],
        "active_rmse": round(math.sqrt(act_se / max(act_cnt, 1.0)), 3) if act_cnt > 0 else float("nan"),
    }


@torch.no_grad()
def eval_almanac_splits(
    model: DecoupledDeepSynBa,
    device: torch.device,
    split_indices: dict,
    alm_d1: np.ndarray,
    alm_d2: np.ndarray,
    alm_c: np.ndarray,
    alm_x1: np.ndarray,
    alm_x2: np.ndarray,
    alm_y: np.ndarray,
    drug_emb_t: torch.Tensor,
    all_cell_gex_t: torch.Tensor,
    exact_bliss_only: bool = False,
    batch_size: int = 2048,
) -> dict:
    model.eval()
    results = {}
    for tag, idxs in split_indices.items():
        if len(idxs) == 0:
            continue
        preds = np.empty((len(idxs), 4, 4), dtype=np.float32)
        for s in range(0, len(idxs), batch_size):
            e = min(s + batch_size, len(idxs))
            sl = idxs[s:e]
            d1 = drug_emb_t[alm_d1[sl]].to(device, non_blocking=True)
            d2 = drug_emb_t[alm_d2[sl]].to(device, non_blocking=True)
            cg = all_cell_gex_t[alm_c[sl]].to(device, non_blocking=True)
            x1 = torch.from_numpy(alm_x1[sl]).to(device, non_blocking=True)
            x2 = torch.from_numpy(alm_x2[sl]).to(device, non_blocking=True)
            preds[s:e] = model.forward_4x4(d1, d2, cg, x1, x2, exact_bliss_only=exact_bliss_only).cpu().numpy()
        yt = alm_y[idxs]
        m4 = metric_dict(preds, yt)
        m3 = metric_dict(preds[:, 1:, 1:], yt[:, 1:, 1:])
        # Mono edges (6 non-zero mono entries per 4x4 matrix)
        p_mono = np.concatenate([preds[:, 1:, 0], preds[:, 0, 1:]], axis=1)
        t_mono = np.concatenate([yt[:, 1:, 0], yt[:, 0, 1:]], axis=1)
        mm = metric_dict(p_mono, t_mono)
        results[tag] = {
            "n": int(len(idxs)),
            "rmse_4x4": m4["rmse"], "r2_4x4": m4["r2"], "r_4x4": m4["r"],
            "rmse_3x3": m3["rmse"], "r2_3x3": m3["r2"], "r_3x3": m3["r"],
            "rmse_mono": mm["rmse"], "r2_mono": mm["r2"], "r_mono": mm["r"],
        }
    return results


@torch.no_grad()
def extract_enc_snapshot(model: DecoupledDeepSynBa, device: torch.device, alm_drug_emb_std: np.ndarray, train_cell_gex: np.ndarray) -> np.ndarray:
    model.eval()
    gex_t = torch.from_numpy(train_cell_gex).to(device)
    enc = np.zeros((alm_drug_emb_std.shape[0], 256), dtype=np.float32)
    for i in range(alm_drug_emb_std.shape[0]):
        d_t = torch.from_numpy(alm_drug_emb_std[i : i + 1]).to(device).expand(gex_t.shape[0], -1)
        enc[i] = model.encode_single(d_t, gex_t).mean(dim=0).cpu().numpy()
    return enc


# ---------------------------------------------------------------------------
# 4. Main Orchestrator
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bundle-dir", type=str, required=True)
    p.add_argument("--dsb-data-dir", type=str, required=True)
    p.add_argument("--ecfp4-dir", type=str, required=True)
    p.add_argument("--work-dir", type=str, default="/tmp/dsb_decoupled_work")
    p.add_argument("--out-dir", type=str, default="/kaggle/working")
    p.add_argument("--doseresp-csv", type=str, default="")
    p.add_argument("--almanac-repeat", type=int, default=1, help="Copies of ALMANAC Train mono curves in unified Stage-1 pool (1 = pure pool)")
    p.add_argument("--s1-epochs", type=int, default=25)
    p.add_argument("--s1-patience", type=int, default=6)
    p.add_argument("--s1-batch-size", type=int, default=1024)
    p.add_argument("--s1-lr", type=float, default=3e-4)
    p.add_argument("--s2-epochs", type=int, default=50)
    p.add_argument("--s2-patience", type=int, default=8)
    p.add_argument("--s2-batch-size", type=int, default=128)
    p.add_argument("--s2-lr", type=float, default=1e-4)
    p.add_argument("--kde-gamma", type=float, default=0.75)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    t_start = time.time()
    set_seed(args.seed)
    run_architecture_unit_tests()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = Path(args.bundle_dir)
    dsb_data = Path(args.dsb_data_dir)
    ecfp4_dir = Path(args.ecfp4_dir)

    print(f"=== Decoupled 5-Head DeepSynBa (MoLFormer+ECFP4, exact r_c, unified mono pool, frozen 3x3 Bliss-residual) | device={device} ===", flush=True)

    # 1. Load manifest, split, cell GEX, and exact doubling times r_c
    with open(bundle_dir / "locked_almanac_split_v1.json") as f:
        man = json.load(f)
    split_df = pd.read_parquet(bundle_dir / "locked_almanac_split_v1.parquet")
    nsc_map_df = pd.read_parquet(bundle_dir / "stage1_purged_nsc_to_master_v1.parquet")

    gex_df = pd.read_csv(dsb_data / "features" / "NCI-60_landmark_gex.csv", index_col=0).fillna(0.0)
    train_cells = man["entities"]["train_cells"]
    all_cells = sorted(man["entities"]["cell_to_gex_col"].keys())
    cell_to_gex_col = man["entities"]["cell_to_gex_col"]
    all_cell_to_idx = {c: i for i, c in enumerate(all_cells)}
    train_cell_norm_to_idx = {norm_cell_key(c): i for i, c in enumerate(train_cells)}
    train_cell_idx_map = {all_cell_to_idx[c]: i for i, c in enumerate(train_cells)}

    # Assert exact doubling time coverage for ALL 60 NCI-60 cell lines!
    missing_dt = [c for c in all_cells if c not in NCI60_DOUBLING_HOURS]
    assert not missing_dt, f"Missing doubling times for cells: {missing_dt}"
    train_cell_td = np.array([NCI60_DOUBLING_HOURS[c] for c in train_cells], dtype=np.float64)
    train_cell_rc = (2.0 ** (-48.0 / train_cell_td)).astype(np.float32)
    print(
        f"Verified exact NCI-60 doubling times for 60/60 cells | "
        f"TrainCells r_c range=[{train_cell_rc.min():.3f}, {train_cell_rc.max():.3f}] (median={np.median(train_cell_rc):.3f})",
        flush=True,
    )

    train_cell_gex = np.stack([gex_df[cell_to_gex_col[c]].values.astype(np.float32) for c in train_cells])
    all_cell_gex = np.stack([gex_df[cell_to_gex_col[c]].values.astype(np.float32) for c in all_cells])
    train_cell_gex_t = torch.from_numpy(train_cell_gex)
    all_cell_gex_t = torch.from_numpy(all_cell_gex)

    # 2. Load MoLFormer (768-d) + log1p(ECFP4-Count) (2048-d) -> 2,816-d
    alm_drugs = sorted(man["entities"]["drug_to_master_idx"].keys())
    alm_master_idx = np.array([man["entities"]["drug_to_master_idx"][d] for d in alm_drugs], dtype=np.int32)
    train_drug_set = set(man["entities"]["train_drugs"])
    val_drug_set = set(man["entities"]["val_drugs"])
    test_drug_set = set(man["entities"]["test_drugs"])
    alm_train_master_set = {int(man["entities"]["drug_to_master_idx"][d]) for d in train_drug_set}
    alm_valtest_master_set = {int(man["entities"]["drug_to_master_idx"][d]) for d in (val_drug_set | test_drug_set)}

    mol_raw = np.load(bundle_dir / "master_molformer_fp16.npz")["embeddings"].astype(np.float32)  # (63695, 768)
    cnt_csr = sp.load_npz(ecfp4_dir / "ecfp4_counts_csr.npz").astype(np.float32)
    bin_npz = np.load(ecfp4_dir / "ecfp4_binary_packed.npz")
    drug_valid_mask = bin_npz["rdkit_valid"].astype(bool)
    assert np.array_equal(bin_npz["row_idx"], np.arange(len(drug_valid_mask))), "ECFP4 row_idx mismatch!"
    assert drug_valid_mask[alm_master_idx].all(), "Invalid RDKit ECFP4 on ALMANAC drug!"
    ecfp_raw = np.log1p(cnt_csr.toarray()).astype(np.float32)  # (63695, 2048)
    del cnt_csr
    gc.collect()
    nsc_map_df = nsc_map_df[drug_valid_mask[nsc_map_df["master_idx"].values]].reset_index(drop=True)
    print(f"Loaded MoLFormer {mol_raw.shape} + log1p(ECFP4-Count) {ecfp_raw.shape} | valid NSC rows={len(nsc_map_df):,}", flush=True)

    # 3. Load ALMANAC 4x4 matrices
    with open(dsb_data / "nci_synergy_dose_response.pickle", "rb") as f:
        pkl = pickle.load(f)
    if args.smoke_test:
        split_df = pd.concat([g.head(64) for tag, g in split_df.groupby("split_tag") if tag != "Excluded_ValTestMix"], ignore_index=True)
        args.s1_epochs = 2
        args.s2_epochs = 2
        args.s1_batch_size = 64
        args.s2_batch_size = 64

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

    split_indices = {}
    for raw_tag, short_tag in SPLIT_SHORT_MAP.items():
        idxs = np.flatnonzero(split_df["split_tag"].values == raw_tag)
        if len(idxs) > 0:
            split_indices[short_tag] = idxs
    alm_train_rows = np.flatnonzero(split_df["split_tag"].values == "Train")

    # 4. Build DTP purged physical-NOTZ curves + deduplicated ALMANAC Train-only mono curves
    if args.smoke_test:
        rng_sm = np.random.default_rng(args.seed)
        cand_rows = nsc_map_df["master_idx"].unique()[:120]
        n_c = 600
        dtp_curves = {
            "curve_master": rng_sm.choice(cand_rows, size=n_c).astype(np.int32),
            "curve_cell": rng_sm.integers(0, len(train_cells), size=n_c, dtype=np.int16),
            "curve_doses": np.tile(np.array([0.01, 0.1, 1.0, 10.0, 100.0], dtype=np.float32), (n_c, 1)),
            "curve_notz": rng_sm.uniform(5.0, 105.0, size=(n_c, 5)).astype(np.float32),
            "curve_mask": np.ones((n_c, 5), dtype=np.float32),
        }
    else:
        doseresp_csv = Path(args.doseresp_csv) if args.doseresp_csv else download_and_extract_doseresp(work_dir)
        nsc_to_master = dict(zip(nsc_map_df["NSC"].values, nsc_map_df["master_idx"].values))
        dtp_curves = build_dtp_notz_curves(
            doseresp_csv, nsc_to_master, train_cell_norm_to_idx, train_cell_rc,
            cache_path=work_dir / "dtp_purged_notz_exact_rc_v1.npz", K=5,
        )

    # Hard anti-leakage assertions on DTP curves
    purge_set = set(man["stage1_purge"]["purge_master_rows"])
    dtp_drugs_all = np.unique(dtp_curves["curve_master"])
    assert len(set(int(x) for x in dtp_drugs_all) & purge_set) == 0, "LEAKAGE: purge drug in DTP!"
    assert len(set(int(x) for x in dtp_drugs_all) & set(int(x) for x in alm_master_idx)) == 0, "LEAKAGE: ALMANAC drug in DTP!"

    # Split DTP drugs into DTP-Train and DTP-ValUnseenDrug (1,000 held-out drugs)
    rng = np.random.default_rng(args.seed)
    dtp_perm = rng.permutation(dtp_drugs_all)
    n_dtp_val = min(1000, max(10, len(dtp_perm) // 10))
    dtp_val_drugs = set(int(x) for x in dtp_perm[:n_dtp_val])
    dtp_tr_drugs = np.array([int(x) for x in dtp_perm[n_dtp_val:]], dtype=np.int32)

    is_dtp_val = np.isin(dtp_curves["curve_master"], list(dtp_val_drugs))
    dtp_val_idx = np.flatnonzero(is_dtp_val)
    dtp_tr_idx = np.flatnonzero(~is_dtp_val)

    # Extract deduplicated ALMANAC Train-only mono curves and pool with DTP-Train!
    alm_mono = extract_almanac_train_mono_curves(
        split_df, alm_d1_idx, alm_d2_idx, alm_c_idx, alm_x1_uM, alm_x2_uM, alm_mats, train_cell_idx_map, K=5
    )
    assert set(int(x) for x in np.unique(alm_mono["curve_master"])).issubset(alm_train_master_set), "LEAKAGE: non-Train ALMANAC drug in mono pool!"
    assert len(set(int(x) for x in np.unique(alm_mono["curve_master"])) & alm_valtest_master_set) == 0, "LEAKAGE: Val/Test ALMANAC drug in mono pool!"

    # Build unified Stage-1 Train pool (DTP-Train + almanac_repeat * ALMANAC Train mono)
    s1_train_curves = {}
    for key in ("curve_master", "curve_cell", "curve_doses", "curve_notz", "curve_mask"):
        parts = [dtp_curves[key][dtp_tr_idx]] + [alm_mono[key]] * args.almanac_repeat
        s1_train_curves[key] = np.concatenate(parts, axis=0)
    n_s1_tr = len(s1_train_curves["curve_master"])
    print(
        f"Unified Stage-1 Train pool: DTP-Train={len(dtp_tr_idx):,} ({len(dtp_tr_drugs):,} drugs) + "
        f"ALMANAC-Train-Mono={len(alm_mono['curve_master']):,} x {args.almanac_repeat} = {n_s1_tr:,} total curves | "
        f"DTP ValUnseenDrug={len(dtp_val_idx):,} ({len(dtp_val_drugs):,} drugs)",
        flush=True,
    )

    # 5. Fit balanced feature scaling STRICTLY on Stage-1 Train drugs (DTP-Train + ALMANAC-Train)
    s1_tr_drugs_all = np.unique(s1_train_curves["curve_master"])
    assert len(set(int(x) for x in s1_tr_drugs_all) & alm_valtest_master_set) == 0, "LEAKAGE in scaling drugs!"

    target_block_l2 = math.sqrt(768.0 / 2.0)  # 19.596 per block -> concat L2 = 27.71 (~GEX 26.7)
    mol_mean = mol_raw[s1_tr_drugs_all].mean(axis=0, keepdims=True).astype(np.float32)
    mol_rms = float(np.sqrt(np.mean(np.sum((mol_raw[s1_tr_drugs_all] - mol_mean) ** 2, axis=1))))
    mol_div = max(mol_rms / target_block_l2, 1e-6)

    ecfp_mean = ecfp_raw[s1_tr_drugs_all].mean(axis=0, keepdims=True).astype(np.float32)
    ecfp_rms = float(np.sqrt(np.mean(np.sum((ecfp_raw[s1_tr_drugs_all] - ecfp_mean) ** 2, axis=1))))
    ecfp_div = max(ecfp_rms / target_block_l2, 1e-6)

    mol_std = ((mol_raw - mol_mean) / mol_div).astype(np.float32)
    ecfp_std = ((ecfp_raw - ecfp_mean) / ecfp_div).astype(np.float32)
    del mol_raw, ecfp_raw
    gc.collect()
    master_emb_std = np.concatenate([mol_std, ecfp_std], axis=1)  # (63695, 2816)
    del mol_std, ecfp_std
    gc.collect()

    alm_drug_emb_std = master_emb_std[alm_master_idx]
    alm_l2 = np.linalg.norm(alm_drug_emb_std, axis=1)
    print(
        f"Balanced MoLFormer+ECFP4 scaling: mol_div={mol_div:.4f}, ecfp_div={ecfp_div:.4f} | "
        f"ALMANAC concat L2 min/med/max={alm_l2.min():.1f}/{np.median(alm_l2):.1f}/{alm_l2.max():.1f}",
        flush=True,
    )
    np.save(out_dir / "alm_drug_emb_std_101.npy", alm_drug_emb_std)
    with open(out_dir / "alm_drugs_101.json", "w") as f:
        json.dump(alm_drugs, f)

    drug_emb_t = torch.from_numpy(master_emb_std)

    # Fit KDE weight LUT on Stage-1 Train physical NOTZ
    s1_notz_valid = s1_train_curves["curve_notz"][s1_train_curves["curve_mask"] > 0.5]
    kde_lut = build_kde_weight_lut_notz(s1_notz_valid, gamma=args.kde_gamma, seed=args.seed)
    kde_lut_t = torch.from_numpy(kde_lut).to(device)
    print(f"Stage-1 NOTZ KDE weights (gamma={args.kde_gamma}): w(10)={kde_lut[10]:.3f}, w(50)={kde_lut[50]:.3f}, w(98)={kde_lut[98]:.3f}", flush=True)

    # 6. Initialize 5-head DecoupledDeepSynBa
    drug_dim = int(master_emb_std.shape[1])
    model = DecoupledDeepSynBa(gene_dim=976, drug_dim=drug_dim, gene_channel=256, emb_size=2048).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized DecoupledDeepSynBa(gene_dim=976, drug_dim={drug_dim}): {n_params:,} params", flush=True)

    enc_snapshots = {"init": extract_enc_snapshot(model, device, alm_drug_emb_std, train_cell_gex)}

    # -----------------------------------------------------------------------
    # STAGE 1: Unified Monotherapy Pretraining (DTP physical NOTZ + ALMANAC Train mono)
    # -----------------------------------------------------------------------
    print(f"\n=== STAGE 1: Unified Monotherapy Pretraining (max {args.s1_epochs} ep, bs={args.s1_batch_size}) ===", flush=True)
    s1_params = (
        list(model.drug_cell_agg.parameters())
        + list(model.e_mono.parameters())
        + list(model.logC_mono.parameters())
        + list(model.h_mono.parameters())
    )
    opt_s1 = torch.optim.AdamW(s1_params, lr=args.s1_lr, weight_decay=1e-5)
    sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=max(args.s1_epochs, 1), eta_min=args.s1_lr * 0.1)

    c_m = s1_train_curves["curve_master"]
    c_c = s1_train_curves["curve_cell"]
    c_d = s1_train_curves["curve_doses"]
    c_y = s1_train_curves["curve_notz"]
    c_mk = s1_train_curves["curve_mask"]

    best_s1_wmse, best_s1_ep, no_imp = float("inf"), 0, 0
    s1_history = []
    s1_ckpt_path = out_dir / "stage1_best.pt"

    for ep in range(1, args.s1_epochs + 1):
        t_ep = time.time()
        model.train()
        perm = np.random.default_rng(args.seed + ep).permutation(n_s1_tr)
        loss_sum, steps = 0.0, 0
        for s in range(0, n_s1_tr, args.s1_batch_size):
            sl = perm[s : s + args.s1_batch_size]
            if len(sl) < 2:
                continue
            d = drug_emb_t[c_m[sl]].to(device, non_blocking=True)
            cg = train_cell_gex_t[c_c[sl]].to(device, non_blocking=True)
            x = torch.from_numpy(c_d[sl]).to(device, non_blocking=True)
            y = torch.from_numpy(c_y[sl]).to(device, non_blocking=True)
            mk = torch.from_numpy(c_mk[sl]).to(device, non_blocking=True)

            opt_s1.zero_grad(set_to_none=True)
            pred = model.forward_mono(d, cg, x)
            w = lookup_notz_weights(y, kde_lut_t)
            loss = (w * ((pred - y) ** 2) * mk).sum() / mk.sum().clamp(min=1.0)
            assert torch.isfinite(loss), f"Non-finite Stage-1 loss at ep {ep}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1_params, 5.0)
            opt_s1.step()
            loss_sum += float(loss.item())
            steps += 1
        sched_s1.step()

        val_m = eval_stage1_val(model, device, dtp_val_idx, dtp_curves, drug_emb_t, train_cell_gex_t, kde_lut_t)
        rec = {"epoch": ep, "train_kde_wmse": round(loss_sum / max(steps, 1), 3), **val_m, "sec": round(time.time() - t_ep, 1)}
        s1_history.append(rec)
        print(
            f"  [S1 ep {ep:02d}] tr_wmse={rec['train_kde_wmse']:.2f} | "
            f"val_wmse={val_m['kde_wmse']:.2f} rmse={val_m['rmse']:.2f} R2={val_m['r2']:.3f} r={val_m['r']:.3f} "
            f"act_rmse={val_m['active_rmse']:.2f} ({rec['sec']}s)",
            flush=True,
        )
        if val_m["kde_wmse"] < best_s1_wmse - 1e-3:
            best_s1_wmse, best_s1_ep, no_imp = val_m["kde_wmse"], ep, 0
            torch.save({
                "model_state": model.state_dict(),
                "drug_dim": drug_dim,
                "mol_mean": mol_mean, "mol_div": mol_div,
                "ecfp_mean": ecfp_mean, "ecfp_div": ecfp_div,
                "almanac_repeat": args.almanac_repeat,
                "best_epoch": ep,
                "val_metrics": val_m,
            }, s1_ckpt_path)
        else:
            no_imp += 1
            if no_imp >= args.s1_patience:
                print(f"  Stage-1 early stop at ep {ep} (best ep {best_s1_ep}, val_wmse={best_s1_wmse:.2f})", flush=True)
                break

    # Load best Stage-1 checkpoint & evaluate Stage-1 + Exact Bliss (Stage-2 Epoch 0!)
    s1_ck = torch.load(s1_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(s1_ck["model_state"])
    enc_snapshots["stage1_best"] = extract_enc_snapshot(model, device, alm_drug_emb_std, train_cell_gex)

    s1_bliss_eval = eval_almanac_splits(
        model, device, split_indices, alm_d1_idx, alm_d2_idx, alm_c_idx, alm_x1_uM, alm_x2_uM, alm_mats,
        drug_emb_t, all_cell_gex_t, exact_bliss_only=True,
    )
    print(f"\n=== STAGE 1 + EXACT BLISS (Zero Combo Training, best ep {best_s1_ep}) ===", flush=True)
    for tag in ("Val-LPO", "Val-LCO", "Val-LODO", "Val-LDO", "LPO", "LCO", "LODO", "LDO", "LDCO"):
        if tag in s1_bliss_eval:
            m = s1_bliss_eval[tag]
            print(f"  {tag:8s} | 4x4 {m['rmse_4x4']:5.2f} (R2={m['r2_4x4']:+.3f}, r={m['r_4x4']:.3f}) | 3x3 {m['rmse_3x3']:5.2f} (R2={m['r2_3x3']:+.3f}) | mono {m['rmse_mono']:5.2f}", flush=True)

    # -----------------------------------------------------------------------
    # STAGE 2: Frozen-Mono 3x3 Bliss-Residual Synergy Fine-Tuning
    # -----------------------------------------------------------------------
    print(f"\n=== STAGE 2: Frozen-Mono 3x3 Bliss-Residual Synergy (ONLY delta_e3 + delta_alpha) ===", flush=True)
    model.freeze_mono_backbone()
    s2_params = list(model.delta_e3.parameters()) + list(model.delta_alpha.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_trainable == sum(p.numel() for p in s2_params), "Unexpected trainable params in Stage 2!"
    print(f"  Frozen mono backbone permanently in .eval(); Stage-2 trainable params = {n_trainable:,} (2 synergy heads only)", flush=True)

    opt_s2 = torch.optim.AdamW(s2_params, lr=args.s2_lr, weight_decay=1e-5)
    sched_s2 = torch.optim.lr_scheduler.LinearLR(opt_s2, start_factor=1.0, end_factor=0.5, total_iters=max(args.s2_epochs, 1))

    # Start best tracker AT EPOCH 0 (Exact Bliss!) so Stage 2 can NEVER do worse than Exact Bliss on Val-LODO!
    best_s2_val3 = s1_bliss_eval["Val-LODO"]["rmse_3x3"]
    best_s2_ep = 0
    no_imp2 = 0
    s2_history = [{"epoch": 0, "train_3x3_mse": float("nan"), "val_lodo_3x3_rmse": best_s2_val3, "val_lodo_4x4_rmse": s1_bliss_eval["Val-LODO"]["rmse_4x4"]}]
    s2_ckpt_path = out_dir / "stage2_best.pt"
    torch.save({"model_state": model.state_dict(), "best_epoch": 0, "val_lodo_3x3_rmse": best_s2_val3}, s2_ckpt_path)

    for ep in range(1, args.s2_epochs + 1):
        t_ep = time.time()
        model.train()  # Keeps frozen mono backbone strictly in .eval() via overridden train()!
        perm = np.random.default_rng(args.seed + 1000 + ep).permutation(alm_train_rows)
        loss_sum, steps = 0.0, 0
        for s in range(0, len(perm), args.s2_batch_size):
            sl = perm[s : s + args.s2_batch_size]
            if len(sl) < 2:
                continue
            d1 = drug_emb_t[alm_d1_idx[sl]].to(device, non_blocking=True)
            d2 = drug_emb_t[alm_d2_idx[sl]].to(device, non_blocking=True)
            cg = all_cell_gex_t[alm_c_idx[sl]].to(device, non_blocking=True)
            x1 = torch.from_numpy(alm_x1_uM[sl]).to(device, non_blocking=True)
            x2 = torch.from_numpy(alm_x2_uM[sl]).to(device, non_blocking=True)
            yt = torch.from_numpy(alm_mats[sl]).to(device, non_blocking=True)

            opt_s2.zero_grad(set_to_none=True)
            pred = model.forward_4x4(d1, d2, cg, x1, x2, exact_bliss_only=False)
            # Loss STRICTLY on 3x3 combo interior!
            loss = torch.mean((pred[:, 1:, 1:] - yt[:, 1:, 1:]) ** 2)
            assert torch.isfinite(loss), f"Non-finite Stage-2 loss at ep {ep}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s2_params, 5.0)
            opt_s2.step()
            loss_sum += float(loss.item())
            steps += 1
        sched_s2.step()

        vl = eval_almanac_splits(
            model, device, {"Val-LODO": split_indices["Val-LODO"], "Val-LPO": split_indices["Val-LPO"]},
            alm_d1_idx, alm_d2_idx, alm_c_idx, alm_x1_uM, alm_x2_uM, alm_mats,
            drug_emb_t, all_cell_gex_t, exact_bliss_only=False,
        )
        v3 = vl["Val-LODO"]["rmse_3x3"]
        v4 = vl["Val-LODO"]["rmse_4x4"]
        vp4 = vl["Val-LPO"]["rmse_4x4"]
        rec = {
            "epoch": ep,
            "train_3x3_mse": round(loss_sum / max(steps, 1), 3),
            "val_lodo_3x3_rmse": v3,
            "val_lodo_4x4_rmse": v4,
            "val_lpo_4x4_rmse": vp4,
            "sec": round(time.time() - t_ep, 1),
        }
        s2_history.append(rec)
        print(f"  [S2 ep {ep:02d}] tr_3x3_mse={rec['train_3x3_mse']:.2f} | Val-LODO 3x3={v3:.2f} 4x4={v4:.2f} | Val-LPO 4x4={vp4:.2f} ({rec['sec']}s)", flush=True)
        if v3 < best_s2_val3 - 1e-4:
            best_s2_val3, best_s2_ep, no_imp2 = v3, ep, 0
            torch.save({"model_state": model.state_dict(), "best_epoch": ep, "val_lodo_3x3_rmse": v3}, s2_ckpt_path)
        else:
            no_imp2 += 1
            if no_imp2 >= args.s2_patience:
                print(f"  Stage-2 early stop at ep {ep} (best ep {best_s2_ep}, Val-LODO 3x3={best_s2_val3:.3f})", flush=True)
                break

    # Load best Stage-2 checkpoint & verify ZERO mono drift vs Stage 1!
    s2_ck = torch.load(s2_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(s2_ck["model_state"])
    s2_eval = eval_almanac_splits(
        model, device, split_indices, alm_d1_idx, alm_d2_idx, alm_c_idx, alm_x1_uM, alm_x2_uM, alm_mats,
        drug_emb_t, all_cell_gex_t, exact_bliss_only=False,
    )
    for tag in ("LPO", "LCO", "LODO", "LDO", "LDCO"):
        if tag in s2_eval:
            dm = abs(s2_eval[tag]["rmse_mono"] - s1_bliss_eval[tag]["rmse_mono"])
            assert dm < 1e-3, f"Mono edge drifted on {tag}: {dm}!"

    print(f"\n=== FINAL LOCKED TEST: STAGE 2 FROZEN-MONO 3x3 SYNERGY (best ep {best_s2_ep}, 0.000 mono drift verified) ===", flush=True)
    for tag in ("LPO", "LCO", "LODO", "LDO", "LDCO"):
        if tag in s2_eval:
            m = s2_eval[tag]
            b = s1_bliss_eval[tag]
            print(
                f"  {tag:6s} | 4x4 {m['rmse_4x4']:5.2f} (R2={m['r2_4x4']:+.3f}, r={m['r_4x4']:.3f}) "
                f"[Bliss {b['rmse_4x4']:5.2f}] | 3x3 {m['rmse_3x3']:5.2f} (R2={m['r2_3x3']:+.3f}) | mono {m['rmse_mono']:5.2f}",
                flush=True,
            )

    np.savez_compressed(out_dir / "drug_cell_agg_snapshots.npz", alm_drugs=np.array(alm_drugs), **enc_snapshots)
    summary = {
        "config": vars(args),
        "n_params": n_params,
        "stage1_best_epoch": best_s1_ep,
        "stage1_best_val": s1_ck["val_metrics"],
        "stage1_history": s1_history,
        "stage1_exact_bliss_eval": s1_bliss_eval,
        "stage2_best_epoch": best_s2_ep,
        "stage2_history": s2_history,
        "stage2_frozen_synergy_eval": s2_eval,
        "total_sec": round(time.time() - t_start, 1),
    }
    with open(out_dir / "decoupled_bliss_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved all outputs cleanly to {out_dir} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
