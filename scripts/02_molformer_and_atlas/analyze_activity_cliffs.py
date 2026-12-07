#!/usr/bin/env python3
"""
Activity Cliff & Similarity Window Analysis on NCI-ALMANAC (101 drugs) and NCI-60 DTP (57,818 drugs).

Computes exact pair counts and biological similarity distributions across shifted
chemical cosine similarity windows:
  - Chemical similarities: MoLFormer raw cosine, MoLFormer centered cosine, ECFP4 binary cosine
  - Biological similarities:
      1) Raw cosine (60-cell response vector)
      2) Dataset-centered cosine (captures BOTH potency + selectivity, removes all-positive offset)
      3) Per-drug selectivity cosine (= Pearson r across 60 cell lines, potency stripped)
      4) Mean potency cliff: |delta mean %Inh| > 20 (ALMANAC) or |delta mean pGI50| > 1.0 (DTP)
"""
import os
import json
import pickle
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

SYN = Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[2].parent))
OUT_PNG = SYN / "activity_cliffs_histograms.png"
OUT_JSON = SYN / "activity_cliffs_stats.json"

WINDOWS = [
    ("<0.50", -1.01, 0.50),
    ("0.50-0.60", 0.50, 0.60),
    ("0.60-0.70", 0.60, 0.70),
    ("0.70-0.80", 0.70, 0.80),
    ("0.80-0.85", 0.80, 0.85),
    ("0.85-0.90", 0.85, 0.90),
    ("0.90-0.95", 0.90, 0.95),
    (">0.95", 0.95, 1.01),
]
PLOT_BINS = [
    ("0.50-0.70", 0.50, 0.70),
    ("0.70-0.80", 0.70, 0.80),
    ("0.80-0.85", 0.80, 0.85),
    ("0.85-0.90", 0.85, 0.90),
    ("0.90-0.95", 0.90, 0.95),
    (">0.95", 0.95, 1.01),
]


def l2_norm(A: np.ndarray) -> np.ndarray:
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)


def prep_bio_views(Y: np.ndarray):
    """Return 3 L2-normalized views of Y (N, 60) + per-drug mean potency."""
    Y_raw_n = l2_norm(Y)
    Y_dc = Y - Y.mean(axis=0, keepdims=True)
    Y_dc_n = l2_norm(Y_dc)
    Y_sel = Y - Y.mean(axis=1, keepdims=True)
    Y_sel_n = l2_norm(Y_sel)
    pot = Y.mean(axis=1)
    return Y_raw_n.astype(np.float32), Y_dc_n.astype(np.float32), Y_sel_n.astype(np.float32), pot.astype(np.float32)


def summarize_exact_small(name: str, cos_chem: np.ndarray, bio_raw: np.ndarray, bio_dc: np.ndarray, bio_sel: np.ndarray, dpot: np.ndarray, cliff_thr: float):
    """Exact summary for upper-triangle 1D arrays (ALMANAC 5,050 pairs)."""
    out = {}
    print(f"\n--- {name} (total pairs = {len(cos_chem):,}) ---")
    print(f"{'Chem Window':11s} | {'N pairs':>8s} | {'%pairs':>6s} | {'raw>0.9':>7s} | {'dc>0.9':>7s} | {'dc>0.7':>7s} | {'sel>0.9':>7s} | {'sel>0.7':>7s} | {'med_dc':>6s} | {'med_sel':>7s} | {'cliff%':>6s}")
    for wname, lo, hi in WINDOWS + [(">0.90", 0.90, 1.01)]:
        m = (cos_chem > lo) & (cos_chem <= hi)
        n = int(m.sum())
        pct = 100.0 * n / len(cos_chem)
        if n == 0:
            rec = {"n": 0, "pct": 0.0}
            print(f"{wname:11s} | {0:8d} | {0.0:5.2f}% |     —   |     —   |     —   |     —   |     —   |    —   |     —   |    —  ")
        else:
            r90 = 100.0 * float((bio_raw[m] > 0.90).mean())
            dc90 = 100.0 * float((bio_dc[m] > 0.90).mean())
            dc70 = 100.0 * float((bio_dc[m] > 0.70).mean())
            sel90 = 100.0 * float((bio_sel[m] > 0.90).mean())
            sel70 = 100.0 * float((bio_sel[m] > 0.70).mean())
            med_dc = float(np.median(bio_dc[m]))
            med_sel = float(np.median(bio_sel[m]))
            cl = 100.0 * float((dpot[m] > cliff_thr).mean())
            rec = {
                "n": n, "pct": round(pct, 4),
                "raw_gt90": round(r90, 2), "dc_gt90": round(dc90, 2), "dc_gt70": round(dc70, 2),
                "sel_gt90": round(sel90, 2), "sel_gt70": round(sel70, 2),
                "med_dc": round(med_dc, 3), "med_sel": round(med_sel, 3),
                "cliff_pct": round(cl, 2),
            }
            print(f"{wname:11s} | {n:8,d} | {pct:5.2f}% | {r90:6.1f}% | {dc90:6.1f}% | {dc70:6.1f}% | {sel90:6.1f}% | {sel70:6.1f}% | {med_dc:+.3f} | {med_sel:+.3f} | {cl:5.1f}%")
        out[wname] = rec
    return out


def stream_dtp_exact_high(Xn_t: torch.Tensor, Y_raw_t: torch.Tensor, Y_dc_t: torch.Tensor, Y_sel_t: torch.Tensor, pot_t: torch.Tensor, label: str, hi_thr: float = 0.80, cliff_thr: float = 1.0):
    """
    100% EXACT tiled scan of ALL N*(N-1)/2 pairs (~1.67B pairs for 57,818 drugs)
    for window counts AND exact bio metrics on ALL pairs with cos_chem > hi_thr!
    Also builds exact 40-bin histograms of bio_dc and bio_sel for >0.80 windows.
    """
    t0 = time.time()
    N = Xn_t.shape[0]
    blk = 2048
    win_edges = np.array([-1.01, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.01], dtype=np.float32)
    win_counts = np.zeros(len(WINDOWS), dtype=np.int64)

    # Exact accumulators for high-sim windows (>= 0.80)
    hi_windows = [("0.80-0.85", 0.80, 0.85), ("0.85-0.90", 0.85, 0.90), ("0.90-0.95", 0.90, 0.95), (">0.95", 0.95, 1.01), (">0.90", 0.90, 1.01)]
    acc = {w[0]: {"n": 0, "raw90": 0, "dc90": 0, "dc70": 0, "sel90": 0, "sel70": 0, "cliff": 0,
                  "hist_dc": np.zeros(40, dtype=np.int64), "hist_sel": np.zeros(40, dtype=np.int64)}
           for w in hi_windows}
    hist_edges = np.linspace(-1.0, 1.0, 41)

    for i0 in range(0, N, blk):
        i1 = min(N, i0 + blk)
        # Only upper triangle: columns j >= i0
        S = Xn_t[i0:i1] @ Xn_t[i0:].T  # (b, N - i0)
        b = i1 - i0
        # Mask lower triangle + diagonal within the leading (b, b) block
        tri = torch.triu(torch.ones((b, b), dtype=torch.bool), diagonal=1)
        S_lead = S[:, :b]
        # Count windows on leading upper tri + trailing full rectangle
        vals_lead = S_lead[tri]
        vals_tail = S[:, b:].reshape(-1)
        for vals in (vals_lead, vals_tail):
            if vals.numel() == 0:
                continue
            # Fast threshold counts via torch
            for wi, (_, lo, hi) in enumerate(WINDOWS):
                win_counts[wi] += int(((vals > lo) & (vals <= hi)).sum().item())

        # Find exact indices where S > hi_thr in upper triangle
        mask_hi = S > hi_thr
        mask_hi[:, :b] &= tri
        nz = torch.nonzero(mask_hi, as_tuple=False)
        if nz.shape[0] > 0:
            ri = nz[:, 0] + i0
            ci = nz[:, 1] + i0
            sc = S[nz[:, 0], nz[:, 1]].numpy()
            # Compute exact bio similarities for all high-sim pairs
            br = (Y_raw_t[ri] * Y_raw_t[ci]).sum(dim=1).numpy()
            bd = (Y_dc_t[ri] * Y_dc_t[ci]).sum(dim=1).numpy()
            bs = (Y_sel_t[ri] * Y_sel_t[ci]).sum(dim=1).numpy()
            dp = torch.abs(pot_t[ri] - pot_t[ci]).numpy()
            for wname, lo, hi in hi_windows:
                m = (sc > lo) & (sc <= hi)
                cnt = int(m.sum())
                if cnt == 0:
                    continue
                a = acc[wname]
                a["n"] += cnt
                a["raw90"] += int((br[m] > 0.90).sum())
                a["dc90"] += int((bd[m] > 0.90).sum())
                a["dc70"] += int((bd[m] > 0.70).sum())
                a["sel90"] += int((bs[m] > 0.90).sum())
                a["sel70"] += int((bs[m] > 0.70).sum())
                a["cliff"] += int((dp[m] > cliff_thr).sum())
                a["hist_dc"] += np.histogram(bd[m], bins=hist_edges)[0]
                a["hist_sel"] += np.histogram(bs[m], bins=hist_edges)[0]

    total_pairs = N * (N - 1) // 2
    print(f"\n=== EXACT Full NCI-60 DTP Scan: {label} ({N:,} drugs, {total_pairs:,} pairs, {time.time()-t0:.1f}s) ===")
    for wi, (wname, _, _) in enumerate(WINDOWS):
        c = int(win_counts[wi])
        print(f"  {wname:10s}: {c:13,d} pairs ({100.0*c/total_pairs:7.4f}%)")
    c90 = acc[">0.90"]["n"]
    print(f"  {'>0.90':10s}: {c90:13,d} pairs ({100.0*c90/total_pairs:7.4f}%)")
    print(f"\n  Exact bio breakdown for ALL >0.80 pairs:")
    print(f"  {'Chem Window':11s} | {'N pairs':>11s} | {'raw>0.9':>7s} | {'dc>0.9':>7s} | {'dc>0.7':>7s} | {'sel>0.9':>7s} | {'sel>0.7':>7s} | {'cliff%':>6s}")
    summary = {"total_pairs": total_pairs, "window_counts": {}, "high_sim": {}}
    for wi, (wname, _, _) in enumerate(WINDOWS):
        summary["window_counts"][wname] = int(win_counts[wi])
    for wname, _, _ in hi_windows:
        a = acc[wname]
        n = a["n"]
        if n > 0:
            r90 = 100.0 * a["raw90"] / n
            dc90 = 100.0 * a["dc90"] / n
            dc70 = 100.0 * a["dc70"] / n
            s90 = 100.0 * a["sel90"] / n
            s70 = 100.0 * a["sel70"] / n
            cl = 100.0 * a["cliff"] / n
            print(f"  {wname:11s} | {n:11,d} | {r90:6.1f}% | {dc90:6.1f}% | {dc70:6.1f}% | {s90:6.1f}% | {s70:6.1f}% | {cl:5.1f}%")
            summary["high_sim"][wname] = {
                "n": n, "pct": round(100.0 * n / total_pairs, 5),
                "raw_gt90": round(r90, 2), "dc_gt90": round(dc90, 2), "dc_gt70": round(dc70, 2),
                "sel_gt90": round(s90, 2), "sel_gt70": round(s70, 2), "cliff_pct": round(cl, 2),
                "hist_dc": a["hist_dc"].tolist(), "hist_sel": a["hist_sel"].tolist(),
            }
        else:
            summary["high_sim"][wname] = {"n": 0}
    return summary


def sample_dtp_lower_windows(Xn_t, Y_raw_t, Y_dc_t, Y_sel_t, pot_t, n_sub=6000, cliff_thr=1.0):
    """Exact 18M-pair random submatrix of DTP to get accurate histograms for <0.80 windows."""
    rng = np.random.default_rng(42)
    idx = torch.from_numpy(np.sort(rng.choice(Xn_t.shape[0], size=n_sub, replace=False)))
    X = Xn_t[idx]
    Yr, Yd, Ys, P = Y_raw_t[idx], Y_dc_t[idx], Y_sel_t[idx], pot_t[idx]
    S = (X @ X.T).numpy()
    Br = (Yr @ Yr.T).numpy()
    Bd = (Yd @ Yd.T).numpy()
    Bs = (Ys @ Ys.T).numpy()
    Dp = np.abs(P.numpy()[:, None] - P.numpy()[None, :])
    iu = np.triu_indices(n_sub, k=1)
    s = S[iu]; br = Br[iu]; bd = Bd[iu]; bs = Bs[iu]; dp = Dp[iu]
    hist_edges = np.linspace(-1.0, 1.0, 41)
    out = {}
    for wname, lo, hi in [("<0.50", -1.01, 0.50), ("0.50-0.60", 0.50, 0.60), ("0.60-0.70", 0.60, 0.70), ("0.50-0.70", 0.50, 0.70), ("0.70-0.80", 0.70, 0.80)]:
        m = (s > lo) & (s <= hi)
        n = int(m.sum())
        if n > 0:
            out[wname] = {
                "n_sample": n,
                "raw_gt90": round(100.0 * float((br[m] > 0.90).mean()), 2),
                "dc_gt90": round(100.0 * float((bd[m] > 0.90).mean()), 2),
                "dc_gt70": round(100.0 * float((bd[m] > 0.70).mean()), 2),
                "sel_gt90": round(100.0 * float((bs[m] > 0.90).mean()), 2),
                "sel_gt70": round(100.0 * float((bs[m] > 0.70).mean()), 2),
                "cliff_pct": round(100.0 * float((dp[m] > cliff_thr).mean()), 2),
                "med_dc": round(float(np.median(bd[m])), 3),
                "med_sel": round(float(np.median(bs[m])), 3),
                "hist_dc": np.histogram(bd[m], bins=hist_edges)[0].tolist(),
                "hist_sel": np.histogram(bs[m], bins=hist_edges)[0].tolist(),
            }
    return out


def main():
    t0 = time.time()
    torch.set_num_threads(4)

    # 1. Load MoLFormer & ECFP4
    mol_all = np.load(SYN / "all_drugs_molformer_master.npz")["embeddings"].astype(np.float32)
    ecfp_cnt = sp.load_npz(SYN / "kaggle_outputs/ecfp4_rdkit/ecfp4_counts_csr.npz")
    ecfp_bin = (ecfp_cnt > 0).astype(np.float32)

    # 2. Build ALMANAC 101 x 60
    with open(SYN / "dsb_pretrain_study/locked_almanac_split_v1.json") as f:
        man = json.load(f)
    alm_meta = pd.read_csv(SYN / "DeepSynBa/data/data/nci_synergy_metadata.csv")
    alm_meta["key"] = alm_meta["drug1"] + "_" + alm_meta["drug2"] + "_" + alm_meta["cell"]
    with open(SYN / "DeepSynBa/data/data/nci_synergy_dose_response.pickle", "rb") as f:
        alm_dr = pickle.load(f)
    alm_drugs = sorted(man["entities"]["drug_to_master_idx"].keys())
    alm_cells = sorted(alm_meta["cell"].unique())
    alm_uids = np.array([man["entities"]["drug_to_master_idx"][d] for d in alm_drugs], dtype=np.int64)
    d2i = {d: i for i, d in enumerate(alm_drugs)}
    c2i = {c: i for i, c in enumerate(alm_cells)}
    mono_sum = np.zeros((101, 60)); mono_cnt = np.zeros((101, 60))
    for row in alm_meta.itertuples():
        M = alm_dr[row.key]["matrix"]
        i1, i2, ic = d2i[row.drug1], d2i[row.drug2], c2i[row.cell]
        mono_sum[i1, ic] += float(M[1:, 0].mean()); mono_cnt[i1, ic] += 1.0
        mono_sum[i2, ic] += float(M[0, 1:].mean()); mono_cnt[i2, ic] += 1.0
    Y_surv = np.where(mono_cnt > 0, mono_sum / np.maximum(mono_cnt, 1.0), np.nan)
    Y_surv = np.where(np.isnan(Y_surv), np.nanmean(Y_surv, axis=1, keepdims=True), Y_surv)
    Y_alm = 100.0 - Y_surv  # % inhibition
    del alm_dr

    Yr_a, Yd_a, Ys_a, pot_a = prep_bio_views(Y_alm)
    iu_a = np.triu_indices(101, k=1)
    br_a = (Yr_a @ Yr_a.T)[iu_a]
    bd_a = (Yd_a @ Yd_a.T)[iu_a]
    bs_a = (Ys_a @ Ys_a.T)[iu_a]
    dp_a = np.abs(pot_a[:, None] - pot_a[None, :])[iu_a]

    X_alm_raw = mol_all[alm_uids]
    X_alm_raw_n = l2_norm(X_alm_raw)
    X_alm_cen_n = l2_norm(X_alm_raw - X_alm_raw.mean(axis=0, keepdims=True))
    X_alm_ecfp = ecfp_bin[alm_uids].toarray()
    X_alm_ecfp_n = l2_norm(X_alm_ecfp)

    cos_alm_raw = (X_alm_raw_n @ X_alm_raw_n.T)[iu_a]
    cos_alm_cen = (X_alm_cen_n @ X_alm_cen_n.T)[iu_a]
    cos_alm_ecfp = (X_alm_ecfp_n @ X_alm_ecfp_n.T)[iu_a]

    res_all = {}
    res_all["almanac_mol_raw"] = summarize_exact_small("ALMANAC: MoLFormer RAW Cosine", cos_alm_raw, br_a, bd_a, bs_a, dp_a, cliff_thr=20.0)
    res_all["almanac_mol_centered"] = summarize_exact_small("ALMANAC: MoLFormer CENTERED Cosine", cos_alm_cen, br_a, bd_a, bs_a, dp_a, cliff_thr=20.0)
    res_all["almanac_ecfp4"] = summarize_exact_small("ALMANAC: ECFP4 Binary Cosine", cos_alm_ecfp, br_a, bd_a, bs_a, dp_a, cliff_thr=20.0)

    # Print concrete ALMANAC pairs with MoLFormer centered cosine > 0.85 or raw > 0.90
    print("\n=== Top ALMANAC Chemical Pairs (MoLFormer RAW cos > 0.90) ===")
    top_idx = np.where(cos_alm_raw > 0.90)[0]
    order = top_idx[np.argsort(-cos_alm_raw[top_idx])]
    alm_top_pairs = []
    print(f"  {'Drug 1':26s} | {'Drug 2':26s} | {'rawC':>5s} | {'cenC':>5s} | {'ecfp':>5s} | {'bio_dc':>6s} | {'bio_sel':>7s} | {'d%Inh':>5s}")
    for k in order[:25]:
        i, j = int(iu_a[0][k]), int(iu_a[1][k])
        row = {
            "d1": alm_drugs[i], "d2": alm_drugs[j],
            "mol_raw": round(float(cos_alm_raw[k]), 3),
            "mol_cen": round(float(cos_alm_cen[k]), 3),
            "ecfp_cos": round(float(cos_alm_ecfp[k]), 3),
            "bio_dc": round(float(bd_a[k]), 3),
            "bio_sel": round(float(bs_a[k]), 3),
            "d_inh": round(float(dp_a[k]), 1),
        }
        alm_top_pairs.append(row)
        print(f"  {alm_drugs[i][:26]:26s} | {alm_drugs[j][:26]:26s} | {cos_alm_raw[k]:5.3f} | {cos_alm_cen[k]:5.3f} | {cos_alm_ecfp[k]:5.3f} | {bd_a[k]:+6.3f} | {bs_a[k]:+7.3f} | {dp_a[k]:5.1f}")
    res_all["almanac_top_raw90_pairs"] = alm_top_pairs

    # 3. Load Full Purged NCI-60 DTP GI50 (57,818 x 60)
    nsc_map_df = pd.read_parquet(SYN / "dsb_pretrain_study/stage1_purged_nsc_to_master_v1.parquet")
    nsc_col = [c for c in nsc_map_df.columns if c.lower() == "nsc"][0]
    nsc_to_uid = dict(zip(nsc_map_df[nsc_col].astype(int), nsc_map_df["master_idx"].astype(int)))
    gi = pd.read_csv(SYN / "nci60_dtp/full_dtp/GI50.csv", usecols=["NSC", "CONCENTRATION_UNIT", "CELL_NAME", "AVERAGE"])
    gi = gi[gi["CONCENTRATION_UNIT"] == "M"].copy()
    gi["uid"] = gi["NSC"].map(nsc_to_uid)
    gi = gi[gi["uid"].notna()].copy()
    gi["uid"] = gi["uid"].astype(int)
    gi_cell = gi.groupby(["uid", "CELL_NAME"])["AVERAGE"].mean().unstack()
    top60 = gi_cell.notna().sum(0).sort_values(ascending=False).head(60).index.tolist()
    gi_hi = gi_cell[top60]
    gi_hi = gi_hi[gi_hi.notna().sum(1) >= 40]
    nci_uids = gi_hi.index.to_numpy(dtype=np.int64)
    Y_nci = -gi_hi.to_numpy(dtype=np.float64, copy=True)
    Y_nci = np.where(np.isnan(Y_nci), np.nanmedian(Y_nci, axis=1, keepdims=True), Y_nci)
    del gi, gi_cell, gi_hi

    Yr_d, Yd_d, Ys_d, pot_d = prep_bio_views(Y_nci)
    Yr_dt = torch.from_numpy(Yr_d)
    Yd_dt = torch.from_numpy(Yd_d)
    Ys_dt = torch.from_numpy(Ys_d)
    pot_dt = torch.from_numpy(pot_d)

    X_nci_raw = mol_all[nci_uids]
    X_nci_raw_n = torch.from_numpy(l2_norm(X_nci_raw).astype(np.float32))
    X_nci_cen_n = torch.from_numpy(l2_norm(X_nci_raw - X_nci_raw.mean(axis=0, keepdims=True)).astype(np.float32))

    res_all["dtp_mol_raw_exact"] = stream_dtp_exact_high(X_nci_raw_n, Yr_dt, Yd_dt, Ys_dt, pot_dt, "MoLFormer RAW Cosine", hi_thr=0.80, cliff_thr=1.0)
    res_all["dtp_mol_raw_lower_sample"] = sample_dtp_lower_windows(X_nci_raw_n, Yr_dt, Yd_dt, Ys_dt, pot_dt, n_sub=6000, cliff_thr=1.0)

    res_all["dtp_mol_cen_exact"] = stream_dtp_exact_high(X_nci_cen_n, Yr_dt, Yd_dt, Ys_dt, pot_dt, "MoLFormer CENTERED Cosine", hi_thr=0.80, cliff_thr=1.0)
    res_all["dtp_mol_cen_lower_sample"] = sample_dtp_lower_windows(X_nci_cen_n, Yr_dt, Yd_dt, Ys_dt, pot_dt, n_sub=6000, cliff_thr=1.0)

    # Also ECFP4 binary cosine on 6,000-drug DTP sample (18M pairs) for direct comparison!
    rng = np.random.default_rng(42)
    sub_i = np.sort(rng.choice(len(nci_uids), size=6000, replace=False))
    X_e_sub = ecfp_bin[nci_uids[sub_i]].toarray()
    X_e_sub_n = l2_norm(X_e_sub)
    iu_s = np.triu_indices(6000, k=1)
    cos_d_ecfp = (X_e_sub_n @ X_e_sub_n.T)[iu_s]
    br_s = (Yr_d[sub_i] @ Yr_d[sub_i].T)[iu_s]
    bd_s = (Yd_d[sub_i] @ Yd_d[sub_i].T)[iu_s]
    bs_s = (Ys_d[sub_i] @ Ys_d[sub_i].T)[iu_s]
    dp_s = np.abs(pot_d[sub_i][:, None] - pot_d[sub_i][None, :])[iu_s]
    res_all["dtp_ecfp4_sample6k"] = summarize_exact_small("NCI-60 DTP (6k sample, 18M pairs): ECFP4 Binary Cosine", cos_d_ecfp, br_s, bd_s, bs_s, dp_s, cliff_thr=1.0)

    with open(OUT_JSON, "w") as f:
        json.dump(res_all, f, indent=2)

    # --- 4. Build Multi-Panel Histogram & Window-Shift Figure ---
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), dpi=160)
    hist_edges = np.linspace(-1.0, 1.0, 41)
    centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    colors = ["#7f8c8d", "#3498db", "#2ecc71", "#f39c12", "#e67e22", "#c0392b"]

    # Panel A: DTP MoLFormer RAW cosine -> Bio dataset-centered cosine histograms by shifted window
    ax = axes[0, 0]
    for (wname, lo, hi), col in zip(PLOT_BINS, colors):
        if lo < 0.80:
            h = np.array(res_all["dtp_mol_raw_lower_sample"][wname]["hist_dc"], dtype=float)
            n_lbl = f"~{res_all['dtp_mol_raw_exact']['window_counts'].get(wname, 0):,}" if wname in res_all['dtp_mol_raw_exact']['window_counts'] else ""
        else:
            h = np.array(res_all["dtp_mol_raw_exact"]["high_sim"][wname]["hist_dc"], dtype=float)
            n_lbl = f"n={res_all['dtp_mol_raw_exact']['high_sim'][wname]['n']:,}"
        dens = h / (h.sum() * (hist_edges[1] - hist_edges[0]) + 1e-12)
        ax.plot(centers, dens, label=f"{wname} ({n_lbl})" if n_lbl else wname, color=col, lw=2.0)
    ax.axvline(0.90, color="black", ls="--", lw=1.2, alpha=0.8)
    ax.set_title("NCI-60 DTP (57.8k) — MoLFormer RAW cos\nBio Action (Dataset-Centered cos) by Window", fontsize=10, fontweight="bold")
    ax.set_xlabel("Biological Cosine Similarity (Potency + Selectivity)")
    ax.set_ylabel("Density")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: DTP MoLFormer CENTERED cosine -> Bio dataset-centered cosine histograms by shifted window
    ax = axes[0, 1]
    for (wname, lo, hi), col in zip(PLOT_BINS, colors):
        if lo < 0.80:
            if wname not in res_all["dtp_mol_cen_lower_sample"]: continue
            h = np.array(res_all["dtp_mol_cen_lower_sample"][wname]["hist_dc"], dtype=float)
            n_lbl = ""
        else:
            if res_all["dtp_mol_cen_exact"]["high_sim"][wname]["n"] == 0: continue
            h = np.array(res_all["dtp_mol_cen_exact"]["high_sim"][wname]["hist_dc"], dtype=float)
            n_lbl = f"n={res_all['dtp_mol_cen_exact']['high_sim'][wname]['n']:,}"
        dens = h / (h.sum() * (hist_edges[1] - hist_edges[0]) + 1e-12)
        ax.plot(centers, dens, label=f"{wname} ({n_lbl})" if n_lbl else wname, color=col, lw=2.0)
    ax.axvline(0.90, color="black", ls="--", lw=1.2, alpha=0.8)
    ax.set_title("NCI-60 DTP (57.8k) — MoLFormer CENTERED cos\nBio Action (Dataset-Centered cos) by Window", fontsize=10, fontweight="bold")
    ax.set_xlabel("Biological Cosine Similarity (Potency + Selectivity)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: ALMANAC (101 drugs, 5,050 pairs) -> Bio dataset-centered cosine histograms by shifted window (MoLFormer RAW)
    ax = axes[0, 2]
    for (wname, lo, hi), col in zip(PLOT_BINS, colors):
        m = (cos_alm_raw > lo) & (cos_alm_raw <= hi)
        if m.sum() < 3: continue
        h, _ = np.histogram(bd_a[m], bins=20, range=(-1.0, 1.0))
        c20 = np.linspace(-0.95, 0.95, 20)
        dens = h / (h.sum() * 0.1 + 1e-12)
        ax.plot(c20, dens, label=f"{wname} (n={int(m.sum())})", color=col, lw=2.0)
    ax.axvline(0.90, color="black", ls="--", lw=1.2, alpha=0.8)
    ax.set_title("NCI-ALMANAC (101 drugs) — MoLFormer RAW cos\nBio Action (Dataset-Centered cos) by Window", fontsize=10, fontweight="bold")
    ax.set_xlabel("Biological Cosine Similarity (Potency + Selectivity)")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel D: DTP Window-Shift Curve (% bio_dc > 0.90, % bio_dc > 0.70, % bio_sel > 0.70, % Potency Cliff |dpGI50|>1)
    ax = axes[1, 0]
    w_labels = ["<0.50", "0.50-0.60", "0.60-0.70", "0.70-0.80", "0.80-0.85", "0.85-0.90", "0.90-0.95", ">0.95"]
    x_pos = np.arange(len(w_labels))
    for metric_key, lbl, col, mk in [
        ("dc_gt90", "Bio cos > 0.90 (pot+sel)", "#c0392b", "o"),
        ("dc_gt70", "Bio cos > 0.70 (pot+sel)", "#e67e22", "s"),
        ("sel_gt70", "Selectivity r > 0.70", "#2980b9", "^"),
        ("cliff_pct", "Potency Cliff |ΔpGI50|>1", "#2c3e50", "x"),
    ]:
        ys = []
        for w in w_labels:
            if w in res_all["dtp_mol_raw_exact"]["high_sim"]:
                ys.append(res_all["dtp_mol_raw_exact"]["high_sim"][w].get(metric_key, np.nan))
            else:
                ys.append(res_all["dtp_mol_raw_lower_sample"][w].get(metric_key, np.nan))
        ax.plot(x_pos, ys, marker=mk, lw=2.0, color=col, label=lbl)
    ax.set_xticks(x_pos); ax.set_xticklabels(w_labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% of Drug Pairs")
    ax.set_title("NCI-60 DTP — Shift Across MoLFormer RAW Windows", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel E: DTP MoLFormer CENTERED vs ECFP4 comparison (% bio_dc > 0.90 and % bio_dc > 0.70)
    ax = axes[1, 1]
    for src_lbl, src_hi, src_lo, col, ls in [
        ("MoLFormer RAW (bio>0.9)", res_all["dtp_mol_raw_exact"]["high_sim"], res_all["dtp_mol_raw_lower_sample"], "#e74c3c", "-"),
        ("MoLFormer CEN (bio>0.9)", res_all["dtp_mol_cen_exact"]["high_sim"], res_all["dtp_mol_cen_lower_sample"], "#2980b9", "-"),
        ("ECFP4 Binary  (bio>0.9)", res_all["dtp_ecfp4_sample6k"], res_all["dtp_ecfp4_sample6k"], "#27ae60", "-"),
        ("MoLFormer CEN (bio>0.7)", res_all["dtp_mol_cen_exact"]["high_sim"], res_all["dtp_mol_cen_lower_sample"], "#2980b9", "--"),
        ("ECFP4 Binary  (bio>0.7)", res_all["dtp_ecfp4_sample6k"], res_all["dtp_ecfp4_sample6k"], "#27ae60", "--"),
    ]:
        mkey = "dc_gt90" if "0.9" in src_lbl else "dc_gt70"
        ys = []
        for w in w_labels:
            d = src_hi.get(w, src_lo.get(w, {}))
            ys.append(d.get(mkey, np.nan))
        ax.plot(x_pos, ys, marker="o", ls=ls, lw=2.0, color=col, label=src_lbl)
    ax.set_xticks(x_pos); ax.set_xticklabels(w_labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% of Drug Pairs")
    ax.set_title("NCI-60 DTP — Raw vs Centered MoLFormer vs ECFP4", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    # Panel F: ALMANAC Window-Shift Curve (MoLFormer RAW & ECFP4)
    ax = axes[1, 2]
    for metric_key, lbl, col, mk in [
        ("dc_gt90", "Bio cos > 0.90 (pot+sel)", "#c0392b", "o"),
        ("dc_gt70", "Bio cos > 0.70 (pot+sel)", "#e67e22", "s"),
        ("sel_gt70", "Selectivity r > 0.70", "#2980b9", "^"),
        ("cliff_pct", "Potency Cliff |Δ%Inh|>20", "#2c3e50", "x"),
    ]:
        ys = [res_all["almanac_mol_raw"][w].get(metric_key, np.nan) for w in w_labels]
        ax.plot(x_pos, ys, marker=mk, lw=2.0, color=col, label=lbl)
    ax.set_xticks(x_pos); ax.set_xticklabels(w_labels, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("% of Drug Pairs")
    ax.set_title("NCI-ALMANAC — Shift Across MoLFormer RAW Windows", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=160)
    plt.close()
    print(f"\nSaved figure -> {OUT_PNG} and stats -> {OUT_JSON} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
