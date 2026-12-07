#!/usr/bin/env python3
"""
Part B — Clean Linear, Sparse (LASSO/ElasticNet), NNLS & Kernel Audit
=====================================================================
Runs strictly drug-disjoint 5-Fold CV on the CLEAN, RDKit-canonicalized,
safe-desalted, deterministic (seed=42) 63,695 Master MoLFormer-XL Store.

Suites:
  B1. Model Shootout (Dummy, Ridge-50PC, Ridge-768, LASSO sweep, ElasticNet,
      Raw NNLS, LASSO-Weighted NNLS, Cosine-KRR, RBF-KRR, LASSO-Mask RBF-KRR)
      across PRISM2 (1,384x458), PRISM1 (4,506x578), NCI-60 (57,269x60), ALMANAC (101x60),
      plus NCI-60 N-scaling curve (100 -> 57,269).
  B2. Hard-Case Decomposition: Pan-Cancer Potency vs. Pure Selectivity Residual
      (stripping each drug's pan-cancer average completely) + per-drug cell-profile r.
  B3. Stratification: Oncology vs Non-Oncology, Top 14 MoA families,
      Hematologic (Leukemia) vs Solid-Tumor panels (NCI-60 & ALMANAC & PRISM2).
  B4. Clean Transfer to 101x60 NCI-ALMANAC (strictly purged by desalted_smiles +
      parent_inchikey + base_name) from PRISM1, PRISM2, and 57k NCI-60 GI50,
      plus clean MoLFormer synergy residual (Actual - Bliss) re-verification.
"""
import os
import gc
import json
import pickle
import re
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import scipy.optimize
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNet, Ridge, RidgeCV
from sklearn.metrics.pairwise import rbf_kernel

t0 = time.time()
SYN = Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[1].parent))
OUT = SYN / "clean_linear_kernel_results"
OUT.mkdir(parents=True, exist_ok=True)

SALTS = {
    "hydrochloride", "hcl", "sulfate", "mesylate", "sodium", "disodium", "phosphate",
    "maleate", "tartrate", "ditosylate", "tosylate", "citrate", "fumarate", "acetate",
    "succinate", "malate", "monohydrate", "dihydrate", "trihydrate", "dimaleate",
    "dimesylate", "hemifumarate", "hydrate", "free", "base",
}


def base_name(s: str) -> str:
    toks = [t for t in re.split(r"[\s,;-]+", str(s).lower().strip()) if t and t not in SALTS]
    return " ".join(toks)


def safe_r(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[mask], y_pred[mask]
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot < 1e-12:
        return float("nan")
    return float(1.0 - np.sum((yt - yp) ** 2) / ss_tot)


def safe_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    return float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))


def pearson_cols(Y_true: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
    Yt = Y_true - Y_true.mean(axis=0, keepdims=True)
    Yp = Y_pred - Y_pred.mean(axis=0, keepdims=True)
    num = (Yt * Yp).sum(axis=0)
    den = np.sqrt((Yt ** 2).sum(axis=0) * (Yp ** 2).sum(axis=0)) + 1e-12
    return num / den


def pearson_rows(Y_true: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
    Yt = Y_true - Y_true.mean(axis=1, keepdims=True)
    Yp = Y_pred - Y_pred.mean(axis=1, keepdims=True)
    num = (Yt * Yp).sum(axis=1)
    den = np.sqrt((Yt ** 2).sum(axis=1) * (Yp ** 2).sum(axis=1)) + 1e-12
    return num / den


def r2_cols(Y_true: np.ndarray, Y_pred: np.ndarray) -> np.ndarray:
    ss_res = np.sum((Y_true - Y_pred) ** 2, axis=0)
    ss_tot = np.sum((Y_true - Y_true.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    return 1.0 - ss_res / ss_tot


def fit_ridge_closed(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray,
                     alphas=(1.0, 10.0, 50.0, 200.0, 1000.0, 3000.0, 10000.0, 30000.0)):
    """Fast multi-output RidgeCV via SVD with EXACT GCV (including orthogonal residual R_perp when N > D!)."""
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    Yc = Y_tr - mu_y
    U, s, Vt = np.linalg.svd(X_tr, full_matrices=False)
    UtY = U.T @ Yc  # (r, C)
    total_ss = float(np.sum(Yc ** 2))
    proj_ss = float(np.sum(UtY ** 2))
    r_perp = max(total_ss - proj_ss, 0.0)
    s2 = s ** 2
    best_gcv = np.inf
    best_a = alphas[0]
    n = len(X_tr)
    nc = Yc.shape[1]
    for a in alphas:
        filt = s2 / (s2 + a)
        denom = max(1.0 - float(filt.sum()) / n, 1e-4)
        res_proj_ss = float(np.sum(((1.0 - filt)[:, None] * UtY) ** 2))
        gcv = (r_perp + res_proj_ss) / (n * nc * (denom ** 2))
        if gcv < best_gcv:
            best_gcv = gcv
            best_a = a
    coef_v = (s / (s2 + best_a))[:, None] * UtY
    W = Vt.T @ coef_v
    return mu_y + X_te @ W, best_a


def fit_krr_closed(K_tr: np.ndarray, Y_tr: np.ndarray, K_te: np.ndarray, alphas=(0.05, 0.2, 0.5, 2.0, 10.0)):
    """Exact eigendecomposition-based multi-output Kernel Ridge with inner GCV alpha selection!"""
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    Yc = Y_tr - mu_y
    n = len(K_tr)
    evals, evecs = np.linalg.eigh(K_tr)
    evals = np.maximum(evals, 0.0)
    QtY = evecs.T @ Yc
    best_gcv = np.inf
    best_a = alphas[0]
    for a in alphas:
        filt = evals / (evals + a)
        denom = max(1.0 - float(filt.sum()) / n, 1e-4)
        res = (1.0 - filt)[:, None] * QtY
        gcv = float(np.mean(res ** 2)) / (denom ** 2)
        if gcv < best_gcv:
            best_gcv = gcv
            best_a = a
    dual = evecs @ (QtY / (evals + best_a)[:, None])
    return mu_y + K_te @ dual, best_a


def cosine_kernel_mat(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return An @ Bn.T


def nnls_weights(X_tr: np.ndarray, X_te: np.ndarray, feat_weights=None, mask=None, simplex=False, top_k=100):
    A, B = X_tr, X_te
    if mask is not None:
        if mask.sum() == 0:
            return np.full((len(X_te), len(X_tr)), 1.0 / len(X_tr))
        A, B = A[:, mask], B[:, mask]
    if feat_weights is not None:
        fw = np.abs(feat_weights)
        if mask is not None:
            fw = fw[mask]
        if fw.sum() == 0:
            return np.full((len(X_te), len(X_tr)), 1.0 / len(X_tr))
        A, B = A * fw, B * fw
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    sim = Bn @ An.T
    N_te, N_tr = len(X_te), len(X_tr)
    W = np.zeros((N_te, N_tr), dtype=np.float64)
    k = min(top_k, N_tr)
    lam_sum = float(np.mean(np.linalg.norm(A, axis=1))) * 5.0 + 1.0
    for i in range(N_te):
        cand = np.argpartition(-sim[i], k - 1)[:k] if N_tr > k else np.arange(N_tr)
        if simplex:
            M = np.vstack([A[cand].T, np.full((1, len(cand)), lam_sum)])
            b = np.append(B[i], lam_sum)
        else:
            M, b = A[cand].T, B[i]
        w, _ = scipy.optimize.nnls(M, b)
        if w.sum() > 0:
            W[i, cand] = w / w.sum()
        else:
            W[i] = 1.0 / N_tr
    return W


# =============================================================================
# 1. Load Clean Canonicalized + Safe-Desalted + Deterministic Master (62,068 unique)
# =============================================================================
print("=== 1. Loading Clean Deterministic Desalted Master ===", flush=True)
z = np.load(SYN / "all_drugs_molformer_master.npz", allow_pickle=True)
assert bool(z["rdkit_canonicalized"]) and bool(z["safe_desalted"]) and int(z["deterministic_seed"]) == 42

raw_smiles = np.array([str(s).strip() for s in z["smiles"]], dtype=object)
emb_smiles = np.array([str(s).strip() for s in z["embedded_smiles"]], dtype=object)
can_smiles = np.array([str(s).strip() for s in z["canonical_smiles"]], dtype=object)
des_smiles = np.array([str(s).strip() for s in z["desalted_smiles"]], dtype=object)
inchikeys = np.array([str(s).strip() for s in z["parent_inchikey"]], dtype=object)
embs_all = z["embeddings"].astype(np.float32)

valid_mask = np.array([len(c) > 0 for c in can_smiles], dtype=bool)
raw_to_es = {}
es_to_idx = {}
es_to_des = {}
es_to_ik = {}
for i in np.where(valid_mask)[0]:
    rs, es = raw_smiles[i], emb_smiles[i]
    raw_to_es[rs] = es
    if es not in es_to_idx:
        es_to_idx[es] = i
        es_to_des[es] = des_smiles[i]
        es_to_ik[es] = inchikeys[i]

uniq_es = sorted(es_to_idx.keys())
es_to_uid = {es: u for u, es in enumerate(uniq_es)}
N_UNIQ = len(uniq_es)
X_ALL = np.stack([embs_all[es_to_idx[es]] for es in uniq_es], axis=0).astype(np.float32)
uid_des = [es_to_des[es] for es in uniq_es]
uid_ik = [es_to_ik[es] for es in uniq_es]
del embs_all, z
gc.collect()
print(f"  Loaded N = {N_UNIQ:,} unique RDKit-valid clean compounds ({X_ALL.shape}) [{time.time()-t0:.1f}s]", flush=True)


# =============================================================================
# 2. Build Clean Joined Datasets: PRISM2, PRISM1, NCI-60 GI50, NCI-ALMANAC
# =============================================================================
print("\n=== 2. Building Clean Biological Matrices & Lineage Metadata ===", flush=True)

# 2a) PRISM2 Secondary (AUC, 1,384 drugs x 458 cells)
p2_curve = pd.read_csv(
    SYN / "prism/secondary-screen-dose-response-curve-parameters.csv",
    usecols=["broad_id", "ccle_name", "auc", "name", "moa", "target", "disease.area", "smiles", "passed_str_profiling"],
    low_memory=False,
)
p2_curve = p2_curve[p2_curve["passed_str_profiling"] == True].copy()
p2_curve["raw_smi"] = p2_curve["smiles"].fillna("").map(lambda s: str(s).split(",")[0].strip())
p2_curve["uid"] = p2_curve["raw_smi"].map(lambda s: es_to_uid.get(raw_to_es.get(s, ""), -1))
p2_curve = p2_curve[p2_curve["uid"] >= 0].copy()
p2_curve["auc"] = pd.to_numeric(p2_curve["auc"], errors="coerce").clip(0.0, 2.0)

p2_meta = p2_curve.groupby("uid").agg({"name": "first", "moa": "first", "disease.area": "first"})
p2_piv = p2_curve.groupby(["uid", "ccle_name"])["auc"].mean().unstack()
p2_piv = p2_piv.loc[:, p2_piv.notna().mean(axis=0) >= 0.70]
p2_piv = p2_piv.loc[p2_piv.notna().mean(axis=1) >= 0.70].copy()

p2_uids = p2_piv.index.to_numpy(dtype=np.int64)
p2_cells = list(p2_piv.columns)
X_p2 = X_ALL[p2_uids].astype(np.float64)
Y_p2 = p2_piv.to_numpy(dtype=np.float64, copy=True)
# Impute sparse missing entries by column median
for j in range(Y_p2.shape[1]):
    m = np.isnan(Y_p2[:, j])
    if m.any():
        Y_p2[m, j] = np.nanmedian(Y_p2[:, j])
# Convert to potency = 1 - AUC (higher = more killing, consistent sign!)
Y_p2_pot = 1.0 - Y_p2
p2_meta_aligned = p2_meta.reindex(p2_uids)
p2_names = p2_meta_aligned["name"].fillna("").astype(str).tolist()
p2_moas = p2_meta_aligned["moa"].fillna("").astype(str).tolist()
p2_dis = p2_meta_aligned["disease.area"].fillna("").astype(str).tolist()
p2_is_onc = np.array(["oncology" in d.lower() for d in p2_dis], dtype=bool)

p2_cinfo = pd.read_csv(SYN / "prism/secondary-screen-cell-line-info.csv").drop_duplicates("ccle_name")
c2tissue_p2 = dict(zip(p2_cinfo["ccle_name"], p2_cinfo["primary_tissue"].fillna("unknown")))
p2_cell_tissues = [c2tissue_p2.get(c, "unknown") for c in p2_cells]
del p2_curve, p2_piv
gc.collect()
print(f"  PRISM2: {X_p2.shape[0]:,} drugs x {Y_p2_pot.shape[1]} cells | Oncology={p2_is_onc.sum()}, Non-Onc={(~p2_is_onc).sum()}", flush=True)

# 2b) PRISM1 Primary (LFC, ~4,506 drugs x 578 cells)
p1_info = pd.read_csv(SYN / "prism/primary-screen-replicate-collapsed-treatment-info.csv", low_memory=False)
p1_info["raw_smi"] = p1_info["smiles"].fillna("").map(lambda s: str(s).split(",")[0].strip())
p1_info["uid"] = p1_info["raw_smi"].map(lambda s: es_to_uid.get(raw_to_es.get(s, ""), -1))
p1_valid = p1_info[p1_info["uid"] >= 0].copy()
col_to_uid = dict(zip(p1_valid["column_name"], p1_valid["uid"]))
p1_meta = p1_valid.groupby("uid").agg({"name": "first", "moa": "first", "disease.area": "first"})

p1_lfc = pd.read_csv(SYN / "prism/primary-screen-replicate-collapsed-logfold-change.csv", index_col=0)
keep_cols = [c for c in p1_lfc.columns if c in col_to_uid]
p1_T = p1_lfc[keep_cols].T
p1_T["uid"] = [col_to_uid[c] for c in p1_T.index]
p1_mat = p1_T.groupby("uid").mean()
p1_mat = p1_mat.loc[:, p1_mat.notna().mean(axis=0) >= 0.90]
p1_mat = p1_mat.loc[p1_mat.notna().mean(axis=1) >= 0.70].copy()

p1_uids = p1_mat.index.to_numpy(dtype=np.int64)
X_p1 = X_ALL[p1_uids].astype(np.float64)
Y_p1 = p1_mat.to_numpy(dtype=np.float64, copy=True)
for j in range(Y_p1.shape[1]):
    m = np.isnan(Y_p1[:, j])
    if m.any():
        Y_p1[m, j] = np.nanmedian(Y_p1[:, j])
Y_p1_pot = -Y_p1  # -LFC: higher = more killing
p1_meta_aligned = p1_meta.reindex(p1_uids)
p1_names = p1_meta_aligned["name"].fillna("").astype(str).tolist()
p1_is_onc = np.array(["oncology" in str(d).lower() for d in p1_meta_aligned["disease.area"].fillna("")], dtype=bool)
del p1_lfc, p1_T, p1_mat
gc.collect()
print(f"  PRISM1: {X_p1.shape[0]:,} drugs x {Y_p1_pot.shape[1]} cells | Oncology={p1_is_onc.sum()}, Non-Onc={(~p1_is_onc).sum()}", flush=True)

# 2c) NCI-60 GI50 (ALL ~57,269 high-cov drugs x 60 cells, with PANEL_NAME!)
nsc_smi_df = pd.read_csv(SYN / "nci60_dtp/full_dtp/nsc_smiles.csv").dropna(subset=["NSC", "SMILES"])
nsc_smi_df["NSC"] = nsc_smi_df["NSC"].astype(int)
nsc_smi_df["uid"] = nsc_smi_df["SMILES"].astype(str).str.strip().map(lambda s: es_to_uid.get(raw_to_es.get(s, ""), -1))
nsc_to_uid = dict(zip(nsc_smi_df.loc[nsc_smi_df["uid"] >= 0, "NSC"], nsc_smi_df.loc[nsc_smi_df["uid"] >= 0, "uid"]))

gi = pd.read_csv(SYN / "nci60_dtp/full_dtp/GI50.csv", usecols=["NSC", "CONCENTRATION_UNIT", "PANEL_NAME", "CELL_NAME", "AVERAGE"])
gi = gi[gi["CONCENTRATION_UNIT"] == "M"].copy()
cell_to_panel = gi.groupby("CELL_NAME")["PANEL_NAME"].agg(lambda s: s.mode().iloc[0]).to_dict()
gi["uid"] = gi["NSC"].map(nsc_to_uid)
gi = gi[gi["uid"].notna()].copy()
gi["uid"] = gi["uid"].astype(int)
gi_cell = gi.groupby(["uid", "CELL_NAME"])["AVERAGE"].mean().unstack()
top60_cells = gi_cell.notna().sum(axis=0).sort_values(ascending=False).head(60).index.tolist()
gi_mat = gi_cell[top60_cells]
gi_hi = gi_mat[gi_mat.notna().sum(axis=1) >= 40].copy()

nci_uids = gi_hi.index.to_numpy(dtype=np.int64)
nci_cells = top60_cells
nci_panels = [cell_to_panel.get(c, "Other") for c in nci_cells]
X_nci = X_ALL[nci_uids].astype(np.float32)
Y_nci_pgi50 = -gi_hi.to_numpy(dtype=np.float32, copy=True)  # pGI50 = -log10(M), higher = more potent
# Impute missing cells (<33%) by drug's own median pGI50 (preserves drug potency without corrupting selectivity!)
row_med = np.nanmedian(Y_nci_pgi50, axis=1, keepdims=True)
nan_m = np.isnan(Y_nci_pgi50)
Y_nci_pgi50[nan_m] = np.broadcast_to(row_med, Y_nci_pgi50.shape)[nan_m]
del gi, gi_cell, gi_mat, gi_hi
gc.collect()
print(f"  NCI-60 GI50: {X_nci.shape[0]:,} drugs x {Y_nci_pgi50.shape[1]} cells | Leukemia cells={sum(p=='Leukemia' for p in nci_panels)}", flush=True)

# 2d) NCI-ALMANAC (101 drugs x 60 cells, mapped to CLEAN Master via almanac_smiles.json!)
alm_smi_map = json.load(open(SYN / "visualizer/cache/almanac_smiles.json"))
alm_meta = pd.read_csv(SYN / "DeepSynBa/data/data/nci_synergy_metadata.csv")
alm_meta["key"] = alm_meta["drug1"] + "_" + alm_meta["drug2"] + "_" + alm_meta["cell"]
with open(SYN / "DeepSynBa/data/data/nci_synergy_dose_response.pickle", "rb") as f:
    alm_dr = pickle.load(f)

alm_drugs_raw = sorted(set(alm_meta["drug1"]) | set(alm_meta["drug2"]))
alm_cells = sorted(alm_meta["cell"].unique())
alm_uids = np.array([es_to_uid[raw_to_es[alm_smi_map[d.rstrip(" ")].strip()]] for d in alm_drugs_raw], dtype=np.int64)
X_alm = X_ALL[alm_uids].astype(np.float64)

# Monotherapy survival matrix (101 x 60) & Bliss synergy residual per combo
mono_sum = np.zeros((len(alm_drugs_raw), len(alm_cells)), dtype=np.float64)
mono_cnt = np.zeros((len(alm_drugs_raw), len(alm_cells)), dtype=np.float64)
d2i = {d: i for i, d in enumerate(alm_drugs_raw)}
c2i = {c: i for i, c in enumerate(alm_cells)}

combo_d1, combo_d2, combo_c, combo_bliss = [], [], [], []
for row in alm_meta.itertuples():
    M = alm_dr[row.key]["matrix"]  # 4x4 % growth
    i1, i2, ic = d2i[row.drug1], d2i[row.drug2], c2i[row.cell]
    mono_sum[i1, ic] += float(M[1:, 0].mean())
    mono_cnt[i1, ic] += 1.0
    mono_sum[i2, ic] += float(M[0, 1:].mean())
    mono_cnt[i2, ic] += 1.0
    # Bliss residual = Expected_Bliss - Actual (positive = synergy, % growth scale)
    s1 = np.clip(M[1:, 0] / 100.0, 0.0, 1.5)[:, None]
    s2 = np.clip(M[0, 1:] / 100.0, 0.0, 1.5)[None, :]
    exp_b = 100.0 * (s1 * s2)
    bliss_res = float((exp_b - M[1:, 1:]).mean())
    combo_d1.append(i1)
    combo_d2.append(i2)
    combo_c.append(ic)
    combo_bliss.append(bliss_res)

Y_alm_surv = np.where(mono_cnt > 0, mono_sum / np.maximum(mono_cnt, 1.0), np.nan)
row_m_alm = np.nanmean(Y_alm_surv, axis=1, keepdims=True)
Y_alm_surv = np.where(np.isnan(Y_alm_surv), row_m_alm, Y_alm_surv)
Y_alm_pot = 100.0 - Y_alm_surv  # % inhibition (higher = more killing)

# Map ALMANAC cells to NCI-60 panels (Hematologic vs Solid!)
LEUKEMIA_SET = {"CCRF-CEM", "HL-60(TB)", "K-562", "MOLT-4", "RPMI-8226", "SR"}
def alm_cell_panel(c):
    if c in cell_to_panel:
        return cell_to_panel[c]
    if c in LEUKEMIA_SET:
        return "Leukemia"
    cu = c.upper().replace("-", "").replace("_", "").replace(" ", "")
    for k, v in cell_to_panel.items():
        if k.upper().replace("-", "").replace("_", "").replace(" ", "") == cu:
            return v
    return "Other"

alm_panels = [alm_cell_panel(c) for c in alm_cells]
del alm_dr
gc.collect()
print(f"  ALMANAC: {X_alm.shape[0]} drugs x {Y_alm_pot.shape[1]} cells | Leukemia={sum(p=='Leukemia' for p in alm_panels)} | Combos={len(combo_bliss):,}", flush=True)


# =============================================================================
# 3. SUITE B1 + B2: Full Model Shootout & Potency vs. Selectivity Decomposition
# =============================================================================

def eval_matrix_preds(Y_true: np.ndarray, Y_pred: np.ndarray, name: str) -> dict:
    """Comprehensive evaluation: full matrix, pan-cancer mean potency, and pure selectivity residual."""
    y_pan_t = Y_true.mean(axis=1)
    y_pan_p = Y_pred.mean(axis=1)
    # Pure selectivity residual: strip each drug's pan-cancer average!
    Y_sel_t = Y_true - y_pan_t[:, None]
    Y_sel_p = Y_pred - y_pan_p[:, None]

    col_r_full = pearson_cols(Y_true, Y_pred)
    col_r2_full = r2_cols(Y_true, Y_pred)
    col_r_sel = pearson_cols(Y_sel_t, Y_sel_p)
    col_r2_sel = r2_cols(Y_sel_t, Y_sel_p)
    drug_prof_r = pearson_rows(Y_true, Y_pred)  # per-drug across-cell correlation!

    return {
        "method": name,
        "full_rmse": safe_rmse(Y_true, Y_pred),
        "full_r2": safe_r2(Y_true, Y_pred),
        "full_mean_cell_r": float(np.nanmean(col_r_full)),
        "full_med_cell_r": float(np.nanmedian(col_r_full)),
        "full_mean_cell_r2": float(np.nanmean(col_r2_full)),
        "potency_r": safe_r(y_pan_t, y_pan_p),
        "potency_r2": safe_r2(y_pan_t, y_pan_p),
        "potency_rmse": safe_rmse(y_pan_t, y_pan_p),
        "sel_rmse": safe_rmse(Y_sel_t, Y_sel_p),
        "sel_r2": safe_r2(Y_sel_t, Y_sel_p),
        "sel_mean_cell_r": float(np.nanmean(col_r_sel)),
        "sel_med_cell_r": float(np.nanmedian(col_r_sel)),
        "drug_profile_mean_r": float(np.nanmean(drug_prof_r)),
        "drug_profile_med_r": float(np.nanmedian(drug_prof_r)),
    }


def run_benchmark_suite(ds_name: str, X_raw: np.ndarray, Y_mat: np.ndarray,
                        lasso_alphas, enet_alphas, run_krr: bool = True, run_nnls: bool = True):
    print(f"\n=== SUITE B1/B2: {ds_name} (N={len(X_raw):,} drugs x {Y_mat.shape[1]} cells, 5-Fold Drug CV) ===", flush=True)
    N = len(X_raw)
    folds = np.array_split(np.random.default_rng(42).permutation(N), 5)
    y_pan = Y_mat.mean(axis=1)

    # --- Part 1: LASSO & ElasticNet Sparsity Sweep on Pan-Cancer Potency ---
    lasso_rows = []
    best_lasso_r = -9.0
    best_lasso_a = lasso_alphas[0]
    best_lasso_coefs = None

    for mtype, l1r, alist in [("LASSO", 1.0, lasso_alphas), ("ElasticNet(0.2)", 0.2, enet_alphas)]:
        for a in alist:
            oof = np.zeros(N, dtype=np.float64)
            coefs = []
            for te in folds:
                tr = np.setdiff1d(np.arange(N), te)
                mu = X_raw[tr].mean(axis=0, keepdims=True)
                sd = X_raw[tr].std(axis=0, keepdims=True) + 1e-6
                m = ElasticNet(alpha=a, l1_ratio=l1r, max_iter=3000, tol=1e-4).fit((X_raw[tr] - mu) / sd, y_pan[tr])
                oof[te] = m.predict((X_raw[te] - mu) / sd)
                coefs.append(m.coef_)
            W_f = np.vstack(coefs)
            nz_mask = np.abs(W_f) > 1e-6
            avg_nz = float(nz_mask.sum(axis=1).mean())
            stab5 = int((nz_mask.sum(axis=0) == 5).sum())
            stab3 = int((nz_mask.sum(axis=0) >= 3).sum())
            r_v = safe_r(y_pan, oof)
            r2_v = safe_r2(y_pan, oof)
            lasso_rows.append({
                "dataset": ds_name, "model": mtype, "alpha": a, "l1_ratio": l1r,
                "potency_r": r_v, "potency_r2": r2_v, "avg_nonzero": avg_nz,
                "stable_5of5": stab5, "stable_3of5": stab3,
            })
            print(f"  {mtype:16s} a={a:<7g} | pot_r={r_v:+.3f} pot_R2={r2_v:+.3f} | avg_nz={avg_nz:5.1f}/768 | 5/5_stab={stab5:3d}", flush=True)
            if mtype == "LASSO" and avg_nz >= 15 and r_v > best_lasso_r:
                best_lasso_r = r_v
                best_lasso_a = a
                best_lasso_coefs = coefs

    # Fallback if all LASSO alphas yielded <15 features
    if best_lasso_coefs is None:
        best_lasso_a = min(lasso_alphas)
        best_lasso_coefs = []
        for te in folds:
            tr = np.setdiff1d(np.arange(N), te)
            mu = X_raw[tr].mean(axis=0, keepdims=True)
            sd = X_raw[tr].std(axis=0, keepdims=True) + 1e-6
            m = ElasticNet(alpha=best_lasso_a, l1_ratio=1.0, max_iter=3000).fit((X_raw[tr] - mu) / sd, y_pan[tr])
            best_lasso_coefs.append(m.coef_)

    # --- Part 2: Full Multi-Output Matrix Shootout ---
    methods = ["DummyMean", "Ridge (50 PCs)", "Ridge (Full 768-d)", "Ridge (LASSO-Mask)", "ElasticNet-Pan+Ridge-Sel"]
    if run_nnls:
        methods += ["Raw NNLS (768-d)", "LASSO-Weighted NNLS (simp)"]
    if run_krr:
        methods += ["Cosine Kernel Ridge", "RBF Kernel Ridge (768-d)", "RBF Kernel Ridge (LASSO-Mask)"]
    preds = {m: np.zeros_like(Y_mat, dtype=np.float64) for m in methods}

    for fi, te in enumerate(folds):
        tr = np.setdiff1d(np.arange(N), te)
        mu = X_raw[tr].mean(axis=0, keepdims=True)
        sd = X_raw[tr].std(axis=0, keepdims=True) + 1e-6
        Xz_tr = (X_raw[tr] - mu) / sd
        Xz_te = (X_raw[te] - mu) / sd
        Y_tr = Y_mat[tr]
        w_las = best_lasso_coefs[fi]
        lmask = np.abs(w_las) > 1e-6
        if lmask.sum() < 5:
            lmask = np.argsort(-np.abs(w_las))[:30]

        # 0. Dummy Mean
        preds["DummyMean"][te] = Y_tr.mean(axis=0, keepdims=True)

        # 1. Ridge (50 PCs)
        n_pc = min(50, len(tr) - 2, Xz_tr.shape[1])
        pca = PCA(n_components=n_pc, svd_solver="randomized", random_state=42)
        Xp_tr = pca.fit_transform(Xz_tr)
        Xp_te = pca.transform(Xz_te)
        preds["Ridge (50 PCs)"][te], _ = fit_ridge_closed(Xp_tr, Y_tr, Xp_te)

        # 2. Ridge (Full 768-d)
        preds["Ridge (Full 768-d)"][te], _ = fit_ridge_closed(Xz_tr, Y_tr, Xz_te)

        # 3. Ridge restricted strictly to LASSO-selected features
        preds["Ridge (LASSO-Mask)"][te], _ = fit_ridge_closed(Xz_tr[:, lmask], Y_tr, Xz_te[:, lmask])

        # 4. ElasticNet potency + Ridge selectivity hybrid
        en_pan = ElasticNet(alpha=best_lasso_a * 2.0, l1_ratio=0.2, max_iter=3000).fit(Xz_tr, Y_tr.mean(axis=1))
        pred_pan = en_pan.predict(Xz_te)[:, None]
        Y_sel_tr = Y_tr - Y_tr.mean(axis=1, keepdims=True)
        pred_sel, _ = fit_ridge_closed(Xz_tr, Y_sel_tr, Xz_te)
        preds["ElasticNet-Pan+Ridge-Sel"][te] = pred_pan + pred_sel

        # 5. NNLS variants
        if run_nnls:
            preds["Raw NNLS (768-d)"][te] = nnls_weights(X_raw[tr], X_raw[te], simplex=False) @ Y_tr
            preds["LASSO-Weighted NNLS (simp)"][te] = nnls_weights(Xz_tr, Xz_te, feat_weights=w_las, simplex=True) @ Y_tr

        # 6. Kernel Ridge variants (Cosine, Full RBF, LASSO-Mask RBF!)
        if run_krr:
            Kc_tr = cosine_kernel_mat(Xz_tr, Xz_tr)
            Kc_te = cosine_kernel_mat(Xz_te, Xz_tr)
            preds["Cosine Kernel Ridge"][te], _ = fit_krr_closed(Kc_tr, Y_tr, Kc_te)

            gam_full = 1.0 / Xz_tr.shape[1]
            Kr_tr = rbf_kernel(Xz_tr, Xz_tr, gamma=gam_full)
            Kr_te = rbf_kernel(Xz_te, Xz_tr, gamma=gam_full)
            preds["RBF Kernel Ridge (768-d)"][te], _ = fit_krr_closed(Kr_tr, Y_tr, Kr_te)

            Xl_tr, Xl_te = Xz_tr[:, lmask], Xz_te[:, lmask]
            gam_l = 1.0 / max(Xl_tr.shape[1], 1)
            Kl_tr = rbf_kernel(Xl_tr, Xl_tr, gamma=gam_l)
            Kl_te = rbf_kernel(Xl_te, Xl_tr, gamma=gam_l)
            preds["RBF Kernel Ridge (LASSO-Mask)"][te], _ = fit_krr_closed(Kl_tr, Y_tr, Kl_te)

    res_rows = []
    print(f"  {'Method':<30} | {'Full R2':>7} | {'Cell r':>7} | {'Pot r':>6} | {'Pot R2':>7} | {'Sel R2':>7} | {'Sel r':>6} | {'DrugProf r':>10}", flush=True)
    for m in methods:
        ev = eval_matrix_preds(Y_mat, preds[m], m)
        ev["dataset"] = ds_name
        res_rows.append(ev)
        print(f"  {m:<30} | {ev['full_r2']:+7.3f} | {ev['full_mean_cell_r']:+7.3f} | "
              f"{ev['potency_r']:+6.3f} | {ev['potency_r2']:+7.3f} | {ev['sel_r2']:+7.3f} | "
              f"{ev['sel_mean_cell_r']:+6.3f} | {ev['drug_profile_mean_r']:+10.3f}", flush=True)

    return pd.DataFrame(lasso_rows), pd.DataFrame(res_rows), preds, best_lasso_a


# Run B1/B2 on PRISM2, PRISM1, and ALMANAC
las_p2, res_p2, preds_p2, best_a_p2 = run_benchmark_suite(
    "PRISM2_AUC_1384", X_p2, Y_p2_pot,
    lasso_alphas=[0.001, 0.003, 0.008, 0.02, 0.04],
    enet_alphas=[0.005, 0.02, 0.06],
    run_krr=True, run_nnls=True,
)

las_p1, res_p1, preds_p1, best_a_p1 = run_benchmark_suite(
    "PRISM1_LFC_4506", X_p1, Y_p1_pot,
    lasso_alphas=[0.005, 0.015, 0.04, 0.08, 0.15],
    enet_alphas=[0.02, 0.06, 0.15],
    run_krr=True, run_nnls=True,
)

las_alm, res_alm, preds_alm, best_a_alm = run_benchmark_suite(
    "ALMANAC_Mono_101", X_alm, Y_alm_pot,
    lasso_alphas=[0.3, 1.0, 2.5, 5.0],
    enet_alphas=[1.0, 3.0, 8.0],
    run_krr=True, run_nnls=True,
)

# --- NCI-60 57,269-Drug Full Benchmark + N-Scaling Curve (100 -> 57,269) ---
print(f"\n=== SUITE B1/B2: NCI-60 GI50 Full 57,269 x 60 + N-Scaling Curve ===", flush=True)
N_nci = len(X_nci)
nci_folds = np.array_split(np.random.default_rng(42).permutation(N_nci), 5)
y_nci_pan = Y_nci_pgi50.mean(axis=1).astype(np.float64)

# Full 57k Ridge (50 PCs), Ridge (768-d), LASSO sweep, and Nystrom-RBF Kernel Ridge (m=2,500 landmarks!)
nci_las_rows = []
best_nci_a = 0.005
best_nci_r = -9.0
for a in [0.001, 0.005, 0.015, 0.04, 0.08]:
    oof = np.zeros(N_nci, dtype=np.float64)
    nzs = []
    for te in nci_folds:
        tr = np.setdiff1d(np.arange(N_nci), te)
        mu = X_nci[tr].mean(axis=0, keepdims=True)
        sd = X_nci[tr].std(axis=0, keepdims=True) + 1e-6
        # Fit LASSO on 20k subsample if needed? No, 45k x 768 ElasticNet takes ~6s!
        m = ElasticNet(alpha=a, l1_ratio=1.0, max_iter=1500, tol=1e-3).fit((X_nci[tr] - mu) / sd, y_nci_pan[tr])
        oof[te] = m.predict((X_nci[te] - mu) / sd)
        nzs.append(int((np.abs(m.coef_) > 1e-6).sum()))
    rv, r2v = safe_r(y_nci_pan, oof), safe_r2(y_nci_pan, oof)
    nci_las_rows.append({"dataset": "NCI60_GI50_57k", "model": "LASSO", "alpha": a, "l1_ratio": 1.0,
                         "potency_r": rv, "potency_r2": r2v, "avg_nonzero": float(np.mean(nzs)),
                         "stable_5of5": -1, "stable_3of5": -1})
    print(f"  NCI-60 57k LASSO a={a:<6g} | pot_r={rv:+.3f} pot_R2={r2v:+.3f} | avg_nz={np.mean(nzs):.1f}/768", flush=True)
    if rv > best_nci_r:
        best_nci_r, best_nci_a = rv, a

preds_nci = {
    "DummyMean": np.zeros_like(Y_nci_pgi50, dtype=np.float64),
    "Ridge (50 PCs)": np.zeros_like(Y_nci_pgi50, dtype=np.float64),
    "Ridge (Full 768-d)": np.zeros_like(Y_nci_pgi50, dtype=np.float64),
    "Nystrom-RBF KRR (m=2500)": np.zeros_like(Y_nci_pgi50, dtype=np.float64),
}
for fi, te in enumerate(nci_folds):
    tr = np.setdiff1d(np.arange(N_nci), te)
    mu = X_nci[tr].mean(axis=0, keepdims=True)
    sd = X_nci[tr].std(axis=0, keepdims=True) + 1e-6
    Xz_tr = ((X_nci[tr] - mu) / sd).astype(np.float64)
    Xz_te = ((X_nci[te] - mu) / sd).astype(np.float64)
    Y_tr = Y_nci_pgi50[tr].astype(np.float64)
    preds_nci["DummyMean"][te] = Y_tr.mean(axis=0, keepdims=True)

    # 50-PC Ridge
    pca = PCA(n_components=50, svd_solver="randomized", random_state=42)
    Xp_tr = pca.fit_transform(Xz_tr)
    Xp_te = pca.transform(Xz_te)
    preds_nci["Ridge (50 PCs)"][te], _ = fit_ridge_closed(Xp_tr, Y_tr, Xp_te, alphas=(10.0, 100.0, 1000.0))

    # Full 768-d Ridge (fast normal equations on 45k x 768!)
    XtX = Xz_tr.T @ Xz_tr
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    XtY = Xz_tr.T @ (Y_tr - mu_y)
    W_r = np.linalg.solve(XtX + 500.0 * np.eye(768), XtY)
    preds_nci["Ridge (Full 768-d)"][te] = mu_y + Xz_te @ W_r

    # Nystrom RBF-KRR (2,500 random landmarks inside train fold -> exact nonlinear kernel approximation!)
    rng_lm = np.random.default_rng(100 + fi)
    lm_idx = rng_lm.choice(len(tr), size=2500, replace=False)
    Z_lm = Xz_tr[lm_idx]
    gam = 1.0 / 768.0
    K_mm = rbf_kernel(Z_lm, Z_lm, gamma=gam)
    ev, ec = np.linalg.eigh(K_mm)
    ev = np.maximum(ev, 1e-8)
    inv_sqrt = ec @ ((1.0 / np.sqrt(ev))[:, None] * ec.T)
    # Chunked projection to keep peak RAM < 1 GB!
    Phi_tr_T_Phi_tr = np.zeros((2500, 2500), dtype=np.float64)
    Phi_tr_T_Y = np.zeros((2500, Y_tr.shape[1]), dtype=np.float64)
    Yc_tr = Y_tr - mu_y
    bs = 4096
    for s in range(0, len(tr), bs):
        e = min(s + bs, len(tr))
        K_bm = rbf_kernel(Xz_tr[s:e], Z_lm, gamma=gam)
        Phi_b = K_bm @ inv_sqrt
        Phi_tr_T_Phi_tr += Phi_b.T @ Phi_b
        Phi_tr_T_Y += Phi_b.T @ Yc_tr[s:e]
    W_ny = np.linalg.solve(Phi_tr_T_Phi_tr + 2.0 * np.eye(2500), Phi_tr_T_Y)
    out_te = np.empty((len(te), Y_tr.shape[1]), dtype=np.float64)
    for s in range(0, len(te), bs):
        e = min(s + bs, len(te))
        Phi_b = rbf_kernel(Xz_te[s:e], Z_lm, gamma=gam) @ inv_sqrt
        out_te[s:e] = mu_y + Phi_b @ W_ny
    preds_nci["Nystrom-RBF KRR (m=2500)"][te] = out_te
    del Xz_tr, Xz_te, Phi_tr_T_Phi_tr, Phi_tr_T_Y
    gc.collect()

nci_res_rows = []
for m, P in preds_nci.items():
    ev = eval_matrix_preds(Y_nci_pgi50.astype(np.float64), P, m)
    ev["dataset"] = "NCI60_GI50_57k"
    nci_res_rows.append(ev)
    print(f"  NCI-60 57k {m:<26} | Full R2={ev['full_r2']:+.3f} | Pot r={ev['potency_r']:+.3f} R2={ev['potency_r2']:+.3f} "
          f"| Sel R2={ev['sel_r2']:+.3f} Sel r={ev['sel_mean_cell_r']:+.3f} | DrugProf r={ev['drug_profile_mean_r']:+.3f}", flush=True)

# NCI-60 N-Scaling Curve (Fixed 5,000 held-out test drugs, training N = 100 -> 50,000!)
print("\n=== NCI-60 N-Scaling Curve (Fixed 5,000 test drugs, N_train = 100..50,000) ===", flush=True)
rng_sc = np.random.default_rng(777)
perm_sc = rng_sc.permutation(N_nci)
te_sc = perm_sc[:5000]
tr_pool = perm_sc[5000:]
scale_rows = []
for n_tr in [100, 300, 1000, 3000, 10000, 25000, 50000]:
    tr_sub = tr_pool[:n_tr]
    mu = X_nci[tr_sub].mean(axis=0, keepdims=True)
    sd = X_nci[tr_sub].std(axis=0, keepdims=True) + 1e-6
    Xz_tr = ((X_nci[tr_sub] - mu) / sd).astype(np.float64)
    Xz_te = ((X_nci[te_sc] - mu) / sd).astype(np.float64)
    Y_tr = Y_nci_pgi50[tr_sub].astype(np.float64)
    Y_te = Y_nci_pgi50[te_sc].astype(np.float64)
    mu_y = Y_tr.mean(axis=0, keepdims=True)

    # Ridge 50 PCs
    n_pc = min(50, n_tr - 2)
    pca = PCA(n_components=n_pc, svd_solver="randomized", random_state=42)
    P_50, _ = fit_ridge_closed(pca.fit_transform(Xz_tr), Y_tr, pca.transform(Xz_te))

    # Ridge 768-d
    P_768, _ = fit_ridge_closed(Xz_tr, Y_tr, Xz_te, alphas=(10.0, 100.0, 500.0, 2000.0))

    # Exact RBF-KRR up to 3,000, Nystrom m=2,000 above
    if n_tr <= 3000:
        P_rbf, _ = fit_krr_closed(rbf_kernel(Xz_tr, Xz_tr, gamma=1.0 / 768.0), Y_tr,
                                  rbf_kernel(Xz_te, Xz_tr, gamma=1.0 / 768.0))
    else:
        lm_i = rng_sc.choice(n_tr, size=2000, replace=False)
        Z_lm = Xz_tr[lm_i]
        K_mm = rbf_kernel(Z_lm, Z_lm, gamma=1.0 / 768.0)
        ev, ec = np.linalg.eigh(K_mm)
        ev = np.maximum(ev, 1e-8)
        inv_s = ec @ ((1.0 / np.sqrt(ev))[:, None] * ec.T)
        PtP = np.zeros((2000, 2000))
        PtY = np.zeros((2000, Y_tr.shape[1]))
        Yc = Y_tr - mu_y
        for s in range(0, n_tr, 4096):
            e = min(s + 4096, n_tr)
            Ph = rbf_kernel(Xz_tr[s:e], Z_lm, gamma=1.0 / 768.0) @ inv_s
            PtP += Ph.T @ Ph
            PtY += Ph.T @ Yc[s:e]
        W_ny = np.linalg.solve(PtP + 2.0 * np.eye(2000), PtY)
        P_rbf = mu_y + (rbf_kernel(Xz_te, Z_lm, gamma=1.0 / 768.0) @ inv_s) @ W_ny

    for mname, P in [("Ridge (50 PCs)", P_50), ("Ridge (768-d)", P_768), ("RBF-KRR", P_rbf)]:
        ev = eval_matrix_preds(Y_te, P, mname)
        scale_rows.append({"n_train": n_tr, **ev})
    print(f"  N={n_tr:5d} | Pot R2: 50PC={scale_rows[-3]['potency_r2']:+.3f}  768d={scale_rows[-2]['potency_r2']:+.3f}  RBF={scale_rows[-1]['potency_r2']:+.3f} "
          f"| Sel R2: 768d={scale_rows[-2]['sel_r2']:+.3f}  RBF={scale_rows[-1]['sel_r2']:+.3f}", flush=True)


# =============================================================================
# 4. SUITE B3: Domain Stratification (Oncology vs Non-Onc, MoA, Hematologic vs Solid)
# =============================================================================
print("\n=== SUITE B3: Stratification (Oncology vs Non-Onc, Top 14 MoAs, Hematologic vs Solid) ===", flush=True)

# 4a) Oncology vs Non-Oncology (PRISM2 & PRISM1 — evaluated on joint-model OOF AND separate-trained OOF!)
onc_rows = []
for ds_lbl, X_d, Y_d, P_dict, onc_flag in [
    ("PRISM2_1384", X_p2, Y_p2_pot, preds_p2, p2_is_onc),
    ("PRISM1_4506", X_p1, Y_p1_pot, preds_p1, p1_is_onc),
]:
    for sub_lbl, msk in [("Oncology", onc_flag), ("Non-Oncology", ~onc_flag)]:
        for mname in ["Ridge (Full 768-d)", "RBF Kernel Ridge (768-d)"]:
            ev = eval_matrix_preds(Y_d[msk], P_dict[mname][msk], f"{mname} [joint-train]")
            onc_rows.append({"dataset": ds_lbl, "stratum": sub_lbl, "n_drugs": int(msk.sum()),
                             "mean_potency": float(Y_d[msk].mean()), **ev})
        # Also train strictly WITHIN Oncology-only (or Non-Oncology-only) to test whether non-onc drugs help or hurt!
        Xs, Ys = X_d[msk], Y_d[msk]
        f_sub = np.array_split(np.random.default_rng(42).permutation(len(Xs)), 5)
        P_in = np.zeros_like(Ys)
        for te in f_sub:
            tr = np.setdiff1d(np.arange(len(Xs)), te)
            mu = Xs[tr].mean(axis=0, keepdims=True)
            sd = Xs[tr].std(axis=0, keepdims=True) + 1e-6
            Xz_tr, Xz_te = (Xs[tr] - mu) / sd, (Xs[te] - mu) / sd
            P_in[te], _ = fit_krr_closed(rbf_kernel(Xz_tr, Xz_tr, gamma=1.0 / 768.0), Ys[tr],
                                         rbf_kernel(Xz_te, Xz_tr, gamma=1.0 / 768.0))
        ev_in = eval_matrix_preds(Ys, P_in, "RBF-KRR [within-stratum]")
        onc_rows.append({"dataset": ds_lbl, "stratum": sub_lbl, "n_drugs": int(msk.sum()),
                         "mean_potency": float(Ys.mean()), **ev_in})
df_onc = pd.DataFrame(onc_rows)
print(df_onc[["dataset", "stratum", "n_drugs", "method", "potency_r", "potency_r2", "sel_r2", "drug_profile_mean_r"]].round(3).to_string(index=False))

# 4b) Top 14 MoA Families on PRISM2 (using RBF-KRR & Ridge OOF predictions)
TOP_MOAS = [
    ("EGFR inhibitor", "egfr inhibitor"),
    ("MEK inhibitor", "mek inhibitor"),
    ("mTOR inhibitor", "mtor inhibitor"),
    ("PI3K inhibitor", "pi3k inhibitor"),
    ("HDAC inhibitor", "hdac inhibitor"),
    ("HSP inhibitor", "hsp inhibitor"),
    ("Tubulin", "tubulin"),
    ("Topoisomerase", "topoisomerase"),
    ("CDK inhibitor", "cdk inhibitor"),
    ("Aurora kinase", "aurora kinase"),
    ("PARP inhibitor", "parp inhibitor"),
    ("Glucocorticoid", "glucocorticoid"),
    ("Adrenergic", "adrenergic"),
    ("Dopamine", "dopamine"),
]
moa_rows = []
y_p2_pan = Y_p2_pot.mean(axis=1)
p_p2_rbf_pan = preds_p2["RBF Kernel Ridge (768-d)"].mean(axis=1)
p_p2_rid_pan = preds_p2["Ridge (Full 768-d)"].mean(axis=1)
Y_p2_sel = Y_p2_pot - y_p2_pan[:, None]
P_p2_rbf_sel = preds_p2["RBF Kernel Ridge (768-d)"] - p_p2_rbf_pan[:, None]

for disp, pat in TOP_MOAS:
    msk = np.array([pat in m.lower() for m in p2_moas], dtype=bool)
    if msk.sum() < 5:
        continue
    # Evaluate within-MoA potency correlation, RMSE, and selectivity!
    r_rbf = safe_r(y_p2_pan[msk], p_p2_rbf_pan[msk])
    r_rid = safe_r(y_p2_pan[msk], p_p2_rid_pan[msk])
    rmse_rbf = safe_rmse(y_p2_pan[msk], p_p2_rbf_pan[msk])
    rmse_dum = safe_rmse(y_p2_pan[msk], np.full(msk.sum(), y_p2_pan.mean()))
    dp_r = float(np.nanmean(pearson_rows(Y_p2_pot[msk], preds_p2["RBF Kernel Ridge (768-d)"][msk])))
    sel_r2 = safe_r2(Y_p2_sel[msk], P_p2_rbf_sel[msk])
    moa_rows.append({
        "moa": disp, "n_drugs": int(msk.sum()),
        "mean_potency": float(y_p2_pan[msk].mean()),
        "std_potency": float(y_p2_pan[msk].std()),
        "ridge_pot_r": r_rid, "rbf_pot_r": r_rbf,
        "rbf_pot_rmse": rmse_rbf, "dummy_pot_rmse": rmse_dum,
        "rbf_sel_r2": sel_r2, "rbf_drug_prof_r": dp_r,
    })
df_moa = pd.DataFrame(moa_rows).sort_values("rbf_pot_r", ascending=False)
print("\n--- PRISM2 Predictability by MoA Family ---")
print(df_moa.round(3).to_string(index=False))

# 4c) Hematologic (Leukemia) vs. Solid-Tumor Cell Lines (NCI-60 57k, ALMANAC 101, and PRISM2 tissues)
panel_rows = []
for ds_lbl, Y_m, P_m, panels in [
    ("NCI60_57k_NystromRBF", Y_nci_pgi50.astype(np.float64), preds_nci["Nystrom-RBF KRR (m=2500)"], nci_panels),
    ("NCI60_57k_Ridge768", Y_nci_pgi50.astype(np.float64), preds_nci["Ridge (Full 768-d)"], nci_panels),
    ("ALMANAC_101_RBF", Y_alm_pot, preds_alm["RBF Kernel Ridge (768-d)"], alm_panels),
    ("PRISM2_1384_RBF", Y_p2_pot, preds_p2["RBF Kernel Ridge (768-d)"], p2_cell_tissues),
]:
    Y_sel_m = Y_m - Y_m.mean(axis=1, keepdims=True)
    P_sel_m = P_m - P_m.mean(axis=1, keepdims=True)
    col_r_f = pearson_cols(Y_m, P_m)
    col_r2_f = r2_cols(Y_m, P_m)
    col_r_s = pearson_cols(Y_sel_m, P_sel_m)
    col_r2_s = r2_cols(Y_sel_m, P_sel_m)
    # Broad Heme vs Solid summary for NCI-60 & ALMANAC
    if "PRISM2" not in ds_lbl:
        for grp_lbl, cond in [("HEMATOLOGIC (Leukemia)", lambda p: p == "Leukemia"),
                              ("SOLID (All Non-Leukemia)", lambda p: p != "Leukemia")]:
            ci = [i for i, p in enumerate(panels) if cond(p)]
            if ci:
                panel_rows.append({
                    "dataset": ds_lbl, "level": "broad", "panel": grp_lbl, "n_cells": len(ci),
                    "mean_response": float(Y_m[:, ci].mean()),
                    "full_cell_r": float(np.nanmean(col_r_f[ci])),
                    "full_cell_r2": float(np.nanmean(col_r2_f[ci])),
                    "sel_cell_r": float(np.nanmean(col_r_s[ci])),
                    "sel_cell_r2": float(np.nanmean(col_r2_s[ci])),
                })
    # Per-panel breakdown
    for p_name in sorted(set(panels)):
        ci = [i for i, p in enumerate(panels) if p == p_name]
        if len(ci) >= 2:
            panel_rows.append({
                "dataset": ds_lbl, "level": "panel", "panel": p_name, "n_cells": len(ci),
                "mean_response": float(Y_m[:, ci].mean()),
                "full_cell_r": float(np.nanmean(col_r_f[ci])),
                "full_cell_r2": float(np.nanmean(col_r2_f[ci])),
                "sel_cell_r": float(np.nanmean(col_r_s[ci])),
                "sel_cell_r2": float(np.nanmean(col_r2_s[ci])),
            })

df_panels = pd.DataFrame(panel_rows)
print("\n--- Hematologic vs Solid-Tumor Cell Line Breakdown (NCI-60 57k & ALMANAC) ---")
print(df_panels[df_panels["dataset"].isin(["NCI60_57k_NystromRBF", "ALMANAC_101_RBF"])].round(3).to_string(index=False))


# =============================================================================
# 5. SUITE B4: Clean Transfer to 101x60 NCI-ALMANAC (Strictly Purged!) + Synergy Residual
# =============================================================================
print("\n=== SUITE B4: Clean Strictly-Purged External Transfer -> 101x60 NCI-ALMANAC ===", flush=True)

# Build strict ALMANAC exclusion sets: uid, desalted_smiles, parent_inchikey, base_name!
alm_uid_set = set(alm_uids.tolist())
alm_des_set = {uid_des[u] for u in alm_uids if uid_des[u]}
alm_ik_set = {uid_ik[u] for u in alm_uids if uid_ik[u]}
alm_bname_set = {base_name(d) for d in alm_drugs_raw}


def purge_mask(uids, names=None):
    keep = np.ones(len(uids), dtype=bool)
    for i, u in enumerate(uids):
        if (u in alm_uid_set) or (uid_des[u] in alm_des_set) or (uid_ik[u] and uid_ik[u] in alm_ik_set):
            keep[i] = False
        elif names is not None and base_name(names[i]) in alm_bname_set:
            keep[i] = False
    return keep


k_p1 = purge_mask(p1_uids, p1_names)
k_p2 = purge_mask(p2_uids, p2_names)
k_nci = purge_mask(nci_uids, None)
print(f"  Strict purge kept: PRISM1 {k_p1.sum()}/{len(k_p1)} | PRISM2 {k_p2.sum()}/{len(k_p2)} | NCI-60 {k_nci.sum()}/{len(k_nci)}", flush=True)

# Fit strictly-disjoint external biological predictors on PRISM1, PRISM2, and 57k NCI-60!
# 1) PRISM1 RBF-KRR + LASSO
mu1, sd1 = X_p1[k_p1].mean(axis=0, keepdims=True), X_p1[k_p1].std(axis=0, keepdims=True) + 1e-6
Xz_p1_d = (X_p1[k_p1] - mu1) / sd1
Xz_alm_1 = (X_alm - mu1) / sd1
w_p1_las = ElasticNet(alpha=best_a_p1, l1_ratio=1.0, max_iter=3000).fit(Xz_p1_d, Y_p1_pot[k_p1].mean(axis=1)).coef_
Yhat_alm_p1, _ = fit_krr_closed(rbf_kernel(Xz_p1_d, Xz_p1_d, gamma=1.0 / 768.0), Y_p1_pot[k_p1],
                                rbf_kernel(Xz_alm_1, Xz_p1_d, gamma=1.0 / 768.0))

# 2) PRISM2 RBF-KRR + LASSO
mu2, sd2 = X_p2[k_p2].mean(axis=0, keepdims=True), X_p2[k_p2].std(axis=0, keepdims=True) + 1e-6
Xz_p2_d = (X_p2[k_p2] - mu2) / sd2
Xz_alm_2 = (X_alm - mu2) / sd2
w_p2_las = ElasticNet(alpha=best_a_p2, l1_ratio=1.0, max_iter=3000).fit(Xz_p2_d, Y_p2_pot[k_p2].mean(axis=1)).coef_
Yhat_alm_p2, _ = fit_krr_closed(rbf_kernel(Xz_p2_d, Xz_p2_d, gamma=1.0 / 768.0), Y_p2_pot[k_p2],
                                rbf_kernel(Xz_alm_2, Xz_p2_d, gamma=1.0 / 768.0))

# 3) Purged 57k NCI-60 GI50 -> Nystrom RBF-KRR predicted 60-cell GI50 for ALL 101 ALMANAC drugs!
X_nci_d = X_nci[k_nci]
Y_nci_d = Y_nci_pgi50[k_nci].astype(np.float64)
mu_n = X_nci_d.mean(axis=0, keepdims=True)
sd_n = X_nci_d.std(axis=0, keepdims=True) + 1e-6
Xz_alm_n = (X_alm - mu_n) / sd_n
rng_t = np.random.default_rng(42)
lm_i = rng_t.choice(len(X_nci_d), size=2500, replace=False)
Z_lm = ((X_nci_d[lm_i] - mu_n) / sd_n).astype(np.float64)
K_mm = rbf_kernel(Z_lm, Z_lm, gamma=1.0 / 768.0)
ev, ec = np.linalg.eigh(K_mm)
ev = np.maximum(ev, 1e-8)
inv_s = ec @ ((1.0 / np.sqrt(ev))[:, None] * ec.T)
mu_yn = Y_nci_d.mean(axis=0, keepdims=True)
PtP = np.zeros((2500, 2500))
PtY = np.zeros((2500, Y_nci_d.shape[1]))
for s in range(0, len(X_nci_d), 4096):
    e = min(s + 4096, len(X_nci_d))
    Xb = ((X_nci_d[s:e] - mu_n) / sd_n).astype(np.float64)
    Ph = rbf_kernel(Xb, Z_lm, gamma=1.0 / 768.0) @ inv_s
    PtP += Ph.T @ Ph
    PtY += Ph.T @ (Y_nci_d[s:e] - mu_yn)
W_ny_n = np.linalg.solve(PtP + 2.0 * np.eye(2500), PtY)
Yhat_alm_nci = mu_yn + (rbf_kernel(Xz_alm_n, Z_lm, gamma=1.0 / 768.0) @ inv_s) @ W_ny_n  # (101, 60)

# Evaluate ALL transfer models on the exact 5-Fold Drug CV of 101x60 NCI-ALMANAC!
alm_folds = np.array_split(np.random.default_rng(42).permutation(len(alm_drugs_raw)), 5)
b4_methods = [
    "0. DummyMean (Almanac)",
    "1. Ridge 768-d (Almanac only)",
    "2. Raw NNLS (Almanac only)",
    "3. RBF-KRR (Almanac only)",
    "4. PRISM1-LASSO-Weighted NNLS",
    "5. PRISM2-LASSO-Weighted NNLS",
    "6. Pred-PRISM1-Bio RBF-KRR",
    "7. Pred-PRISM2-AUC RBF-KRR",
    "8. Pred-NCI60-57k-GI50 Ridge",
    "9. Pred-NCI60-57k-GI50 RBF-KRR",
    "10. Pred-(NCI60+PRISM2) RBF-KRR",
]
PB4 = {m: np.zeros_like(Y_alm_pot) for m in b4_methods}
Yhat_combo = np.hstack([
    (Yhat_alm_nci - Yhat_alm_nci.mean(axis=0)) / (Yhat_alm_nci.std(axis=0) + 1e-6),
    (Yhat_alm_p2 - Yhat_alm_p2.mean(axis=0)) / (Yhat_alm_p2.std(axis=0) + 1e-6),
])

for te in alm_folds:
    tr = np.setdiff1d(np.arange(len(alm_drugs_raw)), te)
    mu = X_alm[tr].mean(axis=0, keepdims=True)
    sd = X_alm[tr].std(axis=0, keepdims=True) + 1e-6
    Xz_tr, Xz_te = (X_alm[tr] - mu) / sd, (X_alm[te] - mu) / sd
    Y_tr = Y_alm_pot[tr]

    PB4["0. DummyMean (Almanac)"][te] = Y_tr.mean(axis=0, keepdims=True)
    PB4["1. Ridge 768-d (Almanac only)"][te], _ = fit_ridge_closed(Xz_tr, Y_tr, Xz_te)
    PB4["2. Raw NNLS (Almanac only)"][te] = nnls_weights(X_alm[tr], X_alm[te], simplex=False) @ Y_tr
    PB4["3. RBF-KRR (Almanac only)"][te], _ = fit_krr_closed(
        rbf_kernel(Xz_tr, Xz_tr, gamma=1.0 / 768.0), Y_tr, rbf_kernel(Xz_te, Xz_tr, gamma=1.0 / 768.0)
    )
    PB4["4. PRISM1-LASSO-Weighted NNLS"][te] = nnls_weights(Xz_tr, Xz_te, feat_weights=w_p1_las, simplex=True) @ Y_tr
    PB4["5. PRISM2-LASSO-Weighted NNLS"][te] = nnls_weights(Xz_tr, Xz_te, feat_weights=w_p2_las, simplex=True) @ Y_tr

    for key, F_mat in [
        ("6. Pred-PRISM1-Bio RBF-KRR", Yhat_alm_p1),
        ("7. Pred-PRISM2-AUC RBF-KRR", Yhat_alm_p2),
        ("9. Pred-NCI60-57k-GI50 RBF-KRR", Yhat_alm_nci),
        ("10. Pred-(NCI60+PRISM2) RBF-KRR", Yhat_combo),
    ]:
        fm, fs = F_mat[tr].mean(axis=0, keepdims=True), F_mat[tr].std(axis=0, keepdims=True) + 1e-6
        Fz_tr, Fz_te = (F_mat[tr] - fm) / fs, (F_mat[te] - fm) / fs
        g_f = 1.0 / Fz_tr.shape[1]
        PB4[key][te], _ = fit_krr_closed(rbf_kernel(Fz_tr, Fz_tr, gamma=g_f), Y_tr, rbf_kernel(Fz_te, Fz_tr, gamma=g_f))

    fn_m, fn_s = Yhat_alm_nci[tr].mean(axis=0, keepdims=True), Yhat_alm_nci[tr].std(axis=0, keepdims=True) + 1e-6
    PB4["8. Pred-NCI60-57k-GI50 Ridge"][te], _ = fit_ridge_closed((Yhat_alm_nci[tr] - fn_m) / fn_s, Y_tr,
                                                                   (Yhat_alm_nci[te] - fn_m) / fn_s)

b4_rows = []
print(f"  {'Transfer Model (101 ALMANAC x 60 cells)':<34} | {'RMSE':>6} | {'Full R2':>7} | {'Cell r':>7} | {'Pot r':>6} | {'Sel R2':>7} | {'DrugProf r':>10}", flush=True)
for m in b4_methods:
    ev = eval_matrix_preds(Y_alm_pot, PB4[m], m)
    b4_rows.append(ev)
    print(f"  {m:<34} | {ev['full_rmse']:6.2f} | {ev['full_r2']:+7.3f} | {ev['full_mean_cell_r']:+7.3f} | "
          f"{ev['potency_r']:+6.3f} | {ev['sel_r2']:+7.3f} | {ev['drug_profile_mean_r']:+10.3f}", flush=True)

# 5b) Re-verify Clean MoLFormer Synergy Residual Wall (1-Drug-Unseen, 5-Fold Drug CV on ALMANAC!)
print("\n=== Re-verifying Clean MoLFormer Bliss Synergy Residual Wall (1-Drug-Unseen) ===", flush=True)
# Average Bliss residual per unordered (d1, d2) pair across cells -> clean drug-pair synergy matrix (101 x 101)
syn_sum = np.zeros((101, 101), dtype=np.float64)
syn_cnt = np.zeros((101, 101), dtype=np.float64)
for i1, i2, bl in zip(combo_d1, combo_d2, combo_bliss):
    syn_sum[i1, i2] += bl
    syn_cnt[i1, i2] += 1.0
    syn_sum[i2, i1] += bl
    syn_cnt[i2, i1] += 1.0
syn_mat = np.where(syn_cnt > 0, syn_sum / np.maximum(syn_cnt, 1.0), np.nan)
# 1-drug-unseen evaluation: for each test drug u and seen partner p (syn_cnt[u, p] > 0), predict syn_mat[u, p]
syn_y_true, syn_p_global, syn_p_partner, syn_p_mol_ridge, syn_p_nci_ridge = [], [], [], [], []
for te in alm_folds:
    tr = np.setdiff1d(np.arange(101), te)
    # Training pairs where BOTH drugs are in tr
    S_tr = syn_mat[np.ix_(tr, tr)]
    g_mean = float(np.nanmean(S_tr))
    partner_mean = np.nanmean(S_tr, axis=0)  # mean synergy of each seen partner p
    partner_mean = np.where(np.isnan(partner_mean), g_mean, partner_mean)

    # Fit Ridge from Clean MoLFormer (X_alm) & Pred-NCI60 (Yhat_alm_nci) to predict residual (S_tr[i, p] - partner_mean[p])
    mu_x, sd_x = X_alm[tr].mean(axis=0, keepdims=True), X_alm[tr].std(axis=0, keepdims=True) + 1e-6
    Xz_tr, Xz_te = (X_alm[tr] - mu_x) / sd_x, (X_alm[te] - mu_x) / sd_x
    mu_n2, sd_n2 = Yhat_alm_nci[tr].mean(axis=0, keepdims=True), Yhat_alm_nci[tr].std(axis=0, keepdims=True) + 1e-6
    Nz_tr, Nz_te = (Yhat_alm_nci[tr] - mu_n2) / sd_n2, (Yhat_alm_nci[te] - mu_n2) / sd_n2

    # Residual matrix (tr x tr), NaN filled with 0.0 (partner mean)
    R_tr = np.where(np.isnan(S_tr), 0.0, S_tr - partner_mean[None, :])
    P_mol_res, _ = fit_ridge_closed(Xz_tr, R_tr, Xz_te, alphas=(100.0, 500.0, 2000.0, 10000.0))
    P_nci_res, _ = fit_ridge_closed(Nz_tr, R_tr, Nz_te, alphas=(10.0, 50.0, 200.0, 1000.0))

    for ui_local, u in enumerate(te):
        for pi_local, p in enumerate(tr):
            val = syn_mat[u, p]
            if np.isfinite(val):
                syn_y_true.append(val)
                syn_p_global.append(g_mean)
                syn_p_partner.append(partner_mean[pi_local])
                syn_p_mol_ridge.append(partner_mean[pi_local] + P_mol_res[ui_local, pi_local])
                syn_p_nci_ridge.append(partner_mean[pi_local] + P_nci_res[ui_local, pi_local])

syn_y_true = np.array(syn_y_true)
syn_summary = []
for lbl, pred in [
    ("Global Mean", np.array(syn_p_global)),
    ("Seen Partner Mean Only", np.array(syn_p_partner)),
    ("Partner Mean + Clean MoLFormer Ridge", np.array(syn_p_mol_ridge)),
    ("Partner Mean + Pred-NCI60-57k Ridge", np.array(syn_p_nci_ridge)),
]:
    row = {"model": lbl, "n_pairs": len(syn_y_true), "rmse": safe_rmse(syn_y_true, pred),
           "r": safe_r(syn_y_true, pred), "r2": safe_r2(syn_y_true, pred)}
    syn_summary.append(row)
    print(f"  Synergy Residual (1-drug-unseen): {lbl:<36} | RMSE={row['rmse']:.3f} | r={row['r']:+.3f} | R2={row['r2']:+.3f}", flush=True)


# =============================================================================
# 6. Save ALL Clean Results to CSV/JSON
# =============================================================================
pd.concat([las_p2, las_p1, las_alm, pd.DataFrame(nci_las_rows)], ignore_index=True).to_csv(OUT / "b1_lasso_sweep.csv", index=False)
pd.concat([res_p2, res_p1, res_alm, pd.DataFrame(nci_res_rows)], ignore_index=True).to_csv(OUT / "b1_b2_model_shootout.csv", index=False)
pd.DataFrame(scale_rows).to_csv(OUT / "b1_nci60_scaling_curve.csv", index=False)
df_onc.to_csv(OUT / "b3_oncology_stratification.csv", index=False)
df_moa.to_csv(OUT / "b3_moa_stratification.csv", index=False)
df_panels.to_csv(OUT / "b3_tissue_hematologic_solid.csv", index=False)
pd.DataFrame(b4_rows).to_csv(OUT / "b4_almanac_transfer.csv", index=False)
pd.DataFrame(syn_summary).to_csv(OUT / "b4_synergy_residual_wall.csv", index=False)

print(f"\n=== ALL PART B AUDITS COMPLETE in {time.time()-t0:.1f}s -> {OUT} ===", flush=True)
