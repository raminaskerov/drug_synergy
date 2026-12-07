#!/usr/bin/env python3
"""
Clean Unified Drug Space Atlas (v2) on ALL 62,068 unique RDKit-valid, canonicalized,
safe-desalted, deterministic (seed=42) MoLFormer-XL drugs across:
  - NCI-ALMANAC (102)
  - DeepDDS / O'Neil (91)
  - GDSC (overlap via vis_cache)
  - PRISM2 Secondary (~1,447)
  - PRISM1 Primary (~4,506)
  - Full NCI-60 DTP GI50 (~58,000+)

Computes:
  1. Held-out Ridge R^2 from MoLFormer top-50 PCs for 8 structural vs 6 biological properties
  2. PCA intrinsic dimensionality (MoLFormer vs NCI-60 GI50 vs PRISM2 vs PRISM1)
  3. 12 Structural Macro-Clusters on all 62,068 clean drugs (testing if NCI-60 C7/C9 continents survive!)
  4. PRISM2 Chemical vs Biological Space (MoA 1-NN hits, Oncology vs Non-Oncology)
  5. Exact Activity-Cliff rates (cos >= 0.90 and >= 0.95) on PRISM2 & ALL high-coverage NCI-60
  6. Generates publication-grade figures (drug_space_atlas.png, chem_vs_bio_space.png)
     and updates DATA_DIR/visualizer/drug_space_explorer.html.
"""
import os
import gc
import json
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
import umap

t0 = time.time()
SYN = Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[2].parent))
ART_DIR = Path(__file__).resolve().parents[2]
OUT_JSON = SYN / "clean_drug_space_atlas_stats.json"


# ---------------------------------------------------------------------------
# 1. Load & Deduplicate Clean Master (62,068 unique embedded_smiles, RDKit-valid)
# ---------------------------------------------------------------------------
print("=== 1. Loading Clean Deterministic Desalted Master ===", flush=True)
z = np.load(SYN / "all_drugs_molformer_master.npz", allow_pickle=True)
assert bool(z["rdkit_canonicalized"]) and bool(z["safe_desalted"]), "Expected canonicalized + safe_desalted master!"

raw_smiles = np.array([str(s).strip() for s in z["smiles"]], dtype=object)
emb_smiles = np.array([str(s).strip() for s in z["embedded_smiles"]], dtype=object)
can_smiles = np.array([str(s).strip() for s in z["canonical_smiles"]], dtype=object)
des_smiles = np.array([str(s).strip() for s in z["desalted_smiles"]], dtype=object)
sources_arr = np.array([str(s) for s in z["sources"]], dtype=object)
embs_all = z["embeddings"].astype(np.float32)

# Load catalog CSV + visualizer metadata for names/MOA/GDSC tags
cat_csv = pd.read_csv(SYN / "kaggle_jobs/molformer_embed/all_pharma_smiles_catalog.csv")
raw_to_ref = dict(zip(cat_csv["smiles"].astype(str).str.strip(), cat_csv["ref_id"].astype(str)))

zv = np.load(SYN / "visualizer/cache/all_drugs_molformer.npz", allow_pickle=True)
vis_by_raw = {}
for s, nm, moa, ia, ip, ig in zip(
    zv["smiles"], zv["names"], zv["moa"], zv["in_almanac"], zv["in_prism"], zv["in_gdsc"]
):
    vis_by_raw[str(s).strip()] = (str(nm), str(moa), bool(ia), bool(ip), bool(ig))

# Build deduplicated table keyed by embedded_smiles (RDKit-valid only!)
valid_mask = np.array([len(c) > 0 for c in can_smiles], dtype=bool)
print(f"Total rows: {len(raw_smiles):,} | RDKit-valid: {valid_mask.sum():,} | Invalid skipped: {(~valid_mask).sum():,}", flush=True)

# Merge sources & metadata across all raw aliases mapping to the same embedded_smiles
records = {}
raw_to_emb = {}
for i in np.where(valid_mask)[0]:
    rs = raw_smiles[i]
    es = emb_smiles[i]
    raw_to_emb[rs] = es
    srcs = set(sources_arr[i].split("|")) if sources_arr[i] else set()
    vinfo = vis_by_raw.get(rs)
    if es not in records:
        records[es] = {
            "embedded_smiles": es,
            "desalted_smiles": des_smiles[i],
            "emb_idx": i,
            "sources": set(srcs),
            "ref_ids": [raw_to_ref.get(rs, "")],
            "vis_name": vinfo[0] if vinfo else "",
            "vis_moa": vinfo[1] if vinfo else "",
            "in_almanac_vis": vinfo[2] if vinfo else False,
            "in_prism_vis": vinfo[3] if vinfo else False,
            "in_gdsc_vis": vinfo[4] if vinfo else False,
        }
    else:
        rec = records[es]
        rec["sources"].update(srcs)
        ref = raw_to_ref.get(rs, "")
        if ref:
            rec["ref_ids"].append(ref)
        if vinfo:
            if not rec["vis_name"]:
                rec["vis_name"] = vinfo[0]
            if not rec["vis_moa"]:
                rec["vis_moa"] = vinfo[1]
            rec["in_almanac_vis"] |= vinfo[2]
            rec["in_prism_vis"] |= vinfo[3]
            rec["in_gdsc_vis"] |= vinfo[4]

uniq_es = sorted(records.keys())
es_to_uid = {es: idx for idx, es in enumerate(uniq_es)}
N = len(uniq_es)
X = np.stack([embs_all[records[es]["emb_idx"]] for es in uniq_es], axis=0).astype(np.float32)
X_norm = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
del embs_all, z
gc.collect()
print(f"Deduplicated unique RDKit-valid compounds: N = {N:,} (X shape={X.shape}) [{time.time()-t0:.1f}s]", flush=True)


# ---------------------------------------------------------------------------
# 2. Fast Structural Descriptors directly from canonical `embedded_smiles`
# ---------------------------------------------------------------------------
print("=== 2. Parsing Structural Descriptors from Canonical SMILES ===", flush=True)
METAL_RE = re.compile(r"\[(Pt|Pd|Au|Ag|Fe|Cu|Zn|Mn|Co|Ni|Cr|V|Ti|Ru|Rh|Ir|Os|As|Sb|Bi|Hg|Cd|Pb|Sn|Ga|In|Ge|Se|Te|Mo|W|Re|Mg|Ca|Al|Li|Na|K)[^\]]*\]")
AROM_ATOM_RE = re.compile(r"(?<![A-Z])[cnosp]|\[[cnosp][^\]]*\]")
HEAVY_RE = re.compile(r"Cl|Br|Si|Se|As|Pt|Pd|Au|Ag|Fe|Cu|Zn|Hg|Bi|Sn|Sb|In|Ga|Ru|Rh|Mg|Ca|Na|Al|Li|B|C|N|O|F|P|S|I|K|c|n|o|s|p")
HETERO_RE = re.compile(r"Cl|Br|Si|Se|As|Pt|Pd|Au|Ag|Fe|Cu|Zn|Hg|Bi|Sn|Sb|In|Ga|Ru|Rh|N|O|F|P|S|I|n|o|s|p")
HAL_RE = re.compile(r"Cl|Br|F|I")
RING_DIGIT_RE = re.compile(r"%\d\d|\d")

heavy_atoms = np.zeros(N, dtype=np.float32)
arom_frac = np.zeros(N, dtype=np.float32)
hetero_frac = np.zeros(N, dtype=np.float32)
ring_count = np.zeros(N, dtype=np.float32)
hal_count = np.zeros(N, dtype=np.float32)
stereo_count = np.zeros(N, dtype=np.float32)
dbl_count = np.zeros(N, dtype=np.float32)
branch_count = np.zeros(N, dtype=np.float32)
has_metal = np.zeros(N, dtype=np.float32)
has_ps = np.zeros(N, dtype=np.float32)

for idx, s in enumerate(uniq_es):
    # strip charges/H inside brackets carefully for simple heavy atom counts
    s_no_stereo = s.replace("@@", "@")
    ha = max(len(HEAVY_RE.findall(s)), 1)
    ar = len(AROM_ATOM_RE.findall(s))
    het = len(HETERO_RE.findall(s))
    hal = len(HAL_RE.findall(s))
    # ring closures: each ring adds 2 digits (rough exact proxy for SSSR count)
    # ignore digits inside brackets (like [13C], [Fe+2], [O-2], [NH3+])
    s_nobrk = re.sub(r"\[[^\]]*\]", "X", s)
    rings = len(RING_DIGIT_RE.findall(s_nobrk)) / 2.0
    heavy_atoms[idx] = ha
    arom_frac[idx] = min(ar / ha, 1.0)
    hetero_frac[idx] = min(het / ha, 1.0)
    ring_count[idx] = rings
    hal_count[idx] = hal
    stereo_count[idx] = s_no_stereo.count("@")
    dbl_count[idx] = s.count("=")
    branch_count[idx] = s.count("(")
    has_metal[idx] = 1.0 if METAL_RE.search(s) else 0.0
    has_ps[idx] = 1.0 if ("S" in s or "s" in s or "P" in s or "p" in s) else 0.0

log_heavy = np.log1p(heavy_atoms)


# ---------------------------------------------------------------------------
# 3. Join Real Biological Response Tables (Full NCI-60 GI50, PRISM2, PRISM1)
# ---------------------------------------------------------------------------
print("=== 3. Joining NCI-60 GI50, PRISM2, PRISM1, and Metadata ===", flush=True)

# 3a) NCI-60 GI50 (ALL ~59k compounds!)
nsc_smi_df = pd.read_csv(SYN / "nci60_dtp/full_dtp/nsc_smiles.csv").dropna(subset=["NSC", "SMILES"])
nsc_smi_df["NSC"] = nsc_smi_df["NSC"].astype(int)
nsc_smi_df["raw_smi"] = nsc_smi_df["SMILES"].astype(str).str.strip()
nsc_smi_df["uid"] = nsc_smi_df["raw_smi"].map(lambda s: es_to_uid.get(raw_to_emb.get(s, ""), -1))
nsc_to_uid = dict(zip(nsc_smi_df.loc[nsc_smi_df["uid"] >= 0, "NSC"], nsc_smi_df.loc[nsc_smi_df["uid"] >= 0, "uid"]))

nsc_names_df = pd.read_csv(SYN / "nci60_dtp/full_dtp/nsc_chemical_names.csv", usecols=[0, 1], names=["NSC", "NAME"], header=0, low_memory=False, encoding="latin1")
nsc_names_df["NSC"] = pd.to_numeric(nsc_names_df["NSC"], errors="coerce")
nsc_names_df = nsc_names_df.dropna(subset=["NSC", "NAME"])
nsc_names_df["NSC"] = nsc_names_df["NSC"].astype(int)
nsc_to_name = dict(zip(nsc_names_df["NSC"], nsc_names_df["NAME"].astype(str)))
uid_to_nci_name = {}
for nsc, uid in nsc_to_uid.items():
    if uid not in uid_to_nci_name:
        uid_to_nci_name[uid] = nsc_to_name.get(nsc, f"NSC-{nsc}")

gi = pd.read_csv(SYN / "nci60_dtp/full_dtp/GI50.csv", usecols=["NSC", "CONCENTRATION_UNIT", "CELL_NAME", "AVERAGE"])
gi = gi[gi["CONCENTRATION_UNIT"] == "M"].copy()
gi["uid"] = gi["NSC"].map(nsc_to_uid)
gi = gi[gi["uid"].notna()].copy()
gi["uid"] = gi["uid"].astype(int)
# Per (uid, CELL_NAME) mean GI50 (AVERAGE is log10(M), e.g., -7.0 = 100 nM; pGI50 = -AVERAGE is potency!)
gi_cell = gi.groupby(["uid", "CELL_NAME"])["AVERAGE"].mean().unstack()
# Keep the top 60 standard NCI-60 cell lines by coverage
top60_cells = gi_cell.notna().sum(axis=0).sort_values(ascending=False).head(60).index.tolist()
gi_mat = gi_cell[top60_cells]
nci_cov = gi_mat.notna().sum(axis=1)
nci_med_gi50 = np.full(N, np.nan, dtype=np.float32)  # log10(M) (more negative = more potent)
nci_pgi50 = np.full(N, np.nan, dtype=np.float32)     # -log10(M) (higher = more potent)
nci_sel = np.full(N, np.nan, dtype=np.float32)       # std across cells
nci_ncells = np.zeros(N, dtype=np.int32)

# Use drugs with >= 40/60 cells for clean NCI-60 biology!
gi_hi = gi_mat[nci_cov >= 40].copy()
for uid, row in zip(gi_hi.index.to_numpy(), gi_hi.to_numpy(dtype=np.float32)):
    vals = row[np.isfinite(row)]
    nci_med_gi50[uid] = np.median(vals)
    nci_pgi50[uid] = -np.median(vals)
    nci_sel[uid] = np.std(vals)
    nci_ncells[uid] = len(vals)

print(f"NCI-60 GI50 matched: total={len(gi_mat):,}, high-coverage (>=40/60 cells)={len(gi_hi):,} [{time.time()-t0:.1f}s]", flush=True)
del gi, gi_cell
gc.collect()

# 3b) PRISM2 Secondary (AUC matrix + MoA + Target + Oncology flag!)
p2_curve = pd.read_csv(
    SYN / "prism/secondary-screen-dose-response-curve-parameters.csv",
    usecols=["broad_id", "ccle_name", "auc", "name", "moa", "target", "disease.area", "smiles", "passed_str_profiling"],
    low_memory=False,
)
p2_curve = p2_curve[p2_curve["passed_str_profiling"] == True].copy()
p2_curve["raw_smi"] = p2_curve["smiles"].fillna("").map(lambda s: str(s).split(",")[0].strip())
p2_curve["uid"] = p2_curve["raw_smi"].map(lambda s: es_to_uid.get(raw_to_emb.get(s, ""), -1))
p2_curve = p2_curve[p2_curve["uid"] >= 0].copy()
p2_curve["auc"] = pd.to_numeric(p2_curve["auc"], errors="coerce").clip(0.0, 2.0)

# Extract per-uid PRISM2 metadata
p2_meta = p2_curve.groupby("uid").agg({
    "name": "first",
    "moa": "first",
    "target": "first",
    "disease.area": "first",
}).reset_index()

p2_piv = p2_curve.groupby(["uid", "ccle_name"])["auc"].mean().unstack()
# Keep cells with >= 70% drug coverage and drugs with >= 70% cell coverage
good_p2_cells = p2_piv.notna().mean(axis=0) >= 0.70
p2_piv = p2_piv.loc[:, good_p2_cells]
good_p2_drugs = p2_piv.notna().mean(axis=1) >= 0.70
p2_piv = p2_piv.loc[good_p2_drugs].copy()

p2_pot = np.full(N, np.nan, dtype=np.float32)  # 1 - median(AUC), higher = more potent
p2_sel = np.full(N, np.nan, dtype=np.float32)  # std(AUC) across cells
for uid, row in zip(p2_piv.index.to_numpy(), p2_piv.to_numpy(dtype=np.float32)):
    vals = row[np.isfinite(row)]
    p2_pot[uid] = 1.0 - np.median(vals)
    p2_sel[uid] = np.std(vals)

print(f"PRISM2 AUC matrix: {p2_piv.shape[0]:,} drugs x {p2_piv.shape[1]:,} cells [{time.time()-t0:.1f}s]", flush=True)
del p2_curve
gc.collect()

# 3c) PRISM1 Primary (4,500 drugs x 578 cells LFC + MoA + Oncology flag!)
p1_info = pd.read_csv(SYN / "prism/primary-screen-replicate-collapsed-treatment-info.csv", low_memory=False)
p1_info["raw_smi"] = p1_info["smiles"].fillna("").map(lambda s: str(s).split(",")[0].strip())
p1_info["uid"] = p1_info["raw_smi"].map(lambda s: es_to_uid.get(raw_to_emb.get(s, ""), -1))
p1_info_valid = p1_info[p1_info["uid"] >= 0].copy()
col_to_uid = dict(zip(p1_info_valid["column_name"], p1_info_valid["uid"]))

p1_lfc = pd.read_csv(SYN / "prism/primary-screen-replicate-collapsed-logfold-change.csv", index_col=0)
keep_cols = [c for c in p1_lfc.columns if c in col_to_uid]
p1_lfc = p1_lfc[keep_cols]
# Average columns belonging to same uid -> drugs x cells
p1_lfc_T = p1_lfc.T
p1_lfc_T["uid"] = [col_to_uid[c] for c in p1_lfc_T.index]
p1_mat = p1_lfc_T.groupby("uid").mean()
p1_pot = np.full(N, np.nan, dtype=np.float32)  # -median(LFC), higher = more potent
p1_sel = np.full(N, np.nan, dtype=np.float32)  # std(LFC) across cells
for uid, row in zip(p1_mat.index.to_numpy(), p1_mat.to_numpy(dtype=np.float32)):
    vals = row[np.isfinite(row)]
    if len(vals) >= 200:
        p1_pot[uid] = -np.median(vals)
        p1_sel[uid] = np.std(vals)
print(f"PRISM1 LFC matrix: {p1_mat.shape[0]:,} drugs x {p1_mat.shape[1]:,} cells [{time.time()-t0:.1f}s]", flush=True)
del p1_lfc, p1_lfc_T
gc.collect()

# Build unified per-uid Name, MOA, Disease Area, Oncology flag, Primary Dataset Label
uid_name = [""] * N
uid_moa = [""] * N
uid_disease = [""] * N
uid_is_oncology = np.zeros(N, dtype=bool)
uid_dataset = ["NCI-60"] * N

p1_meta = p1_info_valid.groupby("uid").agg({"name": "first", "moa": "first", "disease.area": "first"})
for uid, r in p1_meta.iterrows():
    uid_name[uid] = str(r["name"]) if pd.notna(r["name"]) else ""
    uid_moa[uid] = str(r["moa"]) if pd.notna(r["moa"]) else ""
    uid_disease[uid] = str(r["disease.area"]) if pd.notna(r["disease.area"]) else ""

for _, r in p2_meta.iterrows():
    uid = int(r["uid"])
    if pd.notna(r["name"]):
        uid_name[uid] = str(r["name"])
    if pd.notna(r["moa"]):
        uid_moa[uid] = str(r["moa"])
    if pd.notna(r["disease.area"]):
        uid_disease[uid] = str(r["disease.area"])

for uid, es in enumerate(uniq_es):
    rec = records[es]
    srcs = rec["sources"]
    if not uid_name[uid]:
        uid_name[uid] = rec["vis_name"] or uid_to_nci_name.get(uid, rec["ref_ids"][0] if rec["ref_ids"] else f"drug_{uid}")
    if not uid_moa[uid]:
        uid_moa[uid] = rec["vis_moa"]
    # Priority dataset label (matching old atlas hierarchy + DeepDDS)
    if "almanac_ddprism" in srcs or rec["in_almanac_vis"]:
        uid_dataset[uid] = "NCI-ALMANAC"
    elif "deepdds_oneil" in srcs:
        uid_dataset[uid] = "DeepDDS/O'Neil"
    elif rec["in_gdsc_vis"]:
        uid_dataset[uid] = "GDSC"
    elif "prism_secondary" in srcs or uid in p2_piv.index:
        uid_dataset[uid] = "PRISM2"
    elif "prism_primary" in srcs or rec["in_prism_vis"]:
        uid_dataset[uid] = "PRISM1-only"
    else:
        uid_dataset[uid] = "NCI-60"

    da_low = uid_disease[uid].lower()
    if any(k in da_low for k in ["oncology", "hematologic malignancy", "cancer", "leukemia", "lymphoma", "myeloma"]) or uid_dataset[uid] in ("NCI-ALMANAC", "DeepDDS/O'Neil", "GDSC"):
        uid_is_oncology[uid] = True

ds_counts = pd.Series(uid_dataset).value_counts().to_dict()
print("Primary dataset counts:", ds_counts, flush=True)


# ---------------------------------------------------------------------------
# 4. PCA Intrinsic Dimensionality + Linear R^2 (Structural vs Biological)
# ---------------------------------------------------------------------------
print("=== 4. PCA Intrinsic Dimensionality & Linear Probe R^2 ===", flush=True)
pca_mol = PCA(n_components=min(200, X.shape[1]), random_state=42)
X_pca200 = pca_mol.fit_transform(X)
X_pca50 = X_pca200[:, :50].astype(np.float32)
cumvar_mol = np.cumsum(pca_mol.explained_variance_ratio_)

def pcs_for_var(cumvar, thresh):
    idx = np.searchsorted(cumvar, thresh)
    return int(idx + 1) if idx < len(cumvar) else f">{len(cumvar)}"

# Biological PCA spectra (mean-imputed within each cell column)
def bio_pca_spectrum(df_mat, max_k=200):
    M = df_mat.to_numpy(dtype=np.float32, copy=True)
    col_means = np.nanmean(M, axis=0)
    inds = np.where(np.isnan(M))
    M[inds] = np.take(col_means, inds[1])
    M = M - M.mean(axis=0, keepdims=True)
    k = min(max_k, M.shape[0] - 1, M.shape[1])
    p = PCA(n_components=k, random_state=42).fit(M)
    cv = np.cumsum(p.explained_variance_ratio_)
    return {t: pcs_for_var(cv, t) for t in [0.50, 0.80, 0.90, 0.95]}, M

nci_bio_pcs, gi_hi_imp = bio_pca_spectrum(gi_hi, max_k=60)
p2_bio_pcs, p2_imp = bio_pca_spectrum(p2_piv, max_k=200)
p1_bio_pcs, _ = bio_pca_spectrum(p1_mat.dropna(thresh=400), max_k=200)
mol_pcs = {t: pcs_for_var(cumvar_mol, t) for t in [0.50, 0.80, 0.90, 0.95]}
print("PCs for variance thresholds:")
print("  MoLFormer 768-d:", mol_pcs)
print("  NCI-60 GI50 (60 cells):", nci_bio_pcs)
print("  PRISM2 AUC (~480 cells):", p2_bio_pcs)
print("  PRISM1 LFC (578 cells):", p1_bio_pcs, flush=True)

# Held-out 5-fold RidgeCV R^2 from Top-50 MoLFormer PCs (exact match to legacy table!)
def cv_ridge_r2(X_in, y_in, mask=None):
    if mask is not None:
        X_in = X_in[mask]
        y_in = y_in[mask]
    ok = np.isfinite(y_in)
    X_in, y_in = X_in[ok], y_in[ok]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    preds = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 13)), X_in, y_in, cv=kf)
    ss_res = np.sum((y_in - preds) ** 2)
    ss_tot = np.sum((y_in - y_in.mean()) ** 2)
    r2 = float(1.0 - ss_res / max(ss_tot, 1e-12))
    r = float(np.corrcoef(y_in, preds)[0, 1])
    return {"n": int(len(y_in)), "r2": round(r2, 4), "r": round(r, 4)}

# Also compare 50-PC vs full 768-d RidgeCV on biology!
probe_results = {}
struct_targets = [
    ("Aromatic atom fraction", arom_frac),
    ("Heteroatom fraction", hetero_frac),
    ("Branching", branch_count),
    ("Molecular size (log heavy atoms)", log_heavy),
    ("Ring count", ring_count),
    ("Double bonds", dbl_count),
    ("Halogen count", hal_count),
    ("Stereocenters (@)", stereo_count),
]
for label, arr in struct_targets:
    probe_results[label] = cv_ridge_r2(X_pca50, arr)

bio_targets = [
    ("NCI-60 median pGI50 (potency, >=40 cells)", nci_pgi50),
    ("NCI-60 cell selectivity (std GI50)", nci_sel),
    ("PRISM2 potency (1 - med AUC)", p2_pot),
    ("PRISM2 cell selectivity (std AUC)", p2_sel),
    ("PRISM1 potency (-med LFC)", p1_pot),
    ("PRISM1 cell selectivity (std LFC)", p1_sel),
]
for label, arr in bio_targets:
    res50 = cv_ridge_r2(X_pca50, arr)
    res768 = cv_ridge_r2(X, arr)
    probe_results[label] = {**res50, "r2_full768": res768["r2"], "r_full768": res768["r"]}

# Oncology vs Non-Oncology breakdown in PRISM2 & PRISM1!
p2_onc_mask = np.isfinite(p2_pot) & uid_is_oncology
p2_non_mask = np.isfinite(p2_pot) & (~uid_is_oncology)
p1_onc_mask = np.isfinite(p1_pot) & uid_is_oncology
p1_non_mask = np.isfinite(p1_pot) & (~uid_is_oncology)
onc_strat = {
    "PRISM2_oncology_potency_768": cv_ridge_r2(X, p2_pot, p2_onc_mask),
    "PRISM2_non_oncology_potency_768": cv_ridge_r2(X, p2_pot, p2_non_mask),
    "PRISM2_oncology_sel_768": cv_ridge_r2(X, p2_sel, p2_onc_mask),
    "PRISM2_non_oncology_sel_768": cv_ridge_r2(X, p2_sel, p2_non_mask),
    "PRISM1_oncology_potency_768": cv_ridge_r2(X, p1_pot, p1_onc_mask),
    "PRISM1_non_oncology_potency_768": cv_ridge_r2(X, p1_pot, p1_non_mask),
    "PRISM2_onc_mean_pot": round(float(np.nanmean(p2_pot[p2_onc_mask])), 4),
    "PRISM2_non_mean_pot": round(float(np.nanmean(p2_pot[p2_non_mask])), 4),
    "PRISM2_onc_mean_sel": round(float(np.nanmean(p2_sel[p2_onc_mask])), 4),
    "PRISM2_non_mean_sel": round(float(np.nanmean(p2_sel[p2_non_mask])), 4),
}
print("\nLinear Probe R^2 (50 PCs / Full 768-d):")
for k, v in probe_results.items():
    print(f"  {k:44s}: {v}")
print("Oncology vs Non-Oncology:", onc_strat, flush=True)


# ---------------------------------------------------------------------------
# 5. 12 Structural Macro-Clusters on ALL 62,068 Clean Drugs
# ---------------------------------------------------------------------------
print("\n=== 5. Clustering All 62,068 Clean Drugs into 12 Macro-Clusters ===", flush=True)
X50_norm = X_pca50 / (np.linalg.norm(X_pca50, axis=1, keepdims=True) + 1e-12)
km = MiniBatchKMeans(n_clusters=12, random_state=42, batch_size=4096, n_init=10)
clusters = km.fit_predict(X50_norm)

ds_arr = np.array(uid_dataset)
is_curated = ds_arr != "NCI-60"
cluster_rows = []
for c in range(12):
    m = clusters == c
    n_c = int(m.sum())
    n_alm = int((m & (ds_arr == "NCI-ALMANAC")).sum())
    n_dd = int((m & (ds_arr == "DeepDDS/O'Neil")).sum())
    n_gdsc = int((m & (ds_arr == "GDSC")).sum())
    n_p2 = int((m & (ds_arr == "PRISM2")).sum())
    n_p1 = int((m & (ds_arr == "PRISM1-only")).sum())
    n_cur = int((m & is_curated).sum())
    # Top MOAs in this cluster
    moas_c = [uid_moa[i] for i in np.where(m)[0] if uid_moa[i] and uid_moa[i] != "nan"]
    top_moas = pd.Series(moas_c).value_counts().head(3).to_dict() if moas_c else {}
    # Iconic examples (prefer Almanac/GDSC/PRISM2)
    ex_idxs = [i for i in np.where(m & (ds_arr == "NCI-ALMANAC"))[0]][:4]
    if len(ex_idxs) < 4:
        ex_idxs += [i for i in np.where(m & (ds_arr == "GDSC"))[0]][:4 - len(ex_idxs)]
    if len(ex_idxs) < 4:
        ex_idxs += [i for i in np.where(m & (ds_arr == "PRISM2"))[0]][:4 - len(ex_idxs)]
    ex_names = [uid_name[i] for i in ex_idxs]
    cluster_rows.append({
        "cluster": c,
        "size": n_c,
        "pct_curated": round(100.0 * n_cur / n_c, 2),
        "n_curated": n_cur,
        "n_almanac": n_alm,
        "n_deepdds": n_dd,
        "n_gdsc": n_gdsc,
        "n_prism2": n_p2,
        "n_prism1": n_p1,
        "med_heavy": round(float(np.median(heavy_atoms[m])), 1),
        "med_arom": round(100.0 * float(np.median(arom_frac[m])), 1),
        "med_hetero": round(100.0 * float(np.median(hetero_frac[m])), 1),
        "med_rings": round(float(np.median(ring_count[m])), 1),
        "mean_hal": round(float(np.mean(hal_count[m])), 2),
        "med_stereo": round(float(np.median(stereo_count[m])), 1),
        "pct_metal": round(100.0 * float(np.mean(has_metal[m])), 1),
        "pct_ps": round(100.0 * float(np.mean(has_ps[m])), 1),
        "med_nci_pgi50": round(float(np.nanmedian(nci_pgi50[m])), 2) if np.isfinite(nci_pgi50[m]).any() else None,
        "med_nci_sel": round(float(np.nanmedian(nci_sel[m])), 2) if np.isfinite(nci_sel[m]).any() else None,
        "top_moas": top_moas,
        "examples": ex_names,
    })

cluster_rows.sort(key=lambda r: -r["pct_curated"])
print("\n12 Clean Structural Macro-Clusters (sorted by % curated):")
for r in cluster_rows:
    print(
        f"  C{r['cluster']:02d} | n={r['size']:5,d} | cur={r['pct_curated']:5.1f}% "
        f"(Alm={r['n_almanac']:2d},GDSC={r['n_gdsc']:3d},P2={r['n_prism2']:3d},P1={r['n_prism1']:3d}) "
        f"| ha={r['med_heavy']:4.0f} arom={r['med_arom']:4.0f}% het={r['med_hetero']:4.0f}% ring={r['med_rings']:3.1f} st={r['med_stereo']:3.1f} met={r['pct_metal']:4.1f}% "
        f"| ex={r['examples'][:3]}"
    )


# ---------------------------------------------------------------------------
# 6. Chemical vs Biological Space (PRISM2) + Exact Activity Cliffs (PRISM2 & Full NCI-60)
# ---------------------------------------------------------------------------
print("\n=== 6. PRISM2 Chemical vs Biological Geometry & Activity Cliffs ===", flush=True)
p2_uids = p2_piv.index.to_numpy()
n_p2 = len(p2_uids)
X_p2 = X_norm[p2_uids]
# Chemical cosine similarity matrix (n_p2 x n_p2)
C_chem_p2 = X_p2 @ X_p2.T
np.fill_diagonal(C_chem_p2, -2.0)

# Biological Pearson correlation across PRISM2 cells (using mean-imputed p2_imp, z-scored per drug)
B_p2 = p2_imp.copy()
B_p2 = B_p2 - B_p2.mean(axis=1, keepdims=True)
B_p2 = B_p2 / (np.linalg.norm(B_p2, axis=1, keepdims=True) + 1e-12)
C_bio_p2 = B_p2 @ B_p2.T
np.fill_diagonal(C_bio_p2, -2.0)
p2_med_auc_vec = np.nanmedian(p2_piv.to_numpy(dtype=np.float32), axis=1)

# Random pair baseline (upper triangle)
iu = np.triu_indices(n_p2, k=1)
rand_chem_cos = float(np.mean(C_chem_p2[iu]))
rand_bio_r = float(np.mean(C_bio_p2[iu]))

# MoA family Chem vs Bio 1-NN hit rates
p2_moas = [uid_moa[u].lower() for u in p2_uids]
MOA_FAMILIES = [
    ("Tubulin polymerization inhibitor", ["tubulin"]),
    ("mTOR inhibitor", ["mtor"]),
    ("Topoisomerase inhibitor", ["topoisomerase"]),
    ("PARP inhibitor", ["parp"]),
    ("EGFR inhibitor", ["egfr"]),
    ("MEK inhibitor", ["mek"]),
    ("HDAC inhibitor", ["hdac"]),
    ("CDK inhibitor", ["cdk"]),
    ("PI3K inhibitor", ["pi3k"]),
    ("Aurora kinase inhibitor", ["aurora"]),
    ("HSP inhibitor", ["hsp"]),
    ("Glucocorticoid agonist", ["glucocorticoid receptor agonist"]),
    ("Adrenergic agonist", ["adrenergic receptor agonist"]),
    ("Dopamine antagonist", ["dopamine receptor antagonist"]),
]

chem_nn = np.argmax(C_chem_p2, axis=1)
bio_nn = np.argmax(C_bio_p2, axis=1)
moa_table = []
for label, kws in MOA_FAMILIES:
    idxs = [i for i, m in enumerate(p2_moas) if any(k in m for k in kws)]
    if len(idxs) < 5:
        continue
    idx_set = set(idxs)
    sub_iu = [(a, b) for i_a, a in enumerate(idxs) for b in idxs[i_a + 1:]]
    cc = float(np.mean([C_chem_p2[a, b] for a, b in sub_iu]))
    br = float(np.mean([C_bio_p2[a, b] for a, b in sub_iu]))
    c_hit = float(np.mean([chem_nn[i] in idx_set for i in idxs])) * 100.0
    b_hit = float(np.mean([bio_nn[i] in idx_set for i in idxs])) * 100.0
    moa_table.append({
        "moa": label, "n": len(idxs),
        "chem_cos": round(cc, 3), "chem_1nn_pct": round(c_hit, 1),
        "bio_r": round(br, 3), "bio_1nn_pct": round(b_hit, 1),
    })

print(f"PRISM2 random pair baseline: chem_cos={rand_chem_cos:.3f}, bio_r={rand_bio_r:.3f}")
for row in moa_table:
    print(f"  {row['moa']:34s} (n={row['n']:2d}) | Chem cos={row['chem_cos']:.3f} 1-NN={row['chem_1nn_pct']:5.1f}% | Bio r={row['bio_r']:.3f} 1-NN={row['bio_1nn_pct']:5.1f}%")

# Exact PRISM2 Activity Cliffs
p2_cliffs = {}
for thr in [0.85, 0.90, 0.95]:
    m = C_chem_p2[iu] >= thr
    n_pairs = int(m.sum())
    if n_pairs > 0:
        brs = C_bio_p2[iu][m]
        d_auc = np.abs(p2_med_auc_vec[iu[0][m]] - p2_med_auc_vec[iu[1][m]])
        p2_cliffs[f"cos>={thr:.2f}"] = {
            "n_pairs": n_pairs,
            "pct_bio_r_lt_0.15": round(100.0 * float(np.mean(brs < 0.15)), 1),
            "pct_dAUC_gt_0.20": round(100.0 * float(np.mean(d_auc > 0.20)), 1),
            "med_bio_r": round(float(np.median(brs)), 3),
            "med_dAUC": round(float(np.median(d_auc)), 3),
        }
print("PRISM2 Clean Activity Cliffs:", p2_cliffs, flush=True)

# Exact NCI-60 Activity Cliffs across ALL high-coverage NCI-60 drugs (chunked matmul -> zero OOM!)
nci_uids = gi_hi.index.to_numpy()
n_nci = len(nci_uids)
X_nci = X_norm[nci_uids]
nci_med_vec = nci_med_gi50[nci_uids]
# Also z-scored NCI-60 profile for cell-selectivity cliff check
B_nci = gi_hi_imp.copy()
b_std = B_nci.std(axis=1, keepdims=True)
B_nci_active = (b_std[:, 0] > 0.15)  # non-flat drugs
B_nci_n = (B_nci - B_nci.mean(axis=1, keepdims=True)) / (np.linalg.norm(B_nci - B_nci.mean(axis=1, keepdims=True), axis=1, keepdims=True) + 1e-12)

print(f"Scanning exact all-pairs NCI-60 cliffs across ALL {n_nci:,} high-coverage drugs (chunked)...", flush=True)
t_cl = time.time()
c90_dgi = []
c95_dgi = []
c90_sel_r = []
c95_sel_r = []
CHUNK = 1024
for i0 in range(0, n_nci, CHUNK):
    i1 = min(i0 + CHUNK, n_nci)
    S = X_nci[i0:i1] @ X_nci[i0:].T  # (chunk, n_nci - i0)
    # Zero out lower triangle + diagonal within the block
    rows_blk, cols_blk = np.where(S >= 0.90)
    # Filter to strictly upper triangle: global_col > global_row
    g_r = i0 + rows_blk
    g_c = i0 + cols_blk
    keep = g_c > g_r
    if not np.any(keep):
        continue
    g_r, g_c = g_r[keep], g_c[keep]
    s_vals = S[rows_blk[keep], cols_blk[keep]]
    dgi = np.abs(nci_med_vec[g_r] - nci_med_vec[g_c])
    c90_dgi.append(dgi)
    both_act = B_nci_active[g_r] & B_nci_active[g_c]
    if np.any(both_act):
        rr = np.sum(B_nci_n[g_r[both_act]] * B_nci_n[g_c[both_act]], axis=1)
        c90_sel_r.append(rr)
    m95 = s_vals >= 0.95
    if np.any(m95):
        c95_dgi.append(dgi[m95])
        both_act95 = both_act & m95
        if np.any(both_act95):
            rr95 = np.sum(B_nci_n[g_r[both_act95]] * B_nci_n[g_c[both_act95]], axis=1)
            c95_sel_r.append(rr95)

c90_dgi = np.concatenate(c90_dgi) if c90_dgi else np.array([])
c95_dgi = np.concatenate(c95_dgi) if c95_dgi else np.array([])
c90_sel_r = np.concatenate(c90_sel_r) if c90_sel_r else np.array([])
c95_sel_r = np.concatenate(c95_sel_r) if c95_sel_r else np.array([])

nci_cliffs = {}
for tag, d_arr, r_arr in [("cos>=0.90", c90_dgi, c90_sel_r), ("cos>=0.95", c95_dgi, c95_sel_r)]:
    if len(d_arr):
        nci_cliffs[tag] = {
            "n_pairs": int(len(d_arr)),
            "pct_gt_10x_GI50": round(100.0 * float(np.mean(d_arr >= 1.0)), 1),
            "pct_gt_100x_GI50": round(100.0 * float(np.mean(d_arr >= 2.0)), 1),
            "med_dGI50": round(float(np.median(d_arr)), 3),
            "n_active_pairs": int(len(r_arr)),
            "pct_active_bio_r_lt_0.15": round(100.0 * float(np.mean(r_arr < 0.15)), 1) if len(r_arr) else None,
        }
print(f"NCI-60 Clean Activity Cliffs ({time.time()-t_cl:.1f}s):", nci_cliffs, flush=True)


# ---------------------------------------------------------------------------
# 7. UMAP Projections (62k Master Chemical Space + PRISM2 Chem vs Bio Space)
# ---------------------------------------------------------------------------
print("\n=== 7. Computing UMAP Projections ===", flush=True)
t_u = time.time()
rng = np.random.default_rng(42)
cur_idx = np.where(is_curated)[0]
nci_only_idx = np.where(~is_curated)[0]
fit_nci_sub = rng.choice(nci_only_idx, size=min(18000, len(nci_only_idx)), replace=False)
fit_idx = np.concatenate([cur_idx, fit_nci_sub])
rest_mask = np.ones(N, dtype=bool)
rest_mask[fit_idx] = False
rest_idx = np.where(rest_mask)[0]

reducer = umap.UMAP(n_neighbors=30, min_dist=0.25, metric="cosine", low_memory=True, random_state=42)
coords_fit = reducer.fit_transform(X_pca50[fit_idx])
coords_rest = reducer.transform(X_pca50[rest_idx]) if len(rest_idx) else np.zeros((0, 2), dtype=np.float32)
coords_62k = np.zeros((N, 2), dtype=np.float32)
coords_62k[fit_idx] = coords_fit
if len(rest_idx):
    coords_62k[rest_idx] = coords_rest
print(f"62k Chemical UMAP finished in {time.time()-t_u:.1f}s", flush=True)

# PRISM2 side-by-side Chemical UMAP vs Biological AUC UMAP
t_u2 = time.time()
p2_chem_xy = umap.UMAP(n_neighbors=20, min_dist=0.20, metric="cosine", random_state=42).fit_transform(X_pca50[p2_uids])
p2_bio_pca = PCA(n_components=min(50, p2_imp.shape[1]), random_state=42).fit_transform(p2_imp)
p2_bio_xy = umap.UMAP(n_neighbors=20, min_dist=0.20, metric="correlation", random_state=42).fit_transform(p2_bio_pca)
print(f"PRISM2 Chem vs Bio UMAP finished in {time.time()-t_u2:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# 8. Plot Figure 1: 6-Panel Clean 62,068-Drug Unified Space Atlas
# ---------------------------------------------------------------------------
print("\n=== 8. Rendering Figures & Interactive HTML ===", flush=True)
fig, axes = plt.subplots(2, 3, figsize=(21, 13), dpi=180)
fig.patch.set_facecolor("#0f1117")
for ax in axes.ravel():
    ax.set_facecolor("#141720")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#2e3440")

# Panel A: Dataset Source
ax = axes[0, 0]
ds_style = [
    ("NCI-60", "#4c566a", 1.5, 0.22),
    ("PRISM1-only", "#81a1c1", 6, 0.55),
    ("PRISM2", "#ebcb8b", 9, 0.72),
    ("GDSC", "#a3be8c", 14, 0.85),
    ("DeepDDS/O'Neil", "#b48ead", 18, 0.90),
    ("NCI-ALMANAC", "#bf616a", 24, 0.95),
]
for label, col, sz, al in ds_style:
    m = ds_arr == label
    ax.scatter(coords_62k[m, 0], coords_62k[m, 1], s=sz, c=col, alpha=al, linewidths=0, label=f"{label} ({m.sum():,})", rasterized=True)
ax.set_title(f"A. All {N:,} Clean Drugs by Dataset (RDKit-Canonical + Desalted)", color="#eceff4", fontsize=11.5, fontweight="bold")
ax.legend(loc="lower left", fontsize=8.5, facecolor="#1b1f2a", edgecolor="#3b4252", labelcolor="#eceff4", markerscale=1.4)

# Panel B: 12 Structural Macro-Clusters
ax = axes[0, 1]
cmap12 = plt.cm.tab20(np.linspace(0, 0.95, 12))
for c in range(12):
    m = clusters == c
    ax.scatter(coords_62k[m, 0], coords_62k[m, 1], s=2.2, c=[cmap12[c]], alpha=0.45, linewidths=0, rasterized=True)
    cx, cy = np.median(coords_62k[m, 0]), np.median(coords_62k[m, 1])
    pct_cur = next(r["pct_curated"] for r in cluster_rows if r["cluster"] == c)
    ax.text(cx, cy, f"C{c}\n({pct_cur:.0f}%)", color="#ffffff", fontsize=8.5, fontweight="bold",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.2", fc="#0f1117", ec="#4c566a", alpha=0.80))
ax.set_title("B. 12 Structural Macro-Clusters (% = Curated Share)", color="#eceff4", fontsize=11.5, fontweight="bold")

# Panel C: Oncology vs Non-Oncology (Curated) over NCI-60
ax = axes[0, 2]
ax.scatter(coords_62k[~is_curated, 0], coords_62k[~is_curated, 1], s=1.5, c="#3b4252", alpha=0.22, linewidths=0, label=f"NCI-60 screen ({(~is_curated).sum():,})", rasterized=True)
m_non = is_curated & (~uid_is_oncology)
m_onc = is_curated & uid_is_oncology
ax.scatter(coords_62k[m_non, 0], coords_62k[m_non, 1], s=8, c="#5e81ac", alpha=0.65, linewidths=0, label=f"Non-oncology curated ({m_non.sum():,})", rasterized=True)
ax.scatter(coords_62k[m_onc, 0], coords_62k[m_onc, 1], s=14, c="#d08770", alpha=0.88, linewidths=0, label=f"Oncology / Almanac / GDSC ({m_onc.sum():,})", rasterized=True)
ax.set_title("C. Oncology vs. Non-Oncology Curated Drugs in Chemical Space", color="#eceff4", fontsize=11.5, fontweight="bold")
ax.legend(loc="lower left", fontsize=8.5, facecolor="#1b1f2a", edgecolor="#3b4252", labelcolor="#eceff4", markerscale=1.4)

# Panel D: Aromatic Fraction (Chemical Gradient)
ax = axes[1, 0]
sc = ax.scatter(coords_62k[:, 0], coords_62k[:, 1], s=1.8, c=arom_frac, cmap="plasma", vmin=0.0, vmax=0.85, alpha=0.55, linewidths=0, rasterized=True)
cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(colors="#d8dee9", labelsize=8)
r2_ar = probe_results["Aromatic atom fraction"]["r2"]
ax.set_title(f"D. Aromatic Atom Fraction (MoLFormer Linear R² = {r2_ar:.3f})", color="#eceff4", fontsize=11.5, fontweight="bold")

# Panel E: NCI-60 Potency (pGI50, higher = more potent)
ax = axes[1, 1]
m_gi = np.isfinite(nci_pgi50)
ax.scatter(coords_62k[~m_gi, 0], coords_62k[~m_gi, 1], s=1.2, c="#2e3440", alpha=0.15, linewidths=0, rasterized=True)
ord_p = np.argsort(nci_pgi50[m_gi])
sc = ax.scatter(coords_62k[m_gi, 0][ord_p], coords_62k[m_gi, 1][ord_p], s=2.2, c=nci_pgi50[m_gi][ord_p], cmap="magma", vmin=4.0, vmax=7.5, alpha=0.65, linewidths=0, rasterized=True)
cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(colors="#d8dee9", labelsize=8)
r2_pot = probe_results["NCI-60 median pGI50 (potency, >=40 cells)"]["r2"]
r2_pot768 = probe_results["NCI-60 median pGI50 (potency, >=40 cells)"]["r2_full768"]
ax.set_title(f"E. NCI-60 Potency pGI50 (n={m_gi.sum():,} | R² 50PC={r2_pot:.3f}, 768d={r2_pot768:.3f})", color="#eceff4", fontsize=11.0, fontweight="bold")

# Panel F: NCI-60 Cell Selectivity (std GI50)
ax = axes[1, 2]
ax.scatter(coords_62k[~m_gi, 0], coords_62k[~m_gi, 1], s=1.2, c="#2e3440", alpha=0.15, linewidths=0, rasterized=True)
ord_s = np.argsort(nci_sel[m_gi])
sc = ax.scatter(coords_62k[m_gi, 0][ord_s], coords_62k[m_gi, 1][ord_s], s=2.2, c=nci_sel[m_gi][ord_s], cmap="viridis", vmin=0.0, vmax=0.85, alpha=0.65, linewidths=0, rasterized=True)
cb = plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02); cb.ax.tick_params(colors="#d8dee9", labelsize=8)
r2_sel = probe_results["NCI-60 cell selectivity (std GI50)"]["r2"]
r2_sel768 = probe_results["NCI-60 cell selectivity (std GI50)"]["r2_full768"]
ax.set_title(f"F. NCI-60 Cell Selectivity std(GI50) (R² 50PC={r2_sel:.3f}, 768d={r2_sel768:.3f})", color="#eceff4", fontsize=11.0, fontweight="bold")

fig.suptitle("Clean Unified Drug Space Atlas (62,068 Drugs | RDKit-Canonical + Safe-Desalted + Deterministic seed=42 MoLFormer-XL)",
             color="#88c0d0", fontsize=14.5, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(ART_DIR / "drug_space_atlas.png", facecolor=fig.get_facecolor())
plt.close(fig)


# ---------------------------------------------------------------------------
# 9. Plot Figure 2: Clean Chemical Space vs Biological Space (PRISM2) + Cliff Scatter
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(21, 6.8), dpi=180)
fig.patch.set_facecolor("#0f1117")
for ax in axes:
    ax.set_facecolor("#141720")
    for sp in ax.spines.values():
        sp.set_color("#2e3440")

HI_MOAS = [
    ("Tubulin", ["tubulin"], "#ff6b6b"),
    ("mTOR", ["mtor"], "#ffd166"),
    ("Topoisomerase", ["topoisomerase"], "#06d6a0"),
    ("EGFR", ["egfr"], "#4cc9f0"),
    ("MEK", ["mek"], "#f72585"),
    ("HDAC", ["hdac"], "#a3be8c"),
    ("Glucocorticoid", ["glucocorticoid receptor agonist"], "#c77dff"),
    ("Adrenergic/Dopamine (Non-Onc)", ["adrenergic receptor agonist", "dopamine receptor antagonist"], "#e09f3e"),
]

for panel_idx, (xy, title) in enumerate([
    (p2_chem_xy, f"A. PRISM2 ({n_p2:,} drugs) — Clean MoLFormer Chemical UMAP"),
    (p2_bio_xy, f"B. Exact Same {n_p2:,} Drugs — {p2_piv.shape[1]}-Cell AUC Biological UMAP"),
]):
    ax = axes[panel_idx]
    ax.set_xticks([]); ax.set_yticks([])
    ax.scatter(xy[:, 0], xy[:, 1], s=10, c="#3b4252", alpha=0.35, linewidths=0, label="Other PRISM2 drugs")
    for label, kws, col in HI_MOAS:
        m = np.array([any(k in moa for k in kws) for moa in p2_moas])
        if m.sum():
            ax.scatter(xy[m, 0], xy[m, 1], s=34, c=col, alpha=0.92, edgecolors="#0f1117", linewidths=0.4, label=f"{label} ({m.sum()})")
    ax.set_title(title, color="#eceff4", fontsize=11.5, fontweight="bold")
    if panel_idx == 0:
        ax.legend(loc="lower left", fontsize=8.0, facecolor="#1b1f2a", edgecolor="#3b4252", labelcolor="#eceff4")

# Panel C: Activity Cliff Diagnostic (PRISM2 chemical cosine vs biological correlation)
ax = axes[2]
chem_vals = C_chem_p2[iu]
bio_vals = C_bio_p2[iu]
# Subsample background pairs + show ALL high-similarity pairs (cos >= 0.85)
bg = rng.choice(len(chem_vals), size=min(25000, len(chem_vals)), replace=False)
hi = np.where(chem_vals >= 0.85)[0]
ax.scatter(chem_vals[bg], bio_vals[bg], s=2, c="#4c566a", alpha=0.18, linewidths=0, rasterized=True)
ax.scatter(chem_vals[hi], bio_vals[hi], s=10, c="#88c0d0", alpha=0.55, linewidths=0, label=f"cos >= 0.85 ({len(hi):,} pairs)")
cl_m = (chem_vals >= 0.90) & (bio_vals < 0.15)
ax.scatter(chem_vals[cl_m], bio_vals[cl_m], s=18, c="#bf616a", alpha=0.85, linewidths=0, label=f"Cliffs: cos>=0.90 & bio_r<0.15 ({cl_m.sum():,})")
ax.axvline(0.90, color="#ebcb8b", linestyle="--", linewidth=1.1, alpha=0.8)
ax.axhline(0.15, color="#bf616a", linestyle="--", linewidth=1.1, alpha=0.8)
ax.set_xlabel("Clean MoLFormer Cosine Similarity", color="#d8dee9", fontsize=10)
ax.set_ylabel("PRISM2 Biological Profile Pearson r", color="#d8dee9", fontsize=10)
ax.tick_params(colors="#d8dee9")
pct90 = p2_cliffs.get("cos>=0.90", {}).get("pct_bio_r_lt_0.15", 0)
ax.set_title(f"C. PRISM2 Clean Activity Cliffs ({pct90:.1f}% of cos>=0.90 have bio_r<0.15)", color="#eceff4", fontsize=11.0, fontweight="bold")
ax.legend(loc="upper left", fontsize=8.5, facecolor="#1b1f2a", edgecolor="#3b4252", labelcolor="#eceff4")

fig.suptitle("Clean Chemical Space vs. Biological Space (RDKit-Canonical + Safe-Desalted + Deterministic MoLFormer-XL)",
             color="#88c0d0", fontsize=14.0, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(ART_DIR / "chem_vs_bio_space.png", facecolor=fig.get_facecolor())
plt.close(fig)


# ---------------------------------------------------------------------------
# 10. Update Interactive Browser Explorer (DATA_DIR/visualizer/drug_space_explorer.html)
# ---------------------------------------------------------------------------
old_html = (SYN / "visualizer/drug_space_explorer.html").read_text()
marker_start = old_html.find("const DATA = ")
marker_end = old_html.find(";\n", marker_start)
if marker_start != -1 and marker_end != -1:
    # Include ALL curated drugs (~4,700) + 10,300 random NCI-60 = ~15,000 hoverable clean drugs!
    nci_exp = rng.choice(nci_only_idx, size=min(10300, len(nci_only_idx)), replace=False)
    exp_idxs = np.concatenate([nci_exp, cur_idx])

    def map_moa_family(moa_str, is_onc):
        m = moa_str.lower()
        if not m or m == "nan":
            return "Unannotated"
        if any(k in m for k in ["egfr", "vegf", "pdgf", "fgfr", "bcr-abl", "abl ", "src ", "flt3", "alk ", "kit ", "ret ", "met ", "tyrosine kinase"]):
            return "Kinase: RTK / TK"
        if any(k in m for k in ["mek", "raf", "akt", "pi3k", "mtor", "cdk", "aurora", "plk", "chk", "jak", "mapk", "kinase"]):
            return "Kinase: Signaling / Cell-Cycle"
        if any(k in m for k in ["tubulin", "topoisomerase", "dna ", "alkylat", "parp", "antimetabolite", "ribonucleotide", "proteasome", "hdac", "bcl"]):
            return "Cytotoxic / DNA / Epigenetic"
        if any(k in m for k in ["glucocorticoid", "estrogen", "androgen", "progesterone", "steroid", "retinoid", "nuclear"]):
            return "Steroid / Nuclear Receptor"
        if any(k in m for k in ["adrenergic", "dopamine", "serotonin", "histamine", "acetylcholine", "gaba", "glutamate", "opioid", "calcium channel", "sodium channel", "potassium channel", "muscarinic"]):
            return "Neuro / Cardio / GPCR / Ion"
        return "Other Annotated"

    js_rows = []
    for i in exp_idxs:
        nm = str(uid_name[i])[:48].replace('"', "'")
        moa = str(uid_moa[i])[:58].replace('"', "'") if uid_moa[i] and uid_moa[i] != "nan" else ""
        fam = map_moa_family(moa, uid_is_oncology[i])
        js_rows.append([
            round(float(coords_62k[i, 0]), 3),
            round(float(coords_62k[i, 1]), 3),
            nm,
            uid_dataset[i],
            int(clusters[i]),
            fam,
            moa,
            int(heavy_atoms[i]),
            round(float(arom_frac[i]), 2),
            round(float(ring_count[i]), 1),
            int(stereo_count[i]),
            round(float(nci_med_gi50[i]), 2) if np.isfinite(nci_med_gi50[i]) else None,
            round(float(nci_sel[i]), 2) if np.isfinite(nci_sel[i]) else None,
            round(float(p2_pot[i]), 2) if np.isfinite(p2_pot[i]) else None,
        ])

    new_html = old_html[:marker_start] + "const DATA = " + json.dumps(js_rows, separators=(",", ":")) + old_html[marker_end:]
    new_html = new_html.replace(
        "10,000 drugs (all 4,502 Almanac/GDSC/PRISM + 5,500 NCI-60) in ONE MoLFormer-XL 768-d UMAP.",
        f"{len(js_rows):,} drugs (all {len(cur_idx):,} Almanac/DeepDDS/GDSC/PRISM + {len(nci_exp):,} NCI-60 from 62,068-drug RDKit-canonical + safe-desalted + deterministic seed=42 MoLFormer-XL UMAP)."
    )
    (SYN / "visualizer/drug_space_explorer.html").write_text(new_html)
    print(f"Updated interactive HTML explorer ({len(js_rows):,} drugs, {(SYN / 'visualizer/drug_space_explorer.html').stat().st_size/1e6:.2f} MB)", flush=True)


# ---------------------------------------------------------------------------
# 11. Save Full JSON Stats
# ---------------------------------------------------------------------------
stats = {
    "n_total_unique_clean_drugs": N,
    "dataset_counts": ds_counts,
    "n_curated": int(is_curated.sum()),
    "n_oncology_curated": int((is_curated & uid_is_oncology).sum()),
    "n_non_oncology_curated": int((is_curated & (~uid_is_oncology)).sum()),
    "pca_intrinsic_dims": {
        "molformer_768d": mol_pcs,
        "nci60_gi50_60cells": nci_bio_pcs,
        "prism2_auc": p2_bio_pcs,
        "prism1_lfc": p1_bio_pcs,
    },
    "linear_probe_r2": probe_results,
    "oncology_vs_non_oncology": onc_strat,
    "clusters_12": cluster_rows,
    "prism2_chem_vs_bio": {
        "n_drugs": n_p2,
        "n_cells": int(p2_piv.shape[1]),
        "random_chem_cos": round(rand_chem_cos, 3),
        "random_bio_r": round(rand_bio_r, 3),
        "moa_families": moa_table,
    },
    "activity_cliffs_prism2": p2_cliffs,
    "activity_cliffs_nci60_all_highcov": {
        "n_drugs": n_nci,
        "cliffs": nci_cliffs,
    },
    "elapsed_sec": round(time.time() - t0, 1),
}
OUT_JSON.write_text(json.dumps(stats, indent=2))
print(f"\nALL DONE in {time.time()-t0:.1f}s -> {OUT_JSON}", flush=True)
