#!/usr/bin/env python3
"""
Build and lock the canonical single fixed random NCI-ALMANAC split (v1)
plus the strict Stage-1 NCI-60 purge list, and evaluate leak-free baselines.

All outputs are written to DATA_DIR/dsb_pretrain_study/ (override with SYN_DATA_DIR).
"""
from pathlib import Path
import hashlib
import json
import os
import pickle
import re
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[1].parent))
OUT_DIR = str(DATA_DIR / "dsb_pretrain_study")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
rng = np.random.default_rng(SEED)


def convert_cell_name(cell: str) -> str:
    cell = cell.replace("-", "_").replace("/ATCC", "")
    cell = (
        cell.replace(" ", "")
        .replace("(TB)", "")
        .replace("MDA_MB_468", "MDA_N")
        .replace("NCI/", "NCI_")
    )
    cell = cell.replace("RXF393", "RXF_393").replace("T_47D", "T47D")
    return cell


def norm_cell_key(s: str) -> str:
    s = str(s).upper()
    s = re.sub(r"/ATCC|\(TB\)", "", s)
    return re.sub(r"[^A-Z0-9]", "", s)


def norm_name(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def main():
    print("=== 1. Loading ALMANAC metadata, GEX, and Clean Master Catalog ===")
    meta = pd.read_csv(f"{DATA_DIR}/DeepSynBa/data/data/nci_synergy_metadata.csv")
    gex_df = pd.read_csv(
        f"{DATA_DIR}/DeepSynBa/data/data/features/NCI-60_landmark_gex.csv",
        index_col=0,
    )
    cat = pd.read_parquet(f"{DATA_DIR}/all_drugs_molformer_catalog.parquet")
    with open(f"{DATA_DIR}/visualizer/cache/almanac_smiles.json") as f:
        alm_smiles = json.load(f)
    emb_npz = np.load(f"{DATA_DIR}/all_drugs_molformer_master.npz")
    master_emb = emb_npz["embeddings"].astype(np.float32)  # (63695, 768)

    drugs = sorted(set(meta["drug1"]).union(set(meta["drug2"])))
    cells = sorted(meta["cell"].unique())
    assert len(drugs) == 101, f"Expected 101 drugs, got {len(drugs)}"
    assert len(cells) == 60, f"Expected 60 cells, got {len(cells)}"

    # Map every ALMANAC drug to clean master row_idx (handle trailing space!)
    alm_cat = cat[cat["sources"].str.contains("almanac_json", na=False)].copy()
    smi_to_row = {}
    for _, r in cat.iterrows():
        for col in ["smiles", "canonical_smiles", "desalted_smiles"]:
            if pd.notna(r[col]) and r[col] not in smi_to_row:
                smi_to_row[r[col]] = int(r["row_idx"])
    for _, r in alm_cat.iterrows():
        for col in ["smiles", "canonical_smiles", "desalted_smiles"]:
            if pd.notna(r[col]):
                smi_to_row[r[col]] = int(r["row_idx"])

    alm_smiles_stripped = {k.strip(): v for k, v in alm_smiles.items()}
    vis_name_map = {}
    for _, r in alm_cat.iterrows():
        if pd.notna(r["vis_name"]):
            vis_name_map[r["vis_name"].strip().lower()] = int(r["row_idx"])
        if pd.notna(r["ref_id"]):
            vis_name_map[str(r["ref_id"]).strip().lower()] = int(r["row_idx"])

    drug_to_row = {}
    for d in drugs:
        s = alm_smiles.get(d) or alm_smiles_stripped.get(d.strip())
        ridx = smi_to_row.get(s) if s is not None else None
        if ridx is None:
            ridx = vis_name_map.get(d.strip().lower())
        assert ridx is not None, f"Unmapped ALMANAC drug: {repr(d)}"
        drug_to_row[d] = int(ridx)

    # Verify all 60 cells map into GEX
    gex_cols = set(gex_df.columns)
    cell_to_gex = {}
    for c in cells:
        gc = convert_cell_name(c)
        assert gc in gex_cols, f"Unmapped cell {c} -> {gc}"
        cell_to_gex[c] = gc

    print(f"Verified 101/101 ALMANAC drugs -> master clean MoLFormer, 60/60 cells -> GEX.")

    # === 2. Random Fixed Partition (Seed=42) ===
    drugs_perm = list(rng.permutation(drugs))
    train_drugs = sorted(drugs_perm[:71])
    val_drugs = sorted(drugs_perm[71:81])
    test_drugs = sorted(drugs_perm[81:101])
    assert len(train_drugs) == 71 and len(val_drugs) == 10 and len(test_drugs) == 20

    # Keep MDA-MB-468 (which maps to MDA_N in GEX) strictly in TrainCells
    other_cells = [c for c in cells if c != "MDA-MB-468"]
    cells_perm = list(rng.permutation(other_cells))
    train_cells = sorted(["MDA-MB-468"] + cells_perm[:43])
    val_cells = sorted(cells_perm[43:49])
    test_cells = sorted(cells_perm[49:59])
    assert len(train_cells) == 44 and len(val_cells) == 6 and len(test_cells) == 10

    train_drug_set = set(train_drugs)
    val_drug_set = set(val_drugs)
    test_drug_set = set(test_drugs)
    train_cell_set = set(train_cells)
    val_cell_set = set(val_cells)
    test_cell_set = set(test_cells)

    # Partition unordered pairs within TrainDrugs: 75% Train / 10% ValUnseenPair / 15% TestUnseenPair
    meta["pair_key"] = [
        f"{min(a, b)}||{max(a, b)}" for a, b in zip(meta["drug1"], meta["drug2"])
    ]
    in_tr_drugs = meta["drug1"].isin(train_drug_set) & meta["drug2"].isin(train_drug_set)
    tr_drug_pairs = sorted(meta.loc[in_tr_drugs, "pair_key"].unique())
    pairs_perm = list(rng.permutation(tr_drug_pairs))
    n_p = len(pairs_perm)
    n_val_p = int(round(0.10 * n_p))
    n_test_p = int(round(0.15 * n_p))
    val_pair_set = set(pairs_perm[:n_val_p])
    test_pair_set = set(pairs_perm[n_val_p : n_val_p + n_test_p])
    train_pair_set = set(pairs_perm[n_val_p + n_test_p :])

    # Assign disjoint canonical split_tag to every row in meta
    def assign_tag(d1, d2, pk, c):
        g1 = "T" if d1 in train_drug_set else ("V" if d1 in val_drug_set else "E")
        g2 = "T" if d2 in train_drug_set else ("V" if d2 in val_drug_set else "E")
        gc = "T" if c in train_cell_set else ("V" if c in val_cell_set else "E")
        n_T = int(g1 == "T") + int(g2 == "T")
        n_V = int(g1 == "V") + int(g2 == "V")
        n_E = int(g1 == "E") + int(g2 == "E")

        if n_T == 2:
            if gc == "T":
                if pk in train_pair_set:
                    return "Train"
                elif pk in val_pair_set:
                    return "ValUnseenPair"
                else:
                    return "TestUnseenPair"
            elif gc == "V":
                return "ValUnseenCell" if pk in train_pair_set else "Excluded_ValTestMix"
            else:  # gc == "E"
                return "TestUnseenCell" if pk in train_pair_set else "Excluded_ValTestMix"
        elif n_T == 1 and n_V == 1:
            return "ValUnseenDrug1" if gc == "T" else "Excluded_ValTestMix"
        elif n_V == 2:
            return "ValUnseenDrugBoth" if gc == "T" else "Excluded_ValTestMix"
        elif n_T == 1 and n_E == 1:
            if gc == "T":
                return "TestUnseenDrug1"
            elif gc == "E":
                return "TestUnseenDrugAndCell"
            else:
                return "Excluded_ValTestMix"
        elif n_E == 2:
            if gc == "T":
                return "TestUnseenDrugBoth"
            elif gc == "E":
                return "TestUnseenDrugAndCell"
            else:
                return "Excluded_ValTestMix"
        else:  # n_V == 1 and n_E == 1
            return "Excluded_ValTestMix"

    split_tags = [
        assign_tag(d1, d2, pk, c)
        for d1, d2, pk, c in zip(meta["drug1"], meta["drug2"], meta["pair_key"], meta["cell"])
    ]
    split_df = pd.DataFrame(
        {
            "row_id": np.arange(len(meta), dtype=np.int32),
            "drug1": meta["drug1"].values,
            "drug2": meta["drug2"].values,
            "cell": meta["cell"].values,
            "gex_cell": [cell_to_gex[c] for c in meta["cell"]],
            "drug1_master_idx": [drug_to_row[d] for d in meta["drug1"]],
            "drug2_master_idx": [drug_to_row[d] for d in meta["drug2"]],
            "pair_key": meta["pair_key"].values,
            "split_tag": split_tags,
        }
    )

    # === 3. Build Strict Stage-1 NCI-60 Purge List (ALL 101 ALMANAC drugs + 16 Val/Test cells) ===
    alm_row_indices = set(drug_to_row.values())
    alm_ddp_rows = cat[cat["sources"].str.contains("almanac_ddprism", na=False)]
    alm_all_rows = cat[cat["row_idx"].isin(alm_row_indices) | cat["sources"].str.contains("almanac", na=False)]

    purge_ik14 = sorted(
        {
            str(x).strip()[:14]
            for x in alm_all_rows["parent_inchikey"].dropna()
            if len(str(x).strip()) >= 14
        }
    )
    purge_smiles = sorted(
        {
            str(x).strip()
            for col in ["smiles", "canonical_smiles", "desalted_smiles"]
            for x in alm_all_rows[col].dropna()
            if len(str(x).strip()) > 0
        }
    )
    purge_names = sorted({norm_name(d) for d in drugs if len(norm_name(d)) > 0})

    # Collect all NSCs in local NCI-60 tables matching any of the 4 keys
    nsc_smi_df = pd.read_csv(f"{DATA_DIR}/nci60_dtp/full_dtp/nsc_smiles.csv")
    nsc_name_df = pd.read_csv(
        f"{DATA_DIR}/nci60_dtp/full_dtp/nsc_chemical_names.csv",
        encoding="latin1",
        on_bad_lines="skip",
    )

    cat_smi_to_ik14 = {}
    for _, r in cat.iterrows():
        raw_ik = str(r["parent_inchikey"]).strip() if pd.notna(r["parent_inchikey"]) else ""
        if len(raw_ik) < 14:
            continue
        ik = raw_ik[:14]
        for col in ["smiles", "canonical_smiles", "desalted_smiles"]:
            if pd.notna(r[col]) and len(str(r[col]).strip()) > 0:
                cat_smi_to_ik14[str(r[col]).strip()] = ik

    purge_ik14_set = set(purge_ik14)
    purge_smi_set = set(purge_smiles)
    purge_name_set = set(purge_names)

    purge_nscs = set()
    # (a) Directly from almanac_ddprism ref_id or almanac_mono_splits.parquet
    ddp_mono = pd.read_parquet(
        f"{DATA_DIR}/kaggle_outputs/ddprism_audit/unpacked/almanac_local_bundle/almanac_mono_splits.parquet"
    )
    purge_nscs.update(int(x) for x in ddp_mono["NSC"].unique())
    for rid in alm_ddp_rows["ref_id"].dropna():
        m = re.search(r"NSC:(\d+)", str(rid))
        if m:
            purge_nscs.add(int(m.group(1)))

    # (b) From nsc_smiles.csv via SMILES or 14-char InChIKey
    nsc_by_ik_or_smi = set()
    for _, r in nsc_smi_df.iterrows():
        nsc = int(r["NSC"])
        smi = r["SMILES"]
        if smi in purge_smi_set or cat_smi_to_ik14.get(smi) in purge_ik14_set:
            nsc_by_ik_or_smi.add(nsc)
    purge_nscs.update(nsc_by_ik_or_smi)

    # (c) From nsc_chemical_names.csv via exact normalized drug name
    name_col = [c for c in nsc_name_df.columns if c.upper() != "NSC"][0]
    nsc_by_name = set()
    for _, r in nsc_name_df.iterrows():
        if pd.notna(r[name_col]) and norm_name(r[name_col]) in purge_name_set:
            nsc_by_name.add(int(r["NSC"]))
    purge_nscs.update(nsc_by_name)

    # Also record master_row_indices in all_drugs_molformer_catalog matching purge_ik14
    purge_master_rows = sorted(
        int(x)
        for x in cat.loc[
            cat["parent_inchikey"].str[:14].isin(purge_ik14_set)
            | cat["row_idx"].isin(alm_row_indices),
            "row_idx",
        ].unique()
    )

    # Purge cells: ALL 16 Val + Test cells (store raw, gex, and normalized keys)
    purge_cells_raw = sorted(val_cells + test_cells)
    purge_cells_norm = sorted(norm_cell_key(c) for c in purge_cells_raw)
    train_cells_norm = sorted(norm_cell_key(c) for c in train_cells)
    assert len(set(purge_cells_norm) & set(train_cells_norm)) == 0, "Cell normalization collision!"

    # Save canonical split parquet and JSON manifest
    split_parquet_path = os.path.join(OUT_DIR, "locked_almanac_split_v1.parquet")
    split_df.to_parquet(split_parquet_path, index=False)

    manifest = {
        "version": "v1",
        "seed": SEED,
        "design": {
            "split_type": "single_fixed_random_split",
            "stage1_loss": "KDE_weighted_MSE (1 - 0.75 * p_kde(y)) on forward-converted DTP %Growth (fixed r = 0.25)",
            "stage2_loss": "Unweighted MSE on ALMANAC 4x4 NOTZ (exact DeepSynBa loss)",
            "early_stopping_target": "ValUnseenDrug1 (primary) + ValUnseenPair/ValUnseenCell (diagnostic)",
            "mda_mb_468_note": "Pinned to TrainCells because NCI-60_landmark_gex maps MDA-MB-468 -> MDA_N",
        },
        "counts": {
            "total_rows": int(len(split_df)),
            "train_drugs": len(train_drugs),
            "val_drugs": len(val_drugs),
            "test_drugs": len(test_drugs),
            "train_cells": len(train_cells),
            "val_cells": len(val_cells),
            "test_cells": len(test_cells),
            "train_pairs_within_train_drugs": len(train_pair_set),
            "val_pairs_within_train_drugs": len(val_pair_set),
            "test_pairs_within_train_drugs": len(test_pair_set),
            "split_tag_counts": {k: int(v) for k, v in split_df["split_tag"].value_counts().items()},
            "purge_nscs_total": len(purge_nscs),
            "purge_nscs_from_ik14_or_smiles": len(nsc_by_ik_or_smi),
            "purge_nscs_from_name": len(nsc_by_name),
            "purge_ik14_count": len(purge_ik14),
            "purge_master_rows_count": len(purge_master_rows),
            "purge_cells_count": len(purge_cells_raw),
        },
        "entities": {
            "train_drugs": train_drugs,
            "val_drugs": val_drugs,
            "test_drugs": test_drugs,
            "train_cells": train_cells,
            "val_cells": val_cells,
            "test_cells": test_cells,
            "drug_to_master_idx": drug_to_row,
            "cell_to_gex_col": cell_to_gex,
        },
        "stage1_purge": {
            "purge_nscs": sorted(purge_nscs),
            "purge_ik14": purge_ik14,
            "purge_master_rows": purge_master_rows,
            "purge_cells_raw": purge_cells_raw,
            "purge_cells_norm": purge_cells_norm,
            "allowed_train_cells_raw": train_cells,
            "allowed_train_cells_norm": train_cells_norm,
        },
    }
    manifest_path = os.path.join(OUT_DIR, "locked_almanac_split_v1.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Zero-leakage sanity assertions
    tr_df = split_df[split_df["split_tag"] == "Train"]
    tr_d = set(tr_df["drug1"]) | set(tr_df["drug2"])
    tr_c = set(tr_df["cell"])
    tr_p = set(tr_df["pair_key"])
    for tag, check_d, check_c, check_p in [
        ("ValUnseenPair", False, False, True),
        ("TestUnseenPair", False, False, True),
        ("ValUnseenCell", False, True, False),
        ("TestUnseenCell", False, True, False),
        ("ValUnseenDrugBoth", True, False, True),
        ("TestUnseenDrugBoth", True, False, True),
    ]:
        sub = split_df[split_df["split_tag"] == tag]
        if check_d:
            assert len((set(sub["drug1"]) | set(sub["drug2"])) & tr_d) == 0, f"Drug leak in {tag}"
        if check_c:
            assert len(set(sub["cell"]) & tr_c) == 0, f"Cell leak in {tag}"
        if check_p:
            assert len(set(sub["pair_key"]) & tr_p) == 0, f"Pair leak in {tag}"
    for tag in ["ValUnseenDrug1", "TestUnseenDrug1"]:
        sub = split_df[split_df["split_tag"] == tag]
        in_tr_both = sub["drug1"].isin(tr_d) & sub["drug2"].isin(tr_d)
        assert not in_tr_both.any(), f"Both drugs in Train for {tag}"
        assert set(sub["cell"]).issubset(tr_c), f"Unexpected cell in {tag}"

    print("\n=== LOCKED SPLIT SUMMARY (ALL LEAKAGE CHECKS PASSED) ===")
    for k, v in manifest["counts"]["split_tag_counts"].items():
        print(f"  {k:24s}: {v:7,d} matrices ({v*16:9,d} 4x4 pts)")
    print(
        f"\nStage-1 Purge: {len(purge_nscs)} NSCs "
        f"(ik14/smiles={len(nsc_by_ik_or_smi)}, name={len(nsc_by_name)}) | "
        f"{len(purge_ik14)} InChIKey14s | {len(purge_master_rows)} master catalog rows | "
        f"{len(purge_cells_raw)} Val/Test cells"
    )

    # === 4. Evaluate Non-Neural & Linear/Kernel Baselines on Locked Split ===
    print("\n=== 4. Loading ALMANAC 4x4 response matrices for baseline evaluation ===")
    with open(f"{DATA_DIR}/DeepSynBa/data/data/nci_synergy_dose_response.pickle", "rb") as f:
        pkl = pickle.load(f)

    n_rows = len(split_df)
    mats = np.empty((n_rows, 4, 4), dtype=np.float32)
    for i, (d1, d2, c) in enumerate(zip(split_df["drug1"], split_df["drug2"], split_df["cell"])):
        key = f"{d1}_{d2}_{c}"
        mats[i] = pkl[key]["matrix"].astype(np.float32)

    # Extract Train statistics strictly from Train split!
    tr_mask = (split_df["split_tag"] == "Train").values
    tr_mats = mats[tr_mask]

    global_mean_all = float(tr_mats.mean())
    global_mean_comb = float(tr_mats[:, 1:, 1:].mean())
    # Slot-wise mean (keeps mat[0,0]=100 and average mono/combo dose attenuation!)
    slot_mean_4x4 = tr_mats.mean(axis=0)  # (4, 4)

    # Per-cell slot-wise mean (strictly on Train)
    cell_slot_mean = {}
    tr_cells_arr = split_df.loc[tr_mask, "cell"].values
    for c in train_cells:
        cm = tr_cells_arr == c
        cell_slot_mean[c] = tr_mats[cm].mean(axis=0)

    # Empirical mono profile per (drug, cell) strictly from Train matrices:
    # For each (drug, cell) seen in Train, collect its 3-dose mono vector [m1, m2, m3]
    mono_accum = {}
    for idx in np.where(tr_mask)[0]:
        d1 = split_df["drug1"].iat[idx]
        d2 = split_df["drug2"].iat[idx]
        c = split_df["cell"].iat[idx]
        m = mats[idx]
        mono_accum.setdefault((d1, c), []).append(m[1:, 0])
        mono_accum.setdefault((d2, c), []).append(m[0, 1:])
    mono_lookup = {k: np.mean(v, axis=0).astype(np.float32) for k, v in mono_accum.items()}

    # Per-drug mean mono across TrainCells (fallback for UnseenCell)
    drug_mono_accum = {}
    for (d, c), vec in mono_lookup.items():
        drug_mono_accum.setdefault(d, []).append(vec)
    drug_mono_mean = {d: np.mean(v, axis=0).astype(np.float32) for d, v in drug_mono_accum.items()}

    # Per-cell mean mono across TrainDrugs (fallback for UnseenDrug)
    cell_mono_accum = {}
    for (d, c), vec in mono_lookup.items():
        cell_mono_accum.setdefault(c, []).append(vec)
    cell_mono_mean = {c: np.mean(v, axis=0).astype(np.float32) for c, v in cell_mono_accum.items()}
    global_mono_mean = np.mean(list(mono_lookup.values()), axis=0).astype(np.float32)

    # Fit Clean MoLFormer Ridge & RBF-KRR monotherapy predictor STRICTLY on TrainDrugs x TrainCells!
    # Target: 3-dose mono vector (44 cells x 3 doses = 132 targets per drug!) -> clean zero-leakage multi-output!
    X_tr_drug = np.stack([master_emb[drug_to_row[d]] for d in train_drugs])  # (71, 768)
    scaler_d = StandardScaler().fit(X_tr_drug)
    X_tr_drug_s = scaler_d.transform(X_tr_drug)

    # Build (71, 44*3) mono matrix for TrainDrugs on TrainCells
    Y_tr_mono = np.zeros((len(train_drugs), len(train_cells), 3), dtype=np.float32)
    for i, d in enumerate(train_drugs):
        for j, c in enumerate(train_cells):
            Y_tr_mono[i, j] = mono_lookup.get((d, c), drug_mono_mean.get(d, global_mono_mean))
    Y_tr_flat = Y_tr_mono.reshape(len(train_drugs), -1)  # (71, 132)

    ridge_mono = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_tr_drug_s, Y_tr_flat)

    # Tune RBF-KRR (alpha, gamma) strictly on ValUnseenDrug1 mono edges (NO test peeking!)
    X_val_drug = np.stack([master_emb[drug_to_row[d]] for d in val_drugs])
    X_val_drug_s = scaler_d.transform(X_val_drug)
    # Build true mono for ValDrugs on TrainCells from ValUnseenDrug1/ValUnseenDrugBoth
    val_mono_true = {}
    val_mono_mask = split_df["split_tag"].isin(["ValUnseenDrug1", "ValUnseenDrugBoth"]).values
    for idx in np.where(val_mono_mask)[0]:
        d1 = split_df["drug1"].iat[idx]
        d2 = split_df["drug2"].iat[idx]
        c = split_df["cell"].iat[idx]
        m = mats[idx]
        if d1 in val_drug_set:
            val_mono_true.setdefault((d1, c), []).append(m[1:, 0])
        if d2 in val_drug_set:
            val_mono_true.setdefault((d2, c), []).append(m[0, 1:])
    val_mono_true = {k: np.mean(v, axis=0) for k, v in val_mono_true.items()}

    tc_to_idx = {c: j for j, c in enumerate(train_cells)}
    best_krr_rmse = np.inf
    best_krr_cfg = None
    best_krr_model = None
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        for gamma in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]:
            krr = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(X_tr_drug_s, Y_tr_flat)
            pv = krr.predict(X_val_drug_s).reshape(len(val_drugs), len(train_cells), 3)
            errs = []
            for i, d in enumerate(val_drugs):
                for j, c in enumerate(train_cells):
                    if (d, c) in val_mono_true:
                        errs.append(pv[i, j] - val_mono_true[(d, c)])
            rmse_v = float(np.sqrt(np.mean(np.square(errs))))
            if rmse_v < best_krr_rmse:
                best_krr_rmse = rmse_v
                best_krr_cfg = (alpha, gamma)
                best_krr_model = krr

    print(
        f"Mono RidgeCV alpha={ridge_mono.alpha_:.1f} | "
        f"Mono RBF-KRR (selected on ValUnseenDrug): alpha={best_krr_cfg[0]}, gamma={best_krr_cfg[1]}, val_mono_RMSE={best_krr_rmse:.2f}"
    )

    # Precompute Ridge and RBF-KRR mono predictions for all 101 drugs on 44 TrainCells
    X_all_drug_s = scaler_d.transform(np.stack([master_emb[drug_to_row[d]] for d in drugs]))
    pred_ridge_all = ridge_mono.predict(X_all_drug_s).reshape(len(drugs), len(train_cells), 3)
    pred_krr_all = best_krr_model.predict(X_all_drug_s).reshape(len(drugs), len(train_cells), 3)
    drug_to_i = {d: i for i, d in enumerate(drugs)}

    # Also fit a cell-GEX Ridge model (44 TrainCells -> 71 TrainDrugs x 3) for UnseenCell!
    # Match DeepSynBa/deepsynba.py:102 which replaces NaNs in NCI-60_landmark_gex.csv with 0.0
    gex_clean = gex_df.fillna(0.0)
    n_gex_nan = int(gex_df.isna().sum().sum())
    print(f"GEX NaNs zero-filled (matching deepsynba.py): {n_gex_nan} / {gex_df.size}")
    X_tr_cell = np.stack([gex_clean[cell_to_gex[c]].values.astype(np.float32) for c in train_cells])  # (44, 976)
    scaler_c = StandardScaler().fit(X_tr_cell)
    X_tr_cell_s = scaler_c.transform(X_tr_cell)
    Y_tr_cell_flat = Y_tr_mono.transpose(1, 0, 2).reshape(len(train_cells), -1)  # (44, 213)
    ridge_cell = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_tr_cell_s, Y_tr_cell_flat)
    X_all_cell_s = scaler_c.transform(np.stack([gex_clean[cell_to_gex[c]].values.astype(np.float32) for c in cells]))
    pred_cell_ridge_all = ridge_cell.predict(X_all_cell_s).reshape(len(cells), len(train_drugs), 3)
    cell_to_j = {c: j for j, c in enumerate(cells)}
    tr_drug_to_i = {d: i for i, d in enumerate(train_drugs)}

    # Helper to build 4x4 Bliss matrix from two 3-dose mono vectors m1, m2 (in NOTZ 0..100)
    def bliss_4x4(m1, m2):
        out = np.empty((4, 4), dtype=np.float32)
        out[0, 0] = 100.0
        out[1:, 0] = m1
        out[0, 1:] = m2
        # Multiplicative Bliss independence on NOTZ (T/C): v12 = v1 * v2 / 100
        out[1:, 1:] = np.outer(np.clip(m1, 0.0, 120.0), np.clip(m2, 0.0, 120.0)) / 100.0
        return out

    def eval_metrics(y_true_4x4, y_pred_4x4):
        yt = y_true_4x4.ravel()
        yp = y_pred_4x4.ravel()
        rmse_all = float(np.sqrt(np.mean((yp - yt) ** 2)))
        pcc_all = float(pearsonr(yt, yp)[0]) if np.std(yp) > 1e-8 else 0.0
        r2_all = float(1.0 - np.sum((yp - yt) ** 2) / np.sum((yt - yt.mean()) ** 2))

        yt_c = y_true_4x4[:, 1:, 1:].ravel()
        yp_c = y_pred_4x4[:, 1:, 1:].ravel()
        rmse_comb = float(np.sqrt(np.mean((yp_c - yt_c) ** 2)))
        pcc_comb = float(pearsonr(yt_c, yp_c)[0]) if np.std(yp_c) > 1e-8 else 0.0
        r2_comb = float(1.0 - np.sum((yp_c - yt_c) ** 2) / np.sum((yt_c - yt_c.mean()) ** 2))
        return {
            "rmse_4x4": round(rmse_all, 3),
            "r2_4x4": round(r2_all, 4),
            "pcc_4x4": round(pcc_all, 4),
            "rmse_3x3": round(rmse_comb, 3),
            "r2_3x3": round(r2_comb, 4),
            "pcc_3x3": round(pcc_comb, 4),
        }

    eval_tags = [
        "ValUnseenPair",
        "ValUnseenCell",
        "ValUnseenDrug1",
        "ValUnseenDrugBoth",
        "TestUnseenPair",
        "TestUnseenCell",
        "TestUnseenDrug1",
        "TestUnseenDrugBoth",
        "TestUnseenDrugAndCell",
    ]

    results = {}
    for tag in eval_tags:
        idxs = np.where((split_df["split_tag"] == tag).values)[0]
        if len(idxs) == 0:
            continue
        yt = mats[idxs]
        d1s = split_df["drug1"].values[idxs]
        d2s = split_df["drug2"].values[idxs]
        cs = split_df["cell"].values[idxs]
        n = len(idxs)

        # 1. Global flat mean
        p_glob = np.full_like(yt, global_mean_all)
        # 2. Train slot-wise mean (4x4 average curve)
        p_slot = np.broadcast_to(slot_mean_4x4, (n, 4, 4)).copy()
        # 3. Marginal Bliss (uses Train empirical mono if (drug,cell) seen, else drug_mean/cell_mean fallback — NO drug features!)
        p_marg = np.empty_like(yt)
        # 4. Feature-based Bliss (MoLFormer Ridge for unseen drug / GEX Ridge for unseen cell; empirical mono for seen (d,c))
        p_ridge = np.empty_like(yt)
        # 5. Feature-based Bliss (MoLFormer RBF-KRR for unseen drug)
        p_krr = np.empty_like(yt)

        for k in range(n):
            d1, d2, c = d1s[k], d2s[k], cs[k]
            c_in_tr = c in tc_to_idx

            # Marginal (no features)
            def get_marg(d):
                if (d, c) in mono_lookup:
                    return mono_lookup[(d, c)]
                if d in drug_mono_mean:
                    return drug_mono_mean[d]
                if c in cell_mono_mean:
                    return cell_mono_mean[c]
                return global_mono_mean

            p_marg[k] = bliss_4x4(get_marg(d1), get_marg(d2))

            # Ridge (features)
            def get_feat(d, mode):
                if (d, c) in mono_lookup:
                    return mono_lookup[(d, c)]
                if c_in_tr:
                    ci = tc_to_idx[c]
                    di = drug_to_i[d]
                    return pred_ridge_all[di, ci] if mode == "ridge" else pred_krr_all[di, ci]
                if d in tr_drug_to_i:
                    return pred_cell_ridge_all[cell_to_j[c], tr_drug_to_i[d]]
                # Both unseen drug and unseen cell: drug feature prediction averaged across TrainCells
                di = drug_to_i[d]
                arr = pred_ridge_all[di] if mode == "ridge" else pred_krr_all[di]
                return arr.mean(axis=0)

            p_ridge[k] = bliss_4x4(get_feat(d1, "ridge"), get_feat(d2, "ridge"))
            p_krr[k] = bliss_4x4(get_feat(d1, "krr"), get_feat(d2, "krr"))

        results[tag] = {
            "n_matrices": int(n),
            "global_mean": eval_metrics(yt, p_glob),
            "slot_mean_4x4": eval_metrics(yt, p_slot),
            "marginal_bliss_nofeat": eval_metrics(yt, p_marg),
            "molformer_ridge_bliss": eval_metrics(yt, p_ridge),
            "molformer_rbfkrr_bliss": eval_metrics(yt, p_krr),
        }

    base_path = os.path.join(OUT_DIR, "baseline_results_v1.json")
    with open(base_path, "w") as f:
        json.dump(
            {
                "ridge_mono_alpha": float(ridge_mono.alpha_),
                "ridge_cell_alpha": float(ridge_cell.alpha_),
                "krr_mono_cfg": {"alpha": best_krr_cfg[0], "gamma": best_krr_cfg[1], "val_mono_rmse": round(best_krr_rmse, 3)},
                "results": results,
            },
            f,
            indent=2,
        )

    print("\n=== BASELINE TABLE ON LOCKED SPLIT (4x4 Full Matrix: RMSE / R2 / PCC) ===")
    hdr = f"{'Split':22s} {'N':>6s} | {'SlotMean':>15s} | {'MargBliss(NoF)':>15s} | {'Ridge+Bliss':>15s} | {'RBFKRR+Bliss':>15s}"
    print(hdr)
    print("-" * len(hdr))
    for tag, res in results.items():
        def fmt(m):
            return f"{m['rmse_4x4']:5.2f} ({m['r2_4x4']:+.3f})"
        print(
            f"{tag:22s} {res['n_matrices']:6d} | "
            f"{fmt(res['slot_mean_4x4']):>15s} | "
            f"{fmt(res['marginal_bliss_nofeat']):>15s} | "
            f"{fmt(res['molformer_ridge_bliss']):>15s} | "
            f"{fmt(res['molformer_rbfkrr_bliss']):>15s}"
        )

    print("\n=== BASELINE TABLE ON LOCKED SPLIT (3x3 Combo Interior Only: RMSE / R2 / PCC) ===")
    print(hdr)
    print("-" * len(hdr))
    for tag, res in results.items():
        def fmt3(m):
            return f"{m['rmse_3x3']:5.2f} ({m['r2_3x3']:+.3f})"
        print(
            f"{tag:22s} {res['n_matrices']:6d} | "
            f"{fmt3(res['slot_mean_4x4']):>15s} | "
            f"{fmt3(res['marginal_bliss_nofeat']):>15s} | "
            f"{fmt3(res['molformer_ridge_bliss']):>15s} | "
            f"{fmt3(res['molformer_rbfkrr_bliss']):>15s}"
        )

    print(f"\nSaved:\n  {manifest_path}\n  {split_parquet_path}\n  {base_path}")


if __name__ == "__main__":
    main()
