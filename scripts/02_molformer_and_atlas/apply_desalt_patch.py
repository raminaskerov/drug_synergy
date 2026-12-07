#!/usr/bin/env python3
"""
Applies the verified Kaggle CPU safe-desalt patch (`desalted_patch_molformer_fp32.npz` +
`desalt_audit.parquet`) to `DATA_DIR/all_drugs_molformer_master.npz` and
`DATA_DIR/all_drugs_molformer_catalog.parquet` after enforcing `< 1e-5` bit-tight
anchor match on `anchor_64_det`.
"""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[2].parent))
PATCH_DIR = DATA_DIR / "kaggle_outputs/molformer_desalt_patch"
MASTER_NPZ = DATA_DIR / "all_drugs_molformer_master.npz"
MASTER_PQ = DATA_DIR / "all_drugs_molformer_catalog.parquet"


def main():
    summary = json.loads((PATCH_DIR / "desalt_summary.json").read_text())
    print("=== Desalt Patch Summary ===")
    print(json.dumps(summary, indent=2))

    patch_npz = np.load(PATCH_DIR / "desalted_patch_molformer_fp32.npz", allow_pickle=True)
    audit_df = pd.read_parquet(PATCH_DIR / "desalt_audit.parquet")

    master_npz = np.load(MASTER_NPZ, allow_pickle=True)
    cat = pd.read_parquet(MASTER_PQ)

    # 1. Strict bit-tight verification on anchor_64_det
    anc_diff = float(np.abs(patch_npz["anchor_64_det"] - master_npz["anchor_64_det"]).max())
    print(f"\nAnchor 64 max |patch - master| = {anc_diff:.6e}")
    assert anc_diff < 1e-5, f"Anchor mismatch! anc_diff={anc_diff}"

    # 2. Build map: safe_desalted_smiles -> float32[768]
    des_emb_map = {
        str(s).strip(): e.astype(np.float32)
        for s, e in zip(patch_npz["safe_desalted_smiles"], patch_npz["embeddings"])
    }
    audit_map = audit_df.set_index("smiles").to_dict(orient="index")

    embs = master_npz["embeddings"].astype(np.float32).copy()
    embedded_smiles = [str(s) for s in master_npz["embedded_smiles"]]
    raw_smiles = [str(s) for s in master_npz["smiles"]]
    desalt_actions = ["single_frag_or_invalid"] * len(raw_smiles)

    n_patched = 0
    shifts = []
    almanac_log = []
    sources = cat["sources"].astype(str).tolist()
    ref_ids = cat["ref_id"].astype(str).tolist()

    for i, rs in enumerate(raw_smiles):
        info = audit_map.get(rs)
        if info is None:
            continue
        desalt_actions[i] = info["desalt_action"]
        if info["changed"]:
            new_smi = str(info["safe_desalted_smiles"]).strip()
            new_vec = des_emb_map[new_smi]
            old_vec = embs[i]
            cos = float(np.dot(old_vec, new_vec) / (np.linalg.norm(old_vec) * np.linalg.norm(new_vec) + 1e-12))
            shifts.append(cos)
            embs[i] = new_vec
            embedded_smiles[i] = new_smi
            n_patched += 1
            if "almanac" in sources[i]:
                almanac_log.append((ref_ids[i], info["desalt_action"], cos, info["canonical_smiles"], new_smi))
        elif "almanac" in sources[i]:
            almanac_log.append((ref_ids[i], info["desalt_action"], 1.0, info["canonical_smiles"], info["safe_desalted_smiles"]))

    assert np.isfinite(embs).all(), "NaN/Inf after patching!"
    print(f"\nPatched {n_patched:,} salted rows with safe desalted parent embeddings.")
    if shifts:
        arr = np.array(shifts)
        print(f"Cosine(salted vs desalted): min={arr.min():.4f}, p10={np.percentile(arr,10):.4f}, median={np.median(arr):.4f}, mean={arr.mean():.4f}")

    # Verify cross-alias identity across ALL identical embedded_smiles (including newly desalted salt twins!)
    seen = {}
    max_alias_diff = 0.0
    n_twins = 0
    for i, es in enumerate(embedded_smiles):
        if es in seen:
            d = float(np.abs(embs[i] - seen[es]).max())
            max_alias_diff = max(max_alias_diff, d)
            n_twins += 1
        else:
            seen[es] = embs[i]
    print(f"Post-desalt identical embedded_smiles twins ({n_twins:,}): max |diff| = {max_alias_diff:.6e}")
    assert max_alias_diff < 1e-4, f"Twin mismatch! max_alias_diff={max_alias_diff}"

    print(f"\n=== ALMANAC Multi-Fragment Audit ({len(almanac_log)} rows) ===")
    for rid, act, cos, old_s, new_s in almanac_log:
        print(f"  {rid:30s} | {act:24s} | cos={cos:.4f} | {old_s[:34]} -> {new_s[:34]}")

    # Save updated master NPZ & catalog parquet
    cat["embedded_smiles"] = embedded_smiles
    cat["desalt_action"] = desalt_actions

    np.savez_compressed(
        MASTER_NPZ,
        smiles=master_npz["smiles"],
        embedded_smiles=np.array(embedded_smiles, dtype=object),
        canonical_smiles=master_npz["canonical_smiles"],
        desalted_smiles=master_npz["desalted_smiles"],
        parent_inchikey=master_npz["parent_inchikey"],
        sources=master_npz["sources"],
        embeddings=embs,
        deterministic_seed=np.int32(42),
        rdkit_canonicalized=np.bool_(True),
        safe_desalted=np.bool_(True),
        anchor_64_det=master_npz["anchor_64_det"],
    )
    cat.to_parquet(MASTER_PQ, index=False)
    print(f"\nUpdated {MASTER_NPZ} ({MASTER_NPZ.stat().st_size/1e6:.1f} MB) and {MASTER_PQ} ({MASTER_PQ.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
