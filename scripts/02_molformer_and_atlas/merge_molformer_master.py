#!/usr/bin/env python3
"""
Merges the 5 RDKit-canonicalized + deterministic (`Chem.MolToSmiles(mol, canonical=True)`,
`deterministic_eval=True, seed=42`) Kaggle CPU shards
(`master_shard_{1..5}_of_5_molformer_fp32.npz`) + `rdkit_canonical_map.parquet`
into ONE 100% clean, reproducible master lookup store (keyed by `raw_smiles`,
zero mixing with legacy stochastic or non-canonicalized caches!):
  DATA_DIR/all_drugs_molformer_master.npz
  DATA_DIR/all_drugs_molformer_catalog.parquet
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

import os
DATA_DIR = Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[2].parent))
KAGGLE_OUT = DATA_DIR / "kaggle_outputs/molformer_embed"
CAT_PATH = DATA_DIR / "kaggle_jobs/molformer_embed/all_pharma_smiles_catalog.csv"
VIS_PATH = DATA_DIR / "visualizer/cache/all_drugs_molformer.npz"
OUT_NPZ = DATA_DIR / "all_drugs_molformer_master.npz"
OUT_PARQUET = DATA_DIR / "all_drugs_molformer_catalog.parquet"
N_SHARDS = 5


def main():
    # 1. Verify all 5 shard summaries
    summaries = sorted(KAGGLE_OUT.rglob("embed_summary_shard_*.json"))
    assert len(summaries) == N_SHARDS, f"Expected {N_SHARDS} shard summaries under {KAGGLE_OUT}, found {len(summaries)}"
    print("=== RDKit-Canonical + Deterministic Shard Summaries ===")
    for sp in summaries:
        s = json.loads(sp.read_text())
        print(
            f"  shard {s['shard_num']}/{s['n_shards']} | raw={s['n_raw_rows']:6,d} (uniq={s['n_unique_embedded']:6,d}, changed={s['n_changed_by_canon']:5,d}) "
            f"| b64_vs_b32={s['det_b64_vs_b32_max_diff']:.2e} "
            f"| leg_med_cos={s['legacy_raw_anchor_64_median_cos']:.5f} "
            f"| canon_min_cos={s['anchor_64_canon_vs_raw_min_cos']:.4f} "
            f"| {s['drugs_per_sec']:4.1f} drugs/s ({s['embed_sec']/60:.1f} min)"
        )
        assert s["rdkit_canonicalized_before_embed"] is True
        assert s["deterministic_eval"] is True and s["det_seed"] == 42
        assert s["det_b64_vs_b32_max_diff"] < 1e-4

    # 2. Load all 5 shards & verify cross-shard bit-tight identity on anchor_64_det
    npz_files = sorted(KAGGLE_OUT.rglob("master_shard_*_of_5_molformer_fp32.npz"))
    assert len(npz_files) == N_SHARDS, f"Expected {N_SHARDS} shard npz files, found {len(npz_files)}"

    emb_map = {}
    embed_smi_map = {}
    ref_anchor = None
    max_cross_shard_diff = 0.0
    for nf in npz_files:
        z = np.load(nf, allow_pickle=True)
        anc = z["anchor_64_det"].astype(np.float32)
        if ref_anchor is None:
            ref_anchor = anc
        else:
            d = float(np.abs(anc - ref_anchor).max())
            max_cross_shard_diff = max(max_cross_shard_diff, d)
            assert d < 1e-5, f"Cross-shard determinism mismatch in {nf.name}: max_diff={d}"

        for raw_s, emb_s, e in zip(z["smiles"], z["embedded_smiles"], z["embeddings"]):
            raw_s = str(raw_s).strip()
            assert raw_s not in emb_map, f"Duplicate raw SMILES across shards: {raw_s}"
            emb_map[raw_s] = e.astype(np.float32)
            embed_smi_map[raw_s] = str(emb_s).strip()
        print(f"  Loaded {nf.name:44s}: {len(z['smiles']):6,d} rows")

    print(f"\nCross-shard 64-anchor max |shard_i - shard_1| = {max_cross_shard_diff:.6e} (PASSED < 1e-5!)")

    # Verify cross-shard consistency for duplicate canonical SMILES appearing in different raw notations
    canon_seen = {}
    max_alias_diff = 0.0
    n_aliases = 0
    for raw_s, can_s in embed_smi_map.items():
        if can_s in canon_seen:
            d = float(np.abs(emb_map[raw_s] - canon_seen[can_s]).max())
            max_alias_diff = max(max_alias_diff, d)
            n_aliases += 1
        else:
            canon_seen[can_s] = emb_map[raw_s]
    print(f"Cross-alias canonical identity ({n_aliases:,} Kekule/raw aliases): max |diff| = {max_alias_diff:.6e}")
    assert max_alias_diff < 1e-4, f"Canonical alias mismatch! max_alias_diff={max_alias_diff}"

    cat = pd.read_csv(CAT_PATH)
    expected_smiles = set(cat["smiles"].astype(str).str.strip())
    got_smiles = set(emb_map.keys())
    assert got_smiles == expected_smiles, (
        f"SMILES mismatch! missing={len(expected_smiles - got_smiles)}, extra={len(got_smiles - expected_smiles)}"
    )
    print(f"Exact 1-to-1 coverage verified: {len(got_smiles):,} unique raw pharmacology SMILES!")

    # 3. Join RDKit canonical/desalted/InChIKey + source catalog + visualizer annotations (metadata only)
    rd_cands = list(KAGGLE_OUT.rglob("rdkit_canonical_map.parquet"))
    assert rd_cands, f"Could not find rdkit_canonical_map.parquet under {KAGGLE_OUT}"
    rd = pd.read_parquet(rd_cands[0])

    zv = np.load(VIS_PATH, allow_pickle=True)
    vis_df = pd.DataFrame({
        "smiles": [str(s).strip() for s in zv["smiles"]],
        "vis_name": [str(x) for x in zv["names"]],
        "vis_moa": [str(x) for x in zv["moa"]],
        "in_almanac_vis": zv["in_almanac"].astype(bool),
        "in_prism_vis": zv["in_prism"].astype(bool),
        "in_gdsc_vis": zv["in_gdsc"].astype(bool),
    }).drop_duplicates(subset=["smiles"])

    smiles_ordered = sorted(emb_map.keys())
    embs_mat = np.stack([emb_map[s] for s in smiles_ordered], axis=0).astype(np.float32)
    assert np.isfinite(embs_mat).all(), "NaN/Inf detected in master matrix!"

    meta_df = pd.DataFrame({
        "row_idx": np.arange(len(smiles_ordered), dtype=np.int32),
        "smiles": smiles_ordered,
        "embedded_smiles": [embed_smi_map[s] for s in smiles_ordered],
    })
    meta_df = meta_df.merge(rd, on="smiles", how="left")
    meta_df = meta_df.merge(cat, on="smiles", how="left")
    meta_df = meta_df.merge(vis_df, on="smiles", how="left")
    meta_df["sources"] = meta_df["sources"].fillna("visualizer_cache")

    np.savez_compressed(
        OUT_NPZ,
        smiles=meta_df["smiles"].to_numpy(dtype=object),
        embedded_smiles=meta_df["embedded_smiles"].to_numpy(dtype=object),
        canonical_smiles=meta_df["canonical_smiles"].fillna("").to_numpy(dtype=object),
        desalted_smiles=meta_df["desalted_smiles"].fillna("").to_numpy(dtype=object),
        parent_inchikey=meta_df["parent_inchikey"].fillna("").to_numpy(dtype=object),
        sources=meta_df["sources"].to_numpy(dtype=object),
        embeddings=embs_mat,
        deterministic_seed=np.int32(42),
        rdkit_canonicalized=np.bool_(True),
        anchor_64_det=ref_anchor,
    )
    meta_df.to_parquet(OUT_PARQUET, index=False)

    print(f"\nSaved CLEAN RDKit-canonical + deterministic master embeddings: {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1e6:.1f} MB) shape={embs_mat.shape}")
    print(f"Saved CLEAN master catalog:                                    {OUT_PARQUET} ({OUT_PARQUET.stat().st_size / 1e6:.1f} MB) rows={len(meta_df):,}")
    print(f"RDKit valid: {int(meta_df['rdkit_valid'].fillna(False).sum()):,} | Unique canonical: {meta_df['canonical_smiles'].replace('', np.nan).nunique():,} | Unique desalted parents: {meta_df['desalted_smiles'].replace('', np.nan).nunique():,}")


if __name__ == "__main__":
    main()
