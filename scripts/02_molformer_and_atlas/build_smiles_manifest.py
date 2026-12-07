#!/usr/bin/env python3
"""
Builds a clean, deduplicated SMILES manifest of all unembedded pharmacology drugs
across NCI-60 (GI50 + DTP), NCI-ALMANAC, PRISM (primary + secondary), GDSC (cached),
and DeepDDS/O'Neil, plus a 64-drug anchor check from nci60_20k_molformer.npz.
Outputs into DATA_DIR/kaggle_jobs/molformer_embed/dataset/.
"""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[2].parent))
OUT_DIR = DATA_DIR / "kaggle_jobs/molformer_embed/dataset"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load already-embedded SMILES (exact strings from existing MoLFormer caches)
z20 = np.load(f"{DATA_DIR}/nci60_dtp/full_dtp/nci60_20k_molformer.npz", allow_pickle=True)
zv = np.load(f"{DATA_DIR}/visualizer/cache/all_drugs_molformer.npz", allow_pickle=True)

done_smi = set()
for s in z20["smiles"]:
    s = str(s).strip()
    if s:
        done_smi.add(s)
for s in zv["smiles"]:
    s = str(s).strip()
    if s:
        done_smi.add(s)
print(f"Already embedded exact SMILES: {len(done_smi):,}")

# Collect candidate (smiles, source, ref_id) records
records = []

def add_smi(smi, source, ref_id=""):
    if not isinstance(smi, str):
        return
    # PRISM concatenates replicate/isomer SMILES with ", " — take first non-empty token
    s = smi.split(",")[0].strip()
    if s and s.lower() != "nan":
        records.append((s, source, str(ref_id)))

# 2. Full NCI-60 GI50 drugs (all NSCs with GI50 measurements + SMILES)
gi = pd.read_csv(f"{DATA_DIR}/nci60_dtp/full_dtp/GI50.csv", usecols=["NSC"])
gi_nscs = set(gi["NSC"].dropna().astype(int).unique())
nsc_smi = pd.read_csv(f"{DATA_DIR}/nci60_dtp/full_dtp/nsc_smiles.csv").dropna(subset=["NSC", "SMILES"])
nsc_smi["NSC"] = nsc_smi["NSC"].astype(int)
gi_sub = nsc_smi[nsc_smi["NSC"].isin(gi_nscs)]
for nsc, smi in zip(gi_sub["NSC"].values, gi_sub["SMILES"].values):
    add_smi(str(smi), "nci60_gi50", f"NSC:{nsc}")
print(f"Collected NCI-60 GI50 records: {len(gi_sub):,}")

# 3. NCI-ALMANAC (both almanac_smiles.json and DD-PRiSM config_and_manifest.json)
with open(f"{DATA_DIR}/visualizer/cache/almanac_smiles.json") as f:
    alm_j = json.load(f)
for name, smi in alm_j.items():
    add_smi(smi, "almanac_json", name)

with open(f"{DATA_DIR}/kaggle_outputs/ddprism_audit/unpacked/almanac_local_bundle/config_and_manifest.json") as f:
    ddp_alm = json.load(f)["almanac_drug_smiles"]
for nsc, smi in ddp_alm.items():
    add_smi(smi, "almanac_ddprism", f"NSC:{nsc}")

# 4. PRISM primary & secondary (cleaned first-SMILES)
for tag, fn in [
    ("prism_primary", "primary-screen-replicate-collapsed-treatment-info.csv"),
    ("prism_secondary", "secondary-screen-replicate-collapsed-treatment-info.csv"),
]:
    df = pd.read_csv(f"{DATA_DIR}/prism/{fn}", low_memory=False)
    name_col = "name" if "name" in df.columns else df.columns[0]
    for nm, smi in zip(df[name_col].values, df["smiles"].values):
        add_smi(str(smi), tag, str(nm))

# 5. DeepDDS / O'Neil
dds = pd.read_csv(f"{DATA_DIR}/ohe/DeepDDS/data/smiles.csv")
for nm, smi in zip(dds["name"].values, dds["smile"].values):
    add_smi(str(smi), "deepdds_oneil", str(nm))

# Deduplicate all collected SMILES while aggregating sources
rec_df = pd.DataFrame(records, columns=["smiles", "source", "ref_id"])
agg_df = (
    rec_df.groupby("smiles", as_index=False)
    .agg(
        sources=("source", lambda x: "|".join(sorted(set(x)))),
        ref_id=("ref_id", "first"),
    )
)
print(f"Total unique pharmacology SMILES across all sources: {len(agg_df):,}")

new_df = agg_df[~agg_df["smiles"].isin(done_smi)].copy().reset_index(drop=True)
print(f"NEW SMILES to embed on Kaggle T4: {len(new_df):,}")
print("Breakdown of NEW SMILES by source:")
print(new_df["sources"].value_counts().head(12).to_string())

# 6. Build 64-drug verification anchor from nci60_20k_molformer.npz
rng = np.random.default_rng(42)
anc_idx = np.sort(rng.choice(len(z20["smiles"]), size=64, replace=False))
anc_smiles = [str(z20["smiles"][i]).strip() for i in anc_idx]
anc_embs = z20["embeddings"][anc_idx].astype(np.float32)

# Save dataset files for Kaggle upload
new_df.to_csv(OUT_DIR / "new_drugs_to_embed.csv", index=False)
np.savez_compressed(
    OUT_DIR / "anchor_64.npz",
    smiles=np.array(anc_smiles, dtype=object),
    embeddings=anc_embs,
)
# Also save the complete metadata map locally for clean merging later
agg_df.to_csv(OUT_DIR.parent / "all_pharma_smiles_catalog.csv", index=False)

# Write Kaggle dataset metadata
ds_meta = {
    "title": "PHACE Syn Pharmacology SMILES Queue",
    "id": "raminaskerov/pharma-smiles-molformer-queue",
    "licenses": [{"name": "CC0-1.0"}],
}
(OUT_DIR / "dataset-metadata.json").write_text(json.dumps(ds_meta, indent=2))
print(f"\nWrote Kaggle dataset staging dir: {OUT_DIR}")
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:30s} {p.stat().st_size / 1e6:6.2f} MB")
