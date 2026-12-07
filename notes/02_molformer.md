# 02 — MoLFormer Embeddings, Drug Space & Activity Cliffs

## Embedding Scripts
In `scripts/02_molformer_and_atlas/`:
- `build_smiles_manifest.py` — collects `62,068` compounds across NCI-60 DTP (`57,463`), PRISM1/2, GDSC, DeepDDS/O'Neil, and ALMANAC.
- `apply_desalt_patch.py` — I decided to exclude salts since they are not there when drug interacts with its target.
- `merge_molformer_master.py` — merges sharded `768-d` embeddings into `all_drugs_molformer_master.npz` (excluded from git by size).

**Important detail about MolFormer:** `ibm/MoLFormer-XL-both-10pct` defaults to `deterministic_eval=False`, which redraws random FAVOR+ projection matrices on every forward pass (same SMILES drops to median `cos = 0.971`, worst `0.649`). Set `torch.manual_seed(42)`, initialize `feature_map.orthogonal_random_weights(device)`, and set `feature_map.deterministic = True` on every layer.

## Plot (`potency_selectivity.png`) & Activity Cliffs
Scripts: `build_clean_drug_space_atlas.py`, `analyze_activity_cliffs.py` · Stats: `results/clean_drug_space_atlas_stats.json`, `results/activity_cliffs_stats.json`

![drugs by dataset and clustering dimensionallity reduction](../full.png)


- ALMANAC is evenly distributed across molformer embedding space. 
- **Activity cliffs (NCI-60 DTP, `1.67B` pairs):** For pairs with MoLFormer `raw cos > 0.95` (`56,881` pairs), only `49.3%` have biological potency cosine `> 0.90` (`68.6% > 0.70`), and `17.9%` have cell-selectivity `r > 0.70`. Though only thing causing this is not activity cliffs but also noise caused by DTP characteristics - most of drugs are not clinically approved and have zero potency.
- **Cells (GEX) vs Drugs (MoLFormer):** As a evidence of gene expression having smoother space - leave-one-cell-out GEX NNLS beats the mean baseline on `51/60` cell lines (`RMSE 14.24` vs `16.01`, `r = 0.844`).