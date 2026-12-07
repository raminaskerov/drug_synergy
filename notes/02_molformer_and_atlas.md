# 02 — MoLFormer Embeddings, Drug Space & Activity Cliffs

## Embedding Scripts
In `scripts/02_molformer_and_atlas/`:
- `build_smiles_manifest.py` — collects `62,068` compounds across NCI-60 DTP (`57,463`), PRISM1/2, GDSC, DeepDDS/O'Neil, and ALMANAC.
- `apply_desalt_patch.py` — RDKit canonical SMILES + desalting (keeps largest organic fragment).
- `merge_molformer_master.py` — merges sharded `768-d` embeddings into `all_drugs_molformer_master.npz` (excluded from git by size).

**Important bug to avoid:** `ibm/MoLFormer-XL-both-10pct` defaults to `deterministic_eval=False`, which redraws random FAVOR+ projection matrices on every forward pass (same SMILES drops to median `cos = 0.971`, worst `0.649`). Always seed `torch.manual_seed(42)`, initialize `feature_map.orthogonal_random_weights(device)`, and set `feature_map.deterministic = True` on every layer.

## Plot (`potency_selectivity.png`) & Activity Cliffs
Scripts: `build_clean_drug_space_atlas.py`, `analyze_activity_cliffs.py` · Stats: `results/clean_drug_space_atlas_stats.json`, `results/activity_cliffs_stats.json`

- **MoLFormer linear `R²` across 57k DTP compounds:** aromatic atom fraction `0.928` vs potency `pGI50` `0.312` vs cell selectivity `std(GI50)` `0.181`.
- **Activity cliffs (NCI-60 DTP, `1.67B` pairs):** For pairs with MoLFormer `raw cos > 0.95` (`56,881` pairs), only `49.3%` have biological potency cosine `> 0.90` (`68.6% > 0.70`), and `17.9%` have cell-selectivity `r > 0.70`.
- **ALMANAC (`101` drugs):** Among the `12` pairs with `raw cos > 0.95`, `50.0%` have raw bio cosine `> 0.90` (`16.7%` centered `> 0.90`).
- **Cells (GEX) vs Drugs (MoLFormer):** Leave-one-cell-out GEX NNLS beats the mean baseline on `51/60` cell lines (`RMSE 14.24` vs `16.01`, `r = 0.844`).
