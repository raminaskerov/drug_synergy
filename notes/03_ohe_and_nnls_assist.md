# 03 — OHE Runs & 256-d Simplex NNLS

## Scripts & Local Checkpoints (`checkpoints/`, gitignored)
- **Normal DSB (`40.94M`):** `scripts/04_train_dsb_40m_suite.py` → `checkpoints/dsb_40m/normal_dsb_best.pt` (ep 16).
- **OHE DSB (`40.54M`):** `scripts/05_train_dsb_40m_ohe.py` → `checkpoints/dsb_40m/ohe_ohe_best_val_lodo.pt` (ep 40, `101-d` drug OHE + `60-d` cell OHE).
- **DD-PRiSM (`46` multi-omics cells, `[0, 1]` viability):** `scripts/07_ddprism/` → `checkpoints/ddprism/*_best.pt` + `local_model_defs.py`.
- **Simplex NNLS eval (all 5 splits + bilinear `LDCO` + A→D decomposition):** `scripts/06_eval_dsb_nnls_256d.py` → `results/locked_rep_approx_256d_results.csv`, `results/nnls_decomposition_summary.json`.
- **Data path:** All scripts read external raw data via `SYN_DATA_DIR` (defaults to the repo's parent directory).

**Implementation details to remember:**
1. Official DeepSynBa uses `ReLU` on positive Hill parameters (`h1, h2, sigma, alpha`), which causes dead-ReLU collapse; swap those 4 to `Softplus`.
2. `drug_cell_agg` expects `cat([cell, drug])`, not `[drug, cell]`.
3. Subtracting the train mean before unconstrained `nnls()` puts `1` in the nullspace and collapses weights to uniform Train-Mean (`N_eff ≈ 65/71`). Use Simplex NNLS (`w ≥ 0, ∑w = 1`, giving `N_eff = 5.3/71` drugs, `7.2/44` cells).

## DD-PRiSM All S1 / S2 OHE Combinations (`RMSE / R² / r`)
Sources: `results/ddprism_stage1_mono_metrics.csv`, `results/ddprism_stage2_comb_metrics.csv`

| Stage 2 Variant | LPO | LCO | LODO | LDO | LDCO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Global Mean | `0.212 / 0.00 / —` | `0.202 / 0.00 / —` | `0.208 / 0.00 / —` | `0.203 / 0.00 / —` | `0.200 / -0.01 / —` |
| Real S1 + Bliss (no S2) | `0.148 / 0.51 / 0.743` | `0.154 / 0.42 / 0.721` | `0.163 / 0.39 / 0.629` | `0.193 / 0.09 / 0.412` | `0.192 / 0.07 / 0.415` |
| Real S1 + Real S2 | `0.093 / 0.81 / 0.901` | `0.137 / 0.54 / 0.765` | `0.153 / 0.46 / 0.693` | `0.196 / 0.06 / 0.441` | `0.198 / 0.01 / 0.444` |
| Real S1 + OHE S2 | `0.075 / 0.87 / 0.936` | `0.128 / 0.60 / 0.800` | `0.159 / 0.41 / 0.678` | `0.214 / -0.12 / 0.407` | `0.201 / -0.02 / 0.380` |
| OHE S1 + OHE S2 | `0.092 / 0.81 / 0.903` | `0.126 / 0.61 / 0.783` | `0.176 / 0.28 / 0.588` | `0.227 / -0.26 / 0.110` | `0.233 / -0.37 / 0.358` |

`Real S1 + OHE S2` only keeps `LDO r = 0.407` because Stage 1 used real features (`OHE S1 + OHE S2` drops to `0.110`; in Stage 1 monotherapy `UnseenDrug`, `Real S1` gets `r = 0.620` vs `OHE S1` `0.455`).

## Encoding Check (Normal DSB vs OHE DSB)
On the 71 training drugs, `Normal DSB` (`40.9M`) and `OHE DSB` (`40.5M`) both align similarly with training-drug biology at the 256-d layer (`ρ(Z, Bio) = +0.38` vs `+0.39`), since `71 << 768` lets a single linear layer act like a lookup table. Feeding an unseen drug into `Normal DSB` on `LDO`:
- Native `E(x_new)`: `29.59 / R² -0.054 / r 0.390`
- Exact 70-d train-span projection `E(P_span x_new)` (unconstrained `±` weights): `30.02 / -0.085 / 0.377`
- Input Simplex `E(∑ w_j x_j)` (`w ≥ 0, ∑w = 1`, before encoder): `26.35 / +0.164 / 0.540`
- 256-d Simplex `∑ w_j E(x_j)` (after ReLU): `25.51 / +0.217 / 0.544`
