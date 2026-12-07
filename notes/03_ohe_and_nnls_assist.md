# 03 — OHE Runs & 256-d Simplex NNLS

## Scripts & Local Checkpoints (`checkpoints/`, gitignored)
I tried to implement original scripts and have saved weights on some checkpoints to be able to do mechanistic interpretability research on how things change as training goes.
- **DeepSynBa (`40.94M`):** `scripts/04_train_dsb_40m_suite.py` → `checkpoints/dsb_40m/normal_dsb_best.pt` (ep 16).
- **OHE DSB (`40.54M`):** `scripts/05_train_dsb_40m_ohe.py` → `checkpoints/dsb_40m/ohe_ohe_best_val_lodo.pt` (ep 40, `101-d` drug OHE + `60-d` cell OHE).
- **DD-PRiSM:** `scripts/07_ddprism/` → `checkpoints/ddprism/*_best.pt` + `local_model_defs.py`.
- **Simplex NNLS eval:** `scripts/06_eval_dsb_nnls_256d.py` → `results/locked_rep_approx_256d_results.csv`, `results/nnls_decomposition_summary.json`.
- **Data path:** All scripts read external raw data via `SYN_DATA_DIR` (defaults to the repo's parent directory).

**Important details:**
1. In first training run, some of positive Hill parameters (`h1, h2, sigma, alpha`) had dead-ReLU collapse; With AI recommendation, I decided to swap those 4 to `Softplus` and this worked.
2. `drug_cell_agg` expects `cat([cell, drug])`, not `[drug, cell]`. 
3. Subtracting the train mean before unconstrained `nnls()` puts `1` in the nullspace and collapses weights to uniform Train-Mean (`N_eff ≈ 65/71`). Simplex NNLS avoided this (`w ≥ 0, ∑w = 1`, giving `N_eff = 5.3/71` drugs, `7.2/44` cells).

## DD-PRiSM All S1 / S2 OHE Combinations (`RMSE / R² / r`)
Sources: `results/ddprism_stage1_mono_metrics.csv`, `results/ddprism_stage2_comb_metrics.csv`

I should have ablate features in my pretraining also but DD-PRISM OHE already gives evidence. Even though splits are different.

| Stage 2 Variant | LPO | LCO | LODO | LDO | LDCO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Global Mean | `0.212 / 0.00 / —` | `0.202 / 0.00 / —` | `0.208 / 0.00 / —` | `0.203 / 0.00 / —` | `0.200 / -0.01 / —` |
| Real S1 + Bliss (no S2) | `0.148 / 0.51 / 0.743` | `0.154 / 0.42 / 0.721` | `0.163 / 0.39 / 0.629` | `0.193 / 0.09 / 0.412` | `0.192 / 0.07 / 0.415` |
| Real S1 + Real S2 | `0.093 / 0.81 / 0.901` | `0.137 / 0.54 / 0.765` | `0.153 / 0.46 / 0.693` | `0.196 / 0.06 / 0.441` | `0.198 / 0.01 / 0.444` |
| Real S1 + OHE S2 | `0.075 / 0.87 / 0.936` | `0.128 / 0.60 / 0.800` | `0.159 / 0.41 / 0.678` | `0.214 / -0.12 / 0.407` | `0.201 / -0.02 / 0.380` |
| OHE S1 + OHE S2 | `0.092 / 0.81 / 0.903` | `0.126 / 0.61 / 0.783` | `0.176 / 0.28 / 0.588` | `0.227 / -0.26 / 0.110` | `0.233 / -0.37 / 0.358` |

Ablating features in pretraining hurt unseen drug performance. By the way, even Real DD-PRISM is below best baseline on unseen drugs. With 0.4 pearson correlation and no significant variance explanation (Baseline was like ~0.6 on pearson). 

## Encoding Check (Normal DSB vs OHE DSB)
Both align similarly with training-drug biology at the 256-d layer (`ρ(Z, Bio) = +0.38` vs `+0.39`), since `71 << 768` lets a single linear layer act like a lookup table. Feeding an unseen drug into `Normal DSB` on `LDO`:
- Native `E(x_new)`: `29.59 / R² -0.054 / r 0.390`
- Exact 70-d train-span projection `E(P_span x_new)` (unconstrained `±` weights): `30.02 / -0.085 / 0.377`
- 256-d Simplex `∑ w_j E(x_j)` (after ReLU): `25.51 / +0.217 / 0.544`