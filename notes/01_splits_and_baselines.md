# 01 — Glossary, Splits & Baselines

## Shorthand Used Here
- **DSB / DDP:** DeepSynBa / DD-PRiSM.
- **GEX:** NCI-60 976-gene landmark expression features.
- **DTP:** NCI-60 Developmental Therapeutics Program monotherapy dataset (~57k compounds).
- **Marginal Bliss:** Feature-free baseline that estimates each drug's single-agent effect from training averages and combines them with Bliss independence.
- **Simplex NNLS:** Non-negative least squares constrained to sum to 1 (`w ≥ 0, ∑w = 1`).
- **S1 / S2:** Stage 1 (monotherapy pretraining) / Stage 2 (combination fine-tuning) in DD-PRiSM.

## Locked ALMANAC Split (`seed=42`)
- **Manifest:** `results/locked_almanac_split_v1.json` (load this directly to reproduce the exact splits).
- **Script:** `scripts/01_build_splits_and_baselines.py`
- **Counts (101 drugs × 60 cells = 274,516 4×4 matrices):**
  - Drugs: `71` train / `10` val / `20` test
  - Cells: `44` train / `6` val / `10` test (`MDA-MB-468` pinned to train because `NCI-60_landmark_gex.csv` maps it to `MDA_N`)
  - Test split sizes: `LPO` `15,342` · `LCO` `17,002` · `LODO` `57,244` · `LDO` `7,437` · `LDCO` `14,426`
- **Leakage purge before pretraining:** Removed `289` DTP NSCs (`110` InChIKey-14 matches + SMILES/name matches to ALMANAC val/test drugs) and all `16` val/test cells. Removed also intersection with ALMANAC training set. This may hurt the training because model may learn cross dataset shift from that data.  

## ALMANAC 4×4 Baselines (`RMSE / r`)
Source: `results/baseline_results_v1.json`

| Baseline | LPO | LCO | LODO | LDO | LDCO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Global Mean | 24.89 / — | 23.05 / — | 27.27 / — | 29.19 / — | 25.61 / — |
| Slot Mean (dose grid) | 21.71 / 0.490 | 20.25 / 0.482 | 23.62 / 0.505 | 25.16 / 0.523 | 22.05 / 0.510 |
| Marginal Bliss (no feat) | 10.80 / 0.901 | 14.92 / 0.771 | 18.82 / 0.728 | 23.87 / 0.592 | 20.23 / 0.613 |
| MoLFormer Ridge + Bliss | 10.80 / 0.901 | 13.94 / 0.805 | 18.52 / 0.739 | 23.49 / 0.611 | 19.57 / 0.646 |
| MoLFormer RBF-KRR + Bliss | 10.80 / 0.901 | 13.94 / 0.805 | 18.43 / 0.735 | 23.11 / 0.604 | 19.75 / 0.640 |

And to be honest about baselines vs models: Models are predicting responses on doses spanning 5 orders of magnitude while baselines are given slots (already have cue about which dose is going to be potent - third one)