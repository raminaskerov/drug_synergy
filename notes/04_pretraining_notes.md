# 04 — Pretraining Runs (NCI-60 DTP → ALMANAC)

## Setup
- Pretraining used ~57k NCI-60 DTP monotherapy drugs (ALMANAC val/test drugs and all 16 val/test cells purged), forward-converted to `% growth` (`r = 0.25`).
- Scripts: `scripts/04_train_dsb_40m_suite.py` (`40.9M` official DSB), `scripts/04b_train_dsb_12m.py` (`12.1M` MoLFormer / `12.4M` ECFP4), `scripts/04c_train_decoupled_5h.py` (`4.7M` Decoupled 5-Head). Checkpoints are in `checkpoints/dsb_40m/` and `checkpoints/dsb_12m_and_decoupled/` (gitignored).

## Summary Across Pretraining Variants (`RMSE / r`, ALMANAC 4×4)
Sources: `results/dsb_40m_suite_summary.json`, `results/locked_rep_approx_256d_results.csv`

| Variant | LPO | LCO | LODO | LDO |
| :--- | :---: | :---: | :---: | :---: |
| Normal DSB `40.9M` (scratch, native) | 8.37 / 0.942 | 11.97 / 0.853 | 21.89 / 0.639 | 29.58 / 0.390 |
| Pretrain `40.9M` + Bliss (no FT) | 25.37 / 0.414 | 25.03 / 0.312 | 29.44 / 0.395 | 32.73 / 0.372 |
| Pretrain `40.9M` + Free FT (ep 17) | 8.77 / 0.936 | 15.30 / 0.746 | 20.82 / 0.678 | 27.93 / 0.466 |
| Pretrain `40.9M` + Anchor FT (ep 17) | 8.99 / 0.933 | 16.05 / 0.718 | 20.97 / 0.672 | 28.06 / 0.461 |
| Pretrain `12.1M` MoLFormer + FT (ep 5) | 10.54 / 0.908 | 14.57 / 0.783 | 20.61 / 0.684 | 27.74 / 0.487 |
| Pretrain `12.4M` ECFP4 + FT (ep 22) | 8.62 / 0.938 | 12.40 / 0.843 | 20.86 / 0.670 | 27.91 / 0.445 |
| Decoupled 5-Head (`4.7M`, frozen mono) | 16.48 / 0.765 | 17.19 / 0.691 | 23.93 / 0.539 | 29.89 / 0.367 |
| Pretrain `40.9M` Free FT **+ NNLS** | 8.77 / 0.936 | 11.75 / 0.865 | 19.42 / 0.720 | 26.12 / 0.532 |

## Notes
- **Assay shift (`DTP ↔ ALMANAC`):** Zero-shot transfer is noisy (`25.37`) largely because even on the 77 overlapping molecules, DTP and ALMANAC agree only moderately (`r = 0.481`, cell `r = 0.397`, potency `r = 0.552`).
- **Pretraining effect:** Native `Pretrain+FT` beat scratch `Normal DSB` on `LDO` (`27.93` vs `29.58`) and `LODO` (`20.82` vs `21.89`) across both MoLFormer and ECFP4, and kept the 256-d encoder from turning into a 71-drug ALMANAC lookup table (`ρ(Z, Bio_tr) = +0.05` vs `+0.38`), at the cost of worse `LCO` (`15.30` vs `11.97`).
- **Pretrain + NNLS:** Cell-GEX NNLS recovered `LCO` (`15.30 → 11.75`, `r 0.865`) and MoLFormer NNLS improved `LDO` (`27.93 → 26.12`), though scratch `Normal DSB + NNLS` (`25.51`) stayed slightly ahead on `LDO`.
- **Pretrained metric check:** Using the Decoupled-5H pretrained 256-d space to compute NNLS weights and applying them directly to ALMANAC training matrices (`NNLS + Bliss`) gave `LDO 22.35 / r 0.683` vs `23.11 / 0.604` with raw MoLFormer.
- **Scalar head calibration (not included):** Post-hoc Hill bias/gain adjustments lowered RMSE on `Decoupled-5H` (`30.51 → 28.07`) by fixing offset, but did not improve ranking `r` (`0.407 → 0.392`), so those scripts were left out.
