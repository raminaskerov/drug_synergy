# 04 — Pretraining Runs (NCI-60 DTP → ALMANAC)

## Setup
- I took ~57k NCI-60 DTP monotherapy drugs as pretraining set and set control ratio as `% growth` (`r = 0.25`). Setting r as 0.25 is wrong  arbitrary and later I realized that there is growth rate published for every cell line.
- First pretraining version of DeepSynBa ( accidentally having one hidden layer in prediction heads made training efficient and act like ablation of deepness)`scripts/04b_train_dsb_12m.py`. Tried both Molformer (`12.1M`) and  ECFP4(`12.4M`). And borrowed KDE weighted Loss to downweight non effective drug mass on DTP.
-  And trained one adjusted version. Believed it will work but unfortunately was bad at every split `scripts/04c_train_decoupled_5h.py` (`4.7M`). It was using only monotherapy prediction heads on pretraining and used DTP+ALMANAC monotherapy data for it. And specifically for synergy prediction, it only used inner 3x3 part of matrix and all pretrained network was freezed in fine tuning, only synergy related prediction heads were changing. Additionally, bias terms were excluded and drugs were not affecting each other's monotherapy effect unlike original version. Interestingly, it's pretrained version got highest correlation (R² ~ 0.4, r ~ 0.68) on that LDO split when applied NNLS. While being worst at raw from (probably due to fine tuning inefficiencies). 
-  Checkpoints are in `checkpoints/dsb_40m/` and `checkpoints/dsb_12m_and_decoupled/` (gitignored). I used them to see how drug encodings become biology aligned as training goes. 

## Summary Across Pretraining Variants (`RMSE / r`, ALMANAC 4×4)
Sources: `results/dsb_40m_suite_summary.json`, `results/locked_rep_approx_256d_results.csv`

| Variant (RMSE/pearson) | LPO | LCO | LODO | LDO |
| :--- | :---: | :---: | :---: | :---: |
|  DeepSynBa `40.9M`  | 8.37 / 0.942 | 11.97 / 0.853 | 21.89 / 0.639 | 29.58 / 0.390 |
| Pretrain `40.9M` + Bliss (no FT) | 25.37 / 0.414 | 25.03 / 0.312 | 29.44 / 0.395 | 32.73 / 0.372 |
| Pretrain `40.9M` + Free FT (ep 17) | 8.77 / 0.936 | 15.30 / 0.746 | 20.82 / 0.678 | 27.93 / 0.466 |
| Pretrain `40.9M` + Anchor FT (ep 17) | 8.99 / 0.933 | 16.05 / 0.718 | 20.97 / 0.672 | 28.06 / 0.461 |
| Pretrain `12.1M` MoLFormer + FT (ep 5) | 10.54 / 0.908 | 14.57 / 0.783 | 20.61 / 0.684 | 27.74 / 0.487 |
| Pretrain `12.4M` ECFP4 + FT (ep 22) | 8.62 / 0.938 | 12.40 / 0.843 | 20.86 / 0.670 | 27.91 / 0.445 |
| Decoupled 5-Head (`4.7M`, frozen mono) | 16.48 / 0.765 | 17.19 / 0.691 | 23.93 / 0.539 | 29.89 / 0.367 |
| Pretrain `40.9M` Free FT **+ NNLS** | 8.77 / 0.936 | 11.75 / 0.865 | 19.42 / 0.720 | 26.12 / 0.532 |

## Notes
- **Assay shift (`DTP ↔ ALMANAC`):** Zero-shot transfer is noisy (`25.37`) largely because even on the 77 overlapping molecules, DTP and ALMANAC agree only moderately (`r = 0.481`, cell `r = 0.397`, potency `r = 0.552`). And purging those samples worsened the situation. 
- **Pretraining effect:** Native `Pretrain+FT` beat scratch `Normal DSB` on `LDO` (`27.93` vs `29.58`) and `LODO` (`20.82` vs `21.89`) across both MoLFormer and ECFP4, and kept the 256-d encoder from turning into a 71-drug ALMANAC lookup table (spearman `ρ(Z, Bio_tr) = +0.05` vs `+0.38`), at the cost of worse `LCO` (`15.30` vs `11.97`). I think this may be mitigated with including data from sources like PRISM and GDSC - they have higher cell diversity
- **Pretrain + NNLS:** Cell-GEX NNLS recovered `LCO` (`15.30 → 11.75`, `r 0.865`) and MoLFormer NNLS improved `LDO` (`27.93 → 26.12`), though scratch `Normal DSB + NNLS` (`25.51`) stayed slightly ahead on `LDO`.
- **Weight Space programming (not included):** I tried it with Gemini Neon on high effort. It adjusted hill bias/gain. This lowered RMSE on my adjusted pretraining model (`30.51 → 28.07`), but made ranking worse `r` (`0.407 → 0.392`), so those scripts were left out. 
