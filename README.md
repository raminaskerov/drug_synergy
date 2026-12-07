# Drug synergy prediction and OHE news
Initially I was thinking that what was missing was richer representations, so I planned to add more monotherapy data and build a fancy model that learns from it. But after reading the OHN paper, my interest changed. Those complicated models just refuse to use features and get worse than baselines on LCO and LDO settings — I find this intriguing and wasteful. Diagnosis: poor data diversity makes models turn features into arbitrary IDs, and with strong tensor factorization capabilities they predict all known entities well while doing worse than baselines when one of the entities is unknown. I tested this on DSB and DD-PRiSM:

**DeepSynBa (ALMANAC, `% growth` scale):**

| Model (`RMSE / r`) | LPO | LCO | LODO | LDO | LDCO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Marginal Bliss | 10.80 / 0.901 | 14.92 / 0.771 | **18.82 / 0.728** | **23.87 / 0.592** | **20.23 / 0.613** |
| Normal DSB | 8.37 / 0.942 | **11.97 / 0.853** | 21.89 / 0.639 | 29.58 / 0.390 | 22.87 / 0.518 |
| OHE DSB | **7.92 / 0.948** | 13.37 / 0.823 | 22.09 / 0.631 | 29.13 / 0.378 | 23.74 / 0.478 |

**DD-PRiSM (ALMANAC 46-cell multi-omics split, `[0, 1]` viability scale):**

| Model (`RMSE / r`) | LPO | LCO | LODO | LDO | LDCO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Global Mean | 0.212 / — | 0.202 / — | 0.208 / — | 0.203 / — | 0.200 / — |
| DD-PRiSM | 0.093 / 0.901 | 0.137 / 0.765 | **0.153 / 0.693** | **0.196 / 0.441** | **0.198 / 0.444** |
|  DD-PRiSM (normal pretraining + OHE fine-tuning) | **0.075 / 0.936** | **0.128 / 0.800** | 0.159 / 0.678 | 0.214 / 0.407 | 0.201 / 0.380 |

I decided to look closer at the problem and basically thought that models struggle on a basic thing — representing an unseen drug as a composite of others. What I wanted to do corresponded to NNLS, so we looked at this approach's upper limit by applying it to `y` (cell potency vectors, 1×60 — using the other drugs to express the held-out drug) and got 0.921 R². In contrast, NNLS using feature vectors got 0.195 R² and 0.336 cell-centered Pearson correlation, hardly beating the mean baseline. This was due to chem → biology activity cliffs where similar drugs' activity differs very much (half of the pairs with cos > 0.95 have less than 0.90 cosine similarity on biological potency). In contrast, using only cell features gave better results because unlike MoLFormer embeddings, GEX is smoother and aligns with biology better. Achieving better predictive performance on unseen entities required more complex warping of space or different features.

![Chemical Smoothness vs NCI-60 Potency and Cell Selectivity in MoLFormer Space](potency_selectivity.png)

As figure shows, there is some clustering in terms of biological properties such as potency and selectivity but not as clean as chemical properties (aromatic atom fraction)
After realizing that tensor completion is quite different from finding a universal space warping from drug and cell features to viability — and models are doing the first one pretty well — I thought models are struggling to put a new entity into the right place in the tensor to fill it correctly. Before training anything, I wanted to test this simple idea despite activity cliffs in drug space. Results of NNLS over DSB drug/cell encodings:

| Model (`RMSE / r`) | LPO | LCO | LODO | LDO | LDCO |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Marginal Bliss | 10.80 / 0.901 | 14.92 / 0.771 | **18.82 / 0.728** | **23.87 / 0.592** | **20.23** / 0.613 |
| DeepSynBa + NNLS | 8.37 / 0.942 | **11.92 / 0.855** | 19.11 / 0.726 | 25.51 / 0.544 | 20.68 / **0.619** |
| OHE DeepSynBa + NNLS | **7.92 / 0.948** | 12.50 / 0.852 | 19.56 / 0.723 | 26.25 / 0.545 | 21.40 / **0.619** |

Both version's performance improved and beat even my pretrained DeepSynBa version even on LDO and LODO splits (those pretrained version were better on LDO and LODO while worse on LPO and LCO). I had tried pretraining on larger cell monotherapy data to anchor drug encodings to MoLFormer features (I chose only the NCI-60 DTP dataset because of time constraints), because I had hypothesis that these drug encodings are just arbitrary IDs rather than structured representations, I did not expect much this working (that's why I decided to do pretraining - to make model aligned to features). But unexpectedly for me, even in OHE version, results were improved.

And looking to encodings, things were a bit clearer. At the 256-d encoder layer, original and OHE DeepSynBa stay aligned with biology (`ρ ≈ 0.38`) instead being arbitrary IDs as I assumed. Pretrained version had alignment with drug features (`ρ ≈ 0.57`) and almost no relationship to biological features (`ρ ≈ 0.05`) - that's why NNLS gave smaller improvement when I apply it to pretrained version. And this may prove in interesting way that the pretraining worked - with higher drug diversity, model may use features. Although in our case, features appear to be not that helpful and directs attention to the richer representation direction. But with higher diversity as prerequisite this time.

My conclusion is that it may not prove that there is no recipe taking you from chemical features to biological ones but it shows hard limitations of SMILES derived features. But additions like cell's chemical features, especially pathways or features of proteins that matters for drug's mechanism of action may help overcome this limitation. 
And my basic idea of patching unseen drug problem with seen ones before using model's complicated warping did not work as much I expected. Perhaps improving understanding with mechanistic interpretability would give better idea about which part of the model needs to be patched and how. 


---

## Additional Notes
- [01 — Glossary, Splits & Baselines](notes/01_splits_and_baselines.md)
- Details about splits
- [02 — MoLFormer, Drug Atlas & Activity Cliffs](notes/02_molformer_and_atlas.md)
- Properties of raw MolFormer features
- [03 — OHE Ablations & 256-d Simplex NNLS](notes/03_ohe_and_nnls_assist.md)
- [04 — Pretraining Notes (NCI-60 DTP → ALMANAC)](notes/04_pretraining_notes.md)

## References
Çandır, E. B., Kuru, H. İ., Rattray, M., Çiçek, A. E., & Tastan, O. (2026). One-hot news: drug synergy models shortcut molecular features. Bioinformatics (Oxford, England), 42(3), btag040. https://doi.org/10.1093/bioinformatics/btag040

Halil Ibrahim Kuru, Haoting Zhang, Magnus Rattray, Carl Henrik Ek, A Ercument Cicek, Oznur Tastan, Marta Milo, DeepSynBa: actionable drug combination prediction with complete dose-response profiles, Bioinformatics, Volume 42, Issue 7, July 2026, btag416, https://doi.org/10.1093/bioinformatics/btag416

Iljung Jin, Songyeon Lee, Martin Schmuhalek, Hojung Nam, DD-PRiSM: a deep learning framework for decomposition and prediction of synergistic drug combinations, Briefings in Bioinformatics, Volume 26, Issue 1, January 2025, bbae717, https://doi.org/10.1093/bib/bbae717

