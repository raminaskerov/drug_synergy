#!/usr/bin/env python3
"""
Comprehensive Local CPU Evaluation for DD-PRiSM Purged + OHE Audit.
Evaluates:
  1. Stage-1 Monotherapy (real_s1 vs ohe_s1, pretrain & finetune) + zero-ML baselines
     across all ALMANAC splits: val, UnseenPair, UnseenCellLine, UnseenDrug, UnseenBoth.
  2. Stage-1 Mid-training generalization trajectories (ep000_init .. ep040 + best)
     for real_s1_pretrain and ohe_s1_pretrain.
  3. Stage-2 Combination Viability (all 4 variants: real_s1__real_s2, real_s1__ohe_s2,
     ohe_s1__attn_s2, ohe_s1__ohe_s2) + zero-ML / Stage-1-only Bliss & IDA baselines
     + TrueMono Oracle Bliss & IDA across val, UnseenPair, UnseenCellLine,
     UnseenDrug1, UnseenDrug2, UnseenBoth.
  4. Derived Bliss Synergy evaluation (S = v1*v2 - v_comb) on matched monotherapy rows.
"""
import os
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

DATA_DIR = Path(os.environ.get("SYN_DATA_DIR", Path(__file__).resolve().parents[2].parent))
BASE = DATA_DIR / "kaggle_outputs/ddprism_audit/unpacked"
BUNDLE = BASE / "almanac_local_bundle"
CKPTS = BASE / "checkpoints"
OUT_DIR = Path(__file__).resolve().parents[2] / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BUNDLE))
from local_model_defs import DDPRiSMCombination, load_monotherapy_checkpoint


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]
    n = int(len(y_true))
    if n < 2:
        return {"n": n, "rmse": np.nan, "mae": np.nan, "pcc": np.nan, "spearman": np.nan, "r2": np.nan}
    diff = y_pred - y_true
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else np.nan
    pcc = float(pearsonr(y_true, y_pred)[0]) if (np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12) else np.nan
    rho = float(spearmanr(y_true, y_pred)[0]) if (np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12) else np.nan
    return {"n": n, "rmse": rmse, "mae": mae, "pcc": pcc, "spearman": rho, "r2": r2}


@torch.no_grad()
def predict_stage1_df(model, union_to_compact, df: pd.DataFrame, feat: dict, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    cell_to_u = feat["cell_to_union_idx"]
    drug_to_u = feat["alm_drug_to_union_idx"]
    alm_drugs = feat["alm_all_drugs"]
    alm_drug_to_fp_row = {int(nsc): i for i, nsc in enumerate(alm_drugs)}

    cell_u = np.array([cell_to_u[c] for c in df["CELLNAME"].tolist()], dtype=np.int64)
    drug_nsc = df["NSC"].astype(int).tolist()
    doses = df["CONCENTRATION"].values.astype(np.float32)

    if model.drug_mode == "ohe":
        drug_idx = np.array([union_to_compact[drug_to_u[nsc]] for nsc in drug_nsc], dtype=np.int64)
    else:
        drug_fp_rows = np.array([alm_drug_to_fp_row[nsc] for nsc in drug_nsc], dtype=np.int64)
        fp_table = feat["almanac_drug_fp"].float()

    if model.cell_mode == "ohe":
        eye_c = torch.eye(model.n_cells, dtype=torch.float32)
    else:
        cell_table = feat["cell_kegg_mat_union"].float()

    preds = np.empty(len(df), dtype=np.float32)
    for start in range(0, len(df), batch_size):
        end = min(start + batch_size, len(df))
        cu = torch.from_numpy(cell_u[start:end])
        c_in = eye_c[cu] if model.cell_mode == "ohe" else cell_table[cu]
        if model.drug_mode == "ohe":
            d_in = torch.from_numpy(drug_idx[start:end])
        else:
            d_in = fp_table[torch.from_numpy(drug_fp_rows[start:end])]
        dose_t = torch.from_numpy(doses[start:end])
        out = model(c_in, d_in, dose_t).squeeze(-1).cpu().numpy()
        preds[start:end] = out
    return preds


@torch.no_grad()
def predict_stage2_split(model: DDPRiSMCombination, s2_mode: str, df: pd.DataFrame,
                         s1_outputs: dict, feat: dict, batch_size: int = 16384):
    model.eval()
    pair_to_row = s1_outputs["pair_to_row"]
    triple_to_row = s1_outputs["triple_to_row"]
    pair_attn = s1_outputs["pair_attn"].float()
    triple_viab = s1_outputs["triple_viab"].float()

    alm_drug_to_s2 = feat["alm_drug_to_s2idx"]
    alm_cell_to_s2 = feat["alm_cell_to_s2idx"]
    n_alm_d = len(alm_drug_to_s2)
    n_alm_c = len(alm_cell_to_s2)
    eye_d = torch.eye(n_alm_d, dtype=torch.float32)
    eye_c = torch.eye(n_alm_c, dtype=torch.float32)

    d1 = df["NSC1"].astype(int).tolist()
    d2 = df["NSC2"].astype(int).tolist()
    c1 = [round(float(x), 5) + 0.0 for x in df["CONCENTRATION1"].tolist()]
    c2 = [round(float(x), 5) + 0.0 for x in df["CONCENTRATION2"].tolist()]
    ce = df["CELLNAME"].tolist()

    p1_idx = np.array([pair_to_row[(c, a)] for c, a in zip(ce, d1)], dtype=np.int64)
    p2_idx = np.array([pair_to_row[(c, b)] for c, b in zip(ce, d2)], dtype=np.int64)
    t1_idx = np.array([triple_to_row[(c, a, k)] for c, a, k in zip(ce, d1, c1)], dtype=np.int64)
    t2_idx = np.array([triple_to_row[(c, b, k)] for c, b, k in zip(ce, d2, c2)], dtype=np.int64)
    sd1 = np.array([alm_drug_to_s2[a] for a in d1], dtype=np.int64)
    sd2 = np.array([alm_drug_to_s2[b] for b in d2], dtype=np.int64)
    sc = np.array([alm_cell_to_s2[c] for c in ce], dtype=np.int64)

    n = len(df)
    pred_ab = np.empty(n, dtype=np.float32)
    pred_ba = np.empty(n, dtype=np.float32)
    syn_ab = np.empty(n, dtype=np.float32)
    syn_ba = np.empty(n, dtype=np.float32)
    v1_all = triple_viab[t1_idx].numpy()
    v2_all = triple_viab[t2_idx].numpy()

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        v1 = triple_viab[t1_idx[start:end]]
        v2 = triple_viab[t2_idx[start:end]]
        if s2_mode == "attn":
            a1 = pair_attn[p1_idx[start:end]]
            a2 = pair_attn[p2_idx[start:end]]
        else:
            c_oh = eye_c[sc[start:end]]
            a1 = torch.cat([eye_d[sd1[start:end]], c_oh], dim=1)
            a2 = torch.cat([eye_d[sd2[start:end]], c_oh], dim=1)

        _, s_ab, y_ab = model(a1, a2, v1, v2)
        _, s_ba, y_ba = model(a2, a1, v2, v1)
        pred_ab[start:end] = y_ab.squeeze(-1).numpy()
        pred_ba[start:end] = y_ba.squeeze(-1).numpy()
        syn_ab[start:end] = s_ab.squeeze(-1).numpy()
        syn_ba[start:end] = s_ba.squeeze(-1).numpy()

    pred_sym = 0.5 * (pred_ab + pred_ba)
    syn_sym = 0.5 * (syn_ab + syn_ba)
    max_asym = float(np.max(np.abs(pred_ab - pred_ba)))
    mean_asym = float(np.mean(np.abs(pred_ab - pred_ba)))
    return {
        "pred_ab": pred_ab,
        "pred_sym": pred_sym,
        "syn_sym": syn_sym,
        "v1": v1_all,
        "v2": v2_all,
        "max_asym": max_asym,
        "mean_asym": mean_asym,
    }


def main():
    t0 = time.time()
    print("=== Loading DD-PRiSM local bundle ===")
    feat = torch.load(BUNDLE / "almanac_features.pt", map_location="cpu", weights_only=False)
    dm = pd.read_parquet(BUNDLE / "almanac_mono_splits.parquet")
    dc = pd.read_parquet(BUNDLE / "almanac_comb_splits.parquet")
    s1_real = torch.load(BUNDLE / "stage1_outputs_real_s1.pt", map_location="cpu", weights_only=False)
    s1_ohe = torch.load(BUNDLE / "stage1_outputs_ohe_s1.pt", map_location="cpu", weights_only=False)
    print(f"Loaded mono={len(dm):,}, comb={len(dc):,} in {time.time() - t0:.1f}s")

    # =========================================================================
    # 1. STAGE-1 MONOTHERAPY EVALUATION
    # =========================================================================
    print("\n=== 1. Stage-1 Monotherapy Evaluation (ALMANAC) ===")
    mono_splits = ["val", "UnseenPair", "UnseenCellLine", "UnseenDrug", "UnseenBoth"]
    dm_tr = dm[dm["split"] == "train"]
    global_mono_mean = float(dm_tr["VIABILITY"].mean())
    dm_tr_r = dm_tr.copy()
    dm_tr_r["C_ROUND"] = dm_tr_r["CONCENTRATION"].round(5) + 0.0
    dose_mean_map = dm_tr_r.groupby("C_ROUND")["VIABILITY"].mean().to_dict()
    drug_mean_map = dm_tr_r.groupby("NSC")["VIABILITY"].mean().to_dict()
    drug_dose_map = dm_tr_r.groupby(["NSC", "C_ROUND"])["VIABILITY"].mean().to_dict()
    cell_mean_map = dm_tr_r.groupby("CELLNAME")["VIABILITY"].mean().to_dict()

    mono_rows = []
    # Baselines
    for sp in mono_splits:
        sub = dm[dm["split"] == sp]
        y = sub["VIABILITY"].values
        c_r = (sub["CONCENTRATION"].round(5) + 0.0).tolist()
        nscs = sub["NSC"].astype(int).tolist()
        cells = sub["CELLNAME"].tolist()

        p_global = np.full(len(sub), global_mono_mean)
        p_dose = np.array([dose_mean_map.get(c, global_mono_mean) for c in c_r])
        p_drug_dose = np.array([
            drug_dose_map.get((d, c), drug_mean_map.get(d, dose_mean_map.get(c, global_mono_mean)))
            for d, c in zip(nscs, c_r)
        ])
        p_additive = np.array([
            drug_dose_map.get((d, c), dose_mean_map.get(c, global_mono_mean))
            + (cell_mean_map.get(ce, global_mono_mean) - global_mono_mean)
            for d, c, ce in zip(nscs, c_r, cells)
        ])
        for bname, pred in [
            ("baseline_global_mean", p_global),
            ("baseline_dose_mean", p_dose),
            ("baseline_drug_dose_mean", p_drug_dose),
            ("baseline_drug_dose_plus_cell", p_additive),
        ]:
            m = calc_metrics(y, pred)
            mono_rows.append({"model": bname, "split": sp, **m})

    # Stage-1 Models
    for stage_name in ["real_s1_pretrain", "real_s1_finetune", "ohe_s1_pretrain", "ohe_s1_finetune"]:
        ckpt_path = CKPTS / stage_name / "best.pt"
        model, meta, u2c = load_monotherapy_checkpoint(ckpt_path, device="cpu")
        preds_all = predict_stage1_df(model, u2c, dm, feat)
        for sp in mono_splits:
            idx = (dm["split"] == sp).values
            m = calc_metrics(dm.loc[idx, "VIABILITY"].values, preds_all[idx])
            mono_rows.append({"model": stage_name, "split": sp, **m})
        print(f"  Evaluated {stage_name} (best_ep={meta.get('epoch')})")

    mono_res_df = pd.DataFrame(mono_rows)
    mono_res_df.to_csv(OUT_DIR / "stage1_mono_metrics.csv", index=False)

    print("\n--- Stage-1 Monotherapy RMSE / PCC by Split ---")
    piv_r = mono_res_df.pivot(index="model", columns="split", values="rmse")[mono_splits]
    piv_p = mono_res_df.pivot(index="model", columns="split", values="pcc")[mono_splits]
    for model_name in [
        "baseline_global_mean", "baseline_dose_mean", "baseline_drug_dose_mean",
        "baseline_drug_dose_plus_cell",
        "real_s1_pretrain", "ohe_s1_pretrain",
        "real_s1_finetune", "ohe_s1_finetune",
    ]:
        row_str = f"  {model_name:28s}"
        for sp in mono_splits:
            row_str += f" | {sp[:10]:10s}: {piv_r.loc[model_name, sp]:.4f} (r={piv_p.loc[model_name, sp]:+.3f})"
        print(row_str)

    # =========================================================================
    # 2. STAGE-1 PRETRAINING TRAJECTORY (ep000_init .. ep040 + best)
    # =========================================================================
    print("\n=== 2. Stage-1 Pretraining Generalization Trajectory ===")
    traj_rows = []
    for stage_name in ["real_s1_pretrain", "ohe_s1_pretrain"]:
        sdir = CKPTS / stage_name
        ck_files = sorted([p for p in sdir.glob("ep*.pt")]) + [sdir / "best.pt"]
        for ckp in ck_files:
            if not ckp.exists():
                continue
            model, meta, u2c = load_monotherapy_checkpoint(ckp, device="cpu")
            preds_all = predict_stage1_df(model, u2c, dm, feat)
            ep_tag = ckp.stem
            ep_num = meta.get("epoch", -1)
            for sp in ["UnseenPair", "UnseenCellLine", "UnseenDrug", "UnseenBoth"]:
                idx = (dm["split"] == sp).values
                m = calc_metrics(dm.loc[idx, "VIABILITY"].values, preds_all[idx])
                traj_rows.append({"stage": stage_name, "ckpt": ep_tag, "epoch": ep_num, "split": sp, **m})
        print(f"  Completed trajectory for {stage_name}")
    traj_df = pd.DataFrame(traj_rows)
    traj_df.to_csv(OUT_DIR / "stage1_trajectory_metrics.csv", index=False)

    # =========================================================================
    # 3. STAGE-2 COMBINATION + DERIVED BLISS SYNERGY EVALUATION
    # =========================================================================
    print("\n=== 3. Stage-2 Combination & Bliss Synergy Evaluation ===")
    # Build experimental monotherapy lookup for Oracle Bliss/IDA and True Bliss Synergy
    dm_key = dm.copy()
    dm_key["C_ROUND"] = dm_key["CONCENTRATION"].round(5) + 0.0
    true_mono_map = dm_key.groupby(["CELLNAME", "NSC", "C_ROUND"])["VIABILITY"].mean().to_dict()

    comb_splits = ["val", "UnseenPair", "UnseenCellLine", "UnseenDrug1", "UnseenDrug2", "UnseenBoth"]
    dc_tr = dc[dc["split"] == "train"]
    global_comb_mean = float(dc_tr["VIABILITY"].mean())

    s2_variants = [
        ("real_s1__real_s2", "attn", s1_real),
        ("real_s1__ohe_s2",  "ohe",  s1_real),
        ("ohe_s1__attn_s2",  "attn", s1_ohe),
        ("ohe_s1__ohe_s2",   "ohe",  s1_ohe),
    ]

    # Load all 4 Stage-2 models once
    loaded_s2 = {}
    for vname, s2_mode, s1_out in s2_variants:
        ck = torch.load(CKPTS / vname / "best.pt", map_location="cpu", weights_only=False)
        m = DDPRiSMCombination(input_dim=int(ck["input_dim"]))
        m.load_state_dict(ck["state_dict"])
        m.eval()
        loaded_s2[vname] = (m, s2_mode, s1_out, ck.get("meta", {}))

    comb_rows = []
    bliss_rows = []

    for sp in comb_splits:
        sub = dc[dc["split"] == sp].reset_index(drop=True)
        y_true = sub["VIABILITY"].values.astype(np.float64)

        # True monotherapy lookup for this split
        ce = sub["CELLNAME"].tolist()
        d1 = sub["NSC1"].astype(int).tolist()
        d2 = sub["NSC2"].astype(int).tolist()
        c1 = [round(float(x), 5) + 0.0 for x in sub["CONCENTRATION1"].tolist()]
        c2 = [round(float(x), 5) + 0.0 for x in sub["CONCENTRATION2"].tolist()]

        tm1 = np.array([true_mono_map.get((c, a, k), np.nan) for c, a, k in zip(ce, d1, c1)], dtype=np.float64)
        tm2 = np.array([true_mono_map.get((c, b, k), np.nan) for c, b, k in zip(ce, d2, c2)], dtype=np.float64)
        has_tm = np.isfinite(tm1) & np.isfinite(tm2)
        true_bliss_viab = tm1 * tm2
        true_ida_viab = np.minimum(tm1, tm2)
        true_bliss_syn = true_bliss_viab - y_true  # positive = synergistic killing

        # Stage-1-only Bliss & IDA (zero Stage-2!)
        for s1_label, s1_out in [("real_s1", s1_real), ("ohe_s1", s1_ohe)]:
            tmap = s1_out["triple_to_row"]
            tv = s1_out["triple_viab"].numpy()
            v1_s1 = np.array([tv[tmap[(c, a, k)]] for c, a, k in zip(ce, d1, c1)], dtype=np.float64)
            v2_s1 = np.array([tv[tmap[(c, b, k)]] for c, b, k in zip(ce, d2, c2)], dtype=np.float64)
            comb_rows.append({"model": f"{s1_label}_Bliss_noS2", "split": sp, **calc_metrics(y_true, v1_s1 * v2_s1)})
            comb_rows.append({"model": f"{s1_label}_IDA_noS2",   "split": sp, **calc_metrics(y_true, np.minimum(v1_s1, v2_s1))})

        # Global mean & Oracle TrueMono baselines
        comb_rows.append({"model": "baseline_global_mean", "split": sp, **calc_metrics(y_true, np.full(len(y_true), global_comb_mean))})
        if has_tm.sum() > 10:
            comb_rows.append({"model": "oracle_TrueMono_Bliss", "split": sp, **calc_metrics(y_true[has_tm], true_bliss_viab[has_tm])})
            comb_rows.append({"model": "oracle_TrueMono_IDA",   "split": sp, **calc_metrics(y_true[has_tm], true_ida_viab[has_tm])})
            bliss_rows.append({"model": "baseline_zero_synergy", "split": sp, "mode": "zero", **calc_metrics(true_bliss_syn[has_tm], np.zeros(int(has_tm.sum())))})

        # Evaluate all 4 DD-PRiSM Stage-2 variants
        for vname, (model, s2_mode, s1_out, meta) in loaded_s2.items():
            res = predict_stage2_split(model, s2_mode, sub, s1_out, feat)
            m_sym = calc_metrics(y_true, res["pred_sym"])
            m_ab = calc_metrics(y_true, res["pred_ab"])
            comb_rows.append({
                "model": vname, "split": sp, **m_sym,
                "rmse_single_order": m_ab["rmse"], "pcc_single_order": m_ab["pcc"],
                "mean_order_asym": res["mean_asym"], "max_order_asym": res["max_asym"],
            })
            if has_tm.sum() > 10:
                pred_bliss_syn = (res["v1"] * res["v2"]) - res["pred_sym"]
                m_bsyn = calc_metrics(true_bliss_syn[has_tm], pred_bliss_syn[has_tm])
                bliss_rows.append({"model": vname, "split": sp, "mode": "derived_v1v2_minus_vcomb", **m_bsyn})
                m_head = calc_metrics(true_bliss_syn[has_tm], res["syn_sym"][has_tm])
                bliss_rows.append({"model": vname, "split": sp, "mode": "internal_synergy_head", **m_head})

        print(f"  Evaluated split {sp:15s} (n={len(sub):7,d}, matched_true_mono={int(has_tm.sum()):7,d})")

    comb_df = pd.DataFrame(comb_rows)
    bliss_df = pd.DataFrame(bliss_rows)
    comb_df.to_csv(OUT_DIR / "stage2_comb_metrics.csv", index=False)
    bliss_df.to_csv(OUT_DIR / "stage2_bliss_synergy_metrics.csv", index=False)

    print("\n--- Stage-2 Combination Viability RMSE (PCC) by Split ---")
    order = [
        "baseline_global_mean",
        "oracle_TrueMono_Bliss", "oracle_TrueMono_IDA",
        "real_s1_Bliss_noS2", "real_s1_IDA_noS2",
        "ohe_s1_Bliss_noS2", "ohe_s1_IDA_noS2",
        "real_s1__real_s2", "real_s1__ohe_s2",
        "ohe_s1__attn_s2", "ohe_s1__ohe_s2",
    ]
    pr = comb_df.pivot(index="model", columns="split", values="rmse")
    pp = comb_df.pivot(index="model", columns="split", values="pcc")
    for mname in order:
        if mname not in pr.index:
            continue
        line = f"  {mname:22s}"
        for sp in comb_splits:
            rv = pr.loc[mname, sp] if sp in pr.columns else np.nan
            pv = pp.loc[mname, sp] if sp in pp.columns else np.nan
            line += f" | {sp[:10]:10s}: {rv:.4f} ({pv:+.3f})"
        print(line)

    print("\n--- Stage-2 Derived Bliss Synergy (S = v1*v2 - v_comb) PCC / RMSE ---")
    bsub = bliss_df[bliss_df["mode"].isin(["zero", "derived_v1v2_minus_vcomb"])]
    br = bsub.pivot(index="model", columns="split", values="rmse")
    bp = bsub.pivot(index="model", columns="split", values="pcc")
    bs = bsub.pivot(index="model", columns="split", values="spearman")
    for mname in ["baseline_zero_synergy", "real_s1__real_s2", "real_s1__ohe_s2", "ohe_s1__attn_s2", "ohe_s1__ohe_s2"]:
        if mname not in br.index:
            continue
        line = f"  {mname:22s}"
        for sp in comb_splits:
            rv = br.loc[mname, sp] if sp in br.columns else np.nan
            pv = bp.loc[mname, sp] if sp in bp.columns else np.nan
            sv = bs.loc[mname, sp] if sp in bs.columns else np.nan
            line += f" | {sp[:10]:10s}: {rv:.4f} (r={pv:+.3f}, rho={sv:+.3f})"
        print(line)

    print(f"\nDone in {time.time() - t0:.1f}s! All CSVs saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
