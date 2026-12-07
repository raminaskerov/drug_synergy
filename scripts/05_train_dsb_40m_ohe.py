#!/usr/bin/env python3
"""
Exact Official 40.9M DeepSynBa OHE Ablation on Locked ALMANAC Split v1.

Zero hidden changes vs Normal DSB (40.9M) in run_official_40m_suite.py:
  - Imports official `DeepSynBa` verbatim from `hikuru/DeepSynBa/deepsynba.py`
  - Only architectural change: ReLU -> Softplus on ['h1_mean', 'h2_mean', 'sigma_mean', 'alpha_mean']
  - Exact same optimizer: AdamW(lr=1e-4, weight_decay=1e-5), LinearLR(1.0->0.5, 30), grad_norm_clip=5.0, bs=128, seed=42
  - Evaluates BOTH exact arms head-to-head on ALL 5 locked splits (LPO, LCO, LODO, LDO, LDCO):
      1. ohe_ohe  : Exact 101-d One-Hot drugs + 60-d One-Hot cells (40.54M params)
      2. drug_ohe : Exact 101-d One-Hot drugs + real 976-d GEX cells (40.77M params)
  - Tracks & evaluates BOTH `best_val_lodo` (exact match to normal_dsb) AND `best_val_lpo` checkpoints!
  - Saves full RMSE / R^2 / r on 4x4, 3x3, Mono, Bliss + (101, 60, 256) drug_cell_agg snapshots.
"""
import argparse
import gc
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from scipy.stats import pearsonr

SOFTPLUS_KEYS = ["h1_mean", "h2_mean", "sigma_mean", "alpha_mean"]
SPLIT_SHORT = {
    "TestUnseenPair": "LPO",
    "TestUnseenCell": "LCO",
    "TestUnseenDrug1": "LODO",
    "TestUnseenDrugBoth": "LDO",
    "TestUnseenDrugAndCell": "LDCO",
    "ValUnseenPair": "Val-LPO",
    "ValUnseenCell": "Val-LCO",
    "ValUnseenDrug1": "Val-LODO",
    "ValUnseenDrugBoth": "Val-LDO",
}


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_official_dsb(dsb_repo_dir: Path, drug_dim: int, gene_dim: int) -> nn.Module:
    repo_str = str(dsb_repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from deepsynba import DeepSynBa

    with open(dsb_repo_dir / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["model_params"]["drug_dim"] = int(drug_dim)
    cfg["model_params"]["gene_dim"] = int(gene_dim)

    model = DeepSynBa(cfg)
    for k in SOFTPLUS_KEYS:
        seq = model.predictors[k].prediction_head
        assert isinstance(seq[-1], nn.ReLU), f"Expected ReLU at end of {k}, got {type(seq[-1])}"
        seq[-1] = nn.Softplus()
    return model


def forward_official(model, d1, d2, cg, x1, x2):
    return model(d1.unsqueeze(1), d2.unsqueeze(1), cg.unsqueeze(-1), x1, x2)["dose_response"]


def calc_bliss_batch(M):
    s1 = M[:, 1:, 0:1] / 100.0
    s2 = M[:, 0:1, 1:] / 100.0
    return (s1 * s2 * 100.0 - M[:, 1:, 1:]).mean(axis=(1, 2))


@torch.no_grad()
def eval_splits(model, device, drug_t, cell_t, alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y, splits, batch_size=512):
    model.eval()
    res = {}
    for tag, idxs in splits.items():
        n = len(idxs)
        preds = np.empty((n, 4, 4), dtype=np.float32)
        for s in range(0, n, batch_size):
            sub = idxs[s : s + batch_size]
            d1 = drug_t[alm_d1[sub]].to(device, non_blocking=True)
            d2 = drug_t[alm_d2[sub]].to(device, non_blocking=True)
            cg = cell_t[alm_c[sub]].to(device, non_blocking=True)
            x1 = torch.from_numpy(alm_x1[sub]).to(device, non_blocking=True)
            x2 = torch.from_numpy(alm_x2[sub]).to(device, non_blocking=True)
            preds[s : s + len(sub)] = forward_official(model, d1, d2, cg, x1, x2).cpu().numpy()
        yt = alm_y[idxs]
        yt_f = yt.ravel().astype(np.float64)
        yp_f = preds.ravel().astype(np.float64)
        mse4 = float(np.mean((yp_f - yt_f) ** 2))
        var4 = float(np.mean((yt_f - yt_f.mean()) ** 2))
        r2_4 = 1.0 - mse4 / max(var4, 1e-12)
        r_4 = float(pearsonr(yt_f, yp_f)[0]) if np.std(yp_f) > 1e-8 else 0.0

        t3 = yt[:, 1:, 1:].ravel().astype(np.float64)
        p3 = preds[:, 1:, 1:].ravel().astype(np.float64)
        mse3 = float(np.mean((p3 - t3) ** 2))
        var3 = float(np.mean((t3 - t3.mean()) ** 2))
        r2_3 = 1.0 - mse3 / max(var3, 1e-12)
        r_3 = float(pearsonr(t3, p3)[0]) if np.std(p3) > 1e-8 else 0.0

        mt = np.concatenate([yt[:, 1:, 0], yt[:, 0, 1:]], axis=1).ravel().astype(np.float64)
        mp = np.concatenate([preds[:, 1:, 0], preds[:, 0, 1:]], axis=1).ravel().astype(np.float64)
        mse_m = float(np.mean((mp - mt) ** 2))
        var_m = float(np.mean((mt - mt.mean()) ** 2))
        r2_m = 1.0 - mse_m / max(var_m, 1e-12)
        r_m = float(pearsonr(mt, mp)[0]) if np.std(mp) > 1e-8 else 0.0

        bt, bp = calc_bliss_batch(yt), calc_bliss_batch(preds)
        bliss_r = float(pearsonr(bt, bp)[0]) if np.std(bp) > 1e-8 else 0.0

        res[SPLIT_SHORT.get(tag, tag)] = {
            "n": int(n),
            "rmse_4x4": round(math.sqrt(mse4), 3),
            "r2_4x4": round(r2_4, 4),
            "r_4x4": round(r_4, 4),
            "rmse_3x3": round(math.sqrt(mse3), 3),
            "r2_3x3": round(r2_3, 4),
            "r_3x3": round(r_3, 4),
            "mono_rmse": round(math.sqrt(mse_m), 3),
            "mono_r2": round(r2_m, 4),
            "mono_r": round(r_m, 4),
            "bliss_r": round(bliss_r, 4),
        }
    return res


@torch.no_grad()
def build_H_grid(model, device, drug_t, cell_t):
    model.eval()
    Nd, Nc = drug_t.shape[0], cell_t.shape[0]
    Xd = drug_t.to(device)
    Xc = cell_t.to(device)
    H = np.empty((Nd, Nc, 256), dtype=np.float32)
    for ci in range(Nc):
        c_rep = Xc[ci].unsqueeze(0).expand(Nd, -1)
        H[:, ci, :] = model.drug_cell_agg(torch.cat([c_rep, Xd], dim=1)).cpu().numpy()
    return H


def train_arm(
    arm_name, dsb_repo_dir, device, drug_t, cell_t,
    alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y,
    train_idxs, val_splits, test_splits, out_dir,
    epochs=45, patience=10, batch_size=128, seed=42
):
    print(f"\n================ {arm_name} (drug_dim={drug_t.shape[1]}, gene_dim={cell_t.shape[1]}) ================", flush=True)
    set_seed(seed)
    model = build_official_dsb(dsb_repo_dir, drug_t.shape[1], cell_t.shape[1]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.5, total_iters=30)
    rng = np.random.default_rng(seed)

    best_lodo, best_lodo_ep, best_lodo_state = float("inf"), 0, None
    best_lpo, best_lpo_ep, best_lpo_state = float("inf"), 0, None
    no_imp_lodo, no_imp_lpo = 0, 0
    history = []

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        perm = rng.permutation(train_idxs)
        loss_sum, n_steps = 0.0, 0
        for s in range(0, len(perm), batch_size):
            sub = perm[s : s + batch_size]
            if len(sub) < 2:
                continue
            d1 = drug_t[alm_d1[sub]].to(device, non_blocking=True)
            d2 = drug_t[alm_d2[sub]].to(device, non_blocking=True)
            cg = cell_t[alm_c[sub]].to(device, non_blocking=True)
            x1 = torch.from_numpy(alm_x1[sub]).to(device, non_blocking=True)
            x2 = torch.from_numpy(alm_x2[sub]).to(device, non_blocking=True)
            y = torch.from_numpy(alm_y[sub]).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = forward_official(model, d1, d2, cg, x1, x2)
            loss = nn.functional.mse_loss(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += float(loss.item())
            n_steps += 1
        scheduler.step()

        vr = eval_splits(model, device, drug_t, cell_t, alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y, val_splits)
        v_lpo = vr["Val-LPO"]["rmse_4x4"]
        v_lco = vr["Val-LCO"]["rmse_4x4"]
        v_lodo = vr["Val-LODO"]["rmse_4x4"]
        v_ldo = vr["Val-LDO"]["rmse_4x4"]
        tr_rmse = math.sqrt(loss_sum / max(n_steps, 1))
        dt = time.time() - t_ep
        print(f"  [{arm_name} ep {ep:02d}] tr={tr_rmse:.2f} | Val-LPO={v_lpo:.2f} Val-LCO={v_lco:.2f} Val-LODO={v_lodo:.2f} Val-LDO={v_ldo:.2f} ({dt:.1f}s)", flush=True)
        history.append({"epoch": ep, "tr_rmse": round(tr_rmse, 3), "val_lpo": v_lpo, "val_lco": v_lco, "val_lodo": v_lodo, "val_ldo": v_ldo})

        if v_lodo < best_lodo:
            best_lodo = v_lodo
            best_lodo_ep = ep
            best_lodo_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp_lodo = 0
        else:
            no_imp_lodo += 1

        if v_lpo < best_lpo:
            best_lpo = v_lpo
            best_lpo_ep = ep
            best_lpo_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp_lpo = 0
        else:
            no_imp_lpo += 1

        # Stop only once BOTH criteria have plateaued (patience=10) so both checkpoints are fully converged
        if no_imp_lodo >= patience and no_imp_lpo >= patience:
            print(f"  [{arm_name}] Early stop at ep {ep} (best_lodo={best_lodo_ep}, best_lpo={best_lpo_ep})", flush=True)
            break

    out = {"n_params": n_params, "best_lodo_epoch": best_lodo_ep, "best_lpo_epoch": best_lpo_ep, "history": history}
    snaps = {}
    for tag, ep_b, st_b in [("best_val_lodo", best_lodo_ep, best_lodo_state), ("best_val_lpo", best_lpo_ep, best_lpo_state)]:
        model.load_state_dict(st_b)
        ev = eval_splits(model, device, drug_t, cell_t, alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y, test_splits)
        out[tag] = ev
        snaps[f"{arm_name}_{tag}"] = build_H_grid(model, device, drug_t, cell_t)
        torch.save({"arm": arm_name, "criterion": tag, "epoch": ep_b, "drug_dim": drug_t.shape[1], "gene_dim": cell_t.shape[1], "model_state": st_b},
                   out_dir / f"{arm_name}_{tag}.pt")
        print(f"  [{arm_name} | {tag} ep {ep_b}] " +
              " | ".join(f"{k}={v['rmse_4x4']:.2f}({v['r2_4x4']:+.3f}/{v['r_4x4']:.3f})" for k, v in ev.items()), flush=True)
    return out, snaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-dir", type=str, required=True)
    ap.add_argument("--dsb-repo-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Official 40M DeepSynBa OHE Locked-Split Ablation | device={device} ===", flush=True)
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}", flush=True)

    bundle_dir = Path(args.bundle_dir)
    dsb_repo_dir = Path(args.dsb_repo_dir)
    dsb_data_dir = dsb_repo_dir / "data" / "data"
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    with open(bundle_dir / "locked_almanac_split_v1.json") as f:
        man = json.load(f)
    split_df = pd.read_parquet(bundle_dir / "locked_almanac_split_v1.parquet")

    all_drugs = sorted(man["entities"]["drug_to_master_idx"].keys())
    master_to_alm = {int(man["entities"]["drug_to_master_idx"][d]): i for i, d in enumerate(all_drugs)}
    all_cells = sorted(man["entities"]["cell_to_gex_col"].keys())
    cell_to_idx = {c: i for i, c in enumerate(all_cells)}

    gex_df = pd.read_csv(dsb_data_dir / "features/NCI-60_landmark_gex.csv", index_col=0).fillna(0.0)
    X_cell_gex = np.stack([gex_df[man["entities"]["cell_to_gex_col"][c]].values.astype(np.float32) for c in all_cells])
    X_drug_ohe = np.eye(len(all_drugs), dtype=np.float32)
    X_cell_ohe = np.eye(len(all_cells), dtype=np.float32)

    with open(dsb_data_dir / "nci_synergy_dose_response.pickle", "rb") as f:
        pkl = pickle.load(f)

    if args.smoke_test:
        split_df = pd.concat([g.head(32) for tag, g in split_df.groupby("split_tag") if tag != "Excluded_ValTestMix"], ignore_index=True)
        args.epochs = 2
        args.batch_size = 16

    n_alm = len(split_df)
    alm_d1 = np.array([master_to_alm[int(m)] for m in split_df["drug1_master_idx"].values], dtype=np.int32)
    alm_d2 = np.array([master_to_alm[int(m)] for m in split_df["drug2_master_idx"].values], dtype=np.int32)
    alm_c = np.array([cell_to_idx[c] for c in split_df["cell"].values], dtype=np.int32)
    alm_x1 = np.empty((n_alm, 4), dtype=np.float32)
    alm_x2 = np.empty((n_alm, 4), dtype=np.float32)
    alm_y = np.empty((n_alm, 4, 4), dtype=np.float32)
    for i, (d1, d2, c) in enumerate(zip(split_df["drug1"], split_df["drug2"], split_df["cell"])):
        rec = pkl[f"{d1}_{d2}_{c}"]
        alm_y[i] = rec["matrix"].astype(np.float32)
        alm_x1[i] = np.asarray(rec["x1_dose"], dtype=np.float32) * 1e6
        alm_x2[i] = np.asarray(rec["x2_dose"], dtype=np.float32) * 1e6
    del pkl
    gc.collect()

    tags = split_df["split_tag"].values
    train_idxs = np.flatnonzero(tags == "Train")
    val_splits = {t: np.flatnonzero(tags == t) for t in ["ValUnseenPair", "ValUnseenCell", "ValUnseenDrug1", "ValUnseenDrugBoth"]}
    test_splits = {t: np.flatnonzero(tags == t) for t in ["TestUnseenPair", "TestUnseenCell", "TestUnseenDrug1", "TestUnseenDrugBoth", "TestUnseenDrugAndCell"]}
    print(f"ALMANAC Train={len(train_idxs):,} | Test: " + ", ".join(f"{SPLIT_SHORT[k]}={len(v):,}" for k, v in test_splits.items()), flush=True)

    summary = {"seed": args.seed, "arms": {}}
    all_snaps = {}

    for arm_name, d_t, c_t in [
        ("ohe_ohe",  torch.from_numpy(X_drug_ohe), torch.from_numpy(X_cell_ohe)),
        ("drug_ohe", torch.from_numpy(X_drug_ohe), torch.from_numpy(X_cell_gex)),
    ]:
        arm_res, arm_snaps = train_arm(
            arm_name, dsb_repo_dir, device, d_t, c_t,
            alm_d1, alm_d2, alm_c, alm_x1, alm_x2, alm_y,
            train_idxs, val_splits, test_splits, out_dir,
            epochs=args.epochs, patience=args.patience, batch_size=args.batch_size, seed=args.seed
        )
        summary["arms"][arm_name] = arm_res
        all_snaps.update(arm_snaps)

    summary["total_sec"] = round(time.time() - t0, 1)
    with open(out_dir / "ohe_locked_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(out_dir / "drug_cell_agg_snapshots.npz", **all_snaps)
    with open(out_dir / "alm_drugs_101.json", "w") as f:
        json.dump(all_drugs, f, indent=2)
    print(f"\nALL DONE in {summary['total_sec']}s -> saved {out_dir / 'ohe_locked_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
