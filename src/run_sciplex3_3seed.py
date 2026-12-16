"""3-seed Sci-Plex3 (GSE139944, 762,795 cells, 188 drugs, 10 uM holdout) GPU benchmark for Paper 3 (KGC-MPC)."""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from baselines import (
    UnconstrainedEDMD,
    compute_linear_additive_baseline,
    evaluate_perturbation_predictions,
    fit_and_predict_cpa,
)
from data_loader import SCIPLEX3_URLS, load_sciplex_matrix_to_hvg
from kgc_mpc import fit_kgc_system, get_device


def top_de_indices(ctrl_mean: np.ndarray, target_mean: np.ndarray, k: int = 20) -> np.ndarray:
    return np.argsort(np.abs(target_mean - ctrl_mean))[::-1][:k]


def run_sciplex3_3seed(data_dir: Path, out_dir: Path, seeds: List[int] = [0, 1, 2]) -> pd.DataFrame:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print("\n=== [Paper 3] Sci-Plex3 3-Seed 10uM Holdout Benchmark (GSE139944) ===", flush=True)
    t_start = time.perf_counter()
    X, meta, _ = load_sciplex_matrix_to_hvg(SCIPLEX3_URLS, data_dir, prefix="sciplex3", n_hvg=2000, min_umi=500)
    print(f"  Loaded Sci-Plex3: X={X.shape}, cell_types={meta['cell_type'].value_counts().to_dict()}", flush=True)

    rows: List[Dict[str, object]] = []
    dev = get_device()

    for cl in ["A549", "MCF7", "K562"]:
        cl_mask = (meta["cell_type"].astype(str) == cl).to_numpy()
        X_cl = X[cl_mask]
        m_cl = meta.loc[cl_mask].reset_index(drop=True)

        veh_mask = (
            (m_cl["vehicle"].astype(str).str.upper() == "TRUE").to_numpy()
            | (pd.to_numeric(m_cl["dose"], errors="coerce").fillna(0) == 0).to_numpy()
        )
        doses = pd.to_numeric(m_cl["dose"], errors="coerce").fillna(0.0).to_numpy()
        drugs = m_cl["product_name"].fillna(m_cl["treatment"]).astype(str).to_numpy()
        uniq_drugs = sorted({d for d in drugs[~veh_mask] if d not in ("nan", "Vehicle", "DMSO", "None", "")})
        drug_to_idx = {d: i for i, d in enumerate(uniq_drugs)}

        x_ctrl = X_cl[veh_mask]
        ctrl_mean = x_ctrl.mean(axis=0)
        non_veh = (~veh_mask) & np.isin(drugs, uniq_drugs)
        low_dose = non_veh & (doses <= 1000.0) & (doses > 0.0)
        high_dose = non_veh & (doses >= 9000.0)

        U_all = np.zeros((len(X_cl), len(uniq_drugs)), dtype=np.float32)
        for idx in np.where(non_veh)[0]:
            U_all[idx, drug_to_idx[drugs[idx]]] = np.log10(1.0 + float(doses[idx]) / 10.0)

        x_tr, u_tr = X_cl[low_dose], U_all[low_dose]

        test_drugs, y_true_list, de_list, u_test_list = [], [], [], []
        dose_slopes: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for d_name in uniq_drugs:
            d_low = low_dose & (drugs == d_name)
            d_hi = high_dose & (drugs == d_name)
            if np.sum(d_low) >= 8:
                dl_vals = np.log10(1.0 + doses[d_low] / 10.0)
                if len(np.unique(dl_vals)) >= 2:
                    X_d = X_cl[d_low] - ctrl_mean
                    slope = np.cov(dl_vals, X_d, rowvar=False)[0, 1:] / (np.var(dl_vals) + 1e-6)
                    intercept = X_d.mean(axis=0) - slope * np.mean(dl_vals)
                    dose_slopes[d_name] = (slope.astype(np.float32), intercept.astype(np.float32))
            if np.sum(d_hi) >= 6 and d_name in dose_slopes:
                test_drugs.append(d_name)
                m_hi = X_cl[d_hi].mean(axis=0)
                y_true_list.append(m_hi - ctrl_mean)
                de_list.append(top_de_indices(ctrl_mean, m_hi, k=20))
                uv = np.zeros(len(uniq_drugs), dtype=np.float32)
                uv[drug_to_idx[d_name]] = np.log10(1.0 + 10000.0 / 10.0)
                u_test_list.append(uv)

        u_test = np.stack(u_test_list, axis=0)
        y_true = np.stack(y_true_list, axis=0)

        # Deterministic baselines
        edmd = UnconstrainedEDMD(latent_dim=64, reg=1e-2, horizon=3).fit(x_ctrl, x_tr, u_tr)
        p_edmd = edmd.predict_delta(u_test)
        p_lin = compute_linear_additive_baseline(
            ctrl_mean, {}, [(d,) for d in test_drugs],
            test_doses=np.full(len(test_drugs), 10000.0), dose_unit_slopes=dose_slopes,
        )
        met_edmd = evaluate_perturbation_predictions(y_true, p_edmd, de_list)
        met_lin = evaluate_perturbation_predictions(y_true, p_lin, de_list)

        for seed in seeds:
            kgc = fit_kgc_system(
                x_ctrl, x_tr, u_tr, uniq_drugs,
                dose_mode=True, latent_dim=64, bilinear_rank=12, horizon=3, gamma_schur=0.95,
                epochs=45, batch_size=1024, seed=42 + seed,
            )
            with torch.no_grad():
                x0_m = torch.tensor(ctrl_mean[None, :], dtype=torch.float32, device=dev).expand(len(u_test), -1)
                p_kgc = kgc.forward_x(x0_m, torch.tensor(u_test, dtype=torch.float32, device=dev))[0].cpu().numpy() - ctrl_mean[None, :]
            p_cpa = fit_and_predict_cpa(x_ctrl, x_tr, u_tr, u_test, dose_mode=True, epochs=30, batch_size=1024, seed=42 + seed)

            met_kgc = evaluate_perturbation_predictions(y_true, p_kgc, de_list)
            met_cpa = evaluate_perturbation_predictions(y_true, p_cpa, de_list)

            for m_name, met in [
                ("KGC-MPC (Hill-Koopman)", met_kgc),
                ("CPA-Dose-AE", met_cpa),
                ("Unconstrained-EDMD", met_edmd),
                ("LogDose-Linear", met_lin),
            ]:
                rows.append({"cell_line": cl, "seed": seed, "n_test_drugs": len(test_drugs), "method": m_name, **met})

            print(
                f"  [{cl} seed={seed}] KGC MSE={met_kgc['all_mse']:.4f} (r={met_kgc['de20_pearson']:.3f}) | "
                f"CPA MSE={met_cpa['all_mse']:.4f} (r={met_cpa['de20_pearson']:.3f})",
                flush=True,
            )
            del kgc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del edmd, X_cl
        gc.collect()

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "sciplex3_10uM_holdout_3seed.csv", index=False)
    env = {
        "paper": "Paper 3 (KGC-MPC)",
        "benchmark": "Sci-Plex3 3-Seed 10uM Extrapolation",
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "gpu": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "CPU",
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    (out_dir / "environment_sciplex3_3seed.json").write_text(json.dumps(env, indent=2) + "\n")
    print(f"[DONE] Sci-Plex3 3-seed completed in {env['elapsed_sec']}s", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/content/paper3_sp3/data"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/paper3_sp3/results"))
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    run_sciplex3_3seed(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
