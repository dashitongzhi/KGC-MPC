"""Targeted reviewer-revision audit suite for Paper 3 (KGC-MPC).

Covers:
  1. P0-2: Fair sparse state-space vs condensed CVXPY-Clarabel (1e-8 & 1e-3) and CVXPY-SCS (sparse 1e-3)
     benchmarked alongside warm-started CPU BLAS and batched GPU FISTA-AL on the same host.
  2. P0-1: Scale-invariant operator power norms ||A^t||_2 (t=1..20) and gene-space rollout norms ||C z_t||_2
     comparing KGC_Stiefel, KGC_NoStiefel, and Unconstrained_EDMD.
  3. P2: Non-zero initial-state reprogramming (z0 != 0 -> z_tgt = 0) and N=20 closed-loop diagnostics
     reporting 1-step guard trigger rate, box saturation rate, RPI 45%-cap rate, and reachable-projection error.
  4. P1-2: Controlled 3-seed Sci-Plex4 dual-drug ablation with matched hyperparameters (epochs=45, batch_size=512).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from baselines import UnconstrainedEDMD, evaluate_perturbation_predictions, fit_and_predict_cpa
from data_loader import load_gears_perturb_h5ad, load_sciplex4_dual_drug, prepare_perturb_splits
from kgc_mpc import (
    CondensedSafeMPCSolver,
    TubeSafeMPCController,
    compute_nonnormal_diagnostics,
    fit_kgc_system,
    get_device,
    select_cocktail_submodular,
)


def _sync_if_cuda(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _query_gpu_info() -> Dict[str, object]:
    info: Dict[str, object] = {"cuda": bool(torch.cuda.is_available()), "gpu": "CPU"}
    if torch.cuda.is_available():
        info["gpu"] = str(torch.cuda.get_device_name(0))
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            pids = [ln.strip() for ln in out.splitlines() if ln.strip()]
            info["active_compute_procs"] = len(pids)
        except Exception:
            info["active_compute_procs"] = -1
    return info


def run_sparse_conic_audit(weights_dir: Path, out_dir: Path, n_warmup: int = 5, n_runs: int = 20) -> pd.DataFrame:
    import cvxpy as cp

    print("\n=== [Revision Audit 1] Sparse State-Space vs Condensed Clarabel/SCS & FISTA-AL ===", flush=True)
    w = np.load(weights_dir / "norman_kgc_seed0.npz", allow_pickle=True)
    A = w["A"].astype(np.float64)
    B = w["B"].astype(np.float64)
    z_src = w["z_src"].astype(np.float64).reshape(-1)
    z_tgt = w["z_tgt"].astype(np.float64).reshape(-1)
    dz = z_tgt - z_src
    u_dir = dz / (np.linalg.norm(dz) + 1e-12)
    P_off = np.eye(A.shape[0], dtype=np.float64) - np.outer(u_dir, u_dir)
    delta_safe = 0.25 * float(np.linalg.norm(dz))

    sel, _ = select_cocktail_submodular(A, B, budget_k=8, horizon=6)
    B_top = B[:, sel[:8]]
    r, k = B_top.shape
    has_cuda = torch.cuda.is_available()
    rows: List[Dict[str, object]] = []

    for H in [4, 8, 12, 16, 24, 32]:
        sol_cpu = CondensedSafeMPCSolver(A, B_top, P_off, horizon=H, backend="numpy")
        # Warm-start reference
        ref_warm = sol_cpu.solve(z_src, z_tgt, delta_safe=delta_safe, u_max=1.0, z_tube_ref=z_src)
        u_warm = np.vstack([ref_warm["u_traj"][1:], np.zeros((1, k), dtype=np.float64)])

        # 1. Sparse Clarabel (1e-8 default) -> gold-standard reference cost
        Z_s = cp.Variable((H + 1, r))
        U_s = cp.Variable((H, k))
        cost_s = cp.sum_squares(Z_s[0] - z_tgt)
        cons_s = [Z_s[0] == z_src, U_s >= 0.0, U_s <= 1.0]
        for t in range(H):
            if t > 0:
                cost_s += cp.sum_squares(Z_s[t] - z_tgt)
            cost_s += 0.05 * cp.sum_squares(U_s[t])
            cons_s.append(Z_s[t + 1] == A @ Z_s[t] + B_top @ U_s[t])
            cons_s.append(cp.norm2(P_off @ (Z_s[t + 1] - z_src)) <= delta_safe)
        cost_s += cp.quad_form(Z_s[H] - z_tgt, cp.psd_wrap(sol_cpu.P_term_np))
        prob_sparse = cp.Problem(cp.Minimize(cost_s), cons_s)

        def _eval_cvx_prob(prob, u_expr, solver_name: str, solve_kw: Dict[str, object], opt_ref: Optional[float]) -> Dict[str, object]:
            for _ in range(min(3, n_warmup)):
                prob.solve(**solve_kw)
            ts = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                prob.solve(**solve_kw)
                ts.append((time.perf_counter() - t0) * 1000.0)
            u_val = np.clip(np.asarray(u_expr.value, dtype=np.float64).reshape(H * k), 0.0, 1.0)
            z_pred0 = sol_cpu.Phi_np64 @ z_src
            z_flat = z_pred0 + sol_cpu.Gamma_np64 @ u_val
            e_fin = (sol_cpu.Phi_perp_np64 @ z_src - np.tile(P_off @ z_src, H) + sol_cpu.Gamma_perp_np64 @ u_val).reshape(H, r)
            offs = np.linalg.norm(e_fin, axis=1)
            dz_p = z_flat - np.tile(z_tgt, H)
            err0 = z_src - z_tgt
            lq = float(np.dot(err0, err0) + np.dot(dz_p, sol_cpu.Q_bar_np64 @ dz_p) + 0.05 * np.dot(u_val, u_val))
            gap = 0.0 if opt_ref is None else max(0.0, (lq - opt_ref) / max(1e-8, abs(opt_ref)) * 100.0)
            arr = np.array(ts, dtype=np.float64)
            return {
                "horizon": H,
                "latent_dim": r,
                "solver": solver_name,
                "mean_ms": float(np.mean(arr)),
                "p95_ms": float(np.percentile(arr, 95)),
                "lq_cost": lq,
                "opt_gap_pct": gap,
                "constraint_sat_rate": float(np.mean(offs <= delta_safe + 1e-4)),
                "max_offtarget": float(np.max(offs)),
            }

        r_cl_sp8 = _eval_cvx_prob(
            prob_sparse, U_s, "Clarabel Sparse (1e-8)",
            {"solver": cp.CLARABEL}, None,
        )
        opt_ref = float(r_cl_sp8["lq_cost"])
        rows.append(r_cl_sp8)

        r_cl_sp3 = _eval_cvx_prob(
            prob_sparse, U_s, "Clarabel Sparse (1e-3)",
            {"solver": cp.CLARABEL, "tol_gap_abs": 1e-3, "tol_gap_rel": 1e-3, "tol_feas": 1e-3},
            opt_ref,
        )
        rows.append(r_cl_sp3)

        r_scs_sp3 = _eval_cvx_prob(
            prob_sparse, U_s, "SCS Sparse (1e-3)",
            {"solver": cp.SCS, "eps": 1e-3, "max_iters": 5000},
            opt_ref,
        )
        rows.append(r_scs_sp3)

        # Condensed Clarabel (1e-8) for direct comparison with original paper formulation
        z_pred0 = sol_cpu.Phi_np64 @ z_src
        z_tgt_rep = np.tile(z_tgt, H)
        g_qp = sol_cpu.Q_bar_Gamma_np64.T @ (z_pred0 - z_tgt_rep)
        e0_p = sol_cpu.Phi_perp_np64 @ z_src - np.tile(P_off @ z_src, H)
        u_c = cp.Variable(H * k)
        obj_c = cp.Minimize(cp.quad_form(u_c, cp.psd_wrap(sol_cpu.H_qp_np64)) + 2.0 * (g_qp @ u_c))
        cons_c = [u_c >= 0.0, u_c <= 1.0] + [
            cp.norm2(e0_p[t * r : (t + 1) * r] + sol_cpu.Gamma_perp_np64[t * r : (t + 1) * r, :] @ u_c) <= delta_safe
            for t in range(H)
        ]
        prob_cond = cp.Problem(obj_c, cons_c)
        r_cl_cd8 = _eval_cvx_prob(prob_cond, u_c, "Clarabel Condensed (1e-8)", {"solver": cp.CLARABEL}, opt_ref)
        rows.append(r_cl_cd8)

        # FISTA-AL CPU BLAS Warm
        for _ in range(n_warmup):
            sol_cpu.solve(z_src, z_tgt, delta_safe=delta_safe, u_max=1.0, z_tube_ref=z_src, u_init=u_warm)
        ts_f = []
        last_f = None
        for _ in range(max(40, n_runs)):
            t0 = time.perf_counter()
            last_f = sol_cpu.solve(z_src, z_tgt, delta_safe=delta_safe, u_max=1.0, z_tube_ref=z_src, u_init=u_warm)
            ts_f.append((time.perf_counter() - t0) * 1000.0)
        arr_f = np.array(ts_f, dtype=np.float64)
        rows.append({
            "horizon": H,
            "latent_dim": r,
            "solver": "FISTA-AL CPU BLAS Warm",
            "mean_ms": float(np.mean(arr_f)),
            "p95_ms": float(np.percentile(arr_f, 95)),
            "lq_cost": float(last_f["lq_cost"]),
            "opt_gap_pct": max(0.0, (float(last_f["lq_cost"]) - opt_ref) / max(1e-8, abs(opt_ref)) * 100.0),
            "constraint_sat_rate": float(last_f["constraint_sat_rate"]),
            "max_offtarget": float(last_f["max_offtarget"]),
        })

        if has_cuda:
            sol_gpu = CondensedSafeMPCSolver(A, B_top, P_off, horizon=H, device="cuda", backend="torch")
            for bs in (64, 256):
                z0_b = np.repeat(z_src[None, :], bs, axis=0)
                zt_b = np.repeat(z_tgt[None, :], bs, axis=0)
                uw_b = np.repeat(u_warm[None, :, :], bs, axis=0)
                for _ in range(n_warmup):
                    sol_gpu.solve_batch(z0_b, zt_b, delta_safe=delta_safe, u_max=1.0, z_tube_ref_batch=z0_b, u_init_batch=uw_b)
                _sync_if_cuda(sol_gpu.device)
                ts_g = []
                last_g = None
                for _ in range(max(40, n_runs)):
                    _sync_if_cuda(sol_gpu.device)
                    t0 = time.perf_counter()
                    last_g = sol_gpu.solve_batch(z0_b, zt_b, delta_safe=delta_safe, u_max=1.0, z_tube_ref_batch=z0_b, u_init_batch=uw_b)
                    _sync_if_cuda(sol_gpu.device)
                    ts_g.append((time.perf_counter() - t0) * 1000.0 / bs)
                arr_g = np.array(ts_g, dtype=np.float64)
                rows.append({
                    "horizon": H,
                    "latent_dim": r,
                    "solver": f"FISTA-AL GPU B={bs}/traj",
                    "mean_ms": float(np.mean(arr_g)),
                    "p95_ms": float(np.percentile(arr_g, 95)),
                    "lq_cost": float(last_g["lq_cost"]),
                    "opt_gap_pct": max(0.0, (float(last_g["lq_cost"]) - opt_ref) / max(1e-8, abs(opt_ref)) * 100.0),
                    "constraint_sat_rate": float(last_g["constraint_sat_rate"]),
                    "max_offtarget": float(np.mean(last_g["max_offtarget"])),
                })

        print(
            f"  H={H:2d}: FISTA-CPU={rows[-3 if has_cuda else -1]['mean_ms']:.2f}ms | "
            f"Clar-Sp(1e-8)={r_cl_sp8['mean_ms']:.2f}ms | Clar-Sp(1e-3)={r_cl_sp3['mean_ms']:.2f}ms | "
            f"SCS-Sp(1e-3)={r_scs_sp3['mean_ms']:.2f}ms | Clar-Cond={r_cl_cd8['mean_ms']:.2f}ms",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "mpc_sparse_conic_audit.csv", index=False)
    return df


def run_operator_and_nonzero_audit(weights_dir: Path, data_dir: Path, out_dir: Path) -> None:
    print("\n=== [Revision Audit 2] Operator Power Norms ||A^t||_2 & Non-Zero z0 / Guard Diagnostics ===", flush=True)
    w = np.load(weights_dir / "norman_kgc_seed0.npz", allow_pickle=True)
    A_kgc = w["A"].astype(np.float64)
    B_kgc = w["B"].astype(np.float64)
    C_kgc = w["C"].astype(np.float64)

    # Fit No-Stiefel & EDMD on real Norman seed=0 to get exact ||A^t||_2 curves and gene-space rollout norms
    adata = load_gears_perturb_h5ad("norman", data_dir)
    prep0 = prepare_perturb_splits(adata, seed=0, n_hvg=1000)
    X, U, conds, ctrl_mask, pert_feats, split_map = (
        prep0["X"], prep0["U"], prep0["conds"], prep0["ctrl_mask"], prep0["pert_feats"], prep0["split_map"]
    )
    x_ctrl = X[ctrl_mask]
    ctrl_mean = x_ctrl.mean(axis=0)
    tr_mask = np.isin(conds, [c for c, sp in split_map.items() if sp == "train"])
    x_tr, u_tr = X[tr_mask], U[tr_mask]

    edmd = UnconstrainedEDMD(latent_dim=64, reg=1e-3, horizon=3).fit(x_ctrl, x_tr, u_tr)
    kgc_ns = fit_kgc_system(
        x_ctrl, x_tr, u_tr, prep0["pert_list"],
        dose_mode=False, latent_dim=64, bilinear_rank=12, horizon=3, gamma_schur=0.95,
        stiefel_contraction=False, epochs=55, batch_size=512, seed=0, gene_pert_features=pert_feats,
    )
    A_ns, B_ns, C_ns, _ = kgc_ns.extract_matrices()

    # 1. Scale-invariant operator power norms ||A^t||_2 and gene-space 20-step forced rollout ||C z_t||_2
    pow_rows = []
    Ap_k = np.eye(64)
    Ap_ns = np.eye(64)
    Ap_e = np.eye(64)
    zk = np.zeros(64)
    zns = np.zeros(64)
    ze = np.zeros(64)
    for t in range(1, 21):
        Ap_k = A_kgc @ Ap_k
        Ap_ns = A_ns @ Ap_ns
        Ap_e = edmd.A @ Ap_e
        zk = A_kgc @ zk + B_kgc[:, 0]
        zns = A_ns @ zns + B_ns[:, 0]
        ze = edmd.A @ ze + edmd.B[:, 0]
        pow_rows.append({
            "step": t,
            "kgc_stiefel_power_norm": float(np.linalg.svd(Ap_k, compute_uv=False)[0]),
            "kgc_nostiefel_power_norm": float(np.linalg.svd(Ap_ns, compute_uv=False)[0]),
            "edmd_power_norm": float(np.linalg.svd(Ap_e, compute_uv=False)[0]),
            "kgc_stiefel_gene_norm": float(np.linalg.norm(C_kgc @ zk)),
            "kgc_nostiefel_gene_norm": float(np.linalg.norm(C_ns @ zns)),
            "edmd_gene_norm": float(np.linalg.norm(edmd.W_pca @ ze)),
            "kgc_stiefel_latent_norm": float(np.linalg.norm(zk)),
            "edmd_latent_norm": float(np.linalg.norm(ze)),
        })
    df_pow = pd.DataFrame(pow_rows)
    df_pow.to_csv(out_dir / "operator_power_norms.csv", index=False)
    print(
        f"  [Power ||A^t||_2 @ t=1,20] Stiefel={df_pow['kgc_stiefel_power_norm'].iloc[0]:.4f}->{df_pow['kgc_stiefel_power_norm'].iloc[-1]:.4f} | "
        f"No-Stiefel={df_pow['kgc_nostiefel_power_norm'].iloc[0]:.4f}->{df_pow['kgc_nostiefel_power_norm'].iloc[-1]:.4f} | "
        f"EDMD={df_pow['edmd_power_norm'].iloc[0]:.4f}->{df_pow['edmd_power_norm'].iloc[-1]:.4f}",
        flush=True,
    )

    # 2. Non-zero initial state (z0 != 0 -> z_tgt = 0) & zero-init (z0 = 0 -> z_tgt != 0) guard/RPI-cap/reachable-projection audit
    sel, _ = select_cocktail_submodular(A_kgc, B_kgc, budget_k=8, horizon=6)
    B_top = B_kgc[:, sel[:8]]
    rng = np.random.default_rng(2026)

    # Construct 20 realistic perturbed states z_pert_i via single/pair training perturbations in latent space
    pert_states = []
    for i in range(20):
        idx_a = int(sel[i % len(sel)])
        idx_b = int((i * 7 + 3) % B_kgc.shape[1])
        z_p = (B_kgc[:, idx_a] + 0.5 * B_kgc[:, idx_b]) * (0.8 + 0.4 * (i % 3))
        pert_states.append(z_p)

    audit_rows = []
    for scenario in ("zero_to_target", "nonzero_to_healthy"):
        for regime_name, w_scale, tau_d, delta_frac in [
            ("nominal_w0.01_tau0", 0.01, 0, 0.25),
            ("mismatch_w0.03_tau0", 0.03, 0, 0.25),
            ("delay_w0.02_tau3", 0.02, 3, 0.25),
            ("tight_w0.01_tau0_d0.10", 0.01, 0, 0.10),
        ]:
            feas_list, sat_list, guard_list, box_list, cap_list, err_list, proj_err_list = [], [], [], [], [], [], []
            for ti, zp in enumerate(pert_states):
                if scenario == "zero_to_target":
                    z_src = np.zeros(64, dtype=np.float64)
                    z_tgt = zp.copy()
                else:
                    z_src = zp.copy()
                    z_tgt = np.zeros(64, dtype=np.float64)

                dz = z_tgt - z_src
                dz_n = float(np.linalg.norm(dz))
                u_dir = dz / (dz_n + 1e-12)
                P_off = np.eye(64, dtype=np.float64) - np.outer(u_dir, u_dir)
                delta_safe = delta_frac * dz_n

                # Compute reachable box-constrained reference endpoint (large delta_safe = 100.0)
                sol_uncon = CondensedSafeMPCSolver(A_kgc, B_top, P_off, horizon=8, backend="numpy")
                res_reach = sol_uncon.solve(z_src, z_tgt, delta_safe=100.0, u_max=1.0, z_tube_ref=z_src)
                z_reach = res_reach["z_traj"][-1]

                tc = TubeSafeMPCController(A_kgc, B_top, P_off, horizon=8, backend="numpy")
                raw_rpi = w_scale / max(0.04, 1.0 - min(0.96, tc.gamma_cl)) + tau_d * w_scale
                rpi_margin = tc.estimate_rpi_margin(w_bound=w_scale, delay_steps=tau_d, max_frac=0.45, delta_safe=delta_safe)
                cap_list.append(1.0 if raw_rpi > 0.45 * delta_safe else 0.0)

                z_cur = z_src.copy()
                u_queue: List[np.ndarray] = []
                u_warm = None
                z_nom_prev = None
                offs = []
                feas_steps = 0
                guard_hits = 0
                box_hits = 0
                n_steps = 12
                for t in range(n_steps):
                    pending = [] if tau_d == 0 else u_queue[max(0, len(u_queue) - tau_d) :]
                    out = tc.step(
                        z_meas=z_cur, z_tgt=z_tgt, z_ref=z_src, delta_safe=delta_safe, u_max=1.0,
                        delay_buffer=pending, tube_margin=rpi_margin, u_warm=u_warm, z_nom_prev=z_nom_prev,
                    )
                    u_cmd = out["u_apply"]
                    u_warm = out["u_warm_next"]
                    z_nom_prev = out["z_nom_next"]
                    if out["feasible"]:
                        feas_steps += 1
                    if out.get("guard_triggered", False):
                        guard_hits += 1
                    if out.get("box_saturated", False):
                        box_hits += 1
                    u_queue.append(u_cmd)
                    u_eff = u_queue[t - tau_d] if t >= tau_d else np.zeros_like(u_cmd)
                    w_vec = rng.normal(size=64)
                    w_vec = w_vec / (np.linalg.norm(w_vec) + 1e-12) * w_scale
                    z_cur = A_kgc @ z_cur + B_top @ u_eff + w_vec
                    offs.append(float(np.linalg.norm(P_off @ (z_cur - z_src))))

                feas_list.append(feas_steps / n_steps)
                sat_list.append(float(np.mean(np.array(offs) <= delta_safe + 1e-6)))
                guard_list.append(guard_hits / n_steps)
                box_list.append(box_hits / n_steps)
                err_list.append(float(np.linalg.norm(z_cur - z_tgt) / (dz_n + 1e-8)))
                proj_err_list.append(float(np.linalg.norm(z_cur - z_reach) / (np.linalg.norm(z_src - z_reach) + 1e-8)))

            audit_rows.append({
                "scenario": scenario,
                "regime": regime_name,
                "n_targets": 20,
                "rec_feas_rate": float(np.mean(feas_list)),
                "constraint_sat_rate": float(np.mean(sat_list)),
                "guard_trigger_rate": float(np.mean(guard_list)),
                "box_sat_rate": float(np.mean(box_list)),
                "rpi_capped_rate": float(np.mean(cap_list)),
                "target_error_mean": float(np.mean(err_list)),
                "reachable_proj_error_mean": float(np.mean(proj_err_list)),
            })
            print(
                f"  [{scenario:18s} | {regime_name:22s}] feas={np.mean(feas_list)*100:.1f}%, sat={np.mean(sat_list)*100:.1f}%, "
                f"guard={np.mean(guard_list)*100:.1f}%, cap={np.mean(cap_list)*100:.0f}%, err={np.mean(err_list):.3f}, proj_err={np.mean(proj_err_list):.3f}",
                flush=True,
            )

    pd.DataFrame(audit_rows).to_csv(out_dir / "mpc_nonzero_guard_audit.csv", index=False)


def run_sciplex4_3seed_audit(data_dir: Path, out_dir: Path, seeds: List[int] = [0, 1, 2]) -> pd.DataFrame:
    print("\n=== [Revision Audit 3] Controlled 3-Seed Sci-Plex4 Dual-Drug Ablation (Matched Hyperparams) ===", flush=True)
    X, meta, _ = load_sciplex4_dual_drug(data_dir, n_hvg=2000, min_umi=400)
    rows: List[Dict[str, object]] = []
    dev = get_device()

    for cl in ["A549", "MCF7"]:
        cm = (meta["cell_type"] == cl).to_numpy()
        Xc = X[cm]
        mc = meta.loc[cm].reset_index(drop=True)
        veh = ((mc["dose1"] == 0) & (mc["dose2"] == 0)).to_numpy()
        x_ctrl = Xc[veh]
        ctrl_mean = x_ctrl.mean(axis=0)

        all_drugs = sorted((set(mc["drug1"]) | set(mc["drug2"])) - {"DMSO", "UNK", ""})
        d2i = {d: i for i, d in enumerate(all_drugs)}
        U = np.zeros((len(Xc), len(all_drugs)), dtype=np.float32)
        d1_arr = pd.to_numeric(mc["dose1"], errors="coerce").fillna(0.0).to_numpy()
        d2_arr = pd.to_numeric(mc["dose2"], errors="coerce").fillna(0.0).to_numpy()
        n1_arr = mc["drug1"].astype(str).to_numpy()
        n2_arr = mc["drug2"].astype(str).to_numpy()
        act1 = np.isin(n1_arr, all_drugs) & (d1_arr > 0.0)
        act2 = np.isin(n2_arr, all_drugs) & (d2_arr > 0.0)
        for idx in np.where(act1)[0]:
            U[idx, d2i[n1_arr[idx]]] = np.log10(1.0 + float(d1_arr[idx]))
        for idx in np.where(act2)[0]:
            U[idx, d2i[n2_arr[idx]]] = np.log10(1.0 + float(d2_arr[idx]))
        is_dual = act1 & act2

        dual_conds_base = sorted(set(mc.loc[is_dual, "oligo"].apply(lambda s: "_".join(s.split("_")[:4]))))
        cond_key = mc["oligo"].apply(lambda s: "_".join(s.split("_")[:4])).to_numpy()

        for seed in seeds:
            rng = np.random.default_rng(42 + seed)
            dual_conds = list(dual_conds_base)
            rng.shuffle(dual_conds)
            n_te = max(4, int(0.35 * len(dual_conds)))
            te_conds = set(dual_conds[:n_te])
            te_mask = np.isin(cond_key, list(te_conds))
            tr_mask = (~veh) & (~te_mask) & (U.sum(axis=1) > 0)

            # Strictly matched hyperparameters: epochs=45, batch_size=512 across all KGC variants
            kgc_sg = fit_kgc_system(
                x_ctrl, Xc[tr_mask], U[tr_mask], all_drugs,
                dose_mode=True, latent_dim=48, bilinear_rank=10, horizon=3, gamma_schur=0.95,
                bilin_max_gain=0.04, epochs=45, batch_size=512, seed=seed,
            )
            kgc_lin = fit_kgc_system(
                x_ctrl, Xc[tr_mask], U[tr_mask], all_drugs,
                dose_mode=True, latent_dim=48, bilinear_rank=0, horizon=3, gamma_schur=0.95,
                epochs=45, batch_size=512, seed=seed,
            )
            kgc_unc = fit_kgc_system(
                x_ctrl, Xc[tr_mask], U[tr_mask], all_drugs,
                dose_mode=True, latent_dim=48, bilinear_rank=10, horizon=3, gamma_schur=0.95,
                bilin_max_gain=None, epochs=45, batch_size=512, seed=seed,
            )
            edmd = UnconstrainedEDMD(latent_dim=48).fit(x_ctrl, Xc[tr_mask], U[tr_mask])

            u_te_list, y_te_list, de_list = [], [], []
            for ck in sorted(te_conds):
                m = cond_key == ck
                if m.sum() < 5:
                    continue
                u_te_list.append(U[m][0])
                y_m = Xc[m].mean(axis=0)
                y_te_list.append(y_m - ctrl_mean)
                de_list.append(np.argsort(np.abs(y_m - ctrl_mean))[::-1][:20])

            u_te = np.stack(u_te_list, axis=0)
            y_te = np.stack(y_te_list, axis=0)
            with torch.no_grad():
                x0_m = torch.tensor(ctrl_mean[None, :], dtype=torch.float32, device=dev).expand(len(u_te), -1)
                ut_t = torch.tensor(u_te, dtype=torch.float32, device=dev)
                p_sg = kgc_sg.forward_x(x0_m, ut_t)[0].cpu().numpy() - ctrl_mean[None, :]
                p_lin = kgc_lin.forward_x(x0_m, ut_t)[0].cpu().numpy() - ctrl_mean[None, :]
                p_unc = kgc_unc.forward_x(x0_m, ut_t)[0].cpu().numpy() - ctrl_mean[None, :]
            p_edmd = edmd.predict_delta(u_te)
            p_cpa = fit_and_predict_cpa(x_ctrl, Xc[tr_mask], U[tr_mask], u_te, dose_mode=True, epochs=45, batch_size=512, seed=seed)

            for m_name, yp in [
                ("KGC-MPC (Small-Gain Bilinear)", p_sg),
                ("KGC-Linear (No Bilin)", p_lin),
                ("KGC-Bilinear (Unclamped)", p_unc),
                ("CPA-style Dose-AE", p_cpa),
                ("Unconstrained-EDMD", p_edmd),
            ]:
                met = evaluate_perturbation_predictions(y_te, yp, de_list)
                rows.append({"cell_line": cl, "seed": seed, "n_test_dual": len(u_te), "method": m_name, **met})
            print(f"  [{cl} seed={seed}] SG MSE={rows[-5]['all_mse']:.4f} (r={rows[-5]['de20_pearson']:.3f}) | Unc MSE={rows[-3]['all_mse']:.4f} | CPA MSE={rows[-2]['all_mse']:.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "sciplex4_dual_drug_3seed.csv", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/content/paper3_rev/data"))
    parser.add_argument("--weights-dir", type=Path, default=Path("/content/paper3_rev/weights"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/paper3_rev/results"))
    parser.add_argument("--skip-sciplex4", action="store_true")
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    run_sparse_conic_audit(args.weights_dir, args.out_dir)
    run_operator_and_nonzero_audit(args.weights_dir, args.data_dir, args.out_dir)
    if not args.skip_sciplex4:
        run_sciplex4_3seed_audit(args.data_dir, args.out_dir)

    env = {
        "paper": "Paper 3 (KGC-MPC)",
        "benchmark": "Reviewer Revision Audit (Sparse vs Condensed Clarabel/SCS, Operator Power Norms, Non-Zero z0/Guard, 3-Seed Sci-Plex4)",
        "torch": torch.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        **_query_gpu_info(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "environment_revision_l4.json").write_text(json.dumps(env, indent=2) + "\n")
    print(f"\n[DONE] Revision audit completed in {env['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
