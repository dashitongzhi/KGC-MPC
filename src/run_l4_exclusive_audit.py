"""Verified exclusive NVIDIA L4 cross-GPU FISTA-AL batch-crossover, conic scaling, and N=20 RPI Tube-MPC audit."""
from __future__ import annotations

import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _query_nvidia_smi() -> Tuple[str, float, float, str, List[str]]:
    gpu_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in gpu_out.splitlines()[0].split(",")]
    gpu_name = parts[0]
    mem_total = float(parts[1])
    mem_used = float(parts[2])
    driver_ver = parts[3] if len(parts) > 3 else ""

    apps_out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    procs = [line.strip() for line in apps_out.splitlines() if line.strip()]
    return gpu_name, mem_total, mem_used, driver_ver, procs


def _wait_for_exclusive_gpu(max_wait_cycles: int = 6, sleep_sec: int = 30, vram_limit_frac: float = 0.85) -> Dict[str, object]:
    """Wait for zero competing CUDA compute apps and verify VRAM headroom before initializing CUDA."""
    wait_cycles = 0
    while True:
        gpu_name, mem_total, mem_used, driver_ver, procs = _query_nvidia_smi()
        vram_frac = mem_used / max(1.0, mem_total)
        if vram_frac > vram_limit_frac:
            print(
                f"VRAM_BLOCKER: {gpu_name} memory used {mem_used:.0f}/{mem_total:.0f} MiB ({vram_frac * 100:.1f}% > 85%)",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(2)
        if len(procs) == 0:
            break
        if wait_cycles >= max_wait_cycles:
            print(
                f"BUSY_GPU_BLOCKER: competing compute apps still active after {max_wait_cycles * sleep_sec}s: {procs}",
                file=sys.stderr,
                flush=True,
            )
            sys.exit(3)
        print(
            f"[Exclusive Guard] Waiting {sleep_sec}s for {len(procs)} active CUDA process(es) ({wait_cycles + 1}/{max_wait_cycles}): {procs}",
            flush=True,
        )
        time.sleep(sleep_sec)
        wait_cycles += 1

    return {
        "gpu": gpu_name,
        "vram_total_mib": mem_total,
        "vram_used_before_mib": mem_used,
        "driver_version": driver_ver,
        "active_compute_procs_before": len(procs),
        "wait_cycles": wait_cycles,
    }


def _count_competing_procs_during_run() -> Tuple[int, List[str]]:
    _, _, _, _, procs = _query_nvidia_smi()
    own_pid = str(os.getpid())
    competing = []
    for line in procs:
        pid_tok = line.split(",")[0].strip()
        if pid_tok != own_pid:
            competing.append(line)
    return len(competing), procs


def _summarize_times(
    wall_ms: List[float],
    evt_ms: Optional[List[float]],
    last_res: Dict[str, object],
    opt_ref_cost: Optional[float] = None,
    max_off_val: Optional[float] = None,
) -> Dict[str, float]:
    w_arr = np.asarray(wall_ms, dtype=np.float64)
    if evt_ms is not None and len(evt_ms) > 0:
        e_arr = np.asarray(evt_ms, dtype=np.float64)
        e_mean, e_p50, e_p95, e_p99 = (
            float(np.mean(e_arr)),
            float(np.percentile(e_arr, 50)),
            float(np.percentile(e_arr, 95)),
            float(np.percentile(e_arr, 99)),
        )
    else:
        e_mean = e_p50 = e_p95 = e_p99 = float("nan")

    lq_cost = float(last_res["lq_cost"])
    gap = 0.0 if opt_ref_cost is None else max(0.0, (lq_cost - opt_ref_cost) / max(1e-8, abs(opt_ref_cost)) * 100.0)
    feasible_val = float(last_res["feasible_rate"]) if "feasible_rate" in last_res else (1.0 if last_res["feasible"] else 0.0)
    max_off = float(np.mean(last_res["max_offtarget"])) if max_off_val is None else float(max_off_val)

    return {
        "mean_ms": float(np.mean(w_arr)),
        "p50_ms": float(np.percentile(w_arr, 50)),
        "p95_ms": float(np.percentile(w_arr, 95)),
        "p99_ms": float(np.percentile(w_arr, 99)),
        "cuda_event_mean_ms": e_mean,
        "cuda_event_p50_ms": e_p50,
        "cuda_event_p95_ms": e_p95,
        "cuda_event_p99_ms": e_p99,
        "constraint_sat_rate": float(last_res["constraint_sat_rate"]),
        "feasible_rate": feasible_val,
        "max_offtarget": max_off,
        "target_error": float(last_res["relative_target_error"]),
        "control_energy": float(last_res["control_energy"]),
        "lq_cost": lq_cost,
        "opt_gap_pct": float(gap),
    }


def _benchmark_single_solver(
    solver,
    z_src: np.ndarray,
    z_tgt: np.ndarray,
    delta_safe: float,
    warm_start: bool,
    n_warmup: int,
    n_runs: int,
    torch_mod,
    opt_ref_cost: Optional[float] = None,
) -> Dict[str, float]:
    base_res = solver.solve(z_src, z_tgt, delta_safe=delta_safe, u_max=1.0, z_tube_ref=z_src)
    u_warm = np.vstack([base_res["u_traj"][1:], np.zeros((1, solver.k_dim), dtype=np.float64)]) if warm_start else None

    for _ in range(n_warmup):
        solver.solve(z_src, z_tgt, delta_safe=delta_safe, u_max=1.0, z_tube_ref=z_src, u_init=u_warm)

    is_cuda = solver.device.type == "cuda"
    if is_cuda:
        torch_mod.cuda.synchronize(solver.device)

    wall_ms: List[float] = []
    evt_ms: Optional[List[float]] = [] if is_cuda else None
    last_res = base_res
    for _ in range(n_runs):
        if is_cuda:
            torch_mod.cuda.synchronize(solver.device)
            s_evt = torch_mod.cuda.Event(enable_timing=True)
            e_evt = torch_mod.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            s_evt.record()
            last_res = solver.solve(z_src, z_tgt, delta_safe=delta_safe, u_max=1.0, z_tube_ref=z_src, u_init=u_warm)
            e_evt.record()
            torch_mod.cuda.synchronize(solver.device)
            wall_ms.append((time.perf_counter() - t0) * 1000.0)
            evt_ms.append(float(s_evt.elapsed_time(e_evt)))
        else:
            t0 = time.perf_counter()
            last_res = solver.solve(z_src, z_tgt, delta_safe=delta_safe, u_max=1.0, z_tube_ref=z_src, u_init=u_warm)
            wall_ms.append((time.perf_counter() - t0) * 1000.0)

    return _summarize_times(wall_ms, evt_ms, last_res, opt_ref_cost=opt_ref_cost)


def _benchmark_batch_gpu(
    solver,
    z_src: np.ndarray,
    z_tgt: np.ndarray,
    delta_safe: float,
    batch_size: int,
    n_warmup: int,
    n_runs: int,
    torch_mod,
    opt_ref_cost: Optional[float] = None,
) -> Dict[str, float]:
    z0_b = np.repeat(z_src[None, :], batch_size, axis=0)
    ztgt_b = np.repeat(z_tgt[None, :], batch_size, axis=0)
    base_res = solver.solve_batch(z0_b, ztgt_b, delta_safe=delta_safe, u_max=1.0, z_tube_ref_batch=z0_b)
    u_warm_b = np.concatenate([base_res["u_traj"][:, 1:, :], np.zeros((batch_size, 1, solver.k_dim))], axis=1)

    for _ in range(n_warmup):
        solver.solve_batch(z0_b, ztgt_b, delta_safe=delta_safe, u_max=1.0, z_tube_ref_batch=z0_b, u_init_batch=u_warm_b)
    torch_mod.cuda.synchronize(solver.device)

    wall_ms: List[float] = []
    evt_ms: List[float] = []
    last_res = base_res
    for _ in range(n_runs):
        torch_mod.cuda.synchronize(solver.device)
        s_evt = torch_mod.cuda.Event(enable_timing=True)
        e_evt = torch_mod.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        s_evt.record()
        last_res = solver.solve_batch(z0_b, ztgt_b, delta_safe=delta_safe, u_max=1.0, z_tube_ref_batch=z0_b, u_init_batch=u_warm_b)
        e_evt.record()
        torch_mod.cuda.synchronize(solver.device)
        wall_ms.append((time.perf_counter() - t0) * 1000.0 / batch_size)
        evt_ms.append(float(s_evt.elapsed_time(e_evt)) / batch_size)

    return _summarize_times(wall_ms, evt_ms, last_res, opt_ref_cost=opt_ref_cost)


def _benchmark_cvxpy_conic(
    solver_ref,
    z_src: np.ndarray,
    z_tgt: np.ndarray,
    delta_safe: float,
    n_warmup: int,
    n_runs: int,
    solver_name: str,
    opt_ref_cost: Optional[float] = None,
) -> Dict[str, float]:
    import cvxpy as cp

    H, r, k = solver_ref.horizon, solver_ref.r_dim, solver_ref.k_dim
    z0_64 = np.asarray(z_src, dtype=np.float64).reshape(r)
    ztgt_64 = np.asarray(z_tgt, dtype=np.float64).reshape(r)
    z_pred0 = solver_ref.Phi_np64 @ z0_64
    z_tgt_rep = np.tile(ztgt_64, H)
    g_qp = solver_ref.Q_bar_Gamma_np64.T @ (z_pred0 - z_tgt_rep)
    err0 = z0_64 - ztgt_64
    dz0 = z_pred0 - z_tgt_rep
    const_cost = float(solver_ref.q_weight * np.dot(err0, err0) + np.dot(dz0, solver_ref.Q_bar_np64 @ dz0))
    pz_ref = np.tile(solver_ref.P_off_np @ z0_64, H)
    e0_perp = solver_ref.Phi_perp_np64 @ z0_64 - pz_ref

    u_var = cp.Variable(H * k)
    obj = cp.Minimize(cp.quad_form(u_var, cp.psd_wrap(solver_ref.H_qp_np64)) + 2.0 * (g_qp @ u_var) + const_cost)
    cons = [u_var >= 0.0, u_var <= 1.0]
    for t in range(H):
        cons.append(cp.norm2(e0_perp[t * r : (t + 1) * r] + solver_ref.Gamma_perp_np64[t * r : (t + 1) * r, :] @ u_var) <= delta_safe)
    prob = cp.Problem(obj, cons)

    solve_kw = {"solver": cp.CLARABEL} if solver_name == "CLARABEL" else {"solver": cp.SCS, "eps": 1e-4, "max_iters": 5000}
    for _ in range(n_warmup):
        prob.solve(**solve_kw)

    times_ms: List[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        prob.solve(**solve_kw)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    u_raw = u_var.value
    u_val = np.zeros(H * k, dtype=np.float64) if u_raw is None else np.clip(np.asarray(u_raw, dtype=np.float64).reshape(H * k), 0.0, 1.0)
    z_flat = z_pred0 + solver_ref.Gamma_np64 @ u_val
    e_final = (e0_perp + solver_ref.Gamma_perp_np64 @ u_val).reshape(H, r)
    off_norms = np.linalg.norm(e_final, axis=1)
    dz_pred = z_flat - z_tgt_rep
    lq_cost = float(solver_ref.q_weight * np.dot(err0, err0) + np.dot(dz_pred, solver_ref.Q_bar_np64 @ dz_pred) + solver_ref.r_weight * np.dot(u_val, u_val))
    z_end = z_flat.reshape(H, r)[-1]
    target_err = float(np.linalg.norm(z_end - ztgt_64) / (np.linalg.norm(err0) + 1e-8))
    max_off = float(np.max(off_norms))
    viol_rate = float(np.mean(off_norms > delta_safe + 1e-4))
    res = {
        "constraint_sat_rate": float(1.0 - viol_rate),
        "feasible": bool(max_off <= delta_safe + 1e-4),
        "max_offtarget": max_off,
        "relative_target_error": target_err,
        "control_energy": float(np.sum(u_val ** 2)),
        "lq_cost": lq_cost,
    }
    return _summarize_times(times_ms, None, res, opt_ref_cost=opt_ref_cost, max_off_val=max_off)


def _run_n20_tube_mpc_audit(
    A: np.ndarray,
    B: np.ndarray,
    B_top: np.ndarray,
    z_src: np.ndarray,
    torch_mod,
    CondensedSafeMPCSolver,
    TubeSafeMPCController,
) -> List[Dict[str, object]]:
    """Audit N=20 closed-loop RPI Tube-MPC step latency and safety on CPU BLAS, L4 B=1, and batched L4 B=20."""
    r = A.shape[0]
    k = B_top.shape[1]
    C6 = np.zeros((r, r), dtype=np.float64)
    A6 = np.eye(r, dtype=np.float64)
    for _ in range(6):
        C6 += A6
        A6 = A @ A6

    reach_norms = np.linalg.norm(C6 @ B, axis=0)
    top20 = np.argsort(reach_norms)[::-1][:20]
    targets: List[Tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for idx_j in top20:
        z_t = A6 @ z_src + C6 @ B[:, int(idx_j)]
        d_i = (z_t - z_src) / (np.linalg.norm(z_t - z_src) + 1e-8)
        P_i = np.eye(r, dtype=np.float64) - np.outer(d_i, d_i)
        ds_i = 0.25 * float(np.linalg.norm(z_t - z_src))
        targets.append((int(idx_j), z_src.copy(), z_t, P_i, ds_i))

    # Build TubeSafeMPCController per target for CPU BLAS and L4 CUDA B=1
    ctrls_cpu = [TubeSafeMPCController(A, B_top, P_i, horizon=8, backend="numpy") for _, _, _, P_i, _ in targets]
    ctrls_gpu = [TubeSafeMPCController(A, B_top, P_i, horizon=8, device="cuda", backend="torch") for _, _, _, P_i, _ in targets]
    # Warm up CUDA context for TubeSafeMPCController
    _ = ctrls_gpu[0].step(targets[0][1], targets[0][2], targets[0][1], targets[0][4], 1.0)
    torch_mod.cuda.synchronize()

    regimes = [
        ("mismatch_k1", 1.0, 1.0, 0),
        ("mismatch_k5", 5.0, 1.0, 0),
        ("delay_tau3", 1.0, 0.6, 3),
    ]
    rows: List[Dict[str, object]] = []

    # 1. Sequential N=20 episodes on CPU BLAS & L4 B=1 (240 closed-loop steps per regime)
    for reg_name, kappa, u_max, tau in regimes:
        w_bound = 0.008 * kappa
        for backend_tag, ctrls, use_cuda in [
            ("Tube-MPC (CPU BLAS Warm, N=20)", ctrls_cpu, False),
            ("Tube-MPC (L4 B=1 Warm, N=20)", ctrls_gpu, True),
        ]:
            rng = np.random.default_rng(42)
            wall_ms: List[float] = []
            evt_ms: Optional[List[float]] = [] if use_cuda else None
            sats: List[float] = []
            feas: List[float] = []
            max_offs: List[float] = []
            rel_errs: List[float] = []
            energies: List[float] = []

            for ep_i, (_, z0_i, zt_i, P_i, ds_i) in enumerate(targets):
                tc = ctrls[ep_i]
                tm = tc.estimate_rpi_margin(w_bound=w_bound, delay_steps=tau, max_frac=0.45, delta_safe=ds_i)
                z_cur = z0_i.copy()
                u_q: List[np.ndarray] = []
                u_warm = None
                z_nom_prev = None
                ep_offs = []
                ep_energy = 0.0

                for t in range(12):
                    pending = [] if tau == 0 else u_q[max(0, len(u_q) - tau) :]
                    if use_cuda:
                        torch_mod.cuda.synchronize()
                        s_evt = torch_mod.cuda.Event(enable_timing=True)
                        e_evt = torch_mod.cuda.Event(enable_timing=True)
                        t0 = time.perf_counter()
                        s_evt.record()
                        out = tc.step(
                            z_meas=z_cur,
                            z_tgt=zt_i,
                            z_ref=z0_i,
                            delta_safe=ds_i,
                            u_max=u_max,
                            delay_buffer=pending,
                            tube_margin=tm,
                            u_warm=u_warm,
                            z_nom_prev=z_nom_prev,
                        )
                        e_evt.record()
                        torch_mod.cuda.synchronize()
                        wall_ms.append((time.perf_counter() - t0) * 1000.0)
                        evt_ms.append(float(s_evt.elapsed_time(e_evt)))
                    else:
                        t0 = time.perf_counter()
                        out = tc.step(
                            z_meas=z_cur,
                            z_tgt=zt_i,
                            z_ref=z0_i,
                            delta_safe=ds_i,
                            u_max=u_max,
                            delay_buffer=pending,
                            tube_margin=tm,
                            u_warm=u_warm,
                            z_nom_prev=z_nom_prev,
                        )
                        wall_ms.append((time.perf_counter() - t0) * 1000.0)

                    u_cmd = out["u_apply"]
                    u_warm = out["u_warm_next"]
                    z_nom_prev = out["z_nom_next"]
                    feas.append(float(out["feasible"]))
                    u_q.append(u_cmd)
                    u_eff = u_q[t - tau] if t >= tau else np.zeros_like(u_cmd)
                    ep_energy += float(np.sum(u_eff ** 2))

                    w_raw = rng.normal(size=r)
                    w_orth = P_i @ w_raw
                    w_orth = w_orth / (np.linalg.norm(w_orth) + 1e-8) * w_bound
                    z_cur = A @ z_cur + B_top @ u_eff + w_orth
                    off_t = float(np.linalg.norm(P_i @ (z_cur - z0_i)))
                    ep_offs.append(off_t)
                    sats.append(float(off_t <= ds_i + 1e-6))

                max_offs.append(float(np.max(ep_offs)))
                rel_errs.append(float(np.linalg.norm(z_cur - zt_i) / (np.linalg.norm(z0_i - zt_i) + 1e-8)))
                energies.append(ep_energy)

            w_arr = np.asarray(wall_ms, dtype=np.float64)
            e_arr = np.asarray(evt_ms, dtype=np.float64) if evt_ms is not None else None
            rows.append({
                "sweep_type": "n20_tube_mpc",
                "regime": reg_name,
                "latent_dim": r,
                "horizon": 8,
                "n_actuators": k,
                "batch_size": 1,
                "solver": backend_tag,
                "mean_ms": float(np.mean(w_arr)),
                "p50_ms": float(np.percentile(w_arr, 50)),
                "p95_ms": float(np.percentile(w_arr, 95)),
                "p99_ms": float(np.percentile(w_arr, 99)),
                "cuda_event_mean_ms": float(np.mean(e_arr)) if e_arr is not None else float("nan"),
                "cuda_event_p50_ms": float(np.percentile(e_arr, 50)) if e_arr is not None else float("nan"),
                "cuda_event_p95_ms": float(np.percentile(e_arr, 95)) if e_arr is not None else float("nan"),
                "cuda_event_p99_ms": float(np.percentile(e_arr, 99)) if e_arr is not None else float("nan"),
                "constraint_sat_rate": float(np.mean(sats)),
                "feasible_rate": float(np.mean(feas)),
                "max_offtarget": float(np.mean(max_offs)),
                "target_error": float(np.mean(rel_errs)),
                "control_energy": float(np.mean(energies)),
                "lq_cost": float("nan"),
                "opt_gap_pct": float("nan"),
            })

    # 2. Batched B=20 closed-loop RPI Tube-MPC on NVIDIA L4 (target 0 subspace across B=20 perturbed states)
    B_batch = 20
    _, z0_ref, zt_shared, P_shared, ds_shared = targets[0]
    sol_gpu_b20 = CondensedSafeMPCSolver(A, B_top, P_shared, horizon=8, device="cuda", backend="torch")
    tc_ref = ctrls_gpu[0]
    K_anc = tc_ref.K_anc
    A_pow_H = np.linalg.matrix_power(A, 8)
    A_powers = [np.linalg.matrix_power(A, s) for s in range(1, 9)]

    for reg_name, kappa, u_max, tau in regimes:
        w_bound = 0.008 * kappa
        rpi_margin = tc_ref.estimate_rpi_margin(w_bound=w_bound, delay_steps=tau, max_frac=0.45, delta_safe=ds_shared)

        def _run_batched_episode(ep_seed: int, measure: bool, wall_out: List[float], evt_out: List[float]) -> Tuple[float, float, float, float]:
            rng_b = np.random.default_rng(ep_seed)
            eps0 = rng_b.normal(size=(B_batch, r)) @ P_shared.T
            eps0_norm = np.linalg.norm(eps0, axis=1, keepdims=True) + 1e-8
            z_cur_b = np.repeat(z0_ref[None, :], B_batch, axis=0) + eps0 / eps0_norm * (0.05 * ds_shared)
            zt_b = np.repeat(zt_shared[None, :], B_batch, axis=0)
            zref_b = np.repeat(z0_ref[None, :], B_batch, axis=0)
            u_q_b: List[np.ndarray] = []
            u_warm_b = None
            z_nom_prev_b = None
            step_sats = []
            step_feas = []
            step_offs = []
            energy_b = np.zeros(B_batch, dtype=np.float64)

            for t in range(12):
                pending_b = [] if tau == 0 else u_q_b[max(0, len(u_q_b) - tau) :]
                if measure:
                    torch_mod.cuda.synchronize()
                    s_evt = torch_mod.cuda.Event(enable_timing=True)
                    e_evt = torch_mod.cuda.Event(enable_timing=True)
                    t0 = time.perf_counter()
                    s_evt.record()

                z_hat_b = z_cur_b.copy()
                for up in pending_b:
                    z_hat_b = z_hat_b @ A.T + up @ B_top.T
                min_unf = np.zeros(B_batch, dtype=np.float64)
                for Ap in A_powers:
                    dz_u = ((z_hat_b @ Ap.T) - zref_b) @ P_shared.T
                    min_unf = np.maximum(min_unf, np.linalg.norm(dz_u, axis=1))
                delta_min = np.minimum(ds_shared, min_unf + 1e-4)
                delta_tight = float(min(ds_shared, max(float(np.max(delta_min)), ds_shared - rpi_margin)))

                nom_b = sol_gpu_b20.solve_batch(
                    z_hat_b, zt_b, delta_safe=delta_tight, u_max=u_max, z_tube_ref_batch=zref_b, u_init_batch=u_warm_b
                )
                u_nom_b = nom_b["u_traj"]
                v0_b = np.clip(u_nom_b[:, 0, :], 0.0, u_max)
                if z_nom_prev_b is not None:
                    err_b = z_hat_b - z_nom_prev_b
                    u_cand_b = np.clip(v0_b - err_b @ K_anc.T, 0.0, u_max)
                    one_step_off = np.linalg.norm(((z_hat_b @ A.T + u_cand_b @ B_top.T) - zref_b) @ P_shared.T, axis=1)
                    ok_guard = (one_step_off <= ds_shared + 1e-6)[:, None]
                    u_apply_b = np.where(ok_guard, u_cand_b, v0_b)
                else:
                    u_apply_b = v0_b
                z_nom_next_b = z_hat_b @ A.T + u_apply_b @ B_top.T
                u_warm_next_b = np.concatenate([u_nom_b[:, 1:, :], np.zeros((B_batch, 1, k))], axis=1)

                if measure:
                    e_evt.record()
                    torch_mod.cuda.synchronize()
                    wall_out.append((time.perf_counter() - t0) * 1000.0 / B_batch)
                    evt_out.append(float(s_evt.elapsed_time(e_evt)) / B_batch)

                u_warm_b = u_warm_next_b
                z_nom_prev_b = z_nom_next_b
                u_q_b.append(u_apply_b)
                u_eff_b = u_q_b[t - tau] if t >= tau else np.zeros_like(u_apply_b)
                energy_b += np.sum(u_eff_b ** 2, axis=1)

                w_raw = rng_b.normal(size=(B_batch, r)) @ P_shared.T
                w_norm = np.linalg.norm(w_raw, axis=1, keepdims=True) + 1e-8
                z_cur_b = z_cur_b @ A.T + u_eff_b @ B_top.T + (w_raw / w_norm) * w_bound
                offs_t = np.linalg.norm((z_cur_b - zref_b) @ P_shared.T, axis=1)
                step_offs.append(offs_t)
                step_sats.append((offs_t <= ds_shared + 1e-6).astype(np.float64))
                step_feas.append(float(nom_b["feasible_rate"]))

            rel_err = float(np.mean(np.linalg.norm(z_cur_b - zt_b, axis=1) / (np.linalg.norm(z0_ref - zt_shared) + 1e-8)))
            return (
                float(np.mean(step_sats)),
                float(np.mean(step_feas)),
                float(np.mean(np.max(np.stack(step_offs, axis=0), axis=0))),
                rel_err,
            )

        dummy_w: List[float] = []
        dummy_e: List[float] = []
        for warm_i in range(5):
            _run_batched_episode(200 + warm_i, False, dummy_w, dummy_e)

        wall_b20: List[float] = []
        evt_b20: List[float] = []
        sat_list, feas_list, off_list, err_list = [], [], [], []
        for ep_idx in range(30):
            s_v, f_v, o_v, e_v = _run_batched_episode(1000 + ep_idx, True, wall_b20, evt_b20)
            sat_list.append(s_v)
            feas_list.append(f_v)
            off_list.append(o_v)
            err_list.append(e_v)

        w_arr = np.asarray(wall_b20, dtype=np.float64)
        e_arr = np.asarray(evt_b20, dtype=np.float64)
        rows.append({
            "sweep_type": "n20_tube_mpc",
            "regime": reg_name,
            "latent_dim": r,
            "horizon": 8,
            "n_actuators": k,
            "batch_size": B_batch,
            "solver": "Tube-MPC (L4 B=20 Batched/traj)",
            "mean_ms": float(np.mean(w_arr)),
            "p50_ms": float(np.percentile(w_arr, 50)),
            "p95_ms": float(np.percentile(w_arr, 95)),
            "p99_ms": float(np.percentile(w_arr, 99)),
            "cuda_event_mean_ms": float(np.mean(e_arr)),
            "cuda_event_p50_ms": float(np.percentile(e_arr, 50)),
            "cuda_event_p95_ms": float(np.percentile(e_arr, 95)),
            "cuda_event_p99_ms": float(np.percentile(e_arr, 99)),
            "constraint_sat_rate": float(np.mean(sat_list)),
            "feasible_rate": float(np.mean(feas_list)),
            "max_offtarget": float(np.mean(off_list)),
            "target_error": float(np.mean(err_list)),
            "control_energy": float("nan"),
            "lq_cost": float("nan"),
            "opt_gap_pct": float("nan"),
        })

    for row in rows:
        print(
            f"  [N=20 Tube-MPC {row['regime']:12s}] {row['solver']:34s} | "
            f"wall={row['mean_ms']:.3f}ms evt={row['cuda_event_mean_ms']:.3f}ms | "
            f"feas={row['feasible_rate']*100:.1f}% sat={row['constraint_sat_rate']*100:.1f}%",
            flush=True,
        )
    return rows


def _run_post_teardown_check() -> None:
    """Non-CUDA check executed after main benchmark process tears down its GPU context."""
    _, mem_total, mem_after, _, procs = _query_nvidia_smi()
    env_path = ROOT / "results" / "environment_l4_exclusive.json"
    env_data = json.loads(env_path.read_text())
    env_data["vram_used_after_mib"] = mem_after
    env_data["active_compute_procs_at_finish"] = len(procs)
    env_data["post_finish_compute_apps"] = procs
    env_data["exclusive_gpu_verified"] = bool(
        env_data.get("active_compute_procs_before", -1) == 0
        and env_data.get("competing_compute_procs_during_run", -1) == 0
        and len(procs) == 0
    )
    env_path.write_text(json.dumps(env_data, indent=2) + "\n")
    print(
        f"POST_TEARDOWN_CHECK | exclusive_gpu_verified={env_data['exclusive_gpu_verified']} | "
        f"procs_at_finish={len(procs)} | vram_after={mem_after:.0f}/{mem_total:.0f} MiB",
        flush=True,
    )


def main() -> None:
    if "--post-check" in sys.argv:
        _run_post_teardown_check()
        return

    guard_info = _wait_for_exclusive_gpu()
    print(f"[Exclusive Guard] Clear on {guard_info['gpu']} ({guard_info['vram_used_before_mib']:.0f}/{guard_info['vram_total_mib']:.0f} MiB, procs_before=0)", flush=True)

    import torch
    from kgc_mpc import CondensedSafeMPCSolver, TubeSafeMPCController, select_cocktail_submodular

    try:
        import cvxpy as cp
        has_cvxpy = True
    except ImportError:
        cp = None
        has_cvxpy = False

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for L4 exclusive audit.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    gpu_device_name = torch.cuda.get_device_name(0)

    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    wt = np.load(ROOT / "weights" / "norman_kgc_seed0.npz", allow_pickle=True)
    A = wt["A"].astype(np.float64)
    B = wt["B"].astype(np.float64)
    z_src = wt["z_src"].astype(np.float64)
    z_tgt = wt["z_tgt"].astype(np.float64)
    r_dim = int(A.shape[0])

    sel_sub, _ = select_cocktail_submodular(A, B, budget_k=8, horizon=6)
    B_top = B[:, sel_sub[:8]]
    dz_dir = (z_tgt - z_src) / (np.linalg.norm(z_tgt - z_src) + 1e-8)
    P_off = np.eye(r_dim, dtype=np.float64) - np.outer(dz_dir, dz_dir)
    delta_safe = 0.25 * float(np.linalg.norm(z_tgt - z_src))

    rows: List[Dict[str, object]] = []
    n_warmup = 25
    n_runs = 100
    t_wall_start = time.perf_counter()

    # Sweep 1: Batch-size crossover at H=8, r=64, k=8
    print("\n=== [Exclusive GPU Audit] Sweep 1: Batch-Size Crossover (H=8, r=64, k=8) ===", flush=True)
    sol_cpu_h8 = CondensedSafeMPCSolver(A, B_top, P_off, horizon=8, backend="numpy")
    opt_h8 = None
    if has_cvxpy:
        opt_h8 = _benchmark_cvxpy_conic(sol_cpu_h8, z_src, z_tgt, delta_safe, 2, 5, "CLARABEL")["lq_cost"]
    cpu_h8_ref = _benchmark_single_solver(sol_cpu_h8, z_src, z_tgt, delta_safe, True, 20, n_runs, torch, opt_ref_cost=opt_h8)
    sol_gpu_h8 = CondensedSafeMPCSolver(A, B_top, P_off, horizon=8, device="cuda", backend="torch")
    batch_summary: Dict[str, Dict[str, float]] = {}
    for b_sz in [1, 4, 8, 16, 32, 64, 128, 256]:
        m_bs = _benchmark_batch_gpu(sol_gpu_h8, z_src, z_tgt, delta_safe, b_sz, n_warmup, n_runs, torch, opt_ref_cost=opt_h8)
        rows.append({
            "sweep_type": "batch_size",
            "regime": "nominal_h8",
            "latent_dim": r_dim,
            "horizon": 8,
            "n_actuators": 8,
            "batch_size": b_sz,
            "solver": "FISTA-AL (L4 Batch/traj)",
            **m_bs,
        })
        batch_summary[str(b_sz)] = {
            "wall_mean_ms": m_bs["mean_ms"],
            "cuda_event_mean_ms": m_bs["cuda_event_mean_ms"],
            "opt_gap_pct": m_bs["opt_gap_pct"],
            "constraint_sat_rate": m_bs["constraint_sat_rate"],
        }
        print(
            f"  [Batch B={b_sz:3d}] wall={m_bs['mean_ms']:.3f}ms/traj evt={m_bs['cuda_event_mean_ms']:.3f}ms/traj "
            f"(gap={m_bs['opt_gap_pct']:.2f}% vs CPU-Warm {cpu_h8_ref['mean_ms']:.2f}ms)",
            flush=True,
        )

    crossover_b = next(
        (int(b) for b, v in sorted(((int(k_b), val) for k_b, val in batch_summary.items()), key=lambda x: x[0]) if v["wall_mean_ms"] < cpu_h8_ref["mean_ms"]),
        None,
    )

    # Sweep 2: Horizon scaling at r=64, k=8
    print("\n=== [Exclusive GPU Audit] Sweep 2: Horizon Scaling (H=4..32, r=64, k=8) ===", flush=True)
    for H in [4, 8, 12, 16, 24, 32]:
        sol_cpu = CondensedSafeMPCSolver(A, B_top, P_off, horizon=H, backend="numpy")
        opt_cost = None
        if has_cvxpy:
            n_clar_runs = 10 if H >= 24 else 15
            m_clar = _benchmark_cvxpy_conic(sol_cpu, z_src, z_tgt, delta_safe, 2, n_clar_runs, "CLARABEL")
            opt_cost = m_clar["lq_cost"]
            rows.append({"sweep_type": "horizon", "regime": f"h{H}", "latent_dim": r_dim, "horizon": H, "n_actuators": 8, "batch_size": 1, "solver": "CVXPY-Clarabel (SOCP)", **m_clar})
            if "SCS" in cp.installed_solvers():
                m_scs = _benchmark_cvxpy_conic(sol_cpu, z_src, z_tgt, delta_safe, 2, n_clar_runs, "SCS", opt_ref_cost=opt_cost)
                rows.append({"sweep_type": "horizon", "regime": f"h{H}", "latent_dim": r_dim, "horizon": H, "n_actuators": 8, "batch_size": 1, "solver": "CVXPY-SCS (Conic ADMM)", **m_scs})

        m_cw = _benchmark_single_solver(sol_cpu, z_src, z_tgt, delta_safe, True, 20, n_runs, torch, opt_ref_cost=opt_cost)
        m_cc = _benchmark_single_solver(sol_cpu, z_src, z_tgt, delta_safe, False, 20, n_runs, torch, opt_ref_cost=opt_cost)
        rows.append({"sweep_type": "horizon", "regime": f"h{H}", "latent_dim": r_dim, "horizon": H, "n_actuators": 8, "batch_size": 1, "solver": "FISTA-AL (CPU BLAS Warm)", **m_cw})
        rows.append({"sweep_type": "horizon", "regime": f"h{H}", "latent_dim": r_dim, "horizon": H, "n_actuators": 8, "batch_size": 1, "solver": "FISTA-AL (CPU BLAS Cold)", **m_cc})

        sol_gpu = CondensedSafeMPCSolver(A, B_top, P_off, horizon=H, device="cuda", backend="torch")
        m_gb1 = _benchmark_single_solver(sol_gpu, z_src, z_tgt, delta_safe, True, n_warmup, n_runs, torch, opt_ref_cost=opt_cost)
        m_gb64 = _benchmark_batch_gpu(sol_gpu, z_src, z_tgt, delta_safe, 64, n_warmup, n_runs, torch, opt_ref_cost=opt_cost)
        m_gb256 = _benchmark_batch_gpu(sol_gpu, z_src, z_tgt, delta_safe, 256, n_warmup, n_runs, torch, opt_ref_cost=opt_cost)
        rows.append({"sweep_type": "horizon", "regime": f"h{H}", "latent_dim": r_dim, "horizon": H, "n_actuators": 8, "batch_size": 1, "solver": "FISTA-AL (L4 B=1 Warm)", **m_gb1})
        rows.append({"sweep_type": "horizon", "regime": f"h{H}", "latent_dim": r_dim, "horizon": H, "n_actuators": 8, "batch_size": 64, "solver": "FISTA-AL (L4 B=64/traj)", **m_gb64})
        rows.append({"sweep_type": "horizon", "regime": f"h{H}", "latent_dim": r_dim, "horizon": H, "n_actuators": 8, "batch_size": 256, "solver": "FISTA-AL (L4 B=256/traj)", **m_gb256})
        print(
            f"  [Horizon H={H:2d}] CPU={m_cw['mean_ms']:.2f}ms | L4-B1={m_gb1['mean_ms']:.2f}ms | "
            f"L4-B64={m_gb64['mean_ms']:.3f}ms (evt {m_gb64['cuda_event_mean_ms']:.3f}ms) | "
            f"L4-B256={m_gb256['mean_ms']:.3f}ms (evt {m_gb256['cuda_event_mean_ms']:.3f}ms)",
            flush=True,
        )
        del sol_gpu
        gc.collect()
        torch.cuda.empty_cache()

    # Sweep 3: N=20 closed-loop RPI Tube-MPC latency & safety audit
    print("\n=== [Exclusive GPU Audit] Sweep 3: N=20 Closed-Loop RPI Tube-MPC Audit ===", flush=True)
    n20_rows = _run_n20_tube_mpc_audit(A, B, B_top, z_src, torch, CondensedSafeMPCSolver, TubeSafeMPCController)
    rows.extend(n20_rows)

    competing_during, all_procs_during = _count_competing_procs_during_run()
    wall_seconds = float(time.perf_counter() - t_wall_start)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "mpc_realtime_l4_exclusive.csv", index=False)

    env_meta = {
        "benchmark": "Paper 3 (KGC-MPC) Exclusive NVIDIA L4 Conic, Batch-Crossover & N=20 RPI Tube-MPC Audit",
        "gpu": gpu_device_name,
        "nvidia_smi_name": guard_info["gpu"],
        "vram_total_mib": guard_info["vram_total_mib"],
        "vram_used_before_mib": guard_info["vram_used_before_mib"],
        "driver_version": guard_info["driver_version"],
        "cuda_version": torch.version.cuda,
        "pytorch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "tf32_matmul_enabled": bool(torch.backends.cuda.matmul.allow_tf32),
        "active_compute_procs_before": guard_info["active_compute_procs_before"],
        "competing_compute_procs_during_run": competing_during,
        "all_compute_procs_during_snapshot": all_procs_during,
        "active_compute_procs_at_finish": competing_during,
        "exclusive_gpu_verified": bool(guard_info["active_compute_procs_before"] == 0 and competing_during == 0),
        "wall_seconds": round(wall_seconds, 2),
        "n_rows": len(df_out),
        "cpu_h8_warm_mean_ms": cpu_h8_ref["mean_ms"],
        "crossover_batch_size": crossover_b,
        "batch_crossover_h8_r64": batch_summary,
        "n20_tube_mpc_summary": [
            {
                "regime": r["regime"],
                "solver": r["solver"],
                "mean_ms": r["mean_ms"],
                "cuda_event_mean_ms": None if np.isnan(r["cuda_event_mean_ms"]) else r["cuda_event_mean_ms"],
                "feasible_rate": r["feasible_rate"],
                "constraint_sat_rate": r["constraint_sat_rate"],
            }
            for r in n20_rows
        ],
    }
    (out_dir / "environment_l4_exclusive.json").write_text(json.dumps(env_meta, indent=2) + "\n")
    print(
        f"\nL4_EXCLUSIVE_AUDIT_COMPLETE | wall={wall_seconds:.1f}s | gpu={gpu_device_name} | "
        f"competing_during={competing_during} | crossover_B={crossover_b} | rows={len(df_out)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
