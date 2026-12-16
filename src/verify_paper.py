"""Strict reproducibility, weight-matrix Schur stability, LaTeX, submission bundle, and CSV parity verification for Paper 3 (KGC-MPC)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_log_clean(log_path: Path, is_main: bool = False) -> int | None:
    txt = log_path.read_text(errors="ignore")
    pats = [
        "LaTeX Error",
        "Emergency stop",
        "Undefined control sequence",
        "Warning--",
        "There were undefined citations",
        "There were undefined references",
        "Overfull \\hbox",
        "Overfull \\vbox",
        "Underfull \\hbox",
        "Underfull \\vbox",
        "LaTeX Font Warning",
        "Package hyperref Warning",
        "Package microtype Warning",
    ]
    for pat in pats:
        assert pat not in txt, f"LaTeX log error/warning ({pat!r}) in {log_path.relative_to(ROOT)}"
    if is_main:
        m_pg = re.search(r"Output written on main\.(?:xdv|pdf) \((\d+) pages", txt)
        assert m_pg is not None, "Could not find Output written page count in main.log"
        return int(m_pg.group(1))
    return None


def _verify_r2_theory_diagnostics(r2_diag: dict[str, object], tex_txt: str) -> None:
    """Verify dynamically regenerated r2_theory_diagnostics.json with cross-platform numerical tolerances."""
    rpi_d = r2_diag["rpi_conservatism_norman_seed0"]
    lyap_d = r2_diag["zero_input_lyapunov_boundary"]
    ps_15 = r2_diag["perturb_seq_paired_15blocks"]
    fista_p = r2_diag["fista_al_precision_and_smoothness"]

    assert float(lyap_d["max_lyapunov_residual"]) < 1e-12, f"P0 Lyapunov residual too large: {lyap_d}"
    assert float(lyap_d["eig_min_P0"]) > 1.0 and lyap_d["p0_spd"] is True
    assert float(lyap_d["eig_min_P0_minus_P_dare"]) >= -1e-12 and lyap_d["p0_dominates_p_dare"] is True
    assert "\\label{prop:rpi_tightness}" in tex_txt and "A^{d-1} B_S u_{t-d}" in tex_txt

    # Canonical manuscript RPI numbers + cross-platform float64 tolerance bounds
    assert "5.741" in tex_txt and "9.609" in tex_txt and "0.8102" in tex_txt and "40.3\\%" in tex_txt
    proj_gain = float(rpi_d["exact_projected_offtarget_gain"])
    iso_gain = float(rpi_d["isotropic_submultiplicative_gain"])
    rho_cl = float(rpi_d["rho_cl_spectral_radius"])
    red_pct = float(rpi_d["projected_conservatism_reduction_pct"])
    assert 0.0 < proj_gain < iso_gain, f"Invalid RPI gain ordering: {rpi_d}"
    assert 0.0 < rho_cl < 1.0, f"Unstable ancillary closed-loop spectral radius: {rpi_d}"
    assert abs(proj_gain - 5.741) < 1e-3, f"RPI projected gain drift: {proj_gain}"
    assert abs(iso_gain - 9.609) < 1e-3, f"RPI isotropic gain drift: {iso_gain}"
    assert abs(rho_cl - 0.8102) < 1e-4, f"RPI spectral radius drift: {rho_cl}"
    assert abs(red_pct - 40.3) < 0.1, f"RPI conservatism reduction drift: {red_pct}"

    assert "6/6" in tex_txt and "perturb_seq_seen_6blocks" in r2_diag and "perturb_seq_unseen_prior_9blocks" in r2_diag

    # Canonical manuscript FISTA-AL precision strings + cross-platform FP32 upper-bound tolerances
    assert "1.99\\times 10^{-6}" in tex_txt and "5.66\\times 10^{-8}" in tex_txt
    for h_key in ("H=4", "H=8", "H=16", "H=32"):
        assert h_key in fista_p, f"Missing FISTA-AL precision diagnostics for {h_key}"
        rel_u = float(fista_p[h_key]["rel_u_f32_vs_f64"])
        rel_cost = float(fista_p[h_key]["rel_cost_f32_vs_f64"])
        assert 0.0 <= rel_u < 5.0e-6, f"FISTA-AL {h_key} FP32 control error out of bounds: {rel_u}"
        assert 0.0 <= rel_cost < 5.0e-7, f"FISTA-AL {h_key} FP32 cost error out of bounds: {rel_cost}"
    max_dual_ratio = max(float(v["max_dual_over_rho_delta"]) for v in fista_p.values())
    assert 0.0 <= max_dual_ratio < 0.25, f"FISTA-AL dual ratio exceeds smoothness bound: {max_dual_ratio}"


def main() -> None:
    root_pdf = ROOT / "KGC-MPC_Koopman_Perturbation_Control_IEEE.pdf"
    man_pdf = ROOT / "manuscript" / "main.pdf"
    main_tex = ROOT / "manuscript" / "main.tex"
    main_log = ROOT / "manuscript" / "main.log"
    bib_file = ROOT / "manuscript" / "references.bib"
    res_dir = ROOT / "results"
    wt_dir = ROOT / "weights"
    fig_dir = ROOT / "manuscript" / "figures"
    tab_dir = ROOT / "manuscript" / "tables"
    sub_dir = ROOT / "submission"

    assert root_pdf.is_file() and man_pdf.is_file(), "Missing Paper 3 compiled PDFs."
    assert root_pdf.read_bytes()[:5] == b"%PDF-" and root_pdf.stat().st_size > 200_000, "Invalid compiled PDF."
    sha_root = _sha256(root_pdf)
    sha_man = _sha256(man_pdf)
    assert sha_root == sha_man, "Root PDF and manuscript/main.pdf differ."

    for doc in [
        "README.md",
        "STUDY_GUIDE_CN.md",
        "SUBMISSION_GUIDE.md",
        "LICENSE",
        "CITATION.cff",
        "requirements.txt",
        ".github/workflows/ci.yml",
        "src/apply_author_info.py",
        "src/build_submission_bundle.py",
        "submission/author_profile.template.json",
        "submission/COVER_LETTER_IEEE.md",
        "submission/DECLARATIONS_AND_METADATA.md",
        "submission/cover_letter_ieee_tcst.tex",
        "submission/cover_letter_automatica.tex",
        "submission/cover_letter_ieee_tcyb.tex",
        "submission/highlights_automatica.tex",
        "submission/declaration_of_interest.tex",
        "submission/Cover_Letter_IEEE_TCST.pdf",
        "submission/Cover_Letter_Automatica.pdf",
        "submission/Cover_Letter_IEEE_TCYB.pdf",
        "submission/Highlights_Automatica.pdf",
        "submission/Declaration_of_Interest_Elsevier.pdf",
        "submission/Graphical_Abstract.pdf",
        "submission/Graphical_Abstract.png",
        "colab_kgc_mpc_benchmark.ipynb",
    ]:
        p = ROOT / doc
        assert p.is_file() and p.stat().st_size > 40, f"Missing/empty Paper 3 deliverable: {doc}"

    ga_pdf = sub_dir / "Graphical_Abstract.pdf"
    ga_png = sub_dir / "Graphical_Abstract.png"
    assert ga_pdf.read_bytes()[:5] == b"%PDF-" and ga_pdf.stat().st_size > 5000, "Invalid Graphical_Abstract.pdf"
    assert ga_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and ga_png.stat().st_size > 10_000, "Invalid Graphical_Abstract.png"

    for sub_pdf_name in [
        "Cover_Letter_IEEE_TCST.pdf",
        "Cover_Letter_Automatica.pdf",
        "Cover_Letter_IEEE_TCYB.pdf",
        "Highlights_Automatica.pdf",
        "Declaration_of_Interest_Elsevier.pdf",
    ]:
        sp_p = sub_dir / sub_pdf_name
        assert sp_p.read_bytes()[:5] == b"%PDF-" and sp_p.stat().st_size > 3000, f"Invalid {sub_pdf_name}"
        sp_pages = len(PdfReader(str(sp_p)).pages)
        assert sp_pages == 1, f"Expected 1 page for {sub_pdf_name}, got {sp_pages}"

    for sub_log_name in [
        "cover_letter_ieee_tcst.log",
        "cover_letter_automatica.log",
        "cover_letter_ieee_tcyb.log",
        "highlights_automatica.log",
        "declaration_of_interest.log",
    ]:
        sl_p = sub_dir / sub_log_name
        if sl_p.is_file():
            _check_log_clean(sl_p, is_main=False)

    req_res = [
        "environment.json",
        "environment_sciplex.json",
        "environment_mismatch.json",
        "perturb_splits_summary.csv",
        "koopman_spectra_norman.json",
        "rollout_stability.csv",
        "cocktail_submodular.csv",
        "safety_mpc_pareto.csv",
        "safety_mpc_mismatch.csv",
        "gramian_prioritization_norman.csv",
        "sciplex3_10uM_holdout.csv",
        "sciplex3_drug_prioritization.csv",
        "sciplex4_dual_drug.csv",
        "mpc_realtime_scaling.csv",
        "mpc_stress_tests.csv",
        "mpc_statistical_tests.csv",
        "hyperparam_sensitivity.csv",
        "environment_tcst.json",
        "r2_theory_diagnostics.json",
        "mpc_realtime_l4_exclusive.csv",
        "environment_l4_exclusive.json",
        "mpc_sparse_conic_audit.csv",
        "operator_power_norms.csv",
        "mpc_nonzero_guard_audit.csv",
        "sciplex4_dual_drug_3seed.csv",
        "environment_revision_l4.json",
        "sciplex3_10uM_holdout_3seed.csv",
        "environment_sciplex3_3seed.json",
    ]
    for fn in req_res:
        assert (res_dir / fn).is_file(), f"Missing results/{fn}"

    for i in range(1, 7):
        matches = list(fig_dir.glob(f"p3_fig{i}_*.pdf"))
        assert len(matches) == 1 and matches[0].stat().st_size > 2000, f"Missing figure p3_fig{i}"
    for fn in ["p3_tab1_genetic_pert.tex", "p3_tab2_sciplex_chemical.tex", "p3_tab3_mpc_gramian.tex", "p3_tab4_mpc_realtime_stress.tex"]:
        assert (tab_dir / fn).is_file(), f"Missing table {fn}"

    n_pages = len(PdfReader(str(man_pdf)).pages)
    assert 10 <= n_pages <= 12, f"Expected 10-12 pages after TCST/Automatica upgrade, got {n_pages}"
    if main_log.is_file():
        log_pages = _check_log_clean(main_log, is_main=True)
        assert log_pages == n_pages, f"main.log page count ({log_pages}) != main.pdf ({n_pages})"

    tex_txt = main_tex.read_text()
    bib_txt = bib_file.read_text()
    readme_txt = (ROOT / "README.md").read_text()
    decl_txt = (sub_dir / "DECLARATIONS_AND_METADATA.md").read_text()
    hl_tex_txt = (sub_dir / "highlights_automatica.tex").read_text()
    tab4_txt = (tab_dir / "p3_tab4_mpc_realtime_stress.tex").read_text()
    repo_url = "https://github.com/dashitongzhi/KGC-MPC"
    assert repo_url in tex_txt and repo_url in readme_txt, "Missing public GitHub URL in main.tex or README.md"

    # Highlights <= 85 characters check (both LaTeX & Markdown)
    hl_tex_items = [re.sub(r"\s+", " ", item.replace(r"\%", "%")).strip() for item in re.findall(r"\\item\s+(.+)", hl_tex_txt)]
    assert len(hl_tex_items) == 5, f"Expected 5 Automatica highlights in highlights_automatica.tex, got {len(hl_tex_items)}"
    for item in hl_tex_items:
        assert len(item) <= 85, f"Highlight exceeds 85 chars ({len(item)}): {item}"
    hl_md_section = decl_txt.split("## 5. Elsevier")[1]
    hl_md_items = [line.strip() for line in re.findall(r"^\d+\.\s+(.+)$", hl_md_section, re.MULTILINE)]
    assert len(hl_md_items) == 5, f"Expected 5 Elsevier highlights in DECLARATIONS_AND_METADATA.md, got {len(hl_md_items)}"
    for item in hl_md_items:
        assert len(item) <= 85, f"Markdown highlight exceeds 85 chars ({len(item)}): {item}"
    assert hl_md_items == hl_tex_items, "Highlights mismatch between highlights_automatica.tex and DECLARATIONS_AND_METADATA.md"

    # Check source zip if built locally (zip is gitignored for CI)
    zip_path = sub_dir / "IEEE_LaTeX_Source_Submission.zip"
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            expected_members = {
                "main.tex",
                "references.bib",
                *(f"figures/{p.name}" for p in sorted(fig_dir.glob("*.pdf"))),
                *(f"tables/{p.name}" for p in sorted(tab_dir.glob("*.tex"))),
            }
            assert names == expected_members, f"Source zip members mismatch: {names ^ expected_members}"
            assert zf.read("main.tex") == main_tex.read_bytes(), "Stale main.tex in IEEE_LaTeX_Source_Submission.zip"
            assert zf.read("references.bib") == bib_file.read_bytes(), "Stale references.bib in IEEE_LaTeX_Source_Submission.zip"
            for tp in sorted(tab_dir.glob("*.tex")):
                assert zf.read(f"tables/{tp.name}") == tp.read_bytes(), f"Stale {tp.name} in IEEE_LaTeX_Source_Submission.zip"

    # Abstract word limit & P0/humanizer checks
    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex_txt, re.S)
    assert m_abs is not None, "Missing LaTeX abstract"
    abs_raw = m_abs.group(1)
    assert "0.168" in abs_raw and "0.150" in abs_raw, "Abstract must include both shared-A100 (0.168) and exclusive-L4 (0.150)"
    abs_clean = re.sub(r"\\allowbreak\b|\\textbf\{([^}]*)\}|\\texttt\{([^}]*)\}|\\mathrm\{([^}]*)\}", r"\1\2\3", abs_raw)
    abs_clean = re.sub(r"\\[a-zA-Z]+\s*", " ", abs_clean)
    abs_words = [w for w in re.split(r"\s+", abs_clean.strip()) if re.search(r"[A-Za-z0-9]", w)]
    assert len(abs_words) <= 250, f"ScholarOne abstract exceeds 250 words: {len(abs_words)}"

    assert "---" not in tex_txt and "\u2014" not in tex_txt, "Em-dash found in manuscript/main.tex"
    for cq in ("\u2018", "\u2019", "\u201c", "\u201d"):
        assert cq not in tex_txt, f"Curly quote {cq!r} found in manuscript/main.tex"

    for tok in ["u_j^{\\mathrm{dir}}", "A^\\top P_0 A - P_0 = -Q", "\\bar{w}_{\\mathrm{bio}}", "0.671", "0.150", "0.593", "0.168"]:
        assert tok in tex_txt, f"Missing required P0 theory/numeric token {tok!r} in main.tex"

    # P0-3 Table IV parity (must come from batch_size B=64 row, not stale horizon sweep row)
    assert "0.671" in tab4_txt and "0.699" in tab4_txt, "Table IV must report batch-sweep B=64 0.671 / 0.699"
    assert "0.759" not in tab4_txt and "0.824" not in tab4_txt, "Stale horizon-sweep B=64 values (0.759/0.824) still in Table IV"

    forbidden_local = [
        "/" + "Users/",
        "Documents" + "/Research",
        "Hu" + "go",
        "civil" + "ization",
    ]
    for check_p in [
        main_tex,
        bib_file,
        ROOT / "README.md",
        ROOT / "STUDY_GUIDE_CN.md",
        ROOT / "SUBMISSION_GUIDE.md",
        ROOT / "CITATION.cff",
        *sorted(sub_dir.glob("*.md")),
        *sorted(sub_dir.glob("*.tex")),
        *sorted(sub_dir.glob("*.json")),
        ROOT / "colab_kgc_mpc_benchmark.ipynb",
        *sorted((ROOT / "src").glob("*.py")),
        *sorted((ROOT / "tests").glob("*.py")),
    ]:
        txt_p = check_p.read_text(errors="ignore")
        for bad in forbidden_local:
            assert bad not in txt_p, f"Personal/local leak ({bad}) in {check_p.relative_to(ROOT)}"

    cross_paper_tokens = ("MAVS", "MIVS-CL", "CL-VSSC", "SPIC-MAS", "GRAM-UIO", "投稿顺序")
    for check_p in [
        main_tex,
        bib_file,
        ROOT / "README.md",
        ROOT / "STUDY_GUIDE_CN.md",
        ROOT / "SUBMISSION_GUIDE.md",
        ROOT / "CITATION.cff",
        *sorted(sub_dir.glob("*.md")),
        *sorted(sub_dir.glob("*.tex")),
    ]:
        txt_p = check_p.read_text(errors="ignore")
        for bad in cross_paper_tokens:
            assert bad not in txt_p, f"Cross-paper/ordering contamination ({bad}) in {check_p.relative_to(ROOT)}"

    cites = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", tex_txt):
        for k in grp.split(","):
            cites.add(k.strip())
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib_txt))
    missing = cites - bib_keys
    uncited = bib_keys - cites
    assert not missing, f"Undefined citation keys: {missing}"
    assert not uncited, f"Uncited bibliography entries: {uncited}"
    assert len(cites) == 36, f"Expected 36 cited bibliography keys, got {len(cites)}"

    # Verify Schur contractivity of all saved weight matrices
    sp = json.loads((res_dir / "koopman_spectra_norman.json").read_text())
    assert "nonnormal_diagnostics" in sp and "KGC_Unconstrained_A" in sp["nonnormal_diagnostics"]
    assert float(sp["nonnormal_diagnostics"]["KGC_Unconstrained_A"]["sigma_max"]) > 1.0
    for wt_name in ["norman_kgc_seed0.npz", "sciplex3_A549_kgc.npz", "sciplex3_MCF7_kgc.npz", "sciplex3_K562_kgc.npz"]:
        z = np.load(wt_dir / wt_name, allow_pickle=True)
        A = z["A"].astype(np.float64)
        sv_max = float(np.linalg.svd(A, compute_uv=False)[0])
        rho = float(np.max(np.abs(np.linalg.eigvals(A))))
        assert sv_max <= 0.955 and rho <= 0.955, f"Schur bound violated in {wt_name}: sv={sv_max}, rho={rho}"
        if wt_name == "norman_kgc_seed0.npz":
            assert abs(rho - float(sp["rho_kgc"])) < 1e-4, "Spectral JSON mismatch!"

    # Verify exact numerical parity against real CSV/JSON files
    df_p = pd.read_csv(res_dir / "perturb_splits_summary.csv")
    df_ro = pd.read_csv(res_dir / "rollout_stability.csv")
    df_ck = pd.read_csv(res_dir / "cocktail_submodular.csv")
    df_mp = pd.read_csv(res_dir / "safety_mpc_pareto.csv")
    df_mm = pd.read_csv(res_dir / "safety_mpc_mismatch.csv")
    df_gn = pd.read_csv(res_dir / "gramian_prioritization_norman.csv")
    df_s3 = pd.read_csv(res_dir / "sciplex3_10uM_holdout.csv")
    df_s3p = pd.read_csv(res_dir / "sciplex3_drug_prioritization.csv")
    df_s4 = pd.read_csv(res_dir / "sciplex4_dual_drug.csv")

    g = df_p.groupby(["cohort", "split", "method"])["de20_pearson"].mean()
    assert f"{g.loc[('NORMAN', 'combo_seen2', 'KGC-MPC (Bilinear)')]:.3f}" in tex_txt
    assert f"{g.loc[('ADAMSON', 'unseen_single', 'KGC-MPC (Bilinear)')]:.3f}" in tex_txt
    assert f"{df_ro['edmd_norm'].iloc[-1]:.3f}" in tex_txt
    assert f"{df_ck['logdet_submodular'].iloc[-1]:.2f}" in tex_txt

    mpc_05 = df_mp[(df_mp["method"] == "KGC-MPC (Constrained)") & (df_mp["delta_safe"] == 0.05)].iloc[0]
    assert float(mpc_05["violation_rate"]) == 0.0, "Unified FISTA-AL nominal MPC must have 0.0% breach at delta=0.05"
    lqr_05 = df_mp[(df_mp["method"] == "Unconstrained LQR") & (df_mp["delta_safe"] == 0.05)].iloc[0]
    assert f"{mpc_05['max_offtarget']:.4f}" in tex_txt and f"{lqr_05['max_offtarget']:.4f}" in tex_txt

    gn_me = df_gn[(df_gn["criterion"] == "Directional_Steering") & (df_gn["method"] == "KGC_MinEnergy")].iloc[0]
    assert f"{gn_me['auprc']:.3f}" in tex_txt

    df_s3_3 = pd.read_csv(res_dir / "sciplex3_10uM_holdout_3seed.csv")
    metrics = ["all_mse", "de20_pearson", "de20_dir_acc"]
    kgc, cpa = "KGC-MPC (Hill-Koopman)", "CPA-Dose-AE"
    for cl in ["A549", "MCF7", "K562"]:
        rows = df_s3_3[df_s3_3["cell_line"] == cl]
        groups = rows.groupby("method")
        assert groups.ngroups == 4 and len(rows) == 12
        assert all(set(seeds) == {0, 1, 2} for _, seeds in groups["seed"])
        assert rows[metrics].notna().all().all()
        means, sd = groups[metrics].mean(), groups[metrics].std()
        assert means["all_mse"].idxmin() == kgc
        assert (means[metrics[1:]].idxmax() == kgc).all()
        assert (sd.loc[kgc] < sd.loc[cpa]).all()
        reduction = 100 * (1 - means.loc[kgc, "all_mse"] / means.loc[cpa, "all_mse"])
        assert rf"{reduction:.1f}\%$ in {cl}" in tex_txt
        for metric in metrics:
            digits = 4 if metric == "all_mse" else 3
            assert f"{means.loc[kgc, metric]:.{digits}f}" in tex_txt
    mcf7_g = df_s3p[(df_s3p["cell_line"] == "MCF7") & (df_s3p["method"] == "KGC_Gramian")].iloc[0]
    assert f"{mcf7_g['auroc']:.3f}" in tex_txt
    s4_3 = pd.read_csv(res_dir / "sciplex4_dual_drug_3seed.csv")
    s4_a_mean = float(s4_3[(s4_3["cell_line"] == "A549") & (s4_3["method"] == "KGC-MPC (Small-Gain Bilinear)")]["all_mse"].mean())
    assert s4_a_mean < 0.03 and f"{s4_a_mean:.4f}" in tex_txt

    df_sp_aud = pd.read_csv(res_dir / "mpc_sparse_conic_audit.csv")
    sp_clar3 = float(df_sp_aud[(df_sp_aud["horizon"] == 32) & (df_sp_aud["solver"] == "Clarabel Sparse (1e-3)")]["mean_ms"].iloc[0])
    assert f"{sp_clar3:.1f}" in tex_txt
    df_pow = pd.read_csv(res_dir / "operator_power_norms.csv")
    assert f"{float(df_pow['kgc_stiefel_power_norm'].iloc[-1]):.3f}" in tex_txt
    assert f"{float(df_pow['kgc_nostiefel_gene_norm'].iloc[-1]):.2f}" in tex_txt
    df_nz = pd.read_csv(res_dir / "mpc_nonzero_guard_audit.csv")
    assert len(df_nz) == 8 and float(df_nz[(df_nz["scenario"] == "nonzero_to_healthy") & (df_nz["regime"] == "nominal_w0.01_tau0")]["constraint_sat_rate"].iloc[0]) == 1.0

    assert len(df_mm) == 28, f"Expected 28 rows in safety_mpc_mismatch.csv, got {len(df_mm)}"
    tm_05 = df_mm[(df_mm["delta_safe"] == 0.05) & (df_mm["method"] == "KGC Tube-MPC (Plant Mismatch)")].iloc[0]
    tm_25 = df_mm[(df_mm["delta_safe"] == 0.25) & (df_mm["method"] == "KGC Tube-MPC (Plant Mismatch)")].iloc[0]
    cl_25 = df_mm[(df_mm["delta_safe"] == 0.25) & (df_mm["method"] == "Closed-Loop Receding Safe-MPC (Plant Mismatch)")].iloc[0]
    lqr_mm = df_mm[(df_mm["delta_safe"] == 0.15) & (df_mm["method"] == "Box-LQR Baseline (Plant Mismatch)")].iloc[0]
    assert f"{tm_05['max_offtarget']:.4f}" in tex_txt and f"{tm_25['target_error']:.3f}" in tex_txt
    assert f"{cl_25['target_error']:.3f}" in tex_txt and f"{lqr_mm['max_offtarget']:.4f}" in tex_txt
    assert "1{,}021{,}000" in tex_txt and "762{,}795" in tex_txt and "98{,}397" in tex_txt

    df_rt = pd.read_csv(res_dir / "mpc_realtime_scaling.csv")
    df_st = pd.read_csv(res_dir / "mpc_stress_tests.csv")
    df_stat = pd.read_csv(res_dir / "mpc_statistical_tests.csv")
    df_sens = pd.read_csv(res_dir / "hyperparam_sensitivity.csv")

    assert len(df_rt) == 74 and len(df_st) == 84 and len(df_stat) == 30 and len(df_sens) == 9
    assert int(df_st["n_targets"].min()) == 20
    cpu_h8 = float(df_rt[(df_rt["sweep_type"] == "horizon") & (df_rt["horizon"] == 8) & (df_rt["solver"] == "FISTA-AL (CPU BLAS Warm)")]["mean_ms"].iloc[0])
    cpu_h32 = float(df_rt[(df_rt["sweep_type"] == "horizon") & (df_rt["horizon"] == 32) & (df_rt["solver"] == "FISTA-AL (CPU BLAS Warm)")]["mean_ms"].iloc[0])
    clar_h32 = float(df_rt[(df_rt["sweep_type"] == "horizon") & (df_rt["horizon"] == 32) & (df_rt["solver"] == "CVXPY-Clarabel (SOCP)")]["mean_ms"].iloc[0])
    scs_h32 = float(df_rt[(df_rt["sweep_type"] == "horizon") & (df_rt["horizon"] == 32) & (df_rt["solver"] == "CVXPY-SCS (Conic ADMM)")]["mean_ms"].iloc[0])
    b64_bs = df_rt[(df_rt["sweep_type"] == "batch_size") & (df_rt["batch_size"] == 64)].iloc[0]
    b256 = float(df_rt[(df_rt["sweep_type"] == "batch_size") & (df_rt["batch_size"] == 256)]["mean_ms"].iloc[0])
    cpu_r256 = float(df_rt[(df_rt["sweep_type"] == "dimension") & (df_rt["latent_dim"] == 256) & (df_rt["solver"] == "FISTA-AL (CPU BLAS Warm)")]["mean_ms"].iloc[0])
    assert f"{float(b64_bs['mean_ms']):.3f}" in tab4_txt and f"{float(b64_bs['p95_ms']):.3f}" in tab4_txt
    assert f"{float(b64_bs['mean_ms']):.3f}" in tex_txt
    assert f"{cpu_h8:.2f}" in tex_txt and f"{cpu_h32:.2f}" in tex_txt and f"{clar_h32:.1f}" in tex_txt and f"{scs_h32:.2f}" in tex_txt
    assert "0.095" in tex_txt and "15.13" in tex_txt and "1432.6" in tex_txt
    assert f"{b256:.3f}" in tex_txt and f"{cpu_r256:.2f}" in tex_txt

    st_dly3 = df_st[(df_st["stress_axis"] == "delay_steps") & (df_st["stress_value"] == 3.0) & (df_st["method"] == "KGC Tube-MPC (RPI+Delay)")].iloc[0]
    st_nodly = df_st[(df_st["stress_axis"] == "delay_steps") & (df_st["stress_value"] == 3.0) & (df_st["method"] == "Tube-MPC w/o Delay-Pred")].iloc[0]
    assert f"{st_dly3['norm_offtarget_mean']:.3f}" in tex_txt and f"{st_nodly['norm_offtarget_mean']:.3f}" in tex_txt

    env_tcst = json.loads((res_dir / "environment_tcst.json").read_text())
    assert env_tcst["exclusive_gpu_verified"] is False and int(env_tcst["active_compute_procs_at_finish"]) == 2
    env_l4 = json.loads((res_dir / "environment_l4_exclusive.json").read_text())
    assert "NVIDIA L4" in env_l4["gpu"] and env_l4["exclusive_gpu_verified"] is True
    assert int(env_l4["active_compute_procs_before"]) == 0
    assert int(env_l4["competing_compute_procs_during_run"]) == 0
    assert int(env_l4["active_compute_procs_at_finish"]) == 0
    assert int(env_l4["crossover_batch_size"]) == 16
    df_l4 = pd.read_csv(res_dir / "mpc_realtime_l4_exclusive.csv")
    assert len(df_l4) == 59 and set(df_l4["sweep_type"]) == {"batch_size", "horizon", "n20_tube_mpc"}
    fista_tube_l4 = df_l4[df_l4["solver"].str.contains("FISTA-AL|Tube-MPC")]
    assert float(fista_tube_l4["constraint_sat_rate"].min()) == 1.0
    assert float(fista_tube_l4["feasible_rate"].min()) == 1.0
    l4_b256 = df_l4[(df_l4["sweep_type"] == "batch_size") & (df_l4["batch_size"] == 256)].iloc[0]
    l4_b64 = df_l4[(df_l4["sweep_type"] == "batch_size") & (df_l4["batch_size"] == 64)].iloc[0]
    l4_n20_k5 = df_l4[(df_l4["sweep_type"] == "n20_tube_mpc") & (df_l4["regime"] == "mismatch_k5") & (df_l4["batch_size"] == 20)].iloc[0]
    assert f"{float(l4_b256['mean_ms']):.3f}" in tex_txt
    assert f"{float(l4_b256['cuda_event_mean_ms']):.3f}" in tex_txt
    assert f"{float(l4_b64['mean_ms']):.3f}" in tex_txt
    assert f"{float(l4_n20_k5['mean_ms']):.3f}" in tex_txt

    r2_diag = json.loads((res_dir / "r2_theory_diagnostics.json").read_text())
    _verify_r2_theory_diagnostics(r2_diag, tex_txt)

    print(
        f"PAPER3_VERIFICATION_PASSED | PDF SHA-256={sha_root[:16]}... | N=1,021,000 cells, "
        f"{len(df_p)} Perturb rows, {len(df_s3)} SciPlex3 + {len(df_s4)} SciPlex4 + {len(df_mm)} Mismatch + "
        f"{len(df_rt)} Shared-A100 RT + {len(df_l4)} Excl.-L4 RT/Tube rows + {len(df_st)} Stress (N=20) + "
        f"{len(df_stat)} Wilcoxon + {len(df_sens)} Sens rows, "
        f"{len(cites)}/{len(bib_keys)} cites verified, {n_pages} pages, 0 LaTeX/Font/Box/Hyperref warnings."
    )


if __name__ == "__main__":
    main()
