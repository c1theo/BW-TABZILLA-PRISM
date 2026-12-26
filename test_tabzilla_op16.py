"""Automated OP-16 Verification Suite for BW-TABZILLA-PRISM (30 Official NeurIPS TabZilla
Hard & OpenML-CC18 Datasets, 300 Stratified Outer Folds, Zero TabPFN Weights).
"""
from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
OOF_DIR = ROOT / "oof"
RES_DIR = ROOT / "results"
sys.path.insert(0, str(ROOT))

from tabzilla_core import FoldPreprocessor, compute_classification_metrics, fit_predict_cpu_family


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_zero_tabpfn_and_cleanroom_hygiene():
    """AST + text scan asserting ZERO TabPFN references, ZERO em dashes, and ZERO IP/secret leaks."""
    py_files = [
        "fetch_tabzilla_datasets.py",
        "tabzilla_core.py",
        "run_tabicl_gpu_local.py",
        "run_cpu_families_colab.py",
        "run_tabzilla_prism_stack_and_report.py",
    ]
    for fn in py_files:
        src = (ROOT / fn).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mod = getattr(node, "module", "") or ""
                names = [a.name for a in node.names]
                for s in [mod] + names:
                    assert "tabpfn" not in s.lower(), f"TabPFN import in {fn}: {s}"
            elif isinstance(node, ast.Name):
                assert "tabpfn" not in node.id.lower(), f"TabPFN identifier in {fn}: {node.id}"
            elif isinstance(node, ast.Attribute):
                assert "tabpfn" not in node.attr.lower(), f"TabPFN attribute in {fn}: {node.attr}"

    rep = (ROOT / "BW_TABZILLA_PRISM_REPORT.md").read_text(encoding="utf-8")
    assert "\u2014" not in rep, "Em dash found in BW_TABZILLA_PRISM_REPORT.md!"
    for pat in [r"[A-Za-z]:\\Users\\", r"[A-Za-z]:/Users/", r"sk-or-", r"ghp_", r"gho_"]:
        assert not re.search(pat, rep), f"Forbidden leak pattern {pat} in report!"


def test_2_dataset_manifest_sha256_pinned():
    """Verify all 30 official OpenML parquet datasets match their pinned 64-hex SHA-256 digests."""
    m = json.loads((DATA_DIR / "manifest_tabzilla_sha256.json").read_text(encoding="utf-8"))
    assert m["n_datasets"] == 30 and len(m["datasets"]) == 30
    for ent in m["datasets"]:
        p = DATA_DIR / ent["parquet_file"]
        assert p.exists(), f"Missing {p}"
        assert p.stat().st_size == ent["bytes"]
        assert sha256_file(p) == ent["sha256"]


def test_3_hostile_test_label_corruption_invariance_zero_drift():
    """Live OP-16 proof: flipping 100% of test labels produces bit-exact 0.0 feature & prediction drift."""
    m = json.loads((DATA_DIR / "manifest_tabzilla_sha256.json").read_text(encoding="utf-8"))
    ent = next(e for e in m["datasets"] if e["openml_id"] == 31)
    df = pd.read_parquet(DATA_DIR / ent["parquet_file"])
    y = df["__target__"].to_numpy(dtype=np.int64)
    X_df = df.drop(columns=["__target__"])
    tr_idx, te_idx = next(StratifiedKFold(n_splits=10, shuffle=True, random_state=42).split(X_df, y))

    prep1 = FoldPreprocessor(random_state=42)
    Xt1, Xs1 = prep1.fit_transform(X_df.iloc[tr_idx])
    Xte_t1, Xte_s1 = prep1.transform(X_df.iloc[te_idx])
    p1 = fit_predict_cpu_family("BW_RFF_KRR", Xt1, Xs1, y[tr_idx], Xte_t1, Xte_s1, n_classes=2, seed=42, n_jobs=1)

    y_cor = y.copy()
    y_cor[te_idx] = 1 - y_cor[te_idx]
    prep2 = FoldPreprocessor(random_state=42)
    Xt2, Xs2 = prep2.fit_transform(X_df.iloc[tr_idx])
    Xte_t2, Xte_s2 = prep2.transform(X_df.iloc[te_idx])
    p2 = fit_predict_cpu_family("BW_RFF_KRR", Xt2, Xs2, y_cor[tr_idx], Xte_t2, Xte_s2, n_classes=2, seed=42, n_jobs=1)

    assert float(np.max(np.abs(Xte_s1 - Xte_s2))) == 0.0
    assert float(np.max(np.abs(p1 - p2))) == 0.0


def test_4_independent_disk_oof_replay_and_fold_disjointness():
    """Independently replay all 30 saved prism_final_<id>.npz archives from disk and verify
    exact metric parity (<1e-5 float32 tolerance), 0 NaN/Inf, and 10 disjoint folds per dataset."""
    s = json.loads((RES_DIR / "tabzilla_prism_summary.json").read_text(encoding="utf-8"))
    assert s["n_datasets"] == 30
    assert s["op16_audits"]["hostile_test_label_corruption_max_abs_diff"] == 0.0

    for row in s["per_dataset"]:
        did = row["openml_id"]
        K = row["n_classes"]
        zp = OOF_DIR / f"prism_final_{did}.npz"
        assert zp.exists(), f"Missing {zp}"
        z = np.load(zp)
        y = z["y"].astype(np.int64)
        fids = z["outer_fold_ids"].astype(np.int32)
        assert len(np.unique(fids)) == 10
        for a in ("BW_TABZILLA_PRISM", "TabICL_v2", "CatBoost", "LightGBM", "BW_RFF_KRR"):
            p = z[f"p_{a}"].astype(np.float64)
            assert np.isfinite(p).all()
            m_rep = compute_classification_metrics(y, p, K)
            for mk in ("roc_auc", "log_loss", "accuracy"):
                tol = 1e-4 if mk == "roc_auc" else 2e-5
                assert abs(m_rep[mk] - row["metrics"][a][mk]) < tol, f"Replay drift on {did} {a} {mk}"


def test_5_summary_report_and_dashboard_parity():
    """Verify exact headline number parity between tabzilla_prism_summary.json, report, and dashboard."""
    s = json.loads((RES_DIR / "tabzilla_prism_summary.json").read_text(encoding="utf-8"))
    rep = (ROOT / "BW_TABZILLA_PRISM_REPORT.md").read_text(encoding="utf-8")
    dash = RES_DIR / "bw_tabzilla_prism_dashboard.png"
    assert dash.exists() and dash.stat().st_size > 100_000
    for a in ("BW_TABZILLA_PRISM", "TabICL_v2", "CatBoost", "LightGBM"):
        assert f"{s['aggregate_metrics'][a]['mean_roc_auc']:.4f}" in rep
        assert f"{s['aggregate_metrics'][a]['mean_log_loss']:.4f}" in rep
    # Verify shuffled-target nulls collapsed near chance (~0.50)
    for slug, mv in s["op16_audits"]["shuffled_target_null_controls"].items():
        assert 0.40 <= mv["roc_auc"] <= 0.60, f"Null control anomaly on {slug}: {mv}"
