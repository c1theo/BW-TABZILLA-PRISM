"""Run all 6 commercial-safe orthogonal CPU model families across all 30 official
TabZilla / OpenML-CC18 datasets (10-fold Stratified CV + strictly nested inner 3-fold OOF):
  - BW_RFF_KRR (Exact Closed-Form LOO Multi-Scale RBF + Laplace Spectral Kernel Ridge)
  - CatBoost
  - LightGBM
  - XGBoost
  - ExtraTrees
  - MLP

Designed to run cleanly on Colab Account #2 CPU #1 (High-RAM multi-core) or local CPU,
saving incremental per-dataset compressed archives `oof/cpu_families_<id>.npz`.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
OOF_DIR = ROOT / "oof"
OOF_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from tabzilla_core import FoldPreprocessor, compute_classification_metrics, fit_predict_cpu_family

CPU_FAMILIES = ["BW_RFF_KRR", "CatBoost", "LightGBM", "XGBoost", "ExtraTrees", "MLP"]


def run_one_dataset_cpu(entry: dict, n_jobs_model: int = 1) -> dict:
    os.environ["OMP_NUM_THREADS"] = str(n_jobs_model)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n_jobs_model)
    os.environ["MKL_NUM_THREADS"] = str(n_jobs_model)

    did = int(entry["openml_id"])
    slug = str(entry["slug"])
    n_classes = int(entry["n_classes"])
    out_npz = OOF_DIR / f"cpu_families_{did}.npz"
    if out_npz.exists():
        z = np.load(out_npz)
        res = {fam: compute_classification_metrics(z["y"], z["outer_probs"][fi], n_classes) for fi, fam in enumerate(CPU_FAMILIES)}
        print(f"  [CACHED] id={did:5d} {slug:24s} | KRR={res['BW_RFF_KRR']['roc_auc']:.4f} CB={res['CatBoost']['roc_auc']:.4f} LGB={res['LightGBM']['roc_auc']:.4f}", flush=True)
        return {"openml_id": did, "slug": slug, "metrics": res}

    t0 = time.time()
    df = pd.read_parquet(DATA_DIR / entry["parquet_file"])
    y = df["__target__"].to_numpy(dtype=np.int64)
    X_df = df.drop(columns=["__target__"])
    n = len(y)
    M = len(CPU_FAMILIES)

    skf_out = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    outer_probs = np.zeros((M, n, n_classes), dtype=np.float64)
    outer_fold_ids = np.full(n, -1, dtype=np.int32)
    inner_oof_dict: dict[str, np.ndarray] = {}

    for k, (tr_idx, te_idx) in enumerate(skf_out.split(X_df, y)):
        outer_fold_ids[te_idx] = k
        df_tr = X_df.iloc[tr_idx]
        df_te = X_df.iloc[te_idx]
        y_tr = y[tr_idx]

        # 1. Outer fold preprocessing & base family fits (fit strictly on tr_idx!)
        prep = FoldPreprocessor(random_state=42 + k)
        X_tr_tree, X_tr_smooth = prep.fit_transform(df_tr)
        X_te_tree, X_te_smooth = prep.transform(df_te)

        for fi, fam in enumerate(CPU_FAMILIES):
            outer_probs[fi, te_idx] = fit_predict_cpu_family(
                fam, X_tr_tree, X_tr_smooth, y_tr, X_te_tree, X_te_smooth,
                n_classes=n_classes, seed=42 + k, n_jobs=n_jobs_model, is_inner=False,
            )

        # 2. Strictly nested inner 3-fold OOF inside tr_idx (ZERO outer test access!)
        skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + k)
        in_oof = np.zeros((M, len(tr_idx), n_classes), dtype=np.float64)
        for j, (itr, iva) in enumerate(skf_in.split(df_tr, y_tr)):
            prep_i = FoldPreprocessor(random_state=1000 + k * 10 + j)
            Xi_tr_t, Xi_tr_s = prep_i.fit_transform(df_tr.iloc[itr])
            Xi_va_t, Xi_va_s = prep_i.transform(df_tr.iloc[iva])
            for fi, fam in enumerate(CPU_FAMILIES):
                in_oof[fi, iva] = fit_predict_cpu_family(
                    fam, Xi_tr_t, Xi_tr_s, y_tr[itr], Xi_va_t, Xi_va_s,
                    n_classes=n_classes, seed=1000 + k * 10 + j, n_jobs=n_jobs_model, is_inner=True,
                )
        inner_oof_dict[f"inner_f{k}"] = in_oof.astype(np.float32)

    save_kw = {
        "openml_id": np.int64(did),
        "n_classes": np.int64(n_classes),
        "families": np.array(CPU_FAMILIES),
        "y": y,
        "outer_fold_ids": outer_fold_ids,
        "outer_probs": outer_probs.astype(np.float32),
        **inner_oof_dict,
    }
    np.savez_compressed(out_npz, **save_kw)
    res = {fam: compute_classification_metrics(y, outer_probs[fi], n_classes) for fi, fam in enumerate(CPU_FAMILIES)}
    print(
        f"  [DONE] id={did:5d} {slug:24s} | KRR={res['BW_RFF_KRR']['roc_auc']:.4f} CB={res['CatBoost']['roc_auc']:.4f} "
        f"LGB={res['LightGBM']['roc_auc']:.4f} XGB={res['XGBoost']['roc_auc']:.4f} ET={res['ExtraTrees']['roc_auc']:.4f} "
        f"MLP={res['MLP']['roc_auc']:.4f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    return {"openml_id": did, "slug": slug, "metrics": res}


def main():
    t_all = time.time()
    manifest = json.loads((DATA_DIR / "manifest_tabzilla_sha256.json").read_text(encoding="utf-8"))
    entries = sorted(manifest["datasets"], key=lambda e: (e["n_rows"] * e["n_features"]))
    n_workers = int(os.environ.get("TABZILLA_WORKERS", 4))
    n_jobs_model = int(os.environ.get("TABZILLA_THREADS", 1))
    print(
        f"=== BW-TABZILLA-PRISM 6-Family CPU Suite | {len(entries)} datasets | "
        f"workers={n_workers}, threads/worker={n_jobs_model}, cpus={os.cpu_count()} ===",
        flush=True,
    )

    if n_workers <= 1:
        for e in entries:
            run_one_dataset_cpu(e, n_jobs_model=n_jobs_model)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(run_one_dataset_cpu, e, n_jobs_model): e for e in entries}
            for fut in as_completed(futs):
                fut.result()

    print(f"\n[ALL 30/30 CPU FAMILIES COMPLETE] Total elapsed: {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
