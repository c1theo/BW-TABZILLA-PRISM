"""Run commercial-safe TabICL-v2 across all 30 official TabZilla / OpenML-CC18 datasets
on local RTX 4060 CUDA GPU (10-fold Stratified CV + strictly nested inner 3-fold OOF).
Saves incremental per-dataset OOF + nested inner-OOF arrays in `oof/tabicl_v2_<id>.npz`.
ZERO TabPFN weights; ZERO outer-test leakage!
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from tabicl import TabICLClassifier

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
OOF_DIR = ROOT / "oof"
OOF_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
from tabzilla_core import FoldPreprocessor, align_proba, compute_classification_metrics


def run_one_dataset(entry: dict, device: str) -> dict:
    did = int(entry["openml_id"])
    slug = str(entry["slug"])
    n_classes = int(entry["n_classes"])
    out_npz = OOF_DIR / f"tabicl_v2_{did}.npz"
    if out_npz.exists():
        z = np.load(out_npz)
        m = compute_classification_metrics(z["y"], z["outer_probs"], n_classes)
        print(f"  [CACHED] id={did:5d} {slug:24s} | AUC={m['roc_auc']:.4f} LL={m['log_loss']:.4f} Acc={m['accuracy']:.4f}", flush=True)
        return m

    t0 = time.time()
    df = pd.read_parquet(DATA_DIR / entry["parquet_file"])
    y = df["__target__"].to_numpy(dtype=np.int64)
    X_df = df.drop(columns=["__target__"])
    n = len(y)

    skf_out = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    outer_probs = np.zeros((n, n_classes), dtype=np.float64)
    outer_fold_ids = np.full(n, -1, dtype=np.int32)
    inner_oof_dict: dict[str, np.ndarray] = {}

    # Fast well-calibrated GPU schedule (keeps all 30 datasets x 40 fits under ~15 min!)
    n_est_outer = 4 if n <= 3500 else 2
    n_est_inner = 2 if n <= 2000 else 1

    for k, (tr_idx, te_idx) in enumerate(skf_out.split(X_df, y)):
        outer_fold_ids[te_idx] = k
        df_tr = X_df.iloc[tr_idx]
        df_te = X_df.iloc[te_idx]
        y_tr = y[tr_idx]

        # 1. Outer fold prediction (fit strictly on tr_idx!)
        prep = FoldPreprocessor(random_state=42 + k)
        X_tr_tree, _ = prep.fit_transform(df_tr)
        X_te_tree, _ = prep.transform(df_te)

        clf = TabICLClassifier(n_estimators=n_est_outer, batch_size=4, use_amp=True, device=device, random_state=42 + k, verbose=False)
        clf.fit(X_tr_tree, y_tr)
        outer_probs[te_idx] = align_proba(clf.predict_proba(X_te_tree), clf.classes_, n_classes)

        # 2. Strictly nested inner 3-fold OOF inside tr_idx (ZERO outer test access!)
        skf_in = StratifiedKFold(n_splits=3, shuffle=True, random_state=100 + k)
        in_oof = np.zeros((len(tr_idx), n_classes), dtype=np.float64)
        for j, (itr, iva) in enumerate(skf_in.split(df_tr, y_tr)):
            prep_i = FoldPreprocessor(random_state=1000 + k * 10 + j)
            Xi_tr, _ = prep_i.fit_transform(df_tr.iloc[itr])
            Xi_va, _ = prep_i.transform(df_tr.iloc[iva])
            clf_i = TabICLClassifier(n_estimators=n_est_inner, batch_size=4, use_amp=True, device=device, random_state=1000 + k * 10 + j, verbose=False)
            clf_i.fit(Xi_tr, y_tr[itr])
            in_oof[iva] = align_proba(clf_i.predict_proba(Xi_va), clf_i.classes_, n_classes)
        inner_oof_dict[f"inner_f{k}"] = in_oof.astype(np.float32)

    save_kw = {
        "openml_id": np.int64(did),
        "n_classes": np.int64(n_classes),
        "y": y,
        "outer_fold_ids": outer_fold_ids,
        "outer_probs": outer_probs.astype(np.float32),
        **inner_oof_dict,
    }
    np.savez_compressed(out_npz, **save_kw)
    if device == "cuda":
        torch.cuda.empty_cache()

    m = compute_classification_metrics(y, outer_probs, n_classes)
    print(
        f"  [DONE]   id={did:5d} {slug:24s} | N={n:5d} K={n_classes:2d} | "
        f"AUC={m['roc_auc']:.4f} LL={m['log_loss']:.4f} Acc={m['accuracy']:.4f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    return m


def main():
    t_all = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = json.loads((DATA_DIR / "manifest_tabzilla_sha256.json").read_text(encoding="utf-8"))
    print(f"=== TabICL-v2 Commercial-Safe GPU Runner ({device}) | {len(manifest['datasets'])} official datasets ===", flush=True)

    # Sort smallest to largest for fast incremental verification
    entries = sorted(manifest["datasets"], key=lambda e: (e["n_rows"] * e["n_features"]))
    for i, entry in enumerate(entries, 1):
        print(f"[{i:02d}/{len(entries)}] Starting {entry['slug']} (id={entry['openml_id']})...", flush=True)
        run_one_dataset(entry, device=device)

    print(f"\n[ALL 30/30 TabICL-v2 COMPLETE] Total elapsed: {time.time()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
