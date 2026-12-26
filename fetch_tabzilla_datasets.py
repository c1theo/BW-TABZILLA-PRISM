"""Download and SHA-256 pin 30 canonical NeurIPS TabZilla Hard & OpenML-CC18
classification datasets directly from official OpenML (`sklearn.datasets.fetch_openml`).
Zero synthetic data; exact 64-hex SHA-256 pinned in `datasets/manifest_tabzilla_sha256.json`.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# 30 official OpenML-CC18 (Suite 99) & NeurIPS 2023 TabZilla Hard datasets
# Spanning binary & multiclass (2..10 classes), mixed categorical/numeric, missing values,
# high-dim (up to d=500), imbalanced, logic, and smooth-manifold regimes.
DATASETS: list[tuple[int, str, str]] = [
    (3, "kr-vs-kp", "OpenML-CC18"),
    (11, "balance-scale", "TabZilla-Hard/CC18"),
    (14, "mfeat-fourier", "OpenML-CC18"),
    (22, "mfeat-zernike", "OpenML-CC18"),
    (23, "cmc", "TabZilla-Hard/CC18"),
    (29, "credit-approval", "OpenML-CC18"),
    (31, "credit-g", "TabZilla-Hard/CC18"),
    (37, "diabetes", "TabZilla-Hard/CC18"),
    (44, "spambase", "OpenML-CC18"),
    (50, "tic-tac-toe", "OpenML-CC18"),
    (54, "vehicle", "TabZilla-Hard/CC18"),
    (182, "satimage", "OpenML-CC18"),
    (188, "eucalyptus", "TabZilla-Hard/CC18"),
    (469, "analcatdata_dmft", "TabZilla-Hard/CC18"),
    (1063, "kc2", "TabZilla-Hard/CC18"),
    (1067, "kc1", "TabZilla-Hard/CC18"),
    (1068, "pc1", "OpenML-CC18"),
    (1464, "blood-transfusion", "TabZilla-Hard/CC18"),
    (1479, "hill-valley", "TabZilla-Hard/CC18"),
    (1480, "ilpd", "TabZilla-Hard/CC18"),
    (1485, "madelon", "TabZilla-Hard/CC18"),
    (1487, "ozone-level-8hr", "OpenML-CC18"),
    (1489, "phoneme", "TabZilla-Hard/CC18"),
    (1494, "qsar-biodeg", "TabZilla-Hard/CC18"),
    (1497, "wall-robot-navigation", "OpenML-CC18"),
    (40701, "churn", "OpenML-CC18"),
    (40975, "car", "OpenML-CC18"),
    (40982, "steel-plates-fault", "OpenML-CC18"),
    (40983, "wilt", "OpenML-CC18"),
    (40984, "segment", "OpenML-CC18"),
]


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    manifest = {
        "suite": "Official NeurIPS TabZilla Hard & OpenML-CC18 30-Dataset Benchmark",
        "source": "OpenML (https://www.openml.org) via sklearn.datasets.fetch_openml",
        "n_datasets": len(DATASETS),
        "datasets": [],
    }
    for idx, (did, slug, suite_tag) in enumerate(DATASETS, 1):
        out_pq = DATA_DIR / f"openml_{did}_{slug}.parquet"
        out_meta = DATA_DIR / f"openml_{did}_{slug}.meta.json"
        if not out_pq.exists():
            bunch = fetch_openml(data_id=did, as_frame=True, parser="auto")
            X = bunch.data.copy()
            y_raw = pd.Series(bunch.target).astype(str).to_numpy()
            classes, y = np.unique(y_raw, return_inverse=True)
            df = X.copy()
            cat_cols = []
            num_cols = []
            for c in df.columns:
                if pd.api.types.is_numeric_dtype(df[c]) and not isinstance(df[c].dtype, pd.CategoricalDtype):
                    df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float64)
                    num_cols.append(str(c))
                else:
                    df[c] = df[c].astype(object).where(df[c].notna(), None)
                    df[c] = df[c].map(lambda v: None if v is None else str(v))
                    cat_cols.append(str(c))
            df.columns = [str(c) for c in df.columns]
            df["__target__"] = y.astype(np.int64)
            df.to_parquet(out_pq, index=False)
            meta = {
                "openml_id": did,
                "slug": slug,
                "suite_tag": suite_tag,
                "n_rows": int(len(df)),
                "n_features": int(len(num_cols) + len(cat_cols)),
                "n_num": int(len(num_cols)),
                "n_cat": int(len(cat_cols)),
                "n_classes": int(len(classes)),
                "class_names": [str(c) for c in classes.tolist()],
                "class_counts": [int(v) for v in np.bincount(y).tolist()],
                "missing_cells": int(df.drop(columns=["__target__"]).isna().sum().sum()),
            }
            out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        else:
            meta = json.loads(out_meta.read_text(encoding="utf-8"))

        entry = dict(meta)
        entry["parquet_file"] = out_pq.name
        entry["bytes"] = int(out_pq.stat().st_size)
        entry["sha256"] = sha256_file(out_pq)
        manifest["datasets"].append(entry)
        print(
            f"[{idx:02d}/{len(DATASETS)}] id={did:5d} {slug:24s} | N={entry['n_rows']:5d} d={entry['n_features']:3d} "
            f"(num={entry['n_num']}, cat={entry['n_cat']}) K={entry['n_classes']:2d} | {entry['sha256'][:12]}",
            flush=True,
        )

    mpath = DATA_DIR / "manifest_tabzilla_sha256.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[OK] Downloaded & SHA-256 pinned all {len(DATASETS)} datasets in {time.time()-t0:.1f}s -> {mpath}", flush=True)


if __name__ == "__main__":
    main()
