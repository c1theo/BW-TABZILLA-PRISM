# BW-TABZILLA-PRISM

**Commercial-Safe Multi-Family Nested Stacking and Spectral Kernel Fusion on the Official 30-Dataset NeurIPS TabZilla / OpenML-CC18 Benchmark**

- **Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **License:** MIT (code) / CC-BY-4.0 (report and results)
- **Commercial Safety:** 100% commercial-safe weights ONLY (`TabICL-v2`, `BW_RFF_KRR`, `CatBoost`, `LightGBM`, `XGBoost`, `ExtraTrees`, `MLP`; **ZERO** `TabPFN v2.5` non-commercial weights)

![BW-TABZILLA-PRISM 4-Panel Dashboard](results/bw_tabzilla_prism_dashboard.png)

## Verified Headline Results (30 Official Datasets, 300 Stratified Outer Folds, 65,270 Rows)

| Model Arm (30 Datasets, 300 Folds) | Log-Loss (Rank) | Accuracy (Rank) | ECE (Rank) | ROC-AUC (Rank) | Paired Wilcoxon Log-Loss vs PRISM |
|---|---:|---:|---:|---:|---|
| **BW_TABZILLA_PRISM** | **0.2944 (1.40)** | **0.8698 (1.82)** | **0.0153 (1.53)** | 0.9212 (1.87) | Reference (#1 LL, #1 Acc, #1 ECE) |
| TabICL_v2 | 0.2964 (1.80) | 0.8675 (2.63) | 0.0188 (2.13) | **0.9219 (1.67)** | 19W-0T-11L (`p=7.67e-02`; Acc `p=1.86e-02`) |
| Abl_NoSpectral | 0.2944 | 0.8695 | 0.0162 | 0.9211 | 4W-13T-13L (`p=9.29e-02`, non-sig) |
| Abl_NoTabICL | 0.3498 | 0.8445 | 0.0208 | 0.9059 | 29W-0T-1L (`p=1.30e-08`) |
| Abl_EqualBlend | 0.3662 | 0.8478 | 0.0516 | 0.9101 | 28W-0T-2L (`p=1.30e-08`) |
| CatBoost | 0.3896 (4.73) | 0.8323 (4.17) | 0.0459 (5.50) | 0.8912 (4.27) | 30W-0T-0L (`p=1.86e-09`) |
| LightGBM | 0.4031 (5.27) | 0.8309 (4.62) | 0.0542 (5.97) | 0.8881 (4.87) | 30W-0T-0L (`p=1.86e-09`) |
| XGBoost | 0.4062 (5.27) | 0.8239 (5.78) | 0.0473 (5.20) | 0.8844 (5.47) | 29W-0T-1L (`p=3.73e-09`) |
| BW_RFF_KRR | 0.4261 (5.73) | 0.8154 (5.75) | 0.0291 (4.33) | 0.8813 (6.17) | 30W-0T-0L (`p=1.86e-09`) |
| MLP | 0.4364 (5.77) | 0.8173 (5.60) | 0.0444 (4.82) | 0.8722 (6.07) | 30W-0T-0L (`p=1.86e-09`) |
| ExtraTrees | 0.4599 (6.03) | 0.8183 (5.63) | 0.0751 (6.52) | 0.8808 (5.63) | 30W-0T-0L (`p=1.86e-09`) |

## Zero-Leakage Reproducibility

This repository ships all 30 persisted outer-fold prediction archives (`oof/prism_final_*.npz`, `65,270` rows across `300` folds), the 64-hex SHA-256 dataset manifest (`datasets/manifest_tabzilla_sha256.json`), the full summary JSON (`results/tabzilla_prism_summary.json`), the full scientific report (`BW_TABZILLA_PRISM_REPORT.md`), and the automated verification suite (`test_tabzilla_op16.py`).

```bash
# 1. Fetch and verify all 30 SHA-256 pinned OpenML datasets
python fetch_tabzilla_datasets.py

# 2. Run the full 5-test zero-leakage and independent OOF replay audit
python -m pytest -v test_tabzilla_op16.py

# 3. Regenerate the 300-DPI dashboard and report from persisted results
python run_tabzilla_prism_stack_and_report.py --regen-only
```

See [BW_TABZILLA_PRISM_REPORT.md](BW_TABZILLA_PRISM_REPORT.md) for complete per-dataset tables, Friedman/Nemenyi tests, paired Wilcoxon statistics, and honest scientific disclosures.
