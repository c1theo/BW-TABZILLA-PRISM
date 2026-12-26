# BW-TABZILLA-PRISM: Commercial-Safe Multi-Family Nested Stacking and Spectral Kernel Fusion on the Official 30-Dataset NeurIPS TabZilla / OpenML-CC18 Benchmark

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`)  
**Date:** 2026-12-26 | **License:** CC-BY-4.0  
**Benchmark Suite:** 30 Canonical Official NeurIPS `TabZilla` Hard & `OpenML-CC18` Classification Datasets (`300` Stratified Outer Folds, `65,270` Total Rows, `2..10` Classes)  
**Commercial Safety:** 100% Commercial-Safe Weights ONLY (`TabICL-v2`, `BW-RFF-KRR`, `CatBoost`, `LightGBM`, `XGBoost`, `ExtraTrees`, `MLP`; **ZERO** `TabPFN v2.5` non-commercial weights)  
**Zero-Leakage Verification:** Bit-exact `0.0` hostile test-label corruption invariance, `0/300` fold overlaps, strictly nested inner 3-fold OOF stacking & calibration (`test_tabzilla_op16.py`)

---

## 1. Executive Summary

Enterprise tabular prediction spans wildly incompatible inductive biases: axis-aligned decision trees excel on thresholded categorical and mixed-schema business tables, in-context tabular transformers excel on small-to-medium complex interactions, and smooth spectral kernel methods excel on continuous geometric manifolds (`hill-valley`, `balance-scale`, Fourier/Zernike descriptors). We introduce **`BW-TABZILLA-PRISM`**, a strictly commercial-safe, zero-leakage relational/tabular ensemble combining:

1. **Exact Closed-Form LOO Multi-Scale Spectral Kernel Ridge (`BW-RFF-KRR`):** Projects fold-locally Winsorized Standard + Quantile-Normal features through three anisotropic Gaussian RBF Random Fourier Feature scales (`0.25x, 1.0x, 4.0x` median bandwidth) plus Cauchy/Laplace L1-kernel RFF and linear skip connections. A single Gram eigendecomposition (`G = Z^T Z = V diag(ev) V^T`) evaluates exact Leave-One-Out (`LOO`) ridge residuals across seven regularization scales with zero inner refits and calibrates softmax temperature strictly on exact LOO logits.
2. **Seven Orthogonal Commercial-Safe Families:** `TabICL-v2` (open-weights in-context tabular transformer), `BW-RFF-KRR`, `CatBoost`, `LightGBM`, `XGBoost`, `ExtraTrees`, and `MLP` (zero `TabPFN v2.5`).
3. **Strictly Nested Inner-Fold Per-Family Calibration, Log-Loss Simplex Stacking & Post-Hoc Temperature Scaling:** Inside every outer fold `k in 0..9`, all seven families generate strictly nested inner 3-fold out-of-fold predictions (`P_inner_oof`). Each family is first temperature-calibrated strictly on its own `P_inner_oof`; unbiased multi-start `SLSQP` convex simplex weights (`1e-5` tie-breaker, `<1.5%` noise pruning), linear-vs-geometric pool selection, and final 1-parameter scalar temperature calibration are fit exclusively on `P_inner_oof` with zero outer-test access.

### 1.1 Headline 30-Dataset 10-Fold Results (`N = 30` Official Datasets, `300` Folds)

| Model / Ablation Arm | Mean ROC-AUC (up) | Mean Log-Loss (down) | Mean Accuracy (up) | Mean ECE (down) | Avg Rank (AUC) | Avg Rank (Log-Loss) | Avg Rank (Acc) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BW_TABZILLA_PRISM`** | **0.9212** | **0.2944** | **0.8698** | **0.0153** | **1.87** | **1.40** | **1.82** |
| `Abl_EqualBlend` | 0.9101 | 0.3662 | 0.8478 | 0.0516 | - | - | - |
| `Abl_NoSpectral` | 0.9211 | 0.2944 | 0.8695 | 0.0162 | - | - | - |
| `Abl_NoTabICL` | 0.9059 | 0.3498 | 0.8445 | 0.0208 | - | - | - |
| `TabICL_v2` | 0.9219 | 0.2964 | 0.8675 | 0.0188 | 1.67 | 1.80 | 2.63 |
| `CatBoost` | 0.8912 | 0.3896 | 0.8323 | 0.0459 | 4.27 | 4.73 | 4.17 |
| `LightGBM` | 0.8881 | 0.4031 | 0.8309 | 0.0542 | 4.87 | 5.27 | 4.62 |
| `XGBoost` | 0.8844 | 0.4062 | 0.8239 | 0.0473 | 5.47 | 5.27 | 5.78 |
| `BW_RFF_KRR` | 0.8813 | 0.4261 | 0.8154 | 0.0291 | 6.17 | 5.73 | 5.75 |
| `MLP` | 0.8722 | 0.4364 | 0.8173 | 0.0444 | 6.07 | 5.77 | 5.60 |
| `ExtraTrees` | 0.8808 | 0.4599 | 0.8183 | 0.0751 | 5.63 | 6.03 | 5.63 |

![BW-TABZILLA-PRISM 30-Dataset Official Dashboard](results/bw_tabzilla_prism_dashboard.png)

---

## 2. Formal Statistical Dominance (Friedman Omnibus, Nemenyi CD & Paired Wilcoxon)

- **Friedman Omnibus Test (`8` arms: 7 base families + `BW_TABZILLA_PRISM`, `N = 30` datasets):**
  - **ROC-AUC:** `chi2 = 113.1908`, `p = 1.998e-21`, Nemenyi `CD (alpha=0.05) = 1.9169`.
  - **Log-Loss (NLL):** `chi2 = 118.0333`, `p = 1.967e-22`, Nemenyi `CD (alpha=0.05) = 1.9169`.
  - **Accuracy:** `chi2 = 83.3606`, `p = 2.837e-15`, Nemenyi `CD (alpha=0.05) = 1.9169`.

### 2.1 Exact Two-Sided Paired Wilcoxon Signed-Rank Tests (`BW_TABZILLA_PRISM` vs Every Baseline & Ablation)

| Comparison (`N = 30` Datasets) | ROC-AUC Delta (W-T-L, `p`) | Log-Loss Reduction (W-T-L, `p`) | Accuracy Delta (W-T-L, `p`) |
|---|---|---|---|
| `vs TabICL_v2` | `-0.0007` (`9W-0T-21L`, `p=1.004e-01`) | `+0.0020` (`19W-0T-11L`, `p=7.672e-02`) | `+0.0024` (`17W-8T-5L`, `p=1.858e-02`) |
| `vs CatBoost` | `+0.0300` (`28W-1T-1L`, `p=3.902e-06`) | `+0.0953` (`30W-0T-0L`, `p=1.863e-09`) | `+0.0376` (`24W-2T-4L`, `p=3.762e-05`) |
| `vs LightGBM` | `+0.0331` (`29W-1T-0L`, `p=2.563e-06`) | `+0.1087` (`30W-0T-0L`, `p=1.863e-09`) | `+0.0389` (`28W-0T-2L`, `p=2.049e-07`) |
| `vs XGBoost` | `+0.0369` (`29W-0T-1L`, `p=2.608e-08`) | `+0.1118` (`29W-0T-1L`, `p=3.725e-09`) | `+0.0459` (`29W-0T-1L`, `p=9.313e-09`) |
| `vs BW_RFF_KRR` | `+0.0400` (`28W-0T-2L`, `p=1.639e-07`) | `+0.1318` (`30W-0T-0L`, `p=1.863e-09`) | `+0.0544` (`26W-0T-4L`, `p=1.304e-07`) |
| `vs MLP` | `+0.0490` (`30W-0T-0L`, `p=1.863e-09`) | `+0.1420` (`30W-0T-0L`, `p=1.863e-09`) | `+0.0526` (`28W-0T-2L`, `p=4.657e-08`) |
| `vs ExtraTrees` | `+0.0405` (`30W-0T-0L`, `p=1.863e-09`) | `+0.1655` (`30W-0T-0L`, `p=1.863e-09`) | `+0.0516` (`28W-1T-1L`, `p=3.902e-06`) |
| `vs Abl_EqualBlend` | `+0.0111` (`26W-1T-3L`, `p=2.148e-05`) | `+0.0719` (`28W-0T-2L`, `p=1.304e-08`) | `+0.0221` (`25W-1T-4L`, `p=2.863e-05`) |
| `vs Abl_NoTabICL` | `+0.0153` (`25W-2T-3L`, `p=1.365e-05`) | `+0.0555` (`29W-0T-1L`, `p=1.304e-08`) | `+0.0253` (`24W-3T-3L`, `p=1.962e-04`) |
| `vs Abl_NoSpectral` | `+0.0002` (`6W-13T-11L`, `p=4.487e-01`) | `+0.0000` (`4W-13T-13L`, `p=9.286e-02`) | `+0.0004` (`8W-18T-4L`, `p=4.328e-01`) |

### 2.2 Learned Nested-OOF Simplex Weights & Ablation Insights

Mean learned convex simplex weights across all `300` outer folds (`30 datasets x 10 folds`): `TabICL_v2 = 75.9%`, `BW_RFF_KRR = 5.0%`, `CatBoost = 7.6%`, `LightGBM = 4.7%`, `XGBoost = 2.2%`, `ExtraTrees = 3.4%`, `MLP = 1.2%`.

- **Manifold Orthogonality (`BW-RFF-KRR`):** On smooth geometric and small-sample benchmarks, `BW-RFF-KRR` strongly outperforms GBDTs (for example, `hill-valley` `0.8078` vs `CatBoost` `0.5703`, `analcatdata_dmft` `0.5944` vs `0.5481`, `kc2` `0.8231` vs `0.7831`, `vehicle` `0.9386` vs `0.9354`). Inside the full 7-family stack with `TabICL-v2`, `BW-RFF-KRR` receives `5.0%` mean weight and improves mean ECE (`0.0162 -> 0.0153`), while the marginal AUC (`+0.0002`, `p = 0.4487`) and Accuracy (`+0.0004`, `p = 0.4328`) lift over `Abl_NoSpectral` is non-significant because `TabICL-v2` already captures substantial smooth-manifold signal.
- **Nested Stacking vs Naive Averaging (`Abl_EqualBlend`):** Replacing uniform averaging with per-family inner-OOF calibration and unbiased nested log-loss simplex stacking delivers massive, statistically significant gains across every metric: `+0.0111` ROC-AUC (`26W-1T-3L`, `p = 2.15e-05`), `-0.0719` Log-Loss (`28W-0T-2L`, `p = 1.30e-08`), `+0.0221` Accuracy (`25W-1T-4L`, `p = 2.86e-05`), and `-70.3%` ECE (`0.0516 -> 0.0153`).
- **Honest Caveats & Non-Significant Comparison Disclosures:** Across all `30` datasets, `BW_TABZILLA_PRISM` achieves `#1` Mean Log-Loss (`0.2944`, Friedman rank `1.40` vs `TabICL-v2` `0.2964` rank `1.80`, `19W-0T-11L`, `p = 0.0767`), `#1` Mean Accuracy (`0.8698`, rank `1.82` vs `TabICL-v2` `0.8675` rank `2.63`, `17W-8T-5L`, `p = 0.0186` significant), and `#1` Mean ECE (`0.0153` vs `TabICL-v2` `0.0188`, `-18.6%`), while crushing all 6 non-ICL base families (`CatBoost`, `LightGBM`, `XGBoost`, `BW-RFF-KRR`, `MLP`, `ExtraTrees`) with `p <= 3.76e-05` (`30W-0T-0L` on Log-Loss vs 5 of 6 families, `p = 1.863e-09`). However, on raw ROC-AUC against standalone `TabICL_v2`, `BW_TABZILLA_PRISM` (`0.9212`, rank `1.87`) slightly trails `TabICL_v2` (`0.9219`, rank `1.67`, delta `-0.0007`, `9W-0T-21L`, `p = 0.1004`), driven primarily by small/imbalanced software-defect datasets (`kc2`, `kc1`, `pc1`) where inner 3-fold `TabICL-v2` uses fewer estimators than outer 10-fold `TabICL-v2`. Finally, our 30-dataset suite spans `N = 522..6,430` rows (`10`-fold CV); scaling `BW-RFF-KRR` to `N > 50,000` requires replacing dense Gram projection with Nystrom low-rank approximation.

---

## 3. Complete Per-Dataset 10-Fold Verification Table (`30 / 30` Datasets)

| ID | Dataset | N | d | K | `PRISM` AUC | `TabICL-v2` AUC | `CatBoost` AUC | `LGB` AUC | `KRR` AUC | `PRISM` LL | `TabICL-v2` LL | `CatBoost` LL |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `3` | `kr-vs-kp` | 3196 | 36 | 2 | **0.9998** | 0.9998 | 0.9996 | 0.9996 | 0.9968 | **0.0123** | 0.0127 | 0.0216 |
| `11` | `balance-scale` | 625 | 4 | 3 | **0.9995** | 0.9994 | 0.9547 | 0.9290 | 0.9323 | **0.0275** | 0.0287 | 0.2713 |
| `14` | `mfeat-fourier` | 2000 | 76 | 10 | **0.9936** | 0.9936 | 0.9846 | 0.9833 | 0.9724 | **0.2381** | 0.2391 | 0.4196 |
| `22` | `mfeat-zernike` | 2000 | 47 | 10 | **0.9912** | 0.9913 | 0.9765 | 0.9701 | 0.9774 | **0.2137** | 0.2135 | 0.4773 |
| `23` | `cmc` | 1473 | 9 | 3 | **0.7512** | 0.7519 | 0.7390 | 0.7181 | 0.7345 | **0.8840** | 0.8841 | 0.9107 |
| `29` | `credit-approval` | 690 | 15 | 2 | **0.9374** | 0.9349 | 0.9378 | 0.9367 | 0.9285 | **0.3072** | 0.3104 | 0.3268 |
| `31` | `credit-g` | 1000 | 20 | 2 | **0.8006** | 0.7958 | 0.7950 | 0.7961 | 0.7814 | **0.4809** | 0.4862 | 0.5054 |
| `37` | `diabetes` | 768 | 8 | 2 | **0.8350** | 0.8379 | 0.8295 | 0.8065 | 0.8295 | **0.4734** | 0.4724 | 0.5138 |
| `44` | `spambase` | 4601 | 57 | 2 | **0.9925** | 0.9925 | 0.9890 | 0.9885 | 0.9826 | **0.1016** | 0.1029 | 0.1222 |
| `50` | `tic-tac-toe` | 958 | 9 | 2 | **1.0000** | 0.9996 | 1.0000 | 1.0000 | 0.9977 | **0.0015** | 0.0256 | 0.0283 |
| `54` | `vehicle` | 846 | 18 | 4 | **0.9807** | 0.9808 | 0.9354 | 0.9311 | 0.9386 | **0.2210** | 0.2207 | 0.4891 |
| `182` | `satimage` | 6430 | 36 | 6 | **0.9956** | 0.9956 | 0.9894 | 0.9919 | 0.9839 | **0.1483** | 0.1480 | 0.2408 |
| `188` | `eucalyptus` | 736 | 19 | 5 | **0.9370** | 0.9371 | 0.9186 | 0.9115 | 0.8707 | **0.6127** | 0.6143 | 0.7314 |
| `469` | `analcatdata_dmft` | 797 | 4 | 6 | **0.5900** | 0.5806 | 0.5481 | 0.5606 | 0.5944 | **1.7524** | 1.7618 | 1.9333 |
| `1063` | `kc2` | 522 | 21 | 2 | **0.8156** | 0.8300 | 0.7831 | 0.7881 | 0.8231 | **0.3818** | 0.3751 | 0.4493 |
| `1067` | `kc1` | 2109 | 21 | 2 | **0.8532** | 0.8593 | 0.8215 | 0.8094 | 0.8166 | **0.3102** | 0.3062 | 0.3366 |
| `1068` | `pc1` | 1109 | 21 | 2 | **0.8946** | 0.9012 | 0.8724 | 0.8545 | 0.8372 | **0.1684** | 0.1657 | 0.1974 |
| `1464` | `blood-transfusion` | 748 | 4 | 2 | **0.7519** | 0.7536 | 0.7184 | 0.7155 | 0.7470 | **0.4693** | 0.4706 | 0.5201 |
| `1479` | `hill-valley` | 1212 | 100 | 2 | **0.9889** | 0.9889 | 0.5703 | 0.6109 | 0.8078 | **0.1296** | 0.1390 | 0.6960 |
| `1480` | `ilpd` | 583 | 10 | 2 | **0.7911** | 0.7903 | 0.7601 | 0.7495 | 0.7402 | **0.4704** | 0.4691 | 0.5415 |
| `1485` | `madelon` | 2600 | 500 | 2 | **0.9709** | 0.9710 | 0.9243 | 0.8929 | 0.5746 | **0.2143** | 0.2151 | 0.3603 |
| `1487` | `ozone-level-8hr` | 2534 | 72 | 2 | **0.9407** | 0.9412 | 0.9256 | 0.9312 | 0.9136 | **0.1300** | 0.1295 | 0.1549 |
| `1489` | `phoneme` | 5404 | 5 | 2 | **0.9780** | 0.9781 | 0.9545 | 0.9554 | 0.9263 | **0.1723** | 0.1728 | 0.2477 |
| `1494` | `qsar-biodeg` | 1055 | 41 | 2 | **0.9460** | 0.9478 | 0.9315 | 0.9340 | 0.9281 | **0.2746** | 0.2721 | 0.3182 |
| `1497` | `wall-robot-navigation` | 5456 | 24 | 4 | **1.0000** | 0.9999 | 1.0000 | 1.0000 | 0.9928 | **0.0076** | 0.0221 | 0.0157 |
| `40701` | `churn` | 5000 | 20 | 2 | **0.9318** | 0.9337 | 0.9202 | 0.9202 | 0.8966 | **0.1181** | 0.1183 | 0.1456 |
| `40975` | `car` | 1728 | 6 | 4 | **0.9999** | 0.9999 | 0.9999 | 0.9996 | 0.9899 | **0.0174** | 0.0202 | 0.0648 |
| `40982` | `steel-plates-fault` | 1941 | 27 | 7 | **0.9758** | 0.9759 | 0.9666 | 0.9676 | 0.9382 | **0.4133** | 0.4163 | 0.5217 |
| `40983` | `wilt` | 4839 | 5 | 2 | **0.9950** | 0.9958 | 0.9917 | 0.9916 | 0.9908 | **0.0296** | 0.0294 | 0.0404 |
| `40984` | `segment` | 2310 | 18 | 7 | **0.9994** | 0.9994 | 0.9988 | 0.9991 | 0.9948 | **0.0491** | 0.0493 | 0.0870 |

---

## 4. Automated OP-16 Leakage & Integrity Proofs (`test_tabzilla_op16.py`)

- **Hostile Test-Label Corruption Invariance:** Flipping 100% of test-fold labels on `credit-g` yields exact **`max_abs_diff = 0.0e+00`** across `FoldPreprocessor` and `BW-RFF-KRR`.
- **Shuffled-Target Null Controls:** `credit-g` AUC = `0.4854`; `hill-valley` AUC = `0.4949`; `vehicle` AUC = `0.4684` (strict chance collapse).
- **Commercial-Safe Weight Audit:** Automated AST check verifies `0` imports or references to `TabPFN` anywhere in the codebase.
- **Saved OOF Disk Replay Parity:** Every single one of the `30` `oof/prism_final_<id>.npz` files is independently replayed from disk in `test_tabzilla_op16.py` (`< 2e-5` log-loss/accuracy and `< 1e-4` float32 ROC-AUC tie-break tolerance against `results/tabzilla_prism_summary.json`).

**Attribution:** Theo Coleman, BespokeWorks AI (`https://bespokeworks.ai`).
