# TinyML Predictive Maintenance on ESP32 (AI4I 2020 Dataset)

An end-to-end TinyML pipeline for real-time industrial predictive maintenance on resource-constrained **ESP32** microcontrollers using the **AI4I 2020 Predictive Maintenance Dataset**. This repository covers leakage-safe preprocessing, physics-informed feature engineering, 5-family model benchmarking, full INT8 TensorFlow Lite Micro quantisation, pure-C decision-tree transpilation, and on-device latency/memory profiling.

---

## 1. Project Overview & Methodology

- **Dataset:** AI4I 2020 Predictive Maintenance Dataset (`10,000` records, `339` machine failures / `3.39%` positive class prevalence).
- **Leakage-Safe Splitting (`SEED = 42`):** Stratified **70% Train (`7,000`) / 15% Validation (`1,500`) / 15% Held-Out Test (`1,500`)** split locked prior to scaling and hyperparameter tuning.
- **Physics-Informed Feature Engineering (`F0` vs. `F1`):**
  - **`F0` (8 features):** Raw sensor channels (`Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`) plus one-hot encoded product quality variant (`Type_L`, `Type_M`, `Type_H`).
  - **`F1` (11 features):** `F0` augmented with three domain-derived physical features:
    1. **Temperature Differential:** $\Delta T = T_{\text{process}} - T_{\text{air}}$
    2. **Mechanical Power (W):** $P = \tau \cdot \frac{2\pi n}{60}$
    3. **Tool Wear–Torque Product:** $S = t_{\text{wear}} \cdot \tau$
- **Dual Evaluation Tasks:**
  - **Task A:** Binary machine failure detection (`Machine failure`).
  - **Task B:** Multi-label failure-mode classification across Tool Wear Failure (`TWF`), Heat Dissipation Failure (`HDF`), Power Failure (`PWF`), and Overstrain Failure (`OSF`), excluding non-deterministic Random Failures (`RNF`).

---

## 2. Experimental Results Summary

### Validation Benchmark Across Candidate Model Families (`F1` Features, Task A)

| Model Family | Val PR-AUC | Val F1 | Val Recall | Val Precision | Model Complexity |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Decision Tree (Depth 6)** | 0.8820 | **0.8913** | 0.8039 | **1.0000** | **15 leaves (`4.78 KB` C header)** |
| **Random Forest (90 Trees)** | **0.9093** | 0.8750 | **0.8235** | 0.9333 | 5,240 leaves (Unconstrained benchmark) |
| **Gradient Boosting (100 Trees)** | 0.9019 | 0.8750 | **0.8235** | 0.9333 | 1,518 leaves (Unconstrained benchmark) |
| **Compact MLP (`32 -> 16 -> 1`)** | 0.8263 | 0.7955 | 0.7255 | 0.8810 | 929 params (`3.66 KB` INT8 `.tflite`) |
| **Logistic Regression** | 0.3926 | 0.2857 | 0.1961 | 0.5263 | 12 parameters (Linear baseline) |

### Key Held-Out Test Set Findings (`n = 1,500`)
- **Primary ESP32 Winner (`Decision Tree, Depth 6`):** Achieved **Test F1 = `0.9263`**, **Test Precision = `1.0000`**, **Test Recall = `0.8627`**, and **Test MCC = `0.9266`** at just **4.04 KB**—comfortably exceeding the `F1 >= 0.80` project acceptance target.
- **Task B Failure-Mode Breakdown (`Decision Tree, Depth 6`):** Achieved **F1 = `1.0000` on Power Failure (`PWF`)**, **F1 = `0.9714` on Heat Dissipation Failure (`HDF`)**, and **F1 = `0.9231` on Overstrain Failure (`OSF`)**, while extreme-minority stochastic Tool Wear Failure (`TWF`, `8` test cases / `0.5%` prevalence) scored `0.0000` without class resampling.
- Full test tables are archived in [`final_held_out_test_results.csv`](final_held_out_test_results.csv) and [`task_b_failure_mode_results.csv`](task_b_failure_mode_results.csv).

---

## 3. ESP32 Firmware & Runtime Benchmarks

Compiled with the official Espressif ESP32 Arduino toolchain (`ESP32 Dev Module`) and verified across 20 stratified golden test vectors (`golden_vectors.h`) running **pure-C trees (`micromlgen`)** alongside **TensorFlow Lite Micro (`Chirale_TensorFlowLite` / `ArduTFLite`)**:

| Deployed Model | Runtime / Format | Parity vs. Python | Avg Inference Latency | Model / Arena Footprint |
| :--- | :--- | :---: | :---: | :--- |
| **Decision Tree (Depth 6)** | Pure C (`decision_tree_model.h`) | **20 / 20 (100%)** | **15.55 μs** (`0.016 ms`) | **4.78 KB** C header |
| **Compact Random Forest (15t)** | Pure C (`random_forest_compact.h`) | **20 / 20 (100%)** | **137.65 μs** (`0.138 ms`) | **101.85 KB** C header |
| **INT8 Quantised MLP (`32-16-1`)** | TensorFlow Lite Micro (`mlp_int8_model.h`) | **20 / 20 (100%)** | **1,499.95 μs** (`1.500 ms`) | **3.66 KB** flatbuffer + **932 B** SRAM arena |

- **Combined Multi-Model Firmware Flash:** `594,861 bytes` (**580.9 KB / 45%** of `1,310,720 bytes` app partition; target `<= 1,024 KB`).
- **Combined Static SRAM + 8 KB Tensor Arena:** `38,648 bytes` (**37.7 KB / 11%** of `327,680 bytes`; target `<= 100 KB`).

---

## 4. Visual Results (Held-Out Test Set)

### Precision-Recall Curves (Task A)
![Precision-Recall Curves on Held-Out Test Set](fig1_pr_curves_test.png)

### Confusion Matrices for Top Candidate Models
![Confusion Matrices on Held-Out Test Set](fig2_confusion_matrices_test.png)

### Embedded Footprint vs. Accuracy Pareto Trade-Off
![Accuracy vs. Embedded Footprint Pareto Trade-Off](fig3_pareto_size_vs_f1.png)

### Task B: Per-Failure-Mode Test F1 Comparison
![Task B Held-Out Test F1-Score by Specific Failure Mode](fig4_task_b_failure_modes.png)

---

## 5. Repository Contents

### Reproducible Experiment Notebooks (`Stage S1` – `Stage S4`)
1. [`s1_data_preparation.ipynb`](s1_data_preparation.ipynb) — Integrity checks, `F0`/`F1` feature engineering, and leakage-safe 70/15/15 split export.
2. [`s2_01_decision_tree.ipynb`](s2_01_decision_tree.ipynb) — Stratified 5-fold CV hyperparameter tuning and `F0` vs. `F1` ablation for Decision Trees.
3. [`s2_02_random_forest.ipynb`](s2_02_random_forest.ipynb) — Stratified 5-fold CV tuning and complexity evaluation for Random Forests.
4. [`s2_03_gradient_boosting.ipynb`](s2_03_gradient_boosting.ipynb) — Stratified 5-fold CV tuning for Gradient Boosted Decision Trees.
5. [`s2_04_logistic_regression.ipynb`](s2_04_logistic_regression.ipynb) — Regularized linear baseline benchmark (`L1`/`L2`).
6. [`S2_05_mlp_neural_network.ipynb`](S2_05_mlp_neural_network.ipynb) — Compact Keras MLP architecture sweep (`16-8`, `32-16`, `64-32`) and threshold optimization.
7. [`s3_01_edge_compression_and_export.ipynb`](s3_01_edge_compression_and_export.ipynb) — Full INT8 post-training quantisation (TFLite Micro), C-transpilation (`micromlgen`), and scaler/golden-vector export.
8. [`S4_01_final_test_and_plots.ipynb`](S4_01_final_test_and_plots.ipynb) — Single-pass held-out test evaluation and 300-DPI Chapter 4 figure generation.
9. [`S4_02_task_b_failure_modes.ipynb`](S4_02_task_b_failure_modes.ipynb) — Multi-label failure-mode classification (`TWF`, `HDF`, `PWF`, `OSF`).

### ESP32 C++ Firmware & Deployment Headers
- [`esp32_tinyml_bench.ino.ino`](esp32_tinyml_bench.ino.ino) — On-device benchmark sketch running Decision Tree, Compact Random Forest, and TensorFlow Lite Micro INT8 MLP.
- [`feature_scaler.h`](feature_scaler.h) — Training-set `StandardScaler` means/standard deviations and INT8 quantisation parameters.
- [`decision_tree_model.h`](decision_tree_model.h) — Transpiled pure-C Decision Tree classifier (`4.78 KB`).
- [`random_forest_compact.h`](random_forest_compact.h) — Transpiled pure-C 15-tree Random Forest classifier (`101.85 KB`).
- [`mlp_int8_model.h`](mlp_int8_model.h) — INT8 TensorFlow Lite Micro flatbuffer byte array (`3.66 KB`).
- [`golden_vectors.h`](golden_vectors.h) — 20 stratified validation vectors and Python reference outputs for bit-exact hardware verification.
