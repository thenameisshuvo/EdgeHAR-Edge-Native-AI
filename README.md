# EdgeHAR — Edge-Native AI Framework for Client-Side Inference & Privacy-Preserving Personalisation

**Module:** COM7002 Project (Pathway A — MSc Artificial Intelligence)  
**Institution:** Buckinghamshire New University (College of Creative Arts, Technology and Engineering)  
**Author:** Tanvir Rahman Shuvo (Student ID: `22439925`)  
**Supervisor:** Prof. Qichun (Kit) Zhang

---

## Overview

**EdgeHAR** is an open-source, reproducible **edge-native artificial intelligence framework** designed for real-time wearable inertial Human Activity Recognition (HAR). Rather than streaming continuous 50 Hz smartphone sensor windows to remote cloud servers or coordinating Federated Learning aggregation rounds, EdgeHAR executes:

1. **Local Signal Conditioning:** 3rd-order 20 Hz zero-phase Butterworth low-pass denoising and training-only Z-normalisation inside device memory.
2. **Compact Depthwise-Separable 1D-CNN (`EdgeHARNet`) + Physical L1-Norm Structured Channel Pruning:** Physically excises redundant convolutional channels (`0%, 30%, 50%, 70%`) to shrink dense tensors directly on commodity CPUs.
3. **Dual Optimised Edge Runtimes:** Exports identical pruned weights into both **ONNX Runtime** (FP32, Dynamic INT8, Static QDQ INT8, and WebAssembly) and **TensorFlow Lite / LiteRT** (FP32, FP16, Full-Integer INT8 via XNNPACK) with automated numerical parity verification.
4. **Privacy-Preserving On-Device Personalisation:** Adapts to unseen users completely locally (`0` external bytes uploaded, `1.52 KB` private user state) via zero-backpropagation **Cosine Prototype Calibration** (`α = 0.45, τ = 8.0`) and **Frozen-Backbone L2-Anchored Head Fine-Tuning** (`SGD lr=0.05, momentum=0.9, λ=0.02`).
5. **100% Offline Client Interfaces:** Includes a 1-command Python Edge CLI (`src/edge_cli.py`) and an HTML5/JavaScript ONNX Runtime Web client (`web_demo/`) loading a self-contained `58.87 KB` ONNX binary.

---

## Verified Empirical Highlights (UCI HAR, 9 Unseen Test Subjects, n = 2,947 Windows)

> All metrics below derive strictly from executed Colab L4 GPU training + single-thread CPU benchmark runs (`seed = 42`, UCI HAR archive SHA-256 `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031`).

| Model / Deployment Mode | Params | True Size (KB) | Unseen Acc / Macro-F1 | 1-Thread CPU p50 (ms) | External Egress | Offline Availability |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| `BaselineCNN` (4-layer Dense, ONNX FP32) | 318,150 | 1,259.13 | 91.52% / 91.57% | 0.2013 | 0 B | 100% |
| `EdgeHARNet s50` (PyTorch FP32 CPU) | **7,414** (−97.7%) | 45.27 | 91.62% / 91.59% | 0.9137 | 0 B | 100% |
| **`EdgeHARNet s50` (ONNX Static QDQ INT8)** | **7,414** | **36.51** | **91.62% / 91.59%** | **0.0439** | **0 B** | **100%** |
| **`EdgeHARNet s50` (TFLite Full-INT8)** | **7,414** | **27.70** | **92.06% / 92.05%** | **0.0128** | **0 B** | **100%** |
| Hybrid (`conf < 0.70`, 4G 65 ms, 2.5% offload) | 7,414 | 31.85 | 91.55% | 0.3019 *(p99 69.56)* | 614.6 B/req | 100% fallback |
| Cloud HTTP Baseline (4G LTE, 65 ms RTT) | 318,150 | Cloud | 91.52% | 67.2226 | 23,913 B/req | **0%** |

- **On-Device Personalisation (9 Unseen Subjects, `K = 20`, `0` External Bytes, `1.52 KB` User State):**
  - Frozen-Backbone L2-Anchored Head raises mean unseen-subject accuracy from **`91.16% → 96.34%` (`+5.18 pp`, Macro-F1 `+5.44 pp`)**, **Wilcoxon signed-rank `p = 0.03125 < 0.05`**, **`6` improved / `3` equal / `0` declined** (zero negative transfer), in **`24.99 ms`** on CPU.
  - Hardest unseen user (**Subject 10**) improves **`60.00% → 87.43%` (`+27.43 pp`)** completely offline.
- **Automated Verification (`tests/test_framework.py`):** **4/4 PASSED** (`pytest 8.4.2`, Python 3.13.16).

---

## Quickstart (Live Offline Execution & Reproducibility)

### 1. Run Live Offline Edge CLI Demo (1 Command — Works Immediately on Windows/macOS/Linux)
```bash
pip install numpy onnxruntime
python src/edge_cli.py
```
Compare all exported ONNX models (`BaselineCNN` vs `EdgeHARNet` 0–70% pruned FP32 / Dynamic INT8 / Static INT8) live on your CPU:
```bash
python src/edge_cli.py --compare-onnx
```
Optional author self-recording validation on real smartphone accelerometer + gyroscope CSVs (`Sensor Logger` / `phyphox`):
```bash
python src/phone_ingest.py --input-dir my_phone_recordings
```

### 2. Run Interactive Browser Client (ONNX Runtime Web)
```bash
cd web_demo
python -m http.server 8080
```
Open `http://localhost:8080` in Chrome/Edge (caches `ort.min.js` once), then switch **DevTools → Network → Offline** to verify live client-side inference (`edge_har_web.onnx`, `58.87 KB`) and local Cosine Prototype personalisation with **0 bytes** of external inference traffic.

### 3. Run Automated Unit & Parity Test Suite
```bash
pip install -r requirements.txt
pytest -v tests/test_framework.py
```

### 4. Reproduce Full Training, Pruning, Dual-Runtime Quantisation & Benchmarks
Run `colab_runner.ipynb` on Google Colab GPU (end-to-end training & export completes in ~94 s on NVIDIA L4), or execute locally:
```bash
python src/train_and_optimize.py --epochs 35 --finetune-epochs 15 --seed 42
python src/personalisation.py --seed 42
python src/benchmark_edge_vs_cloud.py --trials 500
python src/generate_all_figures.py
```

---

## Repository Structure

```text
.
├── README.md                          # Project overview, verified metrics, and quickstart
├── requirements.txt                   # Pinned Python dependencies
├── colab_runner.ipynb                 # Turnkey GPU Colab notebook reproducing all experiments
├── src/
│   ├── data_loader.py                 # UCI HAR ingestion, SHA-256 audit, Butterworth 20 Hz, 17/4/9 split
│   ├── models.py                      # EdgeHARNet, DepthwiseSeparableBlock1D, BaselineCNN, L1 physical pruner
│   ├── train_and_optimize.py          # Training, 0/30/50/70% pruning, ONNX & TFLite export + parity checks
│   ├── personalisation.py             # Cosine Prototype & Frozen-Backbone L2-Anchored Head + Wilcoxon/CI stats
│   ├── benchmark_edge_vs_cloud.py     # 1-thread CPU edge benchmarks + local HTTP Cloud & Hybrid harness
│   ├── edge_cli.py                    # 1-command live offline CPU inference & personalisation CLI
│   └── generate_all_figures.py        # Publication-grade 300-DPI architecture & empirical plots
├── tests/
│   └── test_framework.py              # Automated pytest unit & PyTorch->ONNX numerical parity suite (4/4 PASS)
├── artifacts/
│   ├── edge_har_s50.pt                # Trained 50%-pruned PyTorch Pareto-optimal checkpoint
│   ├── onnx/                          # Exported ONNX FP32, Dynamic INT8, and Static QDQ INT8 binaries
│   └── tflite/                        # Exported TFLite FP32, FP16, and Full-INT8 FlatBuffers
├── web_demo/
│   ├── index.html                     # Offline-capable HTML5 client dashboard
│   ├── app.js                         # ONNX Runtime Web WASM inference + local Cosine Prototype personalisation
│   ├── edge_har_web.onnx              # Self-contained single-file dual-output ONNX binary (58.87 KB)
│   └── sample_windows.json            # 60 real unseen UCI HAR smartphone test windows (Subjects 2 & 4)
└── results/
    ├── raw/                           # Verified JSON telemetry logs & pytest_report.txt
    └── figures/                       # 6 publication-grade 300-DPI dissertation figures
```

---

## Dataset Attribution & Licence

- **Dataset:** UCI Human Activity Recognition Using Smartphones Dataset (Anguita et al., 2013, ESANN 2013; UCI Machine Learning Repository ID 240, CC BY 4.0). Pre-anonymised public benchmark data only (`subject_id` 1–30); zero personally identifiable information.
