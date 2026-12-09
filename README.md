# Adaptive Early-Exit INT8 CNN for Real-Time Industrial Fault Detection on Edge Devices

**M.Tech Project — GITAM University, Hyderabad**  
**Author:** Arsheen Khadeeja

---

## Overview

This repository implements an **Adaptive Early-Exit Convolutional Neural Network (CNN)** quantized to **INT8** using TensorFlow Lite / LiteRT and deployed on a **Raspberry Pi 4** for real-time 10-class bearing fault classification on the **Case Western Reserve University (CWRU)** dataset.

Instead of running every sample through the full deep network, confident inputs exit early at intermediate classifiers—cutting edge inference latency and compute without sacrificing accuracy.

---

## Architecture & Conditional Inference Flow

```text
Input Vibration Signal
   │
   ▼
[ Stage 1: stage1.tflite ] ──▶ [ Exit 1: exit1.tflite ]
                                    │
                  max(prob) >= 0.90 ┴── Yes ──▶ Early Prediction (Exit 1)
                                    │ No
                                    ▼
[ Stage 2: stage2.tflite ] ──▶ [ Exit 2: exit2.tflite ]
                                    │
                  max(prob) >= 0.95 ┴── Yes ──▶ Early Prediction (Exit 2)
                                    │ No
                                    ▼
[ Stage 3: stage3.tflite ] ───────────────────▶ Final Prediction (Exit 3)
```

---

## Measured Results (CWRU 10-Class Test Set — 690 Samples)

### Accuracy & Exit Distribution (`results.json`)
| Metric | Value |
| :--- | :--- |
| **Test Accuracy (10 classes)** | **99.13%** |
| **Early-Exit Rate (Exit 1 + Exit 2)** | **69.42%** (`169` Exit 1 + `310` Exit 2 out of `690` samples) |
| **Full-Depth Samples (Exit 3)** | **30.58%** (`211` out of `690` samples) |
| **Confidence Thresholds** | `EXIT1_THRESHOLD = 0.90`, `EXIT2_THRESHOLD = 0.95` |

### Edge Latency & Model Size Comparison
| Model Variant | Model Size | Mean Latency (Raspberry Pi 4) | Speedup / Reduction |
| :--- | :--- | :--- | :--- |
| Float32 Baseline | `402.06 KB` | `1.993 ms` | Baseline |
| Full INT8 (No Early Exit) | `~128 KB` | `1.586 ms` (`1.496 ms` measured in `baseline_full.json`) | `~20–24%` faster vs. Float32 |
| **Adaptive Early-Exit INT8 (Proposed)** | **`127.98 KB`** (`68.17%` smaller) | **`1.175 ms – 1.208 ms`** (`1.153 ms` median) | **`~39%` faster vs. Float32, `~24%` faster vs. Full INT8** |

### Quantized TFLite Stage Footprint (`models/`)
| File | Size |
| :--- | :--- |
| `models/stage1.tflite` | `3,304 bytes` (`3.23 KB`) |
| `models/exit1.tflite` | `5,144 bytes` (`5.02 KB`) |
| `models/stage2.tflite` | `21,568 bytes` (`21.06 KB`) |
| `models/exit2.tflite` | `10,016 bytes` (`9.78 KB`) |
| `models/stage3.tflite` | `91,016 bytes` (`88.88 KB`) |
| **Total** | **`131,048 bytes` (`127.98 KB`)** |

---

## Repository Structure

```text
adaptive-int8-dnn-edge-fault-detection/
├── models/
│   ├── stage1.tflite
│   ├── exit1.tflite
│   ├── stage2.tflite
│   ├── exit2.tflite
│   └── stage3.tflite
├── deployment_raspberry_pi.py   # Conditional early-exit INT8 inference & benchmarking on RPi 4
├── baseline_full.py             # Full-path 3-stage INT8 baseline benchmark
├── fair_latency_benchmark.py    # Host comparison: Keras Float32 vs. TFLite staged inference
├── results.json                 # 690-sample evaluation metrics & exit distribution
├── baseline_full.json           # Full-path INT8 benchmark summary
├── deployment_results.json      # Smoke-test verification output
├── requirements.txt
└── LICENSE
```

---

## Quickstart (Raspberry Pi / Edge Deployment)

```bash
pip install -r requirements.txt

# Run smoke test with zero-valued input
python deployment_raspberry_pi.py --model-dir ./models

# Evaluate on labelled CWRU test data (.npz)
python deployment_raspberry_pi.py --model-dir ./models --data ./test_data.npz --output results.json

# Run full-path INT8 baseline benchmark
python baseline_full.py
```

> **Note:** Large `.npz` dataset files (`CWRU_48k_load_1_CNN_data.npz`, `test_data.npz`) are excluded via `.gitignore`. Provide your CWRU 10-class `.npz` file when running labelled evaluation.
