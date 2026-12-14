<div align="center">

# Adaptive Threshold-Based Motion Detection for CCTV Storage Optimization

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-core%20algorithms-013243?style=flat-square&logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-video%20I%2FO-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-optional%20CNN-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-CDnet%202014-16A34A?style=flat-square)

A two-stage CCTV processing system that keeps a continuous low-resolution archive and stores high-resolution footage only around confirmed motion events.

</div>

---

## Table of Contents

1. [Overview](#1-overview)
2. [System Architecture](#2-system-architecture)
3. [Stage 1: Motion Detection](#3-stage-1-motion-detection)
4. [Stage 2: Event Confirmation](#4-stage-2-event-confirmation)
5. [Recording Logic](#5-recording-logic)
6. [Project Structure](#6-project-structure)
7. [Installation](#7-installation)
8. [Usage](#8-usage)
9. [CNN Training on CDnet 2014](#9-cnn-training-on-cdnet-2014)
10. [Outputs](#10-outputs)
11. [Results](#11-results)
12. [Limitations and Future Work](#12-limitations-and-future-work)

---

## 1. Overview

Most CCTV systems record full-resolution video continuously, even when nothing in the scene is changing. This project reduces that redundancy:

- A **continuous low-resolution stream** is always recorded, so there are no gaps in coverage.
- **Stage 1** runs on every frame and flags candidate motion using frame differencing, Otsu thresholding, morphology, connected components and a self-calibrating adaptive threshold.
- **Stage 2** runs only on candidate frames and confirms events using either an area rule or an optional lightweight CNN.
- Confirmed events are written in **full resolution**, including a 3-second pre-event buffer, into a single merged HD video.
- Every segment is recorded in a **CSV audit log** and summarised in a **JSON report**.

The core image-processing operations (grayscale, convolution, Gaussian blur, Sobel, histogram equalization, Otsu, morphology, connected components) are implemented from scratch in NumPy. OpenCV is used only for video I/O, resizing, and for verifying the hand-written functions in the tests.

---

## 2. System Architecture

<p align="center">
  <img src="docs/diagrams/01_system_flowchart.png" alt="End-to-end system flowchart" width="720">
</p>

| Stage | Runs on | Purpose |
|---|---|---|
| Low-resolution archive | Every frame | Continuous 320 px recording with no coverage gaps |
| Stage 1 (`motion.py`) | Every frame, downscaled to 160 px | Cheap detection of fast and slow motion candidates |
| Stage 2 (`pipeline.py`, `cnn_model.py`) | Candidate frames only | Reject false alarms (noise, flicker, swaying vegetation) |
| HD event recorder | Confirmed events only | Full-resolution footage with pre-event and hang time |

<details>
<summary>Mermaid source</summary>

```mermaid
flowchart TD
    A(["Video File / Live Webcam"]) --> B["Read Full-Resolution Frame"]
    B --> W["Low-Res Stream (320 px): low_quality/"]
    B --> BUF["Pre-Event Ring Buffer (last 3 s)"]
    B --> C["Downscale to 160 px + Grayscale"]
    C --> D["Histogram Equalization (optional)"]
    D --> E["Gaussian Blur (5x5)"]
    E --> F1["Fast Difference: abs(curr - prev)"]
    E --> F2["Slow Difference: abs(curr - ref), 40 frames"]
    F1 --> G1["Otsu + Opening + Connected Components"]
    F2 --> G2["Otsu + Opening + Connected Components"]
    G1 --> J1["Adaptive Threshold: median + k*MAD"]
    G2 --> J2["Adaptive Threshold: median + k*MAD"]
    J1 --> K{"Motion candidate?"}
    J2 --> K
    K -->|No| L["Update Quiet Baseline"]
    L -.-> B
    K -->|Yes| N{"Stage-2 mode"}
    N -->|rule-based| O["Area Rule (largest blob >= 30 px)"]
    N -->|--model| M["3-Channel Tensor: fast, slow, Sobel"]
    M --> P["MotionConfirmCNN (p >= 0.75)"]
    O --> Q{"Event confirmed?"}
    P --> Q
    Q -->|No| R["Reject Candidate"]
    R -.-> B
    Q -->|Yes| S["Flush Pre-Event Buffer + Record HD Frames"]
    S --> T["Hold 1.5 s After Last Motion"]
    T --> U["Merged HD Video: high_quality/"]
    U --> V["audit_log.csv + report.json"]
```

</details>

---

## 3. Stage 1: Motion Detection

### 3.1 Image-processing primitives (`basics.py`)

<p align="center">
  <img src="docs/diagrams/02_image_processing.png" alt="Image-processing pipeline" width="100%">
</p>

| Operation | Implementation | Role in the pipeline |
|---|---|---|
| Grayscale | `0.299R + 0.587G + 0.114B` | Single-channel intensity for differencing |
| 2D convolution | Vectorised with `sliding_window_view` + `einsum`; a nested-loop reference version is kept for verification | Basis for blur, Sobel and morphology |
| Gaussian blur | Normalised 5 × 5 Gaussian kernel | Suppresses sensor noise before differencing |
| Sobel gradients | `SOBEL_X`, `SOBEL_Y`, magnitude via `hypot` | Edge channel for the CNN |
| Histogram equalization | CDF-based lookup table | Contrast enhancement for dark footage (`--equalize`) |
| Otsu thresholding | Maximises between-class variance | Per-frame pixel threshold on the difference image |

All functions are validated against their OpenCV equivalents in `tests/test_basics.py`.

### 3.2 Motion detector (`motion.py`)

Each downscaled frame is processed through two parallel branches:

| Branch | Comparison | Detects |
|---|---|---|
| Fast | Current frame vs. previous frame | Normal and fast-moving objects |
| Slow | Current frame vs. frame 40 steps earlier | Slow objects whose frame-to-frame change is below threshold |

For each branch:

1. The absolute difference image is thresholded with Otsu (clamped to `[12, 40]` grey levels).
2. A 3 × 3 morphological opening removes isolated noise pixels.
3. Connected components (BFS flood fill, 8-connectivity) remove blobs smaller than 12 pixels.
4. The **motion score** is the fraction of pixels belonging to the remaining components.

### 3.3 Adaptive threshold

A frame is a candidate when its motion score exceeds a per-camera threshold learned from recent quiet frames:

$$
T = \operatorname{clip}\left(\operatorname{median}(s) + k \cdot 1.4826 \cdot \operatorname{MAD}(s),\ T_{\min},\ T_{\max}\right)
$$

| Parameter | Fast branch | Slow branch |
|---|---:|---:|
| `k` | 4.0 | 4.0 |
| `T_min` | 0.002 | 0.004 |
| `T_max` | 0.05 | 0.08 |
| Warm-up frames | 30 | 30 |
| Sliding window | 300 frames | 300 frames |

- **Median and MAD** are used instead of mean and standard deviation because they are robust to outliers. A single exposure spike (for example, when a webcam starts up) cannot inflate the threshold.
- The window is **updated only on non-motion frames**, so a long event does not raise its own threshold.
- Scenes with natural background motion (leaves, water) produce higher quiet scores, and the threshold rises accordingly.

---

## 4. Stage 2: Event Confirmation

Stage 2 is called only for Stage-1 candidates (about 28 % of frames on the demo video), which keeps the per-frame cost low.

| Mode | Enabled by | Decision |
|---|---|---|
| Rule-based | default | Confirm if the largest connected component is at least 30 pixels |
| CNN | `--model models/motion_cnn.pt` | Confirm if `MotionConfirmCNN` outputs `p(event) ≥ threshold` (stored in the checkpoint, 0.75) |

### 4.1 CNN input features

| Channel | Feature | Construction |
|---|---|---|
| 0 | Fast difference | `clip(abs(curr − prev) / 64, 0, 1)` |
| 1 | Slow difference | `clip(abs(curr − ref) / 64, 0, 1)` |
| 2 | Edge magnitude | Sobel magnitude of the current frame, normalised |

All channels are resized to 96 × 96. Using difference and edge channels instead of raw intensity prevents the model from memorising static backgrounds, which helps it generalise to unseen cameras.

### 4.2 CNN architecture (`cnn_model.py`)

<p align="center">
  <img src="docs/diagrams/04_cnn_architecture.png" alt="MotionConfirmCNN architecture" width="100%">
</p>

The network has **82,321 trainable parameters** and runs in real time on a CPU.

<details>
<summary>Mermaid source</summary>

```mermaid
flowchart LR
    A["Input 3x96x96"] --> B["Conv 3-16, BN, ReLU, MaxPool"]
    B --> C["Conv 16-32, BN, ReLU, MaxPool"]
    C --> D["Conv 32-64, BN, ReLU, MaxPool"]
    D --> E["Conv 64-96, BN, ReLU"]
    E --> F["Global Average Pool"]
    F --> G["Dropout"]
    G --> H["Linear 96-32 + ReLU"]
    H --> I["Dropout"]
    I --> J["Linear 32-1"]
    J --> K["Sigmoid: p(event)"]
```

</details>

---

## 5. Recording Logic

<p align="center">
  <img src="docs/diagrams/06_recording_states.png" alt="Recording state machine" width="640">
</p>

| Parameter | Value | Meaning |
|---|---:|---|
| `pre_event_sec` | 3.0 s | Full-resolution frames kept in RAM and written when an event starts |
| `hang_sec` | 1.5 s | Recording continues this long after the last candidate frame |
| `lowres_width` | 320 px | Width of the continuous archive |
| `detect_width` | 160 px | Width used for Stage-1 processing |
| `segment_sec` | 600 s | Rotation interval for low-resolution files |

When reading from a webcam, the first 10 frames are discarded so that auto-exposure can settle before calibration begins.

---

## 6. Project Structure

<p align="center">
  <img src="docs/diagrams/03_module_tree.png" alt="Module overview" width="100%">
</p>

```text
computer vision/
├── basics.py                 # From-scratch image-processing primitives
├── motion.py                 # Stage-1 detector, morphology, connected components, adaptive threshold
├── pipeline.py               # End-to-end pipeline: detection, confirmation, recording, logging
├── cnn_model.py              # MotionConfirmCNN, feature builder, checkpoint utilities
├── dataset_cdnet.py          # CDnet 2014 labelling and video-wise splits
├── train_cnn.py              # CNN training and evaluation
├── train_cnn_colab.ipynb     # Google Colab training notebook
├── make_demo_video.py        # Synthetic CCTV clip with ground truth
├── requirements.txt
├── CCTV_Motion_Detection_Presentation.pptx
├── docs/
│   └── diagrams/             # Architecture diagrams (PNG)
├── tests/
│   ├── test_basics.py        # Hand-written operations vs. OpenCV
│   └── test_cnn.py           # CNN, labelling and split tests
├── demo/
│   ├── demo.mp4              # Synthetic test clip
│   └── demo_truth.json       # Ground-truth event frames
├── models/
│   ├── motion_cnn.pt         # Trained Stage-2 checkpoint
│   └── motion_cnn_metrics.json
└── out/                      # Generated by pipeline.py
    ├── low_quality/
    ├── high_quality/
    ├── audit_log.csv
    ├── report.json
    └── baseline_full.mp4
```

---

## 7. Installation

Requires Python 3.10 or later.

```bash
pip install -r requirements.txt
```

PyTorch is needed only for the optional CNN stage. The rule-based pipeline runs with NumPy and OpenCV alone.

---

## 8. Usage

### 8.1 Run the tests

```bash
python tests/test_basics.py
python tests/test_cnn.py
```

### 8.2 Synthetic demo

```bash
python make_demo_video.py
python pipeline.py --video demo/demo.mp4 --out out --baseline --truth demo/demo_truth.json
```

With the CNN confirmation stage:

```bash
python pipeline.py --video demo/demo.mp4 --out out --model models/motion_cnn.pt --baseline --truth demo/demo_truth.json
```

### 8.3 Live webcam

```bash
python pipeline.py --camera 0 --out out_cam --model models/motion_cnn.pt
```

A preview window shows bounding boxes and live scores. Press `Q` to stop or `E` to toggle histogram equalization.

### 8.4 Custom video

```bash
python pipeline.py --video path/to/clip.mp4 --out out --show
```

### 8.5 Command-line options

| Option | Description |
|---|---|
| `--video PATH` / `--camera INDEX` | Input source (one is required) |
| `--out DIR` | Output directory (default `out`) |
| `--model PATH` | Enable CNN confirmation with the given checkpoint |
| `--cnn-thr FLOAT` | Override the checkpoint's decision threshold |
| `--equalize` | Histogram equalization for dark footage |
| `--baseline` | Also write a full-resolution continuous file for size comparison |
| `--truth PATH` | Ground-truth JSON for recall evaluation |
| `--show` | Show the preview window (always on for webcam) |
| `--max-sec FLOAT` | Stop automatically after the given number of seconds |

---

## 9. CNN Training on CDnet 2014

<p align="center">
  <img src="docs/diagrams/05_training_workflow.png" alt="CNN training workflow" width="100%">
</p>

### 9.1 Dataset preparation

Frames are labelled from CDnet 2014 ground-truth masks:

| Mask value | Meaning | Label |
|---|---|---|
| 255 | Moving foreground | Event if at least 20 such pixels |
| 0 | Static background | No event |
| 50 | Hard shadow | No event |
| 85 | Outside region of interest | Skipped if the whole frame is outside |
| 1–19 foreground pixels | Ambiguous | Skipped |

Train, validation and test splits are created **per video**, so frames from one video never appear in more than one split. This prevents data leakage.

Six categories representative of static CCTV cameras were used: `baseline`, `dynamicBackground`, `shadow`, `nightVideos`, `badWeather`, `intermittentObjectMotion`.

```bash
python dataset_cdnet.py --cdnet /content/cdnet2014 --out /content/data_splits \
  --categories baseline dynamicBackground shadow nightVideos badWeather intermittentObjectMotion \
  --stride 4 --min-fg-pixels 20
```

### 9.2 Training

```bash
python train_cnn.py --splits /content/data_splits --epochs 15 --batch-size 128 \
  --lr 1e-3 --weight-decay 1e-3 --dropout 0.4 --workers 2 --out /content/models/motion_cnn.pt
```

| Setting | Value |
|---|---|
| Optimizer | AdamW (lr 1e-3, weight decay 1e-3) |
| Scheduler | Cosine annealing |
| Loss | BCE with logits, class-balanced `pos_weight`, label smoothing 0.05 |
| Model selection | Best epoch by 0.5 · F1 + 0.5 · balanced accuracy on validation |
| Decision threshold | Tuned on validation, then applied once to the held-out test videos |
| Hardware | Google Colab, NVIDIA Tesla T4 |

For a quick check without downloading CDnet:

```bash
python train_cnn.py --synthetic --epochs 6 --out models/motion_cnn.pt
```

---

## 10. Outputs

| Path | Content |
|---|---|
| `out/low_quality/cam1_000.mp4` | Continuous 320 px recording |
| `out/high_quality/cam1_high_quality.mp4` | All confirmed events merged into one full-resolution video |
| `out/audit_log.csv` | One row per segment: decision, reason, frame range, timestamps, peak scores |
| `out/report.json` | Frame counts, event counts, Stage-2 call rate, processing FPS, storage sizes and recall |
| `out/baseline_full.mp4` | Full-resolution continuous recording (only with `--baseline`) |

---

## 11. Results

Measured on the synthetic demo clip (`demo/demo.mp4`: 1,200 frames, 640 × 480 at 20 FPS, one fast and one slow event, plus a swaying tree as background distraction).

| Metric | Rule-based Stage 2 | CNN Stage 2 |
|---|---:|---:|
| Events detected | 2 / 2 | 2 / 2 |
| Event-frame recall | 100 % | 100 % |
| Frames passed to Stage 2 | 27.9 % | 27.9 % |
| Frames stored in HD | 43.3 % | 42.9 % |
| Total storage (low-res + HD) | 1.88 MB | 1.86 MB |
| Full-resolution baseline | 3.20 MB | 3.20 MB |
| **Storage saved** | **41.3 %** | **41.9 %** |

The demo clip is intentionally event-dense (about 23 % of frames contain an event). On real CCTV footage, where scenes are idle most of the time, the share of HD frames, and therefore storage use, is expected to be considerably lower. These figures come from synthetic data and should not be read as real-world performance.

---

## 12. Limitations and Future Work

**Limitations**

- Slow-branch differencing can leave a short "ghost" region after an object leaves the scene.
- Sudden global illumination changes can produce false candidates.
- Very small or distant objects may fall below the area and connected-component limits.
- The CNN must be trained before CNN-based confirmation can be used.
- Storage savings depend on scene activity, resolution, codec and frame rate.

**Future work**

- Evaluate on long real-world CCTV recordings and report precision, recall and storage under controlled conditions.
- Compare against background-subtraction (MOG2) and optical-flow baselines.
- Improve handling of global illumination changes.
- Support multiple cameras and hardware-accelerated encoding.
