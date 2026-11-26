# 🚨Suspicious Activity Detector

> A real-time deep learning system that classifies 21 human activities from video, automatically flagging suspicious or criminal behaviour.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-orange?logo=tensorflow)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-red?logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-ff4b4b?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)


---

## 🔍 Overview

**Supicious Activity Detector** combines a **PyTorch MobileNetV2** feature extractor with four interchangeable **TensorFlow/Keras** temporal classifiers to detect and classify activities in video footage in real time.

- Upload a video clip → get an instant prediction with confidence score
- Use your **live webcam** → continuous frame-by-frame detection
- **Audio alerts** scale with confidence: low beep → double beep → alarm siren
- Switch between four model architectures on the fly from the sidebar

---

> 🎓 Developed by Computer Engineering Students — MIT Academy of Engineering, Pune

| # | Name |
|---|------|
| 1 | Chetanraje Gund |
| 2 | Abhinav Badhe |
| 3 | Omakar Waghmare |
| 4 | Virendra Pandule |

---

## 🖥️ Demo & Screenshots

### Main Interface — Video Upload Tab
The upload tab lets you drop any `.mp4 / .avi / .mov / .mkv` file and see a full breakdown of predictions:

![Upload Tab](assets/screenshots/output.png)

### Suspicious Activity Alert
When a criminal/suspicious activity is detected the card pulses red and an audio siren fires:

![Alert Card](assets/screenshots/output2.png)

---

## 🏗️ System Architecture

```
Video File / Webcam Feed
        │
        ▼
OpenCV Frame Sampler
  └─ Samples 16 evenly-spaced frames (224×224)
        │
        ▼
PyTorch MobileNetV2  (ImageNet pretrained, GPU-accelerated)
  └─ Produces a (16 × 1280) feature sequence per clip
        │
        ▼
┌────────────────────────────────────────────────┐
│           Keras Temporal Classifier            │
│                                                │
│  ① Hybrid LSTM    (final_model.keras)          │
│  ② TimeDistributed CNN  (td_cnn_best.keras)    │
│  ③ Keras GRU      (gru_best.keras)             │
│  ④ Conv3D         (conv3d_best.keras)          │
└────────────────────────────────────────────────┘
        │
        ▼
21-class Softmax
  └─ Prediction + Confidence → Alert / Normal
```

### Pipeline Details

| Stage | Tool / Library | Detail |
|-------|---------------|--------|
| Frame sampling | OpenCV | 16 frames, evenly spaced, every Nth raw frame |
| Feature extraction | PyTorch MobileNetV2 | ImageNet weights, `classifier` replaced with `Identity`, outputs 1280-d vector per frame |
| Temporal modelling | TensorFlow / Keras | One of four architectures (see below) |
| UI | Streamlit | Dark-theme dashboard, Plotly charts, Web Audio API alerts |

---

## 🏷️ Activity Classes

| Type | Classes |
|------|---------|
| 🚨 **Suspicious / Criminal** (13) | Abuse, Arrest, Arson, Assault, Burglary, Explosion, Fighting, Road Accidents, Robbery, Shooting, Shoplifting, Stealing, Vandalism |
| ✅ **Normal Human Activity** (8) | Normal, Walking, Walking while Using Phone, Walking while Reading Book, Standing Still, Sitting, Meet & Split, Clapping |

---

## 🤖 Models

Four independent Keras models all share the same `(16, 1280)` input — you can swap them without touching the feature extractor.

| Model | File | Architecture | Best For |
|-------|------|-------------|----------|
| **Hybrid LSTM** | `final_model.keras` | Bidirectional LSTM + Attention | Highest accuracy, complex scenes |
| **TimeDistributed CNN** | `td_cnn_best.keras` | Temporal Conv1D over feature sequence | Fast, lightweight inference |
| **Keras GRU** | `gru_best.keras` | Bidirectional stacked GRU | Efficient with strong temporal context |
| **Conv3D** | `conv3d_best.keras` | 3-D convolutions over feature volume | Spatial + temporal pattern capture |

All models trained with:
- Class-balanced weights (clipped 0.3–5.0)
- `EarlyStopping` (patience 15, monitors `val_accuracy`)
- `ReduceLROnPlateau` (factor 0.5, patience 6)
- `ModelCheckpoint` (saves best `val_accuracy`)

---

## 📁 Project Structure

```
suspicious-activity-detection/
│
├── app/
│   └── app.py                         # Streamlit web application (run this)
│
├── models/
│   ├── final_model.keras              # Hybrid Bidirectional LSTM
│   ├── td_cnn_best.keras              # TimeDistributed CNN
│   ├── gru_best.keras                 # Keras GRU
│   └── conv3d_best.keras              # Conv3D
│
├── notebooks/
│   ├── 1_anomaly_action_recognition_gpu.ipynb   # Feature extraction pipeline (run first)
│   ├── 2_TimeDistributed_CNN_model.ipynb        # Train TD-CNN model
│   ├── 3_Keras_GRU_model.ipynb                  # Train GRU model
│   └── 4_Conv3D_model.ipynb                     # Train Conv3D model
│
├── assets/
│   └── screenshots/                   # UI screenshots for README
│
├── docs/
│   └── Dataset_Description.txt        # Dataset details and structure
│
├── requirements.txt                   # All Python dependencies
├── .gitignore
└── README.md
```

---

## 📦 Dataset

**Human Activity & Suspicious Behavior Video Dataset**

| Property | Value |
|----------|-------|
| Source | [Kaggle — daudshah/video-dataset](https://www.kaggle.com/datasets/daudshah/video-dataset) |
| Total Size | ~6 GB |
| Total Videos | 1,334 |
| Format | `.mp4` |

### Split

| Split | Videos |
|-------|--------|
| `train/` | 940 |
| `test/` | 200 |
| `valid/` | 194 |

### Folder structure expected by Notebook 1

```
Dataset/
  ├── train/
  │   ├── Abuse001_x264.mp4
  │   └── ...
  ├── test/
  │   └── ...
  ├── valid/
  │   └── ...
  ├── label.txt
  ├── train.txt
  ├── test.txt
  └── valid.txt
```

Place the `Dataset/` folder in the **project root** (next to `app/`, `models/`, etc.). The text files are auto-generated by Notebook 1 if they don't exist.

---

## ⚡ Quick Start

### 1 — Clone the repo

```bash
git clone https://github.com/your-username/suspicious-activity-detection.git
cd suspicious-activity-detection
```

### 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> For GPU support see the [GPU Setup](#-gpu-setup) section.

### 4 — Download model files

The four `.keras` model files are stored in the `models/` folder.  
If they are not bundled in the release you downloaded, get them from the [Releases](https://github.com/your-username/suspicious-activity-detection/releases) page and place them in `models/`.

### 5 — Run the app

```bash
streamlit run app/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🧪 How to Run Training

If you want to retrain the models from scratch:

### Step 1 — Feature Extraction (mandatory, run once)

Open and run all cells in:

```
notebooks/1_anomaly_action_recognition_gpu.ipynb
```

This reads the `Dataset/` folder, extracts MobileNetV2 features for every video, and saves:

```
X_train.npy   y_train.npy
X_val.npy     y_val.npy
X_test.npy    y_test.npy
```

Place the generated `.npy` files in the **project root** (or update the `np.load(...)` paths inside notebooks 2–4 if you prefer a different location).

### Step 2 — Train a model (pick any)

| Notebook | Model trained |
|----------|--------------|
| `2_TimeDistributed_CNN_model.ipynb` | `td_cnn_best.keras` |
| `3_Keras_GRU_model.ipynb` | `gru_best.keras` |
| `4_Conv3D_model.ipynb` | `conv3d_best.keras` |

Run all cells in the chosen notebook. The best checkpoint is saved automatically to the project root; move it to `models/` when done.

> The `final_model.keras` (Hybrid LSTM) was trained separately with the same feature arrays and callbacks pattern.

---

## 🚀 How to Run the App

```bash
# From the project root
streamlit run app/app.py
```

### App Tabs

| Tab | Function |
|-----|----------|
| 📁 **Video Upload** | Upload `.mp4 / .avi / .mov / .mkv` and get a full prediction breakdown |
| 📷 **Live Webcam** | Continuous real-time detection from your camera |
| 📜 **History & Stats** | Session statistics, pie chart, confidence timeline, prediction log |
| ℹ️ **About** | Architecture diagram and model details |

### Sidebar Controls

- **Model Selection** — switch between the four architectures at any time
- **Alert Confidence Threshold** — predictions below this value show a "low confidence" warning
- **Frame Sampling Rate** — lower = more frames sampled, slower but more accurate
- **Clear History** — resets the session log

---

## 📋 Requirements

| Library | Version | Purpose |
|---------|---------|---------|
| `streamlit` | ≥ 1.32 | Web application UI |
| `tensorflow` | ≥ 2.13 | Keras model inference & training |
| `torch` | ≥ 2.1 | MobileNetV2 feature extraction |
| `torchvision` | ≥ 0.16 | Pretrained MobileNetV2 weights |
| `opencv-python` | ≥ 4.8 | Video decoding and frame processing |
| `numpy` | ≥ 1.24 | Array operations |
| `scikit-learn` | ≥ 1.3 | Class weights, evaluation metrics |
| `matplotlib` | ≥ 3.7 | Training plots in notebooks |
| `seaborn` | ≥ 0.12 | Confusion matrix visualisation |
| `plotly` | ≥ 5.18 | Interactive charts in Streamlit |
| `pandas` | ≥ 2.0 | Data handling in notebooks |
| `Pillow` | ≥ 10.0 | Image transforms (torchvision) |

Install all at once:

```bash
pip install -r requirements.txt
```

---

## 🎮 GPU Setup

### PyTorch — CUDA 12.1 (RTX 30/40 series)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Verify:

```python
import torch
print(torch.cuda.is_available())        # True
print(torch.cuda.get_device_name(0))    # e.g. "NVIDIA GeForce RTX 3050"
```

### TensorFlow — GPU on Linux / WSL2

```bash
pip install tensorflow[and-cuda]        # TF 2.13+, Linux only
```

### TensorFlow — GPU on native Windows

```bash
pip install tensorflow-directml-plugin  # DirectML plugin for Windows GPU
```

> If both PyTorch and TensorFlow detect the GPU, MobileNetV2 extraction runs ~10–30× faster and LSTM/GRU training is significantly accelerated.

---

## 📊 Results

Models evaluated on the held-out **test set** (200 videos, 21 classes):

# The Best Model is Keras GRU 
It gives approximately **98 % Accuracy**.

---

## 🙏 Acknowledgements

- **Dataset:** [Human Activity & Suspicious Behavior Video Dataset](https://www.kaggle.com/datasets/daudshah/video-dataset) by Daud Shah on Kaggle
- **Feature Extractor:** [MobileNetV2](https://arxiv.org/abs/1801.04381) — pretrained on ImageNet via `torchvision`
- **UI Framework:** [Streamlit](https://streamlit.io)

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Made with ❤️ | MIT AOE Students, Pune
</p>
