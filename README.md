<div align="center">

# 🤟 ASL Sign Language Recognition System

**Real-Time American Sign Language Alphabet, Word Builder & 44-Phrase Recognition with Edge Arduino Deployment**

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Hands_0.10%2B-0097A7?style=for-the-badge&logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Arduino](https://img.shields.io/badge/Arduino-Nano_33_BLE_Sense-00979D?style=for-the-badge&logo=arduino&logoColor=white)](https://www.arduino.cc/)

[![Alphabet SVM](https://img.shields.io/badge/Alphabet_SVM-99%25_Accuracy-2EA44F?style=flat-square)](#model-performance--benchmarks)
[![Phrase SVM](https://img.shields.io/badge/Phrase_SVM-99.61%25_Accuracy-2EA44F?style=flat-square)](#model-performance--benchmarks)
[![Edge RF](https://img.shields.io/badge/Arduino_Random_Forest-79%25_Accuracy-blue?style=flat-square)](#model-performance--benchmarks)
[![Classes](https://img.shields.io/badge/Classes-26_Letters_%2B_44_Phrases-purple?style=flat-square)](#supported-asl-vocabulary)

[Overview](#overview) • [System Architecture](#system-architecture) • [Visual Benchmarks](#visual-benchmarks) • [Live Applications](#live-applications--controls) • [Arduino Edge Bridge](#arduino-edge-deployment) • [Quick Start](#quick-start)

</div>

---

## Overview

**ASL Sign Language Recognition System** is an end-to-end computer vision and machine learning suite that translates American Sign Language gestures from live webcam video into text in real time. Built on **MediaPipe 21-point 3D hand landmark extraction** and **scikit-learn** classifiers, the project provides three desktop vision applications plus a **C++ embedded export pipeline** for microcontroller inference on an **Arduino Nano 33 BLE Sense**.

| Capability | Pipeline | Input Features | Model | Verified Test Accuracy |
| :--- | :--- | :--- | :--- | :---: |
| **A–Z Alphabet Recognition** | Single-hand (`max_num_hands=1`) | 63 (`21 × [x, y, z]`) | `SVC(kernel='rbf', C=10)` + `StandardScaler` | **99.0%** *(21,833 samples)* |
| **44-Phrase Recognition** | Dual-hand (`max_num_hands=2`) | 126 (`42 × [x, y, z]`, zero-padded if 1 hand) | `SVC(kernel='rbf', C=10)` + `StandardScaler` | **99.61%** *(8,013 samples)* |
| **Embedded Edge Classifier** | Single-hand (`max_num_hands=1`) | 63 (`21 × [x, y, z]`) | `RandomForestClassifier(7 trees, depth 9)` → C++ | **79.0%** *(21,833 samples)* |

---

## System Architecture

```mermaid
flowchart LR
    A["Webcam / Dataset Images"] --> B["MediaPipe Hands"]
    B -->|"1 Hand (21 pts × 3)"| C["63-D Feature Vector"]
    B -->|"2 Hands (42 pts × 3)"| D["126-D Feature Vector"]

    C --> E["StandardScaler"]
    D --> F["StandardScaler"]

    E --> G["RBF SVM (asl_model_svm.pkl)"]
    F --> H["RBF SVM (asl_phrase_model.pkl)"]
    C --> I["Random Forest (asl_model.pkl)"]

    G --> J["app_realtime_svm.py\nLive Letter + Top-3 Overlay"]
    G --> K["app_word_builder_svm.py\nWord Builder + Autocorrect"]
    H --> L["app_phrase_recognition.py\n44-Phrase HUD + Confidence Bars"]
    I -->|"micromlgen"| M["asl_model.h (C++ Header)"]
    M --> N["Arduino Nano 33 BLE Sense\napp_webcam_arduino.py"]
```

### Key Engineering Highlights
- **Coordinate Landmark Abstraction**: Instead of raw pixel classification (which is brittle to lighting and background changes), MediaPipe extracts 3D hand landmarks `(x, y, z)`, enabling fast CPU inference with lightweight models.
- **Temporal Smoothing & Debouncing**: Live inference scripts apply multi-frame majority voting (`SMOOTHING_FRAMES = 3` for letters, `5` for phrases), while the Word Builder enforces a **15-frame hold window** and **20-frame cooldown** to prevent duplicate captures.
- **Built-in Levenshtein Autocorrect**: `app_word_builder_svm.py` compares spelled letter sequences against a curated vocabulary using edit distance (`<= 2` edits) to suggest corrections on the fly.
- **Microcontroller Portability**: `3_convert_arduino.py` compiles the constrained Random Forest (`7` estimators, `max_depth=9`) via `micromlgen` into a standalone C++ header (`asl_model.h`) for `Eloquent::ML::Port::RandomForest`.

---

## Visual Benchmarks

### Confusion Matrices

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Alphabet RBF SVM — 99% Test Accuracy (26 Classes)</strong><br/>
      <img src="output/confusion_matrix_svm.png" alt="Alphabet SVM Confusion Matrix" width="100%"/>
    </td>
    <td align="center" width="50%">
      <strong>44-Phrase RBF SVM — 99.61% Test Accuracy (44 Classes)</strong><br/>
      <img src="output/phrase_confusion_matrix.png" alt="Phrase SVM Confusion Matrix" width="100%"/>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <strong>Edge Random Forest — 79% Test Accuracy (Arduino-Sized: 7 Trees, Depth 9)</strong><br/>
      <img src="output/confusion_matrix.png" alt="Random Forest Confusion Matrix" width="60%"/>
    </td>
  </tr>
</table>

### Model Performance & Artifacts

| Model | Script | Classes | Test Samples | Accuracy | Macro Avg F1 | Saved Artifacts |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Alphabet RBF SVM** | `2_train_model_svm.py` | 26 (`A–Z`) | 21,833 | **99.0%** | **0.99** | `output/asl_model_svm.pkl`, `output/asl_scaler_svm.pkl` |
| **Phrase RBF SVM** | `train_phrase_model.py` | 44 phrases | 8,013 | **99.61%** | **1.00** | `output/asl_phrase_model.pkl`, `output/asl_phrase_scaler.pkl` |
| **Edge Random Forest** | `2_train_model.py` | 26 (`A–Z`) | 21,833 | **79.0%** | **0.79** | `output/asl_model.pkl` → `output/asl_model.h` |

> Detailed per-class precision, recall, and F1 breakdowns are stored in [`output/classification_report_svm.txt`](output/classification_report_svm.txt), [`output/phrase_classification_report.txt`](output/phrase_classification_report.txt), and [`output/classification_report.txt`](output/classification_report.txt).

---

## Supported ASL Vocabulary

- **Alphabet (26 Static Signs)**: `A` through `Z` (dynamic/non-letter classes `del`, `nothing`, `space` are filtered during feature extraction).

<details>
<summary><strong>View all 44 Supported ASL Phrases (from <code>phrase_classification_report.txt</code>)</strong></summary>

| | | | |
| :--- | :--- | :--- | :--- |
| `again` | `agree` | `answer` | `attendance` |
| `book` | `break` | `careful` | `change` |
| `chat` | `congratulations` | `email` | `file` |
| `good morning` | `happy birthday` | `home` | `how are you` |
| `hungry` | `i need help` | `join` | `keepsmile` |
| `meet` | `mistake` | `open` | `opinion` |
| `pass` | `please` | `practice` | `pressure` |
| `problem` | `questions` | `remember` | `seat` |
| `shift` | `sick` | `stop` | `sun` |
| `team` | `thirsty` | `this` | `together` |
| `understand` | `wait` | `where` | `write` |

</details>

---

## Live Applications & Controls

### 1. Real-Time Alphabet Recognition (`app_realtime_svm.py`)
Live webcam overlay showing the detected hand bounding box, 21 MediaPipe landmarks, FPS counter, smoothed letter prediction, confidence score, and Top-3 class probabilities.
- `Space` — Pause / Resume video stream
- `Q` or `Esc` — Quit

### 2. Interactive Word Builder (`app_word_builder_svm.py`)
Spells full words letter-by-letter using a **15-frame hold timer** (with `confidence > 0.6`) and a **20-frame cooldown**, plus live **Levenshtein autocorrect** against common words.
- **Hold sign (~15 frames)** — Auto-capture letter
- `Space` — Manually append current predicted letter
- `Backspace` / `Delete` — Remove last letter
- `Enter` — Finalize word and print autocorrect suggestion
- `Q` or `Esc` — Quit

### 3. Real-Time 44-Phrase Recognition (`app_phrase_recognition.py`)
Tracks up to **2 hands simultaneously** (`126` features, zero-padded to `63 + 63` when one hand is visible) and renders a semi-transparent HUD with confidence bars for the Top-3 phrases.
- `Space` — Pause / Resume
- `Q` or `Esc` — Quit

---

## Arduino Edge Deployment

```mermaid
sequenceDiagram
    participant Cam as PC Webcam
    participant Py as "app_webcam_arduino.py (MediaPipe)"
    participant Ard as "Arduino Nano 33 BLE Sense (asl_model.h)"

    Cam->>Py: Capture RGB frame
    Py->>Py: Extract 63 hand landmarks
    Note over Py,Ard: User presses SPACE
    Py->>Ard: "LANDMARKS:x0,y0,z0,...,z20\n" (115200 baud)
    Ard->>Ard: classifier.predict(features)
    Ard-->>Py: "PREDICTION: <A-Z>"
    Py-->>Cam: Display predicted sign on frame
```

### Hardware & Firmware Files
- [`3_convert_arduino.py`](3_convert_arduino.py) — Converts `output/asl_model.pkl` into `output/asl_model.h` (`Eloquent::ML::Port::RandomForest`) using `micromlgen`.
- [`arduino_camera_bridge/arduino_camera_bridge.ino`](arduino_camera_bridge/arduino_camera_bridge.ino) — Sketch for **Arduino Nano 33 BLE Sense** + **OV7675/OV7670** camera module (`115200` baud serial bridge).
- [`output/asl_recognition_arduino1/asl_recognition_arduino1.ino`](output/asl_recognition_arduino1/asl_recognition_arduino1.ino) — Standalone serial landmark inference sketch.
- [`app_webcam_arduino.py`](app_webcam_arduino.py) — PC webcam + MediaPipe bridge sending landmarks to Arduino (default `SERIAL_PORT = 'COM11'`; press `Space` to classify, `Q` to quit).
- [`output/test_arduino_serial.py`](output/test_arduino_serial.py) — Serial benchmark harness sampling rows from `output/asl_features.csv` (default `COM3`).

---

## Quick Start

### 1. Clone & Set Up Environment
```bash
git clone https://github.com/Aakash-Kumar-Kundan/ASL-Sign-Language-Recognition.git
cd ASL-Sign-Language-Recognition

python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Pre-Trained Real-Time Apps Immediately
Pre-trained `.pkl` models and scalers are included in `output/`, so you can launch the webcam apps right away:
```bash
# Real-time A-Z letter recognition
python app_realtime_svm.py

# Interactive word builder with autocorrect
python app_word_builder_svm.py

# Real-time 44-phrase recognition (1 or 2 hands)
python app_phrase_recognition.py
```

### 3. Re-Train Models from Datasets *(Optional)*
> Note: Update `DATASET_PATH` in `1_extract_features.py` or place phrase folders under `dataset/asl_phrases_personal/` before running extraction.

```bash
# Alphabet pipeline
python 1_extract_features.py       # -> output/asl_features.csv
python 2_train_model_svm.py        # -> output/asl_model_svm.pkl + confusion_matrix_svm.png
python 2_train_model.py            # -> output/asl_model.pkl (Arduino-compatible RF)
python 3_convert_arduino.py        # -> output/asl_model.h (requires: pip install micromlgen)

# Phrase pipeline
python extract_phrase_features.py  # -> output/asl_phrase_features.csv
python train_phrase_model.py       # -> output/asl_phrase_model.pkl + phrase_confusion_matrix.png
```

---

## Project Structure

```text
ASL-Sign-Language-Recognition/
├── 1_extract_features.py                 # MediaPipe 63-D landmark extraction for A-Z images
├── 2_train_model.py                      # Arduino-sized Random Forest trainer (7 trees, depth 9)
├── 2_train_model_svm.py                  # RBF SVM trainer + StandardScaler + confusion matrix
├── 3_convert_arduino.py                  # micromlgen exporter (Random Forest -> C++ header)
├── extract_phrase_features.py            # Dual-hand 126-D landmark extraction for phrases
├── train_phrase_model.py                 # 44-phrase RBF SVM trainer + evaluation plots
├── app_realtime_svm.py                   # Live webcam A-Z letter recognition UI
├── app_word_builder_svm.py               # Live word speller with hold timer & autocorrect
├── app_phrase_recognition.py             # Live 2-hand 44-phrase recognition HUD
├── app_webcam_arduino.py                 # PC webcam + MediaPipe -> Arduino serial predictor
├── requirements.txt                      # Core Python dependencies
├── .gitattributes                        # GitHub Linguist generated/vendored rules
├── .gitignore                            # Excludes large datasets & feature CSVs
│
├── arduino_camera_bridge/                # Arduino Nano 33 BLE Sense + OV7675 bridge
│   ├── arduino_camera_bridge.ino
│   └── asl_model.h
│
└── output/                               # Trained models, scalers, reports & plots
    ├── asl_model_svm.pkl                 # Alphabet RBF SVM model
    ├── asl_scaler_svm.pkl                # Alphabet feature scaler
    ├── asl_phrase_model.pkl              # 44-Phrase RBF SVM model
    ├── asl_phrase_scaler.pkl             # Phrase feature scaler
    ├── asl_model.pkl                     # Alphabet Random Forest model
    ├── asl_model.h                       # Exported C++ Random Forest header
    ├── classification_report_svm.txt     # Alphabet SVM metrics (99%)
    ├── phrase_classification_report.txt  # Phrase SVM metrics (99.61%)
    ├── classification_report.txt         # Alphabet RF metrics (79%)
    ├── confusion_matrix_svm.png          # Alphabet SVM confusion matrix
    ├── phrase_confusion_matrix.png       # Phrase SVM confusion matrix
    ├── confusion_matrix.png              # Alphabet RF confusion matrix
    ├── test_arduino_serial.py            # Serial inference verification script
    └── asl_recognition_arduino1/         # Standalone Arduino sketch & header
        ├── asl_recognition_arduino1.ino
        └── asl_model.h
```

---

<div align="center">

Maintained by **[Aakash Kumar Kundan](https://github.com/Aakash-Kumar-Kundan)**

</div>
