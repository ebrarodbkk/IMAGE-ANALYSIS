# Wildfire Smoke Detection in UAV Imagery Using Spatial and Statistical Texture Analysis

A machine learning pipeline for detecting wildfire smoke in Unmanned Aerial Vehicle (UAV) RGB imagery while reducing false positives caused by visually similar environmental confusers such as snow, water bodies, fog, and dense forest canopies. The approach extracts a **6-dimensional hybrid feature vector** combining **Sobel spatial edge descriptors** and **Gray-Level Co-occurrence Matrix (GLCM) statistical texture features** over sliding window patches, and evaluates **Random Forest** and **RBF-kernel Support Vector Machine (SVM)** classifiers alongside error analysis heatmaps and contour visualizations.

## Overview & Motivation

Color-only smoke detection in aerial imagery frequently triggers false alarms on bright or reflective surfaces (such as snow and water) and suffers from ambiguous boundaries[cite: 1]. Because smoke plumes exhibit amorphous, irregular geometries with distinct edge and texture distributions compared to uniform backgrounds or structured foliage, this project combines structural edge statistics and multi-angle co-occurrence texture features to separate true smoke from challenging environmental mimics[cite: 1].

## Dataset & Class Structure

The pipeline reorganizes UAV wildfire imagery from two Roboflow Universe sources into a 3-class patch-level classification setup[cite: 1]:

- **Class 0 (Fire/Smoke):** UAV images containing visible fire or smoke patterns[cite: 1].
- **Class 1 (Background/Forest):** Normal forest regions without fire-related activity[cite: 1].
- **Class 2 (Confuser):** Visually misleading patterns including snow, water bodies, and fog[cite: 1].

Stratified splitting is applied at **74% training**, **16% validation**, and **10% test**[cite: 1].

## Methodology & Feature Engineering

1. **Sliding Window Patching:** Candidate regions are scanned using a **$128 \times 128$ pixel** window with a **12-pixel stride**[cite: 1].
2. **Spatial Edge Features (Sobel Operator):** $3 \times 3$ horizontal ($G_x$) and vertical ($G_y$) Sobel kernels are applied to grayscale patches to extract:
   - **Global Edge Density**[cite: 1]
   - **Edge Standard Deviation**[cite: 1]
3. **Statistical Texture Features (GLCM):** Co-occurrence matrices across $0^\circ$, $45^\circ$, $90^\circ$, and $135^\circ$ orientations provide four descriptors:
   - **Contrast**[cite: 1]
   - **Homogeneity**[cite: 1]
   - **Correlation**[cite: 1]
   - **Energy**[cite: 1]
4. **6D Feature Vector & Classification:**
   - **Random Forest:** Trained with `n_estimators=100`[cite: 1].
   - **Support Vector Machine (SVM):** Non-linear **RBF kernel** tuned via cross-validated grid search with `C=10` and `gamma=0.01`[cite: 1].
5. **Post-Analysis:** Generates **error analysis heatmaps** and **contour drawings** on detected smoke regions[cite: 1].

## Experimental Results

### Overall Accuracy & Runtime

| Model | Key Configuration | Overall Accuracy | Notes |
| :--- | :--- | :---: | :--- |
| **Random Forest** | `n_estimators=100` (6D features) | **91%** | Stronger false-positive reduction and Class 2 performance |
| **SVM (RBF)** | `C=10`, `gamma=0.01` (6D features) | **84%** | Drops sharply on Class 2 confusers (Recall: `0.32`, F1: `0.41`) |

### Per-Class Performance

#### Random Forest

| Class | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **Class 0 (Fire/Smoke)** | 0.94 | 0.97 | 0.96 |
| **Class 1 (Background/Forest)** | 0.87 | 0.92 | 0.89 |
| **Class 2 (Confuser)** | 0.82 | 0.61 | 0.70 |

#### Support Vector Machine (RBF)

| Class | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **Class 0 (Fire/Smoke)** | 0.92 | 0.96 | 0.94 |
| **Class 1 (Background/Forest)** | 0.76 | 0.84 | 0.80 |
| **Class 2 (Confuser)** | 0.57 | 0.32 | 0.41 |

### Throughput & Latency

- **Peak Throughput:** **193.66 FPS** (**5.16 ms** inference latency) on uniform/optimized backgrounds[cite: 1].
- **Complex & Active Scenes:** Sliding window 6D feature computation lowers throughput to **0.28 FPS** in complex snow scenes and **0.08 FPS** during active wildfire scenarios[cite: 1]. Pre-filtering with a Region of Interest (ROI) step or frame resizing is recommended before full sliding-window execution in dense scenes[cite: 1].

## Repository Usage

```bash
git clone [https://github.com/ebrarodbkk/IMAGE-ANALYSIS.git](https://github.com/ebrarodbkk/IMAGE-ANALYSIS.git)
cd IMAGE-ANALYSIS
