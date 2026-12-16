# Wildfire Smoke Detection in UAV Imagery Using Spatial and Statistical Texture Analysis

A machine learning pipeline for detecting wildfire smoke in Unmanned Aerial Vehicle (UAV) RGB imagery while reducing false positives caused by visually similar environmental confusers such as snow, water bodies, fog, and dense forest canopies. The approach extracts a **6-dimensional hybrid feature vector** combining **Sobel spatial edge descriptors** and **Gray-Level Co-occurrence Matrix (GLCM) statistical texture features** over sliding window patches, and evaluates **Random Forest** and **RBF-kernel Support Vector Machine (SVM)** classifiers alongside error analysis heatmaps and contour visualizations.

## Overview & Motivation

Color-only smoke detection in aerial imagery frequently triggers false alarms on bright or reflective surfaces (such as snow and water) and suffers from ambiguous boundaries. Because smoke plumes exhibit amorphous, irregular geometries with distinct edge and texture distributions compared to uniform backgrounds or structured foliage, this project combines structural edge statistics and multi-angle co-occurrence texture features to separate true smoke from challenging environmental mimics.

## Dataset & Class Structure

The pipeline reorganizes UAV wildfire imagery from two Roboflow Universe sources into a 3-class patch-level classification setup:

- **Class 0 (Fire/Smoke):** UAV images containing visible fire or smoke patterns
- **Class 1 (Background/Forest):** Normal forest regions without fire-related activity
- **Class 2 (Confuser):** Visually misleading patterns including snow, water bodies, and fog

Stratified splitting is applied at **74% training**, **16% validation**, and **10% test**.

### Sample Dataset Images

| Sample 1 | Sample 2 | Sample 3 | Sample 4 |
| :---: | :---: | :---: | :---: |
| ![Sample 1](images/resim1.jpg) | ![Sample 2](images/resim2.jpg) | ![Sample 3](images/resim3.jpg) | ![Sample 4](images/resim4.jpg) |

| Sample 5 | Sample 6 | Sample 7 | Sample 8 |
| :---: | :---: | :---: | :---: |
| ![Sample 5](images/resim5.jpg) | ![Sample 6](images/resim6.jpg) | ![Sample 7](images/resim7.jpg) | ![Sample 8](images/resim8.jpg) |

## Methodology & Feature Engineering

1. **Sliding Window Patching:** Candidate regions are scanned using a **$128 \times 128$ pixel** window with a **12-pixel stride**.
2. **Spatial Edge Features (Sobel Operator):** $3 \times 3$ horizontal ($G_x$) and vertical ($G_y$) Sobel kernels are applied to grayscale patches to extract:
   - **Global Edge Density**
   - **Edge Standard Deviation**
3. **Statistical Texture Features (GLCM):** Co-occurrence matrices across $0^\circ$, $45^\circ$, $90^\circ$, and $135^\circ$ orientations provide four descriptors:
   - **Contrast**
   - **Homogeneity**
   - **Correlation**
   - **Energy**
4. **6D Feature Vector & Classification:**
   - **Random Forest:** Trained with `n_estimators=100`.
   - **Support Vector Machine (SVM):** Non-linear **RBF kernel** tuned via cross-validated grid search with `C=10` and `gamma=0.01`.
5. **Post-Analysis:** Generates **error analysis heatmaps** and **contour drawings** on detected smoke regions.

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

- **Peak Throughput:** **193.66 FPS** (**5.16 ms** inference latency) on uniform/optimized backgrounds
- **Complex & Active Scenes:** Sliding window 6D feature computation lowers throughput to **0.28 FPS** in complex snow scenes and **0.08 FPS** during active wildfire scenarios
- **Optimization Note:** Pre-filtering with a Region of Interest (ROI) step or frame resizing is recommended before full sliding-window execution in dense scenes

