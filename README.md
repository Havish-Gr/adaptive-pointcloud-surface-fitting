# Adaptive Neighborhood Selection for Local Surface Fitting in Point Clouds

A two-phase Python and **Open3D** pipeline for point-cloud denoising, triangle-mesh repair, and **Hybrid PCA** surface normal estimation on 3D-scanned geometric models. Developed as the **MATH F266 Study Project** at **BITS Pilani, Hyderabad Campus** (May 2026) under the supervision of Prof. Kurra Suresh.

## Overview

Local surface fitting depends heavily on the neighborhood chosen around each query point. Noise, outliers, and fixed global neighborhood parameters degrade fitted planes and derived quantities such as surface normals. This project evaluates standard preprocessing and fixed hybrid neighborhoods as the foundation for adaptive, per-point neighborhood selection.

### Phase I — Noise Detection & Mesh Cleaning
- **Radius Outlier Removal:** `nb_points = 15`, `search_radius = 2`
- **Statistical Outlier Removal (SOR):** `nb_neighbors = 17`, `std_ratio = 1.5`
- **Mesh Repair Pipeline:**
  1. Remove duplicate vertices and non-manifold edges
  2. Cluster connected triangles and retain only the largest connected component
  3. Remove unreferenced vertices
  4. Apply **Taubin smoothing** (50 iterations) to suppress noise while preserving overall volume
  5. Recompute vertex normals

### Phase II — Normal Estimation & Error Analysis
- **Test Geometries:** 3D-scanned square frustum, cone, hemisphere, pyramid, and flat square surfaces
- **Noise Simulation:** Additive zero-mean Gaussian noise followed by Statistical Outlier Removal
- **Normal Estimation:** Hybrid PCA via `KDTreeSearchParamHybrid(radius=0.02, max_nn=50)`
- **Evaluation:** Angular error (`theta = arccos(n_est . n_gt)`) against analytical ground-truth normals

## Results

### Experiment 1 — Mean Angular Normal Error (Hybrid PCA)
| Metric | Before SOR | After SOR | Change |
| :--- | :---: | :---: | :---: |
| Mean error (°) | 44.7153 | 40.4831 | -4.2322 (-9.5%) |

### Experiment 2 — Medium Gaussian Noise, 100,000 Points (Hybrid PCA)
| Metric | Before SOR | After SOR | Change |
| :--- | :---: | :---: | :---: |
| Mean error (°) | 61.7827 | 61.8130 | +0.0303 (+0.05%) |
| Std. deviation (°) | 18.5640 | 18.5187 | -0.0453 (-0.24%) |
| 95th-percentile error (°) | 87.2201 | 87.2217 | +0.0016 (+0.002%) |

### Notes & Next Steps
- SOR removes isolated outliers effectively, producing cleaner local neighborhoods and a 9.5% error reduction in Experiment 1, but has limited effect on dense Gaussian noise displacing every point slightly.
- High absolute angular errors (40°–62°) are partly influenced by PCA normal sign ambiguity; adding consistent normal orientation (or unsigned dot-product comparison) is a planned next step.
- Future work implements true **per-point adaptive neighborhood selection** driven by local density, curvature, and noise estimates rather than fixed global parameters.

## Repository Structure
```text
adaptive-pointcloud-surface-fitting/
├── README.md
├── .gitignore
├── requirements.txt
├── src/
│   ├── mesh_cleaning.py
│   ├── outlier_detection.py
│   └── surface_normal_estimation.py
├── data/
│   └── README.md
├── notebooks/
│   └── README.md
└── docs/
    └── README.md
```

## Tech Stack
- **Python**, **Open3D**, **NumPy**, **Google Colab**

## Quick Start
```bash
pip install -r requirements.txt
python src/mesh_cleaning.py data/Square_70.stl
python src/outlier_detection.py data/Square_70.stl --method statistical
python src/surface_normal_estimation.py data/hemisphere.stl --points 100000 --noise-std 0.01
```
