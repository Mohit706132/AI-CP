# AI-Enabled UV-Spectral Intelligence Platform
## Authentication of Terminalia chebula (Hirda) Varieties

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Dataset Description](#dataset-description)
3. [Pipeline Architecture](#pipeline-architecture)
4. [Spectral Pre-processing](#spectral-pre-processing)
5. [Unsupervised Analysis](#unsupervised-analysis)
6. [Supervised Classification](#supervised-classification)
7. [Neural Network Approaches](#neural-network-approaches)
8. [Evaluation Strategy](#evaluation-strategy)
9. [Model Saving and Inference](#model-saving-and-inference)
10. [How to Run](#how-to-run)
11. [File Structure](#file-structure)
12. [Dependencies](#dependencies)
13. [Recommendations for Improvement](#recommendations-for-improvement)

---

## Project Overview

This project develops a data-driven classification system for authenticating seven
varieties of **Terminalia chebula (Hirda)** using UV-Visible spectroscopy data captured
in the 220--800 nm wavelength range. The goal is to demonstrate that UV spectral
fingerprints, combined with appropriate chemometric and machine learning techniques,
can reliably distinguish between the following Ayurvedic varieties:

| Variety   | Description                                  |
|-----------|----------------------------------------------|
| Rohini    | One of the seven classical types of Hirda    |
| Amrita    | One of the seven classical types of Hirda    |
| Putana    | One of the seven classical types of Hirda    |
| Vijaya    | One of the seven classical types of Hirda    |
| Abhaya    | One of the seven classical types of Hirda    |
| Jivanti   | One of the seven classical types of Hirda    |
| Chetaki   | One of the seven classical types of Hirda    |

This initiative builds on preliminary work with PCA-based chemometric analysis and
extends it to a comprehensive multi-technique machine learning pipeline.

---

## Dataset Description

**File:** `Terminalia.csv`

| Property           | Value                            |
|--------------------|----------------------------------|
| Total samples      | 21                               |
| Classes (varieties)| 7                                |
| Samples per class  | 3                                |
| Features           | 291 (absorbance at each wavelength) |
| Wavelength range   | 220 nm to 800 nm (2 nm intervals) |
| Feature type       | UV-Vis absorbance values (float) |

### Data Layout

```
Wavelength, 220, 222, 224, ..., 798, 800
Rohini,     2.352, 3.5, 3.419, ..., 1.79, 1.791
Rohini,     2.744, 3.5, 3.449, ..., 1.458, 1.459
...
```

- **Column 1 (`Wavelength`):** Variety name (class label)
- **Columns 2--292:** Absorbance readings at wavelengths 220, 222, ..., 800 nm

### Key Challenge

With only **3 samples per class** (21 total), the dataset is extremely small. This
fundamentally shapes every design decision in the pipeline:

- Classical ML techniques with proper cross-validation are preferred
- Leave-One-Out Cross-Validation (LOOCV) is mandatory to maximize training data
- Neural networks require data augmentation to be viable
- Results should be interpreted cautiously

---

## Pipeline Architecture

The overall pipeline follows this flow:

```
Raw Spectra
    |
    v
Spectral Pre-processing (6 methods)
    |
    v
Feature Scaling (StandardScaler)
    |
    v
Dimensionality Reduction (PCA, LDA)
    |
    v
Classification (8 methods)
    |
    v
Evaluation (LOOCV, Confusion Matrices, Classification Reports)
```

---

## Spectral Pre-processing

Six pre-processing methods are applied and compared:

### 1. Raw (No Pre-processing)
The original absorbance spectra are used directly. This serves as the baseline.

### 2. Standard Normal Variate (SNV)
Corrects for multiplicative scatter effects. Each spectrum is centered (mean
subtracted) and scaled (divided by its own standard deviation).

```
SNV(x) = (x - mean(x)) / std(x)
```

**Purpose:** Removes particle-size and path-length variations.

### 3. Multiplicative Scatter Correction (MSC)
Similar to SNV but corrects each spectrum with respect to a reference spectrum
(usually the mean spectrum). A linear regression is performed between each spectrum
and the mean spectrum, then the fit parameters are used to correct.

**Purpose:** Removes scatter-induced baseline shifts and slope changes.

### 4. Savitzky-Golay (SG) Smoothing
A polynomial smoothing filter (window=15, polyorder=3) that reduces high-frequency
noise while preserving spectral shape.

**Purpose:** Noise reduction without distorting peak positions.

### 5. SG First Derivative
Computes the first derivative of the spectra using the Savitzky-Golay filter.

**Purpose:** Removes constant baseline offsets and enhances subtle spectral features.
This is often the most effective pre-processing for chemometric classification.

### 6. SG Second Derivative
Computes the second derivative.

**Purpose:** Resolves overlapping peaks and further removes linear baseline effects.
Can amplify noise, so the smoothing window must be chosen carefully.

---

## Unsupervised Analysis

Three unsupervised techniques are used for exploratory data analysis:

### Principal Component Analysis (PCA)
- Reduces 291 features to 2-3 principal components for visualization
- Applied to all six pre-processed versions of the data
- A scree plot identifies the number of components needed for 95% variance
- The 2D PCA scatter plot shows cluster separation between varieties

### t-SNE (t-distributed Stochastic Neighbor Embedding)
- Non-linear dimensionality reduction technique
- Better at preserving local structure than PCA
- Two perplexity values (5 and 10) are tested
- Useful for visual validation of class separability

### Hierarchical Clustering
- Ward linkage method on the first-derivative data
- Produces a dendrogram showing how varieties group together
- Validates whether spectral similarity aligns with botanical classification

---

## Supervised Classification

### Classifiers Used

| Classifier          | Key Hyperparameters                          | Why Chosen                                  |
|---------------------|----------------------------------------------|---------------------------------------------|
| SVM (RBF kernel)    | C=10, gamma=scale                            | Excellent for small, high-dimensional data  |
| SVM (Linear kernel) | C=1.0                                        | Works well when classes are linearly separable |
| Random Forest       | n_estimators=100                             | Robust ensemble, provides feature importance |
| KNN (k=3)           | n_neighbors=3                                | Simple, effective for small datasets        |
| Gradient Boosting   | n_estimators=100                             | Powerful ensemble with sequential learning  |
| Logistic Regression | multi_class=multinomial, solver=lbfgs        | Fast, interpretable baseline                |

### Dimensionality Reduction Before Classification

Because we have 291 features but only 21 samples, all classifiers use a
**PCA pre-reduction** step (to approximately 10 components) to avoid the
curse of dimensionality.

### PCA + LDA Pipeline

A special pipeline combines PCA pre-reduction with Linear Discriminant Analysis
(LDA), which is a *supervised* dimensionality reduction method. LDA maximizes
the ratio of between-class variance to within-class variance, producing at most
(n_classes - 1) = 6 discriminant components. This pipeline is tested with each
of the six classifiers.

---

## Neural Network Approaches

### Challenge
Neural networks typically require thousands or tens of thousands of samples.
With only 21 samples, special strategies are needed.

### Data Augmentation
Gaussian noise injection is used to artificially expand the training set:
- For each training sample, 50 noisy copies are generated
- Noise level: 2% of each feature's standard deviation
- This transforms 20 training samples (in LOOCV) into approximately 1020

### Fully Connected Neural Network (MLP)

```
Architecture:
  Input (n_pca_components)
    -> Dense(64, ReLU) -> Dropout(0.3)
    -> Dense(32, ReLU) -> Dropout(0.3)
    -> Dense(7, Softmax)

Optimizer: Adam
Loss: Sparse Categorical Crossentropy
Epochs: 50
Batch Size: 32
```

- Uses PCA-reduced features as input
- Dropout layers prevent overfitting

### 1D Convolutional Neural Network (1D-CNN)

```
Architecture:
  Input (291 wavelengths, 1 channel)
    -> Conv1D(32 filters, kernel=5, ReLU, same padding)
    -> MaxPooling1D(pool=2)
    -> Conv1D(64 filters, kernel=3, ReLU, same padding)
    -> GlobalAveragePooling1D
    -> Dense(32, ReLU) -> Dropout(0.3)
    -> Dense(7, Softmax)

Optimizer: Adam
Loss: Sparse Categorical Crossentropy
Epochs: 50
Batch Size: 32
```

- Operates on the **full wavelength axis** (no PCA reduction)
- Conv1D layers learn local spectral patterns (peaks, shoulders, slopes)
- GlobalAveragePooling prevents overfitting better than Flatten

---

## Evaluation Strategy

### Leave-One-Out Cross-Validation (LOOCV)

LOOCV is the primary evaluation method because:

- With only 21 samples, a traditional train/test split would leave too few
  samples in either set
- LOOCV trains on 20 samples, tests on 1, and repeats 21 times
- Every sample serves as a test case exactly once
- It provides an unbiased (but potentially high-variance) estimate of
  generalization performance

### Metrics Reported

| Metric              | Description                                           |
|---------------------|-------------------------------------------------------|
| Accuracy            | Overall fraction of correct predictions               |
| Precision           | Per-class fraction of true positives among predicted positives |
| Recall              | Per-class fraction of true positives among actual positives   |
| F1-Score            | Harmonic mean of precision and recall                 |
| Confusion Matrix    | Full breakdown of predictions vs. true labels         |

### Interpretation Caution

With only 3 samples per class, each misclassification has an outsized impact
on metrics. For example, misclassifying 1 out of 3 Rohini samples gives that
class a recall of only 66.7%. Results should be viewed as indicative rather
than definitive.

---

## Model Saving and Inference

The best-performing classical ML pipeline is saved for future use:

| File                | Contents                                    |
|---------------------|---------------------------------------------|
| `scaler.pkl`        | Fitted StandardScaler                       |
| `pca.pkl`           | Fitted PCA transformer                      |
| `best_model.pkl`    | Trained classifier                          |
| `label_encoder.pkl` | LabelEncoder (maps integer predictions to variety names) |

### Inference Workflow

```python
import joblib
import numpy as np

# 1. Load saved artefacts
scaler = joblib.load('scaler.pkl')
pca    = joblib.load('pca.pkl')
model  = joblib.load('best_model.pkl')
le     = joblib.load('label_encoder.pkl')

# 2. Pre-process new spectrum (apply same pre-processing as training)
#    e.g., if best was SG 1st derivative:
from scipy.signal import savgol_filter
new_spectrum_d1 = savgol_filter(new_spectrum, 15, 3, deriv=1)

# 3. Scale and reduce
new_scaled = scaler.transform(new_spectrum_d1.reshape(1, -1))
new_pca    = pca.transform(new_scaled)

# 4. Predict
prediction = model.predict(new_pca)
variety    = le.inverse_transform(prediction)
print(f'Predicted variety: {variety[0]}')
```

---

## How to Run

### On Google Colab

1. Open [Google Colab](https://colab.research.google.com/)
2. Upload the notebook file: `Terminalia_Chebula_Classification.ipynb`
3. When prompted (or via the upload cell), upload `Terminalia.csv`
4. Run all cells sequentially (Runtime -> Run All)
5. The notebook will:
   - Install required packages
   - Load and explore the data
   - Apply six pre-processing methods
   - Run PCA, t-SNE, and hierarchical clustering visualizations
   - Train and evaluate six classifiers across all pre-processing methods
   - Train and evaluate MLP and 1D-CNN neural networks
   - Display a comprehensive results summary
   - Save the best model artefacts

### Expected Runtime

| Section                          | Approximate Time |
|----------------------------------|------------------|
| Data loading and pre-processing  | < 1 minute       |
| Unsupervised analysis            | < 1 minute       |
| Classical ML LOOCV evaluation    | 1--2 minutes     |
| MLP LOOCV                        | 3--5 minutes     |
| 1D-CNN LOOCV                     | 5--10 minutes    |
| **Total**                        | **10--20 minutes** |

---

## File Structure

```
Course Project-Hirda/
|
|-- Terminalia.csv                          # Raw dataset
|-- Terminalia_UV.ipynb                     # Original exploratory notebook
|-- Terminalia_Chebula_Classification.ipynb # Main classification notebook (for Colab)
|-- README.md                              # This file
|-- Problem Statement.docx                 # Project problem statement
|-- Sample Paper.pdf                       # Reference research paper
|-- Sample UV Spectral PCA Report Feb 2026.docx  # Reference report
|
|-- (generated after running the notebook)
|   |-- scaler.pkl                         # Fitted scaler
|   |-- pca.pkl                            # Fitted PCA model
|   |-- best_model.pkl                     # Best trained classifier
|   |-- label_encoder.pkl                  # Label encoder
```

---

## Dependencies

| Package        | Version   | Purpose                              |
|----------------|-----------|--------------------------------------|
| Python         | >= 3.8    | Runtime                              |
| numpy          | >= 1.21   | Numerical computation                |
| pandas         | >= 1.3    | Data loading and manipulation        |
| matplotlib     | >= 3.4    | Plotting                             |
| seaborn        | >= 0.11   | Heatmaps and advanced plots          |
| scipy          | >= 1.7    | Savitzky-Golay filter, hierarchical clustering |
| scikit-learn   | >= 1.0    | ML models, PCA, LDA, cross-validation |
| tensorflow     | >= 2.8    | Neural networks (MLP, 1D-CNN)        |
| joblib         | >= 1.1    | Model serialization                  |

All of these are pre-installed on Google Colab. If running locally:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn tensorflow joblib
```

---

## Recommendations for Improvement

1. **Increase sample size.** The most impactful improvement would be collecting
   more samples (at least 10--15 per variety). This would enable proper
   train/validation/test splits and more reliable metrics.

2. **Wavelength selection.** Feature importance analysis identifies the most
   discriminative wavelengths. Using only these (e.g., top 20--30 wavelengths)
   could improve robustness by removing noise-dominated regions.

3. **Ensemble methods.** Combining predictions from multiple pre-processing
   pipelines (e.g., voting across SNV+SVM, 1stDerivative+KNN, MSC+RF)
   could improve overall reliability.

4. **External validation.** Test with samples from different geographical
   sources, seasons, or extraction batches to assess real-world generalization.

5. **Explore NIR spectroscopy.** Near-infrared spectra (800--2500 nm) could
   provide complementary chemical information for even better discrimination.

6. **Transfer learning.** Pre-trained spectral feature extractors from
   larger datasets could help overcome the small sample size limitation.
