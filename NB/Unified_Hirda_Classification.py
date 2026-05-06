"""
=============================================================================
UNIFIED CHEMOMETRIC CLASSIFICATION PIPELINE
UV-Spectral Authentication of Terminalia chebula (Hirda) Varieties
=============================================================================
Merges: NB1 (broad exploratory) + NB2 (tiered rigor) + NB3 (158-sample data)

Sections:
  1. Setup & Imports
  2. Data Loading & EDA
  3. Spectral Preprocessing (6 methods)
  4. Unsupervised Analysis (PCA, t-SNE, Dendrogram)
  5. Preprocessing Selection via quick LOOCV
  6. Tier 1: PCA-LDA, PLS-DA, SVM-RBF
  7. Tier 2: Shrinkage-LDA, KNN, SVM-Linear
  8. Tier 3: RF, SIMCA, XGBoost
  9. Tier 4: Ensemble (Voting/Stacking)
  10. Neural Networks (MLP, 1D-CNN)
  11. Wavelength Importance
  12. Final Comparison & Save Pipeline
=============================================================================
"""

# %%  [Section 1: Setup & Imports]
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.signal import savgol_filter
from scipy.cluster.hierarchy import dendrogram, linkage

from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis as QDA
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               VotingClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import (LeaveOneOut, StratifiedKFold,
                                      cross_val_predict, cross_val_score)
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, ConfusionMatrixDisplay)
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin
import joblib

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
    print("XGBoost available.")
except ImportError:
    HAS_XGBOOST = False
    print("XGBoost not found. Install with: pip install xgboost")

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    HAS_TF = True
    print(f"TensorFlow {tf.__version__} available.")
except ImportError:
    HAS_TF = False
    print("TensorFlow not found. Neural network sections will be skipped.")

SEED = 42
np.random.seed(SEED)
print("All imports successful.")


# %%  [Section 2: Data Loading]
# Primary dataset: 158 samples (~22 per class)
data_raw = pd.read_csv('D:\College\TY\SEM 6\AI\Course Project-Hirda\Terminalia_UV.csv')
labels = data_raw['Wavelength'].values
wavelengths = np.array([int(c) for c in data_raw.columns[1:]])
spectra = data_raw.iloc[:, 1:].values.astype(np.float64)

le = LabelEncoder()
y = le.fit_transform(labels)
class_names = le.classes_
n_classes = len(class_names)

print(f"Samples   : {spectra.shape[0]}")
print(f"Features  : {spectra.shape[1]}")
print(f"Classes   : {n_classes} -- {list(class_names)}")
print(f"Per class : {np.bincount(y)[0]}")
print(f"Wavelength: {wavelengths.min()}-{wavelengths.max()} nm")


# %%  [Section 2b: Class Distribution]
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
counts = pd.Series(labels).value_counts()
axes[0].bar(counts.index, counts.values, color=plt.cm.Set2(np.linspace(0, 1, n_classes)))
axes[0].set_title("Samples per Variety"); axes[0].set_ylabel("Count")
axes[0].tick_params(axis='x', rotation=45)

# Raw spectra overview
colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
for i in range(spectra.shape[0]):
    axes[1].plot(wavelengths, spectra[i], color=colors[y[i]], alpha=0.5, linewidth=0.8)
# Legend
for c in range(n_classes):
    axes[1].plot([], [], color=colors[c], label=class_names[c], linewidth=2)
axes[1].legend(fontsize=7, loc='upper right')
axes[1].set_xlabel("Wavelength (nm)"); axes[1].set_ylabel("Absorbance")
axes[1].set_title("Raw UV-Vis Spectra")
plt.tight_layout(); plt.show()


# %%  [Section 3: Spectral Preprocessing - All 6 Methods]
def apply_snv(X):
    """Standard Normal Variate"""
    stds = X.std(axis=1, keepdims=True)
    stds[stds == 0] = 1  # prevent division by zero
    return (X - X.mean(axis=1, keepdims=True)) / stds

def apply_msc(X):
    """Multiplicative Scatter Correction"""
    ref = X.mean(axis=0)
    X_msc = np.zeros_like(X)
    for i in range(X.shape[0]):
        fit = np.polyfit(ref, X[i], 1)
        if fit[0] == 0:
            fit[0] = 1  # prevent division by zero
        X_msc[i] = (X[i] - fit[1]) / fit[0]
    return X_msc

def apply_sg_smooth(X, w=15, p=3):
    return np.array([savgol_filter(x, w, p) for x in X])

def apply_sg_d1(X, w=15, p=3):
    return np.array([savgol_filter(x, w, p, deriv=1) for x in X])

def apply_sg_d2(X, w=15, p=3):
    return np.array([savgol_filter(x, w, p, deriv=2) for x in X])

def clean_nan(X):
    """Replace NaN/Inf with 0"""
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

# Build preprocessing dictionary (with NaN cleaning)
preprocess_methods = {
    'Raw': spectra.copy(),
    'SNV': clean_nan(apply_snv(spectra)),
    'MSC': clean_nan(apply_msc(spectra)),
    'SG Smooth': apply_sg_smooth(spectra),
    'SG 1st Deriv': apply_sg_d1(spectra),
    'SG 2nd Deriv': apply_sg_d2(spectra),
}

# Visualize each preprocessing
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
colors = plt.cm.tab10(np.linspace(0, 1, n_classes))
for idx, (name, X) in enumerate(preprocess_methods.items()):
    ax = axes[idx // 3, idx % 3]
    for i in range(X.shape[0]):
        ax.plot(wavelengths, X[i], color=colors[y[i]], alpha=0.4, linewidth=0.6)
    ax.set_title(name, fontsize=12, fontweight='bold')
    ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Value")
plt.suptitle("All Preprocessing Methods Compared", fontsize=14, fontweight='bold')
plt.tight_layout(); plt.show()
print("Preprocessing complete: 6 methods applied.")


# %%  [Section 4: Unsupervised Analysis]
# Use SG 1st Derivative for unsupervised analysis (usually best)
X_unsup = preprocess_methods['SG 1st Deriv']
scaler_unsup = StandardScaler()
X_unsup_scaled = scaler_unsup.fit_transform(X_unsup)

fig, axes = plt.subplots(1, 3, figsize=(20, 5))
colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

# 4a. PCA 2D
pca_vis = PCA(n_components=2)
X_pca2d = pca_vis.fit_transform(X_unsup_scaled)
for c in range(n_classes):
    mask = y == c
    axes[0].scatter(X_pca2d[mask, 0], X_pca2d[mask, 1], c=[colors[c]],
                    label=class_names[c], s=60, edgecolors='k', linewidth=0.5)
axes[0].set_xlabel(f"PC1 ({pca_vis.explained_variance_ratio_[0]:.1%})")
axes[0].set_ylabel(f"PC2 ({pca_vis.explained_variance_ratio_[1]:.1%})")
axes[0].set_title("PCA (SG 1st Deriv)"); axes[0].legend(fontsize=7)

# 4b. t-SNE
perplexity = min(10, X_unsup_scaled.shape[0] - 1)
tsne = TSNE(n_components=2, perplexity=perplexity, random_state=SEED, max_iter=1000)
X_tsne = tsne.fit_transform(X_unsup_scaled)
for c in range(n_classes):
    mask = y == c
    axes[1].scatter(X_tsne[mask, 0], X_tsne[mask, 1], c=[colors[c]],
                    label=class_names[c], s=60, edgecolors='k', linewidth=0.5)
axes[1].set_title(f"t-SNE (perplexity={perplexity})"); axes[1].legend(fontsize=7)

# 4c. Dendrogram
Z = linkage(X_unsup_scaled, method='ward')
dendrogram(Z, labels=labels, ax=axes[2], leaf_rotation=90, leaf_font_size=6)
axes[2].set_title("Hierarchical Clustering (Ward)")
plt.tight_layout(); plt.show()

# PCA Scree plot
pca_full = PCA().fit(X_unsup_scaled)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)
n95 = np.argmax(cumvar >= 0.95) + 1
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(range(1, len(cumvar)+1), cumvar, 'b-o', markersize=3)
ax.axhline(y=0.95, color='r', linestyle='--', label='95% variance')
ax.axvline(x=n95, color='g', linestyle='--', label=f'{n95} PCs for 95%')
ax.set_xlabel("# Components"); ax.set_ylabel("Cumulative Variance")
ax.set_title("PCA Scree Plot"); ax.legend(); plt.tight_layout(); plt.show()
print(f"Components for 95% variance: {n95}")
"""
=============================================================================
Part 2: Preprocessing Selection + Tiered Classification (Tiers 1-3)
=============================================================================
"""

# %%  [Section 5: Preprocessing Selection - Quick LOOCV Comparison]
print("=" * 70)
print("PREPROCESSING SELECTION: Quick LOOCV with SVM-RBF")
print("=" * 70)

preprocess_results = {}
for pp_name, X_pp in preprocess_methods.items():
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_pp)
    pca = PCA(n_components=min(10, X_scaled.shape[0]-1))
    X_pca = pca.fit_transform(X_scaled)

    clf = SVC(kernel='rbf', C=10, gamma='scale', random_state=SEED)
    loo = LeaveOneOut()
    y_pred = cross_val_predict(clf, X_pca, y, cv=loo)
    acc = accuracy_score(y, y_pred)
    preprocess_results[pp_name] = acc
    print(f"  {pp_name:15s} -> LOOCV Accuracy: {acc:.4f} ({acc*100:.1f}%)")

best_pp_name = max(preprocess_results, key=preprocess_results.get)
print(f"\n  >>> Best preprocessing: {best_pp_name} ({preprocess_results[best_pp_name]*100:.1f}%)")

# Use best preprocessing for all subsequent analysis
X_best = preprocess_methods[best_pp_name]

# Visualization
fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar(preprocess_results.keys(), [v*100 for v in preprocess_results.values()],
              color=['green' if k == best_pp_name else 'steelblue' for k in preprocess_results])
ax.set_ylabel("LOOCV Accuracy (%)"); ax.set_title("Preprocessing Method Comparison")
ax.set_ylim(0, 105)
for bar, val in zip(bars, preprocess_results.values()):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{val*100:.1f}%', ha='center', fontsize=9)
plt.tight_layout(); plt.show()


# %%  [Section 6: HELPER - PLS-DA Custom Estimator]
class PLSDAClassifier(BaseEstimator, ClassifierMixin):
    """PLS-DA: Partial Least Squares Discriminant Analysis"""
    def __init__(self, n_components=6):
        self.n_components = n_components

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        Y_bin = label_binarize(y, classes=self.classes_)
        if Y_bin.shape[1] == 1:
            Y_bin = np.hstack([1 - Y_bin, Y_bin])
        nc = min(self.n_components, X.shape[1], X.shape[0])
        self.pls_ = PLSRegression(n_components=nc)
        self.pls_.fit(X, Y_bin)
        return self

    def predict(self, X):
        Y_pred = self.pls_.predict(X)
        return self.classes_[np.argmax(Y_pred, axis=1)]

    def predict_proba(self, X):
        Y_pred = self.pls_.predict(X)
        Y_pred = Y_pred - Y_pred.min(axis=1, keepdims=True)
        sums = Y_pred.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1
        return Y_pred / sums


# %%  [Section 6b: HELPER - SIMCA Classifier]
class SIMCAClassifier(BaseEstimator, ClassifierMixin):
    """Soft Independent Modelling of Class Analogy"""
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.models_ = {}
        for c in self.classes_:
            X_c = X[y == c]
            nc = min(self.n_components, X_c.shape[0] - 1, X_c.shape[1])
            if nc < 1:
                nc = 1
            pca_c = PCA(n_components=nc)
            pca_c.fit(X_c)
            self.models_[c] = pca_c
        return self

    def predict(self, X):
        preds = []
        for x in X:
            residuals = {}
            for c, pca_c in self.models_.items():
                x_proj = pca_c.transform(x.reshape(1, -1))
                x_recon = pca_c.inverse_transform(x_proj)
                residuals[c] = np.sum((x.reshape(1, -1) - x_recon) ** 2)
            preds.append(min(residuals, key=residuals.get))
        return np.array(preds)


# %%  [Section 7: LOOCV Evaluation Helper]
def evaluate_loocv(clf, X, y, model_name="Model"):
    """Run LOOCV and return accuracy + predictions."""
    loo = LeaveOneOut()
    y_pred = cross_val_predict(clf, X, y, cv=loo)
    acc = accuracy_score(y, y_pred)
    print(f"  {model_name:30s} -> LOOCV Accuracy: {acc:.4f} ({acc*100:.1f}%)")
    return acc, y_pred

all_results = {}  # Store all model results


# %%  [Section 8: Tier 1 - Core Benchmark Models]
print("\n" + "=" * 70)
print("TIER 1: CORE BENCHMARK MODELS")
print("=" * 70)

# Scale features
scaler_main = StandardScaler()
X_scaled = scaler_main.fit_transform(X_best)

# --- 8a. PCA-LDA (search optimal PCA components) ---
best_pca_lda_acc, best_pca_lda_nc = 0, 6
for nc in range(3, min(16, X_scaled.shape[0])):
    try:
        pipe = Pipeline([('pca', PCA(n_components=nc)),
                         ('lda', LDA())])
        loo = LeaveOneOut()
        yp = cross_val_predict(pipe, X_scaled, y, cv=loo)
        a = accuracy_score(y, yp)
        if a > best_pca_lda_acc:
            best_pca_lda_acc, best_pca_lda_nc = a, nc
    except:
        continue

pipe_pca_lda = Pipeline([('pca', PCA(n_components=best_pca_lda_nc)), ('lda', LDA())])
acc, yp = evaluate_loocv(pipe_pca_lda, X_scaled, y,
                          f"PCA({best_pca_lda_nc})-LDA")
all_results['PCA-LDA'] = {'acc': acc, 'y_pred': yp, 'tier': 1}

# --- 8b. PLS-DA (search optimal components) ---
best_pls_acc, best_pls_nc = 0, 6
for nc in range(2, min(16, X_scaled.shape[0])):
    try:
        clf = PLSDAClassifier(n_components=nc)
        loo = LeaveOneOut()
        yp = cross_val_predict(clf, X_scaled, y, cv=loo)
        a = accuracy_score(y, yp)
        if a > best_pls_acc:
            best_pls_acc, best_pls_nc = a, nc
    except:
        continue

clf_plsda = PLSDAClassifier(n_components=best_pls_nc)
acc, yp = evaluate_loocv(clf_plsda, X_scaled, y, f"PLS-DA({best_pls_nc})")
all_results['PLS-DA'] = {'acc': acc, 'y_pred': yp, 'tier': 1}

# --- 8c. SVM-RBF (grid search) ---
best_svm_rbf_acc = 0
best_svm_rbf_params = {}
for nc in [5, 7, 10, 12, 15]:
    for C in [0.1, 1.0, 10.0, 100.0]:
        for gamma in ['scale', 'auto']:
            try:
                pipe = Pipeline([('pca', PCA(n_components=min(nc, X_scaled.shape[0]-1))),
                                 ('svm', SVC(kernel='rbf', C=C, gamma=gamma, random_state=SEED))])
                yp = cross_val_predict(pipe, X_scaled, y, cv=LeaveOneOut())
                a = accuracy_score(y, yp)
                if a > best_svm_rbf_acc:
                    best_svm_rbf_acc = a
                    best_svm_rbf_params = {'nc': min(nc, X_scaled.shape[0]-1), 'C': C, 'gamma': gamma}
            except:
                continue

p = best_svm_rbf_params
pipe_svm_rbf = Pipeline([('pca', PCA(n_components=p['nc'])),
                          ('svm', SVC(kernel='rbf', C=p['C'], gamma=p['gamma'],
                                      random_state=SEED, probability=True))])
acc, yp = evaluate_loocv(pipe_svm_rbf, X_scaled, y,
                          f"SVM-RBF(C={p['C']},Î³={p['gamma']})")
all_results['SVM-RBF'] = {'acc': acc, 'y_pred': yp, 'tier': 1}


# %%  [Section 9: Tier 2 - Comparison Models]
print("\n" + "=" * 70)
print("TIER 2: COMPARISON MODELS")
print("=" * 70)

# --- 9a. Shrinkage-LDA (direct, no PCA) ---
clf_slda = LDA(solver='lsqr', shrinkage='auto')
acc, yp = evaluate_loocv(clf_slda, X_scaled, y, "Shrinkage-LDA (direct)")
all_results['Shrinkage-LDA'] = {'acc': acc, 'y_pred': yp, 'tier': 2}

# --- 9b. KNN k=1 and k=3 ---
for k in [1, 3, 5]:
    pipe_knn = Pipeline([('pca', PCA(n_components=best_pca_lda_nc)),
                          ('knn', KNeighborsClassifier(n_neighbors=k))])
    acc, yp = evaluate_loocv(pipe_knn, X_scaled, y, f"KNN (k={k})")
    all_results[f'KNN-k{k}'] = {'acc': acc, 'y_pred': yp, 'tier': 2}

# --- 9c. SVM-Linear (grid search) ---
best_svm_lin_acc = 0
best_svm_lin_params = {}
for nc in [5, 7, 10, 12, 15]:
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        try:
            pipe = Pipeline([('pca', PCA(n_components=min(nc, X_scaled.shape[0]-1))),
                             ('svm', SVC(kernel='linear', C=C, random_state=SEED))])
            yp = cross_val_predict(pipe, X_scaled, y, cv=LeaveOneOut())
            a = accuracy_score(y, yp)
            if a > best_svm_lin_acc:
                best_svm_lin_acc = a
                best_svm_lin_params = {'nc': min(nc, X_scaled.shape[0]-1), 'C': C}
        except:
            continue

p = best_svm_lin_params
pipe_svm_lin = Pipeline([('pca', PCA(n_components=p['nc'])),
                          ('svm', SVC(kernel='linear', C=p['C'],
                                      random_state=SEED, probability=True))])
acc, yp = evaluate_loocv(pipe_svm_lin, X_scaled, y,
                          f"SVM-Linear(C={p['C']})")
all_results['SVM-Linear'] = {'acc': acc, 'y_pred': yp, 'tier': 2}

# Separability analysis
print(f"\n  Separability: RBF={all_results['SVM-RBF']['acc']:.1%} vs "
      f"Linear={all_results['SVM-Linear']['acc']:.1%}")
if all_results['SVM-Linear']['acc'] >= all_results['SVM-RBF']['acc']:
    print("  -> Classes are LINEARLY separable")
else:
    print("  -> Non-linear boundaries needed")


# %%  [Section 10: Tier 3 - Advanced Models]
print("\n" + "=" * 70)
print("TIER 3: ADVANCED MODELS")
print("=" * 70)

# --- 10a. Random Forest ---
pipe_rf = Pipeline([('pca', PCA(n_components=best_pca_lda_nc)),
                     ('rf', RandomForestClassifier(n_estimators=500, max_depth=5,
                                                    random_state=SEED))])
acc, yp = evaluate_loocv(pipe_rf, X_scaled, y, "Random Forest")
all_results['Random Forest'] = {'acc': acc, 'y_pred': yp, 'tier': 3}

# --- 10b. Gradient Boosting ---
pipe_gb = Pipeline([('pca', PCA(n_components=best_pca_lda_nc)),
                     ('gb', GradientBoostingClassifier(n_estimators=100,
                                                        max_depth=3, random_state=SEED))])
acc, yp = evaluate_loocv(pipe_gb, X_scaled, y, "Gradient Boosting")
all_results['Gradient Boosting'] = {'acc': acc, 'y_pred': yp, 'tier': 3}

# --- 10c. XGBoost (if available) ---
if HAS_XGBOOST:
    pipe_xgb = Pipeline([('pca', PCA(n_components=best_pca_lda_nc)),
                          ('xgb', XGBClassifier(n_estimators=200, max_depth=3,
                                                 learning_rate=0.1, random_state=SEED,
                                                 eval_metric='mlogloss', verbosity=0))])
    acc, yp = evaluate_loocv(pipe_xgb, X_scaled, y, "XGBoost")
    all_results['XGBoost'] = {'acc': acc, 'y_pred': yp, 'tier': 3}

# --- 10d. SIMCA ---
pipe_simca = Pipeline([('scaler', StandardScaler()),
                        ('simca', SIMCAClassifier(n_components=2))])
acc, yp = evaluate_loocv(pipe_simca, X_best, y, "SIMCA")
all_results['SIMCA'] = {'acc': acc, 'y_pred': yp, 'tier': 3}

# --- 10e. QDA (conditional) ---
best_lda_acc = max(all_results['PCA-LDA']['acc'], all_results['Shrinkage-LDA']['acc'])
if best_lda_acc < 0.80:
    try:
        pipe_qda = Pipeline([('pca', PCA(n_components=best_pca_lda_nc)),
                              ('qda', QDA(reg_param=0.5))])
        acc, yp = evaluate_loocv(pipe_qda, X_scaled, y, "QDA (conditional)")
        all_results['QDA'] = {'acc': acc, 'y_pred': yp, 'tier': 3}
    except:
        print("  QDA failed (insufficient samples per class in some folds)")
else:
    print(f"  QDA skipped (best LDA acc = {best_lda_acc:.1%} >= 80%)")

# --- 10f. Logistic Regression ---
pipe_lr = Pipeline([('pca', PCA(n_components=best_pca_lda_nc)),
                     ('lr', LogisticRegression(max_iter=2000, multi_class='multinomial',
                                               solver='lbfgs', random_state=SEED))])
acc, yp = evaluate_loocv(pipe_lr, X_scaled, y, "Logistic Regression")
all_results['Logistic Regression'] = {'acc': acc, 'y_pred': yp, 'tier': 3}
"""
=============================================================================
Part 3: Tier 4 (Ensemble), Neural Networks, Wavelength Importance,
        Final Comparison & Save Pipeline
=============================================================================
"""

# %%  [Section 11: Tier 4 - Ensemble Methods]
print("\n" + "=" * 70)
print("TIER 4: ENSEMBLE METHODS")
print("=" * 70)

# Prepare PCA-reduced features for ensembles
pca_ens = PCA(n_components=best_pca_lda_nc)
X_pca_ens = pca_ens.fit_transform(X_scaled)

# --- 11a. Hard Voting Classifier ---
voting_clf = VotingClassifier(
    estimators=[
        ('svm_rbf', SVC(kernel='rbf', C=best_svm_rbf_params.get('C', 10),
                        gamma=best_svm_rbf_params.get('gamma', 'scale'),
                        random_state=SEED, probability=True)),
        ('lda', LDA()),
        ('knn', KNeighborsClassifier(n_neighbors=3)),
        ('rf', RandomForestClassifier(n_estimators=200, max_depth=5, random_state=SEED)),
    ],
    voting='soft'
)
acc, yp = evaluate_loocv(voting_clf, X_pca_ens, y, "Soft Voting Ensemble")
all_results['Soft Voting'] = {'acc': acc, 'y_pred': yp, 'tier': 4}

# --- 11b. Stacking Classifier ---
stacking_clf = StackingClassifier(
    estimators=[
        ('svm', SVC(kernel='rbf', C=10, gamma='scale', random_state=SEED, probability=True)),
        ('lda', LDA()),
        ('knn', KNeighborsClassifier(n_neighbors=3)),
    ],
    final_estimator=LogisticRegression(max_iter=2000, random_state=SEED),
    cv=3
)
acc, yp = evaluate_loocv(stacking_clf, X_pca_ens, y, "Stacking Ensemble")
all_results['Stacking'] = {'acc': acc, 'y_pred': yp, 'tier': 4}

# --- 11c. PLS-DA + SVM Voting ---
plsda_svm_voting = VotingClassifier(
    estimators=[
        ('plsda', PLSDAClassifier(n_components=best_pls_nc)),
        ('svm', SVC(kernel='rbf', C=10, gamma='scale', random_state=SEED, probability=True)),
        ('slda', LDA(solver='lsqr', shrinkage='auto')),
    ],
    voting='hard'
)
acc, yp = evaluate_loocv(plsda_svm_voting, X_scaled, y, "PLS-DA+SVM+SLDA Voting")
all_results['PLS+SVM+SLDA Vote'] = {'acc': acc, 'y_pred': yp, 'tier': 4}


# %%  [Section 12: Neural Networks (if TensorFlow available)]
if HAS_TF:
    print("\n" + "=" * 70)
    print("NEURAL NETWORKS (with Data Augmentation)")
    print("=" * 70)
    tf.random.set_seed(SEED)

    # Data augmentation function
    def augment_spectra(X, y, n_aug=30, noise_level=0.02):
        X_aug, y_aug = [X], [y]
        for _ in range(n_aug):
            noise = np.random.normal(0, noise_level, X.shape) * X.std(axis=0)
            X_aug.append(X + noise)
            y_aug.append(y)
        return np.vstack(X_aug), np.hstack(y_aug)

    # --- 12a. MLP ---
    print("\n  Training MLP with LOOCV...")
    loo = LeaveOneOut()
    mlp_preds = np.zeros(len(y), dtype=int)

    for train_idx, test_idx in loo.split(X_pca_ens):
        X_tr, X_te = X_pca_ens[train_idx], X_pca_ens[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        X_tr_aug, y_tr_aug = augment_spectra(X_tr, y_tr, n_aug=30)

        model = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(X_tr.shape[1],)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(n_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        model.fit(X_tr_aug, y_tr_aug, epochs=50, batch_size=32, verbose=0)
        mlp_preds[test_idx] = np.argmax(model.predict(X_te, verbose=0), axis=1)

    mlp_acc = accuracy_score(y, mlp_preds)
    print(f"  {'MLP (augmented)':30s} -> LOOCV Accuracy: {mlp_acc:.4f} ({mlp_acc*100:.1f}%)")
    all_results['MLP'] = {'acc': mlp_acc, 'y_pred': mlp_preds, 'tier': 5}

    # --- 12b. 1D-CNN ---
    print("  Training 1D-CNN with LOOCV...")
    X_cnn = X_best.copy()  # Use full wavelength axis
    scaler_cnn = StandardScaler()
    X_cnn_scaled = scaler_cnn.fit_transform(X_cnn)
    X_cnn_3d = X_cnn_scaled[:, :, np.newaxis]  # (n, 291, 1)

    cnn_preds = np.zeros(len(y), dtype=int)
    for train_idx, test_idx in loo.split(X_cnn_3d):
        X_tr, X_te = X_cnn_3d[train_idx], X_cnn_3d[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        # Augment
        X_tr_2d = X_tr.reshape(X_tr.shape[0], -1)
        X_aug_2d, y_aug = augment_spectra(X_tr_2d, y_tr, n_aug=30)
        X_tr_aug = X_aug_2d[:, :, np.newaxis]

        model = keras.Sequential([
            layers.Conv1D(32, 5, activation='relu', padding='same',
                         input_shape=(X_tr.shape[1], 1)),
            layers.MaxPooling1D(2),
            layers.Conv1D(64, 3, activation='relu', padding='same'),
            layers.GlobalAveragePooling1D(),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(n_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        model.fit(X_tr_aug, y_aug, epochs=50, batch_size=32, verbose=0)
        cnn_preds[test_idx] = np.argmax(model.predict(X_te, verbose=0), axis=1)

    cnn_acc = accuracy_score(y, cnn_preds)
    print(f"  {'1D-CNN (augmented)':30s} -> LOOCV Accuracy: {cnn_acc:.4f} ({cnn_acc*100:.1f}%)")
    all_results['1D-CNN'] = {'acc': cnn_acc, 'y_pred': cnn_preds, 'tier': 5}
else:
    print("\nNeural network section skipped (TensorFlow not available).")


# %%  [Section 13: Wavelength Importance Analysis]
print("\n" + "=" * 70)
print("WAVELENGTH IMPORTANCE (Random Forest)")
print("=" * 70)

# Train RF on full features (SG 1st deriv, scaled) to get feature importance
rf_importance = RandomForestClassifier(n_estimators=500, max_depth=5, random_state=SEED)
rf_importance.fit(X_scaled, y)
importances = rf_importance.feature_importances_

# Top 20 wavelengths
top_n = 20
top_idx = np.argsort(importances)[-top_n:][::-1]
top_wavelengths = wavelengths[top_idx]
top_importances = importances[top_idx]

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Full importance spectrum
axes[0].fill_between(wavelengths, importances, alpha=0.4, color='steelblue')
axes[0].plot(wavelengths, importances, 'b-', linewidth=0.8)
for w in top_wavelengths[:5]:
    axes[0].axvline(x=w, color='red', alpha=0.3, linestyle='--')
axes[0].set_xlabel("Wavelength (nm)"); axes[0].set_ylabel("Importance")
axes[0].set_title("Feature Importance Spectrum")

# Top 20 bar chart
axes[1].barh(range(top_n), top_importances[::-1], color='coral')
axes[1].set_yticks(range(top_n))
axes[1].set_yticklabels([f'{w} nm' for w in top_wavelengths[::-1]], fontsize=8)
axes[1].set_xlabel("Importance"); axes[1].set_title(f"Top {top_n} Discriminative Wavelengths")
plt.tight_layout(); plt.show()

print(f"Top 5 discriminative wavelengths: {top_wavelengths[:5]} nm")
print("Likely correspond to:")
print("  220-260 nm: Aromatic ring absorptions (gallic acid, ellagic acid)")
print("  260-280 nm: Phenolic hydroxyl transitions")
print("  300-340 nm: Conjugated carbonyl systems (flavonoids)")


# %%  [Section 14: FINAL COMPREHENSIVE COMPARISON]
print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

# Build results DataFrame
results_df = pd.DataFrame([
    {'Model': name, 'LOOCV Accuracy': info['acc'], 'Tier': info['tier'],
     'Accuracy %': f"{info['acc']*100:.1f}%"}
    for name, info in all_results.items()
]).sort_values('LOOCV Accuracy', ascending=False).reset_index(drop=True)

results_df.index += 1
results_df.index.name = 'Rank'
print(results_df.to_string())

# Visualization
tier_colors = {1: '#2196F3', 2: '#FF9800', 3: '#4CAF50', 4: '#9C27B0', 5: '#F44336'}
fig, ax = plt.subplots(figsize=(14, 6))
bars = ax.barh(range(len(results_df)), results_df['LOOCV Accuracy'].values,
               color=[tier_colors[t] for t in results_df['Tier'].values])
ax.set_yticks(range(len(results_df)))
ax.set_yticklabels(results_df['Model'].values, fontsize=9)
ax.set_xlabel("LOOCV Accuracy"); ax.set_title("All Models Ranked by Accuracy")
ax.set_xlim(0, 1.1)
for i, (bar, val) in enumerate(zip(bars, results_df['LOOCV Accuracy'].values)):
    ax.text(val + 0.01, i, f'{val*100:.1f}%', va='center', fontsize=8)

# Legend for tiers
tier_names = {1: 'Tier 1 (Benchmark)', 2: 'Tier 2 (Comparison)', 3: 'Tier 3 (Advanced)',
              4: 'Tier 4 (Ensemble)', 5: 'Tier 5 (Neural Net)'}
for t, c in tier_colors.items():
    if t in results_df['Tier'].values:
        ax.barh([], [], color=c, label=tier_names[t])
ax.legend(loc='lower right', fontsize=8)
ax.invert_yaxis()
plt.tight_layout(); plt.show()

# Best model confusion matrix
best_model_name = results_df.iloc[0]['Model']
best_y_pred = all_results[best_model_name]['y_pred']

fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y, best_y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
disp.plot(ax=ax, cmap='Blues', values_format='d')
ax.set_title(f"Confusion Matrix - {best_model_name} ({results_df.iloc[0]['Accuracy %']})")
plt.xticks(rotation=45, ha='right'); plt.tight_layout(); plt.show()

print(f"\nClassification Report - {best_model_name}:")
print(classification_report(y, best_y_pred, target_names=class_names))


# %%  [Section 15: Save Best Pipeline]
print("\n" + "=" * 70)
print("SAVING BEST MODEL PIPELINE")
print("=" * 70)

# Retrain best model on ALL data
# Determine which model to save
best_name = results_df.iloc[0]['Model']
print(f"Best model: {best_name}")

# Build and save the full pipeline
# Use SG 1st Derivative preprocessing (or best_pp_name)
# Scale -> PCA -> Best classifier

# Retrain scaler and PCA on full data
final_scaler = StandardScaler().fit(X_best)
X_final_scaled = final_scaler.transform(X_best)

final_pca = PCA(n_components=best_pca_lda_nc).fit(X_final_scaled)
X_final_pca = final_pca.transform(X_final_scaled)

# Determine which classifier to save based on best model
if 'PCA-LDA' in best_name:
    final_clf = LDA().fit(X_final_pca, y)
elif 'PLS-DA' in best_name:
    final_clf = PLSDAClassifier(n_components=best_pls_nc).fit(X_final_scaled, y)
elif 'SVM-RBF' in best_name:
    p = best_svm_rbf_params
    final_clf = SVC(kernel='rbf', C=p['C'], gamma=p['gamma'],
                    random_state=SEED, probability=True).fit(X_final_pca, y)
elif 'Voting' in best_name or 'Stacking' in best_name:
    # For ensemble, retrain the voting classifier
    final_clf = VotingClassifier(
        estimators=[
            ('svm', SVC(kernel='rbf', C=10, gamma='scale', random_state=SEED, probability=True)),
            ('lda', LDA()),
            ('knn', KNeighborsClassifier(n_neighbors=3)),
            ('rf', RandomForestClassifier(n_estimators=200, max_depth=5, random_state=SEED)),
        ], voting='soft'
    ).fit(X_final_pca, y)
else:
    # Default: train best performing classical model
    final_clf = SVC(kernel='rbf', C=10, gamma='scale',
                    random_state=SEED, probability=True).fit(X_final_pca, y)

# Save
import os
save_dir = os.path.join(os.path.dirname(os.path.abspath('.')), 'Model')
os.makedirs(save_dir, exist_ok=True)

joblib.dump(final_scaler, os.path.join(save_dir, 'scaler.pkl'))
joblib.dump(final_pca, os.path.join(save_dir, 'pca.pkl'))
joblib.dump(final_clf, os.path.join(save_dir, 'best_model.pkl'))
joblib.dump(le, os.path.join(save_dir, 'label_encoder.pkl'))

print(f"\nSaved to {save_dir}/:")
print(f"  scaler.pkl          (StandardScaler)")
print(f"  pca.pkl             (PCA n={best_pca_lda_nc})")
print(f"  best_model.pkl      ({best_name})")
print(f"  label_encoder.pkl   (LabelEncoder)")
print(f"\nBest preprocessing: {best_pp_name}")

print("\n" + "=" * 70)
print(f"PIPELINE COMPLETE - Best: {best_name} @ {results_df.iloc[0]['Accuracy %']}")
print("=" * 70)
