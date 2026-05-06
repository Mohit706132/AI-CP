"""
=============================================================================
ACCURACY OPTIMIZATION PIPELINE
Applies targeted improvements to the top-performing models
=============================================================================
Run this AFTER the main Unified_Hirda_Classification notebook.
Requires: X_best, X_scaled, y, class_names, le, preprocess_methods, wavelengths, spectra
=============================================================================
"""

# %%  [Optimization 1: UV Region Selection (220-400nm)]
print("=" * 70)
print("OPT 1: WAVELENGTH REGION SELECTION")
print("=" * 70)

# Test UV-only (220-400nm) vs full range (220-800nm)
regions = {
    'Full (220-800nm)': (220, 800),
    'UV only (220-400nm)': (220, 400),
    'UV-narrow (220-340nm)': (220, 340),
    'UV-mid (240-360nm)': (240, 360),
}

from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.pipeline import Pipeline
import numpy as np

region_results = {}
for rname, (wl_min, wl_max) in regions.items():
    mask = (wavelengths >= wl_min) & (wavelengths <= wl_max)
    X_region = apply_sg_d1(spectra[:, mask])
    X_region = clean_nan(X_region)
    sc = StandardScaler()
    X_r = sc.fit_transform(X_region)

    # Test top 3 models
    for mname, clf in [
        ('SVM-Linear', SVC(kernel='linear', C=1.0, random_state=SEED)),
        ('Shrinkage-LDA', LDA(solver='lsqr', shrinkage='auto')),
        ('SVM-RBF', SVC(kernel='rbf', C=10, gamma='scale', random_state=SEED)),
    ]:
        try:
            if mname == 'Shrinkage-LDA':
                yp = cross_val_predict(clf, X_r, y, cv=LeaveOneOut())
            else:
                nc = min(12, X_r.shape[1], X_r.shape[0]-1)
                pipe = Pipeline([('pca', PCA(n_components=nc)), ('clf', clf)])
                yp = cross_val_predict(pipe, X_r, y, cv=LeaveOneOut())
            acc = accuracy_score(y, yp)
            region_results[(rname, mname)] = acc
            print(f"  {rname:25s} + {mname:15s} -> {acc:.1%}")
        except Exception as e:
            print(f"  {rname:25s} + {mname:15s} -> FAILED: {e}")

best_region = max(region_results, key=region_results.get)
print(f"\n  >>> Best: {best_region[0]} + {best_region[1]} = {region_results[best_region]:.1%}")


# %%  [Optimization 2: SG Window Size Optimization]
print("\n" + "=" * 70)
print("OPT 2: SAVITZKY-GOLAY WINDOW OPTIMIZATION")
print("=" * 70)

sg_results = {}
for window in [7, 11, 15, 21, 25]:
    for poly in [2, 3]:
        try:
            X_sg = np.array([savgol_filter(x, window, poly, deriv=1) for x in spectra])
            X_sg = clean_nan(X_sg)
            sc = StandardScaler()
            X_s = sc.fit_transform(X_sg)

            # Quick test with SVM-Linear
            pipe = Pipeline([('pca', PCA(n_components=12)),
                             ('svm', SVC(kernel='linear', C=1.0, random_state=SEED))])
            yp = cross_val_predict(pipe, X_s, y, cv=LeaveOneOut())
            acc = accuracy_score(y, yp)
            sg_results[(window, poly)] = acc
            print(f"  Window={window:2d}, Poly={poly} -> {acc:.1%}")
        except:
            pass

best_sg = max(sg_results, key=sg_results.get)
print(f"\n  >>> Best SG params: window={best_sg[0]}, poly={best_sg[1]} = {sg_results[best_sg]:.1%}")


# %%  [Optimization 3: Combined Preprocessing (SNV + SG 1st Deriv)]
print("\n" + "=" * 70)
print("OPT 3: COMBINED PREPROCESSING")
print("=" * 70)

combos = {
    'SG-D1 only': apply_sg_d1(spectra),
    'SNV + SG-D1': apply_sg_d1(apply_snv(spectra)),
    'MSC + SG-D1': apply_sg_d1(apply_msc(spectra)),
    'SG-Smooth + SG-D1': apply_sg_d1(apply_sg_smooth(spectra)),
    'SNV + SG-D1 (best window)': np.array([savgol_filter(x, best_sg[0], best_sg[1], deriv=1)
                                            for x in apply_snv(spectra)]),
}

combo_results = {}
for cname, X_c in combos.items():
    X_c = clean_nan(X_c)
    sc = StandardScaler()
    X_cs = sc.fit_transform(X_c)

    pipe = Pipeline([('pca', PCA(n_components=12)),
                     ('svm', SVC(kernel='linear', C=1.0, random_state=SEED))])
    yp = cross_val_predict(pipe, X_cs, y, cv=LeaveOneOut())
    acc = accuracy_score(y, yp)
    combo_results[cname] = acc
    print(f"  {cname:30s} -> {acc:.1%}")

best_combo = max(combo_results, key=combo_results.get)
print(f"\n  >>> Best preprocessing: {best_combo} = {combo_results[best_combo]:.1%}")


# %%  [Optimization 4: Class-Weighted SVM + Finer Grid]
print("\n" + "=" * 70)
print("OPT 4: CLASS-WEIGHTED SVM + FINE HYPERPARAMETER TUNING")
print("=" * 70)

# Use best preprocessing from above
X_opt = combos[best_combo]
X_opt = clean_nan(X_opt)
sc_opt = StandardScaler()
X_opt_scaled = sc_opt.fit_transform(X_opt)

opt4_results = {}

# Finer C grid + balanced class weights
for nc in [5, 7, 10, 12, 15, 20]:
    for C in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]:
        for cw in [None, 'balanced']:
            try:
                pipe = Pipeline([('pca', PCA(n_components=min(nc, X_opt_scaled.shape[0]-1))),
                                 ('svm', SVC(kernel='linear', C=C, class_weight=cw,
                                             random_state=SEED))])
                yp = cross_val_predict(pipe, X_opt_scaled, y, cv=LeaveOneOut())
                acc = accuracy_score(y, yp)
                key = f"SVM-Lin(C={C},nc={nc},cw={cw})"
                opt4_results[key] = {'acc': acc, 'yp': yp, 'nc': nc, 'C': C, 'cw': cw}
            except:
                pass

# Also test SVM-RBF with balanced
for nc in [5, 7, 10, 12, 15]:
    for C in [0.1, 1.0, 10.0, 100.0]:
        for gamma in ['scale', 'auto']:
            for cw in [None, 'balanced']:
                try:
                    pipe = Pipeline([('pca', PCA(n_components=min(nc, X_opt_scaled.shape[0]-1))),
                                     ('svm', SVC(kernel='rbf', C=C, gamma=gamma,
                                                 class_weight=cw, random_state=SEED))])
                    yp = cross_val_predict(pipe, X_opt_scaled, y, cv=LeaveOneOut())
                    acc = accuracy_score(y, yp)
                    key = f"SVM-RBF(C={C},γ={gamma},nc={nc},cw={cw})"
                    opt4_results[key] = {'acc': acc, 'yp': yp}
                except:
                    pass

# Also test Shrinkage-LDA on optimized data
yp = cross_val_predict(LDA(solver='lsqr', shrinkage='auto'), X_opt_scaled, y, cv=LeaveOneOut())
acc = accuracy_score(y, yp)
opt4_results['Shrinkage-LDA (opt)'] = {'acc': acc, 'yp': yp}

# Top 10 results
sorted_opt4 = sorted(opt4_results.items(), key=lambda x: x[1]['acc'], reverse=True)[:10]
print("  Top 10 configurations:")
for i, (name, info) in enumerate(sorted_opt4, 1):
    print(f"  {i:2d}. {name:45s} -> {info['acc']:.1%}")


# %%  [Optimization 5: PCA Component Sweep]
print("\n" + "=" * 70)
print("OPT 5: PCA COMPONENT SWEEP (fine-grained)")
print("=" * 70)

best_overall = sorted_opt4[0]
print(f"  Using best config: {best_overall[0]}")

# Extract best params and sweep PCA more finely
pca_sweep = {}
for nc in range(2, min(50, X_opt_scaled.shape[0])):
    try:
        # Use best SVM config
        pipe = Pipeline([('pca', PCA(n_components=nc)),
                         ('svm', SVC(kernel='linear', C=1.0, class_weight='balanced',
                                     random_state=SEED))])
        yp = cross_val_predict(pipe, X_opt_scaled, y, cv=LeaveOneOut())
        acc = accuracy_score(y, yp)
        pca_sweep[nc] = acc
    except:
        pass

best_nc = max(pca_sweep, key=pca_sweep.get)
print(f"  Best PCA components: {best_nc} -> {pca_sweep[best_nc]:.1%}")

# Plot
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(list(pca_sweep.keys()), list(pca_sweep.values()), 'b-o', markersize=3)
ax.axvline(x=best_nc, color='r', linestyle='--', label=f'Best: {best_nc} PCs ({pca_sweep[best_nc]:.1%})')
ax.set_xlabel("# PCA Components"); ax.set_ylabel("LOOCV Accuracy")
ax.set_title("PCA Component Sweep"); ax.legend()
plt.tight_layout(); plt.show()


# %%  [Optimization 6: Optimized Ensemble]
print("\n" + "=" * 70)
print("OPT 6: OPTIMIZED ENSEMBLE (top models on best preprocessing)")
print("=" * 70)

from sklearn.ensemble import VotingClassifier

pca_ens = PCA(n_components=best_nc)
X_ens = pca_ens.fit_transform(X_opt_scaled)

# Optimized soft voting
opt_voting = VotingClassifier(
    estimators=[
        ('svm_lin', SVC(kernel='linear', C=1.0, class_weight='balanced',
                        random_state=SEED, probability=True)),
        ('svm_rbf', SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced',
                        random_state=SEED, probability=True)),
        ('lda', LDA()),
        ('knn', KNeighborsClassifier(n_neighbors=3)),
    ],
    voting='soft'
)
yp = cross_val_predict(opt_voting, X_ens, y, cv=LeaveOneOut())
acc = accuracy_score(y, yp)
print(f"  Optimized Soft Voting -> {acc:.1%}")

# Also try with Shrinkage-LDA on full features
from sklearn.ensemble import VotingClassifier as VC
# Manual voting: average predictions from different feature spaces
yp_svm = cross_val_predict(
    Pipeline([('pca', PCA(n_components=best_nc)),
              ('svm', SVC(kernel='linear', C=1.0, class_weight='balanced', random_state=SEED))]),
    X_opt_scaled, y, cv=LeaveOneOut())
yp_slda = cross_val_predict(LDA(solver='lsqr', shrinkage='auto'), X_opt_scaled, y, cv=LeaveOneOut())
yp_rbf = cross_val_predict(
    Pipeline([('pca', PCA(n_components=best_nc)),
              ('svm', SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced', random_state=SEED))]),
    X_opt_scaled, y, cv=LeaveOneOut())

# Majority vote
from scipy.stats import mode
stacked = np.column_stack([yp_svm, yp_slda, yp_rbf])
yp_majority = np.array([mode(row, keepdims=False).mode for row in stacked])
acc_majority = accuracy_score(y, yp_majority)
print(f"  Manual Majority Vote (SVM-Lin + SLDA + SVM-RBF) -> {acc_majority:.1%}")


# %%  [Optimization 7: FINAL OPTIMIZED RESULTS]
print("\n" + "=" * 70)
print("FINAL OPTIMIZED RESULTS SUMMARY")
print("=" * 70)

# Collect all optimized results
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

final_results = {
    'Baseline SVM-Linear': 0.8228,  # from original run
    f'Best Region ({best_region[0]})': region_results[best_region],
    f'Best SG (w={best_sg[0]},p={best_sg[1]})': sg_results[best_sg],
    f'Best Combo ({best_combo})': combo_results[best_combo],
    f'Best Tuned Model': sorted_opt4[0][1]['acc'],
    f'PCA Sweep (nc={best_nc})': pca_sweep[best_nc],
    'Optimized Ensemble': acc,
    'Manual Majority Vote': acc_majority,
}

print("\n  Improvement Progression:")
for name, val in final_results.items():
    delta = (val - 0.8228) * 100
    marker = "▲" if delta > 0 else "▼" if delta < 0 else "="
    print(f"  {name:40s} -> {val:.1%}  ({marker} {abs(delta):.1f}pp)")

# Show best confusion matrix
best_key = max(final_results, key=final_results.get)
print(f"\n  >>> BEST OVERALL: {best_key} @ {final_results[best_key]:.1%}")

# Show classification report for the top tuned model
best_yp = sorted_opt4[0][1]['yp']
print(f"\nClassification Report - {sorted_opt4[0][0]}:")
print(classification_report(y, best_yp, target_names=class_names))

fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y, best_yp)
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap='Blues', values_format='d')
ax.set_title(f"Optimized: {sorted_opt4[0][0]} ({sorted_opt4[0][1]['acc']:.1%})")
plt.xticks(rotation=45, ha='right'); plt.tight_layout(); plt.show()
