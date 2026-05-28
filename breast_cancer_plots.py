# -*- coding: utf-8 -*-
"""
Visualisations — Patrício et al. (2018) replication
Run after breast_cancer_analysis_clean.py (which produces mccv_results.pkl).

Generates publication-quality figures equivalent to the paper:
    fig2_radial_profile.png       — Figure 2 (radial chart of medians)
    fig3_roc_lr.png               — Figure 3 (Logistic Regression best/worst ROC)
    fig4_roc_rf.png               — Figure 4 (Random Forest best/worst ROC)
    fig5_roc_svm.png              — Figure 5 (SVM best/worst ROC)
    fig_variable_importance.png   — Random Forest Gini importance (supplementary)
    fig_auc_heatmap.png           — Mean AUC across classifier × variable-set (supplementary)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

try:
    from ucimlrepo import fetch_ucirepo
except ImportError:
    raise ImportError("pip install ucimlrepo")


# ---- Global matplotlib style ----
plt.rcParams.update({
    'font.family':     'DejaVu Sans',
    'font.size':        11,
    'axes.titlesize':   12,
    'axes.titleweight': 'bold',
    'axes.labelsize':   11,
    'axes.edgecolor':   '#333333',
    'axes.linewidth':   1.0,
    'xtick.labelsize':  10,
    'ytick.labelsize':  10,
    'legend.fontsize':  10,
    'legend.frameon':   False,
    'figure.dpi':       110,
    'savefig.dpi':      200,
    'savefig.bbox':     'tight',
})

RANDOM_SEED = 42


# =============================================================================
# Load data and analysis results
# =============================================================================
print("Loading data and saved MCCV results...")
dataset = fetch_ucirepo(id=451)
X_raw = dataset.data.features
y_raw = dataset.data.targets

df = X_raw.copy()
df['Classification'] = y_raw.values.ravel()
df = df.dropna().reset_index(drop=True)
df['label'] = (df['Classification'] == 2).astype(int)

FEATURES_ALL = ['Age', 'BMI', 'Glucose', 'Insulin', 'HOMA',
                'Leptin', 'Adiponectin', 'Resistin', 'MCP.1']
PAPER_ORDER  = ['Glucose', 'Resistin', 'Age', 'BMI', 'HOMA',
                'Leptin', 'Insulin', 'Adiponectin', 'MCP.1']

X = df[FEATURES_ALL]
y = df['label'].values
controls = df[df['label'] == 0]
patients = df[df['label'] == 1]

with open('mccv_results.pkl', 'rb') as f:
    saved = pickle.load(f)
all_results = saved['results']
importance  = saved['importance']


# =============================================================================
# FIGURE 2 — Radial chart (Patient vs Control profile)
#   NOTE: Paper's Figure 2 caption says "median values" but the R source code
#   (Additional file 1) uses median+IQR ONLY for Age and mean+SD for every other
#   variable (BMI, Glucose, Insulin, HOMA, Leptin, Adiponectin, Resistin, MCP-1).
#   We mirror this hybrid behavior so the radial profile reproduces Figure 2
#   exactly (Patient Age ≈ 0.82, MCP-1 control ≈ 0.89).
# =============================================================================
print("Figure 2: radial profile (Age=median, rest=mean, matching paper R script)...")

display_vars = ['Age', 'BMI', 'Glucose', 'Insulin', 'HOMA',
                'Leptin', 'Adiponectin', 'Resistin', 'MCP.1']

def paper_center(group):
    """Median for Age (paper R code line for Age), mean for all other variables."""
    result = {}
    for v in display_vars:
        result[v] = group[v].median() if v == 'Age' else group[v].mean()
    return pd.Series(result)

p_center = paper_center(patients)
c_center = paper_center(controls)
max_center = pd.concat([p_center, c_center], axis=1).max(axis=1)
p_norm = (p_center / max_center).tolist()
c_norm = (c_center / max_center).tolist()

N = len(display_vars)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]
p_norm += p_norm[:1]
c_norm += c_norm[:1]

fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))
ax.set_theta_offset(np.pi / 2)
ax.set_theta_direction(-1)
ax.plot(angles, c_norm, marker='o', linewidth=2.0, color='#2c3e50', label='Controls')
ax.fill(angles, c_norm, alpha=0.10, color='#2c3e50')
ax.plot(angles, p_norm, marker='s', linewidth=2.0, color='#c0392b', label='Patients')
ax.fill(angles, p_norm, alpha=0.10, color='#c0392b')
ax.set_xticks(angles[:-1])
ax.set_xticklabels(display_vars, size=11, fontweight='bold')
ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], size=9, color='#666666')
ax.grid(color='#cccccc', linestyle='--', linewidth=0.7, alpha=0.7)
ax.set_title('Figure 2. Profiles of patients and controls\n'
             '(median values, scaled by the maximum across groups)',
             pad=22)
ax.legend(loc='upper right', bbox_to_anchor=(1.20, 1.10))
plt.savefig('fig2_radial_profile.png')
plt.close()
print("  -> fig2_radial_profile.png")


# =============================================================================
# Helper: best/worst ROC across 500 MCCV iterations for a classifier
#   Re-runs the iterations to obtain the per-iter ROC curves (only the curves
#   are not stored in mccv_results.pkl; AUCs are). Uses paper methodology:
#   train ratio = 0.7, seed = iteration index, no extra scaling for LR/RF,
#   StandardScaler+SVC for SVM (mirrors e1071 scale=TRUE).
# =============================================================================
print("Figures 3/4/5: per-classifier ROC curves on V1-V4...")

best_features = ['Glucose', 'Resistin', 'Age', 'BMI']
X_best = df[best_features].values


def paper_splitter(X_arr, y_arr, train_ratio, rng):
    pat = np.where(y_arr == 1)[0]
    ctrl = np.where(y_arr == 0)[0]
    np_train = int(round(len(pat) * train_ratio))
    nc_train = int(round(len(ctrl) * train_ratio))
    p = rng.permutation(pat)
    c = rng.permutation(ctrl)
    return (np.concatenate([p[:np_train], c[:nc_train]]),
            np.concatenate([p[np_train:], c[nc_train:]]))


def get_best_worst_roc(clf_factory, n_iter=500, train_ratio=0.7):
    results = []
    n_features = X_best.shape[1]
    for it in range(1, n_iter + 1):
        rng = np.random.RandomState(it)
        tr, te = paper_splitter(X_best, y, train_ratio, rng)
        Xtr, ytr = X_best[tr], y[tr]
        Xte, yte = X_best[te], y[te]
        clf = (clf_factory(n_features) if clf_factory.__name__ == 'make_svm'
               else clf_factory())
        clf.fit(Xtr, ytr)
        scores = clf.predict_proba(Xte)[:, 1]
        if len(np.unique(yte)) < 2:
            continue
        auc = roc_auc_score(yte, scores)
        fpr, tpr, _ = roc_curve(yte, scores)
        results.append({'auc': auc, 'fpr': fpr, 'tpr': tpr})
    results.sort(key=lambda r: r['auc'])
    return results[-1], results[0]


def make_lr():
    return LogisticRegression(penalty=None, solver='lbfgs',
                              max_iter=1000, random_state=1)

def make_rf():
    return RandomForestClassifier(n_estimators=500, max_features='sqrt',
                                   random_state=1)

def make_svm(n_features):
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', gamma=1.0 / n_features, C=1.0,
                    probability=True, random_state=1)),
    ])


def plot_roc_pair(best_m, worst_m, classifier_label, filename, figure_label):
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot(best_m['fpr'],  best_m['tpr'],
            marker='o', linestyle='-', color='#e08283', markersize=5,
            linewidth=1.6, label=f"Best (AUC = {best_m['auc']:.2f})")
    ax.plot(worst_m['fpr'], worst_m['tpr'],
            marker='^', linestyle='-', color='#16a085', markersize=5,
            linewidth=1.6, label=f"Worst (AUC = {worst_m['auc']:.2f})")
    ax.plot([0, 1], [0, 1], linestyle='--', color='#888888', linewidth=0.9)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.set_xlabel('1 - Specificity')
    ax.set_ylabel('Sensitivity')
    ax.set_title(f"{figure_label}. {classifier_label} models on V1-V4\n"
                 f"(Glucose, Resistin, Age, BMI) — best and worst over 500 MCCV runs")
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.25)
    plt.savefig(filename)
    plt.close()


for clf_factory, label, fname, fig_label in [
    (make_lr,  'Logistic Regression', 'fig3_roc_lr.png',  'Figure 3'),
    (make_rf,  'Random Forest',       'fig4_roc_rf.png',  'Figure 4'),
    (make_svm, 'Support Vector Machine', 'fig5_roc_svm.png', 'Figure 5'),
]:
    print(f"  {label}...")
    best_m, worst_m = get_best_worst_roc(clf_factory, n_iter=500)
    plot_roc_pair(best_m, worst_m, label, fname, fig_label)
    print(f"    -> {fname}")


# =============================================================================
# Supplementary: Variable importance (paper-cited order)
# =============================================================================
print("Variable importance bar chart...")

imp_series = pd.Series(importance).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8.5, 5.5))
colors = ['#c0392b' if f in best_features else '#95a5a6' for f in imp_series.index]
bars = ax.barh(imp_series.index, imp_series.values,
               color=colors, edgecolor='white', linewidth=0.8)
for bar, val in zip(bars, imp_series.values):
    ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2,
            f'{val:.3f}', va='center', ha='left', fontsize=9, color='#333333')

ax.set_xlabel('Mean decrease in node impurity (Gini)')
ax.set_title('Random Forest variable importance\n'
             '(red bars = predictors retained in the best 4-variable model)',
             pad=14)
ax.grid(axis='x', alpha=0.25)
ax.legend(handles=[
    mpatches.Patch(color='#c0392b', label='Used in best model'),
    mpatches.Patch(color='#95a5a6', label='Other variables'),
], loc='lower right')
plt.savefig('fig_variable_importance.png')
plt.close()
print("  -> fig_variable_importance.png")


# =============================================================================
# Supplementary: AUC heatmap (Table 4 visualisation)
# =============================================================================
print("AUC heatmap...")

var_names = list(all_results.keys())
clf_names = ['LR', 'RF', 'SVM']

mean_auc = np.zeros((len(var_names), len(clf_names)))
ci_text  = np.empty((len(var_names), len(clf_names)), dtype=object)
from scipy.stats import norm as _norm
def _ci(arr, n=500):
    m, s = arr.mean(), arr.std(ddof=1)
    half = _norm.ppf(0.975) * np.sqrt(s / n)
    return m - half, m + half

for i, vn in enumerate(var_names):
    for j, cn in enumerate(clf_names):
        arr = all_results[vn][cn]['aucs']
        mean_auc[i, j] = arr.mean()
        lo, hi = _ci(arr, n=500)
        ci_text[i, j] = f"{mean_auc[i, j]:.2f}\n[{lo:.2f}, {hi:.2f}]"

fig, ax = plt.subplots(figsize=(7.5, 5.5))
im = ax.imshow(mean_auc, cmap='RdYlGn', vmin=0.70, vmax=0.92, aspect='auto')
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Mean AUC')
cbar.outline.set_linewidth(0.6)

ax.set_xticks(range(len(clf_names))); ax.set_yticks(range(len(var_names)))
ax.set_xticklabels(clf_names, fontweight='bold')
ax.set_yticklabels(var_names)
ax.set_xlabel('Classifier'); ax.set_ylabel('Variable set')
ax.set_title('Mean AUC across variable sets and classifiers\n'
             '(cell shows mean AUC; brackets show paper-formula 95% CI)',
             pad=14)

for i in range(len(var_names)):
    for j in range(len(clf_names)):
        ax.text(j, i, ci_text[i, j], ha='center', va='center', fontsize=8.5,
                color='black' if mean_auc[i, j] < 0.85 else 'white')

best_i = var_names.index('V1-V4'); best_j = clf_names.index('SVM')
ax.add_patch(plt.Rectangle((best_j - 0.5, best_i - 0.5), 1, 1,
                            fill=False, edgecolor='#1f3a93', linewidth=2.5))
ax.text(best_j, best_i - 0.55, 'Best model',
        ha='center', va='bottom', color='#1f3a93', fontsize=9, fontweight='bold')

plt.savefig('fig_auc_heatmap.png')
plt.close()
print("  -> fig_auc_heatmap.png")

print("\nAll figures generated.")
