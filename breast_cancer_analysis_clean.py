# -*- coding: utf-8 -*-
"""
Breast Cancer Prediction — Patricio et al. (2018) Replication
Using Resistin, Glucose, Age and BMI to predict the presence of breast cancer
BMC Cancer 18:29, doi:10.1186/s12885-017-3877-1

EXACT 1:1 PORT OF PAPER'S R SCRIPT (Additional file 1):
  - No BMI filter (UCI dataset is already pre-filtered, n=116)
  - Train ratio 0.7 with per-class stratified split, sizes round(n_class * 0.7)
  - set.seed(iteration_index) — different seed per iteration
  - LR: unregularized binomial GLM (penalty=None)
  - RF: ntree=500 (randomForest default), no feature scaling
  - SVM (e1071 defaults): kernel=rbf, gamma=1/n_features, C=1, probability=True
    (Platt scaling) — NO HYPERPARAMETER TUNING
  - SVM is wrapped in a StandardScaler Pipeline because e1071's svm() scales
    its inputs by default (scale=TRUE) while sklearn's SVC does not. LR and RF
    do not scale (matches e1071/randomForest behavior).
  - Variable importance: single randomForest fit on full data (type="Gini")
  - 95% CI formula (paper's exact, non-standard):
        mean ± qnorm(0.975) * sqrt(sd(X) / n_iter)
  - Univariate ROC: direction='auto' (always AUC ≥ 0.5), DeLong 95% CI
  - Youden index for sens/spec cutoff
"""

import numpy as np
import pandas as pd
import pickle
from scipy import stats
from scipy.stats import mannwhitneyu, norm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

try:
    from ucimlrepo import fetch_ucirepo
except ImportError:
    raise ImportError("Please run: pip install ucimlrepo")


# =============================================================================
# SECTION 1: LOAD DATA  (no BMI filter; paper data is already pre-filtered)
# =============================================================================
print("=" * 60)
print("SECTION 1: LOADING DATA")
print("=" * 60)

dataset = fetch_ucirepo(id=451)
X_raw = dataset.data.features
y_raw = dataset.data.targets

df = X_raw.copy()
df['Classification'] = y_raw.values.ravel()
df = df.dropna().reset_index(drop=True)

n_controls = (df['Classification'] == 1).sum()
n_patients = (df['Classification'] == 2).sum()
print(f"Total: {len(df)} | controls (1): {n_controls} | patients (2): {n_patients}")

FEATURES_ALL = ['Age', 'BMI', 'Glucose', 'Insulin', 'HOMA',
                'Leptin', 'Adiponectin', 'Resistin', 'MCP.1']
# Paper R code uses 1=control, 2=patient. We keep label=1 for patient (positive class).
df['label'] = (df['Classification'] == 2).astype(int)
y = df['label'].values


# =============================================================================
# SECTION 2: TABLE 1 — descriptive stats (median [Q1-Q3] + Mann-Whitney p)
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 2: TABLE 1 — Descriptive statistics")
print("=" * 60)

ctrl_df = df[df['label'] == 0]
pat_df  = df[df['label'] == 1]

print(f"\n{'Variable':<14} {'Patient med [Q1-Q3]':<26} "
      f"{'Control med [Q1-Q3]':<26} {'p-value':<10}")
print("-" * 80)

for var in FEATURES_ALL:
    pv = pat_df[var].dropna()
    cv = ctrl_df[var].dropna()
    _, p_val = mannwhitneyu(pv, cv, alternative='two-sided')
    print(f"{var:<14} "
          f"{pv.median():>6.1f} [{pv.quantile(.25):>5.1f}, {pv.quantile(.75):>6.1f}]   "
          f"{cv.median():>6.1f} [{cv.quantile(.25):>5.1f}, {cv.quantile(.75):>6.1f}]   "
          f"{p_val:.4f}")


# =============================================================================
# SECTION 3: TABLE 3 — Univariate AUC with DeLong 95% CI
#   Mirrors pROC's roc()+ci(): direction='auto' (AUC ≥ 0.5), DeLong variance.
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 3: TABLE 3 — Univariate ROC analysis")
print("=" * 60)


def _delong_var(y_true, scores):
    """DeLong variance of AUC (Sun & Xu 2014 fast algorithm; equivalent to pROC::ci)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    m, n = len(pos), len(neg)

    # Mid-ranks
    def midrank(x):
        order = np.argsort(x, kind='mergesort')
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(len(x))
        # Average ties
        sorted_x = x[order]
        i = 0
        while i < len(x):
            j = i
            while j < len(x) and sorted_x[j] == sorted_x[i]:
                j += 1
            avg = (i + j - 1) / 2.0
            for k in range(i, j):
                ranks[order[k]] = avg
            i = j
        return ranks + 1  # 1-based

    tx = midrank(pos)
    ty = midrank(neg)
    tz = midrank(np.concatenate([pos, neg]))
    auc = (tz[:m].sum() / (m * n)) - (m + 1) / (2.0 * n)

    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    s01 = np.var(v01, ddof=1)
    s10 = np.var(v10, ddof=1)
    var = s01 / m + s10 / n
    return auc, var


def auc_with_delong_ci(y_true, scores, ci=0.95):
    """Returns (auc_point, lower, upper) with direction='auto' (AUC ≥ 0.5)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    raw_auc = roc_auc_score(y_true, scores)
    if raw_auc < 0.5:
        scores = -scores  # pROC direction='auto' equivalent
    auc, var = _delong_var(y_true, scores)
    z = norm.ppf((1 + ci) / 2)
    se = np.sqrt(max(var, 0))
    return auc, max(auc - z * se, 0.0), min(auc + z * se, 1.0), scores


def youden_sens_spec(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores)
    k = int(np.argmax(tpr - fpr))
    return tpr[k], 1 - fpr[k]


print(f"\n{'Variable':<14} {'AUC':>6}  {'95% CI':<18}  {'Sens%':>6} {'Spec%':>6}")
print("-" * 60)

for var in FEATURES_ALL:
    sc = df[var].values.astype(float)
    auc, lo, hi, sc_dir = auc_with_delong_ci(y, sc)
    if lo > 0.5:
        s, sp = youden_sens_spec(y, sc_dir)
        s_str, sp_str = f"{s*100:.0f}", f"{sp*100:.0f}"
    else:
        s_str, sp_str = "-", "-"
    print(f"{var:<14} {auc:>6.2f}  [{lo:.2f}, {hi:.2f}]{'':<5}  "
          f"{s_str:>6} {sp_str:>6}")


# =============================================================================
# SECTION 4: VARIABLE IMPORTANCE (single RF fit on full data, like the R code)
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 4: Variable importance (RF Gini, single fit)")
print("=" * 60)

rf_full = RandomForestClassifier(n_estimators=500, random_state=1)
rf_full.fit(df[FEATURES_ALL].values, y)
imp = pd.Series(rf_full.feature_importances_, index=FEATURES_ALL)
imp_sorted = imp.sort_values(ascending=False)
print("\nGini importance (paper Section 4a):")
for rank, (feat, val) in enumerate(imp_sorted.items(), 1):
    print(f"  {rank}. {feat:<14} {val:.4f}")

# Paper-ordered importance (used to define V1-V9 in subset experiments)
PAPER_ORDER = ['Glucose', 'Resistin', 'Age', 'BMI', 'HOMA',
               'Leptin', 'Insulin', 'Adiponectin', 'MCP.1']


# =============================================================================
# SECTION 5: MCCV — exact paper methodology
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 5: Monte Carlo CV (500 iter., paper R-script port)")
print("=" * 60)


def paper_splitter(X_arr, y_arr, train_ratio, rng):
    """Mirrors splitter.R: per-class round(n * train_ratio) without replacement."""
    pat_idx = np.where(y_arr == 1)[0]
    ctrl_idx = np.where(y_arr == 0)[0]
    n_pat_train  = int(round(len(pat_idx)  * train_ratio))
    n_ctrl_train = int(round(len(ctrl_idx) * train_ratio))
    pat_perm  = rng.permutation(pat_idx)
    ctrl_perm = rng.permutation(ctrl_idx)
    train = np.concatenate([pat_perm[:n_pat_train],  ctrl_perm[:n_ctrl_train]])
    test  = np.concatenate([pat_perm[n_pat_train:],  ctrl_perm[n_ctrl_train:]])
    return train, test


def make_lr():
    # glm(family='binomial') is unregularized → penalty=None in sklearn
    return LogisticRegression(penalty=None, solver='lbfgs',
                               max_iter=1000, random_state=1)

def make_rf():
    # R's randomForest default: ntree=500, mtry=floor(sqrt(p)) (sklearn 'sqrt')
    return RandomForestClassifier(n_estimators=500, max_features='sqrt',
                                   random_state=1)

def make_svm(n_features):
    # e1071 svm() defaults: kernel='radial', gamma=1/ncol, cost=1,
    # scale=TRUE (mean/SD per column, FIT ON TRAIN, applied to test) — sklearn
    # SVC does NOT scale by default, so we wrap in a Pipeline to mirror e1071.
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', gamma=1.0 / n_features, C=1.0,
                    probability=True, random_state=1)),
    ])


def monte_carlo_cv(X_data, y_data, classifier_factory, n_iter=500,
                   train_ratio=0.7):
    aucs, accs, senss, specs, ppvs, npvs = [], [], [], [], [], []
    X_arr = X_data if isinstance(X_data, np.ndarray) else X_data.values
    y_arr = y_data if isinstance(y_data, np.ndarray) else np.asarray(y_data)
    n_features = X_arr.shape[1]

    for it in range(1, n_iter + 1):
        rng = np.random.RandomState(it)     # set.seed(iterationindex)
        train_idx, test_idx = paper_splitter(X_arr, y_arr, train_ratio, rng)

        Xtr, ytr = X_arr[train_idx], y_arr[train_idx]
        Xte, yte = X_arr[test_idx],  y_arr[test_idx]

        clf = (classifier_factory(n_features)
               if classifier_factory is make_svm
               else classifier_factory())
        clf.fit(Xtr, ytr)
        scores = clf.predict_proba(Xte)[:, 1]

        if len(np.unique(yte)) < 2:
            continue

        auc = roc_auc_score(yte, scores)
        fpr, tpr, thr = roc_curve(yte, scores)
        k = int(np.argmax(tpr - fpr))
        sens = tpr[k]; spec = 1 - fpr[k]
        threshold = thr[k]
        pred_pos = scores >= threshold
        tp = int(((yte == 1) & pred_pos).sum())
        fp = int(((yte == 0) & pred_pos).sum())
        tn = int(((yte == 0) & ~pred_pos).sum())
        fn = int(((yte == 1) & ~pred_pos).sum())
        acc = (tp + tn) / max(tp + fp + tn + fn, 1)
        ppv = tp / max(tp + fp, 1)
        npv = tn / max(tn + fn, 1)

        aucs.append(auc); accs.append(acc)
        senss.append(sens); specs.append(spec)
        ppvs.append(ppv); npvs.append(npv)

    return {
        'aucs':  np.asarray(aucs),
        'accs':  np.asarray(accs),
        'senss': np.asarray(senss),
        'specs': np.asarray(specs),
        'ppvs':  np.asarray(ppvs),
        'npvs':  np.asarray(npvs),
    }


def paper_ci(arr, n_iter):
    """Paper's exact formula:  mean ± qnorm(0.975) * sqrt(sd / n_iter)."""
    arr = np.asarray(arr, dtype=float)
    m, s = arr.mean(), arr.std(ddof=1)
    half = norm.ppf(0.975) * np.sqrt(s / n_iter)
    return m - half, m + half


variable_sets = {
    'V1-V2': PAPER_ORDER[:2],   # Glucose, Resistin
    'V1-V3': PAPER_ORDER[:3],
    'V1-V4': PAPER_ORDER[:4],
    'V1-V5': PAPER_ORDER[:5],
    'V1-V6': PAPER_ORDER[:6],
    'V1-V9': PAPER_ORDER[:9],
}
classifier_factories = {'LR': make_lr, 'RF': make_rf, 'SVM': make_svm}

all_results = {}
for var_name, var_list in variable_sets.items():
    all_results[var_name] = {}
    X_sub = df[var_list].values
    for clf_name, factory in classifier_factories.items():
        print(f"  {var_name} | {clf_name} ...", end=' ', flush=True)
        res = monte_carlo_cv(X_sub, y, factory, n_iter=500, train_ratio=0.7)
        all_results[var_name][clf_name] = res
        lo, hi = paper_ci(res['aucs'], 500)
        print(f"AUC = [{lo:.2f}, {hi:.2f}]  (mean {res['aucs'].mean():.3f})")


# =============================================================================
# SECTION 6: Print Table 4 in paper's exact format and CI
# =============================================================================
print("\n" + "=" * 90)
print("TABLE 4 — Multivariate results (paper's 95% CI formula)")
print("=" * 90)
print(f"{'':10}{'':14}{'LR':^22}{'RF':^22}{'SVM':^22}")
print("-" * 90)

for var_name in variable_sets:
    for metric_name, key in [('AUC', 'aucs'),
                              ('Sensitivity', 'senss'),
                              ('Specificity', 'specs')]:
        row = f"{var_name:<10}{metric_name:<14}"
        for clf_name in ['LR', 'RF', 'SVM']:
            arr = all_results[var_name][clf_name][key]
            lo, hi = paper_ci(arr, 500)
            row += f"[{lo:.2f}, {hi:.2f}]{'':<8}"
        print(row)
    print()

best = all_results['V1-V4']['SVM']
lo_a, hi_a = paper_ci(best['aucs'],  500)
lo_s, hi_s = paper_ci(best['senss'], 500)
lo_p, hi_p = paper_ci(best['specs'], 500)
print("=" * 60)
print("BEST MODEL: SVM + (Glucose, Resistin, Age, BMI)")
print(f"  AUC 95% CI:         [{lo_a:.3f}, {hi_a:.3f}]   (paper: [0.866, 0.905])")
print(f"  Sensitivity 95% CI: [{lo_s:.3f}, {hi_s:.3f}]   (paper: [0.822, 0.875])")
print(f"  Specificity 95% CI: [{lo_p:.3f}, {hi_p:.3f}]   (paper: [0.845, 0.897])")
print(f"  Mean AUC = {best['aucs'].mean():.3f}")
print("=" * 60)


# =============================================================================
# SAVE
# =============================================================================
with open('mccv_results.pkl', 'wb') as f:
    pickle.dump({
        'results': all_results,
        'importance': imp.to_dict(),
        'paper_order': PAPER_ORDER,
        'features_all': FEATURES_ALL,
    }, f)
print("\nResults saved to mccv_results.pkl")
print("Next: python3 breast_cancer_plots.py")
