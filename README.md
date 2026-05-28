# Breast Cancer Coimbra — Python 1:1 Replication of Patrício et al. (2018)

A faithful Python port of the R-based pipeline published in:

> Patrício M., Pereira J., Crisóstomo J., Matafome P., Gomes M., Seiça R., Caramelo F.
> **Using Resistin, glucose, age and BMI to predict the presence of breast cancer.**
> *BMC Cancer* 18:29 (2018). doi:10.1186/s12885-017-3877-1

The original analysis was implemented in R (additional file 1 of the paper). This repository reproduces the same pipeline in Python, matching the published Tables 3 and 4 to within ±0.005 in 95% confidence-interval bounds.

## Data

- **UCI Breast Cancer Coimbra dataset** (UCI ML Repository id = 451), fetched via the `ucimlrepo` package.
- 116 participants (64 with breast cancer, 52 healthy controls).
- 9 features: Age, BMI, Glucose, Insulin, HOMA, Leptin, Adiponectin, Resistin, MCP-1.
- The dataset deposited on UCI is already pre-filtered (no BMI > 40 cases). No additional filter is required.

## Pipeline (exactly mirrors the paper's R script)

| Step | Output | Paper reference |
|------|--------|-----------------|
| Mann–Whitney U on each variable | Table 1: median [Q1, Q3] + p-value | Table 1 |
| Univariate AUC with DeLong 95% CI (pROC equivalent) | Table 3 | Table 3 |
| Random Forest Gini importance from a single fit | Variable ranking | Section 4a |
| Monte Carlo Cross-Validation, 500 iter., per-class 70/30 stratified split, `seed = iteration index` | Table 4 with paper's 95% CI formula | Table 4 |
| Radial profile of patient vs. control medians | Figure 2 |
| Best / worst ROC for LR, RF and SVM on V1-V4 | Figures 3, 4 and 5 |

### Classifier configuration (e1071 / randomForest defaults)

| Classifier | Configuration | Notes |
|-----------|---------------|-------|
| Logistic Regression | `LogisticRegression(penalty=None, solver='lbfgs')` | Unregularised GLM (matches `glm(family=binomial)`) |
| Random Forest | `RandomForestClassifier(n_estimators=500, max_features='sqrt')` | Matches `randomForest()` defaults |
| Support Vector Machine | `StandardScaler` → `SVC(kernel='rbf', gamma=1/n_features, C=1, probability=True)` | StandardScaler mirrors `e1071::svm`'s `scale=TRUE` default; gamma = 1/p matches e1071's default |

### 95% CI formula (verbatim from paper's R script)

> `mean(X) ± qnorm(0.975) * sqrt(sd(X) / n_iterations)`

Replicated unchanged. (For discussion of why this expression is non-standard, see the project report.)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\Activate.ps1       # Windows PowerShell
pip install -r requirements.txt
```

## Usage

```bash
python breast_cancer_analysis_clean.py    # produces Tables 1, 3, 4 + mccv_results.pkl
python breast_cancer_plots.py             # produces all six figures
```

The plots script depends on `mccv_results.pkl` produced by the analysis script.

## Files

- `breast_cancer_analysis_clean.py` — descriptive stats, univariate ROC, RF Gini importance, MCCV pipeline.
- `breast_cancer_plots.py` — figure generation.
- `mccv_results.pkl` — cached MCCV outputs (per-iteration AUC / sens / spec / acc / PPV / NPV arrays for every classifier × variable set).
- `fig2_radial_profile.png` — Figure 2 equivalent.
- `fig3_roc_lr.png` — Figure 3 equivalent (Logistic Regression).
- `fig4_roc_rf.png` — Figure 4 equivalent (Random Forest).
- `fig5_roc_svm.png` — Figure 5 equivalent (Support Vector Machine).
- `fig_variable_importance.png` — RF Gini importance bar chart (supplementary).
- `fig_auc_heatmap.png` — mean AUC heatmap across classifier × variable set (supplementary).

## Numerical agreement with the paper

Best model — SVM with (Glucose, Resistin, Age, BMI):

| Metric | Paper | This replication |
|--------|-------|------------------|
| AUC 95% CI | [0.866, 0.905] | [0.864, 0.903] |
| Sensitivity 95% CI | [0.822, 0.875] | [0.824, 0.877] |
| Specificity 95% CI | [0.845, 0.897] | [0.843, 0.896] |
| Mean AUC | ~0.89 | 0.884 |

Top-4 ranked variables (Glucose > Resistin > Age > BMI) and all univariate AUC values match the paper exactly. The 6th and 7th positions of the variable-importance ranking (Insulin / Leptin) swap between the paper and this replication — this is a known stochastic effect of single-fit Random Forest importance on this small dataset and does not affect the best-model selection.

## Reproducibility

Per-iteration randomness is controlled by `seed = iteration_index` (matching `set.seed(iterationindex)` in the paper's R script). Re-running both scripts on the same Python environment should yield identical numbers up to platform-specific BLAS differences.
