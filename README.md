<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.2%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/Status-Complete-2ecc71?style=flat-square" alt="Status"/>
  <img src="https://img.shields.io/badge/License-MIT-blue?style=flat-square" alt="License"/>
</p>

# 🫀 Assessment of Risk Factors of Coronary Heart Events Using Data Mining with Decision Trees

> A production-quality, end-to-end data mining project that leverages decision tree-based machine learning to identify major cardiovascular risk factors and predict the likelihood of coronary heart disease events.

---

## 📌 Executive Summary

Coronary heart disease (CHD) kills ~17.9 million people annually worldwide. This project mines a **4,543-patient clinical dataset** using three tree-based classifiers to answer two questions:

1. **Which risk factors matter most?** → Chest pain type, age, and systolic blood pressure explain >51% of model decisions.
2. **Can we predict heart disease risk?** → Gradient Boosting achieved **ROC-AUC = 0.754** with interpretable decision paths.

The Decision Tree model additionally extracts human-readable clinical rules such as:

```
IF chest_pain ≤ 3 AND age > 46 AND oldpeak > 1.95 → Elevated Risk (10.9%)
```

---

## 🏗️ Project Structure

```
heart_disease_risk_project/
│
├── 📂 data/
│   └── unified_heart_disease_dataset_v2.csv       # 4,543 patients × 13 features
│
├── 📂 notebooks/
│   └── EDA_analysis.ipynb                          # 11-section exploratory analysis
│
├── 📂 src/
│   ├── data_preprocessing.py                       # Cleaning, validation, stratified split
│   ├── feature_engineering.py                      # Clinically-informed derived features
│   ├── train_models.py                             # GridSearchCV training pipeline
│   ├── model_evaluation.py                         # Metrics, rules, importance extraction
│   └── visualizations.py                           # 10 publication-quality plot generators
│
├── 📂 models/saved_models/
│   ├── decision_tree.pkl                           # Tuned CART classifier
│   ├── random_forest.pkl                           # Tuned RF ensemble
│   └── gradient_boosting.pkl                       # Tuned GBM ensemble
│
├── 📂 results/
│   ├── roc_curve.png                               # ROC comparison (3 models)
│   ├── confusion_matrix.png                        # Side-by-side confusion matrices
│   ├── feature_importance.png                      # Top features (Gradient Boosting)
│   ├── feature_importance_decision_tree.png        # Top features (Decision Tree)
│   ├── decision_tree_visualization.png             # Rendered tree structure
│   ├── correlation_heatmap.png                     # Feature correlation matrix
│   ├── class_distribution.png                      # Target class balance
│   ├── feature_distributions.png                   # Histograms by class
│   ├── risk_factor_boxplots.png                    # Boxplots by class
│   ├── model_comparison.png                        # Grouped bar chart
│   ├── model_comparison.csv                        # Tabulated metrics
│   ├── feature_importance.csv                      # Ranked importances
│   ├── top_risk_rules.csv                          # High-risk decision paths
│   └── decision_tree_rules.txt                     # Full tree rule export
│
├── 📂 reports/
│   └── project_report.md                           # Research-style report (7 sections)
│
├── main.py                                         # Single-command pipeline runner
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Installation & Execution

```bash
# Clone / download the project
cd heart_disease_risk_project

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline (preprocessing → EDA → training → evaluation → reporting)
python main.py

# Quick mode — reduced hyperparameter grids for faster iteration
python main.py --quick
```

### What Happens When You Run `main.py`

| Step | Description | Output |
|:----:|-------------|--------|
| 1 | **Preprocessing** — load, validate, impute, stratified 80/20 split | Clean train/test sets |
| 2 | **EDA** — generate distribution, correlation, and class-balance plots | 4 plots → `results/` |
| 3 | **Feature Engineering** — derive age groups, BMI categories, risk scores | 17 features per sample |
| 4 | **Model Training** — GridSearchCV with 5-fold stratified CV | 3 tuned models → `models/` |
| 5 | **Evaluation** — accuracy, precision, recall, F1, ROC-AUC | Comparison table + 3 plots |
| 6 | **Feature Importance** — extract and rank predictors | Bar charts + CSV |
| 7 | **Tree Interpretation** — visualize tree, extract IF-THEN rules | Tree plot + rules file |
| 8 | **Summary** — print top findings to console | Final report |

---

## 📊 Dataset Overview

| Property | Value |
|----------|-------|
| **Records** | 4,543 patients |
| **Features** | 12 clinical + 1 target |
| **Target** | Binary — `0` (No disease: 82.8%) / `1` (Disease: 17.2%) |
| **Imbalance Ratio** | 4.8 : 1 |
| **Source** | Unified Heart Disease Dataset v2 |

### Feature Dictionary

| Feature | Type | Description | Clinical Relevance |
|---------|------|-------------|--------------------|
| `age` | Continuous | Patient age (years) | Non-modifiable risk; atherosclerosis accumulates |
| `sex` | Binary | 0 = Female, 1 = Male | Males have earlier CHD onset |
| `cholesterol` | Continuous | Serum cholesterol (mg/dL) | ≥240 = high risk (AHA) |
| `systolic_bp` | Continuous | Systolic blood pressure (mmHg) | ≥140 = hypertension stage 1 |
| `fasting_glucose` | Continuous | Fasting blood glucose (mg/dL) | Captures diabetic/pre-diabetic risk |
| `heart_rate` | Continuous | Max heart rate achieved | Chronotropic incompetence signals risk |
| `smoker` | Binary | Smoking status | Major modifiable risk factor |
| `diabetes` | Binary | Diabetes status | Accelerates atherosclerosis |
| `BMI` | Continuous | Body mass index (kg/m²) | ≥30 = obesity |
| `cp` | Categorical | Chest pain type (0–3) | Primary triage criterion |
| `exang` | Binary | Exercise-induced angina | Indicates myocardial ischaemia |
| `oldpeak` | Continuous | ST depression on ECG | Direct ischaemia marker |
| **`target`** | **Binary** | **0 = No disease, 1 = Disease** | **Prediction target** |

---

## 🤖 Models & Results

### Model Performance (Test Set, n = 908)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | CV AUC |
|-------|:--------:|:---------:|:------:|:--------:|:-------:|:------:|
| **Gradient Boosting** | 0.838 | 0.636 | 0.135 | 0.222 | **0.754** | 0.748 |
| Random Forest | 0.838 | 0.655 | 0.122 | 0.205 | 0.750 | 0.743 |
| Decision Tree | 0.825 | 0.475 | 0.179 | 0.260 | 0.702 | 0.718 |

> **Gradient Boosting** is the best discriminator (highest AUC). **Decision Tree** has the highest recall and full interpretability — ideal for clinical screening where missing a positive case is costly.

### Tuned Hyperparameters

| Model | Key Parameters |
|-------|---------------|
| Decision Tree | `criterion=entropy`, `max_depth=5`, `min_samples_split=20` |
| Random Forest | `n_estimators=200`, `max_depth=10`, `class_weight=None` |
| Gradient Boosting | `learning_rate=0.05`, `max_depth=3`, `n_estimators=100`, `subsample=0.8` |

---

## 🔬 Key Findings

### Top 10 Risk Factors (Gradient Boosting Feature Importance)

| Rank | Feature | Importance | Clinical Significance |
|:----:|---------|:----------:|----------------------|
| 1 | **Chest pain type (cp)** | 18.5% | Primary triage criterion; non-asymptomatic types strongly predict disease |
| 2 | **Age** | 17.3% | Cumulative atherosclerotic burden; disease group median 56 vs 48 |
| 3 | **Systolic BP** | 15.6% | "Big four" modifiable risk factor; ≥140 mmHg = hypertension |
| 4 | Fasting glucose | 7.9% | Metabolic/diabetic risk pathway |
| 5 | Oldpeak (ST depression) | 7.3% | Direct ECG indicator of myocardial ischaemia |
| 6 | Sex | 7.1% | Males face earlier CHD onset |
| 7 | Cholesterol | 6.7% | Lipid-driven plaque formation |
| 8 | Exercise angina (exang) | 6.0% | Provoked ischaemia under stress |
| 9 | Heart rate | 4.6% | Chronotropic incompetence marker |
| 10 | Composite risk score | 4.4% | Engineered: counts of major risk factors present |

### Interpretable Decision Rules (from Decision Tree)

```
RULE 1 — Elevated Risk (10.9%)
  IF cp ≤ 3  AND  age > 46  AND  systolic_bp ≤ 144  AND  oldpeak > 1.95
  → Heart disease risk elevated
  Clinical: Older patients with non-asymptomatic chest pain and significant ST depression

RULE 2 — Moderate Risk (8.6%)
  IF cp > 3  AND  oldpeak > 0.7  AND  exang = 1  AND  systolic_bp ≤ 113
  → Moderate heart disease risk
  Clinical: Exercise-induced angina with ECG changes despite normal blood pressure

RULE 3 — Cholesterol-Driven Risk (7.4%)
  IF cp > 3  AND  oldpeak ≤ 0.7  AND  cholesterol > 271
  → Moderate heart disease risk
  Clinical: High cholesterol as primary risk driver even without ST depression
```

---

## 🛠️ Engineered Features

Five clinically-motivated features were derived to enrich the base dataset:

| Feature | Logic | Rationale |
|---------|-------|-----------|
| `age_group` | Binned: ≤40 / 41–50 / 51–60 / >60 | Captures non-linear age-risk relationship |
| `bmi_category` | WHO bins: underweight / normal / overweight / obese | Standardised weight classification |
| `high_cholesterol` | 1 if cholesterol ≥ 240 mg/dL | AHA high-risk threshold |
| `hypertension` | 1 if systolic_bp ≥ 140 mmHg | Clinical hypertension definition |
| `composite_risk_score` | Count of: age>55, chol≥240, bp≥140, smoker, diabetic, obese | Cumulative risk burden metric |

---

## 📈 Generated Visualizations

| Plot | Description |
|------|-------------|
| `roc_curve.png` | Overlaid ROC curves for all 3 models with AUC values |
| `confusion_matrix.png` | Side-by-side confusion matrices |
| `feature_importance.png` | Horizontal bar chart — Gradient Boosting importances |
| `feature_importance_decision_tree.png` | Horizontal bar chart — Decision Tree importances |
| `decision_tree_visualization.png` | Rendered tree structure (top 3 levels) |
| `model_comparison.png` | Grouped bar chart — all metrics across models |
| `correlation_heatmap.png` | Lower-triangle heatmap of feature correlations |
| `class_distribution.png` | Target class balance bar chart |
| `feature_distributions.png` | Histograms of continuous features split by class |
| `risk_factor_boxplots.png` | Boxplots of 6 key risk factors by disease status |

---

## 📁 Module Reference

### `src/data_preprocessing.py`
Handles loading, validation (domain checks, outlier filtering), missing value imputation (median/mode), stratified train/test splitting, and optional feature scaling.

### `src/feature_engineering.py`
Creates clinically-informed derived features: age groups, BMI categories, risk flags, and a composite risk score.

### `src/train_models.py`
Defines hyperparameter grids for CART, Random Forest, and Gradient Boosting. Trains each with `GridSearchCV` (5-fold stratified CV, ROC-AUC scoring) and persists best models.

### `src/model_evaluation.py`
Computes classification metrics, generates comparison tables, extracts feature importances, exports tree rules as text, and identifies high-risk decision paths.

### `src/visualizations.py`
Produces all 10 publication-quality plots using matplotlib and seaborn with consistent styling.

### `main.py`
Orchestrates the full pipeline in sequence. Supports `--quick` flag for reduced grid search.

---

## 📝 Research Report

A comprehensive research-style report is available at [`reports/project_report.md`](reports/project_report.md) covering:

1. **Introduction** — Problem statement and project objectives
2. **Literature Overview** — CART, Random Forest, Gradient Boosting in cardiovascular research
3. **Methodology** — Dataset description, preprocessing, feature engineering, model selection
4. **Results** — Performance metrics, feature importance rankings, decision rules
5. **Discussion** — Clinical relevance, model trade-offs, limitations
6. **Conclusion** — Key findings and actionable insights
7. **Future Work** — SMOTE, SHAP, external validation, clinical deployment

---

## ⚙️ Technology Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| ML Framework | scikit-learn 1.2+ |
| Data Handling | pandas, numpy |
| Visualization | matplotlib, seaborn |
| Model Persistence | joblib |
| Notebook | Jupyter (nbformat) |

### `requirements.txt`

```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
matplotlib>=3.6.0
seaborn>=0.12.0
joblib>=1.2.0
nbformat>=5.7.0
```

---

## 🔮 Future Improvements

- **Class imbalance**: Apply SMOTE / ADASYN oversampling or threshold optimisation to boost recall
- **Explainability**: Integrate SHAP (SHapley Additive exPlanations) for patient-level explanations
- **Additional models**: XGBoost, LightGBM, Logistic Regression baseline, neural networks
- **External validation**: Test on Cleveland, Framingham, or UK Biobank cohorts
- **Clinical deployment**: Package as a web-based risk calculator for primary care
- **Feature expansion**: Add LDL/HDL breakdown, family history, physical activity, troponin levels
- **Survival modelling**: Move from binary classification to time-to-event prediction

---

## 🤝 Contributing

Contributions are welcome. To get started:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -m 'Add SHAP explanations'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## 📜 License

This project is released for **educational and research purposes**.  
Free to use for university submissions, portfolio projects, and healthcare data mining research.

---

## 📚 References

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). *Classification and Regression Trees*. Wadsworth.
- Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5), 1189–1232.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- World Health Organization. (2021). Cardiovascular Diseases Fact Sheet.

---

<p align="center">
  <b>Built with 🧠 scikit-learn · 📊 matplotlib · 🐍 Python</b>
</p>
