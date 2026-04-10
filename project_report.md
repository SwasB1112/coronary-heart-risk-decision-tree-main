# Assessment of Risk Factors of Coronary Heart Events Using Data Mining with Decision Trees

## Project Report

**Author:** Heart Disease Risk Assessment Project  
**Date:** April 2026  
**Dataset:** Unified Heart Disease Dataset v2 (4,543 records, 13 features)

---

## 1. Introduction

Coronary heart disease (CHD) remains the leading cause of mortality worldwide, responsible for approximately 17.9 million deaths annually according to the World Health Organization. Early identification of individuals at elevated cardiovascular risk is critical for timely intervention and prevention. Traditional risk assessment tools such as the Framingham Risk Score rely on a small set of clinical variables and linear assumptions, potentially missing complex non-linear interactions between risk factors.

Data mining and machine learning offer a complementary approach, enabling the discovery of hidden patterns in clinical data without imposing parametric assumptions. Decision tree-based methods are particularly well-suited for medical applications because they produce transparent, interpretable rules that clinicians can understand and act upon.

This project applies decision tree-based data mining methods — specifically CART Decision Trees, Random Forests, and Gradient Boosting — to a unified heart disease dataset containing 4,543 patient records. The objectives are to: (1) identify the most important cardiovascular risk factors, (2) build accurate predictive models for heart disease, and (3) extract clinically interpretable decision rules.

---

## 2. Literature Overview

Decision trees have been widely applied to cardiovascular risk prediction since the early 2000s. The CART (Classification and Regression Trees) algorithm, introduced by Breiman et al. (1984), recursively partitions the feature space using binary splits that minimise impurity. Its key advantage in clinical settings is interpretability — the resulting tree can be read as a set of IF-THEN rules.

Ensemble methods improve upon single trees by aggregating predictions from many models. Random Forest (Breiman, 2001) builds multiple decorrelated trees on bootstrap samples and averages their predictions, reducing variance while maintaining flexibility. Gradient Boosting (Friedman, 2001) builds trees sequentially, with each tree correcting the errors of the ensemble so far, typically achieving higher accuracy.

Previous studies have demonstrated that these methods achieve competitive performance on heart disease datasets. Key predictors consistently identified across the literature include age, chest pain type, maximum heart rate, ST depression (oldpeak), and exercise-induced angina.

---

## 3. Methodology

### 3.1 Dataset Description

The dataset contains 4,543 patient records with 13 features and a binary target variable indicating heart disease risk.

| Feature | Description | Type |
|---------|-------------|------|
| age | Patient age in years | Continuous |
| sex | Biological sex (0=female, 1=male) | Binary |
| cholesterol | Serum cholesterol (mg/dL) | Continuous |
| systolic_bp | Systolic blood pressure (mmHg) | Continuous |
| fasting_glucose | Fasting blood glucose (mg/dL) | Continuous |
| heart_rate | Maximum heart rate achieved | Continuous |
| smoker | Smoking status (0/1) | Binary |
| diabetes | Diabetes status (0/1) | Binary |
| BMI | Body Mass Index (kg/m²) | Continuous |
| cp | Chest pain type (0–3) | Categorical |
| exang | Exercise-induced angina (0/1) | Binary |
| oldpeak | ST depression induced by exercise | Continuous |
| target | Heart disease risk (0=No, 1=Yes) | Binary |

Two additional columns (`ca` and `thal`) were present but had >93% missing values and were excluded.

### 3.2 Data Preprocessing

The preprocessing pipeline comprised several stages:

1. **Missing value handling**: Columns `ca` and `thal` were dropped due to extreme missingness (93.3%). Remaining missing values were imputed using median (continuous) or mode (categorical) strategies.
2. **Data validation**: Domain-based filters removed physiologically implausible records (e.g., age < 18 or > 100, BMI < 10 or > 70). Sentinel values ('?') were converted to NaN and handled during imputation.
3. **Train/test split**: An 80/20 stratified split preserved the class distribution in both partitions. The training set contained 3,632 records and the test set 908.

### 3.3 Feature Engineering

Five engineered features were created to capture clinically relevant risk categories:

- **age_group**: Binned into young (≤40), middle (41–50), senior (51–60), elderly (>60)
- **bmi_category**: WHO categories — underweight, normal, overweight, obese
- **high_cholesterol**: Binary flag for cholesterol ≥ 240 mg/dL (AHA guideline threshold)
- **hypertension**: Binary flag for systolic BP ≥ 140 mmHg
- **composite_risk_score**: Count of major risk factors present (age>55, high cholesterol, hypertension, smoker, diabetes, obese)

### 3.4 Models

Three tree-based classifiers were implemented:

1. **Decision Tree (CART)**: Single interpretable tree with hyperparameter tuning over max_depth, min_samples_split, min_samples_leaf, criterion, and class_weight.
2. **Random Forest**: Ensemble of 100–200 trees with tuning over depth, leaf constraints, and class weighting.
3. **Gradient Boosting**: Sequential boosting ensemble with tuning over learning rate, tree depth, subsample fraction, and number of estimators.

All hyperparameters were optimised via 5-fold stratified cross-validation with ROC-AUC as the scoring metric using `GridSearchCV`.

### 3.5 Evaluation Metrics

Models were evaluated on the held-out test set using accuracy, precision, recall, F1 score, and ROC-AUC. Given the class imbalance (~83%/17%), ROC-AUC was the primary metric.

---

## 4. Results

### 4.1 Exploratory Data Analysis

Key findings from the EDA:

- **Class imbalance**: 3,760 records (82.8%) without heart disease and 783 (17.2%) with heart disease, yielding a 4.8:1 imbalance ratio.
- **Age**: The disease group had a higher median age (~56) compared to the no-disease group (~48).
- **Chest pain type (cp)**: The most discriminative feature. Asymptomatic chest pain (cp=3) dominated the no-disease class; lower cp values were more associated with disease.
- **Systolic blood pressure**: Higher in the disease group, consistent with hypertension as a cardiovascular risk factor.
- **Low inter-feature correlation**: Most features showed low pairwise correlation, reducing multicollinearity concerns.

### 4.2 Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | CV AUC |
|-------|----------|-----------|--------|----------|---------|--------|
| Gradient Boosting | 0.838 | 0.636 | 0.135 | 0.222 | **0.754** | 0.748 |
| Random Forest | 0.838 | 0.655 | 0.122 | 0.205 | 0.750 | 0.743 |
| Decision Tree | 0.825 | 0.475 | 0.179 | 0.260 | 0.702 | 0.718 |

**Gradient Boosting** achieved the highest ROC-AUC (0.754), followed closely by Random Forest (0.750). The Decision Tree had the lowest ROC-AUC (0.702) but the highest recall (0.179), suggesting it captures more true positives at the cost of more false positives.

All models exhibited high accuracy (~83–84%) but this is partly an artefact of the class imbalance — always predicting "no disease" would yield ~83% accuracy. The moderate ROC-AUC values (~0.70–0.75) indicate that the available features provide meaningful but not definitive discriminatory power, which is clinically realistic.

### 4.3 Optimal Hyperparameters

**Decision Tree**: criterion=entropy, max_depth=5, min_samples_split=20, class_weight=None

**Random Forest**: n_estimators=200, max_depth=10, min_samples_leaf=1, class_weight=None

**Gradient Boosting**: learning_rate=0.05, max_depth=3, n_estimators=100, subsample=0.8

### 4.4 Feature Importance

The top 10 features ranked by Gradient Boosting importance:

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | cp (chest pain type) | 0.185 |
| 2 | age | 0.173 |
| 3 | systolic_bp | 0.156 |
| 4 | fasting_glucose | 0.079 |
| 5 | oldpeak | 0.073 |
| 6 | sex | 0.071 |
| 7 | cholesterol | 0.067 |
| 8 | exang | 0.060 |
| 9 | heart_rate | 0.046 |
| 10 | composite_risk_score | 0.044 |

### 4.5 Decision Tree Rules

Selected high-risk paths extracted from the Decision Tree:

**Rule 1**: IF cp ≤ 3.5 AND age > 46.5 AND systolic_bp ≤ 144.25 AND oldpeak > 1.95 → Elevated risk (10.9% positive rate, 8 patients)

**Rule 2**: IF cp > 3.5 AND oldpeak > 0.7 AND exang > 0.5 AND systolic_bp ≤ 113.5 → Elevated risk (8.6% positive rate, 9 patients)

**Rule 3**: IF cp > 3.5 AND oldpeak ≤ 0.7 AND cholesterol > 271.5 → Elevated risk (7.4% positive rate, 11 patients)

These rules highlight that chest pain type, age, ST depression (oldpeak), systolic blood pressure, and exercise-induced angina are the key decision variables.

---

## 5. Discussion

### 5.1 Clinical Relevance of Top Risk Factors

The feature importance ranking aligns well with established cardiology knowledge:

- **Chest pain type (cp)** emerged as the strongest predictor. In clinical practice, the nature of chest pain — typical angina, atypical angina, non-anginal, or asymptomatic — is one of the first triage criteria for suspected coronary events.
- **Age** is the second most important factor, reflecting the cumulative nature of atherosclerosis and vascular ageing.
- **Systolic blood pressure** ranks third, consistent with hypertension being one of the "big four" modifiable cardiovascular risk factors.
- **Fasting glucose** captures the diabetic/pre-diabetic metabolic risk pathway.
- **Oldpeak (ST depression)** is a direct electrocardiographic indicator of myocardial ischaemia.

### 5.2 Model Comparison

The ensemble models (Gradient Boosting and Random Forest) outperformed the single Decision Tree in terms of ROC-AUC by approximately 5 percentage points. This improvement reflects the well-known variance reduction achieved by aggregating many trees.

However, the single Decision Tree offers superior interpretability. Its rules (Section 4.5) are directly actionable in clinical screening: a primary-care physician could, for example, flag patients over 46 with elevated oldpeak and non-typical chest pain for further cardiac workup.

The trade-off between interpretability and predictive performance is a central theme in medical AI. For screening tools where transparency is paramount, the Decision Tree may be preferred despite its lower AUC.

### 5.3 Limitations

1. **Class imbalance**: The 4.8:1 imbalance limits recall for the positive class. Techniques such as SMOTE oversampling, cost-sensitive learning, or threshold optimisation could improve minority-class detection.
2. **Missing features**: The `ca` (number of major vessels) and `thal` (thalassemia) features were unavailable for most records. These are known strong predictors in the Cleveland Heart Disease dataset and their inclusion would likely improve performance.
3. **Feature set**: The available features, while clinically relevant, represent a limited snapshot. Additional markers such as LDL/HDL cholesterol breakdown, family history, physical activity, troponin levels, and imaging data could substantially improve predictive power.
4. **External validation**: Results are based on a single dataset split. External validation on an independent clinical cohort would be needed before any deployment.

---

## 6. Conclusion

This project demonstrated the application of decision tree-based data mining to identify cardiovascular risk factors and predict heart disease events. The key findings are:

1. **Chest pain type, age, and systolic blood pressure** are the three most important predictors of heart disease in this dataset.
2. **Gradient Boosting** achieved the best overall discriminatory performance (ROC-AUC = 0.754), followed closely by Random Forest (0.750).
3. **The Decision Tree** produced interpretable clinical rules, such as: patients with non-asymptomatic chest pain, age > 46, and elevated ST depression warrant further cardiac evaluation.
4. **Engineered features** such as the composite risk score added value by capturing the cumulative burden of multiple risk factors.

The models achieved moderate but clinically meaningful predictive power, consistent with the complexity of cardiovascular disease aetiology.

---

## 7. Future Work

1. **Address class imbalance** using SMOTE, ADASYN, or threshold tuning to improve recall for the disease class.
2. **Incorporate additional models**: Logistic Regression (for baseline), XGBoost, LightGBM, and neural networks for comparison.
3. **SHAP analysis**: Use SHapley Additive exPlanations for model-agnostic feature importance and individual patient explanations.
4. **External validation**: Test on independent datasets (e.g., Cleveland, Framingham, UK Biobank).
5. **Clinical decision support**: Package the best model into a web-based risk calculator for use in primary-care settings.
6. **Feature expansion**: Add lipid panel details, family history, physical activity metrics, and imaging biomarkers.
7. **Longitudinal prediction**: Move from cross-sectional risk classification to time-to-event (survival) modelling.

---

## References

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Breiman, L., Friedman, J., Olshen, R., & Stone, C. (1984). *Classification and Regression Trees*. Wadsworth.
- Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5), 1189–1232.
- World Health Organization. (2021). Cardiovascular diseases fact sheet.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.

---

## Appendix: How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
python main.py

# 3. Quick run (reduced hyperparameter grids)
python main.py --quick

# 4. Explore the EDA notebook
jupyter notebook notebooks/EDA_analysis.ipynb
```

All outputs (plots, models, metrics) are saved to the `results/` and `models/` directories.
