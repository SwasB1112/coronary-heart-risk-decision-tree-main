# Heart Disease Risk Assessment Using Data Mining with Decision Trees

A complete end-to-end data mining project that applies decision tree-based machine learning to identify major risk factors of coronary heart disease and predict the likelihood of cardiac events.

## Project Structure

```
heart_disease_risk_project/
├── data/
│   └── unified_heart_disease_dataset_v2.csv    # Source dataset (4,543 records)
├── notebooks/
│   └── EDA_analysis.ipynb                       # Exploratory data analysis notebook
├── src/
│   ├── data_preprocessing.py                    # Data loading, validation, splitting
│   ├── feature_engineering.py                   # Clinically-informed feature creation
│   ├── train_models.py                          # Model training with GridSearchCV
│   ├── model_evaluation.py                      # Metrics, rules, feature importance
│   └── visualizations.py                        # Publication-quality plots
├── models/
│   └── saved_models/                            # Persisted trained models (.pkl)
├── results/
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── feature_distributions.png
│   ├── risk_factor_boxplots.png
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── model_comparison.png
│   ├── feature_importance.png
│   ├── decision_tree_visualization.png
│   ├── model_comparison.csv
│   ├── feature_importance.csv
│   ├── top_risk_rules.csv
│   └── decision_tree_rules.txt
├── reports/
│   └── project_report.md                        # Full research-style report
├── main.py                                      # End-to-end pipeline runner
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python main.py

# Quick mode (faster, reduced hyperparameter search)
python main.py --quick
```

## Models Implemented

| Model | Description | ROC-AUC |
|-------|-------------|---------|
| Decision Tree (CART) | Single interpretable tree | 0.702 |
| Random Forest | Ensemble of 200 decorrelated trees | 0.750 |
| Gradient Boosting | Sequential boosting ensemble | **0.754** |

## Key Findings

### Top Risk Factors (by Gradient Boosting importance)
1. **Chest Pain Type (cp)** — 18.5%
2. **Age** — 17.3%
3. **Systolic Blood Pressure** — 15.6%
4. **Fasting Glucose** — 7.9%
5. **ST Depression (oldpeak)** — 7.3%

### Interpretable Decision Rules
- Patients with **non-asymptomatic chest pain**, **age > 46**, and **oldpeak > 1.95** show elevated risk
- **High cholesterol (>271)** combined with **low ST depression** also flags risk
- A **composite risk score** counting multiple factors adds predictive value

## Evaluation Metrics

All models were evaluated using: Accuracy, Precision, Recall, F1 Score, and ROC-AUC.  
Hyperparameters were tuned via 5-fold stratified cross-validation.

## Technologies

- Python 3.10+
- scikit-learn (models, preprocessing, evaluation)
- pandas / numpy (data manipulation)
- matplotlib / seaborn (visualizations)
- joblib (model persistence)

## License

This project is for educational and research purposes.
