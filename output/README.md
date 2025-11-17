This directory contains all output files generated during the model development and evaluation process.

### Directory Structure

```
output/
├── eda/         # Exploratory Data Analysis visualizations
├── baseline/    # Evaluation figure, metrics, reports, model for Decision tree
├── xgboost/     # Evaluation figure, metrics, reports, model for XGBoost     
└── lightgbm/    # Evaluation figure, metrics, reports, model for LightGBM
```

### Contents

#### Models
- Trained machine learning models with best params saved in joblib format

#### Reports
- Text file containing model evaluation metrics and analysis (roc-auc, f1 score, precision, recall, etc.)

#### Figures
- Calibration plot
- Feature importance plot
- SHAP summary plot
- ROC curve
- Confusion matrix
- Gain / Lift chart
- PR-AUC / ROC-AUC curve
- Count plot, Boxplot, Violin plot, Histogram, Correlation matrix, etc.

### Usage
To use the models in this directory:

1. **Load a trained model**:
   ```python
   import joblib
   
   # Load the model
   model = joblib.load('model_path')
   ```