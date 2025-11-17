This directory contains the source code, helper functions.

### Module Overview

#### 1. `feature.py`
Contains functions for feature engineering and data preprocessing.

**Main Functions:**
- `feature_engineering(input_file, output_dir=None)`
  - Processes churn data by applying feature engineering and transformations
  - Creates domain-specific features like inactivity ratio, refund order ratio, and conversion rates
  - Saves processed data to CSV if output directory is provided
  - Returns the processed DataFrame

#### 2. `preprocessing.py`
Handles data loading, preprocessing, and splitting for machine learning.

**Main Functions:**
- `load_and_prepare_data(filepath)`
  - Loads and prepares the dataset for modeling
  - Returns features (X) and target (y)

- `create_preprocessor(X_train)`
  - Creates a scikit-learn ColumnTransformer for feature preprocessing
  - Handles both numerical and categorical features
  - Returns the preprocessor and column names

- `split_data_for_cv(X, y, test_size=0.20, random_state=42)`
  - Splits data into training and test sets
  - Handles stratification for imbalanced datasets
  - Returns X_train_cv, X_test, y_train_cv, y_test

#### 3. `model_evaluation.py`
Provides comprehensive model evaluation metrics and visualizations.

**Main Functions:**
- `plot_roc_pr_curves(y_true, y_pred_proba, model_name, output_folder)`
  - Plots ROC and Precision-Recall curves
  - Saves plots to the specified output folder

- `calculate_lift_gain(y_true, y_pred_proba, percentile=20)`
  - Calculates lift and gain metrics
  - Returns lift and gain values at specified percentile (20% in this case)

- `evaluate_model(pipeline, X_test, y_test, numerical_cols, categorical_cols, model_name, output_folder)`
  - Creates a full evaluation report for a model
  - Generates various performance metrics and visualizations
  - Saves results to the specified output folder

#### 4. `model_utils.py`
Provides utility functions for model persistence.

**Main Functions:**
- `save_model(pipeline, filepath)`
  - Saves a trained model to disk using joblib
  - Prints confirmation message with save location

- `load_model(filepath)`
  - Loads a saved model from disk
  - Returns the loaded model pipeline

### Usage Example

```python
from src.preprocessing import load_and_prepare_data, create_preprocessor, split_data_for_cv
from src.model_utils import save_model, load_model
from src.model_evaluation import evaluate_model

# Load and prepare data
X, y = load_and_prepare_data('model_path')

# Split data
X_train, X_test, y_train, y_test = split_data_for_cv(X, y)

# Create preprocessor
preprocessor, num_cols, cat_cols = create_preprocessor(X_train)

# ... train your model ...

# Evaluate model
evaluate_model(pipeline, X_test, y_test, num_cols, cat_cols, 
              model_name="XGBoost", output_folder="../output/xgboost")

# Save model
save_model(pipeline, "../models/xgboost")
```