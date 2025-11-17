This directory contains Jupyter notebooks that document the complete workflow of the Skillio case study.
### Notebooks Overview

#### 1. `eda.ipynb` - Exploratory Data Analysis
- **Purpose**: Initial exploration and analysis of the dataset
- **Key Features**:
  - Data loading and basic information
  - Statistical summaries of features
  - Distribution analysis of numerical and categorical variables
  - Visualization of feature distributions and relationships
  - Correlation analysis
  - Identification of patterns and insights in the data

#### 2. `feature_engineering.ipynb` - Feature Engineering
- **Purpose**: Create and transform features for modeling
- **Key Features**:
  - Handling missing values
  - Feature creation and transformation
  - Encoding categorical variables
  - Feature scaling and normalization
  - Creation of interaction terms
  - Feature selection based on importance

#### 3. `baseline.ipynb` - Baseline Model (Decision Tree)
- **Purpose**: Establish a baseline model for comparison
- **Key Features**:
  - Implementation of Decision Tree classifier
  - Model training and evaluation
  - Performance metrics calculation
  - Feature importance analysis
  - Confusion matrix visualization
  - NO TUNNING TECHNIQUE

#### 4. `xgboost.ipynb` - XGBoost Model
- **Purpose**: Implement and optimize XGBoost classifier
- **Key Features**:
  - XGBoost model implementation
  - Hyperparameter tuning using Optuna
  - Cross-validation
  - Feature importance analysis
  - Performance comparison with baseline
  - Model interpretation using SHAP values

#### 5. `lightgbm.ipynb` - LightGBM Model
- **Purpose**: Implement and optimize LightGBM classifier
- **Key Features**:
  - The same as Xgboost

### Execution Order
For best results, please read and run the notebooks in the following order:
1. `eda.ipynb`
2. `feature_engineering.ipynb`
3. `baseline.ipynb`
4. `xgboost.ipynb`
5. `lightgbm.ipynb` (can switch between xgboost and lightgbm)

### Data Flow
1. Raw data is loaded and explored in `eda.ipynb`
2. Features are processed and engineered in `feature_engineering.ipynb`
3. Processed data is used to train and evaluate models in subsequent notebooks
4. Model outputs and visualizations are saved in the `../output/` directory

### Notes
- Ensure all required data files are in the `../data/` directory before running the notebooks
- Theese notebooks are run on Macbook M2 Pro 16GB RAM