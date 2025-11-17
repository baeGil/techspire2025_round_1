## Churn prediction using machine learning techniques

### Overview
This project focuses on predicting customer churn for a e-commerce company using machine learning techniques. The project includes exploratory data analysis, feature engineering, and model development using various algorithms including XGBoost and LightGBM.

### Project Structure
```
├── data/                          # Directory containing the dataset
├── notebooks/                     # Jupyter notebooks for analysis and modeling
│   ├── eda.ipynb                  # Exploratory Data Analysis
│   ├── baseline.ipynb             # Baseline model implementation, Decision Tree
│   ├── feature_engineering.ipynb  # Feature engineering experiments
│   ├── lightgbm.ipynb             # LightGBM model development
│   └── xgboost.ipynb              # XGBoost model development
├── output/                        # Output files including models and evaluate results, figures, reports, etc.
├── src/                           # Helper functions
│   ├── feature.py                 # Feature engineering utilities
│   ├── model_evaluation.py        # Model evaluation metrics and utilities
│   ├── model_utils.py             # Model saving, loading utilities
│   └── preprocessing.py           # Data preprocessing utilities
```

#### Prerequisites
- Python 3.11
- pip
- Anaconda (optional)

#### Installation

1. **Clone the Repository**
   ```bash
   git clone https://github.com/baeGil/techspire2025_round_1.git
   ```

2. **Set Up Virtual Environment**
   ```bash
   # Create virtual environment
   python -m venv venv
   # or using conda 
   conda create -n "env_name" python=3.11

   # Activate virtual environment
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   # or using conda 
   conda activate "env_name"
   ```

3. **Install Dependencies**
   ```bash
   # Upgrade pip
   pip install --upgrade pip
   
   # Install requirements
   pip install -r requirements.txt
   ```

4. **Set Up Jupyter Kernel**
   ```bash
   # Install ipykernel
   pip install ipykernel # I included this in requirements.txt so you can skip
   ```

#### Usage
Navigate to each folder to read the `README.md` file to understand the details.

#### Data Preparation
1. The original dataset is `data/churn_data.csv`
2. The data after applying feature engineering step is `data/processed/data_eng.csv`
3. For a new dataset (the same format as old one), using the function `src.feature.feature_engineering` to apply feature engineering step

#### Running Notebooks
1. Start reading the notebooks in this order: `notebooks/eda.ipynb` -> `notebooks/feature_engineering.ipynb` -> `notebooks/baseline.ipynb` -> `notebooks/lightgbm.ipynb` -> `notebooks/xgboost.ipynb` to understand all the concepts and the steps I did.
1. Run the notebooks while reading it.


### Dependencies

#### Core Dependencies
- Python 3.11
- pandas - Data manipulation and analysis
- numpy - Numerical computing
- scikit-learn - Machine learning algorithms
- xgboost - Gradient boosting framework
- lightgbm - Gradient boosting framework
- optuna - Hyperparameter optimization

#### Visualization
- matplotlib - Basic plotting
- seaborn - Statistical data visualization

#### Model Interpretation
- shap - Explainable AI

### Results
Model performance metrics and analysis can be found in the respective outputs in the `output/` directory.