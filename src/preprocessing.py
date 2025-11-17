import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from src.feature import feature_engineering

def load_and_prepare_data(filepath):
    """Load data, extract the label and the features"""
    df = feature_engineering(filepath)
    X = df.drop(columns=['churn_label'])
    y = df['churn_label']
    return X, y

def create_preprocessor(X_train):
    """Transform the data"""
    numerical_cols = X_train.select_dtypes(include=np.number).columns
    categorical_cols = X_train.select_dtypes(include=['object', 'category']).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ],
        remainder='passthrough'
    )
    return preprocessor, numerical_cols, categorical_cols

def split_data_for_cv(X, y, test_size=0.20, random_state=42):
    """Split the data"""
    X_train_cv, X_test, y_train_cv, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    return X_train_cv, X_test, y_train_cv, y_test
