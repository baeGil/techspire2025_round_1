import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import warnings
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_recall_curve,
    auc, classification_report, confusion_matrix,
    RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn.calibration import CalibrationDisplay
warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def plot_roc_pr_curves(y_true, y_pred_proba, model_name, output_folder):
    # ROC Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    RocCurveDisplay.from_predictions(y_true, y_pred_proba, name=model_name, ax=ax)
    ax.plot([0, 1], [0, 1], 'k--', label='No Skill')
    ax.set_title('ROC Curve')
    ax.legend()
    plt.savefig(os.path.join(output_folder, 'roc_auc_curve.png'), dpi=300)
    plt.close()

    # Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    PrecisionRecallDisplay.from_predictions(y_true, y_pred_proba, name=model_name, ax=ax)
    no_skill = len(y_true[y_true==1]) / len(y_true)
    ax.axhline(no_skill, color='k', linestyle='--', label='No Skill')
    ax.set_title('Precision-Recall Curve')
    ax.legend()
    plt.savefig(os.path.join(output_folder, 'pr_auc_curve.png'), dpi=300)
    plt.close()
    
def calculate_lift_gain(y_true, y_pred_proba, percentile=20):
    df_results = pd.DataFrame({'y_true': y_true, 'y_pred_proba': y_pred_proba}).sort_values('y_pred_proba', ascending=False)
    num_top = int(len(df_results) * (percentile / 100))
    df_top = df_results.head(num_top)
    
    total_positives = df_results['y_true'].sum()
    positives_in_top = df_top['y_true'].sum()
    
    recall_at_top = positives_in_top / total_positives if total_positives > 0 else 0
    baseline_rate = total_positives / len(df_results)
    model_rate = positives_in_top / len(df_top)
    lift_at_top = model_rate / baseline_rate if baseline_rate > 0 else 0
    
    return recall_at_top, lift_at_top

def plot_lift_and_gain(y_true, y_pred_proba, model_name, output_folder):
    """Plot and save figure"""
    df_results = pd.DataFrame({'y_true': y_true, 'y_pred_proba': y_pred_proba}).sort_values('y_pred_proba', ascending=False)
    
    total_positives = df_results['y_true'].sum()
    df_results['cumulative_positives'] = df_results['y_true'].cumsum()
    df_results['gain'] = df_results['cumulative_positives'] / total_positives
    df_results['percentage_population'] = np.arange(1, len(df_results) + 1) / len(df_results)
    df_results['lift'] = df_results['gain'] / df_results['percentage_population']

    # Gain Chart
    plt.figure(figsize=(8, 6))
    plt.plot(df_results['percentage_population'], df_results['gain'], label=model_name)
    plt.plot([0, 1], [0, 1], 'k--', label='Baseline')
    plt.title('Cumulative Gains Chart')
    plt.xlabel('Percentage of Population')
    plt.ylabel('Gain (Percentage of Positives Captured)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_folder, 'gain_chart.png'), dpi=300)
    plt.close()

    # Lift Chart
    plt.figure(figsize=(8, 6))
    plt.plot(df_results['percentage_population'], df_results['lift'], label=model_name)
    plt.axhline(1, color='k', linestyle='--', label='Baseline')
    plt.title('Lift Chart')
    plt.xlabel('Percentage of Population')
    plt.ylabel('Lift')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_folder, 'lift_chart.png'), dpi=300)
    plt.close()

def evaluate_model(pipeline, X_test, y_test, numerical_cols, categorical_cols, model_name="Model", output_folder="reports/default"):
    """
    Create a full report for a specific model
    """
    os.makedirs(output_folder, exist_ok=True)
    report_path = os.path.join(output_folder, 'evaluation_report.txt')

    with open(report_path, 'w') as f:
        f.write("="*50 + "\n")
        f.write(f"FINAL REPORT FOR MODEL {model_name.upper()} ON THE TEST SET\n")
        f.write("="*50 + "\n\n")

        y_pred_proba_test = pipeline.predict_proba(X_test)[:, 1]

        # 1. ROC-AUC & PR-AUC
        roc_auc = roc_auc_score(y_test, y_pred_proba_test)
        pr_auc = average_precision_score(y_test, y_pred_proba_test)
        f.write(f"--- 1. Performance Metrics (Threshold-Independent) ---\n")
        f.write(f"ROC-AUC: {roc_auc:.4f}\n")
        f.write(f"PR-AUC (Average Precision): {pr_auc:.4f}\n\n")
        plot_roc_pr_curves(y_test, y_pred_proba_test, model_name, output_folder)
        
        # 2. Confusion matrix, f1 score, threshold selection
        f.write(f"--- 2. Performance at Optimal Threshold ---\n")
        precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba_test)
        f1_scores = 2 * recall * precision / (recall + precision + 1e-9)
        best_threshold_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_threshold_idx]
        y_pred_best_threshold = (y_pred_proba_test >= best_threshold).astype(int)

        f.write(f"Best threshold: {best_threshold:.4f}\n")
        f.write("Classification report at best threshold:\n")
        f.write(classification_report(y_test, y_pred_best_threshold))
        
        cm = confusion_matrix(y_test, y_pred_best_threshold)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix at Best Threshold for {model_name}')
        plt.xlabel('Predicted'); plt.ylabel('Actual')
        plt.savefig(os.path.join(output_folder, 'confusion_matrix.png'), dpi=300)
        plt.close()

        # 3. Lift & Gain
        f.write(f"\n--- 3. Business Value Metrics (Top-K Ranking) ---\n")
        recall_20, lift_20 = calculate_lift_gain(y_test, y_pred_proba_test, 20)
        f.write(f"Recall@Top20% (Gain): {recall_20:.2%}\n")
        f.write(f"Lift@Top20%: {lift_20:.2f}\n\n")
        plot_lift_and_gain(y_test, y_pred_proba_test, model_name, output_folder)

        # 4. Calibration Plot
        f.write(f"--- 4. Model Reliability ---\n")
        fig, ax = plt.subplots()
        CalibrationDisplay.from_predictions(y_test, y_pred_proba_test, n_bins=10, ax=ax)
        ax.set_title(f'Calibration Plot for {model_name}')
        plt.savefig(os.path.join(output_folder, 'calibration_plot.png'), dpi=300)
        plt.close()

        # 5. SHAP Summary & feature importance
        f.write(f"--- 5. Model Interpretation ---\n")
        preprocessor = pipeline.named_steps['preprocessor']
        classifier = pipeline.named_steps['classifier']
        
        cat_features_out = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_cols)
        all_feature_names = list(numerical_cols) + list(cat_features_out)
        
        importances = classifier.feature_importances_
        feature_importance_df = pd.DataFrame({'feature': all_feature_names, 'importance': importances}).sort_values('importance', ascending=False).head(15)
        
        X_test_transformed = preprocessor.transform(X_test)
        X_test_transformed_df = pd.DataFrame(X_test_transformed, columns=all_feature_names)

        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(X_test_transformed_df)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(x='importance', y='feature', data=feature_importance_df)
        plt.title(f'Top 15 Feature Importances for {model_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, 'feature_importance.png'), dpi=300)
        plt.close()
        
        plt.figure()
        shap.summary_plot(shap_values, X_test_transformed_df, show=False)
        plt.title(f'SHAP Summary Plot for {model_name}')
        plt.tight_layout()
        plt.savefig(os.path.join(output_folder, 'shap_summary.png'), dpi=300)
        plt.close()
        print('Model evaluation completed successfully')