import joblib

def save_model(pipeline, filepath):
    """Save the model"""
    joblib.dump(pipeline, f"{filepath}/model.joblib")
    print(f"Model saved to: {filepath}")

def load_model(filepath):
    """Load the model to use"""
    pipeline = joblib.load(f"{filepath}/model.joblib")
    print(f"Loaded model from: {filepath}")
    return pipeline