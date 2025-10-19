import joblib
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

def save_model(model, path='models/best_model.joblib'):
    joblib.dump(model, path)
    print(f"Model saved at {path}")

def load_model(path='models/best_model.joblib'):
    return joblib.load(path)

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def evaluate_model(model, X, y):
    y_pred = model.predict(X)
    return {
        'RMSE': rmse(y, y_pred),
        'R2': r2_score(y, y_pred)
    }
