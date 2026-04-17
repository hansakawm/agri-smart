"""
crop_recommender.py
────────────────────
Inference module for crop recommendation.
Loaded by app.py at runtime.

Usage (from Flask):
    from models.crop_recommender import predict_crop
    result = predict_crop({'N': 80, 'P': 40, 'K': 40,
                           'temperature': 25, 'humidity': 82,
                           'ph': 6.5, 'rainfall': 220})
"""

import os
import numpy as np
import joblib

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Lazy loading (only load once per server start) ──
_model  = None
_scaler = None
_le     = None


def _load():
    global _model, _scaler, _le
    if _model is None:
        model_path  = os.path.join(MODEL_DIR, "crop_model.pkl")
        scaler_path = os.path.join(MODEL_DIR, "crop_scaler.pkl")
        le_path     = os.path.join(MODEL_DIR, "crop_label_encoder.pkl")

        if not all(os.path.exists(p) for p in [model_path, scaler_path, le_path]):
            raise FileNotFoundError(
                "Model files not found. Run: python models/train_crop_model.py"
            )

        _model  = joblib.load(model_path)
        _scaler = joblib.load(scaler_path)
        _le     = joblib.load(le_path)


def predict_crop(params: dict, top_n: int = 5) -> dict:
    """
    Predict the top N suitable crops for the given field parameters.

    Parameters
    ----------
    params : dict
        Keys: N, P, K, temperature, humidity, ph, rainfall
    top_n : int
        How many top crops to return (default 5)

    Returns
    -------
    dict: {
        'crops': [{'name': str, 'confidence': float}, ...],
        'status': 'ok'
    }
    """
    _load()

    features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    x = np.array([[float(params[f]) for f in features]])
    x_scaled = _scaler.transform(x)

    probs    = _model.predict_proba(x_scaled)[0]
    top_idx  = np.argsort(probs)[::-1][:top_n]

    crops = [
        {
            'name':       _le.classes_[i],
            'confidence': round(float(probs[i]) * 100, 1)
        }
        for i in top_idx
    ]

    return {
        'status': 'ok',
        'crops':  crops,
    }
