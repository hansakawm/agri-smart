"""
train_crop_model.py
────────────────────
Trains a Random Forest classifier on the Kaggle Crop Recommendation dataset.
Uses the 7 input features: N, P, K, temperature, humidity, ph, rainfall.
Outputs: models/crop_model.pkl + models/crop_scaler.pkl

Usage:
    python models/train_crop_model.py

Expected training time: < 30 seconds on any machine (no GPU needed).
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)

# ─── Paths ────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH  = os.path.join(BASE_DIR, "data", "crop_recommendation.csv")
MODEL_DIR  = os.path.dirname(os.path.abspath(__file__))

# ─── Feature columns ──────────────────────────────
FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
TARGET   = 'label'


def load_data():
    if not os.path.exists(DATA_PATH):
        print(f"❌ Dataset not found at: {DATA_PATH}")
        print("   Run: python data/load_datasets.py  first.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"✅ Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"   Classes: {sorted(df[TARGET].unique())}\n")
    return df


def preprocess(df):
    # Encode crop labels to integers
    le = LabelEncoder()
    df['label_enc'] = le.fit_transform(df[TARGET])

    X = df[FEATURES].values
    y = df['label_enc'].values

    # Scale features (important for some classifiers; RF doesn't need it
    # but kept for API consistency and future model swapping)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, le, scaler


def train_and_evaluate(X, y, le):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}\n")

    # ── Model 1: Random Forest ──
    print("Training Random Forest…")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    print(f"Random Forest accuracy:   {rf_acc * 100:.2f}%")

    # ── Model 2: Gradient Boosting ──
    print("Training Gradient Boosting…")
    gb = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )
    gb.fit(X_train, y_train)
    gb_acc = accuracy_score(y_test, gb.predict(X_test))
    print(f"Gradient Boosting accuracy: {gb_acc * 100:.2f}%")

    # Pick the better one
    best_model = rf if rf_acc >= gb_acc else gb
    best_name  = "Random Forest" if rf_acc >= gb_acc else "Gradient Boosting"
    best_acc   = max(rf_acc, gb_acc)

    print(f"\n🏆 Best model: {best_name} ({best_acc * 100:.2f}%)")

    # Cross-validation
    print("\nRunning 5-fold cross-validation on best model…")
    cv_scores = cross_val_score(best_model, X, y, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"CV scores: {[f'{s*100:.1f}%' for s in cv_scores]}")
    print(f"Mean CV accuracy: {cv_scores.mean() * 100:.2f}% ± {cv_scores.std() * 100:.2f}%")

    # Classification report
    print("\nClassification Report:")
    preds = best_model.predict(X_test)
    print(classification_report(y_test, preds, target_names=le.classes_))

    return best_model


def save_artifacts(model, scaler, le):
    model_path  = os.path.join(MODEL_DIR, "crop_model.pkl")
    scaler_path = os.path.join(MODEL_DIR, "crop_scaler.pkl")
    le_path     = os.path.join(MODEL_DIR, "crop_label_encoder.pkl")

    joblib.dump(model,  model_path)
    joblib.dump(scaler, scaler_path)
    joblib.dump(le,     le_path)

    print(f"\n💾 Saved:")
    print(f"   {model_path}")
    print(f"   {scaler_path}")
    print(f"   {le_path}")


def predict_sample(model, scaler, le):
    """Quick smoke test with a known rice-like sample."""
    sample = np.array([[80, 40, 40, 25.0, 82.0, 6.5, 220.0]])
    sample_scaled = scaler.transform(sample)

    probs = model.predict_proba(sample_scaled)[0]
    top5_idx = np.argsort(probs)[::-1][:5]

    print("\n🧪 Sample prediction (N=80, P=40, K=40, 25°C, 82%, pH 6.5, 220mm):")
    for i, idx in enumerate(top5_idx):
        print(f"  {i+1}. {le.classes_[idx]:15s} {probs[idx]*100:.1f}%")


# ─── Entry point ──────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print(" AgriSmart — Crop Recommendation Model Trainer")
    print("=" * 55 + "\n")

    df              = load_data()
    X, y, le, scaler = preprocess(df)
    model           = train_and_evaluate(X, y, le)
    save_artifacts(model, scaler, le)
    predict_sample(model, scaler, le)

    print("\n✅ Done. Model is ready.")
    print("   Next: python models/train_disease_model.py")
