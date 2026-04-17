"""
disease_detector.py
────────────────────
Inference module for plant disease detection.
Loaded by app.py at runtime.

Usage (from Flask):
    from models.disease_detector import predict_disease
    result = predict_disease(file_storage_object)
"""

import os
import io
import json

import torch
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import EfficientNet_B0_Weights
from PIL import Image

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Treatment advice map ──────────────────────────────
# Extend this as you add more classes from PlantVillage
TREATMENT_MAP = {
    "Tomato___Early_blight":
        "Apply copper-based fungicide. Remove infected lower leaves. Avoid wetting foliage.",
    "Tomato___Late_blight":
        "Apply systemic fungicide (metalaxyl). Destroy severely infected plants promptly.",
    "Tomato___Leaf_Mold":
        "Improve greenhouse ventilation. Apply mancozeb or chlorothalonil.",
    "Tomato___Bacterial_spot":
        "Use copper bactericide sprays. Avoid working with wet plants.",
    "Tomato___healthy":
        "Plant appears healthy. No action needed. Continue regular care.",
    "Potato___Early_blight":
        "Apply fungicide (mancozeb or chlorothalonil). Remove infected foliage.",
    "Potato___Late_blight":
        "Apply systemic fungicide immediately. Destroy infected plant material.",
    "Potato___healthy":
        "Plant appears healthy. No treatment needed.",
    "Corn_(maize)___Common_rust_":
        "Apply triazole fungicide at first sign. Ensure good air circulation.",
    "Corn_(maize)___healthy":
        "Plant appears healthy. Continue normal care.",
}

DEFAULT_TREATMENT = (
    "Consult a local agricultural extension officer for treatment guidance. "
    "Isolate affected plants to prevent spread."
)

# ─── Lazy loading ──────────────────────────────────────
_model   = None
_classes = None
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMG_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def _load():
    global _model, _classes
    if _model is None:
        model_path   = os.path.join(MODEL_DIR, "disease_model_best.pth")
        classes_path = os.path.join(MODEL_DIR, "disease_classes.json")

        # Fall back to final checkpoint if best doesn't exist
        if not os.path.exists(model_path):
            model_path = os.path.join(MODEL_DIR, "disease_model.pth")

        if not os.path.exists(model_path) or not os.path.exists(classes_path):
            raise FileNotFoundError(
                "Disease model not found. Run: python models/train_disease_model.py"
            )

        with open(classes_path) as f:
            class_map = json.load(f)
        _classes = [class_map[str(i)] for i in range(len(class_map))]

        num_classes = len(_classes)
        _model = models.efficientnet_b0(weights=None)
        import torch.nn as nn
        in_features = _model.classifier[1].in_features
        _model.classifier = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, num_classes),
        )
        _model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        _model.to(DEVICE).eval()


def predict_disease(file_storage, top_n: int = 3) -> dict:
    """
    Run disease detection on an uploaded image.

    Parameters
    ----------
    file_storage : FileStorage (Flask) or bytes or file-like object
    top_n        : how many top predictions to return

    Returns
    -------
    dict: {
        'status':     'ok',
        'crop':       str,
        'disease':    str,
        'confidence': float,
        'treatment':  str,
        'top':        [{'label': str, 'confidence': float}, ...],
    }
    """
    _load()

    # Accept Flask FileStorage or raw bytes
    if hasattr(file_storage, 'read'):
        img_bytes = file_storage.read()
    else:
        img_bytes = file_storage

    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tensor = IMG_TRANSFORM(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = _model(tensor)
        probs  = F.softmax(logits, dim=1)[0].cpu()

    top_idx = torch.argsort(probs, descending=True)[:top_n].tolist()

    # Parse class name like "Tomato___Early_blight" → crop + disease
    raw_label  = _classes[top_idx[0]]
    parts      = raw_label.split("___")
    crop_name  = parts[0].replace("_", " ").strip()
    disease    = parts[1].replace("_", " ").strip() if len(parts) > 1 else raw_label
    confidence = float(probs[top_idx[0]]) * 100

    treatment  = TREATMENT_MAP.get(raw_label, DEFAULT_TREATMENT)

    top_predictions = [
        {
            'label':      _classes[i],
            'confidence': round(float(probs[i]) * 100, 1)
        }
        for i in top_idx
    ]

    return {
        'status':     'ok',
        'crop':       crop_name,
        'disease':    disease,
        'confidence': round(confidence, 1),
        'treatment':  treatment,
        'top':        top_predictions,
    }
