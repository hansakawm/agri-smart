# AgriSmart
**Smart Crop Recommendation System for Microclimates with Integrated Pest and Disease Detection**

Final Year Project · W.M Hansaka Weerasekara (E201578) · London Metropolitan University

---

## Project Structure

```
agri_smart/
├── app.py                          ← Flask app & API routes
├── requirements.txt
│
├── data/
│   └── load_datasets.py            ← Download both Kaggle datasets
│
├── models/
│   ├── train_crop_model.py         ← Train Random Forest on crop dataset
│   ├── train_disease_model.py      ← Train EfficientNet on PlantVillage
│   ├── crop_recommender.py         ← Inference (used by Flask)
│   └── disease_detector.py         ← Inference (used by Flask)
│
├── static/
│   ├── css/style.css
│   └── js/main.js
│
├── templates/
│   ├── base.html
│   ├── index.html                  ← Home / landing page
│   ├── crop_recommendation.html    ← Module 1 UI
│   ├── disease_detection.html      ← Module 2 UI
│   ├── results.html                ← Session history
│   └── about.html                  ← Project info
│
└── uploads/                        ← Temp image uploads
```

---

## Setup (Step by Step)

### 1. Prerequisites
- Python 3.10+
- VS Code
- NVIDIA RTX 3050 with CUDA 12.x drivers installed

### 2. Install dependencies

```bash
cd agri_smart

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

pip install -r requirements.txt

# Install PyTorch with CUDA support (RTX 3050)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Set up Kaggle credentials (one-time)
1. Go to https://www.kaggle.com → Account → API → Create New Token
2. Download `kaggle.json`
3. Place it at: `C:\Users\<YourName>\.kaggle\kaggle.json`

### 4. Download datasets

```bash
python data/load_datasets.py
```

This downloads:
- `Crop Recommendation Dataset` (2,200 records CSV) → `data/crop_recommendation.csv`
- `PlantVillage Disease Dataset` (~1.5GB images) → cached by kagglehub

---

## Training the Models

### Crop Recommendation (fast — ~30 sec, no GPU needed)

```bash
python models/train_crop_model.py
```

Expected output: ~97–99% accuracy with Random Forest.

Saved to: `models/crop_model.pkl`

---

### Disease Detection (slow — ~45–90 min on RTX 3050)

```bash
python models/train_disease_model.py
```

- Uses EfficientNet-B0 with ImageNet transfer learning
- FP16 mixed precision keeps VRAM under 4GB
- Batch size 32 — safe for your RTX 3050 4GB

Saved to: `models/disease_model_best.pth`

---

## Run the Web App

```bash
python app.py
```

Open: http://localhost:5000

---

## Datasets

| Dataset | Purpose | Source |
|---------|---------|--------|
| Kaggle Crop Recommendation | Train crop ML model | [Link](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) |
| PlantVillage (Emmarex) | Train disease CNN | [Link](https://www.kaggle.com/datasets/emmarex/plantdisease) |

---

## Model Notes

**Crop Recommendation**
- Algorithm: Random Forest (200 trees) vs Gradient Boosting — best is auto-selected
- Features: N, P, K, temperature, humidity, pH, rainfall
- Target: 22 crop classes
- 
<img width="571" height="787" alt="Crop Adviser" src="https://github.com/user-attachments/assets/773408a5-f3a6-4c0b-8b35-5c7d224d60c3" />



**Disease Detection**
- Architecture: EfficientNet-B0 (pretrained ImageNet → fine-tuned on PlantVillage)
- Classes: 38 disease/healthy categories across 14 crop species
- Input: 224×224 RGB leaf image

<img width="550" height="816" alt="Disease Scan" src="https://github.com/user-attachments/assets/483ce5ed-69f8-4c0a-9c57-5c2684ddf5bb" />


---

## Author
W.M Hansaka Weerasekara


