"""
load_datasets.py
────────────────
Downloads both datasets from Kaggle using kagglehub.
Run this ONCE before training any models.

Usage:
    python data/load_datasets.py
"""

import os
import kagglehub
import pandas as pd
import shutil

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

# ══════════════════════════════════════════════════
# Dataset 1: Crop Recommendation
# ══════════════════════════════════════════════════

def load_crop_dataset():
    print("📥 Downloading Crop Recommendation Dataset...")

    path = kagglehub.dataset_download("atharvaingle/crop-recommendation-dataset")
    print(f"Downloaded to: {path}")

    # Find the CSV file
    csv_file = None
    for root, dirs, files in os.walk(path):
        for f in files:
            if f.endswith(".csv"):
                csv_file = os.path.join(root, f)
                break

    if not csv_file:
        print("❌ CSV file not found in downloaded dataset.")
        return None

    df = pd.read_csv(csv_file)
    print(f"\n✅ Crop dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print("Columns:", list(df.columns))
    print("Crop classes:", sorted(df['label'].unique()))
    print("\nFirst 3 rows:")
    print(df.head(3))

    # Save locally
    out_path = os.path.join(DATA_DIR, "crop_recommendation.csv")
    df.to_csv(out_path, index=False)
    print(f"\n💾 Saved to: {out_path}")
    return df


# ══════════════════════════════════════════════════
# Dataset 2: PlantVillage (Pest & Disease)
# ══════════════════════════════════════════════════

def load_disease_dataset():
    print("\n📥 Downloading PlantVillage Disease Dataset...")
    print("Note: This is ~1.5GB. Please be patient.\n")

    path = kagglehub.dataset_download("emmarex/plantdisease")
    print(f"\n✅ PlantVillage dataset downloaded to: {path}")

    # Walk and count
    total_images = 0
    classes_found = []
    for root, dirs, files in os.walk(path):
        imgs = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if imgs:
            class_name = os.path.basename(root)
            classes_found.append(class_name)
            total_images += len(imgs)

    print(f"Classes found:  {len(classes_found)}")
    print(f"Total images:   {total_images}")

    # Save path for trainer
    path_file = os.path.join(DATA_DIR, "plantvillage_path.txt")
    with open(path_file, "w") as f:
        f.write(path)
    print(f"\n💾 Dataset path saved to: {path_file}")
    return path


# ══════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 55)
    print(" AgriSmart — Dataset Loader")
    print("=" * 55)

    crop_df      = load_crop_dataset()
    disease_path = load_disease_dataset()

    print("\n" + "=" * 55)
    print("All datasets ready. Next steps:")
    print("  1. python models/train_crop_model.py")
    print("  2. python models/train_disease_model.py")
    print("  3. python app.py")
    print("=" * 55)