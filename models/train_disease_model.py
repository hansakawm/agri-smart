"""
train_disease_model.py
───────────────────────
Trains EfficientNet-B0 on PlantVillage dataset.
Two-phase training: warm-up (head only) then fine-tune (full network).

Usage:
    python models/train_disease_model.py
"""

import os, sys, json, time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from torchvision.models import EfficientNet_B0_Weights

MODEL_DIR      = os.path.dirname(os.path.abspath(__file__))
BASE_DIR       = os.path.dirname(MODEL_DIR)
DATA_PATH_FILE = os.path.join(BASE_DIR, "data", "plantvillage_path.txt")

IMG_SIZE        = 224
BATCH_SIZE      = 32
WARMUP_EPOCHS   = 5
FINETUNE_EPOCHS = 10
NUM_WORKERS     = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def get_path():
    if not os.path.exists(DATA_PATH_FILE):
        print("Run: python data/load_datasets.py first"); sys.exit(1)
    with open(DATA_PATH_FILE) as f:
        return f.read().strip()

def build_loaders(data_path):
    train_ds = datasets.ImageFolder(data_path, transform=train_tf)
    val_ds   = datasets.ImageFolder(data_path, transform=val_tf)

    n_val   = int(len(train_ds) * 0.15)
    n_train = len(train_ds) - n_val

    indices = torch.randperm(len(train_ds), generator=torch.Generator().manual_seed(42)).tolist()
    train_idx, val_idx = indices[n_val:], indices[:n_val]

    train_sub = torch.utils.data.Subset(train_ds, train_idx)
    val_sub   = torch.utils.data.Subset(val_ds,   val_idx)

    print(f"  Total:   {len(train_ds)}")
    print(f"  Train:   {len(train_sub)}")
    print(f"  Val:     {len(val_sub)}")
    print(f"  Classes: {len(train_ds.classes)}")

    tl = DataLoader(train_sub, batch_size=BATCH_SIZE, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=True)
    vl = DataLoader(val_sub,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    return tl, vl, train_ds.classes

def build_model(num_classes):
    m = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    for p in m.parameters():
        p.requires_grad = False
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_f, num_classes))
    return m.to(DEVICE)

def run_epoch(model, loader, criterion, optimizer=None):
    model.train() if optimizer else model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        if optimizer:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda'):
                out  = model(imgs)
                loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                out  = model(imgs)
                loss = criterion(out, labels)
        loss_sum += loss.item() * imgs.size(0)
        correct  += (out.argmax(1) == labels).sum().item()
        total    += imgs.size(0)
    return loss_sum / total, correct / total

def save(model, classes):
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "disease_model_best.pth"))
    with open(os.path.join(MODEL_DIR, "disease_classes.json"), "w") as f:
        json.dump({str(i): c for i, c in enumerate(classes)}, f, indent=2)

if __name__ == "__main__":
    print("="*55)
    print(" AgriSmart — Disease Trainer v2")
    print(f" Device: {DEVICE}")
    if DEVICE.type == 'cuda':
        print(f" GPU: {torch.cuda.get_device_name(0)}")
    print("="*55+"\n")

    path = get_path()
    print("Loading dataset…")
    train_loader, val_loader, classes = build_loaders(path)
    num_classes = len(classes)

    model     = build_model(num_classes)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_acc  = 0.0

    # ── Phase 1: Warm-up — head only ──────────────────
    print(f"\n── Phase 1: Warm-up ({WARMUP_EPOCHS} epochs, head only) ──")
    optimizer = optim.Adam(model.classifier.parameters(), lr=1e-3)

    for epoch in range(1, WARMUP_EPOCHS + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_loader, criterion, optimizer)
        vl, va = run_epoch(model, val_loader,   criterion)
        print(f"Epoch {epoch:2d}/{WARMUP_EPOCHS}  train_loss={tl:.4f}  train_acc={ta*100:.1f}%  val_loss={vl:.4f}  val_acc={va*100:.1f}%  ({time.time()-t0:.0f}s)")
        if va > best_acc:
            best_acc = va
            save(model, classes)
            print(f"  → Best: {best_acc*100:.2f}% — saved")

    # ── Phase 2: Fine-tune — full network ─────────────
    print(f"\n── Phase 2: Fine-tune ({FINETUNE_EPOCHS} epochs, all layers) ──")
    for p in model.parameters():
        p.requires_grad = True

    optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINETUNE_EPOCHS)
    patience_counter = 0

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_loader, criterion, optimizer)
        vl, va = run_epoch(model, val_loader,   criterion)
        scheduler.step()
        print(f"Epoch {epoch:2d}/{FINETUNE_EPOCHS}  train_loss={tl:.4f}  train_acc={ta*100:.1f}%  val_loss={vl:.4f}  val_acc={va*100:.1f}%  ({time.time()-t0:.0f}s)")
        if va > best_acc:
            best_acc = va
            patience_counter = 0
            save(model, classes)
            print(f"  → New best: {best_acc*100:.2f}% — saved")
        else:
            patience_counter += 1
            if patience_counter >= 4:
                print("  Early stopping."); break

    print(f"\n🏆 Best val accuracy: {best_acc*100:.2f}%")
    print("✅ Done. Run: python app.py")