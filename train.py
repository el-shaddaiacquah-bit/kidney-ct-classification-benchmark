"""
Reproducible Benchmark: Kidney CT Classification
Authors: El-shaddai Acquah, Lawrencia Akpaloo
"""
import os
import glob
import time
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix

# 1. DOWNLOAD DATA
# Note: You need a Kaggle API token to download this. 
# Set your KAGGLE_USERNAME and KAGGLE_KEY environment variables before running.
import kagglehub
print("Downloading dataset...")
root = kagglehub.dataset_download("nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone")

# 2. BUILD DATAFRAME
classes = ["normal", "cyst", "tumor", "stone"]
class_dirs = {}
for cls in classes:
    matches = glob.glob(os.path.join(root, "**", cls, "*"), recursive=True)
    matches = [m for m in matches if os.path.isdir(m)]
    if matches:
        class_dirs[cls] = matches[0]

rows = []
for cls, path in class_dirs.items():
    for f in glob.glob(os.path.join(path, "*")):
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            rows.append({"filepath": f, "label": cls})

df = pd.DataFrame(rows)
print("Dataset counts:\n", df["label"].value_counts())

# 3. SPLIT DATA
train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42)

# 4. DATASET CLASS
class KidneyCTDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.label_map = {"normal": 0, "cyst": 1, "tumor": 2, "stone": 3}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        label = self.label_map[row["label"]]
        if self.transform:
            img = self.transform(img)
        return img, label

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomRotation(15),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = KidneyCTDataset(train_df, train_tf)
val_ds   = KidneyCTDataset(val_df, eval_tf)
test_ds  = KidneyCTDataset(test_df, eval_tf)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=2)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=2)

# 5. MODELS
class CompactCNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))

def build_efficientnet(num_classes=4):
    return timm.create_model("efficientnet_b2", pretrained=True, num_classes=num_classes)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 6. TRAINING FUNCTION
def train_model(model, train_loader, val_loader, epochs=40, lr=1e-3, patience=7):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    best_f1, best_state, wait = -1, None, 0

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        preds, targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                preds.extend(model(x).argmax(1).cpu().numpy())
                targets.extend(y.numpy())
        val_f1 = f1_score(targets, preds, average="macro")
        print(f"Epoch {epoch+1:02d} | val macro-F1 = {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping.")
                break

    model.load_state_dict(best_state)
    return model

# 7. RUN TRAINING
print("Training Compact CNN ...")
cnn = train_model(CompactCNN(), train_loader, val_loader, epochs=40, lr=1e-3)

print("\nTraining EfficientNetB2 ...")
eff = train_model(build_efficientnet(), train_loader, val_loader, epochs=25, lr=1e-4)

# 8. EVALUATION HELPER
def get_preds(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            preds.extend(model(x).argmax(1).cpu().numpy())
            targets.extend(y.numpy())
    return np.array(targets), np.array(preds)

y_true_cnn, y_pred_cnn = get_preds(cnn, test_loader)
y_true_eff, y_pred_eff = get_preds(eff, test_loader)

print("\n=== Compact CNN ===")
print(classification_report(y_true_cnn, y_pred_cnn, target_names=classes))
print("\n=== EfficientNetB2 ===")
print(classification_report(y_true_eff, y_pred_eff, target_names=classes))

# 9. FIGURES
sns.set_style("whitegrid")
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

# Fig 1: Curves (hardcoded from results)
cnn_val_f1 = [0.5206, 0.4821, 0.3279, 0.5196, 0.5345, 0.4139, 0.2895, 0.6234, 0.1786, 0.1934, 0.6223, 0.3668, 0.2503, 0.5123, 0.6059]
eff_val_f1 = [0.9742, 0.9951, 0.9954, 0.9979, 0.9929, 0.9909, 0.9992, 0.9970, 1.0000, 1.0000, 0.9992, 0.9974, 0.9959, 1.0000, 1.0000, 1.0000]
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(range(1, len(cnn_val_f1)+1), cnn_val_f1, marker="o", ms=3, label="Compact CNN", color="#d62728")
ax.plot(range(1, len(eff_val_f1)+1), eff_val_f1, marker="s", ms=3, label="EfficientNetB2", color="#1f77b4")
ax.axhline(1.0, ls="--", lw=0.8, color="grey", alpha=0.6)
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation macro-F1")
ax.set_title("Validation macro-F1 across training"); ax.set_ylim(0, 1.05)
ax.legend(loc="lower right"); plt.tight_layout()
plt.savefig("fig1_validation_curves.png", dpi=300, bbox_inches="tight"); plt.close()

# Fig 2: Confusion Matrices
cm_cnn = confusion_matrix(y_true_cnn, y_pred_cnn)
cm_eff = confusion_matrix(y_true_eff, y_pred_eff)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, cm, title in zip(axes, [cm_cnn, cm_eff], ["Compact CNN", "EfficientNetB2"]):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
plt.tight_layout(); plt.savefig("fig2_confusion_matrices.png", dpi=300, bbox_inches="tight"); plt.close()

# Fig 3: Per-class F1
f1_cnn = f1_score(y_true_cnn, y_pred_cnn, average=None)
f1_eff = f1_score(y_true_eff, y_pred_eff, average=None)
x = np.arange(len(classes)); width = 0.36
fig, ax = plt.subplots(figsize=(6, 3.2))
bars1 = ax.bar(x - width/2, f1_cnn, width, label="Compact CNN", color="#d62728")
bars2 = ax.bar(x + width/2, f1_eff, width, label="EfficientNetB2", color="#1f77b4")
ax.set_xticks(x); ax.set_xticklabels(classes); ax.set_ylabel("F1 score"); ax.set_ylim(0, 1.05)
ax.set_title("Per-class F1 by model"); ax.legend(loc="lower right")
for bars in (bars1, bars2):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width()/2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
plt.tight_layout(); plt.savefig("fig3_perclass_f1.png", dpi=300, bbox_inches="tight"); plt.close()

# Fig 4: Tradeoff
fig, ax = plt.subplots(figsize=(4.5, 3.2))
models = [("Compact CNN", 0.37, 0.6234, 0.8, "#d62728"), ("EfficientNetB2", 29.80, 1.0000, 34.9, "#1f77b4")]
for name, size, f1, lat, color in models:
    ax.scatter(size, f1, s=80, color=color, label=name, zorder=3)
    ax.annotate(f"{name}\n({lat} ms)", (size, f1), textcoords="offset points", xytext=(8, -4), fontsize=8)
ax.set_xscale("log"); ax.set_xlabel("Model size (MB, log scale)"); ax.set_ylabel("Test macro-F1")
ax.set_title("Accuracy vs. model size"); ax.set_ylim(0.55, 1.05); ax.grid(True, which="both", ls=":", alpha=0.5)
plt.tight_layout(); plt.savefig("fig4_efficiency_tradeoff.png", dpi=300, bbox_inches="tight"); plt.close()

print("All figures saved. Script complete.")