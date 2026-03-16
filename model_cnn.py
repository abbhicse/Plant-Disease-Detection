# Custom CNN Training For Plant Disease Detection (PyTorch + CUDA)
# model_cnn.py
import os
import glob
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm.auto import tqdm

# =========================
# 0. Setup
# =========================

input_size = (150, 150)   # (H, W)
batch_size = 32
epochs = 30
checkpoint_dir = "models/checkpoints/cnn"
final_model_path = "models/plant_disease_cnn.pth"
report_path = "classification_report_cnn.txt"

train_dir = "dataset/train"   
val_dir = "dataset/valid"     

os.makedirs("models", exist_ok=True)
os.makedirs(checkpoint_dir, exist_ok=True)
os.makedirs("plots", exist_ok=True)

# Device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# =========================
# 1. Transforms & Datasets
# =========================

# Data augmentation similar to your TF ImageDataGenerator
train_transform = transforms.Compose([
    transforms.Resize(input_size),
    transforms.RandomRotation(10),
    transforms.RandomResizedCrop(input_size, scale=(0.8, 1.0)),  # approx zoom_range
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),  # scales to [0, 1]
])

val_transform = transforms.Compose([
    transforms.Resize(input_size),
    transforms.CenterCrop(input_size),
    transforms.ToTensor(),
])

# Use your existing train & valid folders
train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)

num_classes = len(train_dataset.classes)
print("Detected classes:", num_classes)
print("Train class indices:", train_dataset.class_to_idx)
print("Val class indices:  ", val_dataset.class_to_idx)

# IMPORTANT:
# Make sure class folder names in train and valid are identical,
# so class_to_idx mapping is consistent.

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0
)

# =========================
# 2. CNN Model Definition
# =========================

class PlantDiseaseCNN(nn.Module):
    def __init__(self, num_classes):
        super(PlantDiseaseCNN, self).__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 150 -> 75

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 75 -> 37/38

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # ~37 -> ~18

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # ~18 -> ~9
        )

        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),              # 256 * 1 * 1 -> 256
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x  # logits

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

# =========================
# 3. Checkpoint Helpers
# =========================

def get_latest_checkpoint(checkpoint_dir):
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "*.pth"))
    return max(checkpoints, key=os.path.getctime) if checkpoints else None


def save_checkpoint(model, optimizer, epoch, best_val_loss,
                    best_model_state_dict, checkpoint_dir, last_checkpoint_path):
    new_checkpoint_path = os.path.join(
        checkpoint_dir, f"epoch_{epoch + 1:02d}.pth"
    )

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "best_model_state_dict": best_model_state_dict
    }

    torch.save(state, new_checkpoint_path)
    print(f"Saved checkpoint: {new_checkpoint_path}")

    if last_checkpoint_path and os.path.exists(last_checkpoint_path):
        try:
            os.remove(last_checkpoint_path)
            print(f"Deleted previous checkpoint: {last_checkpoint_path}")
        except Exception as e:
            print(f"Error deleting old checkpoint: {e}")

    return new_checkpoint_path

# =========================
# 4. Model, Optimizer, Loss, Resume
# =========================

model = PlantDiseaseCNN(num_classes=num_classes).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

patience = 5
best_val_loss = float("inf")
best_model_state_dict = None
no_improve_epochs = 0

resume_path = get_latest_checkpoint(checkpoint_dir)
start_epoch = 0
last_checkpoint_path = resume_path

if resume_path:
    print(f"Resuming training from checkpoint: {resume_path}")
    checkpoint = torch.load(resume_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    best_val_loss = checkpoint.get("best_val_loss", float("inf"))
    best_model_state_dict = checkpoint.get(
        "best_model_state_dict",
        model.state_dict()
    )
else:
    print("Starting training from scratch")
    best_model_state_dict = model.state_dict()

# =========================
# 5. Training Loop (with tqdm + ETA)
# =========================

def fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d}h {m:02d}m {s:02d}s"
    else:
        return f"{m:02d}m {s:02d}s"

train_losses = []
val_losses = []

for epoch in range(start_epoch, epochs):
    epoch_start_time = time.time()
    print(f"\nEpoch {epoch + 1}/{epochs}")

    # ---- Train ----
    model.train()
    running_train_loss = 0.0
    total_train = 0

    train_bar = tqdm(
        train_loader,
        desc=f"Train {epoch + 1}/{epochs}",
        unit="batch",
        leave=False
    )

    for images, labels in train_bar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_train_loss += loss.item() * images.size(0)
        total_train += images.size(0)

        current_train_loss = running_train_loss / total_train
        train_bar.set_postfix(loss=f"{current_train_loss:.4f}")

    epoch_train_loss = running_train_loss / total_train
    train_losses.append(epoch_train_loss)

    # ---- Validation ----
    model.eval()
    running_val_loss = 0.0
    total_val = 0

    val_bar = tqdm(
        val_loader,
        desc=f"Val   {epoch + 1}/{epochs}",
        unit="batch",
        leave=False
    )

    with torch.no_grad():
        for images, labels in val_bar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_val_loss += loss.item() * images.size(0)
            total_val += images.size(0)

            current_val_loss = running_val_loss / total_val
            val_bar.set_postfix(loss=f"{current_val_loss:.4f}")

    epoch_val_loss = running_val_loss / total_val
    val_losses.append(epoch_val_loss)

    epoch_time = time.time() - epoch_start_time
    remaining_epochs = epochs - (epoch + 1)
    eta_secs = remaining_epochs * epoch_time

    print(f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")
    print(f"Epoch time: {fmt_time(epoch_time)} | ETA for remaining epochs: {fmt_time(eta_secs)}")

    # ---- Early Stopping & Best Model Tracking ----
    if epoch_val_loss < best_val_loss:
        print(f"Val loss improved from {best_val_loss:.4f} to {epoch_val_loss:.4f}")
        best_val_loss = epoch_val_loss
        best_model_state_dict = model.state_dict()
        no_improve_epochs = 0
    else:
        no_improve_epochs += 1
        print(f"No improvement for {no_improve_epochs}/{patience} epochs")

    # Save checkpoint and delete previous
    last_checkpoint_path = save_checkpoint(
        model, optimizer, epoch, best_val_loss,
        best_model_state_dict, checkpoint_dir, last_checkpoint_path
    )

    if no_improve_epochs >= patience:
        print("Early stopping triggered.")
        break

# Restore best model
model.load_state_dict(best_model_state_dict)

# =========================
# 6. Precision / Recall / F1 (on validation set)
# =========================

print("\nCalculating Precision, Recall, and F1 Score on validation set...\n")

model.eval()
all_labels = []
all_preds = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, preds = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}
target_names = [idx_to_class[i] for i in range(num_classes)]

report = classification_report(all_labels, all_preds, target_names=target_names)
print(report)

with open(report_path, "w") as f:
    f.write(report)

print(f"Classification report saved to: {report_path}")

# =========================
# 7. Save Final Model
# =========================

torch.save(model.state_dict(), final_model_path)
print(f"Final model weights saved to: {final_model_path}")

# =========================
# 8. Plot Training Curve
# =========================

def plot_loss(train_loss, val_loss):
    plt.figure(figsize=(8, 5))
    plt.plot(train_loss, label="Train Loss")
    plt.plot(val_loss, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CNN Training Curve (PyTorch)")
    plt.legend()
    plt.grid(True)
    plt.savefig("plots/cnn_loss.png")
    plt.show()

plot_loss(train_losses, val_losses)
