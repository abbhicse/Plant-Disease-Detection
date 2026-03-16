# ConvNeXt Training For Plant Disease Detection (PyTorch + CUDA)
# model_convnext.py
import os
import glob
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import timm
from tqdm.auto import tqdm
from sklearn.metrics import classification_report
from torch.amp import autocast, GradScaler

# =========================
# 0. Setup
# =========================

batch_size = 16
epochs = 30

checkpoint_dir = "models/checkpoints/convnext"
final_model_path = "models/plant_disease_convnext.pth"
report_path = "classification_report_convnext.txt"
plot_path = "plots/convnext_loss.png"
train_dir = "/kaggle/input/plant-disease/dataset/train"
val_dir = "/kaggle/input/plant-disease/dataset/valid"

os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)
os.makedirs(checkpoint_dir, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

torch.cuda.empty_cache()

# =========================
# 1. Transforms & Datasets
# =========================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)

num_classes = len(train_dataset.classes)
classes = train_dataset.classes
class_to_idx = train_dataset.class_to_idx

print("Detected classes:", num_classes)
print("Class mapping:", class_to_idx)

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
# 2. Model
# =========================

model = timm.create_model(
    "convnext_tiny",
    pretrained=True,
    num_classes=num_classes
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-4)
scaler = GradScaler(enabled=(device.type == "cuda"))

# =========================
# 3. Checkpoint Helpers
# =========================

def get_latest_checkpoint(checkpoint_dir):
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "*.pt"))
    return max(checkpoints, key=os.path.getctime) if checkpoints else None


def save_checkpoint(model, optimizer, scaler, epoch,
                    train_losses, val_losses,
                    checkpoint_dir, last_checkpoint_path):

    new_checkpoint_path = os.path.join(
        checkpoint_dir, f"epoch_{epoch + 1:02d}.pt"
    )

    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "train_losses": train_losses,
        "val_losses": val_losses,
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
# 4. Resume If Interrupted
# =========================

resume_path = get_latest_checkpoint(checkpoint_dir)
start_epoch = 0
last_checkpoint_path = resume_path

train_losses = []
val_losses = []

if resume_path:
    print(f"Resuming training from checkpoint: {resume_path}")
    checkpoint = torch.load(resume_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])

    train_losses = checkpoint["train_losses"]
    val_losses = checkpoint["val_losses"]
    start_epoch = checkpoint["epoch"] + 1
else:
    print("Starting training from scratch")

# =========================
# 5. Training Loop
# =========================

for epoch in range(start_epoch, epochs):
    epoch_start = time.time()
    print(f"\nEpoch {epoch + 1}/{epochs}")

    # ---- Train ----
    model.train()
    running_train_loss = 0.0
    total_train = 0

    train_bar = tqdm(train_loader, desc="Train", leave=False)

    for images, labels in train_bar:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        with autocast(device_type="cuda", enabled=(device.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_train_loss += loss.item() * images.size(0)
        total_train += images.size(0)

        train_bar.set_postfix(loss=running_train_loss / total_train)

    epoch_train_loss = running_train_loss / total_train
    train_losses.append(epoch_train_loss)

    # ---- Validation ----
    model.eval()
    running_val_loss = 0.0
    total_val = 0

    with torch.no_grad(), autocast(device_type="cuda", enabled=(device.type == "cuda")):
        for images, labels in tqdm(val_loader, desc="Val", leave=False):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_val_loss += loss.item() * images.size(0)
            total_val += images.size(0)

    epoch_val_loss = running_val_loss / total_val
    val_losses.append(epoch_val_loss)

    print(f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f}")
    print(f"Epoch time: {int(time.time() - epoch_start)}s")

    # ---- Save checkpoint (delete previous) ----
    last_checkpoint_path = save_checkpoint(
        model, optimizer, scaler,
        epoch, train_losses, val_losses,
        checkpoint_dir, last_checkpoint_path
    )

# =========================
# 6. Classification Report
# =========================

print("\nGenerating classification report...\n")

model.eval()
all_labels = []
all_preds = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        preds = outputs.argmax(dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

report = classification_report(all_labels, all_preds, target_names=classes)
print(report)

with open(report_path, "w") as f:
    f.write(report)

print(f"Classification report saved to: {report_path}")

# =========================
# 7. Save Final Model
# =========================

torch.save(
    {
        "arch": "convnext_tiny",
        "model_state_dict": model.state_dict(),
        "classes": classes,
        "class_to_idx": class_to_idx,
        "num_classes": num_classes,
    },
    final_model_path
)

print(f"Final model saved to: {final_model_path}")

# =========================
# 8. Plot Training Curve
# =========================

plt.figure(figsize=(8, 5))
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ConvNeXt Training Curve")
plt.legend()
plt.grid(True)
plt.savefig(plot_path)
plt.show()

print(f"Training curve saved to: {plot_path}")
