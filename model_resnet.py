# model_resnet.py
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import timm
from sklearn.metrics import classification_report
from tqdm.auto import tqdm

# =========================
# 0. Setup
# =========================

torch.cuda.empty_cache()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

PLANT_CLASSES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
    'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 'Cherry_(including_sour)___healthy',
    'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 'Corn_(maize)___Common_rust_',
    'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy',
    'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
    'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
    'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy',
    'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy',
    'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew',
    'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot',
    'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold',
    'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite',
    'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato___Tomato_mosaic_virus', 'Tomato___healthy'
]

# =========================
# 1. Data transforms
# =========================

IMG_SIZE = 224

transform_train = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

transform_val = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

train_dir = 'dataset/train'
val_dir = 'dataset/valid'

BATCH_SIZE = 16
NUM_WORKERS = 0  # Windows compatibility

train_loader = DataLoader(
    datasets.ImageFolder(train_dir, transform=transform_train),
    batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS
)

val_loader = DataLoader(
    datasets.ImageFolder(val_dir, transform=transform_val),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS
)

print(f"Training samples: {len(train_loader.dataset)}, Validation samples: {len(val_loader.dataset)}")

# =========================
# 2. Build Model
# =========================

def build_model():
    model = timm.create_model("resnet18", pretrained=True)
    model.reset_classifier(num_classes=len(PLANT_CLASSES))
    return model.to(device)

# =========================
# Helper for time formatting
# =========================

def fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}h {m:02d}m {s:02d}s" if h > 0 else f"{m:02d}m {s:02d}s"

# =========================
# 3. Training Function (AMP + Last Checkpoint Only)
# =========================

def train_model(model, epochs=30, lr=1e-4, accum_steps=4):
    from torch.cuda import amp

    scaler = amp.GradScaler(device="cuda")
    autocast = amp.autocast

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr)

    checkpoint_dir = "models/checkpoints/resnet"
    os.makedirs(checkpoint_dir, exist_ok=True)

    start_epoch = 0
    checkpoints = sorted([f for f in os.listdir(checkpoint_dir) if f.endswith(".pt")])

    if checkpoints:
        last_ckpt = os.path.join(checkpoint_dir, checkpoints[-1])
        ckpt = torch.load(last_ckpt, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"]
        print(f"Resumed from checkpoint: {last_ckpt}")
    else:
        print("Starting training from scratch.")

    train_losses, val_losses = [], []

    for epoch in range(start_epoch, epochs):
        epoch_start = time.time()
        print(f"\nEpoch {epoch + 1}/{epochs}")

        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        correct = 0

        train_bar = tqdm(enumerate(train_loader), total=len(train_loader),
                         desc=f"Train {epoch+1}/{epochs}", unit="batch", leave=False)

        for step, (images, labels) in train_bar:
            images, labels = images.to(device), labels.to(device)

            with autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels) / accum_steps

            scaler.scale(loss).backward()

            if (step + 1) % accum_steps == 0 or (step + 1 == len(train_loader)):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            total_loss += loss.item() * images.size(0) * accum_steps
            correct += (outputs.argmax(dim=1) == labels).sum().item()

            avg_loss = total_loss / ((step + 1) * images.size(0))
            train_bar.set_postfix(loss=f"{avg_loss:.4f}")

        avg_train_loss = total_loss / len(train_loader.dataset)
        train_acc = correct / len(train_loader.dataset)
        train_losses.append(avg_train_loss)

        # =========================
        # Validation
        # =========================
        model.eval()
        total_val_loss = 0.0
        correct = 0
        seen = 0

        val_bar = tqdm(val_loader, desc=f"Val {epoch+1}/{epochs}", unit="batch", leave=False)

        with torch.no_grad():
            for images, labels in val_bar:
                images, labels = images.to(device), labels.to(device)

                with autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                total_val_loss += loss.item() * images.size(0)
                correct += (outputs.argmax(dim=1) == labels).sum().item()
                seen += images.size(0)

                avg_val_loss = total_val_loss / seen
                val_bar.set_postfix(loss=f"{avg_val_loss:.4f}")

        avg_val_loss = total_val_loss / len(val_loader.dataset)
        val_acc = correct / len(val_loader.dataset)
        val_losses.append(avg_val_loss)

        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.4f}")
        print(f"⏱Epoch Time: {fmt_time(time.time() - epoch_start)}")

        # =========================
        # Save latest checkpoint & delete previous
        # =========================
        ckpt_name = f"epoch_{epoch+1:02d}.pt"
        ckpt_path = os.path.join(checkpoint_dir, ckpt_name)

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "accuracy": val_acc
        }, ckpt_path)
        print(f"Saved checkpoint: {ckpt_path}")

        # Delete previous checkpoint
        if epoch > 0:
            prev_ckpt_name = f"epoch_{epoch:02d}.pt"
            prev_ckpt_path = os.path.join(checkpoint_dir, prev_ckpt_name)
            if os.path.exists(prev_ckpt_path):
                os.remove(prev_ckpt_path)
                print(f"Deleted previous checkpoint: {prev_ckpt_path}")

    # =========================
    # Classification Report
    # =========================
    print("\nGenerating classification report...\n")
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            with autocast("cuda"):
                outputs = model(images)
            y_pred.extend(outputs.argmax(dim=1).cpu().numpy())
            y_true.extend(labels.numpy())

    report = classification_report(y_true, y_pred, target_names=PLANT_CLASSES)
    print(report)

    with open("classification_report_resnet.txt", "w") as f:
        f.write(report)

    # Save final model
    final_path = "models/model_resnet18.pt"
    torch.save(model.state_dict(), final_path)
    print(f"Final model saved at: {final_path}")

    plot_loss(train_losses, val_losses)

# =========================
# 6. Plot Loss
# =========================

def plot_loss(train_losses, val_losses):
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.title("ResNet18 Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()
    os.makedirs("plots", exist_ok=True)
    plt.savefig("plots/resnet18_loss.png")
    plt.show()

# =========================
# 7. Run
# =========================

if __name__ == "__main__":
    model = build_model()
    train_model(model, epochs=30, lr=1e-4, accum_steps=4)  # Effective batch size = 16*4 = 64
