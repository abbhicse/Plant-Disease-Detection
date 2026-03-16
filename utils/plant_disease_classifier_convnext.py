# utils/plant_disease_classifier_convnext.py
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import timm
import os

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Load model + mapping
# =========================
def load_model(path="models/plant_disease_convnext.pth"):
    """
    Loads ConvNeXt model with the EXACT class mapping used during training.
    Returns:
        model  : torch.nn.Module
        classes: list[str]  (index → label)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at: {path}")

    checkpoint = torch.load(path, map_location=device)

    required_keys = {"model_state_dict", "classes", "arch", "num_classes"}
    if not required_keys.issubset(checkpoint.keys()):
        raise ValueError("Invalid checkpoint format. Missing required keys.")

    classes = checkpoint["classes"]
    num_classes = checkpoint["num_classes"]

    model = timm.create_model(
        checkpoint["arch"],
        pretrained=False,
        num_classes=num_classes
    )

    # STRICT loading — fail loudly if mismatch exists
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    model.to(device)
    model.eval()

    print("ConvNeXt model loaded with correct class mapping.")
    return model, classes

# =========================
# Predict single image
# =========================
def predict_disease(model, classes, leaf_img: Image.Image):
    """
    Args:
        model   : Loaded ConvNeXt model
        classes : index → class name list
        leaf_img: PIL Image

    Returns:
        str: predicted class label
    """
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    x = transform(leaf_img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        pred_idx = logits.argmax(dim=1).item()

    return classes[pred_idx]
