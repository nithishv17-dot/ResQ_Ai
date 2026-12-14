from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import timm

# Resolve path relative to this project directory (works cross-platform)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "dinov2_bug_bite_phase2_soc_best.pth"


class BugBiteClassifier(nn.Module):
    def __init__(self, in_features=384, n_classes=8, img_size=224):
        super().__init__()
        self.encoder = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=False,
            num_classes=0,
            img_size=img_size,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(0.35),
            nn.Linear(in_features, n_classes),
        )

    def forward(self, x):
        return self.head(self.encoder(x))


def load_local_model(ckpt_path: Path = MODEL_PATH):
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    classes = checkpoint["classes"]
    img_size = checkpoint.get("img_size", 224)

    model = BugBiteClassifier(n_classes=len(classes), img_size=img_size).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, classes, img_size, device


model, CLASSES, IMG_SIZE, DEVICE = load_local_model()

base_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def predict_probs_with_tta(image: Image.Image) -> np.ndarray:
    """Returns normalized 8-class numpy float32 probability vector via horizontal-flip TTA."""
    img_rgb = image.convert("RGB")
    img_flip = img_rgb.transpose(Image.FLIP_LEFT_RIGHT)
    batch = torch.stack([base_tf(img_rgb), base_tf(img_flip)]).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1).mean(dim=0).cpu().numpy()

    total = float(probs.sum())
    if total > 0.0:
        probs = probs / total
    return probs.astype("float32")


def predict_with_tta(image: Image.Image, top_k: int = 3):
    probs = predict_probs_with_tta(image)
    top_idxs = probs.argsort()[::-1][:top_k]
    return {
        "top_predictions": [
            {"class": CLASSES[int(idx)], "confidence": round(float(probs[int(idx)]) * 100, 2)}
            for idx in top_idxs
        ],
        "all_probabilities": {
            CLASSES[i]: round(float(probs[i]) * 100, 2) for i in range(len(CLASSES))
        },
        "raw_probabilities": [float(probs[i]) for i in range(len(CLASSES))],
    }
