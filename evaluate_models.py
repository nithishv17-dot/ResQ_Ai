import argparse
from datetime import datetime
import gc
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
import tensorflow as tf
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Canonical 8 classes
CANONICAL_8_CLASSES = [
    "ants",
    "bed_bugs",
    "chiggers",
    "fleas",
    "mosquitos",
    "no_bites",
    "spiders",
    "ticks",
]

# Handle singular/plural folder aliases across dataset splits
FOLDER_TO_CANONICAL = {
    "ants": "ants",
    "ant": "ants",
    "bed_bugs": "bed_bugs",
    "bed_bug": "bed_bugs",
    "chiggers": "chiggers",
    "chigger": "chiggers",
    "fleas": "fleas",
    "flea": "fleas",
    "mosquitos": "mosquitos",
    "mosquitoes": "mosquitos",
    "mosquito": "mosquitos",
    "no_bites": "no_bites",
    "no_bite": "no_bites",
    "spiders": "spiders",
    "spider": "spiders",
    "ticks": "ticks",
    "tick": "ticks",
}

CHANNEL_MEANS = np.array([170.88408, 134.76701, 118.84133], dtype=np.float32)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# ==========================================
# 1. CLI ARGUMENTS & DEFAULTS (3 MODELS IN models/)
# ==========================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="8-Class 3-Model Evaluation (Keras Stacked CNN, DINOv2 ViT, Swin-B)"
    )
    parser.add_argument(
        "--keras-weights",
        type=str,
        default=r"models\bug_bite_8class_stacked_model.keras",
        help="Path to Keras 8-class stacked CNN ensemble checkpoint",
    )
    parser.add_argument(
        "--dinov2-weights",
        type=str,
        default=r"models\dinov2_bug_bite_phase2_soc_best.pth",
        help="Path to DINOv2 ViT PyTorch checkpoint",
    )
    parser.add_argument(
        "--swin-weights",
        type=str,
        default=r"models\swin_v5_skintone_best.pth",
        help="Path to fine-tuned Swin-Base PyTorch checkpoint",
    )
    parser.add_argument(
        "--test-dir",
        type=str,
        default=r"D:\Career\PureDataSet\test" if os.path.exists(r"D:\Career\PureDataSet\test") else r"D:\Career\combined_dataset\test",
        help="Path to 8-class test dataset folder",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="model test",
        help="Folder to save evaluation CSV, confusion matrix, and error CSVs",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--swin-conf-threshold", type=float, default=0.50)
    return parser.parse_args()


# ==========================================
# 2. CANONICAL 8-CLASS DATASET LOADER
# ==========================================
class Canonical8TestDataset(Dataset):
    def __init__(self, root_dir: str, transform=None):
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"Test dataset directory not found: {os.path.abspath(root_dir)}")

        self.classes = CANONICAL_8_CLASSES
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.samples = []

        for folder_name in sorted(os.listdir(root_dir)):
            folder_path = os.path.join(root_dir, folder_name)
            if not os.path.isdir(folder_path):
                continue

            canonical = FOLDER_TO_CANONICAL.get(folder_name.lower())
            if canonical is None:
                continue

            target_idx = self.class_to_idx[canonical]
            for fname in sorted(os.listdir(folder_path)):
                ext = os.path.splitext(fname)[1].lower()
                if ext in VALID_EXTS:
                    self.samples.append((os.path.join(folder_path, fname), target_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def pil_collate(batch):
    imgs, labels = zip(*batch)
    return list(imgs), np.array(labels)


# ==========================================
# 3. MODEL LOADERS (KERAS + DINOV2 + SWIN)
# ==========================================
class BugBiteClassifier(nn.Module):
    """DINOv2 encoder + LayerNorm/Dropout/Linear classification head."""

    def __init__(self, arch_name: str, in_features: int = 384, n_classes: int = 8, img_size: int = 224):
        super().__init__()
        self.encoder = timm.create_model(
            arch_name, pretrained=False, num_classes=0, img_size=img_size
        )
        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(0.35),
            nn.Linear(in_features, n_classes),
        )

    def forward(self, x):
        return self.head(self.encoder(x))


def build_dinov2_model(weights_path: str, num_classes: int, img_size: int, device: torch.device) -> nn.Module:
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"DINOv2 checkpoint not found: {os.path.abspath(weights_path)}")

    try:
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)

    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    sd = {k.replace("module.", ""): v for k, v in sd.items()}

    embed_dim = 384
    for k, v in sd.items():
        if "cls_token" in k or "pos_embed" in k:
            embed_dim = int(v.shape[-1])
            break

    arch_map = {
        384: "vit_small_patch14_dinov2.lvd142m",
        768: "vit_base_patch14_dinov2.lvd142m",
        1024: "vit_large_patch14_dinov2.lvd142m",
    }
    arch_name = arch_map.get(embed_dim, "vit_small_patch14_dinov2.lvd142m")
    if any(k.startswith("encoder.") for k in sd):
        model = BugBiteClassifier(arch_name, in_features=embed_dim, n_classes=num_classes, img_size=img_size)
    else:
        model = timm.create_model(arch_name, pretrained=False, num_classes=num_classes, img_size=img_size)

    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def build_swin_model(weights_path: str, num_classes: int, device: torch.device) -> nn.Module:
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Swin checkpoint not found: {os.path.abspath(weights_path)}")

    try:
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(weights_path, map_location=device, weights_only=False)

    if isinstance(ckpt, nn.Module):
        return ckpt.to(device).eval()

    arch_name = "swin_base_patch4_window7_224"
    if isinstance(ckpt, dict):
        arch_name = ckpt.get("arch") or ckpt.get("model_name") or arch_name

    sd = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
    sd = {k.replace("module.", ""): v for k, v in sd.items()}

    model = timm.create_model(arch_name, pretrained=False, num_classes=num_classes)
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def build_keras_stacked_and_densenet(weights_path: str):
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Keras checkpoint not found: {os.path.abspath(weights_path)}")
    keras_model = tf.keras.models.load_model(weights_path, compile=False)
    concat_layer = next(l for l in keras_model.layers if isinstance(l, tf.keras.layers.Concatenate))
    densenet_tensor = next(
        t for t in concat_layer.input if "densenet" in t._keras_history.operation.name.lower()
    )
    probe_model = tf.keras.Model(
        inputs=keras_model.inputs,
        outputs=[keras_model.output, densenet_tensor],
        name="Keras_Stacked_And_DenseNet169",
    )
    return probe_model


def preprocess_keras_batch(pil_images, img_size: int) -> np.ndarray:
    arr = np.stack(
        [np.array(img.resize((img_size, img_size)), dtype=np.float32) for img in pil_images],
        axis=0,
    )
    return (arr - CHANNEL_MEANS) / 255.0


def apply_specialist_routing(p_swin_all, p_dino_all, p_dense_all, swin_conf_threshold=0.50):
    ant_idx = CANONICAL_8_CLASSES.index("ants")
    chigger_idx = CANONICAL_8_CLASSES.index("chiggers")
    routed = np.zeros_like(p_swin_all, dtype=np.float64)
    route_counts = {
        "DINOv2-Ants": 0,
        "DenseNet169-Chiggers": 0,
        "Swin-Generalist": 0,
        "Low-Conf-SoftAvg": 0,
    }

    for i in range(len(p_swin_all)):
        p_s, p_di, p_de = p_swin_all[i], p_dino_all[i], p_dense_all[i]
        if int(np.argmax(p_di)) == ant_idx and p_di[ant_idx] >= p_s[ant_idx]:
            routed[i] = p_di
            route_counts["DINOv2-Ants"] += 1
        elif int(np.argmax(p_de)) == chigger_idx and p_de[chigger_idx] >= p_s[chigger_idx]:
            routed[i] = p_de
            route_counts["DenseNet169-Chiggers"] += 1
        elif float(np.max(p_s)) >= swin_conf_threshold:
            routed[i] = p_s
            route_counts["Swin-Generalist"] += 1
        else:
            routed[i] = (p_s + p_di + p_de) / 3.0
            route_counts["Low-Conf-SoftAvg"] += 1
    return routed, route_counts


# ==========================================
# 4. MAIN 3-MODEL EVALUATION PIPELINE
# ==========================================
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running 8-Class 3-Model Evaluation | PyTorch Device: {device}", flush=True)
    print(f"Keras Model  : {args.keras_weights}", flush=True)
    print(f"DINOv2 Model : {args.dinov2_weights}", flush=True)
    print(f"Swin Model   : {args.swin_weights}", flush=True)
    print(f"Test Dir     : {args.test_dir}\n", flush=True)

    raw_dataset = Canonical8TestDataset(args.test_dir, transform=None)
    raw_loader = DataLoader(raw_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=pil_collate)
    class_names = raw_dataset.classes
    num_classes = len(class_names)
    total_batches = len(raw_loader)

    print(f"Test Samples : {len(raw_dataset)} across {num_classes} classes", flush=True)
    print(f"Classes      : {class_names}", flush=True)

    # Stage 1: Keras Stacked CNN + DenseNet169 branch
    print("\n[Stage 1/3] Running Keras Stacked CNN + DenseNet169...", flush=True)
    keras_probe = build_keras_stacked_and_densenet(args.keras_weights)
    y_true, probs_keras_list, probs_dense_list = [], [], []
    for b_idx, (imgs, labels) in enumerate(raw_loader, start=1):
        y_true.extend(labels)
        k_in = preprocess_keras_batch(imgs, args.img_size)
        k_out, d_out = keras_probe.predict(k_in, verbose=0)
        probs_keras_list.append(np.asarray(k_out, dtype=np.float64))
        probs_dense_list.append(np.asarray(d_out, dtype=np.float64))
        if b_idx % 5 == 0 or b_idx == total_batches:
            print(f"  Keras batch {b_idx}/{total_batches}", flush=True)
    del keras_probe
    tf.keras.backend.clear_session()
    gc.collect()

    pt_transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    pt_dataset = Canonical8TestDataset(args.test_dir, transform=pt_transform)
    num_workers = 0 if os.name == "nt" else 2
    pt_loader = DataLoader(pt_dataset, batch_size=args.batch_size, shuffle=False, num_workers=num_workers)

    # Stage 2: DINOv2 ViT
    print("\n[Stage 2/3] Running DINOv2 ViT...", flush=True)
    dino_model = build_dinov2_model(args.dinov2_weights, num_classes, args.img_size, device)
    probs_dino_list = []
    with torch.no_grad():
        for b_idx, (images, _) in enumerate(pt_loader, start=1):
            logits = dino_model(images.to(device))
            probs_dino_list.append(F.softmax(logits, dim=1).cpu().numpy().astype(np.float64))
            if b_idx % 5 == 0 or b_idx == total_batches:
                print(f"  DINOv2 batch {b_idx}/{total_batches}", flush=True)
    del dino_model
    gc.collect()

    # Stage 3: Swin Transformer
    print("\n[Stage 3/3] Running Swin Transformer...", flush=True)
    swin_model = build_swin_model(args.swin_weights, num_classes, device)
    probs_swin_list = []
    with torch.no_grad():
        for b_idx, (images, _) in enumerate(pt_loader, start=1):
            logits = swin_model(images.to(device))
            probs_swin_list.append(F.softmax(logits, dim=1).cpu().numpy().astype(np.float64))
            if b_idx % 5 == 0 or b_idx == total_batches:
                print(f"  Swin batch {b_idx}/{total_batches}", flush=True)
    del swin_model
    gc.collect()

    y_true = np.array(y_true)
    probs_keras = np.vstack(probs_keras_list)
    probs_dense = np.vstack(probs_dense_list)
    probs_dino = np.vstack(probs_dino_list)
    probs_swin = np.vstack(probs_swin_list)

    probs_equal_avg = (probs_keras + probs_dino + probs_swin) / 3.0
    probs_specialist, route_counts = apply_specialist_routing(
        probs_swin, probs_dino, probs_dense, swin_conf_threshold=args.swin_conf_threshold
    )

    print("\nRouting Branch Counts:")
    for branch, count in route_counts.items():
        print(f"  {branch:<24}: {count} ({count / len(y_true) * 100:.2f}%)")

    evaluated = [
        ("1. Standalone Model", "Keras 8-Class Stacked CNN", probs_keras),
        ("1. Standalone Model", "DINOv2 ViT (Phase 2 SoC)", probs_dino),
        ("1. Standalone Model", "Swin Transformer (v5 Skintone)", probs_swin),
        ("2. Extracted Sub-Model", "DenseNet169 (Chiggers Specialist)", probs_dense),
        ("3. 3-Model Ensemble", "3-Model Equal Soft Avg (Keras+DINOv2+Swin)", probs_equal_avg),
        ("3. 3-Model Ensemble", f"3-Model Specialist Routing (Fallback < {args.swin_conf_threshold})", probs_specialist),
    ]

    summary_rows = []
    for section, model_name, probs in evaluated:
        probs_norm = np.clip(probs, 1e-15, 1.0)
        probs_norm = probs_norm / probs_norm.sum(axis=1, keepdims=True)
        preds = np.argmax(probs_norm, axis=1)
        report = classification_report(
            y_true, preds, target_names=class_names, output_dict=True, zero_division=0
        )
        row = {
            "Section": section,
            "Model": model_name,
            "Num Samples": int(len(y_true)),
            "Accuracy (%)": round(accuracy_score(y_true, preds) * 100, 2),
            "Balanced Accuracy (%)": round(balanced_accuracy_score(y_true, preds) * 100, 2),
            "Macro F1": round(f1_score(y_true, preds, average="macro", zero_division=0), 4),
            "Weighted F1": round(f1_score(y_true, preds, average="weighted", zero_division=0), 4),
            "Log Loss": round(float(log_loss(y_true, probs_norm, labels=list(range(num_classes)))), 4),
        }
        for cls_name in class_names:
            row[f"F1 ({cls_name})"] = round(float(report[cls_name]["f1-score"]), 4)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    print("\n" + "=" * 72)
    print("3-MODEL EVALUATION SUMMARY")
    print("=" * 72)
    print(summary_df[["Section", "Model", "Accuracy (%)", "Balanced Accuracy (%)", "Macro F1", "Weighted F1", "Log Loss"]].to_string(index=False))

    os.makedirs(args.output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(args.output_dir, f"three_models_metrics_{ts}.csv")
    cm_path = os.path.join(args.output_dir, f"three_models_specialist_cm_{ts}.csv")
    all_errors_path = os.path.join(args.output_dir, f"three_models_errors_{ts}.csv")

    summary_df.to_csv(csv_path, index=False)

    specialist_preds = np.argmax(probs_specialist, axis=1)
    cm_df = pd.DataFrame(confusion_matrix(y_true, specialist_preds), index=class_names, columns=class_names)
    cm_df.to_csv(cm_path)

    image_paths = np.array([sample[0] for sample in raw_dataset.samples])
    error_indices = np.where(specialist_preds != y_true)[0]
    error_df = pd.DataFrame({
        "dataset_index": error_indices,
        "image_name": [os.path.basename(p) for p in image_paths[error_indices]],
        "image_path": image_paths[error_indices],
        "true_label": [class_names[i] for i in y_true[error_indices]],
        "predicted_label": [class_names[i] for i in specialist_preds[error_indices]],
        "keras_pred": [class_names[i] for i in np.argmax(probs_keras[error_indices], axis=1)],
        "dino_pred": [class_names[i] for i in np.argmax(probs_dino[error_indices], axis=1)],
        "swin_pred": [class_names[i] for i in np.argmax(probs_swin[error_indices], axis=1)],
    })
    error_df.to_csv(all_errors_path, index=False)

    print(f"\nSaved 3-model metrics CSV -> {csv_path}")
    print(f"Saved confusion matrix    -> {cm_path}")
    print(f"Saved errors CSV          -> {all_errors_path}")


if __name__ == "__main__":
    main()
