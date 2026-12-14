"""
inspect_labeled_dataset.py
==========================
Scans your local labeled dataset directory, lists all ground-truth class folders
and image counts, and evaluates a target image (e.g., chiggers_legimage77.jpg)
through the DINOv2 + Clinical Discriminator Bayesian Probability Flipper pipeline.
"""

import os
from pathlib import Path
from PIL import Image

DATASET_TEST_DIR = Path(
    r"D:\Career\Dataset\.dataset\datasets\external\stage1\insect-bite-dataset\testing"
)
TARGET_IMAGE = Path(
    r"D:\Career\Dataset\.dataset\datasets\external\stage1\insect-bite-dataset\testing\chiggers\chiggers_legimage77.jpg"
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def scan_labeled_dataset(root_dir: Path) -> dict[str, list[Path]]:
    """Lists every labeled class folder and its image files."""
    if not root_dir.exists():
        raise FileNotFoundError(f"Dataset path not found: {root_dir}")

    class_map: dict[str, list[Path]] = {}
    for entry in sorted(root_dir.iterdir()):
        if entry.is_dir():
            imgs = [
                p for p in sorted(entry.iterdir())
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            ]
            class_map[entry.name] = imgs
    return class_map


def inspect_single_image(img_path: Path) -> None:
    """Extracts ground-truth label from parent folder and inspects image metadata."""
    if not img_path.exists():
        print(f"Image not found: {img_path}")
        return

    ground_truth_label = img_path.parent.name.lower()
    with Image.open(img_path) as im:
        width, height = im.size
        mode = im.mode

    print("\n=== Target Labeled Sample ===")
    print(f"File Name          : {img_path.name}")
    print(f"Ground-Truth Label : {ground_truth_label}")
    print(f"Resolution / Mode  : {width}x{height} ({mode})")

    # Optional: Run your project's DINOv2 + VLM discriminator check if imported
    try:
        from vlm_reasoner import select_clarification_questions
        from clinical_discriminator_data import get_labeled_discriminator

        # Example simulated split prior (e.g., Bed Bugs 70% vs. Chiggers 13%)
        sample_priors = {
            "bed_bugs": 0.70,
            "chiggers": 0.13,
            "spiders": 0.06,
            "fleas": 0.05,
            "mosquitos": 0.03,
            "ants": 0.02,
            "ticks": 0.01,
        }
        disc = get_labeled_discriminator("bed_bugs", ground_truth_label)
        print("\n=== Discriminator Question Mapped for Ground-Truth Recovery ===")
        print(f"Pair Key           : {disc['pair_key']}")
        print(f"Unique Trait       : {disc['unique_trait']}")
        print(f"Tamil Question     : {disc['question_text_ta']}")
    except ImportError as e:
        print(f"\n(Skipped pipeline hook: {e})")


if __name__ == "__main__":
    classes = scan_labeled_dataset(DATASET_TEST_DIR)
    print(f"=== Labeled Dataset Summary ({DATASET_TEST_DIR}) ===")
    total = 0
    for cls_name, files in classes.items():
        print(f"  - {cls_name:<15}: {len(files)} images")
        total += len(files)
    print(f"Total Testing Images: {total}")

    inspect_single_image(TARGET_IMAGE)