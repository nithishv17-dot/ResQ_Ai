import hashlib
import os
import random
import shutil

random.seed(42)

SOURCE_ROOT = r"D:\Career\combined_dataset"
DEST_ROOT = r"D:\Career\PureDataSet"
VAL_RATIO = 0.12  # ~12% of train+val moved to val per class

PRIORITY_SPLITS = ["train", "val", "test"]
OOD_FOLDER = "skin_of_color_testing"

# Map all singular, plural, hyphen/space, or capitalization variants to your 8 canonical classes
CLASS_MAP = {
    "ant": "ants",
    "ants": "ants",
    "bed_bug": "bed_bugs",
    "bed_bugs": "bed_bugs",
    "bedbug": "bed_bugs",
    "bedbugs": "bed_bugs",
    "bed bug": "bed_bugs",
    "bed bugs": "bed_bugs",
    "bed-bug": "bed_bugs",
    "bed-bugs": "bed_bugs",
    "chigger": "chiggers",
    "chiggers": "chiggers",
    "flea": "fleas",
    "fleas": "fleas",
    "mosquito": "mosquitoes",
    "mosquitoes": "mosquitoes",
    "mosquitos": "mosquitoes",
    "no_bite": "no_bite",
    "no_bites": "no_bite",
    "nobite": "no_bite",
    "nobites": "no_bite",
    "no bite": "no_bite",
    "no bites": "no_bite",
    "no-bite": "no_bite",
    "no-bites": "no_bite",
    "normal": "no_bite",
    "healthy": "no_bite",
    "spider": "spiders",
    "spiders": "spiders",
    "tick": "ticks",
    "ticks": "ticks",
}


def normalize_class(folder_name):
    key = folder_name.strip().lower()
    if key in CLASS_MAP:
        return CLASS_MAP[key]
    raise ValueError(
        f"Unmapped class folder detected: '{folder_name}'. Add it to CLASS_MAP first."
    )


def get_file_hash(filepath):
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


# 1. Reset PureDataSet cleanly
if os.path.exists(DEST_ROOT):
    shutil.rmtree(DEST_ROOT)
os.makedirs(DEST_ROOT, exist_ok=True)

seen_hashes = {}
audit_stats = {s: {"copied": 0, "skipped_dups": 0} for s in PRIORITY_SPLITS}

# 2. Copy unique images into normalized canonical class folders (train -> val -> test)
for split in PRIORITY_SPLITS:
    src_split = os.path.join(SOURCE_ROOT, split)
    if not os.path.isdir(src_split):
        continue

    for raw_cls in sorted(os.listdir(src_split)):
        raw_cls_path = os.path.join(src_split, raw_cls)
        if not os.path.isdir(raw_cls_path):
            continue

        canonical_cls = normalize_class(raw_cls)
        dest_cls_folder = os.path.join(DEST_ROOT, split, canonical_cls)
        os.makedirs(dest_cls_folder, exist_ok=True)

        for root, _, files in os.walk(raw_cls_path):
            for fname in sorted(files):
                src_file = os.path.join(root, fname)
                if not os.path.isfile(src_file):
                    continue

                fhash = get_file_hash(src_file)
                if fhash in seen_hashes:
                    audit_stats[split]["skipped_dups"] += 1
                else:
                    seen_hashes[fhash] = src_file
                    dest_file = os.path.join(dest_cls_folder, fname)
                    if os.path.exists(dest_file):
                        dest_file = os.path.join(dest_cls_folder, f"{raw_cls}_{fname}")
                    shutil.copy2(src_file, dest_file)
                    audit_stats[split]["copied"] += 1

# 3. Copy skin_of_color_testing separately with normalized class subfolders
ood_src = os.path.join(SOURCE_ROOT, OOD_FOLDER)
if os.path.isdir(ood_src):
    for raw_cls in sorted(os.listdir(ood_src)):
        raw_cls_path = os.path.join(ood_src, raw_cls)
        if not os.path.isdir(raw_cls_path):
            continue
        canonical_cls = normalize_class(raw_cls)
        dest_ood_cls = os.path.join(DEST_ROOT, OOD_FOLDER, canonical_cls)
        os.makedirs(dest_ood_cls, exist_ok=True)
        for fname in sorted(os.listdir(raw_cls_path)):
            src_file = os.path.join(raw_cls_path, fname)
            if os.path.isfile(src_file):
                dest_file = os.path.join(dest_ood_cls, fname)
                if os.path.exists(dest_file):
                    dest_file = os.path.join(dest_ood_cls, f"{raw_cls}_{fname}")
                shutil.copy2(src_file, dest_file)

# 4. Rebalance val (~12% per class from train)
train_dest = os.path.join(DEST_ROOT, "train")
val_dest = os.path.join(DEST_ROOT, "val")
test_dest = os.path.join(DEST_ROOT, "test")

classes = sorted([
    d for d in os.listdir(train_dest)
    if os.path.isdir(os.path.join(train_dest, d))
])

for cls in classes:
    t_cls = os.path.join(train_dest, cls)
    v_cls = os.path.join(val_dest, cls)
    os.makedirs(v_cls, exist_ok=True)

    train_files = sorted(os.listdir(t_cls))
    val_files = sorted(os.listdir(v_cls))

    total_tv = len(train_files) + len(val_files)
    target_val = max(2, round(total_tv * VAL_RATIO))
    needed = max(0, target_val - len(val_files))

    if needed > 0 and len(train_files) > needed:
        to_move = random.sample(train_files, needed)
        for fname in to_move:
            shutil.move(os.path.join(t_cls, fname), os.path.join(v_cls, fname))

# 5. Print final verification summary
print("================ PUREDATASET CREATION SUMMARY ================")
for split in PRIORITY_SPLITS:
    s = audit_stats[split]
    print(f"{split:10s} | Unique Copied: {s['copied']:4d} | Duplicates Skipped: {s['skipped_dups']:4d}")

print("\n================ FINAL CLASS DISTRIBUTION ================")
print(f"{'Class':14s} | {'Train':>6s} | {'Val':>6s} | {'Test':>6s}")
print("-" * 42)
tot_tr, tot_va, tot_te = 0, 0, 0
for cls in classes:
    tr_c = len(os.listdir(os.path.join(train_dest, cls)))
    va_c = len(os.listdir(os.path.join(val_dest, cls)))
    te_c = len(os.listdir(os.path.join(test_dest, cls))) if os.path.exists(os.path.join(test_dest, cls)) else 0
    tot_tr += tr_c
    tot_va += va_c
    tot_te += te_c
    print(f"{cls:14s} | {tr_c:6d} | {va_c:6d} | {te_c:6d}")
print("-" * 42)
print(f"{'TOTAL':14s} | {tot_tr:6d} | {tot_va:6d} | {tot_te:6d}")