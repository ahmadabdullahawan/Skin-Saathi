"""Stage 2: fine-tune the Stage 1 EfficientNet-B0 on PAD-UFES-20 (6 classes, smartphone photos).

Reads  /kaggle/input/...   (PAD-UFES-20 images, and our dataset: splits, image fingerprints, Stage 1 checkpoint)
Writes /kaggle/working/    (stage2_best.pt, history.csv, val_report.txt)

Step 0 proves every image is byte-for-byte identical to the official PAD-UFES-20 file. If it cannot,
the job exits BEFORE training, so a bad mirror never produces a misleading model.
Only train and val are used here. The test split stays sealed.
"""
import hashlib
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

INPUT_DIR = Path(os.environ.get("INPUT_DIR", "/kaggle/input"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/kaggle/working"))

SEED = 42
IMG_SIZE = 320  # HIGH-RES RUN: generated from ../stage2/train_stage2.py; the tuned run used 224
BATCH_SIZE = 16
EPOCHS = 40  # v1 run: 20, and the best epoch was the last one
LR = 2e-4  # v1 run: 1e-4 (PLAN.md); it underfit, so v2 raises it
WEIGHT_DECAY = 1e-2
PATIENCE = 10  # val is small and noisy, so be more patient than in Stage 1 (v1 run: 8)
NUM_WORKERS = 4
CLASS_WEIGHT_POWER = 1.0  # full inverse frequency: favours catching the rare cancers (MEL has 43 train photos)
TRAIN_FROM_STAGE = 3  # model.features[0:3] frozen; features[3:] and the new head train (v1 run: 5, only the last 3 stages)
STAGE1_CKPT = "stage1_v1_best.pt"
INIT = "stage1"  # "stage1" = our pipeline; "imagenet" = control run that skips HAM10000 (same settings otherwise)

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def find_one(name: str) -> Path:
    hits = list(INPUT_DIR.rglob(name))
    if not hits:
        raise SystemExit(f"INPUT CHECK FAILED: {name} not found under {INPUT_DIR}. Is our splits dataset attached?")
    return hits[0]


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_verified_images(manifest: pd.DataFrame, needed: set, input_dir: Path) -> dict:
    """Map img_id -> path, using only files whose size AND MD5 equal the official ones.

    A wrong or corrupted copy is simply skipped, so a good copy elsewhere (e.g. our own upload of the
    official zip) is used instead. If any needed image has no identical copy, exit before training.
    """
    expected = manifest.set_index("img_id")
    by_name = [p for p in input_dir.rglob("PAT_*.png") if p.name in needed]
    same_size = [p for p in by_name if p.stat().st_size == expected.at[p.name, "bytes"]]
    with ThreadPoolExecutor(8) as pool:
        hashes = list(pool.map(md5_of, same_size))
    found = {}
    for p, h in zip(same_size, hashes):
        if h == expected.at[p.name, "md5"]:
            found.setdefault(p.name, p)
    missing = sorted(needed - set(found))
    if missing:
        raise SystemExit(
            f"IMAGE CHECK FAILED: {len(missing)} of {len(needed)} images are missing or not identical to the official files "
            f"(found by name: {len(by_name)}, same size: {len(same_size)}, identical: {len(found)}). "
            f"Examples: {missing[:3]}. Attach a dataset holding the original PAD-UFES-20 files and rerun."
        )
    print(f"image check passed: all {len(needed)} images are byte-identical to the official files", flush=True)
    return found


class LesionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, paths: dict, class_to_idx: dict, transform):
        self.ids = df["img_id"].tolist()
        self.labels = df["diagnostic"].map(class_to_idx).tolist()
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        img = Image.open(self.paths[self.ids[i]]).convert("RGB")
        return self.transform(img), self.labels[i]


def build_transforms():
    # Phone photos vary in lighting, focus, distance and angle, so augment hard.
    train = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.4, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(45),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.05),
        T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    val = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train, val


def build_model(stage1_ckpt, n_classes: int) -> nn.Module:
    """Backbone + a fresh head; early layers frozen.

    stage1_ckpt=None starts from plain ImageNet weights (the control run that skips HAM10000).
    """
    if stage1_ckpt is None:
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
    else:
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, len(stage1_ckpt["classes"]))
        model.load_state_dict(stage1_ckpt["state_dict"])
    model.classifier[1] = nn.Linear(in_features, n_classes)  # fresh, randomly initialised head
    for p in model.features[:TRAIN_FROM_STAGE].parameters():
        p.requires_grad = False
    return model


def set_train_mode(model: nn.Module) -> None:
    """Frozen layers stay in eval mode so their BatchNorm statistics do not drift on a small dataset."""
    model.train()
    model.features[:TRAIN_FROM_STAGE].eval()


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, preds, targets = 0.0, [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            total_loss += criterion(logits, y).item() * len(y)
            preds.extend(logits.argmax(1).cpu().tolist())
            targets.extend(y.cpu().tolist())
    return total_loss / len(targets), np.array(targets), np.array(preds)


def main() -> None:
    seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)

    # Step 0: everything must be present and identical to the official data, or stop now.
    splits = pd.read_csv(find_one("pad_ufes_20_splits.csv"))
    manifest = pd.read_csv(find_one("pad_ufes_20_manifest.csv"))
    not_in_manifest = set(splits["img_id"]) - set(manifest["img_id"])
    assert not not_in_manifest, f"{len(not_in_manifest)} split images have no fingerprint, e.g. {sorted(not_in_manifest)[:3]}"
    paths = find_verified_images(manifest, set(splits["img_id"]), INPUT_DIR)
    stage1 = None
    if INIT == "stage1":
        stage1 = torch.load(find_one(STAGE1_CKPT), map_location="cpu")
        print(f"stage 1 checkpoint: epoch {stage1['epoch']}, val macro F1 {stage1['val_macro_f1']:.4f}, classes {stage1['classes']}", flush=True)
    else:
        print("CONTROL RUN: starting from ImageNet weights, Stage 1 is NOT used", flush=True)

    classes = sorted(splits["diagnostic"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    train_df = splits[splits["split"] == "train"]
    val_df = splits[splits["split"] == "val"]
    print(f"train {len(train_df)}  val {len(val_df)}  classes {classes}", flush=True)

    train_tf, val_tf = build_transforms()
    train_loader = DataLoader(LesionDataset(train_df, paths, class_to_idx, train_tf), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(LesionDataset(val_df, paths, class_to_idx, val_tf), batch_size=BATCH_SIZE * 2,
                            shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    counts = train_df["diagnostic"].value_counts().reindex(classes).to_numpy()
    class_weights = torch.tensor((len(train_df) / (len(classes) * counts)) ** CLASS_WEIGHT_POWER,
                                 dtype=torch.float32, device=device)
    print("class weights:", dict(zip(classes, class_weights.cpu().numpy().round(2))), flush=True)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    val_criterion = nn.CrossEntropyLoss()

    model = build_model(stage1, len(classes)).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {trainable:,} of {total:,} ({trainable / total:.0%})", flush=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    history, best_f1, best_epoch = [], -1.0, 0
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        set_train_mode(model)
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
        scheduler.step()

        val_loss, y_true, y_pred = evaluate(model, val_loader, val_criterion, device)
        macro_f1 = f1_score(y_true, y_pred, average="macro")
        row = {"epoch": epoch, "train_loss": running / len(train_loader), "val_loss": val_loss,
               "val_macro_f1": macro_f1, "val_acc": float((y_true == y_pred).mean()), "seconds": time.time() - t0}
        history.append(row)
        print({k: round(v, 4) for k, v in row.items()}, flush=True)

        if macro_f1 > best_f1:
            best_f1, best_epoch = macro_f1, epoch
            torch.save({"state_dict": model.state_dict(), "classes": classes, "epoch": epoch,
                        "val_macro_f1": macro_f1, "init": INIT, "img_size": IMG_SIZE}, OUTPUT_DIR / "stage2_best.pt")
        elif epoch - best_epoch >= PATIENCE:
            print(f"early stop: no val macro F1 gain since epoch {best_epoch}", flush=True)
            break

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "history.csv", index=False)

    # Reload the BEST checkpoint (not the last epoch) and score it on val.
    ckpt = torch.load(OUTPUT_DIR / "stage2_best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    _, y_true, y_pred = evaluate(model, val_loader, val_criterion, device)
    report = classification_report(y_true, y_pred, target_names=classes, digits=3, zero_division=0)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred), index=classes, columns=classes)
    text = (f"best epoch {ckpt['epoch']}  val macro F1 {ckpt['val_macro_f1']:.4f}\n\n{report}\n"
            f"confusion matrix (rows = true, cols = predicted)\n{cm}\n\n"
            f"note: MEL has only {int((y_true == class_to_idx['MEL']).sum())} val photos, so its numbers are unstable\n")
    (OUTPUT_DIR / "val_report.txt").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
