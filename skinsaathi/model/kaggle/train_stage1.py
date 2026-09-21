"""Stage 1: train EfficientNet-B0 on HAM10000 (7 classes) on a Kaggle GPU.

Reads  /kaggle/input/...   (HAM10000 images + our leakage-safe split file)
Writes /kaggle/working/    (stage1_best.pt, history.csv, val_report.txt)

Only train and val are used here. The test split stays sealed until the final evaluation.
"""
import os
import random
import time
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
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30
LR = 3e-4  # v1 used 1e-3 (PLAN.md value); it overfit, so v2 lowers it for gentler fine-tuning
WEIGHT_DECAY = 1e-2  # v1: 1e-4, too weak a brake on overfitting
LABEL_SMOOTHING = 0.1  # v2: stops the model from becoming over-sure of a single class
CLASS_WEIGHT_POWER = 0.5  # v2: 1.0 = full inverse frequency (v1), 0.5 = softened, fewer false melanoma alarms
PATIENCE = 6  # stop if val macro F1 has not improved for this many epochs
NUM_WORKERS = 4

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LesionDataset(Dataset):
    def __init__(self, df: pd.DataFrame, paths: dict, class_to_idx: dict, transform):
        self.ids = df["image_id"].tolist()
        self.labels = df["dx"].map(class_to_idx).tolist()
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        img = Image.open(self.paths[self.ids[i]]).convert("RGB")
        return self.transform(img), self.labels[i]


def build_transforms():
    train = T.Compose([
        T.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),  # v1: (0.7, 1.0)
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(30),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),  # v1: 0.2 / 0.02
        T.ToTensor(),
        T.Normalize(MEAN, STD),
        T.RandomErasing(p=0.25, scale=(0.02, 0.1)),  # v2: hides small patches so it can't rely on one spot
    ])
    # No random augmentation for validation: it must be the same every epoch.
    val = T.Compose([T.Resize((IMG_SIZE, IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return train, val


def find_inputs():
    splits_files = list(INPUT_DIR.rglob("ham10000_splits.csv"))
    if not splits_files:
        raise FileNotFoundError(f"ham10000_splits.csv not found under {INPUT_DIR}. Is the splits dataset attached?")
    paths = {p.stem: p for p in INPUT_DIR.rglob("ISIC_*.jpg")}
    if not paths:
        raise FileNotFoundError(f"No ISIC_*.jpg images under {INPUT_DIR}. Is the HAM10000 dataset attached?")
    return pd.read_csv(splits_files[0]), paths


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

    splits, paths = find_inputs()
    classes = sorted(splits["dx"].unique())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    missing = set(splits["image_id"]) - set(paths)
    assert not missing, f"{len(missing)} images in the split file were not found, e.g. {sorted(missing)[:3]}"

    train_df = splits[splits["split"] == "train"]
    val_df = splits[splits["split"] == "val"]
    print(f"train {len(train_df)}  val {len(val_df)}  classes {classes}", flush=True)

    train_tf, val_tf = build_transforms()
    train_loader = DataLoader(LesionDataset(train_df, paths, class_to_idx, train_tf), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(LesionDataset(val_df, paths, class_to_idx, val_tf), batch_size=BATCH_SIZE * 2,
                            shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    # Rare classes get a bigger weight, so getting them wrong costs more. Train counts only.
    counts = train_df["dx"].value_counts().reindex(classes).to_numpy()
    class_weights = torch.tensor((len(train_df) / (len(classes) * counts)) ** CLASS_WEIGHT_POWER,
                                 dtype=torch.float32, device=device)
    print("class weights:", dict(zip(classes, class_weights.cpu().numpy().round(2))), flush=True)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    val_criterion = nn.CrossEntropyLoss()  # unweighted val loss, for a plain reading of the error

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    history, best_f1, best_epoch = [], -1.0, 0
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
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
                        "val_macro_f1": macro_f1}, OUTPUT_DIR / "stage1_best.pt")
        elif epoch - best_epoch >= PATIENCE:
            print(f"early stop: no val macro F1 gain since epoch {best_epoch}", flush=True)
            break

    pd.DataFrame(history).to_csv(OUTPUT_DIR / "history.csv", index=False)

    # Gate report: reload the BEST checkpoint (not the last epoch) and score it on val.
    ckpt = torch.load(OUTPUT_DIR / "stage1_best.pt", map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    _, y_true, y_pred = evaluate(model, val_loader, val_criterion, device)
    report = classification_report(y_true, y_pred, target_names=classes, digits=3)
    cm = pd.DataFrame(confusion_matrix(y_true, y_pred), index=classes, columns=classes)
    text = f"best epoch {ckpt['epoch']}  val macro F1 {ckpt['val_macro_f1']:.4f}\n\n{report}\nconfusion matrix (rows = true, cols = predicted)\n{cm}\n"
    (OUTPUT_DIR / "val_report.txt").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    main()
