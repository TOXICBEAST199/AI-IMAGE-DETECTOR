import os
import io
import time
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image

from model_builder import DeepShieldNet

# ── CONFIG (Adjusted for Colab SSD) ──────────────────────
# Point to the local SSD path where we unzipped
DATA_ROOT = "/content/dataset_local/dataset_256_ULTRA" 

# Save paths on Drive so they persist
SAVE_BEST   = "/content/drive/MyDrive/FAKE IMAGE DETECTION/deep_shield_best.pth"
SAVE_LATEST = "/content/drive/MyDrive/FAKE IMAGE DETECTION/deep_shield_latest.pth"

INPUT_SIZE  = 224
MEAN        = [0.485, 0.456, 0.406]
STD         = [0.229, 0.224, 0.225]

BATCH_SIZE  = 32
EPOCHS      = 10
LR          = 1e-4
PATIENCE    = 3

NUM_WORKERS = 2           # Optimized for Colab CPU/GPU data transfer
PRINT_EVERY = 100         # batch progress frequency
# ──────────────────────────────────────────────────────────


class RandomJPEGCompression:
    def __init__(self, quality_range=(40, 95), p=0.5):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            quality = random.randint(*self.quality_range)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        return img


train_transform = transforms.Compose([
    RandomJPEGCompression(quality_range=(40, 95), p=0.5),
    transforms.Resize((INPUT_SIZE + 32, INPUT_SIZE + 32)),
    transforms.RandomCrop(INPUT_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])

val_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN, std=STD),
])


def count_images(folder_path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    total = 0
    if not os.path.exists(folder_path): return 0
    for root, _, files in os.walk(folder_path):
        for f in files:
            if Path(f).suffix.lower() in exts:
                total += 1
    return total


def sanity_check(model, val_loader, class_to_idx, device):
    model.eval()

    real_idx = [v for k, v in class_to_idx.items() if "real" in k.lower()][0]
    fake_idx = [v for k, v in class_to_idx.items() if "real" not in k.lower()][0]

    real_correct = 0
    fake_correct = 0
    real_total = 0
    fake_total = 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(imgs)
            preds = outputs.argmax(dim=1)

            real_mask = labels == real_idx
            fake_mask = labels == fake_idx

            real_correct += (preds[real_mask] == real_idx).sum().item()
            fake_correct += (preds[fake_mask] == fake_idx).sum().item()
            real_total += real_mask.sum().item()
            fake_total += fake_mask.sum().item()

    real_acc = real_correct / max(real_total, 1)
    fake_acc = fake_correct / max(fake_total, 1)

    print("\nSANITY CHECK:", flush=True)
    print(f"  Real correctly identified: {real_acc * 100:.1f}%", flush=True)
    print(f"  Fake correctly identified: {fake_acc * 100:.1f}%", flush=True)

    if real_acc < 0.2 or fake_acc < 0.2:
        print("  ❌ CRITICAL: Something is wrong. Check labels / data flow.", flush=True)
    elif abs(real_acc - fake_acc) > 0.5:
        print("  ⚠️ WARNING: Model seems biased toward one class.", flush=True)
    else:
        print("  ✅ Both classes are learning normally.", flush=True)


def save_checkpoint(path, epoch, model, optimizer, scheduler, best_val_acc, patience_counter, class_to_idx):
    # Added folder creation check for Colab
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_acc": best_val_acc,
        "patience_counter": patience_counter,
        "class_to_idx": class_to_idx,
        "transform_config": {
            "input_size": INPUT_SIZE,
            "mean": MEAN,
            "std": STD
        }
    }, path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    train_dir = os.path.join(DATA_ROOT, "train")
    val_dir   = os.path.join(DATA_ROOT, "val")

    print("\nChecking dataset folders...", flush=True)
    print(f"Train path: {train_dir}", flush=True)
    print(f"Val path  : {val_dir}", flush=True)

    train_real = count_images(os.path.join(train_dir, "real"))
    train_fake = count_images(os.path.join(train_dir, "fake"))
    val_real   = count_images(os.path.join(val_dir, "real"))
    val_fake   = count_images(os.path.join(val_dir, "fake"))

    print("\nDataset counts:", flush=True)
    print(f"  train/real: {train_real}", flush=True)
    print(f"  train/fake: {train_fake}", flush=True)
    print(f"  val/real  : {val_real}", flush=True)
    print(f"  val/fake  : {val_fake}", flush=True)

    print("\nBuilding datasets...", flush=True)
    train_ds = datasets.ImageFolder(train_dir, transform=train_transform)
    val_ds   = datasets.ImageFolder(val_dir, transform=val_transform)

    print("Class mapping:", train_ds.class_to_idx, flush=True)
    print(f"Train samples: {len(train_ds)}", flush=True)
    print(f"Val samples  : {len(val_ds)}", flush=True)

    print("\nBuilding dataloaders...", flush=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    total_train_batches = len(train_loader)
    total_val_batches = len(val_loader)

    print(f"Train batches/epoch: {total_train_batches}", flush=True)
    print(f"Val batches/epoch  : {total_val_batches}", flush=True)

    print("\nBuilding model...", flush=True)
    model = DeepShieldNet().to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    best_val_acc = 0.0
    patience_counter = 0
    start_epoch = 1

    # ── Resume support ───────────────────────────────────
    if os.path.exists(SAVE_LATEST):
        print(f"\nFound latest checkpoint: {SAVE_LATEST}", flush=True)
        print("Resuming training from latest checkpoint...", flush=True)
        ckpt = torch.load(SAVE_LATEST, map_location=device)

        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])

        best_val_acc = ckpt["best_val_acc"]
        patience_counter = ckpt["patience_counter"]
        start_epoch = ckpt["epoch"] + 1

        print(f"Resumed from epoch {ckpt['epoch']}", flush=True)
        print(f"Best val acc so far: {best_val_acc:.4f}", flush=True)
    else:
        print("\nNo previous checkpoint found. Starting fresh.", flush=True)

    print("\nStarting training...\n", flush=True)

    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start = time.time()

        # ── Train ───────────────────────────────────────
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        batch_start = time.time()

        for batch_idx, (imgs, labels) in enumerate(train_loader, start=1):
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += imgs.size(0)

            if batch_idx == 1 or batch_idx % PRINT_EVERY == 0 or batch_idx == total_train_batches:
                elapsed = time.time() - batch_start
                avg_batch_time = elapsed / batch_idx
                remaining_batches = total_train_batches - batch_idx
                eta_minutes = (remaining_batches * avg_batch_time) / 60

                current_loss = train_loss / train_total
                current_acc = train_correct / train_total

                print(
                    f"[Epoch {epoch:02d}] Train batch {batch_idx}/{total_train_batches} "
                    f"| Loss {current_loss:.4f} | Acc {current_acc:.4f} "
                    f"| ETA {eta_minutes:.1f} min",
                    flush=True
                )

        # ── Validate ────────────────────────────────────
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        val_start = time.time()

        with torch.no_grad():
            for batch_idx, (imgs, labels) in enumerate(val_loader, start=1):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                if scaler is not None and device.type == "cuda":
                    with torch.amp.autocast("cuda"):
                        outputs = model(imgs)
                        loss = criterion(outputs, labels)
                else:
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)

                val_loss += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += imgs.size(0)

                if batch_idx == 1 or batch_idx % PRINT_EVERY == 0 or batch_idx == total_val_batches:
                    elapsed = time.time() - val_start
                    avg_batch_time = elapsed / batch_idx
                    remaining_batches = total_val_batches - batch_idx
                    eta_minutes = (remaining_batches * avg_batch_time) / 60

                    current_val_loss = val_loss / val_total
                    current_val_acc = val_correct / val_total

                    print(
                        f"[Epoch {epoch:02d}] Val batch {batch_idx}/{total_val_batches} "
                        f"| Loss {current_val_loss:.4f} | Acc {current_val_acc:.4f} "
                        f"| ETA {eta_minutes:.1f} min",
                        flush=True
                    )

        scheduler.step()

        train_loss /= train_total
        train_acc = train_correct / train_total
        val_loss /= val_total
        val_acc = val_correct / val_total

        epoch_minutes = (time.time() - epoch_start) / 60

        print(
            f"\nEpoch {epoch:02d} COMPLETE "
            f"| Train Loss {train_loss:.4f} | Train Acc {train_acc:.4f} "
            f"| Val Loss {val_loss:.4f} | Val Acc {val_acc:.4f} "
            f"| Time {epoch_minutes:.1f} min",
            flush=True
        )

        if epoch == 5:
            sanity_check(model, val_loader, train_ds.class_to_idx, device)

        # Save latest every epoch
        save_checkpoint(
            SAVE_LATEST,
            epoch,
            model,
            optimizer,
            scheduler,
            best_val_acc,
            patience_counter,
            train_ds.class_to_idx
        )
        print(f"  Latest checkpoint saved: {SAVE_LATEST}", flush=True)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0

            save_checkpoint(
                SAVE_BEST,
                epoch,
                model,
                optimizer,
                scheduler,
                best_val_acc,
                patience_counter,
                train_ds.class_to_idx
            )
            print(f"  ✅ Best model saved: {SAVE_BEST} (val_acc={val_acc:.4f})", flush=True)
        else:
            patience_counter += 1
            print(f"  No improvement. Patience: {patience_counter}/{PATIENCE}", flush=True)

            # update latest again with new patience count
            save_checkpoint(
                SAVE_LATEST,
                epoch,
                model,
                optimizer,
                scheduler,
                best_val_acc,
                patience_counter,
                train_ds.class_to_idx
            )

            if patience_counter >= PATIENCE:
                print(f"\nEarly stopping triggered at epoch {epoch}.", flush=True)
                break

        print("-" * 90, flush=True)

    print(f"\nDone! Best Val Acc: {best_val_acc:.4f}", flush=True)
    print(f"Best model path   : {SAVE_BEST}", flush=True)
    print(f"Latest model path : {SAVE_LATEST}", flush=True)


if __name__ == "__main__":
    main()