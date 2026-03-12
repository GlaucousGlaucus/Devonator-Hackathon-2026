import math
import os
import random

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch import optim
from torch.amp import autocast, GradScaler
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import random_split

EPOCHS = 16
BATCH_SIZE = 8
ACCUM_STEPS = 1
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 2
VAL_SPLIT = 0.15
NUM_CLASSES = 10
SEED = 42
TRAIN_IMAGES_DIR = "dataset/train_images"
TRAIN_MASKS_DIR = "dataset/train_masks"
SAVE_PATH = "model_weights/best_model.pth"

FALCON_ID_TO_INDEX = {
    100: 0,
    200: 1,
    300: 2,
    500: 3,
    550: 4,
    600: 5,
    700: 6,
    800: 7,
    7100: 8,
    10000: 9
}

class DesertDataset(Dataset):
    def __init__(self, images_dir, masks_dir):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        # Get a list of all the image filenames
        self.images = sorted(os.listdir(images_dir))
        self.masks = sorted(os.listdir(masks_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.images_dir, self.images[idx])
        mask_path = os.path.join(self.masks_dir, self.masks[idx])

        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

        mapped_mask = np.zeros_like(mask, dtype=np.int64)
        for falcon_id, safe_index in FALCON_ID_TO_INDEX.items():
            mapped_mask[mask == falcon_id] = safe_index

        image, mapped_mask = pad_to_stride(image, mapped_mask, 16)

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mapped_mask).long()

        return image, mask

def pad_to_stride(img, mask, stride=16):
    h, w = img.shape[:2]

    new_h = ((h + stride - 1) // stride) * stride
    new_w = ((w + stride - 1) // stride) * stride

    pad_h = new_h - h
    pad_w = new_w - w

    img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
    mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="constant")

    return img, mask

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.dice = smp.losses.DiceLoss(
            mode=smp.losses.MULTICLASS_MODE,
            from_logits=True,
            log_loss=True,
            smooth=1.0
        )

    def forward(self, logits, target):
        return 0.7 * self.ce(logits, target) + 0.3 * self.dice(logits, target)


def make_loaders():
    print("Creating full dataset...")
    full_dataset = DesertDataset(TRAIN_IMAGES_DIR, TRAIN_MASKS_DIR)
    print(f"Full dataset created. Total samples: {len(full_dataset)}")

    print("Checking first sample directly...")
    sample_image, sample_mask = full_dataset[0]
    print(f"First image shape: {tuple(sample_image.shape)} | dtype: {sample_image.dtype}")
    print(f"First mask shape: {tuple(sample_mask.shape)} | dtype: {sample_mask.dtype}")

    val_size = max(1, int(len(full_dataset) * VAL_SPLIT))
    train_size = len(full_dataset) - val_size

    generator = torch.Generator().manual_seed(SEED)
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=generator
    )

    print(f"Train size: {len(train_dataset)} | Val size: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        persistent_workers=False,
        drop_last=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
        persistent_workers=False,
        drop_last=False
    )

    print("Testing one batch from train_loader...")
    first_batch = next(iter(train_loader))
    test_images, test_masks = first_batch
    print(f"Batch images shape: {tuple(test_images.shape)} | dtype: {test_images.dtype}")
    print(f"Batch masks shape: {tuple(test_masks.shape)} | dtype: {test_masks.dtype}")

    return train_loader, val_loader


def compute_iou(logits: torch.Tensor, masks: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    tp, fp, fn, tn = smp.metrics.get_stats(
        preds,
        masks,
        mode="multiclass",
        num_classes=NUM_CLASSES
    )
    iou = smp.metrics.iou_score(tp, fp, fn, tn, reduction="macro")
    return float(iou.detach().cpu().item())


def train_one_epoch(model, loader, optimizer, scheduler, criterion, scaler, device):
    model.train()
    running_loss = 0.0
    running_iou = 0.0

    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device, non_blocking=False)
        masks = masks.to(device, non_blocking=False).long()

        with autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks) / ACCUM_STEPS

        scaler.scale(loss).backward()

        if (batch_idx + 1) % ACCUM_STEPS == 0 or (batch_idx + 1) == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        running_loss += loss.item() * ACCUM_STEPS
        running_iou += compute_iou(logits.detach(), masks)

        print(
            f"Batch [{batch_idx + 1}/{len(loader)}] "
            f"| Loss: {loss.item() * ACCUM_STEPS:.4f}"
        )

    return running_loss / len(loader), running_iou / len(loader)


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_iou = 0.0

    for batch_idx, (images, masks) in enumerate(loader):
        images = images.to(device, non_blocking=False)
        masks = masks.to(device, non_blocking=False).long()

        with autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)

        running_loss += loss.item()
        running_iou += compute_iou(logits, masks)

    return running_loss / len(loader), running_iou / len(loader)


def train_model():
    set_seed(SEED)

    save_dir = os.path.dirname(SAVE_PATH)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"Training on device: {device}")

    train_loader, val_loader = make_loaders()
    steps_per_epoch = math.ceil(len(train_loader) / ACCUM_STEPS)

    print("Building model...")
    model = smp.DeepLabV3Plus(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=NUM_CLASSES
    ).to(device)

    criterion = CombinedLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        epochs=EPOCHS,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.1,
        anneal_strategy="cos"
    )

    scaler = GradScaler("cuda", enabled=device.type == "cuda")

    best_val_iou = -1.0

    print("Starting training loop...")
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch + 1}/{EPOCHS} started")

        train_loss, train_iou = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            criterion,
            scaler,
            device
        )

        val_loss, val_iou = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"| Train Loss: {train_loss:.4f} "
            f"| Train IoU: {train_iou:.4f} "
            f"| Val Loss: {val_loss:.4f} "
            f"| Val IoU: {val_iou:.4f}"
        )

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_iou": best_val_iou,
                    "epoch": epoch + 1
                },
                SAVE_PATH
            )
            print(f"Saved best model with Val IoU: {best_val_iou:.4f}")

    print(f"Training complete. Best Val IoU: {best_val_iou:.4f}")
    print(f"Best model saved to {SAVE_PATH}")


if __name__ == "__main__":
    train_model()
