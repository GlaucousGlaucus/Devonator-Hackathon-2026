import os
import cv2
import torch
import numpy as np
import segmentation_models_pytorch as smp

from torch.utils.data import DataLoader
from torchmetrics.classification import MulticlassJaccardIndex

from train import DesertDataset


def test_model():
    NUM_CLASSES = 10

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing on device: {device}")

    os.makedirs("results", exist_ok=True)

    print("Loading validation dataset...")

    val_dataset = DesertDataset(
        "dataset/val_images",
        "dataset/val_masks"
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False
    )

    print("Loading model weights...")

    model = smp.DeepLabV3Plus(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES
    ).to(device)

    checkpoint = torch.load(
        "model_weights/best_model.pth",
        map_location=device
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"Loaded model trained until epoch {checkpoint['epoch']}")
    print(f"Best validation IoU during training: {checkpoint['best_val_iou']:.4f}")

    model.eval()

    iou_metric = MulticlassJaccardIndex(
        num_classes=NUM_CLASSES,
        average="none"
    ).to(device)

    print("Running predictions and calculating IoU...")

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(val_loader):

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            preds = torch.argmax(outputs, dim=1)

            iou_metric.update(preds, masks)

            if batch_idx == 0:
                pred_image = preds[0].cpu().numpy().astype(np.uint8) * 25
                cv2.imwrite("results/sample_prediction.png", pred_image)

    per_class_iou = iou_metric.compute()

    print("\n" + "=" * 40)
    print("PER CLASS IoU SCORES:")
    for class_idx, iou_val in enumerate(per_class_iou):
        print(f"Class {class_idx}: {iou_val.item() * 100:.2f}%")
    print("=" * 40)

    final_iou = per_class_iou.mean()

    print(f"FINAL MEAN IoU SCORE: {final_iou.item() * 100:.2f}%")
    print("=" * 40)

    print("Check the 'results/' folder for a visual sample of the segmentation!")


test_model()