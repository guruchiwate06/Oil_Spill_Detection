"""
evaluate_unet.py
----------------
Evaluates the trained U-Net on the validation split.
Metrics: Dice (F1), IoU, Precision, Recall.
"""

import os
import sys
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from src.dataset import get_dataloaders
from src.unet_model import UNet


def evaluate_unet(checkpoint_path: str, data_root: str, batch_size: int = 16, threshold: float = 0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = UNet(in_channels=1, out_channels=1).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded checkpoint from Epoch {checkpoint.get('epoch', 'N/A')} "
              f"(val_loss={checkpoint.get('val_loss', 0):.4f})")
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    _, val_loader = get_dataloaders(data_root, batch_size=batch_size)
    print(f"Validation samples: {len(val_loader.dataset)}\n")

    tp = fp = fn = tn = evaluated = 0

    with torch.no_grad():
        for i, (images, masks) in enumerate(val_loader):
            images, masks = images.to(device), masks.to(device)
            preds = (torch.sigmoid(model(images)) >= threshold).float()

            tp += torch.sum((preds == 1) & (masks == 1)).item()
            fp += torch.sum((preds == 1) & (masks == 0)).item()
            fn += torch.sum((preds == 0) & (masks == 1)).item()
            tn += torch.sum((preds == 0) & (masks == 0)).item()
            evaluated += images.size(0)

            if (i + 1) % 25 == 0 or (i + 1) == len(val_loader):
                print(f"  Batch [{i+1}/{len(val_loader)}] ({evaluated} images)")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    iou       = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    dice      = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    print(f"\n{'='*50}")
    print(f"  U-NET VALIDATION METRICS")
    print(f"{'='*50}")
    print(f"Evaluated Images : {evaluated} / {len(val_loader.dataset)}")
    print(f"Threshold        : {threshold}")
    print(f"{'-'*50}")
    print(f"TP: {int(tp):,}  FP: {int(fp):,}  FN: {int(fn):,}  TN: {int(tn):,}")
    print(f"{'-'*50}")
    print(f"Precision : {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall    : {recall:.4f} ({recall*100:.2f}%)")
    print(f"IoU       : {iou:.4f} ({iou*100:.2f}%)")
    print(f"Dice (F1) : {dice:.4f} ({dice*100:.2f}%)")
    print(f"{'='*50}\n")

    return {"evaluated_images": evaluated, "precision": precision,
            "recall": recall, "iou": iou, "dice": dice,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate U-Net Oil Spill Segmentation Model")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/unet/best_unet.pth")
    parser.add_argument("--data_root",  type=str, default="data")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--threshold",  type=float, default=0.5)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cp_path = os.path.join(base_dir, args.checkpoint) if not os.path.isabs(args.checkpoint) else args.checkpoint
    d_root  = os.path.join(base_dir, args.data_root)  if not os.path.isabs(args.data_root)  else args.data_root

    evaluate_unet(cp_path, d_root, args.batch_size, args.threshold)
