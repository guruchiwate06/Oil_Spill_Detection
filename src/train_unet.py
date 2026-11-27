"""
train_unet.py
-------------
Training pipeline for U-Net on SAR Oil Spill Segmentation.
Uses BCEWithLogitsLoss, Adam optimizer, and saves the best checkpoint by validation loss.
"""

import os
import sys
import time
import argparse

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.optim import Adam

from src.dataset import get_dataloaders
from src.unet_model import UNet


def format_time(seconds: float) -> str:
    seconds = int(seconds)
    h, m, s = seconds // 3600, (seconds % 3600) // 60, seconds % 60
    if h > 0:
        return f"{h:02d}h {m:02d}m {s:02d}s"
    elif m > 0:
        return f"{m:02d}m {s:02d}s"
    return f"{s:02d}s"


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, total_epochs, print_freq=10):
    model.train()
    running_loss = 0.0
    total_b = len(dataloader)
    start = time.time()

    for i, (images, masks) in enumerate(dataloader):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        if (i + 1) % print_freq == 0 or (i + 1) == total_b:
            print(f"  [Epoch {epoch:02d}/{total_epochs:02d}] Batch {i+1:3d}/{total_b} "
                  f"| Loss: {running_loss/(i+1):.4f} | {format_time(time.time()-start)}", flush=True)

    return running_loss / total_b


def validate(model, dataloader, criterion, device, threshold=0.5):
    model.eval()
    running_loss, tp, fp, fn = 0.0, 0, 0, 0

    with torch.no_grad():
        for images, masks in dataloader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            running_loss += criterion(logits, masks).item()
            preds = (torch.sigmoid(logits) >= threshold).float()
            tp += torch.sum((preds == 1) & (masks == 1)).item()
            fp += torch.sum((preds == 1) & (masks == 0)).item()
            fn += torch.sum((preds == 0) & (masks == 1)).item()

    val_loss = running_loss / len(dataloader)
    dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou  = tp / (tp + fp + fn)           if (tp + fp + fn) > 0         else 0.0
    return val_loss, dice, iou


def run_training(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    checkpoint_dir = os.path.join(base_dir, args.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, args.checkpoint_name)

    train_loader, val_loader = get_dataloaders(data_dir, batch_size=args.batch_size, augment=args.augment)
    model = UNet(in_channels=1, out_channels=1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    print(f"Device: {device} | Params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Epochs: {args.epochs}\n")

    best_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, args.epochs, args.print_freq)
        val_loss, val_dice, val_iou = validate(model, val_loader, criterion, device, args.threshold)

        print(f"\nEpoch [{epoch:02d}/{args.epochs}] | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Dice: {val_dice*100:.2f}% | IoU: {val_iou*100:.2f}% | "
              f"{format_time(time.time()-t0)}", flush=True)

        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            torch.save({
                "epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss, "val_dice": val_dice, "val_iou": val_iou,
                "train_loss": train_loss, "lr": args.lr, "augmented": args.augment
            }, checkpoint_path)
            print(f"  --> [SAVED] val_loss improved to {best_loss:.4f} -> {checkpoint_path}\n", flush=True)
        else:
            patience_counter += 1
            print(f"  --> [NO IMPROVEMENT] Patience: {patience_counter}/{args.patience}\n", flush=True)
            if args.patience > 0 and patience_counter >= args.patience:
                print(f"[EARLY STOPPING] at epoch {epoch}\n", flush=True)
                break

    print(f"Training complete. Best val_loss: {best_loss:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net for Oil Spill Segmentation")
    parser.add_argument("--epochs",          type=int,   default=10)
    parser.add_argument("--batch_size",      type=int,   default=16)
    parser.add_argument("--lr",              type=float, default=0.001)
    parser.add_argument("--weight_decay",    type=float, default=0.0001)
    parser.add_argument("--augment",         action="store_true")
    parser.add_argument("--patience",        type=int,   default=3)
    parser.add_argument("--threshold",       type=float, default=0.5)
    parser.add_argument("--checkpoint_dir",  type=str,   default="outputs/checkpoints/unet")
    parser.add_argument("--checkpoint_name", type=str,   default="best_unet.pth")
    parser.add_argument("--print_freq",      type=int,   default=10)
    parser.add_argument("--cpu",             action="store_true")
    args = parser.parse_args()
    run_training(args)
