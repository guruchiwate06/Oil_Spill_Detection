"""
visualize_unet.py
-----------------
Generates 4-panel visual comparisons for U-Net predictions on the validation set.
Panels: SAR Input | Ground Truth | Predicted Mask | Error Overlay (Green=TP, Red=FP, Yellow=FN)
"""

import os
import sys
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import OilSpillDataset
from src.unet_model import UNet


def create_comparison_overlay(img_np, pred_np, mask_np):
    """RGB overlay: Green=TP, Red=FP, Yellow=FN."""
    base = (img_np * 255.0 * 0.85).astype(np.uint8)
    overlay = np.stack([base, base, base], axis=-1)
    overlay[(pred_np == 1) & (mask_np == 1)] = [0,   225,  0]
    overlay[(pred_np == 1) & (mask_np == 0)] = [235,  45, 45]
    overlay[(pred_np == 0) & (mask_np == 1)] = [240, 200, 20]
    return overlay


def run_unet_visualization(checkpoint_path, data_root, output_dir, sample_indices=None, threshold=0.5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = UNet(in_channels=1, out_channels=1).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded checkpoint from Epoch {checkpoint.get('epoch', 'N/A')}")
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    dataset = OilSpillDataset(
        os.path.join(data_root, "images", "val"),
        os.path.join(data_root, "masks", "val"),
        is_train=False
    )
    os.makedirs(output_dir, exist_ok=True)

    if sample_indices is None:
        sample_indices = [800, 4, 1, 2, 598, 1265, 73, 50, 1254, 139]

    results = []
    with torch.no_grad():
        for rank, idx in enumerate(sample_indices, 1):
            image_t, mask_t = dataset[idx]
            fname = dataset.filenames[idx]

            logits = model(image_t.unsqueeze(0).to(device))
            pred_t = (torch.sigmoid(logits) >= threshold).float()

            img_np  = image_t.squeeze(0).cpu().numpy()
            mask_np = mask_t.squeeze(0).cpu().numpy()
            pred_np = pred_t.squeeze().cpu().numpy()

            tp = int(np.sum((pred_np == 1) & (mask_np == 1)))
            fp = int(np.sum((pred_np == 1) & (mask_np == 0)))
            fn = int(np.sum((pred_np == 0) & (mask_np == 1)))
            iou  = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
            dice = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

            fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
            axes[0].imshow(img_np, cmap="gray")
            axes[0].set_title(f"1. SAR Input\n{fname} (idx={idx})", fontsize=10)
            axes[1].imshow(mask_np, cmap="gray", vmin=0, vmax=1)
            axes[1].set_title(f"2. Ground Truth\nOil Pixels: {int(np.sum(mask_np)):,}", fontsize=10)
            axes[2].imshow(pred_np, cmap="gray", vmin=0, vmax=1)
            axes[2].set_title(f"3. U-Net Prediction\nIoU: {iou:.4f} | Dice: {dice:.4f}", fontsize=10)
            axes[3].imshow(create_comparison_overlay(img_np, pred_np, mask_np))
            axes[3].set_title("4. Overlay\nGreen=TP | Red=FP | Yellow=FN", fontsize=10)
            for ax in axes:
                ax.axis("off")

            plt.tight_layout()
            out_path = os.path.join(output_dir, f"sample_{rank:02d}_{os.path.splitext(fname)[0]}.png")
            plt.savefig(out_path, dpi=150, bbox_inches="tight")
            plt.close(fig)

            results.append({"rank": rank, "index": idx, "filename": fname,
                            "iou": iou, "dice": dice, "path": out_path})
            print(f"  [{rank:02d}/{len(sample_indices)}] {os.path.basename(out_path)} | IoU: {iou:.4f} | Dice: {dice:.4f}")

    print(f"\nSaved {len(sample_indices)} comparisons to: {output_dir}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate U-Net Visual Comparisons")
    parser.add_argument("--checkpoint", type=str, default="outputs/checkpoints/unet/best_unet.pth")
    parser.add_argument("--data_root",  type=str, default="data")
    parser.add_argument("--output_dir", type=str, default="outputs/visualizations/unet")
    parser.add_argument("--threshold",  type=float, default=0.5)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run_unet_visualization(
        checkpoint_path=os.path.join(base_dir, args.checkpoint) if not os.path.isabs(args.checkpoint) else args.checkpoint,
        data_root=os.path.join(base_dir, args.data_root)        if not os.path.isabs(args.data_root)  else args.data_root,
        output_dir=os.path.join(base_dir, args.output_dir)      if not os.path.isabs(args.output_dir) else args.output_dir,
        threshold=args.threshold
    )
