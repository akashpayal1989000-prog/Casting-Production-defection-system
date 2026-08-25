"""
Evaluate a trained model: confusion matrix + misclassified examples.

Usage:
    python evaluate.py --data_dir ./data --model scratch --weights outputs/scratch_best.pth
    python evaluate.py --data_dir ./data --model mobilenet --weights outputs/mobilenet_best.pth
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from train import SimpleCNN, build_mobilenet, get_dataloaders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model", type=str, choices=["scratch", "mobilenet"], default="scratch")
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    _, test_loader, classes = get_dataloaders(args.data_dir, args.model, batch_size=32)

    if args.model == "scratch":
        model = SimpleCNN(num_classes=len(classes))
    else:
        model = build_mobilenet(num_classes=len(classes), freeze_backbone=True)

    model.load_state_dict(torch.load(args.weights, map_location=device))
    model = model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    misclassified = []  # (image_tensor, true_label, pred_label)

    with torch.no_grad():
        for images, labels in test_loader:
            images_dev = images.to(device)
            outputs = model(images_dev)
            preds = outputs.argmax(dim=1).cpu()

            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

            wrong = preds != labels
            for img, true_l, pred_l in zip(images[wrong], labels[wrong], preds[wrong]):
                if len(misclassified) < 12:
                    misclassified.append((img, true_l.item(), pred_l.item()))

    print("\nClassification report:")
    print(classification_report(all_labels, all_preds, target_names=classes))

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap="Blues")
    cm_path = Path(args.output_dir) / f"{args.model}_confusion_matrix.png"
    plt.savefig(cm_path, bbox_inches="tight")
    print(f"Saved confusion matrix to {cm_path}")

    if misclassified:
        n = len(misclassified)
        cols = min(4, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
        axes = np.array(axes).reshape(-1)

        for ax, (img, true_l, pred_l) in zip(axes, misclassified):
            img_np = img.numpy()
            if img_np.shape[0] == 3:
                img_np = img_np.transpose(1, 2, 0)
                img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
            else:
                img_np = img_np[0]
            ax.imshow(img_np, cmap="gray" if img_np.ndim == 2 else None)
            ax.set_title(f"true: {classes[true_l]}\npred: {classes[pred_l]}", fontsize=9)
            ax.axis("off")

        for ax in axes[len(misclassified):]:
            ax.axis("off")

        plt.tight_layout()
        mis_path = Path(args.output_dir) / f"{args.model}_misclassified.png"
        plt.savefig(mis_path, bbox_inches="tight")
        print(f"Saved misclassified examples to {mis_path}")
    else:
        print("No misclassified examples found in this run.")


if __name__ == "__main__":
    main()