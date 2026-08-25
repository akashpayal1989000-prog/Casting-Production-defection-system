"""
Casting Product Defect Classifier
----------------------------------
Binary classifier (defective vs ok) for cast metal parts.

Trains two models so you can compare them in your README:
  1. A small CNN built from scratch
  2. MobileNetV2 with transfer learning

Dataset: "Casting Product Image Data for Quality Inspection" (Kaggle)
https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product

Expected folder structure after downloading and unzipping:
    data/
        train/
            def_front/   (defective)
            ok_front/    (ok)
        test/
            def_front/
            ok_front/

Usage:
    python train.py --data_dir ./data --model scratch --epochs 15
    python train.py --data_dir ./data --model mobilenet --epochs 10
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class SimpleCNN(nn.Module):
    """A small 4-conv-block CNN trained from scratch."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 300 -> 150

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 150 -> 75

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 75 -> 37

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),  # -> 1x1, works regardless of input size
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def build_mobilenet(num_classes: int = 2, freeze_backbone: bool = True):
    """MobileNetV2 with ImageNet weights, adapted for grayscale-style input
    (we replicate the single channel to 3 channels in the transform instead
    of touching the first conv layer, so pretrained weights load unchanged)."""
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_transforms(model_type: str):
    if model_type == "mobilenet":
        # 3-channel, ImageNet-normalized, 224x224 (what MobileNetV2 expects)
        train_tf = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
        eval_tf = transforms.Compose([
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
    else:
        # 1-channel for the from-scratch CNN, smaller input is fine
        train_tf = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((150, 150)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
        eval_tf = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((150, 150)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ])
    return train_tf, eval_tf


def get_dataloaders(data_dir: str, model_type: str, batch_size: int = 32):
    train_tf, eval_tf = get_transforms(model_type)

    train_dir = Path(data_dir) / "train"
    test_dir = Path(data_dir) / "test"

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    print(f"Classes: {train_ds.classes}")
    print(f"Train samples: {len(train_ds)} | Test samples: {len(test_ds)}")

    return train_loader, test_loader, train_ds.classes


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True,
                         help="Path to folder containing train/ and test/ subfolders")
    parser.add_argument("--model", type=str, choices=["scratch", "mobilenet"], default="scratch")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    train_loader, test_loader, classes = get_dataloaders(
        args.data_dir, args.model, args.batch_size
    )

    if args.model == "scratch":
        model = SimpleCNN(num_classes=len(classes))
        lr = args.lr
    else:
        model = build_mobilenet(num_classes=len(classes), freeze_backbone=True)
        lr = args.lr * 0.1  # smaller LR since we're fine-tuning a pretrained head

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    best_acc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch:2d}/{args.epochs} | "
              f"train_loss {train_loss:.4f} train_acc {train_acc:.4f} | "
              f"test_loss {test_loss:.4f} test_acc {test_acc:.4f}")

        if test_acc > best_acc:
            best_acc = test_acc
            best_weights = copy.deepcopy(model.state_dict())

    elapsed = time.time() - start
    print(f"\nTraining done in {elapsed/60:.1f} min. Best test accuracy: {best_acc:.4f}")

    model.load_state_dict(best_weights)
    weights_path = Path(args.output_dir) / f"{args.model}_best.pth"
    torch.save(model.state_dict(), weights_path)
    print(f"Saved best weights to {weights_path}")

    history_path = Path(args.output_dir) / f"{args.model}_history.json"
    with open(history_path, "w") as f:
        json.dump({"classes": classes, "best_acc": best_acc, **history}, f, indent=2)
    print(f"Saved training history to {history_path}")


if __name__ == "__main__":
    main()