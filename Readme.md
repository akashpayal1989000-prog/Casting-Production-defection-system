# Casting Product Defect Classifier

A binary CNN classifier that flags cast metal parts (submersible pump impellers)
as **defective** or **ok**. Trains and compares two approaches:

1. A small CNN built from scratch (4 conv blocks)
2. MobileNetV2 with transfer learning

## 1. Get the dataset

Download **"Casting Product Image Data for Quality Inspection"** from Kaggle:
https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product

Unzip it so you end up with this structure:

```
data/
    train/
        def_front/
        ok_front/
    test/
        def_front/
        ok_front/
```

(The dataset ships with folders roughly matching this layout already — if
the names differ slightly, just rename to match, or point `--data_dir` at
whatever the top-level folder is called.)

## 2. Install dependencies

```bash
pip install -r requirements.txt --break-system-packages
```

(Drop `--break-system-packages` if you're using a virtualenv, which is
recommended.)

## 3. Train

From-scratch CNN:
```bash
python train.py --data_dir ./data --model scratch --epochs 15
```

MobileNetV2 transfer learning:
```bash
python train.py --data_dir ./data --model mobilenet --epochs 10
```

Both save best weights + a training history JSON to `./outputs/`.

On a GTX 1650 (4GB VRAM), both configs fit comfortably at batch size 32.
If you hit an out-of-memory error, drop `--batch_size` to 16.

## 4. Evaluate

```bash
python evaluate.py --data_dir ./data --model scratch --weights outputs/scratch_best.pth
python evaluate.py --data_dir ./data --model mobilenet --weights outputs/mobilenet_best.pth
```

This prints a classification report (precision/recall/F1 per class — more
informative than raw accuracy since defect data is often imbalanced) and
saves a confusion matrix plus a grid of misclassified examples to
`./outputs/`.

## 5. What to put in your GitHub README

- The scratch-vs-transfer-learning accuracy comparison (this is the
  differentiator — most tutorials only show one approach)
- The confusion matrix images for both models
- A couple of misclassified examples with a short note on what likely
  confused the model (e.g. subtle surface defects, lighting)
- Training curves (`train_acc`/`test_acc` from the saved JSON — easy to
  plot with matplotlib)

## Next steps (once this is solid)

This is intentionally the simple version. Once you're comfortable with it,
the natural extension is the production-minded version: FastAPI inference
service, Grad-CAM explainability, and prediction logging/drift tracking —
turning this from "a trained model" into "a shipped system."