# Skin Lesion Classification (HAM10000) — Xception (Transfer Learning)

This is a **ready-to-run** reference implementation of your research pipeline:
- Preprocess HAM10000 (resize to 128×128, normalize 0–1, encode labels)
- Stratified split (train/val/test = 81/9/10)
- Data augmentation (on-the-fly)
- Xception backbone (first 21 layers frozen, last 50 fine-tuned)
- Custom classification head (Dense 256→Dropout 0.5→Dense 128→Dropout 0.4→BatchNorm→Softmax(7))
- Training with Adam (lr=1e-4), callbacks (EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)
- Evaluation (accuracy/precision/recall, macro/micro F1, confusion matrix, curves)

> **Dataset**: Place HAM10000 under `data/raw/ham10000/` with the standard Kaggle structure:
>
> - `data/raw/ham10000/HAM10000_images/` — all images (`*.jpg`)
> - `data/raw/ham10000/HAM10000_metadata.csv` — metadata with columns: `image_id`, `dx` (target), etc.
>
> This repo **does not download** the dataset for you.

## Quickstart

```bash
# 0) Python 3.10+ recommended
python -m venv .venv && source .venv/bin/activate  # (Windows: .venv\Scripts\activate)

# 1) Install requirements
pip install -r requirements.txt

# 2) Preprocess (creates NumPy arrays + label encoder)
python -m src.data_prep

# 3) Train
python -m src.train

# 4) Evaluate (confusion matrix, curves → saved to outputs/)
python -m src.evaluate
```

### Outputs
- Models: `models/best_xception.keras`
- Plots: `outputs/acc_loss_curves.png`, `outputs/confusion_matrix.png`
- Report: `outputs/metrics_report.json` (per-class & averaged metrics)

### Notes
- Input size: **128×128×3**
- Train/Val/Test split: **81/9/10 (stratified)**
- Optimizer: **Adam(lr=1e-4)**
- Batch size: **32**, Epochs: **100** (with EarlyStopping)
- Metrics include **precision, recall, macro & weighted F1** to highlight class imbalance effects.

---

If you need me to tailor this to **TFRecords** or a **tf.data** pipeline end-to-end, I can provide that too.
