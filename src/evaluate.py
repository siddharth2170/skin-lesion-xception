import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from .config import PROC_DIR, OUTPUTS_DIR, MODELS_DIR, CLASSES

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

def plot_curves(history_path):
    with open(history_path, 'r') as f:
        hist = json.load(f)
    plt.figure(figsize=(8,5))
    for k in ['accuracy','val_accuracy']:
        if k in hist:
            plt.plot(hist[k], label=k)
    plt.title('Accuracy Curves')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend(); plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / 'acc_loss_curves.png', dpi=150)
    plt.close()

def main():
    print("[1/4] Loading data and model...")
    X_test = np.load(PROC_DIR / 'X_test.npy')
    y_test_oh = np.load(PROC_DIR / 'y_test.npy')
    y_true = np.argmax(y_test_oh, axis=1)

    model = tf.keras.models.load_model(MODELS_DIR / 'best_xception.keras', compile=False)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    print("[2/4] Predicting...")
    y_prob = model.predict(X_test, batch_size=64, verbose=1)
    y_pred = np.argmax(y_prob, axis=1)

    print("[3/4] Metrics...")
    report = classification_report(y_true, y_pred, target_names=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))

    with open(OUTPUTS_DIR / 'metrics_report.json', 'w') as f:
        json.dump(report, f, indent=2)

    print("[4/4] Plot confusion matrix...")
    plt.figure(figsize=(7,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASSES, yticklabels=CLASSES)
    plt.xlabel('Predicted'); plt.ylabel('True'); plt.title('Confusion Matrix (Test)')
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / 'confusion_matrix.png', dpi=150)
    plt.close()

    history_path = OUTPUTS_DIR / 'history.json'
    if history_path.exists():
        plot_curves(history_path)

    print("Done. Outputs saved to:", OUTPUTS_DIR)

if __name__ == '__main__':
    main()
