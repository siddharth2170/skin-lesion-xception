import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from .config import PROC_DIR, OUTPUTS_DIR, MODELS_DIR, BATCH_SIZE, EPOCHS, PATIENCE_EARLY_STOP, PATIENCE_REDUCE_LR, FACTOR_REDUCE_LR
from .model import build_model

PROC_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def main():
    print("[1/4] Loading processed arrays...")
    X_train = np.load(PROC_DIR / 'X_train.npy')
    y_train = np.load(PROC_DIR / 'y_train.npy')
    X_val = np.load(PROC_DIR / 'X_val.npy')
    y_val = np.load(PROC_DIR / 'y_val.npy')

    print("[2/4] Data augmentation setup...")
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    datagen.fit(X_train)

    print("[3/4] Building model (Xception + custom head)...")
    model = build_model()
    model.summary()

    print("[4/4] Training...")
    ckpt_path = MODELS_DIR / 'best_xception.keras'
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=PATIENCE_EARLY_STOP, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=FACTOR_REDUCE_LR, patience=PATIENCE_REDUCE_LR, verbose=1),
        ModelCheckpoint(filepath=str(ckpt_path), monitor='val_loss', save_best_only=True, verbose=1)
    ]

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    import json
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / 'history.json', 'w') as f:
        json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f, indent=2)

    print("Training complete. Best model saved to:", ckpt_path)

if __name__ == '__main__':
    main()
