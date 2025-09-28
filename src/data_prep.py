import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from .config import IMAGES_DIR, METADATA_CSV, PROC_DIR, IMG_SIZE, RANDOM_STATE, SPLIT_RATIOS, CLASSES

PROC_DIR.mkdir(parents=True, exist_ok=True)

def load_metadata():
    df = pd.read_csv(METADATA_CSV)
    # Expect columns: image_id, dx (label), and others
    df = df[['image_id', 'dx']].dropna()
    return df

def encode_labels(df):
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    le.fit(CLASSES)  # enforce class order
    y_idx = le.transform(df['dx'])
    return y_idx, le

def load_and_preprocess_images(image_ids):
    X = []
    for img_id in image_ids:
        path = IMAGES_DIR / f"{img_id}.jpg"
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Missing image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype(np.float32) / 255.0
        X.append(img)
    return np.stack(X, axis=0)

def stratified_split(df, y_idx):
    test_size = SPLIT_RATIOS['test']
    val_size = SPLIT_RATIOS['val'] / (1 - test_size)
    df_trainval, df_test, y_trainval, y_test = train_test_split(
        df, y_idx, test_size=test_size, random_state=RANDOM_STATE, stratify=y_idx
    )
    df_train, df_val, y_train, y_val = train_test_split(
        df_trainval, y_trainval, test_size=val_size, random_state=RANDOM_STATE, stratify=y_trainval
    )
    return (df_train, y_train), (df_val, y_val), (df_test, y_test)

def main():
    print("[1/4] Loading metadata...")
    df = load_metadata()
    print(f"Total rows: {len(df)}")
    print("[2/4] Encoding labels...")
    y_idx, le = encode_labels(df)

    print("[3/4] Stratified split (81/9/10)...")
    (df_train, y_train), (df_val, y_val), (df_test, y_test) = stratified_split(df, y_idx)

    print("[4/4] Loading & preprocessing images (resize 128, normalize 0–1)...")
    X_train = load_and_preprocess_images(df_train['image_id'].values)
    X_val = load_and_preprocess_images(df_val['image_id'].values)
    X_test = load_and_preprocess_images(df_test['image_id'].values)

    from tensorflow.keras.utils import to_categorical
    y_train_oh = to_categorical(y_train, num_classes=len(CLASSES))
    y_val_oh = to_categorical(y_val, num_classes=len(CLASSES))
    y_test_oh = to_categorical(y_test, num_classes=len(CLASSES))

    np.save(PROC_DIR / 'X_train.npy', X_train)
    np.save(PROC_DIR / 'y_train.npy', y_train_oh)
    np.save(PROC_DIR / 'X_val.npy', X_val)
    np.save(PROC_DIR / 'y_val.npy', y_val_oh)
    np.save(PROC_DIR / 'X_test.npy', X_test)
    np.save(PROC_DIR / 'y_test.npy', y_test_oh)
    np.save(PROC_DIR / 'label_classes.npy', np.array(CLASSES))

    print("Saved processed arrays to:", PROC_DIR)

if __name__ == "__main__":
    main()
