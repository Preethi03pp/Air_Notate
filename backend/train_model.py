import os
import cv2
import numpy as np
import shutil
import json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight

# === Config ===
IMG_SIZE = 28
EPOCHS = 20
BATCH_SIZE = 32

# === Fixed class orders ===
CLASS_ORDER_LOWER = [
    "!", "#", "$", "%", "&", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "@", "^", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "unknown", "v", "w", "x", "y", "z", "⍰"
]

CLASS_ORDER_UPPER = [
    "!", "#", "$", "%", "&", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "@", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N",
    "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z", "^", "unknown", "⍰"
]

# === Preprocess Function ===
def preprocess(img, target_size=IMG_SIZE):
    if np.count_nonzero(img) == 0:
        return np.zeros((target_size, target_size), dtype=np.uint8)

    y_nonzero, x_nonzero = np.nonzero(img)
    top, bottom = np.min(y_nonzero), np.max(y_nonzero)
    left, right = np.min(x_nonzero), np.max(x_nonzero)

    if (bottom - top) < 3 or (right - left) < 3:
        return None

    margin = 4
    top = max(0, top - margin)
    bottom = min(img.shape[0]-1, bottom + margin)
    left = max(0, left - margin)
    right = min(img.shape[1]-1, right + margin)

    cropped = img[top:bottom+1, left:right+1]
    h, w = cropped.shape
    scale = (target_size - 4) / max(h, w)
    new_h, new_w = max(1, int(h * scale)), max(1, int(w * scale))

    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)
    padded = np.zeros((target_size, target_size), dtype=np.uint8)
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return padded

# === Training Function ===
def train_model(data_dir, model_name, label_map_name, target_size=IMG_SIZE, class_order=None):
    images, labels = [], []
    label_map = {}
    label_index = 0

    print(f"📥 Loading dataset from {data_dir}...")

    if class_order is None:
        class_order = sorted(os.listdir(data_dir))

    for label_name in class_order:
        label_path = os.path.join(data_dir, label_name)
        if not os.path.isdir(label_path):
            continue

        label_map[label_index] = label_name
        for filename in os.listdir(label_path):
            if filename.endswith(".png"):
                img = cv2.imread(os.path.join(label_path, filename), cv2.IMREAD_GRAYSCALE)
                img = preprocess(img, target_size=target_size)
                if img is None:
                    continue
                images.append(img)
                labels.append(label_index)
        label_index += 1

    if len(images) == 0:
        print(f"⚠️ No images found in {data_dir}, skipping training.")
        return

    images = np.array(images).astype("float32") / 255.0
    images = images.reshape(-1, target_size, target_size, 1)
    labels = to_categorical(labels)

    X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.1, random_state=42)

    unique_labels = np.unique(np.argmax(y_train, axis=1))
    class_weights_array = compute_class_weight('balanced', classes=unique_labels, y=np.argmax(y_train, axis=1))
    class_weights = {int(k): v for k, v in zip(unique_labels, class_weights_array)}
    print("📊 Class weights:", class_weights)

    datagen = ImageDataGenerator(
        rotation_range=12,
        zoom_range=0.15,
        width_shift_range=0.12,
        height_shift_range=0.12,
        shear_range=0.1
    )
    datagen.fit(X_train)

    model = Sequential([
        Conv2D(32, (3,3), padding='same', activation='relu', input_shape=(target_size, target_size, 1)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), padding='same', activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(128, (3,3), padding='same', activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(256, activation='relu'),
        Dropout(0.4),
        Dense(len(label_map), activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    checkpoint = ModelCheckpoint(model_name, monitor='val_accuracy', save_best_only=True)

    print(f"📈 Training {model_name}...")
    model.fit(datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
              epochs=EPOCHS,
              validation_data=(X_test, y_test),
              class_weight=class_weights,
              callbacks=[early_stop, checkpoint])

    with open(label_map_name, "w") as f:
        json.dump(label_map, f)

    print(f"✅ Saved {model_name} and {label_map_name}\n")

# === Sync digits/symbols into both dirs ===
def sync_digits_symbols(lower_dir, upper_dir):
    os.makedirs(lower_dir, exist_ok=True)
    os.makedirs(upper_dir, exist_ok=True)

    for label_name in os.listdir(lower_dir):
        if not label_name.isalpha():
            src = os.path.join(lower_dir, label_name)
            dst = os.path.join(upper_dir, label_name)
            if os.path.isdir(src):
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)

    for label_name in os.listdir(upper_dir):
        if not label_name.isalpha():
            src = os.path.join(upper_dir, label_name)
            dst = os.path.join(lower_dir, label_name)
            if os.path.isdir(src):
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)

    print("🔁 Synced digits & symbols into BOTH data_lower and data_upper")

# === Run Training ===
if __name__ == "__main__":
    sync_digits_symbols("data/data_lower", "data/data_upper")

    # Train lowercase and uppercase character models
    train_model("data/data_lower", "airboard_lower.h5", "label_map_lower.json", target_size=IMG_SIZE, class_order=CLASS_ORDER_LOWER)
    train_model("data/data_upper", "airboard_upper.h5", "label_map_upper.json", target_size=IMG_SIZE, class_order=CLASS_ORDER_UPPER)
