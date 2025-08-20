import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
import json

# === Parameters ===
DATA_DIR = "data"
IMG_SIZE = 28
SAVE_MODEL_AS = "airboard_model_v2.h5"

# === Preprocessing Function ===
def preprocess(img):
    if np.count_nonzero(img) == 0:
        return np.zeros((28, 28), dtype=np.uint8)
    
    y_nonzero, x_nonzero = np.nonzero(img)
    top, bottom = np.min(y_nonzero), np.max(y_nonzero)
    left, right = np.min(x_nonzero), np.max(x_nonzero)
    cropped = img[top:bottom+1, left:right+1]

    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_AREA)

    padded = np.zeros((28, 28), dtype=np.uint8)
    y_offset = (28 - new_h) // 2
    x_offset = (28 - new_w) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    return padded

# === Load and Preprocess Dataset ===
images = []
labels = []
label_map = {}
reverse_map = {}
label_index = 0

print("📥 Loading and preprocessing images...")

for label_name in sorted(os.listdir(DATA_DIR)):
    label_path = os.path.join(DATA_DIR, label_name)
    if not os.path.isdir(label_path):
        continue

    label_map[label_index] = label_name
    reverse_map[label_name] = label_index

    for filename in os.listdir(label_path):
        if filename.endswith(".png"):
            img_path = os.path.join(label_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = preprocess(img)
            images.append(img)
            labels.append(label_index)

    label_index += 1

images = np.array(images).astype("float32") / 255.0
images = images.reshape(-1, 28, 28, 1)
labels = to_categorical(labels)

# === Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.1, random_state=42)

# === Compute Class Weights Safely ===
unique_labels = np.unique(np.argmax(y_train, axis=1))  # only labels present in training
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=unique_labels,
    y=np.argmax(y_train, axis=1)
)
class_weights = {int(k): v for k, v in zip(unique_labels, class_weights_array)}

print("📊 Class weights:", class_weights)

# === Data Augmentation ===
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1
)
datagen.fit(X_train)

# === Model Architecture ===
print("🧠 Building model...")

model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),

    Flatten(),

    Dense(256, activation='relu'),
    Dropout(0.4),

    Dense(len(label_map), activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# === Training with Callbacks ===
print("📈 Training model...")

early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
checkpoint = ModelCheckpoint(SAVE_MODEL_AS, monitor='val_accuracy', save_best_only=True)

model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    epochs=20,
    validation_data=(X_test, y_test),
    class_weight=class_weights,   # ✅ Use the safe class weights
    callbacks=[early_stop, checkpoint]
)

# === Save Label Map ===
with open("label_map.json", "w") as f:
    json.dump(label_map, f)

print("✅ Model saved as:", SAVE_MODEL_AS)
print("✅ Label map saved as: label_map.json")
