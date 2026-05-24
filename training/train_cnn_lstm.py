import os
import cv2
import numpy as np

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, LSTM, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# =====================
# CONFIG
# =====================
IMG_SIZE = 224
SEQ_LEN = 20
DATASET_PATH = "dataset/train"

# =====================
# LOAD DATA
# =====================
def load_dataset():
    X, y = [], []

    # deterministic class ordering
    classes = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    if not classes:
        raise RuntimeError(f"No class folders found in {DATASET_PATH}")

    label_map = {cls: i for i, cls in enumerate(classes)}

    for cls in classes:
        folder = os.path.join(DATASET_PATH, cls)

        for entry in os.listdir(folder):
            path = os.path.join(folder, entry)
            frames = []

            # Case 1: entry is a folder of image frames
            if os.path.isdir(path):
                imgs = sorted([f for f in os.listdir(path) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
                if len(imgs) < SEQ_LEN:
                    continue

                step = max(len(imgs) // SEQ_LEN, 1)
                for i in range(SEQ_LEN):
                    img_path = os.path.join(path, imgs[i * step])
                    img = cv2.imread(img_path)
                    if img is None:
                        frames = []
                        break
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    img = img.astype("float32") / 255.0
                    frames.append(img)

            # Case 2: entry is a video file
            elif os.path.isfile(path):
                cap = cv2.VideoCapture(path)
                if not cap.isOpened():
                    cap.release()
                    continue

                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if total <= 0:
                    cap.release()
                    continue

                step = max(total // SEQ_LEN, 1)
                for i in range(SEQ_LEN):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
                    ret, frame = cap.read()
                    if not ret:
                        frames = []
                        break
                    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
                    frame = frame.astype("float32") / 255.0
                    frames.append(frame)

                cap.release()

            else:
                # skip unknown entries
                continue

            if len(frames) == SEQ_LEN:
                X.append(frames)
                y.append(label_map[cls])

    X = np.array(X, dtype="float32")
    y = np.array(y, dtype="int32")
    y = to_categorical(y, num_classes=len(classes))

    return X, y, label_map

# =====================
# BUILD MODEL
# =====================
def build_model(num_classes):
    # CNN backbone
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    # freeze CNN
    for layer in base_model.layers:
        layer.trainable = False

    model = Sequential([
        TimeDistributed(base_model, input_shape=(SEQ_LEN, IMG_SIZE, IMG_SIZE, 3)),
        TimeDistributed(GlobalAveragePooling2D()),

        # LSTM
        LSTM(128),

        Dropout(0.5),
        Dense(64, activation="relu"),
        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        loss="categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )

    return model

# =====================
# TRAIN
# =====================
def data_generator(X_data, y_data, batch_size):
    num_samples = len(X_data)
    while True:
        for offset in range(0, num_samples, batch_size):
            batch_X = X_data[offset:offset+batch_size]
            batch_y = y_data[offset:offset+batch_size]
            yield np.array(batch_X), np.array(batch_y)
            
def train():
    print("=" * 50)
    print("LOADING DATASET...")
    X, y, label_map = load_dataset()
    print(f"Total samples: {len(X)}")
    print(f"Classes: {list(label_map.keys())}")
    
    # Train/val split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")
    
    # Build model
    model = build_model(num_classes=len(label_map))
    model.summary()
    
    # Train
    print("=" * 50)
    print("TRAINING...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=8,
        verbose=1
    )
    
    # Save
    model.save("cnn_lstm_model.h5")
    print("✅ Model saved: cnn_lstm_model.h5")
    
    # Plot results
    import matplotlib.pyplot as plt
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.legend()
    plt.title('CNN-LSTM Accuracy')
    plt.savefig('cnn_lstm_results.png')
    plt.show()
    
    return history


if __name__ == "__main__":
    train()