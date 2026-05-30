import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import tensorflow as tf

IMG_SIZE = 128
DATASET_PATH = "dataset/train"
MAX_VIDEOS_PER_CLASS = 50
MAX_CLASSES = 5

def load_dataset_cnn():
    X, y = [], []
    
    all_classes = sorted([d for d in os.listdir(DATASET_PATH) 
                         if os.path.isdir(os.path.join(DATASET_PATH, d))])
    classes = all_classes[:MAX_CLASSES]
    label_map = {cls: i for i, cls in enumerate(classes)}
    
    print(f"Classes: {classes}")
    
    for cls in classes:
        folder = os.path.join(DATASET_PATH, cls)
        videos = [v for v in os.listdir(folder) 
                 if v.endswith(('.avi', '.mp4', '.mov'))]
        videos = videos[:MAX_VIDEOS_PER_CLASS]
        
        for video in videos:
            video_path = os.path.join(folder, video)
            cap = cv2.VideoCapture(video_path)
            
            # Lấy nhiều frame hơn (lấy 5 frame giữa video)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames > 10:
                # Lấy frame ở giữa video
                cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
                ret, frame = cap.read()
                
                if ret:
                    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
                    frame = frame.astype("float32") / 255.0
                    X.append(frame)
                    y.append(label_map[cls])
            cap.release()
    
    X = np.array(X)
    y = to_categorical(y, num_classes=len(classes))
    print(f"Loaded {len(X)} samples")
    return X, y, classes

def build_cnn_improved(num_classes):
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
        BatchNormalization(),
        MaxPooling2D((2,2)),
        
        Conv2D(64, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2,2)),
        
        Conv2D(128, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2,2)),
        
        Conv2D(256, (3,3), activation='relu'),
        BatchNormalization(),
        MaxPooling2D((2,2)),
        
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(256, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    # Dùng learning rate nhỏ hơn
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
    model.compile(
        optimizer=optimizer, 
        loss='categorical_crossentropy', 
        metrics=['accuracy']
    )
    return model

def main():
    print("=" * 50)
    print("LOADING DATASET FOR CNN...")
    X, y, classes = load_dataset_cnn()
    
    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")
    
    # Data Augmentation
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2
    )
    datagen.fit(X_train)
    
    # Build model
    model = build_cnn_improved(len(classes))
    model.summary()
    
    # Train with augmentation
    print("TRAINING CNN...")
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=16),
        validation_data=(X_val, y_val),
        epochs=50,
        verbose=1,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5)
        ]
    )
    
    model.save("cnn_model_improved.h5")
    print("✅ Model saved: cnn_model_improved.h5")
    
    # Results
    print(f"\n📊 Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"📊 Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")

if __name__ == "__main__":
    main()