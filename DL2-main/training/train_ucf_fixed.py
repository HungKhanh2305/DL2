import os
import cv2
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, LSTM, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import tensorflow as tf

# =====================
# CONFIG - TỐI ƯU CHO RAM 16GB
# =====================
IMG_SIZE = 64      # Giảm mạnh từ 224 xuống 64
SEQ_LEN = 8        # Giảm từ 20 xuống 8  
BATCH_SIZE = 2     # Batch nhỏ nhất có thể
DATASET_PATH = "dataset/train"

# Giới hạn số lượng video để tránh OOM
MAX_VIDEOS_PER_CLASS = 30  # Chỉ lấy 30 video/class
MAX_CLASSES = 5             # Chỉ lấy 5 classes để test

def video_generator(video_paths, labels, batch_size):
    """Generator không lưu toàn bộ dữ liệu trong RAM"""
    while True:
        for i in range(0, len(video_paths), batch_size):
            batch_paths = video_paths[i:i+batch_size]
            batch_labels = labels[i:i+batch_size]
            
            X_batch = []
            y_batch = []
            
            for idx, video_path in enumerate(batch_paths):
                frames = []
                cap = cv2.VideoCapture(video_path)
                
                if not cap.isOpened():
                    continue
                    
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                if total_frames < SEQ_LEN:
                    cap.release()
                    continue
                
                # Lấy SEQ_LEN frame cách đều
                step = max(total_frames // SEQ_LEN, 1)
                for j in range(SEQ_LEN):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, j * step)
                    ret, frame = cap.read()
                    if ret:
                        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
                        frame = frame.astype("float32") / 255.0
                        frames.append(frame)
                    else:
                        break
                
                cap.release()
                
                if len(frames) == SEQ_LEN:
                    X_batch.append(frames)
                    y_batch.append(batch_labels[idx])
            
            if len(X_batch) > 0:
                yield np.array(X_batch, dtype=np.float32), np.array(y_batch, dtype=np.float32)

def build_model(num_classes):
    """Xây dựng model nhẹ"""
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    base_model.trainable = False  # Freeze hoàn toàn
    
    model = Sequential([
        TimeDistributed(base_model, input_shape=(SEQ_LEN, IMG_SIZE, IMG_SIZE, 3)),
        TimeDistributed(GlobalAveragePooling2D()),
        LSTM(32, return_sequences=False),  # Giảm từ 128 xuống 32
        Dropout(0.5),
        Dense(16, activation="relu"),       # Giảm từ 64 xuống 16
        Dense(num_classes, activation="softmax")
    ])
    
    model.compile(
        loss="categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        metrics=["accuracy"]
    )
    return model

def main():
    print("=" * 60)
    print("TRAIN CNN-LSTM ON UCF-101 (OPTIMIZED FOR 16GB RAM)")
    print("=" * 60)
    
    # Lấy danh sách class
    all_classes = sorted([d for d in os.listdir(DATASET_PATH) 
                         if os.path.isdir(os.path.join(DATASET_PATH, d))])
    
    # Giới hạn số classes
    classes = all_classes[:MAX_CLASSES]
    print(f"\n📁 Using {len(classes)} classes: {classes}")
    
    label_map = {cls: i for i, cls in enumerate(classes)}
    num_classes = len(classes)
    
    # Thu thập video paths
    video_paths = []
    labels = []
    
    for cls in classes:
        folder = os.path.join(DATASET_PATH, cls)
        videos = [v for v in os.listdir(folder) 
                 if v.endswith(('.avi', '.mp4', '.mov'))]
        
        # Giới hạn số video mỗi class
        videos = videos[:MAX_VIDEOS_PER_CLASS]
        print(f"  {cls}: {len(videos)} videos")
        
        for video in videos:
            video_paths.append(os.path.join(folder, video))
            labels.append(label_map[cls])
    
    # Convert labels to one-hot
    y = to_categorical(labels, num_classes=num_classes)
    
    # Split train/val
    X_train_paths, X_val_paths, y_train, y_val = train_test_split(
        video_paths, y, test_size=0.2, random_state=42
    )
    
    print(f"\n✅ Total videos: {len(video_paths)}")
    print(f"✅ Train videos: {len(X_train_paths)}")
    print(f"✅ Val videos: {len(X_val_paths)}")
    
    # Tạo generators
    train_gen = video_generator(X_train_paths, y_train, BATCH_SIZE)
    val_gen = video_generator(X_val_paths, y_val, BATCH_SIZE)
    
    # Tính steps
    steps_per_epoch = max(len(X_train_paths) // BATCH_SIZE, 1)
    validation_steps = max(len(X_val_paths) // BATCH_SIZE, 1)
    
    print(f"\n📊 Steps per epoch: {steps_per_epoch}")
    print(f"📊 Validation steps: {validation_steps}")
    
    # Build model
    print("\n🏗️ Building model...")
    model = build_model(num_classes)
    model.summary()
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, verbose=1)
    ]
    
    # Train
    print("\n🚀 Starting training...")
    print("=" * 60)
    
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_gen,
        validation_steps=validation_steps,
        epochs=30,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save model
    model.save("cnn_lstm_optimized.h5")
    print("\n✅ Model saved: cnn_lstm_optimized.h5")
    
    # Final results
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    
    print("\n" + "=" * 60)
    print("📈 FINAL RESULTS:")
    print(f"  Training Accuracy: {final_train_acc:.4f}")
    print(f"  Validation Accuracy: {final_val_acc:.4f}")
    print("=" * 60)

if __name__ == "__main__":
    main()