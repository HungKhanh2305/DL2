import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, LSTM, Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# ==========================================
# CẤU HÌNH TỐI ƯU (CHỐNG TRÀN RAM)
# ==========================================
IMG_SIZE = 128      # Giảm xuống 128 để nhẹ RAM nhưng vẫn đủ nét cho CNN
SEQ_LEN = 10        # Mỗi video trích xuất 10 khung hình liên tiếp
MAX_CLASSES = 10    # Khớp với 10 môn thể thao
MAX_VIDEOS_PER_CLASS = 40 # Lấy 40 video mỗi môn để train nhanh hơn
DATASET_PATH = "DL2-main/dataset/train"

def load_dataset():
    X, y = [], []
    
    # Lấy đúng 10 môn thể thao theo thứ tự A-Z
    all_classes = sorted([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
    classes = all_classes[:MAX_CLASSES]
    label_map = {cls: i for i, cls in enumerate(classes)}

    print(f"\nDanh sách {len(classes)} môn thể thao (Video):")
    print(classes)
    print("-" * 50)

    for cls in classes:
        folder = os.path.join(DATASET_PATH, cls)
        videos = [v for v in os.listdir(folder) if v.endswith(('.avi', '.mp4', '.mov'))]
        videos = videos[:MAX_VIDEOS_PER_CLASS]

        extracted_count = 0
        for video in videos:
            path = os.path.join(folder, video)
            
            # Thuật toán đọc video an toàn
            cap = cv2.VideoCapture(path)
            frames_list = []
            while True:
                ret, frame = cap.read()
                if not ret: break
                frames_list.append(frame)
            cap.release()

            total_frames = len(frames_list)
            
            # Trích xuất đúng SEQ_LEN (10 frames) rải đều
            if total_frames >= SEQ_LEN:
                indices = np.linspace(0, total_frames - 1, SEQ_LEN, dtype=int)
                seq_frames = []
                for idx in indices:
                    img = frames_list[idx]
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Đổi hệ màu cho chuẩn MobileNet
                    img = img.astype("float32") / 255.0
                    seq_frames.append(img)
                
                X.append(seq_frames)
                y.append(label_map[cls])
                extracted_count += 1
                
        print(f"  + Môn {cls}: Đã gom được {extracted_count} Videos")

    X = np.array(X, dtype="float32")
    y = np.array(y, dtype="int32")
    y = to_categorical(y, num_classes=len(classes))
    
    print(f"\n=> TỔNG CỘNG: AI sẽ được học trên {len(X)} Chuỗi Videos!")
    return X, y, label_map

def build_model(num_classes):
    # Dùng MobileNetV2 làm bộ lọc trích xuất đặc trưng ảnh
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    # Đóng băng MobileNet để không bị nổ RAM khi train
    base_model.trainable = False 

    model = Sequential([
        # TimeDistributed lặp lại MobileNet cho từng khung hình trong chuỗi 10 frames
        TimeDistributed(base_model, input_shape=(SEQ_LEN, IMG_SIZE, IMG_SIZE, 3)),
        TimeDistributed(GlobalAveragePooling2D()),

        # LSTM học sự thay đổi theo thời gian
        LSTM(128, return_sequences=False),
        Dropout(0.5),
        
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax")
    ])

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizer,
        metrics=["accuracy"]
    )
    return model

def train():
    print("=" * 60)
    print("🚀 BẮT ĐẦU HUẤN LUYỆN MODEL CNN-LSTM (VIDEO)")
    print("=" * 60)
    
    X, y, label_map = load_dataset()
    
    # Chia tập dữ liệu 80% học, 20% thi
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Số lượng Video Học: {len(X_train)} | Số lượng Video Thi: {len(X_val)}")
    
    model = build_model(num_classes=len(label_map))
    model.summary()
    
    print("\n⏳ AI ĐANG HỌC... (Video nặng nên sẽ khá lâu, hãy kiên nhẫn!)\n")
    
    # Batch size = 8 để chống tràn RAM máy tính cá nhân
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=30,
        batch_size=8, 
        verbose=1,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3)
        ]
    )
    
    # LƯU ĐÚNG TÊN ĐỂ GIAO DIỆN NHẬN DIỆN ĐƯỢC
    model.save("cnn_lstm_optimized.h5")
    print("\n" + "=" * 60)
    print("✅ HOÀN TẤT! Đã lưu file: cnn_lstm_optimized.h5")
    print(f"📊 Độ chính xác cuối cùng (Val Acc): {history.history['val_accuracy'][-1]*100:.2f}%")
    print("=" * 60)

if __name__ == "__main__":
    train()