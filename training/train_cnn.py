import os
import cv2
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
import tensorflow as tf

# ==========================================
# CÁC THÔNG SỐ QUAN TRỌNG ĐÃ ĐƯỢC NÂNG CẤP
# ==========================================
IMG_SIZE = 224              # Tăng size lên 224x224 để AI nhìn rõ cảnh và vật thể hơn
# Sửa dòng này:
DATASET_PATH = "DL2-main/dataset/train"
MAX_VIDEOS_PER_CLASS = 50   # Giới hạn số video mỗi môn (chống tràn RAM)
MAX_CLASSES = 10            # BẮT BUỘC LÀ 10 để khớp với 10 môn thể thao trên UI

def load_dataset_cnn():
    X, y = [], []
    
    # Đọc danh sách các thư mục (10 môn thể thao)
    all_classes = sorted([d for d in os.listdir(DATASET_PATH) 
                         if os.path.isdir(os.path.join(DATASET_PATH, d))])
    classes = all_classes[:MAX_CLASSES]
    label_map = {cls: i for i, cls in enumerate(classes)}
    
    print(f"\nDanh sách {len(classes)} môn thể thao sẽ được Train:")
    print(classes)
    # Kiểm tra xem mỗi môn có bao nhiêu ảnh
    print("\n--- KIỂM TRA DỮ LIỆU ---")
    for cls in classes:
        folder = os.path.join(DATASET_PATH, cls)
        count = len([f for f in os.listdir(folder) if f.endswith(('.avi', '.mp4', '.mov'))])
        print(f"Môn {cls}: Có {count} video")
    print("-------------------------\n")
    print("-" * 50)
    
    for cls in classes:
        folder = os.path.join(DATASET_PATH, cls)
        videos = [v for v in os.listdir(folder) if v.endswith(('.avi', '.mp4', '.mov'))]
        videos = videos[:MAX_VIDEOS_PER_CLASS]
        
        frames_extracted = 0
        for video in videos:
            video_path = os.path.join(folder, video)
            
            # Đọc toàn bộ video vào mảng để tránh lỗi đếm frame của OpenCV
            cap = cv2.VideoCapture(video_path)
            frames_list = []
            while True:
                ret, frame = cap.read()
                if not ret: break
                frames_list.append(frame)
            cap.release()
            
            total_frames = len(frames_list)
            
            # HÚT 10 FRAMES RẢI ĐỀU CHO MỖI VIDEO ĐỂ TĂNG GẤP 10 LẦN DỮ LIỆU
            if total_frames >= 10:
                indices = np.linspace(0, total_frames - 1, 10, dtype=int)
                for idx in indices:
                    frame = frames_list[idx]
                    frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
                    frame = frame.astype("float32") / 255.0
                    X.append(frame)
                    y.append(label_map[cls])
                    frames_extracted += 1
                    
        print(f"  + Môn {cls}: Đã gom được {frames_extracted} ảnh tĩnh.")
    
    X = np.array(X)
    y = to_categorical(y, num_classes=len(classes))
    print(f"\n=> TỔNG CỘNG: AI sẽ được học trên {len(X)} bức ảnh!")
    print("-" * 50)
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
    
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0001)
    model.compile(
        optimizer=optimizer, 
        loss='categorical_crossentropy', 
        metrics=['accuracy']
    )
    return model

def main():
    print("=" * 60)
    print("🚀 BẮT ĐẦU QUÁ TRÌNH HUẤN LUYỆN MODEL CNN (ẢNH TĨNH)")
    print("=" * 60)
    
    X, y, classes = load_dataset_cnn()
    
    # Tách dữ liệu: 80% để học, 20% để làm bài kiểm tra (Validation)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"Số ảnh để Học (Train): {len(X_train)}")
    print(f"Số ảnh để Thi (Val): {len(X_val)}")
    
    # ---------------------------------------------------------
    # VŨ KHÍ BÍ MẬT: DATA AUGMENTATION (TĂNG CƯỜNG DỮ LIỆU)
    # Giúp AI thông minh hơn, học được góc nghiêng, góc tối...
    # ---------------------------------------------------------
    datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2], # Học trong cả điều kiện thiếu sáng/chói sáng
        fill_mode='nearest'
    )
    datagen.fit(X_train)
    
    # Khởi tạo "bộ não"
    model = build_cnn_improved(len(classes))
    model.summary()
    
    print("\n⏳ AI ĐANG HỌC... QUÁ TRÌNH NÀY SẼ HƠI LÂU, VUI LÒNG ĐỢI...\n")
    
    # Bắt đầu train
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=32),
        validation_data=(X_val, y_val),
        epochs=40, # 40 vòng lặp là đẹp cho tập data lớn
        verbose=1,
        callbacks=[
            # Nếu điểm thi (val_loss) không tăng trong 8 vòng liên tiếp thì dừng sớm
            tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
            # Tự động giảm tốc độ học nếu AI đang bị "ngáo"
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4)
        ]
    )
    
    # Lưu file sau khi học xong
    model.save("cnn_model_improved.h5")
    print("\n" + "=" * 60)
    print("✅ HOÀN TẤT! Đã lưu file: cnn_model_improved.h5")
    print(f"📊 Độ chính xác cuối cùng trên bài thi (Validation Accuracy): {history.history['val_accuracy'][-1] * 100:.2f}%")
    print("=" * 60)

if __name__ == "__main__":
    main()