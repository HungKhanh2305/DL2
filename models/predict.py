#dự đoán
import cv2
import numpy as np
import tensorflow as tf
import os

# =====================
# CONFIG (Phải giống hệt lúc train)
# =====================
IMG_SIZE = 128 
SEQ_LEN = 16
MODEL_PATH = "cnn_lstm_model.h5"
# Thay danh sách này bằng tên các class trong thư mục dataset/train của bạn theo đúng thứ tự ABC
CLASSES = sorted(["Basketball_Train_117", "Billiards_Train_120", "Bowling_Train_120"]) 

# Load model đã train
model = tf.keras.models.load_model(MODEL_PATH)  

def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    # Đọc video và lấy đúng SEQ_LEN khung hình
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(total_frames // SEQ_LEN, 1)
    
    for i in range(SEQ_LEN):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        frame = frame.astype("float32") / 255.0
        frames.append(frame)
    cap.release()

    if len(frames) == SEQ_LEN:
        input_data = np.expand_dims(frames, axis=0) # Biến thành shape (1, 16, 128, 128, 3)
        prediction = model.predict(input_data)
        
        class_idx = np.argmax(prediction)
        confidence = prediction[0][class_idx]
        
        print(f"--- KẾT QUẢ ---")
        print(f"Dự đoán: {CLASSES[class_idx]}")
        print(f"Độ tin cậy: {confidence * 100:.2f}%")
    else:
        print("Video quá ngắn hoặc lỗi!")

# Thử nghiệm với một video trong thư mục test
test_video = "dataset\train\Basketball_Train_117\v_Basketball_g01_c01.avi" 
predict_video(test_video)