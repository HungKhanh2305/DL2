import cv2
import numpy as np

def read_and_preprocess_video(video_path, target_frames=30, size=(224, 224)):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Tính toán index cách đều
    indices = np.linspace(0, total_frames - 1, target_frames, dtype=int)
    
    frames = []
    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if i in indices:
            # Tiền xử lý tại chỗ
            frame = cv2.resize(frame, size)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame / 255.0
            frames.append(frame)
            
    cap.release()
    return np.array(frames)

# Test thử file này độc lập
if __name__ == "__main__":
    test_path = "D:\code\DL1\dataset\train\Basketball_Train_117"
    video_data = read_and_preprocess_video(test_path)
    print("Shape của video sau khi đọc:", video_data.shape) 
    # Kết quả nên là (30, 224, 224, 3)