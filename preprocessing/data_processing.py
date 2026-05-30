import cv2
import numpy as np

def enhance_image(img):
    """Làm nét và cân bằng tương phản cho ảnh"""
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    sharpened = cv2.filter2D(img, -1, kernel)
    
    lab = cv2.cvtColor(sharpened, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

def preprocess_image_for_cnn(image_path, img_size):
    stream = open(image_path, "rb")
    bytes_arr = bytearray(stream.read())
    img = cv2.imdecode(np.asarray(bytes_arr, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None: return None
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = enhance_image(img)
    img = cv2.resize(img, (img_size, img_size))
    return np.expand_dims(img.astype(np.float32) / 255.0, axis=0)

def preprocess_image_for_lstm(image_path, img_size, seq_len):
    stream = open(image_path, "rb")
    bytes_arr = bytearray(stream.read())
    img = cv2.imdecode(np.asarray(bytes_arr, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None: return None
    
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = enhance_image(img)
    img = cv2.resize(img, (img_size, img_size))
    img = img.astype(np.float32) / 255.0
    sequence = [img] * seq_len
    return np.expand_dims(sequence, axis=0)

def preprocess_video_for_lstm(video_path, img_size, seq_len):
    cap = cv2.VideoCapture(video_path)
    frames_list = []
    while True:
        ret, frame = cap.read()
        if not ret: break
        frames_list.append(frame)
    cap.release()
    
    if len(frames_list) < seq_len: return None
        
    indices = np.linspace(0, len(frames_list) - 1, seq_len, dtype=int)
    selected_frames = []
    for idx in indices:
        frame = frames_list[idx]
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (img_size, img_size))
        selected_frames.append(frame.astype(np.float32) / 255.0)
        
    return np.expand_dims(selected_frames, axis=0)