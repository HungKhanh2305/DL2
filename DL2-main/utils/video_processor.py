import cv2
import numpy as np

class VideoProcessor:
    def __init__(self, target_frames=16, img_size=128):
        self.target_frames = target_frames  # SỐ LƯỢNG FRAMES CỐ ĐỊNH
        self.img_size = img_size
    
    def extract_frames(self, video_path):
        """
        Trích xuất target_frames frame từ video (cách đều)
        VIDEO 10s → 16 frames
        VIDEO 30s → 16 frames
        VIDEO 60s → 16 frames
        """
        cap = cv2.VideoCapture(video_path)
        
        # Lấy tổng số frames
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Nếu video quá ngắn
        if total_frames < self.target_frames:
            print(f"⚠️ Video chỉ có {total_frames} frames, lặp lại để đủ {self.target_frames}")
            # Lấy tất cả frames và lặp lại
            all_frames = []
            for _ in range(self.target_frames):
                cap.set(cv2.CAP_PROP_POS_FRAMES, _ % total_frames)
                ret, frame = cap.read()
                if ret:
                    all_frames.append(frame)
            frames = all_frames
        else:
            # Tính chỉ số các frame cần lấy (cách đều)
            indices = np.linspace(0, total_frames - 1, self.target_frames, dtype=int)
            
            frames = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    # Resize và chuẩn hóa
                    frame = cv2.resize(frame, (self.img_size, self.img_size))
                    frame = frame.astype(np.float32) / 255.0
                    frames.append(frame)
        
        cap.release()
        
        # Debug info
        print(f"Video: {video_path}")
        print(f"  Total frames: {total_frames}")
        print(f"  Extracted frames: {len(frames)}")
        print(f"  FPS: {cap.get(cv2.CAP_PROP_FPS):.2f}")
        
        return np.array(frames)
    
    def process_video(self, video_path, enhance=False):
        """
        Xử lý video hoàn chỉnh
        """
        frames = self.extract_frames(video_path)
        
        if enhance:
            frames = self.enhance_frames(frames)
        
        return frames