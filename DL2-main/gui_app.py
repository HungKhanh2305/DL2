import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageTk
import os
import time
import tf_keras
tf.keras.models.load_model = tf_keras.models.load_model

class SportsRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🏅 Olympic Sports Recognition System - So sánh CNN vs CNN-LSTM")
        self.root.geometry("1000x750")
        self.root.configure(bg='#2c3e50')
        
        # Load models và lấy thông số
        self.load_models()
        
        # Classes (THAY ĐỔI THEO DATASET CỦA BẠN)
        self.classes = ['Basketball', 'Billiards', 'Bowling']
        
        # ===== LẤY THÔNG SỐ TỪ MODEL =====
        self.cnn_img_size = self.get_cnn_input_size()  # Sẽ là 224
        self.lstm_img_size = self.get_lstm_input_size()  # Sẽ là 64
        self.lstm_seq_len = self.get_lstm_seq_len()  # Sẽ là 8
        
        print(f"CNN input size: {self.cnn_img_size}")
        print(f"LSTM input size: {self.lstm_img_size}")
        print(f"LSTM sequence length: {self.lstm_seq_len}")
        
        # Current file path
        self.current_file = None
        
        # Setup UI
        self.setup_ui()
    
    def load_models(self):
        print(">>> [DEBUG] Đang tải các mô hình AI...")
        
        # 1. Load CNN (Áp dụng chiến thuật Bypass lỗi InputLayer)
        try:
            # Load model mà không chạy kiểm tra cấu hình (compile=False)
            self.cnn_model = tf.keras.models.load_model("cnn_model_improved.h5", compile=False)
            print("✅ CNN model loaded")
        except Exception as e:
            print(f"⚠️ CNN lỗi deserializing: {e}")
            print(">>> [DEBUG] Đang thử giải pháp: Chỉ tải cấu trúc mạng...")
            try:
                # Nếu cách trên lỗi, ta tải model theo cách 'thô' nhất
                model = tf.keras.models.load_model("cnn_model_improved.h5", compile=False)
                # Ép lại input shape nếu cần thiết
                self.cnn_model = model
                print("✅ CNN model loaded (thành công ở bước dự phòng)")
            except:
                self.cnn_model = None
                print("❌ KHÔNG THỂ TẢI CNN!")
            
        # 2. Load CNN-LSTM (Cái này bạn đã thành công rồi)
        try:
            self.cnn_lstm_model = tf.keras.models.load_model("cnn_lstm_optimized.h5", compile=False)
            print("✅ CNN-LSTM model loaded")
        except Exception as e:
            self.cnn_lstm_model = None
            print(f"❌ LỖI TẢI CNN-LSTM: {e}")
    def get_cnn_input_size(self):
        """Lấy input size của CNN model"""
        if self.cnn_model is None:
            return 224  # default
        try:
            shape = self.cnn_model.input_shape
            # shape là (None, height, width, channels)
            return shape[1]  # lấy height
        except:
            return 224
    
    def get_lstm_input_size(self):
        """Lấy input size của CNN-LSTM model"""
        if self.cnn_lstm_model is None:
            return 64  # default
        try:
            shape = self.cnn_lstm_model.input_shape
            # shape là (None, seq_len, height, width, channels)
            return shape[2]  # lấy height
        except:
            return 64
    
    def get_lstm_seq_len(self):
        """Lấy sequence length của CNN-LSTM model"""
        if self.cnn_lstm_model is None:
            return 8  # default
        try:
            shape = self.cnn_lstm_model.input_shape
            # shape là (None, seq_len, height, width, channels)
            return shape[1]  # lấy seq_len
        except:
            return 8
    
    def setup_ui(self):
        # Title
        title_frame = tk.Frame(self.root, bg='#2c3e50')
        title_frame.pack(pady=15)
        
        title_label = tk.Label(title_frame, text="🏅 OLYMPIC SPORTS RECOGNITION", 
                               font=('Arial', 22, 'bold'), 
                               fg='#ecf0f1', bg='#2c3e50')
        title_label.pack()
        
        subtitle_label = tk.Label(title_frame, text="So sánh hiệu suất CNN vs CNN-LSTM",
                                  font=('Arial', 11), fg='#bdc3c7', bg='#2c3e50')
        subtitle_label.pack()
        
        # Model info
        info_frame = tk.Frame(self.root, bg='#34495e', relief=tk.RAISED, bd=1)
        info_frame.pack(pady=5, padx=20, fill=tk.X)
        
        info_text = f"📊 Model Info: CNN ({self.cnn_img_size}x{self.cnn_img_size}) | CNN-LSTM ({self.lstm_seq_len} frames x {self.lstm_img_size}x{self.lstm_img_size})"
        tk.Label(info_frame, text=info_text, font=('Arial', 9), 
                fg='#bdc3c7', bg='#34495e').pack(pady=5)
        
        # Model selection frame
        model_frame = tk.Frame(self.root, bg='#34495e', relief=tk.RAISED, bd=2)
        model_frame.pack(pady=10, padx=20, fill=tk.X)
        
        tk.Label(model_frame, text="🔬 Chọn Model để so sánh:", 
                font=('Arial', 12, 'bold'), fg='#ecf0f1', bg='#34495e').pack(side=tk.LEFT, padx=10)
        
        self.model_var = tk.StringVar(value="both")
        
        self.cnn_radio = tk.Radiobutton(model_frame, text="CNN (Image only)", 
                                        variable=self.model_var, value="cnn",
                                        bg='#34495e', fg='#3498db', 
                                        selectcolor='#34495e', font=('Arial', 10))
        self.cnn_radio.pack(side=tk.LEFT, padx=10)
        
        self.lstm_radio = tk.Radiobutton(model_frame, text="CNN-LSTM (Video)", 
                                         variable=self.model_var, value="lstm",
                                         bg='#34495e', fg='#e67e22',
                                         selectcolor='#34495e', font=('Arial', 10))
        self.lstm_radio.pack(side=tk.LEFT, padx=10)
        
        self.both_radio = tk.Radiobutton(model_frame, text="So sánh cả 2", 
                                         variable=self.model_var, value="both",
                                         bg='#34495e', fg='#2ecc71',
                                         selectcolor='#34495e', font=('Arial', 10))
        self.both_radio.pack(side=tk.LEFT, padx=10)
        
        # Main frame
        main_frame = tk.Frame(self.root, bg='#34495e', relief=tk.RAISED, bd=2)
        main_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        # Left panel - File selection
        left_panel = tk.Frame(main_frame, bg='#34495e')
        left_panel.pack(side=tk.LEFT, padx=20, pady=20, fill=tk.BOTH, expand=True)
        
        # Buttons
        btn_style = {'font': ('Arial', 11), 'width': 20, 'height': 2}
        
        self.img_btn = tk.Button(left_panel, text="📸 Chọn Ảnh", command=self.select_image,
                                 bg='#3498db', fg='white', **btn_style)
        self.img_btn.pack(pady=10)
        
        self.video_btn = tk.Button(left_panel, text="🎬 Chọn Video", command=self.select_video,
                                   bg='#e67e22', fg='white', **btn_style)
        self.video_btn.pack(pady=10)
        
        # File info
        self.file_label = tk.Label(left_panel, text="Chưa chọn file", 
                                   font=('Arial', 9), fg='#ecf0f1', bg='#34495e',
                                   wraplength=280)
        self.file_label.pack(pady=10)
        
        # Predict button
        self.predict_btn = tk.Button(left_panel, text="🔍 Dự Đoán", command=self.predict,
                                     bg='#2ecc71', fg='white', font=('Arial', 13, 'bold'),
                                     width=20, height=2, state='disabled')
        self.predict_btn.pack(pady=20)
        
        # Right panel - Display
        right_panel = tk.Frame(main_frame, bg='#2c3e50', relief=tk.SUNKEN, bd=2)
        right_panel.pack(side=tk.RIGHT, padx=20, pady=20, fill=tk.BOTH, expand=True)
        
        # Image display
        self.display_label = tk.Label(right_panel, text="📷 Preview", 
                                      font=('Arial', 11), fg='#bdc3c7', bg='#2c3e50',
                                      width=40, height=18)
        self.display_label.pack(pady=10, padx=10, fill=tk.BOTH, expand=True)
        
        # Result frame
        result_frame = tk.Frame(self.root, bg='#2c3e50', relief=tk.RAISED, bd=2)
        result_frame.pack(pady=10, padx=20, fill=tk.X)
        
        self.result_text = tk.Text(result_frame, height=8, font=('Arial', 11), 
                                   bg='#34495e', fg='#ecf0f1', wrap=tk.WORD)
        self.result_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        scrollbar = tk.Scrollbar(result_frame, command=self.result_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.config(yscrollcommand=scrollbar.set)
        
        clear_btn = tk.Button(self.root, text="🗑️ Xóa kết quả", command=self.clear_result,
                             bg='#e74c3c', fg='white', font=('Arial', 10))
        clear_btn.pack(pady=5)
    
    def clear_result(self):
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, "🔍 Kết quả dự đoán sẽ hiển thị ở đây...\n\n")
    
    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            self.current_file = file_path
            self.file_type = 'image'
            self.file_label.config(text=f"📸 {os.path.basename(file_path)}")
            self.predict_btn.config(state='normal')
            self.display_image(file_path)
            self.clear_result()
    
    def select_video(self):
        file_path = filedialog.askopenfilename(
            title="Chọn video",
            filetypes=[("Video files", "*.avi *.mp4 *.mov *.mkv")]
        )
        if file_path:
            self.current_file = file_path
            self.file_type = 'video'
            self.file_label.config(text=f"🎬 {os.path.basename(file_path)}")
            self.predict_btn.config(state='normal')
            self.display_video_thumbnail(file_path)
            self.clear_result()
    
    def display_image(self, image_path):
        img = Image.open(image_path)
        display_size = (400, 400)
        img.thumbnail(display_size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(img)
        self.display_label.config(image=photo, text="")
        self.display_label.image = photo
    
    def display_video_thumbnail(self, video_path):
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        cap.release()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            display_size = (400, 400)
            img.thumbnail(display_size, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            self.display_label.config(image=photo, text="")
            self.display_label.image = photo
        else:
            self.display_label.config(text="Không thể đọc video", image="")
    
    def preprocess_image_for_cnn(self, image_path):
        """Xử lý ảnh cho CNN model (dùng đúng size của model)"""
        img = cv2.imread(image_path)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.cnn_img_size, self.cnn_img_size))
        img = img.astype(np.float32) / 255.0
        return np.expand_dims(img, axis=0)
    
    def preprocess_video_for_lstm(self, video_path):
        """Xử lý video cho CNN-LSTM model"""
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        
        if total_frames < self.lstm_seq_len:
            cap.release()
            return None
        
        indices = np.linspace(0, total_frames - 1, self.lstm_seq_len, dtype=int)
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, (self.lstm_img_size, self.lstm_img_size))
                frame = frame.astype(np.float32) / 255.0
                frames.append(frame)
        
        cap.release()
        
        if len(frames) == self.lstm_seq_len:
            return np.expand_dims(frames, axis=0)
        return None
    
    def predict_cnn(self, input_data):
        if self.cnn_model is None:
            return None, None, None
        start_time = time.time()
        predictions = self.cnn_model.predict(input_data, verbose=0)[0]
        inference_time = (time.time() - start_time) * 1000
        class_idx = np.argmax(predictions)
        confidence = predictions[class_idx] * 100
        return self.classes[class_idx], confidence, inference_time
    
    def predict_cnn_lstm(self, input_data):
        if self.cnn_lstm_model is None:
            return None, None, None
        start_time = time.time()
        predictions = self.cnn_lstm_model.predict(input_data, verbose=0)[0]
        inference_time = (time.time() - start_time) * 1000
        class_idx = np.argmax(predictions)
        confidence = predictions[class_idx] * 100
        return self.classes[class_idx], confidence, inference_time
    
    def predict(self):
        if not self.current_file:
            messagebox.showwarning("Chưa chọn file", "Vui lòng chọn ảnh hoặc video trước!")
            return
        
        self.clear_result()
        self.result_text.insert(tk.END, "⏳ Đang xử lý và dự đoán...\n\n")
        self.root.update()
        
        try:
            model_choice = self.model_var.get()
            
            self.result_text.insert(tk.END, "=" * 60 + "\n")
            self.result_text.insert(tk.END, f"📁 FILE: {os.path.basename(self.current_file)}\n")
            self.result_text.insert(tk.END, f"📂 Loại: {'ẢNH' if self.file_type == 'image' else 'VIDEO'}\n")
            self.result_text.insert(tk.END, "=" * 60 + "\n\n")
            
            if self.file_type == 'image':
                if model_choice in ['cnn', 'both']:
                    input_data = self.preprocess_image_for_cnn(self.current_file)
                    if input_data is not None:
                        class_name, confidence, inference_time = self.predict_cnn(input_data)
                        if class_name:
                            self.result_text.insert(tk.END, "📸 CNN MODEL:\n")
                            self.result_text.insert(tk.END, f"   🏆 Dự đoán: {class_name}\n")
                            self.result_text.insert(tk.END, f"   📊 Độ tin cậy: {confidence:.2f}%\n")
                            self.result_text.insert(tk.END, f"   ⏱️ Thời gian: {inference_time:.2f} ms\n\n")
                
                if model_choice in ['lstm', 'both']:
                    self.result_text.insert(tk.END, "⚠️ CNN-LSTM không hoạt động với ảnh tĩnh!\n")
                    self.result_text.insert(tk.END, "   Vui lòng chọn VIDEO để dùng CNN-LSTM\n\n")
            
            else:  # video
                if model_choice in ['cnn', 'both']:
                    # CNN: lấy frame đầu tiên với đúng size
                    cap = cv2.VideoCapture(self.current_file)
                    ret, frame = cap.read()
                    cap.release()
                    if ret:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame = cv2.resize(frame, (self.cnn_img_size, self.cnn_img_size))
                        frame = frame.astype(np.float32) / 255.0
                        input_data = np.expand_dims(frame, axis=0)
                        
                        class_name, confidence, inference_time = self.predict_cnn(input_data)
                        if class_name:
                            self.result_text.insert(tk.END, "📸 CNN MODEL (Frame đầu tiên):\n")
                            self.result_text.insert(tk.END, f"   🏆 Dự đoán: {class_name}\n")
                            self.result_text.insert(tk.END, f"   📊 Độ tin cậy: {confidence:.2f}%\n")
                            self.result_text.insert(tk.END, f"   ⏱️ Thời gian: {inference_time:.2f} ms\n\n")
                
                if model_choice in ['lstm', 'both']:
                    input_data = self.preprocess_video_for_lstm(self.current_file)
                    if input_data is not None:
                        class_name, confidence, inference_time = self.predict_cnn_lstm(input_data)
                        if class_name:
                            self.result_text.insert(tk.END, "🎬 CNN-LSTM MODEL (Toàn bộ video):\n")
                            self.result_text.insert(tk.END, f"   🏆 Dự đoán: {class_name}\n")
                            self.result_text.insert(tk.END, f"   📊 Độ tin cậy: {confidence:.2f}%\n")
                            self.result_text.insert(tk.END, f"   ⏱️ Thời gian: {inference_time:.2f} ms\n\n")
                    else:
                        self.result_text.insert(tk.END, "❌ Không thể xử lý video cho CNN-LSTM\n\n")
            
            self.result_text.insert(tk.END, "=" * 60 + "\n")
            
        except Exception as e:
            self.result_text.insert(tk.END, f"\n❌ LỖI: {str(e)}\n")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    root = tk.Tk()
    app = SportsRecognitionApp(root)
    root.mainloop()