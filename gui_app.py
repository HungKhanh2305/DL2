import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import tkinter as tk
from tkinter import filedialog, font
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageTk
import time
import threading

# Import các hàm xử lý dữ liệu từ file riêng
# Code mới đã trỏ đúng vào thư mục
from preprocessing.data_processing import enhance_image, preprocess_image_for_cnn, preprocess_image_for_lstm, preprocess_video_for_lstm

class SportsRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🏅 Olympic Sports Recognition System")
        self.root.geometry("1100x750")
        
        self.colors = {
            'bg_main': '#F0F4F8',       
            'bg_panel': '#FFFFFF',      
            'text_dark': '#2D3748',     
            'text_light': '#718096',    
            'primary': '#3182CE',       
            'secondary': '#DD6B20',     
            'success': '#38A169',       
            'danger': '#E53E3E',        
            'border': '#E2E8F0'         
        }
        self.root.configure(bg=self.colors['bg_main'])
        
        self.load_models()
        
        self.classes = [
            'Basketball', 'Billiards', 'Bowling', 'BoxingPunchingBag', 
            'Diving', 'LongJump', 'SoccerPenalty', 'TableTennisShot', 
            'TennisSwing', 'VolleyballSpiking'
        ]
        
        self.cnn_img_size = self.get_cnn_input_size()
        self.lstm_img_size = self.get_lstm_input_size()
        self.lstm_seq_len = self.get_lstm_seq_len()
        
        self.current_file = None
        self.setup_ui()
    
    def safe_print(self, text):
        def _update():
            self.result_text.insert(tk.END, text)
            self.result_text.see(tk.END)
        self.root.after(0, _update)

    def load_models(self):
        print(">>> [DEBUG] Đang tải các mô hình AI...")
        try:
            self.cnn_model = tf.keras.models.load_model("cnn_model_improved.h5")
            print("✅ CNN model loaded")
        except Exception as e:
            self.cnn_model = None
            print(f"❌ LỖI TẢI CNN: {e}")
            
        try:
            self.cnn_lstm_model = tf.keras.models.load_model("cnn_lstm_optimized.h5")
            print("✅ CNN-LSTM model loaded")
        except Exception as e:
            self.cnn_lstm_model = None
            print(f"❌ LỖI TẢI CNN-LSTM: {e}")

    def get_cnn_input_size(self): return self.cnn_model.input_shape[1] if self.cnn_model else 224
    def get_lstm_input_size(self): return self.cnn_lstm_model.input_shape[2] if self.cnn_lstm_model else 64
    def get_lstm_seq_len(self): return self.cnn_lstm_model.input_shape[1] if self.cnn_lstm_model else 8

    def setup_ui(self):
        title_font = font.Font(family="Helvetica", size=24, weight="bold")
        subtitle_font = font.Font(family="Helvetica", size=12)
        bold_font = font.Font(family="Helvetica", size=11, weight="bold")
        normal_font = font.Font(family="Helvetica", size=10)

        title_frame = tk.Frame(self.root, bg=self.colors['bg_main'])
        title_frame.pack(pady=15)
        tk.Label(title_frame, text="🏅 OLYMPIC SPORTS RECOGNITION", font=title_font, fg=self.colors['text_dark'], bg=self.colors['bg_main']).pack()
        tk.Label(title_frame, text=f"CNN ({self.cnn_img_size}px)  |  CNN-LSTM ({self.lstm_seq_len} frames x {self.lstm_img_size}px)", font=subtitle_font, fg=self.colors['text_light'], bg=self.colors['bg_main']).pack()
        
        model_frame = tk.Frame(self.root, bg=self.colors['bg_panel'], relief=tk.FLAT, bd=0, highlightbackground=self.colors['border'], highlightthickness=1)
        model_frame.pack(pady=5, padx=20, fill=tk.X)
        tk.Label(model_frame, text="⚙️ CHỌN MODEL SO SÁNH:", font=bold_font, fg=self.colors['text_dark'], bg=self.colors['bg_panel']).pack(side=tk.LEFT, padx=15, pady=10)
        
        self.model_var = tk.StringVar(value="both")
        tk.Radiobutton(model_frame, text="CNN (Ảnh tĩnh)", variable=self.model_var, value="cnn", bg=self.colors['bg_panel'], fg=self.colors['primary'], font=bold_font, selectcolor=self.colors['bg_panel']).pack(side=tk.LEFT, padx=10)
        tk.Radiobutton(model_frame, text="CNN-LSTM (Video)", variable=self.model_var, value="lstm", bg=self.colors['bg_panel'], fg=self.colors['secondary'], font=bold_font, selectcolor=self.colors['bg_panel']).pack(side=tk.LEFT, padx=10)
        tk.Radiobutton(model_frame, text="So sánh cả 2", variable=self.model_var, value="both", bg=self.colors['bg_panel'], fg=self.colors['success'], font=bold_font, selectcolor=self.colors['bg_panel']).pack(side=tk.LEFT, padx=10)
        
        main_frame = tk.Frame(self.root, bg=self.colors['bg_main'])
        main_frame.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)
        
        left_panel = tk.Frame(main_frame, bg=self.colors['bg_panel'], highlightbackground=self.colors['border'], highlightthickness=1)
        left_panel.pack(side=tk.LEFT, padx=(0, 10), fill=tk.Y)
        
        tk.Label(left_panel, text="ĐẦU VÀO DỮ LIỆU", font=bold_font, fg=self.colors['text_dark'], bg=self.colors['bg_panel']).pack(pady=(20, 10))
        
        btn_style = {'font': bold_font, 'width': 18, 'height': 2, 'relief': tk.FLAT, 'cursor': 'hand2'}
        tk.Button(left_panel, text="📸 Chọn Ảnh", command=self.select_image, bg=self.colors['primary'], fg='white', **btn_style).pack(pady=10, padx=20)
        tk.Button(left_panel, text="🎬 Chọn Video", command=self.select_video, bg=self.colors['secondary'], fg='white', **btn_style).pack(pady=10, padx=20)
        
        self.file_label = tk.Label(left_panel, text="Chưa chọn file", font=normal_font, fg=self.colors['text_light'], bg=self.colors['bg_panel'], wraplength=200)
        self.file_label.pack(pady=5)
        
        self.predict_btn = tk.Button(left_panel, text="🔍 DỰ ĐOÁN", command=self.start_predict_thread, bg=self.colors['success'], fg='white', font=('Helvetica', 13, 'bold'), width=16, height=2, relief=tk.FLAT, state='disabled', cursor='hand2')
        self.predict_btn.pack(pady=(30, 20), padx=20)
        
        right_panel = tk.Frame(main_frame, bg=self.colors['bg_main'])
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        preview_frame = tk.Frame(right_panel, bg=self.colors['bg_main'])
        preview_frame.pack(fill=tk.X, pady=(0, 10))
        
        orig_frame = tk.Frame(preview_frame, bg=self.colors['bg_panel'], highlightbackground=self.colors['border'], highlightthickness=1)
        orig_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        tk.Label(orig_frame, text="ẢNH GỐC (Trước xử lý)", font=bold_font, fg=self.colors['text_light'], bg=self.colors['bg_panel']).pack(pady=5)
        self.original_label = tk.Label(orig_frame, bg=self.colors['bg_panel'])
        self.original_label.pack(pady=5, expand=True)
        
        enh_frame = tk.Frame(preview_frame, bg=self.colors['bg_panel'], highlightbackground=self.colors['border'], highlightthickness=1)
        enh_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        tk.Label(enh_frame, text="ẢNH ĐÃ LỌC (Sau xử lý)", font=bold_font, fg=self.colors['primary'], bg=self.colors['bg_panel']).pack(pady=5)
        self.enhanced_label = tk.Label(enh_frame, bg=self.colors['bg_panel'])
        self.enhanced_label.pack(pady=5, expand=True)
        
        result_frame = tk.Frame(right_panel, bg=self.colors['bg_panel'], highlightbackground=self.colors['border'], highlightthickness=1)
        result_frame.pack(fill=tk.BOTH, expand=True)
        
        header_frame = tk.Frame(result_frame, bg=self.colors['bg_panel'])
        header_frame.pack(fill=tk.X, padx=10, pady=5)
        tk.Label(header_frame, text="📊 KẾT QUẢ NHẬN DIỆN", font=bold_font, fg=self.colors['text_dark'], bg=self.colors['bg_panel']).pack(side=tk.LEFT)
        tk.Button(header_frame, text="🗑️ Xóa kết quả", command=self.clear_result, bg=self.colors['danger'], fg='white', relief=tk.FLAT, font=normal_font, cursor='hand2').pack(side=tk.RIGHT)
        
        self.result_text = tk.Text(result_frame, height=6, font=("Consolas", 11), bg='#F7FAFC', fg=self.colors['text_dark'], relief=tk.FLAT, padx=15, pady=10)
        self.result_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

    def clear_result(self):
        self.result_text.delete(1.0, tk.END)
    
    def select_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if file_path:
            self.current_file = file_path
            self.file_type = 'image'
            self.file_label.config(text=f"📸 {os.path.basename(file_path)}")
            self.predict_btn.config(state='normal')
            self.display_previews(file_path, is_video=False)
    
    def select_video(self):
        file_path = filedialog.askopenfilename(filetypes=[("Video files", "*.avi *.mp4 *.mov *.mkv")])
        if file_path:
            self.current_file = file_path
            self.file_type = 'video'
            self.file_label.config(text=f"🎬 {os.path.basename(file_path)}")
            self.predict_btn.config(state='normal')
            self.display_previews(file_path, is_video=True)
            
    def display_previews(self, file_path, is_video):
        if is_video:
            cap = cv2.VideoCapture(file_path)
            ret, frame = cap.read()
            cap.release()
            if not ret: return
        else:
            stream = open(file_path, "rb")
            bytes_arr = bytearray(stream.read())
            frame = cv2.imdecode(np.asarray(bytes_arr, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None: return

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Ảnh Gốc
        img_orig = Image.fromarray(img_rgb)
        img_orig.thumbnail((320, 320), Image.Resampling.LANCZOS)
        photo_orig = ImageTk.PhotoImage(img_orig)
        self.original_label.config(image=photo_orig)
        self.original_label.image = photo_orig
        
        # Ảnh Qua Xử Lý (GỌI HÀM TỪ FILE data_processing.py)
        img_enhanced_cv = enhance_image(img_rgb)
        img_enhanced = Image.fromarray(img_enhanced_cv)
        img_enhanced.thumbnail((320, 320), Image.Resampling.LANCZOS)
        photo_enh = ImageTk.PhotoImage(img_enhanced)
        self.enhanced_label.config(image=photo_enh)
        self.enhanced_label.image = photo_enh

    def predict_model(self, model, input_data):
        if model is None: return None, None, None
        start_time = time.time()
        predictions = model.predict(input_data, verbose=0)[0]
        inf_time = (time.time() - start_time) * 1000
        class_idx = np.argmax(predictions)
        return self.classes[class_idx], predictions[class_idx] * 100, inf_time

    def start_predict_thread(self):
        if not self.current_file: return
        self.predict_btn.config(state='disabled', text="ĐANG XỬ LÝ...")
        self.safe_print(f"[{time.strftime('%H:%M:%S')}] Đang xử lý: {os.path.basename(self.current_file)}...\n")
        threading.Thread(target=self._predict_task, daemon=True).start()

    def format_result(self, prefix, class_name, conf, inf_time):
        return f" ➔ {prefix:<10} : 🎯 {class_name:<18} | 📊 Tin cậy: {conf:>5.2f}% | ⏱️ {inf_time:>6.1f} ms\n"

    def _predict_task(self):
        try:
            model_choice = self.model_var.get()
            
            if self.file_type == 'image':
                if model_choice in ['cnn', 'both']:
                    # Gọi hàm từ file ngoài, truyền thêm size
                    input_data = preprocess_image_for_cnn(self.current_file, self.cnn_img_size)
                    if input_data is not None:
                        c_name, conf, time_inf = self.predict_model(self.cnn_model, input_data)
                        if c_name: self.safe_print(self.format_result("CNN", c_name, conf, time_inf))
                        else: self.safe_print(" ➔ CNN        : ❌ Lỗi tải Model\n")

                if model_choice in ['lstm', 'both']:
                    # Gọi hàm từ file ngoài, truyền thêm size và độ dài seq
                    input_data_lstm = preprocess_image_for_lstm(self.current_file, self.lstm_img_size, self.lstm_seq_len)
                    if input_data_lstm is not None:
                        c_name, conf, time_inf = self.predict_model(self.cnn_lstm_model, input_data_lstm)
                        if c_name: self.safe_print(self.format_result("CNN-LSTM", c_name, conf, time_inf))
                        else: self.safe_print(" ➔ CNN-LSTM   : ❌ Lỗi tải Model\n")
            
            else: 
                if model_choice in ['cnn', 'both']:
                    cap = cv2.VideoCapture(self.current_file)
                    ret, frame = cap.read()
                    cap.release()
                    if ret:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        frame = cv2.resize(frame, (self.cnn_img_size, self.cnn_img_size))
                        input_data = np.expand_dims(frame.astype(np.float32) / 255.0, axis=0)
                        
                        c_name, conf, time_inf = self.predict_model(self.cnn_model, input_data)
                        if c_name: self.safe_print(self.format_result("CNN (1 ảnh)", c_name, conf, time_inf))
                        else: self.safe_print(" ➔ CNN        : ❌ Lỗi tải Model\n")
                
                if model_choice in ['lstm', 'both']:
                    # Gọi hàm từ file ngoài
                    input_data = preprocess_video_for_lstm(self.current_file, self.lstm_img_size, self.lstm_seq_len)
                    if input_data is not None:
                        c_name, conf, time_inf = self.predict_model(self.cnn_lstm_model, input_data)
                        if c_name: self.safe_print(self.format_result("CNN-LSTM", c_name, conf, time_inf))
                        else: self.safe_print(" ➔ CNN-LSTM   : ❌ Lỗi tải Model\n")
                    else:
                        self.safe_print(" ➔ CNN-LSTM   : ❌ Video quá ngắn\n")
            
            self.safe_print("-" * 75 + "\n")
            
        except Exception as e:
            self.safe_print(f"\n❌ LỖI TRONG QUÁ TRÌNH XỬ LÝ: {str(e)}\n")
        finally:
            self.root.after(0, lambda: self.predict_btn.config(state='normal', text="🔍 DỰ ĐOÁN"))

if __name__ == "__main__":
    root = tk.Tk()
    app = SportsRecognitionApp(root)
    root.lift()
    root.attributes('-topmost', True)
    root.after(1000, lambda: root.attributes('-topmost', False))
    root.mainloop()