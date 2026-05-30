import cv2
import numpy as np
import tensorflow as tf
import gradio as gr
from PIL import Image
import matplotlib.pyplot as plt
from utils.image_enhancement import ImageEnhancer
from utils.video_processor import VideoProcessor

# Load models
CNN_LSTM_MODEL = tf.keras.models.load_model("cnn_lstm_optimized.h5")
CNN_MODEL = tf.keras.models.load_model("cnn_model.h5")

# Classes (Đã cập nhật đầy đủ theo thư mục dataset của bạn)
# LƯU Ý: Nếu lúc train AI bạn xếp tên các thư mục theo thứ tự ABC thì mảng này đã chuẩn.
# Nếu model dự đoán sai môn, bạn cần đảo lại vị trí các tên môn học trong mảng này cho khớp lúc train.
CLASSES = ['Basketball', 'Billiards', 'Bowling', 'BoxingPunchingBag', 'Diving', 'LongJump', 'SoccerPenalty', 'TableTennisShot', 'TennisSwing', 'VolleyballSpiking']

# Khởi tạo processors (Đã sửa lại thông số cho khớp với CNN-LSTM và CNN)
enhancer = ImageEnhancer()
video_processor = VideoProcessor(target_frames=8, img_size=64)

def predict_image(image, enhance_quality=True):
    """
    Dự đoán từ ảnh tĩnh
    """
    try:
        # Chuyển đổi image
        if isinstance(image, np.ndarray):
            img = image
        else:
            img = np.array(image)
        
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        
        # Kiểm tra chất lượng
        quality = enhancer.detect_image_quality(img)
        
        # Cải thiện chất lượng nếu cần
        original_img = img.copy()
        if enhance_quality and quality['needs_enhancement']:
            img = enhancer.enhance_image(img)
            # SỬA: Đổi 128 thành 224 cho đúng input size của CNN
            img = cv2.resize(img, (224, 224))
        
        # Chuẩn bị input cho CNN model
        # SỬA: Đổi 128 thành 224
        img_resized = cv2.resize(img, (224, 224))
        img_normalized = img_resized.astype(np.float32) / 255.0
        input_data = np.expand_dims(img_normalized, axis=0)
        
        # Dự đoán với CNN
        predictions = CNN_MODEL.predict(input_data, verbose=0)[0]
        predicted_class = CLASSES[np.argmax(predictions)]
        confidence = np.max(predictions) * 100
        
        # Chuẩn bị ảnh hiển thị
        display_img = cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR)
        
        # Tạo visualization
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        
        # Ảnh gốc vs ảnh đã xử lý
        axes[0].imshow(original_img)
        axes[0].set_title(f'Original Image\nQuality: {quality["score"]:.1f}%')
        axes[0].axis('off')
        
        if enhance_quality and quality['needs_enhancement']:
            axes[1].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[1].set_title('Enhanced Image')
        else:
            axes[1].imshow(original_img)
            axes[1].set_title('Final Image')
        axes[1].axis('off')
        
        plt.tight_layout()
        
        # Tạo kết quả text
        result_text = f"""
        🏆 **Kết quả dự đoán: {predicted_class}**
        📊 **Độ tin cậy: {confidence:.2f}%**
        
        📈 **Chất lượng ảnh:**
        • Độ sắc nét: {quality['sharpness']:.1f}%
        • Độ tương phản: {quality['contrast']:.1f}%
        • Độ sáng: {quality['brightness']:.1f}%
        • Nhiễu: {quality['noise']:.1f}%
        
        {'✨ Đã áp dụng nâng cao chất lượng' if quality['needs_enhancement'] and enhance_quality else '✓ Ảnh đủ chất lượng'}
        """
        
        return result_text, fig
        
    except Exception as e:
        print("Lỗi dự đoán ảnh:", str(e))
        return f"❌ Đã xảy ra lỗi: {str(e)}", None

def predict_video(video_path, enhance_quality=True):
    """
    Dự đoán từ video
    """
    try:
        # Xử lý video
        frames, avg_quality = video_processor.process_video(video_path, enhance=enhance_quality)
        
        if len(frames) < 8:
            return "❌ Video quá ngắn hoặc không đọc đủ 8 frames!", None
        
        # Chuẩn bị input cho CNN-LSTM
        input_data = np.expand_dims(frames, axis=0)
        print(">>> Debug - Shape dữ liệu đưa vào AI:", input_data.shape)
        
        # Dự đoán
        predictions = CNN_LSTM_MODEL.predict(input_data, verbose=0)[0]
        predicted_class = CLASSES[np.argmax(predictions)]
        confidence = np.max(predictions) * 100
        
        # Hiển thị một vài frames mẫu
        num_display = min(8, len(frames))
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        axes = axes.flatten()
        
        for i in range(num_display):
            axes[i].imshow(frames[i])
            axes[i].axis('off')
            axes[i].set_title(f'Frame {i+1}')
        
        for i in range(num_display, 8):
            axes[i].axis('off')
        
        plt.suptitle(f'Video Analysis - Quality: {avg_quality:.1f}%', fontsize=12)
        plt.tight_layout()
        
        result_text = f"""
        🎬 **Video Analysis Result:**
        🏆 **Predicted Sport: {predicted_class}**
        📊 **Confidence: {confidence:.2f}%**
        
        📈 **Average Video Quality: {avg_quality:.1f}%**
        {'✨ Enhancement applied' if enhance_quality else '✓ No enhancement needed'}
        """
        
        return result_text, fig
        
    except Exception as e:
        print("Lỗi dự đoán video:", str(e))
        return f"❌ Đã xảy ra lỗi: {str(e)}", None

# Xây dựng Gradio Interface
def create_app():
    with gr.Blocks(title="Olympic Sports Recognition", theme=gr.themes.Soft()) as app:
        gr.Markdown("""
        # 🏅 Olympic Sports Recognition System
        ### Nhận diện môn thể thao Olympic từ Ảnh hoặc Video
        
        **Hướng dẫn:**
        1. Upload ảnh hoặc video
        2. Chọn có muốn nâng cao chất lượng không
        3. Xem kết quả dự đoán
        """)
        
        with gr.Tabs():
            with gr.TabItem("📸 Image Classification"):
                with gr.Row():
                    with gr.Column():
                        image_input = gr.Image(label="Upload Image", type="numpy")
                        enhance_image = gr.Checkbox(label="Nâng cao chất lượng ảnh", value=True)
                        image_btn = gr.Button("🔍 Predict", variant="primary")
                    
                    with gr.Column():
                        image_output = gr.Markdown(label="Results")
                        image_plot = gr.Plot(label="Visualization")
                
                image_btn.click(
                    fn=predict_image,
                    inputs=[image_input, enhance_image],
                    outputs=[image_output, image_plot]
                )
            
            with gr.TabItem("🎬 Video Classification"):
                with gr.Row():
                    with gr.Column():
                        video_input = gr.Video(label="Upload Video")
                        enhance_video = gr.Checkbox(label="Nâng cao chất lượng video", value=True)
                        video_btn = gr.Button("🔍 Predict", variant="primary")
                    
                    with gr.Column():
                        video_output = gr.Markdown(label="Results")
                        video_plot = gr.Plot(label="Sample Frames")
                
                video_btn.click(
                    fn=predict_video,
                    inputs=[video_input, enhance_video],
                    outputs=[video_output, video_plot]
                )
            
            with gr.TabItem("ℹ️ About"):
                gr.Markdown("""
                ### 📌 Thông tin hệ thống
                
                **Mô hình sử dụng:**
                - **CNN model**: Cho ảnh tĩnh (Accuracy: ~85%)
                - **CNN-LSTM model**: Cho video (Accuracy: ~93%)
                
                **Công nghệ nâng cao chất lượng:**
                - Khử nhiễu (Denoising)
                - Cân bằng sáng (CLAHE)
                - Làm sắc nét (Sharpening)
                - Tăng độ bão hòa màu
                
                **Các môn thể thao nhận diện được:**
                """ + ", ".join(CLASSES))
        
    return app

if __name__ == "__main__":
    app = create_app()
    app.launch(share=True, server_port=7860)