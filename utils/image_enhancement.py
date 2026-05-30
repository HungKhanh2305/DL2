import cv2
import numpy as np
from skimage import restoration, exposure, filters

class ImageEnhancer:
    """Cải thiện chất lượng ảnh trước khi đưa vào model"""
    
    @staticmethod
    def enhance_image(image):
        """
        Nâng cao chất lượng ảnh tự động
        """
        # Chuyển sang float để xử lý
        if image.dtype != np.float32:
            image = image.astype(np.float32) / 255.0
        
        # 1. Khử nhiễu (Denoise)
        denoised = cv2.fastNlMeansDenoisingColored(
            (image * 255).astype(np.uint8), 
            None, 
            h=10, 
            hColor=10
        )
        denoised = denoised.astype(np.float32) / 255.0
        
        # 2. Cân bằng sáng (Contrast Enhancement)
        lab = cv2.cvtColor(denoised, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l_enhanced = clahe.apply((l * 255).astype(np.uint8))
        l_enhanced = l_enhanced.astype(np.float32) / 255.0
        
        enhanced = cv2.merge([l_enhanced, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
        
        # 3. Làm sắc nét (Sharpening)
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        sharpened = cv2.filter2D(enhanced, -1, kernel)
        
        # 4. Tăng độ bão hòa màu
        hsv = cv2.cvtColor(sharpened, cv2.COLOR_RGB2HSV)
        hsv[:,:,1] = np.clip(hsv[:,:,1] * 1.2, 0, 1)  # Tăng saturation
        final = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
        # Chuyển về 0-255
        final = np.clip(final * 255, 0, 255).astype(np.uint8)
        
        return final
    
    @staticmethod
    def detect_image_quality(image):
        """
        Đánh giá chất lượng ảnh
        Returns: score (0-100), needs_enhancement (bool)
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # 1. Độ sắc nét (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness_score = min(100, laplacian_var / 100)
        
        # 2. Độ tương phản
        contrast = gray.std() / 128
        contrast_score = min(100, contrast * 100)
        
        # 3. Độ sáng
        brightness = gray.mean() / 255
        brightness_score = 100 - abs(0.5 - brightness) * 200
        
        # 4. Nhiễu
        noise = np.std(cv2.GaussianBlur(gray, (5,5), 0) - gray)
        noise_score = max(0, 100 - noise * 10)
        
        # Tổng hợp điểm
        total_score = (sharpness_score + contrast_score + brightness_score + noise_score) / 4
        needs_enhancement = total_score < 60
        
        return {
            'score': total_score,
            'needs_enhancement': needs_enhancement,
            'sharpness': sharpness_score,
            'contrast': contrast_score,
            'brightness': brightness_score,
            'noise': noise_score
        }
    
    @staticmethod
    def super_resolution(image, scale=2):
        """
        Tăng độ phân giải ảnh (EDSR đơn giản)
        """
        if scale == 2:
            # Sử dụng interpolation kết hợp với sharpening
            h, w = image.shape[:2]
            enlarged = cv2.resize(image, (w*scale, h*scale), interpolation=cv2.INTER_LANCZOS4)
            
            # Áp dụng unsharp mask để làm sắc nét
            gaussian = cv2.GaussianBlur(enlarged, (0,0), 3.0)
            sharpened = cv2.addWeighted(enlarged, 1.5, gaussian, -0.5, 0)
            
            return sharpened
        return image