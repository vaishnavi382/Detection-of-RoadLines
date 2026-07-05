import cv2
import numpy as np
from app.config.settings import settings, PreprocessingConfig
from app.utils.logger import logger

class LaneFilters:
    def __init__(self, config: PreprocessingConfig = None):
        self.config = config or settings.preprocessing

    def normalize_brightness(self, img: np.ndarray) -> np.ndarray:
        """Applies CLAHE (Contrast Limited Adaptive Histogram Equalization) on L/V channel
        to normalize brightness and handle shadows.
        """
        hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
        h, l, s = cv2.split(hls)
        
        # Apply CLAHE to Lightness channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_norm = clahe.apply(l)
        
        hls_norm = cv2.merge((h, l_norm, s))
        return cv2.cvtColor(hls_norm, cv2.COLOR_HLS2BGR)

    def denoise(self, img: np.ndarray) -> np.ndarray:
        """Applies bilateral filtering to reduce noise while preserving sharp lane edges."""
        return cv2.bilateralFilter(
            img, 
            d=self.config.bilateral_d, 
            sigmaColor=self.config.bilateral_color, 
            sigmaSpace=self.config.bilateral_space
        )

    def color_threshold(self, img: np.ndarray) -> np.ndarray:
        """Thresholds image on specific HSL/HSV boundaries to isolate yellow and white lanes."""
        hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
        h, l, s = cv2.split(hls)
        
        # Yellow lane mask: Hue between 10-30, Saturation > 100, Lightness > 80
        # In OpenCV, Hue is 0-180
        yellow_mask = np.zeros_like(s)
        yellow_mask[((h >= 10) & (h <= 30)) & (s >= self.config.s_thresh[0]) & (l >= 50)] = 1
        
        # White lane mask: Lightness > l_thresh, Saturation can be low
        white_mask = np.zeros_like(s)
        white_mask[(l >= self.config.l_thresh[0]) & (s <= 120)] = 1
        
        # Combined color mask
        color_binary = np.zeros_like(s)
        color_binary[(yellow_mask == 1) | (white_mask == 1)] = 1
        return color_binary

    def gradient_threshold(self, img: np.ndarray) -> np.ndarray:
        """Thresholds image based on Sobel gradients in X direction, magnitude, and direction."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Sobel X (detects vertical-ish lines like lane boundaries)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=self.config.sobel_kernel)
        abs_sobel_x = np.absolute(sobel_x)
        scaled_sobel_x = np.uint8(255 * abs_sobel_x / np.max(abs_sobel_x))
        
        sxbinary = np.zeros_like(scaled_sobel_x)
        sxbinary[(scaled_sobel_x >= self.config.sobel_x_thresh[0]) & (scaled_sobel_x <= self.config.sobel_x_thresh[1])] = 1
        
        # Sobel Y (for gradient direction calculation)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=self.config.sobel_kernel)
        abs_sobel_y = np.absolute(sobel_y)
        
        # Gradient Magnitude
        gradmag = np.sqrt(sobel_x**2 + sobel_y**2)
        scale_factor = np.max(gradmag)
        if scale_factor > 0:
            scaled_gradmag = np.uint8(255 * gradmag / scale_factor)
        else:
            scaled_gradmag = np.zeros_like(gray)
            
        mag_binary = np.zeros_like(scaled_gradmag)
        mag_binary[(scaled_gradmag >= self.config.mag_thresh[0]) & (scaled_gradmag <= self.config.mag_thresh[1])] = 1
        
        # Gradient Direction
        # Avoid division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            abs_gradient_dir = np.arctan2(abs_sobel_y, abs_sobel_x)
            dir_binary = np.zeros_like(gray)
            dir_binary[(abs_gradient_dir >= self.config.dir_thresh[0]) & (abs_gradient_dir <= self.config.dir_thresh[1])] = 1
            
        # Combine Sobel thresholds
        sobel_combined = np.zeros_like(gray)
        sobel_combined[(sxbinary == 1) | ((mag_binary == 1) & (dir_binary == 1))] = 1
        return sobel_combined

    def apply(self, img: np.ndarray) -> np.ndarray:
        """Applies full preprocessing pipeline on frame and returns a combined binary image."""
        # 1. Normalize lighting
        normalized = self.normalize_brightness(img)
        
        # 2. Smooth noise
        denoised = self.denoise(normalized)
        
        # 3. Apply color and gradient thresholding
        color_bin = self.color_threshold(denoised)
        grad_bin = self.gradient_threshold(denoised)
        
        # 4. Combine: pixel is lane if it meets either color or gradient criteria
        combined_binary = np.zeros_like(color_bin)
        combined_binary[(color_bin == 1) | (grad_bin == 1)] = 255
        
        return combined_binary
