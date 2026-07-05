import cv2
import numpy as np
from app.config.settings import settings, SlidingWindowConfig
from app.utils.logger import logger

# Try to import torch, fallback gracefully if not available
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    # Define dummy classes so imports don't crash
    torch = None
    class nn:
        class Module: pass
    HAS_TORCH = False


class ClassicalLaneDetector:
    def __init__(self, config: SlidingWindowConfig = None):
        self.config = config or settings.sliding_window

    def find_lanes_sliding_window(self, binary_warped):
        """Finds lanes from scratch using histogram peaks and sliding windows."""
        # 1. Take a histogram of the bottom half of the image
        bottom_half = binary_warped[binary_warped.shape[0]//2:, :]
        histogram = np.sum(bottom_half, axis=0)
        
        # 2. Find the peak of the left and right halves of the histogram
        midpoint = int(histogram.shape[0] // 2)
        leftx_base = np.argmax(histogram[:midpoint])
        rightx_base = np.argmax(histogram[midpoint:]) + midpoint
        
        # Current positions to be updated for each window
        leftx_current = leftx_base
        rightx_current = rightx_base
        
        # Set height of windows - based on n_windows and image shape
        nwindows = self.config.n_windows
        window_height = int(binary_warped.shape[0] // nwindows)
        
        # Identify the x and y positions of all nonzero pixels in the image
        nonzero = binary_warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])
        
        # Create empty lists to receive left and right lane pixel indices
        left_lane_inds = []
        right_lane_inds = []
        
        margin = self.config.margin
        minpix = self.config.min_pix
        
        # Step through the windows one by one
        for window in range(nwindows):
            # Identify window boundaries in x and y (and right and left)
            win_y_low = binary_warped.shape[0] - (window + 1) * window_height
            win_y_high = binary_warped.shape[0] - window * window_height
            
            win_xleft_low = leftx_current - margin
            win_xleft_high = leftx_current + margin
            win_xright_low = rightx_current - margin
            win_xright_high = rightx_current + margin
            
            # Identify the nonzero pixels in x and y within the window
            good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                              (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
            good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) & 
                               (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]
            
            # Append these indices to the lists
            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)
            
            # If you found > minpix pixels, recenter next window on their mean position
            if len(good_left_inds) > minpix:
                leftx_current = int(np.mean(nonzerox[good_left_inds]))
            if len(good_right_inds) > minpix:
                rightx_current = int(np.mean(nonzerox[good_right_inds]))
                
        # Concatenate the arrays of indices (previously was a list of lists of pixels)
        try:
            left_lane_inds = np.concatenate(left_lane_inds)
            right_lane_inds = np.concatenate(right_lane_inds)
        except ValueError:
            # Avoid crash if no indices
            pass
            
        # Extract left and right line pixel positions
        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds] 
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]
        
        # Fit a second order polynomial to each
        left_fit, right_fit = None, None
        left_found = len(leftx) > self.config.min_pix
        right_found = len(rightx) > self.config.min_pix
        
        if left_found:
            left_fit = np.polyfit(lefty, leftx, 2)
        if right_found:
            right_fit = np.polyfit(righty, rightx, 2)
            
        return left_fit, right_fit, leftx, lefty, rightx, righty, left_found, right_found

    def find_lanes_prior(self, binary_warped, left_fit_prior, right_fit_prior):
        """Searches around prior lane fits for speed and temporal smoothing."""
        margin = self.config.margin
        
        # Identify nonzero pixels
        nonzero = binary_warped.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])
        
        # Search area based on prior polynomial fit
        left_lane_inds = ((nonzerox > (left_fit_prior[0]*(nonzeroy**2) + left_fit_prior[1]*nonzeroy + left_fit_prior[2] - margin)) & 
                          (nonzerox < (left_fit_prior[0]*(nonzeroy**2) + left_fit_prior[1]*nonzeroy + left_fit_prior[2] + margin)))
        
        right_lane_inds = ((nonzerox > (right_fit_prior[0]*(nonzeroy**2) + right_fit_prior[1]*nonzeroy + right_fit_prior[2] - margin)) & 
                           (nonzerox < (right_fit_prior[0]*(nonzeroy**2) + right_fit_prior[1]*nonzeroy + right_fit_prior[2] + margin)))
        
        # Extract left and right line pixel positions
        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds] 
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]
        
        left_fit, right_fit = None, None
        left_found = len(leftx) > self.config.min_pix
        right_found = len(rightx) > self.config.min_pix
        
        if left_found:
            left_fit = np.polyfit(lefty, leftx, 2)
        if right_found:
            right_fit = np.polyfit(righty, rightx, 2)
            
        return left_fit, right_fit, leftx, lefty, rightx, righty, left_found, right_found


# PyTorch Semantic Segmentation Model (U-Net style)
if HAS_TORCH:
    class DoubleConv(nn.Module):
        """(convolution => [BN] => ReLU) * 2"""
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.double_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )

        def forward(self, x):
            return self.double_conv(x)

    class DownBlock(nn.Module):
        """Downscaling with maxpool then double conv"""
        def __init__(self, in_channels, out_channels):
            super().__init__()
            self.maxpool_conv = nn.Sequential(
                nn.MaxPool2d(2),
                DoubleConv(in_channels, out_channels)
            )

        def forward(self, x):
            return self.maxpool_conv(x)

    class UpBlock(nn.Module):
        """Upscaling then double conv"""
        def __init__(self, in_channels, out_channels):
            super().__init__()
            # Use bilinear upsampling for simplicity and compatibility
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)

        def forward(self, x1, x2):
            x1 = self.up(x1)
            # Input is CHW
            diffY = x2.size()[2] - x1.size()[2]
            diffX = x2.size()[3] - x1.size()[3]
            
            x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                            diffY // 2, diffY - diffY // 2])
            x = torch.cat([x2, x1], dim=1)
            return self.conv(x)

    class LaneSegUNet(nn.Module):
        def __init__(self, n_channels=3, n_classes=1):
            super().__init__()
            self.n_channels = n_channels
            self.n_classes = n_classes
            
            self.inc = DoubleConv(n_channels, 16)
            self.down1 = DownBlock(16, 32)
            self.down2 = DownBlock(32, 64)
            self.down3 = DownBlock(64, 128)
            self.up1 = UpBlock(128 + 64, 64)
            self.up2 = UpBlock(64 + 32, 32)
            self.up3 = UpBlock(32 + 16, 16)
            self.outc = nn.Conv2d(16, n_classes, kernel_size=1)

        def forward(self, x):
            x1 = self.inc(x)
            x2 = self.down1(x1)
            x3 = self.down2(x2)
            x4 = self.down3(x3)
            x = self.up1(x4, x3)
            x = self.up2(x, x2)
            x = self.up3(x, x1)
            logits = self.outc(x)
            return torch.sigmoid(logits)
else:
    # Fallback class if PyTorch is not available
    class LaneSegUNet:
        def __init__(self, *args, **kwargs):
            logger.warning("PyTorch was not found. U-Net model will operate as a mock. Please install PyTorch.")
            
        def __call__(self, x):
            raise NotImplementedError("PyTorch U-Net is unavailable. Please install PyTorch.")


class PyTorchLaneSegmenter:
    def __init__(self, model_path=None):
        self.model_path = model_path or settings.weights_path
        self.device = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
        self.model = None
        self.is_loaded = False
        
        if HAS_TORCH:
            self._load_model()
            
    def _load_model(self):
        try:
            self.model = LaneSegUNet(n_channels=3, n_classes=1)
            import os
            if os.path.exists(self.model_path):
                self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
                logger.info(f"Successfully loaded PyTorch U-Net weights from {self.model_path}")
                self.is_loaded = True
            else:
                logger.warning(f"PyTorch model weights not found at {self.model_path}. Model will run untrained.")
                self.is_loaded = False
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            logger.error(f"Error initializing PyTorch U-Net: {e}")
            self.is_loaded = False

    def segment_image(self, bgr_img: np.ndarray) -> np.ndarray:
        """Runs the image through the PyTorch segmentation model and returns a binary mask."""
        if not HAS_TORCH or self.model is None:
            raise RuntimeError("PyTorch is not available or U-Net was not loaded properly.")
            
        # Resize to network dimension (e.g. 512x256 for fast CPU inference)
        input_w, input_h = 512, 256
        h_orig, w_orig = bgr_img.shape[:2]
        
        resized = cv2.resize(bgr_img, (input_w, input_h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize and convert to tensor
        tensor = torch.from_numpy(rgb.transpose((2, 0, 1))).float() / 255.0
        tensor = tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            mask_pred = self.model(tensor)
            mask_pred = mask_pred.squeeze(0).squeeze(0).cpu().numpy()
            
        # Threshold predicted mask
        binary_mask = (mask_pred > 0.5).astype(np.uint8) * 255
        
        # Resize back to original dimensions
        mask_orig = cv2.resize(binary_mask, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
        return mask_orig
