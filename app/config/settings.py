import os
from pydantic import BaseModel, Field
from typing import List, Tuple

class ROIConfig(BaseModel):
    # Normalized coordinates (0.0 to 1.0) of the trapezoid ROI for perspective transform
    # [left_bottom, left_top, right_top, right_bottom]
    src_points: List[Tuple[float, float]] = Field(
        default=[(0.15, 0.95), (0.43, 0.62), (0.57, 0.62), (0.85, 0.95)],
        description="Source trapezoid corners for Birds-Eye View perspective warp"
    )
    dst_points: List[Tuple[float, float]] = Field(
        default=[(0.20, 1.00), (0.20, 0.00), (0.80, 0.00), (0.80, 1.00)],
        description="Destination rectangle corners for Birds-Eye View perspective warp"
    )

class PreprocessingConfig(BaseModel):
    gaussian_blur_kernel: int = 5
    bilateral_d: int = 9
    bilateral_color: int = 75
    bilateral_space: int = 75
    
    # HSL Thresholds
    s_thresh: Tuple[int, int] = (100, 255)
    l_thresh: Tuple[int, int] = (120, 255)
    
    # Grayscale/Clahe Thresholds
    gray_thresh: Tuple[int, int] = (180, 255)
    
    # Sobel Thresholds
    sobel_kernel: int = 3
    sobel_x_thresh: Tuple[int, int] = (20, 150)
    sobel_y_thresh: Tuple[int, int] = (20, 150)
    mag_thresh: Tuple[int, int] = (30, 150)
    dir_thresh: Tuple[float, float] = (0.7, 1.3)  # Radians (~40 to 75 deg)

class SlidingWindowConfig(BaseModel):
    n_windows: int = 9
    margin: int = 100            # Width of the windows +/- margin
    min_pix: int = 50            # Minimum number of pixels found to recenter window
    recenter_thresh: int = 50    # Min pixels to adjust current window position

class AnalyticsConfig(BaseModel):
    # Conversions in x and y from pixels space to meters
    ym_per_pix: float = 30.0 / 720.0  # meters per pixel in y dimension (approx 30m visible range)
    xm_per_pix: float = 3.7 / 700.0   # meters per pixel in x dimension (approx 3.7m lane width)
    
    # Vehicle parameters
    car_speed_mps: float = 27.7       # Simulated vehicle speed (~100 km/h)
    lane_width_nominal: float = 3.7   # Nominal lane width in meters
    offset_warning_threshold: float = 0.6  # Departure warning threshold in meters

class PipelineConfig(BaseModel):
    mode: str = "classical"  # "classical" or "pytorch"
    roi: ROIConfig = ROIConfig()
    preprocessing: PreprocessingConfig = PreprocessingConfig()
    sliding_window: SlidingWindowConfig = SlidingWindowConfig()
    analytics: AnalyticsConfig = AnalyticsConfig()
    
    # Paths
    weights_path: str = "weights/lane_unet.pth"
    output_dir: str = "outputs"
    
    # Tracker parameters
    history_frames: int = 10  # Moving average smoothing size

# Instantiate default settings
settings = PipelineConfig()
