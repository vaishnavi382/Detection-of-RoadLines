import cv2
import numpy as np
import time
from app.config.settings import settings, PipelineConfig
from app.preprocessing.filters import LaneFilters
from app.preprocessing.perspective import PerspectiveTransformer
from app.models.lane_seg_model import ClassicalLaneDetector, PyTorchLaneSegmenter, HAS_TORCH
from app.utils.tracker import LaneTracker
from app.analytics.engine import RoadAnalyticsEngine
from app.visualization.draw import draw_lane_overlay, draw_telemetry_hud, create_split_screen
from app.utils.logger import logger

class LaneIntelligencePipeline:
    def __init__(self, config: PipelineConfig = None):
        self.config = config or settings
        
        # Initialize modules
        self.filters = LaneFilters(self.config.preprocessing)
        self.perspective = PerspectiveTransformer(self.config.roi)
        self.classical_detector = ClassicalLaneDetector(self.config.sliding_window)
        
        # PyTorch AI model initialization
        self.pytorch_segmenter = None
        if HAS_TORCH:
            self.pytorch_segmenter = PyTorchLaneSegmenter(self.config.weights_path)
            
        self.tracker = LaneTracker(self.config.history_frames)
        self.analytics_engine = RoadAnalyticsEngine(self.config.analytics)
        
        # Pipeline State
        self.mode = self.config.mode  # "classical" or "pytorch"
        self.prev_time = None
        self.fps = 30.0

    def set_mode(self, mode: str):
        """Sets active detection mode: 'classical' or 'pytorch'."""
        if mode == "pytorch" and (not HAS_TORCH or self.pytorch_segmenter is None or not self.pytorch_segmenter.is_loaded):
            logger.warning("Requested PyTorch mode, but PyTorch U-Net weights or imports are not loaded. Falling back to classical.")
            self.mode = "classical"
        else:
            self.mode = mode
            logger.info(f"Pipeline mode changed to {self.mode}")

    def reset(self):
        """Resets the pipeline tracking history."""
        self.tracker.reset()
        self.prev_time = None
        logger.info("Pipeline tracking state reset.")

    def process_frame(self, frame: np.ndarray, split_view: bool = False) -> tuple:
        """Processes a single BGR video frame and returns (processed_frame, analytics_data)."""
        start_time = time.time()
        h, w = frame.shape[:2]
        
        # 1. Pipeline Mode: Classical vs PyTorch Segmentation
        inference_start = time.time()
        binary_warped = None
        
        if self.mode == "pytorch" and HAS_TORCH and self.pytorch_segmenter is not None:
            try:
                # Segment lanes in camera perspective
                seg_mask = self.pytorch_segmenter.segment_image(frame)
                # Warp the segmentation mask to top-down view
                binary_warped = self.perspective.warp(seg_mask)
            except Exception as e:
                logger.error(f"PyTorch segmentation failed: {e}. Falling back to classical CV.")
                self.mode = "classical"
                
        # Fallback / Default: Classical Preprocessing
        if binary_warped is None:
            # Full classical filter pipeline (Brightness Norm, Denoise, Color, Sobel)
            binary_filtered = self.filters.apply(frame)
            # Warp binary to bird's-eye view
            binary_warped = self.perspective.warp(binary_filtered)
            
        inference_time = time.time() - inference_start
        
        # 2. Lane Curve Fitting & Tracking
        left_fit_prior = self.tracker.left_line.best_fit
        right_fit_prior = self.tracker.right_line.best_fit
        
        # If we have tracked lines in previous frames, do target search (faster & smoother)
        if left_fit_prior is not None and right_fit_prior is not None:
            left_fit, right_fit, leftx, lefty, rightx, righty, l_found, r_found = \
                self.classical_detector.find_lanes_prior(binary_warped, left_fit_prior, right_fit_prior)
        else:
            # Otherwise, run blind histogram search
            left_fit, right_fit, leftx, lefty, rightx, righty, l_found, r_found = \
                self.classical_detector.find_lanes_sliding_window(binary_warped)
                
        # 3. Apply smoothing & Temporal consistency checks
        left_best, right_best, confidence = self.tracker.track(
            left_fit, right_fit, leftx, lefty, rightx, righty,
            l_found, r_found, height=h, xm_per_pix=self.config.analytics.xm_per_pix
        )
        
        # 4. Compute Road Analytics
        analytics = self.analytics_engine.process(
            left_best, right_best, 
            self.tracker.left_line.detected, 
            self.tracker.right_line.detected, 
            confidence, width=w, height=h
        )
        
        # Add performance metrics
        elapsed = time.time() - start_time
        
        # Calculate FPS based on moving average
        current_time = time.time()
        if self.prev_time is not None:
            fps_instant = 1.0 / (current_time - self.prev_time)
            self.fps = 0.9 * self.fps + 0.1 * fps_instant
        self.prev_time = current_time
        
        # 5. Overlay and Visualization
        # Draw translucent lane area
        annotated = draw_lane_overlay(frame, left_best, right_best, self.perspective)
        
        # Add head-up display (HUD) overlay
        annotated_hud = draw_telemetry_hud(annotated, analytics, self.fps, inference_time)
        
        # Composite dashboard view if split screen requested
        if split_view:
            # Resize original frame for layout consistency
            output_frame = create_split_screen(annotated_hud, binary_warped, self.perspective)
        else:
            output_frame = annotated_hud
            
        # Compile stats to return
        analytics["fps"] = self.fps
        analytics["inference_time"] = inference_time
        analytics["processing_time"] = elapsed
        analytics["left_detected"] = self.tracker.left_line.detected
        analytics["right_detected"] = self.tracker.right_line.detected
        
        return output_frame, analytics
