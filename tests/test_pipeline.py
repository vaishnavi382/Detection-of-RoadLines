import os
import cv2
import numpy as np
import pytest
from app.config.settings import settings
from app.preprocessing.filters import LaneFilters
from app.preprocessing.perspective import PerspectiveTransformer
from app.analytics.engine import RoadAnalyticsEngine
from app.utils.tracker import LaneLineTracker, LaneTracker
from app.services.pipeline import LaneIntelligencePipeline

@pytest.fixture
def dummy_frame():
    """Returns a dummy road-like test frame (1280x720x3)."""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Draw simple lines to represent lanes
    cv2.line(img, (200, 720), (550, 450), (255, 255, 255), 10) # Left line
    cv2.line(img, (1080, 720), (730, 450), (255, 255, 255), 10) # Right line
    return img

def test_filters(dummy_frame):
    filters = LaneFilters()
    binary = filters.apply(dummy_frame)
    
    assert binary.shape == (720, 1280)
    assert np.max(binary) == 255
    assert np.min(binary) == 0

def test_perspective(dummy_frame):
    transformer = PerspectiveTransformer(img_size=(1280, 720))
    warped = transformer.warp(dummy_frame)
    unwarped = transformer.unwarp(warped)
    
    assert warped.shape == (720, 1280, 3)
    assert unwarped.shape == (720, 1280, 3)
    
    # Test drawing ROI helper
    roi_drawn = transformer.draw_roi(dummy_frame)
    assert roi_drawn.shape == (720, 1280, 3)

def test_analytics_math():
    engine = RoadAnalyticsEngine()
    
    # Straight lines: x = 0*y^2 + 0*y + C
    # Left line at x = 300, Right line at x = 980. Midpoint = 640 (perfect center). Offset should be 0.
    left_fit = [0.0, 0.0, 300.0]
    right_fit = [0.0, 0.0, 980.0]
    
    offset = engine.calculate_offset(left_fit, right_fit, width=1280, height=720)
    curvature = engine.calculate_curvature(left_fit, right_fit, height=720)
    
    assert abs(offset) < 1e-5
    assert np.isinf(curvature) or curvature > 10000.0  # infinite curvature radius for straight lines
    
    # Shifting vehicle to the right: lane center is further left, so offset is positive
    # If lane shifts left (e.g. left line at 250, right line at 930. Midpoint = 590)
    left_fit_shift = [0.0, 0.0, 250.0]
    right_fit_shift = [0.0, 0.0, 930.0]
    offset_shift = engine.calculate_offset(left_fit_shift, right_fit_shift, width=1280, height=720)
    
    assert offset_shift > 0.1  # positive offset in meters (shifting right)

def test_tracker_decay():
    tracker = LaneLineTracker(buffer_size=5)
    
    # Test initial state
    assert not tracker.detected
    assert tracker.confidence == 1.0  # initialized to 1.0 or defaults
    
    # Add a successful detection
    fit = [0.0001, -0.1, 350.0]
    tracker.add_fit(fit, search_success=True)
    assert tracker.detected
    assert tracker.confidence == 1.0
    
    # Miss next detection, check confidence decay
    tracker.add_fit(None, search_success=False)
    assert not tracker.detected
    assert tracker.confidence < 1.0
    assert tracker.best_fit is not None  # should keep last known fit in history
    
    # Reset
    tracker.reset()
    assert tracker.best_fit is None
    assert tracker.confidence == 0.0

def test_end_to_end_pipeline(dummy_frame):
    pipeline = LaneIntelligencePipeline()
    # Ensure starting in classical mode
    pipeline.set_mode("classical")
    
    processed, stats = pipeline.process_frame(dummy_frame, split_view=False)
    
    assert processed.shape == (720, 1280, 3)
    assert "offset" in stats
    assert "curvature" in stats
    assert "safety_score" in stats
    assert "fps" in stats
    
    # Check split view layout dimensions
    processed_split, stats_split = pipeline.process_frame(dummy_frame, split_view=True)
    # Main (w*2/3 = 853) + Right (w/3 = 427) = 1280
    assert processed_split.shape == (720, 1280, 3)
