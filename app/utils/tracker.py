import numpy as np
from collections import deque
from app.utils.logger import logger

class LaneLineTracker:
    def __init__(self, buffer_size=10):
        self.buffer_size = buffer_size
        # Deque to store polynomial coefficients [A, B, C] for x = A*y^2 + B*y + C
        self.history = deque(maxlen=buffer_size)
        self.detected = False
        self.confidence = 1.0
        
        # Pixel coordinates of the lane line for visualization
        self.all_x = None
        self.all_y = None
        
        # Current best-fit coefficients
        self.best_fit = None
        
    def add_fit(self, fit, all_x=None, all_y=None, search_success=True):
        """Adds a new polynomial fit. If successful, updates the moving average.
        Otherwise, decays confidence and uses the previous historical average.
        """
        if search_success and fit is not None and len(fit) == 3:
            self.history.append(fit)
            self.best_fit = np.mean(self.history, axis=0)
            self.detected = True
            self.confidence = min(1.0, self.confidence + 0.15)
            self.all_x = all_x
            self.all_y = all_y
        else:
            self.detected = False
            self.confidence = max(0.0, self.confidence - 0.1)
            
            # If we have history, use the historical average but decay confidence
            if len(self.history) > 0:
                self.best_fit = np.mean(self.history, axis=0)
            else:
                self.best_fit = None
                
        return self.best_fit

    def reset(self):
        """Resets the tracking history."""
        self.history.clear()
        self.detected = False
        self.confidence = 0.0
        self.best_fit = None
        self.all_x = None
        self.all_y = None


class LaneTracker:
    def __init__(self, buffer_size=10):
        self.left_line = LaneLineTracker(buffer_size)
        self.right_line = LaneLineTracker(buffer_size)
        
        # Lane status variables
        self.lane_width_history = deque(maxlen=buffer_size)
        self.frame_count = 0
        
    def track(self, left_fit, right_fit, left_x=None, left_y=None, right_x=None, right_y=None,
              left_found=True, right_found=True, height=720, xm_per_pix=3.7/700):
        """Processes left and right line fits, checks their consistency, and updates trackers."""
        self.frame_count += 1
        
        # Sanity Checks: Are the lines parallel? Is the lane width reasonable?
        is_consistent = True
        
        if left_found and right_found and left_fit is not None and right_fit is not None:
            # 1. Check if the lines are roughly parallel by comparing the tangent slope at top, middle, and bottom
            y_evals = [0, height // 2, height - 1]
            slope_diffs = []
            for y in y_evals:
                # Tangent slope: dx/dy = 2Ay + B
                left_slope = 2 * left_fit[0] * y + left_fit[1]
                right_slope = 2 * right_fit[0] * y + right_fit[1]
                slope_diffs.append(abs(left_slope - right_slope))
                
            # If the slopes diverge drastically, flag as inconsistent
            if np.mean(slope_diffs) > 0.5:
                is_consistent = False
                logger.debug(f"Frame {self.frame_count}: Slopes inconsistent (mean diff: {np.mean(slope_diffs):.3f})")
                
            # 2. Check lane width at the bottom (y = height - 1)
            y_bot = height - 1
            left_x_bot = left_fit[0] * (y_bot**2) + left_fit[1] * y_bot + left_fit[2]
            right_x_bot = right_fit[0] * (y_bot**2) + right_fit[1] * y_bot + right_fit[2]
            lane_width_m = (right_x_bot - left_x_bot) * xm_per_pix
            
            # Normal lane width is 3.7m, reject if width is under 2.5m or over 5.0m
            if lane_width_m < 2.5 or lane_width_m > 5.0:
                is_consistent = False
                logger.debug(f"Frame {self.frame_count}: Lane width outlier ({lane_width_m:.2f}m)")
            else:
                self.lane_width_history.append(lane_width_m)
        else:
            is_consistent = False
            
        # Update line trackers based on sanity checks
        if is_consistent:
            left_best = self.left_line.add_fit(left_fit, left_x, left_y, search_success=True)
            right_best = self.right_line.add_fit(right_fit, right_x, right_y, search_success=True)
        else:
            # If sanity check fails or detection was lost, run fallback track updating
            # (which decays confidence but keeps utilizing historic data if available)
            left_best = self.left_line.add_fit(left_fit, left_x, left_y, search_success=False)
            right_best = self.right_line.add_fit(right_fit, right_x, right_y, search_success=False)
            
        # Overall confidence is the minimum of the two lines' confidence
        combined_confidence = min(self.left_line.confidence, self.right_line.confidence)
        
        return left_best, right_best, combined_confidence

    def get_lane_width(self, height=720, xm_per_pix=3.7/700):
        """Returns the current lane width estimation."""
        if self.left_line.best_fit is not None and self.right_line.best_fit is not None:
            y_bot = height - 1
            l_fit = self.left_line.best_fit
            r_fit = self.right_line.best_fit
            l_x = l_fit[0]*y_bot**2 + l_fit[1]*y_bot + l_fit[2]
            r_x = r_fit[0]*y_bot**2 + r_fit[1]*y_bot + r_fit[2]
            return (r_x - l_x) * xm_per_pix
        elif len(self.lane_width_history) > 0:
            return np.mean(self.lane_width_history)
        return 3.7  # Default fallback nominal width
        
    def reset(self):
        self.left_line.reset()
        self.right_line.reset()
        self.lane_width_history.clear()
        self.frame_count = 0
