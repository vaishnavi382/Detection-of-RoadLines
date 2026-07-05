import numpy as np
from app.config.settings import settings, AnalyticsConfig
from app.utils.logger import logger

class RoadAnalyticsEngine:
    def __init__(self, config: AnalyticsConfig = None):
        self.config = config or settings.analytics

    def calculate_curvature(self, left_fit, right_fit, height=720) -> float:
        """Calculates the radius of curvature in meters at the vehicle position (bottom of frame).
        Uses conversion factors to project pixel space into physical meters.
        Returns average radius in meters. Large values (>5000) indicate straight road.
        """
        ym = self.config.ym_per_pix
        xm = self.config.xm_per_pix
        y_eval = float(height - 1)
        
        r_left, r_right = None, None
        
        # Polynomial: x = A*y^2 + B*y + C
        # Converted: x_m = A_m * y_m^2 + B_m * y_m + C_m
        # Where A_m = A * xm / ym^2, B_m = B * xm / ym
        if left_fit is not None:
            al = left_fit[0] * xm / (ym ** 2)
            bl = left_fit[1] * xm / ym
            r_left = ((1 + (2 * al * y_eval * ym + bl) ** 2) ** 1.5) / abs(2 * al) if al != 0 else float('inf')
            
        if right_fit is not None:
            ar = right_fit[0] * xm / (ym ** 2)
            br = right_fit[1] * xm / ym
            r_right = ((1 + (2 * ar * y_eval * ym + br) ** 2) ** 1.5) / abs(2 * ar) if ar != 0 else float('inf')
            
        # Return average curvature radius
        if r_left is not None and r_right is not None:
            # Handle straight road cases
            if np.isinf(r_left) or np.isinf(r_right):
                return float('inf')
            return (r_left + r_right) / 2.0
        elif r_left is not None:
            return r_left
        elif r_right is not None:
            return r_right
        return float('inf')

    def calculate_offset(self, left_fit, right_fit, width=1280, height=720) -> float:
        """Estimates vehicle offset from the center of the lane in meters.
        Positive offset: Vehicle is shifted to the RIGHT of lane center.
        Negative offset: Vehicle is shifted to the LEFT of lane center.
        """
        xm = self.config.xm_per_pix
        y_eval = height - 1
        
        if left_fit is not None and right_fit is not None:
            # Find x intercept at bottom of frame for both lines
            left_x = left_fit[0] * (y_eval**2) + left_fit[1] * y_eval + left_fit[2]
            right_x = right_fit[0] * (y_eval**2) + right_fit[1] * y_eval + right_fit[2]
            
            lane_center = (left_x + right_x) / 2.0
            car_center = width / 2.0
            
            # Offset in pixels
            offset_pixels = car_center - lane_center
            # Offset in meters (positive = drift right, negative = drift left)
            offset_meters = offset_pixels * xm
            return offset_meters
        return 0.0

    def calculate_driving_direction(self, left_fit, right_fit, height=720) -> str:
        """Estimates the driving direction (heading direction) based on lane tangent slopes."""
        y_eval = height - 1
        slopes = []
        
        if left_fit is not None:
            slopes.append(2 * left_fit[0] * y_eval + left_fit[1])
        if right_fit is not None:
            slopes.append(2 * right_fit[0] * y_eval + right_fit[1])
            
        if not slopes:
            return "Forward"
            
        avg_slope = np.mean(slopes)
        
        # Slope represents dx/dy.
        # dx/dy > 0.05: road curves to the right / heading drifts left.
        # dx/dy < -0.05: road curves to the left / heading drifts right.
        if avg_slope > 0.08:
            return "Curving Right"
        elif avg_slope < -0.08:
            return "Curving Left"
        else:
            return "Forward"

    def estimate_safe_driving_score(self, offset: float, left_found: bool, right_found: bool, confidence: float, curvature: float) -> int:
        """Calculates a safety score between 0 and 100 based on lane drift, detection status, and road sharpness."""
        score = 100.0
        
        # 1. Lane Departure Penalty
        abs_offset = abs(offset)
        warn_thresh = self.config.offset_warning_threshold
        if abs_offset > warn_thresh:
            excess = abs_offset - warn_thresh
            # Up to -45 points for severe departure
            score -= min(45.0, 20.0 + excess * 50.0)
        elif abs_offset > 0.2:
            # Mild penalty for drifting off center
            score -= (abs_offset - 0.2) * 20.0
            
        # 2. Missing Lane Markings Penalty
        if not left_found:
            score -= 20.0
        if not right_found:
            score -= 20.0
            
        # 3. Confidence Penalty
        if confidence < 0.8:
            score -= (0.8 - confidence) * 35.0
            
        # 4. Dangerous Speed on Sharp Curves Penalty
        # If road has high curvature (radius < 300m) and speed is high, apply penalty
        if curvature < 300.0:
            curve_severity = (300.0 - curvature) / 300.0
            score -= curve_severity * 15.0
            
        return max(0, min(100, int(round(score))))

    def estimate_road_quality(self, left_fit, right_fit, confidence: float, height=720) -> tuple:
        """Estimates road surface/marking quality (0-100) and returns (score, rating).
        Determined by width variance, detection confidence, and curvature smoothness.
        """
        score = 100.0
        
        # Width variance check along road length
        if left_fit is not None and right_fit is not None:
            # Measure width at 5 points along the visible lane
            y_points = np.linspace(height // 2, height - 1, 5)
            widths = []
            for y in y_points:
                lx = left_fit[0]*y**2 + left_fit[1]*y + left_fit[2]
                rx = right_fit[0]*y**2 + right_fit[1]*y + right_fit[2]
                widths.append((rx - lx) * self.config.xm_per_pix)
                
            width_var = np.var(widths)
            # Ideal road has width_var = 0. Penalize deviations.
            score -= min(30.0, width_var * 150.0)
            
            # Penalize deviation from nominal lane width
            mean_width = np.mean(widths)
            width_dev = abs(mean_width - self.config.lane_width_nominal)
            score -= min(25.0, width_dev * 25.0)
        else:
            # Missing line drops road quality rating
            score -= 30.0
            
        # Detection confidence penalty
        score -= (1.0 - confidence) * 40.0
        
        score = max(0, min(100, int(round(score))))
        
        if score >= 85:
            rating = "Excellent"
        elif score >= 70:
            rating = "Good"
        elif score >= 50:
            rating = "Fair"
        else:
            rating = "Poor"
            
        return score, rating

    def get_departure_status(self, offset: float) -> str:
        """Determines if the vehicle is departing from the lane and in which direction."""
        warn_thresh = self.config.offset_warning_threshold
        if offset > warn_thresh:
            return "WARNING: Right Departure"
        elif offset < -warn_thresh:
            return "WARNING: Left Departure"
        elif abs(offset) > (warn_thresh * 0.6):
            return "Drifting"
        else:
            return "Normal"

    def process(self, left_fit, right_fit, left_found: bool, right_found: bool, 
                confidence: float, width=1280, height=720) -> dict:
        """Runs the entire road analytics pipeline on a single frame's detection results."""
        offset = self.calculate_offset(left_fit, right_fit, width, height)
        curvature = self.calculate_curvature(left_fit, right_fit, height)
        direction = self.calculate_driving_direction(left_fit, right_fit, height)
        
        safety_score = self.estimate_safe_driving_score(offset, left_found, right_found, confidence, curvature)
        rq_score, rq_rating = self.estimate_road_quality(left_fit, right_fit, confidence, height)
        dep_status = self.get_departure_status(offset)
        
        # Translate Offset to Layman Terms
        if abs(offset) <= 0.1:
            offset_layman = "Perfectly Centered"
        elif offset > 0.1:
            offset_layman = f"{offset:.2f} m Right of Center"
        else:
            offset_layman = f"{abs(offset):.2f} m Left of Center"
            
        # Translate Curvature to Layman Terms
        if curvature > 3000.0 or np.isinf(curvature):
            curvature_layman = "Straight Road"
        elif curvature >= 1500.0:
            curve_dir = "Right" if "Right" in direction else "Left" if "Left" in direction else "Forward"
            curvature_layman = f"Gentle Curve ({curve_dir})" if curve_dir != "Forward" else "Gentle Curve"
        elif curvature >= 600.0:
            curve_dir = "Right" if "Right" in direction else "Left" if "Left" in direction else "Forward"
            curvature_layman = f"Moderate Curve ({curve_dir})" if curve_dir != "Forward" else "Moderate Curve"
        else:
            curve_dir = "Right" if "Right" in direction else "Left" if "Left" in direction else "Forward"
            curvature_layman = f"SHARP Curve ({curve_dir})!" if curve_dir != "Forward" else "SHARP Curve!"
            
        # Translate Safety Status to Layman Terms
        if safety_score >= 85:
            safety_layman = "Driving Safe"
        elif safety_score >= 60:
            safety_layman = "Caution: Drifting"
        else:
            safety_layman = "Danger: Lane Departure!"
            
        # Estimate lane width at bottom of frame
        if left_fit is not None and right_fit is not None:
            y_bot = height - 1
            lx = left_fit[0]*y_bot**2 + left_fit[1]*y_bot + left_fit[2]
            rx = right_fit[0]*y_bot**2 + right_fit[1]*y_bot + right_fit[2]
            lane_width = (rx - lx) * self.config.xm_per_pix
        else:
            lane_width = self.config.lane_width_nominal
            
        return {
            "offset": offset,
            "offset_layman": offset_layman,
            "curvature": curvature,
            "curvature_layman": curvature_layman,
            "direction": direction,
            "safety_score": safety_score,
            "safety_layman": safety_layman,
            "road_quality_score": rq_score,
            "road_quality_rating": rq_rating,
            "departure_status": dep_status,
            "lane_width": lane_width,
            "confidence": confidence
        }
