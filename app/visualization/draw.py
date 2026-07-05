import cv2
import numpy as np
from app.utils.logger import logger

def draw_lane_overlay(img, left_fit, right_fit, perspective_transformer) -> np.ndarray:
    """Warps the detected lane boundaries back onto the original perspective
    and colors the lane space green (safe) or red (departure warning).
    """
    if left_fit is None or right_fit is None:
        return img.copy()
        
    h, w = img.shape[:2]
    
    # Create an image to draw the lines on
    warp_zero = np.zeros((h, w), dtype=np.uint8)
    color_warp = np.dstack((warp_zero, warp_zero, warp_zero))
    
    # Generate x and y values for plotting
    ploty = np.linspace(0, h-1, h)
    left_fitx = left_fit[0]*ploty**2 + left_fit[1]*ploty + left_fit[2]
    right_fitx = right_fit[0]*ploty**2 + right_fit[1]*ploty + right_fit[2]
    
    # Recast the x and y points into usable format for cv2.fillPoly()
    pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
    pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
    pts = np.hstack((pts_left, pts_right))
    
    # Check for lane departure warnings to color overlay
    # (We can pass departure warning down, or calculate offset locally)
    # For now, default is semi-transparent green
    y_bot = h - 1
    lx = left_fit[0]*y_bot**2 + left_fit[1]*y_bot + left_fit[2]
    rx = right_fit[0]*y_bot**2 + right_fit[1]*y_bot + right_fit[2]
    lane_center = (lx + rx) / 2.0
    car_center = w / 2.0
    xm = 3.7 / 700.0
    offset = (car_center - lane_center) * xm
    
    # If offset exceeds 0.6m, use RED for warning, otherwise GREEN
    if abs(offset) > 0.6:
        color = (0, 0, 200)       # Red (BGR)
        line_color = (0, 0, 255)
    elif abs(offset) > 0.4:
        color = (0, 120, 220)     # Orange (BGR)
        line_color = (0, 165, 255)
    else:
        color = (40, 200, 40)     # Green (BGR)
        line_color = (0, 255, 0)
        
    # Draw the lane onto the warped blank image
    cv2.fillPoly(color_warp, np.int_([pts]), color)
    
    # Draw boundary lines
    pts_left_line = np.int_(pts_left).reshape((-1, 1, 2))
    pts_right_line = np.int_(pts_right).reshape((-1, 1, 2))
    cv2.polylines(color_warp, [pts_left_line], isClosed=False, color=line_color, thickness=6)
    cv2.polylines(color_warp, [pts_right_line], isClosed=False, color=(255, 255, 255), thickness=6)
    
    # Warp back to original image space using Inverse Perspective Matrix
    newwarp = perspective_transformer.unwarp(color_warp)
    
    # Combine the result with the original image
    result = cv2.addWeighted(img, 1.0, newwarp, 0.4, 0)
    return result


def draw_telemetry_hud(img, analytics: dict, fps: float, inference_time: float) -> np.ndarray:
    """Renders a modern, tech-themed Head-Up Display (HUD) overlay on the image."""
    hud = img.copy()
    h, w = img.shape[:2]
    
    # 1. Semi-transparent black top status bar
    overlay = hud.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.75, hud, 0.25, 0, dst=hud)
    
    # Draw thin divider line under status bar
    cv2.line(hud, (0, 110), (w, 110), (60, 60, 70), 1)
    
    # 2. Text layout parameters
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    font_bold = cv2.FONT_HERSHEY_DUPLEX
    
    # Col 1: System Telemetry
    c1_x = 30
    cv2.putText(hud, "SYSTEM TELEMETRY", (c1_x, 25), font_bold, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(hud, f"FPS: {fps:.1f}", (c1_x, 50), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Inference Time: {inference_time*1000:.1f} ms", (c1_x, 75), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Conf Score: {analytics['confidence']*100:.0f}%", (c1_x, 95), font, font_scale, (0, 230, 230) if analytics['confidence'] > 0.7 else (0, 120, 255), 1, cv2.LINE_AA)
    
    # Col 2: Lane Metrics
    c2_x = 320
    curve_layman = analytics.get("curvature_layman", "Straight")
    offset_layman = analytics.get("offset_layman", "Centered")
    
    cv2.putText(hud, "LANE INTELLIGENCE", (c2_x, 25), font_bold, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Road Shape: {curve_layman}", (c2_x, 50), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Position: {offset_layman}", (c2_x, 75), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Lane Width: {analytics['lane_width']:.2f} m", (c2_x, 95), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    
    # Col 3: Driving Safety
    c3_x = 640
    safety_score = analytics["safety_score"]
    safety_layman = analytics.get("safety_layman", "Driving Safe")
    # Curate colors for safety score
    score_color = (0, 255, 0) if safety_score >= 85 else ((0, 165, 255) if safety_score >= 60 else (0, 0, 255))
    
    cv2.putText(hud, "PERCEPTION ENGINE", (c3_x, 25), font_bold, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Status: {safety_layman} ({safety_score} pts)", (c3_x, 50), font, font_scale, score_color, 1, cv2.LINE_AA)
    cv2.putText(hud, f"Road Surface: {analytics['road_quality_rating']} ({analytics['road_quality_score']}%)", (c3_x, 75), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(hud, f"Direction: {analytics['direction']}", (c3_x, 95), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    # 3. Large Alert Overlay for Lane Departure Warning
    status = analytics["departure_status"]
    if "WARNING" in status:
        # Flash alarm box in bottom center
        alert_w, alert_h = 420, 50
        ax = (w - alert_w) // 2
        ay = h - alert_h - 30
        
        overlay = hud.copy()
        cv2.rectangle(overlay, (ax, ay), (ax + alert_w, ay + alert_h), (0, 0, 200), -1)
        cv2.addWeighted(overlay, 0.8, hud, 0.2, 0, dst=hud)
        cv2.rectangle(hud, (ax, ay), (ax + alert_w, ay + alert_h), (0, 0, 255), 2, cv2.LINE_AA)
        
        cv2.putText(hud, status, (ax + 25, ay + 32), font_bold, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
    return hud


def create_split_screen(img, warped_binary, perspective_transformer) -> np.ndarray:
    """Creates a split screen showing:
    - Left: Main Camera View with HUD and Lane Overlay
    - Right Top: Warp Perspective (Birds-Eye View)
    - Right Bottom: Thresholded Binary View
    This is extremely useful for debugging and looks very high-tech.
    """
    h, w = img.shape[:2]
    
    # Calculate widths to sum to exactly w
    main_w = w * 2 // 3
    right_w = w - main_w
    
    # 1. Main display is left half
    main_res = cv2.resize(img, (main_w, h))
    
    # 2. Top right: warped perspective
    warped_rgb = perspective_transformer.warp(img)
    warped_res = cv2.resize(warped_rgb, (right_w, h // 2))
    # Draw text label
    cv2.putText(warped_res, "BIRDS-EYE VIEW", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    
    # 3. Bottom right: threshold binary
    binary_3ch = np.dstack((warped_binary, warped_binary, warped_binary))
    binary_res = cv2.resize(binary_3ch, (right_w, h // 2))
    cv2.putText(binary_res, "BINARY THRESHOLDED", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    
    # Stack right column vertically
    right_col = np.vstack((warped_res, binary_res))
    
    # Concat left and right sections side-by-side
    split_screen = np.hstack((main_res, right_col))
    
    return split_screen
