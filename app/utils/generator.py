import cv2
import numpy as np
import random
import math
from app.utils.logger import logger

class RoadGenerator:
    def __init__(self, width=1280, height=720):
        self.width = width
        self.height = height
        
        # Camera parameters
        self.camera_height = 1.8  # meters above road
        self.focal_length = 800.0  # pixels
        self.camera_offset_x = 0.0  # simulated car position offset from center (meters)
        self.camera_yaw = 0.0  # radians
        
        # Road parameters
        self.lane_width = 3.7  # meters
        
    def project_3d_to_2d(self, x, y, z):
        """Projects a 3D point (x, y, z) on/above the road to 2D screen coordinates (u, v).
        Z is distance forward (meters).
        X is lateral distance (meters).
        Y is height above road (meters).
        """
        if z <= 0.1:
            return None
            
        # Apply camera yaw (rotation)
        # x_rot = x * cos(yaw) - z * sin(yaw)
        # z_rot = x * sin(yaw) + z * cos(yaw)
        x_rot = (x - self.camera_offset_x) * math.cos(self.camera_yaw) - z * math.sin(self.camera_yaw)
        z_rot = (x - self.camera_offset_x) * math.sin(self.camera_yaw) + z * math.cos(self.camera_yaw)
        
        if z_rot <= 0.1:
            return None
            
        # Screen projection
        u = int((x_rot * self.focal_length) / z_rot + self.width / 2)
        v = int(((self.camera_height - y) * self.focal_length) / z_rot + self.height / 2)
        return (u, v)

    def generate_frame(self, frame_idx, curvature=0.0, lane_change_offset=0.0, weather="clear", time_of_day="day"):
        """Generates a synthetic road frame with lane lines and environmental effects.
        
        Parameters:
        - frame_idx: current frame number (used for animation)
        - curvature: controls the road curve (negative for left, positive for right)
        - lane_change_offset: offsets the vehicle's position to simulate lane drift
        - weather: "clear", "rain", "fog"
        - time_of_day: "day", "night"
        """
        # Update camera state
        self.camera_offset_x = lane_change_offset
        # Add micro-shake to camera
        self.camera_offset_x += 0.03 * math.sin(frame_idx * 0.2)
        self.camera_yaw = 0.005 * math.cos(frame_idx * 0.15)
        
        # 1. Base Image - sky and road background
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Draw sky/horizon
        horizon_y = self.height // 2
        
        if time_of_day == "day":
            frame[:horizon_y] = [210, 160, 110]  # Light blue sky (BGR)
            frame[horizon_y:] = [70, 70, 70]     # Dark gray asphalt road
            # Draw green fields on sides
            # Field polygons
            left_field = np.array([[0, horizon_y], [self.width//4, horizon_y], [0, self.height]], dtype=np.int32)
            right_field = np.array([[self.width, horizon_y], [self.width - self.width//4, horizon_y], [self.width, self.height]], dtype=np.int32)
            cv2.fillPoly(frame, [left_field], [40, 100, 40])
            cv2.fillPoly(frame, [right_field], [40, 100, 40])
        else: # Night mode
            frame[:horizon_y] = [15, 10, 10]     # Dark starry sky
            frame[horizon_y:] = [20, 20, 20]     # Very dark road
            # Draw dark sides
            left_field = np.array([[0, horizon_y], [self.width//4, horizon_y], [0, self.height]], dtype=np.int32)
            right_field = np.array([[self.width, horizon_y], [self.width - self.width//4, horizon_y], [self.width, self.height]], dtype=np.int32)
            cv2.fillPoly(frame, [left_field], [10, 20, 10])
            cv2.fillPoly(frame, [right_field], [10, 20, 10])
            
        # Draw road margins (optional guard rails or lines)
        
        # 2. Draw Lane Markings in 3D
        # Left lane is yellow, solid.
        # Right lane is white, dashed.
        # Middle divider (optional)
        
        z_min = 2.0
        z_max = 60.0
        z_step = 1.0
        
        pts_left = []
        pts_right = []
        
        for z in np.arange(z_min, z_max, z_step):
            # Compute x position with curvature
            # x_curve(z) = x_offset + curvature * z^2 (approx quadratic road curve)
            x_curve_offset = 0.5 * curvature * (z ** 2)
            
            # Left lane boundary (x = -lane_width / 2)
            x_l = -self.lane_width / 2 + x_curve_offset
            pt_l = self.project_3d_to_2d(x_l, 0.0, z)
            if pt_l and (0 <= pt_l[0] < self.width) and (horizon_y <= pt_l[1] < self.height):
                pts_left.append((pt_l, z))
                
            # Right lane boundary (x = lane_width / 2)
            x_r = self.lane_width / 2 + x_curve_offset
            pt_r = self.project_3d_to_2d(x_r, 0.0, z)
            if pt_r and (0 <= pt_r[0] < self.width) and (horizon_y <= pt_r[1] < self.height):
                pts_right.append((pt_r, z))
                
        # Draw Left Line (Solid Yellow)
        for i in range(len(pts_left) - 1):
            p1, z1 = pts_left[i]
            p2, _ = pts_left[i+1]
            # Width decreases with distance
            thickness = max(1, int(15 / z1))
            color = (30, 200, 220) if time_of_day == "day" else (20, 150, 170) # Yellow in BGR
            cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)
            
        # Draw Right Line (Dashed White)
        for i in range(len(pts_right) - 1):
            p1, z1 = pts_right[i]
            p2, _ = pts_right[i+1]
            thickness = max(1, int(15 / z1))
            # Dashed pattern based on Z distance and frame_idx animation
            # Simulate movement: subtract speed * frame_idx from z component
            dash_period = 6.0  # meters
            z_movement = z1 - 0.5 * frame_idx
            if int(z_movement / dash_period) % 2 == 0:
                color = (230, 230, 230) if time_of_day == "day" else (160, 160, 160)
                cv2.line(frame, p1, p2, color, thickness, cv2.LINE_AA)

        # 3. Add Shadows (simulated daylight shadow)
        if time_of_day == "day":
            # Add trees shadows across the road
            shadow_mask = np.zeros_like(frame)
            # Draw diagonal rectangles to simulate tree shadows
            for s_idx in range(3):
                s_pos = (frame_idx * 5 + s_idx * 300) % (self.width + 400) - 200
                pts = np.array([
                    [s_pos, horizon_y],
                    [s_pos + 120, horizon_y],
                    [s_pos - 100, self.height],
                    [s_pos - 220, self.height]
                ], dtype=np.int32)
                cv2.fillPoly(shadow_mask, [pts], (20, 20, 20))
            # Apply shadow mask by subtracting intensity
            frame = cv2.subtract(frame, shadow_mask)

        # 4. Night Headlight effect
        if time_of_day == "night":
            # Draw a light cone (spotlight) in the center bottom
            overlay = frame.copy()
            light_mask = np.zeros((self.height, self.width), dtype=np.uint8)
            # Highlight cone from center bottom to road
            poly_points = np.array([
                [self.width // 2 - 50, self.height],
                [self.width // 2 + 50, self.height],
                [self.width // 2 + 250, horizon_y + 40],
                [self.width // 2 - 250, horizon_y + 40]
            ], dtype=np.int32)
            cv2.fillPoly(light_mask, [poly_points], 255)
            
            # Blur headlight mask to look soft
            light_mask = cv2.GaussianBlur(light_mask, (101, 101), 0)
            
            # Blend original dark and a brightened version using mask
            brightened = cv2.convertScaleAbs(frame, alpha=2.2, beta=30)
            # Make the lane markings pop inside headlights
            mask_3ch = cv2.merge([light_mask, light_mask, light_mask]) / 255.0
            frame = (frame * (1 - mask_3ch) + brightened * mask_3ch).astype(np.uint8)

        # 5. Weather Effects
        if weather == "rain":
            # Add raindrops (slanted lines)
            for _ in range(35):
                rx = random.randint(0, self.width)
                ry = random.randint(0, self.height)
                length = random.randint(10, 25)
                # Angle slanted slightly
                cv2.line(frame, (rx, ry), (rx - 3, ry + length), (180, 180, 180), 1, cv2.LINE_AA)
            # Make image slightly blur and reduce contrast
            frame = cv2.GaussianBlur(frame, (3, 3), 0)
            frame = cv2.convertScaleAbs(frame, alpha=0.9, beta=-5)
            
        elif weather == "fog":
            # Create a distance fog: blend with light gray increasingly towards the horizon
            fog_color = np.array([180, 180, 180], dtype=np.uint8) if time_of_day == "day" else np.array([40, 40, 40], dtype=np.uint8)
            for y in range(horizon_y, self.height):
                # Fog factor goes from 1.0 (at horizon) to 0.1 (at bottom)
                fog_factor = 0.85 * ((self.height - y) / (self.height - horizon_y))**1.5
                fog_factor = 1.0 - fog_factor  # invert so horizon is foggiest
                frame[y] = (frame[y] * (1.0 - fog_factor) + fog_color * fog_factor).astype(np.uint8)
            # Fog for the sky
            frame[:horizon_y] = (frame[:horizon_y] * 0.1 + fog_color * 0.9).astype(np.uint8)

        # 6. Add camera sensor noise (low light noise)
        if time_of_day == "night" or weather == "fog":
            noise = np.random.normal(0, 7, frame.shape).astype(np.int16)
            frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        return frame

    def create_video(self, output_path, num_frames=150, scenario="curved_day"):
        """Generates and writes a synthetic video scenario to output_path."""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, 30.0, (self.width, self.height))
        
        logger.info(f"Generating synthetic video: {scenario} ({num_frames} frames)...")
        
        for idx in range(num_frames):
            # Define scenario conditions
            if scenario == "straight_day":
                curv = 0.0
                offset = 0.0
                weather = "clear"
                tod = "day"
            elif scenario == "curved_day":
                # Curve changes slowly from straight to curved right, then left
                curv = 0.001 * math.sin(idx * 0.03)
                offset = 0.1 * math.sin(idx * 0.05)
                weather = "clear"
                tod = "day"
            elif scenario == "shadowy_drift":
                curv = -0.0005 * math.cos(idx * 0.02)
                # Simulates drifting left (negative offset) and correcting
                offset = 0.7 * math.sin(idx * 0.04)
                weather = "clear"
                tod = "day"
            elif scenario == "rainy_city":
                curv = 0.0008 * math.sin(idx * 0.04)
                offset = 0.2 * math.cos(idx * 0.03)
                weather = "rain"
                tod = "day"
            elif scenario == "night_fog":
                curv = 0.0012 * math.cos(idx * 0.03)
                offset = 0.1 * math.sin(idx * 0.02)
                weather = "fog"
                tod = "night"
            else:
                curv = 0.0
                offset = 0.0
                weather = "clear"
                tod = "day"
                
            frame = self.generate_frame(idx, curvature=curv, lane_change_offset=offset, weather=weather, time_of_day=tod)
            out.write(frame)
            
        out.release()
        logger.info(f"Video generated successfully at {output_path}")
        return output_path
