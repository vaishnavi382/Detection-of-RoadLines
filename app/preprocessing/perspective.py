import cv2
import numpy as np
from app.config.settings import settings, ROIConfig
from app.utils.logger import logger

class PerspectiveTransformer:
    def __init__(self, config: ROIConfig = None, img_size: tuple = (1280, 720)):
        self.config = config or settings.roi
        self.img_size = img_size
        self.M, self.M_inv = self._compute_homography_matrices()
        
    def _compute_homography_matrices(self):
        """Computes perspective transform homography matrices based on configured points."""
        width, height = self.img_size
        
        # Convert normalized float points (0-1) to pixel coordinates
        src = np.float32([
            [pt[0] * width, pt[1] * height] for pt in self.config.src_points
        ])
        
        dst = np.float32([
            [pt[0] * width, pt[1] * height] for pt in self.config.dst_points
        ])
        
        # Calculate transform matrices
        M = cv2.getPerspectiveTransform(src, dst)
        M_inv = cv2.getPerspectiveTransform(dst, src)
        
        logger.debug(f"Computed perspective matrices for img_size={self.img_size}")
        return M, M_inv

    def warp(self, img: np.ndarray) -> np.ndarray:
        """Warps image to bird's-eye view (top-down)."""
        # Ensure dimensions match initialization
        h, w = img.shape[:2]
        if (w, h) != self.img_size:
            logger.warning(f"Image dimensions {(w, h)} do not match transformer initialization {self.img_size}. Recomputing.")
            self.img_size = (w, h)
            self.M, self.M_inv = self._compute_homography_matrices()
            
        return cv2.warpPerspective(img, self.M, self.img_size, flags=cv2.INTER_LINEAR)

    def unwarp(self, img: np.ndarray) -> np.ndarray:
        """Warps bird's-eye view image back to camera's original perspective."""
        h, w = img.shape[:2]
        if (w, h) != self.img_size:
            logger.warning(f"Image dimensions {(w, h)} do not match transformer initialization {self.img_size}. Recomputing.")
            self.img_size = (w, h)
            self.M, self.M_inv = self._compute_homography_matrices()
            
        return cv2.warpPerspective(img, self.M_inv, self.img_size, flags=cv2.INTER_LINEAR)

    def draw_roi(self, img: np.ndarray, color: tuple = (0, 0, 255), thickness: int = 2) -> np.ndarray:
        """Draws the trapezoid ROI boundaries on a copy of the input image for validation."""
        width, height = self.img_size
        pts = np.array([
            [pt[0] * width, pt[1] * height] for pt in self.config.src_points
        ], dtype=np.int32)
        
        annotated = img.copy()
        # Reshape to draw polygon
        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=thickness)
        return annotated
