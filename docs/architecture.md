# RoadVision AI - System Architecture

This document describes the software engineering and mathematical architecture of the **RoadVision AI – Intelligent Lane Perception & Road Analysis System**.

---

## 1. System Pipeline Overview

The system processes video frames sequentially through a multi-stage modular perception pipeline:

```
[Input Frame]
      │
      ▼
[Preprocessing] ──► Brightness Norm (CLAHE) ──► Denoise ──► Color/Gradient Thresholding
      │
      ▼
[Perspective Transform] ──► Warp to Birds-Eye View (Homography)
      │
      ▼
[Lane Segmentation] ──► Classical Histogram & Sliding Window OR PyTorch U-Net Model
      │
      ▼
[Tracking & Smoothing] ──► Kalman Filter/Moving Average ──► Consistency Check (Width/Parallelism)
      │
      ▼
[Road Analytics Engine] ──► Curvature, Offset, Lane Width, Safety Score, Road Quality
      │
      ▼
[Visualization & HUD] ──► Render Lane Poly, Telemetry Overlay, Split Debug Screen
      │
      ▼
[Frontend Console] ──► Interactive Streamlit Dashboard / FastAPI API Responses
```

---

## 2. Component Design & Mathematical Formulations

### 2.1 Image Preprocessing & Adaptive Binarization
To handle challenging conditions (fog, rain, strong shadows, and night-time low-light), the preprocessing stage uses three specialized filters:
1. **Brightness Normalization (CLAHE):** Converts frame to HLS color space, applies Contrast Limited Adaptive Histogram Equalization on the Lightness (L) channel, and reconstructs the image. This mitigates shadows and headlight glare.
2. **Bilateral Denoising:** Smooths noise without blurring the sharp transitions at lane line boundaries.
3. **HSL Color Thresholding:** Targets yellow markings (Hue: 10–30, Saturation: 100–255) and white markings (Lightness: 120–255, Saturation: 0–120) to isolate pixels.
4. **Sobel X-Gradient Thresholding:** Applies a derivative filter in the horizontal direction (Sobel X) to detect vertical-ish lines (lanes), filtering out horizontal road artifacts.

### 2.2 Perspective Transform (Birds-Eye View)
The perspective transform maps the trapezoidal road view in the camera's coordinates to a top-down rectangular view.
- **Source Points (Trapezoid):**
  - Left Bottom: `(0.15 * W, 0.95 * H)`
  - Left Top: `(0.43 * W, 0.62 * H)`
  - Right Top: `(0.57 * W, 0.62 * H)`
  - Right Bottom: `(0.85 * W, 0.95 * H)`
- **Destination Points (Rectangle):**
  - Left Bottom: `(0.20 * W, 1.00 * H)`
  - Left Top: `(0.20 * W, 0.00 * H)`
  - Right Top: `(0.80 * W, 0.00 * H)`
  - Right Bottom: `(0.80 * W, 1.00 * H)`

The homography matrix $M$ is calculated via:
$$M = \text{cv2.getPerspectiveTransform}(src, dst)$$
The unwarping is performed using $M^{-1}$ to map the painted lane lines back into the driver's perspective.

### 2.3 Lane Pixel Detection & Curve Fitting
1. **Sliding Window Search (Blind Search):** Takes a vertical histogram of the bottom half of the binary bird's-eye view. The peak positions in the left and right halves denote the initial lane base points. The frame is divided vertically into 9 windows, search margins of $\pm 100\text{px}$ are placed around the centers, and active pixels are collected. If more than 50 pixels are found inside a window, its center is shifted to the average $x$-coordinate.
2. **Prior Fit Search (Tracking Search):** If lanes were successfully tracked in the previous frame, we search within a narrow margin of $\pm 100\text{px}$ around the previous frame's polynomial curves. This reduces computational cost and provides stability.
3. **Polynomial Fit:** Fits a second-order polynomial to the collected pixels:
$$x = A y^2 + B y + C$$

### 2.4 Temporal Tracker & Kalman Filter
The `LaneTracker` validates the left and right lane fits in each frame:
- **Parallelism Check:** Calculates tangent slopes at top, middle, and bottom:
$$\frac{dx}{dy} = 2 A y + B$$
Rejects fits if slopes deviate by more than 0.5.
- **Lane Width Check:** Calculates width at the vehicle bumper ($y = H - 1$). Rejects fits if width is less than 2.5m or greater than 5.0m.
- **Smoothing:** Validated fits are added to a moving average queue (default: 10 frames). Missed or invalid detections decay tracker confidence by 10% per frame. If confidence drops, a full sliding window search is re-initiated.

### 2.5 Road Analytics Engine
- **Curvature Radius ($R_c$):** Calculated in physical meters using spatial conversion factors ($y_m = 30 / 720$ m/px, $x_m = 3.7 / 700$ m/px) at the bottom of the image ($y_{eval}$):
$$A_m = A \frac{x_m}{y_m^2}, \quad B_m = B \frac{x_m}{y_m}$$
$$R_c = \frac{\left(1 + (2 A_m y_{eval} y_m + B_m)^2\right)^{1.5}}{|2 A_m|}$$
- **Vehicle Offset ($D_{offset}$):** Distance from the frame's center to the lane center:
$$D_{offset} = \left(\frac{x_{left} + x_{right}}{2} - \frac{W}{2}\right) \times x_m$$
- **Perception Safety Score:** Starts at 100, penalized by offset drift ($\Delta > 0.6\text{m}$), missing lane detections, low confidence, and high lateral speed on sharp curves.
- **Road Quality:** Measured by calculating lane width variance along the visible segment and tracking signal-to-noise ratio of lane markings.
