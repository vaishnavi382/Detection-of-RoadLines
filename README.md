# RoadVision AI – Intelligent Lane Perception & Road Analysis System

RoadVision AI is a production-grade, portfolio-quality computer vision and deep learning application designed to perceive road lane markings, track vehicle orientation, and compute real-time driving safety telemetry.

Rather than just drawing static lines, RoadVision AI simulates an industry-standard Advanced Driver Assistance System (ADAS) perception stack, calculating road curvature, lateral offset, lane width, safe driving scores, and surface quality ratings under daylight, shadow, rain, fog, and night-time low-light conditions.

---

## 🌟 Key Features

### 🛣️ Advanced Lane Perception
- **Dual Inference Modes:** Swap dynamically between a highly optimized **Classical CV Pipeline** (using sliding window histograms, adaptive thresholds, and Sobel filters) and a **Deep Learning PyTorch Pipeline** (using a lightweight semantic segmentation U-Net).
- **Homography Perspective Warp:** Automatically projects the camera view into a top-down "bird's-eye view" to calculate exact road geometry.
- **Dynamic Temporal Tracking:** Implements a polynomial coefficient tracker with temporal moving average smoothing to prevent flickering and handle line occlusion.

### 📊 Real-Time Road Telemetry
- **Lane Curvature:** Calculates the road radius of curvature in physical meters.
- **Vehicle Lateral Offset:** Computes distance from center of lane, flagging drifts.
- **Lane Departure Warning (LDW):** Automatically flashes visual warning signals when the vehicle drifts past configured limits (e.g. 0.6m).
- **Road Quality Index:** Evaluates surface marking clarity and consistency, scoring road surface quality.
- **Safe Driving Score:** Calculates a 0–100 driving safety metric based on lateral drift, curvature severity, and perception confidence.

### 🎛️ Premium Dark HUD Dashboard
- **Interactive Telemetry Panel:** Gauges displaying safety scores, road curvature, and lane offsets.
- **Visual Diagnostics (Split-Screen):** Picture-in-picture debug overlays showing the raw input, birds-eye projection, and binarized filters.
- **Historical Perception Timeline:** Real-time updating line charts mapping safety metrics, offset drift, and system FPS.
- **Environmental Simulation:** Five preloaded scenarios (Night Fog, Rainy City, Shadowy Drift, Curved Daylight, Straight Highway) rendered on-the-fly.

---

## 📂 Project Architecture

```
lane-intelligence/
├── app/
│   ├── config/settings.py       # Configuration settings (ROI, threshold limits)
│   ├── preprocessing/
│   │   ├── filters.py           # CLAHE, noise filters, HSL/Sobel binarization
│   │   └── perspective.py       # Perspective warping homography classes
│   ├── models/
│   │   ├── lane_seg_model.py    # Sliding window search & PyTorch U-Net definitions
│   │   └── train.py             # Pre-generates synthetic data and trains PyTorch model
│   ├── analytics/engine.py      # Curvature, offset, safety score calculus
│   ├── visualization/draw.py    # Overlay projections, HUD cards, split views
│   ├── services/pipeline.py     # Coordinates unified frame perception pipeline
│   └── utils/
│       ├── tracker.py           # Polynomial coefficients smoothing & consistency
│       ├── generator.py         # 3D projected road simulation generator
│       └── logger.py            # Standardized logger
│
├── backend/main.py              # FastAPI server with MJPEG streaming & REST APIs
├── frontend/dashboard.py        # Streamlit premium dark HUD user console
├── tests/test_pipeline.py       # Unit tests verifying CV modules and math
├── docs/                        # Detailed architectural, API, and slide reports
├── Dockerfile                   # Unified container deployment configuration
├── requirements.txt             # Project dependencies
└── README.md                    # Project master documentation
```

---

## 🚀 Installation & Quickstart

### Prerequisites
- Python 3.9+ (Fully tested on python 3.14.2)
- Windows / macOS / Linux

### 1. Clone & Set Up Environment
```bash
# Navigate to project root
cd lane-intelligence

# Install package dependencies
pip install -r requirements.txt
```

### 2. Start the Telemetry Dashboard
Launch the frontend dashboard console:
```bash
streamlit run frontend/dashboard.py
```
This launches a browser window on [http://localhost:8501](http://localhost:8501). Toggle options in the sidebar and click **▶ Start** to run the perception simulation.

### 3. Start the FastAPI Server (Optional)
To run the REST backend APIs:
```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Visit [http://localhost:8000/docs](http://localhost:8000/docs) to view interactive Swagger documentation.

---

## 🧪 Testing

We use `pytest` for automated test verification. Run the following command to test all preprocessing, analytics math, tracking logic, and end-to-end processing loops:
```bash
python -m pytest tests/
```

---

## 🐳 Docker Deployment

The application can be built and run in a single container running both the backend FastAPI service and the Streamlit dashboard:

```bash
# Build the Docker image
docker build -t roadvision-ai .

# Run the container (exposing Streamlit on 8501, FastAPI on 8000)
docker run -p 8501:8501 -p 8000:8000 roadvision-ai
```
Once started, access the UI at `http://localhost:8501` and APIs at `http://localhost:8000`.
