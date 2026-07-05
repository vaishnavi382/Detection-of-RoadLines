# RoadVision AI - API Documentation

The RoadVision AI backend is built using **FastAPI** and runs on port `8000` by default.

---

## 1. General Endpoints

### 1.1 Health Check / Welcome
- **Route:** `GET /`
- **Description:** Returns the system status and links to documentation.
- **Response Format:** `application/json`
- **Example Response:**
  ```json
  {
    "status": "online",
    "system": "RoadVision AI",
    "message": "Production-Grade AI Lane Intelligence System API is active.",
    "docs_url": "/docs"
  }
  ```

---

## 2. Simulation & Scenarios

### 2.1 Get Simulation Scenarios
- **Route:** `GET /api/scenarios`
- **Description:** Returns a list of pre-configured synthetic road simulation scenarios available for streaming or generation.
- **Response Format:** `application/json`
- **Example Response:**
  ```json
  {
    "scenarios": [
      {"id": "straight_day", "name": "Daylight Straight Highway", "tod": "day", "weather": "clear"},
      {"id": "curved_day", "name": "Daylight Curved Highway", "tod": "day", "weather": "clear"},
      {"id": "shadowy_drift", "name": "Daylight Shadowy Lane Drift", "tod": "day", "weather": "clear"},
      {"id": "rainy_city", "name": "Rainy City Road", "tod": "day", "weather": "rain"},
      {"id": "night_fog", "name": "Night Low-light Foggy Highway", "tod": "night", "weather": "fog"}
    ]
  }
  ```

---

## 3. Computer Vision Processing Endpoints

### 3.1 Process Single Image Upload
- **Route:** `POST /api/process/image`
- **Description:** Processes an uploaded road scene image, runs the perception pipeline, and returns the telemetry metrics alongside a Base64-encoded annotated image.
- **Request Format:** `multipart/form-data`
- **Query Parameters:**
  - `mode` (string, optional): `"classical"` (default) or `"pytorch"`.
  - `split_view` (boolean, optional): `true` to return split diagnostics layout, `false` (default) for standard HUD view.
- **Request Payload:** Image binary (file field named `file`).
- **Response Format:** `application/json`
- **Example Response:**
  ```json
  {
    "metrics": {
      "offset": 0.124,
      "curvature": 1420.5,
      "direction": "Curving Right",
      "safety_score": 98,
      "road_quality_score": 92,
      "road_quality_rating": "Excellent",
      "departure_status": "Normal",
      "lane_width": 3.65,
      "confidence": 1.0,
      "fps": 30.0,
      "inference_time": 0.002,
      "processing_time": 0.024,
      "left_detected": true,
      "right_detected": true
    },
    "image_base64": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAIBAQEBAQIBAQECAgICAg..."
  }
  ```

### 3.2 Real-time Synthetic Stream
- **Route:** `GET /api/stream/synthetic`
- **Description:** Renders road frames on-the-fly, processes them through the active lane-intelligence pipeline, and streams them back in a high-efficiency MJPEG multipart stream. Ideal for embedding directly into `<img src="..." />` tags in web frontends.
- **Query Parameters:**
  - `scenario` (string, optional): `"straight_day"`, `"curved_day"` (default), `"shadowy_drift"`, `"rainy_city"`, or `"night_fog"`.
  - `mode` (string, optional): `"classical"` (default) or `"pytorch"`.
  - `split_view` (boolean, optional): `true` for split screen, `false` (default) for single view.
  - `num_frames` (integer, optional): Maximum frames to stream (default: `300`).
- **Response Format:** `multipart/x-mixed-replace; boundary=frame`
- **HTML Embedding Example:**
  ```html
  <img src="http://localhost:8000/api/stream/synthetic?scenario=curved_day&mode=classical&split_view=true" />
  ```
