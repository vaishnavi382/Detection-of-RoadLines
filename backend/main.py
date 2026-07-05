import os
import sys
import cv2
import numpy as np
import base64
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

# Add project root to python path for package imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.services.pipeline import LaneIntelligencePipeline
from app.utils.generator import RoadGenerator
from app.utils.logger import logger

app = FastAPI(
    title="RoadVision AI API",
    description="Intelligent Lane Perception & Road Analytics Engine API",
    version="1.0.0"
)

# Initialize pipeline globally
pipeline = LaneIntelligencePipeline()

class AnalyticsSummary(BaseModel):
    offset: float
    curvature: float
    direction: str
    safety_score: int
    road_quality_score: int
    road_quality_rating: str
    departure_status: str
    lane_width: float
    confidence: float
    fps: float
    inference_time: float
    processing_time: float

@app.get("/")
def read_root():
    return {
        "status": "online",
        "system": "RoadVision AI",
        "message": "Production-Grade AI Lane Intelligence System API is active.",
        "docs_url": "/docs"
    }

@app.get("/api/scenarios")
def get_scenarios():
    """Returns available simulation scenarios for synthetic road generation."""
    return {
        "scenarios": [
            {"id": "straight_day", "name": "Daylight Straight Highway", "tod": "day", "weather": "clear"},
            {"id": "curved_day", "name": "Daylight Curved Highway", "tod": "day", "weather": "clear"},
            {"id": "shadowy_drift", "name": "Daylight Shadowy Lane Drift", "tod": "day", "weather": "clear"},
            {"id": "rainy_city", "name": "Rainy City Road", "tod": "day", "weather": "rain"},
            {"id": "night_fog", "name": "Night Low-light Foggy Highway", "tod": "night", "weather": "fog"}
        ]
    }

@app.post("/api/process/image", response_class=JSONResponse)
async def process_image(
    file: UploadFile = File(...),
    mode: str = Query("classical", enum=["classical", "pytorch"]),
    split_view: bool = Query(False)
):
    """Processes an uploaded road image and returns the annotated frame and telemetry metrics."""
    # 1. Read file bytes
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file format.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read image: {str(e)}")
        
    # 2. Configure pipeline mode
    pipeline.set_mode(mode)
    
    # 3. Process frame
    try:
        # Reset tracker for single image to avoid historic pollution
        pipeline.reset()
        output_frame, stats = pipeline.process_frame(img, split_view=split_view)
    except Exception as e:
        logger.error(f"Failed to process image: {e}")
        raise HTTPException(status_code=500, detail=f"Perception pipeline failed: {str(e)}")
        
    # 4. Encode result image to base64
    _, encoded_img = cv2.imencode('.jpg', output_frame)
    base64_str = base64.b64encode(encoded_img).decode('utf-8')
    
    return {
        "metrics": stats,
        "image_base64": f"data:image/jpeg;base64,{base64_str}"
    }

@app.get("/api/stream/synthetic")
def stream_synthetic(
    scenario: str = Query("curved_day"),
    mode: str = Query("classical", enum=["classical", "pytorch"]),
    split_view: bool = Query(False),
    num_frames: int = Query(300)
):
    """Streams a processed real-time video feed generated on-the-fly using MJPEG."""
    pipeline.set_mode(mode)
    pipeline.reset()
    
    generator = RoadGenerator(width=1280, height=720)
    
    # Parse parameters based on scenario
    # "straight_day", "curved_day", "shadowy_drift", "rainy_city", "night_fog"
    tod = "day"
    weather = "clear"
    if scenario == "rainy_city":
        weather = "rain"
    elif scenario == "night_fog":
        weather = "fog"
        tod = "night"
        
    def generate_stream():
        import math
        for idx in range(num_frames):
            # Compute scenario-specific offsets
            if scenario == "straight_day":
                curv = 0.0
                offset = 0.0
            elif scenario == "curved_day":
                curv = 0.001 * math.sin(idx * 0.03)
                offset = 0.1 * math.sin(idx * 0.05)
            elif scenario == "shadowy_drift":
                curv = -0.0005 * math.cos(idx * 0.02)
                offset = 0.7 * math.sin(idx * 0.04)  # drift
            elif scenario == "rainy_city":
                curv = 0.0008 * math.sin(idx * 0.04)
                offset = 0.2 * math.cos(idx * 0.03)
            elif scenario == "night_fog":
                curv = 0.0012 * math.cos(idx * 0.03)
                offset = 0.1 * math.sin(idx * 0.02)
            else:
                curv = 0.0
                offset = 0.0
                
            # Render frame
            raw_frame = generator.generate_frame(idx, curvature=curv, lane_change_offset=offset, weather=weather, time_of_day=tod)
            
            # Process frame
            processed_frame, _ = pipeline.process_frame(raw_frame, split_view=split_view)
            
            # Encode frame to JPEG
            _, jpeg = cv2.imencode('.jpg', processed_frame)
            frame_bytes = jpeg.tobytes()
            
            # Yield frame in MJPEG format
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            # Control streaming speed (approx 30 FPS)
            time_to_sleep = 0.03
            import time
            time.sleep(time_to_sleep)
            
    return StreamingResponse(
        generate_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )
