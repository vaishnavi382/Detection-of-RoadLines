import streamlit as st
import numpy as np
import pandas as pd
import time
import math
import cv2
import os
import sys

# Add project root to python path for package imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Set page config to wide mode and dark theme title
st.set_page_config(
    page_title="RoadVision AI - Telemetry Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import local modules
from app.services.pipeline import LaneIntelligencePipeline
from app.utils.generator import RoadGenerator
from app.models.lane_seg_model import HAS_TORCH

# Custom Dark Mode styling
st.markdown("""
<style>
    /* Main container styling */
    .main {
        background-color: #0e1117;
        color: #e2e8f0;
    }
    /* Title header */
    .title-container {
        padding: 1rem;
        background: linear-gradient(90deg, #1e293b 0%, #0f172a 100%);
        border-radius: 8px;
        border-left: 5px solid #3b82f6;
        margin-bottom: 1.5rem;
    }
    /* Custom metric container */
    .telemetry-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 1.2rem;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    .telemetry-title {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        margin-bottom: 0.4rem;
    }
    .telemetry-value-good {
        color: #10b981;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .telemetry-value-warn {
        color: #f59e0b;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .telemetry-value-danger {
        color: #ef4444;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .telemetry-value-neutral {
        color: #3b82f6;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .telemetry-status {
        color: #cbd5e1;
        font-size: 0.8rem;
        margin-top: 0.2rem;
    }
</style>
""", unsafe_allow_html=True)

# 1. Main Header
st.markdown("""
<div class="title-container">
    <h1 style='margin:0; color:#f8fafc; font-size: 2.2rem;'>RoadVision AI</h1>
    <p style='margin:0.2rem 0 0 0; color:#94a3b8; font-size: 1rem;'>Intelligent Lane Perception & Driving Analytics Console</p>
</div>
""", unsafe_allow_html=True)

# Initialize pipeline
@st.cache_resource
def get_pipeline():
    return LaneIntelligencePipeline()

pipeline = get_pipeline()
generator = RoadGenerator(width=1280, height=720)

# 2. Sidebar Configuration Panel
st.sidebar.markdown("### PERCEPTION CONTROLS")

# Model Mode
mode_option = st.sidebar.selectbox(
    "Lane Segmentation Engine",
    options=["Classical CV (Histogram & Filters)", "PyTorch AI Model (U-Net)"],
    index=0
)
mode = "pytorch" if "PyTorch" in mode_option else "classical"

if mode == "pytorch" and not HAS_TORCH:
    st.sidebar.warning("⚠️ PyTorch is not available. Falling back to Classical CV.")
    mode = "classical"
    
pipeline.set_mode(mode)

# Source selection
source_mode = st.sidebar.selectbox(
    "Input Source Mode",
    options=[
        "Simulated Road Scenarios",
        "Upload Custom Image",
        "Upload Custom Video",
        "Live Webcam Feed"
    ],
    index=0
)

uploaded_file = None
uploaded_video = None

if source_mode == "Simulated Road Scenarios":
    # Scenario selector
    scenario_id = st.sidebar.selectbox(
        "Simulation Scenario",
        options=[
            "Daylight Straight Highway",
            "Daylight Curved Highway",
            "Daylight Shadowy Lane Drift",
            "Rainy City Road",
            "Night Low-light Foggy Highway"
        ],
        index=1
    )
    scenario_map = {
        "Daylight Straight Highway": "straight_day",
        "Daylight Curved Highway": "curved_day",
        "Daylight Shadowy Lane Drift": "shadowy_drift",
        "Rainy City Road": "rainy_city",
        "Night Low-light Foggy Highway": "night_fog"
    }
    scenario = scenario_map[scenario_id]
elif source_mode == "Upload Custom Image":
    uploaded_file = st.sidebar.file_uploader("Upload Image File", type=["jpg", "jpeg", "png"])
    scenario = None
elif source_mode == "Upload Custom Video":
    uploaded_video = st.sidebar.file_uploader("Upload Video File", type=["mp4", "avi", "mov"])
    scenario = None
else:  # Live Webcam Feed
    st.sidebar.info("📷 Live Web Camera Feed selected. Ensure your webcam is connected.")
    scenario = None

# View Option
view_option = st.sidebar.selectbox(
    "Visual Layout Mode",
    options=["Standard Feed HUD", "Split-Screen Diagnostics (Debug)"],
    index=0
)
split_view = "Split-Screen" in view_option

# Real-time charts toggle to optimize rendering speed
live_charts = st.sidebar.checkbox(
    "Plot Graphs in Real-Time",
    value=False,
    help="Uncheck for much faster, real-time video playback. Detections will still be tracked and fully plotted at the end."
)

# Control Buttons
st.sidebar.markdown("---")
play_col, stop_col, reset_col = st.sidebar.columns(3)
start_sim = play_col.button("▶ Start")
stop_sim = stop_col.button("⏸ Pause")
reset_track = reset_col.button("🔄 Reset")

# Advanced tuning slider inside expander
with st.sidebar.expander("Filter & Preprocessing Tuning"):
    st.markdown("**Sobel Thresholds**")
    sobel_min = st.slider("Min Sobel X", 0, 100, 20, step=5)
    sobel_max = st.slider("Max Sobel X", 100, 255, 150, step=5)
    
    st.markdown("**HSL Thresholds**")
    s_min = st.slider("Min Saturation (Yellow)", 0, 255, 100, step=5)
    l_min = st.slider("Min Lightness (White)", 0, 255, 120, step=5)
    
    # Update pipeline configs dynamically
    pipeline.filters.config.sobel_x_thresh = (sobel_min, sobel_max)
    pipeline.filters.config.s_thresh = (s_min, 255)
    pipeline.filters.config.l_thresh = (l_min, 255)

if reset_track:
    pipeline.reset()
    st.sidebar.success("Pipeline tracker reset successfully!")

# Define simulation parameters based on scenario
tod = "day"
weather = "clear"
if scenario == "rainy_city":
    weather = "rain"
elif scenario == "night_fog":
    weather = "fog"
    tod = "night"

# 3. Telemetry KPI Columns (Placeholder first)
kpi_cols = st.columns(4)

with kpi_cols[0]:
    kpi1_val = st.empty()
with kpi_cols[1]:
    kpi2_val = st.empty()
with kpi_cols[2]:
    kpi3_val = st.empty()
with kpi_cols[3]:
    kpi4_val = st.empty()

st.markdown("<br>", unsafe_allow_html=True)

# 4. Main Player Layout
player_col, chart_col = st.columns([7, 3])

with player_col:
    st.markdown("### LIVE PERCEPTION FEED")
    video_placeholder = st.empty()
    # Initial placeholder image
    dummy_img = np.zeros((720, 1280, 3), dtype=np.uint8)
    cv2.putText(dummy_img, "Press START in the sidebar to run.", (330, 360), cv2.FONT_HERSHEY_SIMPLEX, 1, (100, 100, 100), 2, cv2.LINE_AA)
    video_placeholder.image(dummy_img, channels="BGR", use_column_width=True)

# Set up historical telemetry tracking
if "history" not in st.session_state or reset_track:
    st.session_state.history = {
        "frame": [],
        "safety_score": [],
        "curvature": [],
        "offset": [],
        "fps": [],
        "inference_time": []
    }

def update_kpis_and_charts(stats, frame_idx, chart_placeholder, force_charts=False):
    """Helper to update UI KPI cards and charts."""
    # Update KPI cards every 4 frames (reduces websocket noise)
    if frame_idx % 4 == 0 or force_charts:
        # 1. Safety Score
        ss = stats["safety_score"]
        s_layman = stats.get("safety_layman", "Safe")
        ss_class = "telemetry-value-good" if ss >= 85 else ("telemetry-value-warn" if ss >= 60 else "telemetry-value-danger")
        kpi1_val.markdown(f"""
        <div class="telemetry-card">
            <div class="telemetry-title">🛡️ Safety Score</div>
            <div class="{ss_class}">{ss} <span style="font-size:0.9rem; font-weight:normal;">pts</span></div>
            <div class="telemetry-status">System: {s_layman}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # 2. Curvature
        cv = stats["curvature"]
        cv_layman = stats.get("curvature_layman", "Straight Road")
        kpi2_val.markdown(f"""
        <div class="telemetry-card">
            <div class="telemetry-title">🔄 Lane Shape</div>
            <div class="telemetry-value-neutral" style="font-size: 1.4rem; padding-top: 0.4rem; padding-bottom: 0.4rem;">{cv_layman}</div>
            <div class="telemetry-status">Curve Radius: {cv:.0f} m</div>
        </div>
        """, unsafe_allow_html=True)
        
        # 3. Offset
        offs = stats["offset"]
        offs_layman = stats.get("offset_layman", "Centered")
        offs_class = "telemetry-value-good" if abs(offs) < 0.3 else ("telemetry-value-warn" if abs(offs) < 0.6 else "telemetry-value-danger")
        kpi3_val.markdown(f"""
        <div class="telemetry-card">
            <div class="telemetry-title">🚗 Lateral Position</div>
            <div class="{offs_class}" style="font-size: 1.4rem; padding-top: 0.4rem; padding-bottom: 0.4rem;">{offs_layman}</div>
            <div class="telemetry-status">Alignment: {stats['departure_status']}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # 4. Road Quality
        rq_score = stats["road_quality_score"]
        rq_class = "telemetry-value-good" if rq_score >= 80 else ("telemetry-value-warn" if rq_score >= 50 else "telemetry-value-danger")
        kpi4_val.markdown(f"""
        <div class="telemetry-card">
            <div class="telemetry-title">🛣️ Marking Surface</div>
            <div class="{rq_class}">{rq_score}%</div>
            <div class="telemetry-status">Quality: {stats['road_quality_rating']}</div>
        </div>
        """, unsafe_allow_html=True)
    
    # Store history data
    st.session_state.history["frame"].append(frame_idx)
    st.session_state.history["safety_score"].append(stats["safety_score"])
    st.session_state.history["curvature"].append(min(5000, stats["curvature"]))
    st.session_state.history["offset"].append(stats["offset"])
    st.session_state.history["fps"].append(stats["fps"])
    st.session_state.history["inference_time"].append(stats["inference_time"] * 1000) # ms
    
    # Render charts dynamically: either every 30 frames (if live charts enabled) or if forced at the end
    if (live_charts and frame_idx % 30 == 0) or force_charts:
        if len(st.session_state.history["frame"]) > 1:
            hist_df = pd.DataFrame(st.session_state.history)
            with chart_placeholder:
                chart_placeholder.empty()
                st.markdown("### HISTORICAL TELEMETRY")
                st.markdown("**Perception Safety Score Timeline**")
                st.line_chart(hist_df.set_index("frame")["safety_score"], height=130)
                st.markdown("**Lateral Offset Drift (meters)**")
                st.area_chart(hist_df.set_index("frame")["offset"], height=130)
                st.markdown("**Pipeline Speed (FPS)**")
                st.line_chart(hist_df.set_index("frame")["fps"], height=120)

# Process loops depending on source mode
if start_sim:
    st.session_state.running = True
    chart_container = chart_col.container()
    
    # Scenario 1: Simulated Road Scenarios
    if source_mode == "Simulated Road Scenarios":
        num_frames = 450
        idx = 0
        while idx < num_frames and st.session_state.running:
            if stop_sim:
                st.session_state.running = False
                break
                
            # Compute curves
            if scenario == "straight_day":
                curv, offset = 0.0, 0.0
            elif scenario == "curved_day":
                curv = 0.001 * math.sin(idx * 0.03)
                offset = 0.15 * math.sin(idx * 0.05)
            elif scenario == "shadowy_drift":
                curv = -0.0005 * math.cos(idx * 0.02)
                offset = 0.7 * math.sin(idx * 0.035)
            elif scenario == "rainy_city":
                curv = 0.0008 * math.sin(idx * 0.04)
                offset = 0.25 * math.cos(idx * 0.03)
            elif scenario == "night_fog":
                curv = 0.0012 * math.cos(idx * 0.03)
                offset = 0.1 * math.sin(idx * 0.02)
                
            raw_frame = generator.generate_frame(idx, curvature=curv, lane_change_offset=offset, weather=weather, time_of_day=tod)
            processed_frame, stats = pipeline.process_frame(raw_frame, split_view=split_view)
            video_placeholder.image(processed_frame, channels="BGR", use_column_width=True)
            update_kpis_and_charts(stats, idx, chart_container)
            
            idx += 1
            time.sleep(0.005) # minimal sleep for faster frame rates
            
        # Draw final charts if live charts were disabled
        if not live_charts and len(st.session_state.history["frame"]) > 0:
            update_kpis_and_charts(stats, idx-1, chart_container, force_charts=True)
            
    # Scenario 2: Upload Custom Image
    elif source_mode == "Upload Custom Image":
        if uploaded_file is not None:
            # Read image bytes
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)
            
            pipeline.reset()
            processed_frame, stats = pipeline.process_frame(img, split_view=split_view)
            video_placeholder.image(processed_frame, channels="BGR", use_column_width=True)
            
            # Static update
            update_kpis_and_charts(stats, 0, chart_container, force_charts=True)
        else:
            st.sidebar.error("Please upload an image file first.")
            
    # Scenario 3: Upload Custom Video
    elif source_mode == "Upload Custom Video":
        if uploaded_video is not None:
            import tempfile
            # Save to temporary file to open with cv2
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_video.read())
            tfile.close()
            
            cap = cv2.VideoCapture(tfile.name)
            idx = 0
            pipeline.reset()
            
            while cap.isOpened() and st.session_state.running:
                if stop_sim:
                    st.session_state.running = False
                    break
                    
                ret, frame = cap.read()
                if not ret:
                    break
                    
                processed_frame, stats = pipeline.process_frame(frame, split_view=split_view)
                video_placeholder.image(processed_frame, channels="BGR", use_column_width=True)
                update_kpis_and_charts(stats, idx, chart_container)
                
                idx += 1
                time.sleep(0.002) # minimal sleep
                
            cap.release()
            
            # Draw final charts if live charts was unchecked
            if not live_charts and len(st.session_state.history["frame"]) > 0:
                update_kpis_and_charts(stats, idx-1, chart_container, force_charts=True)
                
            try:
                os.unlink(tfile.name)
            except Exception:
                pass
        else:
            st.sidebar.error("Please upload a video file first.")
            
    # Scenario 4: Live Webcam Feed
    elif source_mode == "Live Webcam Feed":
        cap = cv2.VideoCapture(0)
        idx = 0
        pipeline.reset()
        
        while cap.isOpened() and st.session_state.running:
            if stop_sim:
                st.session_state.running = False
                break
                
            ret, frame = cap.read()
            if not ret:
                st.sidebar.error("Failed to acquire frame from camera.")
                break
                
            processed_frame, stats = pipeline.process_frame(frame, split_view=split_view)
            video_placeholder.image(processed_frame, channels="BGR", use_column_width=True)
            update_kpis_and_charts(stats, idx, chart_container)
            
            idx += 1
            time.sleep(0.005)
            
        cap.release()
        
        if not live_charts and len(st.session_state.history["frame"]) > 0:
            update_kpis_and_charts(stats, idx-1, chart_container, force_charts=True)

    st.session_state.running = False

elif not start_sim:
    # Handle single image upload processing when not running simulations
    if source_mode == "Upload Custom Image" and uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, 1)
        pipeline.reset()
        processed_frame, stats = pipeline.process_frame(img, split_view=split_view)
        video_placeholder.image(processed_frame, channels="BGR", use_column_width=True)
        
        # Render static KPI cards
        chart_container = chart_col.container()
        update_kpis_and_charts(stats, 0, chart_container, force_charts=True)
    else:
        # Default static display
        kpi1_val.markdown("""
        <div class="telemetry-card">
            <div class="telemetry-title">🛡️ Safety Score</div>
            <div class="telemetry-value-neutral">---</div>
            <div class="telemetry-status">System: Idle</div>
        </div>
        """, unsafe_allow_html=True)
        kpi2_val.markdown("""
        <div class="telemetry-card">
            <div class="telemetry-title">🔄 Lane Shape</div>
            <div class="telemetry-value-neutral">---</div>
            <div class="telemetry-status">Curve Radius: ---</div>
        </div>
        """, unsafe_allow_html=True)
        kpi3_val.markdown("""
        <div class="telemetry-card">
            <div class="telemetry-title">🚗 Lateral Position</div>
            <div class="telemetry-value-neutral">---</div>
            <div class="telemetry-status">Alignment: ---</div>
        </div>
        """, unsafe_allow_html=True)
        kpi4_val.markdown("""
        <div class="telemetry-card">
            <div class="telemetry-title">🛣️ Marking Surface</div>
            <div class="telemetry-value-neutral">---</div>
            <div class="telemetry-status">Quality: ---</div>
        </div>
        """, unsafe_allow_html=True)
        
        with chart_col:
            st.markdown("### HISTORICAL TELEMETRY")
            if source_mode == "Upload Custom Image":
                st.info("Upload an image to process and display analytics.")
            elif source_mode == "Upload Custom Video":
                st.info("Upload a video and press Start to process and plot historical graphs.")
            elif source_mode == "Live Webcam Feed":
                st.info("Press Start to open your webcam and analyze frames in real-time.")
            else:
                st.info("Start the simulation to record and visualize historical perception data.")

