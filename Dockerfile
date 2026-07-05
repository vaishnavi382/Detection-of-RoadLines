# Use a stable official Python slim runtime
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

WORKDIR /workspace

# Install system dependencies required for OpenCV and graphics rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project source code
COPY app/ ./app/
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY tests/ ./tests/

# Expose ports:
# 8000 for FastAPI REST backend API
# 8501 for Streamlit Dashboard HUD frontend
EXPOSE 8000
EXPOSE 8501

# Create outputs and weights folders
RUN mkdir -p outputs weights datasets

# CMD script to run both FastAPI (background) and Streamlit (foreground)
CMD uvicorn backend.main:app --host 0.0.0.0 --port 8000 & \
    streamlit run frontend/dashboard.py --server.port 8501 --server.address 0.0.0.0
