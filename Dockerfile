# Smart Traffic Management System -- backend + frontend, one image.
# backend/app.py serves the frontend directly (static_folder='../frontend'),
# so this single container is the whole deployed app.

FROM python:3.11-slim

# ffmpeg gives OpenCV broad codec support for uploaded videos (mp4/avi/mov/mkv/webm)
# and RTSP streams. opencv-python-headless (see requirements.txt) needs no GUI/X11
# libs (libGL, libSM, libXext, etc.) since this app never calls cv2.imshow/waitKey/etc
# -- but it still dynamically links libglib2.0 (used by its video/image backends) and
# libgomp (OpenMP, used by numpy/opencv threading), neither of which python:3.11-slim
# ships by default. Without these two, `import cv2` fails at container startup with
# "ImportError: libglib-2.0.so.0/libgomp.so.1: cannot open shared object file".
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# ultralytics depends on torch/torchvision without pinning a specific build, and a
# plain `pip install torch` on Linux resolves to a CUDA-enabled build by default
# (confirmed: this pulls several GB of NVIDIA CUDA runtime libraries that can never
# be used on Render's free tier, which has no GPU -- risking build-time/size limits).
# Installing the official CPU-only build first means the later `pip install -r
# requirements.txt` finds torch/torchvision already satisfying ultralytics's
# constraint and leaves this install alone instead of pulling in the CUDA build.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Bake the YOLO11n weights into the image at build time instead of letting the
# first request trigger a download -- makes cold starts fast and avoids a
# runtime dependency on GitHub release assets being reachable from the host.
RUN python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"

# backend/app.py reads $PORT (defaults to 5000 locally); Render/Railway/etc.
# inject their own PORT value and route external traffic to it.
ENV PORT=5000
EXPOSE 5000

WORKDIR /app/backend
CMD ["python", "app.py"]
