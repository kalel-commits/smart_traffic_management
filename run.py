"""
Convenience launcher for the Smart Traffic Management System backend.

This just starts the real Flask/SocketIO server in backend/app.py, which serves
both the REST/WebSocket API and the frontend at http://localhost:5000. Live
camera/RTSP sources and video uploads are both configured afterwards through
the web UI (or directly via POST /api/set-camera-source and /api/upload-video) --
there is no separate script to run for detection, it all happens inside app.py.
"""
import subprocess
import sys
import os

if __name__ == "__main__":
    print("=" * 50)
    print("Smart Traffic Management System")
    print("=" * 50)
    backend_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend")
    print("Starting backend server (Flask + SocketIO)...")
    print("Once running, open http://localhost:5000 in a browser.")
    print("Press Ctrl+C to stop.")
    print("=" * 50)

    try:
        subprocess.run([sys.executable, "app.py"], cwd=backend_dir)
    except KeyboardInterrupt:
        print("\nShutting down...")
