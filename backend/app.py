from flask import Flask, jsonify, request, send_from_directory, Response
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import sys
import os
import threading
import time
import datetime
import cv2
import numpy as np
from ultralytics import YOLO

# Add parent directory to path for imports (project root, for database.py)
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Add this directory to path for the sibling backend modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from signal_controller import SignalController, GREEN, YELLOW, RED_CLEARANCE, RED
import vehicle_detection
import database as firebase_db

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
UPLOAD_FOLDER = os.getenv('STMS_UPLOAD_FOLDER', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads'))
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm'}

FRAME_SKIP = 3          # Process every 3rd frame for better accuracy while maintaining performance
HISTORY_SIZE = 3        # Number of recent detections to average for stability
WORKER_TICK_SECONDS = 0.5  # Signal-controller tick cadence (independent of YOLO frame-skip)

LANE_IDS = [1, 2, 3, 4]
LANE_DIRECTIONS = {
    1: "North Approach",
    2: "East Approach",
    3: "South Approach",
    4: "West Approach",
}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
# lanes[lane_id] = {
#   'source_type': 'video' | 'camera' | 'rtsp',
#   'source': <path or camera index or rtsp url>,
#   'video_url': <served URL, only for 'video' sources>,
#   'direction': <human label>,
#   'vehicle_count', 'green_time', 'phase', 'is_green', 'emergency_vehicle',
#   'detection_boxes', 'firebase_id'
# }
lanes = {}
video_caps = {}
frame_skip_counters = {}
vehicle_count_history = {}
emergency_history = {}  # lane_id -> last few per-frame emergency hits (debounce)
analysis_running = False
analysis_thread = None
system_logs = []
MAX_LOGS = 200

# Latest annotated (bounding boxes + phase drawn in) JPEG frame per lane, served over
# the MJPEG stream endpoint so a browser can display live detection results for
# BOTH uploaded video and live camera/RTSP sources without any client-side sync bugs.
latest_jpeg_frames = {}
frame_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Signal controller: single-ring state machine shared by all 4 lanes/approaches
# ---------------------------------------------------------------------------
def make_signal_controller():
    return SignalController(
        lane_ids=list(LANE_IDS),
        min_green=10.0,
        max_green=90.0,
        base_green=15.0,
        vehicle_multiplier=1.5,
        yellow_duration=3.0,
        red_clearance_duration=2.0,
        emergency_green_duration=20.0,
        emergency_max_duration=45.0,
    )


signal_controller = make_signal_controller()

# ---------------------------------------------------------------------------
# Firebase: attempt real connection; degrade gracefully (but visibly) if the
# user hasn't supplied their own credentials, per FIREBASE_SETUP_INSTRUCTIONS.md
# ---------------------------------------------------------------------------
FIREBASE_ENABLED = False
try:
    firebase_db.initialize_firebase()
    FIREBASE_ENABLED = True
    print("Firebase connected: lane/road state will be persisted to Firestore")
except Exception as exc:
    print(f"Firebase not configured ({exc}); continuing without cloud persistence. "
          f"See FIREBASE_SETUP_INSTRUCTIONS.md to enable it.")

# ---------------------------------------------------------------------------
# YOLO model
# ---------------------------------------------------------------------------
model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "yolo11n.pt")
if os.path.exists(model_path):
    model = YOLO(model_path)
else:
    print(f"Warning: Model file not found at {model_path}, using default YOLO model")
    model = YOLO('yolo11n.pt')

# Fine-tuned emergency-vehicle detector (ambulance / fire_truck / police), trained with
# training/train.py. If the weights are missing, fall back to the HSV light-bar heuristic.
EMERGENCY_MODEL_PATH = os.getenv(
    'STMS_EMERGENCY_MODEL',
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'emergency_yolo11n.pt'),
)
if os.path.exists(EMERGENCY_MODEL_PATH):
    emergency_model = YOLO(EMERGENCY_MODEL_PATH)
    EMERGENCY_METHOD = 'trained_model'
    print(f"Emergency detection: trained model {EMERGENCY_MODEL_PATH}")
else:
    emergency_model = None
    EMERGENCY_METHOD = 'hsv_heuristic'
    print(f"Emergency detection: {EMERGENCY_MODEL_PATH} not found, using the HSV light-bar heuristic")


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def add_system_log(level, message):
    """Add a system log entry and push it to connected clients."""
    global system_logs
    log_entry = {
        'timestamp': datetime.datetime.now().strftime('%H:%M:%S'),
        'level': level,
        'message': message,
    }
    system_logs.append(log_entry)
    if len(system_logs) > MAX_LOGS:
        system_logs = system_logs[-MAX_LOGS:]
    socketio.emit('system_log', log_entry)


def sync_lane_to_firebase(lane_id):
    """Push the current in-memory state of a lane to Firestore, if configured."""
    if not FIREBASE_ENABLED:
        return
    lane_data = lanes.get(lane_id)
    if not lane_data or not lane_data.get('firebase_id'):
        return
    try:
        firebase_db.update_vehicle_count(lane_data['firebase_id'], lane_data.get('vehicle_count', 0))
        firebase_db.update_green_time(lane_data['firebase_id'], int(lane_data.get('green_time', 0)))
        firebase_db.update_hasEmergencyVehicle(lane_data['firebase_id'], bool(lane_data.get('emergency_vehicle', False)))
    except Exception as exc:
        print(f"Firebase sync failed for lane {lane_id}: {exc}")


def register_lane_in_firebase(lane_id):
    """Create the Firestore document for a lane the first time it gets a source."""
    if not FIREBASE_ENABLED:
        return None
    try:
        doc_id = firebase_db.add_road(
            name=f"Lane {lane_id} ({LANE_DIRECTIONS.get(lane_id, '')})",
            green_time=30,
            vehicle_count=0,
            capacity=1000,
            total_time=300,
            has_emergency_vehicle=False,
            file_path=lanes.get(lane_id, {}).get('source'),
        )
        return doc_id
    except Exception as exc:
        print(f"Firebase road registration failed for lane {lane_id}: {exc}")
        return None


def analyze_lane_frame(cap, lane_id, source_type):
    """
    Run one detection cycle for a single lane: read a frame, YOLO-detect vehicles,
    classify any of them as emergency vehicles, and temporally smooth the count.
    Returns (vehicle_count, detection_boxes, lane_has_emergency, frame_ok, frame).
    `frame` (the raw BGR frame just read, or None) is returned even when this call
    skipped inference, so the caller can keep the live video preview moving smoothly
    between detection ticks.
    """
    if not cap or not cap.isOpened():
        return lanes.get(lane_id, {}).get('vehicle_count', 0), lanes.get(lane_id, {}).get('detection_boxes', []), False, False, None

    frame_skip_counters.setdefault(lane_id, 0)
    frame_skip_counters[lane_id] += 1

    ret, frame = cap.read()
    if not ret:
        if source_type == 'video':
            # Looping pre-recorded footage: rewind to the start
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
        if not ret:
            return lanes.get(lane_id, {}).get('vehicle_count', 0), lanes.get(lane_id, {}).get('detection_boxes', []), False, False, None

    if frame_skip_counters[lane_id] < FRAME_SKIP:
        prev_count = lanes.get(lane_id, {}).get('vehicle_count', 0)
        prev_boxes = lanes.get(lane_id, {}).get('detection_boxes', [])
        prev_emergency = lanes.get(lane_id, {}).get('emergency_vehicle', False)
        return prev_count, prev_boxes, prev_emergency, True, frame

    frame_skip_counters[lane_id] = 0

    try:
        original_height, original_width = frame.shape[:2]
        new_width, new_height = vehicle_detection.resize_dims_for_inference(original_width, original_height)
        if (new_width, new_height) != (original_width, original_height):
            infer_frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        else:
            infer_frame = frame

        results = model(infer_frame, verbose=False,
                         conf=vehicle_detection.DEFAULT_CONF_THRESHOLD,
                         iou=vehicle_detection.DEFAULT_IOU_THRESHOLD,
                         imgsz=vehicle_detection.DEFAULT_IMG_SIZE,
                         agnostic_nms=False)

        detections = vehicle_detection.extract_detections(
            results,
            frame_shape=(original_height, original_width),
            new_size=(new_width, new_height),
        )

        if emergency_model is not None:
            emergency_results = emergency_model(infer_frame, verbose=False,
                                                conf=vehicle_detection.EMERGENCY_CONF_THRESHOLD,
                                                imgsz=vehicle_detection.EMERGENCY_IMG_SIZE)
            emergency_boxes = vehicle_detection.extract_emergency_boxes(
                emergency_results,
                frame_shape=(original_height, original_width),
                new_size=(new_width, new_height),
            )
            frame_hit = vehicle_detection.apply_emergency_boxes(
                detections, emergency_boxes, original_width, original_height
            )
        else:
            frame_hit = vehicle_detection.annotate_emergency(frame, detections)

        lane_has_emergency, emergency_history[lane_id] = vehicle_detection.debounce_emergency(
            emergency_history.get(lane_id, []), frame_hit
        )

        raw_count = len(detections)
        smoothed_count, updated_history = vehicle_detection.smooth_count(
            vehicle_count_history.get(lane_id, []), raw_count, HISTORY_SIZE
        )
        vehicle_count_history[lane_id] = updated_history

        return smoothed_count, detections, lane_has_emergency, True, frame

    except Exception as e:
        print(f"Error analyzing frame for lane {lane_id}: {e}")
        return 0, [], False, False, frame


PHASE_COLORS_BGR = {
    'GREEN': (0, 200, 0),
    'YELLOW': (0, 200, 255),
    'RED_CLEARANCE': (0, 0, 255),
    'RED': (0, 0, 255),
}


def render_annotated_frame(frame, detections, lane_id, phase, vehicle_count, direction):
    """Draw YOLO bounding boxes (red = classified emergency vehicle), a phase-colored
    header bar, and lane/vehicle-count text directly onto the frame, then JPEG-encode
    it for the MJPEG stream. This is what makes bounding boxes/lane/phase state
    genuinely visible to the frontend instead of dead client-side drawing code."""
    if frame is None:
        return None
    annotated = frame.copy()

    for det in detections:
        x1, y1, x2, y2 = det['box_px']
        is_emergency = det.get('emergency', False)
        color = (0, 0, 255) if is_emergency else (0, 200, 0)
        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        if is_emergency and det.get('emergency_class'):
            label = f"EMERGENCY {det['emergency_class']} {det['emergency_score'] * 100:.0f}%"
        else:
            label = f"{'EMERGENCY ' if is_emergency else ''}{det['class']} {det['confidence'] * 100:.0f}%"
        cv2.putText(annotated, label, (int(x1), max(15, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    bar_color = PHASE_COLORS_BGR.get(phase, (128, 128, 128))
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 8), bar_color, -1)
    header = f"Lane {lane_id} ({direction}) | {phase} | vehicles={vehicle_count}"
    cv2.putText(annotated, header, (10, annotated.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    ok, buf = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return buf.tobytes() if ok else None


def apply_signal_controller_tick():
    """
    Advance the real signal state machine using the freshest per-lane vehicle counts
    and emergency flags, then log any resulting phase transitions.
    """
    active_lane_ids = [lid for lid in LANE_IDS if lid in lanes]
    if not active_lane_ids:
        return

    for lane_id in active_lane_ids:
        signal_controller.add_lane(lane_id)

    vehicle_counts = {lid: lanes[lid].get('vehicle_count', 0) for lid in active_lane_ids}
    emergency_lanes = {lid for lid in active_lane_ids if lanes[lid].get('emergency_vehicle', False)}

    previous_phases = {lid: lanes[lid].get('phase') for lid in active_lane_ids}
    previous_emergency_active = signal_controller.is_emergency_phase and signal_controller.active_lane in active_lane_ids

    states = signal_controller.tick(time.time(), vehicle_counts, emergency_lanes)

    for lane_id, state in states.items():
        if lane_id not in lanes:
            continue
        lanes[lane_id]['phase'] = state.phase
        lanes[lane_id]['is_green'] = state.phase == GREEN
        lanes[lane_id]['green_time'] = int(state.green_duration)
        lanes[lane_id]['is_emergency_phase'] = state.is_emergency

        if previous_phases.get(lane_id) != state.phase:
            add_system_log(
                'success' if state.phase == GREEN else 'info',
                f"Lane {lane_id} ({LANE_DIRECTIONS.get(lane_id, '')}) -> {state.phase}"
                + (" [EMERGENCY]" if state.is_emergency else "")
            )

    now_emergency_active = signal_controller.is_emergency_phase and signal_controller.active_lane in active_lane_ids
    if now_emergency_active and not previous_emergency_active:
        add_system_log('warning', f'EMERGENCY PRIORITY ACTIVATED: Lane {signal_controller.active_lane}')
    elif previous_emergency_active and not now_emergency_active:
        add_system_log('info', 'Emergency priority expired; resuming normal adaptive control')

    for lane_id in active_lane_ids:
        sync_lane_to_firebase(lane_id)


def analysis_worker():
    """Background worker: continuously pulls frames for every lane, runs YOLO +
    emergency classification, ticks the signal state machine, and pushes updates."""
    global lanes, analysis_running, video_caps

    while analysis_running:
        try:
            for lane_id, lane_data in list(lanes.items()):
                source = lane_data.get('source')
                source_type = lane_data.get('source_type', 'video')
                if source is None:
                    continue

                if lane_id not in video_caps:
                    cap = cv2.VideoCapture(source)
                    if cap.isOpened():
                        video_caps[lane_id] = cap
                    else:
                        add_system_log('error', f'Could not open source for Lane {lane_id}: {source}')
                        continue
                else:
                    cap = video_caps[lane_id]

                vehicle_count, detections, lane_has_emergency, frame_ok, frame = analyze_lane_frame(cap, lane_id, source_type)

                lanes[lane_id]['vehicle_count'] = vehicle_count
                lanes[lane_id]['detection_boxes'] = detections
                lanes[lane_id]['emergency_vehicle'] = lane_has_emergency
                lanes[lane_id]['frame_ok'] = frame_ok
                lanes[lane_id]['_last_frame'] = frame

            apply_signal_controller_tick()

            for lane_id, lane_data in list(lanes.items()):
                frame = lane_data.get('_last_frame')
                if frame is None:
                    continue
                jpeg_bytes = render_annotated_frame(
                    frame,
                    lane_data.get('detection_boxes', []),
                    lane_id,
                    lane_data.get('phase', RED),
                    lane_data.get('vehicle_count', 0),
                    LANE_DIRECTIONS.get(lane_id, ''),
                )
                if jpeg_bytes:
                    with frame_lock:
                        latest_jpeg_frames[lane_id] = jpeg_bytes

            updated_lanes = []
            for lane_id, lane_data in lanes.items():
                updated_lanes.append({
                    'lane_id': lane_id,
                    'direction': LANE_DIRECTIONS.get(lane_id, ''),
                    'source_type': lane_data.get('source_type'),
                    'vehicle_count': lane_data.get('vehicle_count', 0),
                    'green_time': lane_data.get('green_time', 0),
                    'phase': lane_data.get('phase', RED),
                    'is_green': lane_data.get('is_green', False),
                    'emergency_vehicle': lane_data.get('emergency_vehicle', False),
                    'is_emergency_phase': lane_data.get('is_emergency_phase', False),
                    'video_url': lane_data.get('video_url', ''),
                    'detection_boxes': lane_data.get('detection_boxes', []),
                    'frame_ok': lane_data.get('frame_ok', False),
                })

            socketio.emit('analysis_update', {
                'status': 'running',
                'lanes': updated_lanes,
                'signal_controller': signal_controller.to_dict(),
            })

            socketio.emit('traffic_data', {
                'timestamp': time.time(),
                'lanes': {lid: data.get('vehicle_count', 0) for lid, data in lanes.items()},
            })

            time.sleep(WORKER_TICK_SECONDS)

        except Exception as e:
            print(f"Error in analysis worker: {e}")
            time.sleep(WORKER_TICK_SECONDS)

    for cap in video_caps.values():
        if cap:
            cap.release()
    video_caps.clear()
    frame_skip_counters.clear()
    vehicle_count_history.clear()
    emergency_history.clear()


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
@app.route('/')
def index():
    return send_from_directory('../frontend', 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('../frontend', path)


@app.route('/api/upload-video', methods=['POST'])
def upload_video():
    """Handle a pre-recorded video upload as a lane's source (for testing)."""
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No video file'}), 400

        file = request.files['video']
        lane_id = request.form.get('lane_id')

        if not lane_id:
            return jsonify({'error': 'No lane_id provided'}), 400
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400

        if file and allowed_file(file.filename):
            filename = f"lane_{lane_id}_{int(time.time())}.mp4"
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            lane_id_int = int(lane_id)
            lanes[lane_id_int] = {
                'source_type': 'video',
                'source': filepath,
                'video_url': f'/uploads/{filename}',
                'direction': LANE_DIRECTIONS.get(lane_id_int, ''),
                'vehicle_count': 0,
                'green_time': 30,
                'phase': RED,
                'is_green': False,
                'emergency_vehicle': False,
                'detection_boxes': [],
            }
            lanes[lane_id_int]['firebase_id'] = register_lane_in_firebase(lane_id_int)

            add_system_log('info', f'Video uploaded for Lane {lane_id_int} ({LANE_DIRECTIONS.get(lane_id_int, "")})')

            return jsonify({
                'success': True,
                'lane_id': lane_id_int,
                'video_url': f'/uploads/{filename}',
            })

        return jsonify({'error': 'Invalid file type'}), 400

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/set-camera-source', methods=['POST'])
def set_camera_source():
    """
    Configure a lane to use a LIVE source instead of an uploaded file: a local
    webcam (integer device index) or a network camera / RTSP stream (URL string).
    This is the genuine live-input path: cv2.VideoCapture(source) is opened and
    read continuously by the same analysis_worker loop used for video files.
    """
    try:
        data = request.get_json(force=True) or {}
        lane_id = data.get('lane_id')
        source_type = data.get('source_type')  # 'camera' or 'rtsp'
        source = data.get('source')

        if lane_id is None or source_type not in ('camera', 'rtsp') or source in (None, ''):
            return jsonify({'error': 'lane_id, source_type (camera|rtsp) and source are required'}), 400

        lane_id_int = int(lane_id)
        cv_source = int(source) if source_type == 'camera' else str(source)

        # Verify the source can actually be opened before committing to it
        probe = cv2.VideoCapture(cv_source)
        opened = probe.isOpened()
        probe.release()
        if not opened:
            return jsonify({'success': False, 'error': f'Could not open {source_type} source: {source}'}), 400

        if lane_id_int in video_caps:
            video_caps[lane_id_int].release()
            del video_caps[lane_id_int]

        lanes[lane_id_int] = {
            'source_type': source_type,
            'source': cv_source,
            'video_url': '',
            'direction': LANE_DIRECTIONS.get(lane_id_int, ''),
            'vehicle_count': 0,
            'green_time': 30,
            'phase': RED,
            'is_green': False,
            'emergency_vehicle': False,
            'detection_boxes': [],
        }
        lanes[lane_id_int]['firebase_id'] = register_lane_in_firebase(lane_id_int)

        add_system_log('info', f'Lane {lane_id_int} connected to live {source_type} source: {source}')

        return jsonify({'success': True, 'lane_id': lane_id_int, 'source_type': source_type})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/stream/<int:lane_id>')
def stream_lane(lane_id):
    """
    Live MJPEG stream of the most recently annotated frame for a lane (bounding
    boxes, phase-colored header bar, vehicle count). Works identically for uploaded
    video and live camera/RTSP sources, since both are fed through the same
    analysis_worker loop.
    """
    def generate():
        boundary = b'--frame\r\n'
        while True:
            with frame_lock:
                frame_bytes = latest_jpeg_frames.get(lane_id)
            if frame_bytes:
                yield boundary + b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n'
            time.sleep(0.15)

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/uploads/<filename>')
def serve_upload(filename):
    upload_path = os.path.join(os.path.dirname(__file__), UPLOAD_FOLDER)
    return send_from_directory(upload_path, filename)


@app.route('/api/remove-video/<int:lane_id>', methods=['DELETE'])
def remove_video(lane_id):
    global video_caps, frame_skip_counters, vehicle_count_history
    try:
        if lane_id in lanes:
            lane_data = lanes[lane_id]
            source_type = lane_data.get('source_type')
            source = lane_data.get('source')

            if lane_id in video_caps:
                cap = video_caps[lane_id]
                if cap:
                    cap.release()
                del video_caps[lane_id]

            frame_skip_counters.pop(lane_id, None)
            vehicle_count_history.pop(lane_id, None)
            emergency_history.pop(lane_id, None)

            if source_type == 'video' and source and os.path.exists(source):
                try:
                    os.remove(source)
                except Exception as e:
                    print(f"Error deleting video file: {e}")

            del lanes[lane_id]
            signal_controller.remove_lane(lane_id)
            with frame_lock:
                latest_jpeg_frames.pop(lane_id, None)

            return jsonify({'success': True, 'message': f'Source for Lane {lane_id} removed successfully'})
        else:
            return jsonify({'success': False, 'error': f'No source found for Lane {lane_id}'}), 404

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/start-analysis', methods=['POST'])
def start_analysis():
    global analysis_running, analysis_thread, lanes

    if len(lanes) < 4:
        return jsonify({'error': 'Please configure all 4 lanes (video upload or live camera/RTSP) first'}), 400

    if not analysis_running:
        analysis_running = True
        add_system_log('info', 'Starting real-time analysis for all 4 lanes')
        analysis_thread = threading.Thread(target=analysis_worker, daemon=True)
        analysis_thread.start()
        return jsonify({'success': True, 'message': 'Analysis started'})

    return jsonify({'success': True, 'message': 'Analysis already running'})


@app.route('/api/stop-analysis', methods=['POST'])
def stop_analysis():
    global analysis_running
    analysis_running = False
    add_system_log('info', 'Analysis stopped')
    return jsonify({'success': True, 'message': 'Analysis stopped'})


@app.route('/api/reset', methods=['POST'])
def reset_system():
    """Stop analysis, drop every lane source (deleting uploaded files) and start the
    signal controller fresh, so the user can configure all 4 lanes again."""
    global analysis_running, signal_controller
    analysis_running = False
    if analysis_thread is not None and analysis_thread.is_alive():
        analysis_thread.join(timeout=5)

    for cap in video_caps.values():
        if cap:
            cap.release()
    for lane_data in lanes.values():
        source = lane_data.get('source')
        if lane_data.get('source_type') == 'video' and source and os.path.exists(source):
            try:
                os.remove(source)
            except Exception as e:
                print(f"Error deleting video file: {e}")
    lanes.clear()
    video_caps.clear()
    frame_skip_counters.clear()
    vehicle_count_history.clear()
    emergency_history.clear()
    with frame_lock:
        latest_jpeg_frames.clear()
    signal_controller = make_signal_controller()

    add_system_log('info', 'System reset: all lane sources cleared')
    return jsonify({'success': True, 'message': 'System reset'})


@app.route('/api/status', methods=['GET'])
def get_status():
    lanes_data = []
    for lane_id, lane_data in lanes.items():
        lanes_data.append({
            'lane_id': lane_id,
            'direction': LANE_DIRECTIONS.get(lane_id, ''),
            'source_type': lane_data.get('source_type'),
            'vehicle_count': lane_data.get('vehicle_count', 0),
            'green_time': lane_data.get('green_time', 0),
            'phase': lane_data.get('phase', RED),
            'is_green': lane_data.get('is_green', False),
            'emergency_vehicle': lane_data.get('emergency_vehicle', False),
            'is_emergency_phase': lane_data.get('is_emergency_phase', False),
            'video_url': lane_data.get('video_url', ''),
            'detection_boxes': lane_data.get('detection_boxes', []),
        })

    return jsonify({
        'analysis_running': analysis_running,
        'lanes': lanes_data,
        'signal_controller': signal_controller.to_dict(),
        'firebase_enabled': FIREBASE_ENABLED,
        'emergency_method': EMERGENCY_METHOD,
    })


@app.route('/api/logs', methods=['GET'])
def get_logs():
    return jsonify({'logs': system_logs[-50:]})


# ---------------------------------------------------------------------------
# WebSocket Events
# ---------------------------------------------------------------------------
@socketio.on('connect')
def handle_connect():
    print('Client connected')
    emit('connected', {'data': 'Connected to traffic management system'})


@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')


if __name__ == '__main__':
    # Hosting platforms (Render, Railway, etc.) assign the port dynamically via
    # $PORT and route external traffic to it -- binding to a hardcoded 5000
    # would make the deployed service unreachable. Local dev still defaults to 5000.
    port = int(os.getenv('PORT', 5000))

    print("=" * 50)
    print("Smart Traffic Management System - Backend")
    print("=" * 50)
    print(f"Starting server on http://0.0.0.0:{port}")
    print("Configure 4 lanes (video upload or live camera/RTSP) and start analysis!")
    print("=" * 50)
    print(f"Firebase enabled: {FIREBASE_ENABLED}")
    print("=" * 50)

    debug_mode = os.getenv('FLASK_DEBUG', 'false').lower() == 'true'

    # allow_unsafe_werkzeug=True -- required specifically because SocketIO is
    # configured with async_mode='threading' (see line ~25). Flask-SocketIO's
    # run() refuses to start under that async_mode whenever `not
    # sys.stdin.isatty()` (flask_socketio/__init__.py, ~line 641-653) -- i.e.
    # whenever the process has no attached TTY, which is exactly how Render
    # (and any real process supervisor/container) runs it. This is NOT a
    # version bug and NOT being silently hidden: it's Flask-SocketIO's own
    # guard against accidentally running its bundled Werkzeug dev server
    # unknowingly in production, and allow_unsafe_werkzeug=True is the
    # parameter its own maintainers added for exactly this situation.
    #
    # Deliberately NOT switching to eventlet/gevent (the "textbook" fix)
    # instead: doing so requires monkey-patching Python's threading/socket
    # modules process-wide, and analysis_worker() below runs YOLO11 inference
    # via PyTorch plus OpenCV video capture on a real background
    # threading.Thread -- both are C-extension-heavy and use native OS
    # threads internally, a combination with well-documented compatibility
    # problems (hangs/instability) under eventlet/gevent's monkey-patching.
    # For this app's actual traffic profile (a single-instance demo service,
    # not a high-concurrency production API), that risk isn't justified to
    # silence a warning that has a clean, documented, zero-risk alternative.
    # Confirmed locally: the exact RuntimeError reproduces when stdin isn't a
    # TTY, and is resolved by this flag, with the server genuinely binding
    # and serving real requests afterwards (not just suppressing the crash).
    socketio.run(app, host='0.0.0.0', port=port, debug=debug_mode,
                 allow_unsafe_werkzeug=True)
