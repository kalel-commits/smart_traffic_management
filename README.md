# Smart Adaptive Traffic Management System

Counts vehicles per lane from live video with YOLO11 and runs a four-approach intersection on an adaptive signal state machine, with priority for emergency vehicles.

![Dashboard: four lanes analysed live; an ambulance is detected on Lane 4, Lane 3 goes yellow then all-red, and Lane 4 gets an emergency green](docs/demo.gif)

*Four sample traffic clips running live. The ambulance on Lane 4 is detected by the trained model, Lane 3 goes through yellow and all-red, then Lane 4 gets an emergency green. Sped up slightly.*

---

## Features

- **Vehicle detection per lane.** YOLO11 (`yolo11n.pt`) detects vehicles frame by frame from an uploaded video or a live webcam/RTSP stream. Only vehicle classes count, and counts are smoothed over recent frames.
- **Four-approach intersection.** Each of the 4 lanes is one approach (North/East/South/West) with its own feed. One shared controller decides which lane is green.
- **Adaptive signal state machine.** Green time is `15 s + 1.5 s × vehicles`, kept between 10 s and 90 s. Every change passes through YELLOW (3 s) and an all-red clearance (2 s). Only one lane is ever green or yellow at a time.
- **Emergency-vehicle detection with a self-trained model.** A YOLO11n model fine-tuned in this repo (`models/emergency_yolo11n.pt`) detects ambulances, fire trucks and police cars. Its boxes are matched to the vehicle boxes by IoU, and a lane is flagged only when 2 of the last 3 analysed frames agree. If the weights are missing, the app falls back to the original HSV light-bar heuristic. See [Emergency model](#emergency-model).
- **Emergency-vehicle priority.** A lane with an emergency vehicle takes over only after the current lane has had its minimum green, goes through the same yellow and all-red phases, and is capped at 45 s.
- **Live dashboard.** Annotated MJPEG video per lane (boxes, phase and count drawn on the server), phase and emergency indicators, charts and system logs, all pushed over WebSocket.
- **Optional Firebase.** If credentials are set, lane state is synced to Firestore. Without them the app runs normally.

---

## Quick start

Requirements: Python 3.11+ and a modern browser.

```bash
pip install -r requirements.txt
python backend/app.py          # or: python run.py
```

Open http://localhost:5000, give each of the 4 lanes a video (or a camera index / RTSP URL), then click **Start Analysis**.

**Firebase (optional):** follow `FIREBASE_SETUP_INSTRUCTIONS.md` and set `FIREBASE_CREDENTIALS_PATH` in a `.env` file. Never commit the credentials file.

**Docker:**

```bash
docker build -t smart-traffic .
docker run -p 5000:5000 smart-traffic
```

The image installs CPU-only PyTorch and bakes in the YOLO weights.

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover vehicle-class filtering (including a real-model test with `yolo11n.pt`), the trained emergency model (class names, no false alarm on an ordinary bus, detection on held-out ambulances), emergency box matching and debouncing, the HSV fallback classifier, the signal state machine (density selection, min/max green, yellow, all-red, no conflicting greens, emergency preemption and cap), the Firebase layer, the Flask API end to end, and that the frontend and backend use the same WebSocket events.

---

## How it works

```
video / camera / RTSP ──► YOLO11 (every 3rd frame) ──► vehicle boxes per lane
                                                         │
  emergency YOLO11n (ambulance/fire/police) ◄─┘  matched by IoU ≥ 0.3,
                                       │         2-of-3 frame debounce
           counts + emergency flags ──► SignalController.tick() every 0.5 s
                                       │
              GREEN ─► YELLOW ─► RED_CLEARANCE ─► next lane GREEN
                                       │
                 WebSocket updates + MJPEG streams ──► dashboard
```

The next green lane is the emergency lane if there is one, otherwise the lane with the most vehicles.

---

## Emergency model

The original project used someone else's pretrained model. This one was trained here from COCO-pretrained `yolo11n.pt`, on an RTX 4050 laptop GPU (80 epochs, about 1.9 h). Everything needed to reproduce it is in `training/`.

**Data.** Four public Roboflow Universe datasets (all CC BY 4.0) were merged into 3 classes, plus 3,300 ordinary bus, truck, car and motorbike photos from COCO train2017 as hard negatives. COCO images whose captions mention an ambulance, police car or fire truck were left out. Near-duplicate images were removed across splits with a perceptual hash, so no test image has a near-copy in training.

| Split | Images | With no emergency vehicle |
|---|---|---|
| train | 6,255 | 2,686 |
| val | 913 | 340 |
| test | 786 | 368 |

**Results** (held-out test split, threshold 0.5; numbers from `training/results/metrics.json`):

| | Trained model | HSV heuristic |
|---|---|---|
| Image-level precision | **0.988** | 0.452 |
| Image-level recall | **0.971** | 0.215 |
| False alarms on ordinary traffic (764 COCO val2017 vehicle photos, never seen in training) | **0.4%** (3) | 30.5% (233) |

Box-level test mAP50 is 0.902 (ambulance 0.967, fire truck 0.952, police 0.788). Police is the weakest class because it has the fewest examples. Inference adds about 30 ms per frame on the GPU and 150 ms on CPU.

**Why hard negatives.** The first version, trained without them, scored just as well on its own test split but flagged **30.6%** of ordinary COCO traffic photos as emergencies: buses as ambulances, red trucks as fire trucks. Almost every training image contained an emergency vehicle, so it had learned "large vehicle = emergency". Adding the negatives brought that to 0.4% on the same 764 images, with no loss of recall. The 3 remaining false alarms are a white-and-green bus, a white metro train (both called ambulance) and a blue motorcycle (called police).

**Reproduce:**

```bash
pip install -r requirements-dev.txt
# put ROBOFLOW_API_KEY=... in .env (free account)
python training/download_data.py        # Roboflow datasets
python training/download_negatives.py   # COCO hard negatives (needs COCO 2017 annotations)
python training/build_dataset.py        # merge, relabel, dedupe, split
python training/train.py                # fine-tune on GPU 0
python training/evaluate.py             # writes training/results/metrics.json
cp training/runs/emergency/weights/best.pt models/emergency_yolo11n.pt
```

**Dataset credits (CC BY 4.0, via Roboflow Universe):** `shikha-eavtx/emergency_vehicle`, `university-of-bahrain-jo5ea/emergency-vehicles-det`, `christ-university-bangalore/ambulance-detection-jzo5g`, `yolo-abbyy/emergencyvehicledetectionnew`. Hard negatives and the false-alarm test set are from [COCO](https://cocodataset.org) (CC BY 4.0). The datasets are not redistributed in this repo.

---

## Project structure

```
smart_traffic_management/
├── backend/
│   ├── app.py                 # Flask + SocketIO server: routes, worker loop, wiring
│   ├── vehicle_detection.py   # YOLO11 result parsing, vehicle-class filtering, smoothing
│   ├── emergency_detector.py  # HSV light-bar classifier (fallback when no trained model)
│   └── signal_controller.py   # Signal state machine (GREEN/YELLOW/RED_CLEARANCE/RED)
├── docs/                      # demo.gif
├── frontend/                  # index.html, app.js, styles.css
├── models/                    # emergency_yolo11n.pt (trained here)
├── training/                  # data download, dataset build, train and evaluate scripts
├── database.py                # Firebase Firestore operations (optional)
├── legacy_prototype/          # Earlier standalone prototype, not used by the app
├── tests/                     # pytest suite
├── Dockerfile
└── requirements.txt / requirements-dev.txt
```

---

## API

- `POST /api/upload-video`: upload a test video for a lane
- `POST /api/set-camera-source`: connect a lane to a webcam (`source_type: "camera"`, `source: <index>`) or a stream (`source_type: "rtsp"`, `source: <url>`)
- `GET /api/stream/<lane_id>`: live annotated MJPEG stream for a lane
- `POST /api/start-analysis` / `POST /api/stop-analysis`: start or stop detection and signal control (needs all 4 lanes)
- `GET /api/status`: lane states, signal controller state, Firebase status and `emergency_method` (`trained_model` or `hsv_heuristic`)
- `GET /api/logs`: recent system logs

---

## Configuration

Defaults, set in `backend/app.py` and `backend/vehicle_detection.py`:

| Setting | Value |
|---|---|
| Port | `$PORT`, default 5000 |
| Detection | every 3rd frame, confidence 0.25, IoU 0.45, image size 832 |
| Green time | 15 s + 1.5 s per vehicle, min 10 s, max 90 s |
| Yellow / all-red | 3 s / 2 s |
| Emergency green | 20 s, hard cap 45 s |
| Emergency model | `models/emergency_yolo11n.pt` (override with `STMS_EMERGENCY_MODEL`), confidence 0.5, image size 640, matched to vehicles at IoU ≥ 0.3, lane flagged on 2 of the last 3 analysed frames |

---

## Known limitations

- **The emergency model learned from internet photos**, mostly of Indian, US and Gulf vehicles. Liveries from other countries, night scenes and heavy occlusion are under-represented, and police cars are the weakest class (test mAP50 0.79). It is not tested on real intersection CCTV.
- **A signature that never clears can take priority every cycle.** Each grant is still capped at 45 s, and conflicting greens are impossible, but there is no cooldown between cycles.
- **Live cameras were tested through the API only.** The camera/RTSP path uses the same pipeline as uploaded video but has not been run against a physical camera.
- **Firebase sync is tested against a fake Firestore**, not a live project.

---

## Troubleshooting

- **Videos not uploading:** use MP4, AVI, MOV, MKV or WebM, and check the server is running.
- **Analysis not starting:** all 4 lanes need a source.
- **Port in use:** set `PORT` to another value.
- **Firebase errors:** the app runs without Firebase. To enable it, check that `FIREBASE_CREDENTIALS_PATH` points to a valid service-account file.

---

## Licence

This project is licensed under the [GNU AGPL-3.0](LICENSE). The detection stack is built on [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. Ultralytics treats trained weights as derived works, so `models/emergency_yolo11n.pt` falls under the same terms. That is fine for an open-source project; closed-source commercial use would need an Ultralytics enterprise licence.
