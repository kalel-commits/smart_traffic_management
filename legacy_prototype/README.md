# Legacy prototype (not used by the running application)

The files in this folder (`main.py`, `road.py`, `detection.py`, `ai_model.py`) are an earlier, standalone prototype that predates the
current Flask application in `backend/app.py`. They are **not imported by, or
required by, the running system** -- `backend/app.py` is the real entry point
(start it with `python backend/app.py` or `python run.py` from the project root).

They are kept here only for reference and are isolated out of the main project
tree so they can't be mistaken for live code:

- `main.py` / `road.py` drove a console-only traffic simulation against Firebase,
  with a **randomly simulated** ("0.5% chance per tick") emergency vehicle flag --
  not real detection.
- `detection.py` / `ai_model.py` used `ultralytics.solutions.ObjectCounter` and
  checked for YOLO class names `"cops"`, `"ambulance"`, `"fire truck"`. Those
  classes **do not exist** in the pretrained `yolo11n.pt` COCO weights this
  project uses (verified: the model's 80 classes contain no emergency-vehicle
  category), so that check could never fire even if this script were wired up.
  It also posted to `/api/ai/update`, an endpoint the Flask app never defined.

The real, working implementations of everything these scripts attempted --
YOLO11 vehicle detection, a genuine (pixel-based, not name-based) emergency
vehicle classifier, and an adaptive signal state machine -- live in
`backend/vehicle_detection.py`, `backend/emergency_detector.py`, and
`backend/signal_controller.py`, all wired together in `backend/app.py`.
