# CROSSCUE
### AI-Powered Predictive Pedestrian and Two-Wheeler Safety System
**Tagline:** *Predict the Danger. Warn Before the Collision.*  
**Hackathon Theme:** Protecting Two-Wheeler Riders and Pedestrians (Road Safety Hackathon 2027)

---

## 1. Project Overview
CrossCue is a complete, software-only AI roadside safety monitoring prototype designed to run on an ordinary laptop using recorded traffic videos or an optional webcam—with zero specialized hardware or paid cloud APIs.

## 2. Problem Statement
At uncontrolled pedestrian crossings, bus stops, and busy market roads, pedestrians and approaching two-wheelers frequently enter conflicting paths. Most of these locations lack affordable infrastructure capable of identifying developing trajectory conflicts early enough to warn road users before a collision occurs.

## 3. Proposed Solution
CrossCue transforms any standard video feed into an intelligent roadside safety monitor:
1. **Detects** pedestrians, motorcycles, bicycles, cars, buses, and trucks using pretrained YOLO weights.
2. **Tracks** persistent identities and short trajectory histories across frames using ByteTrack.
3. **Evaluates** a user-configurable **Virtual Pedestrian Crossing Zone** for pedestrian entry and vehicle approach.
4. **Predicts** developing crossing conflicts using explainable movement-based kinematics (closing speed, trajectory intersection/CPA, image-space TTC, and sequential PET).
5. **Activates** a **Virtual Roadside Warning Beacon** (`GREEN` / `AMBER` / `RED`) with optional local audible alerts and cooldown protection.
6. **Logs & Visualizes** predicted risk events in SQLite with interactive Plotly analytics, image-space hotspot maps, CSV export, and downloadable Markdown safety reports.

---

## 4. System Architecture
```
CrossCue/
├── app.py                     # Main Streamlit 10-page dashboard entrypoint
├── config.py                  # Central configuration, RiskConfig thresholds, visual palette
├── requirements.txt           # Python dependencies
├── yolo11n.onnx / yolov8n.onnx# Pretrained COCO YOLO weights (ONNX CPU-ready)
├── modules/
│   ├── video_input.py         # MP4/AVI/MOV uploads, sample videos, optional webcam, resizing
│   ├── detection.py           # Pretrained YOLO detector (ONNX Runtime + Ultralytics PyTorch)
│   ├── tracking.py            # ByteTrack persistent ID tracking, trajectories & kinematics
│   ├── crossing_zone.py       # Configurable normalized polygon/rectangle crossing zone
│   ├── risk_analysis.py       # Explainable movement-based conflict prediction engine
│   ├── warning_system.py      # Virtual GREEN/AMBER/RED warning beacon + optional audio
│   ├── analytics.py           # Session telemetry, Plotly charts, hotspot map, MD report
│   └── database.py            # SQLite persistence, deduplication, filtering & CSV export
├── dashboard/
│   ├── styles.py              # Dark-navy theme CSS & KPI cards
│   ├── overview.py            # Overview page
│   ├── monitoring.py          # Live Monitoring, Video Analysis, Object Detection, Conflict Prediction, Warning System
│   ├── analytics_page.py      # Safety Analytics page
│   ├── event_history.py       # Event History SQLite browser & exporter
│   └── settings.py            # Settings & About CrossCue pages
├── data/sample_videos/        # Included sample traffic clip
├── assets/                    # Brand logo SVG
├── logs/                      # SQLite event database (crosscue_events.db)
└── tests/                     # Automated pytest suite (Scenarios 1-6 + DB/tracking/detection)
```

---

## 5. Technology Stack
- **Python 3.12** (compatible with Python 3.11+)
- **YOLO (YOLO11n / YOLOv8n COCO pretrained)** via **ONNX Runtime** (default Windows CPU-safe runtime) and **Ultralytics** (PyTorch/CUDA when permitted by host policy)
- **ByteTrack** multi-object tracking (Ultralytics ByteTrack + SciPy Kalman-IoU ByteTrack engine)
- **OpenCV** (`opencv-python`) for video decoding, resizing, polygon testing, and frame overlays
- **Streamlit** for the 10-page interactive dark-navy web dashboard
- **Plotly**, **Pandas**, **NumPy**, **SciPy**, **Pillow** for calculations and interactive charts
- **SQLite** for persistent conflict-event logging

---

## 6. Installation Steps
1. Open a terminal inside the `cross` project directory.
2. Install required dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Ensure pretrained weights (`yolo11n.onnx` or `yolov8n.onnx`) are present in the project root (included in workspace; or select `.pt` weights if PyTorch DLLs are permitted on your machine).

---

## 7. How to Launch
Run the Streamlit dashboard with:
```powershell
python -m streamlit run app.py
```
Then open the local URL printed in the terminal (typically `http://localhost:8501`).

---

## 8. How to Use CrossCue
### Uploading Videos or Connecting a Webcam
1. Navigate to **Live Monitoring** or **Video Analysis**.
2. Expand **Video / Camera Input Source**.
3. Choose **Sample Traffic Video**, **Upload Video File (MP4, AVI, MOV)**, or **Laptop Webcam**.
4. Press **Start / Resume** (or **Run Batch Analysis** in **Video Analysis**) to begin real-time YOLO detection and ByteTrack tracking.

### Configuring the Virtual Crossing Zone
1. Navigate to **Conflict Prediction**.
2. Choose a **Preset Zone** (*Default Center Crosswalk*, *Wide Market Road*, *Bus Stop Approach*, *Compact Urban Junction*), **Custom Rectangle** sliders, or **Custom Polygon** coordinates in normalized `[0..1]` image space.
3. Click **Apply** and preview the live crossing zone overlay immediately.

### How Risk Prediction Works
CrossCue evaluates each `(pedestrian, vehicle)` pair using transparent, configurable thresholds (`RiskConfig`):
- **Relative Distance & Closing Speed:** Measures normalized image-space separation and whether the pair is closing or moving apart.
- **Trajectory Intersection & CPA:** Projects constant-velocity paths up to the forecast horizon to compute Closest Point of Approach (`min_sep`) and **image-space TTC**.
- **Crossing-Zone Context:** Detects pedestrian entry (`foot_point` inside zone) and vehicle trajectory approach toward the zone.
- **Sequential PET:** Measures Post-Encroachment Time when a pedestrian and vehicle occupy the crossing zone sequentially with insufficient temporal separation.
- **Two-Wheeler Priority & Safeguards:** Motorcycles and bicycles receive a slight configurable modifier (`1.12x`, capped at `1.0`), temporal smoothing suppresses flickering, cooldowns prevent duplicate spam, and **proximity alone without converging movement or zone conflict never triggers a HIGH warning**.

### How Warnings Work
- **GREEN (`LOW`):** Normal condition; no meaningful conflict predicted.
- **AMBER (`MEDIUM`):** Caution; potential conflict conditions developing.
- **RED (`HIGH`):** Potential crossing conflict predicted; activates flashing visual beacon and optional local Windows beep (toggleable via **Mute Beacon Audio**).

### Exporting Reports & Data
- In **Safety Analytics**: download **Conflict Events (CSV)**, **Frame Telemetry (CSV)**, and the **Safety Report (Markdown)**.
- In **Event History**: filter SQLite events by date range, severity (`LOW`, `MEDIUM`, `HIGH`), vehicle class, and video source, then export filtered CSVs.

---

## 9. Running Automated Tests
Execute the full automated test suite:
```powershell
python -m pytest -v
```
Tests verify video/webcam validation, real YOLO detections, ByteTrack ID persistence and occlusion handling, Scenarios 1–6, crossing-zone geometry, TTC/PET scoring, warning activation, SQLite deduplication, and CSV/Markdown exports.

---

## 10. Limitations & Scientific Disclaimers
- **Uncalibrated Image Space:** Distances are normalized fractions of frame diagonal (or pixels), not real-world meters; velocities are not real-world km/h.
- **Heuristic Risk Scores:** Risk scores `[0..1]` are explainable indicators, not validated crash probabilities.
- **First-Order TTC/PET Estimates:** Assume constant velocity over short horizons and are affected by camera perspective and occlusion.
- **Predicted Conflicts ≠ Accidents:** Logged events represent AI-predicted crossing conflicts, never confirmed collisions.

## 11. Future Improvements
- Optional planar homography calibration using known crosswalk dimensions to estimate real-world meters and km/h.
- Multi-camera intersection fusion and edge NPU deployment (Jetson / OpenVINO).
- Adaptive learning of site-specific pedestrian crossing desire lines.

---

## 12. Hackathon Demonstration Guide (3-Minute Judge Pitch)
1. **Start on Overview:** Show system status (`yolo11n.onnx` ready on CPU), the CrossCue architecture, and the Virtual Roadside Beacon.
2. **Open Live Monitoring:** Load `person_bicycle_car_sample.mp4` (or upload a local crossing clip with motorcycles/pedestrians) and click **Start / Resume**. Point out real YOLO bounding boxes, persistent ByteTrack IDs, trajectory trails, and the Virtual Crossing Zone.
3. **Show Conflict Prediction:** Switch to **Conflict Prediction**, adjust the Virtual Crossing Zone to fit the road geometry, and highlight the plain-English explanations (`TTC`, `PET`, closing speed, and why non-converging road users stay `LOW`).
4. **Show Warning System & Analytics:** Open **Warning System** (demonstrate mute/cooldown/test tone), then **Safety Analytics** to show Plotly timelines, image-space conflict hotspots, and one-click CSV + Markdown report export.
