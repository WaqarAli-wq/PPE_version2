# PPE Surveillance & Safety Audit System

An automated surveillance safety audit system built with **YOLOv8** and **ByteTrack** for tracking and auditing the 3 mandatory Personal Protective Equipment (**PPE**) categories:
1. **Hardhat / Helmet** (`H`)
2. **Full Sleeves** (`SL`): forearms covered by the uniform / boiler suit
3. **Work Gloves** (`GL`)

Each badge is `OK`, `NO`, or `?` (not visible from this angle).

---

## Architecture & How It Works

* **ByteTrack Tracking**: Each worker is assigned a persistent tracking ID (e.g., `ID: #1`, `ID: #2`) across video frames.
* **Helmet Detection**: Uses fine-tuned YOLOv8 PPE detection with spatial matching in the head region.
* **Full Sleeves Check**: Pose-guided forearm analysis (elbow $\rightarrow$ wrist) checks for bare skin. A safety vest is still detected and drawn, but it does **not** replace full sleeves.
* **Glove Check**: A glove detection, or pose-guided wrist patches checked for bare skin.
* **Compliance Standard**:
  $$\text{Compliant} = \text{Helmet} \land \text{Full Sleeves} \land \text{Gloves}$$
  * **`[SAFE]` (Green)**: all 3 items seen and OK.
  * **`[VIOLATION]` (Red)**: any item seen and missing.
  * **`[UNKNOWN]` (Amber)**: nothing missing, but an item is hidden at this angle (e.g. arms behind the body).

---

## Project Structure

```
├── models/
│   ├── ppe_construction_yolov8.pt  # Fine-tuned PPE weights (Hardhat, Vest, Gloves)
│   ├── yolov8n-pose.pt             # Pose model for sleeve & hand keypoint inspection
│   └── yolov8n.pt                  # ByteTrack person detector & tracker
├── src/
│   ├── detector.py                 # Primary PPE object detector (HEIC & RGB)
│   ├── pose_analyzer.py           # Pose-guided sleeve, glove, and uniform analyzer
│   ├── tracker.py                  # ByteTrack tracking & 3-class status fusion
│   └── visualizer.py               # HUD overlay & 3-badge visualizer
├── PPE_PICS/                       # Photos (.HEIC, .jpg, .png)
├── PPE_VIDS/                       # Surveillance videos (.MOV, .mp4)
├── outputs/
│   ├── annotated_images/           # Output audited images
│   └── annotated_videos/           # Output tracked surveillance videos
├── detect_images.py                # Image folder detection CLI
└── track_video.py                  # Video tracking CLI
```

---

## Desktop app

```bash
python app.py
```

* **+ Add camera**: laptop/USB webcam (number, `0` = built-in), IP camera by RTSP (`rtsp://...`) or HTTP/MJPEG (`http://...`, e.g. a phone running an IP-camera app), or a video file. Cameras are saved in `config/cameras.json` and come back on restart.
* **Upload video**: process a recorded video. The annotated result is saved to `outputs/annotated_videos/<name>_processed.mp4`.
* **Per-camera features** (⚙): choose one or more features for each camera. Available now: PPE check. Number plates and virtual fence are listed as "coming soon".
* **Tile buttons**: – minimise (restore from the bar at the bottom), ⛶ full screen (Esc or double-click to exit), ✕ remove.
* **Alerts panel**: a PPE violation that lasts about 1 second raises one alert per person, with a snapshot. **False alarm** dismisses it and stops alerts for that person (shown grey on screen). **Confirm** records it as real. Every alert and decision is logged in `outputs/alerts_log.csv`, with snapshots in `outputs/alert_snapshots/`.
* Live cameras always show the newest frame (frames are skipped while detection runs, so there's no growing delay). Uploaded videos process every frame.

Adding a feature later: subclass `Feature` in `src/features.py`, set `available = True`, and register it in `FEATURES`. The UI picks it up automatically.

## Usage (command line)

### 1. Image Detection
Run PPE detection on images in `PPE_PICS`:
```bash
python detect_images.py --input PPE_PICS --output outputs/annotated_images --conf 0.25
```

### 2. Video Tracking with ByteTrack
Run tracking and safety audit on videos in `PPE_VIDS`:
```bash
python track_video.py --video PPE_VIDS/IMG_0475.MOV --output outputs/annotated_videos --max-frames 150
```
*(Omit `--max-frames` to process the entire video).*

Speed options:
| Flag | Default | Effect |
|---|---|---|
| `--ppe-every N` | 3 | Run PPE + pose checks every N frames; tracking still runs every frame. Each person's status is a majority vote of their last 5 checks, so it doesn't flicker. `1` = every frame (slowest). |
| `--imgsz` | 1280 | PPE model input size. Keep 1280 for small/distant workers; 640 is faster. |
| `--pose-imgsz` | 256 | Pose input size for person crops. 640 was the original (slower). |

Measured on a 6-thread CPU, 1080p site video with ~8 workers per frame (40 frames):
| Version | FPS |
|---|---|
| Original | 1.5 |
| New, `--ppe-every 1` | 3.3 |
| New, default (`--ppe-every 3`) | 6.7 |

The YOLOv8n person and pose weights (`models/yolov8n.pt`, `models/yolov8n-pose.pt`) download automatically on first run.
