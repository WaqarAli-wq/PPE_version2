# PPE Surveillance System, version 2

A desktop app that watches site video, tracks each worker and checks for a **helmet**, a **uniform** and **gloves**.
It is made for work uniforms used in Pakistan: the model is a YOLOv8n fine-tuned on images from our own site there, where
the uniform is a blue one-piece coverall. Ready-made PPE models look for fluorescent vests and miss it.

## Install and run

Made with Python 3.12 on Windows. No graphics card is needed.

```bash
pip install -r requirements.txt
python app.py
```

Press **Upload video** to check a recording, or **+ Add camera** for a webcam, an RTSP or HTTP camera, or a video file.
Finished videos are saved in `outputs/annotated_videos`. Alerts are listed in `outputs/alerts_log.csv`, with photos in
`outputs/alert_snapshots`.

## How it works

1. The fine-tuned YOLOv8n finds workers, helmets, uniforms and gloves in one run per frame.
2. BoT-SORT gives each worker an ID and corrects for camera movement.
3. An item counts for a worker when its centre is in the right part of the worker's box (a helmet near the top, for example).
4. The decision uses the last 1.5 seconds, not a single frame.
5. A worker missing any of the three for 5 seconds raises an alert.

On screen, green is safe, amber is missing something for less than 5 seconds, red is a violation, and grey was marked as a
false alarm. `H`, `U` and `GL` stand for helmet, uniform and gloves.

## What changed from version 1

| | Version 1 | Version 2 |
|---|---|---|
| Models per frame | 3 (people, PPE, pose) | 1, fine-tuned on our site images |
| Uniform | fluorescent vest, or full sleeves by skin colour | the blue coverall, learned from our images |
| Gloves | detector, or hand skin colour | detector only |
| Decision | alert after 5 seconds | the same, with each decision based on the last 1.5 seconds |
| Worker IDs | ByteTrack | BoT-SORT |

Version 1, with its command-line scripts for images, video and training, is under the tag `version-1`.

## Results

Four videos kept out of training, 32 labelled frames, 136 workers. Helmet, uniform and gloves are balanced accuracy, where
0.5 is guessing and 1.0 is perfect.

| | Helmet | Uniform | Gloves | Workers found |
|---|---|---|---|---|
| The app's settings | 0.90 | 0.67 | 0.89 | 95% |
| Stricter check | 0.89 | 0.68 | 0.74 | 95% |

The app's settings were chosen on these same videos. The stricter check chooses them without the video being scored.

## Known limits

- The correct answers for the test were labelled by AI and have not been checked by a person.
- The test is small and from one site. The four videos were also used to pick the best training round. Expect lower scores elsewhere.
- Uniform is the weakest check. Other uniform styles or colours need more training images.
- People printed on signs can be counted as workers.
- In moving, crowded videos a worker can get a new ID, which restarts the 5-second timer.

## For developers

- `src/detector.py`: model, confidence limits, zones, smoothing and tracker settings.
- `src/features.py`: the alert rules. To add a feature, subclass `Feature`, set `available = True` and add it to `FEATURES`.
- `src/ui/`: the desktop interface.
- `python tests/test_rules.py`: checks the zone, timer and smoothing rules.
