import os
import time
import argparse

import cv2
from tqdm import tqdm

from src.compliance import SAFE, VIOLATION, UNKNOWN, compliance, item_states
from src.tracker import PPETracker
from src.visualizer import draw_person_track, draw_ppe_item, draw_hud


def process_video(video_path: str, output_dir: str = "outputs/annotated_videos", max_frames: int = None,
                  conf: float = 0.30, ppe_every: int = 3, imgsz: int = 1280, pose_imgsz: int = 256):
    os.makedirs(output_dir, exist_ok=True)
    tracker = PPETracker(conf=conf, ppe_every=ppe_every, ppe_imgsz=imgsz, pose_imgsz=pose_imgsz)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames:
        total_frames = min(total_frames, max_frames)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    out_video_path = os.path.join(output_dir, f"{base_name}_tracked.mp4")
    writer = cv2.VideoWriter(out_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    print(f"Source : {video_path}  ({width}x{height} @ {fps:.1f} FPS, {total_frames} frames)")
    print(f"Device : {tracker.device} | PPE check every {tracker.ppe_every} frame(s) at {imgsz}px")
    print(f"Output : {out_video_path}")

    start = time.perf_counter()
    frame_idx = 0
    for _ in tqdm(range(total_frames), desc=f"Processing {base_name}"):
        ret, frame = cap.read()
        if not ret:
            break

        persons, ppe_items = tracker.process_frame(frame)

        for item in ppe_items:
            if item["category"] in ("helmet", "vest", "gloves"):
                draw_ppe_item(frame, item["label"], item["conf"], item["bbox"])

        ok = {"helmet": 0, "sleeves": 0, "gloves": 0}
        verdicts = {SAFE: 0, VIOLATION: 0, UNKNOWN: 0}
        for p in persons:
            s = p["ppe_status"]
            for k, state in item_states(s).items():
                ok[k] += state is True
            verdicts[compliance(s)] += 1
            draw_person_track(frame, p["track_id"], p["bbox"], s)

        n = len(persons)
        judged = verdicts[SAFE] + verdicts[VIOLATION]  # rate ignores people not fully visible
        draw_hud(frame, "SURVEILLANCE SAFETY AUDIT", {
            "Frame": f"{frame_idx} / {total_frames}",
            "Tracked Persons": n,
            "Helmets Detected": f"{ok['helmet']}/{n}",
            "Full Sleeves OK": f"{ok['sleeves']}/{n}",
            "Gloves Detected": f"{ok['gloves']}/{n}",
            "Compliant (Safe)": verdicts[SAFE],
            "Violations (Risk)": verdicts[VIOLATION],
            "Unknown (Not Visible)": verdicts[UNKNOWN],
            "Compliance Rate": f"{verdicts[SAFE] / judged * 100:.1f}%" if judged else "N/A",
        })

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - start
    print(f"\n[DONE] {frame_idx} frames in {elapsed:.1f}s ({frame_idx / max(elapsed, 1e-9):.2f} FPS). "
          f"Saved to: {out_video_path}")


def main():
    parser = argparse.ArgumentParser(description="Track PPE in video using ByteTrack")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--output", default="outputs/annotated_videos", help="Output directory")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (default: whole video)")
    parser.add_argument("--conf", type=float, default=0.30, help="Person tracking confidence threshold")
    parser.add_argument("--ppe-every", type=int, default=3,
                        help="Run PPE + pose checks every N frames (1 = every frame, slowest)")
    parser.add_argument("--imgsz", type=int, default=1280,
                        help="PPE model input size (1280 for small/distant workers, 640 is faster)")
    parser.add_argument("--pose-imgsz", type=int, default=256,
                        help="Pose model input size for person crops (256 fast; 640 = original, slower)")
    args = parser.parse_args()
    process_video(args.video, args.output, args.max_frames, args.conf, args.ppe_every, args.imgsz,
                  args.pose_imgsz)


if __name__ == "__main__":
    main()
