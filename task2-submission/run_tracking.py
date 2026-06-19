#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 2: VisDrone Object Detection + Multi-Object Tracking + Line Crossing Count

Functions:
1. Load VisDrone fine-tuned YOLOv8 model
2. Frame-by-frame detection + tracking (BoTSORT)
3. Virtual line crossing counting
4. Save output video + extract occlusion analysis frames
"""

import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import argparse
import json
import sys
import os

# Config
BASE_DIR = Path("/inspire/hdd/project/fdu-aidake-cfff/public/zhouhaowen")
VIDEO_PATH = str(BASE_DIR / "test.mp4")
MODEL_PATH = str(BASE_DIR / "runs/detect/yolo_output/visdrone_exp-3/weights/best.pt")
OUTPUT_DIR = BASE_DIR / "task2-visdrone-tracking" / "output"

CLASS_NAMES = {
    0: "pedestrian", 1: "people", 2: "bicycle", 3: "car",
    4: "van", 5: "truck", 6: "tricycle", 7: "awning-tricycle",
    8: "bus", 9: "motor"
}

TRACK_CLASSES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
LINE_Y = 360
LINE_COLOR = (0, 255, 255)
LINE_CROSS_COLOR = (0, 0, 255)


def parse_args():
    parser = argparse.ArgumentParser(description="VisDrone YOLOv8 Tracking + Line Counting")
    parser.add_argument("--video", default=VIDEO_PATH)
    parser.add_argument("--model", default=MODEL_PATH)
    parser.add_argument("--line-y", type=int, default=LINE_Y)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--tracker", default="botsort.yaml")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def draw_info(frame, count_up, count_down, line_y, crossing_str):
    h, w = frame.shape[:2]
    line_color = LINE_CROSS_COLOR if crossing_str else LINE_COLOR
    cv2.line(frame, (0, line_y), (w, line_y), line_color, 3)
    cv2.putText(frame, ">> COUNT LINE <<", (w - 260, line_y - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, line_color, 2)

    overlay = frame[:130, :280].copy()
    cv2.rectangle(frame, (0, 0), (280, 130), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame[:130, :280], 0.4, 0, frame[:130, :280])

    cv2.putText(frame, f"Cross Up   : {count_up}", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Cross Down : {count_down}", (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    cv2.putText(frame, f"Total Cross: {count_up + count_down}", (15, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    if crossing_str:
        cv2.putText(frame, f"Crossing now: [{crossing_str}]", (15, 126),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)


def detect_and_track(args):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading model: {args.model}")
    if not os.path.exists(args.model):
        print(f"[ERROR] Model not found: {args.model}")
        sys.exit(1)
    model = YOLO(args.model)
    print(f"[INFO] Model classes: {len(model.names)} -> {model.names}")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {args.video}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Video: {w}x{h}, {fps:.2f} FPS, {total_frames} frames")

    output_path = args.output or str(OUTPUT_DIR / "tracking_result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    line_y = args.line_y
    prev_centers = {}
    track_history = {}
    track_classes = {}
    count_up = 0
    count_down = 0
    crossed_ids = set()
    cross_events = []

    print(f"[INFO] Count line: y = {line_y}")
    print(f"[INFO] Tracker: {args.tracker}")
    print(f"[INFO] Processing...")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.track(
            frame, persist=True, conf=args.conf, iou=0.45,
            tracker=args.tracker, device=args.device,
            classes=TRACK_CLASSES, verbose=False,
        )

        crossing_now = []

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            cls_ids = results[0].boxes.cls.cpu().numpy().astype(int)

            for box, tid, cid in zip(boxes, track_ids, cls_ids):
                x1, y1, x2, y2 = box
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0

                track_classes[tid] = int(cid)
                if tid not in track_history:
                    track_history[tid] = []
                track_history[tid].append((int(cx), int(cy)))
                if len(track_history[tid]) > 30:
                    track_history[tid].pop(0)

                direction = None
                if tid in prev_centers:
                    prev_cx, prev_cy = prev_centers[tid]
                    if prev_cy <= line_y and cy > line_y:
                        direction = "down"
                    elif prev_cy >= line_y and cy < line_y:
                        direction = "up"

                    if direction and tid not in crossed_ids:
                        crossed_ids.add(tid)
                        crossing_now.append(int(tid))
                        if direction == "up":
                            count_up += 1
                        else:
                            count_down += 1
                        cross_events.append({
                            "frame": frame_idx,
                            "track_id": int(tid),
                            "class": int(cid),
                            "class_name": CLASS_NAMES.get(int(cid), "unknown"),
                            "direction": direction,
                        })

                prev_centers[tid] = (int(cx), int(cy))

                cls_name = CLASS_NAMES.get(int(cid), f"cls{int(cid)}")
                label = f"ID:{tid} {cls_name}"

                if direction:
                    color = (0, 0, 255)
                elif int(tid) in crossing_now:
                    color = (255, 0, 255)
                else:
                    color = (0, 255, 0)

                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (int(x1), int(y1) - th - 8),
                              (int(x1) + tw + 8, int(y1)), color, -1)
                cv2.putText(frame, label, (int(x1) + 4, int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.circle(frame, (int(cx), int(cy)), 4, color, -1)

                if len(track_history[tid]) > 1:
                    pts = np.array(track_history[tid], dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [pts], False, (255, 255, 255), 1)

        crossing_str = ",".join(map(str, crossing_now[:5])) if crossing_now else ""
        draw_info(frame, count_up, count_down, line_y, crossing_str)
        cv2.putText(frame, f"Frame: {frame_idx+1}/{total_frames}", (w - 240, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        writer.write(frame)

        if frame_idx % 30 == 0 or frame_idx == total_frames - 1:
            pct = (frame_idx + 1) / total_frames * 100
            print(f"\r[Progress] {frame_idx+1}/{total_frames} ({pct:.0f}%) | "
                  f"Up: {count_up}  Down: {count_down}  Total: {count_up+count_down}   ",
                  end="", flush=True)

        frame_idx += 1

    cap.release()
    writer.release()

    print("\n\n" + "=" * 60)
    print(f"  DONE! Total {frame_idx} frames")
    print(f"  Output: {output_path}")
    print(f"  Up: {count_up}  Down: {count_down}  Total: {count_up+count_down}")
    print("=" * 60)

    if cross_events:
        evt_path = str(OUTPUT_DIR / "cross_events.json")
        with open(evt_path, "w") as f:
            json.dump(cross_events, f, indent=2)
        print(f"  Cross events log: {evt_path}")

    return {
        "total_frames": frame_idx,
        "count_up": count_up,
        "count_down": count_down,
        "total_cross": count_up + count_down,
        "output_video": output_path,
        "cross_events": cross_events,
    }


def extract_occlusion_frames(args):
    print("\n" + "=" * 60)
    print("  Occlusion / ID Switch Analysis")
    print("=" * 60)

    model = YOLO(args.model)
    cap = cv2.VideoCapture(args.video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    occl_dir = OUTPUT_DIR / "occlusion_analysis"
    occl_dir.mkdir(parents=True, exist_ok=True)

    dense_info = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model.track(
            frame, persist=False, conf=args.conf, iou=0.45,
            tracker=args.tracker, device=args.device,
            classes=TRACK_CLASSES, verbose=False,
        )
        if results[0].boxes is not None and results[0].boxes.id is not None:
            num_obj = len(results[0].boxes)
            dense_info.append((frame_idx, num_obj, frame.copy()))
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"\r  Scanning: {frame_idx}/{total_frames}", end="", flush=True)
    cap.release()
    print(f"\r  Scanned: {frame_idx}/{total_frames} OK")

    dense_info.sort(key=lambda x: x[1], reverse=True)
    best_fid = dense_info[0][0] if dense_info else 0
    print(f"\n  Dense area near frame {best_fid}, extracting...")

    cap = cv2.VideoCapture(args.video)
    start = max(0, best_fid - 3)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)

    saved = []
    for i in range(6):
        ret, frame = cap.read()
        if not ret:
            break
        results = model.track(
            frame, persist=True, conf=args.conf, iou=0.45,
            tracker=args.tracker, device=args.device,
            classes=TRACK_CLASSES, verbose=False,
        )
        anno = results[0].plot()
        fname = f"occlusion_analysis_frame_{start+i:04d}.jpg"
        fpath = str(occl_dir / fname)
        cv2.imwrite(fpath, anno)
        saved.append(fpath)
        print(f"  [{i+1}/6] Frame {start+i}: {fpath}")
    cap.release()
    return saved


if __name__ == "__main__":
    args = parse_args()
    stats = detect_and_track(args)

    print()
    occl_frames = extract_occlusion_frames(args)

    summary = {**stats, "occlusion_frames": occl_frames}
    summary_path = str(OUTPUT_DIR / "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Summary saved: {summary_path}")
    print(f"\n{'='*60}")
    print(f"  All outputs in: {OUTPUT_DIR}")
    print(f"{'='*60}")
