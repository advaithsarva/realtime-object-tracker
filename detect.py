"""Optional YOLOv8 adapter: turn a video into the detections JSON the tracker reads.

    python detect.py video.mp4 --out dets.json --classes person

Needs `ultralytics` and `opencv-python`. Neither is required by anything else
in this project, and that is deliberate: the tracker's input is a list of
boxes and scores, so the detector is a swappable front end rather than a
dependency of the interesting part.

Why the split matters more than it looks
-----------------------------------------
If the tracker imported YOLO, then every test would need a model download, a
GPU would matter, and no test could produce a controlled occlusion or a
crossing. `synth.py` generates those exactly, with ground truth. This file
exists so the same tracker can be pointed at a real video when that is what
you want -- and it writes the same JSON `cli.py --detections` already reads.
"""

import argparse
import json
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video")
    ap.add_argument("--out", default="detections.json")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.1,
                    help="keep LOW-confidence boxes: the tracker's second stage needs them")
    ap.add_argument("--classes", nargs="*", help="class names to keep, e.g. person car")
    ap.add_argument("--max-frames", type=int)
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics is not installed (pip install ultralytics opencv-python).\n"
              "The tracker itself needs neither -- use `python cli.py --scene crowd` "
              "for a generated scene with ground truth, or supply your own\n"
              "detections JSON from any detector.", file=sys.stderr)
        return 2
    try:
        import cv2
    except ImportError:
        print("opencv-python is not installed", file=sys.stderr)
        return 2

    model = YOLO(args.model)
    capture = cv2.VideoCapture(args.video)
    if not capture.isOpened():
        print(f"could not open {args.video}", file=sys.stderr)
        return 2

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    wanted = set(args.classes) if args.classes else None
    frames = []
    index = 0

    while True:
        ok, image = capture.read()
        if not ok or (args.max_frames and index >= args.max_frames):
            break
        index += 1

        # conf is deliberately low. Filtering at 0.5 here throws away exactly
        # the detections the two-stage association exists to use -- a partially
        # occluded object does not vanish, its confidence drops.
        result = model(image, conf=args.conf, verbose=False)[0]
        boxes = []
        for box in result.boxes:
            label = model.names[int(box.cls)]
            if wanted and label not in wanted:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            boxes.append({"box": [x1, y1, x2, y2],
                          "score": round(float(box.conf), 4), "label": label})
        frames.append(boxes)

    capture.release()
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"width": width, "height": height, "fps": fps, "frames": frames}, fh)

    total = sum(len(f) for f in frames)
    print(f"wrote {args.out}: {len(frames)} frames, {total} detections")
    print(f"now run: python cli.py --detections {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
