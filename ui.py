"""ZERO UI web workbench for realtime-object-tracker.

Run:
    python ui.py --port 8000 --no-browser

Wires real tracker.py (ByteTracker, Zone, ZoneMonitor), kalman.py, synth.py,
and metrics.py with interactive frame playback and custom detections JSON.
"""

import argparse
import json
import mimetypes
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

# Avoid Windows sandbox registry PermissionError inside mimetypes.
mimetypes.MimeTypes.read_windows_registry = lambda self, strict=True: None

import numpy as np

import metrics
import synth
from tracker import ByteTracker, Detection, Zone, ZoneMonitor

UI_DIR = Path(__file__).resolve().parent / "ui"

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

DEFAULT_ZONES = [
    {"name": "center_zone", "polygon": [[420, 200], [860, 200], [860, 560], [420, 560]]},
    {"name": "east_exit", "polygon": [[920, 120], [1220, 120], [1220, 620], [920, 620]]},
]

SAMPLE_DETECTIONS_JSON = {
    "width": 1280,
    "height": 720,
    "fps": 30,
    "frames": [
        [{"box": [100, 240, 170, 390], "score": 0.92, "label": "person"}],
        [{"box": [112, 241, 182, 391], "score": 0.90, "label": "person"}],
        [{"box": [124, 242, 194, 392], "score": 0.88, "label": "person"}],
        [{"box": [136, 242, 206, 392], "score": 0.28, "label": "person"}],
        [{"box": [148, 243, 218, 393], "score": 0.24, "label": "person"}],
        [{"box": [160, 244, 230, 394], "score": 0.89, "label": "person"}],
    ],
}


def _safe_guess_type(path: Path) -> str:
    return _MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")


def run_scene_tracking(payload: dict) -> dict:
    started = time.perf_counter()
    scene_name = str(payload.get("scene", "occlusion"))
    if scene_name not in synth.SCENES:
        raise ValueError(f"Unknown scene {scene_name!r}; choose from {sorted(synth.SCENES)}")

    n_frames = max(20, min(200, int(payload.get("frames", 120))))
    seed = int(payload.get("seed", 42))
    min_iou = max(0.01, min(0.99, float(payload.get("min_iou", 0.2))))
    max_age = max(0, min(120, int(payload.get("max_age", 30))))
    min_hits = max(1, min(15, int(payload.get("min_hits", 3))))
    use_gating = bool(payload.get("use_gating", False))

    scene = synth.SCENES[scene_name](n_frames=n_frames, seed=seed)
    zones = [Zone(z["name"], z["polygon"]) for z in DEFAULT_ZONES]
    tracker = ByteTracker(
        min_iou=min_iou,
        max_age=max_age,
        min_hits=min_hits,
        use_gating=use_gating,
    )
    monitor = ZoneMonitor(zones, fps=scene.fps)

    seen = {}
    frame_data = []
    trails = {}

    for idx in range(len(scene)):
        dets = scene.detections(idx)
        tracks = tracker.update(dets)
        monitor.update(idx + 1, tracks)
        for t in tracks:
            seen[t.id] = t
            cx, cy = t.centre
            trails.setdefault(str(t.id), []).append([idx + 1, round(cx, 1), round(cy, 1)])

        frame_data.append({
            "frame": idx + 1,
            "detections": [
                {"box": [round(float(v), 1) for v in d.box], "score": round(float(d.score), 3)}
                for d in dets
            ],
            "tracks": [
                {"id": t.id, "box": [round(float(v), 1) for v in t.box], "score": round(float(t.score), 3)}
                for t in tracks
            ],
        })

    evaluation = metrics.evaluate(
        scene,
        lambda: ByteTracker(
            min_iou=min_iou,
            max_age=max_age,
            min_hits=min_hits,
            use_gating=use_gating,
        ),
    )

    tracks_summary = [
        {
            "id": t.id,
            "first_frame": t.start_frame,
            "frames_visible": len(t.history),
            "dwell_seconds": {z: round(n / scene.fps, 2) for z, n in t.dwell.items()},
        }
        for t in sorted(seen.values(), key=lambda t: t.id)
    ]

    return {
        "scene": scene_name,
        "width": scene.width,
        "height": scene.height,
        "fps": scene.fps,
        "frames": len(scene),
        "high_threshold": tracker.high_threshold,
        "unique_tracks": len(seen),
        "evaluation": evaluation,
        "tracks": tracks_summary,
        "zones": monitor.summary(list(seen.values())),
        "zone_polygons": DEFAULT_ZONES,
        "trails": trails,
        "frame_data": frame_data,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }


def run_comparison(payload: dict) -> dict:
    scene_name = str(payload.get("scene", "occlusion"))
    if scene_name not in synth.SCENES:
        raise ValueError(f"Unknown scene {scene_name!r}")
    n_frames = max(20, min(200, int(payload.get("frames", 120))))
    seed = int(payload.get("seed", 42))

    scene = synth.SCENES[scene_name](n_frames=n_frames, seed=seed)
    results = metrics.compare(scene, {
        "ByteTrack (default, gating=off)": lambda: ByteTracker(use_gating=False),
        "ByteTrack + Mahalanobis gate": lambda: ByteTracker(use_gating=True),
        "Single-stage (no low-conf stage 2)": lambda: ByteTracker(high_threshold=0.5, low_threshold=0.5),
        "Short memory (max_age=2)": lambda: ByteTracker(max_age=2),
    })
    return {"scene": scene_name, "frames": n_frames, "results": results}


def run_custom_detections(payload: dict) -> dict:
    if "frames" not in payload or not isinstance(payload["frames"], list):
        raise ValueError("Payload must include a 'frames' list (detect.py format)")
    fps = float(payload.get("fps", 30.0))
    tracker = ByteTracker(min_hits=1)
    seen = {}
    total_dets = 0
    for idx, frame in enumerate(payload["frames"], start=1):
        dets = [
            Detection(np.array(d["box"], dtype=float), float(d.get("score", 1.0)), str(d.get("label", "object")))
            for d in frame
        ]
        total_dets += len(dets)
        for t in tracker.update(dets):
            seen[t.id] = t
    return {
        "frames": len(payload["frames"]),
        "detections": total_dets,
        "unique_tracks": len(seen),
        "fps": fps,
        "tracks": [
            {
                "id": t.id,
                "label": t.label,
                "first_frame": t.start_frame,
                "frames_visible": len(t.history),
                "last_box": [round(float(v), 1) for v in t.box],
            }
            for t in sorted(seen.values(), key=lambda t: t.id)
        ],
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, rel_path: str):
        target = (UI_DIR / rel_path.lstrip("/")).resolve()
        if not str(target).startswith(str(UI_DIR.resolve())) or not target.is_file():
            self._send_json(404, {"error": "not found"})
            return
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", _safe_guess_type(target))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._serve_file("index.html")
        elif parsed.path in ("/zero.css", "/app.js"):
            self._serve_file(parsed.path)
        elif parsed.path == "/api/scenes":
            self._send_json(200, {
                "repo": "realtime-object-tracker",
                "scenes": sorted(synth.SCENES.keys()),
                "default_zones": DEFAULT_ZONES,
                "sample_detections": SAMPLE_DETECTIONS_JSON,
            })
        else:
            self._send_json(404, {"error": f"unknown route: {parsed.path}"})

    def do_POST(self):
        parsed = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return

        try:
            if parsed.path == "/api/track":
                self._send_json(200, run_scene_tracking(payload))
            elif parsed.path == "/api/compare":
                self._send_json(200, run_comparison(payload))
            elif parsed.path == "/api/track-detections":
                self._send_json(200, run_custom_detections(payload))
            else:
                self._send_json(404, {"error": f"unknown route: {parsed.path}"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})


def main(argv=None):
    ap = argparse.ArgumentParser(description="ZERO UI workbench for realtime-object-tracker")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"ZERO UI (realtime-object-tracker) listening on {url}", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
