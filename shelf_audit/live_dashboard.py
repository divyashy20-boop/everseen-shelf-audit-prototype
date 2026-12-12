"""Local RF-DETR and DINOv2 video demo dashboard."""

import argparse
import base64
import io
import json
import mimetypes
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "dashboard"
MAX_UPLOAD = 2_000_000_000
MAX_FRAME = 12_000_000


class Runtime:
    def __init__(self):
        self.lock = threading.RLock()
        self.pipeline = None
        self.root = None
        self.status = {
            "state": "not started", "error": None, "device": None,
            "gpu_name": None, "rf_detr": "loading", "dinov2": "loading",
            "inference_calls": 0, "dino_crops": 0, "last_latency_ms": None,
        }
        self.process = None

    def start(self, model_root):
        self.root = Path(model_root).expanduser().resolve()
        self.process = None
        threading.Thread(target=self._load, name="shelf-model-loader", daemon=True).start()

    def _load(self):
        with self.lock:
            self.status["state"] = "loading models"
        try:
            import psutil
            import torch
            from shelf_audit.image_pipeline import ImagePipeline
            from shelf_audit.image_postprocess import load_postprocess_policy
            from shelf_audit.sku_projection import load_sku_encoder
            from shelf_audit.sku_retrieval import SKUGallery, file_sha
            from shelf_audit.vision import RFDETRDetector

            paths = {
                "checkpoint": self.root / "runs/resolution-comparison/artifacts/detector_research.pth",
                "metadata": self.root / "runs/resolution-comparison/artifacts/checkpoint.json",
                "encoder": self.root / "runs/sku-adaptation/artifacts/encoder",
                "gallery": self.root / "runs/sku-adaptation/artifacts/gallery_open",
                "postprocess": self.root / "runs/image-postprocess/selection.json",
            }
            missing = [str(path) for path in paths.values() if not path.exists()]
            if missing:
                raise FileNotFoundError("Required local model artifacts are missing: " + ", ".join(missing))
            device = "cuda" if torch.cuda.is_available() else "cpu"
            encoder = load_sku_encoder(paths["encoder"], device)
            gallery, gallery_meta = SKUGallery.load(paths["gallery"], encoder.encoder_id)
            policy = load_postprocess_policy(
                paths["postprocess"], file_sha(paths["checkpoint"]), encoder.encoder_id,
                gallery_meta["sha256"], 0.2,
            )
            detector = RFDETRDetector(paths["checkpoint"], paths["metadata"], 0.2, device)
            pipeline = ImagePipeline(
                detector, encoder, gallery, gallery_meta["policy"], batch_size=16,
                device=device, postprocess=policy,
            )
            process = psutil.Process()
            with self.lock:
                self.pipeline = pipeline
                self.process = process
                self.status.update({
                    "state": "ready", "error": None, "device": device,
                    "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
                    "rf_detr": "RF-DETR Nano product detector",
                    "dinov2": "DINOv2 ViT-S/14 plus trained RPC projection",
                    "encoder_id": encoder.encoder_id,
                    "gallery_classes": len(gallery.classes),
                    "gallery_namespace": "rpc",
                    "detector_threshold": 0.2,
                    "sku_threshold": policy["identity"]["sku_policy"].get("threshold"),
                })
        except Exception as error:
            with self.lock:
                self.status.update({
                    "state": "error", "error": f"{type(error).__name__}: {error}",
                    "rf_detr": "unavailable", "dinov2": "unavailable",
                })

    def predict(self, image):
        with self.lock:
            pipeline = self.pipeline
        if pipeline is None:
            raise RuntimeError("Model pipeline is not ready")
        started = time.perf_counter()
        result = pipeline.predict(image)
        elapsed = (time.perf_counter() - started) * 1000
        products = []
        for row in result["predictions"]:
            candidates = row.get("candidates") or []
            products.append({
                "bbox": row["bbox"],
                "detector_confidence": row["confidence"],
                "dino_candidate": candidates[0][0] if candidates else None,
                "dino_similarity": candidates[0][1] if candidates else None,
                "dino_margin": row.get("margin"),
                "candidate_options": candidates[:3],
                "rejected_by_rpc_policy": row.get("sku") is None,
                # The loaded catalog is RPC; this clip is RW-RL. Never expose it as truth.
                "identity_status": "UNVERIFIED: RPC gallery is not bound to this RW-RL video",
            })
        with self.lock:
            self.status["inference_calls"] += 1
            self.status["dino_crops"] += len(products)
            self.status["last_latency_ms"] = round(elapsed, 1)
        return {
            "width": result["width"], "height": result["height"],
            "detections": products, "raw_detector_count": result["raw_detector_count"],
            "suppressed": len(result["suppressed_predictions"]),
            "latency_ms": round(elapsed, 1),
            "sku_authority": "none: gallery namespace RPC does not match RW-RL footage",
            "stock_alerts_enabled": False,
        }

    def snapshot(self):
        with self.lock:
            value = dict(self.status)
            process = self.process
        try:
            if process is not None:
                value["cpu_percent"] = process.cpu_percent()
                value["ram_mb"] = round(process.memory_info().rss / 1024**2, 1)
        except Exception:
            value["cpu_percent"] = None
            value["ram_mb"] = None
        try:
            import torch
            if torch.cuda.is_available():
                value["gpu_allocated_mb"] = round(torch.cuda.memory_allocated() / 1024**2, 1)
                value["gpu_reserved_mb"] = round(torch.cuda.memory_reserved() / 1024**2, 1)
        except Exception:
            value["gpu_allocated_mb"] = None
        return value


RUNTIME = Runtime()


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.path = None
        self.name = ""


VIDEO = State()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def send(self, status, body, kind="application/json"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(status)
        self.send_header("Content-Type", kind + ("; charset=utf-8" if kind.startswith("text/") or "json" in kind else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def json(self, status, value):
        return self.send(status, json.dumps(value, allow_nan=False), "application/json")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self.send(200, (ASSETS / "live.html").read_text(encoding="utf-8"), "text/html")
        if path in ("/app.css", "/app.js"):
            suffix = ".css" if path.endswith(".css") else ".js"
            return self.send(200, (ASSETS / ("app" + suffix)).read_text(encoding="utf-8"), mimetypes.guess_type("x" + suffix)[0])
        if path in ("/health", "/api/status"):
            snapshot = RUNTIME.snapshot()
            snapshot.update({"ok": True, "alerts_enabled": False})
            return self.json(200, snapshot)
        if path == "/video":
            with VIDEO.lock:
                video = VIDEO.path
            if not video or not video.is_file():
                return self.json(404, {"error": "No video uploaded"})
            size = video.stat().st_size
            start, end = 0, size - 1
            header = self.headers.get("Range")
            if header:
                try:
                    bounds = header.removeprefix("bytes=").split("-", 1)
                    start = int(bounds[0])
                    end = min(int(bounds[1]) if bounds[1] else end, end)
                    if start > end or start >= size:
                        raise ValueError("range outside file")
                except (ValueError, IndexError):
                    return self.send(416, b"Invalid byte range", "text/plain")
            self.send_response(206 if header else 200)
            self.send_header("Content-Type", mimetypes.guess_type(video.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            if header:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with video.open("rb") as handle:
                handle.seek(start)
                self.wfile.write(handle.read(end - start + 1))
            return
        return self.json(404, {"error": "Not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            if path == "/upload":
                return self.upload()
            if path == "/api/predict":
                return self.infer()
            return self.json(404, {"error": "Not found"})
        except Exception as error:
            return self.json(500, {"error": f"{type(error).__name__}: {error}"})

    def upload(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 1 or length > MAX_UPLOAD:
            return self.json(413, {"error": "Video must be smaller than 2 GB"})
        name = Path(self.headers.get("X-File-Name", "video.mp4")).name
        suffix = Path(name).suffix.lower()
        if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg"}:
            return self.json(400, {"error": "Unsupported video type"})
        target = ROOT / "runs/live-dashboard"
        target.mkdir(parents=True, exist_ok=True)
        video = target / ("uploaded-video-" + uuid.uuid4().hex[:12] + suffix)
        remaining = length
        with video.open("wb") as handle:
            while remaining:
                block = self.rfile.read(min(1024 * 1024, remaining))
                if not block:
                    break
                handle.write(block)
                remaining -= len(block)
        if remaining:
            return self.json(400, {"error": "Upload was incomplete"})
        with VIDEO.lock:
            VIDEO.path, VIDEO.name = video, name
        return self.json(200, {"ok": True, "name": name, "size": length, "url": "/video"})

    def infer(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length < 1 or length > MAX_FRAME:
            return self.json(413, {"error": "Frame request is too large"})
        body = self.rfile.read(length)
        request = json.loads(body)
        encoded = request.get("image", "")
        if "," in encoded:
            encoded = encoded.split(",", 1)[1]
        image_bytes = base64.b64decode(encoded, validate=True)
        if len(image_bytes) > MAX_FRAME:
            return self.json(413, {"error": "Frame image is too large"})
        from PIL import Image
        with Image.open(io.BytesIO(image_bytes)) as source:
            if source.width * source.height > 2_000_000:
                return self.json(413, {"error": "Frame dimensions exceed 2 megapixels"})
            image = source.convert("RGB")
        result = RUNTIME.predict(image)
        result["video_timestamp"] = float(request.get("timestamp", 0))
        return self.json(200, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-root", default=os.environ.get("SHELF_AUDIT_MODEL_ROOT"))
    args = parser.parse_args()
    root = args.model_root or ROOT
    RUNTIME.start(root)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Dashboard: http://127.0.0.1:{args.port}", flush=True)
    print(f"Model artifacts: {Path(root).resolve()}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
