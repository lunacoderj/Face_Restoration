"""Video analysis and face-restoration job management."""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import uuid
from fractions import Fraction
from pathlib import Path
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:  # Metadata inspection remains available without the CV stack.
    cv2 = None
    np = None

try:
    import spaces
except ImportError:
    class _Spaces:
        @staticmethod
        def GPU(function):
            return function

    spaces = _Spaces()


DATA_DIR = Path(os.environ.get("RESTORATION_DATA_DIR", ".restoration_jobs")).resolve()
MAX_UPLOAD_BYTES = int(os.environ.get("RESTORATION_MAX_UPLOAD_BYTES", 1_000_000_000))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
CHUNK_OVERLAP = 2
_cancel_events: dict[str, threading.Event] = {}
_jobs_lock = threading.Lock()


class RestorationError(RuntimeError):
    """Raised when a video cannot be inspected or processed."""


def _fraction(value: str | None) -> float | None:
    if not value or value in {"N/A", "0/0"}:
        return None
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None


def _video_path(value: Any) -> Path:
    if isinstance(value, dict):
        value = value.get("path") or value.get("name")
    elif hasattr(value, "path"):
        value = value.path
    if not value:
        raise RestorationError("Upload a video file to continue.")
    path = Path(str(value)).expanduser().resolve()
    if not path.is_file():
        raise RestorationError("The uploaded video could not be found.")
    if not any(path.is_relative_to(root) for root in _upload_roots()):
        raise RestorationError("Video uploads must come from the configured Gradio upload directory.")
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        raise RestorationError("Unsupported video format. Use MP4, MOV, MKV, WebM, AVI, or M4V.")
    if path.stat().st_size > MAX_UPLOAD_BYTES:
        raise RestorationError(f"Video exceeds the {MAX_UPLOAD_BYTES // 1_000_000} MB upload limit.")
    return path


def _upload_roots() -> list[Path]:
    configured = os.environ.get("RESTORATION_UPLOAD_DIR") or os.environ.get("GRADIO_TEMP_DIR")
    roots = [Path(configured).expanduser().resolve()] if configured else [Path(tempfile.gettempdir(), "gradio").resolve()]
    return roots


def _probe_video(path: Path) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries",
                "format=duration:stream=index,codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,pix_fmt",
                "-of", "json", str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
        probe = json.loads(completed.stdout)
    except FileNotFoundError as error:
        raise RestorationError("FFprobe is required. Install FFmpeg and ensure ffprobe is on PATH.") from error
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
        raise RestorationError(f"FFprobe could not inspect the uploaded video: {error}") from error

    streams = probe.get("streams", [])
    video_stream = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if not video_stream:
        raise RestorationError("The uploaded file does not contain a video stream.")
    duration = _fraction(str(probe.get("format", {}).get("duration", "")))
    frame_rate = _fraction(video_stream.get("avg_frame_rate")) or _fraction(video_stream.get("r_frame_rate"))
    if not duration or not frame_rate or frame_rate <= 0:
        raise RestorationError("The video is missing a valid duration or frame rate.")
    return {
        "duration_seconds": duration,
        "width": int(video_stream.get("width") or 0),
        "height": int(video_stream.get("height") or 0),
        "frame_rate": frame_rate,
        "video_codec": video_stream.get("codec_name"),
        "has_audio": any(stream.get("codec_type") == "audio" for stream in streams),
        "pixel_format": video_stream.get("pix_fmt"),
    }


def analyze_video(video: Any) -> dict[str, Any]:
    """Return media metadata from FFprobe without loading the video into memory."""
    return _probe_video(_video_path(video))


def _probe_frame_timestamps(video: Path) -> list[float | None]:
    try:
        completed = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "frame=best_effort_timestamp_time",
                "-of", "default=noprint_wrappers=1:nokey=1", str(video),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    timestamps: list[float | None] = []
    for line in completed.stdout.splitlines():
        try:
            timestamp = float(line.strip())
        except ValueError:
            timestamps.append(None)
            continue
        timestamps.append(timestamp if math.isfinite(timestamp) else None)
    return timestamps


def _job_dir(job_id: str) -> Path:
    if not isinstance(job_id, str) or not re.fullmatch(r"[a-f0-9]{32}", job_id):
        raise RestorationError("Invalid job ID.")
    try:
        normalized_id = uuid.UUID(hex=job_id).hex
    except ValueError as error:
        raise RestorationError("Invalid job ID.") from error
    root = DATA_DIR.resolve()
    candidate = (root / normalized_id).resolve()
    if not candidate.is_relative_to(root):
        raise RestorationError("Invalid job ID.")
    return candidate


def _manifest_path(job_id: str) -> Path:
    return _job_dir(job_id) / "manifest.json"


def _read_manifest(job_id: str) -> dict[str, Any]:
    path = _manifest_path(job_id)
    if not path.is_file():
        raise RestorationError("Job not found.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RestorationError("The job manifest is unavailable or invalid.") from error


def _write_manifest(job_id: str, manifest: dict[str, Any]) -> None:
    path = _manifest_path(job_id)
    temporary = path.with_name(f"{path.stem}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(path)


def _acquire_job_lock(job_id: str) -> int:
    lock_path = _job_dir(job_id) / "worker.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        os.close(descriptor)
        raise RestorationError("This job is already being processed.") from error
    return descriptor


def _release_job_lock(descriptor: int) -> None:
    fcntl.flock(descriptor, fcntl.LOCK_UN)
    os.close(descriptor)


def _cancel_requested(job_id: str, event: threading.Event) -> bool:
    return event.is_set() or (_job_dir(job_id) / "cancel.request").is_file()


def get_job_status(job_id: str) -> dict[str, Any]:
    """Read live or persisted job state, including recoverable chunk progress."""
    return _read_manifest(job_id)


def create_job(video: Any, fidelity: float = 0.7, batch_seconds: int = 20) -> str:
    """Persist an upload and queue a restoration job, returning its stable ID."""
    source = _video_path(video)
    try:
        fidelity = float(fidelity)
        batch_seconds = int(batch_seconds)
    except (TypeError, ValueError) as error:
        raise RestorationError("Fidelity and batch duration must be numeric.") from error
    if not 0 <= fidelity <= 1:
        raise RestorationError("Fidelity must be between 0 and 1.")
    if not 1 <= batch_seconds <= 120:
        raise RestorationError("Batch duration must be between 1 and 120 seconds.")
    metadata = analyze_video(source)
    job_id = uuid.uuid4().hex
    job_dir = _job_dir(job_id)
    job_dir.mkdir(parents=True)
    input_path = job_dir / f"input{source.suffix.lower()}"
    shutil.copyfile(source, input_path)
    frame_timestamps = _probe_frame_timestamps(source)
    timestamp_file = "timestamps.json" if frame_timestamps else None
    if timestamp_file:
        (job_dir / timestamp_file).write_text(json.dumps(frame_timestamps), encoding="utf-8")
    manifest = {
        "job_id": job_id,
        "status": "queued",
        "progress": {"completed_chunks": 0, "total_chunks": None, "completed_frames": 0, "total_frames": None},
        "metadata": metadata,
        "configuration": {"fidelity": fidelity, "batch_seconds": batch_seconds, "overlap_frames": CHUNK_OVERLAP},
        "input_file": input_path.name,
        "timestamp_file": timestamp_file,
        "completed_chunks": [],
        "result_file": None,
        "error": None,
    }
    _write_manifest(job_id, manifest)
    with _jobs_lock:
        _cancel_events[job_id] = threading.Event()
    return job_id


def cancel_job(job_id: str) -> dict[str, Any]:
    manifest = _read_manifest(job_id)
    with _jobs_lock:
        event = _cancel_events.get(job_id)
        if event:
            event.set()
    if manifest["status"] == "queued":
        manifest["status"] = "cancelled"
        manifest["error"] = "Job cancelled before GPU processing began."
        _write_manifest(job_id, manifest)
    elif manifest["status"] == "running":
        (_job_dir(job_id) / "cancel.request").touch(exist_ok=True)
        manifest["status"] = "cancelling"
        _write_manifest(job_id, manifest)
    return manifest


def resume_job(job_id: str) -> dict[str, Any]:
    """Resume an interrupted job from its last manifest-confirmed chunk."""
    manifest = _read_manifest(job_id)
    if manifest["status"] not in {"interrupted", "failed", "cancelled"}:
        raise RestorationError("Only interrupted, failed, or cancelled jobs can be resumed.")
    manifest["status"] = "queued"
    manifest["error"] = None
    try:
        (_job_dir(job_id) / "cancel.request").unlink()
    except FileNotFoundError:
        pass
    _write_manifest(job_id, manifest)
    with _jobs_lock:
        _cancel_events[job_id] = threading.Event()
    return manifest


class _FaceTracker:
    def __init__(self) -> None:
        self.tracks: dict[int, dict[str, Any]] = {}
        self.next_id = 1

    @staticmethod
    def _iou(first: list[float], second: list[float]) -> float:
        x1, y1 = max(first[0], second[0]), max(first[1], second[1])
        x2, y2 = min(first[2], second[2]), min(first[3], second[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
        area_b = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
        return intersection / max(1, area_a + area_b - intersection)

    def update(self, boxes: list[list[float]]) -> list[list[float]]:
        available = set(self.tracks)
        smoothed: list[list[float]] = []
        for box in boxes:
            best_id, best_score = None, 0.0
            for identity in available:
                score = self._iou(self.tracks[identity]["box"], box)
                if score > best_score:
                    best_id, best_score = identity, score
            if best_id is None or best_score < 0.15:
                best_id = self.next_id
                self.next_id += 1
                smooth_box = box
            else:
                previous = self.tracks[best_id]["box"]
                smooth_box = [0.65 * old + 0.35 * new for old, new in zip(previous, box)]
                available.remove(best_id)
            self.tracks[best_id] = {"box": smooth_box, "missed": 0}
            smoothed.append(smooth_box)
        for identity in available:
            self.tracks[identity]["missed"] += 1
            if self.tracks[identity]["missed"] > 2:
                del self.tracks[identity]
        return smoothed


class _CodeFormerRestorer:
    def __init__(self, fidelity: float):
        if cv2 is None or np is None:
            raise RestorationError("Install OpenCV and NumPy to process video.")
        try:
            import torch
            from facexlib.utils.face_restoration_helper import FaceRestoreHelper
        except ImportError as error:
            raise RestorationError(
                "PyTorch and face-detection dependencies are missing. Follow README.md setup instructions."
            ) from error
        if not torch.cuda.is_available():
            raise RestorationError("A ZeroGPU allocation is unavailable. Retry when GPU quota is available.")
        checkpoint = Path(os.environ.get("CODEFORMER_CHECKPOINT", "weights/CodeFormer/codeformer.pth"))
        self.torch = torch
        self.device = torch.device("cuda")
        self.fidelity = fidelity
        self.helper = FaceRestoreHelper(
            upscale_factor=1, face_size=512, crop_ratio=(1, 1),
            det_model="retinaface_resnet50", save_ext="png",
            use_parse=False, device=self.device,
        )
        self.model = None
        self.fallback = None
        try:
            from basicsr.archs.codeformer_arch import CodeFormer
        except ImportError:
            CodeFormer = None
        if CodeFormer and checkpoint.is_file():
            self.model = CodeFormer(
                dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                connect_list=["32", "64", "128", "256"],
            ).to(self.device)
            weights = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
            self.model.load_state_dict(weights.get("params_ema", weights), strict=True)
            self.model.eval()
        else:
            fallback_path = Path(os.environ.get("GFPGAN_CHECKPOINT", "weights/GFPGANv1.4.pth"))
            if not fallback_path.is_file():
                raise RestorationError(
                    f"CodeFormer weights not found at {checkpoint}; GFPGAN fallback weights not found at {fallback_path}."
                )
            try:
                from gfpgan import GFPGANer
            except ImportError as error:
                raise RestorationError("Neither CodeFormer nor GFPGAN can be loaded; install their dependencies.") from error
            self.fallback = GFPGANer(
                model_path=str(fallback_path), upscale=1, arch="clean",
                channel_multiplier=2, bg_upsampler=None, device=self.device,
            )

    def _restore_crop(self, crop):
        torch = self.torch
        resized = cv2.resize(crop, (512, 512)).astype(np.float32) / 255.0
        rgb = resized[:, :, ::-1]
        tensor = torch.from_numpy(((rgb - 0.5) / 0.5).transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            restored = self.model(tensor, w=self.fidelity, adain=True)[0]
        image = ((restored.squeeze(0).permute(1, 2, 0).float().cpu().numpy() + 1) / 2 * 255)
        return np.clip(image[:, :, ::-1], 0, 255).astype(np.uint8)

    def restore(self, frame):
        helper = self.helper
        helper.clean_all()
        helper.read_image(frame)
        helper.get_face_landmarks_5(only_center_face=False, resize=640, eye_dist_threshold=5)
        boxes = [list(map(float, face[:4])) for face in getattr(helper, "det_faces", [])]
        if not boxes:
            return frame, boxes
        if self.fallback:
            _, _, restored = self.fallback.enhance(
                frame, has_aligned=False, only_center_face=False, paste_back=True,
            )
            return (restored if restored is not None else frame), boxes
        helper.align_warp_face()
        for crop in helper.cropped_faces:
            helper.add_restored_face(self._restore_crop(crop))
        helper.get_inverse_affine(None)
        return helper.paste_faces_to_input_image(), boxes


def _soft_mask(frame, boxes: list[list[float]]) -> Any:
    height, width = frame.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(width, int(x2)), min(height, int(y2))
        if x2 > x1 and y2 > y1:
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            axes = (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    radius = max(3, (min(height, width) // 100) | 1)
    return cv2.GaussianBlur(mask, (radius, radius), 0).astype(np.float32)[:, :, None] / 255.0


def _restore_frame(frame, restorer: _CodeFormerRestorer, tracker: _FaceTracker):
    composite, detected_boxes = restorer.restore(frame)
    boxes = tracker.update(detected_boxes)
    if not boxes:
        return frame
    mask = _soft_mask(frame, boxes)
    return np.clip(frame.astype(np.float32) * (1 - mask) + composite.astype(np.float32) * mask, 0, 255).astype(np.uint8)


def _write_frame(path: Path, frame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), frame):
        raise RestorationError(f"Could not write processed frame {path.name}.")


def _process_video(job_id: str, manifest: dict[str, Any], cancel_event: threading.Event) -> None:
    if cv2 is None or np is None:
        raise RestorationError("Install OpenCV and NumPy to process video.")
    job_dir = _job_dir(job_id)
    input_path = job_dir / manifest["input_file"]
    metadata = manifest["metadata"]
    fps = metadata["frame_rate"]
    chunk_size = max(1, int(round(fps * manifest["configuration"]["batch_seconds"])))
    overlap = min(CHUNK_OVERLAP, max(0, chunk_size - 1))
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RestorationError("OpenCV could not decode the uploaded video.")
    timestamp_path = job_dir / (manifest.get("timestamp_file") or "")
    try:
        source_timestamps = json.loads(timestamp_path.read_text(encoding="utf-8")) if timestamp_path.is_file() else []
    except (OSError, json.JSONDecodeError):
        source_timestamps = []

    def frame_timestamp(index: int) -> float:
        if index < len(source_timestamps):
            try:
                return float(source_timestamps[index])
            except (TypeError, ValueError):
                pass
        return index / fps

    estimated_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max(1, int(round(metadata["duration_seconds"] * fps)))
    completed = {item["index"] for item in manifest.get("completed_chunks", [])}
    manifest["progress"]["total_frames"] = estimated_frames
    manifest["progress"]["total_chunks"] = max(
        1, int(np.ceil(max(0, estimated_frames - overlap) / max(1, chunk_size - overlap))),
    )
    _write_manifest(job_id, manifest)
    restorer = None
    tracker = _FaceTracker()
    next_index = 0
    chunk_index = 0
    committed = {index for item in manifest.get("completed_chunks", []) for index in item.get("frame_indices", [])}
    overlap_frames: list[tuple[int, Any, float]] = []

    try:
        while True:
            if _cancel_requested(job_id, cancel_event):
                raise InterruptedError("Job cancelled by user.")
            if chunk_index in completed:
                # Recovery still decodes in order, but doesn't repeat completed work.
                for _ in range(max(0, chunk_size - len(overlap_frames))):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    timestamp = frame_timestamp(next_index)
                    next_index += 1
                    overlap_frames = (overlap_frames + [(next_index - 1, frame, timestamp)])[-overlap:] if overlap else []
                chunk_index += 1
                if not ok:
                    break
                continue

            chunk_indices: list[int] = []
            chunk_timestamps: list[float] = []
            window_count = len(overlap_frames)
            recent_frames = list(overlap_frames)
            for frame_index, frame, _ in overlap_frames:
                if restorer is None:
                    restorer = _CodeFormerRestorer(manifest["configuration"]["fidelity"])
                _restore_frame(frame, restorer, tracker)

            while window_count < chunk_size:
                if _cancel_requested(job_id, cancel_event):
                    raise InterruptedError("Job cancelled by user.")
                ok, frame = cap.read()
                if not ok:
                    break
                frame_index = next_index
                timestamp = frame_timestamp(frame_index)
                next_index += 1
                window_count += 1
                if overlap:
                    recent_frames = (recent_frames + [(frame_index, frame, timestamp)])[-overlap:]
                if restorer is None:
                    restorer = _CodeFormerRestorer(manifest["configuration"]["fidelity"])
                result = _restore_frame(frame, restorer, tracker)
                _write_frame(job_dir / "frames" / f"{frame_index:09d}.png", result)
                chunk_indices.append(frame_index)
                chunk_timestamps.append(timestamp)
                committed.add(frame_index)
                manifest["progress"]["completed_frames"] = len(committed)
                _write_manifest(job_id, manifest)

            if chunk_indices:
                manifest["completed_chunks"] = [
                    item for item in manifest.get("completed_chunks", []) if item["index"] != chunk_index
                ] + [{
                    "index": chunk_index,
                    "frame_indices": chunk_indices,
                    "timestamps": chunk_timestamps,
                }]
                manifest["progress"]["completed_chunks"] = len(manifest["completed_chunks"])
                _write_manifest(job_id, manifest)
            if window_count < chunk_size:
                break
            overlap_frames = recent_frames
            chunk_index += 1
    finally:
        cap.release()
    total_frames = next_index
    manifest["progress"]["total_frames"] = total_frames
    manifest["progress"]["total_chunks"] = max(
        1, int(np.ceil(max(0, total_frames - overlap) / max(1, chunk_size - overlap))),
    )
    _write_manifest(job_id, manifest)
    if not committed and total_frames:
        raise RestorationError("No frames were processed.")
    timestamps = [frame_timestamp(index) for index in range(total_frames)]
    _encode_result(job_id, input_path, metadata, total_frames, timestamps)


def _encode_result(
    job_id: str, input_path: Path, metadata: dict[str, Any], total_frames: int, timestamps: list[float],
) -> None:
    job_dir = _job_dir(job_id)
    frame_dir = job_dir / "frames"
    expected = [frame_dir / f"{index:09d}.png" for index in range(total_frames)]
    missing = [str(path.name) for path in expected if not path.is_file()]
    if missing:
        raise RestorationError(f"Cannot reconstruct video; {len(missing)} frame(s) are missing.")
    output_path = job_dir / "enhanced.mp4"
    fps = metadata["frame_rate"]
    start_time = timestamps[0] if timestamps else 0.0
    normalized = []
    for timestamp in timestamps:
        value = max(0.0, float(timestamp) - start_time)
        if normalized and value <= normalized[-1]:
            value = normalized[-1] + 1 / fps
        normalized.append(value)
    concat_path = job_dir / "frames.ffconcat"
    concat_lines = ["ffconcat version 1.0"]
    for index, frame_path in enumerate(expected):
        if index + 1 < total_frames:
            duration = normalized[index + 1] - normalized[index]
        else:
            duration = metadata["duration_seconds"] - normalized[index]
        if duration <= 0:
            duration = 1 / fps
        concat_lines.extend((
            f"file 'frames/{frame_path.name}'",
            "option framerate 1000000",
            f"duration {duration:.9f}",
        ))
    if expected:
        concat_lines.append(f"file 'frames/{expected[-1].name}'")
    concat_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    command = [
        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
        "-i", str(concat_path), "-i", str(input_path),
        "-map", "0:v:0", "-map", "1:a?", "-fps_mode", "vfr", "-c:v", "libx264",
        "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-t", f"{metadata['duration_seconds']:.6f}",
        "-movflags", "+faststart", str(output_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, timeout=max(300, int(metadata["duration_seconds"] * 10)))
    except FileNotFoundError as error:
        raise RestorationError("FFmpeg is required. Install FFmpeg and ensure ffmpeg is on PATH.") from error
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise RestorationError(f"FFmpeg could not reconstruct the output video: {error}") from error
    validated = _probe_video(output_path)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RestorationError("FFmpeg returned without creating a valid output file.")
    if abs(validated["duration_seconds"] - metadata["duration_seconds"]) > max(0.1, 1 / metadata["frame_rate"]):
        raise RestorationError("The reconstructed video duration does not match the source.")
    if abs(validated["frame_rate"] - metadata["frame_rate"]) > max(0.01, metadata["frame_rate"] * 0.0001):
        raise RestorationError("The reconstructed video frame rate does not match the source.")
    if (validated["width"], validated["height"]) != (metadata["width"], metadata["height"]):
        raise RestorationError("The reconstructed video resolution does not match the source.")
    if validated["has_audio"] != metadata["has_audio"]:
        raise RestorationError("The reconstructed video audio stream does not match the source.")


@spaces.GPU
def process_job(job_id: str) -> dict[str, Any]:
    lock_descriptor = _acquire_job_lock(job_id)
    try:
        manifest = _read_manifest(job_id)
        if manifest["status"] in {"cancelled", "cancelling"} or _cancel_requested(job_id, threading.Event()):
            manifest["status"] = "cancelled"
            manifest["error"] = "Job cancelled by user."
            _write_manifest(job_id, manifest)
            return manifest
        if manifest["status"] != "queued":
            raise RestorationError(f"Job cannot be processed from status {manifest['status']}.")
        manifest["status"] = "running"
        _write_manifest(job_id, manifest)
        with _jobs_lock:
            cancel_event = _cancel_events.setdefault(job_id, threading.Event())
        _process_video(job_id, manifest, cancel_event)
        manifest = _read_manifest(job_id)
        if _cancel_requested(job_id, cancel_event):
            manifest["status"] = "cancelled"
        else:
            manifest["status"] = "completed"
            manifest["result_file"] = "enhanced.mp4"
            manifest["progress"]["completed_frames"] = manifest["progress"]["total_frames"]
        _write_manifest(job_id, manifest)
        if manifest["status"] == "completed":
            shutil.rmtree(_job_dir(job_id) / "frames", ignore_errors=True)
            for temporary_file in (manifest["input_file"], manifest.get("timestamp_file"), "frames.ffconcat"):
                if temporary_file:
                    try:
                        (_job_dir(job_id) / temporary_file).unlink()
                    except OSError:
                        pass
    except InterruptedError as error:
        manifest = _read_manifest(job_id)
        manifest["status"] = "cancelled"
        manifest["error"] = str(error)
        _write_manifest(job_id, manifest)
    except Exception as error:
        manifest = _read_manifest(job_id)
        if manifest["status"] not in {"completed", "cancelled"}:
            manifest["status"] = "failed"
            manifest["error"] = str(error)
            _write_manifest(job_id, manifest)
    finally:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        with _jobs_lock:
            _cancel_events.pop(job_id, None)
        _release_job_lock(lock_descriptor)
    return _read_manifest(job_id)


def record_job_error(job_id: str) -> dict[str, Any]:
    """Persist failures that occur while ZeroGPU allocates or queues a job."""
    manifest = _read_manifest(job_id)
    if manifest["status"] == "queued":
        manifest["status"] = "failed"
        manifest["error"] = "GPU allocation or processing failed. Check the Space quota and retry or resume."
        _write_manifest(job_id, manifest)
    return manifest


def get_job_result(job_id: str) -> str:
    manifest = _read_manifest(job_id)
    if manifest["status"] != "completed" or manifest.get("result_file") != "enhanced.mp4":
        raise RestorationError("The output is not available until processing and validation are complete.")
    result = _job_dir(job_id) / "enhanced.mp4"
    if not result.is_file() or result.stat().st_size == 0:
        raise RestorationError("The validated result file is no longer available.")
    return str(result)


def clean_expired_jobs(max_age_days: int = 7) -> int:
    """Delete old job directories without following symlinks."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = __import__("time").time() - max_age_days * 86400
    removed = 0
    for entry in DATA_DIR.iterdir():
        if not re.fullmatch(r"[a-f0-9]{32}", entry.name) or entry.is_symlink() or not entry.is_dir():
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry)
                removed += 1
        except OSError:
            continue
    return removed


def recover_interrupted_jobs() -> int:
    """Mark jobs left running by a prior process as resumable."""
    root = DATA_DIR.resolve()
    if not root.is_dir():
        return 0
    recovered = 0
    for path in root.glob("*/manifest.json"):
        try:
            path.resolve().relative_to(root)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("status") in {"queued", "running", "cancelling"}:
                manifest["status"] = "interrupted"
                manifest["error"] = "The worker stopped before this job completed. Resume to continue."
                _write_manifest(path.parent.name, manifest)
                recovered += 1
        except (OSError, ValueError, json.JSONDecodeError, RestorationError):
            continue
    return recovered
