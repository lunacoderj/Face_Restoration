# Natural Face Restoration

A Python/Gradio video-restoration service designed for Hugging Face ZeroGPU. It inspects uploaded media with FFprobe, processes frames sequentially in configurable batches (20 seconds by default), restores detected faces with CodeFormer, and encodes one continuous MP4 with the source audio attached once. Original non-face pixels are preserved with a feathered face mask. Processing state and completed frame chunks are persisted in a manifest so interrupted jobs can be resumed.

## Requirements and setup

- Python 3.10 or newer
- FFmpeg **and** FFprobe available on `PATH`
- A Hugging Face ZeroGPU Space for GPU restoration (local CPU-only execution supports metadata inspection and job preparation, not model inference)
- Persistent writable storage for resume support; set `RESTORATION_DATA_DIR` to the mounted storage location. Without persistent storage, jobs live in `.restoration_jobs` and are removed after seven days.

Install the system FFmpeg package with your platform's package manager. For example, on Debian/Ubuntu:

```bash
sudo apt-get update && sudo apt-get install -y ffmpeg
```

Install Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

CodeFormer provides the model architecture and checkpoint setup. Clone its upstream source, make it importable, and place the pretrained checkpoint at `weights/CodeFormer/codeformer.pth`:

```bash
git clone https://github.com/sczhou/CodeFormer.git /tmp/CodeFormer
mkdir -p weights/CodeFormer
wget -O weights/CodeFormer/codeformer.pth \
  https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth
export PYTHONPATH="/tmp/CodeFormer${PYTHONPATH:+:$PYTHONPATH}"
```

Install dependencies using the repository's `requirements.txt`; do not install CodeFormer's legacy requirements file, which may replace the pinned Gradio version. If using another CodeFormer source or checkpoint location, set `PYTHONPATH` and `CODEFORMER_CHECKPOINT` accordingly. The app deliberately does not download model weights at runtime. Use trusted upstream model weights. `torch.load(..., weights_only=True)` is used when loading the checkpoint.

GFPGAN is a fallback if CodeFormer source or weights are unavailable. To enable it, download the official `GFPGANv1.4.pth` checkpoint to `weights/GFPGANv1.4.pth`, or set `GFPGAN_CHECKPOINT` to its location:

```bash
wget -O weights/GFPGANv1.4.pth \
  https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth
```

CodeFormer remains the primary restoration engine. The facexlib RetinaFace detector may populate its detection-weight cache on first use; warm the model once in the Space or allow the runtime to access its official model host.

Run locally:

```bash
python app.py
```

For Hugging Face Spaces, select the ZeroGPU hardware and use `app.py` as the Gradio entry point. The processing callback is wrapped with the supported `spaces.GPU` decorator; FFprobe inspection and upload preparation do not request GPU allocation. GPU quota exhaustion and unavailable allocations are reported as failed jobs with details in the manifest.

## Configuration and job lifecycle

- CodeFormer fidelity is configurable from `0` to `1`; the default `0.7` favors input identity over aggressive restoration.
- Batch duration defaults to 20 seconds and can be configured from 1 to 120 seconds. Two frames overlap adjacent batches; overlap frames are not duplicated in the final output. FFprobe timestamps and original frame indices are recorded per completed chunk and used to reconstruct variable-frame-rate input timing.
- Only face regions are restored. RetinaFace detection, bounding-box tracking, smoothed boxes, and feathered masks limit changes and reduce temporal flicker.
- Output is assembled from lossless PNG frame files into one H.264 MP4 using FFmpeg (`slow`, CRF 18, `yuv420p`). The original audio stream is mapped once and encoded as AAC. Output is returned only after FFprobe validates the result, duration, frame rate, and audio presence.
- `RESTORATION_MAX_UPLOAD_BYTES` sets the upload limit (default 1,000,000,000 bytes).
- Set `RESTORATION_UPLOAD_DIR` when Gradio's temporary upload directory is customized; otherwise the backend accepts uploads from Gradio's configured temporary directory.
- Completed jobs retain the result and manifest; source/intermediate frames are deleted after successful validation. Expired job directories are cleaned at startup after seven days. Call `clean_expired_jobs(max_age_days=...)` for a custom retention period.
- A manifest contains job status, actual completed-frame/chunk counts, media metadata, errors, and the chunk completion index list. Jobs left queued/running after a process restart are marked `interrupted`. Use Resume to continue from completed chunks. Cancellation is cooperative and checked between frames.

## Gradio API

The app publishes named Gradio endpoints:

| API name | Purpose |
| --- | --- |
| `/submit_job` | Copy an uploaded video into job storage, create a queued job, and return its ID |
| `/process_job` | Run the queued job through the ZeroGPU-decorated processing callback |
| `/job_status` | Return status, metadata, chunk/frame progress, and error details |
| `/job_result` | Return the enhanced MP4 only after completion and validation |
| `/cancel_job` | Request cancellation of a queued or running job |
| `/resume_job` | Resume a failed, cancelled, or interrupted job from its manifest |
| `/analyze_video` | Run CPU-only FFprobe metadata inspection |

Use the Gradio API at `/gradio_api` (interactive docs are available from the app's API page). Example with `gradio_client`:

```python
from gradio_client import Client, handle_file

client = Client("https://YOUR_USERNAME-YOUR_SPACE.hf.space")
job_id = client.predict(
    video=handle_file("sample.mp4"),
    fidelity=0.7,
    batch_seconds=20,
    api_name="/submit_job",
)
processing = client.submit(job_id, api_name="/process_job")
status = client.predict(job_id=job_id, api_name="/job_status")
while status["status"] in {"queued", "running", "cancelling"}:
    import time
    time.sleep(2)
    status = client.predict(job_id=job_id, api_name="/job_status")
processing.result()
if status["status"] == "completed":
    output = client.predict(job_id=job_id, api_name="/job_result")
else:
    raise RuntimeError(status.get("error") or status["status"])
```

The HTTP Gradio call interface is `POST /gradio_api/call/{api_name}`; it returns an event ID and a result stream at `GET /gradio_api/call/{api_name}/{event_id}`. The UI automatically runs the `process_job` stage after submission; API clients call `/process_job` after `/submit_job`. `job_status` can be called independently while the GPU callback processes a submitted job. API access does not bypass the Space's queue or GPU quota.

## Development and tests

Run the focused backend tests:

```bash
python -m unittest discover -s tests -v
```

Before accepting longer clips, test short sample videos that include audio, no audio, multiple faces, and no faces. Confirm the returned MP4's duration, frame rate, audio presence, and visual quality.
