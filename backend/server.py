"""
backend/server.py - FastAPI server for automatedub.

Provides REST and WebSocket endpoints:
- POST /dub: Start a dubbing job (mock or real).
- GET /ws/progress/{job_id}: Stream real-time progress lines via WebSocket.
- GET /result/{job_id}: Query job status and retrieve final output path.
- GET /download/{job_id}: Directly download the resulting dubbed MP4 video.
"""

import asyncio
import io
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

# Ensure project root is importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Global Mock Mode configuration (via env var or startup argument)
MOCK_MODE_GLOBAL: bool = (
    "--mock" in sys.argv
    or os.environ.get("MOCK_MODE", "").strip().lower() in ("1", "true", "yes")
)


# -----------------------------------------------------------------------------
# Thread-Safe Stdout Interceptor for Real Pipeline Progress Streaming
# -----------------------------------------------------------------------------
class ThreadStdoutInterceptor:
    """
    Intercepts sys.stdout writes per thread, allowing the real pipeline's
    print statements to be captured and routed to the corresponding WebSocket.
    """

    def __init__(self, original_stdout):
        self._original = original_stdout
        self._handlers: Dict[int, Callable[[str], None]] = {}
        self._lock = threading.Lock()

    def register_handler(self, thread_id: int, handler: Callable[[str], None]) -> None:
        with self._lock:
            self._handlers[thread_id] = handler

    def unregister_handler(self, thread_id: int) -> None:
        with self._lock:
            self._handlers.pop(thread_id, None)

    def write(self, text: str) -> int:
        # Always mirror to real stdout
        written = self._original.write(text)
        self._original.flush()

        # Route to thread handler if active
        tid = threading.get_ident()
        with self._lock:
            handler = self._handlers.get(tid)
        if handler:
            handler(text)
        return written

    def flush(self) -> None:
        self._original.flush()

    def isatty(self) -> bool:
        return getattr(self._original, "isatty", lambda: False)()


_stdout_interceptor = ThreadStdoutInterceptor(sys.stdout)
sys.stdout = _stdout_interceptor


# -----------------------------------------------------------------------------
# In-Memory Job Store and Connection Manager
# -----------------------------------------------------------------------------
class JobState:
    """Holds the runtime state and logs for a single dubbing job."""

    def __init__(self, job_id: str, url: str, voice_gender: Optional[str], mock: bool):
        self.job_id = job_id
        self.url = url
        self.voice_gender = voice_gender
        self.mock = mock
        self.status: str = "queued"  # "queued", "running", "done", "error"
        self.output_path: Optional[str] = None
        self.error: Optional[str] = None
        self.logs: List[str] = []
        self.created_at: float = time.time()
        self.completed_at: Optional[float] = None
        self.subscribers: Set[asyncio.Queue] = set()
        self.lock = asyncio.Lock()


class JobManager:
    """Manages in-memory job states and active WebSocket listeners."""

    def __init__(self):
        self.jobs: Dict[str, JobState] = {}
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop

    def create_job(self, url: str, voice_gender: Optional[str], mock: bool) -> JobState:
        job_id = str(uuid.uuid4())
        job = JobState(job_id=job_id, url=url, voice_gender=voice_gender, mock=mock)
        self.jobs[job_id] = job
        return job

    def get_job(self, job_id: str) -> Optional[JobState]:
        return self.jobs.get(job_id)

    def add_log(self, job_id: str, line: str) -> None:
        """Appends a log line and immediately broadcasts it to WebSocket listeners."""
        job = self.jobs.get(job_id)
        if not job:
            return

        cleaned_line = line.rstrip("\r\n")
        if not cleaned_line:
            return

        job.logs.append(cleaned_line)

        # Notify any active WebSocket queues
        for queue in list(job.subscribers):
            try:
                queue.put_nowait(cleaned_line)
            except Exception:
                pass

    def add_log_threadsafe(self, job_id: str, line: str) -> None:
        """Thread-safe variant called from background worker threads."""
        if self.loop and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.add_log, job_id, line)
        else:
            self.add_log(job_id, line)

    def update_status(
        self,
        job_id: str,
        status: str,
        output_path: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        job = self.jobs.get(job_id)
        if not job:
            return
        job.status = status
        if output_path:
            job.output_path = os.path.abspath(output_path)
        if error:
            job.error = error
        if status in ("done", "error"):
            job.completed_at = time.time()


job_manager = JobManager()


# -----------------------------------------------------------------------------
# FastAPI App & Middleware
# -----------------------------------------------------------------------------
app = FastAPI(
    title="Automatedub API",
    description="FastAPI Backend for the automated video dubbing pipeline.",
    version="1.0.0",
)

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    job_manager.set_loop(asyncio.get_running_loop())


# -----------------------------------------------------------------------------
# Request & Response Models
# -----------------------------------------------------------------------------
class DubRequest(BaseModel):
    url: str = Field(..., description="YouTube video URL to dub into English.")
    voice_gender: Optional[str] = Field(
        None, description="Optional override: 'male' or 'female'. None auto-detects gender."
    )
    mock: bool = Field(
        False, description="Set to True to simulate pipeline execution with realistic timing."
    )


class DubResponse(BaseModel):
    job_id: str
    status: str
    mock: bool
    message: str


# -----------------------------------------------------------------------------
# Pipeline Execution Workers (Mock & Real)
# -----------------------------------------------------------------------------
async def run_mock_pipeline(job_id: str) -> None:
    """
    Simulates a realistic 15-20 second dubbing run with authentic progress lines
    and outputs a sample/dummy video.
    """
    job_manager.update_status(job_id, status="running")

    # Sequence of realistic simulated logs with sleep durations totaling ~17.5 seconds
    mock_timeline = [
        ("=== STAGE 1: DOWNLOAD ===", 1.0),
        ("[download] 0% of video...", 0.8),
        ("[download] 25% of video...", 0.8),
        ("[download] 50% of video...", 0.8),
        ("[download] 75% of video...", 0.8),
        ("[download] 100% of video...", 0.8),
        ("[main] Stage 1 complete in 4.00s: video='samples/output/source.mp4', audio='samples/output/source.wav' (18.20s)", 1.0),
        ("=== STAGE 2: TRANSCRIBE & TRANSLATE ===", 1.0),
        ("[transcribe] Language detected: German (de) with probability 0.98", 1.0),
        ("[transcribe] 00:00:00 -> 00:00:04 | Hallo und herzlich willkommen.", 1.2),
        ("[transcribe] 00:00:04 -> 00:00:10 | Dies ist eine Test-Demonstration der automatischen Synchronisation.", 1.2),
        ("[transcribe] 00:00:10 -> 00:00:18 | Vielen Dank fürs Zuschauen!", 1.2),
        ("[main] Stage 2 complete in 4.60s: transcribed 3 segments.", 1.0),
        ("=== STAGE 3: SYNTHESIZE SPEECH ===", 1.0),
        ("[synthesize] Gender: male (auto-detected, confidence: 92.1%, avg F0: 124.5Hz) -> Selected voice: en-US-ChristopherNeural", 0.8),
        ("[synthesize] Synthesizing 3 segments...", 0.6),
        ("[synthesize] Segment 1/3 (0.00s - 4.00s): raw duration: 3.75s vs. final written duration: 4.00s (target: 4.00s) [padded 0.25s silence (no stretch)]", 1.0),
        ("[synthesize] Segment 2/3 (4.00s - 10.00s): raw duration: 5.60s vs. final written duration: 6.00s (target: 6.00s) [padded 0.40s silence (no stretch)]", 1.0),
        ("[synthesize] Segment 3/3 (10.00s - 18.20s): raw duration: 7.60s vs. final written duration: 8.20s (target: 8.20s) [padded 0.60s silence (no stretch)]", 1.0),
        ("[synthesize] All 3 segments synthesized successfully.", 0.6),
        ("[main] Stage 3 complete in 4.40s: synthesized 3 audio segments.", 1.0),
        ("=== STAGE 4: REMIX & MUX ===", 1.0),
        ("[remix] Audio track breakdown: 16.95s speech vs. 1.25s silence", 0.8),
        ("[remix] segment at 0.00s placed at timeline position 0.00s", 0.5),
        ("[remix] segment at 4.00s placed at timeline position 4.00s", 0.5),
        ("[remix] segment at 10.00s placed at timeline position 10.00s", 0.5),
        ("[remix] muxing audio into final video...", 1.2),
        (f"[remix] Dubbed video successfully created: samples/output/mock_dubbed_{job_id[:8]}.mp4 (533.9 KB)", 0.8),
        (f"[main] Stage 4 complete in 2.20s: output='samples/output/mock_dubbed_{job_id[:8]}.mp4'", 0.8),
        ("==================================================", 0.2),
        ("[main] Pipeline finished successfully!", 0.2),
        ("[main] Total elapsed time: 17.20s (0m 17.20s)", 0.2),
        (f"[main] Final dubbed video: samples/output/mock_dubbed_{job_id[:8]}.mp4", 0.2),
        ("==================================================", 0.2),
    ]

    for line, sleep_time in mock_timeline:
        job_manager.add_log(job_id, line)
        await asyncio.sleep(sleep_time)

    # Provide a placeholder output video file
    output_dir = os.path.abspath("samples/output")
    os.makedirs(output_dir, exist_ok=True)
    target_mock_video = os.path.join(output_dir, f"mock_dubbed_{job_id[:8]}.mp4")

    # Copy an existing small sample video if present, or generate a tiny 3-second dummy MP4
    candidate_sample = os.path.abspath("samples/input/jNQXAC9IVRw.mp4")
    if os.path.exists(candidate_sample):
        shutil.copyfile(candidate_sample, target_mock_video)
    else:
        # Generate a small 3-second dummy MP4 with ffmpeg if no sample exists
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=3:size=320x240:rate=30",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=24000:cl=mono",
            "-t",
            "3",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            target_mock_video,
        ]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        except Exception:
            pass

    job_manager.update_status(job_id, status="done", output_path=target_mock_video)


def run_real_pipeline_sync(job_id: str, url: str, voice_gender: Optional[str]) -> None:
    """
    Executes the real pipeline in a dedicated worker thread, routing stdout prints
    directly to the job's WebSocket stream in real time.
    """
    import main

    tid = threading.get_ident()
    job_manager.update_status(job_id, status="running")

    line_buffer = ""

    def on_stdout_chunk(text: str) -> None:
        nonlocal line_buffer
        line_buffer += text
        while "\n" in line_buffer:
            line, line_buffer = line_buffer.split("\n", 1)
            line = line.rstrip("\r")
            if line:
                job_manager.add_log_threadsafe(job_id, line)

    _stdout_interceptor.register_handler(tid, on_stdout_chunk)

    try:
        output_dir = os.path.abspath("samples/output")
        final_video_path = main.run_pipeline(
            url=url,
            output_dir=output_dir,
            voice_gender=voice_gender,
        )
        if line_buffer.strip():
            job_manager.add_log_threadsafe(job_id, line_buffer.strip())

        job_manager.update_status(job_id, status="done", output_path=final_video_path)
    except SystemExit as err:
        code = getattr(err, "code", 1)
        err_msg = f"Pipeline exited with code {code}"
        job_manager.add_log_threadsafe(job_id, f"[server] Error: {err_msg}")
        job_manager.update_status(job_id, status="error", error=err_msg)
    except Exception as err:
        err_msg = str(err)
        job_manager.add_log_threadsafe(job_id, f"[server] Error: {err_msg}")
        job_manager.update_status(job_id, status="error", error=err_msg)
    finally:
        _stdout_interceptor.unregister_handler(tid)


# -----------------------------------------------------------------------------
# REST Endpoints
# -----------------------------------------------------------------------------
@app.get("/")
async def root():
    return {
        "service": "Automatedub Backend API",
        "mock_mode_global": MOCK_MODE_GLOBAL,
        "endpoints": {
            "POST /dub": "Start dubbing job",
            "WS /ws/progress/{job_id}": "Live WebSocket progress stream",
            "GET /result/{job_id}": "Query job status & output path",
            "GET /download/{job_id}": "Download resulting video",
        },
    }


@app.post("/dub", response_model=DubResponse, status_code=202)
async def start_dub_job(req: DubRequest):
    """
    Starts a new dubbing job in a background task (mock or real).
    """
    clean_url = req.url.strip()
    if not clean_url:
        raise HTTPException(status_code=400, detail="A valid 'url' string must be provided.")

    # Determine mock status: explicit flag in body, or global MOCK_MODE
    effective_mock = req.mock or MOCK_MODE_GLOBAL

    job = job_manager.create_job(
        url=clean_url,
        voice_gender=req.voice_gender,
        mock=effective_mock,
    )

    if effective_mock:
        asyncio.create_task(run_mock_pipeline(job.job_id))
    else:
        # Run real pipeline in a separate thread so asyncio event loop is never blocked
        thread = threading.Thread(
            target=run_real_pipeline_sync,
            args=(job.job_id, clean_url, req.voice_gender),
            daemon=True,
        )
        thread.start()

    return DubResponse(
        job_id=job.job_id,
        status="queued",
        mock=effective_mock,
        message="Dubbing job scheduled successfully.",
    )


@app.get("/result/{job_id}")
async def get_job_result(job_id: str):
    """
    Returns job status and, once complete, a downloadable path and URL to the output video.
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job with id '{job_id}' not found.")

    download_url = None
    if job.status == "done" and job.output_path and os.path.exists(job.output_path):
        download_url = f"/download/{job.job_id}"

    return {
        "job_id": job.job_id,
        "status": job.status,
        "mock": job.mock,
        "error": job.error,
        "output_path": job.output_path,
        "download_url": download_url,
        "created_at": job.created_at,
        "completed_at": job.completed_at,
        "total_logs": len(job.logs),
    }


@app.get("/download/{job_id}")
async def download_video(job_id: str):
    """
    Directly streams or downloads the final dubbed MP4 video for a completed job.
    """
    job = job_manager.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job with id '{job_id}' not found.")

    if job.status != "done" or not job.output_path:
        raise HTTPException(
            status_code=400,
            detail=f"Job '{job_id}' is not yet complete (current status: {job.status}).",
        )

    if not os.path.exists(job.output_path):
        raise HTTPException(status_code=404, detail="Output video file does not exist on disk.")

    filename = os.path.basename(job.output_path)
    return FileResponse(
        path=job.output_path,
        media_type="video/mp4",
        filename=filename,
    )


# -----------------------------------------------------------------------------
# WebSocket Progress Streaming Endpoint
# -----------------------------------------------------------------------------
@app.websocket("/ws/progress/{job_id}")
async def websocket_progress(websocket: WebSocket, job_id: str):
    """
    WebSocket endpoint streaming live progress lines to connected frontend clients.
    Replays all prior logs immediately upon connection so clients never miss earlier stages.
    """
    await websocket.accept()

    job = job_manager.get_job(job_id)
    if not job:
        await websocket.send_text(f"[error] Job '{job_id}' not found.")
        await websocket.close(code=1008)
        return

    # 1. Send all existing logs to catch the client up
    for line in job.logs:
        await websocket.send_text(line)

    # If the job is already done or errored, close gracefully
    if job.status in ("done", "error"):
        await websocket.close()
        return

    # 2. Subscribe to live progress updates
    queue: asyncio.Queue = asyncio.Queue()
    job.subscribers.add(queue)

    try:
        while True:
            try:
                # Wait for next progress line or check job completion
                line = await asyncio.wait_for(queue.get(), timeout=1.0)
                await websocket.send_text(line)
            except asyncio.TimeoutError:
                # Check if job finished while waiting
                if job.status in ("done", "error") and queue.empty():
                    break
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        job.subscribers.discard(queue)
        try:
            await websocket.close()
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    print(f"Starting Automatedub FastAPI Server on http://localhost:{port} (Mock Mode: {MOCK_MODE_GLOBAL})")
    uvicorn.run(app, host="0.0.0.0", port=port)
