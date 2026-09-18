# Automatedub Backend Server

FastAPI backend server providing REST and WebSocket APIs for the Automatedub AI video dubbing pipeline.

---

## 1. Installation

Install backend dependencies:

```bash
pip install -r backend/requirements.txt
```

---

## 2. Running the Server

### Normal Mode (Real Pipeline)
```bash
uvicorn backend.server:app --reload --port 8000
```
Or:
```bash
python backend/server.py
```

The server runs at: `http://localhost:8000`
Interactive API Docs (Swagger): `http://localhost:8000/docs`

---

## 3. Mock Mode

Mock mode simulates a realistic 15–20 second pipeline run, emitting authentic progress lines across all 4 stages (Download, Transcribe, Synthesize, Remix) and outputting a sample video. This enables rapid frontend development and automated UI testing without GPU/Whisper inference or network downloads.

You can toggle Mock Mode in three ways:

### Option A: Per-Request via Request Body (Recommended for Frontend)
Send `"mock": true` in the POST `/dub` request body:
```json
{
  "url": "https://www.youtube.com/watch?v=sample",
  "voice_gender": null,
  "mock": true
}
```

### Option B: Environment Variable
Set `MOCK_MODE=true` before launching the server:
- **Windows (PowerShell)**:
  ```powershell
  $env:MOCK_MODE="true"
  uvicorn backend.server:app --port 8000
  ```
- **Linux / macOS**:
  ```bash
  export MOCK_MODE=true
  uvicorn backend.server:app --port 8000
  ```

### Option C: CLI Startup Flag
```bash
python backend/server.py --mock
```

---

## 4. API Endpoints

### 1. `POST /dub`
Starts a new dubbing job in the background.

- **Request Body**:
  ```json
  {
    "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "voice_gender": "male", // "male", "female", or null (auto-detect)
    "mock": true             // boolean
  }
  ```
- **Response (202 Accepted)**:
  ```json
  {
    "job_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "status": "queued",
    "mock": true,
    "message": "Dubbing job scheduled successfully."
  }
  ```

### 2. `WebSocket /ws/progress/{job_id}`
Streams real-time progress text lines directly to the client.
- When a client connects or reconnects, all past log lines for the job are immediately replayed first.
- Progress updates are streamed line-by-line as they occur.
- Works identically in both mock and real mode.

**Frontend JavaScript Example**:
```javascript
const socket = new WebSocket(`ws://localhost:8000/ws/progress/${jobId}`);

socket.onmessage = (event) => {
  console.log("Progress line:", event.data);
  // Example data: "=== STAGE 1: DOWNLOAD ===", "[download] 50% of video...", etc.
};

socket.onclose = () => {
  console.log("WebSocket connection closed (job completed or disconnected).");
};
```

### 3. `GET /result/{job_id}`
Retrieves the status and final video path of a job.

- **Response**:
  ```json
  {
    "job_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "status": "done",       // "queued", "running", "done", "error"
    "mock": true,
    "error": null,
    "output_path": "C:\\Projects\\autmatedub-project\\samples\\output\\mock_dubbed_3fa85f64.mp4",
    "download_url": "/download/3fa85f64-5717-4562-b3fc-2c963f66afa6",
    "created_at": 1726665000.0,
    "completed_at": 1726665017.2,
    "total_logs": 34
  }
  ```

### 4. `GET /download/{job_id}`
Streams or downloads the final dubbed `.mp4` video directly as `video/mp4`.

---

## 5. CORS
CORS is preconfigured to accept requests from:
- `http://localhost:5173` (Vite)
- `http://localhost:3000` (Next.js / CRA)
- `http://127.0.0.1:5173`
- `http://127.0.0.1:3000`
