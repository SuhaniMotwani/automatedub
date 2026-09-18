# Automatedub Frontend (React + Vite)

A modern, responsive React interface for the Automatedub AI video dubbing pipeline.

---

## 1. Setup & Installation

Navigate to the `frontend/` directory and install dependencies:

```bash
cd frontend
npm install
```

---

## 2. Running the Development Server

Start the local Vite development server:

```bash
npm run dev
```

The application will be available at: **http://localhost:5173**

> **Note**: Ensure the FastAPI backend is running on `http://localhost:8000` (e.g. via `uvicorn backend.server:app --reload --port 8000`).

---

## 3. Key Features

- **Intuitive Dubbing Controls**:
  - **YouTube URL Input**: Enter any public YouTube video URL to be processed.
  - **Voice Matching Selector**: Choose between automatic pitch/gender detection (default) or explicit male/female voice selection.
  - **Mock Mode Toggle**: Enabled by default for rapid ~17-second simulated pipeline runs without GPU, Whisper models, or network downloads.
- **Live Terminal-Style Progress Panel**:
  - Streams real-time pipeline output over WebSockets (`ws://localhost:8000/ws/progress/{job_id}`).
  - Auto-scrolls and color-codes stages and operations (`[download]`, `[transcribe]`, `[synthesize]`, `[remix]`).
- **Interactive Video Preview & Direct Download**:
  - Once dubbing completes, a direct download link and embedded HTML5 video preview player automatically display the resulting dubbed `.mp4` video.
- **Robust Error Handling**:
  - Clean error banners and disable/loading states during active jobs.
