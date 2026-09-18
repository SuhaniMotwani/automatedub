import React, { useState, useEffect, useRef } from 'react';

const BACKEND_HTTP = 'http://localhost:8000';
const BACKEND_WS = 'ws://localhost:8000';

export default function App() {
  const [url, setUrl] = useState('https://www.youtube.com/watch?v=jNQXAC9IVRw');
  const [voiceGender, setVoiceGender] = useState('');
  const [mockMode, setMockMode] = useState(true);

  const [status, setStatus] = useState('idle'); // 'idle' | 'submitting' | 'running' | 'done' | 'error'
  const [jobId, setJobId] = useState(null);
  const [logs, setLogs] = useState([]);
  const [downloadUrl, setDownloadUrl] = useState(null);
  const [errorMessage, setErrorMessage] = useState(null);

  const terminalEndRef = useRef(null);
  const wsRef = useRef(null);
  const pollIntervalRef = useRef(null);

  // Auto-scroll terminal to bottom when new logs arrive
  useEffect(() => {
    if (terminalEndRef.current) {
      terminalEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [logs]);

  // Cleanup WebSocket and polling on unmount
  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
      if (pollIntervalRef.current) {
        clearInterval(pollIntervalRef.current);
      }
    };
  }, []);

  // Poll for job completion as a reliable sync fallback
  const startPollingResult = (id) => {
    if (pollIntervalRef.current) clearInterval(pollIntervalRef.current);

    pollIntervalRef.current = setInterval(async () => {
      try {
        const res = await fetch(`${BACKEND_HTTP}/result/${id}`);
        if (!res.ok) return;
        const data = await res.json();

        if (data.status === 'done') {
          clearInterval(pollIntervalRef.current);
          setStatus('done');
          // Formulate full absolute download URL
          setDownloadUrl(`${BACKEND_HTTP}/download/${id}`);
        } else if (data.status === 'error') {
          clearInterval(pollIntervalRef.current);
          setStatus('error');
          setErrorMessage(data.error || 'Pipeline execution encountered an error.');
        }
      } catch (err) {
        // Polling network hiccup; continue trying
      }
    }, 1500);
  };

  const handleStartDubbing = async (e) => {
    e.preventDefault();

    const trimmedUrl = url.trim();
    if (!trimmedUrl) {
      setErrorMessage('Please enter a valid YouTube URL.');
      return;
    }

    // Reset state for new run
    setErrorMessage(null);
    setDownloadUrl(null);
    setLogs([`[client] Submitting dubbing job (mock=${mockMode})...`]);
    setStatus('submitting');

    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    if (pollIntervalRef.current) {
      clearInterval(pollIntervalRef.current);
    }

    try {
      const response = await fetch(`${BACKEND_HTTP}/dub`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: trimmedUrl,
          voice_gender: voiceGender ? voiceGender : null,
          mock: mockMode,
        }),
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || `Server returned error ${response.status}`);
      }

      const data = await response.json();
      const currentJobId = data.job_id;
      setJobId(currentJobId);
      setStatus('running');
      setLogs((prev) => [...prev, `[client] Job scheduled with ID: ${currentJobId}`]);

      // Connect to WebSocket for real-time progress streaming
      const wsUrl = `${BACKEND_WS}/ws/progress/${currentJobId}`;
      const socket = new WebSocket(wsUrl);
      wsRef.current = socket;

      socket.onopen = () => {
        setLogs((prev) => [...prev, `[client] Connected to progress stream.`]);
      };

      socket.onmessage = (event) => {
        const line = event.data;
        setLogs((prev) => [...prev, line]);

        if (line.includes('Pipeline finished successfully!') || line.includes('Dubbed video successfully created:')) {
          // Check result immediately upon successful finish
          setTimeout(() => {
            fetch(`${BACKEND_HTTP}/result/${currentJobId}`)
              .then((r) => r.json())
              .then((resData) => {
                if (resData.status === 'done') {
                  setStatus('done');
                  setDownloadUrl(`${BACKEND_HTTP}/download/${currentJobId}`);
                  if (pollIntervalRef.current) clearInterval(pollIntervalRef.current);
                }
              })
              .catch(() => {});
          }, 600);
        }
      };

      socket.onerror = (err) => {
        console.warn('WebSocket error:', err);
      };

      socket.onclose = () => {
        // When socket closes, perform a final status poll
        fetch(`${BACKEND_HTTP}/result/${currentJobId}`)
          .then((r) => r.json())
          .then((resData) => {
            if (resData.status === 'done') {
              setStatus('done');
              setDownloadUrl(`${BACKEND_HTTP}/download/${currentJobId}`);
            } else if (resData.status === 'error') {
              setStatus('error');
              setErrorMessage(resData.error || 'Dubbing job failed.');
            }
          })
          .catch(() => {});
      };

      // Also start interval polling as a fallback
      startPollingResult(currentJobId);
    } catch (err) {
      setStatus('error');
      setErrorMessage(err.message || 'Failed to communicate with backend server.');
      setLogs((prev) => [...prev, `[client] Error: ${err.message}`]);
    }
  };

  const getLineClass = (line) => {
    if (line.startsWith('=== STAGE') || line.startsWith('===')) return 'line-stage';
    if (line.startsWith('[download]')) return 'line-download';
    if (line.startsWith('[transcribe]')) return 'line-transcribe';
    if (line.startsWith('[synthesize]')) return 'line-synthesize';
    if (line.startsWith('[remix]')) return 'line-remix';
    if (line.includes('Warning:')) return 'line-warning';
    if (line.includes('Error:') || line.startsWith('[error]')) return 'line-error';
    if (line.includes('successfully') || line.includes('Stage') && line.includes('complete')) return 'line-success';
    return 'terminal-line';
  };

  const isBusy = status === 'submitting' || status === 'running';

  return (
    <div className="app-container">
      {/* Header */}
      <header className="header">
        <div className="header-badge">
          <span>AI Dubbing Studio</span>
        </div>
        <h1>Automatedub</h1>
        <p>End-to-end automated AI video translation, voice synthesis, and audio-video remuxing.</p>
      </header>

      <main className="main-grid">
        {/* Input Configuration Card */}
        <section className="card">
          <form onSubmit={handleStartDubbing}>
            <div className="form-group">
              <label htmlFor="url-input">YouTube Video URL</label>
              <input
                id="url-input"
                type="text"
                className="input-text"
                placeholder="https://www.youtube.com/watch?v=..."
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                disabled={isBusy}
                required
              />
            </div>

            <div className="form-row">
              <div className="form-group">
                <label htmlFor="gender-select">Voice Gender Matching</label>
                <select
                  id="gender-select"
                  className="select-input"
                  value={voiceGender}
                  onChange={(e) => setVoiceGender(e.target.value)}
                  disabled={isBusy}
                >
                  <option value="">Auto-Detect (Original Speaker F0)</option>
                  <option value="male">Male (en-US-ChristopherNeural)</option>
                  <option value="female">Female (en-US-JennyNeural)</option>
                </select>
              </div>

              <div className="form-group">
                <label>Execution Mode</label>
                <label className="checkbox-container" htmlFor="mock-checkbox">
                  <input
                    id="mock-checkbox"
                    type="checkbox"
                    checked={mockMode}
                    onChange={(e) => setMockMode(e.target.checked)}
                    disabled={isBusy}
                  />
                  <div className="checkbox-label">
                    <span className="checkbox-title">Use mock mode</span>
                    <span className="checkbox-desc">Simulate realistic ~17s run (fast UI testing)</span>
                  </div>
                </label>
              </div>
            </div>

            {errorMessage && (
              <div className="error-banner">
                <svg width="20" height="20" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M12 8v4m0 4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
                <span>{errorMessage}</span>
              </div>
            )}

            <button type="submit" className="btn-primary" disabled={isBusy}>
              {isBusy ? (
                <>
                  <div className="spinner" />
                  <span>{status === 'submitting' ? 'Scheduling Job...' : 'Dubbing in Progress...'}</span>
                </>
              ) : (
                <>
                  <svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M14.752 11.168l-3.197-2.132A1 1 0 0010 9.87v4.263a1 1 0 001.555.832l3.197-2.132a1 1 0 000-1.664z" />
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M21 12a9 9 0 11-18 0 9 9 0 0118 0z" />
                  </svg>
                  <span>Start Dubbing</span>
                </>
              )}
            </button>
          </form>
        </section>

        {/* Live Terminal Progress Card */}
        <section className="terminal-card">
          <div className="terminal-header">
            <div className="terminal-dots">
              <span className="dot dot-red" />
              <span className="dot dot-yellow" />
              <span className="dot dot-green" />
            </div>
            <div className="terminal-title">
              <span>Terminal Output</span>
              {jobId && <span style={{ opacity: 0.6 }}>({jobId.slice(0, 8)})</span>}
              <span className={`status-badge status-${status}`}>
                {status === 'running' ? '● Running' : status === 'done' ? '✓ Complete' : status === 'error' ? '✕ Failed' : status}
              </span>
            </div>
            <div className="terminal-actions">
              <button
                type="button"
                className="btn-text"
                onClick={() => setLogs([])}
                title="Clear Terminal Output"
              >
                Clear
              </button>
            </div>
          </div>

          <div className="terminal-body">
            {logs.length === 0 ? (
              <div className="line-empty">Ready. Click "Start Dubbing" above to begin.</div>
            ) : (
              logs.map((line, idx) => (
                <div key={idx} className={getLineClass(line)}>
                  {line}
                </div>
              ))
            )}
            <div ref={terminalEndRef} />
          </div>
        </section>

        {/* Output & Preview Card */}
        {status === 'done' && downloadUrl && (
          <section className="card result-card">
            <div className="result-header">
              <div className="result-title">
                <svg width="24" height="24" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                </svg>
                <span>Dubbing Completed Successfully!</span>
              </div>
              <div className="result-actions">
                <a
                  href={downloadUrl}
                  download="dubbed_video.mp4"
                  className="btn-download"
                  target="_blank"
                  rel="noreferrer"
                >
                  <svg width="18" height="18" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
                  </svg>
                  <span>Download Dubbed Video</span>
                </a>
              </div>
            </div>

            {/* Video Player Preview */}
            <div className="video-preview-wrapper">
              <video
                key={downloadUrl}
                controls
                className="video-player"
                src={downloadUrl}
                preload="metadata"
              >
                Your browser does not support the video tag.
              </video>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
