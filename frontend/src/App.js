import React, { useState, useEffect, useRef, useCallback } from 'react';
import axios from 'axios';
import './App.css';

const API_BASE = 'http://localhost:5000';
const MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024;
const MAX_HISTORY = 8;

function formatBytes(bytes) {
  if (!bytes && bytes !== 0) return '';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function getCertaintyNote(conf) {
  if (conf >= 90) return { text: 'Very high confidence', tone: 'high' };
  if (conf >= 70) return { text: 'Good confidence', tone: 'medium' };
  return { text: 'Close call — try a clearer, centered photo', tone: 'low' };
}

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [imageMeta, setImageMeta] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [confidence, setConfidence] = useState(null);
  const [latencyMs, setLatencyMs] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [history, setHistory] = useState([]);

  const fileInputRef = useRef(null);
  const historyUrlsRef = useRef(new Set());
  const activeUrlRef = useRef(null);

  useEffect(() => {
    const urls = historyUrlsRef.current;
    return () => {
      urls.forEach((url) => URL.revokeObjectURL(url));
      if (activeUrlRef.current && !urls.has(activeUrlRef.current)) {
        URL.revokeObjectURL(activeUrlRef.current);
      }
    };
  }, []);

  const runPrediction = useCallback(async (file, previewUrl, meta) => {
    if (!file) {
      setError('Please select an image first.');
      return;
    }

    const formData = new FormData();
    formData.append('file', file);

    setLoading(true);
    setError(null);
    const start = performance.now();

    try {
      const response = await axios.post(`${API_BASE}/predict`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      const elapsed = Math.round(performance.now() - start);
      const label = response.data.prediction;
      const conf = Number(response.data.confidence);
      const hasConf = Number.isFinite(conf);

      setPrediction(label);
      setConfidence(hasConf ? conf : null);
      setLatencyMs(elapsed);

      setHistory((prev) => {
        const entry = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          name: file.name,
          size: file.size,
          meta,
          preview: previewUrl,
          prediction: label,
          confidence: hasConf ? conf : null,
          latencyMs: elapsed,
          time: new Date().toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
          }),
        };
        historyUrlsRef.current.add(previewUrl);
        const next = [entry, ...prev.filter((item) => item.preview !== previewUrl)];
        if (next.length > MAX_HISTORY) {
          const removed = next.slice(MAX_HISTORY);
          removed.forEach((item) => {
            historyUrlsRef.current.delete(item.preview);
            if (item.preview !== activeUrlRef.current) {
              URL.revokeObjectURL(item.preview);
            }
          });
          return next.slice(0, MAX_HISTORY);
        }
        return next;
      });
    } catch (err) {
      const msg =
        err.response?.data?.error ||
        'Could not reach the backend API. Make sure the Flask server is running on port 5000.';
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, []);

  const handleSelectedFile = useCallback(
    (file) => {
      if (!file) return;
      if (!file.type || !file.type.startsWith('image/')) {
        setError('Please upload a valid image file (JPG, PNG, WebP, etc.).');
        return;
      }
      if (file.size > MAX_FILE_SIZE_BYTES) {
        setError('Image is too large. Please pick a file smaller than 15 MB.');
        return;
      }

      if (
        activeUrlRef.current &&
        !historyUrlsRef.current.has(activeUrlRef.current)
      ) {
        URL.revokeObjectURL(activeUrlRef.current);
      }

      const objectUrl = URL.createObjectURL(file);
      activeUrlRef.current = objectUrl;

      setSelectedFile(file);
      setPreview(objectUrl);
      setImageMeta(null);
      setPrediction(null);
      setConfidence(null);
      setLatencyMs(null);
      setError(null);

      const probe = new Image();
      probe.onload = () => {
        const dims = {
          width: probe.naturalWidth,
          height: probe.naturalHeight,
        };
        setImageMeta(dims);
        runPrediction(file, objectUrl, dims);
      };
      probe.onerror = () => {
        runPrediction(file, objectUrl, null);
      };
      probe.src = objectUrl;
    },
    [runPrediction]
  );

  // Support Ctrl+V image pasting anywhere on the page
  useEffect(() => {
    const onPaste = (e) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i += 1) {
        if (items[i].type.startsWith('image/')) {
          const blob = items[i].getAsFile();
          if (blob) {
            const named = new File(
              [blob],
              blob.name && blob.name !== 'image.png'
                ? blob.name
                : `pasted-image-${Date.now()}.png`,
              { type: blob.type }
            );
            handleSelectedFile(named);
          }
          break;
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [handleSelectedFile]);

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      handleSelectedFile(file);
    }
    // Reset input so choosing the same file again still triggers onChange
    e.target.value = '';
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    if (e.currentTarget.contains(e.relatedTarget)) return;
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      handleSelectedFile(file);
    }
  };

  const openFilePicker = () => {
    fileInputRef.current?.click();
  };

  const handleClear = () => {
    if (
      activeUrlRef.current &&
      !historyUrlsRef.current.has(activeUrlRef.current)
    ) {
      URL.revokeObjectURL(activeUrlRef.current);
    }
    activeUrlRef.current = null;
    setSelectedFile(null);
    setPreview(null);
    setImageMeta(null);
    setPrediction(null);
    setConfidence(null);
    setLatencyMs(null);
    setError(null);
  };

  const handleSelectHistory = (item) => {
    activeUrlRef.current = item.preview;
    setSelectedFile({ name: item.name, size: item.size });
    setPreview(item.preview);
    setImageMeta(item.meta);
    setPrediction(item.prediction);
    setConfidence(item.confidence);
    setLatencyMs(item.latencyMs);
    setError(null);
  };

  const handleClearHistory = () => {
    historyUrlsRef.current.forEach((url) => {
      if (url !== activeUrlRef.current) {
        URL.revokeObjectURL(url);
      }
    });
    historyUrlsRef.current.clear();
    if (activeUrlRef.current) {
      historyUrlsRef.current.delete(activeUrlRef.current);
    }
    setHistory([]);
  };

  const catProb =
    prediction === 'Cat'
      ? confidence ?? 100
      : prediction === 'Dog'
      ? Math.max(0, Number((100 - (confidence ?? 0)).toFixed(2)))
      : 0;
  const dogProb =
    prediction === 'Dog'
      ? confidence ?? 100
      : prediction === 'Cat'
      ? Math.max(0, Number((100 - (confidence ?? 0)).toFixed(2)))
      : 0;

  const certainty =
    confidence !== null ? getCertaintyNote(confidence) : null;

  const catCount = history.filter((h) => h.prediction === 'Cat').length;
  const dogCount = history.filter((h) => h.prediction === 'Dog').length;

  return (
    <div className="App">
      <div className="ambient ambient-one" aria-hidden="true" />
      <div className="ambient ambient-two" aria-hidden="true" />

      <header className="navbar">
        <div className="navbar-inner">
          <div className="brand">
            <div className="brand-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <rect x="3" y="3" width="18" height="18" rx="4" />
                <circle cx="8.5" cy="8.5" r="1.5" />
                <path d="M21 15l-5-5L5 21" />
              </svg>
            </div>
            <h1 className="brand-title">Image Classifier</h1>
          </div>
        </div>
      </header>

      <main className={`container ${!preview && history.length === 0 ? 'container-centered' : ''}`}>

        <input
          ref={fileInputRef}
          type="file"
          accept="image/*"
          onChange={handleFileChange}
          className="hidden"
          aria-label="Upload image file"
        />

        {!preview ? (
          <div
            role="button"
            tabIndex={0}
            className={`dropzone ${isDragging ? 'dropzone-active' : ''}`}
            onClick={openFilePicker}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                openFilePicker();
              }
            }}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <div className="dropzone-icon" aria-hidden="true">
              <svg viewBox="0 0 24 24" width="32" height="32" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                <polyline points="17 8 12 3 7 8" />
                <line x1="12" y1="3" x2="12" y2="15" />
              </svg>
            </div>
            <p className="dropzone-title">
              {isDragging ? 'Drop your image here' : 'Drag & drop an image here'}
            </p>
            <div className="dropzone-footer" onClick={(e) => e.stopPropagation()}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={openFilePicker}
              >
                Choose Image
              </button>
            </div>
          </div>
        ) : (
          <section
            className={`workspace-card ${isDragging ? 'dropzone-active' : ''} ${
              prediction ? `workspace-${prediction.toLowerCase()}` : ''
            }`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
          >
            <div className="preview-pane">
              <div className="image-frame">
                <img src={preview} alt="Selected upload preview" className="image-preview" />
                {loading && (
                  <div className="scan-overlay" aria-live="polite">
                    <div className="scan-line" />
                    <div className="spinner-badge">
                      <span className="spinner" />
                      Analyzing image…
                    </div>
                  </div>
                )}
              </div>

              <div className="file-meta">
                <span className="file-name" title={selectedFile?.name}>
                  {selectedFile?.name}
                </span>
                <span className="file-details">
                  {selectedFile?.size ? formatBytes(selectedFile.size) : ''}
                  {imageMeta ? ` · ${imageMeta.width}×${imageMeta.height}px` : ''}
                </span>
              </div>

              <div className="preview-actions">
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={openFilePicker}
                  disabled={loading}
                >
                  Change Image
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={handleClear}
                  disabled={loading}
                >
                  Clear
                </button>
              </div>
            </div>

            <div className="result-pane">
              {!prediction && !loading && !error && (
                <div className="empty-result">
                  <h3>Ready to classify</h3>
                  <p>Click the button below to run the model on this image.</p>
                  <button
                    type="button"
                    className="btn btn-success btn-lg"
                    onClick={() => runPrediction(selectedFile, preview, imageMeta)}
                    disabled={!(selectedFile instanceof File)}
                  >
                    Classify Image
                  </button>
                </div>
              )}

              {loading && (
                <div className="empty-result" aria-live="polite">
                  <div className="skeleton skeleton-pill" />
                  <div className="skeleton skeleton-title" />
                  <div className="skeleton skeleton-bar" />
                  <div className="skeleton skeleton-bar" />
                </div>
              )}

              {error && !loading && (
                <div className="error-box" role="alert">
                  <strong>Classification failed</strong>
                  <p>{error}</p>
                  {selectedFile instanceof File && (
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => runPrediction(selectedFile, preview, imageMeta)}
                    >
                      Try Again
                    </button>
                  )}
                </div>
              )}

              {prediction && !loading && (
                <div className="result-content" aria-live="polite">
                  <div className="result-header">
                    <span
                      className={`prediction-badge badge-${prediction.toLowerCase()}`}
                    >
                      {prediction}
                    </span>
                    {latencyMs !== null && (
                      <span className="latency-chip">{latencyMs} ms</span>
                    )}
                  </div>

                  <h3 className="result-headline">
                    It looks like a{' '}
                    <span className={`text-${prediction.toLowerCase()}`}>
                      {prediction}
                    </span>
                  </h3>

                  {certainty && (
                    <p className={`certainty-note certainty-${certainty.tone}`}>
                      {certainty.text} ({confidence}% confidence)
                    </p>
                  )}

                  <div className="prob-list">
                    <div className="prob-item">
                      <div className="prob-label">
                        <span>Cat</span>
                        <strong>{catProb.toFixed(2)}%</strong>
                      </div>
                      <div className="prob-track">
                        <div
                          className="prob-fill fill-cat"
                          style={{ width: `${catProb}%` }}
                        />
                      </div>
                    </div>

                    <div className="prob-item">
                      <div className="prob-label">
                        <span>Dog</span>
                        <strong>{dogProb.toFixed(2)}%</strong>
                      </div>
                      <div className="prob-track">
                        <div
                          className="prob-fill fill-dog"
                          style={{ width: `${dogProb}%` }}
                        />
                      </div>
                    </div>
                  </div>

                  {selectedFile instanceof File && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-block"
                      onClick={() => runPrediction(selectedFile, preview, imageMeta)}
                    >
                      Re-run Classification
                    </button>
                  )}
                </div>
              )}
            </div>
          </section>
        )}

        {error && !preview && (
          <div className="inline-error" role="alert">
            {error}
          </div>
        )}

        {history.length > 0 && (
          <section className="history-section">
            <div className="history-header">
              <div className="history-title-group">
                <h3>Recent Predictions</h3>
                <div className="stat-chips">
                  <span className="stat-chip">{history.length} total</span>
                  <span className="stat-chip stat-cat">{catCount} Cat</span>
                  <span className="stat-chip stat-dog">{dogCount} Dog</span>
                </div>
              </div>
              <button
                type="button"
                className="btn btn-ghost btn-sm"
                onClick={handleClearHistory}
              >
                Clear history
              </button>
            </div>

            <div className="history-grid">
              {history.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`history-card ${
                    preview === item.preview ? 'history-card-active' : ''
                  }`}
                  onClick={() => handleSelectHistory(item)}
                >
                  <img
                    src={item.preview}
                    alt={`${item.prediction} thumbnail`}
                    className="history-thumb"
                  />
                  <div className="history-info">
                    <span
                      className={`mini-badge badge-${item.prediction.toLowerCase()}`}
                    >
                      {item.prediction}
                    </span>
                    <span className="history-conf">
                      {item.confidence !== null ? `${item.confidence}%` : ''}
                    </span>
                  </div>
                </button>
              ))}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
