import { useEffect, useState, type FormEvent } from "react";
import { Activity, Check, FileUp, Link2, Send, X } from "lucide-react";
import {
  apiClient,
  errorMessage,
  type CapturedItemResponse,
} from "../api/client";
import { useEventStream } from "../hooks/useEventStream";

type CaptureMode = "text" | "url" | "file";

function eventSummary(value: unknown): string {
  if (typeof value === "string") return value;
  return JSON.stringify(value, null, 2) ?? String(value);
}

export function CapturePage() {
  const [mode, setMode] = useState<CaptureMode>("text");
  const [text, setText] = useState("");
  const [url, setUrl] = useState("");
  const [title, setTitle] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [captured, setCaptured] = useState<CapturedItemResponse | null>(null);
  const [reviewQueue, setReviewQueue] = useState<CapturedItemResponse[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { events, status, error: streamError } = useEventStream();

  useEffect(() => {
    const latest = events[events.length - 1];
    if (!latest || typeof latest.data !== "object" || latest.data === null) return;
    const payload = latest.data as Record<string, unknown>;
    const itemId = typeof payload.item_id === "string" ? payload.item_id : null;
    if (!itemId) return;

    if (latest.event === "capture.needs_review") {
      void apiClient
        .getCaptureStatus(itemId)
        .then((item) => {
          setReviewQueue((prev) =>
            prev.some((existing) => existing.id === item.id) ? prev : [item, ...prev],
          );
        })
        .catch(() => undefined);
    } else if (latest.event === "capture.done" || latest.event === "capture.failed") {
      setReviewQueue((prev) => prev.filter((item) => item.id !== itemId));
    }
  }, [events]);

  async function handleReview(itemId: string, approved: boolean) {
    setBusy(true);
    setError(null);
    try {
      await apiClient.reviewCapture(itemId, { approved });
      setReviewQueue((prev) => prev.filter((item) => item.id !== itemId));
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function submit(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setCaptured(null);
    try {
      const result =
        mode === "text"
          ? await apiClient.captureText({ text, title: title || null })
          : mode === "url"
            ? await apiClient.captureUrl({ url, title: title || null })
            : file
              ? await apiClient.captureFile(file)
              : null;
      if (!result) {
        setError("Choose a file to capture.");
        return;
      }
      setCaptured(result);
      if (result.extraction_status === "needs_review") {
        setReviewQueue((prev) =>
          prev.some((item) => item.id === result.id) ? prev : [result, ...prev],
        );
      }
      setText("");
      setUrl("");
      setTitle("");
      setFile(null);
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="page-stack">
      <section className="neo-card page-panel">
        <div className="section-heading">
          <div>
            <p className="eyebrow">INBOX</p>
            <h1>Capture an idea</h1>
            <p className="muted">Send text, a URL, or a supported document for extraction.</p>
          </div>
          <span className="status-pill">{captured?.extraction_status ?? "Ready"}</span>
        </div>

        <div className="tab-row" role="tablist" aria-label="Capture type">
          {(["text", "url", "file"] as const).map((nextMode) => (
            <button
              key={nextMode}
              type="button"
              role="tab"
              aria-selected={mode === nextMode}
              className={mode === nextMode ? "tab-button active" : "tab-button"}
              onClick={() => setMode(nextMode)}
            >
              {nextMode === "text" ? "Text" : nextMode === "url" ? "URL" : "File"}
            </button>
          ))}
        </div>

        <form className="form-grid" onSubmit={(event) => void submit(event)}>
          {mode !== "file" && (
            <label className="field">
              <span>Title <span className="muted">(optional)</span></span>
              <input
                className="neo-input"
                value={title}
                onChange={(event) => setTitle(event.target.value)}
                maxLength={500}
                placeholder="Give this capture a name"
              />
            </label>
          )}
          {mode === "text" && (
            <label className="field">
              <span>Text</span>
              <textarea
                className="neo-input textarea"
                value={text}
                onChange={(event) => setText(event.target.value)}
                required
                rows={7}
                placeholder="Paste a thought, note, or excerpt..."
              />
            </label>
          )}
          {mode === "url" && (
            <label className="field">
              <span>URL</span>
              <input
                className="neo-input"
                type="url"
                value={url}
                onChange={(event) => setUrl(event.target.value)}
                required
                placeholder="https://example.com/article"
              />
            </label>
          )}
          {mode === "file" && (
            <label className="field upload-field">
              <FileUp size={22} />
              <span>{file?.name ?? "Choose a PDF or image to upload"}</span>
              <input
                key={file?.name ?? "empty-file"}
                type="file"
                accept="application/pdf,image/png,image/jpeg,image/webp"
                onChange={(event) => setFile(event.target.files?.[0] ?? null)}
                required
              />
            </label>
          )}
          {error && <p className="feedback error" role="alert">{error}</p>}
          {captured && (
            <p className="feedback success" role="status">
              Capture accepted ({captured.extraction_status}). Extraction updates will appear below.
            </p>
          )}
          <div>
            <button
              className="neo-btn-primary"
              type="submit"
              disabled={busy || (mode === "text" && !text.trim()) || (mode === "url" && !url.trim()) || (mode === "file" && !file)}
            >
              {mode === "url" ? <Link2 size={16} /> : <Send size={16} />}
              {busy ? "Sending..." : "Capture"}
            </button>
          </div>
        </form>
      </section>

      {reviewQueue.length > 0 && (
        <section className="neo-card page-panel">
          <div className="section-heading">
            <div>
              <p className="eyebrow">REVIEW QUEUE</p>
              <h2>Low-confidence extractions (&lt; 0.75)</h2>
            </div>
            <span className="tag">{reviewQueue.length} pending</span>
          </div>
          <div className="record-list">
            {reviewQueue.map((item) => (
              <article className="record-card" key={item.id}>
                <div className="record-heading">
                  <strong>{item.title ?? item.id}</strong>
                  <span className="tag">{item.extraction_status}</span>
                </div>
                <div className="inline-fields">
                  <button
                    type="button"
                    className="neo-btn-primary"
                    disabled={busy}
                    onClick={() => void handleReview(item.id, true)}
                  >
                    <Check size={15} /> Approve
                  </button>
                  <button
                    type="button"
                    className="neo-btn-ghost"
                    disabled={busy}
                    onClick={() => void handleReview(item.id, false)}
                  >
                    <X size={15} /> Reject
                  </button>
                </div>
              </article>
            ))}
          </div>
        </section>
      )}

      <section className="neo-card page-panel">
        <div className="section-heading">
          <div>
            <p className="eyebrow">LIVE PIPELINE</p>
            <h2><Activity size={18} /> Extraction & consolidation</h2>
          </div>
          <span className={`status-pill ${status === "error" ? "status-error" : ""}`}>
            {status === "error" ? "Disconnected" : status === "connected" ? "Live" : "Connecting"}
          </span>
        </div>
        {streamError && <p className="feedback error" role="alert">{streamError}</p>}
        <div className="event-feed" aria-live="polite">
          {events.length === 0 ? (
            <p className="empty-state">Waiting for extraction events. New captures will report their progress here.</p>
          ) : (
            [...events].reverse().map((item, index) => (
              <article className="event-row" key={`${item.id ?? "event"}-${index}`}>
                <div className="event-meta">
                  <strong>{item.event}</strong>
                  {item.id && <span className="mono muted">{item.id}</span>}
                </div>
                <pre>{eventSummary(item.data)}</pre>
              </article>
            ))
          )}
        </div>
      </section>
    </div>
  );
}
