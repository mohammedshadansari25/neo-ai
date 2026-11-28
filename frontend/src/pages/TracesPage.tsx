import { useEffect, useState } from "react";
import { Activity, RefreshCw } from "lucide-react";
import { apiFetch, errorMessage } from "../api/client";

interface AgentRunRow {
  id: string;
  thread_id: string;
  workflow_name: string;
  goal_id?: string | null;
  status: string;
  state_version: number;
  current_node?: string | null;
  pending_approval_payload?: Record<string, unknown> | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
}

interface AgentTraceRow {
  id: string;
  thread_id?: string | null;
  event_seq: number;
  workflow_name: string;
  step_name: string;
  idempotency_key?: string | null;
  input_summary?: Record<string, unknown> | null;
  output_summary?: Record<string, unknown> | null;
  model_used?: string | null;
  tokens_in?: number | null;
  tokens_out?: number | null;
  cost_usd?: number | null;
  latency_ms?: number | null;
  status: string;
  created_at: string;
}

interface TraceSummary {
  memories: number;
  active_goals: number;
  open_loops: number;
  agent_runs: number;
}

function formatJson(value: Record<string, unknown> | null | undefined): string {
  return JSON.stringify(value, null, 2) ?? "";
}

export function TracesPage() {
  const [summary, setSummary] = useState<TraceSummary | null>(null);
  const [runs, setRuns] = useState<AgentRunRow[]>([]);
  const [selectedThread, setSelectedThread] = useState("");
  const [traces, setTraces] = useState<AgentTraceRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [tracesLoading, setTracesLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadOverview() {
    setLoading(true);
    setError(null);
    try {
      const [nextSummary, nextRuns] = await Promise.all([
        apiFetch<TraceSummary>("/api/traces/summary"),
        apiFetch<AgentRunRow[]>("/api/traces/runs?limit=50"),
      ]);
      setSummary(nextSummary);
      setRuns(nextRuns);
      setSelectedThread((current) =>
        nextRuns.some((run) => run.thread_id === current)
          ? current
          : nextRuns[0]?.thread_id ?? "",
      );
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void loadOverview();
  }, []);

  useEffect(() => {
    if (!selectedThread) {
      setTraces([]);
      setTracesLoading(false);
      return;
    }
    let active = true;
    setTracesLoading(true);
    setTraces([]);
    setError(null);
    apiFetch<AgentTraceRow[]>(
      `/api/traces/threads/${encodeURIComponent(selectedThread)}`,
    )
      .then((response) => {
        if (active) setTraces(response);
      })
      .catch((reason: unknown) => {
        if (active) {
          setTraces([]);
          setError(errorMessage(reason));
        }
      })
      .finally(() => {
        if (active) setTracesLoading(false);
      });
    return () => {
      active = false;
    };
  }, [selectedThread]);

  const selectedRun = runs.find((run) => run.thread_id === selectedThread);

  return (
    <div className="page-stack">
      <section className="neo-card page-panel">
        <div className="section-heading">
          <div>
            <p className="eyebrow">OBSERVABILITY</p>
            <h1><Activity size={21} /> Runs & traces</h1>
            <p className="muted">Inspect workflow steps and a concise snapshot of your workspace.</p>
          </div>
          <button type="button" className="neo-btn-ghost" onClick={() => void loadOverview()} disabled={loading}>
            <RefreshCw size={15} /> Refresh
          </button>
        </div>
        {error && <p className="feedback error" role="alert">{error}</p>}

        <div className="stats-grid">
          <StatCard label="Memories" value={summary?.memories} />
          <StatCard label="Active goals" value={summary?.active_goals} />
          <StatCard label="Open loops" value={summary?.open_loops} />
          <StatCard label="Agent runs" value={summary?.agent_runs} />
        </div>
      </section>

      <section className="neo-card page-panel">
        <div className="section-heading">
          <div>
            <p className="eyebrow">EXECUTION HISTORY</p>
            <h2>Agent runs</h2>
          </div>
          <label className="field trace-run-select">
            <span className="sr-only">Select an agent run</span>
            <select
              className="neo-input"
              value={selectedThread}
              onChange={(event) => setSelectedThread(event.target.value)}
              disabled={runs.length === 0}
              aria-label="Select an agent run"
            >
              {runs.length === 0 ? (
                <option value="">No runs yet</option>
              ) : runs.map((run) => (
                <option key={run.id} value={run.thread_id}>
                  {run.workflow_name} · {run.status} · {run.thread_id}
                </option>
              ))}
            </select>
          </label>
        </div>

        {loading && runs.length === 0 ? (
          <p className="empty-state">Loading recent runs...</p>
        ) : selectedRun ? (
          <div className="run-overview">
            <div className="metadata-list">
              <div><dt>Thread</dt><dd className="mono">{selectedRun.thread_id}</dd></div>
              <div><dt>Workflow</dt><dd>{selectedRun.workflow_name}</dd></div>
              <div><dt>Status</dt><dd><span className="tag">{selectedRun.status}</span></dd></div>
              <div><dt>Current node</dt><dd>{selectedRun.current_node ?? "—"}</dd></div>
              <div><dt>Started</dt><dd>{new Date(selectedRun.created_at).toLocaleString()}</dd></div>
            </div>
            {selectedRun.error_message && (
              <p className="feedback error" role="status">{selectedRun.error_message}</p>
            )}
          </div>
        ) : (
          <p className="empty-state">No agent runs are available for this account.</p>
        )}

        <div className="trace-list">
          <div className="trace-list-heading">
            <h3>Ordered trace steps</h3>
            {tracesLoading && <span className="muted">Loading…</span>}
          </div>
          {!tracesLoading && traces.length === 0 ? (
            <p className="empty-state">No trace steps for this run.</p>
          ) : traces.map((trace) => (
            <article className="trace-step" key={trace.id}>
              <div className="trace-step-title">
                <span className="mono trace-sequence">#{trace.event_seq}</span>
                <strong>{trace.step_name}</strong>
                <span className="tag">{trace.status}</span>
                <time className="muted" dateTime={trace.created_at}>
                  {new Date(trace.created_at).toLocaleString()}
                </time>
              </div>
              <div className="trace-metrics">
                {trace.model_used && <span>{trace.model_used}</span>}
                {(trace.tokens_in != null || trace.tokens_out != null) && (
                  <span>{trace.tokens_in ?? 0} in / {trace.tokens_out ?? 0} out</span>
                )}
                {trace.cost_usd != null && <span>${trace.cost_usd.toFixed(4)}</span>}
                {trace.latency_ms != null && <span>{trace.latency_ms} ms</span>}
              </div>
              {(trace.input_summary || trace.output_summary) && (
                <details className="trace-payload">
                  <summary>Step details</summary>
                  {trace.input_summary && <pre className="code-panel">{formatJson(trace.input_summary)}</pre>}
                  {trace.output_summary && <pre className="code-panel">{formatJson(trace.output_summary)}</pre>}
                </details>
              )}
            </article>
          ))}
        </div>
      </section>
    </div>
  );
}

function StatCard({ label, value }: { label: string; value: number | undefined }) {
  return (
    <article className="stat-card">
      <span className="muted">{label}</span>
      <strong>{value ?? "—"}</strong>
    </article>
  );
}
