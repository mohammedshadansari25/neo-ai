import { useState, type FormEvent } from "react";
import { Activity, Check, Play, RefreshCw, X } from "lucide-react";
import {
  apiClient,
  ApiError,
  errorMessage,
  type AgentActionRequest,
  type AgentRunResponse,
  type AgentRunResult,
} from "../api/client";

const ACTIONS: AgentActionRequest["action"][] = [
  "create_goal",
  "update_goal",
  "create_open_loop",
  "update_open_loop",
];

function pretty(value: unknown): string {
  return JSON.stringify(value, null, 2) ?? String(value);
}

export function AgentPage() {
  const [prompt, setPrompt] = useState("");
  const [actionType, setActionType] = useState<AgentActionRequest["action"] | "">("");
  const [actionTitle, setActionTitle] = useState("");
  const [targetId, setTargetId] = useState("");
  const [goalId, setGoalId] = useState("");
  const [threadId, setThreadId] = useState("");
  const [run, setRun] = useState<AgentRunResponse | null>(null);
  const [result, setResult] = useState<AgentRunResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  async function start(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setNotice(null);
    setResult(null);
    const action: AgentActionRequest | undefined = actionType
      ? {
          action: actionType,
          ...(actionTitle.trim() ? { title: actionTitle.trim() } : {}),
          ...(targetId.trim() ? { target_id: targetId.trim() } : {}),
        }
      : undefined;
    try {
      const response = await apiClient.startAgent({
        prompt: prompt.trim(),
        ...(goalId.trim() ? { goal_id: goalId.trim() } : {}),
        ...(action ? { action } : {}),
      });
      setRun(response.run);
      setResult(response);
      setThreadId(response.run.thread_id);
      setNotice(response.interrupted ? "The run is paused for your approval." : "Agent run started.");
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function inspect(event: FormEvent) {
    event.preventDefault();
    if (!threadId.trim()) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      setRun(await apiClient.inspectAgent(threadId.trim()));
      setResult(null);
      setNotice("Run status refreshed.");
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function resume(approved: boolean) {
    if (!run) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const response = await apiClient.resumeAgent(run.thread_id, { approved });
      setRun(response.run);
      setResult(response);
      setNotice(approved ? "Approval submitted." : "The proposed action was rejected.");
    } catch (reason) {
      if (reason instanceof ApiError && reason.status === 409) {
        setError("This run is no longer resumable. Its current status has been refreshed.");
        try {
          setRun(await apiClient.inspectAgent(run.thread_id));
          setResult(null);
        } catch (inspectReason) {
          setError(`Resume conflict. Could not refresh the run: ${errorMessage(inspectReason)}`);
        }
      } else {
        setError(errorMessage(reason));
      }
    } finally {
      setBusy(false);
    }
  }

  const pendingAction = run?.pending_approval_payload ?? result?.pending_approval;

  return (
    <div className="page-stack">
      <section className="neo-card page-panel">
        <div className="section-heading">
          <div>
            <p className="eyebrow">AUTOMATION</p>
            <h1><Activity size={21} /> Agent center</h1>
            <p className="muted">Start a workflow, inspect its state, and approve or reject gated actions.</p>
          </div>
          {run && <span className={`status-pill status-${run.status}`}>{run.status}</span>}
        </div>
        {error && <p className="feedback error" role="alert">{error}</p>}
        {notice && <p className="feedback success" role="status">{notice}</p>}

        <div className="workspace-grid">
          <form className="neo-card form-card" onSubmit={(event) => void start(event)}>
            <h2><Play size={18} /> Start a run</h2>
            <label className="field"><span>Prompt</span>
              <textarea className="neo-input textarea" value={prompt} onChange={(event) => setPrompt(event.target.value)} required rows={4} placeholder="What should the agent help you with?" />
            </label>
            <label className="field"><span>Goal ID <span className="muted">(optional)</span></span>
              <input className="neo-input mono" value={goalId} onChange={(event) => setGoalId(event.target.value)} placeholder="UUID" />
            </label>
            <label className="field"><span>Proposed action <span className="muted">(optional)</span></span>
              <select className="neo-input" value={actionType} onChange={(event) => setActionType(event.target.value as AgentActionRequest["action"] | "")}>
                <option value="">Let the agent decide</option>
                {ACTIONS.map((action) => <option key={action} value={action}>{action.replace(/_/g, " ")}</option>)}
              </select>
            </label>
            {actionType && (
              <>
                <label className="field"><span>Action title</span>
                  <input className="neo-input" value={actionTitle} onChange={(event) => setActionTitle(event.target.value)} placeholder="Outcome or item title" />
                </label>
                {actionType.startsWith("update_") && (
                  <label className="field"><span>Target ID</span>
                    <input className="neo-input mono" value={targetId} onChange={(event) => setTargetId(event.target.value)} placeholder="UUID" required />
                  </label>
                )}
              </>
            )}
            <button type="submit" className="neo-btn-primary" disabled={busy || !prompt.trim()}>
              <Play size={16} /> Start agent
            </button>
          </form>

          <div className="neo-card form-card">
            <h2><RefreshCw size={18} /> Inspect a run</h2>
            <form className="search-form" onSubmit={(event) => void inspect(event)}>
              <input className="neo-input mono" value={threadId} onChange={(event) => setThreadId(event.target.value)} required placeholder="Thread ID" aria-label="Agent thread ID" />
              <button type="submit" className="neo-btn-ghost" disabled={busy || !threadId.trim()}>Inspect</button>
            </form>
            {run ? (
              <dl className="metadata-list">
                <div><dt>Thread</dt><dd className="mono">{run.thread_id}</dd></div>
                <div><dt>Status</dt><dd>{run.status}</dd></div>
                <div><dt>Current node</dt><dd>{run.current_node ?? "—"}</dd></div>
                <div><dt>State version</dt><dd>{run.state_version}</dd></div>
                {run.error_message && <div><dt>Error</dt><dd>{run.error_message}</dd></div>}
              </dl>
            ) : <p className="empty-state">Start a run or enter a thread ID to inspect it.</p>}
          </div>
        </div>
      </section>

      {run && (
        <section className="neo-card page-panel">
          <div className="section-heading">
            <div>
              <p className="eyebrow">RUN DETAIL</p>
              <h2>Workflow state and output</h2>
            </div>
            {run.status === "interrupted" && (
              <div className="button-row">
                <button className="neo-btn-primary" type="button" disabled={busy} onClick={() => void resume(true)}><Check size={16} /> Approve</button>
                <button className="neo-btn-ghost" type="button" disabled={busy} onClick={() => void resume(false)}><X size={16} /> Reject</button>
              </div>
            )}
          </div>
          {pendingAction && (
            <div className="detail-block">
              <h3>Proposed action / approval payload</h3>
              <pre className="code-panel">{pretty(pendingAction)}</pre>
            </div>
          )}
          {result?.state && (
            <div className="detail-block">
              <h3>Run output</h3>
              <pre className="code-panel">{pretty(result.state)}</pre>
            </div>
          )}
          {run.pending_approval_payload == null && !result?.state && (
            <p className="empty-state">No pending approval or output payload is available for this inspected run.</p>
          )}
        </section>
      )}
    </div>
  );
}
