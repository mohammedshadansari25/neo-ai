import { useEffect, useState, type FormEvent } from "react";
import { Check, CircleDot, Plus, Trash2 } from "lucide-react";
import {
  apiClient,
  errorMessage,
  type DashboardBriefingResponse,
  type GoalResponse,
  type GoalStatus,
  type OpenLoopResponse,
  type OpenLoopStatus,
} from "../api/client";

const GOAL_STATUSES: GoalStatus[] = ["active", "stalled", "completed", "archived"];
const LOOP_STATUSES: OpenLoopStatus[] = ["detected", "pending_approval", "scheduled", "completed", "dismissed"];
const LOOP_TYPES = ["deadline", "unfinished_task", "opportunity", "knowledge_gap"] as const;

export function WorkspacePage() {
  const [goals, setGoals] = useState<GoalResponse[]>([]);
  const [loops, setLoops] = useState<OpenLoopResponse[]>([]);
  const [briefing, setBriefing] = useState<DashboardBriefingResponse | null>(null);
  const [goalFilter, setGoalFilter] = useState("");
  const [loopFilter, setLoopFilter] = useState("");
  const [goalTitle, setGoalTitle] = useState("");
  const [goalDescription, setGoalDescription] = useState("");
  const [goalStatus, setGoalStatus] = useState<GoalStatus>("active");
  const [loopTitle, setLoopTitle] = useState("");
  const [loopDescription, setLoopDescription] = useState("");
  const [loopType, setLoopType] = useState<(typeof LOOP_TYPES)[number]>("unfinished_task");
  const [loopGoalId, setLoopGoalId] = useState("");
  const [loopDueAt, setLoopDueAt] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadData(nextGoalFilter = goalFilter, nextLoopFilter = loopFilter) {
    setError(null);
    try {
      const [nextGoals, nextLoops, nextBriefing] = await Promise.all([
        apiClient.listGoals((nextGoalFilter || undefined) as GoalStatus | undefined),
        apiClient.listOpenLoops((nextLoopFilter || undefined) as OpenLoopStatus | undefined),
        apiClient.getDashboardBriefing(),
      ]);
      setGoals(nextGoals);
      setLoops(nextLoops);
      setBriefing(nextBriefing);
    } catch (reason) {
      setError(errorMessage(reason));
    }
  }

  useEffect(() => {
    void loadData();
  }, []);

  async function createGoal(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await apiClient.createGoal({
        title: goalTitle.trim(),
        description: goalDescription.trim() || null,
        target_date: null,
        status: goalStatus,
        progress_pct: 0,
      });
      setGoalTitle("");
      setGoalDescription("");
      await loadData();
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function createLoop(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await apiClient.createOpenLoop({
        title: loopTitle.trim(),
        description: loopDescription.trim() || null,
        loop_type: loopType,
        status: "detected",
        priority_score: 0.5,
        goal_id: loopGoalId || null,
        due_at: loopDueAt ? new Date(loopDueAt).toISOString() : null,
      });
      setLoopTitle("");
      setLoopDescription("");
      setLoopGoalId("");
      setLoopDueAt("");
      await loadData();
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function updateGoal(id: string, status: GoalStatus, progress_pct: number) {
    setBusy(true);
    setError(null);
    try {
      await apiClient.updateGoal(id, { status, progress_pct });
      await loadData();
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function updateLoop(id: string, status: OpenLoopStatus) {
    setBusy(true);
    setError(null);
    try {
      await apiClient.updateOpenLoop(id, { status });
      await loadData();
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function removeGoal(id: string) {
    setBusy(true);
    setError(null);
    try {
      await apiClient.deleteGoal(id);
      await loadData();
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function removeLoop(id: string) {
    setBusy(true);
    setError(null);
    try {
      await apiClient.deleteOpenLoop(id);
      await loadData();
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function filterGoals(status: string) {
    setGoalFilter(status);
    await loadData(status, loopFilter);
  }

  async function filterLoops(status: string) {
    setLoopFilter(status);
    await loadData(goalFilter, status);
  }

  const upcomingDeadlines = briefing?.upcoming_deadlines ?? [];
  const stalledGoals = briefing?.stalled_goals ?? [];
  const recentTriggers = briefing?.recent_triggers ?? [];

  return (
    <div className="page-stack">
      <section className="neo-card page-panel">
        <div className="section-heading">
          <div>
            <p className="eyebrow">PROACTIVE BRIEFING</p>
            <h2>Command Center Snapshot</h2>
          </div>
          {briefing && (
            <span className="tag">
              {briefing.counts.active_memories} memories · {briefing.counts.active_goals} active goals · {briefing.counts.open_loops} open loops
            </span>
          )}
        </div>
        {briefing ? (
          <div className="workspace-grid">
            <div className="neo-card form-card">
              <h3>Upcoming Deadlines (&le; 48h) ({briefing.counts.upcoming_deadlines})</h3>
              {upcomingDeadlines.length === 0 ? (
                <p className="empty-state">No deadlines due in the next 48 hours.</p>
              ) : (
                <ul className="record-list">
                  {upcomingDeadlines.map((item) => (
                    <li className="record-card" key={item.id}>
                      <div className="record-heading">
                        <strong>{item.title}</strong>
                        <span className="tag">{item.status}</span>
                      </div>
                      {item.due_at && (
                        <span className="muted">Due {new Date(item.due_at).toLocaleString()}</span>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </div>
            <div className="neo-card form-card">
              <h3>Stalled Goals (&ge; 72h) ({briefing.counts.stalled_goals})</h3>
              {stalledGoals.length === 0 ? (
                <p className="empty-state">No stalled goals detected.</p>
              ) : (
                <ul className="record-list">
                  {stalledGoals.map((goal) => (
                    <li className="record-card" key={goal.id}>
                      <div className="record-heading">
                        <strong>{goal.title}</strong>
                        <span className="tag">{goal.progress_pct}%</span>
                      </div>
                      <span className="muted">Last updated {new Date(goal.updated_at).toLocaleString()}</span>
                    </li>
                  ))}
                </ul>
              )}
            </div>
            <div className="neo-card form-card">
              <h3>Recent Proactive Triggers</h3>
              {recentTriggers.length === 0 ? (
                <p className="empty-state">No recent open-loop triggers.</p>
              ) : (
                <ul className="record-list">
                  {recentTriggers.slice(0, 5).map((trig) => (
                    <li className="record-card" key={trig.id}>
                      <div className="record-heading">
                        <strong>{trig.title}</strong>
                        <span className="tag">{trig.loop_type.replace("_", " ")}</span>
                      </div>
                    </li>
                  ))}
                </ul>
              )}
            </div>
          </div>
        ) : (
          <p className="empty-state">Loading proactive briefing...</p>
        )}
      </section>

      <section className="neo-card page-panel">
        <div className="section-heading">
          <div>
            <p className="eyebrow">EXECUTION</p>
            <h1>Goals & open loops</h1>
            <p className="muted">Track longer-term outcomes and unresolved work.</p>
          </div>
          <span className="tag">{goals.length} goals · {loops.length} loops</span>
        </div>
        {error && <p className="feedback error" role="alert">{error}</p>}

        <div className="workspace-grid">
          <form className="neo-card form-card" onSubmit={(event) => void createGoal(event)}>
            <h2><Plus size={18} /> Create a goal</h2>
            <label className="field"><span>Title</span>
              <input className="neo-input" value={goalTitle} onChange={(event) => setGoalTitle(event.target.value)} required maxLength={300} />
            </label>
            <label className="field"><span>Description</span>
              <textarea className="neo-input textarea" value={goalDescription} onChange={(event) => setGoalDescription(event.target.value)} rows={3} />
            </label>
            <label className="field"><span>Status</span>
              <select className="neo-input" value={goalStatus} onChange={(event) => setGoalStatus(event.target.value as GoalStatus)}>
                {GOAL_STATUSES.map((status) => <option key={status} value={status}>{status.replace("_", " ")}</option>)}
              </select>
            </label>
            <button type="submit" className="neo-btn-primary" disabled={busy || !goalTitle.trim()}>Create goal</button>
          </form>

          <form className="neo-card form-card" onSubmit={(event) => void createLoop(event)}>
            <h2><CircleDot size={18} /> Create an open loop</h2>
            <label className="field"><span>Title</span>
              <input className="neo-input" value={loopTitle} onChange={(event) => setLoopTitle(event.target.value)} required maxLength={300} />
            </label>
            <label className="field"><span>Description</span>
              <textarea className="neo-input textarea" value={loopDescription} onChange={(event) => setLoopDescription(event.target.value)} rows={3} />
            </label>
            <div className="inline-fields">
              <label className="field"><span>Type</span>
                <select className="neo-input" value={loopType} onChange={(event) => setLoopType(event.target.value as (typeof LOOP_TYPES)[number])}>
                  {LOOP_TYPES.map((type) => <option key={type} value={type}>{type.replace("_", " ")}</option>)}
                </select>
              </label>
              <label className="field"><span>Due date</span>
                <input className="neo-input" type="datetime-local" value={loopDueAt} onChange={(event) => setLoopDueAt(event.target.value)} />
              </label>
            </div>
            <label className="field"><span>Link to goal</span>
              <select className="neo-input" value={loopGoalId} onChange={(event) => setLoopGoalId(event.target.value)}>
                <option value="">No linked goal</option>
                {goals.map((goal) => <option key={goal.id} value={goal.id}>{goal.title}</option>)}
              </select>
            </label>
            <button type="submit" className="neo-btn-primary" disabled={busy || !loopTitle.trim()}>Create open loop</button>
          </form>
        </div>
      </section>

      <section className="neo-card page-panel">
        <div className="section-heading">
          <h2>Goals</h2>
          <select className="neo-input compact-select" value={goalFilter} onChange={(event) => void filterGoals(event.target.value)} aria-label="Filter goals by status">
            <option value="">All statuses</option>
            {GOAL_STATUSES.map((status) => <option key={status} value={status}>{status.replace("_", " ")}</option>)}
          </select>
        </div>
        <div className="record-list">
          {goals.length === 0 ? <p className="empty-state">No goals match this filter.</p> : goals.map((goal) => (
            <GoalCard key={goal.id} goal={goal} busy={busy} onSave={updateGoal} onDelete={removeGoal} />
          ))}
        </div>
      </section>

      <section className="neo-card page-panel">
        <div className="section-heading">
          <h2>Open loops</h2>
          <select className="neo-input compact-select" value={loopFilter} onChange={(event) => void filterLoops(event.target.value)} aria-label="Filter open loops by status">
            <option value="">All statuses</option>
            {LOOP_STATUSES.map((status) => <option key={status} value={status}>{status.replace("_", " ")}</option>)}
          </select>
        </div>
        <div className="record-list">
          {loops.length === 0 ? <p className="empty-state">No open loops match this filter.</p> : loops.map((loop) => (
            <LoopCard key={loop.id} loop={loop} busy={busy} onSave={updateLoop} onDelete={removeLoop} />
          ))}
        </div>
      </section>
    </div>
  );
}

function GoalCard({
  goal,
  busy,
  onSave,
  onDelete,
}: {
  goal: GoalResponse;
  busy: boolean;
  onSave: (id: string, status: GoalStatus, progress: number) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
}) {
  const [status, setStatus] = useState<GoalStatus>(goal.status);
  const [progress, setProgress] = useState(goal.progress_pct);

  return (
    <article className="record-card">
      <div className="record-heading"><h3>{goal.title}</h3><span className="tag">{goal.status}</span></div>
      {goal.description && <p className="muted">{goal.description}</p>}
      <form className="inline-fields" onSubmit={(event) => { event.preventDefault(); void onSave(goal.id, status, progress); }}>
        <label className="field"><span>Progress (%)</span>
          <input className="neo-input" type="number" min={0} max={100} value={progress} onChange={(event) => setProgress(Number(event.target.value))} />
        </label>
        <label className="field"><span>Status</span>
          <select className="neo-input" value={status} onChange={(event) => setStatus(event.target.value as GoalStatus)}>
            {GOAL_STATUSES.map((value) => <option key={value} value={value}>{value.replace("_", " ")}</option>)}
          </select>
        </label>
        <button className="neo-btn-ghost" type="submit" disabled={busy}><Check size={15} /> Save</button>
        <button className="icon-button danger-button" type="button" disabled={busy} onClick={() => void onDelete(goal.id)} aria-label={`Delete ${goal.title}`}><Trash2 size={16} /></button>
      </form>
    </article>
  );
}

function LoopCard({
  loop,
  busy,
  onSave,
  onDelete,
}: {
  loop: OpenLoopResponse;
  busy: boolean;
  onSave: (id: string, status: OpenLoopStatus) => Promise<void>;
  onDelete: (id: string) => Promise<void>;
}) {
  const [status, setStatus] = useState<OpenLoopStatus>(loop.status);

  return (
    <article className="record-card">
      <div className="record-heading"><h3>{loop.title}</h3><span className="tag">{loop.loop_type.replace("_", " ")}</span></div>
      {loop.description && <p className="muted">{loop.description}</p>}
      <div className="inline-fields">
        <label className="field"><span>Status</span>
          <select className="neo-input" value={status} onChange={(event) => setStatus(event.target.value as OpenLoopStatus)}>
            {LOOP_STATUSES.map((value) => <option key={value} value={value}>{value.replace("_", " ")}</option>)}
          </select>
        </label>
        <button className="neo-btn-ghost" type="button" disabled={busy} onClick={() => void onSave(loop.id, status)}><Check size={15} /> Save status</button>
        <button className="icon-button danger-button" type="button" disabled={busy} onClick={() => void onDelete(loop.id)} aria-label={`Delete ${loop.title}`}><Trash2 size={16} /></button>
      </div>
    </article>
  );
}
