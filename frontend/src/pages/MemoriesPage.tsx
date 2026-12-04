import { useEffect, useState, type FormEvent } from "react";
import { ArrowRightLeft, Brain, Search } from "lucide-react";
import { apiClient, errorMessage, type MemoryResponse } from "../api/client";

export function MemoriesPage() {
  const [memories, setMemories] = useState<MemoryResponse[]>([]);
  const [results, setResults] = useState<MemoryResponse[] | null>(null);
  const [selected, setSelected] = useState<MemoryResponse | null>(null);
  const [query, setQuery] = useState("");
  const [replacementId, setReplacementId] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  async function loadMemories() {
    setError(null);
    try {
      setMemories(await apiClient.listMemories());
    } catch (reason) {
      setError(errorMessage(reason));
    }
  }

  useEffect(() => {
    void loadMemories();
  }, []);

  async function search(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const response = await apiClient.searchMemories({ query: query.trim(), limit: 10 });
      setResults(response.results);
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function openDetails(memoryId: string) {
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      setSelected(await apiClient.getMemory(memoryId));
      setReplacementId("");
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  async function supersede(event: FormEvent) {
    event.preventDefault();
    if (!selected || !replacementId) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await apiClient.supersedeMemory(selected.id, replacementId);
      setNotice("Memory superseded by the selected replacement.");
      const refreshed = await apiClient.getMemory(selected.id);
      setSelected(refreshed);
      await loadMemories();
    } catch (reason) {
      setError(errorMessage(reason));
    } finally {
      setBusy(false);
    }
  }

  const visibleMemories = results ?? memories;

  return (
    <div className="page-stack">
      <section className="neo-card page-panel">
        <div className="section-heading">
          <div>
            <p className="eyebrow">KNOWLEDGE</p>
            <h1><Brain size={21} /> Memory explorer</h1>
            <p className="muted">Browse active memories or search with the backend hybrid retrieval.</p>
          </div>
          <button type="button" className="neo-btn-ghost" onClick={() => { setResults(null); void loadMemories(); }}>
            Show all
          </button>
        </div>
        <form className="search-form" onSubmit={(event) => void search(event)}>
          <input
            className="neo-input"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            required
            placeholder="Search memories..."
            aria-label="Search memories"
          />
          <button type="submit" className="neo-btn-primary" disabled={busy || !query.trim()}>
            <Search size={16} /> Search
          </button>
        </form>
        {error && <p className="feedback error" role="alert">{error}</p>}
        {notice && <p className="feedback success" role="status">{notice}</p>}

        <div className="content-grid">
          <div className="record-list">
            {visibleMemories.length === 0 ? (
              <p className="empty-state">{results ? "No matching memories." : "No active memories yet."}</p>
            ) : visibleMemories.map((memory) => (
              <article className="record-card" key={memory.id}>
                <div className="record-heading">
                  <div className="inline-fields">
                    <span className="tag">{memory.memory_type}</span>
                    {memory.provenance && (
                      <span className="tag">{memory.provenance.source_type}</span>
                    )}
                  </div>
                  {memory.rrf_score != null && <span className="mono muted">score {memory.rrf_score.toFixed(3)}</span>}
                </div>
                <p className="record-content">{memory.content}</p>
                <button type="button" className="text-button" onClick={() => void openDetails(memory.id)}>
                  View details <span aria-hidden="true">→</span>
                </button>
              </article>
            ))}
          </div>

          <aside className="detail-panel">
            {selected ? (
              <>
                <div className="section-heading">
                  <div>
                    <p className="eyebrow">MEMORY DETAIL</p>
                    <h2>{selected.memory_type}</h2>
                  </div>
                  <button type="button" className="icon-button" aria-label="Close details" onClick={() => setSelected(null)}>×</button>
                </div>
                <p className="record-content">{selected.content}</p>
                <dl className="metadata-list">
                  <div><dt>Confidence</dt><dd>{selected.confidence.toFixed(2)}</dd></div>
                  {selected.provenance && (
                    <div><dt>Origin</dt><dd><span className="tag">{selected.provenance.source_type}</span></dd></div>
                  )}
                  {selected.provenance?.source_item_id && (
                    <div><dt>Source item</dt><dd className="mono">{selected.provenance.source_item_id}</dd></div>
                  )}
                  {selected.provenance?.agent_thread_id && (
                    <div><dt>Agent thread</dt><dd className="mono">{selected.provenance.agent_thread_id}</dd></div>
                  )}
                  <div><dt>Valid from</dt><dd>{new Date(selected.valid_from).toLocaleString()}</dd></div>
                  <div><dt>Created</dt><dd>{new Date(selected.created_at).toLocaleString()}</dd></div>
                  {selected.superseded_by && <div><dt>Superseded by</dt><dd className="mono">{selected.superseded_by}</dd></div>}
                </dl>
                {selected.conflicts && selected.conflicts.length > 0 && (
                  <div className="detail-block">
                    <h3>Conflicting memories</h3>
                    <ul>{selected.conflicts.map((id) => <li className="mono" key={id}>{id}</li>)}</ul>
                  </div>
                )}
                {selected.sources && selected.sources.length > 0 && (
                  <div className="detail-block">
                    <h3>Sources</h3>
                    {selected.sources.map((source) => (
                      <p key={source.id}>
                        <span className="mono muted">
                          {source.page_number != null ? `p.${source.page_number} ` : ""}
                          {source.chunk_index != null ? `chunk #${source.chunk_index} · ` : ""}
                        </span>
                        {source.excerpt ?? `Source item ${source.item_id}`}
                      </p>
                    ))}
                  </div>
                )}
                {!selected.superseded_by && (
                  <form className="form-grid detail-block" onSubmit={(event) => void supersede(event)}>
                    <h3><ArrowRightLeft size={16} /> Supersede with</h3>
                    <select className="neo-input" value={replacementId} onChange={(event) => setReplacementId(event.target.value)} required>
                      <option value="">Choose an active replacement</option>
                      {memories.filter((memory) => memory.id !== selected.id).map((memory) => (
                        <option key={memory.id} value={memory.id}>
                          {memory.content.slice(0, 100)}
                        </option>
                      ))}
                    </select>
                    <button className="neo-btn-ghost" type="submit" disabled={busy || !replacementId}>Supersede memory</button>
                  </form>
                )}
              </>
            ) : (
              <p className="empty-state">Select a memory to inspect its details and sources.</p>
            )}
          </aside>
        </div>
      </section>
    </div>
  );
}
