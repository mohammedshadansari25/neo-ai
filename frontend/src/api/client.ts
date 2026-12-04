import type { components } from "./schema";

export type AuthRequest = components["schemas"]["AuthRequest"];
export type TokenResponse = components["schemas"]["TokenResponse"];
export type UserProfileResponse = components["schemas"]["UserProfileResponse"];
export type LogoutResponse = components["schemas"]["LogoutResponse"];
export type ErrorEnvelope = components["schemas"]["ErrorEnvelope"];
export type AgentActionRequest = components["schemas"]["AgentActionRequest"];
export type AgentResumeRequest = components["schemas"]["AgentResumeRequest"];
export type AgentRunResponse = components["schemas"]["AgentRunResponse"];
export type AgentRunResult = components["schemas"]["AgentRunResult"];
export type AgentRunTraceResponse = components["schemas"]["AgentRunTraceResponse"];
export type AgentStartRequest = components["schemas"]["AgentStartRequest"];
export type AgentTraceResponse = components["schemas"]["AgentTraceResponse"];
export type BriefingCounts = components["schemas"]["BriefingCounts"];
export type BriefingDeadlineItem = components["schemas"]["BriefingDeadlineItem"];
export type BriefingGoalItem = components["schemas"]["BriefingGoalItem"];
export type CapturedItemResponse = components["schemas"]["CapturedItemResponse"];
export type CaptureReviewMemoryInput = components["schemas"]["CaptureReviewMemoryInput"];
export type CaptureReviewRequest = components["schemas"]["CaptureReviewRequest"];
export type CaptureReviewResponse = components["schemas"]["CaptureReviewResponse"];
export type CaptureTextRequest = components["schemas"]["CaptureTextRequest"];
export type CaptureUrlRequest = components["schemas"]["CaptureUrlRequest"];
export type DashboardBriefingResponse = components["schemas"]["DashboardBriefingResponse"];
export type GoalCreateRequest = components["schemas"]["GoalCreateRequest"];
export type GoalResponse = components["schemas"]["GoalResponse"];
export type GoalStatus = components["schemas"]["GoalStatus"];
export type GoalUpdateRequest = components["schemas"]["GoalUpdateRequest"];
export type MemoryProvenance = components["schemas"]["MemoryProvenance"];
export type MemoryResponse = components["schemas"]["MemoryResponse"];
export type MemorySearchRequest = components["schemas"]["MemorySearchRequest"];
export type MemorySearchResponse = components["schemas"]["MemorySearchResponse"];
export type OpenLoopCreateRequest = components["schemas"]["OpenLoopCreateRequest"];
export type OpenLoopResponse = components["schemas"]["OpenLoopResponse"];
export type OpenLoopStatus = components["schemas"]["OpenLoopStatus"];
export type OpenLoopUpdateRequest = components["schemas"]["OpenLoopUpdateRequest"];
export type SupersedeMemoryResponse = components["schemas"]["SupersedeMemoryResponse"];
export type TraceSummaryResponse = components["schemas"]["TraceSummaryResponse"];

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  code: string;
  details: Array<Record<string, unknown>>;

  constructor(
    status: number,
    message: string,
    code = "api_error",
    details: Array<Record<string, unknown>> = [],
  ) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

let inMemoryToken: string | null = null;
let refreshInFlight: Promise<string | null> | null = null;

export function setAccessToken(token: string | null): void {
  inMemoryToken = token;
}

export function getAccessToken(): string | null {
  return inMemoryToken;
}

async function parseErrorResponse(res: Response): Promise<ApiError> {
  try {
    const data: unknown = await res.json();
    if (
      typeof data === "object" &&
      data !== null &&
      "error" in data &&
      typeof data.error === "object" &&
      data.error !== null &&
      "message" in data.error &&
      typeof data.error.message === "string"
    ) {
      const error = data.error as ErrorEnvelope["error"];
      return new ApiError(
        res.status,
        error.message,
        error.code,
        error.details ?? [],
      );
    }
    if (
      typeof data === "object" &&
      data !== null &&
      "detail" in data &&
      typeof data.detail === "string"
    ) {
      return new ApiError(
        res.status,
        data.detail,
        res.status === 409 ? "conflict" : res.status === 401 ? "unauthorized" : "api_error",
      );
    }
  } catch {
    // Non-JSON error responses use the HTTP status text below.
  }
  return new ApiError(
    res.status,
    res.statusText || "Request failed",
    res.status === 409 ? "conflict" : res.status === 401 ? "unauthorized" : "api_error",
  );
}

async function parseSuccessResponse<T>(res: Response): Promise<T> {
  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

export async function refreshAccessToken(): Promise<string | null> {
  if (refreshInFlight) {
    return refreshInFlight;
  }

  refreshInFlight = (async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/auth/refresh`, {
        method: "POST",
        credentials: "include",
      });
      if (!res.ok) {
        setAccessToken(null);
        return null;
      }
      const data = (await res.json()) as TokenResponse;
      setAccessToken(data.access_token);
      return data.access_token;
    } catch {
      return null;
    } finally {
      refreshInFlight = null;
    }
  })();

  return refreshInFlight;
}

export async function apiFetch<T>(
  path: string,
  init: RequestInit = {},
  retryOn401 = true,
): Promise<T> {
  const headers = new Headers(init.headers);
  if (inMemoryToken && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${inMemoryToken}`);
  }
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers,
    credentials: "include",
  });

  if (res.status === 401 && retryOn401 && !path.startsWith("/api/auth/")) {
    const newToken = await refreshAccessToken();
    if (newToken) {
      headers.set("Authorization", `Bearer ${newToken}`);
      const retryRes = await fetch(`${API_BASE_URL}${path}`, {
        ...init,
        headers,
        credentials: "include",
      });
      if (!retryRes.ok) {
        throw await parseErrorResponse(retryRes);
      }
      return parseSuccessResponse<T>(retryRes);
    }
  }

  if (!res.ok) {
    throw await parseErrorResponse(res);
  }

  return parseSuccessResponse<T>(res);
}

export interface ServerEvent {
  id?: string;
  event: string;
  data: unknown;
}

async function openEventsResponse(signal: AbortSignal): Promise<Response> {
  const headers = new Headers({ Accept: "text/event-stream" });
  const token = getAccessToken();
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const init: RequestInit = { method: "GET", headers, credentials: "include", signal };
  let response = await fetch(`${API_BASE_URL}/api/events/stream`, init);
  if (response.status === 401) {
    const refreshedToken = await refreshAccessToken();
    if (refreshedToken) {
      headers.set("Authorization", `Bearer ${refreshedToken}`);
      response = await fetch(`${API_BASE_URL}/api/events/stream`, init);
    }
  }
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  if (!response.body) {
    throw new Error("The events stream response has no readable body.");
  }
  return response;
}

export async function streamEvents(
  onEvent: (event: ServerEvent) => void,
  signal: AbortSignal,
  onOpen?: () => void,
): Promise<void> {
  const response = await openEventsResponse(signal);
  onOpen?.();
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let eventName = "message";
  let eventId: string | undefined;
  let dataLines: string[] = [];

  function dispatch(): void {
    if (dataLines.length > 0) {
      const rawData = dataLines.join("\n");
      let data: unknown = rawData;
      try {
        data = JSON.parse(rawData) as unknown;
      } catch {
        // Keep valid SSE text events available to the caller.
      }
      onEvent({ id: eventId, event: eventName, data });
    }
    eventName = "message";
    eventId = undefined;
    dataLines = [];
  }

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split(/\r?\n/);
      buffer = lines.pop() ?? "";
      for (const line of lines) {
        if (line === "") {
          dispatch();
        } else if (line.startsWith(":")) {
          continue;
        } else {
          const separator = line.indexOf(":");
          const field = separator === -1 ? line : line.slice(0, separator);
          const value = separator === -1 ? "" : line.slice(separator + 1).replace(/^ /, "");
          if (field === "event") eventName = value;
          if (field === "id") eventId = value;
          if (field === "data") dataLines.push(value);
        }
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
  }
}

export const apiClient = {
  captureText: (body: CaptureTextRequest) =>
    apiFetch<CapturedItemResponse>("/api/capture/text", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  captureUrl: (body: CaptureUrlRequest) =>
    apiFetch<CapturedItemResponse>("/api/capture/url", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  captureFile: (file: File) => {
    const body = new FormData();
    body.append("file", file);
    return apiFetch<CapturedItemResponse>("/api/capture/file", { method: "POST", body });
  },
  getCaptureStatus: (itemId: string) =>
    apiFetch<CapturedItemResponse>(`/api/capture/${encodeURIComponent(itemId)}`),
  reviewCapture: (itemId: string, body: CaptureReviewRequest) =>
    apiFetch<CaptureReviewResponse>(`/api/capture/${encodeURIComponent(itemId)}/review`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getDashboardBriefing: () =>
    apiFetch<DashboardBriefingResponse>("/api/dashboard/briefing"),
  getTraceSummary: () =>
    apiFetch<TraceSummaryResponse>("/api/traces/summary"),
  listTraceRuns: (limit = 50) =>
    apiFetch<AgentRunTraceResponse[]>(`/api/traces/runs?limit=${limit}`),
  listThreadTraces: (threadId: string) =>
    apiFetch<AgentTraceResponse[]>(`/api/traces/threads/${encodeURIComponent(threadId)}`),
  listMemories: () => apiFetch<MemoryResponse[]>("/api/memories"),
  searchMemories: (body: MemorySearchRequest) =>
    apiFetch<MemorySearchResponse>("/api/memories/search", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getMemory: (id: string) =>
    apiFetch<MemoryResponse>(`/api/memories/${encodeURIComponent(id)}`),
  supersedeMemory: (id: string, replacementMemoryId: string) =>
    apiFetch<SupersedeMemoryResponse>(`/api/memories/${encodeURIComponent(id)}/supersede`, {
      method: "POST",
      body: JSON.stringify({ replacement_memory_id: replacementMemoryId }),
    }),
  listGoals: (status?: GoalStatus) =>
    apiFetch<GoalResponse[]>(`/api/goals${status ? `?status=${encodeURIComponent(status)}` : ""}`),
  createGoal: (body: GoalCreateRequest) =>
    apiFetch<GoalResponse>("/api/goals", { method: "POST", body: JSON.stringify(body) }),
  updateGoal: (id: string, body: GoalUpdateRequest) =>
    apiFetch<GoalResponse>(`/api/goals/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  deleteGoal: (id: string) =>
    apiFetch<void>(`/api/goals/${encodeURIComponent(id)}`, { method: "DELETE" }),
  listOpenLoops: (status?: OpenLoopStatus) =>
    apiFetch<OpenLoopResponse[]>(
      `/api/open-loops${status ? `?status=${encodeURIComponent(status)}` : ""}`,
    ),
  createOpenLoop: (body: OpenLoopCreateRequest) =>
    apiFetch<OpenLoopResponse>("/api/open-loops", { method: "POST", body: JSON.stringify(body) }),
  updateOpenLoop: (id: string, body: OpenLoopUpdateRequest) =>
    apiFetch<OpenLoopResponse>(`/api/open-loops/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  deleteOpenLoop: (id: string) =>
    apiFetch<void>(`/api/open-loops/${encodeURIComponent(id)}`, { method: "DELETE" }),
  startAgent: (body: AgentStartRequest) =>
    apiFetch<AgentRunResult>("/api/agent/start", { method: "POST", body: JSON.stringify(body) }),
  inspectAgent: (threadId: string) =>
    apiFetch<AgentRunResponse>(`/api/agent/threads/${encodeURIComponent(threadId)}`),
  resumeAgent: (threadId: string, body: AgentResumeRequest) =>
    apiFetch<AgentRunResult>(`/api/agent/threads/${encodeURIComponent(threadId)}/resume`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
};

export function errorMessage(error: unknown): string {
  if (error instanceof ApiError) {
    return error.message;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return "An unexpected error occurred.";
}
