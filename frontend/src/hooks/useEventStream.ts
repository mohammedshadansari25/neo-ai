import { useEffect, useState } from "react";
import { errorMessage, streamEvents, type ServerEvent } from "../api/client";

export function useEventStream(enabled = true) {
  const [events, setEvents] = useState<ServerEvent[]>([]);
  const [status, setStatus] = useState<"connecting" | "connected" | "error">("connecting");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!enabled) return;

    const controller = new AbortController();
    setStatus("connecting");
    setError(null);
    void streamEvents(
      (event) => {
        setStatus("connected");
        setEvents((current) => [...current.slice(-49), event]);
      },
      controller.signal,
      () => setStatus("connected"),
    ).catch((reason: unknown) => {
      if (!controller.signal.aborted) {
        setStatus("error");
        setError(errorMessage(reason));
      }
    });

    return () => controller.abort();
  }, [enabled]);

  return { events, status, error };
}
