import { useEffect } from "react";
import { buildJobWsUrl } from "../api/client.ts";
import type { JobProgressEvent } from "../api/types.ts";
import { useCatalogStore } from "../store/catalogStore.ts";

function isJobProgressEvent(value: unknown): value is JobProgressEvent {
  if (typeof value !== "object" || value === null) {
    return false;
  }
  const obj = value as Record<string, unknown>;
  return (
    typeof obj["job_id"] === "string" &&
    typeof obj["status"] === "string" &&
    typeof obj["percent"] === "number"
  );
}

export function useJobStream(jobId: string | null): void {
  const applyJobProgress = useCatalogStore((s) => s.applyJobProgress);

  useEffect(() => {
    if (!jobId || typeof WebSocket === "undefined") {
      return;
    }

    let closedByClient = false;
    let ws: WebSocket;

    try {
      ws = new WebSocket(buildJobWsUrl(jobId));
    } catch {
      return;
    }

    ws.onmessage = (event: MessageEvent<unknown>) => {
      if (typeof event.data !== "string") {
        return;
      }
      try {
        const parsed: unknown = JSON.parse(event.data);
        if (isJobProgressEvent(parsed)) {
          applyJobProgress(parsed);
        }
      } catch {
        // Ignore malformed frame safely.
      }
    };

    ws.onerror = () => {
      // Suppress unhandled socket console noise on clean abort/disconnect.
      if (!closedByClient) {
        ws.close();
      }
    };

    return () => {
      closedByClient = true;
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
    };
  }, [jobId, applyJobProgress]);
}
