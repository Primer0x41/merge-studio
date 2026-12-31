import { useEffect } from "react";
import { buildJobWsUrl, getJob } from "../api/client.ts";
import type { JobProgressEvent, JobStatus } from "../api/types.ts";
import { useCatalogStore } from "../store/catalogStore.ts";

const POLL_FALLBACK_INTERVAL_MS = 2000;

function isTerminalStatus(status: JobStatus): boolean {
  return status === "succeeded" || status === "failed" || status === "cancelled";
}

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
  const upsertJob = useCatalogStore((s) => s.upsertJob);

  useEffect(() => {
    if (!jobId) {
      return;
    }

    let closedByClient = false;
    let reachedTerminal = false;
    let pollTimer: number | null = null;

    const stopPolling = () => {
      if (pollTimer !== null) {
        window.clearInterval(pollTimer);
        pollTimer = null;
      }
    };

    const pollOnce = () => {
      if (closedByClient || reachedTerminal) return;
      void getJob(jobId)
        .then((record) => {
          if (closedByClient) return;
          upsertJob(record);
          if (isTerminalStatus(record.status)) {
            reachedTerminal = true;
            stopPolling();
          }
        })
        .catch(() => {
          // Keep polling until job finishes or user navigates away.
        });
    };

    const startPollingFallback = () => {
      if (closedByClient || reachedTerminal || pollTimer !== null) return;
      pollOnce();
      pollTimer = window.setInterval(pollOnce, POLL_FALLBACK_INTERVAL_MS);
    };

    if (typeof WebSocket === "undefined") {
      startPollingFallback();
      return () => {
        closedByClient = true;
        stopPolling();
      };
    }

    let ws: WebSocket;
    try {
      ws = new WebSocket(buildJobWsUrl(jobId));
    } catch {
      startPollingFallback();
      return () => {
        closedByClient = true;
        stopPolling();
      };
    }

    ws.onmessage = (event: MessageEvent<unknown>) => {
      if (typeof event.data !== "string") {
        return;
      }
      try {
        const parsed: unknown = JSON.parse(event.data);
        if (isJobProgressEvent(parsed)) {
          applyJobProgress(parsed);
          if (isTerminalStatus(parsed.status)) {
            reachedTerminal = true;
            stopPolling();
          }
        }
      } catch {
        // Ignore malformed frame safely.
      }
    };

    ws.onerror = () => {
      if (!closedByClient) {
        ws.close();
      }
    };

    ws.onclose = () => {
      if (!closedByClient && !reachedTerminal) {
        startPollingFallback();
      }
    };

    return () => {
      closedByClient = true;
      stopPolling();
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
    };
  }, [jobId, applyJobProgress, upsertJob]);
}
