import { useState } from "react";
import type { JobRecord } from "../api/types.ts";
import { useCatalogStore } from "../store/catalogStore.ts";
import { formatEta, formatShortKey, getBasename } from "../utils/formatters.ts";

function isActiveJob(status: JobRecord["status"]): boolean {
  return status === "queued" || status === "running" || status === "validating";
}

function statusPillClasses(status: JobRecord["status"]): string {
  switch (status) {
    case "succeeded":
      return "border-emerald-400/65 bg-emerald-500/16 text-emerald-200";
    case "failed":
      return "border-[#ff3b5c]/70 bg-[#ff3b5c]/20 text-[#ffb3c0]";
    case "cancelled":
      return "border-[#b98c97]/55 bg-[#2a131c] text-[#d69ba4]";
    case "running":
    case "validating":
      return "border-[#5ef6ff]/75 bg-[#5ef6ff]/14 text-[#5ef6ff]";
    case "queued":
      return "border-[#fcee0a]/70 bg-[#fcee0a]/12 text-[#fcee0a]";
  }
}

export function JobQueuePanel() {
  const jobs = useCatalogStore((s) => s.jobs);
  const cancelJobById = useCatalogStore((s) => s.cancelJobById);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const activeJobs = jobs.filter((job) => isActiveJob(job.status));
  const recentJobs = jobs.filter((job) => !isActiveJob(job.status)).slice(0, 8);

  const handleCopyError = (jobId: string, errorText: string) => {
    if (typeof navigator !== "undefined") {
      void navigator.clipboard
        .writeText(errorText)
        .then(() => {
          setCopiedId(jobId);
          window.setTimeout(() => {
            setCopiedId((prev) => (prev === jobId ? null : prev));
          }, 1600);
        })
        .catch(() => {
          // Ignore clipboard permission denials safely.
        });
    }
  };

  if (jobs.length === 0) {
    return (
      <div data-testid="job-queue-empty" className="p-3">
        <div className="ms-well rounded-[1px] border-dashed px-4 py-10 text-center">
          <p className="font-display text-[0.875rem] font-bold uppercase tracking-wider text-[#ff8388]">
            No merge jobs yet
          </p>
          <p className="mt-1.5 text-[0.8125rem] leading-relaxed text-[#b58994]">
            Live tensor progress, key throughput, and cancellation controls appear here once a merge
            starts.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div data-testid="job-queue-panel" className="space-y-3 p-3">
      {activeJobs.map((job) => {
        const etaLabel = formatEta(job.eta_seconds);
        const pct = Math.max(0, Math.min(100, job.percent));
        return (
          <div
            key={job.id}
            data-testid={`active-job-${job.id}`}
            className="ms-animate-in ms-deck ms-hud-brackets space-y-2.5 border-[#5ef6ff]/65 p-3 shadow-[0_0_24px_rgba(94,246,255,0.16)]"
          >
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="truncate font-mono text-[0.8125rem] font-semibold text-white">
                  {job.recipe.output.filename}
                </div>
                <div className="mt-1 flex items-center gap-1.5">
                  <span
                    className={`rounded-[1px] border px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase ${statusPillClasses(
                      job.status,
                    )}`}
                  >
                    {job.status}
                  </span>
                  <span className="font-mono text-[0.75rem] tabular-nums text-[#e6cbd2]">
                    {job.device.toUpperCase()}
                  </span>
                </div>
              </div>
              <button
                type="button"
                data-testid={`cancel-job-${job.id}`}
                onClick={() => {
                  void cancelJobById(job.id);
                }}
                className="ms-chamfer-br-sm cursor-pointer rounded-[1px] border border-[#ff3b5c]/75 bg-[#ff3b5c]/22 px-2.5 py-1 font-display text-[0.75rem] font-bold uppercase tracking-wider text-[#ffd0d8] transition-colors hover:bg-[#ff3b5c]/40 hover:text-white"
              >
                Abort
              </button>
            </div>

            <div className="space-y-1.5">
              <div className="ms-oled h-2.5 overflow-hidden rounded-[1px] p-[1.5px]">
                <div
                  className="ms-progress-shimmer h-full bg-gradient-to-r from-[#5ef6ff] via-[#fcee0a] to-[#5ef6ff] transition-all duration-200"
                  style={{ width: `${pct.toFixed(1)}%` }}
                />
              </div>
              <div className="flex items-center justify-between font-mono text-[0.75rem] font-semibold tabular-nums text-[#eef4f8]">
                <span>
                  {pct.toFixed(1)}%
                  {job.total_keys > 0 && ` // ${String(job.completed_keys)}/${String(job.total_keys)}`}
                </span>
                {etaLabel && <span className="text-[#fcee0a]">ETA {etaLabel}</span>}
              </div>
            </div>

            {job.current_key && (
              <div
                className="ms-oled truncate rounded-[1px] px-2 py-1 font-mono text-[0.6875rem] text-[#8dfaff]"
                title={job.current_key}
              >
                {formatShortKey(job.current_key, 42)}
              </div>
            )}
          </div>
        );
      })}

      {recentJobs.length > 0 && (
        <div className="space-y-2">
          <div className="font-mono text-[0.6875rem] font-bold uppercase tracking-[0.14em] text-[#ff6b70]">
            LOG // RECENT
          </div>
          {recentJobs.map((job) => (
            <div
              key={job.id}
              className="ms-deck space-y-1.5 px-3 py-2.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="truncate font-mono text-[0.75rem] font-semibold text-[#eef4f8]">
                  {job.output_path ? getBasename(job.output_path) : job.recipe.output.filename}
                </span>
                <span
                  className={`shrink-0 rounded-[1px] border px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase ${statusPillClasses(
                    job.status,
                  )}`}
                >
                  {job.status}
                </span>
              </div>
              {job.error && (
                <div className="space-y-1.5 rounded-[1px] border border-[#ff3b5c]/55 bg-[#ff3b5c]/14 p-2.5">
                  <div className="select-text whitespace-pre-wrap break-words [overflow-wrap:anywhere] font-mono text-[0.75rem] leading-snug text-[#ffd0d8]">
                    {job.error}
                  </div>
                  <div className="flex justify-end">
                    <button
                      type="button"
                      onClick={() => {
                        if (job.error) {
                          handleCopyError(job.id, job.error);
                        }
                      }}
                      className="cursor-pointer rounded-[1px] border border-[#ff3b5c]/65 bg-[#ff3b5c]/22 px-2 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-[#ffd0d8] transition-colors hover:bg-[#ff3b5c]/38"
                    >
                      {copiedId === job.id ? "Copied" : "Copy error"}
                    </button>
                  </div>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
