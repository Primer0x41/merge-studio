import type { HealthState } from "../hooks/useBackendHealth.ts";
import { StudioTooltip } from "./ui/index.ts";

export interface StatusBarProps {
  health: HealthState;
  architectureName?: string | undefined;
}

export function StatusBar({ health, architectureName }: StatusBarProps) {
  const healthTooltip =
    health.state === "online"
      ? `Backend Online · sd-mecha v${health.health.sd_mecha_version} · Output: ${health.health.output_dir}`
      : health.state === "offline"
        ? health.error
        : "Connecting to local MergeStudio backend…";

  return (
    <div
      data-testid="bottom-status-bar"
      className="relative z-20 flex h-7 shrink-0 items-center justify-between gap-3 border-t border-[#ff4d54]/28 bg-[#0c0509]/98 px-3.5 text-[0.6875rem]"
    >
      <StudioTooltip content={healthTooltip} side="top" align="start">
        <div
          data-testid="backend-health-status"
          className="flex min-w-0 items-center gap-2 whitespace-nowrap font-mono"
        >
          {health.state === "loading" && (
            <>
              <span className="h-1.5 w-1.5 shrink-0 animate-pulse bg-[#ff4d54]" />
              <span className="font-semibold uppercase tracking-[0.1em] text-[#ff8e92]">
                JACKING IN…
              </span>
            </>
          )}
          {health.state === "online" && (
            <>
              <span className="ms-led-emerald h-1.5 w-1.5 shrink-0" />
              <span className="font-bold uppercase tracking-[0.1em] text-emerald-300">
                LINK: ACTIVE
              </span>
              <span className="text-[#ff4d54]/55" aria-hidden="true">
                |
              </span>
              <span className="font-semibold tabular-nums text-[#5ef6ff]">
                {health.health.cuda_available
                  ? `GPU: ${health.health.gpu_name?.replace(/^NVIDIA GeForce\s+/i, "") ?? "CUDA"}`
                  : "CORE: CPU"}
              </span>
              <span className="hidden text-[#ff4d54]/55 sm:inline" aria-hidden="true">
                |
              </span>
              <span className="hidden tabular-nums text-[#e6b3ba] sm:inline">
                MECHA v{health.health.sd_mecha_version}
              </span>
            </>
          )}
          {health.state === "offline" && (
            <>
              <span className="ms-led-rose h-1.5 w-1.5 shrink-0" />
              <span className="font-bold uppercase tracking-[0.1em] text-[#ff6b81]">
                FLATLINED
              </span>
            </>
          )}
        </div>
      </StudioTooltip>

      <div className="flex min-w-0 items-center gap-2.5 font-mono text-[0.6875rem] text-[#b58994]">
        {architectureName !== undefined && architectureName.length > 0 && (
          <span className="hidden truncate uppercase tracking-[0.08em] text-[#d69ba4] md:inline">
            ARCH: <span className="text-[#eef4f8]">{architectureName}</span>
          </span>
        )}
        {health.state === "online" && health.health.output_dir.length > 0 && (
          <>
            <span className="hidden text-[#ff4d54]/45 lg:inline" aria-hidden="true">
              |
            </span>
            <StudioTooltip content={`Output folder: ${health.health.output_dir}`} side="top" align="end">
              <span className="hidden max-w-[24rem] truncate lg:inline">
                OUT: <span className="text-[#e6b3ba]">{health.health.output_dir}</span>
              </span>
            </StudioTooltip>
          </>
        )}
      </div>
    </div>
  );
}
