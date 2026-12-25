import { Gauge } from "lucide-react";
import { useMemo } from "react";
import type { LoraNode, ModelNode } from "../api/types.ts";
import { cn } from "../lib/cn.ts";
import { computeMixBalance, type BalanceSegmentTone } from "../lib/mixBalance.ts";

export interface MixBalanceMeterProps {
  methodId: string;
  defaultAlpha: number;
  normalize?: boolean;
  baseNode: ModelNode | LoraNode | undefined;
  modelANode: ModelNode | LoraNode | undefined;
  modelBNode: ModelNode | LoraNode | undefined;
  extraNodes: readonly (ModelNode | LoraNode)[];
}

const SEGMENT_BAR_BG: Record<BalanceSegmentTone, string> = {
  slate: "from-[#9a727c] to-[#b98c97]",
  indigo: "from-[#e03e44] to-[#ff4d54]",
  cyan: "from-[#22b8c7] to-[#5ef6ff]",
  emerald: "from-emerald-500 to-teal-300",
  amber: "from-amber-500 to-amber-300",
  rose: "from-[#ff2a4b] to-[#ff6b81]",
};

const SEGMENT_DOT: Record<BalanceSegmentTone, string> = {
  slate: "bg-[#b98c97]",
  indigo: "ms-led-red",
  cyan: "ms-led-cyan",
  emerald: "ms-led-emerald",
  amber: "ms-led-amber",
  rose: "ms-led-rose",
};

export function MixBalanceMeter({
  methodId,
  defaultAlpha,
  normalize = true,
  baseNode,
  modelANode,
  modelBNode,
  extraNodes,
}: MixBalanceMeterProps) {
  const summary = useMemo(
    () =>
      computeMixBalance({
        methodId,
        defaultAlpha,
        normalize,
        baseNode,
        modelANode,
        modelBNode,
        extraNodes,
      }),
    [methodId, defaultAlpha, normalize, baseNode, modelANode, modelBNode, extraNodes],
  );

  const visibleSegments = summary.segments.filter((seg) => seg.percent > 0.25);

  return (
    <div
      data-testid="mix-balance-meter"
      className="ms-well flex flex-col gap-2 rounded-[1px] px-3.5 py-2.5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <Gauge className="h-3.5 w-3.5 text-[#5ef6ff]" />
          <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.12em] text-[#ff8388]">
            Signal Mix Bus
          </span>
          <span className="ms-oled rounded-[1px] px-2 py-0.5 font-mono text-[0.6875rem] font-semibold tabular-nums text-[#8dfaff]">
            {summary.formulaLabel}
          </span>
          {summary.hasNegative && (
            <span className="rounded-[1px] border border-[#ff3b5c]/70 bg-[#ff3b5c]/20 px-1.5 py-0.5 font-mono text-[0.625rem] font-bold uppercase tracking-wider text-[#ff93a6]">
              Task Negation Active
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-3 text-[0.75rem]">
          {summary.segments.length === 0 ? (
            <span className="font-mono text-[0.6875rem] uppercase tracking-wider text-[#9d6f7b]">
              Assign inputs to inspect live signal share
            </span>
          ) : (
            summary.segments.map((seg) => (
              <div
                key={seg.id}
                className="flex items-center gap-1.5"
                title={`${seg.slotLabel}: ${seg.name}`}
              >
                <span className={cn("h-2 w-2 shrink-0", SEGMENT_DOT[seg.tone])} />
                <span className="font-display text-[0.8125rem] font-bold uppercase tracking-wide text-[#e9d5db]">
                  {seg.slotLabel}
                </span>
                <span
                  className={cn(
                    "font-mono text-[0.75rem] font-bold tabular-nums",
                    seg.isNegative ? "text-[#ff6b81]" : "text-white",
                  )}
                >
                  {summary.mode === "lora_fold"
                    ? `${seg.rawWeight >= 0 ? "+" : ""}${seg.rawWeight.toFixed(2)}`
                    : summary.mode === "reference"
                      ? seg.slotLabel === "Target A"
                        ? "1.00"
                        : `α ${seg.rawWeight.toFixed(2)}`
                      : `${seg.isNegative ? "−" : ""}${seg.percent.toFixed(0)}%`}
                </span>
              </div>
            ))
          )}
        </div>
      </div>

      <div className="relative h-2.5 w-full overflow-hidden rounded-[1px] border border-[#ff4d54]/35 bg-[#090407] shadow-[inset_0_1px_4px_rgba(0,0,0,0.92)]">
        {visibleSegments.length > 0 ? (
          <div className="flex h-full w-full gap-[2px] p-[1.5px]">
            {visibleSegments.map((seg) => (
              <div
                key={seg.id}
                title={`${seg.slotLabel} (${seg.name}): ${seg.isNegative ? "-" : ""}${seg.percent.toFixed(1)}%`}
                style={{ width: `${seg.percent.toFixed(2)}%` }}
                className={cn(
                  "h-full rounded-[1px] bg-gradient-to-r transition-all duration-200",
                  SEGMENT_BAR_BG[seg.tone],
                )}
              />
            ))}
          </div>
        ) : (
          <div className="flex h-full w-full items-center px-2">
            <div className="h-[2px] w-full bg-[#ff4d54]/20" />
          </div>
        )}
        <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 left-1/4 w-px bg-black/70" />
        <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 left-1/2 w-px bg-[#ffd0d2]/45" />
        <span aria-hidden="true" className="pointer-events-none absolute inset-y-0 left-3/4 w-px bg-black/70" />
      </div>
    </div>
  );
}
