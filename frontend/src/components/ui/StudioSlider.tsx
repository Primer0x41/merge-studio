import { ChevronLeft, ChevronRight } from "lucide-react";
import { Slider } from "radix-ui";
import { useMemo } from "react";
import { cn } from "../../lib/cn.ts";
import { playSound } from "../../lib/soundFx.ts";
import { clampNumber, formatNumericValue, snapToStep } from "../../lib/numeric.ts";
import { ScrubNumber, type ScrubAccent } from "./ScrubNumber.tsx";

export interface StudioSliderProps {
  id?: string;
  label?: string;
  value: number;
  min?: number;
  max?: number;
  step?: number;
  defaultValue?: number;
  disabled?: boolean;
  compact?: boolean;
  showNumericInput?: boolean;
  hideValue?: boolean;
  showTicks?: boolean;
  accent?: ScrubAccent;
  decimals?: number;
  title?: string;
  dataTestId?: string;
  onChange: (next: number) => void;
}

const ACCENT_FILL: Record<ScrubAccent, string> = {
  indigo: "from-[#e03e44] via-[#ff4d54] to-[#ff767b] shadow-[0_0_8px_rgba(255,77,84,0.45)]",
  cyan: "from-[#22b8c7] via-[#45e8f7] to-[#5ef6ff] shadow-[0_0_10px_rgba(94,246,255,0.5)]",
  yellow: "from-[#cbbd00] via-[#e8da05] to-[#fcee0a] shadow-[0_0_10px_rgba(252,238,10,0.48)]",
  emerald: "from-emerald-600 via-emerald-400 to-teal-300 shadow-[0_0_8px_rgba(52,211,153,0.45)]",
  amber: "from-amber-600 via-amber-400 to-yellow-300 shadow-[0_0_8px_rgba(251,191,36,0.45)]",
  fuchsia: "from-fuchsia-600 via-fuchsia-400 to-pink-300 shadow-[0_0_8px_rgba(232,121,249,0.45)]",
};

const ACCENT_THUMB_BG: Record<ScrubAccent, string> = {
  indigo: "border-[#ff4d54] bg-[#ff4d54]",
  cyan: "border-[#5ef6ff] bg-[#5ef6ff]",
  yellow: "border-[#fcee0a] bg-[#fcee0a]",
  emerald: "border-emerald-300 bg-emerald-400",
  amber: "border-amber-300 bg-amber-400",
  fuchsia: "border-fuchsia-300 bg-fuchsia-400",
};

const ACCENT_VALUE_TEXT: Record<ScrubAccent, string> = {
  indigo: "text-[#f2f9fc]",
  cyan: "text-[#8dfaff]",
  yellow: "text-[#fcee0a]",
  emerald: "text-emerald-200",
  amber: "text-amber-200",
  fuchsia: "text-fuchsia-200",
};

interface TickMark {
  pct: number;
  label: string;
  major: boolean;
}

function buildScaleTicks(min: number, max: number, decimals: number): TickMark[] {
  const span = max - min;
  if (!Number.isFinite(span) || span <= 0) return [];
  const labelDecimals = decimals === 0 ? 0 : span >= 2 ? 1 : 2;
  const values: number[] = [];
  if (min < 0 && max > 0) {
    values.push(min, min / 2, 0, max / 2, max);
  } else {
    values.push(min, min + span * 0.25, min + span * 0.5, min + span * 0.75, max);
  }
  return values.map((v, idx) => ({
    pct: ((v - min) / span) * 100,
    label: formatNumericValue(v, labelDecimals),
    major: idx === 0 || idx === values.length - 1 || v === 0 || idx === 2,
  }));
}

export function StudioSlider({
  id,
  label,
  value,
  min = 0,
  max = 1,
  step = 0.01,
  defaultValue,
  disabled = false,
  compact = false,
  showNumericInput = false,
  hideValue = false,
  showTicks,
  accent = "cyan",
  decimals = 2,
  title,
  dataTestId,
  onChange,
}: StudioSliderProps) {
  const clamped = clampNumber(value, min, max);
  const span = max - min;
  const pct = span > 0 ? Math.max(0, Math.min(100, ((clamped - min) / span) * 100)) : 0;
  const isBipolar = min < 0 && max > 0;
  const zeroPct = isBipolar && span > 0 ? ((0 - min) / span) * 100 : 0;

  const fillStart = isBipolar ? Math.min(zeroPct, pct) : 0;
  const fillEnd = isBipolar ? Math.max(zeroPct, pct) : pct;
  const fillWidth = Math.max(0, fillEnd - fillStart);
  const isNegative = isBipolar && clamped < 0;

  const formatted = formatNumericValue(clamped, decimals);
  const renderTicks = showTicks ?? !compact;

  const ticks = useMemo(
    () => (renderTicks ? buildScaleTicks(min, max, decimals) : []),
    [renderTicks, min, max, decimals],
  );

  const handleReset = () => {
    if (!disabled && defaultValue !== undefined) {
      playSound("slotClear");
      onChange(clampNumber(defaultValue, min, max));
    }
  };

  const handleStep = (direction: -1 | 1, shiftKey: boolean) => {
    if (disabled) return;
    const delta = shiftKey ? step * 5 : step;
    const next = snapToStep(clamped + direction * delta, step, min, max);
    if (next !== clamped) {
      playSound("step");
      onChange(next);
    }
  };

  return (
    <div className={compact ? "flex items-center gap-2" : "flex flex-col gap-1.5"} title={title}>
      {label && !compact && (
        <div className="flex items-center justify-between gap-2">
          <label
            htmlFor={id}
            className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.08em] text-[#ff8388]"
          >
            {label}
          </label>
          {!showNumericInput && (
            <span
              className={cn(
                "font-mono text-[0.8125rem] font-bold tabular-nums",
                isNegative ? "text-[#ff6b81]" : ACCENT_VALUE_TEXT[accent],
              )}
            >
              {formatted}
            </span>
          )}
        </div>
      )}

      <div className="flex min-w-0 flex-1 items-center gap-2">
        {!compact && (
          <button
            type="button"
            tabIndex={-1}
            disabled={disabled || clamped <= min}
            aria-label={label ? `Decrease ${label}` : "Decrease slider"}
            onClick={(evt) => {
              handleStep(-1, evt.shiftKey);
            }}
            className="nodrag nopan flex h-7 w-6 shrink-0 cursor-pointer items-center justify-center rounded-[1px] border border-[#ff4d54]/45 bg-[#190910] text-[#5ef6ff] transition-colors hover:border-[#5ef6ff] hover:bg-[#5ef6ff]/15 disabled:cursor-not-allowed disabled:opacity-35"
          >
            <ChevronLeft className="h-3.5 w-3.5" />
          </button>
        )}

        <div className="flex min-w-0 flex-1 flex-col">
          <div
            className={cn(
              "flex items-center",
              compact
                ? ""
                : "h-7 border-y border-[#ff4d54]/35 bg-[#12060b]/90 px-2.5",
            )}
          >
            <Slider.Root
              {...(id !== undefined ? { id } : {})}
              {...(dataTestId !== undefined ? { "data-testid": dataTestId } : {})}
              value={[clamped]}
              min={min}
              max={max}
              step={step}
              disabled={disabled}
              onValueChange={(vals) => {
                const next = vals[0];
                if (next !== undefined && Number.isFinite(next)) {
                  onChange(next);
                }
              }}
              onDoubleClick={handleReset}
              className={cn(
                "nodrag nopan group relative flex min-w-0 flex-1 touch-none select-none items-center",
                disabled ? "cursor-not-allowed opacity-45" : "cursor-pointer",
                compact ? "h-4" : "h-5",
              )}
            >
              <Slider.Track
                className={cn(
                  "relative w-full grow overflow-visible rounded-[1px] bg-[#361621]",
                  compact ? "h-[4px]" : "h-[4px]",
                )}
              >
                <span
                  aria-hidden="true"
                  className={cn(
                    "pointer-events-none absolute inset-y-0 rounded-[1px] bg-gradient-to-r",
                    isNegative
                      ? "from-[#ff3b5c] to-[#ff7b90] shadow-[0_0_8px_rgba(255,59,92,0.55)]"
                      : ACCENT_FILL[accent],
                  )}
                  style={{
                    left: `${fillStart.toFixed(2)}%`,
                    width: `${fillWidth.toFixed(2)}%`,
                  }}
                />
                {isBipolar && (
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute top-1/2 h-3 w-[2px] -translate-x-1/2 -translate-y-1/2 bg-[#ffd0d2]/85"
                    style={{ left: `${zeroPct.toFixed(2)}%` }}
                  />
                )}
              </Slider.Track>

              <Slider.Thumb
                aria-label={label ?? "Slider value"}
                className={cn(
                  "relative flex items-center justify-center rounded-[1px] border shadow-[0_0_8px_rgba(0,0,0,0.85)] transition-transform duration-100 outline-none",
                  "hover:scale-110 hover:border-[#fcee0a] focus-visible:ring-1 focus-visible:ring-[#5ef6ff]",
                  isNegative
                    ? "border-[#ff7b90] bg-[#ff3b5c]"
                    : ACCENT_THUMB_BG[accent],
                  compact ? "h-[13px] w-[7px]" : "h-[16px] w-[8px]",
                )}
              />
            </Slider.Root>
          </div>

          {ticks.length > 0 && (
            <div
              aria-hidden="true"
              className="relative mt-1 h-4 w-full select-none px-[10px]"
            >
              <div className="relative h-full w-full">
                {ticks.map((tick, idx) => (
                  <div
                    key={`${tick.label}-${String(idx)}`}
                    className="absolute top-0 flex -translate-x-1/2 flex-col items-center"
                    style={{ left: `${tick.pct.toFixed(2)}%` }}
                  >
                    <span
                      className={cn(
                        "w-px",
                        tick.major ? "h-1.5 bg-[#ff6b70]/75" : "h-1 bg-[#ff4d54]/40",
                      )}
                    />
                    {tick.major && (
                      <span className="mt-0.5 font-mono text-[0.6875rem] font-semibold leading-none tabular-nums text-[#dfbcc4]">
                        {tick.label}
                      </span>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>

        {!compact && (
          <button
            type="button"
            tabIndex={-1}
            disabled={disabled || clamped >= max}
            aria-label={label ? `Increase ${label}` : "Increase slider"}
            onClick={(evt) => {
              handleStep(1, evt.shiftKey);
            }}
            className="nodrag nopan flex h-7 w-6 shrink-0 cursor-pointer items-center justify-center rounded-[1px] border border-[#ff4d54]/45 bg-[#190910] text-[#5ef6ff] transition-colors hover:border-[#5ef6ff] hover:bg-[#5ef6ff]/15 disabled:cursor-not-allowed disabled:opacity-35"
          >
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        )}

        {showNumericInput ? (
          <ScrubNumber
            value={clamped}
            min={min}
            max={max}
            step={step}
            decimals={decimals}
            {...(defaultValue !== undefined ? { defaultValue } : {})}
            accent={accent}
            size={compact ? "xs" : "sm"}
            disabled={disabled}
            ariaLabel={label ? `${label} value` : "slider value"}
            onChange={onChange}
          />
        ) : (
          compact &&
          !hideValue && (
            <span
              onDoubleClick={handleReset}
              title={
                defaultValue !== undefined
                  ? `Double-click to reset to ${formatNumericValue(defaultValue, decimals)}`
                  : undefined
              }
              className={cn(
                "w-11 shrink-0 select-none text-right font-mono text-[0.75rem] font-bold tabular-nums",
                isNegative ? "text-[#ff6b81]" : ACCENT_VALUE_TEXT[accent],
              )}
            >
              {formatted}
            </span>
          )
        )}
      </div>
    </div>
  );
}
