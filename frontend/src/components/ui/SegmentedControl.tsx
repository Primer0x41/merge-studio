import type { ReactNode } from "react";
import { cn } from "../../lib/cn.ts";
import { playSound } from "../../lib/soundFx.ts";

export type SegmentTone = "neutral" | "indigo" | "cyan" | "emerald" | "amber" | "fuchsia" | "yellow";

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  count?: number;
  icon?: ReactNode;
  title?: string;
  tone?: SegmentTone;
  disabled?: boolean;
  dataTestId?: string;
}

export interface SegmentedControlProps<T extends string> {
  options: readonly SegmentedOption<T>[];
  value: T;
  onValueChange: (next: T) => void;
  ariaLabel?: string;
  size?: "xs" | "sm";
  fullWidth?: boolean;
  className?: string;
}

const ACTIVE_TONE_CLASSES: Record<SegmentTone, string> = {
  neutral:
    "bg-[#2a111b] text-[#eef4f8] border-[#ff4d54]/75 shadow-[inset_0_-2px_0_#5ef6ff]",
  indigo:
    "bg-gradient-to-r from-[#5ef6ff]/20 via-[#5ef6ff]/10 to-transparent text-[#5ef6ff] border-[#5ef6ff]/80 shadow-[inset_0_-2px_0_#5ef6ff,0_0_12px_rgba(94,246,255,0.22)]",
  cyan:
    "bg-gradient-to-r from-[#5ef6ff]/22 via-[#5ef6ff]/10 to-transparent text-[#5ef6ff] border-[#5ef6ff]/85 shadow-[inset_0_-2px_0_#5ef6ff,0_0_12px_rgba(94,246,255,0.26)]",
  yellow:
    "bg-[#fcee0a] text-[#090508] border-[#fff87a] shadow-[0_0_12px_rgba(252,238,10,0.38)]",
  emerald:
    "bg-emerald-500/20 text-emerald-200 border-emerald-400/80 shadow-[inset_0_-2px_0_#34d399]",
  amber:
    "bg-amber-500/22 text-amber-200 border-amber-400/80 shadow-[inset_0_-2px_0_#fbbf24]",
  fuchsia:
    "bg-fuchsia-500/22 text-fuchsia-200 border-fuchsia-400/80 shadow-[inset_0_-2px_0_#e879f9]",
};

export function SegmentedControl<T extends string>({
  options,
  value,
  onValueChange,
  ariaLabel,
  size = "sm",
  fullWidth = false,
  className,
}: SegmentedControlProps<T>) {
  const isXs = size === "xs";

  return (
    <div
      role="radiogroup"
      aria-label={ariaLabel}
      className={cn(
        "nodrag nopan ms-well inline-flex items-center gap-0.5 rounded-[1px] p-0.5",
        fullWidth ? "flex w-full" : "",
        className,
      )}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        const tone = opt.tone ?? "neutral";
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={active}
            disabled={opt.disabled}
            data-testid={opt.dataTestId}
            title={opt.title}
            onClick={() => {
              if (!opt.disabled && opt.value !== value) {
                playSound("tab");
                onValueChange(opt.value);
              }
            }}
            className={cn(
              "inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-[1px] border font-display font-bold uppercase tracking-[0.09em] transition-all outline-none select-none",
              "focus-visible:ring-1 focus-visible:ring-[#5ef6ff] disabled:cursor-not-allowed disabled:opacity-40",
              fullWidth ? "flex-1 min-w-0" : "",
              isXs ? "px-2 py-1 text-[0.75rem]" : "px-2.5 py-1.5 text-[0.8125rem]",
              active
                ? ACTIVE_TONE_CLASSES[tone]
                : "ms-cp-hover-beam border-transparent text-[#e28489] hover:text-[#5ef6ff]",
            )}
          >
            {opt.icon && <span className="shrink-0">{opt.icon}</span>}
            <span className="truncate">{opt.label}</span>
            {opt.count !== undefined && (
              <span
                className={cn(
                  "shrink-0 rounded-[1px] px-1 py-px font-mono text-[0.625rem] tabular-nums",
                  active && tone === "yellow"
                    ? "bg-black/20 text-[#090508]"
                    : active
                      ? "bg-black/45 text-white"
                      : "bg-[#260e17] text-[#e28489]",
                )}
              >
                {opt.count}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
