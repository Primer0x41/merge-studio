import { useEffect, useRef, useState } from "react";
import { cn } from "../../lib/cn.ts";
import { clampNumber, formatNumericValue, snapToStep, stepDecimals } from "../../lib/numeric.ts";

export type ScrubAccent = "indigo" | "cyan" | "emerald" | "amber" | "fuchsia" | "yellow";

export interface ScrubNumberProps {
  value: number;
  onChange: (next: number) => void;
  min?: number;
  max?: number;
  step?: number;
  fineStep?: number;
  decimals?: number;
  defaultValue?: number;
  prefix?: string;
  suffix?: string;
  accent?: ScrubAccent;
  size?: "xs" | "sm";
  disabled?: boolean;
  id?: string;
  ariaLabel?: string;
  title?: string;
  dataTestId?: string;
  className?: string;
}

const ACCENT_RING: Record<ScrubAccent, string> = {
  indigo:
    "border-[#5ef6ff] ring-1 ring-[#5ef6ff]/40 shadow-[inset_0_1px_5px_rgba(0,0,0,0.85),0_0_12px_rgba(94,246,255,0.3)]",
  cyan:
    "border-[#5ef6ff] ring-1 ring-[#5ef6ff]/45 shadow-[inset_0_1px_5px_rgba(0,0,0,0.85),0_0_12px_rgba(94,246,255,0.34)]",
  yellow:
    "border-[#fcee0a] ring-1 ring-[#fcee0a]/40 shadow-[inset_0_1px_5px_rgba(0,0,0,0.85),0_0_12px_rgba(252,238,10,0.32)]",
  emerald:
    "border-emerald-400 ring-1 ring-emerald-400/40 shadow-[inset_0_1px_5px_rgba(0,0,0,0.85),0_0_12px_rgba(52,211,153,0.3)]",
  amber:
    "border-amber-400 ring-1 ring-amber-400/40 shadow-[inset_0_1px_5px_rgba(0,0,0,0.85),0_0_12px_rgba(251,191,36,0.3)]",
  fuchsia:
    "border-fuchsia-400 ring-1 ring-fuchsia-400/40 shadow-[inset_0_1px_5px_rgba(0,0,0,0.85),0_0_12px_rgba(232,121,249,0.3)]",
};

const ACCENT_TEXT: Record<ScrubAccent, string> = {
  indigo: "text-[#f2f9fc]",
  cyan: "text-[#8dfaff]",
  yellow: "text-[#fcee0a]",
  emerald: "text-emerald-200",
  amber: "text-amber-200",
  fuchsia: "text-fuchsia-200",
};

const ACCENT_BAR: Record<ScrubAccent, string> = {
  indigo: "bg-[#5ef6ff]",
  cyan: "bg-[#5ef6ff]",
  yellow: "bg-[#fcee0a]",
  emerald: "bg-emerald-400",
  amber: "bg-amber-400",
  fuchsia: "bg-fuchsia-400",
};

interface DragState {
  pointerId: number;
  startX: number;
  startValue: number;
  moved: boolean;
}

export function ScrubNumber({
  value,
  onChange,
  min = -Infinity,
  max = Infinity,
  step = 0.01,
  fineStep,
  decimals,
  defaultValue,
  prefix,
  suffix,
  accent = "cyan",
  size = "sm",
  disabled = false,
  id,
  ariaLabel,
  title,
  dataTestId,
  className,
}: ScrubNumberProps) {
  const effectiveDecimals = decimals ?? stepDecimals(step);
  const effectiveFineStep = fineStep ?? (step >= 1 ? 1 : Number((step / 10).toFixed(6)));

  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [dragging, setDragging] = useState(false);

  const inputRef = useRef<HTMLInputElement | null>(null);
  const dragRef = useRef<DragState | null>(null);

  useEffect(() => {
    if (editing && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editing]);

  const enterEditMode = (initialText?: string) => {
    if (disabled) return;
    setDraft(initialText ?? formatNumericValue(value, effectiveDecimals));
    setEditing(true);
  };

  const commitDraft = () => {
    setEditing(false);
    const trimmed = draft.trim();
    if (trimmed === "") return;
    const parsed = Number(trimmed);
    if (!Number.isFinite(parsed)) return;
    const bounded = clampNumber(parsed, min, max);
    const precision = Math.max(effectiveDecimals, stepDecimals(effectiveFineStep));
    const rounded = Number(bounded.toFixed(precision));
    onChange(Object.is(rounded, -0) ? 0 : rounded);
  };

  const cancelDraft = () => {
    setEditing(false);
  };

  const handlePointerDown = (evt: React.PointerEvent<HTMLDivElement>) => {
    if (disabled || editing || evt.button !== 0) return;
    if (evt.altKey && defaultValue !== undefined) {
      evt.preventDefault();
      onChange(clampNumber(defaultValue, min, max));
      return;
    }
    evt.preventDefault();
    evt.currentTarget.setPointerCapture(evt.pointerId);
    dragRef.current = {
      pointerId: evt.pointerId,
      startX: evt.clientX,
      startValue: value,
      moved: false,
    };
  };

  const handlePointerMove = (evt: React.PointerEvent<HTMLDivElement>) => {
    const state = dragRef.current;
    if (!state || state.pointerId !== evt.pointerId) return;
    const dx = evt.clientX - state.startX;
    if (!state.moved && Math.abs(dx) < 3) return;

    if (!state.moved) {
      state.moved = true;
      setDragging(true);
    }

    const activeStep = evt.shiftKey ? effectiveFineStep : step;
    const finiteSpan = Number.isFinite(min) && Number.isFinite(max) ? max - min : null;
    const pxPerStep =
      finiteSpan !== null && finiteSpan > 0
        ? Math.max(2, Math.min(12, 180 / Math.max(1, finiteSpan / activeStep)))
        : 6;
    const deltaSteps = Math.round(dx / pxPerStep);
    const candidate = state.startValue + deltaSteps * activeStep;
    const next = snapToStep(candidate, activeStep, min, max);
    if (next !== value) {
      onChange(next);
    }
  };

  const handlePointerUp = (evt: React.PointerEvent<HTMLDivElement>) => {
    const state = dragRef.current;
    if (!state || state.pointerId !== evt.pointerId) return;
    dragRef.current = null;
    setDragging(false);
    if (evt.currentTarget.hasPointerCapture(evt.pointerId)) {
      evt.currentTarget.releasePointerCapture(evt.pointerId);
    }
    if (!state.moved) {
      enterEditMode();
    }
  };

  const handlePointerCancel = (evt: React.PointerEvent<HTMLDivElement>) => {
    const state = dragRef.current;
    if (!state || state.pointerId !== evt.pointerId) return;
    dragRef.current = null;
    setDragging(false);
  };

  const handleKeyDown = (evt: React.KeyboardEvent<HTMLDivElement>) => {
    if (disabled || editing) return;
    if (evt.key === "Enter" || evt.key === " " || evt.key === "F2") {
      evt.preventDefault();
      enterEditMode();
      return;
    }
    if (evt.key === "ArrowUp" || evt.key === "ArrowRight") {
      evt.preventDefault();
      const mult = evt.altKey ? 10 : 1;
      const activeStep = evt.shiftKey ? effectiveFineStep : step * mult;
      onChange(snapToStep(value + activeStep, activeStep, min, max));
      return;
    }
    if (evt.key === "ArrowDown" || evt.key === "ArrowLeft") {
      evt.preventDefault();
      const mult = evt.altKey ? 10 : 1;
      const activeStep = evt.shiftKey ? effectiveFineStep : step * mult;
      onChange(snapToStep(value - activeStep, activeStep, min, max));
      return;
    }
    if (evt.key === "Home" && Number.isFinite(min)) {
      evt.preventDefault();
      onChange(min);
      return;
    }
    if (evt.key === "End" && Number.isFinite(max)) {
      evt.preventDefault();
      onChange(max);
      return;
    }
    if (/^[0-9.-]$/.test(evt.key) && !evt.ctrlKey && !evt.metaKey && !evt.altKey) {
      evt.preventDefault();
      enterEditMode(evt.key);
    }
  };

  const isNegative = min < 0 && value < 0;
  const formatted = formatNumericValue(value, effectiveDecimals);
  const isXs = size === "xs";
  const helpTitle =
    title ??
    `Drag horizontally to scrub (Shift = fine) · Click to type${
      defaultValue !== undefined
        ? ` · Alt+Click to reset (${formatNumericValue(defaultValue, effectiveDecimals)})`
        : ""
    }`;

  if (editing) {
    return (
      <div
        className={cn(
          "nodrag nopan ms-chamfer-br-sm inline-flex items-center rounded-[1px] border bg-[#260e17]",
          ACCENT_RING[accent],
          isXs ? "h-6 w-[4.25rem] px-1.5" : "h-7 w-[4.85rem] px-2",
          className,
        )}
      >
        {prefix && (
          <span className="mr-0.5 shrink-0 font-mono text-[0.6875rem] text-[#e89ea3]">{prefix}</span>
        )}
        <input
          ref={inputRef}
          id={id}
          type="text"
          inputMode="decimal"
          aria-label={ariaLabel}
          data-testid={dataTestId}
          value={draft}
          onChange={(evt) => {
            setDraft(evt.target.value);
          }}
          onBlur={commitDraft}
          onKeyDown={(evt) => {
            if (evt.key === "Enter") {
              evt.preventDefault();
              commitDraft();
            } else if (evt.key === "Escape") {
              evt.preventDefault();
              cancelDraft();
            }
          }}
          className={cn(
            "w-full min-w-0 bg-transparent text-right font-mono font-bold tabular-nums text-white outline-none",
            isXs ? "text-[0.75rem]" : "text-[0.8125rem]",
          )}
        />
        {suffix && (
          <span className="ml-0.5 shrink-0 font-mono text-[0.6875rem] text-[#e89ea3]">{suffix}</span>
        )}
      </div>
    );
  }

  return (
    <div
      id={id}
      role="spinbutton"
      tabIndex={disabled ? -1 : 0}
      aria-label={ariaLabel}
      aria-valuenow={value}
      {...(Number.isFinite(min) ? { "aria-valuemin": min } : {})}
      {...(Number.isFinite(max) ? { "aria-valuemax": max } : {})}
      aria-disabled={disabled}
      data-testid={dataTestId}
      title={helpTitle}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={handlePointerCancel}
      onKeyDown={handleKeyDown}
      className={cn(
        "nodrag nopan ms-chamfer-br-sm group relative inline-flex select-none items-center justify-center gap-0.5 overflow-hidden rounded-[1px] border border-[#ff4d54]/60 bg-gradient-to-b from-[#2c111b] to-[#1c0a11] font-mono tabular-nums transition-all outline-none",
        disabled
          ? "cursor-not-allowed opacity-45"
          : "cursor-ew-resize hover:border-[#5ef6ff]/90 hover:from-[#331420] hover:to-[#210c14] focus-visible:border-[#5ef6ff] focus-visible:ring-1 focus-visible:ring-[#5ef6ff]/45",
        dragging ? ACCENT_RING[accent] : "",
        isXs ? "h-6 w-[4.25rem] px-1.5 text-[0.75rem]" : "h-7 w-[4.85rem] px-2 text-[0.8125rem]",
        className,
      )}
    >
      {prefix && <span className="shrink-0 text-[0.6875rem] text-[#e89ea3]">{prefix}</span>}
      <span
        className={cn(
          "truncate font-bold tracking-tight",
          isNegative ? "text-[#ff6b81]" : ACCENT_TEXT[accent],
        )}
      >
        {formatted}
      </span>
      {suffix && <span className="shrink-0 text-[0.6875rem] text-[#e89ea3]">{suffix}</span>}
      <span
        aria-hidden="true"
        className={cn(
          "pointer-events-none absolute inset-x-0 bottom-0 h-[1.5px] opacity-40 transition-opacity duration-150 group-hover:opacity-100",
          dragging ? "opacity-100" : "",
          isNegative ? "bg-[#ff3b5c]" : ACCENT_BAR[accent],
        )}
      />
    </div>
  );
}
