import { Switch } from "radix-ui";
import type { ReactNode } from "react";
import { cn } from "../../lib/cn.ts";
import { playSound } from "../../lib/soundFx.ts";

export type StudioSwitchTone = "indigo" | "cyan" | "emerald" | "amber" | "rose" | "yellow";

export interface StudioSwitchProps {
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  label?: ReactNode;
  description?: string;
  tone?: StudioSwitchTone;
  size?: "xs" | "sm";
  labelPosition?: "left" | "right";
  disabled?: boolean;
  id?: string;
  ariaLabel?: string;
  dataTestId?: string;
  title?: string;
  className?: string;
}

const TONE_CHECKED_TRACK: Record<StudioSwitchTone, string> = {
  indigo:
    "data-[state=checked]:border-[#5ef6ff]/90 data-[state=checked]:bg-[#0b232a]",
  cyan:
    "data-[state=checked]:border-[#5ef6ff]/90 data-[state=checked]:bg-[#0b232a]",
  yellow:
    "data-[state=checked]:border-[#fcee0a]/90 data-[state=checked]:bg-[#262208]",
  emerald:
    "data-[state=checked]:border-emerald-400/90 data-[state=checked]:bg-[#0b251c]",
  amber:
    "data-[state=checked]:border-amber-400/90 data-[state=checked]:bg-[#261a08]",
  rose:
    "data-[state=checked]:border-[#ff3b5c]/90 data-[state=checked]:bg-[#2b0b14]",
};

const TONE_CHECKED_THUMB: Record<StudioSwitchTone, string> = {
  indigo: "data-[state=checked]:bg-[#5ef6ff] data-[state=checked]:shadow-[0_0_10px_rgba(94,246,255,0.75)]",
  cyan: "data-[state=checked]:bg-[#5ef6ff] data-[state=checked]:shadow-[0_0_10px_rgba(94,246,255,0.75)]",
  yellow: "data-[state=checked]:bg-[#fcee0a] data-[state=checked]:shadow-[0_0_10px_rgba(252,238,10,0.75)]",
  emerald: "data-[state=checked]:bg-emerald-400 data-[state=checked]:shadow-[0_0_10px_rgba(52,211,153,0.75)]",
  amber: "data-[state=checked]:bg-amber-400 data-[state=checked]:shadow-[0_0_10px_rgba(251,191,36,0.75)]",
  rose: "data-[state=checked]:bg-[#ff3b5c] data-[state=checked]:shadow-[0_0_10px_rgba(255,59,92,0.75)]",
};

const TONE_ON_TEXT: Record<StudioSwitchTone, string> = {
  indigo: "text-[#5ef6ff]",
  cyan: "text-[#5ef6ff]",
  yellow: "text-[#fcee0a]",
  emerald: "text-emerald-300",
  amber: "text-amber-300",
  rose: "text-[#ff6b81]",
};

export function StudioSwitch({
  checked,
  onCheckedChange,
  label,
  description,
  tone = "cyan",
  size = "sm",
  labelPosition = "right",
  disabled = false,
  id,
  ariaLabel,
  dataTestId,
  title,
  className,
}: StudioSwitchProps) {
  const isXs = size === "xs";

  const control = (
    <span className="inline-flex shrink-0 items-center gap-1.5">
      <span
        aria-hidden="true"
        className={cn(
          "w-6 text-right font-mono text-[0.625rem] font-bold uppercase tracking-wider",
          checked ? TONE_ON_TEXT[tone] : "text-[#d96d72]",
        )}
      >
        {checked ? "ON" : "OFF"}
      </span>
      <Switch.Root
        {...(id !== undefined ? { id } : {})}
        {...(ariaLabel !== undefined ? { "aria-label": ariaLabel } : {})}
        {...(dataTestId !== undefined ? { "data-testid": dataTestId } : {})}
        checked={checked}
        disabled={disabled}
        onCheckedChange={(next) => {
          playSound(next ? "toggleOn" : "toggleOff");
          onCheckedChange(next);
        }}
        className={cn(
          "nodrag nopan ms-chamfer-br-sm peer relative inline-flex shrink-0 cursor-pointer items-center rounded-[1px] border border-[#ff4d54]/55 bg-[#1a0910] shadow-[inset_0_1px_4px_rgba(0,0,0,0.9)] transition-all outline-none",
          "hover:border-[#5ef6ff]/85 focus-visible:ring-1 focus-visible:ring-[#5ef6ff] focus-visible:ring-offset-1 focus-visible:ring-offset-[#090508]",
          "disabled:cursor-not-allowed disabled:opacity-45",
          TONE_CHECKED_TRACK[tone],
          isXs ? "h-[1.25rem] w-10" : "h-[1.375rem] w-11",
        )}
      >
        <Switch.Thumb
          className={cn(
            "pointer-events-none block rounded-[1px] bg-[#ff5a60] shadow-[0_0_8px_rgba(255,77,84,0.55)] transition-all duration-150 ease-out",
            TONE_CHECKED_THUMB[tone],
            isXs
              ? "h-[0.875rem] w-[1.125rem] translate-x-[2px] data-[state=checked]:translate-x-[18px]"
              : "h-[1rem] w-[1.25rem] translate-x-[2px] data-[state=checked]:translate-x-[20px]",
          )}
        />
      </Switch.Root>
    </span>
  );

  if (label === undefined) {
    return (
      <span className={cn("inline-flex items-center", className)} title={title}>
        {control}
      </span>
    );
  }

  return (
    <label
      htmlFor={id}
      title={title}
      className={cn(
        "inline-flex select-none items-center gap-2.5 text-[0.8125rem] font-medium text-[#e9d5db] transition-colors",
        disabled ? "cursor-not-allowed opacity-50" : "cursor-pointer hover:text-[#5ef6ff]",
        labelPosition === "left" ? "w-full justify-between" : "",
        className,
      )}
    >
      {labelPosition === "left" && (
        <span className="min-w-0">
          <span className="block leading-tight">{label}</span>
          {description && (
            <span className="mt-0.5 block text-[0.6875rem] font-normal text-[#b58994]">
              {description}
            </span>
          )}
        </span>
      )}
      {control}
      {labelPosition === "right" && (
        <span className="min-w-0">
          <span className="block leading-tight">{label}</span>
          {description && (
            <span className="mt-0.5 block text-[0.6875rem] font-normal text-[#b58994]">
              {description}
            </span>
          )}
        </span>
      )}
    </label>
  );
}
