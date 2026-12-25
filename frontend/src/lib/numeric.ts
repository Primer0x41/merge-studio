export function clampNumber(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  if (min > max) return value;
  return Math.max(min, Math.min(max, value));
}

export function stepDecimals(step: number): number {
  if (!Number.isFinite(step) || step <= 0) return 2;
  const text = step.toString().toLowerCase();
  if (text.includes("e-")) {
    const [, expPart] = text.split("e-");
    const parsed = Number.parseInt(expPart ?? "0", 10);
    return Number.isFinite(parsed) ? Math.min(6, Math.max(0, parsed)) : 2;
  }
  const dotIdx = text.indexOf(".");
  return dotIdx === -1 ? 0 : Math.min(6, text.length - dotIdx - 1);
}

export function snapToStep(value: number, step: number, min: number, max: number): number {
  const clamped = clampNumber(value, min, max);
  if (!Number.isFinite(step) || step <= 0) return clamped;
  const origin = Number.isFinite(min) ? min : 0;
  const steps = Math.round((clamped - origin) / step);
  const snapped = origin + steps * step;
  const precision = Math.max(stepDecimals(step), stepDecimals(origin));
  const rounded = Number(snapped.toFixed(precision));
  return clampNumber(Object.is(rounded, -0) ? 0 : rounded, min, max);
}

export function formatNumericValue(value: number, decimals: number): string {
  const safe = Number.isFinite(value) ? value : 0;
  const normalized = Object.is(safe, -0) ? 0 : safe;
  return normalized.toFixed(Math.max(0, Math.min(6, decimals)));
}
