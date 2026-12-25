import type { BlockGroup, BlockMetric } from "../api/types.ts";

export interface CurvePresetDef {
  id:
    | "flat"
    | "ramp_up"
    | "ramp_down"
    | "u_curve"
    | "preserve_early"
    | "style_late";
  label: string;
  description: string;
}

export const CURVE_PRESETS: readonly CurvePresetDef[] = [
  { id: "flat", label: "Flat", description: "Uniform weight across all blocks" },
  { id: "ramp_up", label: "Ramp Up", description: "Low early structure, rising to late style" },
  { id: "ramp_down", label: "Ramp Down", description: "High early structure, tapering late" },
  { id: "u_curve", label: "U-Curve", description: "Favor outer blocks, soften mid blocks" },
  {
    id: "preserve_early",
    label: "Preserve Early",
    description: "Keep early 30% close to base (0.15)",
  },
  { id: "style_late", label: "Style Late", description: "Boost final 35% blocks to 0.85" },
] as const;

function clamp01(value: number): number {
  return Math.round(Math.max(0, Math.min(1, value)) * 100) / 100;
}

export function computeCurveWeights(
  preset: CurvePresetDef["id"],
  blocks: readonly BlockGroup[],
  defaultAlpha = 0.5,
): Record<string, number> {
  const out: Record<string, number> = {};
  const count = blocks.length;
  if (count === 0) {
    return out;
  }

  for (let i = 0; i < count; i += 1) {
    const block = blocks[i];
    if (!block) continue;
    const t = count === 1 ? 0.5 : i / (count - 1);
    let weight = defaultAlpha;

    switch (preset) {
      case "flat":
        weight = defaultAlpha;
        break;
      case "ramp_up":
        weight = 0.1 + 0.8 * t;
        break;
      case "ramp_down":
        weight = 0.9 - 0.8 * t;
        break;
      case "u_curve":
        weight = 0.2 + 0.7 * Math.pow(Math.abs(2 * t - 1), 1.6);
        break;
      case "preserve_early":
        weight = t < 0.3 ? 0.15 : t < 0.5 ? 0.15 + ((t - 0.3) / 0.2) * 0.45 : 0.6;
        break;
      case "style_late":
        weight = t < 0.55 ? 0.25 : 0.25 + ((t - 0.55) / 0.45) * 0.6;
        break;
    }

    out[block.id] = clamp01(weight);
  }
  return out;
}

export function suggestWeightsFromDiagnostics(
  metrics: readonly BlockMetric[],
): Record<string, number> {
  const out: Record<string, number> = {};
  for (const metric of metrics) {
    // Higher cosine agreement supports stronger blending; high sign conflict pulls conservatively toward base.
    const conflictPenalty = Math.max(0, Math.min(1, metric.sign_conflict_ratio)) * 0.55;
    const cosBoost = Math.max(0, Math.min(1, (metric.cosine_mean + 1) / 2)) * 0.35;
    const suggested = 0.42 + cosBoost - conflictPenalty;
    out[metric.block_id] = clamp01(Math.max(0.1, Math.min(0.85, suggested)));
  }
  return out;
}
