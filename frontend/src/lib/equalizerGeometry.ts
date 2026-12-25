import type { BlockGroup } from "../api/types.ts";
import type { CurvePresetDef } from "../utils/curves.ts";
import { clampNumber, snapToStep } from "./numeric.ts";

export interface EqPoint {
  x: number;
  y: number;
}

export interface EqGroupSpan {
  group: string;
  startIndex: number;
  endIndex: number;
}

export function pointerYToWeight(
  localY: number,
  plotTop: number,
  plotBottom: number,
  minAlpha: number,
  maxAlpha: number,
  step = 0.01,
): number {
  const plotHeight = Math.max(1, plotBottom - plotTop);
  const norm = clampNumber(1 - (localY - plotTop) / plotHeight, 0, 1);
  const raw = minAlpha + norm * (maxAlpha - minAlpha);
  return snapToStep(raw, step, minAlpha, maxAlpha);
}

export function pointerXToBlockIndex(
  localX: number,
  plotLeft: number,
  plotRight: number,
  blockCount: number,
): number {
  if (blockCount <= 1) return 0;
  const plotWidth = Math.max(1, plotRight - plotLeft);
  const rel = clampNumber((localX - plotLeft) / plotWidth, 0, 0.999999);
  return Math.min(blockCount - 1, Math.max(0, Math.floor(rel * blockCount)));
}

export function interpolateStrokeIndices(
  fromIndex: number,
  fromWeight: number,
  toIndex: number,
  toWeight: number,
  minAlpha: number,
  maxAlpha: number,
  step = 0.01,
): Array<{ index: number; weight: number }> {
  if (fromIndex === toIndex) {
    return [{ index: toIndex, weight: snapToStep(toWeight, step, minAlpha, maxAlpha) }];
  }
  const dist = Math.abs(toIndex - fromIndex);
  const dir = toIndex > fromIndex ? 1 : -1;
  const out: Array<{ index: number; weight: number }> = [];
  for (let i = 1; i <= dist; i += 1) {
    const t = i / dist;
    const interp = fromWeight + (toWeight - fromWeight) * t;
    out.push({
      index: fromIndex + i * dir,
      weight: snapToStep(interp, step, minAlpha, maxAlpha),
    });
  }
  return out;
}

export function buildSmoothEqPath(
  points: readonly EqPoint[],
  clampTopY: number,
  clampBottomY: number,
): string {
  const n = points.length;
  if (n === 0) return "";
  const first = points[0];
  if (!first) return "";
  if (n === 1) return `M ${first.x.toFixed(2)} ${first.y.toFixed(2)}`;

  const parts: string[] = [`M ${first.x.toFixed(2)} ${first.y.toFixed(2)}`];
  for (let i = 0; i < n - 1; i += 1) {
    const p0 = points[Math.max(0, i - 1)] ?? first;
    const p1 = points[i] ?? first;
    const p2 = points[i + 1] ?? p1;
    const p3 = points[Math.min(n - 1, i + 2)] ?? p2;

    const cp1x = p1.x + (p2.x - p0.x) / 6;
    const cp1y = clampNumber(p1.y + (p2.y - p0.y) / 6, clampTopY, clampBottomY);
    const cp2x = p2.x - (p3.x - p1.x) / 6;
    const cp2y = clampNumber(p2.y - (p3.y - p1.y) / 6, clampTopY, clampBottomY);

    parts.push(
      `C ${cp1x.toFixed(2)} ${cp1y.toFixed(2)}, ${cp2x.toFixed(2)} ${cp2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`,
    );
  }
  return parts.join(" ");
}

export function computeBlockGroupSpans(blocks: readonly BlockGroup[]): EqGroupSpan[] {
  const spans: EqGroupSpan[] = [];
  for (let i = 0; i < blocks.length; i += 1) {
    const block = blocks[i];
    if (!block) continue;
    const last = spans[spans.length - 1];
    if (last && last.group === block.group) {
      last.endIndex = i;
    } else {
      spans.push({ group: block.group, startIndex: i, endIndex: i });
    }
  }
  return spans;
}

export function getPresetPreviewPolyline(presetId: CurvePresetDef["id"]): string {
  const samples = [0, 1, 2, 3, 4, 5, 6].map((idx) => {
    const t = idx / 6;
    let v = 0.5;
    switch (presetId) {
      case "flat":
        v = 0.5;
        break;
      case "ramp_up":
        v = 0.12 + 0.78 * t;
        break;
      case "ramp_down":
        v = 0.9 - 0.78 * t;
        break;
      case "u_curve":
        v = 0.18 + 0.72 * Math.pow(Math.abs(2 * t - 1), 1.6);
        break;
      case "preserve_early":
        v = t < 0.3 ? 0.15 : t < 0.5 ? 0.15 + ((t - 0.3) / 0.2) * 0.45 : 0.65;
        break;
      case "style_late":
        v = t < 0.55 ? 0.24 : 0.24 + ((t - 0.55) / 0.45) * 0.66;
        break;
    }
    const x = 1 + t * 16;
    const y = 11 - v * 10;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  return samples.join(" ");
}
