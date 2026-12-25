import { PaintBucket, RotateCcw } from "lucide-react";
import { useMemo, useRef, useState } from "react";
import type { BlockGroup } from "../api/types.ts";
import { cn } from "../lib/cn.ts";
import {
  buildSmoothEqPath,
  computeBlockGroupSpans,
  interpolateStrokeIndices,
  pointerXToBlockIndex,
  pointerYToWeight,
  type EqPoint,
} from "../lib/equalizerGeometry.ts";
import { clampNumber, formatNumericValue } from "../lib/numeric.ts";

export interface BlockEqualizerCanvasProps {
  blocks: readonly BlockGroup[];
  blockWeights: Record<string, number>;
  defaultAlpha: number;
  minAlpha: number;
  maxAlpha: number;
  shortLabel: string;
  onCommitBlockWeights: (weights: Record<string, number>) => void;
  onResetAll: () => void;
}

const VIEW_W = 1000;
const VIEW_H = 228;
const PAD_LEFT = 42;
const PAD_RIGHT = 14;
const PAD_TOP = 16;
const PAD_BOTTOM = 30;
const PLOT_W = VIEW_W - PAD_LEFT - PAD_RIGHT;
const PLOT_H = VIEW_H - PAD_TOP - PAD_BOTTOM;

function omitBlockKey(record: Record<string, number>, key: string): Record<string, number> {
  const next: Record<string, number> = {};
  for (const [k, v] of Object.entries(record)) {
    if (k !== key) {
      next[k] = v;
    }
  }
  return next;
}

export function BlockEqualizerCanvas({
  blocks,
  blockWeights,
  defaultAlpha,
  minAlpha,
  maxAlpha,
  shortLabel,
  onCommitBlockWeights,
  onResetAll,
}: BlockEqualizerCanvasProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const paintingRef = useRef<{
    pointerId: number;
    lastIndex: number;
    lastWeight: number;
    draft: Record<string, number>;
  } | null>(null);

  const [paintDraft, setPaintDraft] = useState<Record<string, number> | null>(null);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [isPainting, setIsPainting] = useState(false);

  const activeWeights = paintDraft ?? blockWeights;
  const span = Math.max(0.0001, maxAlpha - minAlpha);
  const customCount = Object.keys(activeWeights).length;

  const groupSpans = useMemo(() => computeBlockGroupSpans(blocks), [blocks]);

  const gridLevels = useMemo(() => {
    return [0, 0.25, 0.5, 0.75, 1].map((frac) => {
      const value = minAlpha + frac * (maxAlpha - minAlpha);
      const y = PAD_TOP + (1 - frac) * PLOT_H;
      return { value, y, major: frac === 0 || frac === 0.5 || frac === 1 };
    });
  }, [minAlpha, maxAlpha]);

  const defaultY =
    PAD_TOP + (1 - clampNumber((defaultAlpha - minAlpha) / span, 0, 1)) * PLOT_H;

  const barMetrics = useMemo(() => {
    const count = blocks.length;
    if (count === 0) return [];
    const slotW = PLOT_W / count;
    const gap = Math.max(1.5, Math.min(5, slotW * 0.22));
    const barW = Math.max(2, slotW - gap);

    return blocks.map((block, idx) => {
      const hasCustom = block.id in activeWeights;
      const weight = clampNumber(activeWeights[block.id] ?? defaultAlpha, minAlpha, maxAlpha);
      const norm = clampNumber((weight - minAlpha) / span, 0, 1);
      const cx = PAD_LEFT + (idx + 0.5) * slotW;
      const x = cx - barW / 2;
      const topY = PAD_TOP + (1 - norm) * PLOT_H;
      const height = Math.max(2, PAD_TOP + PLOT_H - topY);
      return {
        block,
        idx,
        weight,
        hasCustom,
        x,
        cx,
        barW,
        topY,
        height,
      };
    });
  }, [blocks, activeWeights, defaultAlpha, minAlpha, maxAlpha, span]);

  const curvePath = useMemo(() => {
    const pts: EqPoint[] = barMetrics.map((m) => ({ x: m.cx, y: m.topY }));
    return buildSmoothEqPath(pts, PAD_TOP, PAD_TOP + PLOT_H);
  }, [barMetrics]);

  const areaPath = useMemo(() => {
    const first = barMetrics[0];
    const last = barMetrics[barMetrics.length - 1];
    if (!curvePath || !first || !last) return "";
    const bottomY = (PAD_TOP + PLOT_H).toFixed(2);
    return `${curvePath} L ${last.cx.toFixed(2)} ${bottomY} L ${first.cx.toFixed(2)} ${bottomY} Z`;
  }, [curvePath, barMetrics]);

  const getLocalCoords = (clientX: number, clientY: number): { x: number; y: number } | null => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = ((clientX - rect.left) / rect.width) * VIEW_W;
    const y = ((clientY - rect.top) / rect.height) * VIEW_H;
    return { x, y };
  };

  const handlePointerDown = (evt: React.PointerEvent<SVGSVGElement>) => {
    if (blocks.length === 0) return;
    if (evt.button !== 0 && evt.button !== 2) return;
    const coords = getLocalCoords(evt.clientX, evt.clientY);
    if (!coords) return;

    const idx = pointerXToBlockIndex(coords.x, PAD_LEFT, PAD_LEFT + PLOT_W, blocks.length);
    const targetBlock = blocks[idx];
    if (!targetBlock) return;
    setHoveredIdx(idx);

    if (evt.altKey || evt.button === 2) {
      evt.preventDefault();
      if (targetBlock.id in blockWeights) {
        onCommitBlockWeights(omitBlockKey(blockWeights, targetBlock.id));
      }
      return;
    }

    evt.preventDefault();
    evt.currentTarget.setPointerCapture(evt.pointerId);

    const step = evt.shiftKey ? 0.05 : 0.01;
    const weight = pointerYToWeight(
      coords.y,
      PAD_TOP,
      PAD_TOP + PLOT_H,
      minAlpha,
      maxAlpha,
      step,
    );

    const nextDraft: Record<string, number> = {
      ...blockWeights,
      [targetBlock.id]: weight,
    };
    paintingRef.current = {
      pointerId: evt.pointerId,
      lastIndex: idx,
      lastWeight: weight,
      draft: nextDraft,
    };
    setPaintDraft(nextDraft);
    setIsPainting(true);
  };

  const handlePointerMove = (evt: React.PointerEvent<SVGSVGElement>) => {
    if (blocks.length === 0) return;
    const coords = getLocalCoords(evt.clientX, evt.clientY);
    if (!coords) return;

    const idx = pointerXToBlockIndex(coords.x, PAD_LEFT, PAD_LEFT + PLOT_W, blocks.length);
    setHoveredIdx(idx);

    const state = paintingRef.current;
    if (!state || state.pointerId !== evt.pointerId) return;

    const step = evt.shiftKey ? 0.05 : 0.01;
    const weight = pointerYToWeight(
      coords.y,
      PAD_TOP,
      PAD_TOP + PLOT_H,
      minAlpha,
      maxAlpha,
      step,
    );

    const stroke = interpolateStrokeIndices(
      state.lastIndex,
      state.lastWeight,
      idx,
      weight,
      minAlpha,
      maxAlpha,
      step,
    );
    const nextDraft: Record<string, number> = { ...state.draft };
    for (const pt of stroke) {
      const blk = blocks[pt.index];
      if (blk) {
        nextDraft[blk.id] = pt.weight;
      }
    }
    state.lastIndex = idx;
    state.lastWeight = weight;
    state.draft = nextDraft;
    setPaintDraft(nextDraft);
  };

  const finishStroke = (evt: React.PointerEvent<SVGSVGElement>) => {
    const state = paintingRef.current;
    if (!state || state.pointerId !== evt.pointerId) return;
    paintingRef.current = null;
    setIsPainting(false);
    if (evt.currentTarget.hasPointerCapture(evt.pointerId)) {
      evt.currentTarget.releasePointerCapture(evt.pointerId);
    }
    const finalDraft = state.draft;
    setPaintDraft(null);
    onCommitBlockWeights(finalDraft);
  };

  const activeMetric = hoveredIdx !== null ? barMetrics[hoveredIdx] : undefined;

  if (blocks.length === 0) {
    return (
      <div className="ms-oled flex h-40 items-center justify-center rounded-[1px] font-mono text-[0.8125rem] text-[#9d6f7b]">
        Select an architecture to inspect per-block equalizer curves.
      </div>
    );
  }

  return (
    <div data-testid="block-eq-canvas" className="ms-oled overflow-hidden rounded-[1px]">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#ff4d54]/28 bg-[#12060b] px-3 py-1.5">
        <div className="flex min-w-0 items-center gap-2 text-[0.75rem]">
          {activeMetric ? (
            <>
              <span className="rounded-[1px] border border-[#fcee0a]/75 bg-[#fcee0a]/14 px-1.5 py-0.5 font-mono text-[0.6875rem] font-bold text-[#fcee0a]">
                {activeMetric.block.id}
              </span>
              <span className="truncate font-display text-[0.8125rem] font-bold uppercase tracking-wide text-[#eef4f8]">
                {activeMetric.block.label}
              </span>
              <span className="rounded-[1px] border border-[#ff4d54]/35 bg-[#1b0a12] px-1.5 py-0.5 font-mono text-[0.625rem] uppercase text-[#e28489]">
                {activeMetric.block.group}
              </span>
              <span className="font-mono font-bold tabular-nums text-[#5ef6ff]">
                {shortLabel} = {formatNumericValue(activeMetric.weight, 2)}
              </span>
              <span
                className={cn(
                  "rounded-[1px] border px-1.5 py-0.5 font-mono text-[0.625rem] font-semibold uppercase",
                  activeMetric.hasCustom
                    ? "border-[#5ef6ff]/50 bg-[#5ef6ff]/14 text-[#5ef6ff]"
                    : "border-[#ff4d54]/35 bg-[#1b0a12] text-[#d69ba4]",
                )}
              >
                {activeMetric.hasCustom ? "Custom" : "Global"}
              </span>
            </>
          ) : (
            <span className="inline-flex items-center gap-1.5 font-mono text-[0.6875rem] text-[#d69ba4]">
              <PaintBucket className="h-3.5 w-3.5 text-[#5ef6ff]" />
              <span>
                DRAG TO PAINT CURVE //{" "}
                <span className="text-[#fcee0a]">SHIFT</span> 0.05 GRID //{" "}
                <span className="text-[#5ef6ff]">ALT+CLICK</span> RESET BAR
              </span>
            </span>
          )}
        </div>

        <div className="flex shrink-0 items-center gap-2">
          {customCount > 0 && (
            <button
              type="button"
              data-testid="eq-reset-curve-button"
              onClick={onResetAll}
              className="inline-flex cursor-pointer items-center gap-1 rounded-[1px] border border-[#ff4d54]/50 bg-[#1a0910] px-2 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-[#eccfd5] transition-colors hover:border-[#fcee0a]/80 hover:text-[#fcee0a]"
            >
              <RotateCcw className="h-3 w-3" />
              Flatten ({String(customCount)})
            </button>
          )}
        </div>
      </div>

      <div className="relative w-full select-none bg-[#0a0407] px-1 py-1">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${String(VIEW_W)} ${String(VIEW_H)}`}
          preserveAspectRatio="none"
          aria-label="Interactive graphic block equalizer"
          onContextMenu={(evt) => {
            evt.preventDefault();
          }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={finishStroke}
          onPointerCancel={finishStroke}
          onPointerLeave={() => {
            if (!isPainting) {
              setHoveredIdx(null);
            }
          }}
          className={cn(
            "block h-[14.5rem] w-full touch-none",
            isPainting ? "cursor-crosshair" : "cursor-pointer",
          )}
        >
          <defs>
            <linearGradient id="msEqAreaGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#5ef6ff" stopOpacity="0.24" />
              <stop offset="100%" stopColor="#5ef6ff" stopOpacity="0.01" />
            </linearGradient>
            <linearGradient id="msEqBarCustom" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#5ef6ff" stopOpacity="0.92" />
              <stop offset="100%" stopColor="#1b8b9c" stopOpacity="0.26" />
            </linearGradient>
            <linearGradient id="msEqBarDefault" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#ff4d54" stopOpacity="0.55" />
              <stop offset="100%" stopColor="#5e1622" stopOpacity="0.18" />
            </linearGradient>
            <linearGradient id="msEqBarHover" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#fcee0a" stopOpacity="0.96" />
              <stop offset="100%" stopColor="#b8ac00" stopOpacity="0.34" />
            </linearGradient>
          </defs>

          {groupSpans.map((g, gIdx) => {
            const slotW = PLOT_W / blocks.length;
            const x1 = PAD_LEFT + g.startIndex * slotW;
            const width = (g.endIndex - g.startIndex + 1) * slotW;
            const centerX = x1 + width / 2;
            return (
              <g key={`${g.group}-${String(g.startIndex)}`}>
                {gIdx % 2 === 1 && (
                  <rect
                    x={x1}
                    y={PAD_TOP}
                    width={width}
                    height={PLOT_H}
                    fill="rgba(255,77,84,0.03)"
                  />
                )}
                {gIdx > 0 && (
                  <line
                    x1={x1}
                    y1={PAD_TOP}
                    x2={x1}
                    y2={PAD_TOP + PLOT_H}
                    stroke="rgba(255,77,84,0.22)"
                    strokeDasharray="3 3"
                    strokeWidth={1}
                  />
                )}
                <text
                  x={centerX}
                  y={VIEW_H - 9}
                  textAnchor="middle"
                  fill="rgba(232,158,163,0.85)"
                  fontSize="10"
                  fontFamily="var(--font-mono)"
                  fontWeight="600"
                >
                  {g.group.toUpperCase()}
                </text>
              </g>
            );
          })}

          {gridLevels.map((lvl) => (
            <g key={lvl.value.toFixed(3)}>
              <line
                x1={PAD_LEFT}
                y1={lvl.y}
                x2={PAD_LEFT + PLOT_W}
                y2={lvl.y}
                stroke={lvl.major ? "rgba(255,77,84,0.25)" : "rgba(255,77,84,0.1)"}
                strokeWidth={1}
              />
              <text
                x={PAD_LEFT - 7}
                y={lvl.y + 3.5}
                textAnchor="end"
                fill={lvl.major ? "rgba(240,214,220,0.88)" : "rgba(214,155,164,0.5)"}
                fontSize="10"
                fontFamily="var(--font-mono)"
              >
                {lvl.value.toFixed(maxAlpha >= 2 ? 1 : 2)}
              </text>
            </g>
          ))}

          <line
            x1={PAD_LEFT}
            y1={defaultY}
            x2={PAD_LEFT + PLOT_W}
            y2={defaultY}
            stroke="rgba(252,238,10,0.55)"
            strokeDasharray="5 4"
            strokeWidth={1.25}
          />

          {areaPath && <path d={areaPath} fill="url(#msEqAreaGrad)" />}

          {barMetrics.map((m) => {
            const isHovered = hoveredIdx === m.idx;
            const fill = isHovered
              ? "url(#msEqBarHover)"
              : m.hasCustom
                ? "url(#msEqBarCustom)"
                : "url(#msEqBarDefault)";
            return (
              <g key={m.block.id} data-testid={`eq-bar-${m.block.id}`}>
                <rect
                  x={m.x}
                  y={m.topY}
                  width={m.barW}
                  height={m.height}
                  rx={0}
                  fill={fill}
                />
                <rect
                  x={m.x}
                  y={m.topY}
                  width={m.barW}
                  height={2.2}
                  rx={0}
                  fill={isHovered ? "#fcee0a" : m.hasCustom ? "#5ef6ff" : "#ff6b70"}
                />
              </g>
            );
          })}

          {curvePath && (
            <path
              d={curvePath}
              fill="none"
              stroke="#5ef6ff"
              strokeWidth={2}
              strokeLinecap="square"
              strokeLinejoin="miter"
            />
          )}

          {activeMetric && (
            <g className="pointer-events-none">
              <line
                x1={activeMetric.cx}
                y1={PAD_TOP}
                x2={activeMetric.cx}
                y2={PAD_TOP + PLOT_H}
                stroke="rgba(252,238,10,0.72)"
                strokeWidth={1}
              />
              <rect
                x={activeMetric.cx - 4}
                y={activeMetric.topY - 4}
                width={8}
                height={8}
                fill="#090508"
                stroke="#fcee0a"
                strokeWidth={2}
              />
            </g>
          )}
        </svg>
      </div>
    </div>
  );
}
