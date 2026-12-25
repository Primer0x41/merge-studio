import type { LoraNode, ModelNode } from "../api/types.ts";
import { getBasename } from "../utils/formatters.ts";

export type BalanceSegmentTone = "slate" | "indigo" | "cyan" | "amber" | "rose" | "emerald";

export interface BalanceSegment {
  id: string;
  slotLabel: string;
  name: string;
  tone: BalanceSegmentTone;
  rawWeight: number;
  percent: number;
  isNegative: boolean;
  isAnchor?: boolean;
}

export interface MixBalanceSummary {
  mode: "interpolation" | "task_vector" | "lora_fold" | "reference";
  formulaLabel: string;
  segments: BalanceSegment[];
  hasNegative: boolean;
  activeCount: number;
}

const INTERPOLATION_METHODS = new Set<string>([
  "weighted_sum",
  "slerp",
  "nuslerp",
  "crossover",
  "balance_attention",
  "extract_lora",
]);

const REFERENCE_METHODS = new Set<string>(["add_difference", "clamp"]);

function nodeName(node: ModelNode | LoraNode | undefined, fallback: string): string {
  if (!node) return fallback;
  return node.label || getBasename(node.path) || fallback;
}

export function computeMixBalance(params: {
  methodId: string;
  defaultAlpha: number;
  normalize?: boolean;
  baseNode: ModelNode | LoraNode | undefined;
  modelANode: ModelNode | LoraNode | undefined;
  modelBNode: ModelNode | LoraNode | undefined;
  extraNodes: readonly (ModelNode | LoraNode)[];
}): MixBalanceSummary {
  const {
    methodId,
    defaultAlpha,
    normalize = true,
    baseNode,
    modelANode,
    modelBNode,
    extraNodes,
  } = params;

  if (methodId === "lora_merge") {
    const adapters = [modelBNode, ...extraNodes].filter(
      (n): n is LoraNode => n !== undefined && n.type === "lora",
    );
    const totalAbs = adapters.reduce((sum, n) => sum + Math.abs(n.weight), 0);
    const segments: BalanceSegment[] = adapters.map((lora, idx) => {
      const pct = totalAbs > 1e-6 ? (Math.abs(lora.weight) / totalAbs) * 100 : 0;
      return {
        id: lora.id,
        slotLabel: `LoRA ${String(idx + 1)}`,
        name: nodeName(lora, `Adapter ${String(idx + 1)}`),
        tone: lora.weight < 0 ? "rose" : "amber",
        rawWeight: lora.weight,
        percent: pct,
        isNegative: lora.weight < 0,
      };
    });
    return {
      mode: "lora_fold",
      formulaLabel: `Base + ${defaultAlpha.toFixed(2)} × Σ(wᵢ·ΔLoRAᵢ)`,
      segments,
      hasNegative: segments.some((s) => s.isNegative),
      activeCount: (modelANode ? 1 : 0) + adapters.length,
    };
  }

  if (INTERPOLATION_METHODS.has(methodId)) {
    const alpha = Math.max(0, Math.min(1, defaultAlpha));
    const pctA = (1 - alpha) * 100;
    const pctB = alpha * 100;
    const segments: BalanceSegment[] = [
      {
        id: modelANode?.id ?? "slot_a",
        slotLabel: "Model A",
        name: nodeName(modelANode, "Unassigned"),
        tone: "indigo",
        rawWeight: 1 - alpha,
        percent: pctA,
        isNegative: false,
      },
      {
        id: modelBNode?.id ?? "slot_b",
        slotLabel: "Model B",
        name: nodeName(modelBNode, "Unassigned"),
        tone: "cyan",
        rawWeight: alpha,
        percent: pctB,
        isNegative: false,
      },
    ];
    return {
      mode: "interpolation",
      formulaLabel: `${(1 - alpha).toFixed(2)}·A + ${alpha.toFixed(2)}·B`,
      segments,
      hasNegative: false,
      activeCount: (modelANode ? 1 : 0) + (modelBNode ? 1 : 0),
    };
  }

  if (REFERENCE_METHODS.has(methodId)) {
    const alpha = Math.max(0, Math.min(1, defaultAlpha));
    const segments: BalanceSegment[] = [
      {
        id: modelANode?.id ?? "slot_a",
        slotLabel: "Target A",
        name: nodeName(modelANode, "Unassigned"),
        tone: "indigo",
        rawWeight: 1,
        percent: 50,
        isNegative: false,
      },
      {
        id: modelBNode?.id ?? "slot_b",
        slotLabel: methodId === "clamp" ? "Ref 2 (B)" : "Source B",
        name: nodeName(modelBNode, "Unassigned"),
        tone: "cyan",
        rawWeight: alpha,
        percent: 50,
        isNegative: false,
      },
    ];
    return {
      mode: "reference",
      formulaLabel:
        methodId === "clamp"
          ? `Clamp(A ∈ [Base, B]) · α=${alpha.toFixed(2)}`
          : `A + ${alpha.toFixed(2)} × (B − Base)`,
      segments,
      hasNegative: false,
      activeCount: (baseNode ? 1 : 0) + (modelANode ? 1 : 0) + (modelBNode ? 1 : 0),
    };
  }

  const taskCandidates: Array<{ slotLabel: string; node: ModelNode }> = [];
  if (modelANode?.type === "model") {
    taskCandidates.push({ slotLabel: "Model A", node: modelANode });
  }
  if (modelBNode?.type === "model") {
    taskCandidates.push({ slotLabel: "Model B", node: modelBNode });
  }
  extraNodes.forEach((node, idx) => {
    if (node.type === "model") {
      taskCandidates.push({
        slotLabel: `Model ${String.fromCharCode(67 + idx)}`,
        node,
      });
    }
  });

  const totalAbs = taskCandidates.reduce((sum, item) => sum + Math.abs(item.node.weight ?? 1.0), 0);
  const tones: readonly BalanceSegmentTone[] = ["indigo", "cyan", "emerald", "amber"];

  const segments: BalanceSegment[] = taskCandidates.map((item, idx) => {
    const w = item.node.weight ?? 1.0;
    const pct = totalAbs > 1e-6 ? (Math.abs(w) / totalAbs) * 100 : 0;
    const baseTone = tones[idx % tones.length] ?? "cyan";
    return {
      id: item.node.id,
      slotLabel: item.slotLabel,
      name: nodeName(item.node, item.slotLabel),
      tone: w < 0 ? "rose" : baseTone,
      rawWeight: w,
      percent: pct,
      isNegative: w < 0,
    };
  });

  return {
    mode: "task_vector",
    formulaLabel: `Base + λ(${defaultAlpha.toFixed(2)}) × Δ${normalize ? " [Norm]" : " [Sum]"}`,
    segments,
    hasNegative: segments.some((s) => s.isNegative),
    activeCount: (baseNode ? 1 : 0) + taskCandidates.length,
  };
}
