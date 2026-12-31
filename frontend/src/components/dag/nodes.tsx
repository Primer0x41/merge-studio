import {
  Handle,
  type Node,
  type NodeProps,
  Position,
  useUpdateNodeInternals,
} from "@xyflow/react";
import { X } from "lucide-react";
import { memo, useEffect } from "react";
import type { MethodSpec } from "../../api/types.ts";
import { getMethodAlphaConfig } from "../../store/recipeStore.ts";
import { getBasename, getParentDir } from "../../utils/formatters.ts";
import { PrecisionSlider } from "../PrecisionSlider.tsx";
import { StudioSelect, StudioTooltip } from "../ui/index.ts";

export interface ModelNodeData extends Record<string, unknown> {
  nodeId: string;
  roleLabel: string;
  roleAccent: "slate" | "indigo" | "cyan" | "emerald";
  isBaseOnly: boolean;
  showWeight: boolean;
  showDensity: boolean;
  path: string;
  label: string;
  archLabel: string | null;
  dtype: string | null;
  weight: number;
  density: number | null;
  onRemove: (nodeId: string) => void;
}

export interface LoraNodeData extends Record<string, unknown> {
  nodeId: string;
  path: string;
  label: string;
  adapterFormat: string;
  archLabel: string | null;
  crossDepthTag: string | null;
  depthStrategy: "exact" | "interpolate";
  dtype: string | null;
  weight: number;
  onWeightChange: (nodeId: string, weight: number) => void;
  onRemove: (nodeId: string) => void;
}

export interface MergeInputBadge {
  id: string;
  role: string;
  label: string;
  kind: "model" | "lora" | "merge";
}

export interface MergeNodeData extends Record<string, unknown> {
  nodeId: string;
  method: string;
  defaultAlpha: number;
  inputCount: number;
  inputBadges: MergeInputBadge[];
  canAddMoreInputs: boolean;
  isOutput: boolean;
  blockOverrideCount: number;
  methods: readonly MethodSpec[];
  onMethodChange: (nodeId: string, methodId: string, spec: MethodSpec | undefined) => void;
  onAlphaChange: (nodeId: string, alpha: number) => void;
  onSetOutput: (nodeId: string) => void;
  onRemove: (nodeId: string) => void;
}

export type StudioModelFlowNode = Node<ModelNodeData, "modelNode">;
export type StudioLoraFlowNode = Node<LoraNodeData, "loraNode">;
export type StudioMergeFlowNode = Node<MergeNodeData, "mergeNode">;
export type StudioFlowNode = StudioModelFlowNode | StudioLoraFlowNode | StudioMergeFlowNode;

const ROLE_STYLES: Record<
  ModelNodeData["roleAccent"],
  {
    topBar: string;
    badge: string;
    border: string;
    selectedBorder: string;
    handleBg: string;
  }
> = {
  slate: {
    topBar: "from-[#c48d96]/80 via-[#c48d96]/35 to-transparent",
    badge: "border-[#c48d96]/55 bg-[#2b141d] text-[#eccfd5]",
    border: "border-[#ff4d54]/35 hover:border-[#eccfd5]/75",
    selectedBorder: "border-[#eccfd5] ring-1 ring-[#eccfd5]/45",
    handleBg: "!bg-[#eccfd5]",
  },
  indigo: {
    topBar: "from-[#ff4d54] via-[#ff4d54]/45 to-transparent",
    badge: "border-[#ff4d54]/75 bg-[#ff4d54]/14 text-[#ff8388]",
    border: "border-[#ff4d54]/45 hover:border-[#ff4d54]/90",
    selectedBorder: "border-[#ff4d54] ring-1 ring-[#ff4d54]/50",
    handleBg: "!bg-[#ff4d54]",
  },
  cyan: {
    topBar: "from-[#5ef6ff] via-[#5ef6ff]/45 to-transparent",
    badge: "border-[#5ef6ff]/75 bg-[#5ef6ff]/12 text-[#5ef6ff]",
    border: "border-[#5ef6ff]/40 hover:border-[#5ef6ff]/90",
    selectedBorder: "border-[#5ef6ff] ring-1 ring-[#5ef6ff]/50",
    handleBg: "!bg-[#5ef6ff]",
  },
  emerald: {
    topBar: "from-emerald-400 via-emerald-400/45 to-transparent",
    badge: "border-emerald-400/70 bg-emerald-500/16 text-emerald-200",
    border: "border-emerald-400/40 hover:border-emerald-400/85",
    selectedBorder: "border-emerald-400 ring-1 ring-emerald-400/45",
    handleBg: "!bg-emerald-400",
  },
};

function ModelDagNodeComponent({ data, selected }: NodeProps<StudioModelFlowNode>) {
  const filename = data.label || getBasename(data.path);
  const style = ROLE_STYLES[data.roleAccent];

  return (
    <div
      data-testid={`dag-node-${data.nodeId}`}
      title={`${data.path}\nFolder: ${getParentDir(data.path)}`}
      className={`ms-panel-sharp relative w-[17.5rem] p-3 transition-colors ${
        selected ? style.selectedBorder : style.border
      }`}
    >
      <div
        className={`pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r ${style.topBar}`}
        aria-hidden="true"
      />
      <div className="flex items-center justify-between gap-2">
        <span
          className={`rounded-[1px] border px-2 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] ${style.badge}`}
        >
          {data.roleLabel}
        </span>
        <button
          type="button"
          className="nodrag cursor-pointer rounded-[1px] px-1.5 py-0.5 text-[0.8125rem] text-[#d67a80] transition-colors hover:bg-[#ff3b5c]/22 hover:text-white"
          aria-label={`Remove ${filename}`}
          onClick={() => {
            data.onRemove(data.nodeId);
          }}
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      <StudioTooltip content={data.path} side="top">
        <div className="mt-2 truncate text-[0.875rem] font-semibold text-white">
          {filename}
        </div>
      </StudioTooltip>

      <div className="mt-2 flex items-center justify-between gap-2 border-t border-[#ff4d54]/25 pt-2">
        <div className="flex min-w-0 items-center gap-1">
          {data.archLabel && (
            <span className="truncate rounded-[1px] border border-[#5ef6ff]/45 bg-[#5ef6ff]/10 px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-[#5ef6ff]">
              {data.archLabel}
            </span>
          )}
          {data.dtype && (
            <span className="ms-oled shrink-0 rounded-[1px] px-1.5 py-0.5 font-mono text-[0.6875rem] text-[#f3f7fa]">
              {data.dtype}
            </span>
          )}
        </div>

        {!data.isBaseOnly && (data.showWeight || data.showDensity) && (
          <div className="flex shrink-0 items-center gap-1 font-mono text-[0.6875rem] font-semibold tabular-nums">
            {data.showWeight && (
              <span className="rounded-[1px] border border-[#fcee0a]/60 bg-[#fcee0a]/12 px-1.5 py-0.5 text-[#fcee0a]">
                w:{data.weight.toFixed(2)}
              </span>
            )}
            {data.showDensity && (
              <span className="rounded-[1px] border border-[#5ef6ff]/55 bg-[#5ef6ff]/12 px-1.5 py-0.5 text-[#5ef6ff]">
                d:{data.density !== null ? data.density.toFixed(2) : "def"}
              </span>
            )}
          </div>
        )}
      </div>

      <Handle
        type="source"
        position={Position.Right}
        className={`!h-3 !w-3 !rounded-[1px] !border-2 !border-[#090508] ${style.handleBg}`}
      />
    </div>
  );
}

function LoraDagNodeComponent({ data, selected }: NodeProps<StudioLoraFlowNode>) {
  const filename = data.label || getBasename(data.path);
  return (
    <div
      data-testid={`dag-node-${data.nodeId}`}
      title={`${data.path}\nFolder: ${getParentDir(data.path)}`}
      className={`ms-panel-sharp relative w-[17.5rem] p-3 transition-colors ${
        selected
          ? "border-amber-400 ring-1 ring-amber-400/50"
          : "border-amber-400/45 hover:border-amber-400/85"
      }`}
    >
      <div
        className="pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r from-amber-400 via-amber-400/45 to-transparent"
        aria-hidden="true"
      />
      <div className="flex items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1">
          <span className="rounded-[1px] border border-amber-400/65 bg-amber-500/18 px-2 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] text-amber-200">
            {data.adapterFormat}
          </span>
          {data.crossDepthTag ? (
            <>
              <span className="rounded-[1px] border border-[#5ef6ff]/65 bg-[#5ef6ff]/14 px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold text-[#5ef6ff]">
                {data.crossDepthTag}
              </span>
              <span className="ms-oled rounded-[1px] px-1.5 py-0.5 font-mono text-[0.625rem] uppercase text-[#e6cbd2]">
                {data.depthStrategy === "interpolate" ? "interp" : "exact"}
              </span>
            </>
          ) : (
            data.archLabel && (
              <span className="ms-oled rounded-[1px] px-1.5 py-0.5 font-mono text-[0.6875rem] uppercase text-[#e6cbd2]">
                {data.archLabel}
              </span>
            )
          )}
        </div>
        <button
          type="button"
          className="nodrag cursor-pointer rounded-[1px] px-1.5 py-0.5 text-[0.8125rem] text-[#d67a80] transition-colors hover:bg-[#ff3b5c]/22 hover:text-white"
          aria-label={`Remove ${filename}`}
          onClick={() => {
            data.onRemove(data.nodeId);
          }}
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>

      <StudioTooltip content={data.path} side="top">
        <div className="mt-2 truncate text-[0.875rem] font-semibold text-white">
          {filename}
        </div>
      </StudioTooltip>

      <div className="nodrag mt-2.5 border-t border-[#ff4d54]/25 pt-2">
        <PrecisionSlider
          compact
          min={-2}
          max={2}
          step={0.05}
          value={data.weight}
          defaultValue={1.0}
          accent="amber"
          onChange={(next) => {
            data.onWeightChange(data.nodeId, next);
          }}
        />
      </div>

      <Handle
        type="source"
        position={Position.Right}
        className="!h-3 !w-3 !rounded-[1px] !border-2 !border-[#090508] !bg-amber-400"
      />
    </div>
  );
}

function MergeDagNodeComponent({ data, selected }: NodeProps<StudioMergeFlowNode>) {
  const updateNodeInternals = useUpdateNodeInternals();
  const handleSignature = `${String(data.inputBadges.length)}-${String(data.canAddMoreInputs)}-${String(data.isOutput)}`;

  useEffect(() => {
    updateNodeInternals(data.nodeId);
  }, [data.nodeId, handleSignature, updateNodeInternals]);

  return (
    <div
      data-testid={`dag-node-${data.nodeId}`}
      className={`ms-panel-sharp relative w-[20.5rem] p-3 transition-colors ${
        selected
          ? "border-[#fcee0a] ring-1 ring-[#fcee0a]/50"
          : data.isOutput
            ? "border-emerald-400/75"
            : "border-[#ff4d54]/45 hover:border-[#5ef6ff]/80"
      }`}
    >
      <div
        className={`pointer-events-none absolute inset-x-0 top-0 h-[2px] bg-gradient-to-r ${
          data.isOutput
            ? "from-emerald-400 via-[#5ef6ff]/65 to-transparent"
            : "from-[#fcee0a] via-[#5ef6ff]/65 to-transparent"
        }`}
        aria-hidden="true"
      />

      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <span
            className={`rounded-[1px] border px-2 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] ${
              data.isOutput
                ? "border-emerald-400/65 bg-emerald-500/18 text-emerald-200"
                : "border-[#fcee0a]/65 bg-[#fcee0a]/12 text-[#fcee0a]"
            }`}
          >
            {data.isOutput ? "Output Merge" : "Merge"}
          </span>
          <span className="font-mono text-[0.75rem] tabular-nums text-[#e6cbd2]">
            {data.inputCount} IN
          </span>
        </div>
        <div className="flex items-center gap-1">
          {!data.isOutput && (
            <button
              type="button"
              className="nodrag cursor-pointer rounded-[1px] border border-emerald-400/60 bg-emerald-500/16 px-1.5 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-wider text-emerald-200 transition-colors hover:bg-emerald-500/30"
              onClick={() => {
                data.onSetOutput(data.nodeId);
              }}
              title="Set this merge node as final output"
            >
              Set Output
            </button>
          )}
          {!data.isOutput && (
            <button
              type="button"
              className="nodrag cursor-pointer rounded-[1px] px-1.5 py-0.5 text-[0.8125rem] text-[#d67a80] transition-colors hover:bg-[#ff3b5c]/22 hover:text-white"
              aria-label="Remove merge node"
              onClick={() => {
                data.onRemove(data.nodeId);
              }}
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      <div className="nodrag nopan mt-2.5">
        <StudioSelect
          ariaLabel="Node merge algorithm"
          size="sm"
          value={data.method}
          onValueChange={(nextId) => {
            const spec = data.methods.find((item) => item.id === nextId);
            data.onMethodChange(data.nodeId, nextId, spec);
          }}
          options={
            data.methods.length === 0
              ? [{ value: data.method, label: data.method }]
              : data.methods.map((method) => ({ value: method.id, label: method.name }))
          }
          triggerClassName="w-full font-display font-bold"
        />
      </div>

      {(() => {
        const alphaCfg = getMethodAlphaConfig(data.method);
        return (
          <div className="nodrag mt-2.5 flex items-center gap-2">
            <span
              className="font-mono text-[0.75rem] font-bold text-[#ff8388]"
              title={alphaCfg.label}
            >
              {alphaCfg.shortLabel}
            </span>
            <div className="min-w-0 flex-1">
              <PrecisionSlider
                compact
                hideValue
                min={alphaCfg.min}
                max={alphaCfg.max}
                step={0.01}
                value={data.defaultAlpha}
                defaultValue={alphaCfg.defaultValue}
                accent="cyan"
                onChange={(next) => {
                  data.onAlphaChange(data.nodeId, next);
                }}
              />
            </div>
            <span
              data-testid={`dag-alpha-${data.nodeId}`}
              className="w-10 text-right font-mono text-[0.75rem] font-bold tabular-nums text-[#8dfaff]"
            >
              {data.defaultAlpha.toFixed(2)}
            </span>
          </div>
        );
      })()}

      <div className="mt-3 space-y-1.5 border-t border-[#ff4d54]/25 pt-2.5">
        {data.inputBadges.map((inp, idx) => {
          const dotColor =
            inp.kind === "lora"
              ? "!bg-amber-400"
              : inp.kind === "merge"
                ? "!bg-emerald-400"
                : inp.role === "Base"
                  ? "!bg-[#eccfd5]"
                  : "!bg-[#5ef6ff]";
          const roleColor =
            inp.kind === "lora"
              ? "text-amber-300"
              : inp.kind === "merge"
                ? "text-emerald-300"
                : inp.role === "Base"
                  ? "text-[#eccfd5]"
                  : "text-[#5ef6ff]";
          return (
            <div
              key={`${inp.id}-${String(idx)}`}
              className="ms-well relative flex items-center gap-2 rounded-[1px] py-1.5 pl-3 pr-2.5 text-[0.75rem]"
            >
              <Handle
                type="target"
                id={`in-${String(idx)}`}
                position={Position.Left}
                style={{ left: -14 }}
                className={`!h-2.5 !w-2.5 !rounded-[1px] !border-2 !border-[#090508] ${dotColor}`}
              />
              <span className={`w-12 shrink-0 font-mono text-[0.6875rem] font-bold uppercase ${roleColor}`}>
                {inp.role}
              </span>
              <span className="truncate font-medium text-[#eef4f8]" title={inp.label}>
                {inp.label}
              </span>
            </div>
          );
        })}

        {data.canAddMoreInputs && (
          <div className="relative flex items-center gap-2 rounded-[1px] border border-dashed border-[#ff4d54]/35 bg-[#090407]/85 py-1.5 pl-3 pr-2.5 text-[0.75rem] text-[#b58994]">
            <Handle
              type="target"
              id="in-add"
              position={Position.Left}
              style={{ left: -14 }}
              className="!h-2.5 !w-2.5 !rounded-[1px] !border-2 !border-[#090508] !bg-[#fcee0a]"
            />
            <span className="font-mono text-[0.6875rem] font-semibold uppercase tracking-wider text-[#d4a5af]">
              + Connect input
            </span>
          </div>
        )}
      </div>

      {data.blockOverrideCount > 0 && (
        <div className="mt-2 font-mono text-[0.6875rem] font-medium text-[#5ef6ff]">
          {data.blockOverrideCount} block weights scheduled
        </div>
      )}

      <Handle
        type="source"
        position={Position.Right}
        className={`!h-3 !w-3 !rounded-[1px] !border-2 !border-[#090508] ${
          data.isOutput ? "!bg-emerald-400/55" : "!bg-emerald-400"
        }`}
      />
    </div>
  );
}

export const ModelDagNode = memo(ModelDagNodeComponent);
export const LoraDagNode = memo(LoraDagNodeComponent);
export const MergeDagNode = memo(MergeDagNodeComponent);
