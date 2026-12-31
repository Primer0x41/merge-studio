import {
  Background,
  BackgroundVariant,
  type Connection,
  Controls,
  type Edge,
  MiniMap,
  type NodeChange,
  type NodeTypes,
  ReactFlow,
  ReactFlowProvider,
  applyNodeChanges,
  useReactFlow,
} from "@xyflow/react";
import { GitMerge, LayoutGrid, Plus, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ArchProfile, MethodSpec, ModelInspectionResult, RecipeNode } from "../../api/types.ts";
import { useDismissable } from "../../hooks/useDismissable.ts";
import { validateDagConnection } from "../../lib/dagGraph.ts";
import { hasDraggedModel, readDraggedModel } from "../../lib/dragDrop.ts";
import { playSound } from "../../lib/soundFx.ts";
import { useCatalogStore } from "../../store/catalogStore.ts";
import { useRecipeStore } from "../../store/recipeStore.ts";
import {
  formatArchLabel,
  formatCrossDepthTag,
  getBasename,
  getPrimaryDtype,
  isAdapterCompatibleWithArch,
} from "../../utils/formatters.ts";
import {
  getInputRoleLabel,
  getNodeDisplayName,
  getWiredModelRoleInfo,
} from "./dagHelpers.ts";
import {
  LoraDagNode,
  MergeDagNode,
  type MergeInputBadge,
  ModelDagNode,
  type StudioFlowNode,
} from "./nodes.tsx";

const studioNodeTypes: NodeTypes = {
  modelNode: ModelDagNode,
  loraNode: LoraDagNode,
  mergeNode: MergeDagNode,
};

export interface DagEditorProps {
  activeArch?: ArchProfile | undefined;
  methods: readonly MethodSpec[];
  onNodeSelect?: ((nodeId: string) => void) | undefined;
}

function DagEditorCanvas({ activeArch, methods, onNodeSelect }: DagEditorProps) {
  const { screenToFlowPosition, fitView } = useReactFlow();
  const canvasRef = useRef<HTMLDivElement | null>(null);

  const models = useCatalogStore((s) => s.models);
  const recipe = useRecipeStore((s) => s.recipe);
  const selectedNodeId = useRecipeStore((s) => s.selectedNodeId);
  const workspaceEpoch = useRecipeStore((s) => s.workspaceEpoch);
  const updateNodePositions = useRecipeStore((s) => s.updateNodePositions);
  const connectNodes = useRecipeStore((s) => s.connectNodes);
  const removeNodesAndEdges = useRecipeStore((s) => s.removeNodesAndEdges);
  const addDagMergeNode = useRecipeStore((s) => s.addDagMergeNode);
  const addDagModelNode = useRecipeStore((s) => s.addDagModelNode);
  const setOutputNodeId = useRecipeStore((s) => s.setOutputNodeId);
  const autoLayoutDag = useRecipeStore((s) => s.autoLayoutDag);
  const removeNode = useRecipeStore((s) => s.removeNode);
  const setLoraWeight = useRecipeStore((s) => s.setLoraWeight);
  const updateMergeNodeMethod = useRecipeStore((s) => s.updateMergeNodeMethod);
  const updateMergeNodeAlpha = useRecipeStore((s) => s.updateMergeNodeAlpha);
  const setSelectedNodeId = useRecipeStore((s) => s.setSelectedNodeId);

  const [pickerMode, setPickerMode] = useState<"model" | "lora" | null>(null);
  const [pickerSearch, setPickerSearch] = useState("");
  const [pickerShowAll, setPickerShowAll] = useState(false);
  const pickerContainerRef = useRef<HTMLDivElement | null>(null);
  const closePicker = useCallback(() => {
    setPickerMode(null);
  }, []);
  useDismissable(pickerMode !== null, pickerContainerRef, closePicker);

  useEffect(() => {
    if (workspaceEpoch === 0) return;
    setPickerMode(null);
    setPickerSearch("");
    setPickerShowAll(false);
    const frame = window.requestAnimationFrame(() => {
      void fitView({ padding: 0.2, duration: 200 });
    });
    return () => {
      window.cancelAnimationFrame(frame);
    };
  }, [workspaceEpoch, fitView]);

  const [rfNodes, setRfNodes] = useState<StudioFlowNode[]>([]);

  const nodeMap = useMemo(
    () => new Map<string, RecipeNode>(recipe.nodes.map((n) => [n.id, n])),
    [recipe.nodes],
  );

  const modelByPath = useMemo(
    () => new Map<string, ModelInspectionResult>(models.map((m) => [m.path, m])),
    [models],
  );

  useEffect(() => {
    setRfNodes((prevNodes) => {
      const prevById = new Map<string, StudioFlowNode>(prevNodes.map((n) => [n.id, n]));

      return recipe.nodes.map((node, index) => {
        const existing = prevById.get(node.id);
        const saved = recipe.ui_layout.positions[node.id];
        const position =
          existing?.dragging === true
            ? existing.position
            : {
                x: saved?.["x"] ?? existing?.position.x ?? (node.type === "merge" ? 480 : 60),
                y: saved?.["y"] ?? existing?.position.y ?? 70 + index * 165,
              };
        const isSelected = node.id === selectedNodeId;

        if (node.type === "model") {
          const meta = modelByPath.get(node.path);
          const role = getWiredModelRoleInfo(node.id, recipe.nodes, methods);
          return {
            ...(existing?.type === "modelNode" ? existing : {}),
            id: node.id,
            type: "modelNode" as const,
            position,
            selected: isSelected,
            data: {
              nodeId: node.id,
              roleLabel: role.roleLabel,
              roleAccent: role.roleAccent,
              isBaseOnly: role.isBaseOnly,
              showWeight: role.showWeight,
              showDensity: role.showDensity,
              path: node.path,
              label: node.label ?? getBasename(node.path),
              archLabel: meta?.architecture_id ? formatArchLabel(meta.architecture_id) : null,
              dtype: meta ? getPrimaryDtype(meta) : null,
              weight: node.weight ?? 1.0,
              density: node.density ?? null,
              onRemove: removeNode,
            },
          };
        }

        if (node.type === "lora") {
          const meta = modelByPath.get(node.path);
          return {
            ...(existing?.type === "loraNode" ? existing : {}),
            id: node.id,
            type: "loraNode" as const,
            position,
            selected: isSelected,
            data: {
              nodeId: node.id,
              path: node.path,
              label: node.label ?? getBasename(node.path),
              adapterFormat: meta?.adapter_format ?? "LoRA",
              archLabel: meta?.architecture_id ? formatArchLabel(meta.architecture_id) : null,
              crossDepthTag: formatCrossDepthTag(meta?.architecture_id, recipe.architecture_id),
              depthStrategy: node.depth_strategy ?? "exact",
              dtype: meta ? getPrimaryDtype(meta) : null,
              weight: node.weight,
              onWeightChange: setLoraWeight,
              onRemove: removeNode,
            },
          };
        }

        const spec = methods.find((m) => m.id === node.method);
        const canAddMoreInputs =
          spec === undefined || spec.max_inputs === null || node.inputs.length < spec.max_inputs;

        const inputBadges: MergeInputBadge[] = node.inputs
          .map((inpId, idx): MergeInputBadge | null => {
            const upstream = nodeMap.get(inpId);
            if (!upstream) return null;
            return {
              id: inpId,
              role: getInputRoleLabel(node.method, idx),
              label: getNodeDisplayName(upstream),
              kind: upstream.type,
            };
          })
          .filter((item): item is MergeInputBadge => item !== null);

        return {
          ...(existing?.type === "mergeNode" ? existing : {}),
          id: node.id,
          type: "mergeNode" as const,
          position,
          selected: isSelected,
          deletable: node.id !== recipe.output_node_id,
          data: {
            nodeId: node.id,
            method: node.method,
            defaultAlpha: node.schedule.default_alpha,
            inputCount: node.inputs.length,
            inputBadges,
            canAddMoreInputs,
            isOutput: node.id === recipe.output_node_id,
            blockOverrideCount: Object.keys(node.schedule.block_weights).length,
            methods,
            onMethodChange: updateMergeNodeMethod,
            onAlphaChange: updateMergeNodeAlpha,
            onSetOutput: setOutputNodeId,
            onRemove: removeNode,
          },
        };
      });
    });
  }, [
    recipe.architecture_id,
    recipe.nodes,
    recipe.ui_layout.positions,
    recipe.output_node_id,
    selectedNodeId,
    nodeMap,
    modelByPath,
    methods,
    removeNode,
    setLoraWeight,
    updateMergeNodeMethod,
    updateMergeNodeAlpha,
    setOutputNodeId,
  ]);

  const flowEdges = useMemo<Edge[]>(() => {
    const edges: Edge[] = [];
    for (const node of recipe.nodes) {
      if (node.type !== "merge") continue;
      let validIdx = 0;
      for (const sourceId of node.inputs) {
        const upstream = nodeMap.get(sourceId);
        if (!upstream) continue;
        const role = getInputRoleLabel(node.method, validIdx);
        const stroke =
          upstream.type === "lora"
            ? "#fbbf24"
            : upstream.type === "merge"
              ? "#34d399"
              : role === "Base"
                ? "#eccfd5"
                : "#5ef6ff";
        edges.push({
          id: `${sourceId}->${node.id}:${String(validIdx)}`,
          source: sourceId,
          target: node.id,
          targetHandle: `in-${String(validIdx)}`,
          animated: true,
          style: { stroke, strokeWidth: 2 },
        });
        validIdx += 1;
      }
    }
    return edges;
  }, [recipe.nodes, nodeMap]);

  const handleNodesChange = useCallback(
    (changes: NodeChange<StudioFlowNode>[]) => {
      const safeChanges = changes.filter(
        (change) => !(change.type === "remove" && change.id === recipe.output_node_id),
      );
      setRfNodes((prev) => applyNodeChanges(safeChanges, prev));

      let selectedId: string | null | undefined = undefined;
      for (const change of safeChanges) {
        if (change.type === "select") {
          if (change.selected) {
            selectedId = change.id;
          } else if (selectedId === undefined && change.id === selectedNodeId) {
            selectedId = null;
          }
        }
      }
      if (selectedId !== undefined) {
        setSelectedNodeId(selectedId);
      }
    },
    [recipe.output_node_id, selectedNodeId, setSelectedNodeId],
  );

  const handleNodeDragStop = useCallback(
    (_evt: unknown, node: StudioFlowNode, draggedNodes: StudioFlowNode[]) => {
      const moved = draggedNodes.length > 0 ? draggedNodes : [node];
      updateNodePositions(
        moved.map((item) => ({
          id: item.id,
          x: item.position.x,
          y: item.position.y,
        })),
      );
    },
    [updateNodePositions],
  );

  const handleIsValidConnection = useCallback(
    (connection: Connection | Edge): boolean => {
      if (!connection.source || !connection.target) return false;
      const check = validateDagConnection(
        connection.source,
        connection.target,
        connection.targetHandle,
        recipe.nodes,
        methods,
      );
      return check.valid;
    },
    [recipe.nodes, methods],
  );

  const handleConnect = useCallback(
    (connection: Connection) => {
      if (connection.source && connection.target) {
        const ok = connectNodes(
          connection.source,
          connection.target,
          connection.targetHandle,
          methods,
        );
        if (ok) {
          playSound("slotAssign");
        } else {
          playSound("error");
        }
      }
    },
    [connectNodes, methods],
  );

  const handleDelete = useCallback(
    (deleted: { nodes: StudioFlowNode[]; edges: Edge[] }) => {
      const nodeIds = deleted.nodes
        .map((n) => n.id)
        .filter((id) => id !== recipe.output_node_id);
      const edges = deleted.edges.map((e) => ({ source: e.source, target: e.target }));
      if (nodeIds.length > 0 || edges.length > 0) {
        removeNodesAndEdges(nodeIds, edges);
      }
    },
    [recipe.output_node_id, removeNodesAndEdges],
  );

  const spawnModelInViewport = useCallback(
    (model: ModelInspectionResult) => {
      const rect = canvasRef.current?.getBoundingClientRect();
      const offset = (recipe.nodes.length % 5) * 28;
      if (rect) {
        const pos = screenToFlowPosition({
          x: rect.left + rect.width * 0.25 + offset,
          y: rect.top + rect.height * 0.3 + offset,
        });
        addDagModelNode(model, pos.x, pos.y);
      } else {
        addDagModelNode(model);
      }
      playSound("slotAssign");
      setPickerMode(null);
      setPickerSearch("");
    },
    [screenToFlowPosition, addDagModelNode, recipe.nodes.length],
  );

  const pickerCandidates = useMemo(() => {
    if (!pickerMode) return [];
    const q = pickerSearch.trim().toLowerCase();
    return models
      .filter((m) => {
        if (!m.is_valid) return false;
        if (pickerMode === "model") {
          if (m.model_kind !== "checkpoint") return false;
          if (!pickerShowAll && m.architecture_id !== recipe.architecture_id) return false;
        } else {
          if (m.model_kind !== "adapter") return false;
          if (
            !pickerShowAll &&
            !isAdapterCompatibleWithArch(m, recipe.architecture_id, activeArch?.family ?? null)
          ) {
            return false;
          }
        }
        if (!q) return true;
        return (
          m.filename.toLowerCase().includes(q) ||
          (m.architecture_id?.toLowerCase().includes(q) ?? false) ||
          (m.adapter_format?.toLowerCase().includes(q) ?? false)
        );
      })
      .slice(0, 60);
  }, [models, pickerMode, pickerSearch, pickerShowAll, recipe.architecture_id, activeArch?.family]);

  return (
    <div
      ref={canvasRef}
      data-testid="dag-editor"
      className="relative flex-1 bg-[#090508]"
      onDragOver={(evt) => {
        if (hasDraggedModel(evt.dataTransfer)) {
          evt.preventDefault();
          evt.dataTransfer.dropEffect = "copy";
        }
      }}
      onDrop={(evt) => {
        const model = readDraggedModel(evt.dataTransfer);
        if (
          model &&
          model.is_valid &&
          (model.model_kind === "checkpoint" || model.model_kind === "adapter")
        ) {
          evt.preventDefault();
          const flowPos = screenToFlowPosition({ x: evt.clientX, y: evt.clientY });
          addDagModelNode(model, flowPos.x, flowPos.y);
        }
      }}
    >
      <div ref={pickerContainerRef}>
        <div className="ms-deck pointer-events-auto absolute left-3 top-3 z-20 flex flex-wrap items-center gap-1.5 p-1.5 backdrop-blur-md">
          <button
            type="button"
            data-testid="dag-add-model-button"
            onClick={() => {
              setPickerMode((prev) => (prev === "model" ? null : "model"));
              setPickerSearch("");
            }}
            className={`ms-chamfer-br-sm inline-flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-[1px] border px-2.5 font-display text-[0.75rem] font-bold leading-none uppercase tracking-[0.07em] transition-colors ${
              pickerMode === "model"
                ? "border-[#5ef6ff] bg-[#5ef6ff]/24 text-white"
                : "border-[#5ef6ff]/65 bg-[#5ef6ff]/12 text-[#5ef6ff] hover:bg-[#5ef6ff]/22"
            }`}
          >
            <Plus className="h-3.5 w-3.5 shrink-0" />
            <span className="leading-none">Model</span>
          </button>

          <button
            type="button"
            data-testid="dag-add-lora-button"
            onClick={() => {
              setPickerMode((prev) => (prev === "lora" ? null : "lora"));
              setPickerSearch("");
            }}
            className={`ms-chamfer-br-sm inline-flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-[1px] border px-2.5 font-display text-[0.75rem] font-bold leading-none uppercase tracking-[0.07em] transition-colors ${
              pickerMode === "lora"
                ? "border-amber-400 bg-amber-500/28 text-white"
                : "border-amber-400/60 bg-amber-500/14 text-amber-200 hover:bg-amber-500/24"
            }`}
          >
            <Plus className="h-3.5 w-3.5 shrink-0" />
            <span className="leading-none">LoRA</span>
          </button>

          <button
            type="button"
            data-testid="dag-add-merge-button"
            onClick={() => {
              setPickerMode(null);
              playSound("slotAssign");
              const spec = methods.find((item) => item.id === "weighted_sum");
              addDagMergeNode("weighted_sum", spec);
            }}
            className="ms-chamfer-br-sm inline-flex h-8 cursor-pointer items-center justify-center gap-1.5 rounded-[1px] border border-[#fcee0a]/70 bg-[#fcee0a]/12 px-2.5 font-display text-[0.75rem] font-bold leading-none uppercase tracking-[0.07em] text-[#fcee0a] transition-colors hover:bg-[#fcee0a]/24"
          >
            <GitMerge className="h-3.5 w-3.5 shrink-0" />
            <span className="leading-none">Merge</span>
          </button>

          <div className="h-4 w-px bg-[#ff4d54]/35" aria-hidden="true" />

          <button
            type="button"
            data-testid="dag-auto-layout-button"
            onClick={() => {
              playSound("click");
              autoLayoutDag();
            }}
            className="ms-btn-secondary inline-flex h-8 cursor-pointer items-center justify-center gap-1.5 px-2.5 text-[0.75rem] font-bold leading-none uppercase"
          >
            <LayoutGrid className="h-3.5 w-3.5 shrink-0" />
            <span className="leading-none">Auto Layout</span>
          </button>

          <span className="inline-flex h-8 items-center px-2 font-mono text-[0.6875rem] leading-none tabular-nums text-[#d69ba4]">
            {rfNodes.length} NODES // {flowEdges.length} EDGES
          </span>
        </div>

        {pickerMode && (
          <div
            data-testid="dag-asset-picker"
            className="ms-animate-in ms-popover pointer-events-auto absolute left-3 top-16 z-30 w-80 max-w-[calc(100%-1.5rem)] rounded-[1px] p-3 backdrop-blur-md"
          >
            <div className="mb-2 flex items-center justify-between">
              <span className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#5ef6ff]">
                {pickerMode === "model" ? "Add Checkpoint Node" : "Add LoRA / Adapter Node"}
              </span>
              <button
                type="button"
                aria-label="Close asset picker"
                onClick={() => {
                  setPickerMode(null);
                }}
                className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-[1px] text-[#e28489] transition-colors hover:bg-[#5ef6ff]/15 hover:text-[#5ef6ff]"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
            <div className="flex items-center gap-1.5">
              <input
                type="search"
                autoFocus
                value={pickerSearch}
                onChange={(evt) => {
                  setPickerSearch(evt.target.value);
                }}
                placeholder={
                  pickerMode === "model" ? "Search checkpoints…" : "Search LoRA / LoHa / LoKr…"
                }
                className="ms-input min-w-0 flex-1 rounded-[1px] px-2 py-1 text-[0.8125rem] placeholder:text-[#8c5d69]"
              />
              <button
                type="button"
                onClick={() => {
                  setPickerShowAll((prev) => !prev);
                }}
                className={`shrink-0 cursor-pointer rounded-[1px] border px-2 py-1 font-mono text-[0.6875rem] font-semibold uppercase ${
                  pickerShowAll
                    ? "border-[#5ef6ff]/80 bg-[#5ef6ff]/16 text-[#5ef6ff]"
                    : "border-[#ff4d54]/45 bg-[#12060b] text-[#eccfd5]"
                }`}
              >
                {pickerShowAll ? "All" : "Match"}
              </button>
            </div>
            <div className="studio-scroll mt-2 max-h-56 space-y-1 overflow-y-auto">
              {pickerCandidates.length === 0 ? (
                <div className="py-4 text-center text-[0.8125rem] text-[#b58994]">
                  No matching {pickerMode === "model" ? "checkpoints" : "adapters"}
                </div>
              ) : (
                pickerCandidates.map((model) => (
                  <button
                    key={model.path}
                    type="button"
                    onClick={() => {
                      spawnModelInViewport(model);
                    }}
                    className="ms-cp-hover-beam flex w-full cursor-pointer items-center justify-between gap-2 rounded-[1px] px-2 py-1.5 text-left text-[#eef4f8] hover:text-[#5ef6ff]"
                  >
                    <span className="truncate text-[0.8125rem] font-medium">
                      {model.filename || getBasename(model.path)}
                    </span>
                    <span className="shrink-0 font-mono text-[0.6875rem] uppercase text-[#5ef6ff]">
                      {model.model_kind === "adapter"
                        ? (formatCrossDepthTag(model.architecture_id, recipe.architecture_id) ??
                          model.adapter_format ??
                          "LoRA")
                        : formatArchLabel(model.architecture_id)}
                    </span>
                  </button>
                ))
              )}
            </div>
          </div>
        )}
      </div>

      <ReactFlow
        nodes={rfNodes}
        edges={flowEdges}
        nodeTypes={studioNodeTypes}
        colorMode="dark"
        fitView
        fitViewOptions={{ padding: 0.28 }}
        onNodesChange={handleNodesChange}
        isValidConnection={handleIsValidConnection}
        onConnect={handleConnect}
        onNodeClick={(_evt, node) => {
          setSelectedNodeId(node.id);
          onNodeSelect?.(node.id);
        }}
        onPaneClick={() => {
          setSelectedNodeId(null);
        }}
        onNodeDragStop={handleNodeDragStop}
        onDelete={handleDelete}
      >
        <Background
          variant={BackgroundVariant.Lines}
          gap={28}
          lineWidth={0.8}
          color="rgba(255, 77, 84, 0.08)"
        />
        <Controls />
        <MiniMap
          bgColor="#11070c"
          nodeStrokeWidth={2}
          nodeStrokeColor="#ff6b70"
          nodeColor={(node) => {
            if (node.type === "mergeNode") return "#fcee0a";
            if (node.type === "loraNode") return "#fbbf24";
            return "#5ef6ff";
          }}
          maskColor="rgba(9, 5, 8, 0.8)"
        />
      </ReactFlow>
    </div>
  );
}

export function DagEditor({ activeArch, methods, onNodeSelect }: DagEditorProps) {
  return (
    <ReactFlowProvider>
      <DagEditorCanvas activeArch={activeArch} methods={methods} onNodeSelect={onNodeSelect} />
    </ReactFlowProvider>
  );
}
