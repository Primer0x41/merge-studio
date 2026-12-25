import { RefreshCw, Search, X } from "lucide-react";
import { useMemo, useState } from "react";
import type { ArchProfile, ModelInspectionResult } from "../api/types.ts";
import { writeDraggedModel } from "../lib/dragDrop.ts";
import { playSound } from "../lib/soundFx.ts";
import { useCatalogStore } from "../store/catalogStore.ts";
import { type PrimarySlotKey, useRecipeStore } from "../store/recipeStore.ts";
import {
  formatArchLabel,
  formatBytes,
  formatCrossDepthTag,
  formatModelKindLabel,
  getBasename,
  getModelKindBadgeClasses,
  getParentDir,
  getPrimaryDtype,
  isAdapterCompatibleWithArch,
} from "../utils/formatters.ts";
import { SegmentedControl, StudioSelect, StudioTooltip } from "./ui/index.ts";

export interface ModelLibraryPanelProps {
  activeArch: ArchProfile | undefined;
  onClose?: (() => void) | undefined;
}

type KindFilter = "checkpoint" | "adapter" | "other" | "all";
const PAGE_SIZE = 60;

export function ModelLibraryPanel({ activeArch, onClose }: ModelLibraryPanelProps) {
  const models = useCatalogStore((s) => s.models);
  const modelsStatus = useCatalogStore((s) => s.modelsStatus);
  const modelsError = useCatalogStore((s) => s.modelsError);
  const scanning = useCatalogStore((s) => s.scanning);
  const rescanModels = useCatalogStore((s) => s.rescanModels);

  const setSlotModel = useRecipeStore((s) => s.setSlotModel);
  const addExtraModel = useRecipeStore((s) => s.addExtraModel);
  const addDagModelNode = useRecipeStore((s) => s.addDagModelNode);
  const addAdapterToWorkbench = useRecipeStore((s) => s.addAdapterToWorkbench);
  const activeView = useRecipeStore((s) => s.activeView);
  const architectureId = useRecipeStore((s) => s.recipe.architecture_id);

  const [query, setQuery] = useState("");
  const [filterMode, setFilterMode] = useState<"compatible" | "all">("compatible");
  const [kindFilter, setKindFilter] = useState<KindFilter>("checkpoint");
  const [archFilter, setArchFilter] = useState<string>("all");
  const [dtypeFilter, setDtypeFilter] = useState<string>("all");
  const [folderFilter, setFolderFilter] = useState<string>("all");
  const [visibleCount, setVisibleCount] = useState<number>(PAGE_SIZE);

  const { archOptions, dtypeOptions, folderOptions, counts } = useMemo(() => {
    const arches = new Set<string>();
    const dtypes = new Set<string>();
    const folders = new Set<string>();
    let checkpoints = 0;
    let adapters = 0;
    let other = 0;

    for (const model of models) {
      if (model.architecture_id) arches.add(model.architecture_id);
      const dt = getPrimaryDtype(model);
      if (dt !== "—") dtypes.add(dt);
      const folder = getBasename(getParentDir(model.path));
      if (folder) folders.add(folder);

      if (model.model_kind === "checkpoint" && model.is_valid) {
        checkpoints += 1;
      } else if (model.model_kind === "adapter" && model.is_valid) {
        adapters += 1;
      } else {
        other += 1;
      }
    }

    return {
      archOptions: Array.from(arches).sort(),
      dtypeOptions: Array.from(dtypes).sort(),
      folderOptions: Array.from(folders).sort((a, b) => a.localeCompare(b)),
      counts: { checkpoint: checkpoints, adapter: adapters, other, all: models.length },
    };
  }, [models]);

  const filteredModels = useMemo(() => {
    const q = query.trim().toLowerCase();
    return models.filter((model) => {
      const isValidCheckpoint = model.model_kind === "checkpoint" && model.is_valid;
      const isValidAdapter = model.model_kind === "adapter" && model.is_valid;

      if (kindFilter === "checkpoint" && !isValidCheckpoint) return false;
      if (kindFilter === "adapter" && !isValidAdapter) return false;
      if (kindFilter === "other" && (isValidCheckpoint || isValidAdapter)) return false;

      if (filterMode === "compatible") {
        if (!model.is_valid) return false;
        if (model.model_kind === "checkpoint") {
          if (model.architecture_id !== architectureId) return false;
        } else if (model.model_kind === "adapter") {
          const compatible = isAdapterCompatibleWithArch(
            model,
            architectureId,
            activeArch?.family ?? null,
          );
          const untaggedAny = model.architecture_id === null && model.family === null;
          if (!compatible || (untaggedAny && kindFilter !== "adapter")) {
            return false;
          }
        } else {
          return false;
        }
      }

      if (archFilter !== "all") {
        if (archFilter === "__unknown__") {
          if (model.architecture_id !== null) return false;
        } else if (model.architecture_id !== archFilter) {
          return false;
        }
      }

      if (dtypeFilter !== "all" && getPrimaryDtype(model) !== dtypeFilter) {
        return false;
      }

      if (folderFilter !== "all" && getBasename(getParentDir(model.path)) !== folderFilter) {
        return false;
      }

      if (!q) return true;
      return (
        model.filename.toLowerCase().includes(q) ||
        model.path.toLowerCase().includes(q) ||
        model.model_kind.toLowerCase().includes(q) ||
        (model.architecture_id?.toLowerCase().includes(q) ?? false) ||
        (model.adapter_format?.toLowerCase().includes(q) ?? false)
      );
    });
  }, [
    models,
    query,
    filterMode,
    kindFilter,
    archFilter,
    dtypeFilter,
    folderFilter,
    architectureId,
    activeArch,
  ]);

  const visibleModels = useMemo(
    () => filteredModels.slice(0, visibleCount),
    [filteredModels, visibleCount],
  );

  const hasExtraFilters =
    archFilter !== "all" || dtypeFilter !== "all" || folderFilter !== "all" || query.trim() !== "";

  const resetPagination = () => {
    setVisibleCount(PAGE_SIZE);
  };

  const handleAssign = (slot: PrimarySlotKey, model: ModelInspectionResult) => {
    playSound("slotAssign");
    setSlotModel(slot, model);
  };

  return (
    <aside
      data-testid="model-library-panel"
      className="flex h-full w-full min-w-0 flex-col bg-[#13080e]/92"
    >
      <div className="shrink-0 space-y-2.5 border-b border-[#ff4d54]/30 bg-[#11070c] p-3">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="ms-hud-index">DB //</span>
            <h2 className="ms-section-label">Shard Library</h2>
            <span className="ms-oled rounded-[1px] px-1.5 py-0.5 font-mono text-[0.75rem] font-semibold tabular-nums text-[#8dfaff]">
              {filteredModels.length}
            </span>
          </div>
          <div className="flex items-center gap-1">
            <button
              type="button"
              data-testid="rescan-models-button"
              disabled={scanning}
              onClick={() => {
                playSound("click");
                void rescanModels();
              }}
              className="ms-btn-cyan flex h-7 cursor-pointer items-center gap-1 px-2 text-[0.6875rem] font-bold uppercase disabled:cursor-wait disabled:opacity-60"
              title="Rescan configured read-only model roots"
            >
              <RefreshCw className={`h-3 w-3 ${scanning ? "animate-spin" : ""}`} />
              {scanning ? "Scanning…" : "Rescan"}
            </button>
            {onClose && (
              <button
                type="button"
                onClick={onClose}
                aria-label="Close Model Library"
                className="flex h-7 w-7 cursor-pointer items-center justify-center rounded-[1px] text-[#e28489] transition-colors hover:bg-[#5ef6ff]/15 hover:text-[#5ef6ff]"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#ff6b70]" />
          <input
            type="search"
            value={query}
            onChange={(evt) => {
              setQuery(evt.target.value);
              resetPagination();
            }}
            placeholder="Search checkpoints, LoRAs, folders…"
            aria-label="Filter models"
            className="ms-input w-full rounded-[1px] py-1.5 pl-8 pr-2.5 text-[0.8125rem] placeholder:text-[#8c5d69]"
          />
        </div>

        <SegmentedControl
          ariaLabel="Asset type filter"
          size="xs"
          fullWidth
          value={kindFilter}
          onValueChange={(id) => {
            setKindFilter(id);
            if (id === "other" && filterMode === "compatible") {
              setFilterMode("all");
            }
            resetPagination();
          }}
          options={[
            {
              value: "checkpoint",
              label: "Ckpts",
              title: `Checkpoints (${String(counts.checkpoint)})`,
              tone: "cyan",
              dataTestId: "library-kind-checkpoint",
            },
            {
              value: "adapter",
              label: "LoRAs",
              title: `LoRAs (${String(counts.adapter)})`,
              tone: "amber",
              dataTestId: "library-kind-adapter",
            },
            {
              value: "other",
              label: "Other",
              title: `Other assets (${String(counts.other)})`,
              tone: "fuchsia",
              dataTestId: "library-kind-other",
            },
            {
              value: "all",
              label: "All",
              title: `All assets (${String(counts.all)})`,
              tone: "neutral",
              dataTestId: "library-kind-all",
            },
          ]}
        />

        <SegmentedControl
          ariaLabel="Compatibility scope"
          size="xs"
          fullWidth
          value={filterMode}
          onValueChange={(mode) => {
            setFilterMode(mode);
            if (mode === "compatible" && kindFilter === "other") {
              setKindFilter("checkpoint");
            }
            resetPagination();
          }}
          options={[
            {
              value: "compatible",
              label: `Match (${formatArchLabel(architectureId)})`,
              tone: "cyan",
              dataTestId: "library-filter-compatible",
            },
            {
              value: "all",
              label: `All (${String(models.length)})`,
              tone: "neutral",
              dataTestId: "library-filter-all",
            },
          ]}
        />

        <div className="grid grid-cols-3 gap-1.5">
          <StudioSelect
            ariaLabel="Filter by architecture"
            dataTestId="library-arch-select"
            size="xs"
            mono
            value={archFilter}
            onValueChange={(next) => {
              setArchFilter(next);
              resetPagination();
            }}
            options={[
              { value: "all", label: "Arch: All" },
              ...archOptions.map((arch) => ({
                value: arch,
                label: formatArchLabel(arch),
              })),
              { value: "__unknown__", label: "Untagged" },
            ]}
            triggerClassName="w-full min-w-0"
          />

          <StudioSelect
            ariaLabel="Filter by precision"
            dataTestId="library-dtype-select"
            size="xs"
            mono
            value={dtypeFilter}
            onValueChange={(next) => {
              setDtypeFilter(next);
              resetPagination();
            }}
            options={[
              { value: "all", label: "Dtype" },
              ...dtypeOptions.map((dt) => ({ value: dt, label: dt })),
            ]}
            triggerClassName="w-full min-w-0"
          />

          <StudioSelect
            ariaLabel="Filter by folder"
            dataTestId="library-folder-select"
            size="xs"
            mono
            value={folderFilter}
            onValueChange={(next) => {
              setFolderFilter(next);
              resetPagination();
            }}
            options={[
              { value: "all", label: "Folder" },
              ...folderOptions.map((folder) => ({ value: folder, label: folder })),
            ]}
            triggerClassName="w-full min-w-0"
          />
        </div>

        {hasExtraFilters && (
          <button
            type="button"
            onClick={() => {
              setQuery("");
              setArchFilter("all");
              setDtypeFilter("all");
              setFolderFilter("all");
              resetPagination();
            }}
            className="ms-btn-secondary w-full cursor-pointer py-1 text-[0.75rem] font-bold uppercase"
          >
            Reset search &amp; filters
          </button>
        )}
      </div>

      <div className="studio-scroll flex-1 space-y-2 overflow-y-auto p-2.5">
        {modelsError && (
          <div className="rounded-[1px] border border-[#ff3b5c]/65 bg-[#ff3b5c]/16 px-3 py-2 text-[0.8125rem] text-[#ff93a6]">
            {modelsError}
          </div>
        )}

        {modelsStatus === "loading" && models.length === 0 && (
          <div className="space-y-2">
            {[0, 1, 2].map((idx) => (
              <div
                key={idx}
                className="ms-chamfer-br h-20 animate-pulse border border-[#ff4d54]/25 bg-[#1a0b13]"
              />
            ))}
          </div>
        )}

        {filteredModels.length === 0 && modelsStatus !== "loading" && (
          <div className="ms-well flex flex-col items-center justify-center rounded-[1px] border-dashed px-4 py-10 text-center">
            <p className="font-display text-[0.875rem] font-bold uppercase tracking-wider text-[#ff8388]">
              {models.length === 0 ? "No models indexed" : "No matching assets"}
            </p>
            <p className="mt-1 text-[0.8125rem] leading-relaxed text-[#b58994]">
              {models.length === 0
                ? "Click Rescan to index checkpoints and LoRAs from your read-only model roots."
                : filterMode === "compatible"
                  ? "No indexed files match this architecture & filter. Switch to All or adjust asset type."
                  : "Try clearing the search query or facet filters."}
            </p>
          </div>
        )}

        {visibleModels.map((model) => {
          const displayName = model.filename || getBasename(model.path);
          const folderPath = getParentDir(model.path);
          const dtype = getPrimaryDtype(model);
          const isCheckpoint = model.model_kind === "checkpoint";
          const isAdapter = model.model_kind === "adapter";
          const isExactArch = model.architecture_id === architectureId;
          const crossDepthTag = isAdapter
            ? formatCrossDepthTag(model.architecture_id, architectureId)
            : null;
          const isInvalid = !model.is_valid;
          const isMergeable = model.is_valid && (isCheckpoint || isAdapter);

          return (
            <div
              key={model.path}
              data-testid={`library-card-${displayName}`}
              draggable={isMergeable}
              title={`${model.path}\nKind: ${formatModelKindLabel(model.model_kind)}\nFolder: ${folderPath}`}
              onDragStart={(evt) => {
                if (!isMergeable) return;
                writeDraggedModel(evt.dataTransfer, model);
              }}
              className={`ms-chamfer-br group rounded-[1px] border p-2.5 transition-all ${
                isMergeable
                  ? isAdapter
                    ? "ms-cp-hover-beam cursor-grab border-[#ff4d54]/26 border-l-2 border-l-amber-400/90 bg-gradient-to-b from-[#1e0d16] to-[#14080e] hover:border-amber-400/80 active:cursor-grabbing"
                    : "ms-cp-hover-beam cursor-grab border-[#ff4d54]/26 border-l-2 border-l-[#ff4d54]/85 bg-gradient-to-b from-[#1e0d16] to-[#14080e] hover:border-[#5ef6ff]/80 active:cursor-grabbing"
                  : "border-[#ff4d54]/15 bg-[#12070c] opacity-65"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <StudioTooltip
                  content={
                    <div className="space-y-0.5">
                      <div className="font-semibold text-white">{displayName}</div>
                      <div className="font-mono text-[0.6875rem] text-[#b58994] break-all">
                        {model.path}
                      </div>
                    </div>
                  }
                  side="right"
                >
                  <span className="min-w-0 truncate text-[0.8125rem] font-semibold leading-snug text-[#f2f8fb] group-hover:text-[#5ef6ff]">
                    {displayName}
                  </span>
                </StudioTooltip>
                <span className="shrink-0 font-mono text-[0.6875rem] tabular-nums text-[#d4a5af]">
                  {formatBytes(model.size_bytes)}
                </span>
              </div>

              <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                {isCheckpoint ? (
                  <span
                    className={`rounded-[1px] border px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase ${
                      isExactArch
                        ? "border-[#5ef6ff]/55 bg-[#5ef6ff]/12 text-[#5ef6ff]"
                        : "border-[#ff4d54]/35 bg-[#12060b] text-[#d69ba4]"
                    }`}
                  >
                    {formatArchLabel(model.architecture_id)}
                  </span>
                ) : (
                  <span
                    className={`rounded-[1px] border px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase ${getModelKindBadgeClasses(
                      model.model_kind,
                    )}`}
                  >
                    {isAdapter
                      ? (model.adapter_format ?? "LoRA")
                      : formatModelKindLabel(model.model_kind)}
                  </span>
                )}
                {isAdapter && crossDepthTag ? (
                  <span
                    className="rounded-[1px] border border-[#5ef6ff]/65 bg-[#5ef6ff]/14 px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold text-[#5ef6ff]"
                    title="Cross-depth Anima LoRA (supports Exact & Interpolate mapping)"
                  >
                    {crossDepthTag}
                  </span>
                ) : (
                  isAdapter &&
                  model.architecture_id && (
                    <span
                      className={`rounded-[1px] border px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase ${
                        isExactArch
                          ? "border-[#5ef6ff]/55 bg-[#5ef6ff]/12 text-[#5ef6ff]"
                          : "border-[#ff4d54]/35 bg-[#12060b] text-[#d69ba4]"
                      }`}
                    >
                      {formatArchLabel(model.architecture_id)}
                    </span>
                  )
                )}
                {isCheckpoint && model.prediction_type === "v_prediction" && (
                  <span
                    className="rounded-[1px] border border-fuchsia-400/60 bg-fuchsia-500/18 px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-fuchsia-200"
                    title="v-prediction noise objective"
                  >
                    V-Pred
                  </span>
                )}
                {isCheckpoint &&
                  model.lineage_indicators &&
                  model.lineage_indicators.length > 0 && (
                    <span
                      className="rounded-[1px] border border-[#fcee0a]/55 bg-[#fcee0a]/12 px-1.5 py-0.5 font-mono text-[0.6875rem] text-[#fcee0a]"
                      title={`Lineage: ${model.lineage_indicators.join(", ")}`}
                    >
                      {model.lineage_indicators[0]}
                    </span>
                  )}
                <span className="ms-oled rounded-[1px] px-1.5 py-0.5 font-mono text-[0.6875rem] tabular-nums text-[#f3f7fa]">
                  {dtype}
                </span>
                {model.sharded && (
                  <span className="rounded-[1px] border border-amber-400/55 bg-amber-500/15 px-1.5 py-0.5 font-mono text-[0.6875rem] text-amber-200">
                    {model.shard_paths.length} shards
                  </span>
                )}
                {isInvalid && (
                  <span
                    className="rounded-[1px] border border-[#ff3b5c]/65 bg-[#ff3b5c]/20 px-1.5 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-[#ff93a6]"
                    title={model.error ?? "Invalid file"}
                  >
                    Invalid
                  </span>
                )}
              </div>

              <div className="mt-2 flex items-center justify-between gap-1.5 border-t border-[#ff4d54]/20 pt-2">
                <span
                  className="truncate font-mono text-[0.6875rem] tabular-nums text-[#a67884]"
                  title={`${model.path}\nFolder: ${folderPath}`}
                >
                  {model.key_count > 0 ? `${String(model.key_count)} tensors` : model.file_format.toUpperCase()}
                </span>
                {activeView === "dag" && isMergeable ? (
                  <button
                    type="button"
                    data-testid={`add-dag-${displayName}`}
                    onClick={() => {
                      playSound("slotAssign");
                      addDagModelNode(model);
                    }}
                    className={`cursor-pointer rounded-[1px] border px-2 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-wider transition-colors ${
                      isAdapter
                        ? "border-amber-400/70 bg-amber-500/18 text-amber-100 hover:bg-amber-500/32"
                        : "border-[#5ef6ff]/70 bg-[#5ef6ff]/14 text-[#5ef6ff] hover:bg-[#5ef6ff]/26"
                    }`}
                    title={`Spawn ${displayName} onto the DAG canvas`}
                  >
                    + Add to DAG
                  </button>
                ) : isCheckpoint && model.is_valid ? (
                  <div className="flex shrink-0 items-center gap-1">
                    {(["base", "a", "b"] as const).map((slotKey) => {
                      const label = slotKey === "base" ? "Base" : slotKey.toUpperCase();
                      const hoverColor =
                        slotKey === "base"
                          ? "hover:border-[#eccfd5]/80 hover:bg-[#331622] hover:text-white"
                          : slotKey === "a"
                            ? "hover:border-[#ff4d54] hover:bg-[#ff4d54]/22 hover:text-white"
                            : "hover:border-[#5ef6ff] hover:bg-[#5ef6ff]/20 hover:text-[#5ef6ff]";
                      return (
                        <button
                          key={slotKey}
                          type="button"
                          data-testid={`assign-${slotKey}-${displayName}`}
                          onClick={() => {
                            handleAssign(slotKey, model);
                          }}
                          className={`cursor-pointer rounded-[1px] border border-[#ff4d54]/40 bg-[#12060b] px-2 py-0.5 font-mono text-[0.6875rem] font-semibold uppercase text-[#eccfd5] transition-colors ${hoverColor}`}
                          title={`Assign ${displayName} to ${label}`}
                        >
                          {label}
                        </button>
                      );
                    })}
                    <button
                      type="button"
                      data-testid={`assign-extra-${displayName}`}
                      onClick={() => {
                        playSound("slotAssign");
                        addExtraModel(model);
                      }}
                      className="cursor-pointer rounded-[1px] border border-[#ff4d54]/40 bg-[#12060b] px-2 py-0.5 font-mono text-[0.6875rem] font-bold text-[#5ef6ff] transition-colors hover:border-[#5ef6ff] hover:bg-[#5ef6ff]/20 hover:text-white"
                      title={`Add ${displayName} as extra task model`}
                    >
                      +
                    </button>
                  </div>
                ) : isAdapter && model.is_valid ? (
                  <div className="flex shrink-0 items-center gap-1">
                    <button
                      type="button"
                      data-testid={`assign-b-${displayName}`}
                      onClick={() => {
                        playSound("slotAssign");
                        addAdapterToWorkbench(model);
                      }}
                      className="cursor-pointer rounded-[1px] border border-amber-400/70 bg-amber-500/18 px-2.5 py-0.5 font-display text-[0.75rem] font-bold uppercase tracking-wider text-amber-100 transition-colors hover:bg-amber-500/32"
                      title={`Add ${displayName} to LoRA / Adapter Fold stack`}
                    >
                      + LoRA
                    </button>
                  </div>
                ) : (
                  <span className="shrink-0 font-mono text-[0.6875rem] uppercase text-[#8f5e6b]">
                    {isInvalid ? "Blocked" : "Not mergeable"}
                  </span>
                )}
              </div>
            </div>
          );
        })}

        {filteredModels.length > visibleCount && (
          <button
            type="button"
            onClick={() => {
              setVisibleCount((prev) => prev + PAGE_SIZE);
            }}
            className="ms-btn-secondary w-full cursor-pointer py-2 text-[0.75rem] font-bold uppercase"
          >
            Load more ({String(filteredModels.length - visibleCount)} remaining)
          </button>
        )}
      </div>
    </aside>
  );
}
