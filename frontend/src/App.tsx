import { Activity, Layers, Workflow, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { Group, Panel, useDefaultLayout } from "react-resizable-panels";
import { submitJob, validateRecipe } from "./api/client.ts";
import { DiagnosticsDrawer } from "./components/DiagnosticsDrawer.tsx";
import { ExecutionDock } from "./components/ExecutionDock.tsx";
import { GuidedWorkbench } from "./components/GuidedWorkbench.tsx";
import { JobQueuePanel } from "./components/JobQueuePanel.tsx";
import { ModelLibraryPanel } from "./components/ModelLibraryPanel.tsx";
import { StatusBar } from "./components/StatusBar.tsx";
import { TopHeader } from "./components/TopHeader.tsx";
import { DagEditor } from "./components/dag/DagEditor.tsx";
import { DagNodeInspector } from "./components/dag/DagNodeInspector.tsx";
import { PreviewGridModal } from "./components/preview/PreviewGridModal.tsx";
import { ResizeHandle } from "./components/ui/ResizeHandle.tsx";
import { useArchitectures } from "./hooks/useArchitectures.ts";
import { useBackendHealth } from "./hooks/useBackendHealth.ts";
import { useJobStream } from "./hooks/useJobStream.ts";
import { useMethods } from "./hooks/useMethods.ts";
import { safeLayoutStorage } from "./lib/layoutStorage.ts";
import { playSound } from "./lib/soundFx.ts";
import { useCatalogStore } from "./store/catalogStore.ts";
import { getPrimaryMergeNode, useRecipeStore } from "./store/recipeStore.ts";

function getViewportWidth(): number {
  return typeof window !== "undefined" ? window.innerWidth : 1600;
}

export default function App() {
  const health = useBackendHealth();
  const { architectures } = useArchitectures();
  const { methods } = useMethods();

  const loadModels = useCatalogStore((s) => s.loadModels);
  const loadJobs = useCatalogStore((s) => s.loadJobs);
  const upsertJob = useCatalogStore((s) => s.upsertJob);
  const activeJobId = useCatalogStore((s) => s.activeJobId);
  const activeJobCount = useCatalogStore(
    (s) =>
      s.jobs.filter(
        (j) => j.status === "queued" || j.status === "running" || j.status === "validating",
      ).length,
  );

  const recipe = useRecipeStore((s) => s.recipe);
  const compatibilityReport = useRecipeStore((s) => s.compatibilityReport);
  const activeView = useRecipeStore((s) => s.activeView);
  const undo = useRecipeStore((s) => s.undo);
  const redo = useRecipeStore((s) => s.redo);
  const setCompatibilityReport = useRecipeStore((s) => s.setCompatibilityReport);
  const setValidating = useRecipeStore((s) => s.setValidating);
  const setValidationError = useRecipeStore((s) => s.setValidationError);
  const applyBackendComputeDefaults = useRecipeStore((s) => s.applyBackendComputeDefaults);

  const [viewportWidth, setViewportWidth] = useState<number>(getViewportWidth);
  const [libraryOpen, setLibraryOpen] = useState<boolean>(() => getViewportWidth() >= 1024);
  const [inspectorOpen, setInspectorOpen] = useState<boolean>(() => getViewportWidth() >= 1320);

  const [inspectorTab, setInspectorTab] = useState<"node" | "diagnostics" | "jobs">("diagnostics");
  const [submitting, setSubmitting] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [previewOpen, setPreviewOpen] = useState(false);

  const isDrawerLayout = viewportWidth < 1180;

  const panelIds = useMemo(() => {
    const ids: string[] = [];
    if (libraryOpen) ids.push("library");
    ids.push("stage");
    if (inspectorOpen) ids.push("inspector");
    return ids;
  }, [libraryOpen, inspectorOpen]);

  const { defaultLayout, onLayoutChanged } = useDefaultLayout({
    id: "mergestudio-workspace-v1",
    panelIds,
    storage: safeLayoutStorage,
  });

  useJobStream(activeJobId);

  useEffect(() => {
    void loadModels();
    void loadJobs();
  }, [loadModels, loadJobs]);

  const backendDefaultDevice =
    health.state === "online" ? health.health.default_device : undefined;
  const backendDefaultThreads =
    health.state === "online" ? health.health.default_threads : undefined;

  useEffect(() => {
    if (backendDefaultDevice === undefined && backendDefaultThreads === undefined) {
      return;
    }
    applyBackendComputeDefaults({
      device: backendDefaultDevice ?? "auto",
      threads: backendDefaultThreads ?? null,
    });
  }, [backendDefaultDevice, backendDefaultThreads, applyBackendComputeDefaults]);

  useEffect(() => {
    if (activeView === "workbench" && inspectorTab === "node") {
      setInspectorTab("diagnostics");
    }
  }, [activeView, inspectorTab]);

  useEffect(() => {
    const onResize = () => {
      const nextW = window.innerWidth;
      setViewportWidth(nextW);
      if (nextW < 1024) {
        setLibraryOpen(false);
        setInspectorOpen(false);
      } else if (nextW < 1320) {
        setInspectorOpen(false);
      }
    };
    window.addEventListener("resize", onResize);
    return () => {
      window.removeEventListener("resize", onResize);
    };
  }, []);

  // Global keyboard shortcuts for Undo / Redo
  useEffect(() => {
    const onKeyDown = (evt: KeyboardEvent) => {
      const target = evt.target;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement
      ) {
        return;
      }
      if ((evt.metaKey || evt.ctrlKey) && evt.key.toLowerCase() === "z") {
        evt.preventDefault();
        if (evt.shiftKey) {
          redo();
        } else {
          undo();
        }
      } else if ((evt.metaKey || evt.ctrlKey) && evt.key.toLowerCase() === "y") {
        evt.preventDefault();
        redo();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [undo, redo]);

  const activeArch = useMemo(
    () => architectures.find((arch) => arch.id === recipe.architecture_id),
    [architectures, recipe.architecture_id],
  );

  const primaryMerge = useMemo(() => getPrimaryMergeNode(recipe), [recipe]);
  const activeMethod = useMemo(
    () => methods.find((item) => item.id === (primaryMerge?.method ?? "weighted_sum")),
    [methods, primaryMerge],
  );

  const openInspectorTab = useCallback((tab: "node" | "diagnostics" | "jobs") => {
    setInspectorTab(tab);
    setInspectorOpen(true);
    if (getViewportWidth() < 1180) {
      setLibraryOpen(false);
    }
  }, []);

  const runValidation = useCallback(async () => {
    setValidating(true);
    setValidationError(null);
    setNotice(null);
    openInspectorTab("diagnostics");
    try {
      const report = await validateRecipe(recipe);
      setCompatibilityReport(report);
    } catch (err: unknown) {
      setValidationError(err instanceof Error ? err.message : "Validation request failed");
    } finally {
      setValidating(false);
    }
  }, [recipe, setCompatibilityReport, setValidating, setValidationError, openInspectorTab]);

  const handleExecute = useCallback(async () => {
    setSubmitting(true);
    setNotice(null);
    try {
      const job = await submitJob(recipe);
      upsertJob(job);
      openInspectorTab("jobs");
    } catch (err: unknown) {
      setNotice(err instanceof Error ? err.message : "Failed to start merge job");
    } finally {
      setSubmitting(false);
    }
  }, [recipe, upsertJob, openInspectorTab]);

  const inspectorBadgeCount =
    compatibilityReport && compatibilityReport.errors.length > 0
      ? compatibilityReport.errors.length
      : activeJobCount > 0
        ? activeJobCount
        : compatibilityReport
          ? compatibilityReport.warnings.length
          : 0;

  const inspectorBadgeTone: "rose" | "amber" | "cyan" | null =
    compatibilityReport && compatibilityReport.errors.length > 0
      ? "rose"
      : activeJobCount > 0
        ? "cyan"
        : compatibilityReport && compatibilityReport.warnings.length > 0
          ? "amber"
          : null;

  const centerStage =
    activeView === "workbench" ? (
      <GuidedWorkbench activeArch={activeArch} methods={methods} />
    ) : (
      <DagEditor
        activeArch={activeArch}
        methods={methods}
        onNodeSelect={() => {
          setInspectorTab("node");
          if (!isDrawerLayout) {
            setInspectorOpen(true);
          }
        }}
      />
    );

  const inspectorPanel = (
    <aside
      data-testid="right-inspector"
      className={
        isDrawerLayout
          ? "ms-animate-in absolute inset-y-0 right-0 z-40 flex h-full w-[22rem] max-w-[88vw] flex-col border-l border-[#ff4d54]/40 bg-[#13080e] shadow-2xl shadow-black/90"
          : "flex h-full w-full min-w-0 flex-col bg-[#13080e]/92"
      }
    >
      <div className="flex shrink-0 items-center gap-1 border-b border-[#ff4d54]/30 bg-[#11070c] p-1.5">
        <div
          className={`ms-well grid flex-1 gap-0.5 rounded-[1px] p-0.5 ${
            activeView === "dag" ? "grid-cols-3" : "grid-cols-2"
          }`}
        >
          {activeView === "dag" && (
            <button
              type="button"
              data-testid="inspector-tab-node"
              onClick={() => {
                playSound("tab");
                setInspectorTab("node");
              }}
              className={`flex cursor-pointer items-center justify-center gap-1.5 rounded-[1px] border py-1.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.09em] transition-all ${
                inspectorTab === "node"
                  ? "border-[#5ef6ff]/80 bg-gradient-to-r from-[#5ef6ff]/20 via-[#5ef6ff]/10 to-transparent text-[#5ef6ff] shadow-[inset_0_-2px_0_#5ef6ff]"
                  : "ms-cp-hover-beam border-transparent text-[#e28489] hover:text-[#5ef6ff]"
              }`}
            >
              <Workflow className="h-3.5 w-3.5 shrink-0" />
              <span>Node</span>
            </button>
          )}
          <button
            type="button"
            data-testid="inspector-tab-diagnostics"
            onClick={() => {
              playSound("tab");
              setInspectorTab("diagnostics");
            }}
            className={`flex cursor-pointer items-center justify-center gap-1.5 rounded-[1px] border py-1.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.09em] transition-all ${
              inspectorTab === "diagnostics"
                ? "border-[#5ef6ff]/80 bg-gradient-to-r from-[#5ef6ff]/20 via-[#5ef6ff]/10 to-transparent text-[#5ef6ff] shadow-[inset_0_-2px_0_#5ef6ff]"
                : "ms-cp-hover-beam border-transparent text-[#e28489] hover:text-[#5ef6ff]"
            }`}
          >
            <Activity className="h-3.5 w-3.5 shrink-0" />
            <span>Netscan</span>
            {compatibilityReport && compatibilityReport.errors.length > 0 && (
              <span className="rounded-[1px] border border-[#ff3b5c]/65 bg-[#ff3b5c]/20 px-1.5 py-px font-mono text-[0.6875rem] tabular-nums text-[#ff8fa3]">
                {compatibilityReport.errors.length}
              </span>
            )}
            {compatibilityReport &&
              compatibilityReport.errors.length === 0 &&
              compatibilityReport.warnings.length > 0 && (
                <span className="rounded-[1px] border border-amber-400/60 bg-amber-500/20 px-1.5 py-px font-mono text-[0.6875rem] tabular-nums text-amber-200">
                  {compatibilityReport.warnings.length}
                </span>
              )}
          </button>
          <button
            type="button"
            data-testid="inspector-tab-jobs"
            onClick={() => {
              playSound("tab");
              setInspectorTab("jobs");
            }}
            className={`flex cursor-pointer items-center justify-center gap-1.5 rounded-[1px] border py-1.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.09em] transition-all ${
              inspectorTab === "jobs"
                ? "border-[#5ef6ff]/80 bg-gradient-to-r from-[#5ef6ff]/20 via-[#5ef6ff]/10 to-transparent text-[#5ef6ff] shadow-[inset_0_-2px_0_#5ef6ff]"
                : "ms-cp-hover-beam border-transparent text-[#e28489] hover:text-[#5ef6ff]"
            }`}
          >
            <Layers className="h-3.5 w-3.5 shrink-0" />
            <span>Queue</span>
            {activeJobCount > 0 && (
              <span className="rounded-[1px] border border-[#fcee0a]/70 bg-[#fcee0a]/15 px-1.5 py-px font-mono text-[0.6875rem] tabular-nums text-[#fcee0a]">
                {activeJobCount}
              </span>
            )}
          </button>
        </div>
        {isDrawerLayout && (
          <button
            type="button"
            onClick={() => {
              setInspectorOpen(false);
            }}
            aria-label="Close inspector"
            className="flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-[1px] text-[#e28489] transition-colors hover:bg-[#5ef6ff]/15 hover:text-[#5ef6ff]"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      <div className="studio-scroll flex-1 overflow-y-auto overflow-x-hidden">
        {inspectorTab === "node" && activeView === "dag" ? (
          <DagNodeInspector activeArch={activeArch} methods={methods} />
        ) : inspectorTab === "diagnostics" ? (
          <DiagnosticsDrawer />
        ) : (
          <JobQueuePanel />
        )}
      </div>
    </aside>
  );

  return (
    <div className="ms-studio-bg flex h-screen flex-col overflow-hidden text-[#eef4f8]">
      <TopHeader
        architectures={architectures}
        libraryOpen={libraryOpen}
        inspectorOpen={inspectorOpen}
        inspectorBadgeCount={inspectorBadgeCount}
        inspectorBadgeTone={inspectorBadgeTone}
        onToggleLibrary={() => {
          setLibraryOpen((prev) => {
            const next = !prev;
            if (next && isDrawerLayout) setInspectorOpen(false);
            return next;
          });
        }}
        onToggleInspector={() => {
          setInspectorOpen((prev) => {
            const next = !prev;
            if (next && isDrawerLayout) setLibraryOpen(false);
            return next;
          });
        }}
        onPreviewClick={() => {
          setPreviewOpen(true);
        }}
        onNotice={(msg) => {
          setNotice(msg);
        }}
      />

      {notice && (
        <div className="ms-animate-in flex shrink-0 items-center justify-between border-b border-[#5ef6ff]/40 border-l-2 border-l-[#fcee0a] bg-[#1a0a12] px-4 py-1.5 font-mono text-[0.75rem] font-medium text-[#eef4f8]">
          <span>
            <span className="mr-2 font-bold text-[#fcee0a]">NET //</span>
            {notice}
          </span>
          <button
            type="button"
            onClick={() => {
              setNotice(null);
            }}
            className="flex h-6 w-6 cursor-pointer items-center justify-center rounded-[1px] text-[#e28489] transition-colors hover:bg-[#5ef6ff]/15 hover:text-[#5ef6ff]"
            aria-label="Dismiss notice"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      <main className="relative flex min-h-0 flex-1 overflow-hidden">
        {isDrawerLayout ? (
          <>
            {(libraryOpen || inspectorOpen) && (
              <div
                className="absolute inset-0 z-30 bg-black/75 backdrop-blur-[2px] transition-opacity"
                onClick={() => {
                  setLibraryOpen(false);
                  setInspectorOpen(false);
                }}
                aria-hidden="true"
              />
            )}

            {libraryOpen && (
              <div className="ms-animate-in absolute inset-y-0 left-0 z-40 flex h-full w-[21rem] max-w-[88vw] border-r border-[#ff4d54]/40 shadow-2xl shadow-black/90">
                <ModelLibraryPanel
                  activeArch={activeArch}
                  onClose={() => {
                    setLibraryOpen(false);
                  }}
                />
              </div>
            )}

            <div className="flex min-w-0 flex-1 flex-col overflow-hidden">{centerStage}</div>

            {inspectorOpen && inspectorPanel}
          </>
        ) : (
          <Group
            id="mergestudio-workspace-v1"
            orientation="horizontal"
            {...(defaultLayout !== undefined ? { defaultLayout } : {})}
            onLayoutChanged={onLayoutChanged}
            className="flex h-full min-h-0 w-full flex-1 overflow-hidden"
          >
            {libraryOpen && (
              <>
                <Panel
                  id="library"
                  defaultSize="21%"
                  minSize="15%"
                  maxSize="38%"
                  className="flex min-h-0 min-w-0 flex-col overflow-hidden"
                >
                  <ModelLibraryPanel activeArch={activeArch} />
                </Panel>
                <ResizeHandle
                  id="resize-library-stage"
                  ariaLabel="Resize Model Library panel"
                />
              </>
            )}

            <Panel
              id="stage"
              minSize="30%"
              className="flex min-h-0 min-w-0 flex-col overflow-hidden"
            >
              {centerStage}
            </Panel>

            {inspectorOpen && (
              <>
                <ResizeHandle
                  id="resize-stage-inspector"
                  ariaLabel="Resize Inspector panel"
                />
                <Panel
                  id="inspector"
                  defaultSize="22%"
                  minSize="16%"
                  maxSize="40%"
                  className="flex min-h-0 min-w-0 flex-col overflow-hidden"
                >
                  {inspectorPanel}
                </Panel>
              </>
            )}
          </Group>
        )}
      </main>

      <ExecutionDock
        activeArch={activeArch}
        activeMethod={activeMethod}
        submitting={submitting}
        onValidate={() => {
          void runValidation();
        }}
        onExecute={() => {
          void handleExecute();
        }}
        onShowDiagnostics={() => {
          openInspectorTab("diagnostics");
        }}
      />

      <StatusBar health={health} architectureName={activeArch?.name} />

      <PreviewGridModal
        open={previewOpen}
        onClose={() => {
          setPreviewOpen(false);
        }}
      />
    </div>
  );
}
