import {
  Download,
  FileJson,
  FileText,
  LayoutGrid,
  PanelLeft,
  PanelRight,
  Redo2,
  RotateCcw,
  SlidersHorizontal,
  Undo2,
  Upload,
  Volume2,
  VolumeX,
  Workflow,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { exportRecipeMecha, importRecipeMecha } from "../api/client.ts";
import type { ArchProfile, RecipeDocument } from "../api/types.ts";
import {
  isSoundEnabled,
  playSound,
  subscribeSoundEnabled,
  toggleSoundEnabled,
} from "../lib/soundFx.ts";
import { useRecipeStore } from "../store/recipeStore.ts";
import { BrandMark } from "./BrandMark.tsx";
import {
  SegmentedControl,
  StudioPopover,
  StudioSelect,
  StudioTooltip,
  type StudioSelectOption,
} from "./ui/index.ts";

export interface TopHeaderProps {
  architectures: readonly ArchProfile[];
  libraryOpen?: boolean;
  inspectorOpen?: boolean;
  inspectorBadgeCount?: number;
  inspectorBadgeTone?: "rose" | "amber" | "cyan" | null;
  onToggleLibrary?: () => void;
  onToggleInspector?: () => void;
  onPreviewClick: () => void;
  onNotice: (message: string) => void;
}

const UI_SCALE_STORAGE_KEY = "mergestudio_ui_scale";
const UI_SCALE_OPTIONS = [90, 100, 115, 125, 140] as const;

const UI_SCALE_SELECT_OPTIONS: readonly StudioSelectOption[] = UI_SCALE_OPTIONS.map((pct) => ({
  value: String(pct),
  label: `${String(pct)}%`,
}));

function readInitialUiScale(): number {
  if (typeof window === "undefined") return 100;
  try {
    const saved = Number(window.localStorage.getItem(UI_SCALE_STORAGE_KEY));
    if (UI_SCALE_OPTIONS.includes(saved as (typeof UI_SCALE_OPTIONS)[number])) {
      return saved;
    }
  } catch {
    // Ignore storage access failures.
  }
  return window.innerWidth >= 2100 ? 115 : 100;
}

function triggerDownload(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function isRecipeDocument(value: unknown): value is RecipeDocument {
  if (typeof value !== "object" || value === null) return false;
  const obj = value as Record<string, unknown>;
  return (
    typeof obj["architecture_id"] === "string" &&
    Array.isArray(obj["nodes"]) &&
    typeof obj["output_node_id"] === "string"
  );
}

export function TopHeader({
  architectures,
  libraryOpen = true,
  inspectorOpen = true,
  inspectorBadgeCount = 0,
  inspectorBadgeTone = null,
  onToggleLibrary,
  onToggleInspector,
  onPreviewClick,
  onNotice,
}: TopHeaderProps) {
  const recipe = useRecipeStore((s) => s.recipe);
  const architectureId = useRecipeStore((s) => s.recipe.architecture_id);
  const activeView = useRecipeStore((s) => s.activeView);
  const canUndo = useRecipeStore((s) => s.past.length > 0);
  const canRedo = useRecipeStore((s) => s.future.length > 0);
  const setArchitecture = useRecipeStore((s) => s.setArchitecture);
  const setActiveView = useRecipeStore((s) => s.setActiveView);
  const loadRecipe = useRecipeStore((s) => s.loadRecipe);
  const undo = useRecipeStore((s) => s.undo);
  const redo = useRecipeStore((s) => s.redo);
  const resetWorkspace = useRecipeStore((s) => s.resetWorkspace);

  const [exportMenuOpen, setExportMenuOpen] = useState(false);
  const [busyRecipeIo, setBusyRecipeIo] = useState(false);
  const [uiScale, setUiScale] = useState<number>(readInitialUiScale);
  const soundEnabled = useSyncExternalStore(subscribeSoundEnabled, isSoundEnabled, isSoundEnabled);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    document.documentElement.style.fontSize = `${String(uiScale)}%`;
    try {
      window.localStorage.setItem(UI_SCALE_STORAGE_KEY, String(uiScale));
    } catch {
      // Ignore storage access failures.
    }
  }, [uiScale]);

  const selectedArch = architectures.find((arch) => arch.id === architectureId);

  const archOptions = useMemo<StudioSelectOption[]>(() => {
    if (architectures.length === 0) {
      return [
        {
          value: architectureId,
          label: selectedArch?.name ?? architectureId.toUpperCase(),
        },
      ];
    }
    return architectures.map((arch) => ({
      value: arch.id,
      label: arch.name,
      badge: `${String(arch.blocks.length)}B`,
    }));
  }, [architectures, architectureId, selectedArch]);

  const handleExportJson = () => {
    const stem = recipe.output.filename.replace(/\.safetensors$/i, "") || "recipe";
    triggerDownload(
      `${stem}.mergestudio.json`,
      JSON.stringify(recipe, null, 2),
      "application/json",
    );
    setExportMenuOpen(false);
    onNotice(`Exported ${stem}.mergestudio.json`);
  };

  const handleExportMecha = async () => {
    setBusyRecipeIo(true);
    setExportMenuOpen(false);
    try {
      const res = await exportRecipeMecha(recipe);
      const stem = recipe.output.filename.replace(/\.safetensors$/i, "") || "recipe";
      triggerDownload(`${stem}.mecha`, res.mecha, "text/plain;charset=utf-8");
      onNotice(`Exported ${stem}.mecha`);
    } catch (err: unknown) {
      onNotice(err instanceof Error ? err.message : "Failed to export .mecha recipe");
    } finally {
      setBusyRecipeIo(false);
    }
  };

  const handleImportFile = async (file: File) => {
    setBusyRecipeIo(true);
    try {
      const text = await file.text();
      if (file.name.toLowerCase().endsWith(".json") || text.trimStart().startsWith("{")) {
        const parsed: unknown = JSON.parse(text);
        if (!isRecipeDocument(parsed)) {
          throw new Error("File is not a valid MergeStudio recipe JSON document.");
        }
        loadRecipe(parsed);
        onNotice(`Imported recipe from ${file.name}`);
      } else {
        const imported = await importRecipeMecha({
          mecha: text,
          architecture_id: architectureId,
        });
        loadRecipe(imported);
        onNotice(`Imported .mecha recipe from ${file.name}`);
      }
    } catch (err: unknown) {
      onNotice(err instanceof Error ? err.message : "Failed to import recipe");
    } finally {
      setBusyRecipeIo(false);
    }
  };

  const badgeToneClasses =
    inspectorBadgeTone === "rose"
      ? "bg-[#ff3b5c]/22 text-[#ff93a6] border-[#ff3b5c]/70"
      : inspectorBadgeTone === "amber"
        ? "bg-amber-500/20 text-amber-200 border-amber-400/65"
        : "bg-[#fcee0a]/16 text-[#fcee0a] border-[#fcee0a]/70";

  return (
    <header className="relative z-30 flex min-h-[3.375rem] shrink-0 flex-wrap items-center justify-between gap-x-2.5 gap-y-2 border-b border-[#ff4d54]/35 bg-[#11070c]/96 px-3.5 py-1.5 shadow-[0_6px_22px_-8px_rgba(0,0,0,0.92)] backdrop-blur-md">
      <div
        className="pointer-events-none absolute inset-x-0 bottom-0 h-px bg-gradient-to-r from-[#ff4d54]/85 via-[#5ef6ff]/65 to-[#ff4d54]/45"
        aria-hidden="true"
      />

      <div className="flex min-w-0 items-center gap-2">
        {onToggleLibrary && (
          <StudioTooltip
            content={libraryOpen ? "Hide Shard Library" : "Show Shard Library"}
            side="bottom"
          >
            <button
              type="button"
              data-testid="toggle-library-button"
              onClick={onToggleLibrary}
              aria-label="Toggle Model Library"
              aria-pressed={libraryOpen}
              className={`flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-[1px] border transition-colors ${
                libraryOpen
                  ? "border-[#5ef6ff]/75 bg-[#5ef6ff]/14 text-[#5ef6ff]"
                  : "ms-btn-secondary text-[#e28489]"
              }`}
            >
              <PanelLeft className="h-4 w-4" />
            </button>
          </StudioTooltip>
        )}

        <div className="flex h-9 shrink-0 items-center gap-2.5">
          <BrandMark className="h-9 w-9 shrink-0 drop-shadow-[0_0_10px_rgba(94,246,255,0.22)]" />
          <span className="hidden items-center self-stretch font-display text-[1.75rem] leading-none font-bold uppercase tracking-[0.12em] text-[#f3f8fb] sm:inline-flex">
            MergeStudio
          </span>
        </div>
      </div>

      <div className="flex min-w-0 items-center gap-2.5">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="hidden shrink-0 font-mono text-[0.6875rem] font-bold uppercase tracking-[0.14em] text-[#ff6b70] md:inline">
            ARCH
          </span>
          <StudioSelect
            ariaLabel="Target architecture"
            dataTestId="architecture-select"
            size="md"
            options={archOptions}
            value={architectureId}
            onValueChange={(nextId) => {
              const match = architectures.find((arch) => arch.id === nextId);
              setArchitecture(nextId, match?.default_output_dtype);
            }}
            triggerClassName="min-w-[10rem] max-w-[14rem] sm:max-w-[18rem] xl:max-w-[23rem] font-display font-bold tracking-wide"
            contentClassName="min-w-[15rem]"
          />
        </div>

        <SegmentedControl
          ariaLabel="Editor Mode"
          value={activeView}
          onValueChange={setActiveView}
          options={[
            {
              value: "workbench",
              label: "Workbench",
              icon: <SlidersHorizontal className="h-3.5 w-3.5" />,
              tone: "cyan",
              dataTestId: "view-toggle-workbench",
            },
            {
              value: "dag",
              label: "DAG",
              icon: <Workflow className="h-3.5 w-3.5" />,
              tone: "cyan",
              dataTestId: "view-toggle-dag",
            },
          ]}
        />
      </div>

      <div className="flex shrink-0 items-center gap-1.5">
        <div className="hidden items-center gap-1 sm:flex">
          <span className="font-mono text-[0.6875rem] font-bold uppercase tracking-[0.12em] text-[#d67a80]">
            HUD
          </span>
          <StudioSelect
            ariaLabel="UI scale"
            dataTestId="ui-scale-select"
            size="md"
            mono
            align="end"
            options={UI_SCALE_SELECT_OPTIONS}
            value={String(uiScale)}
            onValueChange={(raw) => {
              const next = Number(raw);
              if (Number.isFinite(next)) {
                setUiScale(next);
              }
            }}
            triggerClassName="w-[4.75rem] text-[#5ef6ff] tabular-nums"
          />
        </div>

        <input
          ref={fileInputRef}
          type="file"
          accept=".json,.mecha,application/json,text/plain"
          className="hidden"
          onChange={(evt) => {
            const file = evt.target.files?.[0];
            if (file) {
              void handleImportFile(file);
            }
            evt.target.value = "";
          }}
        />

        <div className="ms-well flex items-center rounded-[1px]">
          <StudioTooltip content="Import MergeStudio JSON or .mecha recipe" side="bottom">
            <button
              type="button"
              data-testid="recipe-import-button"
              disabled={busyRecipeIo}
              onClick={() => {
                fileInputRef.current?.click();
              }}
              className="ms-cp-hover-beam flex h-8 cursor-pointer items-center gap-1.5 px-2.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] text-[#eccfd5] transition-colors hover:text-[#5ef6ff] disabled:opacity-50"
            >
              <Upload className="h-3.5 w-3.5" />
              <span className="hidden xl:inline">Import</span>
            </button>
          </StudioTooltip>
          <div className="h-4 w-px bg-[#ff4d54]/30" aria-hidden="true" />
          <StudioPopover
            open={exportMenuOpen}
            onOpenChange={setExportMenuOpen}
            side="bottom"
            align="end"
            contentClassName="w-52 p-1.5"
            trigger={
              <button
                type="button"
                data-testid="recipe-export-button"
                disabled={busyRecipeIo}
                title="Export recipe as JSON or .mecha"
                className="ms-cp-hover-beam flex h-8 cursor-pointer items-center gap-1.5 px-2.5 font-display text-[0.75rem] font-bold uppercase tracking-[0.08em] text-[#eccfd5] transition-colors hover:text-[#5ef6ff] disabled:opacity-50"
              >
                <Download className="h-3.5 w-3.5" />
                <span className="hidden xl:inline">Export</span>
              </button>
            }
          >
            <div className="space-y-0.5">
              <button
                type="button"
                onClick={handleExportJson}
                className="ms-cp-hover-beam flex w-full cursor-pointer items-center justify-between gap-2 rounded-[1px] px-2.5 py-1.5 text-left text-[0.8125rem] font-medium text-[#eef4f8] hover:text-[#5ef6ff]"
              >
                <span className="flex items-center gap-2">
                  <FileJson className="h-3.5 w-3.5 text-[#fcee0a]" />
                  Recipe JSON
                </span>
                <span className="font-mono text-[0.6875rem] text-[#fcee0a]">.json</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  void handleExportMecha();
                }}
                className="ms-cp-hover-beam flex w-full cursor-pointer items-center justify-between gap-2 rounded-[1px] px-2.5 py-1.5 text-left text-[0.8125rem] font-medium text-[#eef4f8] hover:text-[#5ef6ff]"
              >
                <span className="flex items-center gap-2">
                  <FileText className="h-3.5 w-3.5 text-[#5ef6ff]" />
                  sd-mecha Text
                </span>
                <span className="font-mono text-[0.6875rem] text-[#5ef6ff]">.mecha</span>
              </button>
            </div>
          </StudioPopover>
        </div>

        <div className="ms-well flex items-center rounded-[1px]">
          <StudioTooltip content="Undo" shortcut="Ctrl+Z" side="bottom">
            <button
              type="button"
              aria-label="Undo"
              disabled={!canUndo}
              onClick={() => {
                playSound("click");
                undo();
              }}
              className="flex h-8 w-8 cursor-pointer items-center justify-center text-[#eccfd5] transition-colors hover:bg-[#5ef6ff]/15 hover:text-[#5ef6ff] disabled:cursor-not-allowed disabled:text-[#5a343f]"
            >
              <Undo2 className="h-3.5 w-3.5" />
            </button>
          </StudioTooltip>
          <div className="h-4 w-px bg-[#ff4d54]/30" aria-hidden="true" />
          <StudioTooltip content="Redo" shortcut="Ctrl+Shift+Z" side="bottom">
            <button
              type="button"
              aria-label="Redo"
              disabled={!canRedo}
              onClick={() => {
                playSound("click");
                redo();
              }}
              className="flex h-8 w-8 cursor-pointer items-center justify-center text-[#eccfd5] transition-colors hover:bg-[#5ef6ff]/15 hover:text-[#5ef6ff] disabled:cursor-not-allowed disabled:text-[#5a343f]"
            >
              <Redo2 className="h-3.5 w-3.5" />
            </button>
          </StudioTooltip>
          <div className="h-4 w-px bg-[#ff4d54]/30" aria-hidden="true" />
          <StudioTooltip content="Restore Defaults / Reset Workspace (undoable)" shortcut="Ctrl+Z" side="bottom">
            <button
              type="button"
              data-testid="reset-workspace-button"
              aria-label="Reset Workspace"
              onClick={() => {
                playSound("slotClear");
                resetWorkspace();
              }}
              className="flex h-8 w-8 cursor-pointer items-center justify-center text-[#ff8e92] transition-colors hover:bg-[#ff3b5c]/22 hover:text-white"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </StudioTooltip>
        </div>

        <StudioTooltip
          content={soundEnabled ? "Mute UI Sound Effects" : "Enable UI Sound Effects"}
          side="bottom"
        >
          <button
            type="button"
            data-testid="toggle-sound-button"
            aria-label={soundEnabled ? "Mute UI sound effects" : "Enable UI sound effects"}
            aria-pressed={soundEnabled}
            onClick={() => {
              toggleSoundEnabled();
            }}
            className={`flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-[1px] border transition-colors ${
              soundEnabled
                ? "border-[#5ef6ff]/65 bg-[#5ef6ff]/12 text-[#5ef6ff]"
                : "ms-btn-secondary text-[#9d6f7b]"
            }`}
          >
            {soundEnabled ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
          </button>
        </StudioTooltip>

        <StudioTooltip content="ComfyUI Optics Preview Grid" side="bottom">
          <button
            type="button"
            data-testid="preview-grid-button"
            onClick={onPreviewClick}
            className="ms-btn-cyan flex h-8 cursor-pointer items-center gap-1.5 whitespace-nowrap px-2.5 text-[0.75rem] font-bold uppercase"
          >
            <LayoutGrid className="h-3.5 w-3.5" />
            <span className="hidden lg:inline">Optics</span>
          </button>
        </StudioTooltip>

        {onToggleInspector && (
          <StudioTooltip
            content={inspectorOpen ? "Hide Netscan & Queue" : "Show Netscan & Queue"}
            side="bottom"
          >
            <button
              type="button"
              data-testid="toggle-inspector-button"
              onClick={onToggleInspector}
              aria-label="Toggle Diagnostics & Jobs"
              aria-pressed={inspectorOpen}
              className={`relative flex h-8 cursor-pointer items-center gap-1.5 rounded-[1px] border px-2 transition-colors ${
                inspectorOpen
                  ? "border-[#5ef6ff]/75 bg-[#5ef6ff]/14 text-[#5ef6ff]"
                  : "ms-btn-secondary text-[#e28489]"
              }`}
            >
              <PanelRight className="h-4 w-4" />
              {inspectorBadgeCount > 0 && (
                <span
                  className={`rounded-[1px] border px-1.5 py-0.5 font-mono text-[0.6875rem] leading-none font-bold tabular-nums ${badgeToneClasses}`}
                >
                  {String(inspectorBadgeCount)}
                </span>
              )}
            </button>
          </StudioTooltip>
        )}
      </div>
    </header>
  );
}
