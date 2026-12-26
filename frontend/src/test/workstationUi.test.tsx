import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { Tooltip } from "radix-ui";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ArchProfile, BlockGroup, JobRecord, MethodSpec, ModelInspectionResult, ModelNode } from "../api/types.ts";
import { BlockEqualizerCanvas } from "../components/BlockEqualizerCanvas.tsx";
import { BlockWeightEditor } from "../components/BlockWeightEditor.tsx";
import { DiagnosticsDrawer } from "../components/DiagnosticsDrawer.tsx";
import { ExecutionDock } from "../components/ExecutionDock.tsx";
import { ModelSlotCard } from "../components/ModelSlotCard.tsx";
import { StatusBar } from "../components/StatusBar.tsx";
import { TopHeader } from "../components/TopHeader.tsx";
import { ScrubNumber } from "../components/ui/ScrubNumber.tsx";
import { SegmentedControl } from "../components/ui/SegmentedControl.tsx";
import { StudioSlider } from "../components/ui/StudioSlider.tsx";
import { StudioSwitch } from "../components/ui/StudioSwitch.tsx";
import {
  hasDraggedModel,
  MODEL_DRAG_MIME,
  readDraggedModel,
  writeDraggedModel,
} from "../lib/dragDrop.ts";
import {
  buildSmoothEqPath,
  computeBlockGroupSpans,
  interpolateStrokeIndices,
  pointerXToBlockIndex,
  pointerYToWeight,
} from "../lib/equalizerGeometry.ts";
import { computeMixBalance } from "../lib/mixBalance.ts";
import {
  clampNumber,
  formatNumericValue,
  snapToStep,
  stepDecimals,
} from "../lib/numeric.ts";
import {
  isSoundEnabled,
  playSound,
  resetSoundStateForTests,
  setSoundEnabled,
  toggleSoundEnabled,
} from "../lib/soundFx.ts";
import { useCatalogStore } from "../store/catalogStore.ts";
import {
  getSlotNode,
  resetRecipeStoreForTests,
  resolveWorkbenchSlots,
  useRecipeStore,
} from "../store/recipeStore.ts";

function makeSampleModel(overrides: Partial<ModelInspectionResult> = {}): ModelInspectionResult {
  return {
    path: "D:/Models/Checkpoints/sample_model.safetensors",
    filename: "sample_model.safetensors",
    file_format: "safetensors",
    model_kind: "checkpoint",
    adapter_format: null,
    architecture_id: "anima_29b",
    family: "anima",
    is_valid: true,
    error: null,
    size_bytes: 5_000_000_000,
    mtime_ns: 1_700_000_000_000,
    header_bytes_read: 65_536,
    key_count: 800,
    block_count: 40,
    param_count: 2_900_000_000,
    components: ["dit"],
    dtypes: { BF16: 800 },
    variants: [],
    metadata_keys: [],
    sharded: false,
    shard_paths: [],
    sample_shapes: {},
    ...overrides,
  };
}

function makeSampleArch(): ArchProfile {
  return {
    id: "anima_29b",
    name: "Anima 2.9B",
    family: "anima",
    expected_block_count: 3,
    default_output_dtype: "bf16",
    fingerprint: {
      required_key_patterns: [],
      forbidden_key_patterns: [],
      shape_invariants: [],
    },
    components: [
      { id: "dit_blocks", label: "DiT Blocks", pattern: "blocks.", default_alpha: 0.5 },
    ],
    blocks: [
      { id: "B00", label: "Block 00", pattern: "blocks.0", group: "early" },
      { id: "B01", label: "Block 01", pattern: "blocks.1", group: "mid" },
      { id: "B02", label: "Block 02", pattern: "blocks.2", group: "late" },
    ],
    protected_keys: [
      {
        id: "llm_adapter_lock",
        label: "LLM Adapter",
        pattern: "llm_adapter",
        policy: "pass_through",
        reason: "Preserve prompt alignment",
      },
    ],
    variant_detectors: [],
  };
}

function createMockDataTransfer(): DataTransfer {
  const store = new Map<string, string>();
  const dt = {
    dropEffect: "none" as DataTransfer["dropEffect"],
    effectAllowed: "uninitialized" as DataTransfer["effectAllowed"],
    get types(): readonly string[] {
      return Array.from(store.keys());
    },
    setData(format: string, data: string): void {
      store.set(format, data);
    },
    getData(format: string): string {
      return store.get(format) ?? "";
    },
  };
  return dt as unknown as DataTransfer;
}

afterEach(() => {
  cleanup();
});

describe("numeric workstation helpers", () => {
  it("clamps, snaps, and formats without negative zero drift", () => {
    expect(clampNumber(2.5, -1, 1)).toBe(1);
    expect(clampNumber(-3, -1, 1)).toBe(-1);
    expect(stepDecimals(0.05)).toBe(2);
    expect(stepDecimals(0.001)).toBe(3);
    expect(stepDecimals(1)).toBe(0);
    expect(snapToStep(-0.001, 0.05, -2, 2)).toBe(0);
    expect(Object.is(snapToStep(-0.001, 0.05, -2, 2), -0)).toBe(false);
    expect(formatNumericValue(-0, 2)).toBe("0.00");
  });
});

describe("cross-browser model drag-and-drop", () => {
  it("writes both custom MIME and text/plain fallback payloads", () => {
    const dt = createMockDataTransfer();
    const model = makeSampleModel();
    writeDraggedModel(dt, model);

    expect(dt.effectAllowed).toBe("copy");
    expect(hasDraggedModel(dt)).toBe(true);
    expect(dt.getData(MODEL_DRAG_MIME)).not.toBe("");
    expect(dt.getData("text/plain")).toContain("mergestudio-model:");
    expect(readDraggedModel(dt)?.path).toBe(model.path);
  });

  it("reads model cleanly when only text/plain survives drag transfer", () => {
    const dt = createMockDataTransfer();
    const model = makeSampleModel({ filename: "fallback_lora.safetensors", model_kind: "adapter" });
    dt.setData("text/plain", `mergestudio-model:${JSON.stringify(model)}`);

    expect(hasDraggedModel(dt)).toBe(true);
    const parsed = readDraggedModel(dt);
    expect(parsed?.filename).toBe("fallback_lora.safetensors");
    expect(parsed?.model_kind).toBe("adapter");
  });
});

describe("undoable resetWorkspace", () => {
  beforeEach(() => {
    resetRecipeStoreForTests("anima_29b");
  });

  it("snapshots previous recipe onto past so Ctrl+Z restores slots immediately", () => {
    const modelA = makeSampleModel({ filename: "base_anima.safetensors" });
    useRecipeStore.getState().setSlotModel("a", modelA);
    expect(getSlotNode(useRecipeStore.getState().recipe, "a")?.path).toBe(modelA.path);

    useRecipeStore.getState().resetWorkspace();
    expect(getSlotNode(useRecipeStore.getState().recipe, "a")).toBeUndefined();
    expect(useRecipeStore.getState().past.length).toBeGreaterThan(0);

    useRecipeStore.getState().undo();
    expect(getSlotNode(useRecipeStore.getState().recipe, "a")?.path).toBe(modelA.path);
  });
});

describe("Studio UI primitives", () => {
  it("ScrubNumber supports keyboard stepping, inline typing, and Alt+Click reset", () => {
    const onChange = vi.fn<(next: number) => void>();
    render(
      <ScrubNumber
        value={0.5}
        min={-2}
        max={2}
        step={0.05}
        defaultValue={1.0}
        ariaLabel="Weight"
        dataTestId="scrub-weight"
        onChange={onChange}
      />,
    );

    const spin = screen.getByTestId("scrub-weight");
    fireEvent.keyDown(spin, { key: "ArrowUp" });
    expect(onChange).toHaveBeenLastCalledWith(0.55);

    fireEvent.pointerDown(spin, { button: 0, altKey: true, pointerId: 1, clientX: 50 });
    expect(onChange).toHaveBeenLastCalledWith(1.0);

    fireEvent.pointerDown(spin, { button: 0, pointerId: 2, clientX: 100 });
    fireEvent.pointerMove(spin, { button: 0, pointerId: 2, clientX: 120 });
    fireEvent.pointerUp(spin, { button: 0, pointerId: 2, clientX: 120 });
    expect(onChange.mock.calls.at(-1)?.[0]).toBeGreaterThan(0.5);

    fireEvent.keyDown(spin, { key: "Enter" });
    const input = screen.getByLabelText("Weight");
    fireEvent.change(input, { target: { value: "-0.35" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onChange).toHaveBeenLastCalledWith(-0.35);
  });

  it("StudioSwitch toggles checked state and displays OFF/ON state indicator", () => {
    const onCheckedChange = vi.fn<(checked: boolean) => void>();
    render(
      <StudioSwitch
        checked={false}
        onCheckedChange={onCheckedChange}
        label="Preserve Base LLM Adapter"
        dataTestId="test-switch"
      />,
    );

    const toggle = screen.getByTestId("test-switch");
    expect(toggle.getAttribute("data-state")).toBe("unchecked");
    expect(screen.getByText("OFF")).toBeInTheDocument();
    fireEvent.click(toggle);
    expect(onCheckedChange).toHaveBeenCalledWith(true);
  });

  it("SegmentedControl switches active radio option", () => {
    const onValueChange = vi.fn<(next: "exact" | "interpolate") => void>();
    render(
      <SegmentedControl
        ariaLabel="Depth Map"
        value="exact"
        onValueChange={onValueChange}
        options={[
          { value: "exact", label: "Exact", dataTestId: "seg-exact" },
          { value: "interpolate", label: "Interpolate", dataTestId: "seg-interp" },
        ]}
      />,
    );

    expect(screen.getByTestId("seg-exact").getAttribute("aria-checked")).toBe("true");
    fireEvent.click(screen.getByTestId("seg-interp"));
    expect(onValueChange).toHaveBeenCalledWith("interpolate");
  });
});

describe("MergeStudio Workbench instruments & bug regressions", () => {
  it("computeMixBalance normalizes task-vector shares and flags negative weights", () => {
    const base: ModelNode = { id: "base", type: "model", path: "base.safetensors", weight: 1 };
    const mA: ModelNode = { id: "a", type: "model", path: "a.safetensors", weight: 1.5 };
    const mB: ModelNode = { id: "b", type: "model", path: "b.safetensors", weight: -0.5 };

    const summary = computeMixBalance({
      methodId: "dare_ties",
      defaultAlpha: 1.0,
      normalize: true,
      baseNode: base,
      modelANode: mA,
      modelBNode: mB,
      extraNodes: [],
    });

    expect(summary.mode).toBe("task_vector");
    expect(summary.hasNegative).toBe(true);
    expect(summary.segments).toHaveLength(2);
    expect(summary.segments[0]?.percent).toBeCloseTo(75, 1);
    expect(summary.segments[1]?.percent).toBeCloseTo(25, 1);
    expect(summary.segments[1]?.tone).toBe("rose");
  });

  it("equalizerGeometry maps pointer coordinates, interpolates fast sweeps, and builds spline paths", () => {
    expect(pointerYToWeight(16, 16, 198, 0, 1, 0.01)).toBe(1);
    expect(pointerYToWeight(198, 16, 198, 0, 1, 0.01)).toBe(0);
    expect(pointerXToBlockIndex(42, 42, 986, 40)).toBe(0);
    expect(pointerXToBlockIndex(985, 42, 986, 40)).toBe(39);

    const stroke = interpolateStrokeIndices(2, 0.2, 5, 0.8, 0, 1, 0.01);
    expect(stroke).toEqual([
      { index: 3, weight: 0.4 },
      { index: 4, weight: 0.6 },
      { index: 5, weight: 0.8 },
    ]);

    const path = buildSmoothEqPath(
      [
        { x: 10, y: 100 },
        { x: 50, y: 40 },
        { x: 90, y: 80 },
      ],
      16,
      198,
    );
    expect(path.startsWith("M 10.00 100.00 C ")).toBe(true);

    const blocks: BlockGroup[] = [
      { id: "B00", label: "Block 00", pattern: "blocks.0", group: "early" },
      { id: "B01", label: "Block 01", pattern: "blocks.1", group: "early" },
      { id: "B02", label: "Block 02", pattern: "blocks.2", group: "late" },
    ];
    expect(computeBlockGroupSpans(blocks)).toEqual([
      { group: "early", startIndex: 0, endIndex: 1 },
      { group: "late", startIndex: 2, endIndex: 2 },
    ]);
  });

  it("BlockEqualizerCanvas commits painted weights on pointer release", () => {
    const blocks: BlockGroup[] = [
      { id: "B00", label: "Block 00", pattern: "blocks.0", group: "early" },
      { id: "B01", label: "Block 01", pattern: "blocks.1", group: "mid" },
      { id: "B02", label: "Block 02", pattern: "blocks.2", group: "late" },
    ];
    const onCommit = vi.fn<(weights: Record<string, number>) => void>();
    const onResetAll = vi.fn<() => void>();

    render(
      <BlockEqualizerCanvas
        blocks={blocks}
        blockWeights={{}}
        defaultAlpha={0.5}
        minAlpha={0}
        maxAlpha={1}
        shortLabel="α"
        onCommitBlockWeights={onCommit}
        onResetAll={onResetAll}
      />,
    );

    const svg = screen.getByLabelText("Interactive graphic block equalizer");
    vi.spyOn(svg, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      width: 1000,
      height: 228,
      right: 1000,
      bottom: 228,
      toJSON: () => ({}),
    });

    fireEvent.pointerDown(svg, { button: 0, pointerId: 1, clientX: 200, clientY: 60 });
    fireEvent.pointerMove(svg, { button: 0, pointerId: 1, clientX: 850, clientY: 160 });
    fireEvent.pointerUp(svg, { button: 0, pointerId: 1, clientX: 850, clientY: 160 });

    expect(onCommit).toHaveBeenCalledTimes(1);
    const committed = onCommit.mock.calls[0]?.[0];
    expect(committed).toBeDefined();
    expect(committed?.["B00"]).toBeGreaterThan(0.5);
    expect(committed?.["B02"]).toBeLessThan(0.5);
  });

  it("BlockWeightEditor starts collapsed with live curve preview and expands on click", () => {
    resetRecipeStoreForTests("anima_29b");
    const arch = makeSampleArch();

    const { container } = render(
      <BlockWeightEditor
        activeArch={arch}
        methodId="weighted_sum"
        defaultAlpha={0.5}
        blockWeights={{}}
        componentWeights={{}}
        overrideProtectedKeys={false}
        allowRescaledFp16={false}
        preserveBaseLlmAdapter
      />,
    );

    expect(screen.getByLabelText("Block weight curve preview")).toBeInTheDocument();
    expect(screen.queryByTestId("block-sliders-drawer")).toBeNull();
    expect(container.querySelectorAll('select, input[type="checkbox"], input[type="number"]')).toHaveLength(0);

    fireEvent.click(screen.getByTestId("equalizer-expand-toggle"));
    expect(screen.getByTestId("block-sliders-drawer")).toBeInTheDocument();
    expect(screen.getByTestId("block-eq-canvas")).toBeInTheDocument();
  });

  it("StudioSlider renders arrow steppers, legible ticks, and ScrubNumber with zero native numeric inputs", () => {
    const onChange = vi.fn<(next: number) => void>();
    const { container } = render(
      <StudioSlider
        label="Global Weight (α)"
        value={0.5}
        min={0}
        max={1}
        step={0.05}
        defaultValue={0.5}
        accent="cyan"
        showNumericInput
        onChange={onChange}
      />,
    );

    expect(screen.getByRole("slider")).toBeInTheDocument();
    expect(screen.getByRole("spinbutton")).toBeInTheDocument();
    expect(screen.getByText("0.00")).toBeInTheDocument();
    expect(screen.getByText("1.00")).toBeInTheDocument();
    expect(container.querySelectorAll('select, input[type="checkbox"], input[type="number"]')).toHaveLength(0);

    fireEvent.click(screen.getByLabelText("Increase Global Weight (α)"));
    expect(onChange).toHaveBeenLastCalledWith(0.55);

    fireEvent.click(screen.getByLabelText("Decrease Global Weight (α)"));
    expect(onChange).toHaveBeenLastCalledWith(0.45);
  });

  it("ModelSlotCard mounts its model dropdown via Radix Portal outside card stacking context", () => {
    const onAssign = vi.fn<(model: ModelInspectionResult) => void>();
    const onClear = vi.fn<() => void>();
    const model = makeSampleModel({ filename: "JANIMA_V1.safetensors" });

    render(
      <Tooltip.Provider>
        <ModelSlotCard
          slotLabel="Model A"
          slotKey="a"
          accent="indigo"
          architectureId="anima_29b"
          activeArch={makeSampleArch()}
          assignedNode={undefined}
          models={[model]}
          onAssign={onAssign}
          onClear={onClear}
        />
      </Tooltip.Provider>,
    );

    fireEvent.click(screen.getByTestId("slot-picker-toggle-a"));
    const dropdown = screen.getByTestId("slot-dropdown-a");
    const slotCard = screen.getByTestId("slot-card-a");

    // Portal-mounted dropdown must NOT be a DOM child of slotCard (prevents MixBalanceMeter overlap)
    expect(slotCard.contains(dropdown)).toBe(false);
    fireEvent.click(screen.getByText("JANIMA_V1.safetensors"));
    expect(onAssign).toHaveBeenCalledWith(model);
  });
});
describe("v13 regressions: slot persistence, action guards, polish, and soundFx", () => {
  beforeEach(() => {
    resetRecipeStoreForTests("anima_29b");
    resetSoundStateForTests(true);
    useCatalogStore.setState({ jobs: [], models: [] });
  });

  it("keeps explicit Model A and Model B slot assignments when Base is empty under 3-input methods", () => {
    const dareTiesSpec: MethodSpec = {
      id: "dare_ties",
      name: "DARE-TIES",
      category: "Sparse / Task Vector",
      description: "Task-vector sparse merge",
      complexity: "Balanced",
      min_inputs: 3,
      max_inputs: null,
      supports_schedule: true,
      supports_per_model_weights: true,
      supports_per_model_density: true,
      params: [],
    };
    const modelA = makeSampleModel({
      path: "D:/Models/Checkpoints/nova_anime.safetensors",
      filename: "nova_anime.safetensors",
    });
    const modelB = makeSampleModel({
      path: "D:/Models/Checkpoints/nova_furry.safetensors",
      filename: "nova_furry.safetensors",
    });

    useRecipeStore.getState().setMethod("dare_ties", dareTiesSpec);
    useRecipeStore.getState().setSlotModel("a", modelA);
    let slots = resolveWorkbenchSlots(useRecipeStore.getState().recipe);
    expect(slots.base).toBeUndefined();
    expect(slots.a?.path).toBe(modelA.path);
    expect(slots.b).toBeUndefined();

    useRecipeStore.getState().setSlotModel("b", modelB);
    slots = resolveWorkbenchSlots(useRecipeStore.getState().recipe);
    expect(slots.base).toBeUndefined();
    expect(slots.a?.path).toBe(modelA.path);
    expect(slots.b?.path).toBe(modelB.path);
  });

  it("ExecutionDock and DiagnosticsDrawer enforce mutual-exclusion busy guards", () => {
    const modelA = makeSampleModel({ path: "D:/Models/Checkpoints/a.safetensors", filename: "a.safetensors" });
    const modelB = makeSampleModel({ path: "D:/Models/Checkpoints/b.safetensors", filename: "b.safetensors" });
    const base = makeSampleModel({ path: "D:/Models/Checkpoints/base.safetensors", filename: "base.safetensors" });
    useRecipeStore.getState().setSlotModel("base", base);
    useRecipeStore.getState().setSlotModel("a", modelA);
    useRecipeStore.getState().setSlotModel("b", modelB);
    useRecipeStore.getState().setCompatibilityReport({
      status: "ok",
      architecture_id: "anima_29b",
      errors: [],
      warnings: [],
      issues: [],
    });

    const weightedSumSpec: MethodSpec = {
      id: "weighted_sum",
      name: "Weighted Sum",
      category: "Interpolation",
      description: "Linear interpolation",
      complexity: "Fast",
      min_inputs: 2,
      max_inputs: 2,
      supports_schedule: true,
      params: [],
    };

    // Dry-run in progress disables Validate and Execute
    useRecipeStore.getState().setDryRunning(true);
    const { rerender } = render(
      <Tooltip.Provider>
        <ExecutionDock
          activeArch={makeSampleArch()}
          activeMethod={weightedSumSpec}
          submitting={false}
          onValidate={() => undefined}
          onExecute={() => undefined}
        />
      </Tooltip.Provider>,
    );
    expect(screen.getByTestId("validate-recipe-button")).toBeDisabled();
    expect(screen.getByTestId("execute-merge-button")).toBeDisabled();

    // Active running job disables Execute Merge and displays Merge Active
    const runningJob: JobRecord = {
      id: "job-1",
      status: "running",
      recipe: useRecipeStore.getState().recipe,
      device: "cuda",
      output_path: null,
      current_key: null,
      completed_keys: 10,
      total_keys: 100,
      percent: 10,
      eta_seconds: 30,
      error: null,
      created_at: "2026-12-25T12:00:00Z",
      started_at: "2026-12-25T12:00:01Z",
      finished_at: null,
    };
    act(() => {
      useRecipeStore.getState().setDryRunning(false);
      useCatalogStore.setState({ jobs: [runningJob] });
    });
    rerender(
      <Tooltip.Provider>
        <ExecutionDock
          activeArch={makeSampleArch()}
          activeMethod={weightedSumSpec}
          submitting={false}
          onValidate={() => undefined}
          onExecute={() => undefined}
        />
      </Tooltip.Provider>,
    );
    const execBtn = screen.getByTestId("execute-merge-button");
    expect(execBtn).toBeDisabled();
    expect(execBtn).toHaveTextContent("Merge Active");

    cleanup();

    // DiagnosticsDrawer disables Dry-Run during validation and Cosine Analysis during active job
    useRecipeStore.getState().setValidating(true);
    render(<DiagnosticsDrawer />);
    expect(screen.getByTestId("run-dry-run-button")).toBeDisabled();
    expect(screen.getByTestId("analyze-cosine-button")).toBeDisabled();
  });

  it("TopHeader renders geometric BrandMark, subtitle-free title, ARCH label, unnumbered tabs, and sound toggle", () => {
    render(
      <Tooltip.Provider>
        <TopHeader
          architectures={[makeSampleArch()]}
          onPreviewClick={() => undefined}
          onNotice={() => undefined}
        />
      </Tooltip.Provider>,
    );

    expect(screen.getByTestId("brand-mark")).toBeInTheDocument();
    expect(screen.getByText("MergeStudio")).toBeInTheDocument();
    expect(screen.queryByText(/FP32 \/\/ STREAMING WORKBENCH/i)).toBeNull();
    expect(screen.queryByText(/2077/i)).toBeNull();
    expect(screen.getByText("ARCH")).toBeInTheDocument();
    expect(screen.queryByText("RIG")).toBeNull();
    expect(screen.queryByTestId("backend-health-status")).toBeNull();
    expect(screen.getByTestId("view-toggle-workbench")).toHaveTextContent("Workbench");
    expect(screen.getByTestId("view-toggle-workbench").textContent).not.toContain("1");
    expect(screen.getByTestId("view-toggle-dag")).toHaveTextContent("DAG");
    expect(screen.getByTestId("view-toggle-dag").textContent).not.toContain("2");

    const soundBtn = screen.getByTestId("toggle-sound-button");
    expect(soundBtn).toHaveAttribute("aria-pressed", "true");
    fireEvent.click(soundBtn);
    expect(isSoundEnabled()).toBe(false);
    expect(soundBtn).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(soundBtn);
    expect(isSoundEnabled()).toBe(true);
    expect(soundBtn).toHaveAttribute("aria-pressed", "true");
  });

  it("StatusBar renders LINK: ACTIVE, GPU name, MECHA version, and active architecture in the bottom bar", () => {
    render(
      <Tooltip.Provider>
        <StatusBar
          health={{
            state: "online",
            health: {
              status: "ok",
              cuda_available: true,
              gpu_name: "NVIDIA GeForce RTX 4070 Ti",
              sd_mecha_version: "1.2.0",
              output_dir: "D:/MergeStudio/outputs",
              temp_dir: "D:/MergeStudio/.runtime/tmp",
              data_dir: "D:/MergeStudio/.runtime/data",
              default_device: "cuda",
              default_threads: null,
            },
          }}
          architectureName="Anima 2.9B"
        />
      </Tooltip.Provider>,
    );

    expect(screen.getByTestId("bottom-status-bar")).toBeInTheDocument();
    expect(screen.getByTestId("backend-health-status")).toBeInTheDocument();
    expect(screen.getByText("LINK: ACTIVE")).toBeInTheDocument();
    expect(screen.getByText("GPU: RTX 4070 Ti")).toBeInTheDocument();
    expect(screen.getByText("MECHA v1.2.0")).toBeInTheDocument();
    expect(screen.getByText("Anima 2.9B")).toBeInTheDocument();
  });

  it("soundFx synthesizes cues via Web Audio when unmuted and suppresses audio when muted", () => {
    const startSpy = vi.fn<() => void>();
    const stopSpy = vi.fn<() => void>();
    const connectSpy = vi.fn<() => void>();

    class MockAudioContext {
      currentTime = 0;
      state: AudioContextState = "running";
      destination = {} as AudioDestinationNode;
      resume = vi.fn<() => Promise<void>>().mockResolvedValue(undefined);
      createOscillator = vi.fn(() => ({
        type: "sine",
        frequency: {
          setValueAtTime: vi.fn(),
          exponentialRampToValueAtTime: vi.fn(),
        },
        connect: connectSpy,
        start: startSpy,
        stop: stopSpy,
      }));
      createGain = vi.fn(() => ({
        gain: {
          setValueAtTime: vi.fn(),
          linearRampToValueAtTime: vi.fn(),
          exponentialRampToValueAtTime: vi.fn(),
        },
        connect: connectSpy,
      }));
    }

    const origAudio = globalThis.AudioContext;
    Object.defineProperty(globalThis, "AudioContext", {
      value: MockAudioContext,
      configurable: true,
      writable: true,
    });

    try {
      resetSoundStateForTests(true);
      expect(playSound("execute", { force: true })).toBe(true);
      expect(startSpy).toHaveBeenCalledTimes(3);
      expect(stopSpy).toHaveBeenCalledTimes(3);

      startSpy.mockClear();
      setSoundEnabled(false);
      expect(playSound("click")).toBe(false);
      expect(startSpy).not.toHaveBeenCalled();

      expect(toggleSoundEnabled()).toBe(true);
      expect(startSpy).toHaveBeenCalled();
    } finally {
      Object.defineProperty(globalThis, "AudioContext", {
        value: origAudio,
        configurable: true,
        writable: true,
      });
      resetSoundStateForTests(true);
    }
  });

  it("TopHeader defaults UI scale to 100% even on wide (>= 2100px) displays when unset", () => {
    window.localStorage.removeItem("mergestudio_ui_scale");
    const origInnerWidth = window.innerWidth;
    Object.defineProperty(window, "innerWidth", {
      value: 2560,
      configurable: true,
      writable: true,
    });
    try {
      render(
        <Tooltip.Provider>
          <TopHeader
            architectures={[makeSampleArch()]}
            onPreviewClick={() => undefined}
            onNotice={() => undefined}
          />
        </Tooltip.Provider>,
      );
      expect(screen.getByTestId("ui-scale-select")).toHaveTextContent("100%");
      expect(document.documentElement.style.fontSize).toBe("100%");
    } finally {
      Object.defineProperty(window, "innerWidth", {
        value: origInnerWidth,
        configurable: true,
        writable: true,
      });
    }
  });

  it("recipeStore hydrates backend default device/threads, respects user edits, and preserves defaults on reset", () => {
    const store = useRecipeStore.getState();
    expect(store.recipe.compute.device).toBe("auto");

    store.applyBackendComputeDefaults({ device: "cuda", threads: 8 });
    expect(useRecipeStore.getState().recipe.compute).toEqual({ device: "cuda", threads: 8 });

    // Manual user override must not be clobbered by subsequent health refreshes.
    useRecipeStore.getState().setComputeConfig({ device: "cpu" });
    useRecipeStore.getState().applyBackendComputeDefaults({ device: "cuda", threads: 8 });
    expect(useRecipeStore.getState().recipe.compute).toEqual({ device: "cpu", threads: 8 });

    // Resetting the workspace restores the backend-configured defaults.
    useRecipeStore.getState().resetWorkspace();
    expect(useRecipeStore.getState().recipe.compute).toEqual({ device: "cuda", threads: 8 });
  });
});
