import { beforeEach, describe, expect, it } from "vitest";
import type { MethodSpec, ModelInspectionResult } from "../api/types.ts";
import {
  computeTopologicalDagLayout,
  normalizeRecipeDocument,
  validateDagConnection,
  wouldCreateCycle,
} from "../lib/dagGraph.ts";
import { resetCatalogStoreForTests, useCatalogStore } from "../store/catalogStore.ts";
import {
  PRIMARY_MERGE_ID,
  resetRecipeStoreForTests,
  useRecipeStore,
} from "../store/recipeStore.ts";

function makeModel(
  filename: string,
  kind: "checkpoint" | "adapter" = "checkpoint",
): ModelInspectionResult {
  return {
    path: `D:/Models/${filename}`,
    filename,
    file_format: "safetensors",
    model_kind: kind,
    adapter_format: kind === "adapter" ? "lora" : null,
    architecture_id: "sdxl",
    family: "sdxl",
    is_valid: true,
    error: null,
    size_bytes: 1_000_000,
    mtime_ns: 1_700_000_000_000,
    header_bytes_read: 4096,
    key_count: 100,
    block_count: 20,
    param_count: 10_000,
    components: ["unet"],
    dtypes: { BF16: 100 },
    variants: [],
    metadata_keys: [],
    sharded: false,
    shard_paths: [],
    sample_shapes: {},
  };
}

const SLERP_SPEC: MethodSpec = {
  id: "slerp",
  name: "SLERP",
  category: "Interpolation",
  description: "Spherical lerp",
  complexity: "Fast",
  min_inputs: 2,
  max_inputs: 2,
  supports_schedule: true,
  params: [],
};

const TIES_SPEC: MethodSpec = {
  id: "ties",
  name: "TIES-Merging",
  category: "Sparse / Task Vector",
  description: "Sparse task merge",
  complexity: "Balanced",
  min_inputs: 2,
  max_inputs: null,
  supports_schedule: true,
  supports_per_model_weights: true,
  supports_per_model_density: true,
  params: [],
};

describe("DAG graph integrity, topological layout, and store sync", () => {
  beforeEach(() => {
    resetRecipeStoreForTests("sdxl");
    resetCatalogStoreForTests();
  });

  it("blocks cyclic connections, arity overflows, and adapter type mismatches", () => {
    const store = useRecipeStore.getState();
    store.addDagModelNode(makeModel("a.safetensors"));
    store.addDagModelNode(makeModel("b.safetensors"));
    store.addDagModelNode(makeModel("c.safetensors"));
    store.addDagModelNode(makeModel("style_lora.safetensors", "adapter"));
    store.addDagMergeNode("slerp", SLERP_SPEC);

    const nodes = useRecipeStore.getState().recipe.nodes;
    const ckpts = nodes.filter((n) => n.type === "model");
    const lora = nodes.find((n) => n.type === "lora");
    const stage1 = nodes.find((n) => n.type === "merge" && n.id !== PRIMARY_MERGE_ID);
    expect(ckpts).toHaveLength(3);
    expect(lora).toBeDefined();
    expect(stage1).toBeDefined();

    if (!ckpts[0] || !ckpts[1] || !ckpts[2] || !lora || !stage1) return;

    expect(store.connectNodes(ckpts[0].id, stage1.id, "in-add", [SLERP_SPEC])).toBe(true);
    expect(store.connectNodes(ckpts[1].id, stage1.id, "in-add", [SLERP_SPEC])).toBe(true);
    expect(store.connectNodes(stage1.id, PRIMARY_MERGE_ID, "in-add", [SLERP_SPEC])).toBe(true);

    expect(
      wouldCreateCycle(useRecipeStore.getState().recipe.nodes, PRIMARY_MERGE_ID, stage1.id),
    ).toBe(true);
    expect(store.connectNodes(PRIMARY_MERGE_ID, stage1.id, "in-add", [SLERP_SPEC])).toBe(false);

    expect(store.connectNodes(ckpts[2].id, stage1.id, "in-add", [SLERP_SPEC])).toBe(false);
    expect(store.connectNodes(ckpts[2].id, stage1.id, "in-1", [SLERP_SPEC])).toBe(true);
    const updatedStage1 = useRecipeStore.getState().recipe.nodes.find((n) => n.id === stage1.id);
    expect(updatedStage1?.type === "merge" ? updatedStage1.inputs : []).toEqual([
      ckpts[0].id,
      ckpts[2].id,
    ]);

    const loraCheck = validateDagConnection(
      lora.id,
      PRIMARY_MERGE_ID,
      "in-add",
      useRecipeStore.getState().recipe.nodes,
      [SLERP_SPEC],
    );
    expect(loraCheck.valid).toBe(false);
  });

  it("computes non-overlapping topological columns in autoLayoutDag and supports undo", () => {
    const store = useRecipeStore.getState();
    store.addDagModelNode(makeModel("a.safetensors"));
    store.addDagModelNode(makeModel("b.safetensors"));
    store.addDagMergeNode("slerp", SLERP_SPEC);
    const nodes = useRecipeStore.getState().recipe.nodes;
    const ckpts = nodes.filter((n) => n.type === "model");
    const stage1 = nodes.find((n) => n.type === "merge" && n.id !== PRIMARY_MERGE_ID);
    if (!ckpts[0] || !ckpts[1] || !stage1) return;

    store.connectNodes(ckpts[0].id, stage1.id);
    store.connectNodes(ckpts[1].id, stage1.id);
    store.connectNodes(stage1.id, PRIMARY_MERGE_ID);

    const pos = computeTopologicalDagLayout(
      useRecipeStore.getState().recipe.nodes,
      PRIMARY_MERGE_ID,
    );
    const xLeaf = pos[ckpts[0].id]?.["x"] ?? 0;
    const xStage1 = pos[stage1.id]?.["x"] ?? 0;
    const xOut = pos[PRIMARY_MERGE_ID]?.["x"] ?? 0;
    expect(xStage1 - xLeaf).toBeGreaterThanOrEqual(380);
    expect(xOut - xStage1).toBeGreaterThanOrEqual(380);

    const pastBefore = useRecipeStore.getState().past.length;
    store.autoLayoutDag();
    expect(useRecipeStore.getState().past.length).toBe(pastBefore + 1);
  });

  it("preserves upstream merge input order and supports edge weights and non-output schedules", () => {
    const store = useRecipeStore.getState();
    store.addDagModelNode(makeModel("base.safetensors"));
    store.addDagModelNode(makeModel("a.safetensors"));
    store.addDagModelNode(makeModel("b.safetensors"));
    store.addDagMergeNode("slerp", SLERP_SPEC);

    const nodes = useRecipeStore.getState().recipe.nodes;
    const ckpts = nodes.filter((n) => n.type === "model");
    const stage1 = nodes.find((n) => n.type === "merge" && n.id !== PRIMARY_MERGE_ID);
    if (!ckpts[0] || !ckpts[1] || !ckpts[2] || !stage1) return;

    store.connectNodes(ckpts[1].id, stage1.id);
    store.connectNodes(ckpts[2].id, stage1.id);
    store.updateMergeNodeMethod(PRIMARY_MERGE_ID, "ties", TIES_SPEC);
    store.connectNodes(ckpts[0].id, PRIMARY_MERGE_ID);
    store.connectNodes(stage1.id, PRIMARY_MERGE_ID);

    store.setMergeInputWeight(PRIMARY_MERGE_ID, stage1.id, 0.75);
    store.setMergeInputDensity(PRIMARY_MERGE_ID, stage1.id, 0.4);
    store.setBlockWeight("IN00", 0.2, stage1.id);

    const finalNodes = useRecipeStore.getState().recipe.nodes;
    const outMerge = finalNodes.find((n) => n.id === PRIMARY_MERGE_ID);
    const s1Merge = finalNodes.find((n) => n.id === stage1.id);
    expect(outMerge?.type === "merge" ? outMerge.input_weights?.[stage1.id] : undefined).toBe(0.75);
    expect(outMerge?.type === "merge" ? outMerge.input_densities?.[stage1.id] : undefined).toBe(0.4);
    expect(s1Merge?.type === "merge" ? s1Merge.schedule.block_weights["IN00"] : undefined).toBe(0.2);

    store.setArchitecture("anima_29b", "bf16");
    const clearedS1 = useRecipeStore.getState().recipe.nodes.find((n) => n.id === stage1.id);
    expect(clearedS1?.type === "merge" ? clearedS1.schedule.block_weights : undefined).toEqual({});
  });

  it("normalizes partial JSON recipes and clears activeJobId on terminal upsert", () => {
    const partial = normalizeRecipeDocument({
      architecture_id: "sdxl",
      nodes: [],
      output_node_id: "merge_main",
    });
    expect(partial.output.filename).toBe("merged.safetensors");
    expect(partial.nodes).toHaveLength(1);
    expect(partial.nodes[0]?.type).toBe("merge");

    useRecipeStore.getState().loadRecipe(partial);
    expect(useRecipeStore.getState().selectedNodeId).toBe(partial.output_node_id);

    useCatalogStore.getState().upsertJob({
      id: "j1",
      status: "running",
      recipe: partial,
      device: "cpu",
      output_path: null,
      current_key: null,
      completed_keys: 0,
      total_keys: 10,
      percent: 0,
      eta_seconds: null,
      error: null,
      created_at: "2026-12-31T00:00:00Z",
      started_at: null,
      finished_at: null,
    });
    expect(useCatalogStore.getState().activeJobId).toBe("j1");

    useCatalogStore.getState().upsertJob({
      id: "j1",
      status: "cancelled",
      recipe: partial,
      device: "cpu",
      output_path: null,
      current_key: null,
      completed_keys: 0,
      total_keys: 10,
      percent: 0,
      eta_seconds: null,
      error: "Cancelled",
      created_at: "2026-12-31T00:00:00Z",
      started_at: null,
      finished_at: "2026-12-31T00:00:01Z",
    });
    expect(useCatalogStore.getState().activeJobId).toBeNull();
  });
});
