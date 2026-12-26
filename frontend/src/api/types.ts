export type CompatibilityStatus = "ok" | "warning" | "blocked";
export type PredictionType = "epsilon" | "v_prediction" | "flow_matching" | "unknown";
export type DepthMappingStrategy = "exact" | "interpolate";
export type DitTransformerMode = "merge" | "omit";
export type OutputPrefixMode = "auto" | "comfyui" | "raw";
export type DareRescaleMode = "analytical" | "l1_norm";

export interface ShapeInvariant {
  key_pattern: string;
  expected_dims: number[];
}

export interface Fingerprint {
  required_key_patterns: string[];
  forbidden_key_patterns: string[];
  shape_invariants: ShapeInvariant[];
}

export interface ComponentDef {
  id: string;
  label: string;
  pattern: string;
  default_alpha: number;
}

export interface BlockGroup {
  id: string;
  label: string;
  pattern: string;
  group: string;
}

export interface ProtectedKeyRule {
  id: string;
  label: string;
  pattern: string;
  policy: "pass_through" | "warn";
  reason: string;
}

export interface VariantDetector {
  id: string;
  label: string;
  key_patterns: string[];
  metadata_keys: string[];
  required_dtypes: string[];
  severity: "info" | "warning" | "block";
  reason: string;
}

export interface ArchProfile {
  id: string;
  name: string;
  family: string;
  expected_block_count: number;
  default_output_dtype: string;
  fingerprint: Fingerprint;
  components: ComponentDef[];
  blocks: BlockGroup[];
  protected_keys: ProtectedKeyRule[];
  variant_detectors: VariantDetector[];
}

export type ModelFileFormat = "safetensors" | "gguf" | "pickle" | "unknown";
export type ModelKind =
  | "checkpoint"
  | "adapter"
  | "vae"
  | "text_encoder"
  | "upscaler"
  | "controlnet"
  | "unknown";
export type AdapterFormat = "lora" | "loha" | "lokr" | "dora";

export interface ModelInspectionResult {
  path: string;
  filename: string;
  file_format: ModelFileFormat;
  model_kind: ModelKind;
  adapter_format: AdapterFormat | null;
  architecture_id: string | null;
  family: string | null;
  is_valid: boolean;
  error: string | null;
  size_bytes: number;
  mtime_ns: number;
  header_bytes_read: number;
  key_count: number;
  block_count: number;
  param_count: number;
  components: string[];
  dtypes: Record<string, number>;
  variants: string[];
  prediction_type?: PredictionType;
  lineage_indicators?: string[];
  metadata_keys: string[];
  sharded: boolean;
  shard_paths: string[];
  sample_shapes: Record<string, number[]>;
}

export interface CompatibilityIssue {
  code: string;
  message: string;
  node_id: string | null;
}

export interface CompatibilityReport {
  status: CompatibilityStatus;
  architecture_id: string | null;
  errors: string[];
  warnings: string[];
  issues: CompatibilityIssue[];
}

export type MethodCategory =
  | "Interpolation"
  | "Arithmetic"
  | "Sparse / Task Vector"
  | "Spectral / Frequency"
  | "Adapter";

export type ComplexityBadge = "Fast" | "Balanced" | "Heavy";

export type MethodParamValue = number | boolean | string;

export interface MethodParamSpec {
  name: string;
  label: string;
  type: "float" | "int" | "bool" | "choice";
  default: MethodParamValue;
  min: number | null;
  max: number | null;
  step: number | null;
  choices: string[] | null;
  description: string;
}

export interface MethodSpec {
  id: string;
  name: string;
  category: MethodCategory;
  description: string;
  complexity: ComplexityBadge;
  min_inputs: number;
  max_inputs: number | null;
  supports_schedule: boolean;
  supports_per_model_weights?: boolean;
  supports_per_model_density?: boolean;
  input_roles?: string[];
  params: MethodParamSpec[];
}

export interface ModelNode {
  id: string;
  type: "model";
  path: string;
  weight?: number;
  density?: number | null;
  label?: string | null;
}

export interface LoraNode {
  id: string;
  type: "lora";
  path: string;
  weight: number;
  label?: string | null;
  depth_strategy?: DepthMappingStrategy;
  target_components?: string[] | null;
}

export interface RegexOverride {
  pattern: string;
  alpha: number;
}

export interface WeightSchedule {
  default_alpha: number;
  component_weights: Record<string, number>;
  block_weights: Record<string, number>;
  regex_overrides: RegexOverride[];
}

export interface MergeNode {
  id: string;
  type: "merge";
  method: string;
  inputs: string[];
  params: Record<string, MethodParamValue>;
  input_weights?: Record<string, number>;
  input_densities?: Record<string, number>;
  schedule: WeightSchedule;
}

export type RecipeNode = ModelNode | LoraNode | MergeNode;

export interface SafetyConfig {
  override_protected_keys: boolean;
  allow_rescaled_fp16: boolean;
  allow_dequantize_inputs: boolean;
  allow_qkv_converter: boolean;
  heal_nonfinite?: boolean;
  preserve_base_llm_adapter?: boolean;
}

export type ComputeDevice = "auto" | "cuda" | "cpu";
export type OutputDtype = "bf16" | "fp16" | "fp32" | "fp8_e4m3fn" | "fp8_e5m2";

export interface ComputeConfig {
  device: ComputeDevice;
  threads: number | null;
}

export interface OutputMetadata {
  title?: string | null;
  author?: string | null;
  version?: string | null;
  license?: string | null;
  description?: string | null;
}

export interface OutputConfig {
  filename: string;
  dtype: OutputDtype;
  embed_recipe_metadata: boolean;
  replacement_vae_path?: string | null;
  allow_vae_cosine_override?: boolean;
  strip_ema?: boolean;
  dit_transformer_mode?: DitTransformerMode;
  output_prefix_mode?: OutputPrefixMode;
  metadata?: OutputMetadata;
}

export interface UILayout {
  positions: Record<string, Record<string, number>>;
}

export interface RecipeDocument {
  architecture_id: string;
  nodes: RecipeNode[];
  output_node_id: string;
  safety: SafetyConfig;
  compute: ComputeConfig;
  output: OutputConfig;
  ui_layout: UILayout;
}

export interface ExportMechaResponse {
  mecha: string;
}

export interface ImportMechaRequest {
  mecha: string;
  architecture_id?: string | null;
}

export interface BlockMetric {
  block_id: string;
  label: string;
  group: string;
  key_count: number;
  cosine_mean: number;
  cosine_min: number;
  norm_ratio_mean: number;
  norm_drift_mean: number;
  sign_conflict_ratio: number;
  zero_delta_ratio: number;
}

export interface ComponentMetric {
  component_id: string;
  label: string;
  key_count: number;
  cosine_mean: number;
  cosine_min: number;
  norm_ratio_mean: number;
  norm_drift_mean: number;
  sign_conflict_ratio: number;
  zero_delta_ratio: number;
}

export interface KeyPlanEntry {
  key: string;
  component_id: string | null;
  block_id: string | null;
  alpha: number;
  source: "protected" | "regex_override" | "block" | "component" | "default";
  protected_rule_id: string | null;
  policy: "merge" | "pass_through" | "warn";
}

export interface DryRunReport {
  compatibility: CompatibilityReport;
  total_keys: number;
  matched_keys: number;
  unmatched_keys: string[];
  protected_keys_count: number;
  estimated_peak_ram_bytes: number;
  estimated_peak_vram_bytes: number;
  estimated_output_bytes: number;
  output_disk_free_bytes: number;
  temp_disk_free_bytes: number;
  has_sufficient_disk: boolean;
  key_plan: KeyPlanEntry[];
}

export interface DiagnosticsReport {
  architecture_id: string;
  total_keys_analyzed: number;
  block_metrics: BlockMetric[];
  component_metrics: ComponentMetric[];
  unmatched_keys: string[];
  overall_cosine_mean: number;
  overall_sign_conflict_ratio: number;
  overall_zero_delta_ratio: number;
}

export type JobStatus =
  | "queued"
  | "running"
  | "validating"
  | "succeeded"
  | "failed"
  | "cancelled";

export interface JobProgressEvent {
  job_id: string;
  status: JobStatus;
  output_path: string | null;
  current_key: string | null;
  completed_keys: number;
  total_keys: number;
  percent: number;
  eta_seconds: number | null;
  message: string | null;
  timestamp: string;
}

export interface JobRecord {
  id: string;
  status: JobStatus;
  recipe: RecipeDocument;
  device: string;
  output_path: string | null;
  current_key: string | null;
  completed_keys: number;
  total_keys: number;
  percent: number;
  eta_seconds: number | null;
  error: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
}

export interface HealthResponse {
  status: string;
  cuda_available: boolean;
  gpu_name: string | null;
  sd_mecha_version: string;
  output_dir: string;
  temp_dir: string;
  data_dir: string;
  default_device?: ComputeDevice;
  default_threads?: number | null;
}

export interface ScanStatsResponse {
  cache_hits: number;
  cache_misses: number;
  sharded_groups: number;
  total_models: number;
}

export interface ScanModelsResponse {
  models: ModelInspectionResult[];
  stats: ScanStatsResponse;
}

export interface DiagnosticsRequest {
  base_path: string;
  model_a_path: string;
  model_b_path: string;
  architecture_id: string;
}

export interface PreviewStatus {
  enabled: boolean;
  reachable: boolean;
  url: string | null;
  message: string | null;
}

export type PreviewSlot = "a" | "b" | "merged";
export type PreviewLoaderMode = "auto" | "checkpoint" | "diffusion";

export interface PreviewSlotResult {
  slot: PreviewSlot;
  label: string;
  model_path: string;
  filename: string;
  url: string;
}

export interface PreviewCompareRequest {
  architecture_id: string;
  prompt: string;
  negative_prompt: string;
  model_a_path: string | null;
  model_b_path: string | null;
  merged_path: string | null;
  seed: number;
  steps: number;
  cfg: number;
  width: number | null;
  height: number | null;
  loader_mode?: PreviewLoaderMode;
  clip_name?: string | null;
  clip_type?: string | null;
  vae_name?: string | null;
}

export interface PreviewCompareResult {
  preview_id: string;
  architecture_id: string;
  prompt: string;
  negative_prompt: string;
  seed: number;
  steps: number;
  cfg: number;
  width: number;
  height: number;
  items: PreviewSlotResult[];
  created_at: string;
}
