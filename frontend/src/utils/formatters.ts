import type { ModelInspectionResult, ModelKind } from "../api/types.ts";

const ARCH_DISPLAY_NAMES: Record<string, string> = {
  sd15: "SD 1.5",
  sdxl: "SDXL",
  flux1: "FLUX.1",
  flux2: "FLUX.2",
  anima_2b: "Anima 2B",
  anima_29b: "Anima 2.9B",
  anima_38b: "Anima 3.8B",
  moss_image_5b: "MOSS 5B",
};

const ARCH_SHORT_NAMES: Record<string, string> = {
  sd15: "SD 1.5",
  sdxl: "SDXL",
  flux1: "FLUX.1",
  flux2: "FLUX.2",
  anima_2b: "2B",
  anima_29b: "2.9B",
  anima_38b: "3.8B",
  moss_image_5b: "5B",
};

export function getBasename(filePath: string): string {
  const parts = filePath.split(/[/\\]/);
  return parts[parts.length - 1] ?? filePath;
}

export function getParentDir(filePath: string): string {
  const lastSlash = Math.max(filePath.lastIndexOf("/"), filePath.lastIndexOf("\\"));
  if (lastSlash <= 0) {
    return filePath;
  }
  return filePath.slice(0, lastSlash);
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) {
    return "0 B";
  }
  const units = ["B", "KB", "MB", "GB", "TB"];
  const exponent = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  const scaled = bytes / Math.pow(1024, exponent);
  const unit = units[exponent] ?? "B";
  return `${scaled >= 100 ? scaled.toFixed(0) : scaled.toFixed(1)} ${unit}`;
}

export function formatEta(seconds: number | null): string | null {
  if (seconds === null || !Number.isFinite(seconds) || seconds < 0) {
    return null;
  }
  const rounded = Math.ceil(seconds);
  if (rounded < 60) {
    return `${String(rounded)}s`;
  }
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return `${String(mins)}m ${String(secs).padStart(2, "0")}s`;
}

export function getPrimaryDtype(model: ModelInspectionResult): string {
  const entries = Object.entries(model.dtypes);
  if (entries.length === 0) {
    return "—";
  }
  entries.sort((a, b) => b[1] - a[1]);
  const top = entries[0]?.[0] ?? "—";
  switch (top.toUpperCase()) {
    case "BF16":
      return "BF16";
    case "F16":
      return "FP16";
    case "F32":
      return "FP32";
    case "F8_E4M3":
      return "FP8";
    case "F8_E5M2":
      return "FP8-E5";
    case "I8":
      return "INT8";
    default:
      return top.toUpperCase();
  }
}

export function formatShortKey(key: string, maxLen = 46): string {
  if (key.length <= maxLen) {
    return key;
  }
  return `…${key.slice(key.length - (maxLen - 1))}`;
}

export function getCosineHeatColor(cosine: number): string {
  if (cosine >= 0.85) return "bg-emerald-500/18 text-emerald-200 border-emerald-400/50";
  if (cosine >= 0.5) return "bg-[#5ef6ff]/14 text-[#5ef6ff] border-[#5ef6ff]/50";
  if (cosine >= 0.15) return "bg-amber-500/18 text-amber-200 border-amber-400/50";
  return "bg-[#ff3b5c]/22 text-[#ff93a6] border-[#ff3b5c]/60";
}

export function formatArchLabel(archId: string | null): string {
  if (!archId) return "Unknown";
  return ARCH_DISPLAY_NAMES[archId] ?? archId.replace(/_/g, " ").toUpperCase();
}

export function formatShortArchLabel(archId: string | null): string {
  if (!archId) return "?";
  return ARCH_SHORT_NAMES[archId] ?? formatArchLabel(archId);
}

export function getFamilyForArchId(archId: string): string | null {
  if (archId.startsWith("anima")) return "anima";
  if (archId.startsWith("flux")) return "flux";
  if (archId.startsWith("moss")) return "moss_image";
  if (archId === "sdxl") return "sdxl";
  if (archId === "sd15") return "sd15";
  return null;
}

export function isCrossDepthAnimaAdapter(
  adapterArchId: string | null | undefined,
  activeArchId: string,
): boolean {
  if (!adapterArchId) return false;
  return (
    adapterArchId.startsWith("anima_") &&
    activeArchId.startsWith("anima_") &&
    adapterArchId !== activeArchId
  );
}

export function formatCrossDepthTag(
  adapterArchId: string | null | undefined,
  activeArchId: string,
): string | null {
  if (!isCrossDepthAnimaAdapter(adapterArchId, activeArchId) || !adapterArchId) {
    return null;
  }
  return `${formatShortArchLabel(adapterArchId)} → ${formatShortArchLabel(activeArchId)}`;
}

export function isAdapterCompatibleWithArch(
  model: ModelInspectionResult,
  architectureId: string,
  activeFamily?: string | null,
): boolean {
  if (model.model_kind !== "adapter" || !model.is_valid) return false;
  if (model.architecture_id === architectureId) return true;

  const targetFamily = activeFamily ?? getFamilyForArchId(architectureId);
  if (targetFamily === "anima" && model.family === "anima") return true;
  if (model.architecture_id === null && targetFamily !== null && model.family === targetFamily) {
    return true;
  }
  return model.architecture_id === null && model.family === null;
}

export function formatModelKindLabel(kind: ModelKind): string {
  switch (kind) {
    case "checkpoint":
      return "Checkpoint";
    case "adapter":
      return "LoRA";
    case "vae":
      return "VAE";
    case "text_encoder":
      return "Text Enc";
    case "upscaler":
      return "Upscaler";
    case "controlnet":
      return "ControlNet";
    case "unknown":
      return "Other";
  }
}

export function getModelKindBadgeClasses(kind: ModelKind): string {
  switch (kind) {
    case "adapter":
      return "border-amber-400/60 bg-amber-500/18 text-amber-200";
    case "vae":
      return "border-[#fcee0a]/60 bg-[#fcee0a]/12 text-[#fcee0a]";
    case "text_encoder":
      return "border-[#5ef6ff]/55 bg-[#5ef6ff]/12 text-[#5ef6ff]";
    case "upscaler":
      return "border-emerald-400/55 bg-emerald-500/16 text-emerald-200";
    case "controlnet":
      return "border-fuchsia-400/55 bg-fuchsia-500/16 text-fuchsia-200";
    default:
      return "border-[#ff4d54]/35 bg-[#16080f] text-[#e2b0b8]";
  }
}
