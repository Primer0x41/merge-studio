import type { ModelInspectionResult } from "../api/types.ts";

export const MODEL_DRAG_MIME = "application/x-mergestudio-model";
const MODEL_DRAG_TEXT_PREFIX = "mergestudio-model:";

function isDraggedModelPayload(value: unknown): value is ModelInspectionResult {
  if (typeof value !== "object" || value === null) return false;
  const obj = value as Record<string, unknown>;
  return (
    typeof obj["path"] === "string" &&
    typeof obj["filename"] === "string" &&
    typeof obj["model_kind"] === "string"
  );
}

export function writeDraggedModel(dt: DataTransfer, model: ModelInspectionResult): void {
  const serialized = JSON.stringify(model);
  dt.setData(MODEL_DRAG_MIME, serialized);
  dt.setData("text/plain", `${MODEL_DRAG_TEXT_PREFIX}${serialized}`);
  dt.effectAllowed = "copy";
}

export function hasDraggedModel(dt: DataTransfer): boolean {
  const types = Array.from(dt.types);
  return types.includes(MODEL_DRAG_MIME) || types.includes("text/plain");
}

export function readDraggedModel(dt: DataTransfer): ModelInspectionResult | null {
  let raw = dt.getData(MODEL_DRAG_MIME);
  if (!raw) {
    const plain = dt.getData("text/plain");
    if (plain.startsWith(MODEL_DRAG_TEXT_PREFIX)) {
      raw = plain.slice(MODEL_DRAG_TEXT_PREFIX.length);
    } else if (plain.trimStart().startsWith("{")) {
      raw = plain;
    }
  }
  if (!raw) return null;
  try {
    const parsed: unknown = JSON.parse(raw);
    return isDraggedModelPayload(parsed) ? parsed : null;
  } catch {
    return null;
  }
}
