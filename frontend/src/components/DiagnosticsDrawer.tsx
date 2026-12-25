import { useState } from "react";
import { analyzeDiagnostics, dryRunRecipe } from "../api/client.ts";
import { playSound } from "../lib/soundFx.ts";
import { useCatalogStore } from "../store/catalogStore.ts";
import { getSlotNode, useRecipeStore } from "../store/recipeStore.ts";
import { suggestWeightsFromDiagnostics } from "../utils/curves.ts";
import { formatBytes, getCosineHeatColor } from "../utils/formatters.ts";

export function DiagnosticsDrawer() {
  const hasActiveJob = useCatalogStore((s) =>
    s.jobs.some((j) => j.status === "queued" || j.status === "running" || j.status === "validating"),
  );
  const recipe = useRecipeStore((s) => s.recipe);
  const compatibility = useRecipeStore((s) => s.compatibilityReport);
  const dryRunReport = useRecipeStore((s) => s.dryRunReport);
  const diagnosticsReport = useRecipeStore((s) => s.diagnosticsReport);
  const validating = useRecipeStore((s) => s.validating);
  const dryRunning = useRecipeStore((s) => s.dryRunning);
  const analyzing = useRecipeStore((s) => s.analyzing);

  const setDryRunReport = useRecipeStore((s) => s.setDryRunReport);
  const setDiagnosticsReport = useRecipeStore((s) => s.setDiagnosticsReport);
  const setDryRunning = useRecipeStore((s) => s.setDryRunning);
  const setAnalyzing = useRecipeStore((s) => s.setAnalyzing);
  const setCompatibilityReport = useRecipeStore((s) => s.setCompatibilityReport);
  const applyBlockWeights = useRecipeStore((s) => s.applyBlockWeights);

  const [actionError, setActionError] = useState<string | null>(null);

  const baseNode = getSlotNode(recipe, "base");
  const modelANode = getSlotNode(recipe, "a");
  const modelBNode = getSlotNode(recipe, "b");
  const canAnalyze = Boolean(baseNode?.path && modelANode?.path && modelBNode?.path);

  const dryRunDisabled = dryRunning || validating;
  const analyzeDisabled = !canAnalyze || analyzing || hasActiveJob;

  const handleDryRun = async () => {
    const storeState = useRecipeStore.getState();
    if (storeState.dryRunning || storeState.validating) return;
    setActionError(null);
    setDryRunning(true);
    try {
      const report = await dryRunRecipe(recipe);
      setDryRunReport(report);
      setCompatibilityReport(report.compatibility);
      playSound(
        report.compatibility.status === "blocked"
          ? "error"
          : report.compatibility.status === "warning"
            ? "validateWarn"
            : "validateOk",
      );
    } catch (err: unknown) {
      playSound("error");
      setActionError(err instanceof Error ? err.message : "Dry-run failed");
    } finally {
      setDryRunning(false);
    }
  };

  const handleAnalyze = async () => {
    if (!baseNode || !modelANode || !modelBNode) return;
    if (useRecipeStore.getState().analyzing || hasActiveJob) return;
    setActionError(null);
    setAnalyzing(true);
    try {
      const report = await analyzeDiagnostics({
        base_path: baseNode.path,
        model_a_path: modelANode.path,
        model_b_path: modelBNode.path,
        architecture_id: recipe.architecture_id,
      });
      setDiagnosticsReport(report);
      playSound("validateOk");
    } catch (err: unknown) {
      playSound("error");
      setActionError(err instanceof Error ? err.message : "Diagnostics analysis failed");
    } finally {
      setAnalyzing(false);
    }
  };

  return (
    <div data-testid="diagnostics-drawer" className="space-y-3 p-3">
      <div className="grid grid-cols-2 gap-2">
        <button
          type="button"
          data-testid="run-dry-run-button"
          disabled={dryRunDisabled}
          title={
            validating
              ? "Wait for recipe validation to finish"
              : dryRunning
                ? "Running dry-run plan…"
                : "Estimate output size, peak RAM, and key alignment"
          }
          onClick={() => {
            void handleDryRun();
          }}
          className="ms-btn-secondary cursor-pointer px-2.5 py-2 text-[0.75rem] font-bold uppercase disabled:cursor-wait disabled:opacity-50"
        >
          {dryRunning ? "Checking…" : "Run Dry-Run"}
        </button>
        <button
          type="button"
          data-testid="analyze-cosine-button"
          disabled={analyzeDisabled}
          title={
            hasActiveJob
              ? "Disabled while a merge job is active to avoid disk/RAM contention"
              : canAnalyze
                ? "Stream key-by-key cosine & sign conflict analysis"
                : "Assign Base, Model A, and Model B to analyze cosine similarity"
          }
          onClick={() => {
            void handleAnalyze();
          }}
          className="ms-btn-cyan cursor-pointer px-2.5 py-2 text-[0.75rem] font-bold uppercase disabled:cursor-not-allowed disabled:opacity-40"
        >
          {analyzing ? "Analyzing…" : "Analyze Cosine"}
        </button>
      </div>

      {actionError && (
        <div className="ms-animate-in break-words [overflow-wrap:anywhere] rounded-[1px] border border-[#ff3b5c]/65 border-l-2 border-l-[#ff3b5c] bg-[#ff3b5c]/16 px-3 py-2 text-[0.8125rem] text-[#ffb3c0]">
          {actionError}
        </div>
      )}

      {compatibility && (compatibility.errors.length > 0 || compatibility.warnings.length > 0) && (
        <div className="ms-animate-in space-y-2">
          {compatibility.errors.map((err, idx) => (
            <div
              key={`err-${String(idx)}`}
              className="select-text break-words [overflow-wrap:anywhere] rounded-[1px] border border-[#ff3b5c]/65 border-l-2 border-l-[#ff3b5c] bg-[#ff3b5c]/16 px-3 py-2 text-[0.8125rem] leading-snug text-[#ffd0d8]"
            >
              {err}
            </div>
          ))}
          {compatibility.warnings.map((warn, idx) => (
            <div
              key={`warn-${String(idx)}`}
              className="select-text break-words [overflow-wrap:anywhere] rounded-[1px] border border-amber-400/60 border-l-2 border-l-amber-400 bg-amber-500/14 px-3 py-2 text-[0.8125rem] leading-snug text-amber-100"
            >
              {warn}
            </div>
          ))}
        </div>
      )}

      {dryRunReport && (
        <div className="ms-animate-in ms-card ms-hud-brackets space-y-2.5 p-3">
          <div className="flex items-center justify-between">
            <span className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
              Dry-Run Plan
            </span>
            <span className="font-mono text-[0.75rem] font-semibold tabular-nums text-emerald-300">
              {dryRunReport.matched_keys}/{dryRunReport.total_keys} keys
            </span>
          </div>
          <div className="ms-cp-divider" aria-hidden="true" />
          <div className="grid grid-cols-2 gap-2 text-[0.75rem]">
            <div className="ms-oled rounded-[1px] px-2.5 py-2">
              <div className="font-mono text-[0.625rem] uppercase tracking-wider text-[#d4a5af]">
                Est. Output
              </div>
              <div className="mt-0.5 font-mono font-semibold tabular-nums text-white">
                {formatBytes(dryRunReport.estimated_output_bytes)}
              </div>
            </div>
            <div className="ms-oled rounded-[1px] px-2.5 py-2">
              <div className="font-mono text-[0.625rem] uppercase tracking-wider text-[#d4a5af]">
                Peak RAM
              </div>
              <div className="mt-0.5 font-mono font-semibold tabular-nums text-white">
                {formatBytes(dryRunReport.estimated_peak_ram_bytes)}
              </div>
            </div>
            <div className="ms-oled rounded-[1px] px-2.5 py-2">
              <div className="font-mono text-[0.625rem] uppercase tracking-wider text-[#d4a5af]">
                Locked Keys
              </div>
              <div className="mt-0.5 font-mono font-semibold tabular-nums text-emerald-300">
                {dryRunReport.protected_keys_count}
              </div>
            </div>
            <div className="ms-oled rounded-[1px] px-2.5 py-2">
              <div className="font-mono text-[0.625rem] uppercase tracking-wider text-[#d4a5af]">
                Disk Free
              </div>
              <div
                className={`mt-0.5 font-mono font-semibold tabular-nums ${
                  dryRunReport.has_sufficient_disk ? "text-[#5ef6ff]" : "text-[#ff6b81]"
                }`}
              >
                {formatBytes(dryRunReport.output_disk_free_bytes)}
              </div>
            </div>
          </div>
        </div>
      )}

      {diagnosticsReport && (
        <div className="ms-animate-in ms-card ms-hud-brackets space-y-2.5 p-3">
          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
                Block Cosine Analysis
              </div>
              <div className="mt-0.5 font-mono text-[0.75rem] tabular-nums text-[#e6cbd2]">
                Mean {diagnosticsReport.overall_cosine_mean.toFixed(3)} // Conflict{" "}
                {(diagnosticsReport.overall_sign_conflict_ratio * 100).toFixed(1)}%
              </div>
            </div>
            <button
              type="button"
              data-testid="auto-suggest-weights-button"
              onClick={() => {
                playSound("step");
                applyBlockWeights(
                  suggestWeightsFromDiagnostics(diagnosticsReport.block_metrics),
                );
              }}
              className="ms-btn-cyan cursor-pointer px-2.5 py-1 text-[0.6875rem] font-bold uppercase"
            >
              Auto-Suggest
            </button>
          </div>
          <div className="ms-cp-divider" aria-hidden="true" />

          <div className="grid grid-cols-4 gap-1.5">
            {diagnosticsReport.block_metrics.map((metric) => (
              <div
                key={metric.block_id}
                title={`${metric.label}\nCosine: ${metric.cosine_mean.toFixed(3)}\nSign conflict: ${(metric.sign_conflict_ratio * 100).toFixed(1)}%`}
                className={`rounded-[1px] border px-1.5 py-1 text-center font-mono text-[0.6875rem] tabular-nums ${getCosineHeatColor(
                  metric.cosine_mean,
                )}`}
              >
                <div className="truncate font-bold">{metric.label.replace(/^Block\s+/i, "B")}</div>
                <div>{metric.cosine_mean.toFixed(2)}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {!dryRunReport &&
        !diagnosticsReport &&
        (!compatibility ||
          (compatibility.errors.length === 0 && compatibility.warnings.length === 0)) && (
          <div className="ms-well rounded-[1px] border-dashed px-4 py-10 text-center">
            <p className="font-display text-[0.875rem] font-bold uppercase tracking-wider text-[#ff8388]">
              Ready for pre-merge netscan
            </p>
            <p className="mt-1.5 text-[0.8125rem] leading-relaxed text-[#b58994]">
              Assign checkpoints to run key-level compatibility checks or inspect per-block cosine
              agreement.
            </p>
          </div>
        )}
    </div>
  );
}
