import { Cpu } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import type { MethodParamSpec, MethodParamValue, MethodSpec } from "../api/types.ts";
import { playSound } from "../lib/soundFx.ts";
import { PrecisionSlider } from "./PrecisionSlider.tsx";
import {
  ScrubNumber,
  SegmentedControl,
  StudioSelect,
  StudioSwitch,
  type SegmentTone,
} from "./ui/index.ts";

export interface AlgorithmSelectorProps {
  methods: readonly MethodSpec[];
  selectedMethodId: string;
  params: Record<string, MethodParamValue>;
  allDensitiesOverridden?: boolean;
  onSelectMethod: (spec: MethodSpec) => void;
  onParamChange: (name: string, value: MethodParamValue) => void;
}

type CategoryGroupId = "core" | "sparse" | "spectral" | "adapters";

interface CategoryTabDef {
  id: CategoryGroupId;
  label: string;
  tone: SegmentTone;
  matches: (spec: MethodSpec) => boolean;
  chipActive: string;
  chipLed: string;
  sliderAccent: "yellow" | "cyan" | "fuchsia" | "amber";
}

const CATEGORY_TABS: readonly CategoryTabDef[] = [
  {
    id: "core",
    label: "Core",
    tone: "cyan",
    matches: (spec) => spec.category === "Interpolation" || spec.category === "Arithmetic",
    chipActive:
      "border-[#5ef6ff]/90 bg-gradient-to-r from-[#5ef6ff]/22 via-[#5ef6ff]/10 to-[#1a0a12] text-[#5ef6ff] shadow-[0_0_12px_rgba(94,246,255,0.22)]",
    chipLed: "ms-led-cyan",
    sliderAccent: "cyan",
  },
  {
    id: "sparse",
    label: "Sparse",
    tone: "yellow",
    matches: (spec) => spec.category === "Sparse / Task Vector",
    chipActive:
      "border-[#fcee0a]/90 bg-gradient-to-r from-[#fcee0a]/20 via-[#fcee0a]/8 to-[#1a0a12] text-[#fcee0a] shadow-[0_0_12px_rgba(252,238,10,0.22)]",
    chipLed: "ms-led-yellow",
    sliderAccent: "yellow",
  },
  {
    id: "spectral",
    label: "Spectral",
    tone: "fuchsia",
    matches: (spec) => spec.category === "Spectral / Frequency",
    chipActive:
      "border-fuchsia-400/85 bg-gradient-to-r from-fuchsia-500/22 via-fuchsia-500/10 to-[#1a0a12] text-fuchsia-200 shadow-[0_0_12px_rgba(232,121,249,0.22)]",
    chipLed: "bg-fuchsia-400 shadow-[0_0_7px_rgba(232,121,249,0.9)]",
    sliderAccent: "fuchsia",
  },
  {
    id: "adapters",
    label: "Adapters",
    tone: "amber",
    matches: (spec) => spec.category === "Adapter",
    chipActive:
      "border-amber-400/85 bg-gradient-to-r from-amber-500/22 via-amber-500/10 to-[#1a0a12] text-amber-200 shadow-[0_0_12px_rgba(251,191,36,0.22)]",
    chipLed: "ms-led-amber",
    sliderAccent: "amber",
  },
] as const;

function getGroupForMethod(spec: MethodSpec | undefined): CategoryGroupId {
  if (!spec) return "core";
  const tab = CATEGORY_TABS.find((item) => item.matches(spec));
  return tab?.id ?? "core";
}

function complexityClasses(complexity: MethodSpec["complexity"]): string {
  switch (complexity) {
    case "Fast":
      return "border-emerald-400/60 bg-emerald-500/14 text-emerald-200";
    case "Balanced":
      return "border-[#5ef6ff]/60 bg-[#5ef6ff]/12 text-[#5ef6ff]";
    case "Heavy":
      return "border-amber-400/60 bg-amber-500/16 text-amber-200";
  }
}

function formatChoiceLabel(paramName: string, choice: string): string {
  if (paramName === "rescale_mode") {
    if (choice === "analytical") return "Analytical (1/d)";
    if (choice === "l1_norm") return "L1 Norm";
  }
  return choice;
}

function ParamControl({
  spec,
  value,
  accent,
  overriddenHint = false,
  disabled = false,
  onChange,
}: {
  spec: MethodParamSpec;
  value: MethodParamValue;
  accent: "yellow" | "cyan" | "fuchsia" | "amber";
  overriddenHint?: boolean;
  disabled?: boolean;
  onChange: (next: MethodParamValue) => void;
}) {
  if (spec.type === "bool") {
    const checked = typeof value === "boolean" ? value : Boolean(spec.default);
    return (
      <div
        className="ms-well ms-cp-hover-beam flex h-full items-center justify-between gap-3 rounded-[1px] px-3.5 py-2.5"
        title={spec.description}
      >
        <StudioSwitch
          checked={checked}
          onCheckedChange={(next) => {
            onChange(next);
          }}
          label={spec.label}
          labelPosition="left"
          tone="cyan"
          size="sm"
          className="font-display text-[0.8125rem] font-bold uppercase tracking-[0.07em] text-[#ff8388]"
        />
      </div>
    );
  }

  if (spec.type === "choice") {
    const strValue = typeof value === "string" ? value : String(spec.default);
    return (
      <div
        className={`ms-well flex flex-col justify-between gap-1.5 rounded-[1px] px-3.5 py-2.5 ${disabled ? "opacity-45" : ""}`}
        title={disabled ? `${spec.description} (Enable Rescale to activate)` : spec.description}
      >
        <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
          {spec.label}
        </span>
        <StudioSelect
          ariaLabel={spec.label}
          dataTestId={`param-select-${spec.name}`}
          size="sm"
          value={strValue}
          disabled={disabled}
          onValueChange={(next) => {
            onChange(next);
          }}
          options={(spec.choices ?? []).map((choice) => ({
            value: choice,
            label: formatChoiceLabel(spec.name, choice),
          }))}
          triggerClassName="w-full font-semibold"
        />
      </div>
    );
  }

  const numValue = typeof value === "number" ? value : Number(spec.default);
  const min = spec.min ?? 0;
  const max = spec.max ?? (spec.type === "int" ? 256 : 1);
  const step = spec.step ?? (spec.type === "int" ? 1 : 0.01);
  const isLargeInt = spec.type === "int" && max - min > 1000;

  if (isLargeInt) {
    return (
      <div
        className="ms-well flex flex-col justify-between gap-1.5 rounded-[1px] px-3.5 py-2.5"
        title={spec.description}
      >
        <span className="font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff8388]">
          {spec.label}
        </span>
        <ScrubNumber
          ariaLabel={spec.label}
          value={numValue}
          min={min}
          max={max}
          step={1}
          decimals={0}
          defaultValue={Number(spec.default)}
          accent={accent}
          onChange={(next) => {
            onChange(Math.round(next));
          }}
          className="w-full"
        />
      </div>
    );
  }

  return (
    <div
      className={`ms-well rounded-[1px] px-3.5 py-2.5 ${overriddenHint ? "opacity-80" : ""}`}
      title={
        overriddenHint
          ? `${spec.description} (Currently overridden on all wired task models)`
          : spec.description
      }
    >
      {overriddenHint && (
        <div className="mb-1 flex justify-end">
          <span className="rounded-[1px] border border-[#5ef6ff]/50 bg-[#5ef6ff]/12 px-1.5 py-0.5 font-mono text-[0.625rem] font-semibold uppercase text-[#5ef6ff]">
            all models overridden
          </span>
        </div>
      )}
      <PrecisionSlider
        label={spec.label}
        value={numValue}
        min={min}
        max={max}
        step={step}
        defaultValue={Number(spec.default)}
        accent={accent}
        showNumericInput
        decimals={spec.type === "int" ? 0 : 2}
        onChange={(next) => {
          onChange(spec.type === "int" ? Math.round(next) : next);
        }}
      />
    </div>
  );
}

export function AlgorithmSelector({
  methods,
  selectedMethodId,
  params,
  allDensitiesOverridden = false,
  onSelectMethod,
  onParamChange,
}: AlgorithmSelectorProps) {
  const activeMethod = useMemo(
    () => methods.find((method) => method.id === selectedMethodId),
    [methods, selectedMethodId],
  );
  const [activeGroup, setActiveGroup] = useState<CategoryGroupId>(() =>
    getGroupForMethod(activeMethod),
  );

  useEffect(() => {
    if (activeMethod) {
      setActiveGroup(getGroupForMethod(activeMethod));
    }
  }, [activeMethod]);

  const activeTabDef = useMemo(
    () => CATEGORY_TABS.find((item) => item.id === activeGroup) ?? CATEGORY_TABS[0],
    [activeGroup],
  );

  const visibleMethods = useMemo(
    () => (activeTabDef ? methods.filter(activeTabDef.matches) : [...methods]),
    [methods, activeTabDef],
  );

  const sliderAccent = activeTabDef?.sliderAccent ?? "cyan";

  return (
    <section
      data-testid="algorithm-selector"
      className="ms-deck ms-hud-brackets relative p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex items-center gap-2">
          <Cpu className="h-4 w-4 text-[#5ef6ff]" />
          <h3 className="ms-section-label">Merge Daemon</h3>
          {activeMethod && (
            <span
              className={`rounded-[1px] border px-2 py-0.5 font-mono text-[0.6875rem] font-bold uppercase ${complexityClasses(
                activeMethod.complexity,
              )}`}
            >
              {activeMethod.complexity}
            </span>
          )}
        </div>

        <SegmentedControl
          ariaLabel="Algorithm category"
          size="xs"
          value={activeGroup}
          onValueChange={setActiveGroup}
          options={CATEGORY_TABS.map((tab) => ({
            value: tab.id,
            label: tab.label,
            tone: tab.tone,
            dataTestId: `algo-category-${tab.id}`,
          }))}
        />
      </div>

      <div className="ms-cp-divider mt-2.5" aria-hidden="true" />

      <div className="mt-3 flex flex-wrap gap-2">
        {visibleMethods.map((method) => {
          const selected = method.id === selectedMethodId;
          return (
            <button
              key={method.id}
              type="button"
              data-testid={`algo-option-${method.id}`}
              onClick={() => {
                playSound("click");
                onSelectMethod(method);
              }}
              className={`ms-chamfer-br-sm inline-flex cursor-pointer items-center gap-2 rounded-[1px] border px-3 py-1.5 font-display text-[0.8125rem] font-bold uppercase tracking-[0.07em] transition-all active:scale-[0.985] ${
                selected
                  ? (activeTabDef?.chipActive ?? "border-[#5ef6ff] bg-[#5ef6ff]/16 text-[#5ef6ff]")
                  : "ms-cp-hover-beam border-[#ff4d54]/35 bg-[#12060b] text-[#e6b3ba] hover:border-[#5ef6ff]/75 hover:text-[#5ef6ff]"
              }`}
              title={method.description}
            >
              <span
                aria-hidden="true"
                className={`h-1.5 w-1.5 transition-all ${
                  selected ? (activeTabDef?.chipLed ?? "ms-led-cyan") : "bg-[#5a2936]"
                }`}
              />
              <span>{method.name}</span>
            </button>
          );
        })}
      </div>

      {activeMethod && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#ff4d54]/25 pt-2.5">
          <p className="text-[0.8125rem] leading-relaxed text-[#e6cbd2]">
            {activeMethod.description}
          </p>
          <span className="ms-oled shrink-0 rounded-[1px] px-2 py-0.5 font-mono text-[0.75rem] font-semibold tabular-nums text-[#8dfaff]">
            {activeMethod.min_inputs}
            {activeMethod.max_inputs === null
              ? "+"
              : activeMethod.max_inputs !== activeMethod.min_inputs
                ? `–${String(activeMethod.max_inputs)}`
                : ""}{" "}
            IN
          </span>
        </div>
      )}

      {activeMethod && activeMethod.params.length > 0 && (
        <div
          data-testid="hyperparameter-strip"
          className="mt-3 grid grid-cols-1 gap-3 @[520px]:grid-cols-2 @[920px]:grid-cols-3 @[1320px]:grid-cols-4"
        >
          {activeMethod.params.map((param) => {
            const rescaleOff =
              param.name === "rescale_mode" &&
              (params["rescale"] !== undefined ? params["rescale"] === false : false);
            return (
              <ParamControl
                key={param.name}
                spec={param}
                value={params[param.name] ?? param.default}
                accent={sliderAccent}
                overriddenHint={param.name === "density" && allDensitiesOverridden}
                disabled={rescaleOff}
                onChange={(next) => {
                  onParamChange(param.name, next);
                }}
              />
            );
          })}
        </div>
      )}
    </section>
  );
}
