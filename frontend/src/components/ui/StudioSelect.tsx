import { Check, ChevronDown, ChevronUp } from "lucide-react";
import { Select } from "radix-ui";
import { Fragment, useMemo } from "react";
import { cn } from "../../lib/cn.ts";

const EMPTY_SENTINEL = "__ms_empty_option__";

export interface StudioSelectOption {
  value: string;
  label: string;
  description?: string;
  badge?: string;
  group?: string;
  disabled?: boolean;
}

export interface StudioSelectProps {
  options: readonly StudioSelectOption[];
  value: string;
  onValueChange: (next: string) => void;
  placeholder?: string;
  size?: "xs" | "sm" | "md";
  mono?: boolean;
  disabled?: boolean;
  ariaLabel?: string;
  dataTestId?: string;
  title?: string;
  align?: "start" | "center" | "end";
  side?: "top" | "bottom";
  triggerClassName?: string;
  contentClassName?: string;
}

interface GroupedOptions {
  group: string | undefined;
  items: StudioSelectOption[];
}

export function StudioSelect({
  options,
  value,
  onValueChange,
  placeholder = "Select…",
  size = "sm",
  mono = false,
  disabled = false,
  ariaLabel,
  dataTestId,
  title,
  align = "start",
  side = "bottom",
  triggerClassName,
  contentClassName,
}: StudioSelectProps) {
  const encodedValue = value === "" ? EMPTY_SENTINEL : value;

  const groups = useMemo<GroupedOptions[]>(() => {
    const order: GroupedOptions[] = [];
    const byName = new Map<string | undefined, GroupedOptions>();
    for (const opt of options) {
      let bucket = byName.get(opt.group);
      if (!bucket) {
        bucket = { group: opt.group, items: [] };
        byName.set(opt.group, bucket);
        order.push(bucket);
      }
      bucket.items.push(opt);
    }
    return order;
  }, [options]);

  const sizeClasses =
    size === "xs"
      ? "h-7 rounded-[1px] px-2 text-[0.75rem] gap-1"
      : size === "md"
        ? "h-8 rounded-[1px] px-2.5 text-[0.8125rem] gap-1.5"
        : "h-7.5 rounded-[1px] px-2.5 text-[0.8125rem] gap-1.5";

  return (
    <Select.Root
      value={encodedValue}
      disabled={disabled}
      onValueChange={(raw) => {
        onValueChange(raw === EMPTY_SENTINEL ? "" : raw);
      }}
    >
      <Select.Trigger
        {...(ariaLabel !== undefined ? { "aria-label": ariaLabel } : {})}
        {...(dataTestId !== undefined ? { "data-testid": dataTestId } : {})}
        title={title}
        className={cn(
          "nodrag nopan ms-input inline-flex cursor-pointer items-center justify-between font-medium text-[#eef4f8] outline-none select-none",
          "data-[placeholder]:text-[#a87c87] disabled:cursor-not-allowed disabled:opacity-45",
          sizeClasses,
          mono ? "font-mono" : "",
          triggerClassName,
        )}
      >
        <span className="min-w-0 truncate text-left">
          <Select.Value placeholder={placeholder} />
        </span>
        <Select.Icon className="shrink-0 text-[#ff6b70]">
          <ChevronDown className={size === "xs" ? "h-3 w-3" : "h-3.5 w-3.5"} />
        </Select.Icon>
      </Select.Trigger>

      <Select.Portal>
        <Select.Content
          position="popper"
          align={align}
          side={side}
          sideOffset={5}
          collisionPadding={10}
          className={cn(
            "ms-popover ms-animate-in z-[85] max-h-72 min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-[1px] text-[#eef4f8]",
            contentClassName,
          )}
        >
          <Select.ScrollUpButton className="flex h-5 cursor-default items-center justify-center border-b border-[#ff4d54]/25 bg-[#15080e] text-[#5ef6ff]">
            <ChevronUp className="h-3.5 w-3.5" />
          </Select.ScrollUpButton>

          <Select.Viewport className="p-1">
            {groups.map((bucket, gIdx) => (
              <Fragment key={bucket.group ?? `ungrouped-${String(gIdx)}`}>
                {gIdx > 0 && <Select.Separator className="my-1 h-px bg-[#ff4d54]/25" />}
                <Select.Group>
                  {bucket.group && (
                    <Select.Label className="px-2 py-1 font-display text-[0.75rem] font-bold uppercase tracking-[0.1em] text-[#ff6b70]">
                      {bucket.group}
                    </Select.Label>
                  )}
                  {bucket.items.map((opt) => {
                    const itemVal = opt.value === "" ? EMPTY_SENTINEL : opt.value;
                    return (
                      <Select.Item
                        key={itemVal}
                        value={itemVal}
                        {...(opt.disabled !== undefined ? { disabled: opt.disabled } : {})}
                        className={cn(
                          "relative flex cursor-pointer items-center justify-between gap-2 rounded-[1px] py-1.5 pr-2.5 pl-7 text-[0.8125rem] text-[#ead6dc] outline-none select-none",
                          "data-[highlighted]:bg-gradient-to-r data-[highlighted]:from-[#5ef6ff]/24 data-[highlighted]:via-[#5ef6ff]/10 data-[highlighted]:to-transparent data-[highlighted]:text-[#5ef6ff]",
                          "data-[state=checked]:font-semibold data-[state=checked]:text-white",
                          "data-[disabled]:pointer-events-none data-[disabled]:opacity-40",
                          mono ? "font-mono" : "",
                        )}
                      >
                        <Select.ItemIndicator className="absolute left-2 inline-flex items-center justify-center text-[#fcee0a]">
                          <Check className="h-3.5 w-3.5" />
                        </Select.ItemIndicator>
                        <div className="min-w-0 flex-1">
                          <Select.ItemText>{opt.label}</Select.ItemText>
                          {opt.description && (
                            <p className="mt-0.5 truncate font-sans text-[0.6875rem] font-normal text-[#b58994]">
                              {opt.description}
                            </p>
                          )}
                        </div>
                        {opt.badge && (
                          <span className="shrink-0 rounded-[1px] border border-[#ff4d54]/45 bg-[#12060b] px-1.5 py-0.5 font-mono text-[0.625rem] font-semibold tabular-nums text-[#5ef6ff]">
                            {opt.badge}
                          </span>
                        )}
                      </Select.Item>
                    );
                  })}
                </Select.Group>
              </Fragment>
            ))}
          </Select.Viewport>

          <Select.ScrollDownButton className="flex h-5 cursor-default items-center justify-center border-t border-[#ff4d54]/25 bg-[#15080e] text-[#5ef6ff]">
            <ChevronDown className="h-3.5 w-3.5" />
          </Select.ScrollDownButton>
        </Select.Content>
      </Select.Portal>
    </Select.Root>
  );
}
