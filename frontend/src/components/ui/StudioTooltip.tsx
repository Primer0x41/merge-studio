import { Tooltip } from "radix-ui";
import type { ReactElement, ReactNode } from "react";
import { cn } from "../../lib/cn.ts";

export interface StudioTooltipProps {
  content: ReactNode;
  shortcut?: string;
  side?: "top" | "right" | "bottom" | "left";
  align?: "start" | "center" | "end";
  sideOffset?: number;
  disabled?: boolean;
  className?: string;
  children: ReactElement;
}

export function StudioTooltip({
  content,
  shortcut,
  side = "top",
  align = "center",
  sideOffset = 6,
  disabled = false,
  className,
  children,
}: StudioTooltipProps) {
  if (disabled || content === null || content === undefined || content === "") {
    return children;
  }

  return (
    <Tooltip.Root>
      <Tooltip.Trigger asChild>{children}</Tooltip.Trigger>
      <Tooltip.Portal>
        <Tooltip.Content
          side={side}
          align={align}
          sideOffset={sideOffset}
          collisionPadding={10}
          className={cn(
            "ms-popover ms-tooltip-in z-[90] max-w-xs rounded-[1px] px-2.5 py-1.5 text-[0.75rem] leading-snug text-[#eef4f8] select-none",
            className,
          )}
        >
          <div className="flex items-center gap-2">
            <span className="min-w-0 break-words">{content}</span>
            {shortcut && <kbd className="ms-cp-keycap shrink-0">{shortcut}</kbd>}
          </div>
          <Tooltip.Arrow className="fill-[#14080e]" width={9} height={5} />
        </Tooltip.Content>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}
