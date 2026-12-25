import { Popover } from "radix-ui";
import type { ReactElement, ReactNode } from "react";
import { cn } from "../../lib/cn.ts";

export interface StudioPopoverProps {
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  trigger: ReactElement;
  children: ReactNode;
  side?: "top" | "right" | "bottom" | "left";
  align?: "start" | "center" | "end";
  sideOffset?: number;
  contentClassName?: string;
}

export function StudioPopover({
  open,
  onOpenChange,
  trigger,
  children,
  side = "bottom",
  align = "end",
  sideOffset = 6,
  contentClassName,
}: StudioPopoverProps) {
  return (
    <Popover.Root
      {...(open !== undefined ? { open } : {})}
      {...(onOpenChange !== undefined ? { onOpenChange } : {})}
    >
      <Popover.Trigger asChild>{trigger}</Popover.Trigger>
      <Popover.Portal>
        <Popover.Content
          side={side}
          align={align}
          sideOffset={sideOffset}
          collisionPadding={12}
          className={cn(
            "ms-popover ms-animate-in z-[85] rounded-[1px] p-3 text-[#eef4f8] outline-none",
            contentClassName,
          )}
        >
          {children}
        </Popover.Content>
      </Popover.Portal>
    </Popover.Root>
  );
}
