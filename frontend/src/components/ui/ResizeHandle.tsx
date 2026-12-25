import { Separator } from "react-resizable-panels";
import { cn } from "../../lib/cn.ts";

export interface ResizeHandleProps {
  id?: string;
  ariaLabel?: string;
  className?: string;
}

export function ResizeHandle({
  id,
  ariaLabel = "Resize panels (double-click to reset)",
  className,
}: ResizeHandleProps) {
  return (
    <Separator
      {...(id !== undefined ? { id } : {})}
      aria-label={ariaLabel}
      title="Drag to resize · Double-click to reset"
      className={cn(
        "ms-resize-handle group relative flex w-[5px] shrink-0 cursor-col-resize items-center justify-center bg-transparent outline-none select-none",
        className,
      )}
    >
      <span
        aria-hidden="true"
        className="ms-resize-line pointer-events-none h-full w-px bg-[#ff4d54]/28 transition-all duration-150 group-hover:w-[2px] group-hover:bg-[#5ef6ff]/90 group-focus-visible:w-[2px] group-focus-visible:bg-[#5ef6ff]"
      />
      <span
        aria-hidden="true"
        className="ms-resize-pill pointer-events-none absolute top-1/2 left-1/2 flex h-8 w-[5px] -translate-x-1/2 -translate-y-1/2 flex-col items-center justify-center gap-[3px] rounded-[1px] border border-[#5ef6ff]/65 bg-[#12060b] opacity-0 transition-opacity duration-150 group-hover:opacity-100 group-focus-visible:opacity-100"
      >
        <span className="h-[2px] w-[3px] bg-[#ff4d54]" />
        <span className="h-[2px] w-[3px] bg-[#5ef6ff]" />
        <span className="h-[2px] w-[3px] bg-[#ff4d54]" />
      </span>
    </Separator>
  );
}
