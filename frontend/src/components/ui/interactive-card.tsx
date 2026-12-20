"use client";

import type { HTMLAttributes, PointerEvent } from "react";

export function InteractiveCard({ onPointerMove, ...props }: HTMLAttributes<HTMLElement>) {
  function handlePointerMove(event: PointerEvent<HTMLElement>) {
    const bounds = event.currentTarget.getBoundingClientRect();
    event.currentTarget.style.setProperty("--mx", `${event.clientX - bounds.left}px`);
    event.currentTarget.style.setProperty("--my", `${event.clientY - bounds.top}px`);
    onPointerMove?.(event);
  }

  return <section {...props} onPointerMove={handlePointerMove} />;
}
