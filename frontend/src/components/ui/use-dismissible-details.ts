"use client";

import { useEffect, type RefObject } from "react";

/**
 * FE-14: <details> menus do not close on Escape or outside click
 * by themselves. These hooks add both behaviors: Escape closes the
 * menu and returns focus to its summary; a pointer press outside
 * the menu closes it without stealing focus.
 */
export function useDismissibleDetails(
  ref: RefObject<HTMLDetailsElement | null>,
): void {
  useEffect(() => {
    const onPointerDown = (event: PointerEvent) => {
      const details = ref.current;
      if (details?.open && !details.contains(event.target as Node)) {
        details.removeAttribute("open");
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      const details = ref.current;
      if (event.key === "Escape" && details?.open) {
        details.removeAttribute("open");
        details.querySelector<HTMLElement>("summary")?.focus();
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [ref]);
}

/**
 * Same behavior for a list of row menus rendered without individual
 * refs (e.g. one <details> per table row): one delegated listener
 * pair closes any open menu matching the selector. Opening one row
 * menu also closes the others.
 */
export function useDismissibleDetailsByClass(className: string): void {
  useEffect(() => {
    const openMenus = () =>
      Array.from(
        document.querySelectorAll<HTMLDetailsElement>(`details.${className}[open]`),
      );
    const onPointerDown = (event: PointerEvent) => {
      for (const details of openMenus()) {
        if (!details.contains(event.target as Node)) {
          details.removeAttribute("open");
        }
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      for (const details of openMenus()) {
        details.removeAttribute("open");
        details.querySelector<HTMLElement>("summary")?.focus();
      }
    };
    const onToggle = (event: Event) => {
      const target = event.target as HTMLDetailsElement;
      if (!target.open || !target.classList.contains(className)) return;
      for (const details of openMenus()) {
        if (details !== target) details.removeAttribute("open");
      }
    };
    document.addEventListener("pointerdown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("toggle", onToggle, true);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("toggle", onToggle, true);
    };
  }, [className]);
}
