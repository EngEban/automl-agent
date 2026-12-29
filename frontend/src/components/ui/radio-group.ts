/**
 * FE-13: shared keyboard model for role="radio" groups and tablists.
 *
 * Arrow keys move (and, for radios, select) with wrap-around;
 * Home/End jump to the ends. Horizontal arrows follow the visual
 * direction: in RTL, ArrowLeft moves to the next item and
 * ArrowRight to the previous one. Vertical arrows are unaffected
 * by direction. Returns -1 when the key is not a navigation key.
 */
export function nextRadioIndex(
  key: string,
  currentIndex: number,
  count: number,
  direction: "ltr" | "rtl" = "ltr",
): number {
  if (count <= 0) return -1;
  const horizontal = direction === "rtl" ? -1 : 1;
  let delta = 0;
  if (key === "ArrowRight") delta = horizontal;
  else if (key === "ArrowLeft") delta = -horizontal;
  else if (key === "ArrowDown") delta = 1;
  else if (key === "ArrowUp") delta = -1;
  else if (key === "Home") return 0;
  else if (key === "End") return count - 1;
  else return -1;
  return (currentIndex + delta + count) % count;
}

/** Direction of the nearest [dir] ancestor, falling back to <html>. */
export function elementDirection(element: Element | null): "ltr" | "rtl" {
  const dir = element?.closest("[dir]")?.getAttribute("dir")
    ?? (typeof document !== "undefined" ? document.documentElement.dir : "ltr");
  return dir === "rtl" ? "rtl" : "ltr";
}
