"use client";

import { useId, useRef, useState } from "react";
import type { KeyboardEvent, ReactNode } from "react";

export interface TabItem {
  id: string;
  label: string;
  content: ReactNode;
  disabled?: boolean;
}

export function Tabs({ items, label = "Content sections" }: { items: TabItem[]; label?: string }) {
  const instanceId = useId();
  const [activeId, setActiveId] = useState(items.find((item) => !item.disabled)?.id ?? items[0]?.id ?? "");
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const activeTab = items.find((item) => item.id === activeId && !item.disabled) ?? items.find((item) => !item.disabled) ?? items[0];

  if (items.length === 0) return null;

  function moveFocus(event: KeyboardEvent<HTMLButtonElement>, currentIndex: number) {
    const enabledItems = items.filter((item) => !item.disabled);
    if (enabledItems.length === 0) return;
    const currentItem = items[currentIndex];
    const enabledIndex = Math.max(0, enabledItems.findIndex((item) => item.id === currentItem?.id));
    // FE-13: horizontal arrows follow the visual order, so they
    // invert in RTL. Vertical arrows are not tablist keys here.
    const rtl = event.currentTarget.closest("[dir]")?.getAttribute("dir") === "rtl"
      || document.documentElement.dir === "rtl";
    const step = rtl ? -1 : 1;
    const direction = event.key === "ArrowRight" ? step : event.key === "ArrowLeft" ? -step : 0;
    const nextIndex = event.key === "Home" ? 0 : event.key === "End" ? enabledItems.length - 1 : direction ? (enabledIndex + direction + enabledItems.length) % enabledItems.length : -1;
    if (nextIndex < 0) return;
    event.preventDefault();
    const nextItem = enabledItems[nextIndex];
    const nextItemIndex = items.findIndex((item) => item.id === nextItem.id);
    setActiveId(nextItem.id);
    tabRefs.current[nextItemIndex]?.focus();
  }

  return (
    <div className="tabs">
      <div className="tab-list" role="tablist" aria-label={label}>
        {items.map((item, index) => (
          <button
            key={item.id}
            ref={(node) => { tabRefs.current[index] = node; }}
            className="tab"
            id={`${instanceId}-tab-${item.id}`}
            type="button"
            role="tab"
            aria-selected={activeTab?.id === item.id && !item.disabled}
            aria-controls={`${instanceId}-panel`}
            tabIndex={item.disabled ? -1 : activeTab?.id === item.id ? 0 : -1}
            disabled={item.disabled}
            aria-disabled={item.disabled || undefined}
            onClick={() => setActiveId(item.id)}
            onKeyDown={(event) => moveFocus(event, index)}
          >
            {item.label}
          </button>
        ))}
      </div>
      {activeTab && (
        <div className="tab-panel" id={`${instanceId}-panel`} role="tabpanel" aria-labelledby={`${instanceId}-tab-${activeTab.id}`} tabIndex={0}>
          {activeTab.content}
        </div>
      )}
    </div>
  );
}
