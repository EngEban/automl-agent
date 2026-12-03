export type NavigationItemKey =
  | "overview"
  | "datasets"
  | "agent-workspace"
  | "results-reports"
  | "models"
  | "runs"
  | "playground"
  | "account-settings"
  | "ai-providers";

export interface NavigationItemDefinition {
  key: NavigationItemKey;
  label: string;
  href: string;
}

export interface NavigationGroupDefinition {
  label: string;
  items: NavigationItemDefinition[];
}

export const navigationGroups: NavigationGroupDefinition[] = [
  {
    label: "Workspace",
    items: [
      { key: "overview", label: "Overview", href: "/workspace" },
      { key: "datasets", label: "Datasets", href: "/workspace/datasets" },
      { key: "agent-workspace", label: "Agent Workspace", href: "/workspace/agent" },
    ],
  },
  {
    label: "Intelligence",
    items: [
      { key: "results-reports", label: "Results & Reports", href: "/workspace/results" },
      { key: "models", label: "Models", href: "/workspace/models" },
    ],
  },
  {
    label: "Settings",
    items: [
      { key: "account-settings", label: "Account & Security", href: "/workspace/settings/account" },
      { key: "ai-providers", label: "AI Providers", href: "/workspace/settings/ai-providers" },
    ],
  },
  {
    label: "More",
    items: [
      { key: "runs", label: "Runs", href: "/workspace/runs" },
      { key: "playground", label: "Playground", href: "/workspace/playground" },
    ],
  },
];

export function isNavigationItemActive(itemLabel: string, activeItem?: string): boolean {
  return itemLabel === activeItem;
}
