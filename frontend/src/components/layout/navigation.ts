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
  labelKey: string;
  href: string;
}

export interface NavigationGroupDefinition {
  label: string;
  labelKey: string;
  items: NavigationItemDefinition[];
}

// PUX-12: ordered by the product journey — data, train, results,
// models, predict, run history — with Settings last. Nothing core is
// hidden under "More".
export const navigationGroups: NavigationGroupDefinition[] = [
  {
    label: "Workspace",
    labelKey: "nav.group.workspace",
    items: [
      { key: "overview", label: "Overview", labelKey: "nav.overview", href: "/workspace" },
      { key: "datasets", label: "Datasets", labelKey: "nav.datasets", href: "/workspace/datasets" },
      { key: "agent-workspace", label: "Agent Workspace", labelKey: "nav.agent", href: "/workspace/agent" },
      { key: "results-reports", label: "Results & reports", labelKey: "nav.results", href: "/workspace/results" },
      { key: "models", label: "Models", labelKey: "nav.models", href: "/workspace/models" },
      { key: "playground", label: "Playground", labelKey: "nav.playground", href: "/workspace/playground" },
      { key: "runs", label: "Runs", labelKey: "nav.runs", href: "/workspace/runs" },
    ],
  },
  {
    label: "Settings",
    labelKey: "nav.group.settings",
    items: [
      { key: "account-settings", label: "Account & Security", labelKey: "nav.account", href: "/workspace/settings/account" },
      { key: "ai-providers", label: "AI Providers", labelKey: "nav.providers", href: "/workspace/settings/ai-providers" },
    ],
  },
];

export function isNavigationItemActive(itemLabel: string, activeItem?: string): boolean {
  return itemLabel === activeItem;
}
