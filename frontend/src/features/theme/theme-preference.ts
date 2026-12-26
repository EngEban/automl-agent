export const THEME_STORAGE_KEY = "automl-agent-theme";
// PUX-26: first visit follows the operating system instead of forcing dark.
export const DEFAULT_THEME_PREFERENCE = "system";

// Applied in the document head before hydration to avoid a theme flash.
export const THEME_BOOTSTRAP_SCRIPT = `try{var p=localStorage.getItem(${JSON.stringify(THEME_STORAGE_KEY)});document.documentElement.dataset.theme=p==='light'||p==='dark'||p==='system'?p:'${DEFAULT_THEME_PREFERENCE}'}catch(e){document.documentElement.dataset.theme='${DEFAULT_THEME_PREFERENCE}'}`;

export const THEME_PREFERENCES = ["light", "dark", "system"] as const;

export type ThemePreference = (typeof THEME_PREFERENCES)[number];
export type ResolvedTheme = Exclude<ThemePreference, "system">;

export function isThemePreference(value: unknown): value is ThemePreference {
  return typeof value === "string" && THEME_PREFERENCES.includes(value as ThemePreference);
}

export function readThemePreference(storage?: Pick<Storage, "getItem"> | null): ThemePreference {
  try {
    const value = storage?.getItem(THEME_STORAGE_KEY);
    return isThemePreference(value) ? value : DEFAULT_THEME_PREFERENCE;
  } catch {
    return DEFAULT_THEME_PREFERENCE;
  }
}

export function writeThemePreference(storage: Pick<Storage, "setItem"> | null | undefined, preference: ThemePreference): void {
  try {
    storage?.setItem(THEME_STORAGE_KEY, preference);
  } catch {
    // Private browsing and restricted storage should not prevent theme changes.
  }
}

export function resolveTheme(preference: ThemePreference, prefersDark: boolean): ResolvedTheme {
  if (preference === "system") return prefersDark ? "dark" : "light";
  return preference;
}
