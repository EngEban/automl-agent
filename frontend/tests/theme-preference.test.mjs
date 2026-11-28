import assert from "node:assert/strict";
import test from "node:test";

import {
  THEME_STORAGE_KEY,
  isThemePreference,
  readThemePreference,
  resolveTheme,
  writeThemePreference,
} from "../src/features/theme/theme-preference.ts";

function createStorage(initial = {}) {
  const values = new Map(Object.entries(initial));
  return {
    getItem(key) {
      return values.get(key) ?? null;
    },
    setItem(key, value) {
      values.set(key, value);
    },
  };
}

test("theme preference accepts only the supported vocabulary", () => {
  assert.equal(isThemePreference("light"), true);
  assert.equal(isThemePreference("dark"), true);
  assert.equal(isThemePreference("system"), true);
  assert.equal(isThemePreference("dim"), false);
  assert.equal(isThemePreference(null), false);
});

test("theme preference is read safely and falls back to system", () => {
  assert.equal(readThemePreference(createStorage({ [THEME_STORAGE_KEY]: "dark" })), "dark");
  assert.equal(readThemePreference(createStorage({ [THEME_STORAGE_KEY]: "unknown" })), "system");
  assert.equal(readThemePreference(null), "system");
});

test("theme preference persists under the stable local key", () => {
  const storage = createStorage();
  writeThemePreference(storage, "light");
  assert.equal(storage.getItem(THEME_STORAGE_KEY), "light");
});

test("system theme resolves from the operating system preference", () => {
  assert.equal(resolveTheme("system", false), "light");
  assert.equal(resolveTheme("system", true), "dark");
  assert.equal(resolveTheme("light", true), "light");
  assert.equal(resolveTheme("dark", false), "dark");
});
