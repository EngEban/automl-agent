import assert from "node:assert/strict";
import test from "node:test";
import { runInNewContext } from "node:vm";

import {
  THEME_STORAGE_KEY,
  THEME_BOOTSTRAP_SCRIPT,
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

test("theme preference is read safely and defaults to dark", () => {
  assert.equal(readThemePreference(createStorage({ [THEME_STORAGE_KEY]: "dark" })), "dark");
  assert.equal(readThemePreference(createStorage({ [THEME_STORAGE_KEY]: "light" })), "light");
  assert.equal(readThemePreference(createStorage({ [THEME_STORAGE_KEY]: "system" })), "system");
  assert.equal(readThemePreference(createStorage({ [THEME_STORAGE_KEY]: "unknown" })), "dark");
  assert.equal(readThemePreference(null), "dark");
  assert.equal(readThemePreference({ getItem() { throw new Error("Unavailable"); } }), "dark");
});

test("theme preference persists under the stable local key", () => {
  const storage = createStorage();
  writeThemePreference(storage, "light");
  assert.equal(storage.getItem(THEME_STORAGE_KEY), "light");
});

test("pre-hydration theme respects saved preferences and defaults to dark", () => {
  for (const [saved, expected] of [[null, "dark"], ["invalid", "dark"], ["light", "light"], ["dark", "dark"], ["system", "system"]]) {
    const document = { documentElement: { dataset: {} } };
    runInNewContext(THEME_BOOTSTRAP_SCRIPT, { document, localStorage: createStorage({ [THEME_STORAGE_KEY]: saved }) });
    assert.equal(document.documentElement.dataset.theme, expected);
  }
  const document = { documentElement: { dataset: {} } };
  runInNewContext(THEME_BOOTSTRAP_SCRIPT, { document, get localStorage() { throw new Error("Unavailable"); } });
  assert.equal(document.documentElement.dataset.theme, "dark");
});

test("system theme resolves from the operating system preference", () => {
  assert.equal(resolveTheme("system", false), "light");
  assert.equal(resolveTheme("system", true), "dark");
  assert.equal(resolveTheme("light", true), "light");
  assert.equal(resolveTheme("dark", false), "dark");
});
