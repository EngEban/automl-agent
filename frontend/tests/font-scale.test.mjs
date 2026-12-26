import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

function cssFiles(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) return cssFiles(path);
    return entry.name.endsWith(".css") ? [path] : [];
  });
}

test("PUX-02: no functional font-size at or below 10px remains", () => {
  const src = fileURLToPath(new URL("../src/", import.meta.url));
  const offenders = [];
  for (const file of cssFiles(src)) {
    const text = readFileSync(file, "utf8");
    for (const match of text.matchAll(/font-size:\s*(\d+(?:\.\d+)?)px/g)) {
      const size = Number(match[1]);
      if (size > 0 && size <= 10) offenders.push(`${file}: ${match[0]}`);
    }
  }
  assert.deepEqual(offenders, []);
});
