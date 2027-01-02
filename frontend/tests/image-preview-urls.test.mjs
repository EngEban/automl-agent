import assert from "node:assert/strict";
import test from "node:test";

import { createPreviewUrls } from "../src/features/image/preview-urls.ts";

// Regression (Batch 05): the inline preview effect revoked only
// URLs that existed at cleanup time; downloads still in flight at
// unmount created URLs afterwards that were never revoked, and
// the fetches were never aborted. Repeated navigation leaked one
// blob URL per preview per visit.

function harness(items, fetchBlob) {
  const created = [];
  const revoked = [];
  const loader = createPreviewUrls(items, {
    fetchBlob,
    createObjectURL: () => {
      const url = `blob:preview-${created.length}`;
      created.push(url);
      return url;
    },
    revokeObjectURL: (url) => revoked.push(url),
  });
  return { loader, created, revoked };
}

test("load creates one URL per successful preview; dispose revokes all exactly once", async () => {
  const { loader, created, revoked } = harness(["a", "b", "bad"], async (item) => {
    if (item === "bad") throw new Error("404");
    return new Blob([item]);
  });
  const items = await loader.load();
  assert.equal(items.length, 2);
  assert.deepEqual(loader.liveUrls().sort(), created.slice().sort());
  loader.dispose();
  loader.dispose();
  assert.deepEqual(revoked.sort(), created.slice().sort());
  assert.deepEqual(loader.liveUrls(), []);
});

test("dispose during in-flight downloads aborts them and leaks no URL", async () => {
  const signals = [];
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  const { loader, created, revoked } = harness(["a", "b"], async (item, signal) => {
    signals.push(signal);
    await gate;
    return new Blob([item]);
  });
  const loading = loader.load();
  loader.dispose();
  assert.ok(signals.every((signal) => signal.aborted));
  release();
  assert.deepEqual(await loading, []);
  // Results arriving after dispose must not create (leak) URLs.
  assert.deepEqual(created, []);
  assert.deepEqual(revoked, []);
  assert.deepEqual(loader.liveUrls(), []);
});

test("repeated mount/unmount cycles leave no live URLs", async () => {
  for (let cycle = 0; cycle < 5; cycle += 1) {
    const { loader, created, revoked } = harness(
      ["a", "b", "c"],
      async (item) => new Blob([item]),
    );
    await loader.load();
    loader.dispose();
    assert.deepEqual(revoked.sort(), created.slice().sort());
    assert.deepEqual(loader.liveUrls(), []);
  }
});
