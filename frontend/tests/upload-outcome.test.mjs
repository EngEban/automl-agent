import assert from "node:assert/strict";
import test from "node:test";

import { uploadOutcomeFromText } from "../../desktop/e2e/upload-outcome.mjs";

// Regression (PR #68 Desktop run): the dialog saves its pending
// retry before the request starts, so the in-flight page contains
// "Saved upload retry" and a "Retry dataset upload" button. The
// E2E oracle read that as a terminal error and failed immediately
// while the upload was still progressing.
test("in-flight saved-retry state is not an upload failure", () => {
  const text = [
    "Saved upload retry",
    "The previous upload will be retried with the same identifier.",
    "Uploading dataset…",
    "Retry dataset upload",
  ].join("\n");
  assert.equal(uploadOutcomeFromText(text), null);
});

test("terminal upload error alert is a failure", () => {
  const text = [
    "Upload status",
    "We could not confirm whether the upload completed.",
    "Retry dataset upload",
  ].join("\n");
  assert.match(uploadOutcomeFromText(text), /^error:/);
});

test("confirmed creation is success even with retry remnants", () => {
  assert.equal(
    uploadOutcomeFromText("Dataset session created\nSaved upload retry"),
    "success",
  );
});
