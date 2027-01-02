import assert from "node:assert/strict";
import test from "node:test";

import {
  isStablePdf,
  newRunIds,
  parseRunIds,
  runOutcome,
} from "../../desktop/e2e/run-outcome.mjs";

const OLD = "11111111-1111-4111-8111-111111111111";
const NEW = "22222222-2222-4222-8222-222222222222";
const SUCCESS_TEXT =
  "Live run monitor\nCompleted\nDataset · penguins\n" +
  "Finished · Jan 2, 2027, 8:00 PM\nThe run completed successfully.";

test("parseRunIds reads monitor code titles and run_id links only", () => {
  const ids = parseRunIds({
    codeTitles: [NEW, "short", "", null],
    hrefs: [
      `/workspace/results?session_id=s1&run_id=${OLD}`,
      "/workspace/reports",
      "not a url ::",
    ],
  });
  assert.deepEqual(ids.sort(), [OLD, NEW].sort());
});

test("old completed run text never passes without a new run id", () => {
  // The Batch 05 false-pass: previous run restored as Completed,
  // new run never started. Generic text must not succeed.
  assert.equal(
    runOutcome({ beforeIds: [OLD], currentIds: [OLD], monitorText: SUCCESS_TEXT }),
    null,
  );
  assert.equal(
    runOutcome({ beforeIds: [], currentIds: [], monitorText: SUCCESS_TEXT }),
    null,
  );
});

test("new run id + terminal success copy + finished time passes, bound to that id", () => {
  assert.deepEqual(
    runOutcome({ beforeIds: [OLD], currentIds: [OLD, NEW], monitorText: SUCCESS_TEXT }),
    { kind: "success", runId: NEW },
  );
});

test("new run still in progress is pending, not success", () => {
  const text = SUCCESS_TEXT.replace("Jan 2, 2027, 8:00 PM", "In progress");
  assert.equal(
    runOutcome({ beforeIds: [OLD], currentIds: [NEW], monitorText: text }),
    null,
  );
  const running = "Running\nFinished · In progress";
  assert.equal(
    runOutcome({ beforeIds: [], currentIds: [NEW], monitorText: running }),
    null,
  );
});

test("new run terminal failure/partial/cancelled is an error bound to that id", () => {
  for (const label of ["Failed", "Partial success", "Cancelled"]) {
    const outcome = runOutcome({
      beforeIds: [OLD],
      currentIds: [NEW],
      monitorText: `${label}\nFinished · Jan 2, 2027`,
    });
    assert.equal(outcome.kind, "error");
    assert.equal(outcome.runId, NEW);
  }
});

test("newRunIds excludes pre-existing ids", () => {
  assert.deepEqual(newRunIds([OLD], [OLD, NEW]), [NEW]);
  assert.deepEqual(newRunIds([], []), []);
});

test("report PDF proof requires signature and stable non-empty size", () => {
  assert.equal(isStablePdf({ sizeBefore: 2048, sizeAfter: 2048, header: "%PDF-" }), true);
  // HTML saved as .pdf, empty file, and still-growing download all fail.
  assert.equal(isStablePdf({ sizeBefore: 2048, sizeAfter: 2048, header: "<!DOC" }), false);
  assert.equal(isStablePdf({ sizeBefore: 0, sizeAfter: 0, header: "%PDF-" }), false);
  assert.equal(isStablePdf({ sizeBefore: 1024, sizeAfter: 2048, header: "%PDF-" }), false);
});
