import assert from "node:assert/strict";
import test from "node:test";

import {
  IMAGE_FIXTURE,
  circlePng,
  corruptImageDatasetZip,
  crc32,
  imageDatasetZip,
  predictionPng,
  squarePng,
} from "../../desktop/e2e/image-fixture.mjs";
import { stubResponse } from "../../desktop/e2e/provider-stub.mjs";
import { imageRunOutcome } from "../../desktop/e2e/run-outcome.mjs";

const OLD = "11111111-1111-4111-8111-111111111111";
const NEW = "22222222-2222-4222-8222-222222222222";

// --- image fixture -------------------------------------------------

function zipEntryNames(zip) {
  // Walk local file headers (stored method, no data descriptors).
  const names = [];
  let offset = 0;
  while (zip.readUInt32LE(offset) === 0x04034b50) {
    const size = zip.readUInt32LE(offset + 18);
    const nameLength = zip.readUInt16LE(offset + 26);
    const extraLength = zip.readUInt16LE(offset + 28);
    names.push(zip.subarray(offset + 30, offset + 30 + nameLength).toString("utf8"));
    offset += 30 + nameLength + extraLength + size;
  }
  return names;
}

test("fixture PNGs are real PNGs, deterministic, and unique per index", () => {
  const signature = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  for (const png of [circlePng(0), squarePng(3), predictionPng()]) {
    assert.deepEqual([...png.subarray(0, 8)], signature);
    assert.equal(png.readUInt32BE(16), 32); // IHDR width
    assert.equal(png.readUInt32BE(20), 32); // IHDR height
  }
  assert.ok(circlePng(0).equals(circlePng(0)), "deterministic");
  const unique = new Set(
    Array.from({ length: 12 }, (_, i) => circlePng(i).toString("base64")),
  );
  assert.equal(unique.size, 12);
  assert.ok(!circlePng(0).equals(squarePng(0)), "classes differ");
});

test("fixture ZIP has 2 classes x 12 plus one exact duplicate copy", () => {
  const zip = imageDatasetZip();
  const names = zipEntryNames(zip);
  assert.equal(names.length, IMAGE_FIXTURE.storedTotal + IMAGE_FIXTURE.duplicateCopies);
  assert.equal(names.filter((n) => n.startsWith("circles/")).length, 13);
  assert.equal(names.filter((n) => n.startsWith("squares/")).length, 12);
  assert.ok(names.includes("circles/circle-duplicate.png"));
  // End-of-central-directory record present with matching counts.
  const eocd = zip.length - 22;
  assert.equal(zip.readUInt32LE(eocd), 0x06054b50);
  assert.equal(zip.readUInt16LE(eocd + 10), names.length);
});

test("corrupt fixture ZIP contains a non-PNG .png entry", () => {
  const names = zipEntryNames(corruptImageDatasetZip());
  assert.ok(names.includes("circles/broken.png"));
  assert.equal(names.length, 9);
});

test("crc32 matches the standard check value", () => {
  assert.equal(crc32(Buffer.from("123456789")), 0xcbf43926);
});

// --- image run oracle ----------------------------------------------

const COMPLETED_PANEL =
  "Train image classifier\ncompleted\nRun 22222222 · 100% · 1 epoch(s) recorded";

test("image oracle: old completed panel never passes without a new run id", () => {
  assert.equal(
    imageRunOutcome({ beforeIds: [OLD], currentIds: [OLD], panelText: COMPLETED_PANEL }),
    null,
  );
});

test("image oracle: new id + completed + >=1 epoch passes", () => {
  const outcome = imageRunOutcome({
    beforeIds: [],
    currentIds: [NEW],
    panelText: COMPLETED_PANEL,
  });
  assert.deepEqual(outcome, { kind: "success", runId: NEW, epochCount: 1 });
});

test("image oracle: completed with zero recorded epochs does not pass", () => {
  assert.equal(
    imageRunOutcome({
      beforeIds: [],
      currentIds: [NEW],
      panelText: "completed\nRun x · 100% · 0 epoch(s) recorded",
    }),
    null,
  );
});

test("image oracle: failed/cancelled are errors for a completion expectation", () => {
  assert.equal(
    imageRunOutcome({
      beforeIds: [],
      currentIds: [NEW],
      panelText: "failed\nRun x · 40% · 0 epoch(s) recorded · boom",
    }).kind,
    "error",
  );
  assert.equal(
    imageRunOutcome({
      beforeIds: [],
      currentIds: [NEW],
      panelText: "cancelled\nRun x · 40% · 2 epoch(s) recorded",
    }).kind,
    "error",
  );
});

test("image oracle: cancel expectation binds to the new run id", () => {
  const outcome = imageRunOutcome({
    beforeIds: [OLD],
    currentIds: [NEW],
    panelText: "cancelled\nRun x · 12% · 3 epoch(s) recorded",
    expect: "cancelled",
  });
  assert.equal(outcome.kind, "success");
  assert.equal(outcome.runId, NEW);
  // Still running: no terminal label yet.
  assert.equal(
    imageRunOutcome({
      beforeIds: [OLD],
      currentIds: [NEW],
      panelText: "running\nRun x · 12% · 3 epoch(s) recorded",
      expect: "cancelled",
    }),
    null,
  );
});

// --- provider stub ---------------------------------------------------

const agentTools = [
  { type: "function", function: { name: "inspect_dataset" } },
  { type: "function", function: { name: "rerun_pipeline" } },
  { type: "function", function: { name: "get_session_status" } },
];
const userTurn = {
  role: "user",
  content: 'Run a complete analysis of my dataset. The target column is "species".',
};

function toolCallMessage(name) {
  return {
    role: "assistant",
    content: "",
    tool_calls: [{ id: `call_${name}`, type: "function", function: { name, arguments: "{}" } }],
  };
}

test("stub answers the three capability probes", () => {
  const chat = stubResponse({
    messages: [{ role: "user", content: "Connection check." }],
  });
  assert.equal(chat.body.choices[0].message.content, "OK");

  const tools = stubResponse({
    messages: [{ role: "user", content: "Call the tool now" }],
    tools: [{ type: "function", function: { name: "provider_capability_probe" } }],
  });
  const call = tools.body.choices[0].message.tool_calls[0];
  assert.equal(call.function.name, "provider_capability_probe");
  assert.deepEqual(JSON.parse(call.function.arguments), { probe: "ok" });

  const json = stubResponse({
    messages: [{ role: "user", content: "Return the requested JSON object." }],
    response_format: { type: "json_schema", json_schema: { name: "provider_capability_probe" } },
  });
  assert.deepEqual(JSON.parse(json.body.choices[0].message.content), { ok: true });
});

test("stub drives inspect -> rerun -> final, keyed on this turn only", () => {
  const first = stubResponse({ messages: [userTurn], tools: agentTools });
  assert.equal(
    first.body.choices[0].message.tool_calls[0].function.name,
    "inspect_dataset",
  );

  const second = stubResponse({
    messages: [
      userTurn,
      toolCallMessage("inspect_dataset"),
      { role: "tool", tool_call_id: "call_inspect_dataset", content: "{}" },
    ],
    tools: agentTools,
  });
  const rerun = second.body.choices[0].message.tool_calls[0];
  assert.equal(rerun.function.name, "rerun_pipeline");
  assert.deepEqual(JSON.parse(rerun.function.arguments), {
    target_column: "species",
    task_type: "classification",
  });

  const third = stubResponse({
    messages: [
      userTurn,
      toolCallMessage("inspect_dataset"),
      { role: "tool", tool_call_id: "a", content: "{}" },
      toolCallMessage("rerun_pipeline"),
      { role: "tool", tool_call_id: "b", content: "{}" },
    ],
    tools: agentTools,
  });
  assert.equal(third.body.choices[0].message.tool_calls, undefined);
  assert.match(third.body.choices[0].message.content, /complete analysis finished/);

  // History from a previous turn must not skip this turn's work.
  const nextTurn = stubResponse({
    messages: [
      userTurn,
      toolCallMessage("inspect_dataset"),
      toolCallMessage("rerun_pipeline"),
      userTurn,
    ],
    tools: agentTools,
  });
  assert.equal(
    nextTurn.body.choices[0].message.tool_calls[0].function.name,
    "inspect_dataset",
  );
});

test("stub error mode is an HTTP 500, never a fake success", () => {
  const failure = stubResponse({ messages: [userTurn], tools: agentTools }, "error");
  assert.equal(failure.status, 500);
});
