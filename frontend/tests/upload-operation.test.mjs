import assert from "node:assert/strict";
import test from "node:test";

import {
  clearPendingUpload,
  ensurePendingUpload,
  isConfirmedUploadSession,
  matchesUploadSelection,
  pendingUploadStorageKey,
  readPendingUpload,
  uploadFailureMessage,
  uploadFailureOutcome,
  uploadProgressStage,
  UploadSubmissionGate,
} from "../src/features/dashboard/upload-operation.ts";
import { xhrUpload } from "../src/lib/api/upload-transport.ts";

const userId = "user-17";
const firstKey = "11111111-1111-4111-8111-111111111111";
const secondKey = "22222222-2222-4222-8222-222222222222";
const selection = {
  fileName: "customers.csv",
  fileSize: 1200,
  fileLastModified: 1730000000000,
  name: "Customers",
  targetColumn: "churned",
};

class MemoryStorage {
  values = new Map();

  getItem(key) {
    return this.values.get(key) ?? null;
  }

  setItem(key, value) {
    this.values.set(key, value);
  }

  removeItem(key) {
    this.values.delete(key);
  }
}

test("uncertain retries reuse the saved key and reject a different selection", () => {
  const storage = new MemoryStorage();
  const original = ensurePendingUpload(storage, userId, selection, () => firstKey);
  const retry = ensurePendingUpload(storage, userId, selection, () => secondKey);

  assert.equal(retry.idempotencyKey, firstKey);
  assert.equal(matchesUploadSelection(retry, selection), true);
  assert.equal(matchesUploadSelection(retry, { ...selection, fileSize: 1201 }), false);
  assert.equal(readPendingUpload(storage, userId).idempotencyKey, original.idempotencyKey);
  assert.equal(storage.getItem(pendingUploadStorageKey("another-user")), null);
});

test("a definitive successful result clears only the matching operation key", () => {
  const storage = new MemoryStorage();
  ensurePendingUpload(storage, userId, selection, () => firstKey);
  assert.equal(clearPendingUpload(storage, userId, secondKey), false);
  assert.equal(clearPendingUpload(storage, userId, firstKey), true);
  assert.equal(readPendingUpload(storage, userId), null);
  assert.equal(isConfirmedUploadSession({ id: "s1", name: "Customers", status: "created", source_type: "upload" }), true);
  assert.equal(isConfirmedUploadSession({ id: "s1" }), false);
});

test("progress moves from uploading to server processing only after transfer completes", () => {
  assert.equal(uploadProgressStage(40, 100), "uploading");
  assert.equal(uploadProgressStage(100, 100), "processing");
  assert.equal(uploadProgressStage(100, null), "uploading");
});

test("network failures, timeouts, cancellation, and server errors retain the retry key", () => {
  for (const failure of [
    { cancelled: false },
    { cancelled: false, status: 500 },
    { cancelled: false, status: 409 },
    { cancelled: true },
  ]) {
    assert.equal(uploadFailureOutcome(failure).clearPendingOperation, false);
  }
  assert.match(uploadFailureMessage({ cancelled: false, networkOrTimeout: true }), /same file and details/);
  assert.match(uploadFailureMessage({ cancelled: true, networkOrTimeout: false }), /^Upload cancelled\./);
  assert.match(uploadFailureMessage({ cancelled: false, networkOrTimeout: false, status: 409 }), /Check your dataset list/);
  assert.equal(uploadFailureOutcome({ cancelled: true }).state, "cancelled");
});

test("definitive validation responses release the pending key and remain actionable", () => {
  for (const status of [400, 401, 403, 413, 422]) {
    assert.equal(uploadFailureOutcome({ cancelled: false, status }).clearPendingOperation, true);
  }
  assert.match(uploadFailureMessage({ cancelled: false, networkOrTimeout: false, status: 422 }), /file type/);
  assert.match(uploadFailureMessage({ cancelled: false, networkOrTimeout: false, status: 413 }), /size limit/);
});

test("submission gate blocks accidental duplicate submits while an upload is active", () => {
  const gate = new UploadSubmissionGate();
  assert.equal(gate.tryStart(), true);
  assert.equal(gate.tryStart(), false);
  gate.release();
  assert.equal(gate.tryStart(), true);
});

class FakeXMLHttpRequest {
  static instances = [];

  constructor() {
    this.upload = {};
    this.requestHeaders = new Map();
    this.status = 201;
    this.statusText = "Created";
    this.responseText = '{"created":true}';
    this.withCredentials = false;
    FakeXMLHttpRequest.instances.push(this);
  }

  open(method, url, async) {
    this.method = method;
    this.url = url;
    this.async = async;
  }

  setRequestHeader(name, value) {
    this.requestHeaders.set(name, value);
  }

  getAllResponseHeaders() {
    return "content-type: application/json\r\nx-upload-result: confirmed\r\n";
  }

  send(body) {
    this.body = body;
  }

  abort() {
    this.onabort?.();
  }
}

test("multipart transport reports progress and returns the backend response", async () => {
  const originalXhr = globalThis.XMLHttpRequest;
  FakeXMLHttpRequest.instances = [];
  globalThis.XMLHttpRequest = FakeXMLHttpRequest;
  try {
    const progress = [];
    const form = new FormData();
    form.set("name", "Customers");
    const request = xhrUpload(
      "https://api.example.test/sessions/upload",
      {
        method: "POST",
        headers: { "Idempotency-Key": firstKey },
        credentials: "include",
      },
      form,
      (event) => progress.push(event),
    );
    const xhr = FakeXMLHttpRequest.instances[0];
    assert.equal(xhr.method, "POST");
    assert.equal(xhr.requestHeaders.get("idempotency-key"), firstKey);
    assert.equal(xhr.withCredentials, true);
    assert.equal(xhr.body, form);
    xhr.upload.onprogress({ loaded: 40, total: 100, lengthComputable: true });
    xhr.upload.onprogress({ loaded: 80, total: 0, lengthComputable: false });
    xhr.onload();

    const response = await request;
    assert.deepEqual(progress, [{ loaded: 40, total: 100 }, { loaded: 80, total: null }]);
    assert.equal(response.status, 201);
    assert.equal(response.headers.get("x-upload-result"), "confirmed");
    assert.deepEqual(await response.json(), { created: true });
  } finally {
    globalThis.XMLHttpRequest = originalXhr;
  }
});

test("multipart transport abort and network failure reject without manufacturing success", async () => {
  const originalXhr = globalThis.XMLHttpRequest;
  globalThis.XMLHttpRequest = FakeXMLHttpRequest;
  try {
    const form = new FormData();
    const controller = new AbortController();
    const cancelled = xhrUpload("https://api.example.test/upload", {
      method: "POST",
      signal: controller.signal,
    }, form, () => {});
    controller.abort();
    await assert.rejects(cancelled, { name: "AbortError" });

    const failed = xhrUpload("https://api.example.test/upload", { method: "POST" }, form, () => {});
    FakeXMLHttpRequest.instances.at(-1).onerror();
    await assert.rejects(failed, TypeError);
  } finally {
    globalThis.XMLHttpRequest = originalXhr;
  }
});
