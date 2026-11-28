import assert from "node:assert/strict";
import test from "node:test";

import {
  PENDING_REFRESH_STORAGE_KEY,
  PendingRefreshUnavailableError,
  getPendingRefreshStorage,
  readPendingRefreshKey,
  withPendingRefreshKey,
} from "../src/features/auth/pending-refresh.ts";

class MemoryStorage {
  constructor() {
    this.values = new Map();
  }

  getItem(key) {
    return this.values.get(key) ?? null;
  }

  removeItem(key) {
    this.values.delete(key);
  }

  setItem(key, value) {
    this.values.set(key, value);
  }
}

function immediateLocks(onAcquire = () => {}) {
  return {
    request: async (_name, _options, callback) => {
      onAcquire();
      return callback({ name: "automl-agent-auth-refresh", mode: "exclusive" });
    },
  };
}

function queuedLocks() {
  let tail = Promise.resolve();
  return {
    request: (_name, _options, callback) => {
      const previous = tail;
      let release;
      tail = new Promise((resolve) => { release = resolve; });
      return previous
        .then(() => callback({ name: "automl-agent-auth-refresh", mode: "exclusive" }))
        .finally(() => release());
    },
  };
}

function assertUnavailable(reason) {
  return (error) => error instanceof PendingRefreshUnavailableError && error.reason === reason;
}

test("pending refresh key is read only after the Web Lock is acquired", async () => {
  const storage = new MemoryStorage();
  storage.setItem(PENDING_REFRESH_STORAGE_KEY, "11111111-1111-4111-8111-111111111111");
  let lockAcquired = false;
  const originalGetItem = storage.getItem.bind(storage);
  storage.getItem = (key) => {
    assert.equal(lockAcquired, true, "storage must not be read before the lock");
    return originalGetItem(key);
  };

  const key = await withPendingRefreshKey(
    async (idempotencyKey) => idempotencyKey,
    { localStorage: storage, locks: immediateLocks(() => { lockAcquired = true; }) },
  );

  assert.equal(key, "11111111-1111-4111-8111-111111111111");
});

test("unavailable localStorage prevents a refresh operation", async () => {
  let calls = 0;
  await assert.rejects(
    () => withPendingRefreshKey(async () => { calls += 1; }, {
      localStorage: null,
      locks: immediateLocks(),
    }),
    assertUnavailable("storage"),
  );
  assert.equal(calls, 0);
});

test("a throwing localStorage property prevents a refresh operation", async () => {
  const storage = getPendingRefreshStorage({
    get localStorage() {
      throw new Error("storage blocked");
    },
  });
  let calls = 0;
  assert.equal(storage, null);
  await assert.rejects(
    () => withPendingRefreshKey(async () => { calls += 1; }, {
      localStorage: storage,
      locks: immediateLocks(),
    }),
    assertUnavailable("storage"),
  );
  assert.equal(calls, 0);
});

test("a failed localStorage write prevents a refresh operation", async () => {
  const storage = new MemoryStorage();
  storage.setItem = () => { throw new Error("quota exceeded"); };
  let calls = 0;
  await assert.rejects(
    () => withPendingRefreshKey(async () => { calls += 1; }, {
      localStorage: storage,
      locks: immediateLocks(),
    }),
    assertUnavailable("storage"),
  );
  assert.equal(calls, 0);
});

test("a failed persistence read-back prevents a refresh operation", async () => {
  const storage = new MemoryStorage();
  storage.setItem = () => {};
  let calls = 0;
  await assert.rejects(
    () => withPendingRefreshKey(async () => { calls += 1; }, {
      localStorage: storage,
      locks: immediateLocks(),
    }),
    assertUnavailable("storage"),
  );
  assert.equal(calls, 0);
});

test("an uncertain refresh preserves its key for a later retry", async () => {
  const storage = new MemoryStorage();
  const uncertain = new Error("network response lost");
  let firstKey = "";

  await assert.rejects(
    () => withPendingRefreshKey(async (key) => {
      firstKey = key;
      throw uncertain;
    }, { localStorage: storage, locks: immediateLocks() }),
    uncertain,
  );

  assert.deepEqual(readPendingRefreshKey(storage), { available: true, key: firstKey });
  const retriedKey = await withPendingRefreshKey(
    async (key) => key,
    { localStorage: storage, locks: immediateLocks() },
  );
  assert.equal(retriedKey, firstKey);
});

test("simultaneous tabs reuse the persisted key after an uncertain first attempt", async () => {
  const storage = new MemoryStorage();
  const locks = queuedLocks();
  let firstKey = "";
  let releaseFirst;
  let enteredFirst;
  const firstEntered = new Promise((resolve) => { enteredFirst = resolve; });

  const first = withPendingRefreshKey(
    async (key) => new Promise((_resolve, reject) => {
      firstKey = key;
      enteredFirst();
      releaseFirst = () => reject(new Error("network response lost"));
    }),
    { localStorage: storage, locks },
  );
  await firstEntered;

  const second = withPendingRefreshKey(
    async (key) => key,
    { localStorage: storage, locks },
  );
  releaseFirst();
  await assert.rejects(first, /network response lost/);
  assert.equal(await second, firstKey);
});

test("Web Locks unavailable fails closed without sending competing refresh operations", async () => {
  const storage = new MemoryStorage();
  let calls = 0;
  await assert.rejects(
    () => withPendingRefreshKey(async () => { calls += 1; }, {
      localStorage: storage,
      locks: null,
    }),
    assertUnavailable("coordination"),
  );
  assert.equal(calls, 0);
  assert.deepEqual(readPendingRefreshKey(storage), { available: true, key: null });
});
