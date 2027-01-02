// Deterministic tiny image-classification fixture for the Windows
// UI E2E (Batch 05b), generated at runtime with no dependencies
// and no committed binaries: minimal truecolor PNGs written by
// hand (zlib deflate + CRC32) inside a stored (uncompressed) ZIP.
//
// Shape of the fixture, matched to backend minimums
// (IMAGE_MIN_IMAGES_PER_CLASS = 3, stratified 0.7/0.15/0.15 split
// needs >= 1 image per class in every positive split):
//   circles/ 12 unique 32x32 PNGs + 1 exact duplicate copy
//   squares/ 12 unique 32x32 PNGs
// Import stores 24 images (the duplicate is counted, not stored:
// the dataset panel shows "Duplicates: 1"), preview reports
// "24 images · circles 12, squares 12" (counts after dedupe).
// Patterns are visually distinct per class (filled disc vs filled
// square, different hues) and vary deterministically per index so
// no two unique images share bytes.

import { deflateSync } from "node:zlib";

const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c;
  }
  return table;
})();

export function crc32(buffer) {
  let crc = 0xffffffff;
  for (const byte of buffer) {
    crc = CRC_TABLE[(crc ^ byte) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const length = Buffer.alloc(4);
  length.writeUInt32BE(data.length);
  const body = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(body));
  return Buffer.concat([length, body, crc]);
}

/** Encode a 32x32 RGB image; pixel(x, y) returns [r, g, b]. */
export function encodePng32(pixel) {
  const size = 32;
  const raw = Buffer.alloc(size * (1 + size * 3));
  let offset = 0;
  for (let y = 0; y < size; y += 1) {
    raw[offset] = 0; // filter: none
    offset += 1;
    for (let x = 0; x < size; x += 1) {
      const [r, g, b] = pixel(x, y);
      raw[offset] = r;
      raw[offset + 1] = g;
      raw[offset + 2] = b;
      offset += 3;
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 2; // color type: truecolor RGB
  return Buffer.concat([
    Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", deflateSync(raw)),
    pngChunk("IEND", Buffer.alloc(0)),
  ]);
}

export function circlePng(index) {
  const cx = 12 + (index % 5) * 2;
  const cy = 12 + (Math.floor(index / 5) % 3) * 3;
  const radius = 7 + (index % 4);
  const shade = 180 + (index % 6) * 10;
  return encodePng32((x, y) => {
    const inside = (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius;
    return inside ? [shade, 70, 40] : [245, 240, 230];
  });
}

export function squarePng(index) {
  const left = 6 + (index % 5) * 2;
  const top = 6 + (Math.floor(index / 5) % 3) * 3;
  const side = 13 + (index % 4) * 2;
  const shade = 150 + (index % 6) * 12;
  return encodePng32((x, y) => {
    const inside =
      x >= left && x < left + side && y >= top && y < top + side;
    return inside ? [35, 80, shade] : [232, 238, 245];
  });
}

/** Stored-method ZIP from [{ name, data: Buffer }] entries. */
export function buildZip(entries) {
  const localParts = [];
  const centralParts = [];
  let offset = 0;
  for (const { name, data } of entries) {
    const nameBytes = Buffer.from(name, "utf8");
    const crc = crc32(data);
    const local = Buffer.alloc(30);
    local.writeUInt32LE(0x04034b50, 0);
    local.writeUInt16LE(20, 4); // version needed
    local.writeUInt16LE(0x0800, 6); // UTF-8 filename flag
    local.writeUInt16LE(0, 8); // method: stored
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(data.length, 18);
    local.writeUInt32LE(data.length, 22);
    local.writeUInt16LE(nameBytes.length, 26);
    localParts.push(local, nameBytes, data);

    const central = Buffer.alloc(46);
    central.writeUInt32LE(0x02014b50, 0);
    central.writeUInt16LE(20, 4); // version made by
    central.writeUInt16LE(20, 6); // version needed
    central.writeUInt16LE(0x0800, 8);
    central.writeUInt16LE(0, 10);
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(data.length, 20);
    central.writeUInt32LE(data.length, 24);
    central.writeUInt16LE(nameBytes.length, 28);
    central.writeUInt32LE(offset, 42);
    centralParts.push(central, nameBytes);
    offset += local.length + nameBytes.length + data.length;
  }
  const centralSize = centralParts.reduce((sum, part) => sum + part.length, 0);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(entries.length, 8);
  end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(centralSize, 12);
  end.writeUInt32LE(offset, 16);
  return Buffer.concat([...localParts, ...centralParts, end]);
}

export const IMAGE_FIXTURE = {
  classes: ["circles", "squares"],
  perClass: 12,
  storedTotal: 24,
  duplicateCopies: 1,
};

/** The importable fixture ZIP (2 classes x 12 + 1 duplicate copy). */
export function imageDatasetZip() {
  const entries = [];
  for (let i = 0; i < IMAGE_FIXTURE.perClass; i += 1) {
    entries.push({
      name: `circles/circle-${String(i).padStart(2, "0")}.png`,
      data: circlePng(i),
    });
  }
  // Exact duplicate of circles/circle-00.png under a second name:
  // stored once, counted in duplicate_image_count.
  entries.push({ name: "circles/circle-duplicate.png", data: circlePng(0) });
  for (let i = 0; i < IMAGE_FIXTURE.perClass; i += 1) {
    entries.push({
      name: `squares/square-${String(i).padStart(2, "0")}.png`,
      data: squarePng(i),
    });
  }
  return buildZip(entries);
}

/**
 * Same layout but one entry is not a PNG at all. Backend import
 * rejects the whole archive ("corrupted or not a valid ..."), so
 * the UI must show the import error and create no dataset; this
 * is the honest corrupt-image assertion (there is no partial
 * import to count).
 */
export function corruptImageDatasetZip() {
  const entries = [];
  for (let i = 0; i < 4; i += 1) {
    entries.push({ name: `circles/circle-${i}.png`, data: circlePng(i) });
    entries.push({ name: `squares/square-${i}.png`, data: squarePng(i) });
  }
  entries.push({
    name: "circles/broken.png",
    data: Buffer.from("this is not a png, whatever the extension says"),
  });
  return buildZip(entries);
}

/** One held-out-style fixture image for the prediction step. */
export function predictionPng() {
  return circlePng(7);
}
