// The .mote checkpoint format (SPEC section 7) and base64 helpers for the web wrapper.
//
//   bytes 0..3    "MOTE"
//   bytes 4..7    uint32 version = 1
//   bytes 8..11   uint32 N = length of the JSON header in bytes
//   bytes 12..    N bytes of UTF-8 JSON, then zero padding to a multiple of 8  -> dataStart
//   dataStart..   tensor data; tensor i lives at dataStart + tensors[i].offset
//
// Everything is little-endian. All reads and writes go through a DataView, so the code
// is independent of the byte order of the machine and of the alignment of the buffer.
//
// Three tensor encodings:
//   f32  IEEE float32
//   f16  IEEE float16, rounded to nearest even
//   q8   2-D tensors only: one float32 scale per row, then int8 values;
//        value = int8 * scale, scale = max|row| / 127. The error of a value is at most half
//        a step, max|row| / 254: 0.4 % of the largest value in its row.

import { normalizeConfig, paramSpec, shapeSize } from './config.js';

const MAGIC = [0x4d, 0x4f, 0x54, 0x45]; // "MOTE"
const VERSION = 1;
const PREAMBLE = 12;                     // magic + version + header length

const align8 = (n) => Math.ceil(n / 8) * 8;

/** A Uint8Array over an ArrayBuffer or over the bytes of any typed array / DataView / Node Buffer. */
function asBytes(data) {
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  if (ArrayBuffer.isView(data)) return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  throw new TypeError('expected an ArrayBuffer or a typed array');
}

/** Bytes a tensor occupies in the file. */
function encodedSize(dtype, shape) {
  const count = shapeSize(shape);
  if (dtype === 'f32') return 4 * count;
  if (dtype === 'f16') return 2 * count;
  if (dtype === 'q8' && shape.length === 2) return 4 * shape[0] + count;
  throw new Error(`unsupported tensor encoding ${dtype} for shape [${shape}]`);
}

// ---------------------------------------------------------------------------------------
// float16
// ---------------------------------------------------------------------------------------

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

/** Bits of the float16 nearest to `value` (ties to even), computed from the float32 bit pattern. */
function floatToHalfBits(value) {
  f32Scratch[0] = value;
  const bits = u32Scratch[0];
  const sign = (bits >>> 16) & 0x8000;
  const exponent = (bits >>> 23) & 0xff;
  const mantissa = bits & 0x7fffff;
  if (exponent === 0xff) return sign | 0x7c00 | (mantissa ? 0x200 : 0); // infinity or NaN
  const halfExponent = exponent - 127 + 15;
  if (halfExponent >= 0x1f) return sign | 0x7c00;                       // too large: infinity
  if (halfExponent <= 0) {
    // Subnormal half (or zero): the value is m * 2^-24 with a 10-bit m.
    if (halfExponent < -10) return sign;                                // below half the smallest subnormal
    const full = mantissa | 0x800000;                                   // restore the implicit leading 1
    const shift = 14 - halfExponent;
    const half = full >>> shift;
    const rest = full & ((1 << shift) - 1);
    const tie = 1 << (shift - 1);
    return sign | (half + (rest > tie || (rest === tie && (half & 1)) ? 1 : 0));
  }
  // Normal half: keep the top 10 mantissa bits, round on the 13 dropped ones.
  // A carry out of the mantissa correctly bumps the exponent (up to infinity).
  const half = (halfExponent << 10) | (mantissa >>> 13);
  const rest = mantissa & 0x1fff;
  return sign | (half + (rest > 0x1000 || (rest === 0x1000 && (half & 1)) ? 1 : 0));
}

const HALF_EXPONENT = Float64Array.from({ length: 32 }, (_, e) => 2 ** (e - 15));

function halfBitsToFloat(bits) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 0x1f;
  const mantissa = bits & 0x3ff;
  if (exponent === 0) return sign * mantissa * 2 ** -24;
  if (exponent === 31) return mantissa ? NaN : sign * Infinity;
  return sign * (1 + mantissa / 1024) * HALF_EXPONENT[exponent];
}

// ---------------------------------------------------------------------------------------
// Tensor encoding and decoding
// ---------------------------------------------------------------------------------------

function writeTensor(view, start, dtype, shape, data) {
  if (dtype === 'f32') {
    for (let i = 0; i < data.length; i++) view.setFloat32(start + 4 * i, data[i], true);
  } else if (dtype === 'f16') {
    for (let i = 0; i < data.length; i++) view.setUint16(start + 2 * i, floatToHalfBits(data[i]), true);
  } else {
    const [rows, cols] = shape;
    const values = start + 4 * rows;
    for (let r = 0; r < rows; r++) {
      let maxAbs = 0;
      for (let c = 0; c < cols; c++) maxAbs = Math.max(maxAbs, Math.abs(data[r * cols + c]));
      // The scale is rounded to float32 first, so that encoder and decoder use the same number.
      // An all-zero row gets scale 1.
      const scale = Math.fround(maxAbs / 127) || 1;
      view.setFloat32(start + 4 * r, scale, true);
      for (let c = 0; c < cols; c++) {
        const q = data[r * cols + c] / scale;
        const rounded = Math.sign(q) * Math.floor(Math.abs(q) + 0.5); // round half away from zero
        view.setInt8(values + r * cols + c, Math.max(-127, Math.min(127, rounded)));
      }
    }
  }
}

function readTensor(view, start, dtype, shape) {
  const out = new Float32Array(shapeSize(shape));
  if (dtype === 'f32') {
    for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(start + 4 * i, true);
  } else if (dtype === 'f16') {
    for (let i = 0; i < out.length; i++) out[i] = halfBitsToFloat(view.getUint16(start + 2 * i, true));
  } else {
    const [rows, cols] = shape;
    const values = start + 4 * rows;
    for (let r = 0; r < rows; r++) {
      const scale = view.getFloat32(start + 4 * r, true);
      for (let c = 0; c < cols; c++) out[r * cols + c] = view.getInt8(values + r * cols + c) * scale;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------

/**
 * Decode a .mote file.
 * @param {ArrayBuffer|ArrayBufferView} data
 * @returns {{config: object, vocab: string[], params: Map<string, Float32Array>, meta: object}}
 *   `params` holds freshly allocated Float32Arrays (whatever the encoding in the file), in file order.
 */
export function parseCheckpoint(data) {
  const bytes = asBytes(data);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length < PREAMBLE || MAGIC.some((byte, i) => bytes[i] !== byte)) {
    throw new Error('not a Mote checkpoint: the file does not start with "MOTE"');
  }
  const version = view.getUint32(4, true);
  if (version !== VERSION) throw new Error(`unsupported checkpoint version ${version} (this engine reads version ${VERSION})`);
  const headerLength = view.getUint32(8, true);
  if (PREAMBLE + headerLength > bytes.length) throw new Error('checkpoint is truncated inside its header');

  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(PREAMBLE, PREAMBLE + headerLength)));
  if (header === null || typeof header !== 'object' || typeof header.config !== 'object'
      || !Array.isArray(header.vocab) || !Array.isArray(header.tensors)) {
    throw new Error('checkpoint header must contain config, vocab and tensors');
  }
  const dataStart = align8(PREAMBLE + headerLength);

  const params = new Map();
  for (const { name, shape, dtype, offset, nbytes } of header.tensors) {
    if (params.has(name)) throw new Error(`tensor ${name} appears twice in the checkpoint`);
    if (!Array.isArray(shape) || encodedSize(dtype, shape) !== nbytes) {
      throw new Error(`tensor ${name}: ${nbytes} bytes do not match shape [${shape}] encoded as ${dtype}`);
    }
    if (!Number.isInteger(offset) || offset < 0 || offset % 8 !== 0) {
      throw new Error(`tensor ${name}: offset ${offset} is not a non-negative multiple of 8`);
    }
    const start = dataStart + offset;
    if (start + nbytes > bytes.length) throw new Error(`checkpoint is truncated inside tensor ${name}`);
    params.set(name, readTensor(view, start, dtype, shape));
  }
  return { config: header.config, vocab: header.vocab, params, meta: header.meta ?? {} };
}

/**
 * Encode a model as a .mote file.
 * @param {{config: object, vocab: string[], params: Map<string, Float32Array>, meta?: object}} checkpoint
 * @param {'f32'|'f16'|'q8'} dtype encoding of the matrices; with 'q8' the 1-D tensors stay 'f32'
 * @returns {ArrayBuffer}
 */
export function serializeCheckpoint({ config, vocab, params, meta = {} }, dtype = 'f32') {
  if (dtype !== 'f32' && dtype !== 'f16' && dtype !== 'q8') throw new Error(`unknown checkpoint dtype ${dtype}`);
  const cleanConfig = normalizeConfig(config);

  // Lay the tensors out in canonical order, each starting on a multiple of 8 bytes.
  const tensors = [];
  let dataLength = 0;
  for (const { name, shape } of paramSpec(cleanConfig)) {
    const data = params.get(name);
    if (!(data instanceof Float32Array) || data.length !== shapeSize(shape)) {
      throw new Error(`parameter ${name} is missing or does not have shape [${shape}]`);
    }
    const encoding = dtype === 'q8' && shape.length !== 2 ? 'f32' : dtype;
    const offset = align8(dataLength);
    const nbytes = encodedSize(encoding, shape);
    tensors.push({ name, shape, dtype: encoding, offset, nbytes });
    dataLength = offset + nbytes;
  }

  const header = new TextEncoder().encode(JSON.stringify({ config: cleanConfig, vocab, tensors, meta }));
  const dataStart = align8(PREAMBLE + header.length);
  const buffer = new ArrayBuffer(dataStart + dataLength); // zero-filled: the padding is already there
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  bytes.set(MAGIC, 0);
  view.setUint32(4, VERSION, true);
  view.setUint32(8, header.length, true);
  bytes.set(header, PREAMBLE);
  for (const tensor of tensors) {
    writeTensor(view, dataStart + tensor.offset, tensor.dtype, tensor.shape, params.get(tensor.name));
  }
  return buffer;
}

// ---------------------------------------------------------------------------------------
// base64 (for web/model/mote.json). Hand-written so that it needs neither Buffer nor atob/btoa
// and behaves the same in Node, browsers and workers.
// ---------------------------------------------------------------------------------------

const BASE64_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const BASE64_CODES = Uint8Array.from(BASE64_ALPHABET, (char) => char.charCodeAt(0));
const BASE64_VALUES = new Int8Array(128).fill(-1);
for (let value = 0; value < 64; value++) BASE64_VALUES[BASE64_CODES[value]] = value;
const PAD = '='.charCodeAt(0);
const IGNORED = -2; // padding and whitespace
for (const char of '=\n\r\t ') BASE64_VALUES[char.charCodeAt(0)] = IGNORED;

/** Encode bytes as standard base64 (with padding). */
export function bufferToBase64(data) {
  const bytes = asBytes(data);
  const CHUNK = 3 * 4096;                       // bytes per piece; a multiple of 3 so pieces join seamlessly
  const codes = new Uint8Array((CHUNK / 3) * 4);
  const pieces = [];
  for (let start = 0; start < bytes.length; start += CHUNK) {
    const end = Math.min(start + CHUNK, bytes.length);
    let n = 0;
    for (let i = start; i < end; i += 3) {
      const b0 = bytes[i];
      const b1 = i + 1 < end ? bytes[i + 1] : 0;
      const b2 = i + 2 < end ? bytes[i + 2] : 0;
      codes[n++] = BASE64_CODES[b0 >> 2];
      codes[n++] = BASE64_CODES[((b0 & 3) << 4) | (b1 >> 4)];
      codes[n++] = i + 1 < end ? BASE64_CODES[((b1 & 15) << 2) | (b2 >> 6)] : PAD;
      codes[n++] = i + 2 < end ? BASE64_CODES[b2 & 63] : PAD;
    }
    pieces.push(String.fromCharCode.apply(null, codes.subarray(0, n)));
  }
  return pieces.join('');
}

/** Decode standard base64 (padding optional, whitespace ignored) into a new ArrayBuffer. */
export function base64ToBuffer(b64) {
  let digits = 0;
  for (let i = 0; i < b64.length; i++) {
    const code = b64.charCodeAt(i);
    const value = code < 128 ? BASE64_VALUES[code] : -1;
    if (value === -1) throw new Error(`invalid base64 character at position ${i}`);
    if (value !== IGNORED) digits++;
  }
  if (digits % 4 === 1) throw new Error('invalid base64: truncated input');

  const bytes = new Uint8Array(Math.floor((digits * 3) / 4));
  let acc = 0;   // bit accumulator; only its low `bits` bits are meaningful
  let bits = 0;
  let n = 0;
  for (let i = 0; i < b64.length; i++) {
    const value = BASE64_VALUES[b64.charCodeAt(i)];
    if (value === IGNORED) continue;
    acc = (acc << 6) | value;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      bytes[n++] = (acc >>> bits) & 0xff;
    }
  }
  return bytes.buffer;
}
