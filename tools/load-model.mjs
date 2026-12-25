// Load a model in Node, from either the binary .mote file or the web page's JSON wrapper.

import { readFileSync } from 'node:fs';

import { base64ToBuffer, Mote, parseCheckpoint, Tokenizer } from '../web/engine/index.js';

export function loadModel(path) {
  const bytes = readFileSync(path);
  const buffer = String(path).endsWith('.json')
    ? base64ToBuffer(JSON.parse(bytes.toString('utf8')).data)
    : bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const { config, vocab, params, meta } = parseCheckpoint(buffer);
  return { model: new Mote(config, params), tokenizer: new Tokenizer(vocab), meta };
}
