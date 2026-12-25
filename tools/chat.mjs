// Talk to Mote in the terminal.
//
//   node tools/chat.mjs [--model web/model/mote.json] [--temperature 0.8] [--no-calc] ["a message" ...]
//
// With messages as arguments it answers them and exits; otherwise it reads lines.

import { createInterface } from 'node:readline';
import { parseArgs } from 'node:util';

import { Chat } from '../web/runtime/index.js';
import { loadModel } from './load-model.mjs';

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    model: { type: 'string', default: 'web/model/mote.json' },
    temperature: { type: 'string', default: '0.8' },
    'no-calc': { type: 'boolean', default: false },
  },
});

const { model, tokenizer } = loadModel(values.model);
const chat = new Chat({ model, tokenizer, seed: Date.now() >>> 0 });

function say(message) {
  const options = { temperature: Number(values.temperature), calculator: !values['no-calc'], record: false };
  for (const event of chat.respond(message, options)) {
    if (event.type !== 'done') continue;
    for (const think of event.thinks) console.log(`  (thinks) ${think}`);
    for (const call of event.calls) console.log(`  (tool)   ${call.call} -> ${call.result}`);
    for (const note of event.notes) console.log(`  (notes)  ${note.text}`);
    console.log(`mote> ${event.answer}${event.reason === 'eot' ? '' : ` [stopped: ${event.reason}]`}`);
  }
}

if (positionals.length) {
  for (const message of positionals) {
    console.log(`you>  ${message}`);
    say(message);
  }
} else {
  const lines = createInterface({ input: process.stdin, output: process.stdout, prompt: 'you>  ' });
  lines.prompt();
  lines.on('line', (line) => {
    if (line.trim()) say(line);
    lines.prompt();
  });
}
