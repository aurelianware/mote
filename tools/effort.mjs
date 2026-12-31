// How much each effort level helps: asks the same never-seen questions at every level and marks only the
// answer a person would read, not the scratchpad.
//
//   node tools/effort.mjs --model web/model/mote.json --cases cases.json [--part 0/4]
//
// cases.json comes from `python -m mote.effort_cases`.

import { readFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

import { Chat, Memory } from '../web/runtime/index.js';
import { loadModel } from './load-model.mjs';

const { values } = parseArgs({ options: {
  model: { type: 'string', default: 'web/model/mote.json' }, cases: { type: 'string' }, part: { type: 'string', default: '0/1' },
} });
const [part, parts] = values.part.split('/').map(Number);
const { model, tokenizer } = loadModel(values.model);
const cases = JSON.parse(readFileSync(values.cases, 'utf8')).filter((_, i) => i % parts === part);
const table = {};
for (const c of cases) {
  for (const [effort, answers] of Object.entries(c.answers)) {
    const chat = new Chat({ model, tokenizer, memory: new Memory(c.mem) });
    let done;
    const options = { temperature: 0, calculator: c.calc, record: false, effort };
    for (const event of chat.respond(c.user, options)) if (event.type === 'done') done = event;
    const row = ((table[c.skill] ??= {})[effort] ??= [0, 0, 0]);
    row[0] += answers.includes(done.answer);
    row[1]++;
    row[2] += done.tokens;
  }
}
console.log(JSON.stringify(table));
