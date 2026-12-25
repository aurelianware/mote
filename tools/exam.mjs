// Sit the held-out exam with the JavaScript engine, exactly as the browser does.
//
//   node tools/exam.mjs [--model web/model/mote.json] [--cases web/data/evalset.json] [--show 10]
//                       [--write web/data/results.json]

import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

import { runExam } from '../web/runtime/index.js';
import { loadModel } from './load-model.mjs';

const { values } = parseArgs({
  options: {
    model: { type: 'string', default: 'web/model/mote.json' },
    cases: { type: 'string', default: 'web/data/evalset.json' },
    skill: { type: 'string', default: '' },
    show: { type: 'string', default: '0' },
    json: { type: 'boolean', default: false },
    write: { type: 'string', default: '' },
  },
});

const deps = loadModel(values.model);
const cases = JSON.parse(readFileSync(values.cases, 'utf8')).cases.filter((c) => c.skill.startsWith(values.skill));
const failures = [];
const groups = { heldout: [0, 0], fixed: [0, 0] };
const started = performance.now();
const report = runExam(deps, cases, (done, total, { testCase, result }) => {
  const group = groups[testCase.heldout ? 'heldout' : 'fixed'];
  group[0] += result.pass;
  group[1]++;
  if (!result.pass) failures.push({ testCase, result });
});
const seconds = (performance.now() - started) / 1000;

const families = {};
for (const [skill, { passed, total }] of Object.entries(report.bySkill)) {
  const family = (families[skill.split('.')[0]] ??= { passed: 0, total: 0 });
  family.passed += passed;
  family.total += total;
}
const percent = ([passed, total]) => `${passed}/${total} (${((100 * passed) / Math.max(total, 1)).toFixed(1)}%)`;

if (values.write) {
  const tally = ([right, total]) => ({ right, total });
  writeFileSync(values.write, `${JSON.stringify({
    heldout: tally(groups.heldout), fixed: tally(groups.fixed), families, bySkill: report.bySkill,
  })}\n`);
}

if (values.json) {
  console.log(JSON.stringify({ groups, families, bySkill: report.bySkill, seconds }));
} else {
  console.log(`never seen in training: ${percent(groups.heldout)}`);
  console.log(`fixed questions:        ${percent(groups.fixed)}`);
  for (const [name, f] of Object.entries(families).sort()) console.log(`  ${name.padEnd(9)} ${percent([f.passed, f.total])}`);
  const worst = Object.entries(report.bySkill).filter(([, s]) => s.passed < s.total)
    .sort((a, b) => a[1].passed / a[1].total - b[1].passed / b[1].total).slice(0, 12);
  if (worst.length) console.log(`weakest skills: ${worst.map(([n, s]) => `${n} ${s.passed}/${s.total}`).join(', ')}`);
  console.log(`${cases.length} cases in ${seconds.toFixed(1)}s`);
  for (const { testCase, result } of failures.slice(0, Number(values.show))) {
    console.log(`\n[${testCase.skill}] ${testCase.user}\n  wanted ${testCase.accept[0] ?? testCase.pattern}\n  got    ${result.raw}`);
  }
}
