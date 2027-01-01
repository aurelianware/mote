// End to end: serve web/, drive the page in Chromium and check that each view does its job.
//
//   node tests/e2e/app.e2e.mjs [--shots DIR]
//
// Needs a trained model in web/model/ and Playwright installed (it is not a dependency of
// the project). Run with `npm run e2e`.

import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import assert from 'node:assert/strict';

const { chromium, devices } = createRequire(import.meta.url)('playwright');
const { values } = parseArgs({ options: { shots: { type: 'string', default: '' } } });
const root = fileURLToPath(new URL('../../web/', import.meta.url));
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };

const server = createServer(async (request, response) => {
  const path = normalize(decodeURIComponent(new URL(request.url, 'http://x').pathname)).replace(/^\/+/, '');
  try {
    const body = await readFile(join(root, path || 'index.html'));
    response.writeHead(200, { 'content-type': TYPES[extname(path || 'index.html')] ?? 'application/octet-stream' });
    response.end(body);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const url = `http://127.0.0.1:${server.address().port}/`;
const browser = await chromium.launch();

async function open(options) {
  const page = await (await browser.newContext(options)).newPage();
  const problems = [];
  page.on('console', (m) => { if (m.type() === 'error') problems.push(m.text()); });
  page.on('pageerror', (e) => problems.push(e.message));
  // Fonts come from another host; the page must work without them.
  await page.route(/fonts\.(googleapis|gstatic)\.com/, (route) => route.fulfill({ status: 200, body: '' }));
  await page.goto(url);
  await page.waitForFunction(() => !document.getElementById('send').disabled, null, { timeout: 60000 });
  return { page, problems };
}

const idle = (page) => page.waitForFunction(() => !document.getElementById('send').disabled, null, { timeout: 60000 });
async function ask(page, text) {
  await page.fill('#message', text);
  await page.click('#send');
  await idle(page);
  return page.locator('.turn').last().innerText();
}
const shot = async (page, name) => values.shots && page.screenshot({ path: join(values.shots, `${name}.png`) });
const noOverflow = async (page) =>
  assert.ok((await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)) <= 0, 'the page scrolls sideways');

let failed = 0;
async function check(name, body) {
  try {
    await body();
    console.log(`ok   ${name}`);
  } catch (error) {
    failed++;
    console.log(`FAIL ${name}\n     ${error.message.split('\n').join('\n     ')}`);
  }
}

const desktop = await open({ viewport: { width: 1440, height: 900 } });
const { page } = desktop;
const modelReady = (page, params) => page.waitForFunction((n) =>
  !document.getElementById('send').disabled && document.getElementById('bar-params').textContent === n, params, { timeout: 60000 });
const pickPlan = async (page, name) => {
  await page.click('a[href="#plans"]');
  await page.locator('.plan', { has: page.locator('h2', { hasText: new RegExp(`^${name}$`) }) }).locator('button').click();
  await page.click('a[href="#chat"]');
};
await page.evaluate(() => localStorage.clear());
await page.reload();
await idle(page);

await check('Free runs Mote Mini and the bigger models are locked', async () => {
  await modelReady(page, '208,512');
  const options = await page.$$eval('#model-pick option', (all) => all.map((o) => [o.textContent, o.disabled]));
  assert.deepEqual(options, [['Mote Mini', false], ['Mote (needs Pro)', true], ['Mote Big (needs Ultra)', true], ['Mote Ultra (needs Ultra)', true]]);
  assert.match(await ask(page, 'how big are you'), /209 thousand/);
});

await check('Ultra can pick Mote Big, and older replies can still be inspected', async () => {
  await pickPlan(page, 'Ultra');
  await modelReady(page, '1,220,352');
  await page.selectOption('#model-pick', 'big');
  await modelReady(page, '4,849,152');
  assert.match(await ask(page, 'how big are you'), /4\.8 million/);
  await page.locator('.turn').first().locator('.inspect-turn').click();
  assert.equal(await page.locator('#layers li').count(), 4, 'Mini has 4 layers');
});

await check('Ultra can pick Mote Ultra, which knows history and space', async () => {
  await page.selectOption('#model-pick', 'ultra');
  await modelReady(page, '10,665,216');
  assert.match(await ask(page, 'how big are you'), /10\.6 million/);
  assert.match(await ask(page, 'when did world war 2 end'), /1945/);
  assert.match(await ask(page, 'how far away is the moon'), /384,000/);
  await page.selectOption('#model-pick', 'big');
  await modelReady(page, '4,849,152');
});

await check('higher effort uses more and warns when Mote is unsure', async () => {
  const used = () => page.evaluate(() => JSON.parse(localStorage.getItem('mote.sent')).at(-1)[1]);
  const options = await page.$$eval('#effort-pick option', (all) => all.map((o) => [o.textContent, o.disabled]));
  assert.deepEqual(options, [['Low (coming soon)', true], ['Medium (100% usage)', false], ['High (150% usage)', false],
    ['Extra high (220% usage)', false], ['Maximum (300% usage)', false]]);
  assert.equal(await page.locator('#effort-pick').inputValue(), 'medium');
  await page.selectOption('#model-pick', 'mini');
  await modelReady(page, '208,512');
  await page.fill('#temperature', '0');
  const odd = 'what does gravity mean';
  assert.doesNotMatch(await ask(page, odd), /not sure about this one/);
  await page.selectOption('#effort-pick', 'max');
  assert.match(await ask(page, odd), /not sure about this one/);
  assert.equal(await used(), 3);
  assert.doesNotMatch(await ask(page, 'tell me a joke'), /not sure about this one/);
  assert.doesNotMatch(await ask(page, '12+30'), /not sure about this one/);
  await shot(page, 'effort');
  await page.reload();
  await modelReady(page, '208,512');
  assert.equal(await page.locator('#effort-pick').inputValue(), 'max', 'the effort is remembered');
  await page.selectOption('#effort-pick', 'medium');
  await page.selectOption('#model-pick', 'big');
  await modelReady(page, '4,849,152');
});

await check('going down a plan takes the bigger model away', async () => {
  await pickPlan(page, 'Pro');
  await modelReady(page, '1,220,352');
  assert.equal(await page.locator('#model-pick').inputValue(), 'mote');
  await page.reload();
  await modelReady(page, '1,220,352');
  assert.match(await ask(page, 'how big are you'), /1\.2 million/);
  await page.evaluate(() => { const plan = localStorage.getItem('mote.plan'); localStorage.clear(); localStorage.setItem('mote.plan', plan); });
  await page.reload();
  await modelReady(page, '1,220,352');
});
await page.fill('#temperature', '0');

await check('it remembers a name and uses it', async () => {
  assert.match(await ask(page, 'my name is Sam'), /name=Sam/);
  assert.match(await ask(page, 'what is my name?'), /Your name is Sam\./);
  assert.equal(await page.locator('#slots .slot.is-filled').count(), 1);
});
await check('nothing on the page sends a message by itself', async () => {
  assert.equal(await page.locator('.chip, #chips').count(), 0);
});
await check('you can write in the notebook and Mote remembers it', async () => {
  await page.click('#notebook-open');
  await page.fill('#note-age', '500');
  await page.click('#notebook-form button[type=submit]');
  assert.match(await page.locator('#notebook-problem').innerText(), /1 to 120/);
  await page.fill('#note-age', '');
  await page.fill('#note-pet', 'biscuit');
  await page.fill('#note-color', 'Green');
  await shot(page, 'notebook');
  await page.click('#notebook-form button[type=submit]');
  assert.ok(!(await page.locator('#notebook-form').isVisible()));
  assert.match(await ask(page, 'what is my favorite color?'), /Your favorite color is green\./);
  await page.reload();
  await idle(page);
  await page.fill('#temperature', '0');
  assert.match(await ask(page, "what is my pet's name?"), /Biscuit/);
});
await check('it uses the calculator', async () => {
  const reply = await ask(page, 'what is 4827 * 1956?');
  assert.match(reply, /9441612/);
  assert.match(reply, /Calculator/i);
});
await check('without the calculator it shows its working', async () => {
  await page.locator('#calculator').dispatchEvent('click');
  const reply = await ask(page, 'what is 45+38');
  assert.match(reply, /Thinking/i);
  assert.match(reply, /83/);
  await page.locator('#calculator').dispatchEvent('click');
});
await check('the inspector shows candidates, layers and attention', async () => {
  await page.locator('.turn').last().locator('.answer .ch').first().click();
  assert.equal(await page.locator('#cands li').count(), 5);
  assert.equal(await page.locator('#layers li').count(), 6);
  assert.equal(await page.locator('#plate .well').count(), 24);
  assert.ok(await page.locator('#context .c').count() > 20);
  await page.locator('#plate .well').nth(5).click();
  assert.match(await page.locator('#att-name').innerText(), /Layer \d, head \d/);
  await shot(page, 'chat');
  await noOverflow(page);
});
await check('the exam runs and marks answers', async () => {
  await page.click('.nav a[href="#exam"]');
  await page.click('#exam-run');
  await page.waitForSelector('#assay tr', { timeout: 60000 });
  await page.waitForTimeout(2500);
  await page.click('#exam-run');
  assert.match(await page.locator('#tally').innerText(), /\d+\.\d%/);
  await shot(page, 'exam');
  await noOverflow(page);
});
await check('the lab learns to reverse words', async () => {
  await page.click('.nav a[href="#lab"]');
  await page.click('#lab-start');
  await page.waitForFunction(() => parseInt(document.getElementById('lab-accuracy').textContent, 10) >= 80, null, { timeout: 180000 });
  await page.click('#lab-start');
  await shot(page, 'lab');
  await noOverflow(page);
});
await check('the about page reports the model', async () => {
  await page.click('.nav a[href="#about"]');
  assert.match(await page.locator('#label-fields').innerText(), /1,220,352/);
  await shot(page, 'about');
  await noOverflow(page);
});
await check('no errors on the desktop page', async () => assert.deepEqual(desktop.problems, []));

await check('on a phone the inspector rises over the chat', async () => {
  const phone = await open({ ...devices['iPhone 13'] });
  await phone.page.click('#notebook-open');
  await noOverflow(phone.page);
  await phone.page.click('#notebook-form button[type=submit]', { trial: true });
  assert.ok(await phone.page.locator('#notebook-form').evaluate((f) => f.scrollHeight <= f.clientHeight + 1), 'Save is cut off');
  await shot(phone.page, 'phone-notebook');
  await phone.page.click('#notebook-open');
  await shot(phone.page, 'phone-start');
  await ask(phone.page, 'reverse banana');
  await phone.page.locator('.turn').last().locator('.inspect-turn').click();
  assert.ok(await phone.page.locator('#inspector').isVisible());
  await phone.page.click('.fig-tabs button[data-fig="attention"]');
  await shot(phone.page, 'phone');
  await noOverflow(phone.page);
  await phone.page.click('#close-inspector');
  assert.ok(!(await phone.page.locator('#inspector').isVisible()));
  assert.deepEqual(phone.problems, []);
});

await browser.close();
server.close();
process.exit(failed ? 1 : 0);
