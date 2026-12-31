// Plans and usage: a preview only. Usage is counted in this browser, and nothing is charged.

import { $, h, store } from './dom.js';

export const PLANS = [
  { id: 'free', name: 'Free', price: 'Free', window: 10, week: 150, extra: 'Mote Mini, the smallest model' },
  { id: 'pro', name: 'Pro', price: '$17 a month', window: 50, week: 750, extra: 'Adds Mote, the standard model' },
  { id: 'max', name: 'Max', price: '$100 a month', window: 250, week: 3750, extra: 'Mini and Mote, with much more usage' },
  { id: 'ultra', name: 'Ultra', price: '$200 a month', window: 1250, week: 18750, extra: 'Adds Mote Big, the largest model' },
];

const WINDOW_MS = 5 * 3600e3, WEEK_MS = 7 * 24 * 3600e3;
const fmt = (n) => n.toLocaleString('en-US');

export function currentPlan() {
  return PLANS.find((p) => p.id === store.get('plan', 'free')) ?? PLANS[0];
}

/** Messages sent in the last 5 hours and the last 7 days. */
export function usage(now = Date.now()) {
  const times = store.get('sent', []).filter((t) => now - t < WEEK_MS);
  return { window: times.filter((t) => now - t < WINDOW_MS).length, week: times.length };
}

export function recordMessage() {
  const now = Date.now();
  const times = store.get('sent', []).filter((t) => now - t < WEEK_MS);
  times.push(now);
  store.set('sent', times);
}

/** A sentence saying why the next message can't be sent, or '' when it can. */
export function limitReached() {
  const plan = currentPlan(), used = usage();
  if (used.window >= plan.window) return `You have used your ${fmt(plan.window)} messages for the last 5 hours. Try again later.`;
  if (used.week >= plan.week) return `You have used your ${fmt(plan.week)} messages for this week.`;
  return '';
}

export function createPlansView({ onChange }) {
  const grid = $('plan-grid'), meters = $('usage-meters');

  function meter(name, used, max) {
    const pct = Math.min(100, Math.round((100 * used) / max));
    return h('div', { class: 'meter' },
      h('p', {}, `${name}: ${fmt(used)} of ${fmt(max)} messages used`),
      h('div', { class: 'meter-bar' }, h('i', { style: `width:${pct}%` })));
  }

  function render() {
    const plan = currentPlan(), used = usage();
    meters.replaceChildren(meter('Last 5 hours', used.window, plan.window), meter('This week', used.week, plan.week));
    grid.replaceChildren(...PLANS.map((p) => h('article', { class: p.id === plan.id ? 'plan is-current' : 'plan' },
      h('h2', {}, p.name),
      h('p', { class: 'plan-price' }, p.price),
      h('ul', {},
        h('li', {}, `${fmt(p.window)} messages per 5 hours`),
        h('li', {}, `${fmt(p.week)} messages per week`),
        h('li', {}, p.extra)),
      h('button', {
        type: 'button', class: 'btn',
        onclick: () => { store.set('plan', p.id); render(); onChange(); },
      }, p.id === plan.id ? 'Current preview plan' : 'Try this plan'))));
  }

  render();
  return { render };
}
