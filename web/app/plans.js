// Plans and usage: a preview only. Usage is counted in this browser, and nothing is charged.

import { $, h, store } from './dom.js';

export const PLANS = [
  { id: 'free', name: 'Free', price: 'Free', window: 10, week: 150, extra: 'Mote Mini, the smallest model' },
  { id: 'pro', name: 'Pro', price: '$17 a month', window: 50, week: 750, extra: 'Adds Mote, the standard model' },
  { id: 'max', name: 'Max', price: '$100 a month', window: 250, week: 3750, extra: 'Mini and Mote, with much more usage' },
  { id: 'ultra', name: 'Ultra', price: '$200 a month', window: 1250, week: 18750, extra: 'Adds Mote Big and Mote Ultra, the largest model, which knows history, space, countries and coding' },
];

// How much of an average message each effort uses. Every plan has all of them. Low skips the scratchpad,
// which only models trained with it do well: `soon` keeps it out of reach until those are here. And
// above medium, Mote checks how sure it was and warns when it should not be trusted (runtime/doubt.js).
export const EFFORTS = [
  { id: 'low', name: 'Low', cost: 0.7, note: 'Quick, no working out', soon: true },
  { id: 'medium', name: 'Medium', cost: 1, note: '' },
  { id: 'high', name: 'High', cost: 1.5, note: 'Warns when quite unsure' },
  { id: 'extra', name: 'Extra high', cost: 2.2, note: 'Warns when a bit unsure' },
  { id: 'max', name: 'Maximum', cost: 3, note: 'Warns at the smallest doubt' },
];

export function chosenEffort() {
  return EFFORTS.find((e) => !e.soon && e.id === store.get('effort', 'medium')) ?? EFFORTS[1];
}

const WINDOW_MS = 5 * 3600e3, WEEK_MS = 7 * 24 * 3600e3;
const fmt = (n) => n.toLocaleString('en-US');

export function currentPlan() {
  return PLANS.find((p) => p.id === store.get('plan', 'free')) ?? PLANS[0];
}

/** What was sent in the last 7 days, as [time, cost]. Older entries are plain times: one whole message. */
function sentThisWeek(now) {
  return store.get('sent', []).map((e) => (Array.isArray(e) ? e : [e, 1])).filter(([time]) => now - time < WEEK_MS);
}

/** Messages' worth of usage in the last 5 hours and the last 7 days, to one decimal. */
export function usage(now = Date.now()) {
  const sent = sentThisWeek(now);
  const total = (entries) => Math.round(10 * entries.reduce((sum, [, cost]) => sum + cost, 0)) / 10;
  return { window: total(sent.filter(([time]) => now - time < WINDOW_MS)), week: total(sent) };
}

export function recordMessage(cost = 1) {
  const now = Date.now();
  store.set('sent', [...sentThisWeek(now), [now, cost]]);
}

/** A sentence saying why the next message can't be sent, or '' when it can. */
export function limitReached(cost = 1) {
  const plan = currentPlan(), used = usage();
  if (used.window >= plan.window) return `You have used your ${fmt(plan.window)} messages for the last 5 hours. Try again later.`;
  if (used.week >= plan.week) return `You have used your ${fmt(plan.week)} messages for this week.`;
  const left = Math.round(10 * Math.min(plan.window - used.window, plan.week - used.week)) / 10;
  return cost > left ? `This effort uses ${cost} messages and you have ${left} left. Pick a lower effort.` : '';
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
