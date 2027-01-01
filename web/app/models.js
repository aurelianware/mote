// The models there are, and which plans may use them. Each was trained from scratch on the same
// curriculum. `folder` holds model/mote.json and data/*.json for that model.

import { store } from './dom.js';
import { currentPlan } from './plans.js';

export const MODELS = [
  { id: 'mini', name: 'Mote Mini', folder: 'models/mini/', plans: ['free', 'pro', 'max', 'ultra'], needs: '' },
  { id: 'mote', name: 'Mote', folder: '', plans: ['pro', 'max', 'ultra'], needs: 'Pro' },
  { id: 'big', name: 'Mote Big', folder: 'models/big/', plans: ['ultra'], needs: 'Ultra' },
  { id: 'ultra', name: 'Mote Ultra', folder: 'models/ultra/', plans: ['ultra'], needs: 'Ultra' },
];

export const allowed = (model) => model.plans.includes(currentPlan().id);

/** The model someone picked, or the plan's usual one. Big and Ultra are long downloads, so it is only ever picked. */
export function chosenModel() {
  const picked = MODELS.find((m) => m.id === store.get('model', null));
  if (picked && allowed(picked)) return picked;
  return MODELS[currentPlan().id === 'free' ? 0 : 1];
}
