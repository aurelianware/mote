// The lab's Web Worker: training happens here so the page stays responsive.

import { drive, LabRun } from './runner.js';

let driver = null;

self.onmessage = ({ data }) => {
  if (data.type === 'start') {
    driver?.stop();
    try {
      driver = drive(new LabRun(data.options), (message) => self.postMessage(message));
    } catch (error) {
      self.postMessage({ type: 'error', message: error.message });
    }
  } else if (data.type === 'pause') driver?.pause();
  else if (data.type === 'resume') driver?.resume();
  else if (data.type === 'stop') driver?.stop();
};

self.postMessage({ type: 'ready' });
