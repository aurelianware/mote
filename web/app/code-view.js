// The Code page: write a short animation in JavaScript and watch it play. The code runs only in this
// browser tab; nothing is sent anywhere.

import { $ } from './dom.js';

const STARTER = `// Draw one frame. t is the time in seconds, ctx is a 2D canvas context, W and H are the canvas size.
// Keep each frame quick, or the page will slow down.
ctx.fillStyle = '#f4f1ea';
ctx.fillRect(0, 0, W, H);
const x = 160 + ((t * 300) % (W - 320));
ctx.fillStyle = '#c92a5b';
ctx.beginPath();
ctx.arc(x, H / 2, 40, 0, Math.PI * 2);
ctx.fill();
ctx.fillStyle = '#1f2733';
ctx.font = '36px sans-serif';
ctx.textAlign = 'center';
ctx.fillText('t = ' + t.toFixed(1) + ' s', W / 2, 80);
`;

export function createCodeView() {
  const editor = $('code-editor'), canvas = $('code-canvas'), ctx = canvas.getContext('2d');
  const problem = $('code-problem'), pause = $('code-pause');
  let draw = null, playing = true, clock = 0, last = null;
  editor.value = STARTER;

  /** Turns the text into a function of (ctx, t, W, H). Reports a syntax error instead of throwing. */
  function compile() {
    try {
      draw = new Function('ctx', 't', 'W', 'H', editor.value);
      problem.textContent = '';
    } catch (error) {
      draw = null;
      problem.textContent = `Your code has a problem: ${error.message}`;
    }
  }

  function drawFrame() {
    if (!draw) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    try {
      draw(ctx, clock, canvas.width, canvas.height);
    } catch (error) {
      draw = null;
      problem.textContent = `Your code stopped with an error: ${error.message}`;
    }
  }

  function loop(now) {
    if (last !== null && playing) clock += (now - last) / 1000;
    last = now;
    drawFrame();
    requestAnimationFrame(loop);
  }

  $('code-run').addEventListener('click', () => {
    compile();
    clock = 0;
    playing = true;
    pause.textContent = 'Pause';
  });
  pause.addEventListener('click', () => {
    playing = !playing;
    pause.textContent = playing ? 'Pause' : 'Play';
  });

  compile();
  requestAnimationFrame(loop);
}
