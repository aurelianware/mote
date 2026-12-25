// What the lab's tiny model can be asked to learn. Every task is "prompt, then answer", and
// a tenth of all prompts is set aside by hash: training never sees them, so the score shows
// whether the model learned the rule and not just the examples.

const LETTERS = 'abcdefghij';

/** FNV-1a: a small, stable string hash. */
function hash(text) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 0x01000193) >>> 0;
  return h;
}
export const isHeldOut = (prompt) => hash(prompt) % 10 === 0;

const pick = (rng, alphabet, length) => Array.from({ length }, () => alphabet[rng.int(alphabet.length)]).join('');

export const TASKS = {
  reverse: {
    label: 'Reverse a word',
    note: 'Share of new words it reverses exactly.',
    steps: 1600,
    make(rng) {
      const word = pick(rng, LETTERS, 3 + rng.int(3));
      return { prompt: `${word}>`, answer: `${[...word].reverse().join('')}\n` };
    },
  },
  sort: {
    label: 'Sort digits',
    note: 'Share of new rows of digits it sorts exactly.',
    steps: 1600,
    make(rng) {
      const digits = pick(rng, '0123456789', 3 + rng.int(3));
      return { prompt: `${digits}>`, answer: `${[...digits].sort().join('')}\n` };
    },
  },
  add: {
    label: 'Add numbers',
    note: 'Share of new sums it gets exactly right.',
    steps: 3000,
    make(rng) {
      const a = rng.int(50), b = rng.int(50);
      const two = (n) => String(n).padStart(2, '0');
      return { prompt: `${two(a)}+${two(b)}=`, answer: `${two(a + b)}\n` };
    },
  },
  text: {
    label: 'Your own text',
    note: 'Share of next characters guessed right, on the last tenth of the text, which it never trains on.',
    steps: 2000,
  },
};

export const SAMPLE_TEXT = `A mote is a speck of dust, the small thing you only notice when a beam of light falls across it.
This mote is a small mind. It reads one character at a time, and it writes one character at a time.
At first it knows nothing. Its numbers are random, and what it writes looks like the noise of rain.
It guesses the next character, and it is told what the next character really was.
Each wrong guess moves a few thousand numbers a very small step toward a better guess.
After a hundred steps it has learned that spaces come often and that words are short.
After a thousand steps it has learned the shapes of words, and it begins to sound like the page it read.
It does not understand the page. It has learned which characters tend to follow which.
The larger minds are made in much the same way, with far more numbers and far more to read.
Watch the loss fall. Watch the sentences appear. Every one of them was made of small steps.
`;
