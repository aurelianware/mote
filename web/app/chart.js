// A minimal line chart in SVG, styled by the .chart rules in app.css.

const NS = 'http://www.w3.org/2000/svg';

function svg(tag, attributes, ...children) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.append(...children);
  return node;
}

/** The smallest "nice" number >= value: 1, 2, 2.5 or 5 times a power of ten. */
function niceMax(value) {
  if (!(value > 0)) return 1;
  const power = 10 ** Math.floor(Math.log10(value));
  return [1, 2, 2.5, 4, 5, 10].map((m) => m * power).find((m) => m >= value);
}

const short = (n) => (n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : n >= 1e3 ? `${+(n / 1e3).toFixed(1)}k` : `${+n.toFixed(2)}`);

/**
 * @param {Array<[number, number]>} points in x order
 * @param {{label: string, xMax?: number, yMax?: number, xUnit?: string, format?: (y:number)=>string, width?: number}} options
 */
export function lineChart(points, { label, xMax, yMax, xUnit = '', format = short, width = 360 } = {}) {
  const height = 240, left = 38, right = width - 12, top = 16, bottom = 212;
  const maxX = xMax ?? niceMax(Math.max(1, ...points.map((p) => p[0])));
  const maxY = yMax ?? niceMax(Math.max(1e-9, ...points.map((p) => p[1])));
  const x = (v) => left + ((right - left) * v) / maxX;
  const y = (v) => bottom - ((bottom - top) * Math.min(v, maxY)) / maxY;

  const chart = svg('svg', { class: 'chart', viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': label });
  for (let i = 1; i <= 4; i++) {
    chart.append(svg('line', { class: 'gridline', x1: left, x2: right, y1: y((maxY * i) / 4), y2: y((maxY * i) / 4) }));
  }
  for (let i = 0; i <= 4; i++) {
    const v = (maxY * i) / 4;
    chart.append(svg('text', { x: left - 7, y: y(v) + 3.5, 'text-anchor': 'end' }, format(v)));
  }
  for (let i = 0; i <= 2; i++) {
    const v = (maxX * i) / 2;
    const text = i === 2 && xUnit ? `${short(v)} ${xUnit}` : short(v);
    chart.append(svg('text', { x: x(v), y: bottom + 17, 'text-anchor': i === 2 ? 'end' : i === 1 ? 'middle' : 'start' }, text));
  }
  chart.append(svg('line', { class: 'baseline', x1: left, x2: right, y1: bottom, y2: bottom }));
  if (points.length) {
    const line = points.map(([px, py]) => `${x(px).toFixed(1)},${y(py).toFixed(1)}`).join(' ');
    const [endX, endY] = points[points.length - 1];
    chart.append(
      svg('polygon', { class: 'wash', points: `${x(points[0][0])},${bottom} ${line} ${x(endX)},${bottom}` }),
      svg('polyline', { class: 'trace', points: line }),
      svg('circle', { class: 'end', cx: x(endX), cy: y(endY), r: 4.5 }),
      svg('text', { class: 'endlabel', x: Math.min(x(endX), right - 14), y: Math.max(11, y(endY) - 10), 'text-anchor': 'middle' },
        format(endY)),
    );
  }
  return chart;
}
