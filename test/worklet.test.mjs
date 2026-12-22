// Node test for NamNode and its worklet processor (no browser required).
//
// Bundles the package and the worklet, runs the latter in a stand-in for
// AudioWorkletGlobalScope and renders real models quantum by quantum. A node
// whose input goes away must sound like one that is fed silence, and must stop
// working once it has settled.
//
// Usage: npm test
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';
import { build } from 'esbuild';

const file = path => fileURLToPath(new URL(`../${path}`, import.meta.url));

const SAMPLE_RATE = 48000;
const QUANTUM = 128;
/** Longer than a model in the library takes to settle. */
const REST = 160;

let failures = 0;
function check(name, ok, detail = '') {
  const status = ok ? 'ok  ' : 'FAIL';
  console.log(`${status} ${name}${detail ? ` (${detail})` : ''}`);
  if (!ok) failures++;
}

const bundle = async (entry, options) => {
  const { outputFiles } = await build({
    entryPoints: [file(entry)],
    bundle: true,
    write: false,
    target: 'es2020',
    external: ['node:*'],
    logLevel: 'error',
    // The glue reads import.meta only under Node, which the scope below is not.
    logOverride: { 'empty-import-meta': 'silent' },
    ...options,
  });
  return outputFiles[0].text;
};
const workletCode = await bundle('src/worklet.ts', { format: 'iife' });
const wasmBytes = await readFile(file('src/wasm/nam-engine.wasm'));
const model = async name => readFile(file(`library/models/${name}`), 'utf8');

// The browser, as far as NamEngine uses it.
globalThis.fetch = async () => new Response(wasmBytes);
globalThis.AudioWorkletNode = class {
  parameters = new Map(
    ['inputGain', 'outputGain'].map(name => [name, { value: 1 }])
  );

  constructor(scope) {
    this.context = scope;
    this.processor = new scope.Processor();
    const { port } = this.processor;
    this.port = { postMessage: data => port.onmessage({ data }) };
    port.postMessage = data => this.port.onmessage({ data });
    scope.silentNode ??= this;
  }

  connect() {}
  disconnect() {}
};
const { NamEngine } = await import(
  `data:text/javascript,${encodeURIComponent(await bundle('src/index.ts', { format: 'esm' }))}`
);

/** An AudioContext: its processors share a clock and a wasm module. */
class Scope {
  destination = {};
  audioWorklet = { addModule: async () => {} };
  frame = 0;
  /** Set to a random source, nodes are rendered in a different order each time. */
  shuffle = null;
  /** Set to one, currentFrame sticks half the time, and is `behind`. */
  stick = null;
  behind = 0;
  /** nam_process() calls made so far, by any processor. */
  modelRuns = 0;

  constructor({ quantum = QUANTUM, sampleRate = SAMPLE_RATE } = {}) {
    this.quantum = quantum;
    this.sampleRate = sampleRate;
    const scope = {
      sampleRate,
      AudioWorkletProcessor: class {
        port = {};
      },
      registerProcessor: (_, ctor) => (this.Processor = ctor),
    };
    Object.defineProperty(scope, 'currentFrame', {
      get: () => this.frame - this.behind,
    });
    vm.runInNewContext(workletCode, scope);
  }

  async node(json) {
    const engine = await NamEngine.attach(this, { assetBaseUrl: 'http://x/' });
    const node = await engine.createNode();
    if (json) await node.loadModel(json);
    if (!this.module) {
      this.module = node.processor.module;
      const run = this.module._nam_process;
      this.module._nam_process = (...args) => {
        this.modelRuns++;
        return run(...args);
      };
    }
    return node;
  }

  /** One quantum of a node. `input`: a function of the frame; null for none. */
  renderNode(node, input) {
    const output = new Float32Array(this.quantum).fill(NaN);
    const inputs = input ? [output.map((_, i) => input(this.frame + i))] : [];
    node.alive = node.processor.process([inputs], [[output]], {
      inputGain: [node.inputGain.value],
      outputGain: [node.outputGain.value],
    });
    return output;
  }

  /**
   * Render `quanta` of the `[node, input]` pairs; one output each. A node
   * that is left out is cut off from the destination: the browser renders the
   * engine's own node, but not that one.
   */
  render(quanta, ...pairs) {
    const outputs = pairs.map(() => new Float32Array(quanta * this.quantum));
    for (let q = 0; q < quanta; q++) {
      const order = [-1, ...pairs.keys()];
      if (this.shuffle) order.sort(() => this.shuffle() - 0.5);
      for (const i of order) {
        if (i < 0) this.renderNode(this.silentNode, null);
        else outputs[i].set(this.renderNode(...pairs[i]), q * this.quantum);
      }
      this.frame += this.quantum;
      const stuck = this.stick !== null && this.stick() < 0.5;
      this.behind = stuck ? this.behind + this.quantum : 0;
    }
    return outputs;
  }
}

const note = frame => 0.5 * Math.sin((2 * Math.PI * 110 * frame) / SAMPLE_RATE);
const silence = () => 0;

const peak = samples => samples.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
const difference = (a, b) => peak(a.map((x, i) => x - b[i]));
const db = x => (x === 0 ? '-inf dB' : `${(20 * Math.log10(x)).toFixed(0)} dB`);

const linear = weights => ({
  version: '0.7.0',
  architecture: 'Linear',
  config: { receptive_field: weights.length, bias: false },
  weights,
  sample_rate: 48000,
});
const echo = frames =>
  linear(Array.from({ length: frames }, (_, i) => +(i === frames - 1)));
const noise = i => (Math.sin(i * 12.9898) * 43758.5453) % 1;
const reverb = linear(
  Array.from({ length: 48000 }, (_, i) => 0.025 * noise(i) * 0.9998 ** i)
);
const wrap = (architecture, config) => ({
  version: '0.7.0',
  architecture,
  config,
  weights: [],
  sample_rate: 48000,
});

/** An LSTM with one unit, which puts out nothing. */
const recurrent = sample_rate =>
  JSON.stringify({
    version: '0.7.0',
    architecture: 'LSTM',
    config: { input_size: 1, hidden_size: 1, num_layers: 1 },
    weights: Array(16).fill(0),
    sample_rate,
  });

/** Below this nothing is heard: -100 dB. */
const INAUDIBLE = 1e-5;

for (const name of ['deluxe.nam', '5153.nam']) {
  const json = await model(name);

  // The input goes away mid-note and comes back, against the same node fed
  // silence throughout.
  {
    const scope = new Scope();
    const node = await scope.node(json);
    const reference = await scope.node(json);
    const both = (quanta, input, silent = input) =>
      scope.render(quanta, [node, input], [reference, silent]);

    const [played, expected] = both(60, note);
    check(`${name}: playing is unchanged`, difference(played, expected) === 0);

    const [tail, silentTail] = both(REST, null, silence);
    check(
      `${name}: rings out when its input goes away`,
      peak(tail) > 0.01 && difference(tail, silentTail) < INAUDIBLE,
      `peak ${db(peak(tail))}, error ${db(difference(tail, silentTail))}`
    );

    const [quiet] = both(100, silence);
    check(
      `${name}: silence after a rest is silent`,
      peak(quiet) < INAUDIBLE,
      `peak ${db(peak(quiet))}`
    );

    both(60, note);
    both(REST, null, silence);
    const [attack, silentAttack] = both(60, note);
    check(
      `${name}: a note after a rest starts clean`,
      difference(attack, silentAttack) < INAUDIBLE,
      `error ${db(difference(attack, silentAttack))}`
    );

    // Too short a rest to settle: the history has moved on all the same.
    both(20, null, silence);
    const [resumed, silentResumed] = both(60, note);
    check(
      `${name}: a short rest keeps time`,
      difference(resumed, silentResumed) === 0
    );
  }

  // The same, cut off from the destination.
  {
    const scope = new Scope();
    const node = await scope.node(json);
    const reference = await scope.node(json);
    scope.render(60, [node, note], [reference, note]);
    scope.render(REST, [reference, silence]);
    const [attack, expected] = scope.render(
      60,
      [node, note],
      [reference, note]
    );
    check(
      `${name}: a note after a time out of the graph starts clean`,
      difference(attack, expected) < INAUDIBLE,
      `error ${db(difference(attack, expected))}`
    );
  }
}

// Models that hear further back than a library model, and one that says
// nothing until long after the note.
{
  const models = {
    'half-second echo': echo(24001),
    'one-second reverb': reverb,
    'two echoes in sequence': wrap('Sequential', {
      models: [echo(20001), echo(20001)],
    }),
    'an echo in a container': wrap('SlimmableContainer', {
      submodels: [
        { max_value: 0.5, model: echo(101) },
        { max_value: 1, model: echo(24001) },
      ],
    }),
  };
  const cases = Object.entries(models).map(([name, model]) => [
    name,
    JSON.stringify(model),
    48000,
  ]);
  const second = JSON.stringify(echo(48001));
  cases.push(
    ['half-second echo at 96 kHz', JSON.stringify(echo(24001)), 96000],
    // Text that NAM core reads and JSON.parse() does not.
    ['one-second echo after a byte order mark', '\ufeff' + second, 48000],
    ['one-second echo before a NUL', second + '\0', 48000]
  );
  for (const [name, json, sampleRate] of cases) {
    for (const rendered of [true, false]) {
      const scope = new Scope({ sampleRate });
      const node = await scope.node(json);
      const reference = await scope.node(json);
      const rest = quanta =>
        scope
          .render(
            quanta,
            [reference, silence],
            ...(rendered ? [[node, null]] : [])
          )
          .reverse();
      scope.render(20, [node, note], [reference, note]);
      const [tail, silentTail] = rest(750);
      const [replay] = scope.render(400, [node, silence], [reference, silence]);
      check(
        `${name}, ${rendered ? 'no input' : 'cut off'}: rings out, then silent`,
        peak(replay) < INAUDIBLE &&
          (!rendered || difference(tail, silentTail) < INAUDIBLE),
        `replay ${db(peak(replay))}`
      );
    }
  }
}

const json = await model('5153.nam');

const random = () => {
  let seed = 1;
  return () => (seed = (seed * 48271) % 2147483647) / 2147483647;
};

// While the graph is changed, Chromium's currentFrame can stand still and then
// jump, and nodes come up in another order. A model that plays through that is
// given its input and nothing else, and one that is cut off settles.
{
  const run = async wild => {
    const scope = new Scope();
    if (wild) [scope.shuffle, scope.stick] = [random(), random()];
    const node = await scope.node(json);
    const away = await scope.node(json);
    const [start] = scope.render(40, [node, note], [away, note]);
    const [middle] = scope.render(3 * REST, [node, note]);
    scope.modelRuns = 0;
    const [end, replay] = scope.render(40, [node, note], [away, silence]);
    return { outputs: [start, middle, end], replay, runs: scope.modelRuns };
  };
  const calm = await run(false);
  const wild = await run(true);
  check(
    'a stuck clock and a changing order add nothing to a playing model',
    wild.outputs.every((x, i) => difference(x, calm.outputs[i]) === 0) &&
      wild.runs === calm.runs
  );
  check(
    'and one that is cut off settles all the same',
    peak(wild.replay) < INAUDIBLE,
    `replay ${db(peak(wild.replay))}`
  );
}
for (const quanta of [1, 2, 5, 40]) {
  const scope = new Scope();
  scope.shuffle = random();
  const node = await scope.node(json);
  const reference = await scope.node(json);
  scope.render(40, [node, note], [reference, note]);
  scope.render(quanta, [reference, silence]);
  const [back, expected] = scope.render(40, [node, note], [reference, note]);
  check(
    `cut off for ${quanta} quanta: keeps time`,
    difference(back, expected) === 0
  );
}

// The work is bounded: what the model remembers, and no more than a quarter of
// a second for the DC blocker. Rendered or not.
for (const [name, file, memory] of [
  ['A1', await model('deluxe.nam'), 4092],
  ['A2', json, 6346],
  ['half-second echo', JSON.stringify(echo(24001)), 24001],
  ['recurrent, 48 kHz', recurrent(48000), 24000],
  ['recurrent, 96 kHz', recurrent(96000), 48000],
]) {
  const least = Math.ceil(memory / QUANTUM);
  const most = Math.ceil((memory + SAMPLE_RATE / 4) / QUANTUM);
  for (const rendered of [true, false]) {
    const scope = new Scope();
    const node = await scope.node(file);
    scope.render(10, [node, note]);
    scope.modelRuns = 0;
    // Out of the graph, the first quantum missed is noticed in the next.
    scope.render(most + 1, ...(rendered ? [[node, null]] : []));
    const settling = scope.modelRuns;
    scope.render(100, ...(rendered ? [[node, null]] : []));
    check(
      `${name}, ${rendered ? 'no input' : 'cut off'}: settles, then idles`,
      settling >= least && settling <= most && scope.modelRuns === settling,
      `${settling} quanta`
    );
  }
}

// The worklet can be newer than the page's code, which then sends no figure.
// It comes to the right one itself, and does not trust an impossible one.
{
  const echoFile = JSON.stringify(echo(30001));
  for (const sent of [undefined, null, '30001', NaN, -1, 1e300, Infinity]) {
    const scope = new Scope();
    const node = await scope.node();
    const post = node.port.postMessage;
    node.port.postMessage = message => post({ ...message, memoryFrames: sent });
    await node.loadModel(echoFile);
    scope.render(20, [node, note]);
    scope.modelRuns = 0;
    scope.render(400, [node, null]);
    const settling = scope.modelRuns;
    scope.render(100, [node, null]);
    check(
      `memory sent as ${typeof sent} ${sent}: settles, then idles`,
      settling >= Math.ceil(30001 / QUANTUM) &&
        settling <= Math.ceil((30001 + SAMPLE_RATE / 4) / QUANTUM) &&
        scope.modelRuns === settling,
      `${settling} quanta`
    );
  }
}

// Nothing to settle, nothing to do.
{
  const scope = new Scope();
  const empty = await scope.node();
  const node = await scope.node(json);
  const [silent] = scope.render(100, [empty, null], [node, null]);
  scope.render(100);
  check(
    'nodes that never played do no work',
    scope.modelRuns === 0 && peak(silent) === 0
  );

  scope.render(10, [node, note]);
  await node.loadModel(json);
  scope.modelRuns = 0;
  scope.render(100, [node, null]);
  check('nor does one that changed its model', scope.modelRuns === 0);

  scope.render(10, [node, note]);
  await node.unloadModel();
  scope.modelRuns = 0;
  const [unloaded] = scope.render(10, [node, null]);
  const [through] = scope.render(10, [node, note]);
  check(
    'an unloaded node is silent, then passes its input through',
    scope.modelRuns === 0 &&
      peak(unloaded) === 0 &&
      Math.abs(peak(through) - 0.5) < 1e-3
  );

  await node.loadModel(json);
  scope.render(10, [node, note]);
  await node.dispose();
  scope.modelRuns = 0;
  scope.render(100);
  scope.renderNode(node, null);
  check(
    'a node disposed of mid-note stops for good',
    node.alive === false && scope.modelRuns === 0
  );
}

// What else goes on during a rest: a fade-in after a load is over, gains are
// in place, a bad model changes nothing. In quanta shorter than 128 frames too.
for (const quantum of [QUANTUM, 32]) {
  for (const rendered of [true, false]) {
    const scope = new Scope({ quantum });
    const node = await scope.node(json);
    const reference = await scope.node(json);
    const both = input => {
      const [a, b] = scope.render(60, [node, input], [reference, input]);
      return difference(a, b);
    };
    const rest = () =>
      scope.render(
        (REST * QUANTUM) / quantum,
        [reference, silence],
        ...(rendered ? [[node, null]] : [])
      );
    const label = `${quantum} frames, ${rendered ? 'no input' : 'cut off'}`;

    scope.render(2, [node, note], [reference, note]);
    rest();
    check(
      `${label}: a note cut mid-fade leaves no fade`,
      both(note) < INAUDIBLE
    );

    await node.loadModel('{"not": "a model"}').then(
      () => check(`${label}: a bad model is rejected`, false),
      () => {}
    );
    rest();
    check(`${label}: a bad model changes nothing`, both(note) < INAUDIBLE);

    if (!rendered) continue;
    rest();
    for (const n of [node, reference]) {
      n.inputGain.value = 0.25;
      n.outputGain.value = 3;
    }
    rest();
    check(`${label}: gains are in place`, both(note) < INAUDIBLE);
  }
}

console.log(
  failures === 0
    ? '\nAll worklet tests passed'
    : `\n${failures} worklet test(s) FAILED`
);
process.exit(failures === 0 ? 0 : 1);
