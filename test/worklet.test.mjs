// Node test for the worklet processor (no browser required).
//
// Bundles src/worklet.ts, runs it in a stand-in for AudioWorkletGlobalScope
// and renders real models quantum by quantum. A node whose input goes away
// must sound like one that is fed silence, and must stop working once it has
// settled.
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
const REST = 240;

let failures = 0;
function check(name, ok, detail = '') {
  const status = ok ? 'ok  ' : 'FAIL';
  console.log(`${status} ${name}${detail ? ` (${detail})` : ''}`);
  if (!ok) failures++;
}

const bundle = await build({
  entryPoints: [file('src/worklet.ts')],
  bundle: true,
  write: false,
  format: 'iife',
  target: 'es2020',
  external: ['node:*'],
  logLevel: 'error',
  // The glue reads import.meta only under Node, which the scope below is not.
  logOverride: { 'empty-import-meta': 'silent' },
});
const wasmBytes = await readFile(file('src/wasm/nam-engine.wasm'));
const model = async name => readFile(file(`library/models/${name}`), 'utf8');

/** One AudioWorkletGlobalScope: its processors share a clock and a module. */
class Scope {
  frame = 0;
  /** nam_process() calls made so far, by any processor. */
  modelRuns = 0;

  constructor(quantum = QUANTUM) {
    this.quantum = quantum;
    class AudioWorkletProcessor {
      port = { onmessage: null, postMessage: m => this.port.reply(m) };
    }
    const scope = {
      sampleRate: SAMPLE_RATE,
      AudioWorkletProcessor,
      registerProcessor: (_, ctor) => (this.Processor = ctor),
    };
    Object.defineProperty(scope, 'currentFrame', { get: () => this.frame });
    vm.runInNewContext(bundle.outputFiles[0].text, scope);
  }

  /** What NamNode does: a processor, initialized, with a model. */
  async node(json) {
    const processor = new this.Processor();
    const node = {
      inputGain: 1,
      outputGain: 1,
      send: message =>
        new Promise((resolve, reject) => {
          processor.port.reply = r => (r.ok ? resolve(r) : reject(r.error));
          processor.port.onmessage({ data: { requestId: 0, ...message } });
        }),
      /** One quantum. `input` is a function of the frame, or null for none. */
      render: input => {
        const output = new Float32Array(this.quantum).fill(NaN);
        const inputs = input
          ? [output.map((_, i) => input(this.frame + i))]
          : [];
        node.alive = processor.process([inputs], [[output]], {
          inputGain: [node.inputGain],
          outputGain: [node.outputGain],
        });
        return output;
      },
    };
    await node.send({ type: 'init', wasmBytes });
    if (json) await node.send({ type: 'load-model', json, slimSize: -1 });
    if (!this.module) {
      this.module = processor.module;
      const run = this.module._nam_process;
      this.module._nam_process = (...args) => {
        this.modelRuns++;
        return run(...args);
      };
    }
    return node;
  }

  /** Render `quanta`, each `[node, input]` pair in turn; one output each. */
  render(quanta, ...pairs) {
    const outputs = pairs.map(() => new Float32Array(quanta * this.quantum));
    for (let q = 0; q < quanta; q++) {
      pairs.forEach(([node, input], i) =>
        outputs[i].set(node.render(input), q * this.quantum)
      );
      this.frame += this.quantum;
    }
    return outputs;
  }
}

const note = frame => 0.5 * Math.sin((2 * Math.PI * 110 * frame) / SAMPLE_RATE);
const silence = () => 0;

const peak = samples => samples.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
const difference = (a, b) => peak(a.map((x, i) => x - b[i]));
const db = x => (x === 0 ? '-inf dB' : `${(20 * Math.log10(x)).toFixed(0)} dB`);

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

  // Cut off from the destination a node is not rendered at all. Another one
  // that is rendered settles it.
  {
    const scope = new Scope();
    const node = await scope.node(json);
    const other = await scope.node();
    const reference = await scope.node(json);
    scope.render(60, [node, note], [other, null], [reference, note]);
    scope.render(REST, [other, null], [reference, silence]);
    const [attack, , expected] = scope.render(
      100,
      [node, note],
      [other, null],
      [reference, note]
    );
    check(
      `${name}: a note after a time out of the graph starts clean`,
      difference(attack, expected) < INAUDIBLE,
      `error ${db(difference(attack, expected))}`
    );
  }
}

const json = await model('deluxe-a2.nam');

// The work stops.
{
  const scope = new Scope();
  const node = await scope.node(json);
  scope.render(100, [node, null]);
  check('a loaded node without input does no work', scope.modelRuns === 0);
  scope.render(10, [node, note]);
  await node.send({ type: 'load-model', json, slimSize: -1 });
  scope.modelRuns = 0;
  scope.render(100, [node, null]);
  check('nor does one that changed its model', scope.modelRuns === 0);
  scope.render(10, [node, note]);
  scope.modelRuns = 0;
  scope.render(REST, [node, null]);
  const settling = scope.modelRuns;
  scope.render(REST, [node, null]);
  check(
    'a node that lost its input settles and stops',
    settling > 0 && settling < REST && scope.modelRuns === settling,
    `${settling} quanta`
  );
}

// A model that sounds for longer than that is not cut short: here a reverb,
// one second of decaying noise.
{
  const seed = i => Math.sin(i * 12.9898) * 43758.5453;
  const reverb = JSON.stringify({
    version: '0.7.0',
    architecture: 'Linear',
    config: { receptive_field: SAMPLE_RATE, bias: false },
    weights: Array.from(
      { length: SAMPLE_RATE },
      (_, i) => 0.05 * (seed(i) - Math.floor(seed(i)) - 0.5) * 0.9998 ** i
    ),
    sample_rate: SAMPLE_RATE,
  });
  const scope = new Scope();
  const node = await scope.node(reverb);
  const reference = await scope.node(reverb);
  scope.render(60, [node, note], [reference, note]);
  const [tail, expected] = scope.render(
    2 * REST,
    [node, null],
    [reference, silence]
  );
  const late = tail.subarray(REST * QUANTUM);
  check(
    'a long tail rings to its end',
    peak(late) > 10 * INAUDIBLE && difference(tail, expected) < INAUDIBLE,
    `${db(peak(late))} after ${REST} quanta`
  );
  scope.render(REST, [node, null]);
  scope.modelRuns = 0;
  scope.render(REST, [node, null]);
  check('and then stops', scope.modelRuns === 0);
}

// Quanta shorter than 128 frames.
{
  const scope = new Scope(32);
  const node = await scope.node(json);
  const reference = await scope.node(json);
  const other = await scope.node();
  const run = (quanta, input, silent = input) =>
    scope.render(quanta, [node, input], [reference, silent]);
  run(240, note);
  run(REST * 4, null, silence);
  const [attack, expected] = run(240, note);
  check('short quanta settle', difference(attack, expected) < INAUDIBLE);
  scope.render(REST * 4, [other, null], [reference, silence]);
  const [back, expectedBack] = run(240, note);
  check(
    'short quanta settle out of the graph',
    difference(back, expectedBack) < INAUDIBLE
  );
}

// Gains set during a rest are in place when the note starts.
{
  const scope = new Scope();
  const node = await scope.node(json);
  const reference = await scope.node(json);
  const both = (quanta, input, silent = input) =>
    scope.render(quanta, [node, input], [reference, silent]);
  both(60, note);
  both(REST, null, silence);
  for (const n of [node, reference]) {
    n.inputGain = 0.25;
    n.outputGain = 3;
  }
  both(2, null, silence);
  const [attack, expected] = both(60, note);
  check(
    'gains follow their parameters during a rest',
    difference(attack, expected) < INAUDIBLE,
    `error ${db(difference(attack, expected))}`
  );
}

// Model changes and disposal while a note is ringing out.
{
  const scope = new Scope();
  const node = await scope.node(json);
  const reference = await scope.node(json);
  const both = (quanta, input, silent = input) =>
    scope.render(quanta, [node, input], [reference, silent]);

  both(60, note);
  await node
    .send({ type: 'load-model', json: '{"not": "a model"}', slimSize: -1 })
    .then(
      () => check('a bad model is rejected', false),
      () => check('a bad model is rejected', true)
    );
  const [tail, expected] = both(REST, null, silence);
  check(
    'a failed load leaves the note ringing out',
    peak(tail) > 0.01 && difference(tail, expected) < INAUDIBLE
  );

  scope.render(60, [node, note]);
  await node.send({ type: 'unload-model' });
  const [unloaded] = scope.render(10, [node, null]);
  const [through] = scope.render(10, [node, note]);
  check(
    'an unloaded node is silent, then passes its input through',
    peak(unloaded) === 0 && Math.abs(peak(through) - 0.5) < 1e-3
  );

  await node.send({ type: 'load-model', json, slimSize: -1 });
  scope.render(60, [node, note]);
  await node.send({ type: 'destroy' });
  node.render(null);
  scope.render(1, [reference, null]);
  scope.modelRuns = 0;
  scope.render(10, [reference, silence]);
  check(
    'a disposed node stops for good',
    node.alive === false && scope.modelRuns === 10
  );
}

console.log(
  failures === 0
    ? '\nAll worklet tests passed'
    : `\n${failures} worklet test(s) FAILED`
);
process.exit(failures === 0 ? 0 : 1);
