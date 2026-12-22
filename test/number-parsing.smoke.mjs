// Number parsing during model load (no browser required).
//
// A one-tap linear model turns an input of 1 into its weight, so what the engine
// parsed can be read back through the public C API and compared, exactly, with
// JavaScript's own correctly rounded conversion. Also prints load times.
//
// Usage: node test/number-parsing.smoke.mjs
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const wasm = name => path.join(root, 'src/wasm', name);
const createNamEngine = (await import(pathToFileURL(wasm('nam-engine.js'))))
  .default;
const M = await createNamEngine({
  wasmBinary: await readFile(wasm('nam-engine.wasm')),
});
const id = M._nam_createInstance(48000, 128);

let failures = 0;
function check(name, ok, detail = '') {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${detail ? ` (${detail})` : ''}`);
  if (!ok) failures++;
}

function load(json) {
  const len = M.lengthBytesUTF8(json) + 1;
  const ptr = M._malloc(len);
  M.stringToUTF8(json, ptr, len);
  const ok = M._nam_loadModel(id, ptr, -1);
  M._free(ptr);
  return !!ok;
}

const linear = (weight, metadata = '{}') =>
  `{"version":"0.7.0","architecture":"Linear","config":{"receptive_field":1,` +
  `"bias":false},"metadata":${metadata},"weights":[${weight}]}`;

// The first sample after a load: the filters are clear and the gain is unity.
function firstSample() {
  const offset = M._nam_getBuffer(id) >> 2;
  M.HEAPF32[offset] = 1;
  M._nam_process(id, 1);
  return M.HEAPF32[offset];
}

const spellings = [
  '0.016102703288197517',
  '-0.3283902108669281',
  '4.855714321136475',
  '-3.1415926535897931E+00',
  '7e-05',
  '0',
  '-0.0',
  '1',
  '-2',
  '9007199254740993',
  '0.1000000000000000055511151231257827021181583404541015625',
  '1.000000059604644775390625', // halfway between two floats
  '3.4028234663852886e38', // largest float
  '1.401298464324817e-45', // smallest float
  '2.2250738585072014e-308', // smallest normal double
  '4.9e-324', // smallest double
  '1e-400', // underflows to zero
];

// A fixed sequence of weights, in the spellings .nam writers use.
let seed = 1;
const random = () => (seed = (seed * 48271) % 2147483647) / 2147483647;
for (let i = 0; i < 500; i++) {
  const w = (random() - 0.5) * 10 ** (Math.floor(random() * 9) - 6);
  spellings.push(
    String(w),
    w.toPrecision(17),
    w.toExponential(16),
    w.toPrecision(9)
  );
}

const wrong = spellings.filter(
  s => !(load(linear(s)) && firstSample() === Math.fround(Number(s)))
);
check(
  `${spellings.length} weights parse exactly`,
  wrong.length === 0,
  wrong.slice(0, 3).join(' ')
);

check(
  'metadata levels parse exactly',
  load(
    linear(
      1,
      '{"loudness":-18.123456789012345,"input_level_dbu":12.300000000000001,' +
        '"output_level_dbu":-6.7e-1}'
    )
  ) &&
    M._nam_getLoudness(id) === Math.fround(-18.123456789012345) &&
    M._nam_getInputLevel(id) === Math.fround(12.300000000000001) &&
    M._nam_getOutputLevel(id) === Math.fround(-6.7e-1)
);

for (const bad of ['1e400', '-1e400', 'NaN', 'Infinity', '0x10', '1.5.5']) {
  load(linear('0.5'));
  const rejected = !load(linear(bad));
  const error = M.UTF8ToString(M._nam_getLastError());
  check(
    `weight ${bad} is rejected and the model survives`,
    rejected &&
      (!bad.endsWith('e400') || error.includes('number overflow')) &&
      firstSample() === 0.5,
    error.slice(0, 70)
  );
}

for (const name of ['deluxe-a2.nam', 'deluxe.nam']) {
  const json = await readFile(path.join(root, 'library/models', name), 'utf8');
  const times = [];
  for (let i = 0; i < 15; i++) {
    const start = performance.now();
    if (!load(json)) break;
    times.push(performance.now() - start);
  }
  times.sort((a, b) => a - b);
  // A time only means something if every load succeeded.
  const loaded = times.length === 15;
  check(
    `${name} loads`,
    loaded,
    loaded
      ? `median of 15: ${times[7].toFixed(1)} ms`
      : M.UTF8ToString(M._nam_getLastError()).slice(0, 70)
  );
}

M._nam_destroyInstance(id);
console.log(
  failures === 0
    ? '\nAll number parsing tests passed'
    : `\n${failures} number parsing test(s) FAILED`
);
process.exit(failures === 0 ? 0 : 1);
