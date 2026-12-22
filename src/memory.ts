/**
 * How far back a model hears, read from its .nam file: silence for that long
 * and it has forgotten what it last played. The figures are NAM core's
 * (GetPrewarmSamples()).
 */

/**
 * A recurrent model has no such limit. NAM core takes half a second at the
 * model's rate to settle one; this is for one that does not state it, and for
 * a file that cannot be read here.
 */
const RECURRENT_FRAMES = 24000;

/** No model remembers more: its history is floats in a heap of 512 MB. */
const MAX_FRAMES = 2 ** 27;

/** Whether a figure can be a model's memory. */
export const isMemoryFrames = (frames: unknown): frames is number =>
  typeof frames === 'number' && frames >= 0 && frames <= MAX_FRAMES;

/** The parts of a .nam file that say how far back it hears. */
interface ModelFile {
  architecture: string;
  sample_rate?: number;
  config: {
    receptive_field: number;
    dilations: number[];
    layers: WaveNetLayers[];
    head?: { kernel_sizes: number[] } | null;
    condition_dsp?: ModelFile | null;
    submodels: { model: ModelFile }[];
    models: ModelFile[];
  };
}

interface WaveNetLayers {
  dilations: number[];
  kernel_size: number;
  kernel_sizes?: number[];
  head?: { kernel_size: number; head_dilation?: number } | null;
}

const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);

function layersMemory(layers: WaveNetLayers): number {
  const { dilations, kernel_size, kernel_sizes, head } = layers;
  return (
    sum(dilations.map((d, i) => d * ((kernel_sizes?.[i] ?? kernel_size) - 1))) +
    (head ? (head.kernel_size - 1) * (head.head_dilation ?? 1) : 0)
  );
}

function memory(model: ModelFile, sampleRate: number): number {
  const { architecture, config } = model;
  switch (architecture) {
    case 'Linear':
      // An impulse response, which NAM core resamples if it knows its rate.
      return Math.ceil(
        config.receptive_field *
          Math.max(1, sampleRate / (model.sample_rate ?? sampleRate))
      );
    case 'ConvNet':
      return sum(config.dilations);
    case 'WaveNet':
      return (
        sum(config.layers.map(layersMemory)) +
        sum((config.head?.kernel_sizes ?? []).map(size => size - 1)) +
        (config.condition_dsp ? memory(config.condition_dsp, sampleRate) : 0)
      );
    case 'SlimmableContainer':
      return Math.max(
        ...config.submodels.map(({ model }) => memory(model, sampleRate))
      );
    case 'Sequential':
      return sum(config.models.map(child => memory(child, sampleRate)));
    default:
      return model.sample_rate! > 0 ? model.sample_rate! / 2 : RECURRENT_FRAMES;
  }
}

/** Frames a model remembers, running at `sampleRate`. */
export function modelMemoryFrames(json: string, sampleRate: number): number {
  try {
    // NAM core skips a byte order mark and stops at a NUL; JSON.parse() throws.
    const text = json.replace(/^\ufeff|\0[^]*/g, '');
    const frames = memory(JSON.parse(text), sampleRate);
    if (isMemoryFrames(frames)) return frames;
  } catch {
    // Not a model: loading it reports why.
  }
  return RECURRENT_FRAMES;
}
