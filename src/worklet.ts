/**
 * NAM AudioWorkletProcessor.
 *
 * The wasm module is instantiated exactly once per AudioWorkletGlobalScope
 * (shared by every NAM node in the context) from bytes sent over the message
 * port, since the worklet scope has no fetch. Each processor owns one engine
 * instance id.
 *
 * This single-instantiation design is the core of the architecture: it avoids
 * WebKit recompiling the whole module on the audio thread (a ~500 MB
 * dirty-memory storm that crossed the iOS Jetsam limit in the previous
 * SharedArrayBuffer-based design).
 *
 * This file is bundled into a self-contained dist/nam-worklet.js (the
 * Emscripten glue is inlined), so it can be served from any URL without
 * relative imports.
 */
import createNamEngine, { NamEngineModule } from './wasm/nam-engine.js';
import { isMemoryFrames, modelMemoryFrames } from './memory';
import {
  INPUT_GAIN,
  NAM_PROCESSOR_NAME,
  NamModelInfo,
  NamWorkletRequest,
  NamWorkletResponse,
  OUTPUT_GAIN,
} from './protocol';

// Minimal AudioWorkletGlobalScope declarations (not in the TS dom lib).
declare const sampleRate: number;
declare const currentFrame: number;
declare function registerProcessor(
  name: string,
  ctor: new (options?: unknown) => unknown
): void;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor();
}

/** Frames per render quantum (fixed by the Web Audio spec). */
const RENDER_QUANTUM_FRAMES = 128;

/** After a model swap I fade back in over ~21 ms to mask the discontinuity. */
const FADE_IN_FRAMES = 1024;

/**
 * A model that has forgotten its input puts out a constant, which leaves the
 * decay of the 10 Hz DC blocker behind it: done when it is inaudible (below
 * -120 dB), and by 136 dB in this long.
 */
const DC_BLOCKER_FRAMES = sampleRate / 4;
const INAUDIBLE = 1e-6;

// One wasm module per worklet scope, created on the first node's init.
let modulePromise: Promise<NamEngineModule> | null = null;

// The scope's initialized processors, and the frame of this quantum.
const processors: NamProcessor[] = [];
let quantumFrame = -1;

/**
 * A browser may not call process() on a node that only feeds nodes cut off
 * from the destination, and its model would hold the last note until they are
 * connected again. The first processor rendered in a quantum runs the silence
 * for the ones that were not in the last.
 *
 * currentFrame is no count of quanta: Chromium leaves it as it was when the
 * graph is being changed, and it jumps the next time. But it is the same for
 * every node in a quantum, so one that is rendered has been at each value.
 */
function settleNotRendered(frames: number): void {
  if (quantumFrame === currentFrame) return;
  const lastFrame = quantumFrame;
  quantumFrame = currentFrame;
  for (let i = 0; i < processors.length; i++) {
    processors[i].settleIfNotRendered(lastFrame, frames);
  }
}

const dbToLinear = (db: number) => Math.pow(10, db / 20);

class NamProcessor extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [INPUT_GAIN, OUTPUT_GAIN].map(name => ({
      name,
      defaultValue: 1,
      minValue: 0,
      automationRate: 'k-rate',
    }));
  }

  private module: NamEngineModule | null = null;
  private instanceId = 0;
  private hasModel = false;
  private destroyed = false;

  // Cached view into the instance's wasm-side audio buffer. Re-derived when
  // memory growth replaces the underlying ArrayBuffer.
  private bufferPtr = 0;
  private bufferView: Float32Array | null = null;

  // Frames left in the post-model-swap fade-in.
  private fadeInRemaining = 0;

  // Without an input a model runs on silence for as long as it takes to
  // settle. Frames it takes at most, and frames left; it is loaded settled.
  private settleFrames = 0;
  private unsettledFrames = 0;
  // The frame of the last quantum rendered.
  private renderedFrame = -1;

  // Input calibration: the interface's full-scale level, and the trim that
  // brings it to the level the loaded model was captured at.
  private calibrationDbu: number | null = null;
  private trim = 1;

  // Last quantum's gains, so a change ramps across the next one.
  private inputGain = 1;
  private outputGain = 1;

  constructor() {
    super();
    this.port.onmessage = (event: MessageEvent<NamWorkletRequest>) => {
      void this.handleRequest(event.data);
    };
  }

  private async handleRequest(request: NamWorkletRequest): Promise<void> {
    try {
      switch (request.type) {
        case 'init': {
          // locateFile short-circuits the glue's `new URL(...)` fallback for
          // the wasm path; Chromium's AudioWorkletGlobalScope has no URL
          // constructor (the path is never fetched, wasmBinary is given).
          modulePromise ??= createNamEngine({
            wasmBinary: request.wasmBytes,
            locateFile: (path: string) => path,
          });
          this.module = await modulePromise;
          this.instanceId = this.module._nam_createInstance(
            sampleRate,
            RENDER_QUANTUM_FRAMES
          );
          this.bufferPtr = this.module._nam_getBuffer(this.instanceId);
          processors.push(this);
          this.respond(request.requestId);
          break;
        }
        case 'load-model': {
          const module = this.requireModule();
          const byteLength = module.lengthBytesUTF8(request.json) + 1;
          const ptr = module._malloc(byteLength);
          module.stringToUTF8(request.json, ptr, byteLength);
          const ok = module._nam_loadModel(
            this.instanceId,
            ptr,
            request.slimSize
          );
          module._free(ptr);
          if (!ok) {
            throw new Error(
              module.UTF8ToString(module._nam_getLastError()) ||
                'model load failed'
            );
          }
          // Loading may have grown wasm memory; the pointer is stable but the
          // view must be re-derived.
          this.bufferView = null;
          this.hasModel = true;
          this.settleFrames =
            DC_BLOCKER_FRAMES +
            (isMemoryFrames(request.memoryFrames)
              ? request.memoryFrames
              : modelMemoryFrames(request.json, sampleRate));
          this.unsettledFrames = 0;
          this.fadeInRemaining = FADE_IN_FRAMES;
          this.updateTrim();
          this.respond(request.requestId, this.readModelInfo(module));
          break;
        }
        case 'unload-model': {
          this.requireModule()._nam_unloadModel(this.instanceId);
          this.hasModel = false;
          this.unsettledFrames = 0;
          this.updateTrim();
          this.respond(request.requestId);
          break;
        }
        case 'set-normalize': {
          this.requireModule()._nam_setNormalize(
            this.instanceId,
            request.normalize ? 1 : 0
          );
          this.respond(request.requestId);
          break;
        }
        case 'set-calibration': {
          this.calibrationDbu = request.inputLevelDbu;
          this.updateTrim();
          this.respond(request.requestId);
          break;
        }
        case 'set-slim-size': {
          this.requireModule()._nam_setSlimmableSize(
            this.instanceId,
            request.slimSize
          );
          this.fadeInRemaining = FADE_IN_FRAMES;
          this.respond(request.requestId);
          break;
        }
        case 'destroy': {
          if (this.module !== null && this.instanceId > 0) {
            this.module._nam_destroyInstance(this.instanceId);
            processors.splice(processors.indexOf(this), 1);
          }
          this.instanceId = 0;
          this.hasModel = false;
          this.destroyed = true;
          this.respond(request.requestId);
          this.port.onmessage = null;
          break;
        }
      }
    } catch (error) {
      const message: NamWorkletResponse = {
        type: 'response',
        requestId: request.requestId,
        ok: false,
        error: error instanceof Error ? error.message : String(error),
      };
      this.port.postMessage(message);
    }
  }

  private requireModule(): NamEngineModule {
    if (this.module === null || this.instanceId <= 0) {
      throw new Error('worklet not initialized');
    }
    return this.module;
  }

  private respond(requestId: number, modelInfo?: NamModelInfo): void {
    const message: NamWorkletResponse = {
      type: 'response',
      requestId,
      ok: true,
      ...(modelInfo !== undefined ? { modelInfo } : {}),
    };
    this.port.postMessage(message);
  }

  private readModelInfo(module: NamEngineModule): NamModelInfo {
    const id = this.instanceId;
    const slimBreakpoints: number[] = [];
    const count = module._nam_getSlimmableBreakpointCount(id);
    for (let i = 0; i < count; i++) {
      slimBreakpoints.push(module._nam_getSlimmableBreakpoint(id, i));
    }
    const sampleRate = module._nam_getExpectedSampleRate(id);
    return {
      slimmable: module._nam_isSlimmable(id) === 1,
      slimBreakpoints,
      loudnessDb: module._nam_hasLoudness(id)
        ? module._nam_getLoudness(id)
        : null,
      inputLevelDbu: module._nam_hasInputLevel(id)
        ? module._nam_getInputLevel(id)
        : null,
      outputLevelDbu: module._nam_hasOutputLevel(id)
        ? module._nam_getOutputLevel(id)
        : null,
      sampleRate: sampleRate > 0 ? sampleRate : null,
    };
  }

  /** Unity unless calibrated and the model states its input level. */
  private updateTrim(): void {
    const module = this.module;
    const id = this.instanceId;
    this.trim =
      module !== null &&
      this.hasModel &&
      this.calibrationDbu !== null &&
      module._nam_hasInputLevel(id) === 1
        ? dbToLinear(this.calibrationDbu - module._nam_getInputLevel(id))
        : 1;
  }

  /** Get the wasm-side audio buffer, re-derived after memory growth. */
  private getBufferView(module: NamEngineModule): Float32Array {
    if (
      this.bufferView === null ||
      this.bufferView.buffer !== module.HEAPF32.buffer
    ) {
      const offset = this.bufferPtr >> 2;
      this.bufferView = module.HEAPF32.subarray(
        offset,
        offset + RENDER_QUANTUM_FRAMES
      );
    }
    return this.bufferView;
  }

  /** Run the model over `frames` of silence; the output is in the buffer. */
  private renderSilence(module: NamEngineModule, frames: number): Float32Array {
    const buffer = this.getBufferView(module);
    buffer.fill(0, 0, frames);
    module._nam_process(this.instanceId, frames);
    this.unsettledFrames = Math.max(0, this.unsettledFrames - frames);
    if (
      this.unsettledFrames < DC_BLOCKER_FRAMES &&
      Math.abs(buffer[frames - 1]) < INAUDIBLE &&
      this.fadeInRemaining === 0
    ) {
      this.unsettledFrames = 0;
    }
    return buffer;
  }

  /** Run the silence of the last quantum, if it was not rendered in it. */
  settleIfNotRendered(lastFrame: number, frames: number): void {
    if (this.unsettledFrames === 0 || this.renderedFrame === lastFrame) return;
    this.renderSilence(this.module!, frames);
    this.fadeInRemaining = Math.max(0, this.fadeInRemaining - frames);
  }

  /**
   * Render one quantum. Allocation-free on the steady-state path: indexed
   * loops, no iterators, cached heap view (WebKit's worklet heap does not
   * collect garbage aggressively).
   */
  process(
    inputs: Float32Array[][],
    outputs: Float32Array[][],
    parameters: Record<string, Float32Array>
  ): boolean {
    if (this.destroyed) return false;

    const input = inputs[0];
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    const outputChannel = output[0];
    const inputChannel = input && input.length > 0 ? input[0] : null;
    const frames = outputChannel.length;

    settleNotRendered(frames);
    this.renderedFrame = currentFrame;

    const inputTarget = parameters[INPUT_GAIN][0] * this.trim;
    const outputTarget = parameters[OUTPUT_GAIN][0];

    if (
      (inputChannel === null && this.unsettledFrames === 0) ||
      frames > RENDER_QUANTUM_FRAMES
    ) {
      outputChannel.fill(0);
      this.inputGain = inputTarget;
      this.outputGain = outputTarget;
      return true;
    }

    // Input gain (with the calibration trim), ramped from last quantum's.
    const inputStep = (inputTarget - this.inputGain) / frames;
    let gain = this.inputGain;

    if (inputChannel === null) {
      // No input is silence: let the model ring out.
      const buffer = this.renderSilence(this.module!, frames);
      for (let i = 0; i < frames; i++) outputChannel[i] = buffer[i];
    } else if (this.module === null || !this.hasModel) {
      // No model: the node is a gain stage.
      for (let i = 0; i < frames; i++) {
        gain += inputStep;
        outputChannel[i] = inputChannel[i] * gain;
      }
    } else {
      const buffer = this.getBufferView(this.module);
      for (let i = 0; i < frames; i++) {
        gain += inputStep;
        buffer[i] = inputChannel[i] * gain;
      }
      this.module._nam_process(this.instanceId, frames);
      this.unsettledFrames = this.settleFrames;
      // nam_process never allocates, so the view is still valid here.
      if (frames === RENDER_QUANTUM_FRAMES) {
        outputChannel.set(buffer);
      } else {
        for (let i = 0; i < frames; i++) outputChannel[i] = buffer[i];
      }
    }
    this.inputGain = inputTarget;

    if (outputTarget !== 1 || this.outputGain !== 1) {
      const outputStep = (outputTarget - this.outputGain) / frames;
      gain = this.outputGain;
      for (let i = 0; i < frames; i++) {
        gain += outputStep;
        outputChannel[i] *= gain;
      }
      this.outputGain = outputTarget;
    }

    if (this.fadeInRemaining > 0) {
      for (let i = 0; i < frames && this.fadeInRemaining > 0; i++) {
        const progress = 1 - this.fadeInRemaining / FADE_IN_FRAMES;
        outputChannel[i] *= progress;
        this.fadeInRemaining--;
      }
    }

    return true;
  }
}

registerProcessor(NAM_PROCESSOR_NAME, NamProcessor);
