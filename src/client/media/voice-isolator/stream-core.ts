import { z } from "zod";
import { denoiserSampleRate } from "./resampler";

const f32 = Math.fround;
const TAU = 2 * Math.PI;
const enrollmentLength = 3 * denoiserSampleRate;
const enrollmentInterval = denoiserSampleRate / 2;
const enrollmentEnd = 15.5 * denoiserSampleRate;
const dimension = z.number().int().min(1).max(4096);
export const modelConfigSchema = z.object({
  win: z.literal(320), hop: z.literal(160), window: dimension.max(1000),
  layers: dimension.max(8), heads: dimension.max(6), head_dim: z.literal(64),
  rope_base: z.number().finite().positive(), null: z.array(z.number().finite()).length(256),
  states: z.array(z.object({
    name: z.string().regex(/^[hc][bm]\d+$/),
    shape: z.array(dimension).length(3).refine(shape => shape.reduce((a, b) => a * b, 1) <= 4096),
  })).max(12),
});
type ModelConfig = z.infer<typeof modelConfigSchema>;

type Tensors = Record<string, FloatTensor>;
interface FloatTensor { data: Float32Array; dispose(): void }
export interface OrtSession {
  outputNames: readonly string[];
  run(inputs: Tensors): Promise<Tensors>;
  release(): Promise<void>;
}
export interface OrtRuntime {
  env: { wasm: { wasmPaths: string; numThreads: number; proxy: boolean } };
  Tensor: new (type: "float32", data: Float32Array, shape: readonly number[]) => FloatTensor;
  InferenceSession: { create(bytes: Uint8Array, options: { executionProviders: ["wasm"] }): Promise<OrtSession> };
}

// Decimate time into five interleaved length-64 FFTs, then combine them.
export class FFT320 {
  private readonly real = new Float64Array(320);
  private readonly imag = new Float64Array(320);
  private readonly reverse = Uint8Array.from({length: 64}, (_, n) => {
    let reversed = 0;
    for (let i = 0; i < 6; i++) reversed = (reversed << 1) | ((n >> i) & 1);
    return reversed;
  });
  private readonly cos = Float64Array.from({length: 320}, (_, i) => Math.cos(TAU * i / 320));
  private readonly sin = Float64Array.from({length: 320}, (_, i) => Math.sin(TAU * i / 320));

  private stages(sign: number) {
    const {real, imag, cos, sin} = this;
    for (let base = 0; base < 320; base += 64) {
      for (let width = 2; width <= 64; width *= 2) {
        const half = width / 2;
        const stride = 320 / width;
        for (let block = base; block < base + 64; block += width) {
          for (let j = 0; j < half; j++) {
            const a = block + j;
            const b = a + half;
            const c = cos[j * stride];
            const s = sign * sin[j * stride];
            const vr = real[b] * c - imag[b] * s;
            const vi = real[b] * s + imag[b] * c;
            real[b] = real[a] - vr;
            imag[b] = imag[a] - vi;
            real[a] += vr;
            imag[a] += vi;
          }
        }
      }
    }
  }

  forward(samples: Float32Array, start: number, window: Float32Array,
    outRe: Float32Array | Float64Array, outIm: Float32Array | Float64Array, offset: number): void {
    const {real, imag, reverse, cos, sin} = this;
    imag.fill(0);
    for (let j = 0; j < 5; j++) {
      for (let n = 0; n < 64; n++) {
        const p = n * 5 + j;
        real[j * 64 + reverse[n]] = f32(samples[start + p] * window[p]);
      }
    }
    this.stages(-1);
    for (let k = 0; k <= 160; k++) {
      const bin = k % 64;
      let re = real[bin];
      let im = imag[bin];
      for (let j = 1; j < 5; j++) {
        const index = j * 64 + bin;
        const twiddle = k * j % 320;
        re += real[index] * cos[twiddle] + imag[index] * sin[twiddle];
        im += imag[index] * cos[twiddle] - real[index] * sin[twiddle];
      }
      outRe[offset + k] = re;
      outIm[offset + k] = k === 0 || k === 160 ? 0 : im;
    }
  }

  inverse(reBins: Float32Array | Float64Array, imBins: Float32Array | Float64Array,
    offset: number, out: Float32Array | Float64Array): void {
    const {real, imag, reverse, cos, sin} = this;
    for (let j = 0; j < 5; j++) {
      for (let n = 0; n < 64; n++) {
        const p = n * 5 + j;
        const bin = p <= 160 ? p : 320 - p;
        const index = j * 64 + reverse[n];
        real[index] = reBins[offset + bin];
        imag[index] = p === 0 || p === 160 ? 0 : (p < 160 ? 1 : -1) * imBins[offset + bin];
      }
    }
    this.stages(1);
    for (let k = 0; k < 320; k++) {
      const bin = k % 64;
      let re = real[bin];
      for (let j = 1; j < 5; j++) {
        const index = j * 64 + bin;
        const twiddle = k * j % 320;
        re += real[index] * cos[twiddle] - imag[index] * sin[twiddle];
      }
      out[k] = re / 320;
    }
  }
}

interface StepScratch {
  inputs: Record<"re" | "im" | "cos" | "sin" | "bias", FloatTensor>;
  x: Float32Array;
  ola: Float32Array;
}

export class ScicomStream {
  readonly delay: number;
  private readonly bins: number;
  private readonly ringSize: number;
  private readonly slotPosition: Float64Array;
  private readonly fixed: Tensors = {};
  private readonly scratch = new Map<number, StepScratch>();
  private readonly fft = new FFT320();
  private readonly inverseFrame: Float32Array;
  private readonly window: Float32Array;
  private readonly synthesis: Float32Array;
  private readonly rope: Float64Array;
  private readonly inbuf: Float32Array;
  private readonly outbuf: Float32Array;
  private readonly pending: Float32Array;
  private pendingLength = 0;
  private position = 0;
  private enrollmentPosition = 0;
  private loudestStart = -1;
  private history: Float32Array | null = null;
  private energies: Float32Array | null = null;
  private enrollmentState: "enrolling" | "locked-auto" | "locked-manual" = "enrolling";
  private disposed = false;
  private disposing?: Promise<void>;

  constructor(private readonly ort: OrtRuntime, private readonly config: ModelConfig,
    private readonly stepSession: OrtSession, private readonly enrollSession: OrtSession) {
    const { win, hop, window, heads, head_dim: width, layers, states } = config;
    this.delay = win - hop;
    this.bins = win / 2 + 1;
    this.ringSize = window - 1;
    this.slotPosition = new Float64Array(this.ringSize).fill(-1);
    this.pending = new Float32Array(hop);
    this.inbuf = new Float32Array(this.delay);
    this.outbuf = new Float32Array(this.delay);
    this.inverseFrame = new Float32Array(win);
    this.window = Float32Array.from({ length: win }, (_, n) => Math.sqrt(.5 - .5 * Math.cos(TAU * n / win)));
    const norm = this.window.reduce((sum, weight) => sum + weight ** 2, 0) * (win / hop) / win;
    this.synthesis = Float32Array.from(this.window, weight => weight / norm);
    this.rope = Float64Array.from({ length: width / 2 }, (_, n) => config.rope_base ** (-2 * n / width));
    try {
      this.fixed.emb = this.tensor(Float32Array.from(config.null), [1, config.null.length]);
      for (const state of states) this.fixed[state.name] = this.allocate(state.shape);
      for (let layer = 0; layer < layers; layer++) {
        for (const kind of ["k", "v"]) this.fixed[`${kind}${layer}`] = this.allocate([1, heads, this.ringSize, width]);
      }
      this.resetEnrollment();
    } catch (error) {
      for (const tensor of Object.values(this.fixed)) tensor.dispose();
      throw error;
    }
  }

  get phase(): typeof this.enrollmentState { return this.enrollmentState; }

  // Warm up ONNX Runtime's WASM thread pool, memory arena, and hot kernels
  // before the real-time AudioWorklet clock starts, without mutating stream state.
  async warmup(steps = 3, aborted: () => boolean = () => false): Promise<void> {
    if (this.disposed || aborted() || steps <= 0) return;
    const frames = 5;
    const { inputs } = this.buffers(frames);
    const stride = this.ringSize + frames;
    inputs.re.data.fill(0);
    inputs.im.data.fill(0);
    inputs.cos.data.fill(1);
    inputs.sin.data.fill(0);
    inputs.bias.data.fill(-1e9);
    for (let frame = 0; frame < frames; frame++) {
      inputs.bias.data.fill(0, frame * stride + this.ringSize, frame * stride + this.ringSize + frame + 1);
    }
    for (let i = 0; i < steps && !this.disposed && !aborted(); i++) {
      const output = await this.stepSession.run({ ...inputs, ...this.fixed });
      try {
        // Discard warmup outputs; fixed states and ring positions stay pristine.
      } finally {
        for (const tensor of Object.values(output)) tensor.dispose();
      }
    }
  }

  // Clear short-term STFT/KV/RNN continuity after a dropped chunk gap without
  // discarding the learned speaker embedding or enrollment progress.
  resetContinuity(): void {
    if (this.disposed) return;
    this.inbuf.fill(0);
    this.outbuf.fill(0);
    this.pending.fill(0);
    this.pendingLength = 0;
    this.slotPosition.fill(-1);
    for (const [name, tensor] of Object.entries(this.fixed)) {
      if (name !== "emb") tensor.data.fill(0);
    }
  }

  private tensor(data: Float32Array, shape: readonly number[]): FloatTensor {
    return new this.ort.Tensor("float32", data, shape);
  }

  private allocate(shape: readonly number[]): FloatTensor {
    return this.tensor(new Float32Array(shape.reduce((a, b) => a * b, 1)), shape);
  }

  private buffers(frames: number): StepScratch {
    const existing = this.scratch.get(frames);
    if (existing) return existing;
    const length = this.delay + frames * this.config.hop;
    const result: StepScratch = {
      inputs: {
        re: this.allocate([1, frames, this.bins]), im: this.allocate([1, frames, this.bins]),
        cos: this.allocate([frames, this.rope.length]), sin: this.allocate([frames, this.rope.length]),
        bias: this.allocate([1, 1, frames, this.ringSize + frames]),
      },
      x: new Float32Array(length), ola: new Float32Array(length),
    };
    this.scratch.set(frames, result);
    return result;
  }

  private async embed(clip: Float32Array): Promise<Float32Array> {
    const { win, hop } = this.config;
    const frames = Math.ceil(clip.length / hop) + 1;
    const x = new Float32Array((frames - 1) * hop + win);
    x.set(clip, this.delay);
    const re = new Float32Array(this.bins), im = new Float32Array(this.bins);
    const logpow = new Float32Array(frames * this.bins);
    const mask = new Float32Array(frames).fill(1, 0, Math.min(frames, Math.max(1, Math.floor(clip.length / hop))));
    for (let frame = 0; frame < frames; frame++) {
      this.fft.forward(x, frame * hop, this.window, re, im, 0);
      for (let bin = 0; bin < this.bins; bin++) {
        const power = f32(f32(re[bin] ** 2) + f32(im[bin] ** 2));
        logpow[frame * this.bins + bin] = Math.log(f32(power + 1e-8));
      }
    }
    const inputs = { logpow: this.tensor(logpow, [1, frames, this.bins]), mask: this.tensor(mask, [1, frames]) };
    let result: Tensors | undefined;
    try {
      result = await this.enrollSession.run(inputs);
      const embedding = result[this.enrollSession.outputNames[0]].data;
      if (embedding.length !== this.fixed.emb.data.length || !embedding.every(Number.isFinite)) {
        throw new Error("Invalid Scicom enrollment");
      }
      return embedding.slice();
    } finally {
      for (const tensor of [...Object.values(inputs), ...Object.values(result ?? {})]) tensor.dispose();
    }
  }

  async setManualEnrollment(pcm16k: Float32Array): Promise<void> {
    if (pcm16k.length !== enrollmentLength) throw new RangeError("Expected three seconds of enrollment audio");
    this.fixed.emb.data.set(await this.embed(pcm16k));
    this.enrollmentState = "locked-manual";
    this.history = this.energies = null;
  }

  resetEnrollment(): void {
    this.enrollmentState = "enrolling";
    this.fixed.emb.data.set(this.config.null);
    this.enrollmentPosition = 0;
    this.loudestStart = -1;
    this.history = new Float32Array(enrollmentEnd);
    this.energies = new Float32Array(enrollmentEnd / this.config.hop);
  }

  private async enroll(chunk: Float32Array): Promise<void> {
    const { history, energies } = this;
    if (!history || !energies) return;
    const { hop } = this.config;
    history.set(chunk, this.enrollmentPosition);
    for (let offset = 0; offset < chunk.length; offset += hop) {
      let energy = 0;
      for (let i = 0; i < hop; i++) energy += f32(chunk[offset + i] ** 2);
      energies[(this.enrollmentPosition + offset) / hop] = f32(f32(energy) / hop);
    }
    this.enrollmentPosition += chunk.length;
    if (this.enrollmentPosition < enrollmentLength || this.enrollmentPosition % enrollmentInterval !== 0) return;
    const width = enrollmentLength / hop;
    const limit = this.enrollmentPosition / hop - width;
    let best = -Infinity, bestStart = 0;
    for (let offset = 0; offset <= limit; offset++) {
      let energy = 0;
      for (let j = 0; j < width; j++) energy += energies[offset + j];
      if (energy > best) { best = energy; bestStart = offset; }
    }
    if (bestStart !== this.loudestStart) {
      const start = bestStart * hop;
      this.fixed.emb.data.set(await this.embed(history.subarray(start, start + enrollmentLength)));
      this.loudestStart = bestStart;
    }
    if (this.enrollmentPosition === enrollmentEnd) {
      this.enrollmentState = "locked-auto";
      this.history = this.energies = null;
    }
  }

  async push(audio: Float32Array): Promise<Float32Array<ArrayBuffer>> {
    let source = audio;
    if (this.pendingLength) {
      source = new Float32Array(audio.length + this.pendingLength);
      source.set(this.pending.subarray(0, this.pendingLength));
      source.set(audio, this.pendingLength);
    }
    const hop = this.config.hop;
    const buffered = source.length - source.length % hop;
    this.pendingLength = source.length - buffered;
    this.pending.set(source.subarray(buffered));
    const result = new Float32Array(buffered);
    for (let start = 0; start < buffered;) {
      let frames = Math.min((buffered - start) / hop, 5);
      if (this.history) frames = Math.min(frames, (enrollmentInterval - this.enrollmentPosition % enrollmentInterval) / hop);
      const end = start + frames * hop;
      const chunk = source.subarray(start, end);
      await this.runStep(chunk, result, start);
      await this.enroll(chunk);
      start = end;
    }
    return result;
  }

  private async runStep(chunk: Float32Array, result: Float32Array, resultOffset: number): Promise<void> {
    const { layers, heads, head_dim: width, window, win, hop, states } = this.config;
    const frames = chunk.length / hop;
    const { inputs, x, ola } = this.buffers(frames);
    x.set(this.inbuf);
    x.set(chunk, this.delay);
    this.inbuf.set(x.subarray(chunk.length));
    const bias = inputs.bias.data;
    const stride = this.ringSize + frames;
    bias.fill(-1e9);
    for (let frame = 0; frame < frames; frame++) {
      this.fft.forward(x, frame * hop, this.window, inputs.re.data, inputs.im.data, frame * this.bins);
      const position = this.position + frame;
      for (let d = 0; d < this.rope.length; d++) {
        const angle = (position * this.rope[d]) % TAU;
        inputs.cos.data[frame * this.rope.length + d] = Math.cos(angle);
        inputs.sin.data[frame * this.rope.length + d] = Math.sin(angle);
      }
      const row = frame * stride;
      for (let slot = 0; slot < this.ringSize; slot++) {
        const previous = this.slotPosition[slot];
        if (previous >= 0 && previous > position - window) bias[row + slot] = 0;
      }
      bias.fill(0, row + this.ringSize, row + this.ringSize + frame + 1);
    }
    const output = await this.stepSession.run({ ...inputs, ...this.fixed });
    try {
      const [re, im, keys, values, ...stateOutputs] = this.stepSession.outputNames.map(name => output[name].data);
      states.forEach((state, i) => this.fixed[state.name].data.set(stateOutputs[i]));
      ola.fill(0);
      ola.set(this.outbuf);
      for (let frame = 0; frame < frames; frame++) {
        const position = this.position + frame;
        const slot = position % this.ringSize;
        this.slotPosition[slot] = position;
        for (let layer = 0; layer < layers; layer++) {
          const k = this.fixed[`k${layer}`].data, v = this.fixed[`v${layer}`].data;
          for (let head = 0; head < heads; head++) {
            const from = ((layer * heads + head) * frames + frame) * width;
            const to = (head * this.ringSize + slot) * width;
            k.set(keys.subarray(from, from + width), to);
            v.set(values.subarray(from, from + width), to);
          }
        }
        this.fft.inverse(re, im, frame * this.bins, this.inverseFrame);
        for (let j = 0; j < win; j++) ola[frame * hop + j] += f32(this.inverseFrame[j] * this.synthesis[j]);
      }
      this.position += frames;
      this.outbuf.set(ola.subarray(chunk.length));
      result.set(ola.subarray(0, chunk.length), resultOffset);
    } finally {
      for (const tensor of Object.values(output)) tensor.dispose();
    }
  }

  dispose(): Promise<void> {
    if (this.disposing) return this.disposing;
    this.disposed = true;
    for (const tensor of Object.values(this.fixed)) tensor.dispose();
    for (const { inputs } of this.scratch.values()) for (const tensor of Object.values(inputs)) tensor.dispose();
    this.scratch.clear();
    this.history = this.energies = null;
    this.disposing = Promise.allSettled([this.stepSession.release(), this.enrollSession.release()]).then(() => undefined);
    return this.disposing;
  }
}
