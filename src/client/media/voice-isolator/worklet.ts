import type { AudioChunk } from "./types";

declare const sampleRate: number;
declare class AudioWorkletProcessor { readonly port: MessagePort }
declare function registerProcessor(name: string, processor: typeof AudioWorkletProcessor): void;

const chunkSize = Math.round(sampleRate / 20);
const playoutDelay = Math.round(sampleRate * .15);
const filterDelay = Math.round(sampleRate * .01) + (sampleRate === 48_000 ? 60 : 0);
const fade = Math.max(1, Math.round(sampleRate * .003));
const maxPending = 3;
const overloadMisses = 20;

class VoiceIsolatorProcessor extends AudioWorkletProcessor {
  private worker?: MessagePort;
  private readonly dry = new Float32Array(playoutDelay + filterDelay + 1);
  private readonly results = new Map<number, Float32Array>();
  private readonly pending = new Set<number>();
  private chunk = new Float32Array(chunkSize);
  private written = 0;
  private playing = -1;
  private wet?: Float32Array;
  private missed = 0;
  private latencyMix = 0;
  private wetMix = 0;
  private lastDelta = 0;
  private started = false;
  private stopped = false;

  constructor() {
    super();
    this.port.onmessage = ({ data }: MessageEvent<{ port?: MessagePort; stop?: boolean }>) => {
      if (data.stop) { this.stop(); this.stopped = true; }
      if (!data.port) return;
      this.worker = data.port;
      this.worker.onmessage = ({ data: result }: MessageEvent<AudioChunk>) => {
        this.pending.delete(result.index);
        if (result.index > this.playing) this.results.set(result.index, result.samples);
      };
    };
  }

  private stop(): void {
    this.worker?.close();
    this.worker = undefined;
    this.results.clear();
    this.pending.clear();
    this.wet = undefined;
  }

  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean {
    if (this.stopped) return false;
    const input = inputs[0]?.[0], output = outputs[0][0];
    for (let i = 0; i < output.length; i++) {
      const current = input?.[i] ?? 0;
      const frame = this.written++;
      this.dry[frame % this.dry.length] = current;
      this.chunk[frame % chunkSize] = current;
      if ((frame + 1) % chunkSize === 0 && this.worker && this.pending.size < maxPending) {
        const index = Math.floor(frame / chunkSize);
        this.pending.add(index);
        this.worker.postMessage({ index, samples: this.chunk } satisfies AudioChunk, [this.chunk.buffer]);
        this.chunk = new Float32Array(chunkSize);
      }

      const position = frame - playoutDelay;
      if (position >= 0 && position % chunkSize === 0 && this.worker) {
        this.playing = Math.floor(position / chunkSize);
        this.wet = this.results.get(this.playing);
        this.results.delete(this.playing);
        if (this.wet?.length) { this.started = true; this.missed = 0; }
        else if (++this.missed === overloadMisses) {
          this.stop();
          this.port.postMessage({ overload: true });
        }
      }
      const delayed = position < filterDelay ? 0 : this.dry[(position - filterDelay) % this.dry.length];
      this.latencyMix = this.started ? Math.min(1, this.latencyMix + 1 / fade) : 0;
      const wet = position < 0 ? undefined : this.wet?.[position % chunkSize];
      if (wet === undefined) this.wetMix = Math.max(0, this.wetMix - 1 / fade);
      else {
        this.wetMix = Math.min(1, this.wetMix + 1 / fade);
        this.lastDelta = wet - delayed;
      }
      output[i] = current * (1 - this.latencyMix) + delayed * this.latencyMix + this.lastDelta * this.wetMix * this.latencyMix;
    }
    return true;
  }
}

class VoiceprintRecorder extends AudioWorkletProcessor {
  private readonly samples = new Float32Array(chunkSize);
  private offset = 0;
  private stopped = false;

  constructor() {
    super();
    this.port.onmessage = () => { this.stopped = true; };
  }

  process(inputs: Float32Array[][]): boolean {
    if (this.stopped) return false;
    const input = inputs[0]?.[0];
    if (input) for (const sample of input) {
      this.samples[this.offset++] = sample;
      if (this.offset === this.samples.length) {
        const ready = this.samples.slice();
        this.port.postMessage(ready, [ready.buffer]);
        this.offset = 0;
      }
    }
    return true;
  }
}

registerProcessor("piik-voice-isolator", VoiceIsolatorProcessor);
registerProcessor("piik-voiceprint-recorder", VoiceprintRecorder);
