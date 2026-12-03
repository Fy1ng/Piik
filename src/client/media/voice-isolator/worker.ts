import { denoiserSampleRate, StreamingResampler } from "./resampler";
import { modelConfigSchema, ScicomStream, type OrtRuntime, type OrtSession } from "./stream-core";
import type { AudioChunk, VoiceIsolatorManifest, VoiceIsolatorModelAsset, VoiceIsolatorSnapshot } from "./types";

export type WorkerRequest =
  | { type: "initialize"; ort: VoiceIsolatorManifest["ort"]; model: VoiceIsolatorModelAsset; sampleRate: number; port: MessagePort; voiceprint: Int16Array | null }
  | { type: "voiceprint"; voiceprint: Int16Array | null }
  | { type: "dispose" };

let core: ScicomStream | undefined;
let port: MessagePort | undefined;
let down: StreamingResampler;
let up: StreamingResampler;
let inputSampleRate = denoiserSampleRate;
let expectedIndex = 0;
let modelId: VoiceIsolatorModelAsset["id"];
let threads: number;
let closed = false;
let serial = Promise.resolve();
let phase: VoiceIsolatorSnapshot["phase"];
const loading = new AbortController();

function report(next: VoiceIsolatorSnapshot["phase"], extras?: Partial<VoiceIsolatorSnapshot>): void {
  phase = next;
  self.postMessage({ phase, modelId, threads, ...extras } satisfies VoiceIsolatorSnapshot);
}

function enqueue(action: () => void | Promise<void>, reason: "load-failed" | "runtime-overload"): void {
  serial = serial.then(async () => { if (!closed) await action(); }).catch(error => {
    if (!closed) {
      console.warn("[voice-isolator]", reason, error);
      report("fallback", { reason });
    }
    closed = true;
    port?.close();
    void core?.dispose();
  });
}

async function download(url: string, update: (bytes: number) => void): Promise<Uint8Array> {
  const response = await fetch(url, { signal: loading.signal, redirect: "error" });
  if (!response.ok) throw new Error(`Model asset HTTP ${response.status}`);
  const reader = response.body?.getReader();
  if (!reader) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    update(bytes.length);
    return bytes;
  }
  const chunks: Uint8Array[] = [];
  let length = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      chunks.push(value);
      length += value.length;
      update(value.length);
    }
  } finally { reader.releaseLock(); }
  const bytes = new Uint8Array(length);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  return bytes;
}

async function applyVoiceprint(voiceprint: Int16Array | null): Promise<void> {
  if (!core) return;
  if (voiceprint) await core.setManualEnrollment(Float32Array.from(voiceprint, sample => sample / 32768));
  else core.resetEnrollment();
  report(core.phase);
}

async function processChunk({ index, samples }: AudioChunk): Promise<void> {
  if (!core) return;
  if (index !== expectedIndex) {
    core.resetContinuity();
    down = new StreamingResampler(inputSampleRate, denoiserSampleRate);
    up = new StreamingResampler(denoiserSampleRate, inputSampleRate);
  }
  expectedIndex = index + 1;
  const result = up.process(await core.push(down.process(samples)));
  if (!result.every(Number.isFinite)) throw new Error("Non-finite Scicom audio");
  // Conversion is exact at common Web Audio rates (44.1/48/96 kHz). At a
  // fractional chunk boundary the worklet keeps the uncovered samples dry.
  port?.postMessage({ index, samples: result } satisfies AudioChunk, [result.buffer]);
  if (phase !== core.phase) report(core.phase);
}

async function initialize(request: Extract<WorkerRequest, { type: "initialize" }>): Promise<void> {
  const { model, sampleRate, voiceprint } = request;
  port = request.port;
  modelId = model.id;
  threads = self.crossOriginIsolated ? Math.min(2, Math.max(1, Math.floor((navigator.hardwareConcurrency || 2) / 2))) : 1;
  const scriptUrl = request.ort.baseUrl + request.ort.script;
  let loaded = 0, progress = 0;
  const update = (bytes: number) => {
    loaded += bytes;
    const next = Math.min(99, Math.floor(loaded * 100 / model.totalBytes));
    if (next !== progress) report("downloading", { progress: progress = next });
  };
  report("downloading", { progress });
  const load = (file: string) => download(model.baseUrl + file, update);
  const [runtime, configBytes, stepBytes, enrollmentBytes] = await Promise.all([
    import(/* @vite-ignore */ scriptUrl) as Promise<OrtRuntime>,
    load(model.config), load(model.step), load(model.enroll),
  ]);
  if (closed) return;
  const config = modelConfigSchema.parse(JSON.parse(new TextDecoder().decode(configBytes)));
  report("initializing", { progress: 100 });
  runtime.env.wasm.wasmPaths = request.ort.baseUrl;
  runtime.env.wasm.numThreads = threads;
  runtime.env.wasm.proxy = false;
  let step: OrtSession | undefined, enrollment: OrtSession | undefined;
  try {
    enrollment = await runtime.InferenceSession.create(enrollmentBytes, { executionProviders: ["wasm"] });
    step = await runtime.InferenceSession.create(stepBytes, { executionProviders: ["wasm"] });
    core = new ScicomStream(runtime, config, step, enrollment);
  } catch (error) {
    await Promise.allSettled([step?.release(), enrollment?.release()]);
    throw error;
  }
  await core.warmup(3, () => closed);
  if (closed) return;
  inputSampleRate = sampleRate;
  expectedIndex = 0;
  down = new StreamingResampler(sampleRate, denoiserSampleRate);
  up = new StreamingResampler(denoiserSampleRate, sampleRate);
  if (voiceprint) await applyVoiceprint(voiceprint);
  else report(core.phase);
  port.onmessage = (event: MessageEvent<AudioChunk>) => enqueue(() => processChunk(event.data), "runtime-overload");
}

self.onmessage = ({ data }: MessageEvent<WorkerRequest>) => {
  if (data.type === "initialize") enqueue(() => initialize(data), "load-failed");
  else if (data.type === "voiceprint") enqueue(() => applyVoiceprint(data.voiceprint), "runtime-overload");
  else {
    closed = true;
    loading.abort();
    port?.close();
    void serial.finally(async () => {
      await core?.dispose();
      self.postMessage({ disposed: true });
    });
  }
};
