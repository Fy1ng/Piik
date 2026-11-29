import { microphoneInputConstraints } from "../audio-capture";
import { acquireMediaStream } from "../capture-stream";
import { loadMicrophoneWorklet } from "./controller";
import { denoiserSampleRate, StreamingResampler } from "./resampler";

export const voiceprintDurationMs = 3000;
const sampleCount = voiceprintDurationMs * denoiserSampleRate / 1000;
const storeName = "voiceprints";
const key = "microphone";

export interface Voiceprint {
  pcm16: Int16Array;
  sampleRate: 16000;
  durationMs: number;
  recordedAt: number;
}

export interface RecordingOptions {
  durationMs?: number;
  onProgress?: (progress: number) => void;
  signal?: AbortSignal;
}

let db: Promise<IDBDatabase | null> | undefined;
let current: Voiceprint | null | undefined;
let read: Promise<Voiceprint | null> | undefined;
let writes = Promise.resolve();
const listeners = new Set<(voiceprint: Voiceprint | null) => void>();

function database(): Promise<IDBDatabase | null> {
  return db ??= new Promise(resolve => {
    try {
      const request = indexedDB.open("piik-voice-isolator", 1);
      request.onupgradeneeded = () => { request.result.createObjectStore(storeName); };
      request.onsuccess = () => resolve(request.result);
      request.onerror = request.onblocked = () => resolve(null);
    } catch { resolve(null); }
  });
}

function valid(value: Voiceprint | null | undefined): value is Voiceprint {
  return !!value && value.pcm16 instanceof Int16Array && value.pcm16.length === sampleCount &&
    value.sampleRate === denoiserSampleRate && value.durationMs === voiceprintDurationMs && Number.isFinite(value.recordedAt);
}

export function loadVoiceprint(): Promise<Voiceprint | null> {
  if (current !== undefined) return Promise.resolve(current);
  return read ??= database().then(database => {
    if (!database) return null;
    return new Promise<Voiceprint | null>(resolve => {
      const request = database.transaction(storeName).objectStore(storeName).get(key);
      request.onsuccess = () => resolve(valid(request.result) ? request.result : null);
      request.onerror = () => resolve(null);
    });
  }).catch(() => null).then(value => {
    if (current === undefined) current = value;
    return current;
  });
}

function replace(voiceprint: Voiceprint | null): Promise<void> {
  current = voiceprint;
  listeners.forEach(listener => listener(voiceprint));
  writes = writes.then(async () => {
    const storage = await database();
    if (!storage) return;
    await new Promise<void>((resolve, reject) => {
      const transaction = storage.transaction(storeName, "readwrite");
      const store = transaction.objectStore(storeName);
      if (voiceprint) store.put(voiceprint, key);
      else store.delete(key);
      transaction.oncomplete = () => resolve();
      transaction.onabort = transaction.onerror = () => reject(transaction.error);
    });
  }).catch(() => {});
  return writes;
}

export function saveVoiceprint(voiceprint: Voiceprint): Promise<void> {
  if (!valid(voiceprint)) return Promise.reject(new RangeError("Expected three seconds of mono PCM16"));
  return replace({ ...voiceprint, pcm16: voiceprint.pcm16.slice() });
}
export function clearVoiceprint(): Promise<void> { return replace(null); }
export function subscribeVoiceprint(listener: (voiceprint: Voiceprint | null) => void): () => void {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
}

export class SilentVoiceprintError extends Error {}

export async function recordVoiceprintFromStream(stream: MediaStream, context: AudioContext,
  { durationMs = voiceprintDurationMs, onProgress, signal }: RecordingOptions = {}): Promise<Voiceprint> {
  if (durationMs !== voiceprintDurationMs) throw new RangeError("Expected three seconds of voice audio");
  signal?.throwIfAborted();
  await loadMicrophoneWorklet(context);
  signal?.throwIfAborted();
  const source = context.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(context, "piik-voiceprint-recorder", { channelCount: 1, channelCountMode: "explicit" });
  const track = stream.getAudioTracks()[0];
  const down = new StreamingResampler(context.sampleRate, denoiserSampleRate);
  const pcm16 = new Int16Array(sampleCount);
  let offset = 0, energy = 0;
  let cancel: (() => void) | undefined;
  let ended: (() => void) | undefined;
  let timeout: ReturnType<typeof setTimeout> | undefined;
  try {
    return await new Promise<Voiceprint>((resolve, reject) => {
      cancel = () => reject(signal?.reason);
      ended = () => reject(new Error("Microphone recording stopped"));
      timeout = setTimeout(ended, durationMs + 2500);
      signal?.addEventListener("abort", cancel, { once: true });
      track?.addEventListener("ended", ended, { once: true });
      node.onprocessorerror = ended;
      node.port.onmessage = ({ data }: MessageEvent<Float32Array>) => {
        for (const sample of down.process(data)) {
          if (offset === pcm16.length) break;
          energy += sample * sample;
          pcm16[offset++] = Math.round(Math.max(-1, Math.min(32767 / 32768, sample)) * 32768);
        }
        onProgress?.(offset / sampleCount);
        if (offset < pcm16.length) return;
        // Raw enrollment audio has no automatic gain. Retain quiet speech down to about -70 dBFS.
        if (!Number.isFinite(energy) || Math.sqrt(energy / pcm16.length) < .0003) reject(new SilentVoiceprintError("Microphone recording is too quiet"));
        else resolve({ pcm16, sampleRate: denoiserSampleRate, durationMs, recordedAt: Date.now() });
      };
      source.connect(node);
      node.connect(context.destination); // The recorder emits only silence.
    });
  } finally {
    if (cancel) signal?.removeEventListener("abort", cancel);
    if (ended) track?.removeEventListener("ended", ended);
    clearTimeout(timeout);
    node.port.postMessage({ stop: true });
    node.port.close();
    source.disconnect();
    node.disconnect();
  }
}

export async function recordStandaloneVoiceprint({ deviceId, ...options }: RecordingOptions & { deviceId?: string }): Promise<Voiceprint> {
  const context = new AudioContext();
  const resumed = context.resume().then(() => true, () => false);
  let stream: MediaStream | undefined;
  try {
    stream = await acquireMediaStream(() => navigator.mediaDevices.getUserMedia({ video: false,
      audio: { ...microphoneInputConstraints("scicom-c22-int8"), ...(deviceId ? { deviceId: { exact: deviceId } } : {}) },
    }), options.signal);
    if (!await resumed) throw new Error("Microphone recording could not start");
    return await recordVoiceprintFromStream(stream, context, options);
  } finally {
    stream?.getTracks().forEach(track => track.stop());
    void context.close().catch(() => {});
  }
}
