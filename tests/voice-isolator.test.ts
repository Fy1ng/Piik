import { afterEach, expect, it, vi } from "vitest";
import { FFT320, modelConfigSchema, ScicomStream, type OrtRuntime, type OrtSession } from "../src/client/media/voice-isolator/stream-core";
import { clearVoiceprint, loadVoiceprint, recordVoiceprintFromStream, saveVoiceprint, SilentVoiceprintError, subscribeVoiceprint } from "../src/client/media/voice-isolator/voiceprint-store";
import { microphoneInputConstraints } from "../src/client/media/audio-capture";

const ort: OrtRuntime = {
  Tensor: class { constructor(_type: string, readonly data: Float32Array) {} dispose = vi.fn(); },
  env: { wasm: { wasmPaths: "", numThreads: 1, proxy: false } },
  InferenceSession: { create: async () => { throw new Error("Unexpected model load"); } },
};
const tensor = (values: Float32Array) => new ort.Tensor("float32", values, [values.length]);

afterEach(() => { vi.unstubAllGlobals(); vi.resetModules(); });

it("rejects unsafe asset paths and retries an unavailable manifest", async () => {
  const { fetchVoiceIsolatorManifest } = await import("../src/client/media/voice-isolator/manifest");
  const model = { id: "scicom-c10m-int8", revision: "b5d2c532", baseUrl: "/model-assets/c10m/", config: "config.json",
    step: "step.onnx", enroll: "enroll.onnx", totalBytes: 15650807 };
  const manifest = { schemaVersion: 1, models: [model], ort: { baseUrl: "/model-assets/ort/", script: "ort.wasm.min.mjs", version: "1.31.1" } };
  const fetch = vi.fn().mockResolvedValueOnce(new Response(null, { status: 404 }));
  vi.stubGlobal("fetch", fetch);
  expect(await fetchVoiceIsolatorManifest()).toBeNull();
  for (const path of ["//example.com/model-assets/", "/model-assets/../", "/model-assets/%2e%2e/"]) {
    fetch.mockResolvedValueOnce(Response.json({ ...manifest, models: [{ ...model, baseUrl: path }] }));
    expect(await fetchVoiceIsolatorManifest()).toBeNull();
  }
  fetch.mockResolvedValueOnce(Response.json(manifest));
  expect(await Promise.all([fetchVoiceIsolatorManifest(), fetchVoiceIsolatorManifest()])).toEqual([manifest, manifest]);
  expect(await fetchVoiceIsolatorManifest()).toEqual(manifest);
  expect(fetch).toHaveBeenCalledTimes(5);
});

it("maintains a single PCM sample and notifies listeners in memory when IndexedDB is unavailable", async () => {
  vi.stubGlobal("indexedDB", undefined);
  const changed = vi.fn(), unwatch = subscribeVoiceprint(changed);
  expect(await loadVoiceprint()).toBeNull();
  const pcm16 = new Int16Array(48_000).fill(1234);
  await saveVoiceprint({ pcm16, sampleRate: 16_000, durationMs: 3000, recordedAt: 1 });
  pcm16.fill(0);
  expect((await loadVoiceprint())?.pcm16[0]).toBe(1234);
  await clearVoiceprint();
  expect(await loadVoiceprint()).toBeNull();
  expect(changed).toHaveBeenCalledTimes(2);
  expect(changed).toHaveBeenLastCalledWith(null);
  unwatch();
});

function recordAtRms(rms: number) {
  const port = { onmessage: (_message: { data: Float32Array }) => {}, postMessage: vi.fn(), close: vi.fn() };
  class Recorder {
    readonly port = port;
    connect() {
      const chunk = Float32Array.from({ length: 2400 }, (_, i) => rms * Math.SQRT2 * Math.sin(i * Math.PI / 24));
      for (let i = 0; i < 60; i++) port.onmessage({ data: chunk });
    }
    disconnect() {}
  }
  vi.stubGlobal("AudioWorkletNode", Recorder);
  const stream = { getAudioTracks: () => [new EventTarget()] } as unknown as MediaStream;
  const context = {
    audioWorklet: { addModule: async () => {} }, sampleRate: 48_000,
    createMediaStreamSource: () => ({ connect() {}, disconnect() {} }),
  } as unknown as AudioContext;
  return recordVoiceprintFromStream(stream, context);
}

it.each([0, .0001])("rejects voiceprint recordings at a near-silent RMS of %f", async rms => {
  await expect(recordAtRms(rms)).rejects.toBeInstanceOf(SilentVoiceprintError);
});

it("records and saves a voiceprint at a raw RMS of 0.001", async () => {
  vi.stubGlobal("indexedDB", undefined);
  const sample = await recordAtRms(.001);
  expect(sample).toMatchObject({ sampleRate: 16_000, durationMs: 3000 });
  expect(sample.pcm16).toHaveLength(48_000);
  expect(sample.pcm16.some(value => value !== 0)).toBe(true);
  await saveVoiceprint(sample);
  expect((await loadVoiceprint())?.pcm16).toEqual(sample.pcm16);
  await clearVoiceprint();
});

it("uses only AEC for Scicom and keeps legacy browser and stereo-off settings", () => {
  expect(microphoneInputConstraints("browser")).toEqual({ echoCancellation: true, noiseSuppression: true, autoGainControl: true });
  expect(microphoneInputConstraints("off")).toMatchObject({ echoCancellation: false, voiceIsolation: false, channelCount: { ideal: 2 } });
  for (const mode of ["scicom-c22-int8", "scicom-c10m-int8"] as const) expect(microphoneInputConstraints(mode)).toEqual({
    echoCancellation: true, noiseSuppression: false, autoGainControl: false, voiceIsolation: false, channelCount: 1,
  });
});

it("reconstructs a 320-sample frame with the in-place FFT", () => {
  const fft = new FFT320();
  const input = Float32Array.from({ length: 320 }, (_, i) => Math.sin(i * .1) + .15 * Math.cos(i * .42));
  const re = new Float64Array(161), im = new Float64Array(161), output = new Float64Array(320);
  fft.forward(input, 0, new Float32Array(320).fill(1), re, im, 0);
  fft.inverse(re, im, 0, output);
  expect(Math.max(...output.map((sample, i) => Math.abs(sample - input[i])))).toBeLessThan(1e-10);
});

it.each([[8, 6], [6, 4]])("streams with %i layers and %i heads, preserves enrollment lifecycle and releases sessions", async (layers, heads) => {
  const step: OrtSession = {
    outputNames: ["yre", "yim", "key", "value"], release: vi.fn(async () => {}),
    run: vi.fn(async input => {
      expect(input.k0.data.length).toBe(heads * 7 * 64);
      expect(input[`v${layers - 1}`]).toBeDefined();
      const frames = input.re.data.length / 161;
      return { yre: tensor(input.re.data.slice()), yim: tensor(input.im.data.slice()),
        key: tensor(new Float32Array(layers * heads * frames * 64)), value: tensor(new Float32Array(layers * heads * frames * 64)) };
    }),
  };
  const enroll: OrtSession = {
    outputNames: ["emb"], release: vi.fn(async () => {}),
    run: vi.fn(async () => ({ emb: tensor(new Float32Array(256).fill(.25)) })),
  };
  const config = modelConfigSchema.parse({ win: 320, hop: 160, window: 8, layers, heads, head_dim: 64, rope_base: 10_000,
    null: Array(256).fill(0), states: [] });
  const stream = new ScicomStream(ort, config, step, enroll);
  expect(stream.phase).toBe("enrolling");
  await stream.setManualEnrollment(new Float32Array(48_000).fill(.1));
  expect(stream.phase).toBe("locked-manual");
  expect((await stream.push(new Float32Array(159))).length).toBe(0);
  expect((await stream.push(new Float32Array(641))).length).toBe(800);
  expect(enroll.run).toHaveBeenCalledTimes(1);
  stream.resetEnrollment();
  expect(stream.phase).toBe("enrolling");
  for (let i = 0; i < 310; i++) await stream.push(new Float32Array(800).fill(.1));
  expect(stream.phase).toBe("locked-auto");
  expect(enroll.run).toHaveBeenCalledTimes(2);
  await stream.dispose();
  await stream.dispose();
  expect(step.release).toHaveBeenCalledOnce();
  expect(enroll.release).toHaveBeenCalledOnce();
});
