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
    echoCancellation: true, noiseSuppression: false, autoGainControl: false, voiceIsolation: false, channelCount: { ideal: 1 },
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

it("keeps voiceprint state intact on IndexedDB abort and synchronizes commits across tabs", async () => {
  let stored: unknown;
  let abortNextWrite = false;
  const fakeDb = {
    objectStoreNames: { contains: () => true },
    createObjectStore: vi.fn(),
    transaction: (_name: string, mode?: string) => {
      const tx: { oncomplete?: () => void; onabort?: () => void; onerror?: () => void; error: Error | null; objectStore: () => unknown } = {
        error: null,
        objectStore: () => ({
          get: () => {
            const req: { result?: unknown; onsuccess?: () => void } = {};
            queueMicrotask(() => { req.result = stored; req.onsuccess?.(); });
            return req;
          },
          put: (value: unknown) => {
            queueMicrotask(() => {
              if (abortNextWrite) { tx.error = new Error("quota"); tx.onabort?.(); }
              else { stored = value; tx.oncomplete?.(); }
            });
          },
          delete: () => {
            queueMicrotask(() => {
              if (abortNextWrite) { tx.error = new Error("aborted"); tx.onabort?.(); }
              else { stored = undefined; tx.oncomplete?.(); }
            });
          },
        }),
      };
      if (mode !== "readwrite") return tx;
      return tx;
    },
  };
  vi.stubGlobal("indexedDB", {
    open: () => {
      const req: { result?: unknown; onsuccess?: () => void } = { result: fakeDb };
      queueMicrotask(() => req.onsuccess?.());
      return req;
    },
  });
  const channels = new Set<FakeChannel>();
  class FakeChannel {
    onmessage: ((event: MessageEvent) => void) | null = null;
    constructor(readonly name: string) { channels.add(this); }
    postMessage(data: unknown) {
      for (const peer of channels) if (peer !== this && peer.name === this.name) peer.onmessage?.({ data } as MessageEvent);
    }
    close() { channels.delete(this); }
  }
  vi.stubGlobal("BroadcastChannel", FakeChannel);

  const tabA = await import("../src/client/media/voice-isolator/voiceprint-store");
  vi.resetModules();
  const tabB = await import("../src/client/media/voice-isolator/voiceprint-store");

  const sample = { pcm16: new Int16Array(48_000).fill(777), sampleRate: 16_000 as const, durationMs: 3000, recordedAt: 10 };
  const watchedA = vi.fn(), watchedB = vi.fn();
  const unwatchA = tabA.subscribeVoiceprint(watchedA);
  const unwatchB = tabB.subscribeVoiceprint(watchedB);
  await tabA.saveVoiceprint(sample);
  await new Promise(resolve => setTimeout(resolve, 10));
  expect((await tabB.loadVoiceprint())?.pcm16[0]).toBe(777);
  expect(watchedB).toHaveBeenLastCalledWith(expect.objectContaining({ recordedAt: 10 }));

  abortNextWrite = true;
  await expect(tabA.clearVoiceprint()).rejects.toThrow("aborted");
  expect((await tabA.loadVoiceprint())?.pcm16[0]).toBe(777);
  expect(watchedA).toHaveBeenCalledTimes(1);

  abortNextWrite = false;
  await tabA.clearVoiceprint();
  await new Promise(resolve => setTimeout(resolve, 10));
  expect(await tabA.loadVoiceprint()).toBeNull();
  expect(await tabB.loadVoiceprint()).toBeNull();
  expect(watchedB).toHaveBeenLastCalledWith(null);
  unwatchA();
  unwatchB();
});

it("keeps raw Scicom constraints when recording abort races with mode switch or fallback", async () => {
  vi.stubGlobal("indexedDB", undefined);
  const controllers: Array<{
    modelId: string; node?: object; report: (s: unknown) => void;
    connect: ReturnType<typeof vi.fn>; dispose: ReturnType<typeof vi.fn>; applyVoiceprint: ReturnType<typeof vi.fn>;
  }> = [];
  vi.doMock("../src/client/media/voice-isolator/controller", () => ({
    loadMicrophoneWorklet: vi.fn(async () => {}),
    VoiceIsolatorController: class {
      node?: object;
      connect = vi.fn(() => { this.node = {}; });
      dispose = vi.fn();
      applyVoiceprint = vi.fn();
      constructor(_ctx: unknown, readonly modelId: string, _vp: unknown, readonly report: (s: unknown) => void) {
        controllers.push(this);
      }
    },
  }));
  const { MicrophoneInput } = await import("../src/client/media/microphone-input");

  let pendingConstraint: (() => void) | undefined;
  const applied: MediaTrackConstraints[] = [];
  let holdNext = false;
  const track = Object.assign(new EventTarget(), {
    onended: null as (() => void) | null,
    contentHint: "",
    stop: vi.fn(),
    applyConstraints: vi.fn((c: MediaTrackConstraints) => {
      applied.push(c);
      if (holdNext) {
        holdNext = false;
        return new Promise<void>(resolve => { pendingConstraint = resolve; });
      }
      return Promise.resolve();
    }),
  });
  const captured = { getAudioTracks: () => [track], getTracks: () => [track] } as unknown as MediaStream;
  const outTrack = { contentHint: "", stop: vi.fn() };
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  const context = {
    currentTime: 0, sampleRate: 48_000,
    createGain: () => Object.assign(node(), { gain: { value: 1, setTargetAtTime: vi.fn() } }),
    createAnalyser: () => Object.assign(node(), { fftSize: 256, getFloatTimeDomainData: vi.fn() }),
    createMediaStreamSource: () => node(),
    createMediaStreamDestination: () => ({ stream: { getAudioTracks: () => [outTrack], getTracks: () => [outTrack] } }),
    close: vi.fn(async () => {}),
  } as unknown as AudioContext;

  const mic = new MicrophoneInput(captured, context, 1, () => {}, { mode: "scicom-c22-int8" });
  await new Promise(resolve => setTimeout(resolve, 10));
  holdNext = true;
  const recording = mic.captureRawSample().catch(() => {});
  await new Promise(resolve => setTimeout(resolve, 10));
  mic.setProcessingMode("scicom-c10m-int8");
  await new Promise(resolve => setTimeout(resolve, 10));
  controllers.at(-1)!.report({ phase: "enrolling", modelId: "scicom-c10m-int8", threads: 4 });
  pendingConstraint!();
  await recording;
  await new Promise(resolve => setTimeout(resolve, 20));

  expect(applied.at(-1)).toMatchObject({ echoCancellation: true, noiseSuppression: false, autoGainControl: false });

  // A fallback while recording is active must not re-enable browser NS/AGC mid-recording,
  // and must restore browser constraints once recording ends.
  const recorderPort = { onmessage: (_message: { data: Float32Array }) => {}, postMessage: vi.fn(), close: vi.fn() };
  vi.stubGlobal("AudioWorkletNode", class {
    readonly port = recorderPort;
    connect() {}
    disconnect() {}
  });
  const abortRecord = new AbortController();
  const secondRecording = mic.captureRawSample({ signal: abortRecord.signal }).catch(() => {});
  await new Promise(resolve => setTimeout(resolve, 10));
  controllers.at(-1)!.report({ phase: "fallback", reason: "load-failed", modelId: "scicom-c10m-int8" });
  await new Promise(resolve => setTimeout(resolve, 10));
  expect(applied.at(-1)).toMatchObject({ echoCancellation: true, noiseSuppression: false, autoGainControl: false });
  abortRecord.abort();
  await secondRecording;
  await new Promise(resolve => setTimeout(resolve, 20));
  expect(applied.at(-1)).toEqual({ echoCancellation: true, noiseSuppression: true, autoGainControl: true });

  mic.close();
  vi.doUnmock("../src/client/media/voice-isolator/controller");
});

it("warms up step sessions without mutating streaming or enrollment state", async () => {
  const k0ZeroAtCall: boolean[] = [];
  const step: OrtSession = {
    outputNames: ["yre", "yim", "key", "value"], release: vi.fn(async () => {}),
    run: vi.fn(async (input: Record<string, { data: Float32Array }>) => {
      k0ZeroAtCall.push(input.k0.data.every((value: number) => value === 0));
      const frames = input.re.data.length / 161;
      return { yre: tensor(new Float32Array(frames * 161).fill(9)), yim: tensor(new Float32Array(frames * 161).fill(9)),
        key: tensor(new Float32Array(6 * 4 * frames * 64).fill(9)), value: tensor(new Float32Array(6 * 4 * frames * 64).fill(9)) };
    }),
  };
  const enroll: OrtSession = {
    outputNames: ["emb"], release: vi.fn(async () => {}),
    run: vi.fn(async () => ({ emb: tensor(new Float32Array(256).fill(.25)) })),
  };
  const config = modelConfigSchema.parse({ win: 320, hop: 160, window: 8, layers: 6, heads: 4, head_dim: 64, rope_base: 10_000,
    null: Array(256).fill(0), states: [] });
  const stream = new ScicomStream(ort, config, step, enroll);
  await stream.warmup(3);
  expect(step.run).toHaveBeenCalledTimes(3);
  expect(stream.phase).toBe("enrolling");
  expect(enroll.run).not.toHaveBeenCalled();
  // First real push must still see zeroed KV cache (no warmup contamination).
  await stream.push(new Float32Array(800));
  expect(k0ZeroAtCall).toEqual([true, true, true, true]);
  // After a chunk gap, resetContinuity clears KV cache while keeping manual enrollment.
  await stream.setManualEnrollment(new Float32Array(48_000).fill(.1));
  stream.resetContinuity();
  await stream.push(new Float32Array(800));
  expect(k0ZeroAtCall.at(-1)).toBe(true);
  expect(stream.phase).toBe("locked-manual");
  // Concurrent dispose() calls await the same session release promise.
  let releaseStep!: () => void;
  vi.mocked(step.release).mockImplementationOnce(() => new Promise<void>(resolve => { releaseStep = resolve; }));
  let secondDone = false;
  const first = stream.dispose();
  const second = stream.dispose().then(() => { secondDone = true; });
  await Promise.resolve();
  expect(secondDone).toBe(false);
  releaseStep();
  await Promise.all([first, second]);
  expect(secondDone).toBe(true);
  expect(step.release).toHaveBeenCalledOnce();
});

it("keeps Scicom attached when track.applyConstraints rejects with OverconstrainedError", async () => {
  vi.stubGlobal("indexedDB", undefined);
  const controllers: Array<{
    node?: object; report: (s: unknown) => void; connect: ReturnType<typeof vi.fn>; dispose: ReturnType<typeof vi.fn>;
  }> = [];
  vi.doMock("../src/client/media/voice-isolator/controller", () => ({
    loadMicrophoneWorklet: vi.fn(async () => {}),
    VoiceIsolatorController: class {
      node?: object;
      connect = vi.fn(() => { this.node = {}; });
      dispose = vi.fn();
      applyVoiceprint = vi.fn();
      constructor(_ctx: unknown, _modelId: string, _vp: unknown, readonly report: (s: unknown) => void) {
        controllers.push(this);
      }
    },
  }));
  const { MicrophoneInput } = await import("../src/client/media/microphone-input");
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});

  const applied: MediaTrackConstraints[] = [];
  const track = Object.assign(new EventTarget(), {
    onended: null as (() => void) | null,
    contentHint: "",
    stop: vi.fn(),
    applyConstraints: vi.fn(async (c: MediaTrackConstraints) => {
      applied.push(c);
      throw new DOMException("Cannot satisfy constraints", "OverconstrainedError");
    }),
  });
  const captured = { getAudioTracks: () => [track], getTracks: () => [track] } as unknown as MediaStream;
  const outTrack = { contentHint: "", stop: vi.fn() };
  const node = () => ({ connect: vi.fn(), disconnect: vi.fn() });
  const context = {
    currentTime: 0, sampleRate: 48_000,
    createGain: () => Object.assign(node(), { gain: { value: 1, setTargetAtTime: vi.fn() } }),
    createAnalyser: () => Object.assign(node(), { fftSize: 256, getFloatTimeDomainData: vi.fn() }),
    createMediaStreamSource: () => node(),
    createMediaStreamDestination: () => ({ stream: { getAudioTracks: () => [outTrack], getTracks: () => [outTrack] } }),
    close: vi.fn(async () => {}),
  } as unknown as AudioContext;

  const mic = new MicrophoneInput(captured, context, 1, () => {}, { mode: "scicom-c22-int8", mono: true });
  await new Promise(resolve => setTimeout(resolve, 10));
  controllers[0]!.report({ phase: "enrolling", modelId: "scicom-c22-int8", threads: 2 });
  await new Promise(resolve => setTimeout(resolve, 20));

  expect(applied).toEqual([
    { echoCancellation: true, noiseSuppression: false, autoGainControl: false, voiceIsolation: false, channelCount: { ideal: 1 } },
    { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
  ]);
  expect(controllers[0]!.connect).toHaveBeenCalledOnce();
  expect(controllers[0]!.dispose).not.toHaveBeenCalled();
  expect(mic.getDenoiserSnapshot()).toEqual({ phase: "enrolling", modelId: "scicom-c22-int8", threads: 2 });

  mic.close();
  warn.mockRestore();
  vi.doUnmock("../src/client/media/voice-isolator/controller");
});

it("cancels queued and in-flight saveVoiceprint transactions when aborted", async () => {
  vi.resetModules();
  let stored: unknown;
  let holdPut = false;
  let pendingCommit: (() => void) | undefined;
  let abortedTxCount = 0;
  const fakeDb = {
    transaction: () => {
      let settled = false;
      const tx: {
        error?: unknown; oncomplete?: () => void; onabort?: () => void; onerror?: () => void;
        abort: () => void;
        objectStore: () => {
          get: () => { result?: unknown; onsuccess?: () => void };
          put: (value: unknown) => void;
          delete: () => void;
        };
      } = {
        abort: () => {
          if (settled) return;
          settled = true;
          abortedTxCount++;
          tx.error = new DOMException("Aborted", "AbortError");
          queueMicrotask(() => tx.onabort?.());
        },
        objectStore: () => ({
          get: () => {
            const req: { result?: unknown; onsuccess?: () => void } = {};
            queueMicrotask(() => { req.result = stored; req.onsuccess?.(); });
            return req;
          },
          put: (value: unknown) => {
            const finish = () => {
              if (settled) return;
              settled = true;
              stored = value;
              tx.oncomplete?.();
            };
            if (holdPut) {
              holdPut = false;
              pendingCommit = finish;
            } else queueMicrotask(finish);
          },
          delete: () => {
            queueMicrotask(() => {
              if (settled) return;
              settled = true;
              stored = undefined;
              tx.oncomplete?.();
            });
          },
        }),
      };
      return tx;
    },
  };
  vi.stubGlobal("indexedDB", {
    open: () => {
      const req: { result?: unknown; onsuccess?: () => void } = { result: fakeDb };
      queueMicrotask(() => req.onsuccess?.());
      return req;
    },
  });
  vi.stubGlobal("BroadcastChannel", undefined);

  const store = await import("../src/client/media/voice-isolator/voiceprint-store");
  const original = { pcm16: new Int16Array(48_000).fill(111), sampleRate: 16_000 as const, durationMs: 3000, recordedAt: 1 };
  const cancelledInFlight = { pcm16: new Int16Array(48_000).fill(222), sampleRate: 16_000 as const, durationMs: 3000, recordedAt: 2 };
  const cancelledQueued = { pcm16: new Int16Array(48_000).fill(333), sampleRate: 16_000 as const, durationMs: 3000, recordedAt: 3 };
  await store.saveVoiceprint(original);

  holdPut = true;
  const inFlightController = new AbortController();
  const queuedController = new AbortController();
  const inFlightSave = store.saveVoiceprint(cancelledInFlight, inFlightController.signal);
  const queuedSave = store.saveVoiceprint(cancelledQueued, queuedController.signal);
  await new Promise(resolve => setTimeout(resolve, 10));
  queuedController.abort(new DOMException("Cancelled queued", "AbortError"));
  inFlightController.abort(new DOMException("Cancelled in-flight", "AbortError"));
  pendingCommit?.();
  await expect(inFlightSave).rejects.toThrow("Cancelled in-flight");
  await expect(queuedSave).rejects.toThrow("Cancelled queued");
  expect(abortedTxCount).toBe(1);
  expect((await store.loadVoiceprint())?.pcm16[0]).toBe(111);
});
