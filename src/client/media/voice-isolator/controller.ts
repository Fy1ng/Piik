import workletUrl from "./worklet?worker&url";
import { debugError } from "../../lib/debug";
import { fetchVoiceIsolatorManifest } from "./manifest";
import type { VoiceIsolatorModelId, VoiceIsolatorSnapshot } from "./types";
import type { WorkerRequest } from "./worker";

const modules = new WeakMap<AudioContext, Promise<void>>();
export async function loadMicrophoneWorklet(context: AudioContext): Promise<void> {
  const existing = modules.get(context);
  if (existing) return existing;
  const loading = context.audioWorklet.addModule(workletUrl).catch(error => {
    modules.delete(context);
    throw error;
  });
  modules.set(context, loading);
  return loading;
}

export class VoiceIsolatorController {
  node?: AudioWorkletNode;
  private worker?: Worker;
  private remotePort?: MessagePort;
  private closed = false;
  private attached = false;
  private threads?: number;
  private voiceprint: Int16Array | null;

  constructor(private readonly context: AudioContext, private readonly modelId: VoiceIsolatorModelId,
    voiceprint: Int16Array | null, private readonly report: (snapshot: VoiceIsolatorSnapshot) => void) {
    this.voiceprint = voiceprint;
    void this.start().catch(error => this.fallback("load-failed", error));
  }

  private fallback(reason: VoiceIsolatorSnapshot["reason"], error?: unknown): void {
    if (this.closed) return;
    debugError("audio", "voice-isolator-fallback", error ?? reason, { modelId: this.modelId, reason, threads: this.threads });
    console.warn("[voice-isolator] fallback:", reason, error ?? "");
    this.report({ phase: "fallback", modelId: this.modelId, reason, threads: this.threads });
  }

  private async start(): Promise<void> {
    if (!this.context.audioWorklet || typeof AudioWorkletNode !== "function" || typeof Worker !== "function") {
      await Promise.resolve();
      this.fallback("unsupported");
      return;
    }
    const manifest = await fetchVoiceIsolatorManifest();
    if (this.closed) return;
    const model = manifest?.models.find(entry => entry.id === this.modelId);
    if (!manifest || !model) { this.fallback("manifest-unavailable"); return; }
    await loadMicrophoneWorklet(this.context);
    if (this.closed) return;
    const worker = this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    const channel = new MessageChannel();
    this.remotePort = channel.port1;
    worker.onmessage = ({ data }: MessageEvent<VoiceIsolatorSnapshot>) => {
      if (this.closed) return;
      this.threads = data.threads;
      this.report(data);
    };
    const fail = (error?: unknown) => this.fallback(this.attached ? "runtime-overload" : "load-failed", error);
    worker.onerror = error => fail(error);
    worker.onmessageerror = error => fail(error);
    worker.postMessage({ type: "initialize", ort: manifest.ort, model, sampleRate: this.context.sampleRate,
      port: channel.port2, voiceprint: this.voiceprint } satisfies WorkerRequest, [channel.port2]);
  }

  connect(source: AudioNode, destination: AudioNode): void {
    if (this.closed || this.attached || !this.remotePort) return;
    const node = this.node = new AudioWorkletNode(this.context, "piik-voice-isolator", {
      channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1],
    });
    node.port.onmessage = ({ data }) => { if (data.overload) this.fallback("runtime-overload", new Error("AudioWorklet overload")); };
    node.onprocessorerror = error => this.fallback("runtime-overload", error);
    node.port.postMessage({ port: this.remotePort }, [this.remotePort]);
    this.remotePort = undefined;
    source.connect(node);
    node.connect(destination);
    this.attached = true;
  }

  applyVoiceprint(voiceprint: Int16Array | null): void {
    this.voiceprint = voiceprint;
    this.worker?.postMessage({ type: "voiceprint", voiceprint } satisfies WorkerRequest);
  }

  dispose(): void {
    if (this.closed) return;
    this.closed = true;
    this.remotePort?.close();
    if (this.node) {
      this.node.port.postMessage({ stop: true });
      this.node.port.close();
      this.node.disconnect();
    }
    if (!this.worker) return;
    const worker = this.worker;
    const timeout = setTimeout(() => worker.terminate(), 250);
    worker.onmessage = ({ data }) => {
      if (data.disposed) { clearTimeout(timeout); worker.terminate(); }
    };
    worker.postMessage({ type: "dispose" } satisfies WorkerRequest);
  }
}
