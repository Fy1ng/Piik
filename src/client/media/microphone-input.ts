import { debugError } from "../lib/debug";
import { microphoneInputConstraints } from "./audio-capture";
import { VoiceIsolatorController } from "./voice-isolator/controller";
import { IDLE_DENOISER, isVoiceIsolatorModel, type MicrophoneProcessingMode, type VoiceIsolatorSnapshot } from "./voice-isolator/types";
import { loadVoiceprint, recordVoiceprintFromStream, subscribeVoiceprint, type RecordingOptions, type Voiceprint } from "./voice-isolator/voiceprint-store";

// A single microphone capture owns its device, gain and output. Transports
// borrow the output track; replacing a device never changes room authority.
export class MicrophoneInput {
  readonly stream: MediaStream;
  private readonly gain: GainNode;
  private readonly analyser: AnalyserNode;
  private readonly samples = new Float32Array(256);
  private readonly source: MediaStreamAudioSourceNode;
  private readonly track: MediaStreamTrack;
  private readonly mono: boolean;
  private readonly listeners = new Set<() => void>();
  private snapshot = IDLE_DENOISER;
  private controller?: VoiceIsolatorController;
  private unwatch?: () => void;
  private recording?: AbortController;
  private mode?: MicrophoneProcessingMode;
  private appliedMode?: MicrophoneProcessingMode;
  private generation = 0;
  private serial = Promise.resolve();
  private closed = false;

  constructor(private readonly captured: MediaStream, private readonly context: AudioContext,
    volume: number, ended: () => void, options?: { mode: MicrophoneProcessingMode; mono?: boolean }) {
    this.gain = this.context.createGain();
    this.gain.gain.value = volume;
    this.analyser = this.context.createAnalyser();
    this.analyser.fftSize = this.samples.length;
    this.source = this.context.createMediaStreamSource(captured);
    const destination = this.context.createMediaStreamDestination();
    this.source.connect(this.gain); this.gain.connect(destination); this.gain.connect(this.analyser);
    this.stream = destination.stream;
    this.stream.getAudioTracks()[0]!.contentHint = "speech";
    this.track = captured.getAudioTracks()[0]!;
    this.track.onended = ended;
    this.mono = options?.mono ?? false;
    if (options) {
      this.appliedMode = isVoiceIsolatorModel(options.mode) ? "browser" : options.mode;
      this.setProcessingMode(options.mode);
    }
  }

  getDenoiserSnapshot = (): VoiceIsolatorSnapshot => this.snapshot;
  subscribeDenoiser = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => { this.listeners.delete(listener); };
  };

  private report(snapshot: VoiceIsolatorSnapshot): void {
    this.snapshot = snapshot;
    this.listeners.forEach(listener => listener());
  }

  private desiredConstraintsMode(attaching = false): MicrophoneProcessingMode | undefined {
    if (this.recording) return isVoiceIsolatorModel(this.mode) ? this.mode : "scicom-c22-int8";
    if (isVoiceIsolatorModel(this.mode)) return (attaching || this.controller?.node) ? this.mode : "browser";
    return this.mode;
  }

  private async syncConstraints(attaching = false, fallback?: MicrophoneProcessingMode): Promise<void> {
    if (this.closed) return;
    const target = this.desiredConstraintsMode(attaching) ?? fallback;
    if (!target || this.appliedMode === target) return;
    const constraints = microphoneInputConstraints(target);
    const requested = { ...constraints, ...(this.mono ? { channelCount: { ideal: 1 } } : {}) };
    try {
      await this.track.applyConstraints(requested);
      this.appliedMode = target;
    } catch (error) {
      // Live microphone tracks on some devices/drivers reject voiceIsolation or
      // channelCount updates via applyConstraints; fall back to core AEC/NS/AGC
      // toggles and never abort Scicom activation if the track rejects updates.
      const minimal: MediaTrackConstraints = {
        echoCancellation: constraints.echoCancellation,
        noiseSuppression: constraints.noiseSuppression,
        autoGainControl: constraints.autoGainControl,
      };
      try {
        await this.track.applyConstraints(minimal);
        this.appliedMode = target;
      } catch (fallbackError) {
        debugError("audio", "microphone-constraints-failed", fallbackError, { target, initialError: String(error) });
        console.warn("[voice-isolator] applyConstraints rejected; continuing with existing track constraints", { target, error: fallbackError });
      }
    }
  }

  private enqueue(work: () => Promise<void>): Promise<void> {
    const task = this.serial.then(work);
    this.serial = task.catch(() => {});
    return task;
  }

  private detach(): void {
    const controller = this.controller;
    this.controller = undefined;
    if (controller?.node) {
      this.source.disconnect(controller.node);
      this.source.connect(this.gain);
    }
    controller?.dispose();
  }

  setProcessingMode(mode: MicrophoneProcessingMode): void {
    if (this.closed || (mode === this.mode && this.snapshot.phase !== "fallback")) return;
    this.mode = mode;
    const generation = ++this.generation;
    const recording = this.recording;
    this.recording = undefined;
    recording?.abort();
    this.detach();
    this.unwatch?.();
    this.unwatch = undefined;
    const current = () => !this.closed && generation === this.generation;
    if (!isVoiceIsolatorModel(mode)) {
      this.report(IDLE_DENOISER);
      void this.enqueue(async () => { if (current()) await this.syncConstraints(); }).catch(() => {});
      return;
    }
    this.report({ phase: "downloading", progress: 0, modelId: mode });
    const fallback = (snapshot: VoiceIsolatorSnapshot) => {
      if (!current()) return;
      this.detach();
      this.report(snapshot);
      void this.enqueue(async () => { if (current()) await this.syncConstraints(); }).catch(() => {});
    };
    void this.enqueue(async () => { if (current()) await this.syncConstraints(); }).catch(() => {});
    void loadVoiceprint().then(voiceprint => {
      if (!current()) return;
      const controller = this.controller = new VoiceIsolatorController(this.context, mode, voiceprint?.pcm16 ?? null, snapshot => {
        if (!current() || this.controller !== controller) return;
        if (snapshot.phase === "fallback") { fallback(snapshot); return; }
        const ready = snapshot.phase === "enrolling" || snapshot.phase === "locked-auto" || snapshot.phase === "locked-manual";
        if (!ready || controller.node) { this.report(snapshot); return; }
        void this.enqueue(async () => {
          if (!current() || this.controller !== controller) return;
          await this.syncConstraints(true);
          if (!current() || this.controller !== controller) return;
          if (!controller.node) {
            controller.connect(this.source, this.gain);
            if (controller.node) this.source.disconnect(this.gain);
          }
          this.report(snapshot);
        }).catch(error => {
          debugError("audio", "voice-isolator-attach-failed", error, { modelId: mode, threads: snapshot.threads });
          console.warn("[voice-isolator] attach failed:", error);
          fallback({ phase: "fallback", reason: "load-failed", modelId: mode, threads: snapshot.threads });
        });
      });
      this.unwatch = subscribeVoiceprint(sample => this.applyVoiceprint(sample?.pcm16 ?? null));
    });
  }

  resetEnrollment(): void { this.applyVoiceprint(null); }
  applyVoiceprint(pcm16: Int16Array | null): void { this.controller?.applyVoiceprint(pcm16); }

  async captureRawSample(options: RecordingOptions = {}): Promise<Voiceprint> {
    this.recording?.abort();
    const request = this.recording = new AbortController();
    const signal = request.signal;
    const caller = options.signal;
    const abort = () => request.abort(caller?.reason);
    if (caller?.aborted) abort();
    else caller?.addEventListener("abort", abort, { once: true });
    const previous = this.appliedMode;
    try {
      await this.enqueue(async () => {
        signal.throwIfAborted();
        await this.syncConstraints();
      });
      return await recordVoiceprintFromStream(this.captured, this.context, { ...options, signal });
    } finally {
      caller?.removeEventListener("abort", abort);
      if (this.recording === request) {
        this.recording = undefined;
        await this.enqueue(() => this.syncConstraints(false, previous)).catch(() => {});
      }
    }
  }

  volume(value: number): void { this.gain.gain.setTargetAtTime(value, this.context.currentTime, .01); }
  level(): number {
    if (this.closed) return 0;
    this.analyser.getFloatTimeDomainData(this.samples);
    return Math.sqrt(this.samples.reduce((sum, value) => sum + value * value, 0) / this.samples.length);
  }
  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.recording?.abort();
    this.unwatch?.();
    this.controller?.dispose();
    this.listeners.clear();
    this.captured.getTracks().forEach(track => { track.onended = null; track.stop(); });
    this.stream.getTracks().forEach(track => track.stop());
    void this.context.close().catch(() => {});
  }
}
