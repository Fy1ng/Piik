export const VOICE_ISOLATOR_MODELS = ["scicom-c22-int8", "scicom-c10m-int8"] as const;
export type VoiceIsolatorModelId = typeof VOICE_ISOLATOR_MODELS[number];
export type MicrophoneProcessingMode = "browser" | "off" | VoiceIsolatorModelId;

export interface VoiceIsolatorSnapshot {
  phase: "idle" | "downloading" | "initializing" | "enrolling" | "locked-auto" | "locked-manual" | "fallback";
  progress?: number;
  threads?: number;
  modelId?: VoiceIsolatorModelId;
  reason?: "manifest-unavailable" | "load-failed" | "runtime-overload" | "unsupported";
}

export const IDLE_DENOISER: VoiceIsolatorSnapshot = { phase: "idle" };

export function isVoiceIsolatorModel(mode: unknown): mode is VoiceIsolatorModelId {
  return mode === "scicom-c22-int8" || mode === "scicom-c10m-int8";
}

export interface VoiceIsolatorModelAsset {
  id: VoiceIsolatorModelId;
  revision: string;
  baseUrl: string;
  config: string;
  step: string;
  enroll: string;
  totalBytes: number;
}

export interface VoiceIsolatorManifest {
  schemaVersion: 1;
  ort: { baseUrl: string; script: string; version: string };
  models: VoiceIsolatorModelAsset[];
}

export type AudioChunk = { index: number; samples: Float32Array<ArrayBuffer> };
