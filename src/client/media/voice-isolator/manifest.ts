import { z } from "zod";
import { VOICE_ISOLATOR_MODELS, type VoiceIsolatorManifest } from "./types";

const manifestUrl = "/model-assets/voice-isolator/manifest.json";
const directory = z.string().regex(/^\/model-assets\/(?:[\w.-]+\/)+$/).refine(path => !path.includes(".."));
const file = z.string().regex(/^[\w-][\w.-]*$/).refine(name => !name.includes(".."));
const manifestSchema = z.object({
  schemaVersion: z.literal(1),
  ort: z.object({ baseUrl: directory, script: file, version: z.string().min(1) }),
  models: z.array(z.object({
    id: z.enum(VOICE_ISOLATOR_MODELS), revision: z.string().min(1), baseUrl: directory,
    config: file, step: file, enroll: file, totalBytes: z.number().int().positive(),
  })).min(1).refine(models => new Set(models.map(model => model.id)).size === models.length),
});

let cached: { value: VoiceIsolatorManifest; expiresAt: number } | undefined;
let pending: Promise<VoiceIsolatorManifest | null> | undefined;

export function fetchVoiceIsolatorManifest(): Promise<VoiceIsolatorManifest | null> {
  if (cached && Date.now() < cached.expiresAt) return Promise.resolve(cached.value);
  return pending ??= Promise.resolve().then(async () => {
    const response = await fetch(manifestUrl, { cache: "no-store", redirect: "error" });
    if (!response.ok) return null;
    const result = manifestSchema.safeParse(await response.json());
    if (!result.success) return null;
    cached = { value: result.data, expiresAt: Date.now() + 30_000 };
    return result.data;
  }).catch(() => null).finally(() => { pending = undefined; });
}
