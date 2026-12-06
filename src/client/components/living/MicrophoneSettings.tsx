import { useEffect, useId, useRef, useState, useSyncExternalStore } from "react";
import { SwitchItem } from "./primitives";
import { Glyph } from "../../ui/icons";
import { useCopy } from "../../ui/copy";
import type { CaptureDevice } from "../../media/capture-devices";
import type { MicrophoneInput } from "../../media/microphone-input";
import { fetchVoiceIsolatorManifest } from "../../media/voice-isolator/manifest";
import { IDLE_DENOISER, isVoiceIsolatorModel, VOICE_ISOLATOR_MODELS, type MicrophoneProcessingMode, type VoiceIsolatorManifest } from "../../media/voice-isolator/types";
import { clearVoiceprint, loadVoiceprint, recordStandaloneVoiceprint, saveVoiceprint, SilentVoiceprintError, subscribeVoiceprint, voiceprintDurationMs } from "../../media/voice-isolator/voiceprint-store";
import { MicrophoneDeviceSelect } from "./MicrophoneDeviceSelect";
import { AudioVolumeControl } from "./AudioVolumeControl";

const idle = () => IDLE_DENOISER;
const unsubscribe = () => () => {};
const modelNames = { "scicom-c22-int8": "Scicom C22 INT8", "scicom-c10m-int8": "Scicom C10M INT8" };

interface ProcessingProps {
  processingMode: MicrophoneProcessingMode;
  onProcessingMode: (mode: MicrophoneProcessingMode) => void;
  microphoneInput?: MicrophoneInput | null;
  deviceId: string;
  disabled?: boolean;
  host: boolean;
  preview?: boolean;
  processingOnly?: boolean;
}

function MicrophoneProcessing({ processingMode: mode, onProcessingMode, microphoneInput, deviceId, disabled, host, preview, processingOnly }: ProcessingProps) {
  const { t, vis } = useCopy();
  const id = useId();
  const [manifest, setManifest] = useState<VoiceIsolatorManifest | null>(null);
  const selected = isVoiceIsolatorModel(mode);
  const [saved, setSaved] = useState(false);
  const [remaining, setRemaining] = useState<number>();
  const [issue, setIssue] = useState<"quiet" | "record-failed">();
  const recording = useRef<AbortController | null>(null);
  const live = useSyncExternalStore(microphoneInput?.subscribeDenoiser ?? unsubscribe, microphoneInput?.getDenoiserSnapshot ?? idle);
  const snapshot = preview && selected ? { phase: "locked-auto" as const, threads: 4, progress: undefined } : live;
  useEffect(() => {
    if (preview) return;
    let active = true;
    void fetchVoiceIsolatorManifest().then(value => { if (active) setManifest(value); });
    return () => { active = false; };
  }, [preview]);
  useEffect(() => {
    if (!selected || preview) return;
    let active = true;
    const unwatch = subscribeVoiceprint(voiceprint => setSaved(!!voiceprint));
    void loadVoiceprint().then(value => { if (active) setSaved(!!value); });
    return () => { active = false; unwatch(); };
  }, [selected, preview]);
  useEffect(() => () => { recording.current?.abort(); }, [deviceId, mode, microphoneInput]);

  async function record(): Promise<void> {
    const request = new AbortController();
    recording.current?.abort();
    recording.current = request;
    setIssue(undefined);
    setRemaining(3);
    const options = { signal: request.signal, onProgress: (progress: number) => {
      if (!request.signal.aborted) setRemaining(Math.ceil((1 - progress) * voiceprintDurationMs / 1000));
    } };
    try {
      const sample = await (microphoneInput ? microphoneInput.captureRawSample(options) : recordStandaloneVoiceprint({ ...options, deviceId }));
      request.signal.throwIfAborted();
      await saveVoiceprint(sample, request.signal);
    } catch (error) {
      if (!request.signal.aborted) setIssue(error instanceof SilentVoiceprintError ? "quiet" : "record-failed");
    } finally {
      if (recording.current === request) {
        recording.current = null;
        setRemaining(undefined);
      }
    }
  }

  if (!manifest && !selected && !preview) return processingOnly ? null : <div className="lr-row-group">
    {vis ? <Glyph name="microphone" size={18} /> : null}
    <SwitchItem checked={mode === "browser"} onChange={enabled => onProcessingMode(enabled ? "browser" : "off")} disabled={disabled}
      label={t("host.microphone.voiceProcessing")} note={t("host.microphone.voiceProcessingHint")}
      hint={host ? "hint-microphone-processing" : "hint-voice-microphone-processing"} />
  </div>;

  const statusKey = snapshot.phase === "fallback" && snapshot.reason
    ? `host.microphone.denoiser.fallback.${snapshot.reason}` as const
    : `host.microphone.denoiser.${snapshot.phase}` as const;
  const status = t(statusKey, { progress: String(snapshot.progress ?? 0) });
  const recordingNow = remaining !== undefined;
  return <div className="lr-capture-device lr-microphone-processing">
    <label htmlFor={id}>{vis ? <Glyph name="microphone" size={18} /> : t("host.microphone.denoiser.label")}</label>
    <div className="lr-capture-device-controls">
      <select id={id} value={mode} disabled={disabled || recordingNow} aria-label={t("host.microphone.denoiser.label")}
        onChange={event => onProcessingMode(event.target.value as MicrophoneProcessingMode)}>
        <option value="browser">{t("host.microphone.denoiser.browser")}</option>
        {VOICE_ISOLATOR_MODELS.map(model => <option key={model} value={model}
          disabled={!!manifest && model !== mode && !manifest.models.some(entry => entry.id === model)}>{modelNames[model]}</option>)}
        <option value="off">{t("host.microphone.denoiser.off")}</option>
      </select>
    </div>
    {selected && <>
      <div className="lr-microphone-denoiser-status">
        <small role="status" aria-label={status}>
          {vis ? <><Glyph name={snapshot.phase === "fallback" ? "alert" : snapshot.phase.startsWith("locked") ? "check" : "microphone"} size={14} />
            <span className="visually-hidden">{status}</span>{snapshot.phase === "downloading" && <span aria-hidden="true">{snapshot.progress ?? 0}%</span>}</> : status}
          {snapshot.threads !== undefined && <span>{vis ? `×${snapshot.threads}` : t("host.microphone.denoiser.threads", { count: String(snapshot.threads) })}</span>}
        </small>
        {snapshot.phase === "fallback" && <button type="button" className="lr-btn is-dense" aria-label={t("common.retry")}
          onClick={() => onProcessingMode(mode)}><Glyph name="refresh" size={14} />{!vis && t("common.retry")}</button>}
      </div>
      <div className="lr-microphone-denoiser-actions">
        {!recordingNow && !saved && snapshot.phase === "locked-auto" && <button type="button" className="lr-btn is-dense" disabled={disabled || preview}
          onClick={() => microphoneInput?.resetEnrollment()} aria-label={t("host.microphone.denoiser.reset")}>
          <Glyph name="refresh" size={14} />{!vis && t("host.microphone.denoiser.reset")}
        </button>}
        {recordingNow ? <>
          <small role="status">{vis ? `${remaining}s` : t("host.microphone.denoiser.recording", { seconds: String(remaining) })}</small>
          <button type="button" className="lr-btn is-dense" aria-label={t("common.cancel")} onClick={() => recording.current?.abort()}>
            <Glyph name="x" size={14} />{!vis && t("common.cancel")}
          </button>
        </> : <>
          {saved && <small role="status"><Glyph name="check" size={14} /><span className={vis ? "visually-hidden" : undefined}>{t("host.microphone.denoiser.saved")}</span></small>}
          <button type="button" className="lr-btn is-dense" disabled={disabled || preview}
            aria-label={t(saved ? "host.microphone.denoiser.rerecord" : "host.microphone.denoiser.record")} onClick={() => void record()}>
            <Glyph name="microphone" size={14} />{!vis && t(saved ? "host.microphone.denoiser.rerecord" : "host.microphone.denoiser.record")}
          </button>
          {saved && <button type="button" className="lr-btn is-dense" aria-label={t("host.microphone.denoiser.clear")}
            onClick={() => { setIssue(undefined); void clearVoiceprint().catch(() => {}); }}>
            <Glyph name="x" size={14} />{!vis && t("host.microphone.denoiser.clear")}
          </button>}
        </>}
      </div>
      {issue && <small role="alert"><Glyph name="alert" size={14} /><span className={vis ? "visually-hidden" : undefined}>{t(`host.microphone.denoiser.${issue}`)}</span></small>}
    </>}
  </div>;
}

export function MicrophoneSettings({ enabled, disabled, volume, onVolume, deviceId, onDevice, loadDevices,
  processingMode, onProcessingMode, microphoneInput, host, browser = true, preview, processingOnly }: {
  enabled: boolean; disabled?: boolean; host: boolean;
  browser?: boolean;
  volume: number; onVolume: (volume: number) => void;
  deviceId: string; onDevice: (id: string) => void; loadDevices: (signal: AbortSignal) => Promise<CaptureDevice[]>;
  processingMode?: MicrophoneProcessingMode; onProcessingMode?: ProcessingProps["onProcessingMode"];
  microphoneInput?: MicrophoneInput | null;
  preview?: boolean;
  processingOnly?: boolean;
}) {
  const { t } = useCopy();
  const processing = processingMode && onProcessingMode && <MicrophoneProcessing processingMode={processingMode} onProcessingMode={onProcessingMode}
    microphoneInput={microphoneInput} deviceId={deviceId} disabled={disabled} host={host} preview={preview} processingOnly={processingOnly} />;
  if (processingOnly) return processing;
  return <div className="lr-door-group lr-audio-settings" role="group" aria-label={t("host.microphone.settings")}>
    <MicrophoneDeviceSelect value={deviceId} load={loadDevices}
      onChange={onDevice} disabled={disabled} revision={enabled} browser={browser} />
    <AudioVolumeControl volume={volume} onVolume={onVolume} disabled={disabled}
      label="host.microphone.volume" icon="microphone"
      hint={host ? "hint-microphone-volume" : "hint-voice-microphone-volume"} />
    {processing}
  </div>;
}
