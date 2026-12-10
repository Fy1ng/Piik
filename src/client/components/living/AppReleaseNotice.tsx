import { Suspense, lazy, useId, useState } from "react";
import type { ReleaseUpdateNotice } from "../../lib/release-update";
import { chineseOrEnglish } from "../../locales";
import { useCopy, type CopyKey } from "../../ui/copy";
import { Glyph } from "../../ui/icons";
import { Tooltip } from "./Tooltip";
import { Btn } from "./primitives";

const AppReleaseNotes = lazy(() => import("./AppReleaseNotes"));

const labels: Record<ReleaseUpdateNotice["kind"], CopyKey> = {
  "update-available": "client.update.available",
  "major-update": "client.update.major",
  "different-build": "client.update.differentBuild",
  "official-release": "client.update.official",
};

export function AppReleaseNotice({ update }: { update: ReleaseUpdateNotice }) {
  const { lang, t } = useCopy();
  const warningId = useId();
  const [viewedRelease, setViewedRelease] = useState<ReleaseUpdateNotice | null>(null);
  const major = update.kind === "major-update";
  const headline = update.headline?.[chineseOrEnglish(lang) === "zh" ? "zh-CN" : "en"];
  const label = `${t(labels[update.kind])} ${update.version}`;
  const caption = major || update.kind === "update-available" ? t("client.update.download", { version: update.version }) : label;
  return <><div className="lr-client-release">
    {major && <button id={warningId} className="lr-client-release-warning" type="button"
      onClick={() => setViewedRelease(update)} aria-haspopup="dialog" aria-label={t("client.update.majorHint")}>
      {t("client.update.majorHint")}
    </button>}
    {headline && <div className="lr-client-release-headline">
      <strong>{headline.title}</strong>
      {headline.description && <p>{headline.description}</p>}
    </div>}
    <div className="lr-client-release-actions">
      <Btn icon="book" title="client.update.notes" cap="client.update.notes" size="compact" quiet
        onClick={() => setViewedRelease(update)} />
      <Tooltip kind="update-available" text={major ? t("client.update.majorHint") : label}>
        <a className="lr-btn lr-client-update" href={update.url} target="_blank" rel="noopener noreferrer"
          aria-label={label} aria-describedby={major ? warningId : undefined}>
          <Glyph name={major ? "alert" : "arrowUp"} size={17} />
          <span>{caption}</span>
        </a>
      </Tooltip>
    </div>
    <a className="lr-client-release-mirror" href="https://atomgit.com/TNTcraftHIM/Piik/releases"
      target="_blank" rel="noopener noreferrer" aria-label={t("client.update.downloads")}>
      {t("client.update.downloads")}
      <span aria-hidden="true"> ↗</span>
    </a>
  </div>
    {viewedRelease && <Suspense fallback={null}><AppReleaseNotes update={viewedRelease} onClose={() => setViewedRelease(null)} /></Suspense>}
  </>;
}
