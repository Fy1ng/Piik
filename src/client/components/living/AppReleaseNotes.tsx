import { useMemo } from "react";
import type { ReleaseUpdateNotice } from "../../lib/release-update";
import { renderReleaseNotes } from "../../lib/release-notes";
import { ChannelSettingsDialog } from "../../channel/components/ChannelSettingsDialog";
import { useCopy } from "../../ui/copy";

export default function AppReleaseNotes({ update, onClose }: { update: ReleaseUpdateNotice; onClose(): void }) {
  const { t } = useCopy();
  const html = useMemo(() => renderReleaseNotes(update.body ?? ""), [update.body]);
  return <ChannelSettingsDialog title={t("client.update.notes")} caption={`Piik ${update.version}`}
    dismissOnBackdrop onClose={onClose}>
    <div className="c3-settings-panels">
      {html ? <article className="lr-release-notes" dangerouslySetInnerHTML={{ __html: html }} />
        : <p>{t("client.update.notesEmpty")}</p>}
      <p className="lr-release-original"><a href={update.releaseURL} target="_blank" rel="noopener noreferrer">
        {t("client.update.releasePage")}<span aria-hidden="true"> ↗</span>
      </a></p>
    </div>
  </ChannelSettingsDialog>;
}
