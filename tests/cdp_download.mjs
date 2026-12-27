/* Shared CDP download-isolation helper - zero dependencies, Node 20+.
   Every CDP launcher that could drive an export door calls setDownloadBehavior(cdp, dir) right after
   connecting. WebView2 then redirects EVERY download into the run's isolated %TEMP% folder instead of
   the person's real Downloads folder, so an export test can never drop a file on the user's desktop
   disk. The folder is created here and deleted with the rest of the run's WORK dir. */
import fs from 'node:fs';

/* Point this CDP session's downloads at `downloadPath` (created if absent). Resolves true when the
   behavior is set; a host that refuses the door answers false and the caller keeps its default. */
export async function setDownloadBehavior(cdp, downloadPath) {
  try {
    fs.mkdirSync(downloadPath, { recursive: true });
    await cdp.send('Browser.setDownloadBehavior', {
      behavior: 'allow',
      downloadPath,
      eventsEnabled: true,
    });
    return true;
  } catch {
    return false;
  }
}