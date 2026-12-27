/* Boot script, loaded as a classic script by index.html in the same order these blocks
   used to sit inline. They are separate files now because the window carries a strict
   Content-Security-Policy that allows no inline script at all. */
(async () => {
  /* Storage is namespaced under unstrata.* now. Nothing in this release writes a bare `legacy.`
     name and no reader of one survives, so there is no rename table: the wipe keeps the
     namespace and drops everything else as stale state from a frame that no longer exists.
     A choice stored by an older build is dropped, not carried: the host's answer is the only
     source. The view choices - zoom, log follow, clock format, pins, Recent, memories, the cue
     switches and the volume - live on the host in data\ui_prefs.json, so none of them stays in
     browser storage. */
  const DEAD = [
    'unstrata.fontUI.v1', 'unstrata.fontChat.v1', 'unstrata.fontCode.v1', 'unstrata.uiZoom.v1',
    'unstrata.logsFollow.v1', 'unstrata.timeFormat.v1', 'unstrata.pinned.v1', 'unstrata.showRecent.v1',
    'unstrata.memories.enabled.v1', 'unstrata.sound.v1', 'unstrata.soundProfile.v1', 'unstrata.soundVolume.v1',
    'unstrata.bypass.v1', 'unstrata.perfTier.v1', 'unstrata.websearch.v1', 'unstrata.strictEnglish.v1',
    'unstrata.contentSafety.v1', 'unstrata.sessions.v1', 'unstrata.transcript.v1', 'unstrata.session.id',
    'unstrata.tools.shell.v1', 'unstrata.tools.web.v1', 'unstrata.tools.docs.v1', 'unstrata.tasks.v1',
    'unstrata.telemetry.v1', 'unstrata.telemetry.footprint', 'unstrata.drawerWidth.v1', 'unstrata.sidebar.v1',
    'unstrata.sidebar.rail.v1', 'unstrata.prefs.v2', 'unstrata.shortcuts.v1', 'unstrata.diffOpen.v1',
    'unstrata.versions.v1', 'unstrata.inspector.v1', 'unstrata.themeMode.v1',
    'unstrata.bg', 'unstrata.palette.v1',
    /* Night Stage C: `unstrata.theme.v1` is NOT stale - ./boot/first-paint.js and ./theme.js read it
       for the zero-flash canvas, and a retired palette id stored under it migrates on that read.
       Wiping it here dropped the person's palette before the first frame ever saw it. */
  ];
  for (const dead of DEAD) {
    try { localStorage.removeItem(dead); } catch { /* storage is off */ }
  }
  const KEEP = /^unstrata\./;
  try {
    const drop = [];
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (key && !KEEP.test(key)) drop.push(key);
    }
    for (const key of drop) localStorage.removeItem(key);
  } catch { /* storage is off */ }
  try { sessionStorage.clear(); } catch { /* storage is off */ }
  try {
    if (navigator.serviceWorker && navigator.serviceWorker.getRegistrations) {
      const regs = await navigator.serviceWorker.getRegistrations();
      for (const reg of regs || []) { await reg.unregister(); }
    }
  } catch { /* no service workers */ }
  try {
    if (window.caches && caches.keys) {
      const keys = await caches.keys();
      for (const key of keys || []) { await caches.delete(key); }
    }
  } catch { /* no cache storage */ }
})();
