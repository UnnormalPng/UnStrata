/* chat-attachments.js - Stage 3A: the composer attachments - the slash list, the file picker, drag-drop, paste and the image parts. Split out of chat-render.js without behavior changes. */

import { anchor, flashComposerNote, frameIcon, mount, spriteIcon, unanchor } from './dom.js';
import { api } from './api-client.js';
import { arr, attachStrip, engineVision, num, obj, setAttachStrip, str } from './state.js';
import { attachedImages, attachedPaths, attachFile, attachPathLine, badgeFor, clearHotContext, dragFresh, NO_VISION_NOTE, pasteFileHandoff, pendingUploads, removeAttached, unblockAttachments } from './chat-render.js';

const SLASH = [
    {
      cmd: '/clear', icon: 'refresh', label: 'Clear context',
      hint: 'drops hot context, keeps the session file',
      run: () => clearHotContext()
    },
    { cmd: '/models', icon: 'models', label: 'Models', hint: 'the Models screen',
      run: () => { window.location.hash = '#/models'; } },
    { cmd: '/monitor', icon: 'gauge', label: 'Monitor', hint: 'hardware dashboard',
      run: () => { window.location.hash = '#/monitor'; } },
    { cmd: '/settings', icon: 'sliders', label: 'Settings', hint: 'the app settings dialog',
      run: () => { window.location.hash = '#/settings'; } },
  ];

  /* Stage 4: user-defined slash commands. Every enabled modular tool - the folder manifests under
     the release and the flat ones under the person's data folder - is a /command of its own: the
     tool id becomes the command word, the run door carries the call with empty arguments, and the
     answer lands as a composer note. The list is the host's own scan, refreshed on every menu open;
     there is no second registry here and no command the host cannot answer. */
  const TOOL_SLASH = [];

  async function refreshToolSlash() {
    const answer = obj(await api.get('/api/tools/modular').catch(() => null));
    if (answer.ok !== true || !Array.isArray(answer.tools)) return;
    TOOL_SLASH.length = 0;
    const taken = new Set(SLASH.map((entry) => entry.cmd));
    for (const tool of answer.tools) {
      const row = obj(tool);
      const id = str(row.id);
      if (!id || row.enabled === false) continue;
      const cmd = `/${id}`;
      if (taken.has(cmd)) continue;
      taken.add(cmd);
      TOOL_SLASH.push({
        cmd,
        icon: 'tool',
        label: str(row.name) || id,
        hint: `${str(row.runtime_badge) || 'tool'} - runs with empty arguments`,
        run: () => runToolCommand(id, str(row.name) || id, row.chat_granted === true),
      });
    }
    document.dispatchEvent(new CustomEvent('unstrata-tool-slash'));
  }

  async function runToolCommand(id, name, chatGranted) {
    const body = { id, args: {} };
    if (chatGranted) body.approval = true;
    const answer = obj(await api.post('/api/tools/modular/run', body).catch(() => null));
    if (answer.ok === true) {
      const out = str(answer.stdout).trim();
      const head = out ? out.slice(0, 160) : 'no output';
      flashComposerNote(`${name}: ${head}${out.length > 160 ? '...' : ''}`);
      return;
    }
    flashComposerNote(str(answer.error) || str(answer.note) || `${name} did not run.`);
  }

  /* The list is read once at boot too, so the first `/` of the session already answers with the
     tools on disk - the menu-open refresh keeps it honest afterwards. A silent host changes
     nothing: the built-ins stay, and the next open reads again. */
  void refreshToolSlash();

  const attachedFiles = [];   // this layer's own list: { name, block }
  /* Names and paths only: privacy assessment must not copy image bytes or file contents. */
  export function attachedContextSnapshot() {
    return {
      attachments: [
        ...attachedFiles.map((file) => ({ kind: 'file', name: file.name, path: file.path || '', size: file.size || 0 })),
        ...attachedPaths.map((file) => ({ kind: 'path', name: file.name, path: file.path || '', size: file.size || 0 })),
        ...pendingUploads.map((file) => ({ kind: 'upload', name: file?.name || file?.path || '', path: file?.path || '', size: file?.size || 0 })),
      ],
      images: attachedImages.map((image) => ({ kind: 'image', name: image.name, size: image.size || 0 })),
    };
  }

  /* The parts a turn carries to the engine. OpenAI-shaped image parts are what the vision bridge
     reads, and the host embeds them through the encoder before the engine sees the prompt. */
  function imageParts() {
    return attachedImages.map((img) => ({ type: 'image_url', image_url: { url: img.dataUrl } }));
  }

  /* The pictures are spent with the draft: a chip that survived the turn would attach the same
     picture to every later message, which is a different ask than the one the operator made. */
  function clearImages() {
    if (!attachedImages.length) return;
    attachedImages.length = 0;
    paintAttachments();
  }

  /* The screen door. The host owns the capture - `POST /api/vision/inspect` crops the desktop and
     answers a PNG - so this layer never grabs pixels itself and never keeps a screenshot library. A
     rectangle is optional: absent means the whole screen, and the host names what it took. The
     picture lands in the same list a file lands in, so it rides the live turn and nothing else. */
  async function captureScreen(rect) {
    if (!engineVision) {
      flashComposerNote(NO_VISION_NOTE);
      return false;
    }
    const answer = obj(await api.post('/api/vision/inspect', rect ? { rect } : {}));
    if (answer.ok !== true) {
      flashComposerNote(str(answer.error) || 'The host could not capture the screen; nothing was attached.');
      return false;
    }
    const encoded = str(answer.pngBase64);
    if (!encoded) {
      flashComposerNote('The host answered no picture; nothing was attached.');
      return false;
    }
    const name = `screen ${num(answer.width, 0)}\u00d7${num(answer.height, 0)}`;
    attachedImages.push({ name, dataUrl: `data:image/png;base64,${encoded}`, size: num(answer.pngBytes, 0) });
    paintAttachments();
    return true;
  }

  let filePicker = null;

  function openFilePicker() {
    if (!filePicker) {
      filePicker = document.createElement('input');
      filePicker.type = 'file';
      filePicker.multiple = true;
      filePicker.className = 'unstrata-file-picker';
      filePicker.tabIndex = -1;
      filePicker.setAttribute('aria-hidden', 'true');
      mount(filePicker);
      filePicker.addEventListener('change', async () => {
        const files = Array.from(filePicker.files || []);
        filePicker.value = '';
        for (const f of files) await attachFile(f);
      });
      // The picker has to exist in the DOM for `click()` to open the OS dialog; CSS keeps it hidden.
      anchor(filePicker, () => document.querySelector('.composerwrap')
        || document.querySelector('.composer')
        || document.querySelector('.chatcol'));
    }
    filePicker.click();
  }

  /* The send path waits for these before it builds the turn: a path whose file the host has not written
     yet would be an attachment to nothing. */
  function uploadsFinished() {
    const jobs = pendingUploads.splice(0, pendingUploads.length);
    return Promise.all(jobs.map((job) => job)).then(() => true);
  }

  function attachDropWatch() {
    const hasFiles = (event) => !!event.dataTransfer
      && Array.from(event.dataTransfer.types || []).includes('Files');
    document.addEventListener('dragover', (event) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      document.documentElement.dataset.unstrataDrop = 'hover';
    }, true);
    document.addEventListener('dragleave', (event) => {
      // A move between elements inside the window is not a leave; only a null relatedTarget is.
      if (event.relatedTarget) return;
      document.documentElement.dataset.unstrataDrop = 'idle';
    }, true);
    document.addEventListener('drop', async (event) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      event.stopPropagation();
      document.documentElement.dataset.unstrataDrop = 'idle';
      const files = Array.from(event.dataTransfer.files || []);
      for (const f of files) await attachFile(f);
    }, true);
  }

  function tauriDragWatch() {
    /* The payload Tauri hands over is the paths array itself on some builds and wrapped in one object
       on others, so both shapes are read; a shape that carries nothing is simply ignored. */
    const paths = (event) => {
      const payload = obj(event.payload || event);
      const listed = arr(payload.paths);
      if (listed.length) return listed.map((entry) => str(entry));
      const single = str(payload.path);
      return single ? [single] : [];
    };
    window.addEventListener('tauri://drag-enter', () => {
      document.documentElement.dataset.unstrataDrop = 'hover';
    });
    window.addEventListener('tauri://drag-leave', () => {
      document.documentElement.dataset.unstrataDrop = 'idle';
    });
    window.addEventListener('tauri://drag-drop', (event) => {
      document.documentElement.dataset.unstrataDrop = 'idle';
      for (const pathText of paths(event)) {
        if (!dragFresh(pathText)) continue;
        attachPathLine(pathText, '');
      }
    });
  }

  function pasteIntercept() {
    /* Only an item that really is a file is taken: text pastes keep typing exactly as they were, so the
       intercept cannot swallow a prompt. */
    document.addEventListener('keydown', async (event) => {
      if (!(event.ctrlKey || event.metaKey)) return;
      if (String(event.key || '').toLowerCase() !== 'v') return;
      const clipboard = navigator.clipboard;
      if (!clipboard || !clipboard.read) return;
      let read;
      try { read = await clipboard.read(); } catch (unused) { return; }
      const items = arr(read && read.items);
      for (const item of items) {
        if (String(item.kind || '') !== 'file') continue;
        const file = item.getAsFile();
        if (!file) continue;
        pendingUploads.push(pasteFileHandoff(file));
      }
    }, true);
  }

  function paintAttachments() {
    const ta = document.querySelector('.st-composer textarea') || document.querySelector('textarea');
    if (!ta) { if (attachStrip) unanchor(attachStrip); return; }
    if (!attachStrip) {
      setAttachStrip( document.createElement('div'));
      attachStrip.className = 'unstrata-attachments';
      attachStrip.setAttribute('aria-label', 'Attached material');
      mount(attachStrip);
    }
    unblockAttachments();
    const frameNames = [...String(ta.value || '').matchAll(/^Attached (.+)$/gm)].map((m) => m[1].trim()).filter((n) => n);
    const ours = attachedFiles.map((f) => f.name);
    const pics = attachedImages.map((f) => f.name);
    const stagedNames = attachedPaths.map((f) => f.path);
    /* A card's picture is a canvas data URI this window drew, never a file:/// address: the webview
       cannot open one and an address that looks like it would invite the model to invent a thumbnail. */
    const thumbs = new Map(attachedPaths.map((f) => [f.path, String(f.thumb || '')]));
    for (const img of attachedImages) if (!thumbs.has(img.name)) thumbs.set(img.name, img.dataUrl);
    const sizes = new Map(attachedImages.map((f) => [f.name, num(f.size, 0)]));
    for (const entry of attachedPaths) if (num(entry.size, 0) > 0) sizes.set(entry.path, num(entry.size, 0));
    /* The card reads the file's own leaf: a staged path is long and its tail is what identifies the
       attachment, so the full path stays in the tooltip and in the Copy Path button. */
    const baseName = (text) => {
      let leaf = '';
      for (const part of String(text).split(/[\\/]/)) if (part) leaf = part;
      return leaf || String(text);
    };
    const names = [...frameNames, ...stagedNames.filter((n) => !frameNames.includes(n)), ...ours.filter((n) => !frameNames.includes(n)), ...pics.filter((n) => !frameNames.includes(n) && !ours.includes(n))];
    attachStrip.textContent = '';
    for (const name of names.slice(0, 12)) {
      const chip = document.createElement('span');
      chip.className = 'unstrata-attach-chip';
      // A picture chip says so, carries its own byte count and carries the picture glyph, so the
      // operator sees what is about to go out instead of trusting a name. A capture of a few dozen
      // bytes must not read as "0 KB", so a size under a kilobyte is named in bytes.
      chip.dataset.kind = pics.includes(name) ? 'image' : (stagedNames.includes(name) ? 'path' : 'text');
      if (pics.includes(name)) {
        const bytes = num(sizes.get(name), 0);
        chip.title = `${name} - ${bytes < 1024 ? `${bytes} B` : `${Math.round(bytes / 1024)} KB`}, embedded by the engine's vision encoder`;
        chip.appendChild(spriteIcon('i-image', 13));
      } else {
        chip.appendChild(frameIcon('file', 13));
      }
      const badge = document.createElement('span');
      badge.className = 'unstrata-attach-chip__badge';
      badge.textContent = badgeFor(name, pics.includes(name));
      chip.appendChild(badge);
      const thumb = String(thumbs.get(name) || '');
      if (thumb.startsWith('data:image')) {
        const picture = document.createElement('img');
        picture.className = 'unstrata-attach-chip__thumb';
        picture.src = thumb;
        picture.alt = name;
        chip.appendChild(picture);
      }
      const label = document.createElement('span');
      label.textContent = baseName(name);
      chip.appendChild(label);
      /* The pill carries the size the host reported for this file, so the card says what will spend
         window on the wire without pretending to know a size nobody measured. */
      const heldBytes = num(sizes.get(name), 0);
      if (heldBytes > 0) {
        const shownSize = heldBytes < 1024 ? `${heldBytes} B` : `${Math.round(heldBytes / 1024)} KB`;
        const meta = document.createElement('span');
        meta.className = 'unstrata-attach-chip__meta';
        meta.textContent = `${shownSize} - ${badgeFor(name, pics.includes(name))}`;
        chip.appendChild(meta);
      }
      /* A card this window can take back offers Remove; a typed-in name that came from the draft itself
         has nothing here to drop, so its chip carries no button. */
      if (ours.includes(name) || stagedNames.includes(name)) {
        const remove = document.createElement('button');
        remove.className = 'unstrata-attach-chip__remove';
        remove.type = 'button';
        remove.setAttribute('aria-label', `Remove ${name} from the draft`);
        remove.title = `Remove ${name} from the draft`;
        remove.textContent = '\u2715';
        remove.addEventListener('click', (event) => {
          event.preventDefault();
          event.stopPropagation();
          removeAttached(name);
        });
        chip.appendChild(remove);
      }
      if (stagedNames.includes(name)) {
        /* The path is the fact an operator needs most often: a shell, an editor or Explorer opens the
           file from it, so Copy Path puts exactly that on the clipboard. */
        const copy = document.createElement('button');
        copy.className = 'unstrata-attach-chip__copy';
        copy.type = 'button';
        copy.setAttribute('aria-label', `Copy the path of ${name}`);
        copy.title = `Copy the path of ${name}`;
        copy.textContent = '\u29c8';
        copy.addEventListener('click', (event) => {
          event.preventDefault();
          event.stopPropagation();
          if (navigator.clipboard && navigator.clipboard.writeText) void navigator.clipboard.writeText(name);
        });
        chip.appendChild(copy);
      }
      attachStrip.appendChild(chip);
    }
    attachStrip.dataset.empty = names.length ? 'false' : 'true';
    /* The chips ride the card's own attachments row: the strip is a direct child of `.st-composer` and
       the grid names its track (./components.css, the two-row contract). Anchoring it to the wrapper put
       it above the card, so a picture arrived OUTSIDE the plate it belongs to and the card's top edge sat
       over nothing. A strip with no chip is hidden by `:empty`, so the row costs no gap until a file comes. */
    anchor(attachStrip, () => document.querySelector('.st-composer')
      || document.querySelector('.composerwrap')
      || document.querySelector('.composer')
      || document.querySelector('.chatcol'), 'prepend');
  }

export { SLASH, TOOL_SLASH, attachDropWatch, attachedFiles, captureScreen, clearImages, filePicker, imageParts, openFilePicker, paintAttachments, pasteIntercept, refreshToolSlash, tauriDragWatch, uploadsFinished };
