import { anchor, anchored, hideAnchored, mount, scheduleRefresh, showSoft } from './dom.js';
import { formatStamp } from './monitor.js';
import { str } from './state.js';
import { uiPref, writeUiPref } from './prefs.js';
const TIME_FORMATS = [
    { id: 'time_day_month_sec', label: '14:25:08 - 11 Nov', hint: 'clock with seconds, plus the day' },
    { id: 'full_iso', label: '2026-11-11 14:25:08', hint: 'date and clock, no relative words' },
    { id: 'time_sec', label: '14:25:08', hint: 'clock only' },
  ];
/* The clock format is a view choice the host stores in `data\ui_prefs.json`, not a browser key: a
   second profile reads the same format, and there is no local copy to reconcile against the host. */
const clockFormat = (raw) => (TIME_FORMATS.some((f) => f.id === raw) ? raw : 'time_day_month_sec');
export let timeFormat = clockFormat(uiPref('timeFormat', 'time_day_month_sec'));
/* The host's answer lands after this module has been evaluated, so the clock format is re-read once
   when it arrives. Until then the default paints; browser storage holds no copy of the choice. */
export function adoptTimeFormat() { timeFormat = clockFormat(uiPref('timeFormat', 'time_day_month_sec')); }
const settingsLive = () => document.documentElement.dataset.unstrataSettings === '1'
    || /^#\/settings/i.test(window.location.hash || '');
function settingsTabName(hint) {
    if (hint) {
      const named = str(hint.textContent).trim().toLowerCase();
      if (named) return named;
    }
    const tab = document.querySelector('.settings-dialog [role="tab"][aria-selected="true"]')
      || document.querySelector('.settings-nav button[aria-selected="true"], .settings-tab[aria-selected="true"]');
    if (tab) return str(tab.textContent).trim().toLowerCase();
    /* A selection made without a click (keyboard move, a dialog opened by hash) leaves no readable tab:
       the pane that is actually displayed carries the name, because the frame ids it
       `settings-panel-<name>`. An empty result means nothing is selected, so the mirror is cleared
       rather than left at a stale value from the previous visit. */
    const pane = document.querySelector('.settings-dialog [role="tabpanel"]:not([hidden])');
    if (pane) return String(pane.id || '').replace(/^settings-panel-/, '').trim().toLowerCase();
    return '';
  }
  /* The one card this layer still owns: the clock format select. The language switches live in the
     native panes (Settings > Appearance, ./src/native.js) and in the run column, so no island card
     for them exists here anymore. */
  const APPEARANCE_CARDS = ['unstrata-timeformat'];
function sweepAppearanceCards(show) {
    for (const cls of APPEARANCE_CARDS) {
      for (const card of document.querySelectorAll('.' + cls)) {
        if (show) {
          showSoft(card);
        } else {
          anchored.delete(card);
          card.style.display = 'none';
          card.hidden = true;
        }
      }
    }
  }
export function paintSettingsTab(hint) {
    try {
      const name = settingsTabName(hint);
      if (name) document.documentElement.dataset.activeTab = name;
      else delete document.documentElement.dataset.activeTab;
      /* Models, Tools, Storage, Engine and About pin every Appearance card off; Appearance lifts the
         pin, and the anchor pass below re-mounts the cards into the body that is now displayed. */
      sweepAppearanceCards(!name || /appearance/.test(name));
      /* The frame keeps its own Overview/Models tablist outside the dialog, inside the usage card.
         It is hidden by style, yet it still carries aria-selected="true", so the tree reported two
         selected tabs at once. Marking the hidden panel aria-hidden is an attribute write; no node is
         moved, hidden by script or removed, so the frame keeps its tree. */
      for (const panel of document.querySelectorAll('.usage-home, .usage-card__toolbar')) {
        panel.setAttribute('aria-hidden', 'true');
      }
      /* The pane the cards belong to changes with the tab, so the anchor registry is re-run: a block
         mounted while the dialog was still rendering is moved into the body that is now displayed. */
      scheduleRefresh();
    } catch (e) {
      console.warn('UnStrata: reading the settings tab failed', e);
    }
  }
function mirrorSettingsTab(tab) {
    if (typeof queueMicrotask === 'function') queueMicrotask(() => paintSettingsTab(tab));
    else paintSettingsTab(tab);
    if (typeof requestAnimationFrame === 'function') requestAnimationFrame(() => paintSettingsTab());
  }
  /* A tab click changes attributes (aria-selected, hidden), not the node list, so the MutationObserver
     does not always fire. The dialog's own tablist is listened to directly. */
  document.addEventListener('click', (event) => {
    try {
      const target = event.target;
      if (!target || typeof target.closest !== 'function') return;
      const tab = target.closest('[role="tab"]');
      if (!tab || !tab.closest('.settings-dialog')) return;
      mirrorSettingsTab(tab);
    } catch (e) {
      console.warn('UnStrata: the settings tab click handler failed', e);
    }
  }, true);

  /* The same mirror for keyboard activation of a tab (arrow keys and Enter move the selection without a
     click). Only the attribute on <html> is written; the frame keeps its own focus handling. */
  document.addEventListener('keydown', (event) => {
    try {
      const target = event.target;
      if (!target || typeof target.closest !== 'function') return;
      const tab = target.closest('[role="tab"]');
      if (!tab || !tab.closest('.settings-dialog')) return;
      mirrorSettingsTab(tab);
    } catch (e) {
      console.warn('UnStrata: the settings tab key handler failed', e);
    }
  }, true);
  const reuseCard = (className) => document.querySelector('.' + className);
function settingsBody() {
    const pick = (selector) => {
      for (const el of document.querySelectorAll(selector)) {
        if (!el || el.hidden) continue;
        const pane = el.closest('[role="tabpanel"]');
        if (pane && pane.hidden) continue;
        const r = el.getBoundingClientRect();
        if (r.width > 0 && r.height > 0) return el;
      }
      return null;
    };
    /* The pane holds every tab panel, so it is only a fallback: the displayed body inside the active
       panel is the container the cards belong to. */
    return pick('.settings-body') || pick('.settings-pane');
  }
function appearanceTabActive() {
    const name = settingsTabName();
    if (!name) return true;
    return /appearance/.test(name);
  }
function mountAppearanceCard(card) {
    if (!card) return;
    if (!appearanceTabActive()) { hideAnchored(card); return; }
    const body = settingsBody();
    if (!body) { hideAnchored(card); return; }
    showSoft(card);
    anchor(card, settingsBody);
  }
  /* Values on a reused card follow the current state; the node itself is not rebuilt. */
  const refreshSelect = (card, label, value) => {
    const select = card.querySelector(`select[aria-label="${label}"]`);
    if (select && value) select.value = value;
  };
  let timeField = null;
export function placeTimeField() {
    // Appearance owns it, every other pane must not carry it.
    if (!settingsLive() || !appearanceTabActive() || !settingsBody()) {
      if (timeField) hideAnchored(timeField);
      return;
    }
    if (!timeField) timeField = reuseCard('unstrata-timeformat');
    if (!timeField) {
      const card = document.createElement('div');
      card.className = 'st-card settings-section unstrata-timeformat';
      card.dataset.unstrataIgnore = 'true';
      const head = document.createElement('div');
      head.className = 'unstrata-timeformat__head';
      head.textContent = 'Date and Time Format';
      const row = document.createElement('div');
      row.className = 'unstrata-timeformat__row';
      const select = document.createElement('select');
      select.className = 'st-input unstrata-timeformat__select';
      select.setAttribute('aria-label', 'Time format');
      for (const f of TIME_FORMATS) {
        const opt = document.createElement('option');
        opt.value = f.id;
        opt.textContent = f.label;
        opt.title = f.hint;
        if (f.id === timeFormat) opt.selected = true;
        select.appendChild(opt);
      }
      const sample = document.createElement('span');
      sample.className = 'unstrata-timeformat__sample';
      const update = () => { sample.textContent = formatStamp(Date.now()); };
      select.addEventListener('change', () => {
        timeFormat = clockFormat(select.value);
        /* The choice rides the host's door; the sample and the rows repaint from the value just picked,
           so the paint never waits on the write. */
        void writeUiPref('timeFormat', timeFormat);
        update();
        // The transcript's clocks belong to ./src/native.js; this event is the only way a format switch
        // reaches the rows already on screen.
        document.dispatchEvent(new CustomEvent('unstrata-timeformat'));
        document.dispatchEvent(new CustomEvent('unstrata-rail'));
      });
      row.append(select, sample);
      card.append(head, row);
      mount(card);
      timeField = card;
      update();
    }
    mountAppearanceCard(timeField);
    refreshSelect(timeField, 'Time format', timeFormat);
    const sample = timeField.querySelector('.unstrata-timeformat__sample');
    if (sample) sample.textContent = formatStamp(Date.now());
  }

