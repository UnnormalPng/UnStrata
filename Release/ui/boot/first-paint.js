/* Zero-flash boot script (CSP script-src 'self'). Aligned with styles.css. */
const CANVAS = {
  'oled-black': { bg: '#09090b', family: 'dark' },
  'pure-white': { bg: '#ffffff', family: 'light' },
};
const RETIRED = {
  'graphite': 'dark', 'warm-paper': 'light', 'emerald': 'dark',
  'amber': 'dark', 'nordic-ice': 'dark',
};
let raw = '';
try { raw = localStorage.getItem('unstrata.theme') || ''; } catch {}
let pal = raw === 'light' ? 'pure-white' : (raw === 'dark' ? 'oled-black' : '');
if (!pal) {
  let leg = '';
  try { leg = localStorage.getItem('unstrata.theme.v1') || ''; } catch {}
  if (CANVAS[leg]) pal = leg;
  else if (RETIRED[leg] === 'light') pal = 'pure-white';
  else if (RETIRED[leg] === 'dark') pal = 'oled-black';
}
if (!pal) {
  let sc = '';
  try { sc = localStorage.getItem('unstrata.scheme.v1') || ''; } catch {}
  const m = document.querySelector('meta[name="color-scheme"]');
  const d = ((m && m.content) || 'dark').trim().toLowerCase();
  pal = (sc === 'light' || (!sc && d.startsWith('light'))) ? 'pure-white' : 'oled-black';
}
const st = CANVAS[pal];
const glass = new URLSearchParams(location.search).get('frame') === 'glass';
const r = document.documentElement;
r.dataset.unstrataFrame = glass ? 'glass' : 'native';
r.style.backgroundColor = st.bg;
r.dataset.theme = st.family;
r.dataset.palette = pal;
r.dataset.unstrataV2 = 'on';
