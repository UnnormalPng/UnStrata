/* Block 3: the Hugging Face bit-width / quantization advisor math, tested offline.
 *
 * The advisor lives in Release/ui/src/gguf-names.js (recommendQuant on top of fitReport). This gate
 * imports that real module - no copy of the arithmetic - and proves the refined Block 3 priority:
 *   1. the highest-quality quant that fits COMPLETELY in the card's VRAM;
 *   2. when every practical quant needs hybrid GPU+RAM, the Q4/Q5 sweet spot rather than a massive
 *      Q8 spill into DDR4;
 *   3. with no sweet-spot pack at all, the largest hybrid the pool holds -
 * while the alternates (best full-GPU, best sweet spot, largest hybrid) stay listed, so the Q8 and
 * IQ2 options are never hidden behind one headline.
 *
 * Usage: node tests/hf_advisor_math.mjs   (exit 0 on pass, 1 on any failure)
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = path.join(REPO, 'Release', 'ui', 'src', 'gguf-names.js');

/* gguf-names.js is a bare ES module with no imports, so it loads straight from a data URL: the real
   shipped code is tested, never a transcription of it. */
const src = fs.readFileSync(SRC, 'utf8');
const mod = await import(`data:text/javascript;base64,${Buffer.from(src, 'utf8').toString('base64')}`);
const { recommendQuant, fitFor } = mod;

let failures = 0;
function check(name, cond, detail) {
  if (cond) {
    console.log(`  ok  ${name}`);
  } else {
    failures += 1;
    console.log(`  FAIL ${name}${detail ? ` - ${detail}` : ''}`);
  }
}

const GIB = 1024 * 1024 * 1024;
const pack = (label, gib) => ({ label, quant: label, bytes: Math.round(gib * GIB) });

/* The task's machine: 16 GB card, 80 GB RAM, the OS holding its 10 GiB reserve. */
const hardware = { vramGb: 16, ramGb: 80, freeRamGb: 70, osReserveGiB: 10 };
const packs = [
  pack('IQ1_XXS', 6),    // fully on the card
  pack('IQ2_XXS', 10),   // fully on the card
  pack('Q3_K_S', 14),    // fully on the card, just under the 92% window
  pack('Q4_K_XL', 22),   // the hybrid sweet spot: over the card, well inside card+RAM
  pack('Q6_K', 30),      // hybrid
  pack('Q8_0', 37),      // hybrid, the largest this machine can serve
];

console.log('hf advisor: a pack that fits the card whole wins');
const rec = recommendQuant(packs, hardware, { moe: true });
check('a recommendation is returned', rec !== null);
check('the headline is the largest FULL-GPU pack (Q3_K_S), not a hybrid spill', rec && rec.pack.label === 'Q3_K_S',
  `got ${rec ? rec.pack.label : 'null'}`);
check('the headline runs on the card (mode gpu)', rec && rec.mode === 'gpu', `got ${rec ? rec.mode : 'null'}`);
check('the headline is not marked as a sweet-spot hybrid pick', rec && rec.sweetSpot !== true);
check('the alternates list the sweet spot (Q4_K_XL)', rec && rec.bestSweet && rec.bestSweet.label === 'Q4_K_XL',
  `got ${rec && rec.bestSweet ? rec.bestSweet.label : 'null'}`);
check('the alternates list the largest hybrid (Q8_0) clearly', rec && rec.bestHybrid && rec.bestHybrid.label === 'Q8_0',
  `got ${rec && rec.bestHybrid ? rec.bestHybrid.label : 'null'}`);

console.log('hf advisor: nothing fits the card whole - the sweet spot beats the Q8 spill');
const noGpuFits = [pack('Q4_K_XL', 22), pack('Q6_K', 30), pack('Q8_0', 37)];
const rec2 = recommendQuant(noGpuFits, hardware, { moe: true });
check('a recommendation is returned', rec2 !== null);
check('the headline is the Q4 sweet spot, not the Q8_0 spill', rec2 && rec2.pack.label === 'Q4_K_XL',
  `got ${rec2 ? rec2.pack.label : 'null'}`);
check('the headline is marked as the sweet-spot pick', rec2 && rec2.sweetSpot === true);
check('the headline runs hybrid (mode hybrid)', rec2 && rec2.mode === 'hybrid', `got ${rec2 ? rec2.mode : 'null'}`);
check('no full-GPU alternate exists here', rec2 && rec2.bestGpu === null);
check('the Q8_0 option is still listed as an alternate', rec2 && rec2.bestHybrid && rec2.bestHybrid.label === 'Q8_0');

console.log('hf advisor: the Q5_K family counts as the sweet spot');
const q5only = [pack('Q5_K_M', 26), pack('Q8_0', 37)];
const rec3 = recommendQuant(q5only, hardware, { moe: true });
check('Q5_K_M is recommended over the Q8_0 spill', rec3 && rec3.pack.label === 'Q5_K_M',
  `got ${rec3 ? rec3.pack.label : 'null'}`);
check('Q5_K_M is marked as the sweet spot', rec3 && rec3.sweetSpot === true);

console.log('hf advisor: no sweet spot at all - the largest hybrid stands');
const noSweet = [pack('Q6_K', 30), pack('Q8_0', 37)];
const rec4 = recommendQuant(noSweet, hardware, { moe: true });
check('the largest hybrid (Q8_0) is recommended when no sweet spot exists', rec4 && rec4.pack.label === 'Q8_0',
  `got ${rec4 ? rec4.pack.label : 'null'}`);
check('it is not marked as a sweet-spot pick', rec4 && rec4.sweetSpot !== true);

/* The fit verdicts themselves: the hybrid band is the one a 16 GB card reads a 22 GB pack as. */
console.log('hf advisor: fit verdicts');
const iq2 = fitFor(10 * GIB, hardware, { moe: true });
const q4 = fitFor(22 * GIB, hardware, { moe: true });
const huge = fitFor(200 * GIB, hardware, { moe: true });
check('a 10 GiB pack reads Full GPU', iq2.id === 'fits', `got ${iq2.id}`);
check('a 22 GiB pack reads Hybrid GPU+RAM, not Exceeds Pool', q4.id === 'tight', `got ${q4.id}`);
check('a 200 GiB pack reads Exceeds Pool', huge.id === 'large', `got ${huge.id}`);

/* The advisor adapts: a small machine (8 GB card, 16 GB RAM) cannot serve the hybrid packs, so it
   falls back to the largest pack that actually fits - the recommendation is never a pack the machine
   cannot run. */
console.log('hf advisor: the small machine adapts');
const small = { vramGb: 8, ramGb: 16, freeRamGb: 12, osReserveGiB: 4 };
const smallRec = recommendQuant(packs, small, { moe: true });
const smallRoom = 8 * 0.92 + Math.max(0, 16 - 4); // card window + usable RAM
check('the small machine still gets a recommendation', smallRec !== null);
check('the small machine recommendation fits its (smaller) pool',
  smallRec && Number(smallRec.pack.bytes) <= Math.round(smallRoom * GIB) + GIB,
  `got ${smallRec ? (smallRec.pack.bytes / GIB).toFixed(1) : 'null'} GiB vs ~${smallRoom.toFixed(1)} GiB`);
check('the small machine does not recommend the 22 GiB hybrid pack', smallRec && smallRec.pack.label !== 'Q4_K_XL',
  `got ${smallRec ? smallRec.pack.label : 'null'}`);

/* HOTFIX: an ultra-low-bit pack never hijacks the headline on a RAM-plentiful machine. The only
   whole-card pack here is IQ1_XXS; with 80 GiB of RAM the Q4_K_XL hybrid sweet spot is the honest
   recommendation, and the ultra pack is listed as the Full GPU alternate instead. */
console.log('hf advisor: ultra-low-bit never forces Full GPU when RAM is plentiful');
const ultraOnly = [pack('IQ1_XXS', 6), pack('Q4_K_XL', 22), pack('Q8_0', 37)];
const recUltra = recommendQuant(ultraOnly, hardware, { moe: true });
check('the headline is the Q4 sweet spot, not the IQ1 Full GPU pack', recUltra && recUltra.pack.label === 'Q4_K_XL',
  `got ${recUltra ? recUltra.pack.label : 'null'}`);
check('the IQ1 pack still rides as the Full GPU alternate', recUltra && recUltra.bestGpu && recUltra.bestGpu.label === 'IQ1_XXS',
  `got ${recUltra && recUltra.bestGpu ? recUltra.bestGpu.label : 'null'}`);
/* On a RAM-poor machine the whole-card pack is the only configuration that runs, so it stands. */
const recPoor = recommendQuant(ultraOnly, { vramGb: 16, ramGb: 16, freeRamGb: 12, osReserveGiB: 4 }, { moe: true });
check('a RAM-poor machine still recommends the whole-card pack', recPoor && recPoor.pack.label === 'IQ1_XXS',
  `got ${recPoor ? recPoor.pack.label : 'null'}`);

/* REGRESSION (Pass B3 P2): an ultra-only whole-card shelf with NO sweet-spot hybrid. Rule 3 governs:
   on a RAM-plentiful machine the largest viable hybrid outranks the ultra pack - the ultra GPU pack
   must not fall through to the headline just because no Q3/Q4/Q5 hybrid exists. */
console.log('hf advisor: rule 3 - ultra-only shelf with no sweet spot');
const ultraNoSweet = [pack('IQ1_XXS', 6), pack('Q8_0', 37)];
const recUltraRule3 = recommendQuant(ultraNoSweet, hardware, { moe: true });
check('the largest hybrid (Q8_0) headlines, not the ultra IQ1 pack', recUltraRule3 && recUltraRule3.pack.label === 'Q8_0',
  `got ${recUltraRule3 ? recUltraRule3.pack.label : 'null'}`);
check('the headline runs hybrid (mode hybrid)', recUltraRule3 && recUltraRule3.mode === 'hybrid',
  `got ${recUltraRule3 ? recUltraRule3.mode : 'null'}`);
check('it is not marked as a sweet-spot pick', recUltraRule3 && recUltraRule3.sweetSpot !== true);
check('the ultra pack still rides as the Full GPU alternate', recUltraRule3 && recUltraRule3.bestGpu && recUltraRule3.bestGpu.label === 'IQ1_XXS',
  `got ${recUltraRule3 && recUltraRule3.bestGpu ? recUltraRule3.bestGpu.label : 'null'}`);
/* The same shelf on a RAM-poor machine keeps the whole-card pack: there it is the only configuration
   that runs, so the rule-3 preference never applies. */
const recRule3Poor = recommendQuant(ultraNoSweet, { vramGb: 16, ramGb: 16, freeRamGb: 12, osReserveGiB: 4 }, { moe: true });
check('a RAM-poor machine keeps the ultra whole-card pack on the same shelf', recRule3Poor && recRule3Poor.pack.label === 'IQ1_XXS',
  `got ${recRule3Poor ? recRule3Poor.pack.label : 'null'}`);

/* REGRESSION (audit bug 4): the hybrid band is priced against the RAM that is FREE right now,
   not only what is installed. A host that reads 80 GB installed but holds 4 GB free fails the
   launch gate on any hybrid an installed-only reading would call comfortable, so the advisor
   must not recommend one - and the whole-card pack is the honest headline there instead. */
console.log('hf advisor: free RAM bounds the hybrid band');
const busy = { vramGb: 16, ramGb: 80, freeRamGb: 4, osReserveGiB: 10 };
const busyQ4 = fitFor(22 * GIB, busy, { moe: true });
check('a 22 GiB hybrid on a 4 GB-free host is no longer Hybrid GPU+RAM', busyQ4.id !== 'tight', `got ${busyQ4.id}`);
const busyRec = recommendQuant([pack('IQ1_XXS', 6), pack('Q4_K_XL', 22), pack('Q8_0', 37)], busy, { moe: true });
check('the busy host is recommended the whole-card pack, not the failing hybrid', busyRec && busyRec.pack.label === 'IQ1_XXS',
  `got ${busyRec ? busyRec.pack.label : 'null'}`);
/* Free RAM at the plentiful level keeps the sweet-spot headline: the constraint is the free
   figure, never a new blanket refusal. */
const freeRec = recommendQuant([pack('IQ1_XXS', 6), pack('Q4_K_XL', 22), pack('Q8_0', 37)], { vramGb: 16, ramGb: 80, freeRamGb: 70, osReserveGiB: 10 }, { moe: true });
check('a host with 70 GiB free still headlines the Q4 sweet spot', freeRec && freeRec.pack.label === 'Q4_K_XL',
  `got ${freeRec ? freeRec.pack.label : 'null'}`);

/* REGRESSION (audit bug 4): an incomplete multi-shard pack is never the primary recommendation.
   The repository ships the group short, so the load fails partway through whatever the bits
   price; only complete packs compete. A shelf holding nothing but incomplete groups recommends
   nothing rather than half a model. */
console.log('hf advisor: incomplete shard packs are excluded');
const fullQ4 = { ...pack('Q4_K_XL', 22), complete: true };
const partialQ4 = { ...pack('Q4_K_XL', 22), complete: false };
const incRec = recommendQuant([partialQ4, pack('IQ1_XXS', 6)], hardware, { moe: true });
check('an incomplete Q4 never headlines while a complete whole-card pack exists', incRec && incRec.pack.label === 'IQ1_XXS',
  `got ${incRec ? incRec.pack.label : 'null'}`);
const incOnly = recommendQuant([partialQ4], hardware, { moe: true });
check('an incomplete-only shelf recommends nothing rather than half a model', incOnly === null);
const compRec = recommendQuant([fullQ4], { vramGb: 16, ramGb: 80, freeRamGb: 70, osReserveGiB: 10 }, { moe: true });
check('a complete pack of the same size still recommends', compRec && compRec.pack.label === 'Q4_K_XL',
  `got ${compRec ? compRec.pack.label : 'null'}`);

/* An empty or size-less pack list recommends nothing rather than inventing a pack. */
console.log('hf advisor: empty input');
check('no packs recommends null', recommendQuant([], hardware, { moe: true }) === null);
check('packs with no size recommends null', recommendQuant([{ label: 'X' }, { label: 'Y', bytes: 0 }], hardware, { moe: true }) === null);

if (failures > 0) {
  console.log(`\n${failures} check(s) failed`);
  process.exit(1);
}
console.log('\nall hf advisor math checks passed');
process.exit(0);