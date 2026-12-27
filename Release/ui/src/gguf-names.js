/* Reading a GGUF file name the way a person reads it.

   A Hugging Face repository answers a file listing, and a listing is not a catalogue: `BF16/Qwen3-Next-
   80B-A3B-Instruct-BF16-00003-of-00004.gguf` is one quarter of one quant, and printing 37 such lines
   tells a person nothing except that they should not have opened the screen. This module turns names
   into the four things that actually matter about a weight file:

     - which quant it is (`UD-Q6_K_XL`, `Q4_K_M`, `TQ1_0`), because that is the decision being made;
     - whether it is one file or one shard of several, and what all the shards weigh together;
     - whether it is a weight file at all - a projector (`mmproj-*`) and an imatrix (`imatrix_*`) ride
       along in the same listing and must never be offered as models;
     - which quant family it belongs to, so the ladder can be sorted by what it costs.

   Pure functions over strings and numbers: no fetching, no DOM, no host. The Models screen paints from
   here, and a rule that is wrong here is wrong everywhere, which is the point of keeping it in one file.
*/

/* The quant ladder, widest first where a name can be read two ways: `UD-Q4_K_XL` contains `Q4_K_XL`, and
   a reader that found the shorter one would label an Unsloth-dynamic build as a plain K-quant. */
const QUANT_PATTERN = /(UD-[A-Z0-9]+(?:_[A-Z0-9]+)*|IQ\d+_[A-Z0-9]+|TQ\d+_[0-9A-Z]+|Q\d_[A-Z0-9_]+|BF16|F16|F32)/;

/* `-00001-of-00002` is llama.cpp's own shard spelling, and a repository may keep shards in a folder
   (`BF16/`) or at the root. The numbers are read, not guessed: a pack is complete only when every part
   of its count is here. */
const SHARD_PATTERN = /-(\d{1,5})-of-(\d{1,5})$/i;

/* A vision projector is named `mmproj` by llama.cpp convention, in a file name that also carries the
   precision it was built for (`mmproj-F16.gguf`, `Qwen3-VL-mmproj-Q4_K_M.gguf`). */
const PROJECTOR_MARK = 'mmproj';

/* An imatrix is calibration data for QAT and K-quant requantisation. It is a few hundred megabytes and
   is never a model, however much it likes sitting next to one. */
const IMATRIX_MARK = 'imatrix';

function baseName(file) {
  const text = String(file || '');
  const slash = Math.max(text.lastIndexOf('/'), text.lastIndexOf('\\'));
  return slash >= 0 ? text.slice(slash + 1) : text;
}

function folderOf(file) {
  const text = String(file || '');
  const slash = text.lastIndexOf('/');
  return slash > 0 ? text.slice(0, slash) : '';
}

function stemOf(name) {
  const lower = name.toLowerCase();
  return lower.endsWith('.gguf') ? name.slice(0, -5) : name;
}

/* What quant a name carries. `UD-` builds are Unsloth dynamic: the experts and the attention blocks are
   quantised differently, which is exactly why they deserve their own label rather than a plain K-quant
   one. */
function quantOf(name) {
  const text = String(name || '');
  const found = text.match(QUANT_PATTERN);
  if (found) return found[1].toUpperCase();
  if (/f16|fp16/i.test(text)) return 'F16';
  if (/bf16/i.test(text)) return 'BF16';
  return '';
}

function isProjector(file) {
  return baseName(file).toLowerCase().includes(PROJECTOR_MARK);
}

function isImatrix(file) {
  return baseName(file).toLowerCase().includes(IMATRIX_MARK);
}

function shardOf(stem) {
  const found = stem.match(SHARD_PATTERN);
  if (!found) return { stem: stem, index: 0, count: 1 };
  return { stem: stem.slice(0, found.index), index: Number(found[1]), count: Number(found[2]) };
}

/* One weight file, read. `packId` is what a shard belongs to: the folder when the repository keeps a
   folder per quant (unsloth's spelling), otherwise the file stem with the shard tail removed. */
function readFile(file, bytes) {
  const name = baseName(file);
  const stem = stemOf(name);
  const shard = shardOf(stem);
  return {
    file: String(file || ''),
    name: name,
    bytes: Number.isFinite(Number(bytes)) ? Number(bytes) : 0,
    quant: quantOf(name),
    packId: folderOf(file) || shard.stem,
    shardIndex: shard.index,
    shardCount: shard.count,
    projector: isProjector(name),
    imatrix: isImatrix(name),
  };
}

/* The packs of a repository: shards folded into one entry, projectors and imatrices pulled out of the
   model list entirely. A pack whose shards are all present is `complete`; a pack missing parts is shown
   as incomplete rather than offered as a model that will fail halfway through a load. */
export function groupPacks(rows) {
  const packs = new Map();
  const projectors = [];
  const extras = [];
  for (const row of Array.isArray(rows) ? rows : []) {
    const info = readFile(row.file, row.bytes);
    if (info.projector) {
      projectors.push(Object.assign({ onDisk: row.onDisk === true, path: row.path || '' }, info));
      continue;
    }
    if (info.imatrix) {
      extras.push(Object.assign({ onDisk: row.onDisk === true }, info));
      continue;
    }
    if (!packs.has(info.packId)) {
      packs.set(info.packId, {
        id: info.packId,
        label: info.quant || baseName(info.packId),
        quant: info.quant,
        folder: folderOf(info.file),
        bytes: 0,
        parts: [],
        onDisk: true,
        sameSize: true,
        diskBytes: 0,
        diskPaths: [],
      });
    }
    const pack = packs.get(info.packId);
    pack.bytes += info.bytes;
    pack.parts.push(info);
    if (row.onDisk === true) {
      pack.diskBytes += Number.isFinite(Number(row.diskBytes)) ? Number(row.diskBytes) : 0;
      if (row.path) pack.diskPaths.push(row.path);
    } else {
      pack.onDisk = false;
    }
    if (row.onDisk === true && row.sameSize === false) pack.sameSize = false;
  }

  const list = [...packs.values()].map((pack) => {
    pack.parts.sort((a, b) => a.shardIndex - b.shardIndex);
    const wanted = pack.parts.length ? pack.parts[0].shardCount : 1;
    pack.shardCount = wanted;
    pack.complete = pack.parts.length === wanted;
    /* The projector that belongs to this pack: the same quant, and if several share a quant, the widest
       one available. HOTFIX: universal pairing - a repository's `mmproj-BF16.gguf` / `mmproj-F16.gguf`
       is the precision-only projector that pairs with EVERY quant of the same model, so when no
       quant-specific projector exists for this pack the universal one is seated instead of the pack
       answering "no vision" while the projector sits right there. A repository that ships exactly one
       projector still pairs it with every pack. */
    const UNIVERSAL = /^(BF16|F16|F32|FP16|FP32)$/;
    let mine = projectors
      .filter((p) => !p.quant || p.quant === pack.quant)
      .sort((a, b) => b.bytes - a.bytes);
    if (!mine.length) {
      const universal = projectors
        .filter((p) => UNIVERSAL.test(String(p.quant || '').toUpperCase()))
        .sort((a, b) => b.bytes - a.bytes);
      if (universal.length) mine = [universal[0]];
      else if (projectors.length === 1) mine = [projectors[0]];
    }
    pack.projector = mine.length ? mine[0] : null;
    return pack;
  });
  list.sort((a, b) => a.bytes - b.bytes);
  return { packs: list, projectors: projectors, extras: extras };
}

/* What a repository says the model is FOR. The architecture answers how the weights run; this answers
   what the person is buying: a Coder build, an embedding model, a vision (VL / OCR) build, a reranker.
   These words live in the file name because that is where the publisher puts them, and a screen that
   only said "dense" would hide the one difference that decides a download. Read from the whole path, so
   a repository called `...-Coder-GGUF` counts even when every shard is named generically. */
const FAMILY_MARKS = [
  ['coder', 'Coder'],
  ['coding', 'Coder'],
  ['embedding', 'Embedding'],
  ['embeddings', 'Embedding'],
  ['embed-', 'Embedding'],
  ['rerank', 'Reranker'],
  ['-vl', 'Vision'],
  ['-vl-', 'Vision'],
  ['vision', 'Vision'],
  ['ocr', 'Vision'],
];

export function familyOf(name) {
  const text = String(name || '').toLowerCase();
  for (const [mark, label] of FAMILY_MARKS) {
    if (text.includes(mark)) return label;
  }
  return '';
}

/* The bits a quant label carries. `Q4_K_M` is 4 bits a weight, `IQ2_XXS` is about 2, `TQ1_0` is 1,
   `UD-Q6_K_XL` is 6 with the dynamic mixture on top, and the float widths (`BF16`, `F32`) are the
   widest thing any GGUF ships. Read from the label itself - publishers spell the width into the
   name precisely because it is the number that decides a download. Returns 0 when no width can be
   read, which the grouping below shows as its own honest bucket instead of forcing it into one. */
function quantBits(quant) {
  const text = String(quant || '').toUpperCase();
  if (!text) return 0;
  let found = text.match(/^(?:UD-|MX)?(?:IQ|Q|TQ)(\d)/);
  if (!found) found = text.match(/(?:IQ|Q|TQ)(\d)/);
  if (found) return Number(found[1]);
  if (/F32/.test(text)) return 32;
  if (/BF16|F16|FP16/.test(text)) return 16;
  return 0;
}

/* The three bit buckets the quant picker groups by, plus the honest fourth for names that carry no
   readable width. The order is the ladder: cheapest first. A pack lands in exactly one bucket, and
   the bucket labels are fixed words, not derived, so the headings of the picker never shift
   between repositories. */
export const BIT_GROUPS = [
  { id: 'ultra', label: '1-2 bit - Ultra-Compact', low: 1, high: 2 },
  { id: 'balanced', label: '3-4 bit - Balanced', low: 3, high: 4 },
  { id: 'high', label: '5-8 bit - High Precision', low: 5, high: 64 },
  { id: 'other', label: 'Width not readable from the name', low: 0, high: 0 },
];

export function bitGroupOf(quant) {
  const bits = quantBits(quant);
  for (const group of BIT_GROUPS) {
    if (group.id === 'other' ? bits === 0 : (bits >= group.low && bits <= group.high)) return group.id;
  }
  return 'other';
}

/* The hardware verdict for one pack, in the four badges the screen is allowed to say, plus the
   breakdown they are computed from. Stage 2 replaced the old two-number guess with the same shape of
   math the launch itself makes:

     - `fits`  : weights + KV land inside 92 % of the card - the WDDM window the launch caps its
                 offload at (engine/budget.rs `vram_offload_cap_mib` holds the same reserve);
     - `tight` : the card alone cannot hold it, but the card plus the RAM this machine has free can.
                 This is the hybrid launch a MoE pack really runs: the routed experts fall to RAM
                 (`--n-cpu-moe` / `-ot`), attention and shared tensors stay on the card, and the
                 experts stream over PCIe. For a dense pack the same split is what `-ot` does;
     - `ple`   : neither card nor RAM can hold it, but the repository ships a PLE file (per-layer
                 expert loading, the Qwen3-Next spelling). The engine then streams the experts lazily
                 from NVMe instead of paging them through RAM: the pack is usable, not on the pool;
     - `large` : neither memory can hold it and there is no PLE file to lean on. Loading it is a
                 page-fight, not a configuration.

   The RAM side charges the OS reserve (`units::os_reserve_gib`, delivered on the hardware door as
   `budget.osReserveGiB`) against installed RAM, so an 80 GB host is not asked to hand over the 4 GB
   Windows is holding. Units are binary GiB everywhere - the same divisor the hardware door uses -
   so the pack size, the VRAM reading and the RAM reading add up to the same arithmetic. With no
   figure to read the verdict is `unknown`; the screen prints that instead of guessing that
   something fits. */
function fitReport(bytes, hardware, opts) {
  const o = opts || {};
  const gib = Number(bytes) / (1024 * 1024 * 1024);
  const ram = Number(hardware && hardware.ramGb) || 0;
  const freeRam = Number(hardware && hardware.freeRamGb) || 0;
  const vram = Number(hardware && hardware.vramGb) || 0;
  const reserve = Number(hardware && hardware.osReserveGiB) || 0;
  const kv = Number.isFinite(Number(o.kvGiB)) && Number(o.kvGiB) > 0 ? Number(o.kvGiB) : null;
  const empty = { id: 'unknown', label: 'unknown', weightsGiB: 0, kvGiB: kv, needGiB: 0, vramGiB: vram, cardRoomGiB: 0, ramRoomGiB: 0, moe: o.moe === true, ple: o.ple === true };
  if (!Number.isFinite(gib) || gib <= 0) return Object.assign(empty, { id: 'unknown', label: 'size unknown' });
  const need = kv === null ? gib : gib + kv;
  const cardRoom = vram > 0 ? Math.round(vram * 0.92 * 10) / 10 : 0;
  const ramRoom = ram > 0 ? Math.max(0, Math.round((ram - reserve) * 10) / 10) : 0;
  /* The launch gate in budget.rs prices the resident budget from the RAM that is FREE right now,
     not from what is installed: a host that reads 80 GB installed but holds 4 GB free fails the
     launch on a hybrid an installed-only reading would call comfortable. The RAM side of the pool
     is therefore held to the free figure - minus the same reserve the gate charges - whenever a
     free reading exists, so the advisor never recommends a hybrid quant the launch would refuse.
     A missing free reading (0) keeps the installed-only arithmetic, exactly as before. */
  const freeRoom = freeRam > 0 ? Math.max(0, Math.round((freeRam - reserve) * 10) / 10) : ramRoom;
  const poolRam = Math.min(ramRoom, freeRoom);
  let id = 'large';
  let label = 'Exceeds Pool';
  if (vram > 0 && need <= cardRoom) { id = 'fits'; label = 'Full GPU'; }
  else if (cardRoom + poolRam > 0 && need <= cardRoom + poolRam) { id = 'tight'; label = 'Hybrid GPU+RAM'; }
  else if (o.ple === true) { id = 'ple'; label = 'NVMe Lazy PLE'; }
  return { id, label, weightsGiB: Math.round(gib * 10) / 10, kvGiB: kv, needGiB: Math.round(need * 10) / 10, vramGiB: Math.round(vram * 10) / 10, cardRoomGiB: cardRoom, ramRoomGiB: poolRam, freeRamGiB: Math.round(freeRam * 10) / 10, moe: o.moe === true, ple: o.ple === true };
}

/* The old two-verdict callers keep their entry point; the ids survive so filters written against
   `fits`/`tight`/`ple`/`large` read the same verdicts as before. */
export function fitFor(bytes, hardware, opts) {
  return fitReport(bytes, hardware, opts);
}

/* One caption line spelling the verdict's arithmetic: what the pack weighs, what the cache costs,
   and the two rooms the launch may actually spend. A KV shape nobody read says `KV not counted`
   rather than charging zero for a cost that exists. */
export function fitBreakdown(fit) {
  if (!fit || fit.id === 'unknown') return '';
  const kv = fit.kvGiB === null ? 'KV not counted' : `+ KV ${fit.kvGiB.toFixed(1)} GiB`;
  let offload = '';
  if (fit.id === 'ple') offload = ', experts stream lazily from NVMe via PLE';
  else if (fit.moe === true) offload = ', routed experts fall to RAM by --n-cpu-moe';
  return `weights ${fit.weightsGiB.toFixed(1)} GiB ${kv} = ${fit.needGiB.toFixed(1)} GiB vs card ${fit.cardRoomGiB.toFixed(1)} of ${fit.vramGiB.toFixed(1)} GiB + RAM ${fit.ramRoomGiB.toFixed(1)} GiB usable${offload}`;
}

/* The categories the Models screen filters by. They are derived, never typed in by hand: a person who
   picks "MoE" gets the packs of a model whose own config.json says it routes experts. The fit tags keep
   their old ids (`on-gpu`, `in-ram`, `nvme`, `offload`) because the filter bar and the badges read them;
   the words beside those ids come from `fitFor` above. The `opts` argument carries the PLE fact the
   repository discovery answered, so a pack that only fits via NVMe lazy loading is its own category. */
export function categoriesFor(pack, shape, hardware, opts) {
  const tags = [];
  /* HOTFIX: the architecture string is MoE evidence too. A repository whose shape names the family
     (`qwen3moe`, `qwen4exp`) routes experts by construction, and a pack of it must wear the MoE
     badge - never `dense` beside an architecture that says otherwise. The full word or the expert
     family's short suffix - the same rule the host's own reader uses. */
  const namesMoe = (s) => /moe/i.test(String(s || '')) || /exp/i.test(String(s || ''));
  const shapeNamesMoe = Boolean(shape)
    && (namesMoe(shape.architecture) || namesMoe(shape.modelType) || shape.moe === true);
  if ((shape && shape.moe === true) || shapeNamesMoe) tags.push('moe');
  else tags.push('dense');
  if (pack.projector) tags.push('vision');
  if (pack.shardCount > 1) tags.push('sharded');
  const family = familyOf(`${pack.folder || ''}/${(pack.parts && pack.parts[0] && pack.parts[0].name) || pack.label || ''}`);
  if (family === 'Coder') tags.push('coder');
  if (family === 'Embedding') tags.push('embedding');
  // The Vision chip answers "can this become a vision model here": a name that says VL counts, and
  // so does a repository that ships an mmproj beside an otherwise plainly-named pack - Gemma 3
  // publishes no "vl" mark in its shard names, yet it is the vision model of its family.
  if (family === 'Vision' || pack.projector) tags.push('vl');
  const fit = fitFor(pack.bytes, hardware, opts);
  if (fit.id === 'fits') tags.push('on-gpu');
  else if (fit.id === 'tight') tags.push('in-ram');
  else if (fit.id === 'ple') tags.push('nvme');
  else if (fit.id === 'large') tags.push('offload');
  return tags;
}

/* Block 3: the Hugging Face bit-width / quantization advisor, refined. Given one repository's packs
   and this machine's measured hardware it names ONE recommended quantization, by a priority the
   person can reason about:

     1. the highest-quality quant that fits COMPLETELY in the card's VRAM. A pack that runs whole on
        the GPU is the fastest, cleanest configuration this machine has; when one exists, nothing
        hybrid beats it;
     2. when every practical quant needs the hybrid GPU+RAM placement (attention and KV on the card,
        the routed experts streamed from system RAM), the quality/speed SWEET SPOT - the 3-4 bit
        family (Q3 / Q4_K_XL / Q4_K_M) and the Q5_K family - rather than a massive Q8 spill. A Q8_0
        that throws 20+ GB at DDR4 decode is a slower, hotter machine for one extra quality step the
        hybrid MoE already covers;
     3. with no sweet-spot pack in the repository at all, the largest hybrid the pool holds.

   PLE and Exceeds-Pool packs are never recommended; they are fallbacks, not the headline. The answer
   also carries the alternates - bestGpu, bestSweet, bestHybrid - so the screen can still list the Q8
   and IQ2 options clearly instead of hiding them behind one recommendation.

   This replaces the Block 2 rule (largest viable pack, full-GPU or hybrid counted alike), which on a
   16 GB card named a 37 GB Q8_0 hybrid spill over both the Q4 sweet spot and the packs that fit the
   card whole. */
export function recommendQuant(packs, hardware, opts) {
  const o = opts || {};
  const viable = [];
  for (const pack of packs || []) {
    /* An incomplete multi-shard pack is never a recommendation: a shard group the repository
       itself ships short is half a model, and the load fails partway through however the bits
       price. `complete` is false only for those groups; single-file packs are complete by
       construction and keep recommending as before. */
    if (pack && pack.complete === false) continue;
    const bytes = Number(pack && pack.bytes);
    if (!Number.isFinite(bytes) || bytes <= 0) continue;
    const fit = fitReport(bytes, hardware, { moe: o.moe === true, ple: o.ple === true, kvGiB: o.kvGiB });
    if (fit.id !== 'fits' && fit.id !== 'tight') continue;
    const name = String(pack.label || pack.quant || '');
    viable.push({ pack, fit, name, mode: fit.id === 'fits' ? 'gpu' : 'hybrid', group: bitGroupOf(name) });
  }
  if (!viable.length) return null;
  const byBytes = (a, b) => Number(a.pack.bytes) - Number(b.pack.bytes);
  const gpu = viable.filter((c) => c.mode === 'gpu').sort(byBytes);
  const hybrid = viable.filter((c) => c.mode === 'hybrid').sort(byBytes);
  // The sweet spot: the 3-4 bit family, or any explicit Q5 spelling (Q5_K_M and friends ride the
  // high group by bit count, so the name is read too).
  const sweet = hybrid.filter((c) => c.group === 'balanced' || /q5/i.test(c.name));
  const last = (list) => (list.length ? list[list.length - 1] : null);
  const bestGpu = last(gpu);
  const bestSweet = last(sweet);
  const bestHybrid = last(hybrid);
  /* HOTFIX: an ultra-low-bit pack (IQ1_*, TQ1_*, Q2_*) is never the headline just to force a
     "Full GPU" badge. On a machine with plentiful system RAM (32 GiB or more installed), the
     Q4_K_XL / Q4_K_M / Q5_K_XL hybrid sweet spot is the honest recommendation - especially for a
     MoE, whose experts stream from RAM anyway - and the ultra-low-bit GPU pack is listed as an
     alternate, not chosen. On a RAM-poor machine the whole-card pack still wins, because there the
     GPU badge is the only configuration that runs at all.
     Plentiful now reads BOTH halves: enough installed to back the hybrid band AND enough free
     that the launch gate would actually pass it. A host reading 64 GB installed with 4 GB free is
     not RAM-plentiful right now - the launch would refuse the hybrid - so the whole-card pack is
     the honest recommendation there too. A missing free reading (0) keeps the installed-only
     reading, exactly as before. */
  const freeForPlentiful = Number(hardware && hardware.freeRamGb) || 0;
  const ramPlentiful = (Number(hardware && hardware.ramGb) || 0) >= 32
    && (freeForPlentiful <= 0 || freeForPlentiful >= 32);
  const bestGpuUltra = bestGpu && bestGpu.group === 'ultra';
  const gpuHeadline = ramPlentiful && bestGpuUltra ? null : bestGpu;
  /* Rule 3, the case the HOTFIX above left open: when the whole-card pool is ultra-only (IQ1_*,
     TQ1_*, Q2_*) AND the repository holds no sweet-spot hybrid at all, the largest viable hybrid
     outranks the ultra pack on a RAM-plentiful machine - the whole-card ultra pack is not "the only
     configuration that runs" here either, so the documented rule 3 stands. On a RAM-poor machine the
     GPU badge is still the only configuration that runs, and bestGpu keeps the headline. */
  const hybridHeadline = ramPlentiful && bestGpuUltra && !bestSweet && bestHybrid ? bestHybrid : null;
  const chosen = gpuHeadline || bestSweet || hybridHeadline || bestGpu || bestHybrid;
  if (!chosen) return null;
  return {
    pack: chosen.pack,
    fit: chosen.fit,
    mode: chosen.mode,
    group: chosen.group,
    sweetSpot: chosen === bestSweet && !gpuHeadline,
    // The alternates the screen lists beside the headline: the best whole-card pack, the best sweet
    // spot, and the largest hybrid the pool holds. Any may be null.
    bestGpu: bestGpu ? bestGpu.pack : null,
    bestSweet: bestSweet ? bestSweet.pack : null,
    bestHybrid: bestHybrid ? bestHybrid.pack : null,
  };
}

/* Human size, one place. A pack of 45.31 GiB printed as "46 GiB" is the difference between a machine
   that fits it and a person who thought it would. */
export function humanBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n <= 0) return 'size unknown';
  const gib = n / (1024 * 1024 * 1024);
  if (gib >= 10) return `${gib.toFixed(1)} GiB`;
  if (gib >= 1) return `${gib.toFixed(2)} GiB`;
  return `${(n / (1024 * 1024)).toFixed(0)} MiB`;
}
