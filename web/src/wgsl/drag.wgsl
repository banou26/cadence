// `dragged` on the card (evaluate.dragged, ev:290-313; slice 6, step 7). Compiled after arithmetic.wgsl and fft.wgsl
// with N = 256: the transform of a line in workgroup memory (`transform`, `line`, `cmul`), its permutation and twiddles,
// the Hann table and `batch` (forward or inverse, its scale and its 1e-9) are fft.wgsl's own, unchanged; the entries here
// load and store a tile's lines where the seeds' load and store a window's. The detail maps (each output's channel mean
// less its 9 x 9 mean, ev:273-274) are made by gate.wgsl `gateDetail` into a ring of three slots.
//
// A call's 98 tiles go in pieces of at most GROUP tiles (src/gate/drag.ts); a tile's whole chain runs inside its piece,
// tile j of the piece in slot j of `sp` and `surf`, in this order (one dispatch each):
//   dragRowsAB, dragCols   the spectra of A (before) and B (here): rows of the windowed tile, then columns (sets 0, 1)
//   dragWithin, dragInverse  F(B) conj(F(A)) over its modulus plus 1e-9, its inverse: `within` in surf (ev:282-283)
//   dragTops, dragMerge    the PEAKS highest points of `within` no point of its circular 5 x 5 exceeds (ev:307)
//   dragRowsC, dragCols    the spectrum of C (after) into set 0, A being done with
//   dragAcross, dragInverse  F(C) conj(F(B)): `across` in surf
//   dragDecide             the most of `across`, each peak's `there` (its circular 3 x 3), `textured`, judged, dragged
// Each pass counts its workgroups into the call's words (drag.ts CALL_PASSES) so that the host refuses a call any pass
// of which did not run whole; dragDecide adds the call's dragged and judged peaks.
//
// Bindings past fft.wgsl's (0 to 11): 12 drag (uniform, a piece's entry), 13 detail (the ring), 14 sp (three spectra
// sets of GROUP tiles: 0 A then C, 1 B, 2 the cross), 15 surf (GROUP surfaces), 16 blocks (each 16 x 16 block's tops),
// 17 rec (each call's tile records, drag.ts RECORD), 18 dres (the gate's results).

override GROUP: u32 = 14u;
const TS: u32 = 256u;       // evaluate.TILE
const TB: u32 = 129u;       // TILE / 2 + 1 bins a row
const TCOLS: u32 = 14u;     // tiles a row of tiles
const STEP: u32 = 128u;     // TILE / 2
const RECW: u32 = 24u;      // drag.ts RECORD
const NPEAKS: u32 = 3u;     // evaluate.PEAKS
// the call's words (drag.ts CALL_PASSES, DRAGGED_AT, JUDGED_AT)
const W_ROWS_AB: u32 = 0u;
const W_COLS: u32 = 1u;
const W_WITHIN: u32 = 2u;
const W_INVERSE: u32 = 3u;
const W_TOPS: u32 = 4u;
const W_MERGE: u32 = 5u;
const W_ROWS_C: u32 = 6u;
const W_ACROSS: u32 = 7u;
const W_DECIDE: u32 = 8u;
const W_DRAGGED: u32 = 9u;
const W_JUDGED: u32 = 10u;

// t0: the piece's first tile; count: its tiles; mapA, mapB, mapC: the ring slots (offsets in floats) of the outputs
// before, here and after; rec: the call's first record word; at: the call's first word in the results; thr2: 2 tau as
// float32; peak: float32(PEAK); textured: float32(TEXTURED)
struct Drag { t0: u32, count: u32, mapA: u32, mapB: u32, mapC: u32, rec: u32, at: u32, thr2: f32, peak: f32, textured: f32, p0: u32, p1: u32 }

@group(0) @binding(12) var<uniform> drag: Drag;
@group(0) @binding(13) var<storage, read> detail: array<f32>;
@group(0) @binding(14) var<storage, read_write> sp: array<vec2f>;
@group(0) @binding(15) var<storage, read_write> surf: array<f32>;
@group(0) @binding(16) var<storage, read_write> blocks: array<vec2u>;
@group(0) @binding(17) var<storage, read_write> rec: array<u32>;
@group(0) @binding(18) var<storage, read_write> dres: array<atomic<u32>>;

// where tile t starts in a detail map (W floats a row): unfold's order, row major
fn tileAt(t: u32) -> u32 { return (t / TCOLS) * STEP * W + (t % TCOLS) * STEP; }
// bin x of row y of tile j's spectrum in set s
fn binAt(s: u32, j: u32, y: u32, x: u32) -> u32 { return ((s * GROUP + j) * TS + y) * TB + x; }

// row y of tile j of the map at `map`, windowed (b * win, win = hann[:, None] * hann, each product rounded, ev:280-282),
// transformed, bins 0 .. TILE / 2 kept, into set s
fn rowsOf(map: u32, s: u32, y: u32, j: u32, li: u32) {
  let z = batch.zero;
  let row = map + tileAt(drag.t0 + j) + y * W;
  let hy = hannH[y];
  for (var i = li; i < N; i += LANES) {
    let x = perm[i];
    line[i] = vec2f(prod(detail[row + x], prod(hy, hannW[x], z), z), 0.0);
  }
  workgroupBarrier();
  transform(li);
  for (var i = li; i < TB; i += LANES) { sp[binAt(s, j, y, i)] = line[i]; }
}

// the rows of A (z 0, into set 0) and B (z 1, into set 1)
@compute @workgroup_size(64)
fn dragRowsAB(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  rowsOf(select(drag.mapA, drag.mapB, wg.z == 1u), wg.z, wg.x, wg.y, li);
  if (li == 0u && wg.x == 0u) { atomicAdd(&dres[drag.at + W_ROWS_AB], 1u); }
}

// the rows of C, into set 0
@compute @workgroup_size(64)
fn dragRowsC(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  rowsOf(drag.mapC, 0u, wg.x, wg.y, li);
  if (li == 0u && wg.x == 0u) { atomicAdd(&dres[drag.at + W_ROWS_C], 1u); }
}

// column x of tile j's spectrum in set z, in place
@compute @workgroup_size(64)
fn dragCols(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let x = wg.x;
  let j = wg.y;
  let s = wg.z;
  for (var i = li; i < N; i += LANES) { line[i] = sp[binAt(s, j, perm[i], x)]; }
  workgroupBarrier();
  transform(li);
  for (var i = li; i < N; i += LANES) { sp[binAt(s, j, i, x)] = line[i]; }
  if (li == 0u && x == 0u) { atomicAdd(&dres[drag.at + W_COLS], 1u); }
}

// the inverse's column x of tile j, loaded as the normalized cross power F(b) conj(F(a)) / (|.| + 1e-9) of sets a and b
// (ev:282-283; fft.wgsl crossCols), into set 2
fn crossOf(a: u32, b: u32, x: u32, j: u32, li: u32) {
  let z = batch.zero;
  for (var i = li; i < N; i += LANES) {
    let y = perm[i];
    let fa = sp[binAt(a, j, y, x)];
    let fb = sp[binAt(b, j, y, x)];
    let c = cmul(fb, vec2f(fa.x, -fa.y), z);
    let mag = sqrt(prod(c.x, c.x, z) + prod(c.y, c.y, z)) + batch.tiny;
    let inv = div(1.0, mag);
    line[i] = vec2f(prod(c.x, inv, z), prod(c.y, inv, z));
  }
  workgroupBarrier();
  transform(li);
  for (var i = li; i < N; i += LANES) { sp[binAt(2u, j, i, x)] = line[i]; }
}

// within = _surfaces(a, b): the cross of B (set 1) with A (set 0)
@compute @workgroup_size(64)
fn dragWithin(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  crossOf(0u, 1u, wg.x, wg.y, li);
  if (li == 0u && wg.x == 0u) { atomicAdd(&dres[drag.at + W_WITHIN], 1u); }
}

// across = _surfaces(b, c): the cross of C (set 0 by now) with B (set 1)
@compute @workgroup_size(64)
fn dragAcross(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  crossOf(1u, 0u, wg.x, wg.y, li);
  if (li == 0u && wg.x == 0u) { atomicAdd(&dres[drag.at + W_ACROSS], 1u); }
}

// the inverse's row y of tile j's cross (set 2): bins TILE / 2 + 1 .. TILE - 1 the conjugates of bins TILE / 2 - 1 .. 1,
// the real part times 1 / TILE^2 (irfft2, fft.wgsl rowsInverse), into surf
@compute @workgroup_size(64)
fn dragInverse(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = wg.x;
  let j = wg.y;
  let z = batch.zero;
  let base = binAt(2u, j, y, 0u);
  for (var i = li; i < N; i += LANES) {
    let k = perm[i];
    let v = select(sp[base + N - k], sp[base + k], k < TB);
    line[i] = select(vec2f(v.x, -v.y), v, k < TB);
  }
  workgroupBarrier();
  transform(li);
  for (var i = li; i < N; i += LANES) { surf[(j * TS + y) * TS + i] = prod(line[i].x, batch.scale, z); }
  if (li == 0u && y == 0u) { atomicAdd(&dres[drag.at + W_INVERSE], 1u); }
}

// ---- the tops of `within` (ev:307): a point is a top when no point of its circular 5 x 5 exceeds it (it equals
// _pool(within, 2)); the PEAKS highest, a point that is no top counting as -1, equal heights the lower flat index first

var<workgroup> halo: array<f32, 400>;
var<workgroup> th: array<f32, 768>;
var<workgroup> ti: array<u32, 768>;

fn above(v: f32, i: u32, u: f32, k: u32) -> bool { return v > u || (v == u && i < k); }

// (v, i) into lane l's list of NPEAKS, highest first
fn keep(l: u32, v: f32, i: u32) {
  let base = l * NPEAKS;
  var at = NPEAKS;
  for (var r = 0u; r < NPEAKS; r++) {
    if (above(v, i, th[base + r], ti[base + r])) { at = r; break; }
  }
  if (at == NPEAKS) { return; }
  for (var r = NPEAKS - 1u; r > at; r--) {
    th[base + r] = th[base + r - 1u];
    ti[base + r] = ti[base + r - 1u];
  }
  th[base + at] = v;
  ti[base + at] = i;
}

fn fresh(l: u32) {
  for (var r = 0u; r < NPEAKS; r++) {
    th[l * NPEAKS + r] = -3.0e38;
    ti[l * NPEAKS + r] = 0xffffffffu;
  }
}

// lane 0 ends with the workgroup's NPEAKS best
fn gather(li: u32) {
  for (var s = 128u; s > 0u; s = s / 2u) {
    if (li < s) {
      for (var r = 0u; r < NPEAKS; r++) { keep(li, th[(li + s) * NPEAKS + r], ti[(li + s) * NPEAKS + r]); }
    }
    workgroupBarrier();
  }
}

// one 16 x 16 block of tile j's surface a workgroup (16 x 16 blocks a tile): its tops' NPEAKS best into `blocks`
@compute @workgroup_size(16, 16)
fn dragTops(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wg.z;
  let sb = j * TS * TS;
  let bx = wg.x * 16u;
  let by = wg.y * 16u;
  for (var k = li; k < 400u; k += 256u) {
    let x = (bx + k % 20u + TS - 2u) % TS;
    let y = (by + k / 20u + TS - 2u) % TS;
    halo[k] = surf[sb + y * TS + x];
  }
  fresh(li);
  workgroupBarrier();
  let v = halo[(lid.y + 2u) * 20u + lid.x + 2u];
  var top = true;
  for (var dy = 0u; dy < 5u; dy++) {
    for (var dx = 0u; dx < 5u; dx++) {
      if (halo[(lid.y + dy) * 20u + lid.x + dx] > v) { top = false; }
    }
  }
  keep(li, select(-1.0, v, top), (by + lid.y) * TS + bx + lid.x);
  workgroupBarrier();
  gather(li);
  if (li == 0u) {
    let at = (j * 256u + wg.y * 16u + wg.x) * NPEAKS;
    for (var r = 0u; r < NPEAKS; r++) { blocks[at + r] = vec2u(bitcast<u32>(th[r]), ti[r]); }
    if (wg.x == 0u && wg.y == 0u) { atomicAdd(&dres[drag.at + W_TOPS], 1u); }
  }
}

// one tile a workgroup: the 256 blocks' bests merged; the tops and their flat indices into the tile's record
@compute @workgroup_size(256)
fn dragMerge(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wg.x;
  fresh(li);
  for (var r = 0u; r < NPEAKS; r++) {
    let b = blocks[(j * 256u + li) * NPEAKS + r];
    keep(li, bitcast<f32>(b.x), b.y);
  }
  workgroupBarrier();
  gather(li);
  if (li == 0u) {
    let at = drag.rec + (drag.t0 + j) * RECW;
    for (var r = 0u; r < NPEAKS; r++) {
      rec[at + r] = bitcast<u32>(th[r]);
      rec[at + 21u + r] = ti[r];
    }
    atomicAdd(&dres[drag.at + W_MERGE], 1u);
  }
}

// ---- the decisions of a tile (ev:308-313), on `across` in surf and the tops in its record

var<workgroup> most: array<f32, 256>;
var<workgroup> textures: atomic<u32>;

// a flat index's column or row folded into [-TILE / 2, TILE / 2) (ev:308)
fn fold(v: u32) -> i32 { return i32((v + STEP) % TS) - i32(STEP); }

@compute @workgroup_size(256)
fn dragDecide(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wg.x;
  let t = drag.t0 + j;
  let sb = j * TS * TS;
  let ob = drag.mapB + tileAt(t);
  if (li == 0u) { atomicStore(&textures, 0u); }
  workgroupBarrier();
  // the most of across (amax, ev:312) and the pixels of `here`'s tile over 2 tau (ev:310)
  var m = -3.0e38;
  var c = 0u;
  for (var p = li; p < TS * TS; p += 256u) {
    m = max(m, surf[sb + p]);
    if (abs(detail[ob + (p / TS) * W + p % TS]) > drag.thr2) { c += 1u; }
  }
  most[li] = m;
  atomicAdd(&textures, c);
  workgroupBarrier();
  for (var s = 128u; s > 0u; s = s / 2u) {
    if (li < s) { most[li] = max(most[li], most[li + s]); }
    workgroupBarrier();
  }
  if (li != 0u) { return; }
  let top = most[0];
  let count = atomicLoad(&textures);
  // the mean of a tile's 0s and 1s is exact in float32 (a sum under 2^24 times a power of two)
  let textured = f32(count) * (1.0 / f32(TS * TS)) >= drag.textured;
  let at = drag.rec + t * RECW;
  let first = bitcast<f32>(rec[at]);
  var judged = 0u;
  var dragged = 0u;
  for (var q = 0u; q < NPEAKS; q++) {
    let v = bitcast<f32>(rec[at + q]);
    let i = rec[at + 21u + q];
    let ix = i % TS;
    let iy = i / TS;
    let x = fold(ix);
    let y = fold(iy);
    // _pool(across, 1) at the peak's place: its circular 3 x 3
    var there = -3.0e38;
    for (var dy = 0u; dy < 3u; dy++) {
      for (var dx = 0u; dx < 3u; dx++) {
        there = max(there, surf[sb + ((iy + dy + TS - 1u) % TS) * TS + (ix + dx + TS - 1u) % TS]);
      }
    }
    let jd = textured && max(abs(x), abs(y)) >= 1 && v >= drag.peak;
    let bd = jd && div(there, top) < div(0.5 * v, first);
    rec[at + 3u + q] = bitcast<u32>(there);
    rec[at + 6u + q] = bitcast<u32>(f32(x));
    rec[at + 9u + q] = bitcast<u32>(f32(y));
    rec[at + 12u + q] = bitcast<u32>(select(0.0, 1.0, jd));
    rec[at + 15u + q] = bitcast<u32>(select(0.0, 1.0, bd));
    judged += select(0u, 1u, jd);
    dragged += select(0u, 1u, bd);
  }
  rec[at + 18u] = bitcast<u32>(select(0.0, 1.0, textured));
  rec[at + 19u] = bitcast<u32>(top);
  rec[at + 20u] = bitcast<u32>(f32(count));
  atomicAdd(&dres[drag.at + W_DRAGGED], dragged);
  atomicAdd(&dres[drag.at + W_JUDGED], judged);
  atomicAdd(&dres[drag.at + W_DECIDE], 1u);
}
