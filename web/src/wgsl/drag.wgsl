// `dragged` on the card (evaluate.dragged, ev:290-313; slice 6, step 7). Compiled after arithmetic.wgsl and fft.wgsl
// with N = 256. Each tile uses the same permutation, twiddles, Hann table and inverse scale as fft.wgsl.
// The forward and inverse column transforms share one workgroup. The detail maps (each output's channel mean
// less its 9 x 9 mean, ev:273-274) are made by gate.wgsl `gateDetail` into a ring of three slots.
//
// A call's 98 tiles go in pieces of one or more rows, or partial rows. Each tile's whole chain runs inside its piece,
// tile j of the piece in slot j of `sp` and `surf`, in this order (one dispatch each):
//   dragTexture            readings only: mark tiles with too few pixels of B over 2 tau
//   dragRowsAB             forward rows of A (before) and B (here) into sets 0 and 1
//   dragWithin, dragInverse  columns, normalized F(B) conj(F(A)), inverse columns then rows into surf (ev:282-283)
//   dragTops, dragMerge    the PEAKS highest points of `within` no point of its circular 5 x 5 exceeds (ev:307)
//   dragRowsC              forward rows of C (after) into set 0
//   dragAcross, dragInverse  reuse B for normalized F(C) conj(F(B)), keep its inverse in full for diagnostics
//   dragSpan               per 4,096 points of a tile: the most of `across`, the pixels of B over 2 tau and those of
//                          them that tell its motion (into `blocks`, free once the tops are merged)
//   dragDecide             the most of `across`, each peak's `there` (its circular 3 x 3), `textured`, judged, dragged
// In readings-only mode omit both correlations for a tile without enough texture,
// or the second alone if the first found no peak that can be judged. Only peaks reaching the threshold
// need full neighbourhood checks in live mode. Each pass confirms every tile.
// Each pass counts its workgroups into the call's words (drag.ts CALL_PASSES) so that the host refuses a call any pass
// of which did not run whole; dragDecide adds the call's dragged and judged peaks.
//
// Bindings past fft.wgsl's (0 to 11): 12 drag (uniform, a piece's entry), 13 detail (the ring), 14 sp (two spectra
// sets, 0 for A then C and each cross, 1 for B), 15 surf (one surface per tile), 16 blocks (each 32 x 32 block's tops),
// 17 rec (each call's tile records, drag.ts RECORD), 18 dres (the gate's results).

override GROUP: u32 = 14u;
const TS: u32 = 256u;       // evaluate.TILE
const TB: u32 = 129u;       // TILE / 2 + 1 bins a row
const PAIRS: u32 = 65u;     // the pairs of bins of a row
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
const W_SPAN: u32 = 9u;
const W_DRAGGED: u32 = 10u;
const W_JUDGED: u32 = 11u;
const W_TEXTURE: u32 = 12u;
// the parts of a tile dragSpan reads, of 4,096 points each
const SPANS: u32 = 16u;

// t0: the piece's first tile; count: its tiles; mapA, mapB, mapC: the ring slots (offsets in floats) of the outputs
// before, here and after; rec: the call's first record word; at: the call's first word in the results; thr2: 2 tau as
// float32; peak: float32(PEAK); textured: float32(TEXTURED)
// skipEmpty: zero for diagnostics, one for sparse live peaks, two for dense live peaks.
// bandX, bandY: highest source frequencies in bins, zero without a second reading. noise: what is added to the strength
// of a frequency before it is divided out (1e-9, as the reference has it: all count alike). unit: the pixels of its
// tile that tell a motion for which it counts once (0, as the reference has it: each motion counts once).
struct Drag {
  t0: u32, count: u32, mapA: u32, mapB: u32, mapC: u32, rec: u32, at: u32,
  thr2: f32, peak: f32, textured: f32, skipEmpty: u32, bandX: u32, bandY: u32, minimum: f32, noise: f32,
  unit: u32,
}

@group(0) @binding(12) var<uniform> drag: Drag;
@group(0) @binding(13) var<storage, read> detail: array<f32>;
@group(0) @binding(13) var<storage, read> detail4: array<vec4f>;
@group(0) @binding(14) var<storage, read_write> sp: array<vec4f>;
@group(0) @binding(15) var<storage, read_write> surf: array<f32>;
@group(0) @binding(15) var<storage, read_write> fours: array<vec4f>;  // the same, four points of a row a vector
@group(0) @binding(16) var<storage, read_write> blocks: array<vec2u>;
@group(0) @binding(17) var<storage, read_write> rec: array<u32>;
@group(0) @binding(18) var<storage, read_write> dres: array<atomic<u32>>;

override BOUNDED: bool = true;

// The last spare word of each block table carries a lower bound on
// the second surface's maximum. Only dragInverse uses the atomic view.
@group(0) @binding(16) var<storage, read_write> inverseWords: array<atomic<u32>>;

fn boundAt(j: u32) -> u32 { return ((j + 1u) * TS * NPEAKS - 1u) * 2u; }

fn writePair(slot: u32, v: vec2u) {
  atomicStore(&inverseWords[2u * slot], v.x);
  atomicStore(&inverseWords[2u * slot + 1u], v.y);
}

// where tile t starts in a detail map (W floats a row): unfold's order, row major
fn tileAt(t: u32) -> u32 { return (t / TCOLS) * STEP * W + (t % TCOLS) * STEP; }
// Store two pairs of columns side by side so both directions have
// nearby addresses. The pair containing Nyquist has a strip of its own.
fn pairAt(s: u32, j: u32, pair: u32, y: u32) -> u32 {
  // Keep one row of slots for short pieces. A wider piece fits both sets in the temporary picture.
  let offset = (s * max(GROUP, drag.count) + j) * TS * PAIRS;
  if (pair == PAIRS - 1u) { return offset + TS * (PAIRS - 1u) + y; }
  return offset + ((pair / 2u) * TS + y) * 2u + pair % 2u;
}

// a row of tile j of the map at `map`, windowed (b * win, win = hann[:, None] * hann, each product rounded, ev:280-282)
fn windowed(map: u32, y: u32, j: u32, x: u32) -> f32 {
  let z = batch.zero;
  return prod(detail[map + tileAt(drag.t0 + j) + y * W + x], prod(hannH[y], hannW[x], z), z);
}

// Lane p owns p, p + 64, p + 128 and p + 192. Reversing its eight
// bits gives the first slot. The other two input bits exchange the
// middle points. The final two stages return to the same lane.
fn tileTransform(li: u32, v: mat4x4f, inverse: bool) -> mat4x4f {
  let z = batch.zero;
  let half = twiddle(STEP, inverse).y;
  storeFour(reverseBits(li) >> 24u, 1u, halves(v[0], v[2], half, z), halves(v[1], v[3], half, z), 0u, inverse, z);
  workgroupBarrier();
  for (var m = 4u; m < LANES; m *= 4u) {
    let j = li & (m - 1u);
    let at = 4u * li - 3u * j;
    let k = j * (LANES / m);
    let w0 = twiddle(2u * k, inverse);
    let a = halves(lines[at], turn(lines[at + m], w0, z), half, z);
    let b = halves(lines[at + 2u * m], turn(lines[at + 3u * m], w0, z), half, z);
    storeFour(at, m, a, b, k, inverse, z);
    workgroupBarrier();
  }
  let w = twiddle(2u * li, inverse);
  let a = halves(lines[li], turn(lines[li + LANES], w, z), half, z);
  let b = halves(lines[li + 2u * LANES], turn(lines[li + 3u * LANES], w, z), half, z);
  let x = halves(a.a, turn(b.a, twiddle(li, inverse), z), half, z);
  let y = halves(a.b, turn(b.b, twiddle(li + LANES, inverse), z), half, z);
  return mat4x4f(x.a, y.a, x.b, y.b);
}

// two real rows in one transform: row y0 of `map0` as the real part, row y1 of `map1` as the imaginary; bins 0 .. TILE / 2
// of each (Z[k] + conj Z[-k]) / 2 and (Z[k] - conj Z[-k]) / 2i, into sets s0 and s1 (half the transforms of a row each).
// The second line holds the rows y0 + 1 and y1 + 1.
fn rowsOf(map0: u32, s0: u32, y0: u32, map1: u32, s1: u32, y1: u32, j: u32, li: u32) {
  let z = batch.zero;
  let sameRows = drag.skipEmpty != 0u && map0 == map1 && y0 == y1;
  var v: mat4x4f;
  for (var k = 0u; k < 4u; k++) {
    let x = li + k * LANES;
    let a = windowed(map0, y0, j, x);
    let b = windowed(map0, y0 + 1u, j, x);
    if (sameRows) { v[k] = vec4f(a, a, b, b); }
    else { v[k] = vec4f(a, windowed(map1, y1, j, x), b, windowed(map1, y1 + 1u, j, x)); }
  }
  // Forward rows also need the conjugate bins from other lanes.
  let values = tileTransform(li, v, false);
  for (var k = 0u; k < 4u; k++) { lines[li + k * LANES] = values[k]; }
  workgroupBarrier();
  for (var i = li; i < 2u * PAIRS; i += LANES) {
    let below = i % 2u;
    let k = i - below;
    let near = mat2x4f(lines[k], lines[k + 1u]);
    let far = mat2x4f(lines[(N - k) % N], lines[N - k - 1u]);
    let a = select(vec4f(near[0].xy, near[1].xy), vec4f(near[0].zw, near[1].zw), below == 1u);
    let b = select(vec4f(far[0].xy, far[1].xy), vec4f(far[0].zw, far[1].zw), below == 1u);
    sp[pairAt(s0, j, k / 2u, y0 + below)] = pin4(a + vec4f(b.x, -b.y, b.z, -b.w), z) * 0.5;
    sp[pairAt(s1, j, k / 2u, y1 + below)] = pin4(b.yxwz + vec4f(a.y, -a.x, a.w, -a.z), z) * 0.5;
  }
}

// A fresh marker replaces the previous call's count before any transform.
// Surviving tiles carry 0 for the first surface and 1 after the peak merge.
const NO_PEAK: u32 = 0xffffffffu;
var<workgroup> marker: u32;

fn stageOf(j: u32, li: u32, x: u32, counter: u32) -> u32 {
  if (drag.skipEmpty == 0u) { return 0u; }
  if (li == 0u) { marker = rec[drag.rec + (drag.t0 + j) * RECW + 20u]; }
  let stage = workgroupUniformLoad(&marker);
  if (stage == NO_PEAK && li == 0u && x == 0u) { atomicAdd(&dres[drag.at + counter], 1u); }
  return stage;
}

fn omit(j: u32, li: u32, x: u32, counter: u32) -> bool {
  return stageOf(j, li, x, counter) == NO_PEAK;
}

// The count divided by the tile area is exact in float32.
fn texturedTile(count: u32) -> bool {
  return f32(count) * (1.0 / f32(TS * TS)) >= drag.textured;
}

var<workgroup> textures: atomic<u32>;

// Four sets of 64 lanes each read 16 rows of the same 64-row strip.
// Once the tile has enough detail, the remaining pixels cannot change the test.
@compute @workgroup_size(256)
fn dragTexture(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let t = drag.t0 + wg.x;
  let base = (drag.mapB + tileAt(t)) / 4u + li % 64u;
  for (var part = 0u; part < 4u; part++) {
    let first = part * 64u + (li / 64u) * 16u;
    var count = vec4u(0u);
    for (var y = 0u; y < 16u; y++) {
      count += select(vec4u(0u), vec4u(1u), abs(detail4[base + (first + y) * (W / 4u)]) > vec4f(drag.thr2));
    }
    let total = count.x + count.y + count.z + count.w;
    if (total != 0u) { atomicAdd(&textures, total); }
    workgroupBarrier();
    if (li == 0u) { marker = select(NO_PEAK, 0u, texturedTile(atomicLoad(&textures))); }
    if (workgroupUniformLoad(&marker) == 0u) { break; }
  }
  if (li == 0u) {
    rec[drag.rec + t * RECW + 20u] = marker;
    atomicAdd(&dres[drag.at + W_TEXTURE], 1u);
  }
}

// two rows of A (into set 0) and of B (into set 1)
@compute @workgroup_size(64)
fn dragRowsAB(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (omit(wg.y, li, wg.x, W_ROWS_AB)) { return; }
  rowsOf(drag.mapA, 0u, 2u * wg.x, drag.mapB, 1u, 2u * wg.x, wg.y, li);
  if (li == 0u && wg.x == 0u) { atomicAdd(&dres[drag.at + W_ROWS_AB], 1u); }
}

// two rows of C and those TILE / 2 below them, into set 0
@compute @workgroup_size(64)
fn dragRowsC(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (omit(wg.y, li, wg.x, W_ROWS_C)) { return; }
  rowsOf(drag.mapC, 0u, 2u * wg.x, drag.mapC, 0u, 2u * wg.x + STEP, wg.y, li);
  if (li == 0u && wg.x == 0u) { atomicAdd(&dres[drag.at + W_ROWS_C], 1u); }
}

// A lane replaces only its own four input rows. The shared lines must
// be read in full before the next transform starts.
fn columns(s: u32, pair: u32, j: u32, li: u32) -> mat4x4f {
  var v: mat4x4f;
  for (var k = 0u; k < 4u; k++) { v[k] = sp[pairAt(s, j, pair, li + k * LANES)]; }
  return tileTransform(li, v, false);
}

fn storeColumns(s: u32, pair: u32, j: u32, li: u32, v: mat4x4f) {
  for (var k = 0u; k < 4u; k++) { sp[pairAt(s, j, pair, li + k * LANES)] = v[k]; }
}

// a frequency of F(fb) conj(F(fa)) over its strength
fn normalized(fa: vec2f, fb: vec2f, z: f32) -> vec2f {
  let c = cmul(fb, vec2f(fa.x, -fa.y), z);
  let mag = sqrt(prod(c.x, c.x, z) + prod(c.y, c.y, z)) + drag.noise;
  let inv = div(1.0, mag);
  return vec2f(prod(c.x, inv, z), prod(c.y, inv, z));
}

fn crossColumns(pair: u32, j: u32, li: u32, across: bool) {
  let z = batch.zero;
  // Keep B locally for the first correlation and in set 1 for the second.
  var bins: mat4x4f;
  if (!across) {
    bins = columns(1u, pair, j, li);
    storeColumns(1u, pair, j, li, bins);
    workgroupBarrier();
  }
  // Set 0 supplies A on the first call and C on the second.
  let other = columns(0u, pair, j, li);
  for (var k = 0u; k < 4u; k++) {
    let y = li + k * LANES;
    if (across) { bins[k] = sp[pairAt(1u, j, pair, y)]; }
    let fa = select(other[k], bins[k], across);
    let fb = select(bins[k], other[k], across);
    bins[k] = vec4f(normalized(fa.xy, fb.xy, z), normalized(fa.zw, fb.zw, z));
  }
  workgroupBarrier();
  storeColumns(0u, pair, j, li, tileTransform(li, bins, true));
  // After the second correlation B is no longer needed. Reuse its columns for the
  // part of that correlation below the Nyquist frequencies of the decoded picture.
  if (across && drag.bandX != 0u && 2u * pair <= drag.bandX) {
    workgroupBarrier();
    for (var k = 0u; k < 4u; k++) {
      let y = li + k * LANES;
      bins[k] = select(vec4f(0.0), bins[k], min(y, TS - y) <= drag.bandY);
    }
    storeColumns(1u, pair, j, li, tileTransform(li, bins, true));
  }
}

@compute @workgroup_size(64)
fn dragWithin(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32,
              @builtin(num_workgroups) groups: vec3u) {
  if (!omit(wg.y, li, wg.x, W_WITHIN)) {
    crossColumns(wg.x, wg.y, li, false);
    if (li == 0u && wg.x == 0u) { atomicAdd(&dres[drag.at + W_WITHIN], 1u); }
  }
  if (li == 0u && wg.x == 0u && groups.x == PAIRS) { atomicAdd(&dres[drag.at + W_COLS], 2u); }
}

@compute @workgroup_size(64)
fn dragAcross(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32,
              @builtin(num_workgroups) groups: vec3u) {
  if (!omit(wg.y, li, wg.x, W_ACROSS)) {
    crossColumns(wg.x, wg.y, li, true);
    if (li == 0u && wg.x == 0u) { atomicAdd(&dres[drag.at + W_ACROSS], 1u); }
  }
  if (li == 0u && wg.x == 0u && groups.x == PAIRS) { atomicAdd(&dres[drag.at + W_COLS], 1u); }
}

// bin k of row y of tile j's inverse columns as irfft reads it: bins TILE / 2 + 1 .. TILE - 1 the conjugates of bins
// TILE / 2 - 1 .. 1, bins 0 and TILE / 2 real (their imaginary parts give an imaginary output alone)
fn hermitian(s: u32, j: u32, y: u32, k: u32) -> vec2f {
  let x = select(N - k, k, k < TB);
  if (s == 1u && x > drag.bandX) { return vec2f(0.0); }
  let two = sp[pairAt(s, j, x / 2u, y)];
  let v = select(two.xy, two.zw, x % 2u == 1u);
  return select(vec2f(v.x, -v.y), v, k < TB) * select(vec2f(1.0, 1.0), vec2f(1.0, 0.0), k == 0u || k == STEP);
}

// the rows that the components of inverseRows' lines hold
fn fourRows(y: u32) -> vec4u { return vec4u(y, y + STEP, y + 1u, y + 1u + STEP); }

var<workgroup> possibleRow: atomic<u32>;

// Keep all three neighbourhoods even when their scores cannot change the maximum.
fn rowLimit(j: u32, y: u32, li: u32) -> f32 {
  if (li == 0u) {
    marker = atomicLoad(&inverseWords[boundAt(j)]);
    let at = drag.rec + (drag.t0 + j) * RECW;
    for (var q = 0u; q < NPEAKS; q++) {
      let row = rec[at + 21u + q] / TS;
      if (any((fourRows(y) + TS + 1u - row) % TS < vec4u(3u))) { marker = 0u; }
    }
  }
  return bitcast<f32>(workgroupUniformLoad(&marker));
}

// One transform gives the two real rows y and y + TILE / 2 of the inverse, the second line's the two below them.
fn inverseRows(s: u32, j: u32, y: u32, li: u32, threshold: f32) -> mat4x4f {
  var v: mat4x4f;
  for (var p = 0u; p < 4u; p++) {
    let k = li + p * LANES;
    let a = hermitian(s, j, y, k);
    let b = hermitian(s, j, y + STEP, k);
    let c = hermitian(s, j, y + 1u, k);
    let d = hermitian(s, j, y + 1u + STEP, k);
    v[p] = pin4(vec4f(a, c) + vec4f(-b.y, b.x, -d.y, d.x), batch.zero);
  }
  if (threshold > 0.0) {
    // 64 lanes, inverse scale 1/65536. The sum of the absolute
    // components bounds a line. Reserve one part in 1024 for rounding.
    let z = batch.zero;
    let a = sumTwo(abs(v[0]), abs(v[1]), z);
    let b = sumTwo(abs(v[2]), abs(v[3]), z);
    let t = sumTwo(a, b, z);
    if (max(padd(t.x, t.y, z), padd(t.z, t.w, z)) >= pmul(threshold, 1023.0, z)) {
      atomicStore(&possibleRow, 1u);
    }
    workgroupBarrier();
    if (li == 0u) { marker = atomicLoad(&possibleRow); }
    if (workgroupUniformLoad(&marker) == 0u) { return mat4x4f(); }
  }
  return tileTransform(li, v, true);
}

var<workgroup> bandMax: array<vec2f, 64>;

// Each workgroup's four rows keep two maxima, outside and inside the same circular 3 by 3
// as dragDecide. The first correlation has merged its blocks. dragSpan uses slot 0.
fn bandRows(j: u32, y: u32, li: u32) {
  workgroupBarrier();
  let values = inverseRows(1u, j, y, li, 0.0);
  let peak = rec[drag.rec + (drag.t0 + j) * RECW + 21u];
  let rows = (fourRows(y) + TS + 1u - peak / TS) % TS;
  var best = vec2f(0.0);
  for (var k = 0u; k < 4u; k++) {
    let i = li + k * LANES;
    let near = (i + TS + 1u - peak % TS) % TS < 3u;
    for (var e = 0u; e < 4u; e++) {
      let v = vec2f(values[k][e], 0.0);
      best = max(best, select(v, v.yx, near && rows[e] < 3u));
    }
  }
  bandMax[li] = best;
  workgroupBarrier();
  for (var s = LANES / 2u; s > 0u; s = s / 2u) {
    if (li < s) { bandMax[li] = max(bandMax[li], bandMax[li + s]); }
    workgroupBarrier();
  }
  if (li == 0u) {
    writePair((j * TS + y) * NPEAKS + 1u, bitcast<vec2u>(bandMax[0]));
  }
}

// On the second surface the only consumers are the global maximum
// and three circular 3 by 3 neighbourhoods. The first 16 rows
// hold one maximum per lane. The next nine hold three rows per peak.
const MAX_ROWS: u32 = TS / 16u;

fn savedRow(q: u32, dy: u32) -> u32 { return MAX_ROWS + 3u * q + dy; }

fn scaled(v: f32) -> f32 { return prod(v, batch.scale, batch.zero); }

fn saveAcross(j: u32, y: u32, li: u32, values: mat4x4f) -> f32 {
  let sb = j * TS * TS;
  let at = drag.rec + (drag.t0 + j) * RECW;
  // A positive inverse scale preserves the order.
  let h = max(max(values[0], values[1]), max(values[2], values[3]));
  let high = scaled(max(max(h.x, h.y), max(h.z, h.w)));
  surf[sb + (y / 2u) * LANES + li] = high;
  for (var q = 0u; q < NPEAKS; q++) {
    let centre = rec[at + 21u + q] / TS;
    let dy = (fourRows(y) + TS + 1u - centre) % TS;
    for (var e = 0u; e < 4u; e++) {
      if (dy[e] >= 3u) { continue; }
      let offset = sb + savedRow(q, dy[e]) * TS;
      for (var k = 0u; k < 4u; k++) {
        surf[offset + k * LANES + li] = scaled(values[k][e]);
      }
    }
  }
  return high;
}

// Each of 64 lanes owns 16 points. Keep a bit if any could contribute a peak.
var<workgroup> activeLanes: array<atomic<u32>, 2>;

// Slots 0 to 63 hold the winners. Keep the flags separate while other groups still read neighbouring rows.
fn laneMaskAt(j: u32, group: u32) -> u32 {
  return (j * TS + 64u + group) * NPEAKS;
}

fn recordLanes(j: u32, group: u32, li: u32, possible: bool) {
  if (possible) { atomicOr(&activeLanes[li / 32u], 1u << (li % 32u)); }
  workgroupBarrier();
  if (li == 0u) {
    writePair(laneMaskAt(j, group), vec2u(atomicLoad(&activeLanes[0]), atomicLoad(&activeLanes[1])));
  }
}

@compute @workgroup_size(64)
fn dragInverse(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32,
               @builtin(num_workgroups) groups: vec3u) {
  if (drag.skipEmpty != 0u && groups.x != TS / 4u) { return; }
  let stage = stageOf(wg.y, li, wg.x, W_INVERSE);
  if (stage == NO_PEAK) { return; }
  let j = wg.y;
  var group = wg.x;
  var threshold = 0.0;
  if (BOUNDED && drag.skipEmpty == 1u) {
    threshold = drag.peak;
    if (stage == 1u) {
      // Try the rows beside zero first, in both directions. A late
      // maximum only costs work. No group waits for another.
      group = select(wg.x / 2u, TS / 4u - 1u - wg.x / 2u, wg.x % 2u != 0u);
      threshold = rowLimit(j, 2u * group, li);
    }
  }
  let y = 2u * group;
  let values = inverseRows(0u, j, y, li, threshold);
  if (stage == 1u) {
    let high = saveAcross(j, y, li, values);
    if (BOUNDED && drag.skipEmpty == 1u && high >= 0.01) {
      atomicMax(&inverseWords[boundAt(j)], bitcast<u32>(high));
    }
  } else {
    let rows = j * TS + fourRows(y);
    // The positive scale preserves order. An inactive lane need not overwrite its 16 old samples.
    let maximum = max(max(values[0], values[1]), max(values[2], values[3]));
    let possible = scaled(max(max(maximum.x, maximum.y), max(maximum.z, maximum.w))) >= drag.peak;
    if (drag.skipEmpty != 1u || possible) {
      for (var k = 0u; k < 4u; k++) {
        let i = li + k * LANES;
        for (var e = 0u; e < 4u; e++) { surf[rows[e] * TS + i] = scaled(values[k][e]); }
      }
    }
    if (drag.skipEmpty == 1u) { recordLanes(j, wg.x, li, possible); }
  }
  if (drag.bandX != 0u) { bandRows(j, y, li); }
  if (li == 0u && y == 0u) { atomicAdd(&dres[drag.at + W_INVERSE], 1u); }
}

// ---- the tops of `within` (ev:307): a point is a top when no point of its circular 5 x 5 exceeds it (it equals
// _pool(within, 2)); the PEAKS highest, a point that is no top counting as -1, equal heights the lower flat index first

// a block of 32 x 32 points with two rows and a vector around it
var<workgroup> halo: array<vec4f, 360>;
var<workgroup> picks: array<vec2u, 768>;

fn above(a: vec2u, b: vec2u) -> bool {
  let v = bitcast<f32>(a.x);
  let u = bitcast<f32>(b.x);
  return v > u || (v == u && a.y < b.y);
}

// Both triples are sorted. Each winner exposes the next member of its own triple.
fn gather(li: u32, lanes: u32, keep: u32) {
  let a = li * NPEAKS;
  for (var s = lanes / 2u; s >= keep; s = s / 2u) {
    if (li < s) {
      let b = (li + s) * NPEAKS;
      let a0 = picks[a];
      let a1 = picks[a + 1u];
      let a2 = picks[a + 2u];
      let b0 = picks[b];
      let b1 = picks[b + 1u];
      let b2 = picks[b + 2u];
      let firstA = above(a0, b0);
      let headA = select(a0, a1, firstA);
      let headB = select(b1, b0, firstA);
      let nextA = select(a1, a2, firstA);
      let nextB = select(b2, b1, firstA);
      let secondA = above(headA, headB);
      let left = select(headA, nextA, secondA);
      let right = select(nextB, headB, secondA);
      picks[a] = select(b0, a0, firstA);
      picks[a + 1u] = select(headB, headA, secondA);
      picks[a + 2u] = select(right, left, above(left, right));
    }
    workgroupBarrier();
  }
}

// k addresses four consecutive columns. Their inverse lanes are 4k .. 4k + 3 modulo 64.
fn adjacent(j: u32, y: u32, k: u32) -> vec4f {
  let group = (y % STEP) / 2u;
  let mask = blocks[laneMaskAt(j, group)][(k / 8u) % 2u] >> (4u * (k % 8u));
  return select(vec4f(-1.0), fours[(j * TS + y) * LANES + k], (vec4u(mask) & vec4u(1u, 2u, 4u, 8u)) != vec4u(0u));
}

// Five consecutive samples always fit two adjacent aligned vectors.
fn localMaximum(j: u32, x: u32, y: u32, value: f32) -> bool {
  let start = (x + TS - 2u) % TS;
  let k = start / 4u;
  var a = vec4f(-1.0);
  var b = a;
  for (var dy = 0u; dy < 5u; dy++) {
    let row = (y + dy + TS - 2u) % TS;
    a = max(a, adjacent(j, row, k));
    b = max(b, adjacent(j, row, (k + 1u) % LANES));
  }
  let r = start % 4u;
  let high = select(b, a, vec4u(0u, 1u, 2u, 3u) >= vec4u(r));
  return all(high <= vec4f(value)) && b[r] <= value;
}

// Eight groups per tile, each handling eight inverse groups. The 32 lanes assigned to an
// inverse group inspect two bits each. A score below the threshold cannot suppress any eligible peak.
fn sparseTops(j: u32, index: u32, lane: u32) {
  let group = index * 8u + lane % 8u;
  let flagged = blocks[laneMaskAt(j, group)];
  let rows = fourRows(2u * group);
  let sb = j * TS * TS;
  let empty = vec2u(bitcast<u32>(-1.0f), 0u);
  var best = array<vec2u, 3>(empty, empty, empty);
  let first = 2u * (lane / 8u);
  let word = first / 32u;
  let shift = first % 32u;
  var bits = flagged[word] & (3u << shift);
  while (bits != 0u) {
    let li = 32u * word + countTrailingZeros(bits);
    bits &= bits - 1u;
    for (var k = 0u; k < 4u; k++) {
      let x = li + k * LANES;
      for (var e = 0u; e < 4u; e++) {
        let y = rows[e];
        let i = y * TS + x;
        let h = fours[(sb + i) / 4u][x % 4u];
        let v = vec2u(bitcast<u32>(h), i);
        if (h >= drag.peak && above(v, best[2]) && localMaximum(j, x, y, h)) {
          best[2] = v;
          if (above(best[2], best[1])) { best = array<vec2u, 3>(best[0], best[2], best[1]); }
          if (above(best[1], best[0])) { best = array<vec2u, 3>(best[1], best[0], best[2]); }
        }
      }
    }
  }
  for (var r = 0u; r < NPEAKS; r++) { picks[lane * NPEAKS + r] = best[r]; }
  workgroupBarrier();
  gather(lane, 256u, 8u);
  if (lane < 8u) {
    let out = (j * TS + group) * NPEAKS;
    for (var r = 0u; r < NPEAKS; r++) { blocks[out + r] = picks[lane * NPEAKS + r]; }
  }
}

// Diagnostics still check all 8 by 8 blocks, four adjacent points of a row per lane.
@compute @workgroup_size(8, 32)
fn dragTops(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u,
            @builtin(local_invocation_index) li: u32, @builtin(num_workgroups) groups: vec3u) {
  if (drag.skipEmpty != 0u && (groups.x != 8u || groups.y != select(8u, 1u, drag.skipEmpty == 1u))) { return; }
  if (omit(wg.z, li, wg.x | wg.y, W_TOPS)) { return; }
  let j = wg.z;
  if (drag.skipEmpty == 1u) {
    sparseTops(j, wg.x, li);
    if (li == 0u && wg.x == 0u) { atomicAdd(&dres[drag.at + W_TOPS], 1u); }
    return;
  }
  let bx = wg.x * 8u;
  let by = wg.y * 32u;
  for (var k = li; k < 360u; k += 256u) {
    let y = (by + k / 10u + TS - 2u) % TS;
    halo[k] = fours[((j * TS + y) * TS + 4u * ((bx + k % 10u + TS / 4u - 1u) % (TS / 4u))) / 4u];
  }
  workgroupBarrier();
  // the most of the five rows in each column, then of each point's five columns
  var a = vec4f(-3.0e38);
  var b = a;
  var c = a;
  for (var dy = 0u; dy < 5u; dy++) {
    let at = (lid.y + dy) * 10u + lid.x;
    a = max(a, halo[at]);
    b = max(b, halo[at + 1u]);
    c = max(c, halo[at + 2u]);
  }
  let near = max(max(max(vec4f(a.zw, b.xy), vec4f(a.w, b.xyz)), b), max(vec4f(b.yzw, c.x), vec4f(b.zw, c.xy)));
  let own = halo[(lid.y + 2u) * 10u + lid.x + 1u];
  let heights = select(own, vec4f(-1.0), own < near);
  var best = array<vec2u, 3>();
  for (var r = 0u; r < NPEAKS; r++) { best[r] = vec2u(bitcast<u32>(-3.0e38f), 0xffffffffu); }
  for (var e = 0u; e < 4u; e++) {
    let v = vec2u(bitcast<u32>(heights[e]), (by + lid.y) * TS + 4u * (bx + lid.x) + e);
    if (above(v, best[2])) { best[2] = v; }
    if (above(best[2], best[1])) { best = array<vec2u, 3>(best[0], best[2], best[1]); }
    if (above(best[1], best[0])) { best = array<vec2u, 3>(best[1], best[0], best[2]); }
  }
  for (var r = 0u; r < NPEAKS; r++) { picks[li * NPEAKS + r] = best[r]; }
  workgroupBarrier();
  gather(li, 256u, 1u);
  if (li == 0u) {
    let at = (j * 256u + wg.y * 8u + wg.x) * NPEAKS;
    for (var r = 0u; r < NPEAKS; r++) { blocks[at + r] = picks[r]; }
    if (wg.x == 0u && wg.y == 0u) { atomicAdd(&dres[drag.at + W_TOPS], 1u); }
  }
}

// one tile a workgroup: the 64 blocks' bests merged; the tops and their flat indices into the tile's record
@compute @workgroup_size(64)
fn dragMerge(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (omit(wg.x, li, 0u, W_MERGE)) { return; }
  let j = wg.x;
  for (var r = 0u; r < NPEAKS; r++) {
    picks[li * NPEAKS + r] = blocks[(j * 256u + li) * NPEAKS + r];
  }
  workgroupBarrier();
  gather(li, 64u, 1u);
  if (li == 0u) {
    let at = drag.rec + (drag.t0 + j) * RECW;
    var possible = false;
    for (var r = 0u; r < NPEAKS; r++) {
      rec[at + r] = picks[r].x;
      rec[at + 21u + r] = picks[r].y;
      possible = possible || (picks[r].y != 0u && bitcast<f32>(picks[r].x) >= drag.peak);
    }
    if (drag.skipEmpty == 1u) { blocks[boundAt(j) / 2u] = vec2u(0u); }
    rec[at + 20u] = select(NO_PEAK, 1u, possible);
    atomicAdd(&dres[drag.at + W_MERGE], 1u);
  }
}

// ---- the decisions of a tile (ev:308-313), on `across` in surf and the tops in its record

var<workgroup> most: array<f32, 128>;

// a flat index's column or row folded into [-TILE / 2, TILE / 2) (ev:308)
fn fold(v: u32) -> i32 { return i32((v + STEP) % TS) - i32(STEP); }

// Four adjacent samples, wrapping only within this tile.
fn detailAlong(ob: u32, xy: vec2u) -> vec4f {
  let row = (ob + xy.y * W) / 4u;
  let at = xy.x / 4u;
  let a = detail4[row + at];
  let shift = xy.x % 4u;
  if (shift == 0u) { return a; }
  let b = detail4[row + (at + 1u) % (TS / 4u)];
  switch shift {
    case 1u: { return vec4f(a.yzw, b.x); }
    case 2u: { return vec4f(a.zw, b.xy); }
    default: { return vec4f(a.w, b.xyz); }
  }
}

// Each half-word can hold all 4096 samples in the group. The upper one counts
// only details that change by more than half their strength along the motion.
fn detailCounts(d: vec4f, before: vec4f) -> vec4u {
  let a = abs(d);
  let tells = 2.0 * abs(d - before) > a;
  return select(vec4u(0u), select(vec4u(1u), vec4u(0x10001u), tells), a > vec4f(drag.thr2));
}

const REACH: i32 = 8;

@compute @workgroup_size(128)
fn dragSpan(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (omit(wg.y, li, wg.x, W_SPAN)) { return; }
  let j = wg.y;
  let sb = j * TS * TS;
  let ob = drag.mapB + tileAt(drag.t0 + j);
  // The strongest peak away from the origin gives the direction.
  var way = 0u;
  for (var r = 0u; r < NPEAKS; r++) { way = select(way, rec[drag.rec + (drag.t0 + j) * RECW + 21u + r], way == 0u); }
  let v = vec2i(fold(way % TS), fold(way / TS));
  let delta = v * REACH / max(max(abs(v.x), abs(v.y)), 1);
  var m = -3.0e38;
  let extent = select(4096u, TS, drag.skipEmpty != 0u);
  for (var i = li; i < extent / 4u; i += 128u) {
    let t = fours[(sb + wg.x * extent) / 4u + i];
    m = max(m, max(max(t.x, t.y), max(t.z, t.w)));
  }
  let col = (li % 64u) * 4u;
  var touched = vec4u(0u);
  if (delta.y != 0) {
    // Start chains on the first g rows of each 8g rows, g the largest power of two
    // dividing the step. The odd step in units of g visits each of eight residues once.
    let mask = (1u << countTrailingZeros(u32(abs(delta.y)))) - 1u;
    let row = wg.x * 2u + li / 64u;
    let y = (row & mask) + (row & ~mask) * 8u;
    var xy = vec2u(col, y);
    var before = detail4[(ob + y * W + col) / 4u];
    let stride = vec2u(vec2i(i32(TS)) + delta);
    for (var k = 0u; k < 8u; k++) {
      xy = (xy + stride) % vec2u(TS);
      let d = detailAlong(ob, xy);
      touched += detailCounts(d, before);
      before = d;
    }
  } else {
    // A horizontal step of zero or eight pixels keeps both reads aligned.
    let back = u32(i32(TS + col) - delta.x) % TS;
    for (var k = 0u; k < 16u; k += 2u) {
      let y = wg.x * 16u + li / 64u + k;
      let row = (ob + y * W) / 4u;
      touched += detailCounts(detail4[row + col / 4u], detail4[row + back / 4u]);
    }
  }
  let c = dot(touched, vec4u(1u));
  most[li] = m;
  if (c != 0u) { atomicAdd(&textures, c); }
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 2u) {
    if (li < s) { most[li] = max(max(most[li], most[li + s]), max(most[li + 2u * s], most[li + 3u * s])); }
    workgroupBarrier();
  }
  if (li == 0u) {
    blocks[(j * 256u + wg.x) * NPEAKS] = vec2u(bitcast<u32>(max(most[0], most[1])), atomicLoad(&textures));
    if (wg.x == 0u) { atomicAdd(&dres[drag.at + W_SPAN], 1u); }
  }
}

// Filtering broadens the peak. A tie or a shoulder leaves the original verdict in place.
fn continuedInBand(j: u32) -> bool {
  var peaks = vec2f(0.0);
  for (var y = 0u; y < STEP; y += 2u) {
    peaks = max(peaks, bitcast<vec2f>(blocks[(j * TS + y) * NPEAKS + 1u]));
  }
  return peaks.y > peaks.x && peaks.y >= drag.minimum;
}

@compute @workgroup_size(1)
fn dragDecide(@builtin(workgroup_id) wg: vec3u) {
  if (omit(wg.x, 0u, 0u, W_DECIDE)) { return; }
  let j = wg.x;
  let t = drag.t0 + j;
  let sb = j * TS * TS;
  var top = -3.0e38;
  var count = 0u;
  var tell = 0u;
  for (var b = 0u; b < SPANS; b++) {
    let v = blocks[(j * 256u + b) * NPEAKS];
    top = max(top, bitcast<f32>(v.x));
    count += v.y & 0xffffu;
    tell += v.y >> 16u;
  }
  let textured = texturedTile(count);
  let at = drag.rec + t * RECW;
  let first = bitcast<f32>(rec[at]);
  let weight = select(1u, (tell + drag.unit / 2u) / max(drag.unit, 1u), drag.unit != 0u);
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
      let row = select((iy + dy + TS - 1u) % TS, savedRow(q, dy), drag.skipEmpty != 0u);
      for (var dx = 0u; dx < 3u; dx++) {
        there = max(there, surf[sb + row * TS + (ix + dx + TS - 1u) % TS]);
      }
    }
    let jd = textured && max(abs(x), abs(y)) >= 1 && v >= drag.peak;
    let disputed = jd && div(there, top) < div(0.5 * v, first);
    let single = q == 0u && bitcast<f32>(rec[at + 1u]) < drag.peak;
    let bd = disputed && !(single && drag.bandX != 0u && continuedInBand(j));
    rec[at + 3u + q] = bitcast<u32>(there);
    rec[at + 6u + q] = bitcast<u32>(f32(x));
    rec[at + 9u + q] = bitcast<u32>(f32(y));
    rec[at + 12u + q] = bitcast<u32>(select(0.0, 1.0, jd));
    rec[at + 15u + q] = bitcast<u32>(select(0.0, 1.0, bd));
    judged += select(0u, weight, jd);
    dragged += select(0u, weight, bd);
  }
  rec[at + 18u] = bitcast<u32>(select(0.0, 1.0, textured));
  rec[at + 19u] = bitcast<u32>(top);
  rec[at + 20u] = bitcast<u32>(f32(count));
  atomicAdd(&dres[drag.at + W_DRAGGED], dragged);
  atomicAdd(&dres[drag.at + W_JUDGED], judged);
  atomicAdd(&dres[drag.at + W_DECIDE], 1u);
}
