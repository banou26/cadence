// The readings of a pair's candidates and what _pairs and _noise count on them (spec 4.7, 4.8, 4.10): at every point
// (every other row and column) the interval residual r of frame a against frame b's 3 x 3 range read bilinear at the
// candidate's place, the 3 x 3 mean read there, and whether the place lies inside. Candidates share a table
// of the 3 x 3 ranges of frame b (packed f16) and, in decisive, its means (f32).
// The identity reads at the host's positions (to the bit); a moving candidate at float32 places.
// energies: each cell's Geman-McClure energy under each candidate and the count of points of every pattern of the
// cover's c_k; decisive: tracks._decisive on the candidates kept, its mask, supports and cells' counts.
// rbest: _noise's first cover step of a pick and the residual under the seed that explains each cell best.
//
// (pin1, step 5) Pinned: every f32 + - * is one named function of arithmetic.wgsl, rounded alone behind the barrier in
// the order written before: the places (pmul, padd; whole numbers by wholeP), the bilinear read by biP and mix4P (its
// three fused multiply-adds by fmaP: the reference's kernel fuses them), the residual, the energies' r^2 / (1 + q^2)
// by divCR (correctly rounded, as CUDA divides) and their sums, decisive's differences and sums of squares, rbest's
// sums, and the means around a point by divOdd (a whole count of 4, 6 or 9: correctly rounded, in integers). The luma is
// lumaP and halfP. The zero is `pair.zero` (binding 0, byte 40), written by the host as the bits of +0
// (src/seeds/index.ts pairUniform); prepRange and prepAround read it too, so the host binds the pair's uniform to them.

// Compile the direct read separately so a full candidate list keeps its smaller kernel.
override DIRECT_RANGE: bool = false;
const PW: u32 = 960u;
const PH: u32 = 540u;
const CW: u32 = 240u;
const CELLS: u32 = 32400u;

struct Pair {
  k: u32, kept: u32, cells: u32, reuseIdentity: u32,
  t1: f32, t2: f32, tt: f32, inv: f32,          // f32(tau), f32(2 tau), f32(tau tau), f32(1 / tau)
  told: f32, four: f32, zero: f32, one: f32,    // f32((4 + 32 / 9) tau tau), f32(4 / 255), 0, 1 (an invalid r in _noise)
  t3: f32, r0: u32, r1: u32, p3: u32,           // f32(3 tau) (_noise's ok); the band of cell rows a job covers
}
// a candidate as align.wgsl holds a job: (a, b, tx, c), (d, ty, model, bit); model 0 the identity, 1 a translation
// (read at x + f32(960 tx)), 2 a similarity
struct Cand { six0: vec4f, six1: vec4f }
// alive: the candidates of this pass (indices into list); kept: of them (positions in alive) those decisive reads
struct Cands { list: array<Cand, 13>, kept: array<u32, 16>, alive: array<u32, 16> }

@group(0) @binding(0) var<uniform> pair: Pair;
@group(0) @binding(1) var<storage, read> a: array<u32>;
@group(0) @binding(2) var<storage, read> b: array<u32>;
@group(0) @binding(3) var<storage, read> xs: array<f32>;             // the identity's positions, columns then rows
@group(0) @binding(4) var<storage, read> cands: Cands;              // the pair's candidates, and those kept (decisive)
@group(0) @binding(5) var<storage, read_write> aroundB: array<u32>; // packed f16 (lo, hi) or, for decisive only, f32 mean bits
@group(0) @binding(6) var<storage, read_write> energy: array<f32>;   // candidate, cell
@group(0) @binding(7) var<storage, read_write> counts: array<atomic<u32>>;   // energies: 2^k; decisive and rbest: one a candidate
@group(0) @binding(8) var<storage, read_write> mask: array<u32>;     // energies and decisive: packed matches and winner per point. rbest: the map
@group(0) @binding(9) var<storage, read_write> cells: array<u32>;    // decisive: candidate, cell: points decisive (0 .. 16)

// Four adjacent centres share the six columns of their 3 x 3 neighbourhoods.
// Luma is nonnegative. Its half bits have the same order as its values, including subnormals.
fn wordB(x: u32, y: u32, z: f32) -> u32 {
  let i = y * (W / 2u) + x;
  if (FULL_LUMA) {
    return halfP(bitcast<f32>(b[2u * i]), z) | (halfP(bitcast<f32>(b[2u * i + 1u]), z) << 16u);
  }
  return b[i];
}

fn prepare(g: vec3u, mean: bool) {
  let z = pair.zero;
  let width = W / 2u;
  let x = 2u * g.x;
  if (x >= width || g.y >= H) { return; }
  let left = x == 0u;
  let tail = W % 4u != 0u && x + 1u == width;
  let right = x + 2u >= width;
  let first = max(g.y, 1u) - 1u;
  let last = min(g.y + 1u, H - 1u);
  var lo = vec4u(0x7bffu);
  var hi = vec4u(0u);
  var s = vec4f(z);
  for (var y = first; y <= last; y++) {
    let b = wordB(x, y, z);
    let c = wordB(select(x + 1u, x, tail), y, z);
    let a = wordB(max(x, 1u) - 1u, y, z) >> 16u;
    let d = wordB(min(x + 2u, width - 1u), y, z) & 0xffffu;
    let ll = b & 0xffffu;
    let lr = b >> 16u;
    let rl = c & 0xffffu;
    let rr = c >> 16u;
    let sides = vec4u(a, rl, lr, d);
    let lows = vec2u(min(ll, lr), min(rl, rr));
    let highs = vec2u(max(ll, lr), max(rl, rr));
    lo = min(lo, min(sides, lows.xxyy));
    hi = max(hi, max(sides, highs.xxyy));
    if (mean) {
      let bc = vec4f(unpack2x16float(b), unpack2x16float(c));
      let ad = unpack2x16float(a | (d << 16u));
      s = vec4f(padd(s.x, select(ad.x, 0.0, left), z), padd(s.y, bc.x, z), padd(s.z, bc.y, z), padd(s.w, bc.z, z));
      s = pin4(s + bc, z);
      s = pin4(s + vec4f(bc.y, select(bc.z, 0.0, tail), bc.w, select(ad.y, 0.0, right)), z);
    }
  }
  let i = g.y * W + 2u * x;
  if (!mean) {
    let ranges = lo | (hi << vec4u(16u));
    aroundB[i] = ranges.x;
    aroundB[i + 1u] = ranges.y;
    if (tail) { return; }
    aroundB[i + 2u] = ranges.z;
    aroundB[i + 3u] = ranges.w;
  } else {
    let h = last - first + 1u;
    if (h == 3u && !left && !right) {
      aroundB[i] = bitcast<u32>(divOdd(s.x, 9u));
      aroundB[i + 1u] = bitcast<u32>(divOdd(s.y, 9u));
      aroundB[i + 2u] = bitcast<u32>(divOdd(s.z, 9u));
      aroundB[i + 3u] = bitcast<u32>(divOdd(s.w, 9u));
      return;
    }
    aroundB[i] = bitcast<u32>(divOdd(s.x, h * select(3u, 2u, left)));
    aroundB[i + 1u] = bitcast<u32>(divOdd(s.y, h * select(3u, 2u, tail)));
    if (tail) { return; }
    aroundB[i + 2u] = bitcast<u32>(divOdd(s.z, h * 3u));
    aroundB[i + 3u] = bitcast<u32>(divOdd(s.w, h * select(3u, 2u, right)));
  }
}

@compute @workgroup_size(8, 16)
fn prepRange(@builtin(global_invocation_id) g: vec3u) { prepare(g, false); }

@compute @workgroup_size(8, 16)
fn prepAround(@builtin(global_invocation_id) g: vec3u) { prepare(g, true); }

struct Place { sx: f32, sy: f32, valid: bool }

fn placeOf(k: u32, x: u32, y: u32) -> Place {
  let c = cands.list[k];
  let model = u32(c.six1.z);
  let z = pair.zero;
  var sx = 0.0;
  var sy = 0.0;
  var valid = true;
  if (model == 0u) {
    sx = xs[x];
    sy = xs[W + y];
  } else {
    if (model == 1u) {
      sx = padd(wholeP(x, z), pmul(960.0, c.six0.z, z), z);
      sy = padd(wholeP(y, z), pmul(960.0, c.six1.y, z), z);
    } else {
      // 1 / 960 as its f32's bits (Math.fround(1 / 960)), not a constant expression the compiler rounds
      let inv = bitcast<f32>(0x3a888889u);
      let u = pmul(padd(wholeP(x, z), -959.5, z), inv, z);
      let v = pmul(padd(wholeP(y, z), -539.5, z), inv, z);
      let up = padd(padd(pmul(c.six0.x, u, z), pmul(c.six0.y, v, z), z), c.six0.z, z);
      let vp = padd(padd(pmul(c.six0.w, u, z), pmul(c.six1.x, v, z), z), c.six1.y, z);
      sx = padd(pmul(960.0, up, z), 959.5, z);
      sy = padd(pmul(960.0, vp, z), 539.5, z);
    }
    let right = wholeP(W - 1u, z);
    let bottom = wholeP(H - 1u, z);
    valid = sx >= 0.0 && sx <= right && sy >= 0.0 && sy <= bottom;
    sx = clamp(sx, 0.0, right);
    sy = clamp(sy, 0.0, bottom);
  }
  return Place(sx, sy, valid);
}

fn preparedRange(pl: Place, a: f32) -> f32 {
  let z = pair.zero;
  let b = biP(pl.sx, pl.sy, z);
  let i00 = b.y0 * W + b.x0;
  let i10 = b.y0 * W + b.x1;
  let i01 = b.y1 * W + b.x0;
  let i11 = b.y1 * W + b.x1;
  let nw = unpack2x16float(aroundB[i00]);
  let ne = unpack2x16float(aroundB[i10]);
  let sw = unpack2x16float(aroundB[i01]);
  let se = unpack2x16float(aroundB[i11]);
  let lo = mix4P(b, nw.x, ne.x, sw.x, se.x, z);
  let hi = mix4P(b, nw.y, ne.y, sw.y, se.y, z);
  // at most one of the two terms is not 0 (lo <= hi), so the sum is exact
  return padd(max(padd(lo, -a, z), 0.0), max(padd(a, -hi, z), 0.0), z);
}

// Each group takes as many whole cells as fit, one lane per candidate and cell.
// Keep the 16 inside-and-within-tau bits alongside the energy until the cell's minimum is known.
var<workgroup> costs: array<f32, 256>;
var<workgroup> matches: array<u32, 256>;
var<workgroup> unfiltered: array<u32, 256>;
var<workgroup> table: array<atomic<u32>, 512>;

// One four by four cell per lane when only the moving reading is new.
// Keep the original proof bits. Only the cover histogram applies the energy test.
fn countDirect(cell: u32, moving: f32, hits: u32, valid: u32) -> u32 {
  let still = energy[cell];
  var identity = 0u;
  for (var p = 0u; p < 16u; p++) {
    let index = (4u * (cell / CW) + p / 4u) * PW + 4u * (cell % CW) + p % 4u;
    identity |= (mask[index] & 1u) << p;
    mask[index] = 0x2000u | ((identity >> p) & 1u) | (((hits >> p) & 1u) << 1u) | (((valid >> p) & 1u) << 14u);
  }
  let limit = pmul(2.0, min(still, moving), pair.zero);
  let a = select(0u, identity, still <= limit);
  let b = select(0u, hits, moving <= limit);
  let both = countOneBits(a & b);
  let left = countOneBits(a) - both;
  let right = countOneBits(b) - both;
  let neither = 16u - both - left - right;
  return neither | (left << 8u) | (right << 16u) | (both << 24u);
}

@compute @workgroup_size(256)
fn energies(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let span = select(256u / pair.k, 256u, DIRECT_RANGE);
  let start = pair.r0 * CW + wg.x * span;
  let size = min(span, pair.r1 * CW - start);
  let slot = select(li / span, 1u, DIRECT_RANGE);
  let c = li % span;
  let small = !DIRECT_RANGE && pair.k <= 9u;
  if (small) {
    for (var p = li; p < (1u << pair.k); p += 256u) { atomicStore(&table[p], 0u); }
  }
  if (pair.reuseIdentity != 0u && slot == 0u && c < size) {
    // Slot zero stays the identity through refinement. Its cell energy
    // survives, as does each unfiltered match bit in the point mask.
    costs[li] = energy[start + c];
    matches[li] = 0xffffu;
    unfiltered[li] = 0xffff0000u;
  } else if (slot < pair.k && c < size) {
    let cell = start + c;
    let k = cands.alive[slot];
    let z = pair.zero;
    var s = z;
    var bits = 0u;
    var valid = 0u;
    for (var dy = 0u; dy < 4u; dy++) {
      for (var dx = 0u; dx < 4u; dx++) {
        let py = 4u * (cell / CW) + dy;
        let px = 4u * (cell % CW) + dx;
        let pl = placeOf(k, 2u * px, 2u * py);
        let value = lumaA(2u * px, 2u * py, z);
        var r: f32;
        if (DIRECT_RANGE) {
          r = outside(value, pl.sx, pl.sy, z);
        } else {
          r = preparedRange(pl, value);
        }
        if (r <= pair.t1 && pl.valid) { bits |= 1u << (4u * dy + dx); }
        if (pl.valid) { valid |= 1u << (4u * dy + dx); }
        if (r > 0.0) {
          let q = pmul(r, pair.inv, z);
          s = padd(s, divCR(pmul(r, r, z), padd(1.0, pmul(q, q, z), z), z), z);
        }
      }
    }
    let e = padd(s, pair.tt, z);
    energy[slot * CELLS + cell] = e;
    if (DIRECT_RANGE) {
      matches[li] = countDirect(cell, e, bits, valid);
    } else {
      costs[li] = e;
      matches[li] = bits;
      unfiltered[li] = bits | (valid << 16u);
    }
  } else if (DIRECT_RANGE) {
    matches[li] = 0u;
  }
  workgroupBarrier();
  if (DIRECT_RANGE) {
    // Each byte holds at most 16 points. Eight cells still fit without a carry.
    if (li < 32u) {
      var sum = 0u;
      for (var i = li; i < 256u; i += 32u) { sum += matches[i]; }
      matches[li] = sum;
    }
    workgroupBarrier();
    if (li < 4u) {
      var count = 0u;
      for (var i = 0u; i < 32u; i++) { count += (matches[i] >> (8u * li)) & 255u; }
      if (count > 0u) { atomicAdd(&counts[li], count); }
    }
    return;
  }
  if (li < size) {
    var least = 3.0e38;
    for (var k = 0u; k < pair.k; k++) { least = min(least, costs[k * span + li]); }
    for (var k = 0u; k < pair.k; k++) {
      let at = k * span + li;
      if (!(costs[at] <= pmul(2.0, least, pair.zero))) { matches[at] = 0u; }
    }
  }
  workgroupBarrier();
  for (var p = li; p < 16u * size; p += 256u) {
    var bits = 0u;
    var proof = 0u;
    for (var k = 0u; k < pair.k; k++) {
      let idx = k * span + p / 16u;
      bits |= ((matches[idx] >> (p % 16u)) & 1u) << k;
      proof |= ((unfiltered[idx] >> (p % 16u)) & 0x10001u) << k;
    }
    let cell = start + p / 16u;
    let i = 4u * (cell / CW) + (p % 16u) / 4u;
    let j = 4u * (cell % CW) + p % 4u;
    // Keep the matches before the energy test. Each pass and every pruning
    // retry uses these same 13 match bits and 13 inside bits in alive order.
    if (pair.reuseIdentity != 0u) {
      let identity = mask[i * PW + j] & 1u;
      proof |= identity;
      bits &= ~1u | identity;
    }
    mask[i * PW + j] = (proof & 0xffffu) | ((proof >> 16u) << 13u);
    if (small) { atomicAdd(&table[bits], 1u); } else { atomicAdd(&counts[bits], 1u); }
  }
  workgroupBarrier();
  if (small) {
    for (var p = li; p < (1u << pair.k); p += 256u) {
      let count = atomicLoad(&table[p]);
      if (count > 0u) { atomicAdd(&counts[p], count); }
    }
  }
}

// tracks._decisive on the kept candidates: a workgroup holds four cells side by side, an invocation a point
var<workgroup> means: array<array<f32, 13>, 64>;
// Either a 13-bit match set or the top bit for a blocked fallback.
// After the last test of the cell the same slot holds its winner.
var<workgroup> points: array<u32, 64>;
var<workgroup> winner: array<u32, 4>;       // only a candidate beating every other energy by over 2x can win a cell
var<workgroup> sumsq: array<array<f32, 13>, 4>;
var<workgroup> found: array<atomic<u32>, 13>;

@compute @workgroup_size(64)
fn decisive(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let n = pair.kept;
  let z = pair.zero;
  let c = li / 16u;
  let pt = li % 16u;
  let cx = 4u * wg.x + c;
  let cy = wg.y + pair.r0;
  let i = 4u * cy + pt / 4u;
  let j = 4u * cx + pt % 4u;
  if (li < 13u) { atomicStore(&found[li], 0u); }
  let proof = mask[i * PW + j] & 0x03ffffffu;
  var e = 0u;
  var v = 0u;
  let cellIndex = cy * CW + cx;
  var least = 3.0e38;
  var second = 3.0e38;
  var first = n;
  for (var q = 0u; q < n; q++) {
    let slot = cands.kept[q];
    let score = energy[slot * CELLS + cellIndex];
    second = min(second, max(least, score));
    first = select(first, q, score < least);
    least = min(least, score);
    e |= ((proof >> slot) & 1u) << q;
    v |= ((proof >> (13u + slot)) & 1u) << q;
  }
  let allValid = (1u << n) - 1u;
  // A cell winner needs less than half the next energy. Keep the two
  // lowest readings even if equal, since a tie disallows a cell winner.
  let separated = second > pmul(2.0, least, z);
  let unique = countOneBits(e) == 1u;
  if (v == allValid && (unique || separated)) {
    for (var q = 0u; q < n; q++) {
      let slot = cands.kept[q];
      let pl = placeOf(cands.alive[slot], 2u * j, 2u * i);
      let b = biP(pl.sx, pl.sy, z);
      let i00 = b.y0 * W;
      let i01 = b.y1 * W;
      means[li][q] = mix4P(b, bitcast<f32>(aroundB[i00 + b.x0]), bitcast<f32>(aroundB[i00 + b.x1]),
        bitcast<f32>(aroundB[i01 + b.x0]), bitcast<f32>(aroundB[i01 + b.x1]), z);
    }
  }
  var pk = 0u;
  if (v == allValid && unique) {
    let q = firstTrailingBit(e);
    pk = e;
    for (var o = 0u; o < n; o++) {
      if (o == q) { continue; }
      let d = padd(means[li][q], -means[li][o], z);
      if (!(abs(d) > pair.t2)) { pk = 0u; break; }
    }
  }
  points[li] = select(e, 0x80000000u, pk != 0u || v != allValid);
  if (pt == 0u) { winner[c] = n; }
  workgroupBarrier();

  // A single point decision or an invalid reading rules out the cell fallback for everyone.
  if (separated && pt == first) {
    var hits = 0u;
    var ok = true;
    for (var p = 0u; p < 16u; p++) {
      let at = 16u * c + p;
      let word = points[at];
      if ((word & 0x80000000u) != 0u) { ok = false; break; }
      hits += (word >> pt) & 1u;
    }
    if (ok && hits >= 12u) { winner[c] = pt; }
  }
  workgroupBarrier();

  let q = winner[c];
  if (q < n && pt < n && pt != q) {
    let lo = min(q, pt);
    let hi = max(q, pt);
    // (pin1, step 5c) the sum starts from the uniform zero, not the literal 0.0: padd(0.0, x) on the unrolled first step
    // folds, and puts its barrier next to pmul's (arithmetic.wgsl's header)
    var s = z;
    for (var p = 0u; p < 16u; p++) {
      let d = padd(means[16u * c + p][lo], -means[16u * c + p][hi], z);
      s = padd(s, pmul(d, d, z), z);
    }
    sumsq[c][pt] = s;
  }
  workgroupBarrier();
  var bits = pk;
  if (q < n) {
    bits = 1u << q;
    for (var o = 0u; o < n; o++) {
      if (o == q) { continue; }
      let d = padd(means[li][q], -means[li][o], z);
      if (!(abs(d) > pair.t2 || sumsq[c][o] > pair.told)) { bits = 0u; break; }
    }
  }
  if (bits != 0u) { atomicAdd(&found[firstTrailingBit(bits)], 1u); }
  // The upper four bits belong to this pruning turn alone. Slot plus one,
  // zero for no winner. align.wgsl expands this to the original bit.
  let chosen = select(firstTrailingBit(bits) + 1u, 0u, bits == 0u);
  mask[i * PW + j] = proof | (chosen << 28u);
  points[li] = bits;
  workgroupBarrier();
  if (li < n) {
    let f = atomicLoad(&found[li]);
    if (f > 0u) { atomicAdd(&counts[li], f); }
  }
  if (pt < n && pair.cells == 1u) {
    var cnt = 0u;
    for (var p = 0u; p < 16u; p++) { cnt += (points[16u * c + p] >> pt) & 1u; }
    cells[pt * CELLS + cellIndex] = cnt;
  }
}

// One lane reads a cell of 16 points. Keep a bit for each point within four codes
// of the seed and count only the fits the identity missed. The least sum wins the
// whole cell, ties going to the first seed. Outside the frame the residual is 1.
@compute @workgroup_size(16, 16)
fn rbest(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < 13u) { atomicStore(&found[li], 0u); }
  workgroupBarrier();
  rbestCell(gid);
  workgroupBarrier();
  if (li < pair.k) {
    let f = atomicLoad(&found[li]);
    if (f > 0u) { atomicAdd(&counts[li], f); }
  }
}

fn rbestCell(gid: vec3u) {
  let g = vec3u(gid.x, gid.y + pair.r0, gid.z);
  if (g.x >= CW || g.y >= pair.r1) { return; }
  var missed = 0u;
  var least = 3.0e38;
  var rs: array<f32, 16>;
  var la: array<f32, 16>;
  let z = pair.zero;
  for (var p = 0u; p < 16u; p++) {
    la[p] = lumaA(2u * (4u * g.x + p % 4u), 2u * (4u * g.y + p / 4u), z);
  }
  for (var k = 0u; k < pair.k; k++) {
    var s = z;
    var fits = 0u;
    var mine: array<f32, 16>;
    for (var p = 0u; p < 16u; p++) {
      let pl = placeOf(k, 2u * (4u * g.x + p % 4u), 2u * (4u * g.y + p / 4u));
      mine[p] = select(pair.one, preparedRange(pl, la[p]), pl.valid);
      fits |= u32(mine[p] <= pair.four) << p;
      s = padd(s, mine[p], z);
    }
    if (k == 0u) {
      missed = ~fits;
    } else {
      let gained = countOneBits(missed & fits);
      if (gained > 0u) { atomicAdd(&found[k], gained); }
    }
    if (s < least) {
      least = s;
      rs = mine;
    }
  }
  for (var p = 0u; p < 16u; p++) { mask[(4u * g.y + p / 4u) * PW + 4u * g.x + p % 4u] = bitcast<u32>(rs[p]); }
}

// _noise's ok: a point whose 5 x 5 around, clipped to the grid, has rbest <= 3 tau everywhere; its key for the
// select (rbest's bits; outside ok the largest key, so the order statistics of ok come first), and the count of ok
@group(0) @binding(8) var<storage, read_write> residual: array<vec4f>;
@group(0) @binding(10) var<storage, read_write> keys: array<vec4u>;
@group(0) @binding(11) var<storage, read_write> select_: array<vec4u>;

@compute @workgroup_size(16, 16)
fn okKeys(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { atomicStore(&found[0], 0u); }
  workgroupBarrier();
  if (g.x < CW && g.y < PH) {
    // Four adjacent centres share two columns of their 5 by 5 neighbourhoods.
    // First reduce the columns over the clipped rows. Residuals are nonnegative.
    var l = vec2f(0.0);
    var c = vec4f(0.0);
    var r = vec2f(0.0);
    for (var y = max(g.y, 2u) - 2u; y <= min(g.y + 2u, PH - 1u); y++) {
      let i = y * CW + g.x;
      if (g.x > 0u) { l = max(l, residual[i - 1u].zw); }
      c = max(c, residual[i]);
      if (g.x + 1u < CW) { r = max(r, residual[i + 1u].xy); }
    }
    let a = max(l.y, c.x);
    let b = max(c.w, r.x);
    let extra = vec4f(max(l.x, a), max(a, c.w), max(c.x, b), max(b, r.y));
    let ok = max(extra, vec4f(max(c.y, c.z))) <= vec4f(pair.t3);
    let i = g.y * CW + g.x;
    keys[i] = select(vec4u(0xffffffffu), bitcast<vec4u>(residual[i]), ok);
    if (any(ok)) { atomicAdd(&found[0], dot(vec4u(ok), vec4u(1u))); }
  }
  workgroupBarrier();
  if (li == 0u) {
    let f = atomicLoad(&found[0]);
    if (f > 0u) { atomicAdd(&counts[0], f); }
  }
}

// torch.quantile's ranks of 0.995 among n = counts[0]: f32(0.995) (n - 1) exactly in 32 bit integers (16693330 = 4075
// 4096 + 2130); the low rank into select_[0], the high into select_[1]
@compute @workgroup_size(1)
fn ranks() {
  let n = atomicLoad(&counts[0]);
  var lo = 0u;
  var hi = 0u;
  if (n > 0u) {
    let k = n - 1u;
    let k1 = k >> 12u;
    let k0 = k & 4095u;
    let t = 4075u * k0 + 2130u * k1 + ((2130u * k0) >> 12u);
    lo = 4075u * k1 + (t >> 12u);
    hi = select(lo + 1u, lo, (t & 4095u) == 0u && ((2130u * k0) & 4095u) == 0u);
  }
  select_[0] = vec4u(0u, lo, 0u, 0u);
  select_[1] = vec4u(0u, hi, 0u, 0u);
}
