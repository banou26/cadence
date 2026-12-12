// The readings of a pair's candidates and what _pairs and _noise count on them (spec 4.7, 4.8, 4.10): at every point
// (every other row and column) the interval residual r of frame a against frame b's 3 x 3 range read bilinear at the
// candidate's place, the 3 x 3 mean read there, and whether the place lies inside; made where they are needed, never
// stored. The identity reads at the host's positions (to the bit); a moving candidate at float32 places.
// energy: each cell's Geman-McClure energy under each candidate; pattern: the count of points of every pattern of the
// cover's c_k; decisive: tracks._decisive on the candidates kept, its mask, supports and cells' counts.
// gains, rbest: _noise's first cover step of a pick and the residual under the seed that explains each cell best.

const PW: u32 = 960u;
const PH: u32 = 540u;
const CW: u32 = 240u;
const CELLS: u32 = 32400u;
const MOST: u32 = 13u;

struct Pair {
  k: u32, kept: u32, cells: u32, p0: u32,       // candidates of the pair, of them kept (decisive), cells' counts wanted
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
@group(0) @binding(1) var<storage, read> fa: array<u32>;
@group(0) @binding(2) var<storage, read> fb: array<u32>;
@group(0) @binding(3) var<storage, read> xs: array<f32>;             // the identity's positions, columns then rows
@group(0) @binding(4) var<storage, read> cands: Cands;              // the pair's candidates, and those kept (decisive)
@group(0) @binding(6) var<storage, read_write> energy: array<f32>;   // candidate, cell
@group(0) @binding(7) var<storage, read_write> counts: array<atomic<u32>>;   // pattern: 2^k; decisive and gains: one a candidate
@group(0) @binding(8) var<storage, read_write> mask: array<u32>;     // decisive: bits of the kept candidates a point; rbest: the map
@group(0) @binding(9) var<storage, read_write> cells: array<u32>;    // decisive: candidate, cell: points decisive (0 .. 16)

fn lumaA(x: u32, y: u32) -> f32 {
  let i = y * W + x;
  return luma(fa[wordAt(i)], i);
}
fn lumaB(x: u32, y: u32) -> f32 {
  let i = y * W + x;
  return luma(fb[wordAt(i)], i);
}

struct Reading { r: f32, mean: f32, valid: bool }

// the 3 x 3 range and mean of frame b around a pixel (max_pool2d pads with -inf, avg_pool2d counts the pixels inside)
fn around(x: u32, y: u32) -> vec3f {
  var lo = 65504.0;
  var hi = -65504.0;
  var s = 0.0;
  let r0 = max(i32(y) - 1, 0);
  let r1 = min(i32(y) + 1, i32(H) - 1);
  let c0 = max(i32(x) - 1, 0);
  let c1 = min(i32(x) + 1, i32(W) - 1);
  for (var r = r0; r <= r1; r++) {
    for (var c = c0; c <= c1; c++) {
      let v = lumaB(u32(c), u32(r));
      lo = min(lo, v);
      hi = max(hi, v);
      s = s + v;
    }
  }
  return vec3f(lo, hi, div(s, f32((r1 - r0 + 1) * (c1 - c0 + 1))));
}

fn reading(k: u32, i: u32, j: u32) -> Reading {
  let c = cands.list[k];
  let model = u32(c.six1.z);
  let z = pair.zero;
  let x = 2u * j;
  let y = 2u * i;
  var sx = 0.0;
  var sy = 0.0;
  var valid = true;
  if (model == 0u) {
    sx = xs[x];
    sy = xs[W + y];
  } else {
    if (model == 1u) {
      sx = f32(x) + prod(960.0, c.six0.z, z);
      sy = f32(y) + prod(960.0, c.six1.y, z);
    } else {
      let u = prod(f32(x) - 959.5, 1.0 / 960.0, z);
      let v = prod(f32(y) - 539.5, 1.0 / 960.0, z);
      let up = (prod(c.six0.x, u, z) + prod(c.six0.y, v, z)) + c.six0.z;
      let vp = (prod(c.six0.w, u, z) + prod(c.six1.x, v, z)) + c.six1.y;
      sx = prod(960.0, up, z) + 959.5;
      sy = prod(960.0, vp, z) + 539.5;
    }
    valid = sx >= 0.0 && sx <= f32(W - 1u) && sy >= 0.0 && sy <= f32(H - 1u);
    sx = clamp(sx, 0.0, f32(W - 1u));
    sy = clamp(sy, 0.0, f32(H - 1u));
  }
  let b = bi(sx, sy);
  let nw = around(b.x0, b.y0);
  let ne = around(b.x1, b.y0);
  let sw = around(b.x0, b.y1);
  let se = around(b.x1, b.y1);
  let lo = mix4(b, nw.x, ne.x, sw.x, se.x, z);
  let hi = mix4(b, nw.y, ne.y, sw.y, se.y, z);
  let mean = mix4(b, nw.z, ne.z, sw.z, se.z, z);
  let a = lumaA(x, y);
  return Reading(max(lo - a, 0.0) + max(a - hi, 0.0), mean, valid);
}

// one invocation a cell and candidate: the energy over its 16 points, in raster order, plus tau^2
@compute @workgroup_size(16, 16)
fn energies(@builtin(global_invocation_id) gid: vec3u) {
  let g = vec3u(gid.x, gid.y + pair.r0, gid.z);
  if (g.x >= CW || g.y >= pair.r1) { return; }
  let k = cands.alive[g.z];
  let z = pair.zero;
  var s = 0.0;
  for (var dy = 0u; dy < 4u; dy++) {
    for (var dx = 0u; dx < 4u; dx++) {
      let r = reading(k, 4u * g.y + dy, 4u * g.x + dx).r;
      let q = prod(r, pair.inv, z);
      s = s + div(prod(r, r, z), 1.0 + prod(q, q, z));
    }
  }
  energy[g.z * CELLS + g.y * CW + g.x] = s + pair.tt;
}

// the cover's c_k = r_k <= tau, inside, and the cell's energy at most twice the least of every candidate's: the count
// of points of each pattern of bits
var<workgroup> table: array<atomic<u32>, 512>;

@compute @workgroup_size(16, 16)
fn pattern(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  let g = vec3u(gid.x, gid.y + 4u * pair.r0, gid.z);
  let small = pair.k <= 9u;
  if (small) {
    for (var p = li; p < (1u << pair.k); p += 256u) { atomicStore(&table[p], 0u); }
  }
  workgroupBarrier();
  if (g.x < PW && g.y < 4u * pair.r1) {
    let cell = (g.y / 4u) * CW + g.x / 4u;
    var least = 3.0e38;
    for (var k = 0u; k < pair.k; k++) { least = min(least, energy[k * CELLS + cell]); }
    var bits = 0u;
    for (var k = 0u; k < pair.k; k++) {
      let rd = reading(cands.alive[k], g.y, g.x);
      if (rd.r <= pair.t1 && rd.valid && energy[k * CELLS + cell] <= 2.0 * least) { bits = bits | (1u << k); }
    }
    if (small) { atomicAdd(&table[bits], 1u); } else { atomicAdd(&counts[bits], 1u); }
  }
  workgroupBarrier();
  if (small) {
    for (var p = li; p < (1u << pair.k); p += 256u) {
      let c = atomicLoad(&table[p]);
      if (c > 0u) { atomicAdd(&counts[p], c); }
    }
  }
}

// tracks._decisive on the kept candidates: a workgroup holds four cells side by side, an invocation a point
var<workgroup> means: array<array<f32, 13>, 64>;
var<workgroup> evalid: array<vec2u, 64>;   // (e, valid) bits of the kept candidates a point
var<workgroup> points: array<u32, 64>;     // point_k bits a point
var<workgroup> sumsq: array<array<f32, 78>, 4>;
var<workgroup> cellOf: array<vec4u, 4>;    // per cell: any invalid (bits), any point (0 or 1), e counts packed
var<workgroup> ecount: array<array<u32, 13>, 4>;
var<workgroup> found: array<atomic<u32>, 13>;

fn pairIndex(k: u32, j: u32) -> u32 {
  // k < j, over 13: row k starts at k (25 - k) / 2
  return k * (2u * MOST - k - 1u) / 2u + (j - k - 1u);
}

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
  var e = 0u;
  var v = 0u;
  for (var q = 0u; q < n; q++) {
    let rd = reading(cands.alive[cands.kept[q]], i, j);
    means[li][q] = rd.mean;
    if (rd.valid) { v = v | (1u << q); }
    if (rd.r <= pair.t1 && rd.valid) { e = e | (1u << q); }
  }
  evalid[li] = vec2u(e, v);
  workgroupBarrier();
  var pk = 0u;
  for (var q = 0u; q < n; q++) {
    if (((e >> q) & 1u) == 0u) { continue; }
    var all = true;
    for (var o = 0u; o < n; o++) {
      if (o == q) { continue; }
      let d = means[li][q] - means[li][o];
      if (((e >> o) & 1u) == 1u || !(abs(d) > pair.t2) || ((v >> o) & 1u) == 0u) { all = false; break; }
    }
    if (all) { pk = pk | (1u << q); }
  }
  points[li] = pk;
  workgroupBarrier();
  // the cell's sums in raster order: squares of mean differences, counts of e, any invalid, any point
  let pairs = n * (n - 1u) / 2u;
  for (var t = pt; t < pairs; t += 16u) {
    var q = 0u;
    var rest = t;
    while (rest >= n - 1u - q) { rest -= n - 1u - q; q++; }
    let o = q + 1u + rest;
    var s = 0.0;
    for (var p = 0u; p < 16u; p++) {
      let d = means[16u * c + p][q] - means[16u * c + p][o];
      s = s + prod(d, d, z);
    }
    sumsq[c][pairIndex(q, o)] = s;
  }
  if (pt == 0u) {
    var invalid = 0u;
    var any = 0u;
    for (var p = 0u; p < 16u; p++) {
      invalid = invalid | (((1u << n) - 1u) & ~evalid[16u * c + p].y);
      any = any | points[16u * c + p];
    }
    cellOf[c] = vec4u(invalid, select(0u, 1u, any != 0u), 0u, 0u);
    for (var q = 0u; q < n; q++) {
      var cnt = 0u;
      for (var p = 0u; p < 16u; p++) { cnt += (evalid[16u * c + p].x >> q) & 1u; }
      ecount[c][q] = cnt;
    }
  }
  workgroupBarrier();
  let cellIndex = cy * CW + cx;
  let anyPoint = cellOf[c].y == 1u;
  workgroupBarrier();
  var bits = 0u;
  for (var q = 0u; q < n; q++) {
    var dec = ((pk >> q) & 1u) == 1u;
    let insideQ = ((cellOf[c].x >> q) & 1u) == 0u && !anyPoint;
    if (!dec && insideQ && ecount[c][q] >= 12u) {
      let eq = energy[cands.kept[q] * CELLS + cellIndex];
      var all = true;
      for (var o = 0u; o < n; o++) {
        if (o == q) { continue; }
        let d = means[li][q] - means[li][o];
        let s = sumsq[c][select(pairIndex(o, q), pairIndex(q, o), q < o)];
        let told = abs(d) > pair.t2 || s > pair.told;
        let insideO = ((cellOf[c].x >> o) & 1u) == 0u && !anyPoint;
        let eo = energy[cands.kept[o] * CELLS + cellIndex];
        if (!(told && eo > 2.0 * eq && insideO)) { all = false; break; }
      }
      dec = all;
    }
    if (dec) {
      bits = bits | (1u << q);
      atomicAdd(&found[q], 1u);
    }
  }
  mask[i * PW + j] = bits;
  points[li] = bits;
  workgroupBarrier();
  if (li < n) {
    let f = atomicLoad(&found[li]);
    if (f > 0u) { atomicAdd(&counts[li], f); }
  }
  // the cells' counts of decisive points, a candidate (what the linking reads: Pair.decisive times 16)
  if (pt == 0u && pair.cells == 1u) {
    for (var q = 0u; q < n; q++) {
      var cnt = 0u;
      for (var p = 0u; p < 16u; p++) { cnt += (points[16u * c + p] >> q) & 1u; }
      cells[q * CELLS + cellIndex] = cnt;
    }
  }
}

// _noise: the readings of a pick's seeds with r = 1 where the place lies outside; each seed's points within 4 codes
// that the identity leaves over (the cover's first step), and the cells' sums of r, a candidate
@compute @workgroup_size(16, 16)
fn gains(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  let g = vec3u(gid.x, gid.y + 4u * pair.r0, gid.z);
  if (li < 13u) { atomicStore(&found[li], 0u); }
  workgroupBarrier();
  if (g.x < PW && g.y < 4u * pair.r1) {
    let r0 = reading(0u, g.y, g.x).r;
    if (!(r0 <= pair.four)) {
      for (var k = 1u; k < pair.k; k++) {
        let rd = reading(k, g.y, g.x);
        let r = select(pair.one, rd.r, rd.valid);
        if (r <= pair.four) { atomicAdd(&found[k], 1u); }
      }
    }
  }
  workgroupBarrier();
  if (li < pair.k) {
    let f = atomicLoad(&found[li]);
    if (f > 0u) { atomicAdd(&counts[li], f); }
  }
}

// rbest: r under the first seed of least cells(r) in the point's cell (the 1.0 of places outside included)
@compute @workgroup_size(16, 16)
fn rbest(@builtin(global_invocation_id) gid: vec3u) {
  let g = vec3u(gid.x, gid.y + pair.r0, gid.z);
  if (g.x >= CW || g.y >= pair.r1) { return; }
  var best = 0u;
  var least = 3.0e38;
  var rs: array<f32, 16>;
  for (var k = 0u; k < pair.k; k++) {
    var s = 0.0;
    var mine: array<f32, 16>;
    for (var p = 0u; p < 16u; p++) {
      let rd = reading(k, 4u * g.y + p / 4u, 4u * g.x + p % 4u);
      mine[p] = select(pair.one, rd.r, rd.valid);
      s = s + mine[p];
    }
    if (s < least) {
      least = s;
      best = k;
      rs = mine;
    }
  }
  for (var p = 0u; p < 16u; p++) { mask[(4u * g.y + p / 4u) * PW + 4u * g.x + p % 4u] = bitcast<u32>(rs[p]); }
}

// _noise's ok: a point whose 5 x 5 around, clipped to the grid, has rbest <= 3 tau everywhere; its key for the
// select (rbest's bits; outside ok the largest key, so the order statistics of ok come first), and the count of ok
@group(0) @binding(10) var<storage, read_write> keys: array<u32>;
@group(0) @binding(11) var<storage, read_write> select_: array<vec4u>;   // per list: prefix, rank (select.wgsl's state)

@compute @workgroup_size(16, 16)
fn okKeys(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) { atomicStore(&found[0], 0u); }
  workgroupBarrier();
  if (g.x < PW && g.y < PH) {
    var ok = true;
    for (var dy = -2; dy <= 2; dy++) {
      for (var dx = -2; dx <= 2; dx++) {
        let px = i32(g.x) + dx;
        let py = i32(g.y) + dy;
        if (px >= 0 && px < i32(PW) && py >= 0 && py < i32(PH)) {
          if (!(bitcast<f32>(mask[u32(py) * PW + u32(px)]) <= pair.t3)) { ok = false; }
        }
      }
    }
    let p = g.y * PW + g.x;
    keys[p] = select(0xffffffffu, mask[p], ok);
    if (ok) { atomicAdd(&found[0], 1u); }
  }
  workgroupBarrier();
  if (li == 0u) {
    let f = atomicLoad(&found[0]);
    if (f > 0u) { atomicAdd(&counts[0], f); }
  }
}

// torch.quantile's ranks of 0.995 among n = counts[0]: f32(0.995) (n - 1) exactly in 32 bit integers (16693330 = 4075
// 4096 + 2130); the low rank into select_[0], the high into select_[16], for two selects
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
  select_[16] = vec4u(0u, hi, 0u, 0u);   // at byte 256: a binding of its own
}
