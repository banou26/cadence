// The chains' measurements (tracks._vote, _explains, _owned, _carry at 2d1ec49; link1, analysis1 spec 2.3). The
// contract: out/agents/link1/browser.md. Readings of any matrices on a pair of full resolution lumas at every other row
// and column (tracks._readings): the place of a point under a matrix made as torch makes it in doubles (here in
// double-float: pairs of f32, products by Dekker splitting, sums by two-sum), the grid rounded to f32, then grid_sample's
// bilinear read of b's 3 x 3 minimum, maximum, value and mean (CUDA's arithmetic: arithmetic.wgsl's biP and mix4P).
// _carry reads a region of cells as the reference's CPU does (it carries on the CPU).

const PW: u32 = 960u;
const PH: u32 = 540u;
const CW: u32 = 240u;
const CH: u32 = 135u;
const CELLS: u32 = 32400u;
const GROUPS: u32 = 8100u;   // workgroups of a reading: 60 x 135, four cells each

struct Params {
  count: u32, slot: u32, hold: u32, mats: u32,   // matrix count, first slot, hold (in vote: identity base), matrix offset
  t1: f32, t2: f32, told: f32, zero: f32,        // f32(tau), f32(2 tau), f32((4 + 2 * 16 / 9) tau ** 2), 0 (not foldable)
  keep: f32, axes: u32, p2: f32, p3: f32,       // f32(0.9), separable matrix bits, carry's enter (link2), -
  inv: vec4f,                                    // reciprocals of frame and cell grid extents, x then y
}

@group(0) @binding(0) var<uniform> pr: Params;
@group(0) @binding(1) var<storage, read> fa: array<u32>;                    // first frame or the pair's decisive counts
@group(0) @binding(2) var<storage, read> fb: array<u32>;
@group(0) @binding(3) var<storage, read> mats: array<f32>;                   // 18 a matrix: 9 hi then 9 lo, row major
@group(0) @binding(4) var<storage, read> region: array<f32>;                 // CH x CW cells
@group(0) @binding(5) var<storage, read_write> parts: array<f32>;            // per slot GROUPS x 7 sums
@group(0) @binding(6) var<storage, read_write> counts: array<atomic<u32>>;   // per slot 8 counts
@group(0) @binding(7) var<storage, read_write> sums: array<f32>;             // per slot 8 sums
@group(0) @binding(8) var<storage, read_write> out: array<f32>;              // _carry and keep: CH x CW cells
@group(0) @binding(9) var<storage, read> other: array<f32>;                  // keep: the decisive cells
@group(0) @binding(18) var<storage, read_write> axes: array<vec4f>;         // x, y and the inside flag for each axis

// The stationary grid fits in one uniform (1,920 columns then 1,080 rows).
@group(0) @binding(19) var<uniform> identityGrid: array<vec4f, 750>;

fn lumaA(x: u32, y: u32) -> f32 {
  let i = y * W + x;
  return lumaP(fa[wordAt(i)], i, pr.zero);
}
fn lumaB(x: u32, y: u32) -> f32 {
  let i = y * W + x;
  return lumaP(fb[wordAt(i)], i, pr.zero);
}

// Projection uses the same paired arithmetic as the alignment solve (double.wgsl).
fn entry(m: u32, k: u32) -> Two { return Two(mats[18u * m + k], mats[18u * m + 9u + k]); }
// a > c, a >= c for a constant c
fn dfGe(a: Two, c: f32) -> bool { return a.hi > c || (a.hi == c && a.lo >= 0.0); }
fn dfLe(a: Two, c: f32) -> bool { return a.hi < c || (a.hi == c && a.lo <= 0.0); }

// tracks._sample's place of point (x, y) under matrix m on a map of w x h: the clipped, unnormalized f32 position
// grid_sample reads (ix, iy) and whether the f64 place lies inside
struct Place { ix: f32, iy: f32, inside: bool }

fn projectedRow(m: u32, k: u32, x: f32, y: f32, z: f32) -> Two {
  let ax = dfMulF(entry(m, k), x, z);
  let by = dfMulF(entry(m, k + 1u), y, z);
  return dfAdd(dfAdd(ax, by, z), entry(m, k + 2u), z);
}

// Normalize in double-float, round the grid once, then unnormalize in f32 as grid_sample does.
fn coordinate(s: Two, last: f32, inv: f32, z: f32) -> f32 {
  let q = dfQuotient(dfMulF(s, 2.0, z), Two(last, z), inv, z);
  let g = dfAdd(q, Two(-1.0, z), z).hi;
  return clamp(pmul(pmul(padd(g, 1.0, z), 0.5, z), last, z), 0.0, last);
}

fn project(m: u32, x: f32, y: f32, w1: f32, h1: f32) -> vec4f {
  let z = pr.zero;
  let d = projectedRow(m, 6u, x, y, z);
  let inv = prcp(d.hi, z);
  let sx = dfQuotient(projectedRow(m, 0u, x, y, z), d, inv, z);
  let sy = dfQuotient(projectedRow(m, 3u, x, y, z), d, inv, z);
  let insideX = dfGe(sx, 0.0) && dfLe(sx, w1);
  let insideY = dfGe(sy, 0.0) && dfLe(sy, h1);
  let scale = select(pr.inv.xy, pr.inv.zw, w1 == 239.0);
  let ix = coordinate(sx, w1, scale.x, z);
  let iy = coordinate(sy, h1, scale.y, z);
  return vec4f(ix, iy, select(0.0, 1.0, insideX), select(0.0, 1.0, insideY));
}

fn place(m: u32, x: f32, y: f32, w1: f32, h1: f32) -> Place {
  let p = project(m, x, y, w1, h1);
  return Place(p.x, p.y, p.z == 1.0 && p.w == 1.0);
}

// For a diagonal scale and translation, one projection supplies a whole
// column's x and a whole row's y. Preserve the flags from before clipping.
@compute @workgroup_size(64)
fn prepareAxes(@builtin(global_invocation_id) g: vec3u) {
  if ((pr.axes & (1u << g.y)) == 0u) { return; }
  let x = wholeP(2u * g.x, pr.zero);
  let y = wholeP(2u * min(g.x, PH - 1u), pr.zero);
  axes[g.y * PW + g.x] = project(pr.mats + g.y, x, y, wholeP(W - 1u, pr.zero), wholeP(H - 1u, pr.zero));
}

fn samplePlace(m: u32, i: u32, j: u32) -> Place {
  let k = m - pr.mats;
  if (k < 32u && (pr.axes & (1u << k)) != 0u) {
    let col = axes[k * PW + j];
    let row = axes[k * PW + i];
    return Place(col.x, row.y, col.z == 1.0 && row.w == 1.0);
  }
  return place(m, wholeP(2u * j, pr.zero), wholeP(2u * i, pr.zero), wholeP(W - 1u, pr.zero), wholeP(H - 1u, pr.zero));
}

// b's 3 x 3 minimum, maximum (pads excluded), value and mean (over the pixels inside, divided once) at a pixel
fn around(x: u32, y: u32) -> vec4f {
  var lo = 65504.0;
  var hi = -65504.0;
  var s = pr.zero;
  let r0 = max(i32(y) - 1, 0);
  let r1 = min(i32(y) + 1, i32(H) - 1);
  let c0 = max(i32(x) - 1, 0);
  let c1 = min(i32(x) + 1, i32(W) - 1);
  for (var r = r0; r <= r1; r++) {
    for (var c = c0; c <= c1; c++) {
      let v = lumaB(u32(c), u32(r));
      lo = min(lo, v);
      hi = max(hi, v);
      s = padd(s, v, pr.zero);
    }
  }
  return vec4f(lo, hi, lumaB(x, y), divOdd(s, u32((r1 - r0 + 1) * (c1 - c0 + 1))));
}

fn fourValues(x: u32, y: u32) -> vec4f {
  return vec4f(lumaB(x, y), lumaB(x + 1u, y), lumaB(x + 2u, y), lumaB(x + 3u, y));
}

// one reading: the interval residual of a at the point, b's value and mean read there, whether the place is inside,
// and the 3 x 3 range read there (hi - lo)
struct Reading { r: f32, value: f32, mean: f32, range: f32, inside: bool }

fn reading(m: u32, i: u32, j: u32) -> Reading {
  let x = 2u * j;
  let y = 2u * i;
  let p = samplePlace(m, i, j);
  return readingAt(p, x, y);
}

fn readingAt(p: Place, x: u32, y: u32) -> Reading {
  let z = pr.zero;
  let b = biP(p.ix, p.iy, z);
  var nw: vec4f;
  var ne: vec4f;
  var sw: vec4f;
  var se: vec4f;
  if (b.x0 > 0u && b.y0 > 0u && b.x0 + 2u < W && b.y0 + 2u < H) {
    // The four 3 x 3 neighbourhoods share a 4 x 4 patch. Each vector
    // contains the same tap of NW, NE, SW and SE, in that order.
    let r0 = fourValues(b.x0 - 1u, b.y0 - 1u);
    let r1 = fourValues(b.x0 - 1u, b.y0);
    let r2 = fourValues(b.x0 - 1u, b.y1);
    let r3 = fourValues(b.x0 - 1u, b.y1 + 1u);
    let a0 = vec4f(r0.xy, r1.xy);
    let a1 = vec4f(r0.yz, r1.yz);
    let a2 = vec4f(r0.zw, r1.zw);
    let b0 = vec4f(r1.xy, r2.xy);
    let b1 = vec4f(r1.yz, r2.yz);
    let b2 = vec4f(r1.zw, r2.zw);
    let c0 = vec4f(r2.xy, r3.xy);
    let c1 = vec4f(r2.yz, r3.yz);
    let c2 = vec4f(r2.zw, r3.zw);
    let low = min(min(min(a0, a1), min(a2, b0)), min(min(b1, b2), min(min(c0, c1), c2)));
    let high = max(max(max(a0, a1), max(a2, b0)), max(max(b1, b2), max(max(c0, c1), c2)));
    // An ordinary unrolled sum lets Metal change the rounding order.
    var sum = pin4(a0 + a1, z);
    sum = pin4(sum + a2, z);
    sum = pin4(sum + b0, z);
    sum = pin4(sum + b1, z);
    sum = pin4(sum + b2, z);
    sum = pin4(sum + c0, z);
    sum = pin4(sum + c1, z);
    sum = pin4(sum + c2, z);
    nw = vec4f(low.x, high.x, b1.x, divOdd(sum.x, 9u));
    ne = vec4f(low.y, high.y, b1.y, divOdd(sum.y, 9u));
    sw = vec4f(low.z, high.z, b1.z, divOdd(sum.z, 9u));
    se = vec4f(low.w, high.w, b1.w, divOdd(sum.w, 9u));
  } else {
    nw = around(b.x0, b.y0);
    ne = around(b.x1, b.y0);
    sw = around(b.x0, b.y1);
    se = around(b.x1, b.y1);
  }
  let lo = mix4P(b, nw.x, ne.x, sw.x, se.x, z);
  let hi = mix4P(b, nw.y, ne.y, sw.y, se.y, z);
  let value = mix4P(b, nw.z, ne.z, sw.z, se.z, z);
  let mean = mix4P(b, nw.w, ne.w, sw.w, se.w, z);
  let a = lumaA(x, y);
  let residual = padd(max(padd(lo, -a, z), 0.0), max(padd(a, -hi, z), 0.0), z);
  return Reading(residual, value, mean, padd(hi, -lo, z), p.inside);
}

// Even with no displacement the round trip through normalized coordinates
// can move the sample. The host evaluates this projection once at every integer position.
fn identityAt(p: u32, last: u32) -> f32 {
  let i = p + select(W, 0u, last == W - 1u);
  return identityGrid[i / 4u][i % 4u];
}

fn baseReading(i: u32, j: u32) -> Reading {
  if (pr.hold == 0u) { return reading(pr.mats, i, j); }
  let x = 2u * j;
  let y = 2u * i;
  return readingAt(Place(identityAt(x, W - 1u), identityAt(y, H - 1u), true), x, y);
}

var<workgroup> squares: array<f32, 64>;
var<workgroup> terms: array<array<f32, 7>, 64>;

// tracks._vote of matrix 0 (the base) against matrix k (z = k - 1) on the cells `region` of frame a: per workgroup and
// k its seven sums (told, told e0, told ek, either closer, either, shows, area) into parts, and the counts of points
// whose term is not 0 into counts (slot + k - 1). Four cells a workgroup, a point an invocation, raster order in a cell.
@compute @workgroup_size(64)
fn vote(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let k = wg.z + 1u;
  let group = wg.y * 60u + wg.x;
  let slot = pr.slot + wg.z;
  let part = (slot * GROUPS + group) * 7u;
  let at = group * 4u;
  let weights = vec4f(region[at], region[at + 1u], region[at + 2u], region[at + 3u]);
  // The next reduction visits every group, including slots reused after a dense vote.
  if (all((bitcast<vec4u>(weights) & vec4u(0x7fffffffu)) == vec4u(0u))) {
    if (li < 7u) { parts[part + li] = 0.0; }
    return;
  }
  let c = li / 16u;
  let pt = li % 16u;
  let cx = 4u * wg.x + c;
  let cy = wg.y;
  let i = 4u * cy + pt / 4u;
  let j = 4u * cx + pt % 4u;
  let w = weights[c];
  var r0 = Reading(0.0, 0.0, 0.0, 0.0, false);
  var rk = r0;
  var d = 0.0;
  if (w != 0.0) {
    r0 = baseReading(i, j);
    rk = reading(pr.mats + k, i, j);
    d = padd(r0.mean, -rk.mean, pr.zero);
  }
  squares[li] = pmul(d, d, pr.zero);
  workgroupBarrier();
  var s = pr.zero;
  for (var p = 0u; p < 16u; p++) { s = padd(s, squares[16u * c + p], pr.zero); }
  var t = array<f32, 7>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  if (w != 0.0) {
    let toldBit = (abs(d) > pr.t2 || s > pr.told) && rk.inside && r0.inside;
    let told = select(0.0, w, toldBit);
    let e0 = r0.r <= pr.t1 && r0.inside;
    let ek = rk.r <= pr.t1 && rk.inside;
    let either = select(0.0, told, e0 || ek);
    let a = lumaA(2u * j, 2u * i);
    let closer = abs(padd(a, -r0.value, pr.zero)) <= abs(padd(a, -rk.value, pr.zero));
    t = array<f32, 7>(told, select(0.0, told, e0), select(0.0, told, ek), select(0.0, either, closer), either,
      select(0.0, w, rk.inside && rk.range > pr.t2), w);
  }
  terms[li] = t;
  workgroupBarrier();
  if (li < 7u) {
    var sum = pr.zero;
    var n = 0u;
    for (var p = 0u; p < 64u; p++) {
      let v = terms[p][li];
      sum = padd(sum, v, pr.zero);
      if (v > 0.0) { n++; }
    }
    parts[part + li] = sum;
    if (n > 0u) { atomicAdd(&counts[slot * 8u + li], n); }
  }
}

var<workgroup> partial: array<f32, 256>;

// One group per slot and sum. Within a sum keep the same stride and halving order.
@compute @workgroup_size(256)
fn reduce(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let slot = pr.slot + wg.x;
  let v = wg.y;
  var s = pr.zero;
  for (var g = li; g < GROUPS; g += 256u) { s = padd(s, parts[(slot * GROUPS + g) * 7u + v], pr.zero); }
  partial[li] = s;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (li < h) { partial[li] = padd(partial[li], partial[li + h], pr.zero); }
    workgroupBarrier();
  }
  if (li == 0u) { sums[slot * 8u + v] = partial[0]; }
}

// a region's f32 sum into sums[slot * 8 + 7]: one workgroup, each invocation a stride of cells, then halves
@compute @workgroup_size(256)
fn total(@builtin(local_invocation_index) li: u32) {
  var s = pr.zero;
  for (var c = li; c < CELLS; c += 256u) { s = padd(s, region[c], pr.zero); }
  partial[li] = s;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (li < h) { partial[li] = padd(partial[li], partial[li + h], pr.zero); }
    workgroupBarrier();
  }
  if (li == 0u) { sums[pr.slot * 8u + 7u] = partial[0]; }
}

var<workgroup> owned2: array<atomic<u32>, 2>;

// tracks._owned of matrix 0 (the track's reading) against matrix 1 (the identity) and the others (2 ..): of the points
// whose means under 0 and 1 are over 2 tau apart, inside both, those its reading explains (mine) and those neither the
// identity (where it moves) nor the others explain (or mine): counts into counts[slot * 8], [slot * 8 + 1]
@compute @workgroup_size(64)
fn owned(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < 2u) { atomicStore(&owned2[li], 0u); }
  workgroupBarrier();
  let c = li / 16u;
  let pt = li % 16u;
  let i = 4u * wg.y + pt / 4u;
  let j = 4u * (4u * wg.x + c) + pt % 4u;
  let r0 = reading(pr.mats, i, j);
  let r1 = reading(pr.mats + 1u, i, j);
  let told = abs(padd(r0.mean, -r1.mean, pr.zero)) > pr.t2 && r0.inside && r1.inside;
  if (told) {
    let e0 = r0.r <= pr.t1 && r0.inside;
    let e1 = r1.r <= pr.t1 && r1.inside;
    var others = false;
    for (var m = 2u; m < pr.count; m++) {
      let rm = reading(pr.mats + m, i, j);
      if (rm.r <= pr.t1 && rm.inside) { others = true; }
    }
    var mine = e0;
    var claimed = e1 || others;
    if (pr.hold == 1u) {
      mine = e1;
      claimed = others;
    }
    if (mine) { atomicAdd(&owned2[0], 1u); }
    if (mine || !claimed) { atomicAdd(&owned2[1], 1u); }
  }
  workgroupBarrier();
  if (li < 2u) {
    let n = atomicLoad(&owned2[li]);
    if (n > 0u) { atomicAdd(&counts[pr.slot * 8u + li], n); }
  }
}

// tracks._carry: the region read at matrix 0 (finer(inv(m), 1 / 8), made on the host) at every cell, bilinear as the
// CPU reads (w = x - floor x), border; 0 where the place is not inside
@compute @workgroup_size(16, 16)
fn carry(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CW || g.y >= CH) { return; }
  let z = pr.zero;
  let p = place(pr.mats, wholeP(g.x, pr.zero), wholeP(g.y, pr.zero), wholeP(CW - 1u, pr.zero), wholeP(CH - 1u, pr.zero));
  // (link2) `enter` where the place is not inside: 0 for the chains, 1 for _motions' wide region
  var v = pr.p2;
  if (p.inside) {
    let fx = floor(p.ix);
    let fy = floor(p.iy);
    let x0 = u32(fx);
    let y0 = u32(fy);
    let wx = padd(p.ix, -fx, z);
    let ny = padd(p.iy, -fy, z);
    let e = padd(1.0, -wx, z);
    let s = padd(1.0, -ny, z);
    let x1 = x0 + 1u;
    let y1 = y0 + 1u;
    let vnw = region[y0 * CW + x0];
    let vne = select(0.0, region[y0 * CW + min(x1, CW - 1u)], x1 < CW);
    let vsw = select(0.0, region[min(y1, CH - 1u) * CW + x0], y1 < CH);
    let vse = select(0.0, region[min(y1, CH - 1u) * CW + min(x1, CW - 1u)], x1 < CW && y1 < CH);
    // the CPU's weights (s e, s w, n e, n w, each rounded), its accumulation fused like CUDA's (measured on the
    // reference's torch: 0 of 1,296,000 cells differ so, 232,651 with every product rounded alone)
    v = pmul(vnw, pmul(s, e, z), z);
    v = fmaP(vne, pmul(s, wx, z), v, z);
    v = fmaP(vsw, pmul(ny, e, z), v, z);
    v = fmaP(vse, pmul(ny, wx, z), v, z);
  }
  out[g.y * CW + g.x] = v;
}

// max(region * f32(0.9), decisive): the region of a picked pair
@compute @workgroup_size(256)
fn keep(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CELLS) { return; }
  out[g.x] = max(pmul(region[g.x], pr.keep, pr.zero), other[g.x]);
}

// A 129600-byte grid need not begin at an aligned storage binding offset. Index the whole pair.
fn cellWeight(i: u32) -> f32 {
  return pmul(wholeP(fa[pr.slot * CELLS + i], pr.zero), 0.0625, pr.zero);
}

@compute @workgroup_size(256)
fn fromCounts(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CELLS) { return; }
  out[g.x] = cellWeight(g.x);
}

@compute @workgroup_size(256)
fn keepCounts(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CELLS) { return; }
  out[g.x] = max(pmul(region[g.x], pr.keep, pr.zero), cellWeight(g.x));
}

// (tests) the place of every point under matrix 0: ix, iy and inside (1 or 0); hold 1: the 135 x 240 cells
@compute @workgroup_size(256)
fn places(@builtin(global_invocation_id) g: vec3u) {
  let cells = pr.hold == 1u;
  let n = select(PW * PH, CELLS, cells);
  if (g.x >= n) { return; }
  var p: Place;
  if (cells) {
    p = place(pr.mats, wholeP(g.x % CW, pr.zero), wholeP(g.x / CW, pr.zero), wholeP(CW - 1u, pr.zero), wholeP(CH - 1u, pr.zero));
  } else {
    p = place(pr.mats, wholeP(2u * (g.x % PW), pr.zero), wholeP(2u * (g.x / PW), pr.zero), wholeP(W - 1u, pr.zero), wholeP(H - 1u, pr.zero));
  }
  out[3u * g.x] = p.ix;
  out[3u * g.x + 1u] = p.iy;
  out[3u * g.x + 2u] = select(0.0, 1.0, p.inside);
}

// the counts of `count` slots from `slot` set to 0 (inside the pass: a clear would end it)
@compute @workgroup_size(256)
fn zero(@builtin(global_invocation_id) g: vec3u) {
  if (g.x < 8u * pr.count) { atomicStore(&counts[8u * pr.slot + g.x], 0u); }
}

// (tests) the double-float arithmetic on pairs given in `region` (a, b): per pair, two-sum's (hi, lo), the product's
// (hi, lo), and the quotient's (hi, lo), into out
@compute @workgroup_size(64)
fn arith(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= pr.count) { return; }
  let a = region[3u * g.x];
  let b = region[3u * g.x + 1u];
  let z = pr.zero;
  let s = twoSumP(a, b, z);
  let p = dfMulF(Two(a, z), b, z);
  let q = dfDiv(Two(a, z), Two(b, z), z);
  out[8u * g.x] = s.hi;
  out[8u * g.x + 1u] = s.lo;
  out[8u * g.x + 2u] = p.hi;
  out[8u * g.x + 3u] = p.lo;
  out[8u * g.x + 4u] = q.hi;
  out[8u * g.x + 5u] = q.lo;
  // Test the fused remainder independently of dfMulF's rounded a * b. Otherwise
  // the AMD compiler reuses that product and the check reads zero on every pair.
  out[8u * g.x + 6u] = fmaP(pin(a, z), b, -region[3u * g.x + 2u], z);
  out[8u * g.x + 7u] = twoProdP(a, b, z).lo;
}
