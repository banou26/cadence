// The chains' measurements (tracks._vote, _explains, _owned, _carry at 2d1ec49; link1, analysis1 spec 2.3). The
// contract: out/agents/link1/browser.md. Readings of any matrices on a pair of full resolution lumas at every other row
// and column (tracks._readings): the place of a point under a matrix made as torch makes it in doubles (here in
// double-float: pairs of f32, products by fma remainders, sums by two-sum), the grid rounded to f32, then grid_sample's
// bilinear read of b's 3 x 3 minimum, maximum, value and mean (CUDA's arithmetic: arithmetic.wgsl's bi and mix4).
// _carry reads a region of cells as the reference's CPU does (it carries on the CPU).

override COUNT_POINTS: bool = true;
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

fn lumaA(x: u32, y: u32) -> f32 {
  let i = y * W + x;
  return luma(fa[wordAt(i)], i);
}
fn lumaB(x: u32, y: u32) -> f32 {
  let i = y * W + x;
  return luma(fb[wordAt(i)], i);
}

// double-float: hi + lo, |lo| at most half an ulp of hi. Every difference whose rounding error the next step reads is
// passed through `opaque` (its bits XOR a uniform 0): the drivers otherwise simplify (a + b) - a to b (measured: 27% of
// the identity's grid positions an ulp off on the NVIDIA part), and the AMD part's optimizer saw through a multiply by
// a uniform 1 (every product's error lost) where it cannot see through integer bits.
struct DF { hi: f32, lo: f32 }

fn opaque(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ bitcast<u32>(pr.zero)); }
fn twoSum(a: f32, b: f32) -> DF {
  let s = opaque(a + b);
  let v = opaque(s - a);
  return DF(s, opaque(a - opaque(s - v)) + opaque(b - v));
}
fn fastTwoSum(a: f32, b: f32) -> DF {
  let s = opaque(a + b);
  return DF(s, b - opaque(s - a));
}
fn dfAdd(a: DF, b: DF) -> DF {
  let s = twoSum(a.hi, b.hi);
  let t = twoSum(a.lo, b.lo);
  let u = fastTwoSum(s.hi, s.lo + t.hi);
  return fastTwoSum(u.hi, u.lo + t.lo);
}
fn dfNeg(a: DF) -> DF { return DF(-a.hi, -a.lo); }
// a times an f32 b. The product's exact error by Dekker's split (halves of 12 bits, whose products are exact, so a
// fused or unfused multiply-add gives the same): the AMD part's compiler emits an unfused multiply-add for some
// fma(a, b, -p) (measured: every remainder 0 inside this function, exact in a lone fma of a product given by the host)
fn split(a: f32) -> DF {
  let c = opaque(4097.0 * a);
  let hi = opaque(c - opaque(c - a));
  return DF(hi, opaque(a - hi));
}
fn twoProd(a: f32, b: f32) -> DF {
  let p = opaque(prod(a, b, pr.zero));
  let x = split(a);
  let y = split(b);
  let e = opaque(opaque(opaque(opaque(x.hi * y.hi) - p) + opaque(x.hi * y.lo)) + opaque(x.lo * y.hi)) + opaque(x.lo * y.lo);
  return DF(p, e);
}
fn dfMul(a: DF, b: DF) -> DF {
  let t = twoProd(a.hi, b.hi);
  return fastTwoSum(t.hi, opaque(t.lo + opaque(opaque(a.hi * b.lo) + opaque(a.lo * b.hi))));
}
fn dfMulF(a: DF, b: f32) -> DF {
  let t = twoProd(a.hi, b);
  return fastTwoSum(t.hi, opaque(t.lo + opaque(a.lo * b)));
}
fn dfDiv(a: DF, b: DF) -> DF {
  let q1 = a.hi / b.hi;
  let r1 = dfAdd(a, dfNeg(dfMulF(b, q1)));
  let q2 = r1.hi / b.hi;
  let r2 = dfAdd(r1, dfNeg(dfMulF(b, q2)));
  let q3 = r2.hi / b.hi;
  // a fourth term: the AMD part divides less precisely (measured: 1.2e-14 relative with three terms, 1.8e-15 on the
  // NVIDIA part)
  let q = dfAdd(fastTwoSum(q1, q2), DF(q3, 0.0));
  let r3 = dfAdd(a, dfNeg(dfMul(b, q)));
  return dfAdd(q, DF(r3.hi / b.hi, 0.0));
}
fn entry(m: u32, k: u32) -> DF { return DF(mats[18u * m + k], mats[18u * m + 9u + k]); }
// a > c, a >= c for a constant c
fn dfGe(a: DF, c: f32) -> bool { return a.hi > c || (a.hi == c && a.lo >= 0.0); }
fn dfLe(a: DF, c: f32) -> bool { return a.hi < c || (a.hi == c && a.lo <= 0.0); }

// tracks._sample's place of point (x, y) under matrix m on a map of w x h: the clipped, unnormalized f32 position
// grid_sample reads (ix, iy) and whether the f64 place lies inside
struct Place { ix: f32, iy: f32, inside: bool }

fn project(m: u32, x: f32, y: f32, w1: f32, h1: f32) -> vec4f {
  let d = dfAdd(dfAdd(dfMulF(entry(m, 6u), x), dfMulF(entry(m, 7u), y)), entry(m, 8u));
  let nx = dfAdd(dfAdd(dfMulF(entry(m, 0u), x), dfMulF(entry(m, 1u), y)), entry(m, 2u));
  let ny = dfAdd(dfAdd(dfMulF(entry(m, 3u), x), dfMulF(entry(m, 4u), y)), entry(m, 5u));
  let sx = dfDiv(nx, d);
  let sy = dfDiv(ny, d);
  let insideX = dfGe(sx, 0.0) && dfLe(sx, w1);
  let insideY = dfGe(sy, 0.0) && dfLe(sy, h1);
  // the grid in f32 (sx * 2 / (w - 1) - 1), unnormalized as grid_sample does ((g + 1) / 2 * (w - 1)), clipped
  let gx = dfAdd(dfDiv(dfMulF(sx, 2.0), DF(w1, 0.0)), DF(-1.0, 0.0)).hi;
  let gy = dfAdd(dfDiv(dfMulF(sy, 2.0), DF(h1, 0.0)), DF(-1.0, 0.0)).hi;
  let ix = clamp(prod((gx + 1.0) * 0.5, w1, pr.zero), 0.0, w1);
  let iy = clamp(prod((gy + 1.0) * 0.5, h1, pr.zero), 0.0, h1);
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
  let x = f32(2u * g.x);
  let y = f32(2u * min(g.x, PH - 1u));
  axes[g.y * PW + g.x] = project(pr.mats + g.y, x, y, f32(W - 1u), f32(H - 1u));
}

fn samplePlace(m: u32, i: u32, j: u32) -> Place {
  let k = m - pr.mats;
  if (k < 32u && (pr.axes & (1u << k)) != 0u) {
    let col = axes[k * PW + j];
    let row = axes[k * PW + i];
    return Place(col.x, row.y, col.z == 1.0 && row.w == 1.0);
  }
  return place(m, f32(2u * j), f32(2u * i), f32(W - 1u), f32(H - 1u));
}

// b's 3 x 3 minimum, maximum (pads excluded), value and mean (over the pixels inside, divided once) at a pixel
fn around(x: u32, y: u32) -> vec4f {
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
  return vec4f(lo, hi, lumaB(x, y), div(s, f32((r1 - r0 + 1) * (c1 - c0 + 1))));
}

// A nonzero sum of nine half-precision lumas and its mean are normal f32 values.
// Normalize the significand before dividing. Nine is odd, so rounding has no ties.
fn ninth(s: f32) -> f32 {
  if (s == 0.0) { return 0.0; }
  let bits = bitcast<u32>(s);
  let m = (bits & 0x7fffffu) | 0x800000u;
  let shift = select(4u, 3u, m >= 0x900000u);
  let q = ((m << shift) + 4u) / 9u;
  return bitcast<f32>((bits & 0xff800000u) - ((shift + 1u) << 23u) + q);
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
  let b = bi(p.ix, p.iy);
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
    let one = vec4f(1.0 + pr.zero);
    var sum = fma(a0, one, a1);
    sum = fma(sum, one, a2);
    sum = fma(sum, one, b0);
    sum = fma(sum, one, b1);
    sum = fma(sum, one, b2);
    sum = fma(sum, one, c0);
    sum = fma(sum, one, c1);
    sum = fma(sum, one, c2);
    nw = vec4f(low.x, high.x, b1.x, ninth(sum.x));
    ne = vec4f(low.y, high.y, b1.y, ninth(sum.y));
    sw = vec4f(low.z, high.z, b1.z, ninth(sum.z));
    se = vec4f(low.w, high.w, b1.w, ninth(sum.w));
  } else {
    nw = around(b.x0, b.y0);
    ne = around(b.x1, b.y0);
    sw = around(b.x0, b.y1);
    se = around(b.x1, b.y1);
  }
  let z = pr.zero;
  let lo = mix4(b, nw.x, ne.x, sw.x, se.x, z);
  let hi = mix4(b, nw.y, ne.y, sw.y, se.y, z);
  let value = mix4(b, nw.z, ne.z, sw.z, se.z, z);
  let mean = mix4(b, nw.w, ne.w, sw.w, se.w, z);
  let a = lumaA(x, y);
  return Reading(max(lo - a, 0.0) + max(a - hi, 0.0), value, mean, hi - lo, p.inside);
}

// Even with no displacement the round trip through normalized coordinates
// can move the sample. Use the same corrected projection as the other grids.
fn identityAt(p: u32, last: u32) -> f32 {
  return samplePosition(i32(p), vec2f(0.0), f32(last), pr.zero);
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
  voteGroup(wg, li, false);
}

// A measured step faces both the identity and the predicted step.
@compute @workgroup_size(64)
fn votePair(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  voteGroup(wg, li, true);
}

fn voteGroup(wg: vec3u, li: u32, paired: bool) {
  let k = wg.z + 1u;
  let group = wg.y * 60u + wg.x;
  let slot = pr.slot + wg.z;
  let part = (slot * GROUPS + group) * 7u;
  let at = group * 4u;
  let weights = vec4f(region[at], region[at + 1u], region[at + 2u], region[at + 3u]);
  // The next reduction visits every group, including slots reused after a dense vote.
  if (all((bitcast<vec4u>(weights) & vec4u(0x7fffffffu)) == vec4u(0u))) {
    if (li < 7u) {
      parts[part + li] = 0.0;
      if (paired) { parts[part + GROUPS * 7u + li] = 0.0; }
    }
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
  if (w != 0.0) {
    r0 = baseReading(i, j);
    rk = reading(pr.mats + k, i, j);
  }
  compareVote(r0, rk, w, li, i, j, slot, part);
  if (paired) {
    if (w != 0.0) { r0 = reading(pr.mats + 2u, i, j); }
    workgroupBarrier();
    compareVote(r0, rk, w, li, i, j, slot + 1u, part + GROUPS * 7u);
  }
}

fn compareVote(r0: Reading, rk: Reading, w: f32, li: u32, i: u32, j: u32, slot: u32, part: u32) {
  let c = li / 16u;
  let d = r0.mean - rk.mean;
  squares[li] = prod(d, d, pr.zero);
  workgroupBarrier();
  var s = 0.0;
  for (var p = 0u; p < 16u; p++) { s = s + squares[16u * c + p]; }
  var t = array<f32, 7>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  if (w != 0.0) {
    let toldBit = (abs(d) > pr.t2 || s > pr.told) && rk.inside && r0.inside;
    let told = select(0.0, w, toldBit);
    let e0 = r0.r <= pr.t1 && r0.inside;
    let ek = rk.r <= pr.t1 && rk.inside;
    let either = select(0.0, told, e0 || ek);
    let a = lumaA(2u * j, 2u * i);
    let closer = abs(a - r0.value) <= abs(a - rk.value);
    t = array<f32, 7>(told, select(0.0, told, e0), select(0.0, told, ek), select(0.0, either, closer), either,
      select(0.0, w, rk.inside && rk.range > pr.t2), w);
  }
  terms[li] = t;
  workgroupBarrier();
  if (li < 7u) {
    var sum = 0.0;
    var n = 0u;
    for (var p = 0u; p < 64u; p++) {
      let v = terms[p][li];
      sum = sum + v;
      if (COUNT_POINTS && v > 0.0) { n++; }
    }
    parts[part + li] = sum;
    if (COUNT_POINTS && n > 0u) { atomicAdd(&counts[slot * 8u + li], n); }
  }
}

var<workgroup> partial: array<f32, 256>;

// One group per slot and sum. Within a sum keep the same stride and halving order.
@compute @workgroup_size(256)
fn reduce(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let slot = pr.slot + wg.x;
  let v = wg.y;
  var s = 0.0;
  for (var g = li; g < GROUPS; g += 256u) { s = s + parts[(slot * GROUPS + g) * 7u + v]; }
  partial[li] = s;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (li < h) { partial[li] = partial[li] + partial[li + h]; }
    workgroupBarrier();
  }
  if (li == 0u) { sums[slot * 8u + v] = partial[0]; }
}

// a region's f32 sum into sums[slot * 8 + 7]: one workgroup, each invocation a stride of cells, then halves
@compute @workgroup_size(256)
fn total(@builtin(local_invocation_index) li: u32) {
  var s = 0.0;
  for (var c = li; c < CELLS; c += 256u) { s = s + region[c]; }
  partial[li] = s;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (li < h) { partial[li] = partial[li] + partial[li + h]; }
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
  let told = abs(r0.mean - r1.mean) > pr.t2 && r0.inside && r1.inside;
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

// a group's sixteen columns and rows projected, where the matrix keeps them apart
var<workgroup> apart: array<vec4f, 16>;

// tracks._carry: the region read at matrix 0 (finer(inv(m), 1 / 8), made on the host) at every cell, bilinear as the
// CPU reads (w = x - floor x), border; 0 where the place is not inside
@compute @workgroup_size(16, 16)
fn carry(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_id) l: vec3u) {
  let m = 18u * pr.mats;
  let separable = all(vec4f(mats[m + 1u], mats[m + 3u], mats[m + 6u], mats[m + 7u]) == vec4f(0.0))
    && all(vec4f(mats[m + 10u], mats[m + 12u], mats[m + 15u], mats[m + 16u]) == vec4f(0.0));
  var at = vec4f(0.0);
  if (!separable || l.y == 0u) {
    at = project(pr.mats, f32(g.x), f32(g.y + select(0u, l.x, separable)), f32(CW - 1u), f32(CH - 1u));
  }
  if (l.y == 0u) { apart[l.x] = at; }
  workgroupBarrier();
  if (separable) { at = vec4f(apart[l.x].x, apart[l.y].y, apart[l.x].z, apart[l.y].w); }
  if (g.x >= CW || g.y >= CH) { return; }
  let z = pr.zero;
  let p = Place(at.x, at.y, at.z == 1.0 && at.w == 1.0);
  // (link2) `enter` where the place is not inside: 0 for the chains, 1 for _motions' wide region
  var v = pr.p2;
  if (p.inside) {
    let fx = floor(p.ix);
    let fy = floor(p.iy);
    let x0 = u32(fx);
    let y0 = u32(fy);
    let wx = p.ix - fx;
    let ny = p.iy - fy;
    let e = 1.0 - wx;
    let s = 1.0 - ny;
    let x1 = x0 + 1u;
    let y1 = y0 + 1u;
    let vnw = region[y0 * CW + x0];
    let vne = select(0.0, region[y0 * CW + min(x1, CW - 1u)], x1 < CW);
    let vsw = select(0.0, region[min(y1, CH - 1u) * CW + x0], y1 < CH);
    let vse = select(0.0, region[min(y1, CH - 1u) * CW + min(x1, CW - 1u)], x1 < CW && y1 < CH);
    // the CPU's weights (s e, s w, n e, n w, each rounded), its accumulation fused like CUDA's (measured on the
    // reference's torch: 0 of 1,296,000 cells differ so, 232,651 with every product rounded alone)
    v = fma(vse, prod(ny, wx, z), fma(vsw, prod(ny, e, z), fma(vne, prod(s, wx, z), prod(vnw, prod(s, e, z), z))));
  }
  out[g.y * CW + g.x] = v;
}

// max(region * f32(0.9), decisive): the region of a picked pair
@compute @workgroup_size(256)
fn keep(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CELLS) { return; }
  out[g.x] = max(prod(region[g.x], pr.keep, pr.zero), other[g.x]);
}

// A 129600-byte grid need not begin at an aligned storage binding offset. Index the whole pair.
fn cellWeight(i: u32) -> f32 {
  return f32(fa[pr.slot * CELLS + i]) * 0.0625;
}

@compute @workgroup_size(256)
fn fromCounts(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CELLS) { return; }
  out[g.x] = cellWeight(g.x);
}

@compute @workgroup_size(256)
fn keepCounts(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CELLS) { return; }
  out[g.x] = max(prod(region[g.x], pr.keep, pr.zero), cellWeight(g.x));
}

// (src/link/exact.ts) the place of every point under matrix 0: ix, iy and inside (1 or 0); hold 1: the 135 x 240 cells
@compute @workgroup_size(256)
fn places(@builtin(global_invocation_id) g: vec3u) {
  let cells = pr.hold == 1u;
  let n = select(PW * PH, CELLS, cells);
  if (g.x >= n) { return; }
  var p: Place;
  if (cells) {
    p = place(pr.mats, f32(g.x % CW), f32(g.x / CW), f32(CW - 1u), f32(CH - 1u));
  } else {
    p = place(pr.mats, f32(2u * (g.x % PW)), f32(2u * (g.x / PW)), f32(W - 1u), f32(H - 1u));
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

// (src/link/exact.ts) the double-float arithmetic on pairs given in `region` (a, b): per pair, two-sum's (hi, lo), the product's
// (hi, lo), and the quotient's (hi, lo), into out
@compute @workgroup_size(64)
fn arith(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= pr.count) { return; }
  let a = region[3u * g.x];
  let b = region[3u * g.x + 1u];
  let s = twoSum(a, b);
  let p = dfMulF(DF(a, 0.0), b);
  let q = dfDiv(DF(a, 0.0), DF(b, 0.0));
  out[8u * g.x] = s.hi;
  out[8u * g.x + 1u] = s.lo;
  out[8u * g.x + 2u] = p.hi;
  out[8u * g.x + 3u] = p.lo;
  out[8u * g.x + 4u] = q.hi;
  out[8u * g.x + 5u] = q.lo;
  // the fused multiply-add's remainder of a product the host rounded (no compiler can know it)
  out[8u * g.x + 6u] = fma(a, b, -region[3u * g.x + 2u]);
  out[8u * g.x + 7u] = twoProd(a, b).lo;
}
