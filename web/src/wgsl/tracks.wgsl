// The tracks' readings (tracks._strict, _holds, _redrawn, _free, _search's cost table, _decisive of [I, trend] at
// 2d1ec49; link2, slice 4), over link1's readings (vote.wgsl: its bindings, `reading`, `place`): appended to
// arithmetic.wgsl and vote.wgsl. The contract: out/agents/link2/browser.md. `a` is frame q at every other row and column
// (f32 of its f16), its texture the 3 x 3 range OF THAT GRID (neighbours two pixels apart) over 2 tau.
// Params here: t1 tau, t2 2 tau, told f32((4 + 2 * 16 / 9) tau^2), keep f32(0.1) (strict) , p2 f32(1 / tau), p3 f32(tau^2).

@group(0) @binding(10) var<storage, read_write> mask: array<u32>;   // free: a point
@group(0) @binding(11) var<storage, read> qa: array<f32>;           // costs: the quarter maps (270 x 480)
@group(0) @binding(12) var<storage, read> qb: array<f32>;
@group(0) @binding(13) var<storage, read> pts: array<vec4i>;        // costs: px, py, gx, gy of each point
@group(0) @binding(14) var<storage, read_write> costs: array<f32>;  // costs: per shift its mean, its inside count
@group(0) @binding(15) var<uniform> win: vec4i;                     // costs: reach, points, first row, -
@group(0) @binding(16) var<storage, read_write> freeWords: array<u32>;
@group(0) @binding(17) var<storage, read_write> searchWeights: array<vec4f>;

fn aAt(i: u32, j: u32) -> f32 { return lumaA(2u * j, 2u * i); }

// the 3 x 3 range of a on the grid of every other row and column (max_pool2d over the grid, pads excluded)
fn textured(i: u32, j: u32) -> bool {
  var lo = 65504.0;
  var hi = -65504.0;
  let r0 = max(i32(i) - 1, 0);
  let r1 = min(i32(i) + 1, i32(PH) - 1);
  let c0 = max(i32(j) - 1, 0);
  let c1 = min(i32(j) + 1, i32(PW) - 1);
  for (var r = r0; r <= r1; r++) {
    for (var c = c0; c <= c1; c++) {
      let v = aAt(u32(r), u32(c));
      lo = min(lo, v);
      hi = max(hi, v);
    }
  }
  return hi + (-lo) > pr.t2;
}

var<workgroup> cellN: array<atomic<u32>, 4>;
var<workgroup> cellBad: array<atomic<u32>, 4>;
var<workgroup> wsums: array<vec2f, 64>;

// A translation after projection changes each coordinate independently. The three diagonal offsets
// supply the columns and rows of all nine samples. Only the centre needs a neighbourhood range.
fn strictValue(x: f32, y: f32) -> f32 {
  let b = bi(x, y);
  return mix4(b, lumaB(b.x0, b.y0), lumaB(b.x1, b.y0), lumaB(b.x0, b.y1), lumaB(b.x1, b.y1), pr.zero);
}

// tracks._strict over the nine offset pairs at every point, and per cell of 4 x 4 points
// _holds' rule (n >= 8 seen and at most 10% bad). Store only the held
// weight for a hold or the off and passed weights for a redraw share.
@compute @workgroup_size(64)
fn strict(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let hold = pr.hold == 1u;
  let width = select(2u, 1u, hold);
  let group = wg.y * 60u + wg.x;
  let at = group * 4u;
  let weights = vec4f(region[at], region[at + 1u], region[at + 2u], region[at + 3u]);
  if (all((bitcast<vec4u>(weights) & vec4u(0x7fffffffu)) == vec4u(0u))) {
    if (li < width) { parts[group * width + li] = 0.0; }
    return;
  }
  if (hold) {
    if (li < 4u) { atomicStore(&cellN[li], 0u); atomicStore(&cellBad[li], 0u); }
    workgroupBarrier();
  }
  let c = li / 16u;
  let pt = li % 16u;
  let cx = 4u * wg.x + c;
  let cy = wg.y;
  let i = 4u * cy + pt / 4u;
  let j = 4u * cx + pt % 4u;
  let w = weights[c];
  var seen = false;
  var passed = false;
  var off = false;
  if (w != 0.0 && textured(i, j)) {
    let x = 2u * j;
    let y = 2u * i;
    var samples: array<Place, 3>;
    for (var k = 0u; k < 3u; k++) {
      samples[k] = samplePlace(pr.mats + k, i, j);
    }
    seen = samples[0].inside && samples[1].inside && samples[2].inside;
    if (seen) {
      let a = aAt(i, j);
      let mid = readingAt(samples[1], x, y);
      passed = mid.r <= pr.t1;
      // A match at any offset rules out a miss on both sides. A failed
      // centre already makes the point bad for holds and weightless for shares.
      let delta = mid.value - a;
      off = passed && abs(delta) > pr.t1;
      let above = delta > 0.0;
      for (var col = 0u; col < 3u && off; col++) {
        for (var row = 0u; row < 3u && off; row++) {
          if (col == 1u && row == 1u) { continue; }
          let value = strictValue(samples[col].ix, samples[row].iy);
          let difference = value - a;
          off = select(-difference, difference, above) > pr.t1;
        }
      }
    }
  }
  if (hold) {
    if (seen) { atomicAdd(&cellN[c], 1u); }
    if (seen && (off || !passed)) { atomicAdd(&cellBad[c], 1u); }
    workgroupBarrier();
    let n = f32(atomicLoad(&cellN[c]));
    let bad = f32(atomicLoad(&cellBad[c]));
    let held = n >= 8.0 && bad <= prod(pr.keep, n, pr.zero);
    wsums[li] = vec2f(select(0.0, w, held), 0.0);
  } else {
    let wsp = select(0.0, w, seen && passed);
    wsums[li] = vec2f(select(0.0, wsp, off), wsp);
  }
  workgroupBarrier();
  if (li < width) {
    var s = 0.0;
    for (var p = 0u; p < 64u; p++) { s = s + wsums[p][li]; }
    parts[group * width + li] = s;
  }
}

// _free, pass by pass: hold 0 starts the mask (texture, not explained by the identity: pr.mats is I, fb frame b);
// hold 1 clears what any of pr.count matrices from pr.mats explains within 2 tau (fb a neighbour frame)
@compute @workgroup_size(16, 16)
fn free(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= PW || g.y >= PH) { return; }
  let at = g.y * PW + g.x;
  if (pr.hold == 0u) {
    if (!(region[(g.y / 4u) * CW + g.x / 4u] > 0.5)) {
      mask[at] = 0u;
      return;
    }
    let rd = reading(pr.mats, g.y, g.x);
    mask[at] = select(0u, 1u, textured(g.y, g.x) && !(rd.r <= pr.t1 && rd.inside));
    return;
  }
  if (mask[at] == 0u) { return; }
  for (var k = 0u; k < pr.count; k++) {
    let rd = reading(pr.mats + k, g.y, g.x);
    if (rd.r <= pr.t2 && rd.inside) { mask[at] = 0u; return; }
  }
}

// A word covers one row across eight adjacent 4 x 4 cells. The leftmost point is its low bit.
@compute @workgroup_size(128)
fn packFree(@builtin(global_invocation_id) g: vec3u) {
  let stride = PW / 32u;
  if (g.x >= stride * PH) { return; }
  let cell = (g.x / stride / 4u) * CW + (g.x % stride) * 8u;
  var bits = 0u;
  for (var k = 0u; k < 8u; k++) {
    if (region[cell + k] > 0.5) {
      for (var j = 0u; j < 4u; j++) {
        let bit = 4u * k + j;
        if (mask[g.x * 32u + bit] != 0u) { bits |= 1u << bit; }
      }
    }
  }
  freeWords[g.x] = bits;
}

// One invocation per 4 x 4 cell. win holds the sort axis and two exclusive
// cut keys. Four neighbouring bits always fit in one packed word.
@compute @workgroup_size(128)
fn splitFree(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CELLS) { return; }
  let x = (g.x % CW) * 4u;
  let y = (g.x / CW) * 4u;
  let lanes = vec4u(0u, 1u, 2u, 3u);
  let size = PW * PH / 4u;
  var count = 0u;
  for (var j = 0u; j < 4u; j++) {
    let i = (y + j) * PW + x;
    let bits = (freeWords[i >> 5u] >> (i & 31u)) & 15u;
    count += countOneBits(bits);
    let w = vec4f((vec4u(bits) >> lanes) & vec4u(1u));
    let key = select(vec4u(i) + lanes, (vec4u(x) + lanes) * PH + vec4u(y + j), win.x != 0);
    let a = select(vec4f(0.0), w, key < vec4u(u32(win.y)));
    let b = select(vec4f(0.0), w, key < vec4u(u32(win.z)));
    let at = i / 4u;
    searchWeights[at] = w;
    searchWeights[size + at] = a;
    searchWeights[2u * size + at] = b - a;
    searchWeights[3u * size + at] = w - b;
  }
  out[g.x] = f32(count) * 0.0625;
}

// a quarter map of frame a (avg_pool2d of 4: sixteen values in raster order, divided by 16) into out
@compute @workgroup_size(16, 16)
fn quarter(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W / 4u || g.y >= H / 4u) { return; }
  var s = 0.0;
  for (var r = 0u; r < 4u; r++) {
    for (var c = 0u; c < 4u; c++) { s = s + lumaA(4u * g.x + c, 4u * g.y + r); }
  }
  out[g.y * (W / 4u) + g.x] = s * 0.0625;
}

// a half map of frame a (avg_pool2d of 2, the four values in raster order) and the full map as f32 (hold 1)
@compute @workgroup_size(16, 16)
fn level(@builtin(global_invocation_id) g: vec3u) {
  if (pr.hold == 1u) {
    if (g.x >= W || g.y >= H) { return; }
    out[g.y * W + g.x] = lumaA(g.x, g.y);
    return;
  }
  if (g.x >= W / 2u || g.y >= H / 2u) { return; }
  let x = 2u * g.x;
  let y = 2u * g.y;
  out[g.y * (W / 2u) + g.x] = (((lumaA(x, y) + lumaA(x + 1u, y)) + lumaA(x, y + 1u)) + lumaA(x + 1u, y + 1u)) * 0.25;
}

var<workgroup> csum: array<f32, 256>;
var<workgroup> ccount: array<u32, 256>;

// _search's cost of shift (i, j) = (wg.x, wg.y + the band's first row) over -reach .. reach (wire2: two dimensions, a
// band of rows a dispatch): over the points, inside * d^2 / (1 + (d f32(1 / (2 tau)))^2), d = qb at the moved place less
// qa at the point; its f32 sum (a workgroup tree) and the inside count, at (j side + i)
@compute @workgroup_size(256)
fn cost(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let side = 2 * win.x + 1;
  let row = i32(wg.y) + win.z;
  let si = i32(wg.x) - win.x;
  let sj = row - win.x;
  let at = u32(row * side) + wg.x;
  let z = pr.zero;
  var s = 0.0;
  var n = 0u;
  for (var p = li; p < u32(win.y); p += 256u) {
    let q = pts[p];
    let gx = q.z + si;
    let gy = q.w + sj;
    let inside = gx >= 0 && gx < 480 && gy >= 0 && gy < 270;
    let d = qb[u32(clamp(gy, 0, 269)) * 480u + u32(clamp(gx, 0, 479))] - qa[u32(q.y) * 480u + u32(q.x)];
    let t = prod(d, pr.p2, z);
    let term = div(prod(select(0.0, d, inside), d, z), 1.0 + prod(t, t, z));
    s = s + term;
    if (inside) { n++; }
  }
  csum[li] = s;
  ccount[li] = n;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (li < h) { csum[li] = csum[li] + csum[li + h]; ccount[li] = ccount[li] + ccount[li + h]; }
    workgroupBarrier();
  }
  if (li == 0u) { costs[2u * at] = csum[0]; costs[2u * at + 1u] = f32(ccount[0]); }
}

// _decisive of [I (pr.mats), trend (pr.mats + 1)] on pair q, the identity's share of each cell, as 1 less it (the
// held map of _motions' ends): a cell an invocation, its 16 points in raster order
@compute @workgroup_size(64)
fn held(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CELLS) { return; }
  let cx = g.x % CW;
  let cy = g.x / CW;
  let z = pr.zero;
  var share = 0u;
  var points = 0u;
  var told = 0u;
  var allInside = true;
  var anyPoint = false;
  var en0 = 0.0;
  var en1 = 0.0;
  var dd = 0.0;
  for (var p = 0u; p < 16u; p++) {
    let i = 4u * cy + p / 4u;
    let j = 4u * cx + p % 4u;
    let r0 = reading(pr.mats, i, j);
    let r1 = reading(pr.mats + 1u, i, j);
    let q0 = prod(r0.r, pr.p2, z);
    en0 = en0 + div(prod(r0.r, r0.r, z), 1.0 + prod(q0, q0, z));
    let q1 = prod(r1.r, pr.p2, z);
    en1 = en1 + div(prod(r1.r, r1.r, z), 1.0 + prod(q1, q1, z));
    let d = r0.mean - r1.mean;
    dd = dd + prod(d, d, z);
    let a0 = r0.r <= pr.t1 && r0.inside;
    let a1 = r1.r <= pr.t1 && r1.inside;
    let different = abs(d) > pr.t2;
    let decisive = different && r0.inside && r1.inside && (a0 != a1);
    if (decisive && a0) { share++; }
    if (a0) { points++; }
    if (different) { told++; }
    allInside = allInside && r0.inside && r1.inside;
    anyPoint = anyPoint || decisive;
  }
  // The cell test can only contribute when there were no individual votes
  // for either motion. Then either the energy tells every point or only
  // the points whose individual differences crossed the threshold count.
  if (!anyPoint && allInside && points >= 12u && en1 + pr.p3 > 2.0 * (en0 + pr.p3)) {
    share = select(told, 16u, dd > pr.told);
  }
  out[g.x] = 1.0 - f32(share) * 0.0625;
}

// the cells' f32 product of region and other into out
@compute @workgroup_size(256)
fn times(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CELLS) { return; }
  out[g.x] = prod(region[g.x], other[g.x], pr.zero);
}
