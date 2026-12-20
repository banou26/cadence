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
  return padd(hi, -lo, pr.zero) > pr.t2;
}

var<workgroup> cellN: array<atomic<u32>, 4>;
var<workgroup> cellBad: array<atomic<u32>, 4>;
var<workgroup> wsums: array<array<f32, 3>, 64>;

// A translation after projection changes each coordinate independently. The three diagonal offsets
// supply the columns and rows of all nine samples. Only the centre needs a neighbourhood range.
fn strictValue(x: f32, y: f32) -> f32 {
  let b = biP(x, y, pr.zero);
  return mix4P(b, lumaB(b.x0, b.y0), lumaB(b.x1, b.y0), lumaB(b.x0, b.y1), lumaB(b.x1, b.y1), pr.zero);
}

// tracks._strict over the nine offset pairs at every point, and per cell of 4 x 4 points
// _holds' rule (n >= 8 points seen, those seen and off or failing <= f32(0.1) n); four cells a workgroup. Sums a
// workgroup into parts: the region's weight where its cell holds (16 a cell), _redrawn's w off and w (w = the weight
// where seen and passed)
@compute @workgroup_size(64)
fn strict(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < 4u) { atomicStore(&cellN[li], 0u); atomicStore(&cellBad[li], 0u); }
  workgroupBarrier();
  let c = li / 16u;
  let pt = li % 16u;
  let cx = 4u * wg.x + c;
  let cy = wg.y;
  let i = 4u * cy + pt / 4u;
  let j = 4u * cx + pt % 4u;
  let a = aAt(i, j);
  let w = region[cy * CW + cx];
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
      let mid = readingAt(samples[1], x, y);
      passed = mid.r <= pr.t1;
      var lo = mid.value;
      var hi = mid.value;
      for (var col = 0u; col < 3u; col++) {
        for (var row = 0u; row < 3u; row++) {
          if (col == 1u && row == 1u) { continue; }
          let value = strictValue(samples[col].ix, samples[row].iy);
          lo = min(lo, value);
          hi = max(hi, value);
        }
      }
      off = padd(lo, -a, pr.zero) > pr.t1 || padd(a, -hi, pr.zero) > pr.t1;
    }
  }
  if (seen) { atomicAdd(&cellN[c], 1u); }
  if (seen && (off || !passed)) { atomicAdd(&cellBad[c], 1u); }
  workgroupBarrier();
  let n = wholeP(atomicLoad(&cellN[c]), pr.zero);
  let bad = wholeP(atomicLoad(&cellBad[c]), pr.zero);
  let held = n >= 8.0 && bad <= pmul(pr.keep, n, pr.zero);
  let wsp = select(0.0, w, seen && passed);
  wsums[li] = array<f32, 3>(select(0.0, w, held), select(0.0, wsp, off), wsp);
  workgroupBarrier();
  if (li < 3u) {
    var s = pr.zero;
    for (var p = 0u; p < 64u; p++) { s = padd(s, wsums[p][li], pr.zero); }
    parts[(wg.y * 60u + wg.x) * 3u + li] = s;
  }
}

// _free, pass by pass: hold 0 starts the mask (texture, not explained by the identity: pr.mats is I, fb frame b);
// hold 1 clears what any of pr.count matrices from pr.mats explains within 2 tau (fb a neighbour frame)
@compute @workgroup_size(16, 16)
fn free(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= PW || g.y >= PH) { return; }
  let at = g.y * PW + g.x;
  if (pr.hold == 0u) {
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
    let w = select(vec4f(0.0), vec4f(1.0), ((vec4u(bits) >> lanes) & vec4u(1u)) != vec4u(0u));
    let key = select(vec4u(i) + lanes, (vec4u(x) + lanes) * PH + vec4u(y + j), win.x != 0);
    let a = select(vec4f(0.0), w, key < vec4u(u32(win.y)));
    let b = select(vec4f(0.0), w, key < vec4u(u32(win.z)));
    let at = i / 4u;
    searchWeights[at] = w;
    searchWeights[size + at] = a;
    searchWeights[2u * size + at] = pin4(b - a, pr.zero);
    searchWeights[3u * size + at] = pin4(w - b, pr.zero);
  }
  out[g.x] = pmul(wholeP(count, pr.zero), 0.0625, pr.zero);
}

// a quarter map of frame a (avg_pool2d of 4: sixteen values in raster order, divided by 16) into out
@compute @workgroup_size(16, 16)
fn quarter(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W / 4u || g.y >= H / 4u) { return; }
  var s = pr.zero;
  for (var r = 0u; r < 4u; r++) {
    for (var c = 0u; c < 4u; c++) { s = padd(s, lumaA(4u * g.x + c, 4u * g.y + r), pr.zero); }
  }
  out[g.y * (W / 4u) + g.x] = pmul(s, 0.0625, pr.zero);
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
  let z = pr.zero;
  let first = padd(lumaA(x, y), lumaA(x + 1u, y), z);
  let sum = padd(padd(first, lumaA(x, y + 1u), z), lumaA(x + 1u, y + 1u), z);
  out[g.y * (W / 2u) + g.x] = pmul(sum, 0.25, z);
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
  var s = z;
  var n = 0u;
  for (var p = li; p < u32(win.y); p += 256u) {
    let q = pts[p];
    let gx = q.z + si;
    let gy = q.w + sj;
    let inside = gx >= 0 && gx < 480 && gy >= 0 && gy < 270;
    let d = padd(qb[u32(clamp(gy, 0, 269)) * 480u + u32(clamp(gx, 0, 479))], -qa[u32(q.y) * 480u + u32(q.x)], z);
    let t = pmul(d, pr.p2, z);
    let term = divCR(pmul(select(0.0, d, inside), d, z), padd(1.0, pmul(t, t, z), z), z);
    s = padd(s, term, z);
    if (inside) { n++; }
  }
  csum[li] = s;
  ccount[li] = n;
  workgroupBarrier();
  for (var h = 128u; h > 0u; h >>= 1u) {
    if (li < h) { csum[li] = padd(csum[li], csum[li + h], z); ccount[li] = ccount[li] + ccount[li + h]; }
    workgroupBarrier();
  }
  if (li == 0u) { costs[2u * at] = csum[0]; costs[2u * at + 1u] = wholeP(ccount[0], z); }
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
  var en0 = z;
  var en1 = z;
  var dd = z;
  for (var p = 0u; p < 16u; p++) {
    let i = 4u * cy + p / 4u;
    let j = 4u * cx + p % 4u;
    let r0 = reading(pr.mats, i, j);
    let r1 = reading(pr.mats + 1u, i, j);
    let q0 = pmul(r0.r, pr.p2, z);
    en0 = padd(en0, divCR(pmul(r0.r, r0.r, z), padd(1.0, pmul(q0, q0, z), z), z), z);
    let q1 = pmul(r1.r, pr.p2, z);
    en1 = padd(en1, divCR(pmul(r1.r, r1.r, z), padd(1.0, pmul(q1, q1, z), z), z), z);
    let d = padd(r0.mean, -r1.mean, z);
    dd = padd(dd, pmul(d, d, z), z);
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
  if (!anyPoint && allInside && points >= 12u && padd(en1, pr.p3, z) > pmul(2.0, padd(en0, pr.p3, z), z)) {
    share = select(told, 16u, dd > pr.told);
  }
  out[g.x] = padd(1.0, -pmul(wholeP(share, z), 0.0625, z), z);
}

// the cells' f32 product of region and other into out
@compute @workgroup_size(256)
fn times(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= CELLS) { return; }
  out[g.x] = pmul(region[g.x], other[g.x], pr.zero);
}
