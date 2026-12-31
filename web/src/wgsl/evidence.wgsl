// The order of the modes on the card (analysis1 spec 2.4, 2.5, slice 5; order1): layers.noise's differences and
// layers.evidence's `front` (_pair, _range, lighting, field) at a sampled frame n against its neighbours m = n - 1, n + 1.
// Frames are the reference's uint16 RGB (two words a pixel: r | g << 16, b) read through its to_float table. Every product
// the reference rounds alone is a prod (arithmetic.wgsl), every sum in its order:
// - geometry.warp (4 lobe Lanczos): a translation as geometry._shift_axis makes it (rows by y, then columns by x, the
//   weights the host's float32 of its doubles: class 1); any other matrix per pixel from its displacement (class 2);
// - geometry.interval_residual and geometry.sample: grid_sample's bilinear read (bi, mix4) at positions the host makes
//   in doubles and rounds once (a separable matrix, per column and row), else per pixel (class 2);
// - layers.lighting's cell medians exactly (torch.nanmedian: the lower middle of a cell's pixels that count); holdsGrid
//   finishes the grid and the field is F.interpolate's bilinear (class 2: the lighting's
//   fit is the one part the spec does not hold to the bit).
// A per pixel pass covers the rows [y0, y0 + rows) of the frame: a submit's work by its measured time.

const INF: f32 = 3.0e38;
const CW: u32 = 48u;      // the lighting's cells: 40 px, 48 x 27
const CH: u32 = 27u;

struct U {
  thr: f32, thr2: f32, thr4: f32, off: f32,
  zero: f32, y0: u32, rows: u32, slot: u32,
  back: u32, front: u32, side: u32, at: u32,      // the moves' records in `plan`; which neighbour; an output's offset
  mv: u32, grid: u32, p0: u32, p1: u32,
}

@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> table: array<f32>;          // to_float of the 65,536 codes
@group(0) @binding(2) var<storage, read> fa: array<u32>;             // frame n
@group(0) @binding(3) var<storage, read> fc: array<u32>;             // the neighbour (tau: frame n + 1)
@group(0) @binding(4) var<storage, read> plan: array<f32>;           // the moves (32 words each) and their positions
@group(0) @binding(5) var<storage, read_write> tmp: array<vec4f>;    // a warp's rows
@group(0) @binding(6) var<storage, read_write> warped: array<vec4f>; // two warped frames: behind, then ahead
@group(0) @binding(7) var<storage, read_write> diff: array<vec4f>;   // the lighting's differences (w: counts), tau's (x, w)
@group(0) @binding(8) var<storage, read_write> cells: array<f32>;    // per slot 3888 x (median, count)
@group(0) @binding(9) var<storage, read> grid: array<f32>;           // per slot the finished grids of both neighbours
@group(0) @binding(10) var<storage, read_write> masks: array<u32>;   // per neighbour a pixel's bits
@group(0) @binding(11) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> list: array<u32>;    // tau: every 7th difference inside, per slot
@group(0) @binding(13) var<storage, read_write> rows: array<u32>;    // tau: a row's segments' counts, starts; totals

fn cxi(x: i32) -> u32 { return u32(clamp(x, 0, i32(W) - 1)); }
fn cyi(y: i32) -> u32 { return u32(clamp(y, 0, i32(H) - 1)); }

// (wire2) TAB: the tab's own frames, RGBA bytes one word a pixel, read as the renderer's working value (render.wgsl
// `texel`): a byte's c / 255 (table[0 .. 255]), the repair (table[256 ..]: rows r, g, b, then the offsets), clamped to
// [0, 1], times the gain (table[268]). Else the reference's uint16 through its to_float table.
override TAB: bool = false;
override UNIT16: f32 = 0.0;

fn codeOf(rg: u32, ba: u32) -> vec3f {
  if (TAB) {
    let p = rg;
    let c = vec3f(table[p & 0xffu], table[(p >> 8u) & 0xffu], table[(p >> 16u) & 0xffu]);
    let z = u.zero;
    let r = prod(table[256u], c.r, z) + prod(table[257u], c.g, z) + prod(table[258u], c.b, z) + table[265u];
    let g = prod(table[259u], c.r, z) + prod(table[260u], c.g, z) + prod(table[261u], c.b, z) + table[266u];
    let b = prod(table[262u], c.r, z) + prod(table[263u], c.g, z) + prod(table[264u], c.b, z) + table[267u];
    let v = clamp(vec3f(r, g, b), vec3f(0.0), vec3f(1.0));
    return vec3f(prod(v.r, table[268u], z), prod(v.g, table[268u], z), prod(v.b, table[268u], z));
  }
  if (UNIT16 > 0.0) {
    let c = vec3f(f32(rg & 0xffffu), f32(rg >> 16u), f32(ba & 0xffffu));
    return fma(c, vec3f(UNIT16), vec3f(u.zero));
  }
  return vec3f(table[rg & 0xffffu], table[rg >> 16u], table[ba & 0xffffu]);
}
fn texA(x: i32, y: i32) -> vec3f { return codeA(cxi(x), cyi(y)); }
fn texC(x: i32, y: i32) -> vec3f { return codeC(cxi(x), cyi(y)); }

fn word(at: u32) -> u32 { return bitcast<u32>(plan[at]); }
fn iword(at: u32) -> i32 { return bitcast<i32>(plan[at]); }
fn prod3(a: vec3f, b: f32, z: f32) -> vec3f { return vec3f(prod(a.r, b, z), prod(a.g, b, z), prod(a.b, b, z)); }
fn amax3(v: vec3f) -> f32 { return max(max(v.r, v.g), v.b); }

// a move's record at `o`: the warp's kind (0 a translation within geometry.is_translation's 1e-9, 1 any other), wholeY,
// wholeX, baseY, baseX, wy[8], wx[8], e[8], the positions' offset (xs of dx -0.25, 0, 0.25; ys of dy -0.25, 0, 0.25;
// then inX, inY as 0 or 1), and the positions' kind (0 separable: its four entries exactly 0, 1 per pixel)
fn kindOf(o: u32) -> u32 { return word(o); }
fn posAt(o: u32) -> u32 { return word(o + 29u); }
fn placesOf(o: u32) -> u32 { return word(o + 30u); }

// a matrix's displacement at (x, y) in float32 (render.wgsl `displaced`, class 2)
fn displaced(o: u32, x: i32, y: i32) -> vec2f {
  let z = u.zero;
  let fx = f32(x);
  let fy = f32(y);
  let e = o + 21u;
  let q = prod(plan[e + 6u], fx, z) + prod(plan[e + 7u], fy, z);
  let d = 1.0 + q;
  let nx = (prod(plan[e], fx, z) + prod(plan[e + 1u], fy, z)) + plan[e + 2u] - prod(fx, q, z);
  let ny = (prod(plan[e + 3u], fx, z) + prod(plan[e + 4u], fy, z)) + plan[e + 5u] - prod(fy, q, z);
  return vec2f(nx / d, ny / d);
}

// where a move reads pixel (x, y), offset by (dx, dy) quarters of a pixel (each -1, 0 or 1): grid_sample's clipped
// position, and whether the position lies inside (geometry._inside)
struct Place { ix: f32, iy: f32, inside: bool }
fn placeOf(o: u32, x: i32, y: i32, dx: i32, dy: i32) -> Place {
  if (placesOf(o) == 0u) {
    let p = posAt(o);
    let ix = plan[p + u32(dx + 1) * W + u32(x)];
    let iy = plan[p + 3u * W + u32(dy + 1) * H + u32(y)];
    let inside = plan[p + 3u * W + 3u * H + u32(x)] > 0.5 && plan[p + 4u * W + 3u * H + u32(y)] > 0.5;
    return Place(ix, iy, inside);
  }
  let d = displaced(o, x, y);
  let sx = f32(x) + d.x + 0.25 * f32(dx);
  let sy = f32(y) + d.y + 0.25 * f32(dy);
  let inside = sx >= -0.5 && sx <= f32(W) - 0.5 && sy >= -0.5 && sy <= f32(H) - 0.5;
  let ix = samplePosition(x, vec2f(d.x + 0.25 * f32(dx), 0.0), f32(W - 1u), u.zero);
  let iy = samplePosition(y, vec2f(d.y + 0.25 * f32(dy), 0.0), f32(H - 1u), u.zero);
  return Place(ix, iy, inside);
}

// grid_sample bilinear of the neighbour at a place (CUDA's accumulation: mix4)
fn bilinear(p: Place) -> vec3f {
  let b = bi(p.ix, p.iy);
  let z = u.zero;
  let nw = codeC(b.x0, b.y0);
  let ne = codeC(b.x1, b.y0);
  let sw = codeC(b.x0, b.y1);
  let se = codeC(b.x1, b.y1);
  return vec3f(mix4(b, nw.r, ne.r, sw.r, se.r, z), mix4(b, nw.g, ne.g, sw.g, se.g, z), mix4(b, nw.b, ne.b, sw.b, se.b, z));
}

// The reverse graphic comparison reads the first picture through the same sampler.
fn texel(layer: u32, x: i32, y: i32) -> vec3f {
  if (layer == 1u) { return texA(x, y); }
  return texC(x, y);
}

// geometry.interval_residual of a (3 channels) in the neighbour at a place: the largest channel's distance to the 3 x 3
// range read bilinear there
fn roughRange(bounds: Range, a: vec3f) -> f32 {
  return amax3(max(bounds.lo - a, vec3f(0.0)) + max(a - bounds.hi, vec3f(0.0)));
}

fn roughAgainst(layer: u32, p: Place, a: vec3f) -> f32 {
  return roughRange(sampledRange(layer, bi(p.ix, p.iy), u.zero, Corners()), a);
}

fn rough(p: Place, a: vec3f) -> f32 {
  return roughAgainst(0u, p, a);
}

// sinc by its series about the nearest whole number, the 8 weights of a fraction (render.wgsl's, class 2)
fn sinc(x: f32) -> f32 {
  if (x == 0.0) { return 1.0; }
  let n = round(x);
  let r = (x - n) * 3.14159265358979;
  let r2 = r * r;
  let s = r * fma(r2, fma(r2, fma(r2, fma(r2, fma(r2, -2.5052108e-8, 2.7557319e-6), -1.9841270e-4), 8.3333333e-3), -1.6666667e-1), 1.0);
  let sgn = 1.0 - 2.0 * f32(i32(abs(n)) & 1);
  return sgn * s / (x * 3.14159265358979);
}
fn taps(frac: f32) -> array<f32, 8> {
  var w: array<f32, 8>;
  var sum = 0.0;
  for (var k = 0; k < 8; k++) {
    let x = frac - f32(k - 3);
    w[k] = select(0.0, sinc(x) * sinc(x * 0.25), abs(x) < 4.0);
    sum = sum + w[k];
  }
  for (var k = 0; k < 8; k++) { w[k] = w[k] / sum; }
  return w;
}

// ---- geometry.warp of the neighbour by move u.mv into warped's slot u.slot

fn warpGeneral(o: u32, x: i32, y: i32) -> vec3f {
  let z = u.zero;
  let d = displaced(o, x, y);
  let fx = floor(d.x);
  let fy = floor(d.y);
  let wx = taps(d.x - fx);
  let wy = taps(d.y - fy);
  let bx = x + i32(fx);
  let by = y + i32(fy);
  var acc = vec3f(0.0);
  for (var k = 0; k < 8; k++) {
    var row: vec3f;
    for (var j = 0; j < 8; j++) {
      let v = texC(bx + j - 3, by + k - 3);
      if (j == 0) { row = prod3(v, wx[0], z); } else { row = row + prod3(v, wx[j], z); }
    }
    acc = acc + prod3(row, wy[k], z);
  }
  return acc;
}

fn warpVertical(o: u32, x: i32, y: i32) -> vec3f {
  let z = u.zero;
  let base = y + iword(o + 3u);
  if (word(o + 1u) == 1u) { return texC(x, base); }
  var acc = prod3(texC(x, base - 3), plan[o + 5u], z);
  for (var k = 1; k < 8; k++) { acc = acc + prod3(texC(x, base + k - 3), plan[o + 5u + u32(k)], z); }
  return acc;
}

fn warpTranslation(o: u32, x: i32, y: i32) -> vec3f {
  let z = u.zero;
  let base = x + iword(o + 4u);
  if (word(o + 2u) == 1u) { return warpVertical(o, base, y); }
  var acc = prod3(warpVertical(o, base - 3, y), plan[o + 13u], z);
  for (var k = 1; k < 8; k++) {
    acc = pin3(acc + prod3(warpVertical(o, base + k - 3, y), plan[o + 13u + u32(k)], z), z);
  }
  return acc;
}

// rows: tmp(x, y) along y (or the general warp straight into the slot)
@compute @workgroup_size(16, 16)
fn warpRows(@builtin(global_invocation_id) g: vec3u) {
  let y = g.y + u.y0;
  if (g.x >= W || y >= H || g.y >= u.rows) { return; }
  if (kindOf(u.mv) == 1u) {
    warped[u.slot * W * H + y * W + g.x] = vec4f(warpGeneral(u.mv, i32(g.x), i32(y)), 0.0);
  } else {
    tmp[y * W + g.x] = vec4f(warpVertical(u.mv, i32(g.x), i32(y)), 0.0);
  }
}

// A translation's second axis. The stationary proof reads this value directly during lighting.
fn shiftedColumn(o: u32, x: u32, y: u32) -> vec3f {
  let z = u.zero;
  let base = i32(x) + iword(o + 4u);
  var acc: vec3f;
  if (word(o + 2u) == 1u) {
    acc = tmp[y * W + cxi(base)].rgb;
  } else {
    acc = prod3(tmp[y * W + cxi(base - 3)].rgb, plan[o + 13u], z);
    for (var k = 1; k < 8; k++) { acc = acc + prod3(tmp[y * W + cxi(base + k - 3)].rgb, plan[o + 13u + u32(k)], z); }
  }
  return acc;
}

@compute @workgroup_size(16, 16)
fn warpColumns(@builtin(global_invocation_id) g: vec3u) {
  let y = g.y + u.y0;
  if (g.x >= W || y >= H || g.y >= u.rows) { return; }
  warped[u.slot * W * H + y * W + g.x] = vec4f(shiftedColumn(u.mv, g.x, y), 0.0);
}

// Whole translations use the same clamped source coordinates as the two copy passes.
fn lightSample(o: u32, slot: u32, x: u32, y: u32) -> vec3f {
  if (kindOf(o) == 0u && word(o + 1u) == 1u && word(o + 2u) == 1u) {
    return texC(i32(x) + iword(o + 4u), i32(y) + iword(o + 3u));
  }
  return warped[slot * W * H + y * W + x].rgb;
}

// ---- layers.noise: what frame n + 1 moved by the step (warped slot 0) differs from frame n by, the largest channel,
// and whether its place lies inside (x: the difference, w: 1 inside)
@compute @workgroup_size(16, 16)
fn noiseDiff(@builtin(global_invocation_id) g: vec3u) {
  let y = g.y + u.y0;
  if (g.x >= W || y >= H || g.y >= u.rows) { return; }
  let p = placeOf(u.mv, i32(g.x), i32(y), 0, 0);
  let d = amax3(abs(warped[y * W + g.x].rgb - texA(i32(g.x), i32(y))));
  diff[y * W + g.x] = vec4f(d, 0.0, 0.0, select(0.0, 1.0, p.inside));
}

// every 7th of the pixels inside in raster order (torch's [inside][::7]): a row in 16 segments
const SEGS: u32 = 16u;
@compute @workgroup_size(64)
fn rowCounts(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= H * SEGS) { return; }
  let y = g.x / SEGS;
  let width = (W + SEGS - 1u) / SEGS;
  let x0 = (g.x % SEGS) * width;
  var c = 0u;
  for (var x = x0; x < min(x0 + width, W); x++) { c += select(0u, 1u, diff[y * W + x].w > 0.5); }
  // A missing segment or row must be distinguishable from one completely outside.
  rows[g.x] = c + 1u;
}
@compute @workgroup_size(64)
fn rowScan(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= H) { return; }
  let n = H * SEGS;
  var total = 0u;
  var complete = true;
  for (var k = 0u; k < SEGS; k++) {
    let i = g.x * SEGS + k;
    let c = rows[i];
    rows[i] = 0u;
    rows[n + i] = total;
    complete = complete && c > 0u;
    total += max(c, 1u) - 1u;
  }
  rows[2u * n + g.x] = select(0u, total + 1u, complete);
}
@compute @workgroup_size(1)
fn scanRows() {
  let n = H * SEGS;
  var total = 0u;
  var complete = true;
  for (var y = 0u; y < H; y++) {
    let c = rows[2u * n + y];
    rows[2u * n + y] = 0u;
    rows[2u * n + H + y] = total;
    complete = complete && c > 0u;
    total += max(c, 1u) - 1u;
  }
  rows[2u * n + 2u * H + u.slot] = select(0u, total, complete);
}
@compute @workgroup_size(64)
fn listRows(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= H * SEGS || rows[2u * H * (SEGS + 1u) + u.slot] == 0u) { return; }
  let y = g.x / SEGS;
  let width = (W + SEGS - 1u) / SEGS;
  let x0 = (g.x % SEGS) * width;
  let n = H * SEGS;
  var rank = rows[2u * n + H + y] + rows[n + g.x];
  for (var x = x0; x < min(x0 + width, W); x++) {
    let v = diff[y * W + x];
    if (v.w > 0.5) {
      // The checked selector reserves zero for a sample never written. The host comparison reads raw bits.
      if (rank % 7u == 0u) { list[u.at + rank / 7u] = bitcast<u32>(v.x) + u.p0; }
      rank++;
    }
  }
}

// A rectangular overlap needs only the samples themselves. y0 and rows describe a band of sample indices.
@compute @workgroup_size(256)
fn noiseSample(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= u.rows) { return; }
  let s = u.y0 + g.x;
  if (s == 0u) { rows[2u * H * (SEGS + 1u) + u.slot] = u.grid; }
  let rank = 7u * s;
  let x = i32(u.back + rank % u.side);
  let y = i32(u.front + rank / u.side);
  var w: vec3f;
  if (kindOf(u.mv) == 1u) { w = warpGeneral(u.mv, x, y); }
  else { w = warpTranslation(u.mv, x, y); }
  let d = amax3(abs(pin3(w - texA(x, y), u.zero)));
  list[u.at + s] = bitcast<u32>(d) + 1u;
}

// Initialise select.wgsl's checked lists. The rank is zero-based and each count fits in 19 bits.
@compute @workgroup_size(1)
fn noiseRanks(@builtin(workgroup_id) g: vec3u) {
  let at = 2u * H * (SEGS + 1u) + g.x;
  let inside = rows[at];
  rows[at] = 0u;
  let count = (inside + 6u) / 7u;
  let first = 4u * g.x;
  atomicStore(&counts[first], 0u);
  atomicStore(&counts[first + 1u], 3u * count / 10u);
  atomicStore(&counts[first + 2u], count);
  atomicStore(&counts[first + 3u], inside);
}

// ---- layers._pair's lighting: frame n less the neighbour read nearer (ahead where the front's residual is the
// smaller, else behind), where both residuals' least is under 4 thr and both places lie inside.
@compute @workgroup_size(16, 16)
fn lightDiff(@builtin(global_invocation_id) g: vec3u) {
  let y = g.y + u.y0;
  if (g.x >= W || y >= H || g.y >= u.rows) { return; }
  let x = i32(g.x);
  let a = texA(x, i32(y));
  let pb = placeOf(u.back, x, i32(y), 0, 0);
  let pf = placeOf(u.front, x, i32(y), 0, 0);
  let rb = rough(pb, a);
  let rf = rough(pf, a);
  let i = y * W + g.x;
  let nearer = select(lightSample(u.back, 0u, g.x, y), lightSample(u.front, 1u, g.x, y), rf < rb);
  let ok = min(rb, rf) < u.thr4 && pb.inside && pf.inside;
  // The sign records eligibility. The magnitude identifies this neighbour even for rejected pixels.
  let tag = f32(u.slot);
  diff[i] = vec4f(nearer - a, select(-tag, max(1.0, tag), ok));
}

// One workgroup per cell and channel. Keep every count, even when the grid replaces the median.
var<workgroup> sorted: array<f32, 2048>;
var<workgroup> many: atomic<u32>;
var<workgroup> signs: atomic<u32>;
var<workgroup> totals: vec3u;
var<workgroup> bins: array<atomic<u32>, 256>;
var<workgroup> blocks: array<atomic<u32>, 16>;
var<workgroup> chosen: vec2u;

// The low 11 bits count at most 1600 samples. The rest hold the
// low 16 bits of each key summed modulo 2^21.
const SETTLED: u32 = 1600u;

// Select only within the required sign and magnitude range. A cell whose nonzero
// magnitudes all start with 0x3 can leave four known bits out of its keys.
fn cellRank(li: u32, rank: u32, data: array<f32, 7>, members: u32, negative: bool, drop: u32) -> vec2u {
  let flip = select(0u, 0xffffffffu, negative);
  var best = vec2u(0u, rank);
  for (var round = 0u; round < 4u; round++) {
    let shift = 24u - 8u * round;
    // Combine hits on each lane's first bin before adding to shared memory.
    var first = 256u;
    var sum = 0u;
    atomicStore(&bins[li], 0u);
    if (li < 16u) { atomicStore(&blocks[li], 0u); }
    workgroupBarrier();
    for (var k = 0u; k < 7u; k++) {
      let v = data[k];
      let key = (bitcast<u32>(v) << drop) ^ flip;
      let bin = (key ^ best.x) >> shift;
      if (((members >> k) & 1u) != 0u && bin < 256u) {
        let hit = 1u | ((key & 65535u) << 11u);
        if (first == 256u) { first = bin; }
        if (first == bin) { sum += hit; } else { atomicAdd(&bins[bin], hit); }
      }
    }
    if (first < 256u) { atomicAdd(&bins[first], sum); }
    workgroupBarrier();
    let count = atomicLoad(&bins[li]) & 2047u;
    if (count > 0u) { atomicAdd(&blocks[li >> 4u], count); }
    workgroupBarrier();
    if (li == 0u) {
      var k = best.y;
      chosen = vec2u(0u, 0xffffffffu);
      for (var b = 0u; b < 16u; b++) {
        let group = atomicLoad(&blocks[b]);
        if (k >= group) { k -= group; continue; }
        for (var i = b * 16u; i < b * 16u + 16u; i++) {
          let packed = atomicLoad(&bins[i]);
          let n = packed & 2047u;
          if (k < n) {
            chosen = vec2u(best.x | (i << shift), k);
            if (n == 1u && shift <= 16u) {
              chosen = vec2u(chosen.x | (packed >> 11u), SETTLED);
            } else if (shift == 8u || (shift == 16u && n <= 32u)) {
              // Subtract the known byte first. The remaining sum fits in 21 bits.
              // Rank k needs n-k positive entries to exceed zero, or k+1 units
              // of deficit to fall short of the maximum.
              let knownByte = select(0u, i * n * 256u, shift == 8u);
              let tail = ((packed >> 11u) - knownByte) & 0x1fffffu;
              let last = (1u << shift) - 1u;
              if (tail < n - k) { chosen.y = SETTLED; }
              if (n * last - tail <= k) { chosen = vec2u(chosen.x | last, SETTLED); }
            }
            break;
          }
          k -= n;
        }
        break;
      }
    }
    best = workgroupUniformLoad(&chosen);
    if (best.y == SETTLED) { return vec2u(best.x, 0u); }
  }
  return best;
}

@compute @workgroup_size(256)
fn cellMedians(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  // Three adjacent workgroups read the same pixels. Each row has 48 cells.
  let ch = wg.x % 3u;
  let cell = wg.x - ch + wg.y + u.y0 * CW;
  let cx = cell % CW;
  let cy = cell / CW;
  if (li == 0u) { atomicStore(&many, 0u); atomicStore(&signs, 0u); }
  if (li < 8u) { atomicStore(&blocks[li], 0u); }
  workgroupBarrier();
  var mine = 0u;
  var sides = 0u;
  var members = 0u;
  var wide = false;
  var data: array<f32, 7>;
  for (var k = 0u; k < 7u; k++) {
    let s = li + k * 256u;
    var v = INF;
    if (s < 1600u) {
      let d = diff[(cy * 40u + s / 40u) * W + cx * 40u + s % 40u];
      if (u.slot != 0u && abs(d.w) != f32(u.slot)) { mine += 1601u; }
      if (d.w > 0.5) {
        v = d[ch];
        mine++;
        let raw = bitcast<u32>(v);
        // A byte per sign and magnitude below or from 1/128. Keep the seven sample positions too.
        if (v != 0.0) {
          let atBit = select(0u, 16u, v > 0.0) + select(0u, 8u, (raw & 0x7fffffffu) >= 0x3c000000u);
          let bit = 1u << atBit;
          sides += bit;
          members |= bit << k;
        }
        wide = wide || (v != 0.0 && ((raw >> 28u) & 7u) != 3u);
        if (raw == 0x80000000u) { atomicOr(&signs, 0x80000000u); }
        if (!(abs(v) < INF)) { mine += 1601u; }
      }
    }
    data[k] = v;
  }
  // Even two faults per sample cost at most 1600 * 3203, below bit 23.
  atomicAdd(&many, mine | select(0u, 1u << 23u, wide));
  // Each of the eight residues contains exactly 200 samples. Unpack before combining residues.
  if (sides != 0u) { atomicAdd(&blocks[li & 7u], sides); }
  workgroupBarrier();
  if (li == 0u) {
    var small = 0u;
    var large = 0u;
    for (var i = 0u; i < 8u; i++) {
      let part = atomicLoad(&blocks[i]);
      small += part & 0x00ff00ffu;
      large += (part >> 8u) & 0x00ff00ffu;
    }
    totals = vec3u(atomicLoad(&many), (small + large) | atomicLoad(&signs), large);
  }
  let stats = workgroupUniformLoad(&totals);
  let n = stats.x & 0x7fffffu;
  if (n > 1600u) { return; }
  let at = u.at + 2u * (ch * CH * CW + cell);
  let rank = (max(n, 1u) - 1u) / 2u;
  let zero = (stats.y & 65535u) <= rank && (stats.y >> 16u) < n - rank;
  if (n <= 320u || zero) {
    if (li == 0u) {
      cells[at] = select(INF, 0.0, n > 0u);
      cells[at + 1u] = f32(n);
    }
    return;
  }
  if ((stats.y & 0x80000000u) == 0u) {
    let negative = (stats.y & 65535u) > rank;
    // Large negatives come first, large positives last.
    let cut = select(n - (stats.z >> 16u), stats.z & 65535u, negative);
    let upper = rank >= cut;
    let lower = select(select(n - (stats.y >> 16u), 0u, negative), cut, upper);
    let atBit = select(16u, 0u, negative) + select(0u, 8u, negative != upper);
    let drop = select(4u, 0u, stats.x != n);
    let best = cellRank(li, rank - lower, data, members >> atBit, negative, drop);
    if (li == 0u && best.y < n) {
      let prefix = select(0u, select(0x30000000u, 0xb0000000u, negative), drop != 0u);
      let bits = (best.x ^ select(0u, 0xffffffffu, negative)) >> drop;
      cells[at] = bitcast<f32>(prefix | bits);
      cells[at + 1u] = f32(n);
    }
    return;
  }
  for (var i = 0u; i < 7u; i++) { sorted[li + i * 256u] = data[i]; }
  sorted[li + 7u * 256u] = INF;
  workgroupBarrier();
  // Descending comparisons swap ties. Only mixed signed zeros can expose their order.
  for (var size = 2u; size <= 2048u; size = size * 2u) {
    for (var stride = size / 2u; stride > 0u; stride = stride / 2u) {
      for (var t = li; t < 1024u; t += 256u) {
        let i = 2u * t - (t & (stride - 1u));
        let j = i + stride;
        let up = (i & size) == 0u;
        let a = sorted[i];
        let b = sorted[j];
        if ((a > b) == up) {
          sorted[i] = b;
          sorted[j] = a;
        }
      }
      workgroupBarrier();
    }
  }
  if (li == 0u) {
    cells[at] = sorted[rank];
    cells[at + 1u] = f32(n);
  }
}

// ---- layers._pair against neighbour u.side: lit = a + the field of its finished grid; each step's 9 readings a
// quarter pixel apart (_range), how far lit lies outside each one's range, how far apart the two centres are; the
// pixel's bits for evidence: 1 proven (front), 2 follows (back), 4 inside, 8 the front's residual over OFF

// F.interpolate's bilinear (align_corners False) of a grid of 27 x 48 to the frame (class 2)
fn field(at: u32, x: u32, y: u32) -> vec3f {
  let scale = 0.025 + u.zero;
  let sy = max(fma(scale, f32(y) + 0.5, -0.5), 0.0);
  let sx = max(fma(scale, f32(x) + 0.5, -0.5), 0.0);
  let h1 = u32(sy);
  let w1 = u32(sx);
  let hp = select(0u, 1u, h1 < CH - 1u);
  let wp = select(0u, 1u, w1 < CW - 1u);
  let l1h = sy - f32(h1);
  let l0h = 1.0 - l1h;
  let l1w = sx - f32(w1);
  let l0w = 1.0 - l1w;
  var out: vec3f;
  for (var c = 0u; c < 3u; c++) {
    let o = at + c * CH * CW;
    let v00 = grid[o + h1 * CW + w1];
    let v01 = grid[o + h1 * CW + w1 + wp];
    let v10 = grid[o + (h1 + hp) * CW + w1];
    let v11 = grid[o + (h1 + hp) * CW + w1 + wp];
    out[c] = fma(l0h, fma(l0w, v00, l1w * v01), l1h * fma(l0w, v10, l1w * v11));
  }
  return out;
}

fn ranged(o: u32, x: i32, y: i32, p: Place, centre: vec3f) -> Range {
  var lo = centre;
  var hi = centre;
  // The offset in each axis is independent once the point is projected.
  let a = placeOf(o, x, y, -1, -1);
  let c = placeOf(o, x, y, 1, 1);
  let xx = vec3f(a.ix, p.ix, c.ix);
  let yy = vec3f(a.iy, p.iy, c.iy);
  for (var dy = 0; dy < 3; dy++) {
    for (var dx = 0; dx < 3; dx++) {
      if (dx == 1 && dy == 1) { continue; }
      let s = bilinear(Place(xx[dx], yy[dy], true));
      lo = min(lo, s);
      hi = max(hi, s);
    }
  }
  return Range(lo, hi);
}

// Only the side of the threshold matters. The range contains its centre,
// so a strict pass there survives every additional sample.
fn missAt(o: u32, x: i32, y: i32, p: Place, centre: vec3f, lit: vec3f) -> f32 {
  let known = amax3(abs(centre - lit));
  if (known < u.thr) { return known; }
  return roughRange(ranged(o, x, y, p, centre), lit);
}

fn pairMask(g: vec3u, y: u32, withOff: bool) -> u32 {
  let x = i32(g.x);
  let a = texA(x, i32(y));
  let pb = placeOf(u.back, x, i32(y), 0, 0);
  let pf = placeOf(u.front, x, i32(y), 0, 0);
  let inside = pb.inside && pf.inside;
  let off = withOff && rough(pf, a) > u.off;
  // Both counts matter even where the two motions cannot be distinguished.
  let flags = select(0u, 4u, inside) | select(0u, 8u, off);
  if (!inside) { return flags; }
  let behind = bilinear(pb);
  let ahead = bilinear(pf);
  let tells = amax3(abs(ahead - behind)) > u.thr2;
  if (!tells) {
    // A pan by one period of a stationary pattern predicts its exact colours
    // at both endpoints, yet can invert them halfway through the step.
    let z = u.zero;
    if (withOff && u.p0 != 0u && amax3(abs(pin3(a - ahead, z))) < u.thr && amax3(abs(pin3(a - behind, z))) < u.thr) {
      let halfway = bilinear(Place(pmul(padd(pb.ix, pf.ix, z), 0.5, z), pmul(padd(pb.iy, pf.iy, z), 0.5, z), true));
      // The cubic B-spline retains one third of alternating samples' contrast
      // at their centres. The difference must still clear twice the measured noise.
      let contrast = select(u.off, pmul(u.off, 1.0 / 3.0, z), u.p0 == 2u);
      if (amax3(abs(pin3(halfway - ahead, z))) > max(u.thr2, contrast)) { return flags | 16u; }
    }
    return flags;
  }
  let lit = a + field(u.grid, g.x, y);
  let rb = missAt(u.back, x, i32(y), pb, behind, lit);
  let rf = missAt(u.front, x, i32(y), pf, ahead, lit);
  let proven = rf < u.thr && rb >= u.thr;
  let follows = rb < u.thr && rf >= u.thr;
  return flags | select(0u, 1u, proven) | select(0u, 2u, follows);
}

@compute @workgroup_size(16, 16)
fn pairBits(@builtin(global_invocation_id) g: vec3u) {
  let y = g.y + u.y0;
  if (g.x >= W || y >= H || g.y >= u.rows) { return; }
  masks[u.side * W * H + y * W + g.x] = pairMask(g, y, true);
}

// ---- layers._evidence's front of both neighbours, counted for each of the four ways the two neighbours may prove
// (`proves`, decided by the host from the redrawn shares counted beside them): [0, 4) the front's count with proves
// (p, n) = (0, 0), (1, 0), (0, 1), (1, 1); 4, 5: proven by n and inside and off at p, and proven by n and inside at p;
// 6, 7 the same the other way round; then each neighbour's (p, n) pixels inside (8, 9), proven (10, 11), following the
// back (12, 13) and over OFF (14, 15): what the reference's `_pair` gives, counted as the tool records it
var<workgroup> red: array<vec4u, 256>;
@compute @workgroup_size(16, 16)
fn frontCounts(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = g.y + u.y0;
  var c: array<u32, 16>;
  if (g.x < W && y < H && g.y < u.rows) {
    let i = y * W + g.x;
    let p = masks[i];
    let n = masks[W * H + i];
    // A single neighbour cannot establish a repeating pattern.
    let ahead = (p & 1u) != 0u || (n & 1u) != 0u || (p & n & 16u) != 0u;
    for (var k = 0u; k < 4u; k++) {
      let once = ((p & 2u) != 0u && (k & 1u) != 0u) || ((n & 2u) != 0u && (k & 2u) != 0u);
      c[k] = select(0u, 1u, ahead && !once);
    }
    let pn = (n & 1u) != 0u;
    let pp = (p & 1u) != 0u;
    c[4] = select(0u, 1u, pn && (p & 4u) != 0u && (p & 8u) != 0u);
    c[5] = select(0u, 1u, pn && (p & 4u) != 0u);
    c[6] = select(0u, 1u, pp && (n & 4u) != 0u && (n & 8u) != 0u);
    c[7] = select(0u, 1u, pp && (n & 4u) != 0u);
    c[8] = (p >> 2u) & 1u;
    c[9] = (n >> 2u) & 1u;
    c[10] = p & 1u;
    c[11] = n & 1u;
    c[12] = (p >> 1u) & 1u;
    c[13] = (n >> 1u) & 1u;
    c[14] = (p >> 3u) & 1u;
    c[15] = (n >> 3u) & 1u;
  }
  // Each byte holds a sum of at most 128 flags. Unpack the two halves
  // before the last addition so a full group can count all 256 pixels.
  red[li] = vec4u(c[0], c[1], c[2], c[3]) | (vec4u(c[4], c[5], c[6], c[7]) << vec4u(8u)) |
    (vec4u(c[8], c[9], c[10], c[11]) << vec4u(16u)) | (vec4u(c[12], c[13], c[14], c[15]) << vec4u(24u));
  workgroupBarrier();
  for (var s = 128u; s >= 2u; s /= 2u) {
    if (li < s) { red[li] += red[li + s]; }
    workgroupBarrier();
  }
  if (li < 16u) {
    let shift = 8u * (li / 4u);
    let k = li % 4u;
    let total = ((red[0][k] >> shift) & 255u) + ((red[1][k] >> shift) & 255u);
    if (total != 0u) { atomicAdd(&counts[u.at + li], total); }
  }
}
