// The cut finder's measurements (episode.cuts at 41e39a5, the tops of the peaks offered; analysis1 spec 2.1), each with the reference's roundings as
// CUDA makes them: every product rounded alone (prod), sums in the order the kernel adds, divisions and square roots
// correctly rounded (div, by a value no compiler can fold; sqrtRn), pools as avg_pool2d and adaptive_avg_pool2d add (rows outer, columns inner, then
// one division by the count, or by the height and then the width). Frames live in slots of three buffers: the small
// frame (3 x 270 x 480 values of 16 bits, two a word), the luma at 135 x 240 less its 9 x 9 mean, and per frame its
// textured blocks and its layout cells. A slot is a frame's index in those buffers, given by the host.

const SH: u32 = 270u;
const SW: u32 = 480u;
const LH: u32 = 135u;
const LW: u32 = 240u;
const GH: u32 = 16u;
const GW: u32 = 30u;
const BLOCKS: u32 = 480u;
const SMALL_WORDS: u32 = 194400u;  // 3 x 270 x 480 / 2
const LUMA: u32 = 32400u;
// shifts offered at most (41e39a5): every peak's and top's nine and the identity; a top lies within 2 of its peak, so
// they all lie in three 7 x 7 squares: 147 and the identity (reached by three lone peaks apart whose windows reach TOP)
const MOST: u32 = 148u;
// words of `offered` a measurement: count, peaks count, 3 peaks (2 .. 7), MOST shifts (8 ..), then at TOPS the count of
// the tops and up to 75 of them (three 5 x 5 squares)
const OFFER: u32 = 456u;
const TOPS: u32 = 304u;
const TOP: f32 = 0.9;
// a shift offered lies within FAR + 3 of the identity (FAR 40): one bit of `seen` each, in a square of 87
const REACH: i32 = 43;
const SIDE: i32 = 87;

struct Params {
  slot: u32, other: u32, out: u32, p0: u32,
  zero: f32, flat2: f32, least: f32, two: f32,
  w0: f32, w1: f32, w2: f32, gain: f32,
  far: i32, p1: u32, p2: u32, p3: u32,
  // the tab's repair: rows r, g, b and offsets (source/host.ts repairMatrix)
  r0: vec4f, r1: vec4f, r2: vec4f, o: vec4f,
}

@group(0) @binding(0) var<uniform> pr: Params;
@group(0) @binding(1) var<storage, read_write> small: array<u32>;     // slots of SMALL_WORDS
@group(0) @binding(2) var<storage, read_write> lumas: array<f32>;     // slots of LUMA
@group(0) @binding(3) var<storage, read_write> info: array<u32>;      // per slot: 480 textured, then 144 cells (f32 bits)
@group(0) @binding(4) var<storage, read> input: array<u32>;           // a frame as uploaded
@group(0) @binding(4) var<storage, read> pairs: array<vec4u>;         // a converted picture, 16 bit RGBA, two pixels a vector
@group(0) @binding(5) var<storage, read> unit: array<f32>;            // a byte's value c / 255
@group(0) @binding(6) var<storage, read_write> thumb: array<f32>;     // the luma before its high pass, then 3 x 54 x 96 codes
@group(0) @binding(7) var<storage, read> surface: array<vec4f>;       // a pair's phase correlation, LH x LW, four points a vector
@group(0) @binding(8) var<storage, read_write> offered: array<i32>;   // per measurement OFFER: count, peaks count, 3 peaks, MOST shifts, tops
@group(0) @binding(9) var<storage, read_write> okBits: array<atomic<u32>>;  // per measurement MOST x 15 words: blocks at MATCH
@group(0) @binding(10) var<storage, read_write> scores: array<f32>;   // per measurement MOST x BLOCKS
@group(0) @binding(11) var<storage, read> places: array<f32>;         // _zoomed: LW columns then LH rows, unnormalized
@group(0) @binding(12) var<storage, read_write> out: array<f32>;      // _two: BLOCKS; _cells: 144 colours, 48 weights

const INFO: u32 = 624u;  // words of `info` a slot: 480 + 144

// x against (q 2^t)^2, exactly, in 32 bit integer limbs (q < 2^26): -1 under, 0 equal, 1 over. A float comparison or a
// fused residual is not exact on every card: the AMD part's compiler splits fma (measured: an ulp off on 16% of roots).
fn againstSquare(x: f32, q: u32, t: i32) -> i32 {
  let bits = bitcast<u32>(x);
  let mx = (bits & 0x7fffffu) | 0x800000u;
  let s = i32((bits >> 23u) & 0xffu) - 150 - 2 * t;
  // q^2 = qh^2 2^26 + 2 qh ql 2^13 + ql^2 (13 bit halves) in two limbs
  let qh = q >> 13u;
  let ql = q & 0x1fffu;
  let hh = qh * qh;
  let mid = 2u * qh * ql;
  let ll = ql * ql;
  let lo1 = ll + ((mid & 0x7ffffu) << 13u);
  let lo = lo1 + ((hh & 0x3fu) << 26u);
  let hi = (hh >> 6u) + (mid >> 19u) + select(0u, 1u, lo1 < ll) + select(0u, 1u, lo < lo1);
  // x = mx 2^s against q^2: s lies in 0 .. 40 for a root within a few ulps
  var xh = 0u;
  var xl = 0u;
  if (s >= 32) { xh = mx << u32(s - 32); } else if (s > 0) { xh = mx >> u32(32 - s); xl = mx << u32(s); } else if (s == 0) { xl = mx; } else { return select(-1, 1, f32(mx) * exp2(f32(s)) > f32(q) * f32(q)); }
  if (xh != hi) { return select(-1, 1, xh > hi); }
  if (xl != lo) { return select(-1, 1, xl > lo); }
  return 0;
}

// the square root rounded to nearest: the card's root moved by ulps while x lies past a midpoint between it and its
// neighbour, the midpoints squared exactly (againstSquare); no tie can fall on a midpoint
fn sqrtRn(x: f32) -> f32 {
  let b = bitcast<u32>(x);
  if (x <= 0.0 || ((b >> 23u) & 0xffu) == 0u) { return sqrt(max(x, 0.0)); }
  var c = sqrt(x);
  for (var k = 0; k < 6; k++) {
    let cb = bitcast<u32>(c);
    let e = i32((cb >> 23u) & 0xffu);
    let m = (cb & 0x7fffffu) | 0x800000u;
    // the midpoint above: (2m + 1) 2^(e - 151); below: (2m - 1) 2^(e - 151), or (4m - 1) 2^(e - 152) at a power of two
    if (againstSquare(x, 2u * m + 1u, e - 151) > 0) { c = bitcast<f32>(cb + 1u); continue; }
    let under = select(againstSquare(x, 2u * m - 1u, e - 151), againstSquare(x, 4u * m - 1u, e - 152), m == 0x800000u);
    if (under < 0) { c = bitcast<f32>(cb - 1u); continue; }
    break;
  }
  return c;
}

// a channel's 16 bit value in the small frame
fn smallCode(slot: u32, ch: u32, y: u32, x: u32) -> u32 {
  let i = (ch * SH + y) * SW + x;
  let w = small[slot * SMALL_WORDS + (i >> 1u)];
  return select(w & 0xffffu, w >> 16u, (i & 1u) == 1u);
}

fn smallAt(slot: u32, ch: u32, y: u32, x: u32) -> f32 { return f32(smallCode(slot, ch, y, x)); }

// _small of a whole converted picture, two small pixels of a row an invocation: each channel's 4 x 4 codes added (under
// 2^24, so whole numbers and floats give one sum), then their mean rounded
@compute @workgroup_size(16, 16)
fn smallFull(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= SW / 2u || g.y >= SH) { return; }
  var sums = array<vec3u, 2>();
  for (var k = 0u; k < 16u; k++) {
    let p = pairs[(4u * g.y + k / 4u) * 960u + 4u * g.x + k % 4u];
    sums[(k >> 1u) & 1u] += vec3u(p.x & 0xffffu, p.x >> 16u, p.y & 0xffffu) + vec3u(p.z & 0xffffu, p.z >> 16u, p.w & 0xffffu);
  }
  var words = vec3u(0u);
  for (var h = 0u; h < 2u; h++) { words |= vec3u(round(vec3f(sums[h]) * 0.0625)) << vec3u(16u * h); }
  for (var ch = 0u; ch < 3u; ch++) {
    small[pr.slot * SMALL_WORDS + (ch * SH + g.y) * (SW / 2u) + g.x] = words[ch];
  }
}

// the tab's small frame from VideoFrame.copyTo's RGBA bytes (one pixel a word): each pixel put right as the renderer's
// texel() does (render.wgsl), in 16 bit units, the 4 x 4 mean, rounded
@compute @workgroup_size(16, 16)
fn smallRgba(@builtin(global_invocation_id) g: vec3u) {
  let x2 = g.x;
  if (x2 >= SW / 2u || g.y >= SH) { return; }
  let y = g.y;
  let z = pr.zero;
  var words = vec3u(0u);
  for (var h = 0u; h < 2u; h++) {
    let x = 2u * x2 + h;
    var s = vec3f(0.0);
    for (var dy = 0u; dy < 4u; dy++) {
      for (var dx = 0u; dx < 4u; dx++) {
        let p = input[(4u * y + dy) * 1920u + 4u * x + dx];
        let u = vec3f(unit[p & 0xffu], unit[(p >> 8u) & 0xffu], unit[(p >> 16u) & 0xffu]);
        let r = prod(pr.r0.x, u.r, z) + prod(pr.r0.y, u.g, z) + prod(pr.r0.z, u.b, z) + pr.o.x;
        let gg = prod(pr.r1.x, u.r, z) + prod(pr.r1.y, u.g, z) + prod(pr.r1.z, u.b, z) + pr.o.y;
        let b = prod(pr.r2.x, u.r, z) + prod(pr.r2.y, u.g, z) + prod(pr.r2.z, u.b, z) + pr.o.z;
        let v = clamp(vec3f(r, gg, b), vec3f(0.0), vec3f(1.0));
        s = s + vec3f(prod(prod(v.r, pr.gain, z), 65535.0, z), prod(prod(v.g, pr.gain, z), 65535.0, z), prod(prod(v.b, pr.gain, z), 65535.0, z));
      }
    }
    words = words | (vec3u(round(s * 0.0625)) << vec3u(16u * h));
  }
  for (var ch = 0u; ch < 3u; ch++) {
    small[pr.slot * SMALL_WORDS + (ch * SH + y) * (SW / 2u) + x2] = words[ch];
  }
}

// _luma before its high pass: (frame * LUMA / 65535).sum(0) at the small size, then avg_pool2d of 2. (pin1, step 3)
// Each pixel's luma is arithmetic.wgsl's luma16P (its products rounded alone, then (red + green) + blue, as the fma
// forms here before), the four added in order and times 1/4 (exact), each pinned: the zero is `pr.zero` (binding 0).
@compute @workgroup_size(16, 16)
fn lumaHalf(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= LW || g.y >= LH) { return; }
  let z = pr.zero;
  // (pin1, step 5c) from the uniform zero, not the literal 0.0 (pairs.wgsl decisive's sum, arithmetic.wgsl's header)
  var s = z;
  for (var dy = 0u; dy < 2u; dy++) {
    for (var dx = 0u; dx < 2u; dx++) {
      let y = 2u * g.y + dy;
      let x = 2u * g.x + dx;
      let rg = smallCode(pr.slot, 0u, y, x) | (smallCode(pr.slot, 1u, y, x) << 16u);
      s = padd(s, luma16P(rg, smallCode(pr.slot, 2u, y, x), vec3f(pr.w0, pr.w1, pr.w2), z), z);
    }
  }
  thumb[g.y * LW + g.x] = pmul(s, 0.25, z);
}

// Each 16 by 16 tile shares its four-pixel halo. Zeros outside the
// image keep the raster sum intact. The divisor counts only real samples.
var<workgroup> halo: array<f32, 576>;

@compute @workgroup_size(16, 16)
fn highpass(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_id) l: vec3u) {
  for (var i = l.y * 16u + l.x; i < 576u; i += 256u) {
    let x = g.x - l.x + (i % 24u) - 4u;
    let y = g.y - l.y + (i / 24u) - 4u;
    var v = 0.0;
    if (x < LW && y < LH) { v = thumb[y * LW + x]; }
    halo[i] = v;
  }
  workgroupBarrier();
  if (g.x >= LW || g.y >= LH) { return; }
  var s = 0.0;
  for (var r = 0u; r < 9u; r++) {
    for (var c = 0u; c < 9u; c++) { s = s + halo[(l.y + r) * 24u + l.x + c]; }
  }
  let w = 1u + min(4u, g.x) + min(4u, LW - 1u - g.x);
  let h = 1u + min(4u, g.y) + min(4u, LH - 1u - g.y);
  let m = div(s, wholeP(w * h, pr.zero));
  lumas[pr.slot * LUMA + g.y * LW + g.x] = halo[(l.y + 4u) * 24u + l.x + 4u] - m;
}

// _textured: per block, the pool of y * y less the pool of y squared, over FLAT squared
@compute @workgroup_size(64)
fn textured(@builtin(global_invocation_id) g: vec3u) {
  let b = g.x;
  if (b >= BLOCKS) { return; }
  let z = pr.zero;
  let by = (b / GW) * 8u;
  let bx = (b % GW) * 8u;
  var s = 0.0;
  var s2 = 0.0;
  for (var dy = 0u; dy < 8u; dy++) {
    for (var dx = 0u; dx < 8u; dx++) {
      let v = lumas[pr.slot * LUMA + (by + dy) * LW + bx + dx];
      s = s + v;
      s2 = s2 + prod(v, v, z);
    }
  }
  let m = s * 0.015625;
  let var2 = s2 * 0.015625 - prod(m, m, z);
  info[pr.slot * INFO + b] = select(0u, 1u, var2 > pr.flat2);
}

// _layout's first step: the 54 x 96 thumbnail of the small frame in 8 bit codes (adaptive_avg_pool2d: 25 values added,
// divided by 5, then by 5; then by 257, rounded half to even)
@compute @workgroup_size(16, 16)
fn thumbCodes(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= 96u || g.y >= 54u * 3u) { return; }
  let ch = g.y / 54u;
  let y = g.y % 54u;
  // Five consecutive codes straddle three packed words. The starting
  // column decides which of the two outside samples belongs to this cell.
  let x = 5u * g.x;
  var sum = 0u;
  for (var dy = 0u; dy < 5u; dy++) {
    let at = pr.slot * SMALL_WORDS + ((ch * SH + 5u * y + dy) * SW + x) / 2u;
    let a = small[at];
    let b = small[at + 1u];
    let c = small[at + 2u];
    let outer = select(a & 65535u, c >> 16u, (x & 1u) != 0u);
    sum += (a >> 16u) + (b & 65535u) + (b >> 16u) + (c & 65535u) + outer;
  }
  // An odd divisor leaves at least 1/12850 to a half code. Rounding the
  // three divisions by 5, 5 and 257 to float32 costs less than 0.00003.
  thumb[LUMA + g.y * 96u + g.x] = wholeP((sum + 3212u) / 6425u, pr.zero);
}

// _layout's cells: the thumbnail's codes pooled to 6 x 8 (108 added, divided by 9, then by 12), into the slot's info
@compute @workgroup_size(64)
fn layoutCells(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= 144u) { return; }
  let ch = i / 48u;
  let cy = (i % 48u) / 8u;
  let cx = i % 8u;
  var s = 0.0;
  for (var dy = 0u; dy < 9u; dy++) {
    for (var dx = 0u; dx < 12u; dx++) {
      s = s + thumb[LUMA + (ch * 54u + 9u * cy + dy) * 96u + 12u * cx + dx];
    }
  }
  info[pr.slot * INFO + BLOCKS + i] = bitcast<u32>(div(div(s, 9.0 + pr.zero), 12.0 + pr.zero));
}

// _cells under a scene (the scene comes in `input`, one word a block): per cell of 45 x 60 small pixels the masked
// colour over the share the scene covers, divided by 257 (out 0..143), and that share (out 144..191)
@compute @workgroup_size(64)
fn cells(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= 192u) { return; }
  if (i >= 144u) {
    // the share of the cell the scene covers, and whether it is half of it
    let c = i - 144u;
    let cy = c / 8u;
    let cx = c % 8u;
    var s = 0.0;
    for (var y = 45u * cy; y < 45u * cy + 45u; y++) {
      for (var x = 60u * cx; x < 60u * cx + 60u; x++) {
        s = s + select(0.0, f32(input[(y / 16u) * GW + x / 16u]), y < 256u);
      }
    }
    let share = div(div(s, 45.0 + pr.zero), 60.0 + pr.zero);
    out[144u + c] = share;
    return;
  }
  let ch = i / 48u;
  let cy = (i % 48u) / 8u;
  let cx = i % 8u;
  var s = 0.0;
  var m = 0.0;
  for (var y = 45u * cy; y < 45u * cy + 45u; y++) {
    for (var x = 60u * cx; x < 60u * cx + 60u; x++) {
      let on = select(0.0, f32(input[(y / 16u) * GW + x / 16u]), y < 256u);
      s = s + smallAt(pr.slot, ch, y, x) * on;
      m = m + on;
    }
  }
  let pooled = div(div(s, 45.0 + pr.zero), 60.0 + pr.zero);
  let share = div(div(m, 45.0 + pr.zero), 60.0 + pr.zero);
  out[i] = div(div(pooled, max(share, 1e-6)), 257.0 + pr.zero);
}

// the three highest local maxima (5 x 5, the window clipped to the map) of a pair's surface, the highest first (of equal
// heights the earliest points are chosen), those within FAR as shifts, and the tops of each of those (41e39a5: the
// points of its 5 x 5, the window wrapped, that reach TOP of its height); then the shifts offered: each peak's nine,
// then each top's, then the identity, each once
var<workgroup> bestV: array<f32, 768>;
var<workgroup> bestI: array<i32, 768>;
var<workgroup> seen: array<u32, 237>;

fn better(v: f32, i: i32, w: f32, j: i32) -> bool {
  return v > w || (v == w && i < j);
}

fn heightAt(i: u32) -> f32 { return surface[i / 4u][i % 4u]; }

// Sixteen disjoint lists share the first 96 words of this measurement's
// offer. Each is sorted by height, then by the lower pixel index.
const LISTS: u32 = 16u;
@compute @workgroup_size(256)
fn partialPeaks(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3u) {
  var v = array<f32, 3>(-3.0e38, -3.0e38, -3.0e38);
  var k = array<i32, 3>(0x7fffffff, 0x7fffffff, 0x7fffffff);

  let stride = LW / 4u;
  for (var p = li + 256u * wg.x; p < LUMA / 4u; p += LISTS * 256u) {
    let row = p / stride;
    let col = p % stride;
    // the most of the five rows in each column of the vector and the two beside it, then of each point's five columns
    var a = vec4f(-3.0e38);
    var b = a;
    var c = a;
    for (var r = max(row, 2u) - 2u; r <= min(row + 2u, LH - 1u); r++) {
      let at = r * stride + col;
      if (col > 0u) { a = max(a, surface[at - 1u]); }
      b = max(b, surface[at]);
      if (col + 1u < stride) { c = max(c, surface[at + 1u]); }
    }
    let most = max(max(max(vec4f(a.zw, b.xy), vec4f(a.w, b.xyz)), b), max(vec4f(b.yzw, c.x), vec4f(b.zw, c.xy)));
    let own = surface[p];
    let heights = select(own, vec4f(-1.0), own < most);
    for (var e = 0u; e < 4u; e++) {
      let h = heights[e];
      let i = i32(4u * p + e);
      if (better(h, i, v[2], k[2])) {
        v[2] = h; k[2] = i;
        if (better(v[2], k[2], v[1], k[1])) {
          let tv = v[1]; let tk = k[1]; v[1] = v[2]; k[1] = k[2]; v[2] = tv; k[2] = tk;
          if (better(v[1], k[1], v[0], k[0])) {
            let uv = v[0]; let uk = k[0]; v[0] = v[1]; k[0] = k[1]; v[1] = uv; k[1] = uk;
          }
        }
      }
    }
  }
  for (var q = 0u; q < 3u; q++) { bestV[3u * li + q] = v[q]; bestI[3u * li + q] = k[q]; }
  workgroupBarrier();
  for (var halfSize = 128u; halfSize > 0u; halfSize >>= 1u) {
    if (li < halfSize) {
      var left = 3u * li;
      var right = 3u * (li + halfSize);
      for (var q = 0u; q < 3u; q++) {
        if (better(bestV[right], bestI[right], bestV[left], bestI[left])) {
          v[q] = bestV[right]; k[q] = bestI[right]; right++;
        } else {
          v[q] = bestV[left]; k[q] = bestI[left]; left++;
        }
      }
      for (var q = 0u; q < 3u; q++) { bestV[3u * li + q] = v[q]; bestI[3u * li + q] = k[q]; }
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    let at = pr.out * OFFER + wg.x * 6u;
    for (var i = 0u; i < 3u; i++) {
      offered[at + i] = bitcast<i32>(v[i]);
      offered[at + 3u + i] = k[i];
    }
  }
}

@compute @workgroup_size(256)
fn peaks(@builtin(local_invocation_index) li: u32) {
  if (li < 237u) { seen[li] = 0u; }
  workgroupBarrier();
  if (li != 0u) { return; }
  var tv = array<f32, 3>(-3.0e38, -3.0e38, -3.0e38);
  var tk = array<i32, 3>(0x7fffffff, 0x7fffffff, 0x7fffffff);
  // Only this invocation consumes the lists and writes the final offer.
  for (var q = 0u; q < 3u * LISTS; q++) {
    let at = pr.out * OFFER + 6u * (q / 3u) + q % 3u;
    let h = bitcast<f32>(offered[at]);
    let i = offered[at + 3u];
    if (better(h, i, tv[2], tk[2])) {
      tv[2] = h; tk[2] = i;
      if (better(tv[2], tk[2], tv[1], tk[1])) {
        let a = tv[1]; let b = tk[1]; tv[1] = tv[2]; tk[1] = tk[2]; tv[2] = a; tk[2] = b;
        if (better(tv[1], tk[1], tv[0], tk[0])) {
          let c = tv[0]; let d = tk[0]; tv[0] = tv[1]; tk[0] = tk[1]; tv[1] = c; tk[1] = d;
        }
      }
    }
  }
  let o = i32(pr.out * OFFER);
  // torch.topk lists equal heights with the later point first (an all-zero surface of two black frames gives (0, 2),
  // (0, 1), (0, 0)): the chosen three reordered so
  for (var round2 = 0; round2 < 2; round2++) {
    for (var q = 0u; q < 2u; q++) {
      if (tv[q] == tv[q + 1u] && tk[q] < tk[q + 1u]) {
        let a = tv[q]; let b = tk[q]; tv[q] = tv[q + 1u]; tk[q] = tk[q + 1u]; tv[q + 1u] = a; tk[q + 1u] = b;
      }
    }
  }
  var found = 0;
  var tops = 0;
  let t0 = o + i32(TOPS) + 1;
  for (var q = 0u; q < 3u; q++) {
    let i = tk[q];
    let py = i / i32(LW);
    let px = i % i32(LW);
    let dy = (py + i32(LH) / 2) % i32(LH) - i32(LH) / 2;
    let dx = (px + i32(LW) / 2) % i32(LW) - i32(LW) / 2;
    if (max(abs(dy), abs(dx)) <= pr.far) {
      offered[o + 2 + 2 * found] = dy;
      offered[o + 3 + 2 * found] = dx;
      found++;
      // its tops, row major: TOP times its height as torch makes it (a float32 product), the surface's own value at it
      let least = TOP * heightAt(u32(i));
      for (var u = -2; u <= 2; u++) {
        for (var w = -2; w <= 2; w++) {
          let yy = (py + u + i32(LH)) % i32(LH);
          let xx = (px + w + i32(LW)) % i32(LW);
          if (heightAt(u32(yy) * LW + u32(xx)) >= least) {
            offered[t0 + 2 * tops] = dy + u;
            offered[t0 + 1 + 2 * tops] = dx + w;
            tops++;
          }
        }
      }
    }
  }
  offered[o + i32(TOPS)] = tops;
  var shifts = 0;
  for (var q = 0; q < found + tops; q++) {
    var cy: i32;
    var cx: i32;
    if (q < found) {
      cy = offered[o + 2 + 2 * q];
      cx = offered[o + 3 + 2 * q];
    } else {
      cy = offered[t0 + 2 * (q - found)];
      cx = offered[t0 + 1 + 2 * (q - found)];
    }
    for (var ry = -1; ry <= 1; ry++) {
      for (var rx = -1; rx <= 1; rx++) {
        let sy = cy + ry;
        let sx = cx + rx;
        let bit = u32((sy + REACH) * SIDE + sx + REACH);
        if ((seen[bit / 32u] & (1u << (bit % 32u))) == 0u) {
          seen[bit / 32u] |= 1u << (bit % 32u);
          offered[o + 8 + 2 * shifts] = sy;
          offered[o + 9 + 2 * shifts] = sx;
          shifts++;
        }
      }
    }
  }
  let zero = u32(REACH * SIDE + REACH);
  if ((seen[zero / 32u] & (1u << (zero % 32u))) == 0u) { offered[o + 8 + 2 * shifts] = 0; offered[o + 9 + 2 * shifts] = 0; shifts++; }
  offered[o + 0] = shifts;
  offered[o + 1] = found;
}

// _scores: per offered shift and block of luma slot `slot`, the normalized cross correlation with luma slot `other`
// moved by the shift (the border repeated: F.pad's replicate), and whether it reaches MATCH
fn moved(y: i32, x: i32) -> f32 {
  let yy = u32(clamp(y, 0, i32(LH) - 1));
  let xx = u32(clamp(x, 0, i32(LW) - 1));
  return lumas[pr.other * LUMA + yy * LW + xx];
}

@compute @workgroup_size(64)
fn blockScores(@builtin(global_invocation_id) g: vec3u) {
  let b = g.x;
  let s = g.y;
  let o = pr.out * OFFER;
  if (b >= BLOCKS || i32(s) >= offered[o]) { return; }
  let z = pr.zero;
  let dy = offered[o + 8u + 2u * s];
  let dx = offered[o + 9u + 2u * s];
  let by = (b / GW) * 8u;
  let bx = (b % GW) * 8u;
  var sa = 0.0; var sb = 0.0; var saa = 0.0; var sbb = 0.0; var sab = 0.0;
  for (var ry = 0u; ry < 8u; ry++) {
    for (var rx = 0u; rx < 8u; rx++) {
      let a = lumas[pr.slot * LUMA + (by + ry) * LW + bx + rx];
      let m = moved(i32(by + ry) + dy, i32(bx + rx) + dx);
      sa = sa + a;
      sb = sb + m;
      saa = saa + prod(a, a, z);
      sbb = sbb + prod(m, m, z);
      sab = sab + prod(a, m, z);
    }
  }
  let ma = sa * 0.015625;
  let mb = sb * 0.015625;
  let va = max(saa * 0.015625 - prod(ma, ma, z), 0.0);
  let vb = max(sbb * 0.015625 - prod(mb, mb, z), 0.0);
  let score = div(sab * 0.015625 - prod(ma, mb, z), max(sqrtRn(prod(va, vb, z)), 1e-12));
  scores[(pr.out * MOST + s) * BLOCKS + b] = score;
  if (score >= pr.least) { atomicOr(&okBits[(pr.out * MOST + s) * 15u + b / 32u], 1u << (b % 32u)); }
}

// _two: per block, the smaller over the larger eigenvalue of the mean outer product of the luma's gradient
@compute @workgroup_size(64)
fn two(@builtin(global_invocation_id) g: vec3u) {
  let b = g.x;
  if (b >= BLOCKS) { return; }
  let z = pr.zero;
  let by = (b / GW) * 8u;
  let bx = (b % GW) * 8u;
  var sxx = 0.0; var syy = 0.0; var sxy = 0.0;
  for (var ry = 0u; ry < 8u; ry++) {
    for (var rx = 0u; rx < 8u; rx++) {
      let y = by + ry;
      let x = bx + rx;
      var gy = 0.0;
      var gx = 0.0;
      if (y >= 1u && y + 1u < LH) { gy = (lumas[pr.slot * LUMA + (y + 1u) * LW + x] - lumas[pr.slot * LUMA + (y - 1u) * LW + x]) * 0.5; }
      if (x >= 1u && x + 1u < LW) { gx = (lumas[pr.slot * LUMA + y * LW + x + 1u] - lumas[pr.slot * LUMA + y * LW + x - 1u]) * 0.5; }
      sxx = sxx + prod(gx, gx, z);
      syy = syy + prod(gy, gy, z);
      sxy = sxy + prod(gx, gy, z);
    }
  }
  let a = sxx * 0.015625;
  let bb = syy * 0.015625;
  let c = sxy * 0.015625;
  let m = (a + bb) * 0.5;
  let h = (a - bb) * 0.5;
  let root = sqrtRn(prod(h, h, z) + prod(c, c, z));
  out[pr.out * BLOCKS + b] = div(m - root, max(m + root, 1e-12));
}

// _zoomed: the luma of slot `slot` read at its centre plus exp(scale) times the way from it (bilinear, the border
// repeated), at the places the host unnormalized, into luma slot `out`
fn at(y: u32, x: u32) -> f32 { return lumas[pr.slot * LUMA + y * LW + x]; }

@compute @workgroup_size(16, 16)
fn zoomed(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= LW || g.y >= LH) { return; }
  let z = pr.zero;
  let ix = places[g.x];
  let iy = places[LW + g.y];
  let fx = floor(ix);
  let fy = floor(iy);
  let x0 = u32(fx);
  let y0 = u32(fy);
  let x1 = min(x0 + 1u, LW - 1u);
  let y1 = min(y0 + 1u, LH - 1u);
  let ex = fx + 1.0;
  let ey = fy + 1.0;
  var acc = prod(at(y0, x0), (ex - ix) * (ey - iy), z);
  acc = fma(at(y0, x1), (ix - fx) * (ey - iy), acc);
  acc = fma(at(y1, x0), (ex - ix) * (iy - fy), acc);
  acc = fma(at(y1, x1), (ix - fx) * (iy - fy), acc);
  lumas[pr.out * LUMA + g.y * LW + g.x] = acc;
}
