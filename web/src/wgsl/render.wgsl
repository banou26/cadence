// One output of a moved shot (spec 6): the frame shown moved to the instant, the border filled from the frames that show
// it, the last guard on the border only (it can change no pixel frame n shows, spec 1.5), and the last step to codes.
// Every product the reference rounds alone is a prod (arithmetic.wgsl), every sum in the reference's order. A picture is
// one vec4f a pixel (r, g, b, unused), row major.

// texel(): the reference's frames (rgba16uint, through its to_float table or an exactly matching scale) or the tab's own bytes
// (rgba8uint, through the repair of spec 5.2)
override REFERENCE: bool = false;
const READINGS: u32 = 16u;
const CANDIDATES: u32 = 24u;
const INF: f32 = 3.0e38;

struct Colour { r0: vec4f, r1: vec4f, r2: vec4f, o: vec4f, gain: f32, display: f32, zero: f32, unit16: f32 }

// How a frame is moved to the instant: kind 0 a translation (rows by y, then columns by x), 1 any other matrix, read
// per pixel from its displacement: e = (r0 - 1, r1, r2, r3, r4 - 1, r5, r6, r7) of r = a / a[2][2] (a zoom's matrix at
// an instant is a homography: its corners are interpolated one by one). rect: the output pixels it shows (x0, x1, y0, y1) when `known`, else decided per
// pixel from e. For kind 1, wy holds the low part of e instead of row weights.
struct Move {
  kind: u32, wholeY: u32, wholeX: u32, known: u32,
  // inner: a lead that is not separable (a zoom) with a rectangle it surely shows in x0 .. y1: the border's passes
  // visit the frame less it (`known` stays 0: its pixels decide `shows` themselves)
  baseY: i32, baseX: i32, x0: i32, x1: i32, y0: i32, y1: i32, inner: u32, own: u32,
  wy: array<f32, 8>, wx: array<f32, 8>, e: array<f32, 8>,
}
// a frame that may fill the border: mv moves it to the instant; judge reads frame n's pixels in it (M(m) M(n)^-1), from
// the host's positions at `pos` when separable (as a reading's), else per pixel from judge.e. When measuring the
// edge, judge's otherwise unused rectangle holds mv's half pixel reach.
struct Candidate { layer: u32, m: i32, separable: u32, pos: u32, mv: Move, judge: Move }
// kind: 0 own (frame n), 1 stands (the other frame, read where it stands), 2 carried (the other frame, moved); lead: the
// reading of frame n under the lead, which reads the moved picture; separable: its positions are the host's (`pos`)
struct Reading { layer: u32, kind: u32, lead: u32, separable: u32, pos: u32, pad0: u32, pad1: u32, pad2: u32, mv: Move }
struct Plan {
  // sides: 1 when the lead is separable and the sides of its bare pixels are the host's, at `sidesAt` of positions
  zero: f32, tau: f32, near: f32, layer: u32, candidates: u32, readings: u32, sides: u32, sidesAt: u32,
  // the border's boxes: top rows [0, y0), bottom rows [y1, H), left [0, x0) and right [x1, W) of rows [y0, y1); a lead
  // that is not separable has them about the rectangle it surely shows (`inner`), or none: the whole frame is one box
  lead: Move,
  candidate: array<Candidate, CANDIDATES>,
  reading: array<Reading, READINGS>,
  // per separable reading, at its `pos`: the bilinear read's position of every column, of every row, and whether each
  // lies inside the frame (1 or 0)
  positions: array<f32>,
}

@group(0) @binding(0) var store: texture_2d_array<u32>;
@group(0) @binding(1) var<storage, read> table: array<f32>;
@group(0) @binding(2) var<uniform> colour: Colour;
@group(0) @binding(3) var<storage, read> plan: Plan;
@group(0) @binding(5) var<storage, read_write> src: array<vec4f>;      // P, or tmp in the second pass
// borderA never reads src. Its binding holds the gate's reach table when requested.
@group(0) @binding(5) var<storage, read_write> reaches: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> dst: array<vec4f>;      // tmp, or moved
@group(0) @binding(7) var<storage, read_write> moved: array<vec4f>;    // frame n moved by the lead, not clamped
@group(0) @binding(8) var<storage, read_write> sideV: array<vec4f>;    // a border pixel: its image, and its flags
@group(0) @binding(9) var<storage, read_write> sideN: array<vec4f>;    // a border pixel: near, then what is written
// codes (one word a pixel), or uint16 (two); in the border's passes the judging (`tally` below). Atomic so that one
// binding serves both: a layout holds at most 8 storage buffers (WebGPU's default limit) and this one has 8
@group(0) @binding(10) var<storage, read_write> out: array<atomic<u32>>;

fn cx(x: i32) -> i32 { return clamp(x, 0, i32(W) - 1); }
fn cy(y: i32) -> i32 { return clamp(y, 0, i32(H) - 1); }

// The working value of a frame's pixel, the edge repeated.
fn texel(layer: u32, x: i32, y: i32) -> vec3f {
  let p = textureLoad(store, vec2i(cx(x), cy(y)), layer, 0);
  if (REFERENCE) {
    if (colour.unit16 > 0.0) { return fma(vec3f(p.rgb), vec3f(colour.unit16), vec3f(colour.zero)); }
    return vec3f(table[p.r], table[p.g], table[p.b]);
  }
  let z = colour.zero;
  let u = vec3f(table[p.r], table[p.g], table[p.b]);
  let r = prod(colour.r0.x, u.r, z) + prod(colour.r0.y, u.g, z) + prod(colour.r0.z, u.b, z) + colour.o.x;
  let g = prod(colour.r1.x, u.r, z) + prod(colour.r1.y, u.g, z) + prod(colour.r1.z, u.b, z) + colour.o.y;
  let b = prod(colour.r2.x, u.r, z) + prod(colour.r2.y, u.g, z) + prod(colour.r2.z, u.b, z) + colour.o.z;
  let v = clamp(vec3f(r, g, b), vec3f(0.0), vec3f(1.0));
  return vec3f(prod(v.r, colour.gain, z), prod(v.g, colour.gain, z), prod(v.b, colour.gain, z));
}

fn prod3(a: vec3f, b: f32, z: f32) -> vec3f { return vec3f(prod(a.r, b, z), prod(a.g, b, z), prod(a.b, b, z)); }

fn pic(x: i32, y: i32) -> vec3f {
  return src[u32(cy(y)) * W + u32(cx(x))].rgb;
}

// ---- the whole frame

@compute @workgroup_size(16, 16)
fn prepare(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  dst[g.y * W + g.x] = vec4f(texel(plan.layer, i32(g.x), i32(g.y)), 0.0);
}

// rows: tmp(x, y) from P along y
@compute @workgroup_size(16, 16)
fn rows(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  let z = plan.zero;
  let x = i32(g.x);
  let base = i32(g.y) + plan.lead.baseY;
  var acc: vec3f;
  if (plan.lead.wholeY == 1u) {
    acc = pic(x, base);
  } else {
    acc = prod3(pic(x, base - 3), plan.lead.wy[0], z);
    for (var k = 1; k < 8; k++) { acc = acc + prod3(pic(x, base + k - 3), plan.lead.wy[k], z); }
  }
  dst[g.y * W + g.x] = vec4f(acc, 0.0);
}

// columns: moved(x, y) from tmp along x
@compute @workgroup_size(16, 16)
fn columns(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  let z = plan.zero;
  let y = i32(g.y);
  let base = i32(g.x) + plan.lead.baseX;
  var acc: vec3f;
  if (plan.lead.wholeX == 1u) {
    acc = pic(base, y);
  } else {
    acc = prod3(pic(base - 3, y), plan.lead.wx[0], z);
    for (var k = 1; k < 8; k++) { acc = acc + prod3(pic(base + k - 3, y), plan.lead.wx[k], z); }
  }
  dst[g.y * W + g.x] = vec4f(acc, 0.0);
}

// render/weights.ts packs six floats per weight after the colour table. The linear approximation and its
// rounding error are kept apart until the curvature and the low parts of the weight and slope are included.
fn preciseTaps(d: vec2f, whole: f32) -> array<f32, 8> {
  let bin = min(1023u, u32((d.x - whole) * 1024.0));
  let centre = fma(1.0 / 1024.0, f32(bin) + 0.5, whole);
  let delta = fma(-1.0, centre, d.x);
  let t = fma(1.0, delta, d.y);
  let tail = fma(1.0, fma(-1.0, t, delta), d.y);
  let base = select(256u, 65536u, REFERENCE) + 48u * bin;
  var w: array<f32, 8>;
  for (var k = 0u; k < 8u; k++) {
    let at = base + 6u * k;
    let value = table[at];
    let slope = table[at + 2u];
    let line = fma(t, slope, value);
    let err = fma(t, slope, fma(-1.0, line, value));
    let curve = fma(t, table[at + 5u], table[at + 4u]);
    let correction = fma(t, fma(t, curve, table[at + 3u]), fma(tail, slope, err));
    w[k] = fma(1.0, line, fma(1.0, correction, table[at + 1u]));
  }
  return w;
}

// a move's displacement at pixel (x, y), in float32 (class 2): the position less the pixel's own, made from the small
// numbers so that it keeps its precision at x = 1919: ((r0 - 1) x + r1 y + r2 - x q) / (1 + q), q = r6 x + r7 y
fn displaced(e: array<f32, 8>, x: i32, y: i32, z: f32) -> vec2f {
  let fx = f32(x);
  let fy = f32(y);
  let q = prod(e[6], fx, z) + prod(e[7], fy, z);
  let d = 1.0 + q;
  let nx = (prod(e[0], fx, z) + prod(e[1], fy, z)) + e[2] - prod(fx, q, z);
  let ny = (prod(e[3], fx, z) + prod(e[4], fy, z)) + e[5] - prod(fy, q, z);
  return vec2f(nx / d, ny / d);
}

// Keep each displacement as a float and its remainder through the projective divide. The guard and the Lanczos
// read need the same displacement, including the part lost by rounding e or a sum of nearly opposite terms.
fn addPair(a: vec2f, b: vec2f) -> vec2f {
  let big = abs(a.x) >= abs(b.x);
  let hi = fma(1.0, a.x, b.x);
  let residual = fma(1.0, select(a.x, b.x, big), fma(-1.0, hi, select(b.x, a.x, big)));
  return vec2f(hi, fma(1.0, residual, fma(1.0, a.y, b.y)));
}

fn mulPair(a: vec2f, x: f32, z: f32) -> vec2f {
  let hi = prod(a.x, x, z);
  return vec2f(hi, fma(a.y, x, fma(a.x, x, -hi)));
}

fn projectAxis(m: Move, x: f32, y: f32, q: vec2f, j: u32, i: f32) -> vec2f {
  let z = plan.zero;
  let a = mulPair(vec2f(m.e[j], m.wy[j]), x, z);
  let b = mulPair(vec2f(m.e[j + 1u], m.wy[j + 1u]), y, z);
  let c = vec2f(m.e[j + 2u], m.wy[j + 2u]);
  let n = addPair(addPair(a, b), addPair(c, mulPair(q, -i, z)));
  let t = n.x / (1.0 + q.x);
  let rem = addPair(addPair(n, vec2f(-t, 0.0)), mulPair(q, -t, z));
  return vec2f(t, (rem.x + rem.y) / (1.0 + q.x));
}

fn projected(m: Move, x: i32, y: i32) -> vec4f {
  let z = plan.zero;
  if (m.kind == 0u) {
    let d = displaced(m.e, x, y, z);
    return vec4f(d.x, 0.0, d.y, 0.0);
  }
  let fx = f32(x);
  let fy = f32(y);
  let q = addPair(mulPair(vec2f(m.e[6], m.wy[6]), fx, z), mulPair(vec2f(m.e[7], m.wy[7]), fy, z));
  return vec4f(projectAxis(m, fx, fy, q, 0u, fx), projectAxis(m, fx, fy, q, 3u, fy));
}

struct Position { x: f32, y: f32, valid: bool }

fn readPosition(m: Move, x: i32, y: i32) -> Position {
  let d = projected(m, x, y);
  let sx = f32(x) + d.x;
  let sy = f32(y) + d.z;
  let valid = sx >= -0.5 && sx <= f32(W) - 0.5 && sy >= -0.5 && sy <= f32(H) - 0.5;
  let ix = samplePosition(x, d.xy, f32(W - 1u), plan.zero);
  let iy = samplePosition(y, d.zw, f32(H - 1u), plan.zero);
  return Position(ix, iy, valid);
}

// Where a matrix that is not a translation reads one pixel: the 8 weights a way and the first column and row read.
struct Kernel { wx: array<f32, 8>, wy: array<f32, 8>, bx: i32, by: i32 }

fn kernelOf(m: Move, x: i32, y: i32) -> Kernel {
  let d = projected(m, x, y);
  let fx = floor(d.x);
  let fy = floor(d.z);
  return Kernel(preciseTaps(d.xy, fx), preciseTaps(d.zw, fy), x + i32(fx), y + i32(fy));
}

fn sum3(a: vec3f, b: vec3f, z: f32) -> vec3f {
  return fma(vec3f(1.0 + z), a, b);
}

// geometry._warp_general sums each row with CUDA's tree over eight lanes, then adds rows in order.
fn sum8(v: array<vec3f, 8>, z: f32) -> vec3f {
  let even = sum3(sum3(v[0], v[4], z), sum3(v[2], v[6], z), z);
  let odd = sum3(sum3(v[1], v[5], z), sum3(v[3], v[7], z), z);
  return sum3(even, odd, z);
}

// a frame of the store moved by a matrix that is not a translation, at one pixel: 64 reads, the inner sum along x, then
// along y. (P's own is `generalP`, apart, so that a pipeline that never reads P, the gate's, need not bind it.)
fn general(layer: u32, m: Move, x: i32, y: i32) -> vec3f {
  let z = plan.zero;
  let q = kernelOf(m, x, y);
  var acc = vec3f(0.0);
  for (var k = 0; k < 8; k++) {
    var v: array<vec3f, 8>;
    for (var j = 0; j < 8; j++) { v[j] = prod3(texel(layer, q.bx + j - 3, q.by + k - 3), q.wx[j], z); }
    acc = sum3(acc, prod3(sum8(v, z), q.wy[k], z), z);
  }
  return acc;
}

// the same of P (src), the same sums in the same order
fn generalP(m: Move, x: i32, y: i32) -> vec3f {
  let z = plan.zero;
  let q = kernelOf(m, x, y);
  var acc = vec3f(0.0);
  for (var k = 0; k < 8; k++) {
    var v: array<vec3f, 8>;
    for (var j = 0; j < 8; j++) { v[j] = prod3(pic(q.bx + j - 3, q.by + k - 3), q.wx[j], z); }
    acc = sum3(acc, prod3(sum8(v, z), q.wy[k], z), z);
  }
  return acc;
}

// the lead's move of a zoom: moved(x, y) from P
@compute @workgroup_size(16, 16)
fn zoom(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  dst[g.y * W + g.x] = vec4f(generalP(plan.lead, i32(g.x), i32(g.y)), 0.0);
}

// a frame moved to the instant at one pixel, from the store: rows first, then columns, as the whole frame's passes
fn movedAt(layer: u32, m: Move, x: i32, y: i32) -> vec3f {
  if (m.kind == 1u) { return general(layer, m, x, y); }
  let z = plan.zero;
  let by = y + m.baseY;
  let bx = x + m.baseX;
  var acc: vec3f;
  let columns = select(8, 1, m.wholeX == 1u);
  for (var k = 0; k < columns; k++) {
    let c = select(bx + k - 3, bx, m.wholeX == 1u);
    var col: vec3f;
    if (m.wholeY == 1u) {
      col = texel(layer, c, by);
    } else {
      col = prod3(texel(layer, c, by - 3), m.wy[0], z);
      for (var j = 1; j < 8; j++) { col = col + prod3(texel(layer, c, by + j - 3), m.wy[j], z); }
    }
    if (m.wholeX == 1u) { acc = col; } else if (k == 0) { acc = prod3(col, m.wx[0], z); } else { acc = acc + prod3(col, m.wx[k], z); }
  }
  return acc;
}

// whether a move shows output pixel (x, y): its position within the outer pixel centres, widened by 1e-6 (render.shows)
fn shows(m: Move, x: i32, y: i32) -> bool {
  if (m.known == 1u) { return x >= m.x0 && x < m.x1 && y >= m.y0 && y < m.y1; }
  let d = displaced(m.e, x, y, plan.zero);
  return d.x >= -f32(x) - 1e-6 && d.x <= f32(i32(W) - 1 - x) + 1e-6 && d.y >= -f32(y) - 1e-6 && d.y <= f32(i32(H) - 1 - y) + 1e-6;
}

// ---- the border

// The border pixel of a linear index over the boxes; (-1, -1) past them.
fn border(i: u32) -> vec2i {
  let L = plan.lead;
  if (L.known == 0u && L.inner == 0u) {
    if (i >= W * H) { return vec2i(-1); }
    return vec2i(i32(i % W), i32(i / W));
  }
  let w = i32(W);
  let h = i32(H);
  var j = i32(i);
  let top = w * L.y0;
  if (j < top) { return vec2i(j % w, j / w); }
  j -= top;
  let bottom = w * (h - L.y1);
  if (j < bottom) { return vec2i(j % w, L.y1 + j / w); }
  j -= bottom;
  let rowsBetween = L.y1 - L.y0;
  let left = L.x0 * rowsBetween;
  if (j < left) { return vec2i(j % L.x0, L.y0 + j / L.x0); }
  j -= left;
  let right = (w - L.x1) * rowsBetween;
  if (j < right) { return vec2i(L.x1 + j % (w - L.x1), L.y0 + j / (w - L.x1)); }
  return vec2i(-1);
}

struct Range { lo: vec3f, hi: vec3f }

// the 3 x 3 low and high of a frame around a pixel, over the pixels inside (max_pool2d pads with -inf)
fn range3c(layer: u32, x: u32, y: u32) -> Range {
  var lo = vec3f(INF);
  var hi = vec3f(-INF);
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let px = i32(x) + dx;
      let py = i32(y) + dy;
      if (px >= 0 && px < i32(W) && py >= 0 && py < i32(H)) {
        let v = texel(layer, px, py);
        lo = min(lo, v);
        hi = max(hi, v);
      }
    }
  }
  return Range(lo, hi);
}

// how far v lies outside a reading's range at (x, y), and the range: INF where the reading's position is outside
struct Miss { miss: f32, low: vec3f, high: vec3f }

fn missOf(r: Reading, v: vec3f, x: i32, y: i32) -> Miss {
  let z = plan.zero;
  var ix: f32;
  var iy: f32;
  var valid: bool;
  if (r.separable == 1u) {
    ix = plan.positions[r.pos + u32(x)];
    iy = plan.positions[r.pos + W + u32(y)];
    valid = plan.positions[r.pos + W + H + u32(x)] > 0.5 && plan.positions[r.pos + 2u * W + H + u32(y)] > 0.5;
  } else {
    let p = readPosition(r.mv, x, y);
    valid = p.valid;
    ix = p.x;
    iy = p.y;
  }
  let b = bi(ix, iy);
  let nw = range3c(r.layer, b.x0, b.y0);
  let ne = range3c(r.layer, b.x1, b.y0);
  let sw = range3c(r.layer, b.x0, b.y1);
  let se = range3c(r.layer, b.x1, b.y1);
  let lo = vec3f(mix4(b, nw.lo.r, ne.lo.r, sw.lo.r, se.lo.r, z), mix4(b, nw.lo.g, ne.lo.g, sw.lo.g, se.lo.g, z), mix4(b, nw.lo.b, ne.lo.b, sw.lo.b, se.lo.b, z));
  let hi = vec3f(mix4(b, nw.hi.r, ne.hi.r, sw.hi.r, se.hi.r, z), mix4(b, nw.hi.g, ne.hi.g, sw.hi.g, se.hi.g, z), mix4(b, nw.hi.b, ne.hi.b, sw.hi.b, se.hi.b, z));
  var m3: vec3f;
  if (r.lead == 1u) {
    m3 = moved[u32(y) * W + u32(x)].rgb;
  } else {
    m3 = movedAt(r.layer, r.mv, x, y);
  }
  let low = min(lo, m3) - vec3f(plan.tau);
  let high = max(hi, m3) + vec3f(plan.tau);
  let d = max(low - v, vec3f(0.0)) + max(v - high, vec3f(0.0));
  return Miss(select(INF, max(max(d.r, d.g), d.b), valid), low, high);
}

// ---- the border's fill (render._single at 72d69fd; out/agents/review-border1/browser.md, lines 1 to 9)
// A bare pixel belongs to one side (left, right, top, bottom: where its position lies farthest past the frame). Per
// side, the frames are tried nearest first: a frame that shows a pixel still left is judged for that side once, by
// frame n's RING outer pixels along it read in the frame, and fills what it shows only when it shows the same picture
// there; else it fills nothing and is marked refused. A pixel no frame filled keeps the moved frame when a refused
// frame shows it, else frame n's own pixel.
// A frame's judging depends on frames n and m and the side only, not on the instant: it is made once a source frame
// (the tally is cleared when frame n is prepared) and kept for the outputs that show frame n.
// The tally (in `out`), a frame by its offset o = m - n + 12 (0 to 24): [0, 4) the frames each side needs judged (bits
// by o: a frame that shows a bare pixel of the side), 4 the frames refused where this output tried them, [5, 9) the
// frames judged already for each side, then per o and side s at 12 + 4 (4 o + s): the ring's pixels inside the frame,
// those over OFF, and their lift summed in fixed point (FIXED a unit)
const RING: i32 = 8;
const OFF: f32 = 24.0 / 255.0;   // torch compares a float32 tensor with the Python float in float32
const LEVEL: f32 = 4.0 / 255.0;
const FIXED: f32 = 16384.0;
const LEFT_OPEN: u32 = 64u;
const BARE: u32 = 128u;
const OFFSETS: u32 = 25u;
const TALLY: u32 = 12u + 4u * 4u * OFFSETS;

fn tallyAt(o: u32, s: u32) -> u32 { return 12u + 4u * (4u * o + s); }
fn offsetOf(k: Candidate) -> u32 { return u32(k.m + 12); }
fn keepsEdge(s: u32) -> bool { return (plan.lead.own & (1u << s)) != 0u; }
fn measureEdge() -> bool { return (plan.lead.own & 16u) != 0u; }

// a double held as two float32: a >= b
fn atLeast(ah: f32, al: f32, bh: f32, bl: f32) -> bool { return ah > bh || (ah == bh && al >= bl); }

// render._single: strictly over HALF from frame n, without render.shows' tolerance.
fn pastHalf(x: i32, y: i32) -> bool {
  if (plan.sides == 1u) {
    let cx = plan.sidesAt + 3u * u32(x);
    let cy = plan.sidesAt + 3u * W + 3u * u32(y);
    return !atLeast(0.5, 0.0, plan.positions[cx], plan.positions[cx + 1u]) ||
           !atLeast(0.5, 0.0, plan.positions[cy], plan.positions[cy + 1u]);
  }
  let d = displaced(plan.lead.e, x, y, plan.zero);
  return d.x < -f32(x) - 0.5 || d.x > f32(i32(W) - 1 - x) + 0.5 ||
         d.y < -f32(y) - 0.5 || d.y > f32(i32(H) - 1 - y) + 0.5;
}

fn withinHalf(k: Candidate, x: i32, y: i32) -> bool {
  if (k.judge.known == 1u) { return shows(k.judge, x, y); }
  let d = displaced(k.mv.e, x, y, plan.zero);
  let e = 0.500001;
  return d.x >= -f32(x) - e && d.x <= f32(i32(W) - 1 - x) + e &&
         d.y >= -f32(y) - e && d.y <= f32(i32(H) - 1 - y) + e;
}

// the side of a bare pixel (0 left, 1 right, 2 top, 3 bottom)
fn sideOf(x: i32, y: i32) -> u32 {
  if (plan.sides == 1u) {
    let cx3 = plan.sidesAt + 3u * u32(x);
    let cy3 = plan.sidesAt + 3u * W + 3u * u32(y);
    if (atLeast(plan.positions[cx3], plan.positions[cx3 + 1u], plan.positions[cy3], plan.positions[cy3 + 1u])) { return u32(plan.positions[cx3 + 2u]); }
    return u32(plan.positions[cy3 + 2u]);
  }
  let d = displaced(plan.lead.e, x, y, plan.zero);
  let sx = f32(x) + d.x;
  let sy = f32(y) + d.y;
  let past = array<f32, 4>(-sx, sx - f32(W - 1u), -sy, sy - f32(H - 1u));
  var best = 0u;
  for (var k = 1u; k < 4u; k++) { if (past[k] > past[best]) { best = k; } }
  return best;
}

// whether candidate c fills side s (its judging summed by `judge`): refused when over OTHER of the ring's pixels inside
// the frame lie over OFF outside its 3 x 3, or when their lift, summed, is over LEVEL a pixel (both strict; none inside
// accepts)
fn accepted(o: u32, s: u32) -> bool {
  let at = tallyAt(o, s);
  let count = bitcast<i32>(atomicLoad(&out[at]));
  let off = bitcast<i32>(atomicLoad(&out[at + 1u]));
  let lift = abs(f32(bitcast<i32>(atomicLoad(&out[at + 2u]))));
  return !(5 * off > count || lift > FIXED * LEVEL * f32(count));
}

fn bareAt(x: i32, y: i32) -> bool {
  if (!pastHalf(x, y)) { return false; }
  let s = sideOf(x, y);
  for (var c = 0u; c < plan.candidates; c++) {
    let k = plan.candidate[c];
    if (withinHalf(k, x, y) && accepted(offsetOf(k), s)) { return false; }
  }
  return true;
}

// seam.Seam.pieces: the coordinate along frame n's side, before the move. For a separable
// lead, sidesOf stores -s or s - (size - 1) as hi, lo. Keep the low part at integer boundaries.
fn alongEdge(x: i32, y: i32, vertical: bool) -> i32 {
  if (plan.sides == 1u) {
    let at = plan.sidesAt + 3u * select(u32(x), W + u32(y), vertical);
    let far = (u32(plan.positions[at + 2u]) & 1u) != 0u;
    let signOf = select(-1.0, 1.0, far);
    let hi = signOf * plan.positions[at];
    let lo = signOf * plan.positions[at + 1u];
    let base = select(0, i32(select(W, H, vertical)) - 1, far);
    return base + i32(floor(hi)) - select(0, 1, hi == floor(hi) && lo < 0.0);
  }
  let d = displaced(plan.lead.e, x, y, plan.zero);
  return select(x, y, vertical) + i32(floor(select(d.x, d.y, vertical)));
}

fn reachPiece(at: u32, depth: u32) {
  if (atomicMax(&reaches[at], depth) == 0u) {
    atomicAdd(&reaches[(plan.lead.own >> 5u) & 2047u], 1u);
  }
}

fn reachOf(x: i32, y: i32, came: u32) {
  let s = sideOf(x, y);
  let length = select(W, H, s < 2u);
  let along = alongEdge(x, y, s < 2u);
  if (along < 0 || u32(along) >= length) { return; }
  let depth = u32(min(min(x + 1, i32(W) - x), min(y + 1, i32(H) - y)));
  let at = (plan.lead.own >> 16u) * 4u + ((came - 52u) * 4u + s) * 30u;
  let piece = u32(along) / 64u;
  reachPiece(at + piece, depth);
  // The last piece ends at the corner even where it overlaps the one before it.
  let last = (length - 1u) / 64u;
  if (piece != last && u32(along) >= length - 64u) { reachPiece(at + last, depth); }
}

fn ringCount(s: u32) -> u32 { return select(u32(RING) * W, u32(RING) * H, s < 2u); }
fn ringPixel(s: u32, i: u32) -> vec2i {
  let r = u32(RING);
  if (s == 0u) { return vec2i(i32(i % r), i32(i / r)); }
  if (s == 1u) { return vec2i(i32(W - r + i % r), i32(i / r)); }
  if (s == 2u) { return vec2i(i32(i % W), i32(i / W)); }
  return vec2i(i32(i % W), i32(H - r + i / W));
}

// with frame n prepared: nothing judged yet
@compute @workgroup_size(256)
fn clearTally(@builtin(global_invocation_id) g: vec3u) {
  if (g.x < TALLY) { atomicStore(&out[g.x], 0u); }
}

// an output begins: no frame refused yet
@compute @workgroup_size(1)
fn clearRefused() { atomicStore(&out[4], 0u); }

// The two horizontal windows share their middle pixels. Clamping a read to the image
// edge repeats an existing value, which cannot change either extremum.
fn twoRanges(layer: u32, x: i32, y: i32) -> array<Range, 2> {
  let a = texel(layer, x - 1, y);
  let b = texel(layer, x, y);
  let c = texel(layer, x + 1, y);
  let d = texel(layer, x + 2, y);
  let l = min(b, c);
  let h = max(b, c);
  return array<Range, 2>(Range(min(l, a), max(h, a)), Range(min(l, d), max(h, d)));
}

fn joinedRange(a: Range, b: Range) -> Range {
  return Range(min(a.lo, b.lo), max(a.hi, b.hi));
}

// The four bilinear corners share the two middle rows. At the last pixel on either axis
// both corners use the same window, including its neighbour inside the frame.
fn ranges4(layer: u32, b: Bi) -> array<Range, 4> {
  let x = i32(b.x0);
  let y = i32(b.y0);
  let top = twoRanges(layer, x, y - 1);
  let middle0 = twoRanges(layer, x, y);
  let middle1 = twoRanges(layer, x, y + 1);
  let bottom = twoRanges(layer, x, y + 2);
  let l = joinedRange(middle0[0], middle1[0]);
  let r = joinedRange(middle0[1], middle1[1]);
  let nw = joinedRange(top[0], l);
  var ne = joinedRange(top[1], r);
  var sw = joinedRange(bottom[0], l);
  var se = joinedRange(bottom[1], r);
  if (b.x1 == b.x0) { ne = nw; se = sw; }
  if (b.y1 == b.y0) { sw = nw; se = ne; }
  return array<Range, 4>(nw, ne, sw, se);
}

var<workgroup> wneed: array<atomic<u32>, 4>;
var<workgroup> wrefused: atomic<u32>;

// which candidates each side needs judged: those that show one of its bare pixels
@compute @workgroup_size(256)
fn need(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
  if (l < 4u) { atomicStore(&wneed[l], 0u); }
  workgroupBarrier();
  let p = border(g.x + g.y * 65535u * 256u);
  if (p.x >= 0 && !shows(plan.lead, p.x, p.y)) {
    let s = sideOf(p.x, p.y);
    if (!keepsEdge(s)) {
      var bits = 0u;
      for (var c = 0u; c < plan.candidates; c++) {
        let k = plan.candidate[c];
        if (measureEdge()) {
          if (withinHalf(k, p.x, p.y)) { bits |= 1u << offsetOf(k); }
        } else if (shows(k.mv, p.x, p.y)) { bits |= 1u << offsetOf(k); }
      }
      if (bits != 0u) { atomicOr(&wneed[s], bits); }
    }
  }
  workgroupBarrier();
  if (l < 4u) {
    let b = atomicLoad(&wneed[l]);
    if (b != 0u) { atomicOr(&out[l], b); }
  }
}

var<workgroup> wcount: array<u32, 256>;
var<workgroup> woff: array<u32, 256>;
var<workgroup> wlift: array<f32, 256>;

// one candidate (g.y / 4) judged on one side (g.y % 4), unless judged already for frame n, a ring pixel q of frame n a
// thread: frame n's value against the 3 x 3 low and high of the candidate's frame read bilinearly where q lies in it
@compute @workgroup_size(256)
fn judge(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) {
  let c = w.y / 4u;
  let s = w.y % 4u;
  let i = w.x * 256u + l;
  // (no return before the barriers: they are met in uniform control flow, the work skipped where not asked)
  let o = select(0u, offsetOf(plan.candidate[min(c, CANDIDATES - 1u)]), c < plan.candidates);
  let asked = c < plan.candidates && w.x * 256u < ringCount(s) && ((atomicLoad(&out[s]) & ~atomicLoad(&out[5u + s])) & (1u << o)) != 0u;
  var inside = 0u;
  var off = 0u;
  var lift = 0.0;
  if (asked && i < ringCount(s)) {
    let q = ringPixel(s, i);
    let k = plan.candidate[c];
    let z = plan.zero;
    var ix: f32;
    var iy: f32;
    var valid: bool;
    if (k.separable == 1u) {
      ix = plan.positions[k.pos + u32(q.x)];
      iy = plan.positions[k.pos + W + u32(q.y)];
      valid = plan.positions[k.pos + W + H + u32(q.x)] > 0.5 && plan.positions[k.pos + 2u * W + H + u32(q.y)] > 0.5;
    } else {
      let p = readPosition(k.judge, q.x, q.y);
      valid = p.valid;
      ix = p.x;
      iy = p.y;
    }
    if (valid) {
      let b = bi(ix, iy);
      let r4 = ranges4(k.layer, b);
      let nw = r4[0];
      let ne = r4[1];
      let sw = r4[2];
      let se = r4[3];
      let lo = vec3f(mix4(b, nw.lo.r, ne.lo.r, sw.lo.r, se.lo.r, z), mix4(b, nw.lo.g, ne.lo.g, sw.lo.g, se.lo.g, z), mix4(b, nw.lo.b, ne.lo.b, sw.lo.b, se.lo.b, z));
      let hi = vec3f(mix4(b, nw.hi.r, ne.hi.r, sw.hi.r, se.hi.r, z), mix4(b, nw.hi.g, ne.hi.g, sw.hi.g, se.hi.g, z), mix4(b, nw.hi.b, ne.hi.b, sw.hi.b, se.hi.b, z));
      let v = texel(plan.layer, q.x, q.y);
      let above = max(v - hi, vec3f(0.0));
      let below = max(lo - v, vec3f(0.0));
      let sum = above + below;
      inside = 1u;
      off = select(0u, 1u, max(max(sum.r, sum.g), sum.b) > OFF);
      let d3 = above - below;
      lift = ((d3.r + d3.g) + d3.b) * (1.0 / 3.0);
    }
  }
  wcount[l] = inside;
  woff[l] = off;
  wlift[l] = lift;
  workgroupBarrier();
  for (var step = 128u; step > 0u; step >>= 1u) {
    if (l < step) {
      wcount[l] += wcount[l + step];
      woff[l] += woff[l + step];
      wlift[l] += wlift[l + step];
    }
    workgroupBarrier();
  }
  if (asked && l == 0u) {
    let at = tallyAt(o, s);
    atomicAdd(&out[at], wcount[0]);
    atomicAdd(&out[at + 1u], woff[0]);
    atomicAdd(&out[at + 2u], bitcast<u32>(i32(round(wlift[0] * FIXED))));
  }
}

// the fill: a bare pixel's side, its candidates in order; the first that shows it and fills its side gives its value;
// one that shows it and is refused there is marked. A pixel none filled is left open (LEFT_OPEN) for borderA.
@compute @workgroup_size(256)
fn fill(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32) {
  if (l == 0u) { atomicStore(&wrefused, 0u); }
  workgroupBarrier();
  let p = border(g.x + g.y * 65535u * 256u);
  if (p.x >= 0 && !shows(plan.lead, p.x, p.y)) {
    let s = sideOf(p.x, p.y);
    let i = u32(p.y) * W + u32(p.x);
    if (keepsEdge(s)) {
      // The guard still reads this pixel, with no supplying frame and no LEFT_OPEN flag.
      sideV[i] = vec4f(moved[i].rgb, 0.0);
    } else {
      var v = vec3f(0.0);
      var came = 0u;
      var refused = 0u;
      for (var c = 0u; c < plan.candidates; c++) {
        let k = plan.candidate[c];
        if (!shows(k.mv, p.x, p.y)) { continue; }
        if (accepted(offsetOf(k), s)) {
          v = movedAt(k.layer, k.mv, p.x, p.y);
          came = u32(k.m + 64);
          break;
        }
        refused |= 1u << offsetOf(k);
      }
      if (refused != 0u) { atomicOr(&wrefused, refused); }
      sideV[i] = vec4f(v, bitcast<f32>(select(came << 8u, LEFT_OPEN, came == 0u)));
    }
  }
  workgroupBarrier();
  if (l == 0u) {
    let r = atomicLoad(&wrefused);
    if (r != 0u) { atomicOr(&out[4], r); }
  }
  // what this output needed judged is judged now, for the next outputs of frame n
  if (g.x == 0u && g.y == 0u) {
    for (var k = 0u; k < 4u; k++) { atomicOr(&out[5u + k], atomicLoad(&out[k])); }
  }
}

const TOLD: u32 = 1u;
const BAD: u32 = 2u;
const GHOST: u32 = 4u;
const CLOSE: u32 = 8u;
const FITS: u32 = 16u;
const MISSING: u32 = 32u;

// The first half, a border pixel at a time: its image (the fill), every reading, and what the guard needs aside.
// flags: the bits above (MISSING marks a pixel the pass wrote), and in bits 8 to 15 the frame that filled it, m - n + 64 (0: none did)
@compute @workgroup_size(256)
fn borderA(@builtin(global_invocation_id) g: vec3u) {
  let p = border(g.x + g.y * 65535u * 256u);
  if (p.x < 0 || shows(plan.lead, p.x, p.y)) { return; }
  let i0 = u32(p.y) * W + u32(p.x);
  let filled = sideV[i0];
  var v = filled.rgb;
  var came = bitcast<u32>(filled.a) >> 8u;
  var bare = false;
  if ((bitcast<u32>(filled.a) & LEFT_OPEN) != 0u) {
    bare = measureEdge() && bareAt(p.x, p.y);
    // no frame filled it: the moved frame where a refused frame shows it (its edge repeated outward), else frame n's own
    came = 0u;
    v = texel(plan.layer, p.x, p.y);
    let refused = atomicLoad(&out[4]);
    for (var c = 0u; c < plan.candidates; c++) {
      if ((refused & (1u << offsetOf(plan.candidate[c]))) != 0u && shows(plan.candidate[c].mv, p.x, p.y)) {
        v = moved[i0].rgb;
        break;
      }
    }
  }
  if (came != 0u && (plan.lead.own >> 16u) != 0u) { reachOf(p.x, p.y, came); }
  v = clamp(v, vec3f(0.0), vec3f(1.0));
  var offOwn = INF;
  var offStands = INF;
  var offCarried = INF;
  var off = INF;
  var lo = v;
  var hi = v;
  // own readings first, then carried ones, each in the record's order: the first with the least miss gives the range
  for (var half = 0u; half < 2u; half++) {
    for (var j = 0u; j < plan.readings; j++) {
      let r = plan.reading[j];
      if ((half == 0u) != (r.kind == 0u)) { continue; }
      let m = missOf(r, v, p.x, p.y);
      if (r.kind == 0u) { offOwn = min(offOwn, m.miss); }
      if (r.kind == 1u) { offStands = min(offStands, m.miss); }
      if (r.kind == 2u) { offCarried = min(offCarried, m.miss); }
      if (r.kind != 1u && m.miss < off) {
        off = m.miss;
        lo = m.low;
        hi = m.high;
      }
    }
  }
  let bad = min(min(offOwn, offStands), offCarried) > 0.0;
  let ghost = offOwn > 0.0 && offStands == 0.0 && offCarried > 0.0;
  var flags = (came << 8u) | MISSING;
  if (bare) { flags |= BARE; }
  if (off == 0.0) { flags |= TOLD; }
  if (bad) { flags |= BAD; }
  if (ghost) { flags |= GHOST; }
  if (off <= plan.near) { flags |= CLOSE; }
  let i = u32(p.y) * W + u32(p.x);
  sideV[i] = vec4f(v, bitcast<f32>(flags));
  sideN[i] = vec4f(clamp(v, lo, hi), 0.0);
}

// The second half: a bad pixel within NEAR of a reading is brought to its range where that lies nearer than its frame's
// pixel to the mean of the explained pixels of its 3 x 3; every other border pixel is held (its frame's pixel where bad
// or a ghost, its image else). What is written goes into sideN.
@compute @workgroup_size(256)
fn borderB(@builtin(global_invocation_id) g: vec3u) {
  let p = border(g.x + g.y * 65535u * 256u);
  if (p.x < 0 || shows(plan.lead, p.x, p.y)) { return; }
  let i = u32(p.y) * W + u32(p.x);
  let own = sideV[i];
  let flags = bitcast<u32>(own.a);
  let v = own.rgb;
  let near = sideN[i].rgb;
  var held = v;
  if ((flags & (BAD | GHOST)) != 0u) { held = texel(plan.layer, p.x, p.y); }
  var written = held;
  var fits = 0u;
  if ((flags & BAD) != 0u && (flags & CLOSE) != 0u) {
    var s = vec3f(0.0);
    var c = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        let qx = p.x + dx;
        let qy = p.y + dy;
        if (qx < 0 || qx >= i32(W) || qy < 0 || qy >= i32(H)) { continue; }
        let q = u32(qy) * W + u32(qx);
        var image: vec3f;
        var told: f32;
        if (shows(plan.lead, qx, qy)) {
          image = clamp(moved[q].rgb, vec3f(0.0), vec3f(1.0));
          told = 1.0;
        } else {
          image = sideV[q].rgb;
          told = select(0.0, 1.0, (bitcast<u32>(sideV[q].a) & TOLD) != 0u);
        }
        s = s + image * told;
        c = c + told;
      }
    }
    if (c > 0.0) {
      let cc = div(c, 9.0);
      let around = vec3f(div(div(s.r, 9.0), cc), div(div(s.g, 9.0), cc), div(div(s.b, 9.0), cc));
      let a = abs(near - around);
      let b = abs(held - around);
      if (max(max(a.r, a.g), a.b) < max(max(b.r, b.g), b.b)) {
        written = near;
        fits = FITS;
      }
    }
  }
  sideN[i] = vec4f(written, bitcast<f32>(fits));
}

// ---- the last step

fn written(x: u32, y: u32) -> vec3f {
  let i = y * W + x;
  if (shows(plan.lead, i32(x), i32(y))) { return clamp(moved[i].rgb, vec3f(0.0), vec3f(1.0)); }
  return sideN[i].rgb;
}

fn code(w: f32, z: f32) -> u32 {
  return u32(round(prod(clamp(prod(w, colour.display, z), 0.0, 1.0), 255.0, z)));
}

fn codes4(w: vec3f) -> u32 {
  let z = colour.zero;
  return code(w.r, z) | (code(w.g, z) << 8u) | (code(w.b, z) << 16u) | (255u << 24u);
}

fn u16of(w: f32, z: f32) -> u32 { return u32(round(prod(clamp(w, 0.0, 1.0), 65535.0, z))); }

// the moved output's codes (R in the low byte)
@compute @workgroup_size(16, 16)
fn codes(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  atomicStore(&out[g.y * W + g.x], codes4(written(g.x, g.y)));
}

// a repeated frame's codes: its working values as they are (P)
@compute @workgroup_size(16, 16)
fn repeated(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  atomicStore(&out[g.y * W + g.x], codes4(src[g.y * W + g.x].rgb));
}

// for the tests: what is written as uint16, io.to_u16 (two words a pixel: R | G << 16, B); `repeat` reads P
override REPEAT: bool = false;
@compute @workgroup_size(16, 16)
fn u16s(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  let z = colour.zero;
  var w: vec3f;
  if (REPEAT) { w = src[g.y * W + g.x].rgb; } else { w = written(g.x, g.y); }
  atomicStore(&out[2u * (g.y * W + g.x)], u16of(w.r, z) | (u16of(w.g, z) << 16u));
  atomicStore(&out[2u * (g.y * W + g.x) + 1u], u16of(w.b, z));
}
