// The Fourier transform of the seeds (spec 6.2; out/agents/seeds1/fft_ref.py is its model in numpy): a complex
// transform of a line of N = 2^a 3^b 5^c points in place in workgroup memory, decimation in time, one stage a radix
// (every 2, then every 3, then every 5), float32. One line a workgroup of 64. Never padded: a window keeps its own
// length, whose heights are thresholded. A window of h x w real points: forward, every row (w points, imaginary part 0,
// bins 0 .. w/2 kept), then every one of the w/2 + 1 columns (h points); inverse, the columns, then every row with bins
// w/2 + 1 .. w - 1 the conjugates of bins w/2 - 1 .. 1, its real part times 1 / (h w).
//
// (pin1, step 3) Pinned: every f32 + - * is one named function of arithmetic.wgsl (pmul, padd), each rounded alone
// behind the barrier, so no compiler can fuse a product into a sum or regroup a sum; the root is pinSqrt and the
// quotients divCR and divOdd (correctly rounded, no card division or root). The zero they take is `batch.zero`, a field
// of the uniform every entry point here already binds (binding 0), written by the host as the bits 0x00000000
// (src/seeds/transform.ts, src/analyse/cuts-gpu.ts): no new binding, no new buffer. drag.wgsl, compiled with this file,
// calls cmul and binds the same uniform.

override N: u32 = 960u;
const LANES: u32 = 64u;

struct Batch { h: u32, w: u32, bins: u32, mapW: u32, inverse: u32, zero: f32, scale: f32, tiny: f32 }
// a window of the batch: where it lies in its map (an offset in floats, its first row and column), its mean, and the
// spectrum slots it reads (a, b) and writes (out)
struct Item { map: u32, r0: u32, c0: u32, mean: u32, a: u32, b: u32, out: u32, p0: u32 }

@group(0) @binding(0) var<uniform> batch: Batch;
@group(0) @binding(1) var<storage, read> items: array<Item>;
@group(0) @binding(2) var<storage, read> perm: array<u32>;      // N
@group(0) @binding(3) var<storage, read> tw: array<vec2f>;      // N: cos(2 pi k / N), -sin(2 pi k / N)
@group(0) @binding(4) var<storage, read> maps: array<f32>;      // rowsForward: the maps the windows lie in
@group(0) @binding(5) var<storage, read> means: array<f32>;     // rowsForward
@group(0) @binding(6) var<storage, read> hannH: array<f32>;     // rowsForward: h
@group(0) @binding(7) var<storage, read> hannW: array<f32>;     // rowsForward: w
@group(0) @binding(8) var<storage, read_write> spec: array<vec2f>;  // slot s, row y, bin x at (s h + y) bins + x
@group(0) @binding(9) var<storage, read> specA: array<vec2f>;   // crossCols
@group(0) @binding(10) var<storage, read> specB: array<vec2f>;  // crossCols
@group(0) @binding(11) var<storage, read_write> surface: array<f32>;  // rowsInverse: slot s at s h w

var<workgroup> line: array<vec2f, N>;

// a b: each product rounded alone, then the difference and the sum (the same rounded operations as prod - prod and
// prod + prod; only an exact zero product differs, -0 here where fma(a, b, +0) gave +0)
fn cmul(a: vec2f, b: vec2f, z: f32) -> vec2f {
  return vec2f(padd(pmul(a.x, b.x, z), -pmul(a.y, b.y, z), z), padd(pmul(a.x, b.y, z), pmul(a.y, b.x, z), z));
}

fn twiddle(k: u32) -> vec2f {
  let t = tw[k];
  return select(t, vec2f(t.x, -t.y), batch.inverse == 1u);
}

// Each lane's sum rounded alone. Metal reassociates a sequence of ordinary additions when a butterfly is unrolled.
fn complexSum(a: vec2f, b: vec2f, z: f32) -> vec2f {
  return vec2f(padd(a.x, b.x, z), padd(a.y, b.y, z));
}

fn sumThree(a: vec2f, b: vec2f, c: vec2f, z: f32) -> vec2f {
  return complexSum(complexSum(a, b, z), c, z);
}

fn sumFive(a: vec2f, b: vec2f, c: vec2f, d: vec2f, e: vec2f, z: f32) -> vec2f {
  return complexSum(complexSum(sumThree(a, b, c, z), d, z), e, z);
}

// Each stage uses a fixed radix so its inputs stay in registers. At a butterfly of width p,
// rest is N / (p * m) and g = group * m + j. Its first input is group * p * m + j.
fn transform(li: u32) {
  let z = batch.zero;
  let w0 = twiddle(0u);
  var rest = N;
  var m = 1u;
  while (rest > 1u && rest % 2u == 0u) {
    rest /= 2u;
    let w1 = twiddle(N / 2u);
    for (var g = li; g < N / 2u; g += LANES) {
      let j = g & (m - 1u);
      let at = 2u * g - j;
      let a = cmul(line[at], w0, z);
      let b = cmul(line[at + m], twiddle(j * rest), z);
      line[at] = complexSum(a, cmul(b, w0, z), z);
      line[at + m] = complexSum(a, cmul(b, w1, z), z);
    }
    workgroupBarrier();
    m *= 2u;
  }
  while (rest > 1u && rest % 3u == 0u) {
    rest /= 3u;
    let w1 = twiddle(N / 3u);
    let w2 = twiddle(2u * (N / 3u));
    for (var g = li; g < N / 3u; g += LANES) {
      let j = g % m;
      let at = 3u * g - 2u * j;
      let a = cmul(line[at], w0, z);
      let b = cmul(line[at + m], twiddle(j * rest), z);
      let c = cmul(line[at + 2u * m], twiddle(2u * j * rest), z);
      line[at] = sumThree(a, cmul(b, w0, z), cmul(c, w0, z), z);
      line[at + m] = sumThree(a, cmul(b, w1, z), cmul(c, w2, z), z);
      line[at + 2u * m] = sumThree(a, cmul(b, w2, z), cmul(c, w1, z), z);
    }
    workgroupBarrier();
    m *= 3u;
  }
  while (rest > 1u) {
    rest /= 5u;
    let w1 = twiddle(N / 5u);
    let w2 = twiddle(2u * (N / 5u));
    let w3 = twiddle(3u * (N / 5u));
    let w4 = twiddle(4u * (N / 5u));
    for (var g = li; g < N / 5u; g += LANES) {
      let j = g % m;
      let at = 5u * g - 4u * j;
      let a = cmul(line[at], w0, z);
      let b = cmul(line[at + m], twiddle(j * rest), z);
      let c = cmul(line[at + 2u * m], twiddle(2u * j * rest), z);
      let d = cmul(line[at + 3u * m], twiddle(3u * j * rest), z);
      let e = cmul(line[at + 4u * m], twiddle(4u * j * rest), z);
      line[at] = sumFive(a, cmul(b, w0, z), cmul(c, w0, z), cmul(d, w0, z), cmul(e, w0, z), z);
      line[at + m] = sumFive(a, cmul(b, w1, z), cmul(c, w2, z), cmul(d, w3, z), cmul(e, w4, z), z);
      line[at + 2u * m] = sumFive(a, cmul(b, w2, z), cmul(c, w4, z), cmul(d, w1, z), cmul(e, w3, z), z);
      line[at + 3u * m] = sumFive(a, cmul(b, w3, z), cmul(c, w1, z), cmul(d, w4, z), cmul(e, w2, z), z);
      line[at + 4u * m] = sumFive(a, cmul(b, w4, z), cmul(c, w3, z), cmul(d, w2, z), cmul(e, w1, z), z);
    }
    workgroupBarrier();
    m *= 5u;
  }
}

// a row of a window, windowed: (a - mean) * (hann_h[y] * hann_w[x]), each product rounded; bins 0 .. w/2 kept
@compute @workgroup_size(64)
fn rowsForward(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = wg.x;
  let it = items[wg.y];
  let z = batch.zero;
  let mean = means[it.mean];
  let hy = hannH[y];
  let row = it.map + (it.r0 + y) * batch.mapW + it.c0;
  for (var i = li; i < N; i += LANES) {
    let x = perm[i];
    line[i] = vec2f(pmul(padd(maps[row + x], -mean, z), pmul(hy, hannW[x], z), z), 0.0);
  }
  workgroupBarrier();
  transform(li);
  for (var i = li; i < batch.bins; i += LANES) { spec[(it.out * batch.h + y) * batch.bins + i] = line[i]; }
}

// a column of a spectrum, in place: forward, or inverse with conjugate twiddles and no scale
@compute @workgroup_size(64)
fn cols(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let x = wg.x;
  let it = items[wg.y];
  for (var i = li; i < N; i += LANES) { line[i] = spec[(it.out * batch.h + perm[i]) * batch.bins + x]; }
  workgroupBarrier();
  transform(li);
  for (var i = li; i < N; i += LANES) { spec[(it.out * batch.h + i) * batch.bins + x] = line[i]; }
}

// the inverse's columns, loaded as the normalized cross power of two spectra: c = fb conj(fa), then c / (|c| + 1e-12)
// as torch divides a complex by a real (times the float reciprocal). (pin1, step 3) |c| is pinSqrt of the sum of the
// squares, correctly rounded (the card's sqrt is not so on every card); 1 / mag is divCR
@compute @workgroup_size(64)
fn crossCols(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let x = wg.x;
  let it = items[wg.y];
  let z = batch.zero;
  for (var i = li; i < N; i += LANES) {
    let y = perm[i];
    let fa = specA[(it.a * batch.h + y) * batch.bins + x];
    let fb = specB[(it.b * batch.h + y) * batch.bins + x];
    let c = cmul(fb, vec2f(fa.x, -fa.y), z);
    let mag = padd(pinSqrt(padd(pmul(c.x, c.x, z), pmul(c.y, c.y, z), z), z), batch.tiny, z);
    let inv = divCR(1.0, mag, z);
    line[i] = vec2f(pmul(c.x, inv, z), pmul(c.y, inv, z));
  }
  workgroupBarrier();
  transform(li);
  for (var i = li; i < N; i += LANES) { spec[(it.out * batch.h + i) * batch.bins + x] = line[i]; }
}

// the inverse's rows: bins w/2 + 1 .. w - 1 the conjugates of bins w/2 - 1 .. 1, the real part times 1 / (h w)
@compute @workgroup_size(64)
fn rowsInverse(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = wg.x;
  let it = items[wg.y];
  let z = batch.zero;
  let base = (it.out * batch.h + y) * batch.bins;
  for (var i = li; i < N; i += LANES) {
    let k = perm[i];
    let v = select(spec[base + N - k], spec[base + k], k < batch.bins);
    line[i] = select(vec2f(v.x, -v.y), v, k < batch.bins);
  }
  workgroupBarrier();
  transform(li);
  for (var i = li; i < N; i += LANES) { surface[(it.out * batch.h + y) * N + i] = pmul(line[i].x, batch.scale, z); }
}

// the mean of every window of the batch: each row added in order, then the rows in order, one division by h w.
// (pin1, step 3) The division is divOdd, the correctly rounded quotient by a whole count in integers: the count stays a
// u32 (no conversion to f32) and no f32 operation is made. Every window's h w has the odd part 2025 (135 x 240 = 2^4
// 2025, 135 x 960 and 270 x 480 = 2^6 2025, 540 x 960 = 2^8 2025), inside divOdd's proof. divCR(s, f32(h w)) gives the
// same bits (both are the correctly rounded quotient; tests/kernels.gpu.test.ts shows it on the card)
var<workgroup> rowSums: array<f32, 540>;

@compute @workgroup_size(256)
fn windowMeans(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let it = items[wg.x];
  let z = batch.zero;
  for (var y = li; y < batch.h; y += 256u) {
    let row = it.map + (it.r0 + y) * batch.mapW + it.c0;
    var s = 0.0;
    for (var x = 0u; x < batch.w; x++) { s = padd(s, maps[row + x], z); }
    rowSums[y] = s;
  }
  workgroupBarrier();
  if (li == 0u) {
    var s = 0.0;
    for (var y = 0u; y < batch.h; y++) { s = padd(s, rowSums[y], z); }
    surface[it.mean] = divOdd(s, batch.h * batch.w);
  }
}
