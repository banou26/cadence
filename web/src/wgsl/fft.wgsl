// The Fourier transform of the seeds (spec 6.2; out/agents/seeds1/fft_ref.py is its model in numpy): a complex
// transform of a line of N = 2^a 3^b 5^c points in place in workgroup memory, decimation in time, one stage a radix
// (every 2, then every 3, then every 5), float32, every product rounded before it is added (prod) so that both GPUs give
// the same bits. One line a workgroup of 64. Never padded: a window keeps its own length, whose heights are thresholded.
// A window of h x w real points: forward, every row (w points, imaginary part 0, bins 0 .. w/2 kept), then every one of
// the w/2 + 1 columns (h points); inverse, the columns, then every row with bins w/2 + 1 .. w - 1 the conjugates of bins
// w/2 - 1 .. 1, its real part times 1 / (h w).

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

fn cmul(a: vec2f, b: vec2f, z: f32) -> vec2f {
  return vec2f(prod(a.x, b.x, z) - prod(a.y, b.y, z), prod(a.x, b.y, z) + prod(a.y, b.x, z));
}

fn twiddle(k: u32) -> vec2f {
  let t = tw[k];
  return select(t, vec2f(t.x, -t.y), batch.inverse == 1u);
}

// Keep a product's real and imaginary sums separate from the next addition. In particular,
// Metal can reassociate a sequence of ordinary additions when a butterfly is unrolled.
fn complexSum(a: vec2f, b: vec2f, z: f32) -> vec2f {
  return fma(vec2f(1.0 + z), a, b);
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
    line[i] = vec2f(prod(maps[row + x] - mean, prod(hy, hannW[x], z), z), 0.0);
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
// as torch divides a complex by a real (times the float reciprocal)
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
    let mag = sqrt(prod(c.x, c.x, z) + prod(c.y, c.y, z)) + batch.tiny;
    let inv = div(1.0, mag);
    line[i] = vec2f(prod(c.x, inv, z), prod(c.y, inv, z));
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
  for (var i = li; i < N; i += LANES) { surface[(it.out * batch.h + y) * N + i] = prod(line[i].x, batch.scale, z); }
}

// the mean of every window of the batch: each row added in order, then the rows in order, one division by h w
var<workgroup> rowSums: array<f32, 540>;

@compute @workgroup_size(256)
fn windowMeans(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let it = items[wg.x];
  for (var y = li; y < batch.h; y += 256u) {
    let row = it.map + (it.r0 + y) * batch.mapW + it.c0;
    var s = 0.0;
    for (var x = 0u; x < batch.w; x++) { s = s + maps[row + x]; }
    rowSums[y] = s;
  }
  workgroupBarrier();
  if (li == 0u) {
    var s = 0.0;
    for (var y = 0u; y < batch.h; y++) { s = s + rowSums[y]; }
    surface[it.mean] = div(s, f32(batch.h * batch.w));
  }
}
