// The Fourier transform of the seeds (spec 6.2; out/agents/seeds1/fft_ref.py is its model in numpy): a complex
// transform of a line of N = 2^a 3^b 5^c (c is 0 or 1) points in place in workgroup memory, decimation in time, one stage a radix
// (every 2, then every 3, then every 5), float32. Two neighbouring lines a workgroup, which share the places and the
// factors of their points. Never padded: a window keeps its own length, whose heights are thresholded. A window of
// h x w real points: forward, every row (w points, imaginary part 0, bins 0 .. w/2 kept), then every one of the
// w/2 + 1 columns (h points); inverse, the columns, then every row with bins w/2 + 1 .. w - 1 the conjugates of bins
// w/2 - 1 .. 1, its real part times 1 / (h w).
//
// (pin1, step 3) Pinned: every f32 + - * is one named function of arithmetic.wgsl (pmul, padd, pin4), each rounded alone
// behind the barrier, so no compiler can fuse a product into a sum or regroup a sum; the root is pinSqrt and the
// quotients divCR and divOdd (correctly rounded, no card division or root). The zero they take is `batch.zero`, a field
// of the uniform every entry point here already binds (binding 0), written by the host as the bits 0x00000000
// (src/seeds/transform.ts, src/analyse/cuts-gpu.ts): no new binding, no new buffer. drag.wgsl, compiled with this file,
// calls cmul and transform and binds the same uniform.

override N: u32 = 960u;
// The lines of a workgroup take 16 N bytes of the card's workgroup memory, which holds few groups of long lines at once:
// those get more lanes.
override LANES: u32 = 64u;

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
// Spectra hold two neighbouring bins of a row a vector, x and x + 1, for every pair x / 2 of the pairs() of slot s. A
// window's: pair after pair, its rows at (s pairs + x / 2) h + y, so that the columns are read and written end to end. A
// cross power's: row after row, at (s h + y) pairs + x / 2. The bin past w / 2 fills the last pair, and no surface has it.
@group(0) @binding(8) var<storage, read_write> spec: array<vec4f>;
@group(0) @binding(9) var<storage, read> specA: array<vec4f>;   // crossCols
@group(0) @binding(10) var<storage, read> specB: array<vec4f>;  // crossCols
@group(0) @binding(11) var<storage, read_write> surface: array<f32>;  // rowsInverse: slot s at s h w

// two lines side by side: a point of the first in xy, of the second in zw
var<workgroup> lines: array<vec4f, N>;

fn pairs() -> u32 { return (batch.bins + 1u) / 2u; }

// a b: each product rounded alone, then the difference and the sum (the same rounded operations as prod - prod and
// prod + prod; only an exact zero product differs, -0 here where fma(a, b, +0) gave +0)
fn cmul(a: vec2f, b: vec2f, z: f32) -> vec2f {
  return vec2f(padd(pmul(a.x, b.x, z), -pmul(a.y, b.y, z), z), padd(pmul(a.x, b.y, z), pmul(a.y, b.x, z), z));
}

// The products of both lines' points with the cosine and the sine of a factor: their sum is the points turned by it, their
// difference the points turned by its conjugate.
struct Products { p: vec4f, q: vec4f }
fn products(a: vec4f, b: vec2f, z: f32) -> Products {
  let q = pin4(a.yxwz * b.y, z);
  return Products(pin4(a * b.x, z), vec4f(-q.x, q.y, -q.z, q.w));
}
fn on(a: Products, z: f32) -> vec4f { return pin4(a.p + a.q, z); }
fn back(a: Products, z: f32) -> vec4f { return pin4(a.p - a.q, z); }
fn turn(a: vec4f, b: vec2f, z: f32) -> vec4f { return on(products(a, b, z), z); }

fn twiddle(k: u32, inverse: bool) -> vec2f {
  let t = tw[k];
  return select(t, vec2f(t.x, -t.y), inverse);
}

// Each lane's sum rounded alone. Metal reassociates a sequence of ordinary additions when a butterfly is unrolled.
fn sumTwo(a: vec4f, b: vec4f, z: f32) -> vec4f { return pin4(a + b, z); }

fn sumThree(a: vec4f, b: vec4f, c: vec4f, z: f32) -> vec4f { return sumTwo(sumTwo(a, b, z), c, z); }

fn sumFive(a: vec4f, b: vec4f, c: vec4f, d: vec4f, e: vec4f, z: f32) -> vec4f {
  return sumTwo(sumTwo(sumThree(a, b, c, z), d, z), e, z);
}

// A butterfly of 2: a + b, and a + b turned by half a circle, whose cosine is -1 and whose float32 sine, `half`, is not 0.
struct Halves { a: vec4f, b: vec4f }
fn halves(a: vec4f, b: vec4f, half: f32, z: f32) -> Halves {
  let q = pin4(b.yxwz * half, z);
  return Halves(sumTwo(a, b, z), sumTwo(a, sumTwo(-b, vec4f(-q.x, q.y, -q.z, q.w), z), z));
}

fn storeFour(at: u32, m: u32, u: Halves, v: Halves, k: u32, inverse: bool, z: f32) {
  let half = twiddle(N / 2u, inverse).y;
  var c = v.a;
  if (m > 1u) { c = turn(c, twiddle(k, inverse), z); }
  let x = halves(u.a, c, half, z);
  let y = halves(u.b, turn(v.b, twiddle(k + N / 4u, inverse), z), half, z);
  lines[at] = x.a;
  lines[at + m] = y.a;
  lines[at + 2u * m] = x.b;
  lines[at + 3u * m] = y.b;
}

// Each stage uses a fixed radix so its inputs stay in registers. At a butterfly of width p,
// rest is N / (p * m) and g = group * m + j. Its first input is group * p * m + j. A product by twiddle 0, exactly 1,
// is left out: every first input's, and the first stage's of 2. In float32 the factors of 2/3 and of 3/5 and 4/5 of a
// circle are the conjugates of those of 1/3, 2/5 and 1/5 (tests/baked.test.ts), so a butterfly shares their products.
fn radixTwoThree(li: u32, inverse: bool, start: u32) {
  let z = batch.zero;
  let half = twiddle(N / 2u, inverse).y;
  var rest = N / start;
  var m = start;
  // two stages of 2 between two barriers, while there are two
  while (rest % 4u == 0u) {
    rest /= 4u;
    for (var g = li; g < N / 4u; g += LANES) {
      let j = g & (m - 1u);
      let at = 4u * g - 3u * j;
      var b = lines[at + m];
      var d = lines[at + 3u * m];
      if (m > 1u) {
        let w = twiddle(2u * j * rest, inverse);
        b = turn(b, w, z);
        d = turn(d, w, z);
      }
      let u = halves(lines[at], b, half, z);
      let v = halves(lines[at + 2u * m], d, half, z);
      storeFour(at, m, u, v, j * rest, inverse, z);
    }
    workgroupBarrier();
    m *= 4u;
  }
  if (rest % 2u == 0u) {
    rest /= 2u;
    for (var g = li; g < N / 2u; g += LANES) {
      let j = g & (m - 1u);
      let at = 2u * g - j;
      var b = lines[at + m];
      if (m > 1u) { b = turn(b, twiddle(j * rest, inverse), z); }
      let x = halves(lines[at], b, half, z);
      lines[at] = x.a;
      lines[at + m] = x.b;
    }
    workgroupBarrier();
    m *= 2u;
  }
  while (rest > 1u && rest % 3u == 0u) {
    rest /= 3u;
    let w1 = twiddle(N / 3u, inverse);
    for (var g = li; g < N / 3u; g += LANES) {
      let j = g % m;
      let at = 3u * g - 2u * j;
      let a = lines[at];
      let b = turn(lines[at + m], twiddle(j * rest, inverse), z);
      let c = turn(lines[at + 2u * m], twiddle(2u * j * rest, inverse), z);
      let b1 = products(b, w1, z);
      let c1 = products(c, w1, z);
      lines[at] = sumThree(a, b, c, z);
      lines[at + m] = sumThree(a, on(b1, z), back(c1, z), z);
      lines[at + 2u * m] = sumThree(a, back(b1, z), on(c1, z), z);
    }
    workgroupBarrier();
    m *= 3u;
  }
}

// All lengths except the 256-point drag transform finish with exactly one stage of five.
struct Five { a: vec4f, b: vec4f, c: vec4f, d: vec4f, e: vec4f }
fn finishFive(j: u32, inverse: bool, lowBins: bool) -> Five {
  let stride = N / 5u;
  let z = batch.zero;
  let w1 = twiddle(stride, inverse);
  let w2 = twiddle(2u * stride, inverse);
  let a = lines[j];
  let b = turn(lines[j + stride], twiddle(j, inverse), z);
  let c = turn(lines[j + 2u * stride], twiddle(2u * j, inverse), z);
  let d = turn(lines[j + 3u * stride], twiddle(3u * j, inverse), z);
  let e = turn(lines[j + 4u * stride], twiddle(4u * j, inverse), z);
  let b1 = products(b, w1, z);
  let b2 = products(b, w2, z);
  let c1 = products(c, w1, z);
  let c2 = products(c, w2, z);
  let d1 = products(d, w1, z);
  let d2 = products(d, w2, z);
  let e1 = products(e, w1, z);
  let e2 = products(e, w2, z);
  var f: Five;
  f.a = sumFive(a, b, c, d, e, z);
  f.b = sumFive(a, on(b1, z), on(c2, z), back(d2, z), back(e1, z), z);
  f.c = sumFive(a, on(b2, z), back(c1, z), on(d1, z), back(e2, z), z);
  if (!lowBins) {
    f.d = sumFive(a, back(b2, z), on(c1, z), back(d1, z), on(e2, z), z);
    f.e = sumFive(a, back(b1, z), back(c2, z), on(d2, z), on(e1, z), z);
  }
  return f;
}

fn transform(li: u32, inverse: bool) {
  radixTwoThree(li, inverse, 1u);
  if (N % 5u == 0u) {
    let stride = N / 5u;
    for (var g = li; g < stride; g += LANES) {
      let f = finishFive(g, inverse, false);
      lines[g] = f.a;
      lines[g + stride] = f.b;
      lines[g + 2u * stride] = f.c;
      lines[g + 3u * stride] = f.d;
      lines[g + 4u * stride] = f.e;
    }
    workgroupBarrier();
  }
}

// Each lane produces isolated bins of the final butterfly. Write one complex number per lane
// into the paired layout, so neighbours can fill their own halves without another barrier.
@group(0) @binding(8) var<storage, read_write> binsOut: array<vec2f>;
fn storeBin(first: u32, next: u32, i: u32, v: vec4f) {
  let at = 2u * (first + (i / 2u) * batch.h) + (i % 2u);
  binsOut[at] = v.xy;
  if (next != 0u) { binsOut[at + 2u] = v.zw; }
}

// Every row length starts with two stages of two. Its permutation groups x, x + N/2,
// x + N/4, x + 3N/4. Combine each group on the read before sharing it with other lanes.
// Keep the imaginary zeros in the uniform. Folding a literal zero into the first
// butterfly changes the sign of exact zero bins on constant rows on both Metal and Vulkan.
fn windowedAt(row: u32, next: u32, x: u32, hy: vec2f, mean: f32, z: f32) -> vec4f {
  let hw = hannW[x];
  return vec4f(pmul(padd(maps[row + x], -mean, z), pmul(hy.x, hw, z), z), z,
    pmul(padd(maps[row + next * batch.mapW + x], -mean, z), pmul(hy.y, hw, z), z), z);
}

// Two rows of a window, windowed: (a - mean) * (hann_h[y] * hann_w[x]), each product rounded; bins 0 .. w/2 kept. The
// last row of an odd height goes beside itself.
@compute @workgroup_size(LANES)
fn rowsForward(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = 2u * wg.x;
  let next = min(y + 1u, batch.h - 1u) - y;
  let it = items[wg.y];
  let z = batch.zero;
  let mean = means[it.mean];
  let hy = vec2f(hannH[y], hannH[y + next]);
  let row = it.map + (it.r0 + y) * batch.mapW + it.c0;
  for (var g = li; g < N / 4u; g += LANES) {
    let x = perm[4u * g];
    let a = windowedAt(row, next, x, hy, mean, z);
    let b = windowedAt(row, next, x + N / 2u, hy, mean, z);
    let c = windowedAt(row, next, x + N / 4u, hy, mean, z);
    let d = windowedAt(row, next, x + 3u * (N / 4u), hy, mean, z);
    let half = twiddle(N / 2u, false).y;
    storeFour(4u * g, 1u, halves(a, b, half, z), halves(c, d, half, z), 0u, false, z);
  }
  workgroupBarrier();
  radixTwoThree(li, false, 4u);
  let first = it.out * pairs() * batch.h + y;
  let stride = N / 5u;
  for (var g = li; g < stride; g += LANES) {
    let f = finishFive(g, false, true);
    storeBin(first, next, g, f.a);
    storeBin(first, next, g + stride, f.b);
    if (g + 2u * stride < 2u * pairs()) { storeBin(first, next, g + 2u * stride, f.c); }
  }
}

// Two columns of a spectrum, in place: forward, or inverse with conjugate twiddles and no scale.
@compute @workgroup_size(LANES)
fn cols(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let first = (items[wg.y].out * pairs() + wg.x) * batch.h;
  for (var i = li; i < N; i += LANES) { lines[i] = spec[first + perm[i]]; }
  workgroupBarrier();
  transform(li, batch.inverse == 1u);
  for (var i = li; i < N; i += LANES) { spec[first + i] = lines[i]; }
}

// the normalized cross power of a point of two spectra: c = fb conj(fa), then c / (|c| + 1e-12) as torch divides a
// complex by a real (times the float reciprocal). (pin1, step 3) |c| is pinSqrt of the sum of the squares, correctly
// rounded (the card's sqrt is not so on every card); 1 / mag is divCR
fn cross(fa: vec2f, fb: vec2f, z: f32) -> vec2f {
  let c = cmul(fb, vec2f(fa.x, -fa.y), z);
  let mag = padd(pinSqrt(padd(pmul(c.x, c.x, z), pmul(c.y, c.y, z), z), z), batch.tiny, z);
  let inv = divCR(1.0, mag, z);
  return vec2f(pmul(c.x, inv, z), pmul(c.y, inv, z));
}

// the inverse's columns, loaded as the cross power of two spectra
@compute @workgroup_size(LANES)
fn crossCols(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let it = items[wg.y];
  let z = batch.zero;
  let firstA = (it.a * pairs() + wg.x) * batch.h;
  let firstB = (it.b * pairs() + wg.x) * batch.h;
  for (var i = li; i < N; i += LANES) {
    let a = specA[firstA + perm[i]];
    let b = specB[firstB + perm[i]];
    lines[i] = vec4f(cross(a.xy, b.xy, z), cross(a.zw, b.zw, z));
  }
  workgroupBarrier();
  transform(li, batch.inverse == 1u);
  for (var i = li; i < N; i += LANES) { spec[(it.out * batch.h + i) * pairs() + wg.x] = lines[i]; }
}

// The scale search reads the second spectrum only here. Keep each lane's five
// cross products (270 rows, 64 lanes) until all lanes have read the forward result.
@compute @workgroup_size(LANES)
fn scaleColumns(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let it = items[wg.y];
  let z = batch.zero;
  let firstA = (it.a * pairs() + wg.x) * batch.h;
  let firstB = (it.b * pairs() + wg.x) * batch.h;
  for (var i = li; i < N; i += LANES) { lines[i] = specB[firstB + perm[i]]; }
  workgroupBarrier();
  transform(li, false);
  var bins: array<vec4f, 5>;
  for (var k = 0u; k < 5u; k++) {
    let i = li + k * LANES;
    if (i < N) {
      let y = perm[i];
      let a = specA[firstA + y];
      let b = lines[y];
      bins[k] = vec4f(cross(a.xy, b.xy, z), cross(a.zw, b.zw, z));
    }
  }
  workgroupBarrier();
  for (var k = 0u; k < 5u; k++) {
    let i = li + k * LANES;
    if (i < N) { lines[i] = bins[k]; }
  }
  workgroupBarrier();
  transform(li, true);
  for (var i = li; i < N; i += LANES) { spec[(it.out * batch.h + i) * pairs() + wg.x] = lines[i]; }
}

fn storeReal(at: u32, next: u32, v: vec4f) {
  surface[at] = pmul(v.x, batch.scale, batch.zero);
  if (next != 0u) { surface[at + N] = pmul(v.z, batch.scale, batch.zero); }
}

fn mirroredAt(row: u32, next: u32, k: u32) -> vec4f {
  let mirrored = k >= batch.bins;
  let x = select(k, N - k, mirrored);
  let a = spec[row + x / 2u];
  let b = spec[row + next * pairs() + x / 2u];
  let v = select(vec4f(a.xy, b.xy), vec4f(a.zw, b.zw), x % 2u == 1u);
  return select(v, vec4f(v.x, -v.y, v.z, -v.w), mirrored);
}

fn inversePair(row: u32, next: u32, li: u32) {
  let z = batch.zero;
  for (var g = li; g < N / 4u; g += LANES) {
    let x = perm[4u * g];
    let a = mirroredAt(row, next, x);
    let b = mirroredAt(row, next, x + N / 2u);
    let c = mirroredAt(row, next, x + N / 4u);
    let d = mirroredAt(row, next, x + 3u * (N / 4u));
    let half = twiddle(N / 2u, true).y;
    storeFour(4u * g, 1u, halves(a, b, half, z), halves(c, d, half, z), 0u, true, z);
  }
  workgroupBarrier();
  radixTwoThree(li, true, 4u);
}

// the inverse's rows: bins w/2 + 1 .. w - 1 the conjugates of bins w/2 - 1 .. 1, the real part times 1 / (h w)
@compute @workgroup_size(LANES)
fn rowsInverse(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = 2u * wg.x;
  let next = min(y + 1u, batch.h - 1u) - y;
  let it = items[wg.y];
  let row = (it.out * batch.h + y) * pairs();
  inversePair(row, next, li);
  let out = (it.out * batch.h + y) * N;
  let stride = N / 5u;
  for (var g = li; g < stride; g += LANES) {
    let f = finishFive(g, true, false);
    storeReal(out + g, next, f.a);
    storeReal(out + g + stride, next, f.b);
    storeReal(out + g + 2u * stride, next, f.c);
    storeReal(out + g + 3u * stride, next, f.d);
    storeReal(out + g + 4u * stride, next, f.e);
  }
}

// the mean of every window of the batch: each row added in order, then the rows in order, one division by h w.
// (pin1, step 3) The division is divOdd, the correctly rounded quotient by a whole count in integers: the count stays a
// u32 (no conversion to f32) and no f32 operation is made. Every window's h w has the odd part 2025 (135 x 240 = 2^4
// 2025, 135 x 960 and 270 x 480 = 2^6 2025, 540 x 960 = 2^8 2025), inside divOdd's proof. divCR(s, f32(h w)) gives the
// same bits (both are the correctly rounded quotient; tests/kernels.gpu.test.ts shows it on the card)
// Sixteen neighbours are loaded together, then added one by one. With one load a step the rows of all the windows moved
// on side by side, and each pushed the others' neighbours out of the Radeon 890M's cache: 4.3 ms for 41 windows, not 0.6.
var<workgroup> rowSums: array<f32, 540>;

fn four(i: u32) -> vec4f { return vec4f(maps[i], maps[i + 1u], maps[i + 2u], maps[i + 3u]); }

@compute @workgroup_size(256)
fn windowMeans(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let it = items[wg.x];
  let z = batch.zero;
  for (var y = li; y < batch.h; y += 256u) {
    let row = it.map + (it.r0 + y) * batch.mapW + it.c0;
    var s = z;
    for (var x = 0u; x < batch.w; x += 16u) {
      let a = four(row + x);
      let b = four(row + x + 4u);
      let c = four(row + x + 8u);
      let d = four(row + x + 12u);
      s = padd(padd(padd(padd(s, a.x, z), a.y, z), a.z, z), a.w, z);
      s = padd(padd(padd(padd(s, b.x, z), b.y, z), b.z, z), b.w, z);
      s = padd(padd(padd(padd(s, c.x, z), c.y, z), c.z, z), c.w, z);
      s = padd(padd(padd(padd(s, d.x, z), d.y, z), d.z, z), d.w, z);
    }
    rowSums[y] = s;
  }
  workgroupBarrier();
  if (li == 0u) {
    var s = z;
    // Fetch groups of rows while keeping the ordered scalar additions.
    var y = 0u;
    while (y + 8u <= batch.h) {
      let a = vec4f(rowSums[y], rowSums[y + 1u], rowSums[y + 2u], rowSums[y + 3u]);
      let b = vec4f(rowSums[y + 4u], rowSums[y + 5u], rowSums[y + 6u], rowSums[y + 7u]);
      s = padd(padd(padd(padd(s, a.x, z), a.y, z), a.z, z), a.w, z);
      s = padd(padd(padd(padd(s, b.x, z), b.y, z), b.z, z), b.w, z);
      y += 8u;
    }
    for (; y < batch.h; y++) { s = padd(s, rowSums[y], z); }
    surface[it.mean] = divOdd(s, batch.h * batch.w);
  }
}

// The scale search needs one peak per 480 by 270 surface. Keep a height
// and flat index per row pair, then redo just the rows touching the peak.
@group(0) @binding(11) var<storage, read_write> rowPeaks: array<vec2u>;
@group(0) @binding(12) var<storage, read_write> zoomSlots: array<vec4f>;
var<workgroup> scaleMaxima: array<vec2u, 64>;

fn betterScale(a: vec2u, b: vec2u) -> vec2u {
  let x = bitcast<f32>(a.x);
  let y = bitcast<f32>(b.x);
  return select(a, b, y > x || (y == x && b.y < a.y));
}

fn scaleMaximum(li: u32, best: vec2u) {
  scaleMaxima[li] = best;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (li < s) { scaleMaxima[li] = betterScale(scaleMaxima[li], scaleMaxima[li + s]); }
    workgroupBarrier();
  }
}

fn realPair(v: vec4f) -> vec2f {
  return vec2f(pmul(v.x, batch.scale, batch.zero), pmul(v.z, batch.scale, batch.zero));
}

@compute @workgroup_size(64)
fn scaleRows(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = 2u * wg.x;
  inversePair((wg.y * batch.h + y) * pairs(), 1u, li);
  let stride = N / 5u;
  var best = vec2u(bitcast<u32>(-3.0e38f), 0xffffffffu);
  for (var g = li; g < stride; g += LANES) {
    let f = finishFive(g, true, false);
    let a = realPair(f.a);
    let b = realPair(f.b);
    let c = realPair(f.c);
    let d = realPair(f.d);
    let e = realPair(f.e);
    let hi = max(max(max(a, b), max(c, d)), e);
    let value = max(hi.x, hi.y);
    let top = hi.x >= hi.y;
    let mask = vec4f(value) == select(vec4f(a.y, b.y, c.y, d.y), vec4f(a.x, b.x, c.x, d.x), top);
    let offset = countTrailingZeros(16u | dot(vec4u(mask), vec4u(1u, 2u, 4u, 8u)));
    let index = (y + select(1u, 0u, top)) * N + g + offset * stride;
    best = betterScale(best, vec2u(bitcast<u32>(value), index));
  }
  scaleMaximum(li, best);
  if (li == 0u) { rowPeaks[wg.y * (batch.h / 2u) + wg.x] = scaleMaxima[0]; }
}

fn finalPair(x: u32) -> vec2f {
  let stride = N / 5u;
  let f = finishFive(x % stride, true, false);
  switch (x / stride) {
    case 0u: { return realPair(f.a); }
    case 1u: { return realPair(f.b); }
    case 2u: { return realPair(f.c); }
    case 3u: { return realPair(f.d); }
    default: { return realPair(f.e); }
  }
}

@compute @workgroup_size(64)
fn scalePeak(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let rows = batch.h / 2u;
  var best = rowPeaks[wg.x * rows + li];
  for (var part = li + LANES; part < rows; part += LANES) {
    best = betterScale(best, rowPeaks[wg.x * rows + part]);
  }
  scaleMaximum(li, best);
  let peak = scaleMaxima[0];
  let x = peak.y % N;
  let y = peak.y / N;
  let above = (y + batch.h - 1u) % batch.h;
  let below = (y + 1u) % batch.h;
  let row = wg.x * batch.h;
  // Pair the earlier row with the later, then undo that order at either wrap.
  inversePair((row + min(above, below)) * pairs(), max(above, below) - min(above, below), li);
  var vertical = vec2f(0.0);
  if (li == 0u) {
    let v = finalPair(x);
    vertical = select(v.yx, v, above < below);
  }
  workgroupBarrier();
  inversePair((row + y) * pairs(), 0u, li);
  if (li == 0u) {
    let lo = finalPair((x + N - 1u) % N).x;
    let hi = finalPair((x + 1u) % N).x;
    let centre = finalPair(x).x;
    let dx = peakAxis(x, lo, centre, hi, 480.0, 240.0, -1.0e-9, batch.zero);
    let dy = peakAxis(y, vertical.x, centre, vertical.y, 270.0, 135.0, -1.0e-9, batch.zero);
    let far = abs(dx) > 160.0 || abs(dy) > 90.0;
    zoomSlots[64u + wg.x] = vec4f(dx, dy, select(centre, -1.0, far), 0.0);
  }
}
