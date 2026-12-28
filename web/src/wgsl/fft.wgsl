// The Fourier transform of the seeds (spec 6.2; out/agents/seeds1/fft_ref.py is its model in numpy): a complex
// transform of a line of N = 2^a 3^b 5^c points in place in workgroup memory, decimation in time, one stage a radix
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
// The lines of a workgroup take 32 N bytes of the card's workgroup memory, which holds few groups of long lines at once:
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

// Each stage uses a fixed radix so its inputs stay in registers. At a butterfly of width p,
// rest is N / (p * m) and g = group * m + j. Its first input is group * p * m + j. A product by twiddle 0, exactly 1,
// is left out: every first input's, and the first stage's of 2. In float32 the factors of 2/3 and of 3/5 and 4/5 of a
// circle are the conjugates of those of 1/3, 2/5 and 1/5 (tests/baked.test.ts), so a butterfly shares their products.
fn transform(li: u32, inverse: bool) {
  let z = batch.zero;
  let half = twiddle(N / 2u, inverse).y;
  var rest = N;
  var m = 1u;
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
      var c = v.a;
      if (m > 1u) { c = turn(c, twiddle(j * rest, inverse), z); }
      let x = halves(u.a, c, half, z);
      let y = halves(u.b, turn(v.b, twiddle(j * rest + N / 4u, inverse), z), half, z);
      lines[at] = x.a;
      lines[at + m] = y.a;
      lines[at + 2u * m] = x.b;
      lines[at + 3u * m] = y.b;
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
  while (rest > 1u) {
    rest /= 5u;
    let w1 = twiddle(N / 5u, inverse);
    let w2 = twiddle(2u * (N / 5u), inverse);
    for (var g = li; g < N / 5u; g += LANES) {
      let j = g % m;
      let at = 5u * g - 4u * j;
      let a = lines[at];
      let b = turn(lines[at + m], twiddle(j * rest, inverse), z);
      let c = turn(lines[at + 2u * m], twiddle(2u * j * rest, inverse), z);
      let d = turn(lines[at + 3u * m], twiddle(3u * j * rest, inverse), z);
      let e = turn(lines[at + 4u * m], twiddle(4u * j * rest, inverse), z);
      let b1 = products(b, w1, z);
      let b2 = products(b, w2, z);
      let c1 = products(c, w1, z);
      let c2 = products(c, w2, z);
      let d1 = products(d, w1, z);
      let d2 = products(d, w2, z);
      let e1 = products(e, w1, z);
      let e2 = products(e, w2, z);
      lines[at] = sumFive(a, b, c, d, e, z);
      lines[at + m] = sumFive(a, on(b1, z), on(c2, z), back(d2, z), back(e1, z), z);
      lines[at + 2u * m] = sumFive(a, on(b2, z), back(c1, z), on(d1, z), back(e2, z), z);
      lines[at + 3u * m] = sumFive(a, back(b2, z), on(c1, z), back(d1, z), on(e2, z), z);
      lines[at + 4u * m] = sumFive(a, back(b1, z), back(c2, z), on(d2, z), on(e1, z), z);
    }
    workgroupBarrier();
    m *= 5u;
  }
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
  for (var i = li; i < N; i += LANES) {
    let x = perm[i];
    let hw = hannW[x];
    lines[i] = vec4f(pmul(padd(maps[row + x], -mean, z), pmul(hy.x, hw, z), z), 0.0,
      pmul(padd(maps[row + next * batch.mapW + x], -mean, z), pmul(hy.y, hw, z), z), 0.0);
  }
  workgroupBarrier();
  transform(li, batch.inverse == 1u);
  let first = it.out * pairs() * batch.h + y;
  for (var i = li; i < 2u * pairs(); i += LANES) {
    let at = first + (i / 2u) * batch.h;
    if (i % 2u == 0u) {
      spec[at] = vec4f(lines[i].xy, lines[i + 1u].xy);
    } else if (next == 1u) {
      spec[at + 1u] = vec4f(lines[i - 1u].zw, lines[i].zw);
    }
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

// the inverse's rows: bins w/2 + 1 .. w - 1 the conjugates of bins w/2 - 1 .. 1, the real part times 1 / (h w)
@compute @workgroup_size(LANES)
fn rowsInverse(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = 2u * wg.x;
  let next = min(y + 1u, batch.h - 1u) - y;
  let it = items[wg.y];
  let z = batch.zero;
  let row = (it.out * batch.h + y) * pairs();
  for (var i = li; i < N; i += LANES) {
    let k = perm[i];
    let mirrored = k >= batch.bins;
    let x = select(k, N - k, mirrored);
    let a = spec[row + x / 2u];
    let b = spec[row + next * pairs() + x / 2u];
    let v = select(vec4f(a.xy, b.xy), vec4f(a.zw, b.zw), x % 2u == 1u);
    lines[i] = select(v, vec4f(v.x, -v.y, v.z, -v.w), mirrored);
  }
  workgroupBarrier();
  transform(li, batch.inverse == 1u);
  let out = (it.out * batch.h + y) * N;
  for (var i = li; i < N; i += LANES) {
    surface[out + i] = pmul(lines[i].x, batch.scale, z);
    if (next == 1u) { surface[out + N + i] = pmul(lines[i].z, batch.scale, z); }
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
    for (var y = 0u; y < batch.h; y++) { s = padd(s, rowSums[y], z); }
    surface[it.mean] = divOdd(s, batch.h * batch.w);
  }
}
