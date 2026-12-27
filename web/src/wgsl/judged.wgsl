// What lies between the measurements of one judged step (src/link/tracks.ts `judged`): the motion refined at half the size
// starts the one at the full size, and that one is the votes' matrix. The host works both out again from the states it
// reads and takes no answer to a question that was not its own, word for word. So the doubles here are the host's: its
// additions are made in integers, rounded to 53 bits with ties to even, and a zero has the sign it has there. A number
// too small for float32 becomes 0, which the host then finds not to be its own.

struct Judged {
  expected: array<vec4f, 2>,   // the corners' shifts the motion is expected to make, x and y by turns
  mats: u32,                   // the votes' first matrix: its base, then the motion, twice
}
@group(0) @binding(0) var<uniform> ask: Judged;
@group(0) @binding(3) var<storage, read_write> mats: array<f32>;    // 18 a matrix: 9 hi then 9 lo, row major
@group(0) @binding(10) var<storage, read_write> jobs: array<f32>;   // measure.wgsl's jobs, whose first nine words are the matrix
@group(0) @binding(11) var<storage, read_write> state: array<f32>;  // and its states: 9 hi, 9 lo

// where the 1024 bytes of each begin: the half size, the full one, and the start that one was given
const HALF: u32 = 0u;
const FULL: u32 = 256u;
const START: u32 = 512u;

// a double: its low and its high word
fn wide(x: f32) -> vec2u {
  let b = bitcast<u32>(x);
  if ((b & 0x7f800000u) == 0u) { return vec2u(0u, b & 0x80000000u); }
  return vec2u(b << 29u, (b & 0x80000000u) | (((b & 0x7fffffffu) >> 3u) + 0x38000000u));
}
fn narrow(x: vec2u) -> f32 {
  let size = x.y & 0x7fffffffu;
  if (size < 0x38100000u) { return bitcast<f32>(x.y & 0x80000000u); }
  let b = ((size - 0x38000000u) << 3u) | (x.x >> 29u);
  let rest = x.x & 0x1fffffffu;
  let up = rest > 0x10000000u || (rest == 0x10000000u && (b & 1u) == 1u);
  return bitcast<f32>((x.y & 0x80000000u) | (b + select(0u, 1u, up)));
}
fn minus(x: vec2u) -> vec2u { return vec2u(x.x, x.y ^ 0x80000000u); }
fn times0(x: vec2u) -> vec2u { return vec2u(0u, x.y & 0x80000000u); }
// x times 2^e
fn scaled(x: vec2u, e: i32) -> vec2u {
  return select(vec2u(x.x, x.y + (bitcast<u32>(e) << 20u)), x, (x.y & 0x7ff00000u) == 0u);
}
// 64 bits to the right by n, whatever falls out kept as the lowest bit
fn right(x: vec2u, n: u32) -> vec2u {
  if (n == 0u) { return x; }
  if (n > 63u) { return vec2u(1u, 0u); }
  var y = vec2u(x.y, 0u);
  var lost = x.x;
  if (n < 32u) {
    y = vec2u((x.x >> n) | (x.y << (32u - n)), x.y >> n);
    lost = x.x << (32u - n);
  } else if (n > 32u) {
    y.x = x.y >> (n - 32u);
    lost |= x.y << (64u - n);
  }
  return vec2u(y.x | select(0u, 1u, lost != 0u), y.y);
}
fn plus(p: vec2u, q: vec2u) -> vec2u {
  // the larger first
  let ps = p.y & 0x7fffffffu;
  let qs = q.y & 0x7fffffffu;
  let swap = qs > ps || (qs == ps && q.x > p.x);
  let a = select(p, q, swap);
  let b = select(q, p, swap);
  let eb = (b.y >> 20u) & 0x7ffu;
  var e = (a.y >> 20u) & 0x7ffu;
  if (eb == 0u) { return select(a, vec2u(0u, a.y & b.y), e == 0u); }
  // 53 bits each from bit 62 down, with ten below for the rounding
  let am = vec2u(a.x << 10u, (((a.y & 0xfffffu) | 0x100000u) << 10u) | (a.x >> 22u));
  let bm = right(vec2u(b.x << 10u, (((b.y & 0xfffffu) | 0x100000u) << 10u) | (b.x >> 22u)), e - eb);
  var m: vec2u;
  if (((a.y ^ b.y) >> 31u) == 0u) {
    m.x = am.x + bm.x;
    m.y = am.y + bm.y + select(0u, 1u, m.x < am.x);
  } else {
    m.x = am.x - bm.x;
    m.y = am.y - bm.y - select(0u, 1u, am.x < bm.x);
  }
  if (all(m == vec2u(0u))) { return m; }
  let top = select(firstLeadingBit(m.x), 32u + firstLeadingBit(m.y), m.y != 0u);
  if (top == 63u) {
    m = right(m, 1u);
  } else if (top < 62u) {
    let n = 62u - top;
    if (n < 32u) { m = vec2u(m.x << n, (m.y << n) | (m.x >> (32u - n))); } else { m = vec2u(0u, m.x << (n - 32u)); }
  }
  e = e + top - 62u;
  let rest = m.x & 0x3ffu;
  m = vec2u((m.x >> 10u) | (m.y << 22u), m.y >> 10u);
  if (rest > 0x200u || (rest == 0x200u && (m.x & 1u) == 1u)) {
    m.x += 1u;
    if (m.x == 0u) { m.y += 1u; }
  }
  // the leading bit carries into the exponent
  return vec2u(m.x, (a.y & 0x80000000u) | (((e - 1u) << 20u) + m.y));
}

// one number of a state as the host reads it
fn stateAt(at: u32, k: u32) -> vec2u { return plus(wide(state[at + k]), wide(state[at + 9u + k])); }
fn words(x: vec2u) -> vec2f {
  let hi = narrow(x);
  return vec2f(hi, narrow(plus(x, minus(wide(hi)))));
}

fn sum(a: vec2u, b: vec2u, c: vec2u) -> vec2u { return plus(plus(a, b), c); }

// src/link/chains.ts `finer(m, 2)`: S m S^-1 with S = [[2, 0, 1 / 2], [0, 2, 1 / 2], [0, 0, 1]], and the host's test of
// it: where it puts no corner over 2 px from the expected place it starts the full size. Otherwise the expected motion
// does, which the host has put there.
@compute @workgroup_size(1)
fn enlarge() {
  var t: array<vec2u, 9>;
  for (var c = 0u; c < 3u; c++) {
    let x = stateAt(HALF, c);
    let y = stateAt(HALF, 3u + c);
    let z = stateAt(HALF, 6u + c);
    t[c] = sum(scaled(x, 1), times0(y), scaled(z, -1));
    t[3u + c] = sum(times0(x), scaled(y, 1), scaled(z, -1));
    t[6u + c] = sum(times0(x), times0(y), z);
  }
  var m: array<vec2f, 9>;
  for (var r = 0u; r < 9u; r += 3u) {
    let x = t[r];
    let y = t[r + 1u];
    let z = t[r + 2u];
    m[r] = words(sum(scaled(x, -1), times0(y), times0(z)));
    m[r + 1u] = words(sum(times0(x), scaled(y, -1), times0(z)));
    m[r + 2u] = words(sum(scaled(minus(x), -2), scaled(minus(y), -2), z));
  }
  var far = 0.0;
  for (var k = 0u; k < 8u; k++) {
    let u = select(0.0, 1919.0, (k & 2u) != 0u);
    let v = select(0.0, 1079.0, (k & 4u) != 0u);
    let r = 3u * (k & 1u);
    let place = m[r].x * u + m[r + 1u].x * v + m[r + 2u].x - select(u, v, (k & 1u) == 1u);
    far = max(far, abs(place - ask.expected[k >> 2u][k & 3u]));
  }
  if (far <= 2.0) {
    for (var i = 0u; i < 9u; i++) {
      jobs[FULL + i] = m[i].x;
      state[FULL + i] = m[i].x;
      state[FULL + 9u + i] = m[i].y;
    }
  }
  for (var i = 0u; i < 18u; i++) { state[START + i] = state[FULL + i]; }
}

@compute @workgroup_size(1)
fn found() {
  for (var i = 0u; i < 9u; i++) {
    let w = words(stateAt(FULL, i));
    for (var k = 1u; k < 4u; k += 2u) {
      mats[18u * (ask.mats + k) + i] = w.x;
      mats[18u * (ask.mats + k) + 9u + i] = w.y;
    }
  }
}
