// (pin1, step 2) The words of exactOf (src/link/exact.ts, src/link/words.ts): the pinned functions of arithmetic.wgsl,
// compiled from that file as the kernels import it, on made-up cases whose words the host's exact model knows
// (src/link/pinned.ts). One case a thread: an op and five operands as bits, two words out. The ops from CONTROL on are
// negative controls, unpinned on purpose: what the card does with a plain product and sum, a difference that a
// compiler may fold, its own division, root and fma. They are reported, never held (the plan: "Negative controls are
// reported, never a stop rule"). The lint lists this file as not pinned (tests/wgsl/modules.ts), so it counts none of it.

struct WordsParams { count: u32, p0: u32, p1: u32, p2: u32, zero: f32, q0: f32, q1: f32, q2: f32 }

@group(0) @binding(0) var<uniform> wp: WordsParams;
@group(0) @binding(1) var<storage, read> wordCases: array<u32>;        // 8 a case: op, a, b, c, d, e, 0, 0
@group(0) @binding(2) var<storage, read_write> wordsOut: array<u32>;   // 2 a case

const CONTROL: u32 = 100u;

fn wordOf(x: f32) -> u32 { return bitcast<u32>(x); }

// (pin1, step 4) align.wgsl's cubic weights at x in [1, 2] and in [0, 1], as align.wgsl writes them
fn wordsCubicFar(x: f32, z: f32) -> f32 {
  return padd(pmul(padd(pmul(padd(pmul(-0.75, x, z), 3.75, z), x, z), -6.0, z), x, z), 3.0, z);
}
fn wordsCubicNear(x: f32, z: f32) -> f32 {
  return padd(pmul(pmul(padd(pmul(1.25, x, z), -2.25, z), x, z), x, z), 1.0, z);
}

@compute @workgroup_size(64)
fn pinnedWords(@builtin(global_invocation_id) g: vec3u) {
  let i = g.x;
  if (i >= wp.count) { return; }
  let op = wordCases[8u * i];
  let a = bitcast<f32>(wordCases[8u * i + 1u]);
  let b = bitcast<f32>(wordCases[8u * i + 2u]);
  let c = bitcast<f32>(wordCases[8u * i + 3u]);
  let d = bitcast<f32>(wordCases[8u * i + 4u]);
  let e = bitcast<f32>(wordCases[8u * i + 5u]);
  let z = wp.zero;
  var w = vec2u(0u);
  switch (op) {
    case 0u: { w.x = wordOf(pmul(a, b, z)); }
    case 1u: { w.x = wordOf(padd(a, b, z)); }
    case 2u: { w.x = wordOf(pin(a, z)); }
    case 3u: { let v = pin3(vec3f(a, b, c), z); w = vec2u(wordOf(v.x), wordOf(v.z)); }
    case 4u: { let v = pin4(vec4f(a, b, c, d), z); w = vec2u(wordOf(v.y), wordOf(v.w)); }
    case 5u: { let t = twoSumP(a, b, z); w = vec2u(wordOf(t.hi), wordOf(t.lo)); }
    case 6u: { let t = twoProdP(a, b, z); w = vec2u(wordOf(t.hi), wordOf(t.lo)); }
    case 7u: { w.x = wordOf(prcp(a, z)); }
    case 8u: { w.x = wordOf(divN(a, b, z)); }
    case 9u: { w.x = wordOf(divCR(a, b, z)); }
    case 10u: { w.x = wordOf(divOdd(a, wordCases[8u * i + 2u])); }
    case 11u: { w.x = wordOf(pinSqrt(a, z)); }
    case 12u: { w.x = wordOf(fmaExact(a, b, c, z)); }
    case 13u: { w.x = wordOf(samplePositionP(bitcast<i32>(wordCases[8u * i + 1u]), vec2f(b, c), d, e, z)); }
    // a product then a sum, each pinned: a card that fuses through the barrier gives a b + c rounded once
    case 14u: { w.x = wordOf(padd(pmul(a, b, z), c, z)); }
    // (a + b) - a, each pinned: a card that regroups through the barrier gives b
    case 15u: { w.x = wordOf(padd(padd(a, b, z), -a, z)); }
    // (pin1, step 3) a whole number made an f32 by bits; the pinned luma of two words of 16 bit channels
    case 16u: { w.x = wordOf(wholeP(wordCases[8u * i + 1u], z)); }
    case 17u: { w.x = wordOf(luma16P(wordCases[8u * i + 1u], wordCases[8u * i + 2u], vec3f(c, d, e), z)); }
    // (pin1, step 4) the combinations of align.wgsl and normal.wgsl: the cubic weights, 1 / sqrt, the loss weight, a sum
    // of products in pin4 and in pin3
    case 18u: { w = vec2u(wordOf(wordsCubicFar(a, z)), wordOf(wordsCubicNear(b, z))); }
    case 19u: { w.x = wordOf(divCR(1.0, pinSqrt(a, z), z)); }
    case 20u: { let g2 = padd(1.0, pmul(a, a, z), z); w = vec2u(wordOf(divCR(1.0, pmul(g2, g2, z), z)), wordOf(g2)); }
    case 21u: { let v = vec4f(a, b, c, d); let s = pin4(v + pin4(vec4f(e) * v, z), z); w = vec2u(wordOf(s.y), wordOf(s.w)); }
    case 22u: { let v = vec3f(a, b, c); let s = pin3(v + pin3(v * d, z), z); w = vec2u(wordOf(s.x), wordOf(s.z)); }
    // (pin1, step 5) the combinations of pairs.wgsl, identity.wgsl and interval.wgsl: the bilinear read, the energy, the
    // place under a similarity, a sum of squares, halfP
    case 23u: { let bw = biP(a, b, z); w = vec2u(wordOf(mix4P(bw, c, d, e, c, z)), wordOf(bw.se)); }
    case 24u: { let q = pmul(a, b, z); w = vec2u(wordOf(divCR(pmul(a, a, z), padd(1.0, pmul(q, q, z), z), z)), wordOf(q)); }
    case 25u: {
      let u = pmul(padd(wholeP(wordCases[8u * i + 1u], z), -959.5, z), bitcast<f32>(0x3a888889u), z);
      w = vec2u(wordOf(padd(pmul(960.0, padd(padd(pmul(b, u, z), pmul(c, e, z), z), d, z), z), 959.5, z)), wordOf(u));
    }
    case 26u: { let dd = padd(a, -b, z); w = vec2u(wordOf(padd(c, pmul(dd, dd, z), z)), wordOf(dd)); }
    case 27u: { w.x = halfP(a, z); }
    // (pin1, step 5b) the family `fused`: op 23 (mix4P's chain, above) and maps.wgsl's bilinear chain as maps.wgsl writes
    // it, the fourth corner minus the first: its value and the sum after the second fused step (fmaP, the switch)
    case 28u: {
      let fx = floor(a);
      let fy = floor(b);
      let west = padd(padd(fx, 1.0, z), -a, z);
      let east = padd(a, -fx, z);
      let north = padd(padd(fy, 1.0, z), -b, z);
      let south = padd(b, -fy, z);
      var acc = pmul(c, pmul(west, north, z), z);
      acc = fmaP(d, pmul(east, north, z), acc, z);
      let two = fmaP(e, pmul(west, south, z), acc, z);
      w = vec2u(wordOf(fmaP(-c, pmul(east, south, z), two, z)), wordOf(two));
    }
    // (pin1, step 5c) the family `barrier`: where a compiler may fold a pinned operation away, so that two barriers meet
    // (src/wgsl/arithmetic.wgsl's header); each as the kernels write it
    case 29u: { w.x = wordOf(padd(padd(0.0, pmul(a, a, z), z), pmul(b, b, z), z)); }
    case 30u: {
      let v = array<f32, 4>(a, b, c, d);
      var s = 0.0;
      for (var p = 0u; p < 16u; p++) { s = padd(s, pmul(v[p % 4u], v[p % 4u], z), z); }
      w.x = wordOf(s);
    }
    case 31u: { w.x = wordOf(padd(pmul(pmul(a, b, z), 1.0, z), c, z)); }
    case 32u: { w.x = wordOf(padd(padd(pmul(a, b, z), -0.0, z), c, z)); }
    case 33u: {
      let t = pmul(a, c, z);
      let s = pin4(vec4f(d, e, d, e) + pin4(vec4f(t, t, t, pmul(b, c, z)) * vec4f(a, b, 1.0, b), z), z);
      w = vec2u(wordOf(s.z), wordOf(s.x));
    }
    // Alignment updates, projection, weighting, the vote's vector means and the region carry.
    case 34u: {
      let t = dfAdd(dfMul(Two(a, b), Two(c, d), z), Two(e, z), z);
      w = vec2u(wordOf(t.hi), wordOf(t.lo));
    }
    case 35u: {
      let t = dfDiv(Two(a, b), Two(c, d), z);
      w = vec2u(wordOf(t.hi), wordOf(t.lo));
    }
    case 36u: {
      let q = dfQuotient(dfMulF(Two(a, b), 2.0, z), Two(c, z), d, z);
      let grid = dfAdd(q, Two(-1.0, z), z).hi;
      w = vec2u(wordOf(grid), wordOf(pmul(pmul(padd(grid, 1.0, z), 0.5, z), c, z)));
    }
    case 37u: {
      let r = padd(padd(a, b, z), -c, z);
      let q = pmul(r, d, z);
      let g2 = padd(1.0, pmul(q, q, z), z);
      w = vec2u(wordOf(r), wordOf(divCR(e, pmul(g2, g2, z), z)));
    }
    case 38u: {
      let v = vec4f(a, b, c, d);
      var s = v;
      for (var k = 0u; k < 8u; k++) { s = pin4(s + v.yzwx, z); }
      w = vec2u(wordOf(divOdd(s.x, 9u)), wordOf(divOdd(s.z, 9u)));
    }
    case 39u: {
      let west = padd(1.0, -a, z);
      let north = padd(1.0, -b, z);
      var v = pmul(c, pmul(north, west, z), z);
      v = fmaP(d, pmul(north, a, z), v, z);
      v = fmaP(e, pmul(b, west, z), v, z);
      let se = pmul(b, a, z);
      w = vec2u(wordOf(fmaP(c, se, v, z)), wordOf(se));
    }
    // the controls, unpinned
    case 100u: { w.x = wordOf(a * b + c); }
    case 101u: { w.x = wordOf((a + b) - a); }
    case 102u: { w.x = wordOf(a / b); }
    case 103u: { w.x = wordOf(sqrt(a)); }
    case 104u: { w.x = wordOf(fma(a, b, c)); }
    case 105u: { w.x = wordOf(prod(a, b, z) + c); }
    default: { w = vec2u(0xffffffffu); }
  }
  wordsOut[2u * i] = w.x;
  wordsOut[2u * i + 1u] = w.y;
}
