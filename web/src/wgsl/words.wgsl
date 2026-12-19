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
