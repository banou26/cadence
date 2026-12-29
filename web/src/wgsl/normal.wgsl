// Normal equations in row order, followed by the right hand side at word 15.
// The two alignments use the same 128 lanes and the same order of additions.
// (pin1, step 4) Every product and sum rounded alone through the barrier (arithmetic.wgsl's pmul, padd and pin4; the
// zero `z` the caller's uniform `zero`). fma(a, b, z) with z the uniform +0 was a product rounded once: it is pmul
// (pin4 of the vector product), and each `+=` a sum rounded alone, in the same order.
// (pin1, step 5c) A lane that was a pinned value times the literal 1.0 is that value itself: the product folds, and its
// barrier met the pinned value's (arithmetic.wgsl's header). The same words: x times 1.0 is x.
const LANES = 128u;
const PER = 8u;
const BLOCK = LANES * PER;

alias NormalSums = array<vec4f, 5>;
// A block's terms, a point each: B's two differences, its weight (under 0: the job leaves the point out) and residual. Then
// the lanes' sums: 16 KB, WebGPU's least limit, hold one or the other. A lane sums eight points in a row, but reading them
// so, each lane of a SIMD group misses the cache on lines of its own: with the terms made first, neighbours together, the
// sums took 0.6 of the time on the small AMD chip and about as long as before on Apple (web/NOTES.md, 27 Dec 2026).
var<workgroup> cells: array<vec4f, BLOCK>;
const LEFT_OUT = vec4f(0.0, 0.0, -1.0, 0.0);

// In each 8 by 8 tile, both a row of neighbours and a column of terms eight apart
// use all eight residues. XOR changes only the column, so no two terms share a slot.
fn slotOf(k: u32) -> u32 { return k ^ ((k >> 3u) & 7u); }

// The Jacobian for a translation is (x, y, 1).
fn addTranslation(s: ptr<function, NormalSums>, x: f32, y: f32, w: f32, r: f32, z: f32) {
  let a = pmul(x, w, z);
  let b = pmul(y, w, z);
  (*s)[0] = pin4((*s)[0] + vec4f(pmul(a, x, z), pmul(a, y, z), a, pmul(b, y, z)), z);
  (*s)[1] = pin4((*s)[1] + vec4f(b, w, 0.0, 0.0), z);
  (*s)[3].w = padd((*s)[3].w, pmul(a, r, z), z);
  (*s)[4] = pin4((*s)[4] + pin4(vec4f(b, w, 0.0, 0.0) * vec4f(r), z), z);
}

// The extra columns of the Jacobian model scale and rotation about the centre.
fn addSimilarity(s: ptr<function, NormalSums>, x: f32, y: f32, u: f32, v: f32, w: f32, r: f32, z: f32) {
  let scale = padd(pmul(x, u, z), pmul(y, v, z), z);
  let rotation = padd(pmul(y, u, z), -pmul(x, v, z), z);
  let a = pmul(x, w, z);
  let b = pmul(y, w, z);
  let c = pmul(scale, w, z);
  let d = pmul(rotation, w, z);
  (*s)[0] = pin4((*s)[0] + pin4(vec4f(a) * vec4f(x, y, scale, rotation), z), z);
  (*s)[1] = pin4((*s)[1] + vec4f(a, pin3(vec3f(b) * vec3f(y, scale, rotation), z)), z);
  (*s)[2] = pin4((*s)[2] + vec4f(b, pmul(c, scale, z), pmul(c, rotation, z), c), z);
  (*s)[3] = pin4((*s)[3] + vec4f(pmul(d, rotation, z), d, w, pmul(a, r, z)), z);
  (*s)[4] = pin4((*s)[4] + pin4(vec4f(b, c, d, w) * vec4f(r), z), z);
}

// Combine 8 lanes, then 4, then 4, with a barrier only between groups. Each lane
// takes one of the five vectors. The addition tree still pairs strides 64 down to 1.
fn sumFour(k: u32, step: u32, z: f32) -> vec4f {
  let even = pin4(cells[k] + cells[k + 2u * step], z);
  let odd = pin4(cells[k + step] + cells[k + 3u * step], z);
  return pin4(even + odd, z);
}

fn sumEight(k: u32, step: u32, z: f32) -> vec4f {
  return pin4(sumFour(k, 2u * step, z) + sumFour(k + step, 2u * step, z), z);
}

fn writeNormal(s: NormalSums, lane: u32, offset: u32, z: f32) {
  workgroupBarrier();
  for (var k = 0u; k < 5u; k++) { cells[5u * lane + k] = s[k]; }
  workgroupBarrier();
  if (lane < 80u) { cells[lane] = sumEight(lane, 80u, z); }
  workgroupBarrier();
  if (lane < 20u) { cells[lane] = sumFour(lane, 20u, z); }
  workgroupBarrier();
  if (lane < 5u) {
    let sum = sumFour(lane, 5u, z);
    for (var i = 0u; i < 4u; i++) { partial[offset + 4u * lane + i] = sum[i]; }
  }
}
