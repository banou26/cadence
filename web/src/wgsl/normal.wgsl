// Normal equations in row order, followed by the right hand side at word 15.
// The two alignments use the same 128 lanes and the same order of additions.
// (pin1, step 4) Every product and sum rounded alone through the barrier (arithmetic.wgsl's pmul, padd and pin4; the
// zero `z` the caller's uniform `zero`). fma(a, b, z) with z the uniform +0 was a product rounded once: it is pmul
// (pin4 of the vector product), and each `+=` a sum rounded alone, in the same order.
// (pin1, step 5c) A lane that was a pinned value times the literal 1.0 is that value itself: the product folds, and its
// barrier met the pinned value's (arithmetic.wgsl's header). The same words: x times 1.0 is x.
const LANES = 128u;
const PER = 8u;

alias NormalSums = array<vec4f, 5>;
var<workgroup> equations: array<NormalSums, LANES>;

// torch's cubic convolution weights (A = -0.75), written once for the four: cubicFar at x in [1, 2],
// ((A x - 5A) x + 8A) x - 4A, and cubicNear at x in [0, 1], ((A + 2) x - (A + 3)) x x + 1, each product and sum rounded
// alone in that order. -5A = 3.75, 8A = -6, -4A = 3, A + 2 = 1.25 and -(A + 3) = -2.25 are exact, so subtracting them is
// adding these. The study (machine2) found the AMD part's compiler fusing `prod(A, x, zero) + constant` here.
fn cubicFar(x: f32, z: f32) -> f32 {
  return padd(pmul(padd(pmul(padd(pmul(-0.75, x, z), 3.75, z), x, z), -6.0, z), x, z), 3.0, z);
}
fn cubicNear(x: f32, z: f32) -> f32 {
  return padd(pmul(pmul(padd(pmul(1.25, x, z), -2.25, z), x, z), x, z), 1.0, z);
}
fn weights(t: f32, z: f32) -> vec4f {
  return vec4f(cubicFar(padd(t, 1.0, z), z), cubicNear(t, z), cubicNear(padd(1.0, -t, z), z), cubicFar(padd(2.0, -t, z), z));
}
// a channel vector times a weight, and a sum of two, rounded alone
fn mul3(a: vec3f, w: f32, z: f32) -> vec3f { return pin3(a * w, z); }
fn add3(a: vec3f, b: vec3f, z: f32) -> vec3f { return pin3(a + b, z); }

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

fn writeNormal(s: NormalSums, lane: u32, offset: u32, z: f32) {
  equations[lane] = s;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      for (var k = 0u; k < 5u; k++) { equations[lane][k] = pin4(equations[lane][k] + equations[lane + stride][k], z); }
    }
    workgroupBarrier();
  }
  if (lane < 20u) { partial[offset + lane] = equations[0][lane / 4u][lane % 4u]; }
}
