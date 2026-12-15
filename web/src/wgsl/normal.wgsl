// Normal equations in row order, followed by the right hand side at word 15.
// The two alignments use the same 128 lanes and the same order of additions.
const LANES = 128u;
const PER = 8u;

alias NormalSums = array<vec4f, 5>;
var<workgroup> equations: array<NormalSums, LANES>;

// The Jacobian for a translation is (x, y, 1).
fn addTranslation(s: ptr<function, NormalSums>, x: f32, y: f32, w: f32, r: f32, z: f32) {
  let a = prod(x, w, z);
  let b = prod(y, w, z);
  (*s)[0] += fma(vec4f(a, a, a, b), vec4f(x, y, 1.0, y), vec4f(z));
  (*s)[1] += vec4f(b, w, 0.0, 0.0);
  (*s)[3].w += prod(a, r, z);
  (*s)[4] += fma(vec4f(b, w, 0.0, 0.0), vec4f(r), vec4f(z));
}

// The extra columns of the Jacobian model scale and rotation about the centre.
fn addSimilarity(s: ptr<function, NormalSums>, x: f32, y: f32, u: f32, v: f32, w: f32, r: f32, z: f32) {
  let scale = prod(x, u, z) + prod(y, v, z);
  let rotation = prod(y, u, z) - prod(x, v, z);
  let a = prod(x, w, z);
  let b = prod(y, w, z);
  let c = prod(scale, w, z);
  let d = prod(rotation, w, z);
  (*s)[0] += fma(vec4f(a), vec4f(x, y, scale, rotation), vec4f(z));
  (*s)[1] += fma(vec4f(a, b, b, b), vec4f(1.0, y, scale, rotation), vec4f(z));
  (*s)[2] += fma(vec4f(b, c, c, c), vec4f(1.0, scale, rotation, 1.0), vec4f(z));
  (*s)[3] += fma(vec4f(d, d, w, a), vec4f(rotation, 1.0, 1.0, r), vec4f(z));
  (*s)[4] += fma(vec4f(b, c, d, w), vec4f(r), vec4f(z));
}

fn writeNormal(s: NormalSums, lane: u32, offset: u32) {
  equations[lane] = s;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
    if (lane < stride) {
      for (var k = 0u; k < 5u; k++) { equations[lane][k] += equations[lane + stride][k]; }
    }
    workgroupBarrier();
  }
  if (lane < 20u) { partial[offset + lane] = equations[0][lane / 4u][lane % 4u]; }
}
