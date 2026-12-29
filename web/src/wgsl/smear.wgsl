// Motion blur along the camera's path while the shutter is open. Each pixel becomes the weighted mean light of the
// finished picture at the places where the camera had it in equal parts of that time (host.ts `smearOf`). Weights are
// precomputed on the host in step.r0.w (flat 1 for light, sphinx bell for sphinx30). `picture` is read through an srgb
// format, so the card decodes every texel to linear light before filtering.

struct Step { r0: vec4f, r1: vec4f, r2: vec4f }
struct Way { count: u32, width: u32, stands: u32, margin: u32, steps: array<Step, MOST_STEPS> }

@group(0) @binding(0) var<uniform> way: Way;
// Its alpha is 1, and 0 where a graphic keeps its place.
@group(0) @binding(2) var picture: texture_2d<f32>;
@group(0) @binding(3) var between: sampler;
// The drawing it was made of. The fourth value holds the marks of such a graphic (render.wgsl `label`).
@group(0) @binding(4) var<storage, read> prepared: array<vec4f>;

// Drawn over the picture's alpha alone, by the one mark that `keep` goes by at this instant.
@fragment
fn mark(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let marks = u32(prepared[u32(at.y) * way.width + u32(at.x)].a * 1024.0);
  return vec4f(select(1.0, 0.0, (marks & way.stands) != 0u));
}

fn encoded(light: vec3f) -> vec4f {
  return vec4f(select(1.055 * pow(light, vec3f(1.0 / 2.4)) - 0.055, 12.92 * light, light <= vec3f(0.0031308)), 1.0);
}

fn weighted(q: vec3f, size: vec2f, step: Step) -> vec4f {
  let d = dot(step.r2.xyz, q);
  if (!(d > 0.0)) { return vec4f(0.0); }
  let p = vec2f(dot(step.r0.xyz, q), dot(step.r1.xyz, q)) / d;
  if (!(all(p >= vec2f(-0.5)) && all(p <= size - 0.5))) { return vec4f(0.0); }
  let read = textureSampleLevel(picture, between, (p + 0.5) / size, 0.0);
  return select(vec4f(0.0), vec4f(read.rgb, 1.0) * step.r0.w, read.a > 0.998);
}

fn shifted(at: vec2f, size: vec2f, k: u32) -> vec4f {
  let step = way.steps[k];
  let p = at + vec2f(step.r0.z, step.r1.z);
  return vec4f(textureSampleLevel(picture, between, p / size, 0.0).rgb, 1.0) * step.r0.w;
}

@fragment
fn smear(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(picture));
  let edge = min(at.xy, size - at.xy);
  var sum = vec4f(0.0);
  // Inside the unmasked translation margin, every sample lies within the picture.
  if (way.margin > 0u && all(edge >= vec2f(f32(way.margin)))) {
    var k = 0u;
    for (; k + 3u < way.count; k += 4u) {
      sum += shifted(at.xy, size, k);
      sum += shifted(at.xy, size, k + 1u);
      sum += shifted(at.xy, size, k + 2u);
      sum += shifted(at.xy, size, k + 3u);
    }
    for (; k < way.count; k++) { sum += shifted(at.xy, size, k); }
    return encoded(sum.rgb / sum.a);
  }
  let own = textureLoad(picture, vec2i(at.xy), 0);
  if (own.a != 1.0) { return encoded(own.rgb); }
  let q = vec3f(at.xy - 0.5, 1.0);
  if (all(edge < vec2f(12.0)) && way.count >= 32u) {
    // With both ends clipped only a few samples can survive. Resolve those short paths
    // at the corners more finely without increasing the cost of the full image.
    for (var k = 0u; k < way.count * 8u; k++) {
      let t = (f32(k) + 0.5) / 8.0 - 0.5;
      let j = min(u32(max(0.0, t)), way.count - 2u);
      let a = way.steps[j];
      let b = way.steps[j + 1u];
      let u = t - f32(j);
      var r0 = mix(a.r0, b.r0, u);
      // Beyond the outer midpoints the bell ends at zero. A continued slope can give negative light.
      if (u < 0.0 && a.r0.w < b.r0.w) { r0.w = a.r0.w * (1.0 + 2.0 * u); }
      if (u > 1.0 && b.r0.w < a.r0.w) { r0.w = b.r0.w * (3.0 - 2.0 * u); }
      sum += weighted(q, size, Step(r0, mix(a.r1, b.r1, u), mix(a.r2, b.r2, u)));
    }
  } else {
    for (var k = 0u; k < way.count; k++) {
      sum += weighted(q, size, way.steps[k]);
    }
  }
  if (sum.a <= 0.0) { return encoded(own.rgb); }
  return encoded(sum.rgb / sum.a);
}
