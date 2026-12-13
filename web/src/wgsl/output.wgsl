// Shared by compute output and live display. The latter only reads the plan header, moved pixels and final border.

struct Colour { r0: vec4f, r1: vec4f, r2: vec4f, o: vec4f, gain: f32, display: f32, zero: f32, unit16: f32 }

// How a frame is moved to the instant: kind 0 a translation (rows by y, then columns by x), 1 any other matrix, read
// per pixel from its displacement: e = (r0 - 1, r1, r2, r3, r4 - 1, r5, r6, r7) of r = a / a[2][2] (a zoom's matrix at
// an instant is a homography: its corners are interpolated one by one). rect: the output pixels it shows (x0, x1, y0, y1) when `known`, else decided per
// pixel from e. For kind 1, wy holds the low part of e instead of row weights.
struct Move {
  kind: u32, wholeY: u32, wholeX: u32, known: u32,
  // inner: a lead that is not separable (a zoom) with a rectangle it surely shows in x0 .. y1: the border's passes
  // visit the frame less it (`known` stays 0: its pixels decide `shows` themselves)
  baseY: i32, baseX: i32, x0: i32, x1: i32, y0: i32, y1: i32, inner: u32, own: u32,
  wy: array<f32, 8>, wx: array<f32, 8>, e: array<f32, 8>,
}

@group(0) @binding(2) var<uniform> colour: Colour;

// a move's displacement at pixel (x, y), in float32 (class 2): the position less the pixel's own, made from the small
// numbers so that it keeps its precision at x = 1919: ((r0 - 1) x + r1 y + r2 - x q) / (1 + q), q = r6 x + r7 y
fn displaced(e: array<f32, 8>, x: i32, y: i32, z: f32) -> vec2f {
  let fx = f32(x);
  let fy = f32(y);
  let q = prod(e[6], fx, z) + prod(e[7], fy, z);
  let d = 1.0 + q;
  let nx = (prod(e[0], fx, z) + prod(e[1], fy, z)) + e[2] - prod(fx, q, z);
  let ny = (prod(e[3], fx, z) + prod(e[4], fy, z)) + e[5] - prod(fy, q, z);
  return vec2f(nx / d, ny / d);
}

// whether a move shows output pixel (x, y): its position within the outer pixel centres, widened by 1e-6 (render.shows)
fn shows(m: Move, x: i32, y: i32) -> bool {
  if (m.known == 1u) { return x >= m.x0 && x < m.x1 && y >= m.y0 && y < m.y1; }
  let d = displaced(m.e, x, y, plan.zero);
  return d.x >= -f32(x) - 1e-6 && d.x <= f32(i32(W) - 1 - x) + 1e-6 && d.y >= -f32(y) - 1e-6 && d.y <= f32(i32(H) - 1 - y) + 1e-6;
}

fn written(x: u32, y: u32) -> vec3f {
  let i = y * W + x;
  if (shows(plan.lead, i32(x), i32(y))) { return clamp(moved[i].rgb, vec3f(0.0), vec3f(1.0)); }
  return sideN[i].rgb;
}

fn code(w: f32, z: f32) -> u32 {
  return u32(round(prod(clamp(prod(w, colour.display, z), 0.0, 1.0), 255.0, z)));
}

fn codes4(w: vec3f) -> u32 {
  let z = colour.zero;
  return code(w.r, z) | (code(w.g, z) << 8u) | (code(w.b, z) << 16u) | (255u << 24u);
}
