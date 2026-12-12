// After the output passes have finished, dst, sideN and moved can hold the separable blur's
// intermediate, frame n's band and its neighbour's band. The store and P stay live across batches.
struct Seam {
  box: vec4u,    // origin, extent of the vertical pass
  which: vec4u,  // 0 for n or 1 for m, layer, side, result offset
  fit: vec4f,    // noise in codes, then unused
  e0: vec4f, e1: vec4f,
  kernel: array<vec4f, 10>,
}
@group(0) @binding(11) var<uniform> seam: Seam;
@group(0) @binding(12) var<storage, read_write> bands: array<vec4f>;

const SEAM_RADIUS: i32 = 3;

fn lumaAt(x: i32, y: i32) -> f32 {
  var value: vec3f;
  if (REFERENCE) {
    value = vec3f(textureLoad(store, vec2i(cx(x), cy(y)), seam.which.y, 0).rgb) / 65535.0;
  } else {
    value = texel(seam.which.y, x, y) * colour.display;
  }
  return ((value.r + value.g + value.b) / 3.0) * 255.0;
}

@compute @workgroup_size(16, 16)
fn seamAcross(@builtin(global_invocation_id) g: vec3u) {
  let a = seam.box;
  if (g.x >= a.z || g.y >= a.w + 2u * u32(SEAM_RADIUS)) { return; }
  let x = i32(a.x + g.x);
  let y = i32(a.y + g.y) - SEAM_RADIUS;
  if (y < 0 || y >= i32(H)) { return; }
  var sum = vec3f(0.0);
  for (var k = -SEAM_RADIUS; k <= SEAM_RADIUS; k++) {
    sum += lumaAt(x + k, y) * seam.kernel[abs(k)].xyz;
  }
  dst[u32(y) * W + u32(x)] = vec4f(sum, 0.0);
}

@compute @workgroup_size(16, 16)
fn seamDown(@builtin(global_invocation_id) g: vec3u) {
  let a = seam.box;
  if (g.x >= a.z || g.y >= a.w) { return; }
  let x = a.x + g.x;
  let y = a.y + g.y;
  var sum = vec3f(0.0);
  for (var k = -SEAM_RADIUS; k <= SEAM_RADIUS; k++) {
    sum += dst[u32(cy(i32(y) + k)) * W + x].xyz * seam.kernel[abs(k)].xyz;
  }
  if (seam.which.x == 0u) { sideN[y * W + x] = vec4f(sum, 0.0); }
  else { moved[y * W + x] = vec4f(sum, 0.0); }
}

fn seamPoint(piece: u32, index: u32) -> vec2i {
  let s = seam.which.z;
  let length = select(W, H, s < 2u);
  let along = i32(min(length - 64u, piece * 64u) + index / 16u);
  let d = i32(index % 16u);
  if (s < 2u) { return vec2i(select(d, i32(W) - 1 - d, s == 1u), along); }
  return vec2i(along, select(d, i32(H) - 1 - d, s == 3u));
}

// Displacement first, as in render.displaced. Normalizing about the centre keeps subpixel
// differences on both sides before grid_sample rounds the normalized grid to float32.
fn seamSample(p: vec2i, shift: vec2f, level: u32) -> vec2f {
  let a = seam.e0;
  let b = seam.e1;
  let u = vec2f(p) + shift;
  let q = b.z * u.x + b.w * u.y;
  let d = shift + (vec2f(a.x * u.x + a.y * u.y + a.z, a.w * u.x + b.x * u.y + b.y) - u * q) / (1.0 + q);
  let last = vec2i(i32(W) - 1, i32(H) - 1);
  if (any(d < -vec2f(p)) || any(d > vec2f(last - p))) { return vec2f(0.0); }
  let end = vec2f(last);
  let grid = (vec2f(2 * p - last) + 2.0 * d) / end;
  let at = clamp(((grid + 1.0) * 0.5) * end, vec2f(0.0), end);
  let xy = vec2u(at);
  let other = min(xy + 1u, vec2u(last));
  let t = at - vec2f(xy);
  let top = mix(moved[xy.y * W + xy.x][level], moved[xy.y * W + other.x][level], t.x);
  let bottom = mix(moved[other.y * W + xy.x][level], moved[other.y * W + other.x][level], t.x);
  return vec2f(mix(top, bottom, t.y), 1.0);
}

var<workgroup> seamSums: array<vec2f, 256>;
fn seamSum(l: u32, v: vec2f) -> vec2f {
  seamSums[l] = v;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (l < k) { seamSums[l] += seamSums[l + k]; }
    workgroupBarrier();
  }
  let total = seamSums[0];
  workgroupBarrier();
  return total;
}

// One 16 x 64 piece per workgroup, four pixels per lane. Subtract the weighted mean so a
// change in tone alone cannot break the seam. Even a piece under half covered has a mismatch.
@compute @workgroup_size(256)
fn seamMismatch(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
  var residual = vec4f(0.0);
  var w = vec4f(0.0);
  for (var j = 0u; j < 4u; j++) {
    let p = seamPoint(group.x, j * 256u + l);
    let read = seamSample(p, vec2f(0.0), 0u);
    residual[j] = read.x - sideN[u32(p.y) * W + u32(p.x)].x;
    w[j] = read.y;
  }
  let total = seamSum(l, vec2f(dot(w, residual), dot(w, vec4f(1.0))));
  let count = max(total.y, 1.0);
  let diff = abs(residual - total.x / count);
  let miss = seamSum(l, vec2f(dot(w, diff), 0.0)).x / count;
  if (l == 0u) {
    let k = seam.which.w + group.x;
    bands[k] = vec4f(miss, -1.0, total.y, f32(k + 1u));
  }
}
