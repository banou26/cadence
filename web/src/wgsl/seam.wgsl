// After the output passes have finished, dst, sideN and moved can hold the separable blur's
// intermediate, frame n's band and its neighbour's band. The store and P stay live across batches.
struct Seam {
  box: vec4u,    // origin, extent of the vertical pass
  which: vec4u,  // 0 for n or 1 for m, layer, side, result offset
  fit: vec4f,    // noise in codes, live search cutoff, then unused
  e0: vec4f, e1: vec4f,
  kernel: array<vec4f, 10>,
}
@group(0) @binding(11) var<uniform> seam: Seam;
@group(0) @binding(12) var<storage, read_write> bands: array<vec4f>;

override SEAM_RADIUS: i32 = 3;

fn lumaAt(x: i32, y: i32) -> f32 {
  var value: vec3f;
  if (REFERENCE) {
    value = vec3f(textureLoad(store, vec2i(cx(x), cy(y)), seam.which.y, 0).rgb) / 65535.0;
  } else {
    value = texel(seam.which.y, x, y);
  }
  return ((value.r + value.g + value.b) / 3.0) * 255.0;
}

// Keep absolute x. Rows start at the same column, so adjacent strips
// meet without overlapping. The leading gap still fits in a full picture.
fn ownIndex(x: u32, y: u32) -> u32 {
  let s = seam.which.z;
  let pitch = select(16u, 17u, SEAM_RADIUS == 9);
  return y * select(pitch, W, s >= 2u) + x;
}

fn neighbourIndex(x: u32, y: u32) -> u32 {
  return y * seam.box.z + x;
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
  if (seam.which.x == 0u) { sideN[ownIndex(x, y)] = vec4f(sum, 0.0); }
  else { moved[neighbourIndex(x, y)] = vec4f(sum, 0.0); }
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
  let top = mix(moved[neighbourIndex(xy.x, xy.y)][level], moved[neighbourIndex(other.x, xy.y)][level], t.x);
  let bottom = mix(moved[neighbourIndex(xy.x, other.y)][level], moved[neighbourIndex(other.x, other.y)][level], t.x);
  return vec2f(mix(top, bottom, t.y), 1.0);
}

var<workgroup> seamSums: array<vec4f, 256>;
fn seamSum(l: u32, v: vec4f) -> vec4f {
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

const SHIFTS = 169u;
const BELOW_NOISE = -2.0f;

// One 16 x 64 piece per workgroup, four pixels per lane. Subtract the weighted mean so a
// change in tone alone cannot break the seam. Even a piece under half covered has a mismatch.
@compute @workgroup_size(256)
fn seamMismatch(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
  var residual = vec4f(0.0);
  var w = vec4f(0.0);
  for (var j = 0u; j < 4u; j++) {
    let p = seamPoint(group.x, j * 256u + l);
    let read = seamSample(p, vec2f(0.0), 0u);
    residual[j] = read.x - sideN[ownIndex(u32(p.x), u32(p.y))].x;
    w[j] = read.y;
  }
  let total = seamSum(l, vec4f(dot(w, residual), dot(w, vec4f(1.0)), 0.0, 0.0));
  let count = max(total.y, 1.0);
  let diff = abs(residual - total.x / count);
  let miss = seamSum(l, vec4f(dot(w, diff), 0.0, 0.0, 0.0)).x / count;
  // Invalidate old score stamps even for a repeated pair.
  if (SEAM_RADIUS == 9 && l < SHIFTS) { dst[group.x * SHIFTS + l] = vec4f(0.0); }
  if (l == 0u) {
    let k = seam.which.w + group.x;
    let stamp = f32(k + 1u);
    bands[k] = vec4f(miss, select(-1.0, BELOW_NOISE, miss < seam.fit.y), total.y, select(stamp, -stamp, SEAM_RADIUS == 9));
  }
}

var<workgroup> seamSkip: u32;
fn belowNoise(piece: u32, l: u32) -> bool {
  if (seam.fit.y <= 0.0) { return false; }
  if (l == 0u) { seamSkip = select(0u, 1u, bands[seam.which.w + piece].y == BELOW_NOISE); }
  return workgroupUniformLoad(&seamSkip) != 0u;
}

const NO_SCORE = 1e30;
fn seamShift(i: u32) -> vec2f {
  return vec2f(f32(i % 13u), f32(i / 13u)) - 6.0;
}

// The blurs are finished. Reuse dst for the 13 by 13 scores, x varying fastest.
@compute @workgroup_size(256)
fn seamSearch(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
  let stamp = f32(seam.which.w + group.x + 1u);
  if (belowNoise(group.x, l)) {
    if (l == 0u) { dst[group.x * SHIFTS + group.y] = vec4f(NO_SCORE, -stamp, 0.0, 0.0); }
    return;
  }
  let d = seamShift(group.y);
  var v = vec3f(0.0);
  for (var j = 0u; j < 4u; j++) {
    let p = seamPoint(group.x, j * 256u + l);
    let read = seamSample(p, d, 2u);
    let r = read.x - sideN[ownIndex(u32(p.x), u32(p.y))].z;
    v += read.y * vec3f(r * r, r, 1.0);
  }
  let total = seamSum(l, vec4f(v, 0.0));
  if (l == 0u) {
    let means = total.xy / max(total.z, 1.0);
    let score = (means.x - means.y * means.y) * (1.0 + 0.01 * dot(d, d));
    dst[group.x * SHIFTS + group.y] = vec4f(select(NO_SCORE, score, total.z >= 512.0), stamp, 0.0, 0.0);
  }
}

// Keep the first minimum even when the scores are equal. An unwritten score invalidates the piece.
fn seamBest(piece: u32, l: u32, stamp: f32) -> vec4f {
  var v = vec4f(NO_SCORE, f32(l), 0.0, 0.0);
  if (l < SHIFTS) {
    let score = dst[piece * SHIFTS + l];
    v.x = score.x;
    v.z = select(0.0, 1.0, score.y != stamp);
  }
  seamSums[l] = v;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (l < k) {
      let a = seamSums[l];
      let b = seamSums[l + k];
      let take = b.x < a.x || (b.x == a.x && b.y < a.y);
      seamSums[l] = vec4f(select(a.xy, b.xy, take), a.z + b.z, 0.0);
    }
    workgroupBarrier();
  }
  let best = seamSums[0];
  workgroupBarrier();
  return best;
}

fn seamGradient(p: vec2i, level: u32) -> vec2f {
  let x = u32(p.x);
  let y = u32(p.y);
  let gx = sideN[ownIndex(u32(cx(p.x + 1)), y)][level] - sideN[ownIndex(u32(cx(p.x - 1)), y)][level];
  let gy = sideN[ownIndex(x, u32(cy(p.y + 1)))][level] - sideN[ownIndex(x, u32(cy(p.y - 1)))][level];
  return vec2f(gx, gy) * 0.5;
}

// Principal directions of the symmetric 2 by 2 tensor (xx, xy, yy). Use the longer of the two
// expressions for the major direction so a diagonal or nearly diagonal tensor is well conditioned.
fn seamStep(g: vec3f, b: vec2f, d: vec2f) -> vec3f {
  let diag = g.x - g.z;
  let off = 2.0 * g.y;
  let radius = length(vec2f(diag, off));
  var high = vec2f(1.0, 0.0);
  if (radius > 0.0) {
    high = normalize(select(vec2f(off, radius - diag), vec2f(radius + diag, off), diag >= 0.0));
  }
  let axes = mat2x2f(high, vec2f(-high.y, high.x));
  let lam = 0.5 * (vec2f(g.x + g.z) + vec2f(radius, -radius));
  let keep = lam > vec2f(max(1e-6, 1e-3 * lam.x));
  let coef = select(vec2f(0.0), (transpose(axes) * b) / max(lam, vec2f(1e-9)), keep);
  let next = d - clamp(axes * coef, vec2f(-2.0), vec2f(2.0));
  let trusted = lam > vec2f(200.0 * seam.fit.x * seam.fit.x);
  let projection = select(vec2f(0.0), transpose(axes) * next, trusted);
  return vec3f(next, select(-1.0, length(projection), any(trusted)));
}

var<workgroup> seamRight: array<vec2f, 256>;

// Three steps at sigma 1.5, then four at 0.7. The gradient stays on frame n, and the three means
// use exactly the samples that are still inside m at this shift.
@compute @workgroup_size(256)
fn seamRefine(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) l: u32) {
  let k = seam.which.w + group.x;
  let stamp = f32(k + 1u);
  let skip = belowNoise(group.x, l);
  let best = seamBest(group.x, l, select(stamp, -stamp, skip));
  if (skip) {
    if (l == 0u && best.z == 0.0 && bands[k].w == -stamp) { bands[k].w = stamp; }
    return;
  }
  var d = seamShift(u32(best.y));
  var reading = -1.0;
  for (var step = 0u; step < 7u; step++) {
    let level = select(0u, 1u, step < 3u);
    var v: array<vec4f, 4>;
    var sum = vec4f(0.0);
    for (var j = 0u; j < 4u; j++) {
      let p = seamPoint(group.x, j * 256u + l);
      let read = seamSample(p, d, level);
      let r = read.x - sideN[ownIndex(u32(p.x), u32(p.y))][level];
      v[j] = vec4f(seamGradient(p, level), r, read.y);
      sum += v[j] * read.y;
    }
    let total = seamSum(l, sum);
    let mean = total.xyz / max(1.0, total.w);
    var g = vec3f(0.0);
    var b = vec2f(0.0);
    for (var j = 0u; j < 4u; j++) {
      let q = v[j].xyz - mean;
      g += v[j].w * q.xxy * q.xyy;
      b += v[j].w * q.xy * q.z;
    }
    seamSums[l] = vec4f(g, 0.0);
    seamRight[l] = b;
    workgroupBarrier();
    for (var k = 128u; k > 0u; k >>= 1u) {
      if (l < k) {
        seamSums[l] += seamSums[l + k];
        seamRight[l] += seamRight[l + k];
      }
      workgroupBarrier();
    }
    let fit = seamStep(seamSums[0].xyz, seamRight[0], d);
    workgroupBarrier();
    d = fit.xy;
    reading = fit.z;
  }
  if (l == 0u) {
    let result = bands[k];
    if (result.w == -stamp && best.z == 0.0) {
      let seen = best.x < NO_SCORE && result.z >= 512.0;
      bands[k] = vec4f(result.x, select(-1.0, reading, seen), result.z, stamp);
    }
  }
}
