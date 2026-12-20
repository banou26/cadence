// tracks._align (spec 4.5): ten Gauss-Newton steps a job on the chosen points of a call, a Geman-McClure loss whose
// scale falls from 8 to 1 times `scale`, a brightness offset, B and its central differences read bicubic as
// grid_sample reads them. A job is a candidate as six float32 about the frame's centre (a, b, tx, c, d, ty) and its
// offset; its weight at a point is 1 everywhere (the zoom) or its decisive points grown by one (a pair's refinement).
// sums: the 3 x 3 or 5 x 5 normal matrix and the right side over a block of points, a workgroup a block and job;
// solve: the blocks added in order, the damping, a float32 Cholesky after scaling by the diagonal, the update.
// (pin1, step 4) Every f32 + - * is a named function of arithmetic.wgsl (pmul, padd, pin3), each rounded alone in the
// order written before; whole numbers by wholeP; the quotients by divCR (correctly rounded) and divOdd (the mean of the
// diagonal, a count of 3 or 5); the roots by pinSqrt (correctly rounded); a halving by pmul(x, 0.5) (exact). The zero is
// `call.zero` (binding 0, the host writes +0: src/seeds/align.ts callData).

struct Call {
  w: u32, h: u32, model: u32, every: u32,      // the level's size; 0 translation, 1 similarity; every > 0: every
  weighted: u32, jobs: u32, blocks: u32, p0: u32,   // every-th point of the grid (the zoom), else the chosen list
  s: f32, cx: f32, cy: f32, invS: f32,
  zero: f32, damp: f32, tiny: f32, p1: f32,
}
struct Iter { inv: f32, it: u32, first: u32, p1: u32 }   // inv = f32(1 / (scale 8^(1 - it / 9))); first: the piece's first block
struct Job { six0: vec4f, six1: vec4f }   // (a, b, tx, c), (d, ty, offset, bit of the job in the mask)

@group(0) @binding(0) var<uniform> call: Call;
@group(0) @binding(1) var<uniform> iter: Iter;
@group(0) @binding(2) var<storage, read> la: array<f32>;      // A, w x h
@group(0) @binding(3) var<storage, read> lb: array<f32>;      // B, w x h
@group(0) @binding(4) var<storage, read> points: array<u32>;  // the chosen points, flat indices of the grid
@group(0) @binding(5) var<storage, read> mask: array<u32>;    // raw bits by pixel in uniteJobs and load, grown bits by list index in sums
@group(0) @binding(6) var<storage, read_write> jobs: array<Job>;
@group(0) @binding(7) var<storage, read_write> partial: array<f32>;  // job, block, 20 sums
@group(0) @binding(8) var<storage, read> header: array<u32>;        // the chosen list's union, stride, length

// Each _align starts a fresh brightness fit. The two zoom levels share only the matrix.
fn current(j: u32) -> Job {
  var job = jobs[j];
  if (iter.it == 0u) { job.six1.z = 0.0; }
  return job;
}

// the three channels of the stack at a pixel already clipped: B, (B[x+1] - B[x-1]) / 2 and (B[y+1] - B[y-1]) / 2,
// 0 on the first and last column (row)
fn stack(x: i32, y: i32) -> vec3f {
  let w = i32(call.w);
  let h = i32(call.h);
  let cx = clamp(x, 0, w - 1);
  let cy = clamp(y, 0, h - 1);
  let v = lb[u32(cy) * call.w + u32(cx)];
  let z = call.zero;
  var dx = 0.0;
  if (cx > 0 && cx < w - 1) { dx = pmul(padd(lb[u32(cy) * call.w + u32(cx + 1)], -lb[u32(cy) * call.w + u32(cx - 1)], z), 0.5, z); }
  var dy = 0.0;
  if (cy > 0 && cy < h - 1) { dy = pmul(padd(lb[u32(cy + 1) * call.w + u32(cx)], -lb[u32(cy - 1) * call.w + u32(cx)], z), 0.5, z); }
  return vec3f(v, dx, dy);
}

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

// the three channels read bicubic at (sx, sy): four rows first, then the column; taps clipped to the map; each sum
// left to right as before
fn bicubic(sx: f32, sy: f32) -> vec3f {
  let z = call.zero;
  let x0 = floor(sx);
  let y0 = floor(sy);
  let wx = weights(padd(sx, -x0, z), z);
  let wy = weights(padd(sy, -y0, z), z);
  let ix = i32(x0);
  let iy = i32(y0);
  var rows: array<vec3f, 4>;
  for (var r = 0; r < 4; r++) {
    rows[r] = add3(add3(add3(mul3(stack(ix - 1, iy - 1 + r), wx.x, z), mul3(stack(ix, iy - 1 + r), wx.y, z), z),
      mul3(stack(ix + 1, iy - 1 + r), wx.z, z), z), mul3(stack(ix + 2, iy - 1 + r), wx.w, z), z);
  }
  return add3(add3(add3(mul3(rows[0], wy.x, z), mul3(rows[1], wy.y, z), z), mul3(rows[2], wy.z, z), z), mul3(rows[3], wy.w, z), z);
}

fn nearby(x: i32, y: i32) -> u32 {
  var bits = 0u;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let px = x + dx;
      let py = y + dy;
      if (px >= 0 && px < i32(call.w) && py >= 0 && py < i32(call.h)) {
        bits |= mask[u32(py) * call.w + u32(px)];
      }
    }
  }
  return bits;
}

@compute @workgroup_size(128)
fn sums(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let job = current(wg.y);
  let z = call.zero;
  let n = select(header[2], (call.w * call.h + call.every - 1u) / call.every, call.every > 0u);
  var mine: NormalSums;
  for (var e = 0u; e < PER; e++) {
    let i = ((wg.x + iter.first) * LANES + li) * PER + e;
    if (i >= n) { break; }
    var p = i * call.every;
    if (call.weighted != 0u) {
      if (((mask[i] >> u32(job.six1.w)) & 1u) == 0u) { continue; }
      p = points[i];
    }
    let x = wholeP(p % call.w, z);
    let y = wholeP(p / call.w, z);
    let u = pmul(padd(x, -call.cx, z), call.invS, z);
    let v = pmul(padd(y, -call.cy, z), call.invS, z);
    let up = padd(padd(pmul(job.six0.x, u, z), pmul(job.six0.y, v, z), z), job.six0.z, z);
    let vp = padd(padd(pmul(job.six0.w, u, z), pmul(job.six1.x, v, z), z), job.six1.y, z);
    let sx = padd(pmul(call.s, up, z), call.cx, z);
    let sy = padd(pmul(call.s, vp, z), call.cy, z);
    let valid = sx >= 0.0 && sx <= wholeP(call.w - 1u, z) && sy >= 0.0 && sy <= wholeP(call.h - 1u, z);
    let b = bicubic(sx, sy);
    let r = padd(padd(b.x, job.six1.z, z), -la[p], z);
    let q = pmul(r, iter.inv, z);
    let g = padd(1.0, pmul(q, q, z), z);
    let wt = divCR(select(0.0, 1.0, valid), pmul(g, g, z), z);
    if (call.model == 1u) {
      addSimilarity(&mine, b.y, b.z, up, vp, wt, r, z);
    } else {
      addTranslation(&mine, b.y, b.z, wt, r, z);
    }
  }
  writeNormal(mine, li, (wg.y * call.blocks + wg.x + iter.first) * 20u, z);
}

// a workgroup a job: each of 20 invocations adds one sum over the blocks in order, then the first solves
var<workgroup> totals: array<f32, 20>;

@compute @workgroup_size(32)
fn solve(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wg.x;
  let z = call.zero;
  if (li < 20u) {
    var s = z;
    for (var b = 0u; b < call.blocks; b++) { s = padd(s, partial[(j * call.blocks + b) * 20u + li], z); }
    totals[li] = s;
  }
  workgroupBarrier();
  if (li != 0u) { return; }
  let m = select(3u, 5u, call.model == 1u);
  var t: array<f32, 20>;
  for (var k = 0u; k < 20u; k++) { t[k] = totals[k]; }
  // the symmetric matrix from its upper triangle, row by row
  var hs: array<array<f32, 5>, 5>;
  var k = 0u;
  for (var a = 0u; a < m; a++) {
    for (var c = a; c < m; c++) {
      hs[a][c] = t[k];
      hs[c][a] = t[k];
      k++;
    }
  }
  var mean = z;
  for (var a = 0u; a < m; a++) { mean = padd(mean, hs[a][a], z); }
  mean = divOdd(mean, m);
  let add = padd(pmul(call.damp, mean, z), call.tiny, z);
  var d: array<f32, 5>;
  var g: array<f32, 5>;
  for (var a = 0u; a < m; a++) {
    hs[a][a] = padd(hs[a][a], add, z);
    d[a] = divCR(1.0, pinSqrt(hs[a][a], z), z);
    g[a] = pmul(t[15u + a], d[a], z);
  }
  for (var a = 0u; a < m; a++) {
    for (var c = 0u; c < m; c++) { hs[a][c] = pmul(pmul(hs[a][c], d[a], z), d[c], z); }
  }
  // Cholesky: hs = L L^T, L in place in the lower triangle
  for (var c = 0u; c < m; c++) {
    var s = hs[c][c];
    for (var e = 0u; e < c; e++) { s = padd(s, -pmul(hs[c][e], hs[c][e], z), z); }
    let l = pinSqrt(max(s, 1e-30), z);
    hs[c][c] = l;
    for (var a = c + 1u; a < m; a++) {
      var v = hs[a][c];
      for (var e = 0u; e < c; e++) { v = padd(v, -pmul(hs[a][e], hs[c][e], z), z); }
      hs[a][c] = divCR(v, l, z);
    }
  }
  var y: array<f32, 5>;
  for (var a = 0u; a < m; a++) {
    var v = g[a];
    for (var e = 0u; e < a; e++) { v = padd(v, -pmul(hs[a][e], y[e], z), z); }
    y[a] = divCR(v, hs[a][a], z);
  }
  var step: array<f32, 5>;
  // A variable trip count could leave the final x correction unwritten on Metal.
  for (var ai = 0u; ai < 5u; ai++) {
    let a = 4u - ai;
    if (a >= m) { continue; }
    var v = y[a];
    for (var e = a + 1u; e < m; e++) { v = padd(v, -pmul(hs[e][a], step[e], z), z); }
    step[a] = divCR(v, hs[a][a], z);
  }
  // Keep the triangular solution intact. On Apple an in-place loop could
  // use the unscaled last coefficient as the brightness correction.
  let dx = -pmul(step[0], d[0], z);
  let dy = -pmul(step[1], d[1], z);
  let third = -pmul(step[2], d[2], z);
  var job = current(j);
  let q0 = pmul(dx, call.invS, z);
  let q1 = pmul(dy, call.invS, z);
  if (call.model == 1u) {
    let rotation = -pmul(step[3], d[3], z);
    let brightness = -pmul(step[4], d[4], z);
    let e = padd(1.0, pmul(third, call.invS, z), z);
    let r = pmul(rotation, call.invS, z);
    let a = job.six0.x; let b = job.six0.y; let tx = job.six0.z; let c = job.six0.w; let dd = job.six1.x; let ty = job.six1.y;
    job.six0 = vec4f(padd(pmul(e, a, z), -pmul(r, c, z), z), padd(pmul(e, b, z), -pmul(r, dd, z), z),
      padd(padd(pmul(e, tx, z), -pmul(r, ty, z), z), q0, z), padd(pmul(r, a, z), pmul(e, c, z), z));
    job.six1 = vec4f(padd(pmul(r, b, z), pmul(e, dd, z), z), padd(padd(pmul(r, tx, z), pmul(e, ty, z), z), q1, z),
      padd(job.six1.z, brightness, z), job.six1.w);
  } else {
    job.six0.z = padd(job.six0.z, q0, z);
    job.six1.y = padd(job.six1.y, q1, z);
    job.six1.z = padd(job.six1.z, third, z);
  }
  jobs[j] = job;
}

// The chosen points of a refinement of _pairs (spec 4.9): the union over the call's jobs of where their weight is 1 (a
// decisive point within the 3 x 3 around), every k-th of it in raster order, k = max(1, union / 65536). One list for
// every job of the call: a job reads its own weight at each.
struct Union { bits: u32, p0: u32, p1: u32, p2: u32 }
@group(0) @binding(9) var<uniform> unite: Union;
@group(0) @binding(10) var<storage, read_write> marks: array<u32>;    // the union, a point
@group(0) @binding(11) var<storage, read_write> rows: array<u32>;     // a row: its count, then where it starts
@group(0) @binding(12) var<storage, read_write> chosen: array<u32>;
@group(0) @binding(13) var<storage, read_write> head: array<u32>;     // union, k, length

@compute @workgroup_size(16, 16)
fn clearUnion(@builtin(global_invocation_id) g: vec3u) {
  if (g.x < call.w && g.y < call.h) { marks[g.y * call.w + g.x] = 0u; }
}

// a pair's jobs of the call (their bits in `unite.bits`) into the union
@compute @workgroup_size(16, 16)
fn uniteJobs(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= call.w || g.y >= call.h) { return; }
  let bits = nearby(i32(g.x), i32(g.y));
  if ((bits & unite.bits) != 0u) { marks[g.y * call.w + g.x] = 1u; }
}

@compute @workgroup_size(64)
fn rowCounts(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= call.h) { return; }
  var c = 0u;
  for (var x = 0u; x < call.w; x++) { c += marks[g.x * call.w + x]; }
  rows[g.x] = c;
}

@compute @workgroup_size(1)
fn scan() {
  var total = 0u;
  for (var y = 0u; y < call.h; y++) {
    rows[call.h + y] = total;
    total += rows[y];
  }
  let k = max(1u, total / 65536u);
  head[0] = total;
  head[1] = k;
  head[2] = (total + k - 1u) / k;
}

@compute @workgroup_size(64)
fn listRows(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= call.h) { return; }
  let k = head[1];
  var rank = rows[call.h + g.x];
  for (var x = 0u; x < call.w; x++) {
    let p = g.x * call.w + x;
    if (marks[p] == 1u) {
      if (rank % k == 0u) { chosen[rank / k] = p; }
      rank++;
    }
  }
}

// A pair's candidates (pairs.wgsl's Cands, as vec4f) to and from a call's jobs: `which` holds the candidate's index and,
// from bit 16, its bit in the pair's decisive mask. load starts each job's offset at 0; store keeps the model and bit.
@group(0) @binding(14) var<storage, read_write> cands: array<vec4f>;
@group(0) @binding(15) var<storage, read> which: array<u32>;

@compute @workgroup_size(64)
fn load(@builtin(global_invocation_id) g: vec3u) {
  // listRows has consumed the union. Reuse its storage for all ten iterations of this pair.
  if (g.x < header[2]) {
    let p = points[g.x];
    marks[g.x] = nearby(i32(p % call.w), i32(p / call.w));
  }
  if (g.x >= call.jobs) { return; }
  let k = which[g.x] & 0xffffu;
  let s1 = cands[2u * k + 1u];
  jobs[g.x] = Job(cands[2u * k], vec4f(s1.x, s1.y, 0.0, wholeP(which[g.x] >> 16u, call.zero)));
}

@compute @workgroup_size(64)
fn store(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= call.jobs) { return; }
  let k = which[g.x] & 0xffffu;
  let s1 = cands[2u * k + 1u];
  cands[2u * k] = jobs[g.x].six0;
  cands[2u * k + 1u] = vec4f(jobs[g.x].six1.x, jobs[g.x].six1.y, s1.z, s1.w);
}
