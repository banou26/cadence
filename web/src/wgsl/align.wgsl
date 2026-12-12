// tracks._align (spec 4.5): ten Gauss-Newton steps a job on the chosen points of a call, a Geman-McClure loss whose
// scale falls from 8 to 1 times `scale`, a brightness offset, B and its central differences read bicubic as
// grid_sample reads them. A job is a candidate as six float32 about the frame's centre (a, b, tx, c, d, ty) and its
// offset; its weight at a point is 1 everywhere (the zoom) or its decisive points grown by one (a pair's refinement).
// sums: the 3 x 3 or 5 x 5 normal matrix and the right side over a block of points, a workgroup a block and job;
// solve: the blocks added in order, the damping, a float32 Cholesky after scaling by the diagonal, the update.

const LANES: u32 = 128u;
const PER: u32 = 8u;   // points an invocation adds, in order, before the workgroup's sum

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
@group(0) @binding(5) var<storage, read> mask: array<u32>;    // decisive bits of the pair at every point
@group(0) @binding(6) var<storage, read_write> jobs: array<Job>;
@group(0) @binding(7) var<storage, read_write> partial: array<f32>;  // job, block, 20 sums
@group(0) @binding(8) var<storage, read> header: array<u32>;        // the chosen list's union, stride, length

var<workgroup> acc: array<array<f32, 20>, 128>;

// Each _align starts a fresh brightness fit. The two zoom levels share only the matrix.
fn current(j: u32) -> Job {
  var job = jobs[j];
  if (iter.it == 0u) { job.six1.z = 0.0; }
  return job;
}

fn mapAt(m: ptr<storage, array<f32>, read>, x: i32, y: i32) -> f32 {
  let cx = clamp(x, 0, i32(call.w) - 1);
  let cy = clamp(y, 0, i32(call.h) - 1);
  return (*m)[u32(cy) * call.w + u32(cx)];
}

// the three channels of the stack at a pixel already clipped: B, (B[x+1] - B[x-1]) / 2 and (B[y+1] - B[y-1]) / 2,
// 0 on the first and last column (row)
fn stack(x: i32, y: i32) -> vec3f {
  let w = i32(call.w);
  let h = i32(call.h);
  let cx = clamp(x, 0, w - 1);
  let cy = clamp(y, 0, h - 1);
  let v = lb[u32(cy) * call.w + u32(cx)];
  var dx = 0.0;
  if (cx > 0 && cx < w - 1) { dx = (lb[u32(cy) * call.w + u32(cx + 1)] - lb[u32(cy) * call.w + u32(cx - 1)]) / 2.0; }
  var dy = 0.0;
  if (cy > 0 && cy < h - 1) { dy = (lb[u32(cy + 1) * call.w + u32(cx)] - lb[u32(cy - 1) * call.w + u32(cx)]) / 2.0; }
  return vec3f(v, dx, dy);
}

// torch's cubic convolution weights (A = -0.75) at t
fn weights(t: f32) -> vec4f {
  let a = -0.75;
  let x1 = t + 1.0;
  let x2 = 1.0 - t;
  let x3 = 2.0 - t;
  return vec4f(((a * x1 - 5.0 * a) * x1 + 8.0 * a) * x1 - 4.0 * a, ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0,
    ((a + 2.0) * x2 - (a + 3.0)) * x2 * x2 + 1.0, ((a * x3 - 5.0 * a) * x3 + 8.0 * a) * x3 - 4.0 * a);
}

// the three channels read bicubic at (sx, sy): four rows first, then the column; taps clipped to the map
fn bicubic(sx: f32, sy: f32) -> vec3f {
  let x0 = floor(sx);
  let y0 = floor(sy);
  let wx = weights(sx - x0);
  let wy = weights(sy - y0);
  let ix = i32(x0);
  let iy = i32(y0);
  var rows: array<vec3f, 4>;
  for (var r = 0; r < 4; r++) {
    rows[r] = stack(ix - 1, iy - 1 + r) * wx.x + stack(ix, iy - 1 + r) * wx.y + stack(ix + 1, iy - 1 + r) * wx.z + stack(ix + 2, iy - 1 + r) * wx.w;
  }
  return rows[0] * wy.x + rows[1] * wy.y + rows[2] * wy.z + rows[3] * wy.w;
}

fn weightOf(p: u32, bit: u32) -> f32 {
  if (call.weighted == 0u) { return 1.0; }
  let y = i32(p / call.w);
  let x = i32(p % call.w);
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let px = x + dx;
      let py = y + dy;
      if (px >= 0 && px < i32(call.w) && py >= 0 && py < i32(call.h)) {
        if (((mask[u32(py) * call.w + u32(px)] >> bit) & 1u) == 1u) { return 1.0; }
      }
    }
  }
  return 0.0;
}

@compute @workgroup_size(128)
fn sums(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let job = current(wg.y);
  let z = call.zero;
  let n = select(header[2], (call.w * call.h + call.every - 1u) / call.every, call.every > 0u);
  var mine: array<f32, 20>;
  for (var k = 0u; k < 20u; k++) { mine[k] = 0.0; }
  for (var e = 0u; e < PER; e++) {
  let i = ((wg.x + iter.first) * LANES + li) * PER + e;
  if (i < n) {
    let p = select(points[i], i * call.every, call.every > 0u);
    let x = f32(p % call.w);
    let y = f32(p / call.w);
    let u = prod(x - call.cx, call.invS, z);
    let v = prod(y - call.cy, call.invS, z);
    let up = (prod(job.six0.x, u, z) + prod(job.six0.y, v, z)) + job.six0.z;
    let vp = (prod(job.six0.w, u, z) + prod(job.six1.x, v, z)) + job.six1.y;
    let sx = prod(call.s, up, z) + call.cx;
    let sy = prod(call.s, vp, z) + call.cy;
    let valid = sx >= 0.0 && sx <= f32(call.w - 1u) && sy >= 0.0 && sy <= f32(call.h - 1u);
    let b = bicubic(sx, sy);
    let r = (b.x + job.six1.z) - la[p];
    let q = prod(r, iter.inv, z);
    let g = 1.0 + prod(q, q, z);
    let wt = select(0.0, weightOf(p, u32(job.six1.w)), valid) / prod(g, g, z);
    var jac: array<f32, 5>;
    var m = 3u;
    if (call.model == 1u) {
      jac = array<f32, 5>(b.y, b.z, prod(b.y, up, z) + prod(b.z, vp, z), prod(b.z, up, z) - prod(b.y, vp, z), 1.0);
      m = 5u;
    } else {
      jac = array<f32, 5>(b.y, b.z, 1.0, 0.0, 0.0);
    }
    var k = 0u;
    for (var a = 0u; a < m; a++) {
      let wa = prod(jac[a], wt, z);
      for (var c = a; c < m; c++) {
        mine[k] = mine[k] + prod(wa, jac[c], z);
        k++;
      }
      mine[15u + a] = mine[15u + a] + prod(wa, r, z);
    }
  }
  }
  for (var k = 0u; k < 20u; k++) { acc[li][k] = mine[k]; }
  workgroupBarrier();
  for (var s = LANES / 2u; s > 0u; s = s / 2u) {
    if (li < s) {
      for (var k = 0u; k < 20u; k++) { acc[li][k] = acc[li][k] + acc[li + s][k]; }
    }
    workgroupBarrier();
  }
  if (li < 20u) { partial[(wg.y * call.blocks + wg.x + iter.first) * 20u + li] = acc[0][li]; }
}

// a workgroup a job: each of 20 invocations adds one sum over the blocks in order, then the first solves
var<workgroup> totals: array<f32, 20>;

@compute @workgroup_size(32)
fn solve(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wg.x;
  if (li < 20u) {
    var s = 0.0;
    for (var b = 0u; b < call.blocks; b++) { s = s + partial[(j * call.blocks + b) * 20u + li]; }
    totals[li] = s;
  }
  workgroupBarrier();
  if (li != 0u) { return; }
  let z = call.zero;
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
  var mean = 0.0;
  for (var a = 0u; a < m; a++) { mean = mean + hs[a][a]; }
  mean = mean / f32(m);
  let add = prod(call.damp, mean, z) + call.tiny;
  var d: array<f32, 5>;
  var g: array<f32, 5>;
  for (var a = 0u; a < m; a++) {
    hs[a][a] = hs[a][a] + add;
    d[a] = 1.0 / sqrt(hs[a][a]);
    g[a] = t[15u + a] * d[a];
  }
  for (var a = 0u; a < m; a++) {
    for (var c = 0u; c < m; c++) { hs[a][c] = hs[a][c] * d[a] * d[c]; }
  }
  // Cholesky: hs = L L^T, L in place in the lower triangle
  for (var c = 0u; c < m; c++) {
    var s = hs[c][c];
    for (var e = 0u; e < c; e++) { s = s - hs[c][e] * hs[c][e]; }
    let l = sqrt(max(s, 1e-30));
    hs[c][c] = l;
    for (var a = c + 1u; a < m; a++) {
      var v = hs[a][c];
      for (var e = 0u; e < c; e++) { v = v - hs[a][e] * hs[c][e]; }
      hs[a][c] = v / l;
    }
  }
  var y: array<f32, 5>;
  for (var a = 0u; a < m; a++) {
    var v = g[a];
    for (var e = 0u; e < a; e++) { v = v - hs[a][e] * y[e]; }
    y[a] = v / hs[a][a];
  }
  var step: array<f32, 5>;
  for (var ai = 0u; ai < m; ai++) {
    let a = m - 1u - ai;
    var v = y[a];
    for (var e = a + 1u; e < m; e++) { v = v - hs[e][a] * step[e]; }
    step[a] = v / hs[a][a];
  }
  for (var a = 0u; a < m; a++) { step[a] = -step[a] * d[a]; }
  var job = current(j);
  let q0 = step[0] * call.invS;
  let q1 = step[1] * call.invS;
  if (call.model == 1u) {
    let e = 1.0 + step[2] * call.invS;
    let r = step[3] * call.invS;
    let a = job.six0.x; let b = job.six0.y; let tx = job.six0.z; let c = job.six0.w; let dd = job.six1.x; let ty = job.six1.y;
    job.six0 = vec4f(e * a - r * c, e * b - r * dd, (e * tx - r * ty) + q0, r * a + e * c);
    job.six1 = vec4f(r * b + e * dd, (r * tx + e * ty) + q1, job.six1.z + step[4], job.six1.w);
  } else {
    job.six0.z = job.six0.z + q0;
    job.six1.y = job.six1.y + q1;
    job.six1.z = job.six1.z + step[2];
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
  var any = 0u;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let px = i32(g.x) + dx;
      let py = i32(g.y) + dy;
      if (px >= 0 && px < i32(call.w) && py >= 0 && py < i32(call.h)) { any = any | mask[u32(py) * call.w + u32(px)]; }
    }
  }
  if ((any & unite.bits) != 0u) { marks[g.y * call.w + g.x] = 1u; }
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
  if (g.x >= call.jobs) { return; }
  let k = which[g.x] & 0xffffu;
  let s1 = cands[2u * k + 1u];
  jobs[g.x] = Job(cands[2u * k], vec4f(s1.x, s1.y, 0.0, f32(which[g.x] >> 16u)));
}

@compute @workgroup_size(64)
fn store(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= call.jobs) { return; }
  let k = which[g.x] & 0xffffu;
  let s1 = cands[2u * k + 1u];
  cands[2u * k] = jobs[g.x].six0;
  cands[2u * k + 1u] = vec4f(jobs[g.x].six1.x, jobs[g.x].six1.y, s1.z, s1.w);
}
