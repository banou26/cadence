// The tracks' measurements (tracks._align for _measure, _refined and _search at 2d1ec49; link2, analysis1 spec 2.3,
// slice 4). The contract: out/agents/link2/browser.md. Gauss-Newton as the reference makes each step: the places in
// float32 from the float32 of its double matrix (each product and sum rounded alone: torch's elementwise kernels),
// normalized and unnormalized as grid_sample does (sx * 2 * f32(1 / (w - 1)) - 1, then ((g + 1) / 2) (w - 1)), the
// stack (b and its central differences) read bicubic with the taps clipped to the map, the Geman-McClure weight with
// the loss scale's reciprocal made in doubles, the jacobian of a translation or a similarity about the map's centre,
// and the normal matrix and right side summed in float32. The GPU adds the block sums in order, solves, and
// updates the matrix in double-float. normal.wgsl also supplies the seed alignment's cubic weights and tap order.
// Then the chosen points: the union over a call's jobs of where a job's weight is over 0.05, in raster order, every
// k-th, k = max(1, union / 65536) (the reference's `at`).

struct Call {
  w: u32, h: u32, model: u32, jobs: u32,      // the level's size; 0 translation, 1 similarity; jobs of the call
  cx: f32, cy: f32, invS: f32, zero: f32,     // its centre, f32(1 / s) (s = max(w, h) / 2), 0 (not foldable)
  inv1: f32, inv2: f32, w1: f32, h1: f32,     // f32(1 / (w - 1)), f32(1 / (h - 1)), w - 1, h - 1
  cell: u32, cols: u32,                       // common weight cell width and cells per row
}
// a job: its matrix (f32 of the double), its offset, the loss scale's reciprocal, its weight map (offset, width, factor)
struct Job { m0: vec4f, m1: vec4f, m2: vec4f, wOff: u32, wW: u32, wF: u32, aOff: u32, bOff: u32, p0: u32, p1: u32, p2: u32 }   // m0..m2: 9 entries, offset, inv, -; its maps' offsets in la, lb

@group(0) @binding(0) var<uniform> call: Call;
@group(0) @binding(1) var<storage, read> la: array<f32>;            // A at the level, w x h
@group(0) @binding(2) var<storage, read> lb: array<f32>;            // B at the level
@group(0) @binding(3) var<storage, read_write> chosen: array<u32>;  // the chosen points, flat indices
@group(0) @binding(4) var<storage, read> jobs: array<Job>;
@group(0) @binding(5) var<storage, read> wmaps: array<f32>;         // the jobs' weight maps
@group(0) @binding(6) var<storage, read_write> partial: array<f32>; // job, block, 20 sums
@group(0) @binding(7) var<storage, read_write> head: array<u32>;    // union, k, length
@group(0) @binding(8) var<storage, read_write> marks: array<u32>;   // the union, a point
@group(0) @binding(9) var<storage, read_write> rows: array<u32>;    // a row's count, then where it starts

fn entryOf(j: Job, k: u32) -> f32 {
  if (k < 4u) { return j.m0[k]; }
  if (k < 8u) { return j.m1[k - 4u]; }
  return j.m2[0];
}

fn weightAt(j: Job, x: u32, y: u32) -> f32 {
  return wmaps[j.wOff + (y / j.wF) * j.wW + x / j.wF];
}

// the three channels of the stack at a pixel already clipped: B, (B[x+1] - B[x-1]) / 2 and (B[y+1] - B[y-1]) / 2,
// 0 on the first and last column (row)
fn stackAt(o: u32, x: i32, y: i32) -> vec3f {
  let w = i32(call.w);
  let h = i32(call.h);
  let cx = clamp(x, 0, w - 1);
  let cy = clamp(y, 0, h - 1);
  let v = lb[o + u32(cy) * call.w + u32(cx)];
  let z = call.zero;
  var dx = 0.0;
  if (cx > 0 && cx < w - 1) { dx = pmul(padd(lb[o + u32(cy) * call.w + u32(cx + 1)], -lb[o + u32(cy) * call.w + u32(cx - 1)], z), 0.5, z); }
  var dy = 0.0;
  if (cy > 0 && cy < h - 1) { dy = pmul(padd(lb[o + u32(cy + 1) * call.w + u32(cx)], -lb[o + u32(cy - 1) * call.w + u32(cx)], z), 0.5, z); }
  return vec3f(v, dx, dy);
}

// the three channels read bicubic at (sx, sy): four rows first, then the column; taps clipped to the map; each sum
// left to right as before
fn bicubic(o: u32, sx: f32, sy: f32) -> vec3f {
  let z = call.zero;
  let x0 = floor(sx);
  let y0 = floor(sy);
  let wx = weights(padd(sx, -x0, z), z);
  let wy = weights(padd(sy, -y0, z), z);
  let ix = i32(x0);
  let iy = i32(y0);
  var rows: array<vec3f, 4>;
  for (var r = 0; r < 4; r++) {
    rows[r] = add3(add3(add3(mul3(stackAt(o, ix - 1, iy - 1 + r), wx.x, z), mul3(stackAt(o, ix, iy - 1 + r), wx.y, z), z),
      mul3(stackAt(o, ix + 1, iy - 1 + r), wx.z, z), z), mul3(stackAt(o, ix + 2, iy - 1 + r), wx.w, z), z);
  }
  return add3(add3(add3(mul3(rows[0], wy.x, z), mul3(rows[1], wy.y, z), z), mul3(rows[2], wy.z, z), z), mul3(rows[3], wy.w, z), z);
}

// a block of 1024 chosen points (8 an invocation, in order) for job wg.y: the upper triangle of the normal matrix
// (15) and the right side (5)
// (link3) the first job and the first block of a dispatch: on a slow card a step's sums go a quarter of a job a submit
// (the AMD part: up to 96 ms a job at full size)
@group(0) @binding(14) var<uniform> part: vec4u;

@compute @workgroup_size(128)
fn sums(@builtin(workgroup_id) wg0: vec3u, @builtin(local_invocation_index) li: u32) {
  let wg = vec3u(wg0.x + part.y, wg0.y + part.x, wg0.z);
  let job = jobs[wg.y];
  let z = call.zero;
  let n = head[2];
  var mine: NormalSums;
  for (var e = 0u; e < PER; e++) {
    let i = (wg.x * LANES + li) * PER + e;
    if (i < n) {
      let p = chosen[i];
      let xi = p % call.w;
      let yi = p / call.w;
      let weight = weightAt(job, xi, yi);
      if (weight == 0.0) { continue; }
      let x = wholeP(xi, z);
      let y = wholeP(yi, z);
      let d = padd(padd(pmul(entryOf(job, 6u), x, z), pmul(entryOf(job, 7u), y, z), z), entryOf(job, 8u), z);
      let sx = divCR(padd(padd(pmul(entryOf(job, 0u), x, z), pmul(entryOf(job, 1u), y, z), z), entryOf(job, 2u), z), d, z);
      let sy = divCR(padd(padd(pmul(entryOf(job, 3u), x, z), pmul(entryOf(job, 4u), y, z), z), entryOf(job, 5u), z), d, z);
      let gx = padd(pmul(pmul(sx, 2.0, z), call.inv1, z), -1.0, z);
      let gy = padd(pmul(pmul(sy, 2.0, z), call.inv2, z), -1.0, z);
      let ix = pmul(pmul(padd(gx, 1.0, z), 0.5, z), call.w1, z);
      let iy = pmul(pmul(padd(gy, 1.0, z), 0.5, z), call.h1, z);
      let b = bicubic(job.bOff, ix, iy);
      let valid = sx >= 0.0 && sx <= call.w1 && sy >= 0.0 && sy <= call.h1;
      let r = padd(padd(b.x, job.m2.y, z), -la[job.aOff + p], z);
      let q = pmul(r, job.m2.z, z);
      let g = padd(1.0, pmul(q, q, z), z);
      let wt = divCR(select(0.0, weight, valid), pmul(g, g, z), z);
      if (call.model == 1u) {
        let up = pmul(padd(sx, -call.cx, z), call.invS, z);
        let vp = pmul(padd(sy, -call.cy, z), call.invS, z);
        addSimilarity(&mine, b.y, b.z, up, vp, wt, r, z);
      } else {
        addTranslation(&mine, b.y, b.z, wt, r, z);
      }
    }
  }
  writeNormal(mine, li, (wg.y * 128u + wg.x) * 20u, z);
}

// the union of the call's jobs: where any job's weight is over 0.05
@compute @workgroup_size(16, 16)
fn unite(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= call.cols || g.y * call.cell >= call.h) { return; }
  var any = 0u;
  for (var j = 0u; j < call.jobs; j++) {
    if (weightAt(jobs[j], g.x * call.cell, g.y * call.cell) > 0.05) { any = 1u; break; }
  }
  marks[g.y * call.cols + g.x] = any;
}

// (link3) a row in SEGS segments, a thread a segment (a thread a row of 1920 took the AMD part about 100 ms with listRows)
const SEGS: u32 = 16u;

@compute @workgroup_size(64)
fn rowCounts(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= call.h * SEGS) { return; }
  let y = g.x / SEGS;
  let width = (call.cols + SEGS - 1u) / SEGS;
  let row = (y / call.cell) * call.cols;
  let x0 = (g.x % SEGS) * width;
  var c = 0u;
  for (var x = x0; x < min(x0 + width, call.cols); x++) { c += marks[row + x]; }
  rows[g.x] = c * call.cell;
}

// a row's segments' starts within the row, and the row's count (a thread a row)
@compute @workgroup_size(64)
fn rowScan(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= call.h) { return; }
  let n = call.h * SEGS;
  var total = 0u;
  for (var k = 0u; k < SEGS; k++) {
    rows[n + g.x * SEGS + k] = total;
    total += rows[g.x * SEGS + k];
  }
  rows[2u * n + g.x] = total;
}

// the rows' starts, in order (one thread over the rows)
@compute @workgroup_size(1)
fn scan() {
  let n = call.h * SEGS;
  var total = 0u;
  for (var y = 0u; y < call.h; y++) {
    rows[2u * n + call.h + y] = total;
    total += rows[2u * n + y];
  }
  let k = max(1u, total / 65536u);
  head[0] = total;
  head[1] = k;
  head[2] = (total + k - 1u) / k;
}

@compute @workgroup_size(64)
fn listRows(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= call.h * SEGS) { return; }
  let y = g.x / SEGS;
  let width = (call.cols + SEGS - 1u) / SEGS;
  let row = (y / call.cell) * call.cols;
  let x0 = (g.x % SEGS) * width;
  let k = max(1u, head[1]);
  let n = call.h * SEGS;
  var rank = rows[2u * n + call.h + y] + rows[n + g.x];
  // Each selected cell contributes consecutive points of the original
  // raster row. Keep exactly the multiples of k in this interval of ranks.
  var dest = (rank + k - 1u) / k;
  for (var x = x0; x < min(x0 + width, call.cols); x++) {
    if (marks[row + x] == 1u) {
      let p = y * call.w + x * call.cell;
      while (dest * k < rank + call.cell) {
        chosen[dest] = p + (dest * k - rank);
        dest++;
      }
      rank += call.cell;
    }
  }
}

// ---- (link3) Gauss-Newton on the card: each step's solve and update where the sums are, so that an alignment reads
// back once (its matrices at the end), not once a step. The host's arithmetic in doubles (link2's: the workgroups'
// sums added in order, the damping 1e-6 of the diagonal's mean plus 1e-12, Gaussian elimination with partial pivoting,
// the step's matrix c d c^-1 times the matrix) made in double-float: f32 pairs of hi + lo, about 48 bits, each
// operation rounded through the barrier in double.wgsl. The next step reads the matrix's high parts
// and the offset rounded to f32 after adding the high part of the step.

fn dfAbs(a: Two) -> Two {
  if (a.hi < 0.0 || (a.hi == 0.0 && a.lo < 0.0)) { return dfNeg(a); }
  return a;
}
fn dfGt(a: Two, b: Two) -> bool { return a.hi > b.hi || (a.hi == b.hi && a.lo > b.lo); }

struct Next { inv: f32, p0: f32, p1: f32, p2: f32 }   // the next step's f32(1 / c)
@group(0) @binding(10) var<storage, read_write> jobsRW: array<Job>;
@group(0) @binding(11) var<storage, read_write> state: array<f32>;   // 9 scaled hi, 9 scaled lo, brightness offset, inverse scale
@group(0) @binding(12) var<storage, read> consts: array<f32>;       // c, c^-1 (9 hi, 9 lo each), 1e-6, 1e-12 (hi, lo), s
@group(0) @binding(13) var<uniform> next: Next;

fn constant(at: u32, k: u32) -> Two { return Two(consts[at + k], consts[at + 9u + k]); }
fn product3(a: array<Two, 9>, b: array<Two, 9>) -> array<Two, 9> {
  let z = call.zero;
  var r: array<Two, 9>;
  for (var i = 0u; i < 3u; i++) {
    for (var j = 0u; j < 3u; j++) {
      r[3u * i + j] = dfAdd(dfAdd(dfMul(a[3u * i], b[j], z), dfMul(a[3u * i + 1u], b[3u + j], z), z), dfMul(a[3u * i + 2u], b[6u + j], z), z);
    }
  }
  return r;
}

var<workgroup> total: array<Two, 20>;

// one workgroup a job (wg.x): the 128 workgroups' sums of its step added, the step solved, its matrix and offset
// updated (state) and written for the next step's sums (jobsRW)
@compute @workgroup_size(32)
fn step(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let z = call.zero;
  let j = wg.x;
  if (li < 20u) {
    var s = Two(z, z);
    for (var b = 0u; b < 128u; b++) { s = dfAdd(s, Two(partial[(j * 128u + b) * 20u + li], z), z); }
    total[li] = s;
  }
  workgroupBarrier();
  if (li != 0u) { return; }
  let n = select(3u, 5u, call.model == 1u);
  var a: array<array<Two, 6>, 5>;
  var k = 0u;
  for (var r = 0u; r < n; r++) {
    for (var c = r; c < n; c++) {
      a[r][c] = total[k];
      a[c][r] = total[k];
      k++;
    }
    a[r][n] = total[15u + r];
  }
  var mean = Two(z, z);
  for (var r = 0u; r < n; r++) { mean = dfAdd(mean, a[r][r], z); }
  mean = dfDiv(mean, Two(wholeP(n, z), z), z);
  let eps = dfAdd(dfMul(Two(consts[36], consts[37]), mean, z), Two(consts[38], consts[39]), z);
  for (var r = 0u; r < n; r++) { a[r][r] = dfAdd(a[r][r], eps, z); }
  // Gaussian elimination with partial pivoting (chains.ts `solve`, in doubles there)
  for (var c = 0u; c < n; c++) {
    var p = c;
    for (var r = c + 1u; r < n; r++) { if (dfGt(dfAbs(a[r][c]), dfAbs(a[p][c]))) { p = r; } }
    let row = a[c];
    a[c] = a[p];
    a[p] = row;
    for (var r = c + 1u; r < n; r++) {
      let f = dfDiv(a[r][c], a[c][c], z);
      for (var q = c; q <= n; q++) { a[r][q] = dfSub(a[r][q], dfMul(f, a[c][q], z), z); }
    }
  }
  var x: array<Two, 5>;
  for (var i = 0u; i < n; i++) {
    let r = n - 1u - i;
    var s = a[r][n];
    for (var q = r + 1u; q < n; q++) { s = dfSub(s, dfMul(a[r][q], x[q], z), z); }
    x[r] = dfDiv(s, a[r][r], z);
  }
  // the step's matrix about the map's centre (tracks._update): d of v = -x / s, then c d c^-1
  let sc = Two(consts[40], z);
  var d: array<Two, 9>;
  for (var i = 0u; i < 9u; i++) { d[i] = Two(select(z, 1.0, i == 0u || i == 4u || i == 8u), z); }
  d[2] = dfDiv(dfNeg(x[0]), sc, z);
  d[5] = dfDiv(dfNeg(x[1]), sc, z);
  if (n == 5u) {
    let scale = dfDiv(dfNeg(x[2]), sc, z);
    let t = dfDiv(dfNeg(x[3]), sc, z);
    d[0] = dfAdd(Two(1.0, z), scale, z);
    d[4] = d[0];
    d[1] = dfNeg(t);
    d[3] = t;
  }
  var cm: array<Two, 9>;
  var ci: array<Two, 9>;
  var m: array<Two, 9>;
  for (var i = 0u; i < 9u; i++) {
    cm[i] = constant(0u, i);
    ci[i] = constant(18u, i);
    m[i] = Two(state[20u * j + i], state[20u * j + 9u + i]);
  }
  m = product3(product3(product3(cm, d), ci), m);
  let restore = state[20u * j + 19u];
  let off = padd(state[20u * j + 18u], -x[n - 1u].hi, z);
  for (var i = 0u; i < 9u; i++) {
    state[20u * j + i] = m[i].hi;
    state[20u * j + 9u + i] = m[i].lo;
    m[i].hi = pmul(m[i].hi, restore, z);
  }
  state[20u * j + 18u] = off;
  var job = jobsRW[j];
  job.m0 = vec4f(m[0].hi, m[1].hi, m[2].hi, m[3].hi);
  job.m1 = vec4f(m[4].hi, m[5].hi, m[6].hi, m[7].hi);
  job.m2 = vec4f(m[8].hi, off, next.inv, job.m2.w);
  jobsRW[j] = job;
}
