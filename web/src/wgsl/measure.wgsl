// The tracks' measurements (tracks._align for _measure, _refined and _search at 2d1ec49; link2, analysis1 spec 2.3,
// slice 4). The contract: out/agents/link2/browser.md. Gauss-Newton as the reference makes each step: the places in
// float32 from the float32 of its double matrix (each product and sum rounded alone: torch's elementwise kernels),
// normalized and unnormalized as grid_sample does (sx * 2 * f32(1 / (w - 1)) - 1, then ((g + 1) / 2) (w - 1)), the
// stack (b and its central differences) read bicubic with the taps clipped to the map, the Geman-McClure weight with
// the loss scale's reciprocal made in doubles, the jacobian of a translation or a similarity about the map's centre,
// and the normal matrix and right side summed in float32 a workgroup (the host adds the workgroups in doubles, solves
// in doubles and updates the double matrix: torch's sums are cuBLAS's own order, not reproducible).
// Then the chosen points: the union over a call's jobs of where a job's weight is over 0.05, in raster order, every
// k-th, k = max(1, union / 65536) (the reference's `at`).

const LANES: u32 = 128u;
const PER: u32 = 8u;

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

// b and its central differences at a pixel already clipped: (B[x+1] - B[x-1]) / 2, 0 on the first and last column
fn stackAt(o: u32, x: i32, y: i32) -> vec3f {
  let w = i32(call.w);
  let h = i32(call.h);
  let cx = clamp(x, 0, w - 1);
  let cy = clamp(y, 0, h - 1);
  let v = lb[o + u32(cy) * call.w + u32(cx)];
  var dx = 0.0;
  if (cx > 0 && cx < w - 1) { dx = (lb[o + u32(cy) * call.w + u32(cx + 1)] - lb[o + u32(cy) * call.w + u32(cx - 1)]) * 0.5; }
  var dy = 0.0;
  if (cy > 0 && cy < h - 1) { dy = (lb[o + u32(cy + 1) * call.w + u32(cx)] - lb[o + u32(cy - 1) * call.w + u32(cx)]) * 0.5; }
  return vec3f(v, dx, dy);
}

// torch's cubic convolution coefficients (A = -0.75) at t
fn cubic(t: f32) -> vec4f {
  let a = -0.75;
  let x1 = t + 1.0;
  let x2 = 1.0 - t;
  let x3 = 2.0 - t;
  return vec4f(((a * x1 - 5.0 * a) * x1 + 8.0 * a) * x1 - 4.0 * a, ((a + 2.0) * t - (a + 3.0)) * t * t + 1.0,
    ((a + 2.0) * x2 - (a + 3.0)) * x2 * x2 + 1.0, ((a * x3 - 5.0 * a) * x3 + 8.0 * a) * x3 - 4.0 * a);
}

// grid_sample bicubic, border: four rows by the x coefficients, then the column by the y ones
fn bicubic(o: u32, ix: f32, iy: f32) -> vec3f {
  let x0 = floor(ix);
  let y0 = floor(iy);
  let wx = cubic(ix - x0);
  let wy = cubic(iy - y0);
  let px = i32(x0);
  let py = i32(y0);
  var r: array<vec3f, 4>;
  for (var k = 0; k < 4; k++) {
    r[k] = stackAt(o, px - 1, py - 1 + k) * wx.x + stackAt(o, px, py - 1 + k) * wx.y + stackAt(o, px + 1, py - 1 + k) * wx.z + stackAt(o, px + 2, py - 1 + k) * wx.w;
  }
  return r[0] * wy.x + r[1] * wy.y + r[2] * wy.z + r[3] * wy.w;
}

var<workgroup> acc: array<array<f32, 20>, 128>;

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
  var mine: array<f32, 20>;
  for (var k = 0u; k < 20u; k++) { mine[k] = 0.0; }
  for (var e = 0u; e < PER; e++) {
    let i = (wg.x * LANES + li) * PER + e;
    if (i < n) {
      let p = chosen[i];
      let xi = p % call.w;
      let yi = p / call.w;
      let x = f32(xi);
      let y = f32(yi);
      let d = (prod(entryOf(job, 6u), x, z) + prod(entryOf(job, 7u), y, z)) + entryOf(job, 8u);
      let sx = div((prod(entryOf(job, 0u), x, z) + prod(entryOf(job, 1u), y, z)) + entryOf(job, 2u), d);
      let sy = div((prod(entryOf(job, 3u), x, z) + prod(entryOf(job, 4u), y, z)) + entryOf(job, 5u), d);
      let gx = prod(sx * 2.0, call.inv1, z) - 1.0;
      let gy = prod(sy * 2.0, call.inv2, z) - 1.0;
      let ix = prod((gx + 1.0) * 0.5, call.w1, z);
      let iy = prod((gy + 1.0) * 0.5, call.h1, z);
      let b = bicubic(job.bOff, ix, iy);
      let valid = sx >= 0.0 && sx <= call.w1 && sy >= 0.0 && sy <= call.h1;
      let r = (b.x + job.m2.y) - la[job.aOff + p];
      let q = prod(r, job.m2.z, z);
      let g = 1.0 + prod(q, q, z);
      let wt = div(select(0.0, weightAt(job, xi, yi), valid), prod(g, g, z));
      var jac: array<f32, 5>;
      var m = 3u;
      if (call.model == 1u) {
        let xn = prod(sx - call.cx, call.invS, z);
        let yn = prod(sy - call.cy, call.invS, z);
        jac = array<f32, 5>(b.y, b.z, prod(b.y, xn, z) + prod(b.z, yn, z), prod(b.z, xn, z) - prod(b.y, yn, z), 1.0);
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
  if (li < 20u) { partial[(wg.y * 128u + wg.x) * 20u + li] = acc[0][li]; }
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
// difference whose rounding error the next operation reads passed through `opaque` (its bits XOR a uniform 0), as
// link1's vote.wgsl does against the two drivers. The float32 matrix the next step reads is the hi of each entry (the
// f32 nearest the double), its offset f32(offset + f32(step)).

struct DF { hi: f32, lo: f32 }

fn opaque(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ bitcast<u32>(call.zero)); }
fn twoSum(a: f32, b: f32) -> DF {
  let s = opaque(a + b);
  let v = opaque(s - a);
  return DF(s, opaque(a - opaque(s - v)) + opaque(b - v));
}
fn fastTwoSum(a: f32, b: f32) -> DF {
  let s = opaque(a + b);
  return DF(s, b - opaque(s - a));
}
fn dfAdd(a: DF, b: DF) -> DF {
  let s = twoSum(a.hi, b.hi);
  let t = twoSum(a.lo, b.lo);
  let u = fastTwoSum(s.hi, s.lo + t.hi);
  return fastTwoSum(u.hi, u.lo + t.lo);
}
fn dfNeg(a: DF) -> DF { return DF(-a.hi, -a.lo); }
fn dfSub(a: DF, b: DF) -> DF { return dfAdd(a, dfNeg(b)); }
fn split(a: f32) -> DF {
  let c = opaque(4097.0 * a);
  let hi = opaque(c - opaque(c - a));
  return DF(hi, opaque(a - hi));
}
fn twoProd(a: f32, b: f32) -> DF {
  let p = opaque(prod(a, b, call.zero));
  let x = split(a);
  let y = split(b);
  let e = opaque(opaque(opaque(opaque(x.hi * y.hi) - p) + opaque(x.hi * y.lo)) + opaque(x.lo * y.hi)) + opaque(x.lo * y.lo);
  return DF(p, e);
}
fn dfMul(a: DF, b: DF) -> DF {
  let t = twoProd(a.hi, b.hi);
  return fastTwoSum(t.hi, opaque(t.lo + opaque(opaque(a.hi * b.lo) + opaque(a.lo * b.hi))));
}
fn dfMulF(a: DF, b: f32) -> DF {
  let t = twoProd(a.hi, b);
  return fastTwoSum(t.hi, opaque(t.lo + opaque(a.lo * b)));
}
fn dfDiv(a: DF, b: DF) -> DF {
  let q1 = a.hi / b.hi;
  let r1 = dfAdd(a, dfNeg(dfMulF(b, q1)));
  let q2 = r1.hi / b.hi;
  let r2 = dfAdd(r1, dfNeg(dfMulF(b, q2)));
  let q3 = r2.hi / b.hi;
  let q = dfAdd(fastTwoSum(q1, q2), DF(q3, 0.0));
  let r3 = dfAdd(a, dfNeg(dfMul(b, q)));
  return dfAdd(q, DF(r3.hi / b.hi, 0.0));
}
fn dfAbs(a: DF) -> DF {
  if (a.hi < 0.0 || (a.hi == 0.0 && a.lo < 0.0)) { return dfNeg(a); }
  return a;
}
fn dfGt(a: DF, b: DF) -> bool { return a.hi > b.hi || (a.hi == b.hi && a.lo > b.lo); }

struct Next { inv: f32, p0: f32, p1: f32, p2: f32 }   // the next step's f32(1 / c)
@group(0) @binding(10) var<storage, read_write> jobsRW: array<Job>;
@group(0) @binding(11) var<storage, read_write> state: array<f32>;   // a job (20 floats): 9 hi, 9 lo, its offset, -
@group(0) @binding(12) var<storage, read> consts: array<f32>;       // c, c^-1 (9 hi, 9 lo each), 1e-6, 1e-12 (hi, lo), s
@group(0) @binding(13) var<uniform> next: Next;

fn constant(at: u32, k: u32) -> DF { return DF(consts[at + k], consts[at + 9u + k]); }
fn mul3(a: array<DF, 9>, b: array<DF, 9>) -> array<DF, 9> {
  var r: array<DF, 9>;
  for (var i = 0u; i < 3u; i++) {
    for (var j = 0u; j < 3u; j++) {
      r[3u * i + j] = dfAdd(dfAdd(dfMul(a[3u * i], b[j]), dfMul(a[3u * i + 1u], b[3u + j])), dfMul(a[3u * i + 2u], b[6u + j]));
    }
  }
  return r;
}

var<workgroup> total: array<DF, 20>;

// one workgroup a job (wg.x): the 128 workgroups' sums of its step added, the step solved, its matrix and offset
// updated (state) and written for the next step's sums (jobsRW)
@compute @workgroup_size(32)
fn step(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wg.x;
  if (li < 20u) {
    var s = DF(0.0, 0.0);
    for (var b = 0u; b < 128u; b++) { s = dfAdd(s, DF(partial[(j * 128u + b) * 20u + li], 0.0)); }
    total[li] = s;
  }
  workgroupBarrier();
  if (li != 0u) { return; }
  let n = select(3u, 5u, call.model == 1u);
  var a: array<array<DF, 6>, 5>;
  var k = 0u;
  for (var r = 0u; r < n; r++) {
    for (var c = r; c < n; c++) {
      a[r][c] = total[k];
      a[c][r] = total[k];
      k++;
    }
    a[r][n] = total[15u + r];
  }
  var mean = DF(0.0, 0.0);
  for (var r = 0u; r < n; r++) { mean = dfAdd(mean, a[r][r]); }
  mean = dfDiv(mean, DF(f32(n), 0.0));
  let eps = dfAdd(dfMul(DF(consts[36], consts[37]), mean), DF(consts[38], consts[39]));
  for (var r = 0u; r < n; r++) { a[r][r] = dfAdd(a[r][r], eps); }
  // Gaussian elimination with partial pivoting (chains.ts `solve`, in doubles there)
  for (var c = 0u; c < n; c++) {
    var p = c;
    for (var r = c + 1u; r < n; r++) { if (dfGt(dfAbs(a[r][c]), dfAbs(a[p][c]))) { p = r; } }
    let row = a[c];
    a[c] = a[p];
    a[p] = row;
    for (var r = c + 1u; r < n; r++) {
      let f = dfDiv(a[r][c], a[c][c]);
      for (var q = c; q <= n; q++) { a[r][q] = dfSub(a[r][q], dfMul(f, a[c][q])); }
    }
  }
  var x: array<DF, 5>;
  for (var i = 0u; i < n; i++) {
    let r = n - 1u - i;
    var s = a[r][n];
    for (var q = r + 1u; q < n; q++) { s = dfSub(s, dfMul(a[r][q], x[q])); }
    x[r] = dfDiv(s, a[r][r]);
  }
  // the step's matrix about the map's centre (tracks._update): d of v = -x / s, then c d c^-1
  let sc = DF(consts[40], 0.0);
  var d: array<DF, 9>;
  for (var i = 0u; i < 9u; i++) { d[i] = DF(select(0.0, 1.0, i == 0u || i == 4u || i == 8u), 0.0); }
  d[2] = dfDiv(dfNeg(x[0]), sc);
  d[5] = dfDiv(dfNeg(x[1]), sc);
  if (n == 5u) {
    let z = dfDiv(dfNeg(x[2]), sc);
    let t = dfDiv(dfNeg(x[3]), sc);
    d[0] = dfAdd(DF(1.0, 0.0), z);
    d[4] = d[0];
    d[1] = dfNeg(t);
    d[3] = t;
  }
  var cm: array<DF, 9>;
  var ci: array<DF, 9>;
  var m: array<DF, 9>;
  for (var i = 0u; i < 9u; i++) {
    cm[i] = constant(0u, i);
    ci[i] = constant(18u, i);
    m[i] = DF(state[20u * j + i], state[20u * j + 9u + i]);
  }
  m = mul3(mul3(mul3(cm, d), ci), m);
  let off = state[20u * j + 18u] + dfNeg(x[n - 1u]).hi;
  for (var i = 0u; i < 9u; i++) {
    state[20u * j + i] = m[i].hi;
    state[20u * j + 9u + i] = m[i].lo;
  }
  state[20u * j + 18u] = off;
  var job = jobsRW[j];
  job.m0 = vec4f(m[0].hi, m[1].hi, m[2].hi, m[3].hi);
  job.m1 = vec4f(m[4].hi, m[5].hi, m[6].hi, m[7].hi);
  job.m2 = vec4f(m[8].hi, off, next.inv, job.m2.w);
  jobsRW[j] = job;
}
