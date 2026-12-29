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

struct Call {
  w: u32, h: u32, model: u32, jobs: u32,      // the level's size; 0 translation, 1 similarity; jobs of the call
  cx: f32, cy: f32, invS: f32, zero: f32,     // its centre, f32(1 / s) (s = max(w, h) / 2), 0 (not foldable)
  inv1: f32, inv2: f32, w1: f32, h1: f32,     // f32(1 / (w - 1)), f32(1 / (h - 1)), w - 1, h - 1
  cell: u32, cols: u32,                       // common weight cell width and cells per row
}
// a job: its matrix (f32 of the double), its offset, the loss scale's reciprocal, its weight map (offset, width, factor)
struct Job { m0: vec4f, m1: vec4f, m2: vec4f, wOff: u32, wW: u32, wF: u32, aOff: u32, bOff: u32, p0: u32, p1: u32, p2: u32 }   // m0..m2 hold the matrix, brightness offset and inverse loss scale.

@group(0) @binding(0) var<uniform> call: Call;
@group(0) @binding(1) var<storage, read> la: array<f32>;            // A at the level in listRows, its chosen samples in sums
@group(0) @binding(2) var<storage, read> lb: array<f32>;            // B at the level
@group(0) @binding(3) var<storage, read_write> chosen: array<u32>;  // the chosen points, flat indices
@group(0) @binding(4) var<storage, read> jobs: array<Job>;
@group(0) @binding(5) var<storage, read> wmaps: array<f32>;         // the jobs' weight maps
@group(0) @binding(6) var<storage, read_write> partial: array<f32>; // job, block, 20 sums
@group(0) @binding(7) var<storage, read_write> head: array<u32>;    // union, k, length
@group(0) @binding(8) var<storage, read_write> marks: array<u32>;   // the union, a point
@group(0) @binding(9) var<storage, read_write> rows: array<u32>;    // segment offsets, row counts, starting ranks and stride

// The first picture stays fixed through the fit. Gather its luma in the same order
// as the chosen points, once for each job. At full size these reads can be 31 pixels apart.
@group(0) @binding(15) var<storage, read_write> samples: array<f32>;
@group(0) @binding(16) var<storage, read> second: array<f32>;
@group(0) @binding(17) var<storage, read> third: array<f32>;
@group(0) @binding(18) var<storage, read> fourth: array<f32>;

fn entryOf(j: Job, k: u32) -> f32 {
  if (k < 4u) { return j.m0[k]; }
  if (k < 8u) { return j.m1[k - 4u]; }
  return j.m2[0];
}

fn weightAt(j: Job, x: u32, y: u32) -> f32 {
  return wmaps[j.wOff + (y / j.wF) * j.wW + x / j.wF];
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

// four taps (a value, its two differences) by the x coefficients, from the left, each product after the first fused
fn rowOf(v: vec4f, dx: vec4f, dy: vec4f, w: vec4f) -> vec3f {
  return fma(vec3f(v.w, dx.w, dy.w), vec3f(w.w), fma(vec3f(v.z, dx.z, dy.z), vec3f(w.z),
    fma(vec3f(v.y, dx.y, dy.y), vec3f(w.y), vec3f(v.x, dx.x, dy.x) * w.x)));
}
// half the difference of the pixels on either side, 0 where there is none
fn across(a: vec4f, b: vec4f, inside: vec4<bool>) -> vec4f { return select(vec4f(0.0), (b - a) * 0.5, inside); }

// grid_sample bicubic, border, of b and its central differences ((B[x+1] - B[x-1]) / 2, 0 on the first and last column,
// and the same down the rows): four rows by the x coefficients, then the column by the y ones. The 16 taps and their
// neighbours are 32 pixels, each loaded once and without a branch: a tap at a time they were 80 loads, and the
// Radeon 890M took nearly twice as long. This kernel is not pinned: a compiler may fuse a sum in the order it likes, and
// it chose by the shape of the loads. The rows' fused steps are named as Apple's and AMD's had chosen them, the column
// is left as it was: the only one of 36 forms that repeats the bits on both. On NVIDIA the last bits of a track moved,
// and no decision of 26 real shots with them (web/NOTES.md, 22 Dec 2026).
fn bicubic(o: u32, ix: f32, iy: f32) -> vec3f {
  let x0 = floor(ix);
  let y0 = floor(iy);
  let wx = cubic(ix - x0);
  let wy = cubic(iy - y0);
  let last = vec2i(i32(call.w), i32(call.h)) - 1;
  let xs = i32(x0) + vec4i(-1, 0, 1, 2);
  let ys = i32(y0) + vec4i(-1, 0, 1, 2);
  let x = vec4u(clamp(xs, vec4i(0), vec4i(last.x)));
  let y = o + vec4u(clamp(ys, vec4i(0), vec4i(last.y))) * call.w;
  // the columns beside the taps, the rows above and below them
  let beside = vec2u(clamp(xs.xw + vec2i(-1, 1), vec2i(0), vec2i(last.x)));
  let around = o + vec2u(clamp(ys.xw + vec2i(-1, 1), vec2i(0), vec2i(last.y))) * call.w;
  let above = vec4f(lb[around.x + x.x], lb[around.x + x.y], lb[around.x + x.z], lb[around.x + x.w]);
  let r0 = vec4f(lb[y.x + x.x], lb[y.x + x.y], lb[y.x + x.z], lb[y.x + x.w]);
  let r1 = vec4f(lb[y.y + x.x], lb[y.y + x.y], lb[y.y + x.z], lb[y.y + x.w]);
  let r2 = vec4f(lb[y.z + x.x], lb[y.z + x.y], lb[y.z + x.z], lb[y.z + x.w]);
  let r3 = vec4f(lb[y.w + x.x], lb[y.w + x.y], lb[y.w + x.z], lb[y.w + x.w]);
  let below = vec4f(lb[around.y + x.x], lb[around.y + x.y], lb[around.y + x.z], lb[around.y + x.w]);
  let left = vec4f(lb[y.x + beside.x], lb[y.y + beside.x], lb[y.z + beside.x], lb[y.w + beside.x]);
  let right = vec4f(lb[y.x + beside.y], lb[y.y + beside.y], lb[y.z + beside.y], lb[y.w + beside.y]);
  // a tap on the map's edge or outside it has no difference
  let inX = (xs > vec4i(0)) & (xs < vec4i(last.x));
  let inY = (ys > vec4i(0)) & (ys < vec4i(last.y));
  let a = rowOf(r0, across(vec4f(left.x, r0.xyz), vec4f(r0.yzw, right.x), inX), across(above, r1, vec4<bool>(inY.x)), wx);
  let b = rowOf(r1, across(vec4f(left.y, r1.xyz), vec4f(r1.yzw, right.y), inX), across(r0, r2, vec4<bool>(inY.y)), wx);
  let c = rowOf(r2, across(vec4f(left.z, r2.xyz), vec4f(r2.yzw, right.z), inX), across(r1, r3, vec4<bool>(inY.z)), wx);
  let d = rowOf(r3, across(vec4f(left.w, r3.xyz), vec4f(r3.yzw, right.w), inX), across(r2, below, vec4<bool>(inY.w)), wx);
  return a * wy.x + b * wy.y + c * wy.z + d * wy.w;
}

// a block of 1024 chosen points (8 an invocation, in order) for job wg.y: the upper triangle of the normal matrix
// (15) and the right side (5)
// (link3) the first job and the first block of a dispatch: on a slow card a step's sums go a quarter of a job a submit
// (the AMD part: up to 96 ms a job at full size)
@group(0) @binding(14) var<uniform> part: vec4u;

// Returning both coordinates early changed the sums on Firefox on Metal. Take
// this shortcut one coordinate at a time. Keep div's tie handling near zero
// where a device can flush the tiny remainder between adjacent floats.
fn quotientOf(x: f32, d: f32) -> f32 {
  if (d == 1.0 && abs(x) > 1e-20) { return x; }
  return div(x, d);
}

// where the job places a point
fn placeOf(job: Job, p: u32, z: f32) -> vec2f {
  let x = f32(p % call.w);
  let y = f32(p / call.w);
  let d = (prod(entryOf(job, 6u), x, z) + prod(entryOf(job, 7u), y, z)) + entryOf(job, 8u);
  return vec2f(quotientOf((prod(entryOf(job, 0u), x, z) + prod(entryOf(job, 1u), y, z)) + entryOf(job, 2u), d),
    quotientOf((prod(entryOf(job, 3u), x, z) + prod(entryOf(job, 4u), y, z)) + entryOf(job, 5u), d));
}

@compute @workgroup_size(128)
fn sums(@builtin(workgroup_id) wg0: vec3u, @builtin(local_invocation_index) li: u32) {
  let wg = vec3u(wg0.x + part.y, wg0.y + part.x, wg0.z);
  let job = jobs[wg.y];
  let z = call.zero;
  let first = wg.x * BLOCK;
  let count = min(BLOCK, head[2] - min(first, head[2]));
  // At full size the points of a row lie 31 pixels apart, but about one under each other: down the block's rows, then.
  if (count > 0u) {
    let span = max(1u, chosen[first + count - 1u] - chosen[first]);
    let across = clamp((count * call.w + span / 2u) / span, 1u, count);
    let down = (count + across - 1u) / across;
    for (var j = li; j < across * down; j += LANES) {
      let k = (j % down) * across + j / down;
      if (k >= count) { continue; }
      let p = chosen[first + k];
      let weight = weightAt(job, p % call.w, p / call.w);
      if (weight == 0.0) { cells[slotOf(k)] = LEFT_OUT; continue; }
      // The whole term is made here, for the column's sum to be fused as in one loop with the additions: finished after the
      // block's memory, AMD's compiler took another order, and in a function of its own Firefox's did on a Mac.
      let s = placeOf(job, p, z);
      let gx = prod(s.x * 2.0, call.inv1, z) - 1.0;
      let gy = prod(s.y * 2.0, call.inv2, z) - 1.0;
      let ix = prod((gx + 1.0) * 0.5, call.w1, z);
      let iy = prod((gy + 1.0) * 0.5, call.h1, z);
      let b = bicubic(job.bOff, ix, iy);
      let valid = s.x >= 0.0 && s.x <= call.w1 && s.y >= 0.0 && s.y <= call.h1;
      let r = (b.x + job.m2.y) - la[wg.y * 131072u + first + k];
      let q = prod(r, job.m2.z, z);
      let g = 1.0 + prod(q, q, z);
      cells[slotOf(k)] = vec4f(b.yz, div(select(0.0, weight, valid), prod(g, g, z)), r);
    }
  }
  workgroupBarrier();
  var mine: NormalSums;
  for (var k = li * PER; k < min(count, li * PER + PER); k++) {
    let t = cells[slotOf(k)];
    if (t.z < 0.0) { continue; }
    if (call.model == 1u) {
      let s = placeOf(job, chosen[first + k], z);
      addSimilarity(&mine, t.x, t.y, prod(s.x - call.cx, call.invS, z), prod(s.y - call.cy, call.invS, z), t.z, t.w, z);
    } else {
      addTranslation(&mine, t.x, t.y, t.z, t.w, z);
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

// Rows of pixels in the same weight cell select the same columns. Four
// grid rows share one group. Each lane counts one of a row's 16 segments.
const SEGS: u32 = 16u;
var<workgroup> segments: array<u32, 64>;

@compute @workgroup_size(64)
fn rowCounts(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = g.x / SEGS;
  let height = call.h / call.cell;
  let width = (call.cols + SEGS - 1u) / SEGS;
  let segment = g.x % SEGS;
  let x0 = segment * width;
  var count = 0u;
  if (y < height) {
    for (var x = x0; x < min(x0 + width, call.cols); x++) { count += marks[y * call.cols + x]; }
  }
  segments[li] = count * call.cell;
  workgroupBarrier();
  if (y >= height) { return; }
  var start = 0u;
  for (var i = li - segment; i < li; i++) { start += segments[i]; }
  rows[g.x] = start;
  if (segment == SEGS - 1u) { rows[height * SEGS + y] = start + segments[li]; }
}

// Each lane scans a contiguous group of grid rows. Count all the pixel
// rows it spans before adding the contributions of preceding lanes.
var<workgroup> totals: array<u32, 64>;

@compute @workgroup_size(64)
fn scan(@builtin(local_invocation_index) li: u32) {
  let height = call.h / call.cell;
  let n = height * SEGS;
  let chunk = (height + 63u) / 64u;
  let begin = li * chunk;
  let end = min(begin + chunk, height);
  var total = 0u;
  for (var y = begin; y < end; y++) {
    rows[n + height + y] = total;
    total += rows[n + y] * call.cell;
  }
  totals[li] = total;
  workgroupBarrier();
  var start = 0u;
  for (var i = 0u; i < li; i++) { start += totals[i]; }
  for (var y = begin; y < end; y++) { rows[n + height + y] += start; }
  if (li == 63u) {
    total += start;
    let k = max(1u, total / 65536u);
    head[0] = total;
    head[1] = k;
    // Keep the stride with the ranks so four pictures fit in eight storage bindings.
    rows[n + 2u * height] = k;
    head[2] = (total + k - 1u) / k;
  }
}

@compute @workgroup_size(64)
fn listRows(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= call.h * SEGS) { return; }
  let y = g.x / SEGS;
  let height = call.h / call.cell;
  let grid = y / call.cell;
  let width = (call.cols + SEGS - 1u) / SEGS;
  let row = grid * call.cols;
  let x0 = (g.x % SEGS) * width;
  let n = height * SEGS;
  let k = max(1u, rows[n + 2u * height]);
  var rank = rows[n + height + grid] + rows[n + grid] * (y % call.cell) + rows[grid * SEGS + g.x % SEGS];
  // Each selected cell contributes consecutive points of the original
  // raster row. Keep exactly the multiples of k in this interval of ranks.
  var dest = (rank + k - 1u) / k;
  for (var x = x0; x < min(x0 + width, call.cols); x++) {
    if (marks[row + x] == 1u) {
      let p = y * call.w + x * call.cell;
      while (dest * k < rank + call.cell) {
        let index = p + (dest * k - rank);
        chosen[dest] = index;
        let v = la[index];
        samples[dest] = v;
        if (call.jobs > 1u) { samples[131072u + dest] = second[index]; }
        if (call.jobs > 2u) { samples[2u * 131072u + dest] = third[index]; }
        if (call.jobs > 3u) { samples[3u * 131072u + dest] = fourth[index]; }
        // Larger chunks use a single shared picture.
        for (var j = 4u; j < call.jobs; j++) { samples[j * 131072u + dest] = v; }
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

// c d c^-1 for the translation or similarity d. Both axes have the same scale
// and d has equal diagonal entries. Keep the order of each nonzero product and sum.
fn aboutCentre(d: array<DF, 9>) -> array<DF, 9> {
  let size = constant(0u, 0u);
  let xx = dfMul(size, d[0]);
  let xy = dfMul(size, d[1]);
  let yx = dfMul(size, d[3]);
  let tx = dfAdd(dfMul(size, d[2]), constant(0u, 2u));
  let ty = dfAdd(dfMul(size, d[5]), constant(0u, 5u));
  let inv = constant(18u, 0u);
  let cx = constant(18u, 2u);
  let cy = constant(18u, 5u);
  let scaled = dfMul(xx, inv);
  let offsetX = dfAdd(dfAdd(dfMul(xx, cx), dfMul(xy, cy)), tx);
  let offsetY = dfAdd(dfAdd(dfMul(yx, cx), dfMul(xx, cy)), ty);
  return array<DF, 9>(scaled, dfMul(xy, inv), offsetX, dfMul(yx, inv), scaled, offsetY, DF(0.0, 0.0), DF(0.0, 0.0), DF(1.0, 0.0));
}

var<workgroup> total: array<DF, 20>;
var<workgroup> grid: array<array<DF, 6>, 5>;
var<workgroup> updated: array<DF, 9>;

// one workgroup a job (wg.x): the 128 workgroups' sums of its step added, the step solved, its matrix and offset
// updated (state) and written for the next step's sums (jobsRW)
@compute @workgroup_size(32)
fn step(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wg.x;
  if (li < 20u) {
    var s = DF(0.0, 0.0);
    let blocks = min(128u, (head[2] + BLOCK - 1u) / BLOCK);
    // Read four blocks together but add them in raster order.
    var row = 0u;
    while (row + 4u <= blocks) {
      let at = (j * 128u + row) * 20u + li;
      let a0 = partial[at + 0u];
      let a1 = partial[at + 20u];
      let a2 = partial[at + 40u];
      let a3 = partial[at + 60u];
      s = dfAdd(s, DF(a0, 0.0));
      s = dfAdd(s, DF(a1, 0.0));
      s = dfAdd(s, DF(a2, 0.0));
      s = dfAdd(s, DF(a3, 0.0));
      row += 4u;
    }
    for (var b = row; b < blocks; b++) { s = dfAdd(s, DF(partial[(j * 128u + b) * 20u + li], 0.0)); }
    // All later blocks add +0. Let that addition normalize the pair until it stops changing either word.
    for (var b = blocks; b < 128u; b++) {
      let t = dfAdd(s, DF(0.0, 0.0));
      if (all(bitcast<vec2u>(vec2f(s.hi, s.lo)) == bitcast<vec2u>(vec2f(t.hi, t.lo)))) { break; }
      s = t;
    }
    total[li] = s;
  }
  workgroupBarrier();
  let n = select(3u, 5u, call.model == 1u);
  // One lane per augmented matrix entry. Mirror the packed upper triangle and damp the diagonal.
  let row = li / 6u;
  let col = li % 6u;
  let inside = row < n && col <= n;
  if (inside) {
    let r = min(row, col);
    let q = max(row, col);
    let at = select(r * (2u * n - r + 1u) / 2u + q - r, 15u + row, col == n);
    var v = total[at];
    if (row == col) {
      var mean = DF(0.0, 0.0);
      var k = 0u;
      for (var i = 0u; i < n; i++) {
        mean = dfAdd(mean, total[k]);
        k += n - i;
      }
      mean = dfDiv(mean, DF(f32(n), 0.0));
      let eps = dfAdd(dfMul(DF(consts[36], consts[37]), mean), DF(consts[38], consts[39]));
      v = dfAdd(v, eps);
    }
    grid[row][col] = v;
  }
  workgroupBarrier();
  // Read the pivot and both swapped rows before any lane writes. Strict comparison keeps the first tie.
  for (var c = 0u; c + 1u < n; c++) {
    var v: DF;
    let activeCell = inside && row >= c && col >= c;
    if (activeCell) {
      var p = c;
      for (var k = c + 1u; k < n; k++) {
        if (dfGt(dfAbs(grid[k][c]), dfAbs(grid[p][c]))) { p = k; }
      }
      let sourceRow = select(select(row, c, row == p), p, row == c);
      v = grid[sourceRow][col];
      if (row > c && col > c) {
        let f = dfDiv(grid[sourceRow][c], grid[p][c]);
        v = dfSub(v, dfMul(f, grid[p][col]));
      }
    }
    workgroupBarrier();
    if (activeCell) { grid[row][col] = v; }
    workgroupBarrier();
  }
  if (li == 0u) {
    var x: array<DF, 5>;
    for (var i = 0u; i < n; i++) {
      let r = n - 1u - i;
      var s = grid[r][n];
      for (var q = r + 1u; q < n; q++) { s = dfSub(s, dfMul(grid[r][q], x[q])); }
      x[r] = dfDiv(s, grid[r][r]);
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
    // Reuse total for the left matrix, right matrix and offset. Each product keeps its serial order.
    let correction = aboutCentre(d);
    for (var i = 0u; i < 9u; i++) {
      total[i] = correction[i];
      total[i + 9u] = DF(state[20u * j + i], state[20u * j + 9u + i]);
    }
    total[18] = dfNeg(x[n - 1u]);
  }
  workgroupBarrier();
  if (li < 9u) {
    let r = li - li % 3u;
    let c = 9u + li % 3u;
    updated[li] = dfAdd(dfAdd(dfMul(total[r], total[c]), dfMul(total[r + 1u], total[c + 3u])), dfMul(total[r + 2u], total[c + 6u]));
  }
  workgroupBarrier();
  if (li != 0u) { return; }
  let off = state[20u * j + 18u] + total[18].hi;
  for (var i = 0u; i < 9u; i++) {
    state[20u * j + i] = updated[i].hi;
    state[20u * j + 9u + i] = updated[i].lo;
  }
  state[20u * j + 18u] = off;
  var job = jobsRW[j];
  job.m0 = vec4f(updated[0].hi, updated[1].hi, updated[2].hi, updated[3].hi);
  job.m1 = vec4f(updated[4].hi, updated[5].hi, updated[6].hi, updated[7].hi);
  job.m2 = vec4f(updated[8].hi, off, next.inv, job.m2.w);
  jobsRW[j] = job;
}
