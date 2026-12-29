// tracks._align (spec 4.5): ten Gauss-Newton steps a job on the chosen points of a call, a Geman-McClure loss whose
// scale falls from 8 to 1 times `scale`, a brightness offset, B and its central differences read bicubic as
// grid_sample reads them. A job is a candidate as six float32 about the frame's centre (a, b, tx, c, d, ty) and its
// offset; its weight at a point is 1 everywhere (the zoom) or its decisive points grown by one (a pair's refinement).
// sums: the 3 x 3 or 5 x 5 normal matrix and the right side over a block of points, a workgroup a block and job;
// solve: the blocks added in order, the damping, a float32 Cholesky after scaling by the diagonal, the update.
// (pin1, step 4) Every f32 + - * is a named function of arithmetic.wgsl (pmul, padd, pin4), each rounded alone in the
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
@group(0) @binding(5) var<storage, read> mask: array<u32>;    // packed point results in uniteJobs and load, point index and 13 candidate bits in sums
@group(0) @binding(6) var<storage, read_write> jobs: array<Job>;
@group(0) @binding(7) var<storage, read_write> partial: array<f32>;  // job, block, 20 sums
@group(0) @binding(8) var<storage, read> header: array<u32>;        // the chosen list's union, stride, length

// Each _align starts a fresh brightness fit. The two zoom levels share only the matrix.
fn current(j: u32) -> Job {
  var job = jobs[j];
  if (iter.it == 0u) { job.six1.z = 0.0; }
  return job;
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
// four taps by their weights, left to right
fn line(taps: vec4f, w: vec4f, z: f32) -> f32 {
  let q = pin4(taps * w, z);
  return padd(padd(padd(q.x, q.y, z), q.z, z), q.w, z);
}

// Three channels read bicubic at (sx, sy): B, (B[x+1] - B[x-1]) / 2 and (B[y+1] - B[y-1]) / 2, the differences 0 on the
// first and last column (row), the taps clipped to the map. Four rows first, then the column. The 16 taps and their
// neighbours are 32 pixels, each loaded once and without a branch: a tap at a time they were 80 loads, and the
// Radeon 890M took two to three times as long (web/NOTES.md, 22 Dec 2026).
fn bicubic(sx: f32, sy: f32) -> vec3f {
  let z = call.zero;
  let x0 = floor(sx);
  let y0 = floor(sy);
  let wx = weights(padd(sx, -x0, z), z);
  let wy = weights(padd(sy, -y0, z), z);
  let last = vec2i(i32(call.w), i32(call.h)) - 1;
  let xs = i32(x0) + vec4i(-1, 0, 1, 2);
  let ys = i32(y0) + vec4i(-1, 0, 1, 2);
  let x = vec4u(clamp(xs, vec4i(0), vec4i(last.x)));
  let y = vec4u(clamp(ys, vec4i(0), vec4i(last.y))) * call.w;
  // the columns beside the taps, the rows above and below them
  let beside = vec2u(clamp(xs.xw + vec2i(-1, 1), vec2i(0), vec2i(last.x)));
  let around = vec2u(clamp(ys.xw + vec2i(-1, 1), vec2i(0), vec2i(last.y))) * call.w;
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
  let dx0 = across(vec4f(left.x, r0.xyz), vec4f(r0.yzw, right.x), inX, z);
  let dx1 = across(vec4f(left.y, r1.xyz), vec4f(r1.yzw, right.y), inX, z);
  let dx2 = across(vec4f(left.z, r2.xyz), vec4f(r2.yzw, right.z), inX, z);
  let dx3 = across(vec4f(left.w, r3.xyz), vec4f(r3.yzw, right.w), inX, z);
  let dy0 = across(above, r1, vec4<bool>(inY.x), z);
  let dy1 = across(r0, r2, vec4<bool>(inY.y), z);
  let dy2 = across(r1, r3, vec4<bool>(inY.z), z);
  let dy3 = across(r2, below, vec4<bool>(inY.w), z);
  return vec3f(
    line(vec4f(line(r0, wx, z), line(r1, wx, z), line(r2, wx, z), line(r3, wx, z)), wy, z),
    line(vec4f(line(dx0, wx, z), line(dx1, wx, z), line(dx2, wx, z), line(dx3, wx, z)), wy, z),
    line(vec4f(line(dy0, wx, z), line(dy1, wx, z), line(dy2, wx, z), line(dy3, wx, z)), wy, z));
}
// half the difference of the pixels on either side, 0 where there is none
fn across(a: vec4f, b: vec4f, inside: vec4<bool>, z: f32) -> vec4f {
  return select(vec4f(0.0), pin4(pin4(b - a, z) * 0.5, z), inside);
}

// Repeating the nearest edge label cannot add a bit to the union.
fn rowBits(p: u32, x: u32) -> u32 {
  let left = select(p - 1u, p, x == 0u);
  let right = select(p + 1u, p, x + 1u == call.w);
  return (1u << (mask[left] >> 28u)) | (1u << (mask[p] >> 28u)) | (1u << (mask[right] >> 28u));
}

fn nearby(p: u32) -> u32 {
  let x = p % call.w;
  let above = select(p - call.w, p, p < call.w);
  let below = select(p + call.w, p, p + call.w >= call.w * call.h);
  return (rowBits(above, x) | rowBits(p, x) | rowBits(below, x)) >> 1u;
}

// the call's i-th point, a flat index
fn pointAt(i: u32) -> u32 {
  if (call.weighted != 0u) { return mask[i] >> 13u; }
  return i * call.every;
}
// where the job places a point, about the centre in units of s
fn placeOf(job: Job, p: u32, z: f32) -> vec2f {
  // Only the half and quarter levels run this shader.
  let row = select(p / 960u, p / 480u, call.w == 480u);
  let x = wholeP(p - row * call.w, z);
  let y = wholeP(row, z);
  let u = pmul(padd(x, -call.cx, z), call.invS, z);
  let v = pmul(padd(y, -call.cy, z), call.invS, z);
  return vec2f(padd(padd(pmul(job.six0.x, u, z), pmul(job.six0.y, v, z), z), job.six0.z, z),
    padd(padd(pmul(job.six0.w, u, z), pmul(job.six1.x, v, z), z), job.six1.y, z));
}
fn termOf(job: Job, i: u32, z: f32) -> vec4f {
  if (call.weighted != 0u && (((mask[i] & 0x1fffu) >> u32(job.six1.w)) & 1u) == 0u) { return LEFT_OUT; }
  let p = pointAt(i);
  let at = placeOf(job, p, z);
  let sx = padd(pmul(call.s, at.x, z), call.cx, z);
  let sy = padd(pmul(call.s, at.y, z), call.cy, z);
  let valid = sx >= 0.0 && sx <= wholeP(call.w - 1u, z) && sy >= 0.0 && sy <= wholeP(call.h - 1u, z);
  let b = bicubic(sx, sy);
  let r = padd(padd(b.x, job.six1.z, z), -la[p], z);
  let q = pmul(r, iter.inv, z);
  let g = padd(1.0, pmul(q, q, z), z);
  return vec4f(b.yz, divCR(select(0.0, 1.0, valid), pmul(g, g, z), z), r);
}

@compute @workgroup_size(128)
fn sums(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let job = current(wg.y);
  let z = call.zero;
  let n = select(header[2], (call.w * call.h + call.every - 1u) / call.every, call.every > 0u);
  let first = (wg.x + iter.first) * BLOCK;
  let count = min(BLOCK, n - min(first, n));
  for (var k = li; k < count; k += LANES) { cells[slotOf(k)] = termOf(job, first + k, z); }
  workgroupBarrier();
  var mine: NormalSums;
  for (var k = li * PER; k < min(count, li * PER + PER); k++) {
    let t = cells[slotOf(k)];
    if (t.z < 0.0) { continue; }
    if (call.model == 1u) {
      let at = placeOf(job, pointAt(first + k), z);
      addSimilarity(&mine, t.x, t.y, at.x, at.y, t.z, t.w, z);
    } else {
      addTranslation(&mine, t.x, t.y, t.z, t.w, z);
    }
  }
  writeNormal(mine, li, (wg.y * call.blocks + wg.x + iter.first) * 20u, z);
}

// Upper triangle packed by row. Each diagonal starts its own row.
fn diagonalAt(i: u32, m: u32) -> u32 { return i * (2u * m - i + 1u) / 2u; }

var<workgroup> totals: array<f32, 20>;
var<workgroup> hs: array<array<f32, 5>, 5>;
var<workgroup> scales: array<f32, 5>;
var<workgroup> rhs: array<f32, 5>;

@compute @workgroup_size(32)
fn solve(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wg.x;
  let z = call.zero;
  // Read eight partials at once but sum in block order.
  if (li < 20u) {
    var s = z;
    var b = 0u;
    while (b + 8u <= call.blocks) {
      let at = (j * call.blocks + b) * 20u + li;
      let value0 = partial[at];
      let value1 = partial[at + 20u];
      let value2 = partial[at + 40u];
      let value3 = partial[at + 60u];
      let value4 = partial[at + 80u];
      let value5 = partial[at + 100u];
      let value6 = partial[at + 120u];
      let value7 = partial[at + 140u];
      s = padd(s, value0, z);
      s = padd(s, value1, z);
      s = padd(s, value2, z);
      s = padd(s, value3, z);
      s = padd(s, value4, z);
      s = padd(s, value5, z);
      s = padd(s, value6, z);
      s = padd(s, value7, z);
      b += 8u;
    }
    for (; b < call.blocks; b++) { s = padd(s, partial[(j * call.blocks + b) * 20u + li], z); }
    totals[li] = s;
  }
  workgroupBarrier();
  let m = select(3u, 5u, call.model == 1u);
  if (li < m) {
    var mean = z;
    for (var a = 0u; a < m; a++) {
      mean = padd(mean, totals[diagonalAt(a, m)], z);
    }
    mean = divOdd(mean, m);
    let add = padd(pmul(call.damp, mean, z), call.tiny, z);
    let diag = padd(totals[diagonalAt(li, m)], add, z);
    hs[li][li] = diag;
    let scale = divCR(1.0, pinSqrt(diag, z), z);
    scales[li] = scale;
    rhs[li] = pmul(totals[15u + li], scale, z);
  }
  workgroupBarrier();
  // Only the lower half is read. Preserve both multiplications in row then column order.
  let row = li / 5u;
  let col = li % 5u;
  if (row < m && col <= row) {
    let k = diagonalAt(col, m) + row - col;
    var value = totals[k];
    if (row == col) { value = hs[row][col]; }
    hs[row][col] = pmul(pmul(value, scales[row], z), scales[col], z);
  }
  workgroupBarrier();
  // Factor one column. Each row also subtracts the last solved term of its right side.
  // The pivot lane divides that side while the other rows divide the new column.
  for (var c = 0u; c < m; c++) {
    var v = z;
    let a = li;
    if (a >= c && a < m) {
      if (c > 0u) { rhs[a] = padd(rhs[a], -pmul(hs[a][c - 1u], rhs[c - 1u], z), z); }
      v = hs[a][c];
      for (var e = 0u; e < c; e++) { v = padd(v, -pmul(hs[a][e], hs[c][e], z), z); }
      if (a == c) { hs[c][c] = pinSqrt(max(v, 1e-30), z); }
    }
    workgroupBarrier();
    if (a >= c && a < m) {
      let q = divCR(select(v, rhs[a], a == c), hs[c][c], z);
      if (a == c) { rhs[c] = q; } else { hs[a][c] = q; }
    }
    workgroupBarrier();
  }
  // Back substitution must subtract the later coefficients in ascending order.
  if (li != 0u) { return; }
  var step: array<f32, 5>;
  // A variable trip count could leave the final x correction unwritten on Metal.
  for (var ai = 0u; ai < 5u; ai++) {
    let a = 4u - ai;
    if (a >= m) { continue; }
    var v = rhs[a];
    for (var e = a + 1u; e < m; e++) { v = padd(v, -pmul(hs[e][a], step[e], z), z); }
    step[a] = divCR(v, hs[a][a], z);
  }
  // Keep the triangular solution intact. On Apple an in-place loop could
  // use the unscaled last coefficient as the brightness correction.
  let dx = -pmul(step[0], scales[0], z);
  let dy = -pmul(step[1], scales[1], z);
  let third = -pmul(step[2], scales[2], z);
  var job = current(j);
  let q0 = pmul(dx, call.invS, z);
  let q1 = pmul(dy, call.invS, z);
  if (call.model == 1u) {
    let rotation = -pmul(step[3], scales[3], z);
    let brightness = -pmul(step[4], scales[4], z);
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
@group(0) @binding(10) var<storage, read_write> marks: array<u32>;    // union bits by group, then packed refinement points
@group(0) @binding(11) var<storage, read_write> rows: array<u32>;     // counts, row offsets, then segment offsets within each row
@group(0) @binding(12) var<storage, read_write> chosen: array<u32>;
@group(0) @binding(13) var<storage, read_write> head: array<u32>;     // union, k, length

const PACKED = 8u;
const SEGMENTS = 16u;

@compute @workgroup_size(16, 16)
fn clearUnion(@builtin(global_invocation_id) g: vec3u) {
  let w = call.w / PACKED;
  if (g.x < w && g.y < call.h) { marks[g.y * w + g.x] = 0u; }
}

// Map each nonzero candidate label to its bit before combining vertical neighbours.
// A repeated border pixel cannot change this union.
fn member(x: u32, top: u32, middle: u32, bottom: u32) -> u32 {
  let above = 1u << (mask[top + x] >> 28u);
  let here = 1u << (mask[middle + x] >> 28u);
  let below = 1u << (mask[bottom + x] >> 28u);
  return min(1u, ((above | here | below) >> 1u) & unite.bits);
}

@compute @workgroup_size(16, 16)
fn uniteJobs(@builtin(global_invocation_id) g: vec3u) {
  let w = call.w / PACKED;
  if (g.x >= w || g.y >= call.h) { return; }
  let x = g.x * PACKED;
  let top = (max(1u, g.y) - 1u) * call.w;
  let middle = g.y * call.w;
  let bottom = min(call.h - 1u, g.y + 1u) * call.w;
  let at = g.y * w + g.x;
  var bits = 0u;
  for (var i = 0u; i < PACKED; i++) { bits |= member(x + i, top, middle, bottom) << i; }
  // Grow horizontally, including one neighbour from either adjoining group.
  let left = member(max(x, 1u) - 1u, top, middle, bottom);
  let right = member(min(x + PACKED, call.w - 1u), top, middle, bottom);
  bits = (bits | (bits << 1u) | (bits >> 1u) | left | (right << (PACKED - 1u))) & ((1u << PACKED) - 1u);
  marks[at] |= bits;
}

// A workgroup covers complete rows. Count each segment and publish both
// its starting rank within the row and the row total for scan.
var<workgroup> counts: array<u32, 64>;

@compute @workgroup_size(64)
fn rowCounts(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  let w = call.w / PACKED;
  let part = g.x % SEGMENTS;
  let y = g.x / SEGMENTS;
  let span = (w + SEGMENTS - 1u) / SEGMENTS;
  var count = 0u;
  if (y < call.h) {
    for (var x = part * span; x < min(w, (part + 1u) * span); x++) {
      count += countOneBits(marks[y * w + x]);
    }
  }
  counts[li] = count;
  workgroupBarrier();
  if (y >= call.h) { return; }
  var rank = 0u;
  for (var i = li - part; i < li; i++) { rank += counts[i]; }
  rows[2u * call.h + g.x] = rank;
  if (part == SEGMENTS - 1u) { rows[y] = rank + count; }
}

@compute @workgroup_size(64)
fn scan(@builtin(local_invocation_index) li: u32) {
  // Each lane scans consecutive rows. The prefix of the lane totals locates its first row.
  let span = (call.h + 63u) / 64u;
  let first = li * span;
  let end = min(first + span, call.h);
  var count = 0u;
  for (var y = first; y < end; y++) {
    rows[call.h + y] = count;
    count += rows[y];
  }
  counts[li] = count;
  workgroupBarrier();
  var rank = 0u;
  for (var i = 0u; i < li; i++) { rank += counts[i]; }
  for (var y = first; y < end; y++) { rows[call.h + y] += rank; }
  if (li == 63u) {
    let total = rank + count;
    let k = max(1u, total / 65536u);
    head[0] = total;
    head[1] = k;
    head[2] = (total + k - 1u) / k;
  }
}

@compute @workgroup_size(64)
fn listRows(@builtin(global_invocation_id) g: vec3u) {
  let part = g.x % SEGMENTS;
  let y = g.x / SEGMENTS;
  if (y >= call.h) { return; }
  let k = head[1];
  let w = call.w / PACKED;
  let span = (w + SEGMENTS - 1u) / SEGMENTS;
  // Global rank picks the first multiple of k even midway through a row.
  var rank = rows[call.h + y] + rows[2u * call.h + g.x];
  var dest = (rank + k - 1u) / k;
  for (var x = part * span; x < min(w, (part + 1u) * span); x++) {
    var bits = marks[y * w + x];
    while (bits != 0u) {
      if (rank == dest * k) {
        chosen[dest] = y * call.w + x * PACKED + firstTrailingBit(bits);
        dest++;
      }
      bits &= bits - 1u;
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
    // 960 x 540 fits in 19 bits. The other 13 hold the pair's candidate mask.
    marks[g.x] = (p << 13u) | (nearby(p) & 0x1fffu);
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
