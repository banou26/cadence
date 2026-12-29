// The peaks of correlation surfaces (tracks._peaks after its surface; spec 4.3, 6.3): a point is a top when it is at
// least each of the 24 others of the 5 x 5 around it, the surface wrapped both ways; the `count` highest tops (a point
// that is no top counts as -1), equal heights the lower flat index first; for each, the parabola's vertex along each axis
// read wrapped, the shift folded into (-w/2, w/2] and (-h/2, h/2], and the height -1 past a third of the window.
// tiles: each workgroup keeps the best of 2048 points of one surface; merge: one workgroup a surface merges its tiles.
//
// (pin1, step 3) Pinned: every f32 + - * is one named function of arithmetic.wgsl (pmul, padd), the vertex's quotient
// divCR, the whole numbers made f32 by wholeP. The NVIDIA compiler folded ((x + vx) + w/2) - w/2 (machine2): each sum
// here is rounded alone behind the barrier, so the fold cannot be made. The zero is `peaks.zero`, a field of the uniform
// both entry points already bind (binding 0), written by the host as the bits 0x00000000 (src/seeds/transform.ts): no
// new binding, no new buffer.

const TILE: u32 = 2048u;
const LANES: u32 = 256u;
const RUN: u32 = TILE / LANES;
const MOST: u32 = 4u;

// halves and thirds of the sizes come from the host, exact (a division on the card may not be)
struct Peaks { h: u32, w: u32, count: u32, tiles: u32, zero: f32, tiny: f32, halfW: f32, halfH: f32, thirdW: f32, thirdH: f32, p0: u32, p1: u32 }
// a surface of the batch: which surface slot, and where its peaks go
struct Item { surface: u32, slot: u32, p0: u32, p1: u32 }

@group(0) @binding(0) var<uniform> peaks: Peaks;
@group(0) @binding(1) var<storage, read> items: array<Item>;
@group(0) @binding(2) var<storage, read> surface: array<f32>;
@group(0) @binding(2) var<storage, read> fours: array<vec4f>;        // the same, four points of a row a vector (tiles)
@group(0) @binding(3) var<storage, read_write> best: array<vec2u>;   // (height bits, index) per item, tile and rank
@group(0) @binding(4) var<storage, read_write> slots: array<vec4f>;  // (dx, dy, height, 0)

struct Four { h: vec4f, i: vec4u }
const EMPTY = Four(vec4f(-3.0e38), vec4u(0xffffffffu));
var<workgroup> heights: array<vec4f, 256>;
var<workgroup> indices: array<vec4u, 256>;

fn better(v: f32, i: u32, u: f32, j: u32) -> bool {
  return v > u || (v == u && i < j);
}

// Compare two pairs in parallel, putting the winners in the first half.
fn compare(a: vec2f, i: vec2u, b: vec2f, j: vec2u) -> Four {
  let useB = (b > a) | ((b == a) & (j < i));
  return Four(vec4f(select(a, b, useB), select(b, a, useB)), vec4u(select(i, j, useB), select(j, i, useB)));
}

// A bitonic input needs only the comparisons at distance two, then one.
fn finish(p: Four) -> Four {
  let q = compare(p.h.xy, p.i.xy, p.h.zw, p.i.zw);
  let s = compare(q.h.xz, q.i.xz, q.h.yw, q.i.yw);
  return Four(s.h.xzyw, s.i.xzyw);
}

fn order(v: vec4f, first: u32) -> Four {
  let i = vec4u(first) + vec4u(0u, 1u, 2u, 3u);
  // Sort the two pairs in opposite directions.
  let p = compare(v.xz, i.xz, v.yw, i.yw);
  return finish(Four(p.h.xzwy, p.i.xzwy));
}

// Oppose the two sorted lists. Their four winners form a bitonic sequence.
fn combine(a: Four, b: Four) -> Four {
  let h = b.h.wzyx;
  let i = b.i.wzyx;
  let useB = (h > a.h) | ((h == a.h) & (i < a.i));
  return finish(Four(select(a.h, h, useB), select(a.i, i, useB)));
}

fn reduce(li: u32) {
  for (var s = LANES / 2u; s > 0u; s = s / 2u) {
    if (li < s) {
      let j = li + s;
      if (peaks.count == 1u) {
        if (better(heights[j].x, indices[j].x, heights[li].x, indices[li].x)) {
          heights[li].x = heights[j].x;
          indices[li].x = indices[j].x;
        }
      } else {
        let q = combine(Four(heights[li], indices[li]), Four(heights[j], indices[j]));
        heights[li] = q.h;
        indices[li] = q.i;
      }
    }
    workgroupBarrier();
  }
}

fn at(base: u32, y: i32, x: i32) -> f32 {
  let h = i32(peaks.h);
  let w = i32(peaks.w);
  let row = select(select(y, y + h, y < 0), y - h, y >= h);
  let col = select(select(x, x + w, x < 0), x - w, x >= w);
  return surface[base + u32(row) * peaks.w + u32(col)];
}

// for each point of b the greatest of the five around it in its row, a and c the vectors beside b
fn widest(a: vec4f, b: vec4f, c: vec4f) -> vec4f {
  return max(max(max(vec4f(a.zw, b.xy), vec4f(a.w, b.xyz)), b), max(vec4f(b.yzw, c.x), vec4f(b.zw, c.xy)));
}

@compute @workgroup_size(256)
fn tiles(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let it = items[wg.y];
  let size = peaks.h * peaks.w;
  var picked = EMPTY;
  // Every width is a multiple of eight, so a lane's points lie in one row.
  let first = wg.x * TILE + li * RUN;
  if (first < size) {
    let base = it.surface * (size / 4u);
    let first4 = base + first / 4u;
    let own = array<vec4f, 2>(fours[first4], fours[first4 + 1u]);
    let hi = max(own[0], own[1]);
    let v = max(max(hi.x, hi.y), max(hi.z, hi.w));
    if (peaks.count == 1u && v > -1.0) {
      // The surface's greatest point always wins its neighbourhood, and only a run's first greatest can be that point.
      let same = dot(vec4u(own[0] == vec4f(v)), vec4u(1u, 2u, 4u, 8u)) + dot(vec4u(own[1] == vec4f(v)), vec4u(16u, 32u, 64u, 128u));
      picked.h.x = v;
      picked.i.x = first + firstTrailingBit(same);
    } else {
      let y = first / peaks.w;
      let x = first % peaks.w;
      let stride = peaks.w / 4u;
      let row = base + y * stride;
      let cols = vec4u(select(x, peaks.w, x == 0u) - 4u, x, x + 4u, select(x + 8u, 0u, x + 8u == peaks.w)) / 4u;
      // the greatest of the five rows in each column, then of five columns
      var m = array<vec4f, 4>(fours[row + cols.x], own[0], own[1], fours[row + cols.w]);
      for (var d = 1u; d < 5u; d++) {
        let near = base + ((y + select(d, peaks.h + d - 5u, d > 2u)) % peaks.h) * stride;
        for (var c = 0u; c < 4u; c++) { m[c] = max(m[c], fours[near + cols[c]]); }
      }
      let a = select(own[0], vec4f(-1.0), own[0] < widest(m[0], m[1], m[2]));
      let b = select(own[1], vec4f(-1.0), own[1] < widest(m[1], m[2], m[3]));
      picked = combine(order(a, first), order(b, first + 4u));
    }
  }
  heights[li] = picked.h;
  indices[li] = picked.i;
  workgroupBarrier();
  reduce(li);
  if (li == 0u) {
    for (var r = 0u; r < peaks.count; r++) {
      best[(wg.y * peaks.tiles + wg.x) * MOST + r] = vec2u(bitcast<u32>(heights[0][r]), indices[0][r]);
    }
  }
}

fn vertex(lo: f32, mid: f32, hi: f32) -> f32 {
  let z = peaks.zero;
  let d = padd(padd(lo, -pmul(2.0, mid, z), z), hi, z);
  return clamp(divCR(padd(lo, -hi, z), min(pmul(2.0, d, z), peaks.tiny), z), -0.5, 0.5);
}

@compute @workgroup_size(256)
fn merge(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let it = items[wg.x];
  var picked = EMPTY;
  // The largest surface is 960 by 540, or 254 sorted tiles.
  if (li < peaks.tiles) {
    for (var r = 0u; r < peaks.count; r++) {
      let b = best[(wg.x * peaks.tiles + li) * MOST + r];
      picked.h[r] = bitcast<f32>(b.x);
      picked.i[r] = b.y;
    }
  }
  heights[li] = picked.h;
  indices[li] = picked.i;
  workgroupBarrier();
  reduce(li);
  if (li == 0u) {
    let base = it.surface * peaks.h * peaks.w;
    let z = peaks.zero;
    let w = wholeP(peaks.w, z);
    let h = wholeP(peaks.h, z);
    for (var r = 0u; r < peaks.count; r++) {
      let i = indices[0][r];
      let ys = i32(i / peaks.w);
      let xs = i32(i % peaks.w);
      let centre = at(base, ys, xs);
      let vx = vertex(at(base, ys, xs - 1), centre, at(base, ys, xs + 1));
      let vy = vertex(at(base, ys - 1, xs), centre, at(base, ys + 1, xs));
      var tx = padd(padd(wholeP(u32(xs), z), vx, z), peaks.halfW, z);
      if (tx >= w) { tx = padd(tx, -w, z); }
      var ty = padd(padd(wholeP(u32(ys), z), vy, z), peaks.halfH, z);
      if (ty >= h) { ty = padd(ty, -h, z); }
      let dx = padd(tx, -peaks.halfW, z);
      let dy = padd(ty, -peaks.halfH, z);
      let far = abs(dx) > peaks.thirdW || abs(dy) > peaks.thirdH;
      slots[it.slot + r] = vec4f(dx, dy, select(heights[0][r], -1.0, far), 0.0);
    }
  }
}
