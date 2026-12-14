// The holds proof of a source frame n (slice 6, step 6; evaluate._holds, ev:397-408): the front of layers.evidence with no
// front track (what holds still while the lead moves, ev:403), kept where neither neighbour shows the pixel under the
// lead's step nor under any other moving track's (ev:404-407). Compiled after arithmetic.wgsl and evidence.wgsl, whose
// entries warpRows, warpColumns and cellMedians run unchanged (their order goldens hold them to the bit) on
// frames this file copies from the engine's store into fa and fc. Per neighbour m: holdsFrame (n into fa, m into fc), the
// lead's warp of m, holdsLight, cellMedians, holdsGrid (the cells finished on the card), holdsPair, holdsTold; then
// holdsBits over both neighbours into the holds plane. Nothing goes to the host between them.
//
// Each side starts with SENT. holdsPair replaces it with the lead residual flag and the evidence
// bits. holdsTold checks the remaining tracks and marks completion with TOLD_RAN. holdsBits
// requires that mark and resets both sides to SENT. Missing writes fail the batch.

// The results, from u.p1 in the gate's results (card.ts HOLD_WORDS): [2 s] holdsLight's rows of side s, [2 s + 1] the
// pixels it counted for the lighting, [4 + s] holdsTold's rows, [6] holdsBits' rows, [7] the faults above, [8 + 4 s + c]
// the pixels side s's cells count in channel c (each must be [2 s + 1]: a cell cellMedians did not reach counts 0, the
// cells being cleared first), [8 + 4 s + 3] holdsGrid's workgroups that ran on side s (3).

@group(0) @binding(14) var<storage, read_write> hold: array<u32>;          // the gate's `follow`: the plane at HOLDS, its tag at TAG
@group(0) @binding(15) var<storage, read_write> copied: array<u32>;        // a frame as fa and fc read it
@group(0) @binding(16) var hstore: texture_2d_array<u32>;                  // the engine's store
@group(0) @binding(17) var<storage, read_write> hres: array<atomic<u32>>;  // the gate's results

override HOLDS: u32;
override TAG: u32;

const SENT: u32 = 0x80000000u;
const TOLD_RAN: u32 = 0x40000000u;
const TOLD: u32 = 16u;

// frame u.slot of the store as fa and fc read it (evidence.wgsl codeOf): the reference's uint16 in two words a pixel
// (r | g << 16, b), the tab's bytes in one (r | g << 8 | b << 16)
@compute @workgroup_size(16, 16)
fn holdsFrame(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  let p = textureLoad(hstore, vec2i(i32(g.x), i32(g.y)), u.slot, 0);
  let i = g.y * W + g.x;
  if (TAB) {
    copied[i] = p.r | (p.g << 8u) | (p.b << 16u);
  } else {
    copied[2u * i] = p.r | (p.g << 16u);
    copied[2u * i + 1u] = p.b;
  }
}

var<workgroup> hcount: atomic<u32>;

// lightDiff with the identity as the front (layers._pair, front None): the identity's warp of the neighbour is the
// neighbour itself (geometry.warp of a whole translation copies, evidence's warpRows and warpColumns likewise), so it is
// read from fc and needs no second warped slot. The pixels the lighting reads are counted for the cells' check.
@compute @workgroup_size(16, 16)
fn holdsLight(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  if (l == 0u) { atomicStore(&hcount, 0u); }
  workgroupBarrier();
  let y = g.y + u.y0;
  if (g.x < W && y < H && g.y < u.rows) {
    let x = i32(g.x);
    let a = texA(x, i32(y));
    let pb = placeOf(u.back, x, i32(y), 0, 0);
    let pf = placeOf(u.front, x, i32(y), 0, 0);
    let rb = rough(pb, a);
    // A nonnegative residual cannot improve on zero. The test for a tie favours the lead.
    var rf = 0.0;
    if (rb > 0.0) { rf = rough(pf, a); }
    let i = y * W + g.x;
    let nearer = select(warped[i].rgb, texC(x, i32(y)), rf < rb);
    let ok = min(rb, rf) < u.thr4 && pb.inside && pf.inside;
    // The sign still selects pixels for the median. Save the lead comparison even outside that set.
    let tag = f32(u.slot + select(0u, 1u, rb > u.thr));
    diff[i] = vec4f(nearer - a, select(-tag, tag, ok));
    if (ok) { atomicAdd(&hcount, 1u); }
  }
  workgroupBarrier();
  if (l == 0u) {
    let c = atomicLoad(&hcount);
    if (c != 0u) { atomicAdd(&hres[u.p1 + 2u * u.side + 1u], c); }
    if (w.x == 0u && w.y == 0u) { atomicAdd(&hres[u.p1 + 2u * u.side], u.rows); }
  }
}

// layers.lighting's last steps (order.ts `finished`) from u.at into u.grid. Each row of workgroups finishes one
// neighbour, one workgroup per channel. They only select, so the card makes them to the bit: a cell counting no more
// than a fifth of its 1600 pixels takes the channel's median over the other cells (the lower middle; 0 when none), then
// each cell the median of its 3 x 3 cells, the edge repeated. A median is taken in the order the host's stable sort
// gives: by value, equal values (0 and -0 among them) by place; the channel's cells sorted so (bitonic, as cellMedians,
// 2048 slots of cell numbers), the 3 x 3 by rank. The medians are pixel differences of the frames' working values:
// finite, never subnormal, so the card's comparisons are the host's.
@group(0) @binding(18) var<storage, read_write> hgrid: array<f32>;
const GRID_CELLS: u32 = CW * CH;
// a slot's cell does not count (or the slot has no cell): after every cell that counts, in cell order
const LAST: u32 = 0x8000u;
var<workgroup> gv: array<f32, GRID_CELLS>;
var<workgroup> gs: array<u32, 2048>;
var<workgroup> gvalid: atomic<u32>;
var<workgroup> gsum: atomic<u32>;

fn sooner(a: u32, b: u32) -> bool {
  let la = (a & LAST) != 0u;
  let lb = (b & LAST) != 0u;
  if (la != lb) { return lb; }
  if (la) { return a < b; }
  let va = gv[a];
  let vb = gv[b];
  return va < vb || (va == vb && a < b);
}

@compute @workgroup_size(256)
fn holdsGrid(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) {
  let ch = 3u * w.y + w.x;
  if (l == 0u) {
    atomicStore(&gvalid, 0u);
    atomicStore(&gsum, 0u);
  }
  workgroupBarrier();
  var valid = 0u;
  var sum = 0u;
  for (var k = l; k < 2048u; k += 256u) {
    if (k < GRID_CELLS) {
      let at = u.at + 2u * (ch * GRID_CELLS + k);
      let count = cells[at + 1u];
      let ok = count > 320.0;
      gv[k] = cells[at];
      gs[k] = select(k | LAST, k, ok);
      valid += select(0u, 1u, ok);
      // A fresh cell without samples is (INF, 0). A skipped cell is (0, 0). One invalid cell puts
      // this channel over the pixel budget, even when every other cell is empty.
      let validCell = select(abs(gv[k]) < INF, gv[k] == INF, count == 0.0);
      let bad = u.p0 != 0u && !(validCell && count >= 0.0 && count <= 1600.0 && count == floor(count));
      sum += select(u32(count), W * H + 1u, bad);
    } else {
      gs[k] = k | LAST;
    }
  }
  atomicAdd(&gvalid, valid);
  atomicAdd(&gsum, sum);
  workgroupBarrier();
  for (var size = 2u; size <= 2048u; size = size * 2u) {
    for (var stride = size / 2u; stride > 0u; stride = stride / 2u) {
      for (var k = 0u; k < 4u; k++) {
        let t = l * 4u + k;
        let i = 2u * t - (t & (stride - 1u));
        let j = i + stride;
        let up = (i & size) == 0u;
        let a = gs[i];
        let b = gs[j];
        if (sooner(b, a) == up) {
          gs[i] = b;
          gs[j] = a;
        }
      }
      workgroupBarrier();
    }
  }
  // the first m slots hold the cells that count, in order; the rest take the middle one's value (each reads a cell
  // that counts, each writes one that does not)
  let m = atomicLoad(&gvalid);
  var whole = 0.0;
  if (m > 0u) { whole = gv[gs[(m - 1u) / 2u]]; }
  for (var j = l; j < 2048u; j += 256u) {
    let k = gs[j] & ~LAST;
    if (j >= m && k < GRID_CELLS) { gv[k] = whole; }
  }
  workgroupBarrier();
  for (var k = l; k < GRID_CELLS; k += 256u) {
    let x = i32(k % CW);
    let y = i32(k / CW);
    var nine: array<f32, 9>;
    for (var dy = -1; dy <= 1; dy++) {
      for (var dx = -1; dx <= 1; dx++) {
        nine[(dy + 1) * 3 + dx + 1] = gv[u32(clamp(y + dy, 0, i32(CH) - 1)) * CW + u32(clamp(x + dx, 0, i32(CW) - 1))];
      }
    }
    var mid = 0.0;
    for (var a = 0u; a < 9u; a++) {
      var rank = 0u;
      for (var b = 0u; b < 9u; b++) {
        if (nine[b] < nine[a] || (nine[b] == nine[a] && b < a)) { rank++; }
      }
      if (rank == 4u) { mid = nine[a]; }
    }
    hgrid[u.grid + ch * GRID_CELLS + k] = mid;
  }
  if (l == 0u) {
    let at = u.p1 + 8u + 4u * (u.side + w.y);
    atomicAdd(&hres[at + w.x], atomicLoad(&gsum));
    atomicAdd(&hres[at + 3u], 1u);
  }
}

// One neighbour explained by the lead rules out a stationary pixel whatever the other side says.
// Leave unknown tags unwritten so holdsTold detects the missing result.
@compute @workgroup_size(16, 16)
fn holdsPair(@builtin(global_invocation_id) g: vec3u) {
  let y = g.y + u.y0;
  if (g.x >= W || y >= H || g.y >= u.rows) { return; }
  let i = y * W + g.x;
  let tag = abs(diff[i].w);
  if (tag == f32(u.slot)) { masks[u.side * W * H + i] = 0u; }
  if (tag == f32(u.slot + 1u)) { masks[u.side * W * H + i] = TOLD | pairMask(g, y, false); }
}

// A pixel unexplained by the lead must also disagree with every other moving track.
@compute @workgroup_size(16, 16)
fn holdsTold(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  if (l == 0u) { atomicStore(&hcount, 0u); }
  workgroupBarrier();
  let y = g.y + u.y0;
  if (g.x < W && y < H && g.y < u.rows) {
    let x = i32(g.x);
    let i = u.side * W * H + y * W + g.x;
    let word = masks[i];
    var told = (word & TOLD) != 0u;
    if (told && u.p0 > 0u) {
      let a = texA(x, i32(y));
      for (var k = 0u; k < u.p0; k++) {
        if (!(rough(placeOf(u.mv + 32u * k, x, i32(y), 0, 0), a) > u.thr)) { told = false; break; }
      }
    }
    if ((word & SENT) != 0u) { atomicAdd(&hcount, 1u); }
    masks[i] = (word & 15u) | select(0u, TOLD, told) | TOLD_RAN;
  }
  workgroupBarrier();
  if (l == 0u) {
    let c = atomicLoad(&hcount);
    if (c != 0u) { atomicAdd(&hres[u.p1 + 7u], c); }
    if (w.x == 0u && w.y == 0u) { atomicAdd(&hres[u.p1 + 4u + u.side], u.rows); }
  }
}

// The plane of rows [y0, y0 + rows), a word of 32 pixels a thread: front = proven by a neighbour and following the
// back to none (layers._evidence with both neighbours proving, evidence.wgsl frontCounts' count 3), and TOLD by every
// neighbour present (u.side: bit 0 n - 1, bit 1 n + 1); both sides' words left SENT. u.at is the tag of this making.
@compute @workgroup_size(16, 16)
fn holdsBits(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  if (l == 0u) { atomicStore(&hcount, 0u); }
  workgroupBarrier();
  let y = g.y + u.y0;
  let words = W / 32u;
  if (g.x < words && y < H && g.y < u.rows) {
    var bits = 0u;
    var faults = 0u;
    for (var b = 0u; b < 32u; b++) {
      let i = y * W + g.x * 32u + b;
      var ahead = false;
      var once = false;
      var told = true;
      for (var s = 0u; s < 2u; s++) {
        let j = s * W * H + i;
        if (((u.side >> s) & 1u) != 0u) {
          let m = masks[j];
          if ((m & TOLD_RAN) == 0u) { faults++; }
          ahead = ahead || (m & 1u) != 0u;
          once = once || (m & 2u) != 0u;
          told = told && (m & TOLD) != 0u;
        }
        masks[j] = SENT;
      }
      if (ahead && !once && told) { bits |= 1u << b; }
    }
    hold[HOLDS + y * words + g.x] = bits;
    if (faults != 0u) { atomicAdd(&hcount, faults); }
  }
  workgroupBarrier();
  if (l == 0u) {
    let c = atomicLoad(&hcount);
    if (c != 0u) { atomicAdd(&hres[u.p1 + 7u], c); }
    if (w.x == 0u && w.y == 0u) {
      atomicAdd(&hres[u.p1 + 6u], u.rows);
      hold[TAG] = u.at;
    }
  }
}
