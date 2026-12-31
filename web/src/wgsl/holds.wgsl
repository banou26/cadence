// The holds proof of a source frame n (slice 6, step 6; evaluate._holds, ev:397-408): the front of layers.evidence with no
// front track (what holds still while the lead moves, ev:403), kept where neither neighbour shows the pixel under the
// lead's step nor under any other moving track's (ev:404-407). Compiled after arithmetic.wgsl and evidence.wgsl, using
// the engine's texture for the drawing and its neighbour. Per neighbour m: the
// lead's warp of m and holdsLight (or holdsShift for both), cellMedians, holdsGrid, holdsPair, then
// holdsBits over both neighbours into the holds plane. Nothing goes to the host between them.
//
// Each side starts with SENT. holdsPair checks every moving track and writes TOLD_RAN for a valid
// lighting tag. holdsBits requires that mark and resets both sides to SENT. Missing writes fail the batch.

// The results, from u.p1 in the gate's results (card.ts HOLD_WORDS): [2 s] holdsLight's rows of side s, [2 s + 1] the
// pixels it counted for the lighting, [4 + s] holdsPair's rows, [6] holdsBits' rows, [7] the faults above, [8 + 4 s + c]
// the pixels side s's cells count in channel c (each must be [2 s + 1]: a cell cellMedians did not reach counts 0, the
// cells being cleared first), [8 + 4 s + 3] holdsGrid's workgroups that ran on side s (3).

@group(0) @binding(14) var<storage, read_write> hold: array<u32>;          // the gate's `follow`: the plane at HOLDS, its tag at TAG
@group(0) @binding(16) var hstore: texture_2d_array<u32>;                  // the engine's store
@group(0) @binding(17) var<storage, read_write> hres: array<atomic<u32>>;  // the gate's results

override HOLDS: u32;
override TAG: u32;

const SENT: u32 = 0u;
const TOLD_RAN: u32 = 32u;
const TOLD: u32 = 16u;

// In passes reading the store, u.at packs the layers of the drawing and its neighbour.
fn stored(layer: u32, x: u32, y: u32) -> vec3f {
  let p = textureLoad(hstore, vec2i(i32(x), i32(y)), layer, 0);
  if (TAB) { return codeOf(p.r | (p.g << 8u) | (p.b << 16u), 0u); }
  return codeOf(p.r | (p.g << 16u), p.b);
}
fn codeA(x: u32, y: u32) -> vec3f { return stored(u.at & 255u, x, y); }
fn codeC(x: u32, y: u32) -> vec3f { return stored(u.at >> 8u, x, y); }

var<workgroup> hcount: atomic<u32>;

fn shiftPixel(x: i32, y: i32) -> vec3f { return texC(x, y); }
fn shiftX(j: u32) -> f32 { return plan[u.back + 13u + j]; }
fn shiftY(j: u32) -> f32 { return plan[u.back + 5u + j]; }

// lightDiff with the identity as the front (layers._pair, front None): the identity's warp of the neighbour is the
// neighbour itself (geometry.warp of a whole translation copies, evidence's warpRows and warpColumns likewise), so it is
// read directly and needs no second warped slot. The pixels the lighting reads are counted for the cells' check.
fn light(g: vec3u, l: u32, w: vec3u, shifted: bool) {
  if (l == 0u) { atomicStore(&hcount, 0u); }
  workgroupBarrier();
  let base = vec2i(w.xy * 16u) + vec2i(iword(u.back + 4u), i32(u.y0) + iword(u.back + 3u));
  if (shifted) {
    shiftRows(base, word(u.back + 1u) == 1u, l, u.zero);
  }
  let y = g.y + u.y0;
  if (g.x < W && y < H && g.y < u.rows) {
    let x = i32(g.x);
    let a = texA(x, i32(y));
    let pb = placeOf(u.back, x, i32(y), 0, 0);
    let pf = placeOf(u.front, x, i32(y), 0, 0);
    let b = bi(pb.ix, pb.iy);
    var corners: Corners;
    if (shifted) { corners = tileCorners(b, base); }
    let rb = roughRange(sampledRange(0u, b, u.zero, corners), a);
    // A nonnegative residual cannot improve on zero. The test for a tie favours the lead.
    let save = shifted && u.p0 != 0u;
    var rf = 0.0;
    if (save || rb > 0.0) { rf = rough(pf, a); }
    let i = y * W + g.x;
    // A translated proof needs no intermediate warp. Its first selected side
    // can write the same reference pixels as prepare into that binding.
    if (shifted && u.grid != 0u) { tmp[i] = vec4f(a, 0.0); }
    let ok = min(rb, rf) < u.thr4 && pb.inside && pf.inside;
    var nearer = a;
    if (save) {
      let still = texC(x, i32(y));
      let motion = shiftColumn(l, word(u.back + 2u) == 1u, u.zero);
      if (ok) { nearer = select(motion, still, rf < rb); }
      // One nibble per neighbour for gateFollowsShift. With just one
      // translating lead (p0 = 2), finish its follow word on side two.
      let changed = amax3(abs(pin3(motion - still, u.zero))) > u.thr2;
      let info = select(0u, 1u, changed) | select(0u, 2u, rb > u.thr)
        | select(0u, 4u, !pb.inside) | select(0u, 8u, rf > u.thr);
      if (u.side == 0u) { hold[i] = info; }
      else if (u.p0 == 2u) {
        // From the low bit up: distinguishes, misses, outside, changed.
        // 9 fits the movement alone. 3 fits staying put alone.
        let before = hold[i];
        let sure0 = before == 9u;
        let sure1 = info == 9u;
        let may0 = sure0 || (before & 12u) == 12u;
        let may1 = sure1 || (info & 12u) == 12u;
        let deny0 = (before & 5u) == 1u && !sure0;
        let deny1 = (info & 5u) == 1u && !sure1;
        let lone = (sure0 || sure1) && !deny0 && !deny1;
        hold[i] = select(0u, 1u, sure0 && sure1) | select(0u, 2u, may0 && may1)
          | select(0u, 4u, lone) | select(0u, 8u, before == 3u || info == 3u);
      } else { hold[i] |= info << 4u; }
    } else if (ok) {
      if (rf < rb) { nearer = texC(x, i32(y)); }
      else if (shifted) { nearer = shiftColumn(l, word(u.back + 2u) == 1u, u.zero); }
      else if (kindOf(u.back) == 0u) { nearer = shiftedColumn(u.back, g.x, y); }
      else { nearer = tmp[i].rgb; }
    }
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

@compute @workgroup_size(16, 16)
fn holdsLight(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  light(g, l, w, false);
}

@compute @workgroup_size(16, 16)
fn holdsShift(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  light(g, l, w, true);
}

// layers.lighting's last steps (order.ts `finished`) from u.at into u.grid. Each row of workgroups finishes one
// neighbour, one workgroup per channel. They only select, so the card makes them to the bit: a cell counting no more
// than a fifth of its 1600 pixels takes the channel's median over the other cells (the lower middle; 0 when none), then
// each cell the median of its 3 x 3 cells, the edge repeated.
// Keep ties in cell order, including signed zeros. Every other equal finite value has the same bits.
@group(0) @binding(18) var<storage, read_write> hgrid: array<f32>;
const GRID_CELLS: u32 = CW * CH;
var<workgroup> gv: array<f32, GRID_CELLS>;
var<workgroup> gsum: atomic<u32>;
var<workgroup> gcounts: vec4u;
var<workgroup> gzero: u32;

@compute @workgroup_size(256)
fn holdsGrid(@builtin(workgroup_id) w: vec3u, @builtin(local_invocation_index) l: u32) {
  let ch = 3u * w.y + w.x;
  if (l == 0u) { atomicStore(&gsum, 0u); }
  if (l < 8u) { atomicStore(&blocks[l], 0u); }
  workgroupBarrier();
  var data: array<f32, 7>;
  var valid = 0u;
  var below = 0u;
  var above = 0u;
  var minusZero = 0u;
  var sum = 0u;
  for (var i = 0u; i < 6u; i++) {
    let k = l + i * 256u;
    if (k < GRID_CELLS) {
      let at = u.at + 2u * (ch * GRID_CELLS + k);
      let count = cells[at + 1u];
      let v = cells[at];
      let ok = count > 320.0;
      gv[k] = select(INF, v, ok);
      if (ok) {
        data[i] = v;
        let bit = 1u << i;
        valid |= bit;
        if (v < 0.0) { below |= bit; }
        if (v > 0.0) { above |= bit; }
        if (bitcast<u32>(v) == 0x80000000u) { minusZero = 1u << 24u; }
      }
      // A fresh cell without samples is (INF, 0). A skipped cell is (0, 0). One invalid cell puts
      // this channel over the pixel budget, even when every other cell is empty.
      let validCell = select(abs(v) < INF, v == INF, count == 0.0);
      let bad = u.p0 != 0u && !(validCell && count >= 0.0 && count <= 1600.0 && count == floor(count));
      sum += select(u32(count), W * H + 1u, bad);
    }
  }
  atomicAdd(&gsum, sum);
  // A residue of 1296 cells modulo eight has 162 cells. Each count fits in one byte.
  let part = countOneBits(valid) | (countOneBits(below) << 8u) | (countOneBits(above) << 16u) | minusZero;
  atomicAdd(&blocks[l & 7u], part);
  workgroupBarrier();
  if (l == 0u) {
    var counts4 = vec4u(0u);
    for (var i = 0u; i < 8u; i++) {
      let p = atomicLoad(&blocks[i]);
      counts4 += vec4u(p, p >> 8u, p >> 16u, p >> 24u) & vec4u(255u);
    }
    gcounts = counts4;
  }
  let stats = workgroupUniformLoad(&gcounts);
  let m = stats.x;
  if (m < GRID_CELLS) {
    var whole = 0.0;
    if (m != 0u) {
      let rank = (m - 1u) / 2u;
      let negative = rank < stats.y;
      let positiveAt = m - stats.z;
      if (negative || rank >= positiveAt) {
        let members = select(above, below, negative);
        let offset = select(positiveAt, 0u, negative);
        let best = cellRank(l, rank - offset, data, members, negative, 0u);
        whole = bitcast<f32>(best.x ^ select(0u, 0xffffffffu, negative));
      } else if (stats.w != 0u) {
        // Only the zeros can differ in sign at equal value. Ineligible cells still hold INF.
        if (l == 0u) {
          var left = rank - stats.y;
          for (var k = 0u; k < GRID_CELLS; k++) {
            let v = gv[k];
            if (v != 0.0) { continue; }
            if (left == 0u) { gzero = bitcast<u32>(v); break; }
            left--;
          }
        }
        whole = bitcast<f32>(workgroupUniformLoad(&gzero));
      }
    }
    for (var i = 0u; i < 6u; i++) {
      let k = l + i * 256u;
      if (k < GRID_CELLS && (valid & (1u << i)) == 0u) { gv[k] = whole; }
    }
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

// Both neighbours must disagree with every moving track, and neither may
// follow the lead. A failed tag leaves SENT in place for holdsBits to reject.
@compute @workgroup_size(16, 16)
fn holdsPair(@builtin(global_invocation_id) g: vec3u) {
  let y = g.y + u.y0;
  if (g.x >= W || y >= H || g.y >= u.rows) { return; }
  if (g.x == 0u && g.y == 0u) { atomicAdd(&hres[u.p1 + 4u + u.side], u.rows); }
  let i = y * W + g.x;
  let tag = abs(diff[i].w);
  var told = tag == f32(u.slot + 1u);
  if (!told && tag != f32(u.slot)) { return; }
  // Only the low byte holds output flags. Each neighbour uses one of the next two bytes.
  // All bands of the first finish before the second starts.
  var first = 0u;
  if (u.side == 1u) {
    first = (masks[i] >> 8u) & 255u;
    if ((first & TOLD_RAN) != 0u && ((first & TOLD) == 0u || (first & 2u) != 0u)) { told = false; }
  }
  if (told && u.p0 > 0u) {
    let x = i32(g.x);
    let a = texA(x, i32(y));
    for (var k = 0u; k < u.p0; k++) {
      if (!(rough(placeOf(u.mv + 32u * k, x, i32(y), 0, 0), a) > u.thr)) { told = false; break; }
    }
  }
  var word = TOLD_RAN;
  if (told) { word |= TOLD | pairMask(g, y, false); }
  masks[i] = (first | (word << (8u * u.side))) << 8u;
}

// A workgroup covers 16 rows of one word each. Consecutive lanes read
// consecutive pixels. A lane contributes its bit only for a proven hold.
var<workgroup> keptWords: array<atomic<u32>, 16>;

@compute @workgroup_size(256)
fn holdsBits(@builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  if (l == 0u) { atomicStore(&hcount, 0u); }
  if (l < 16u) { atomicStore(&keptWords[l], 0u); }
  workgroupBarrier();
  let y0 = w.y * 16u;
  let b = l & 31u;
  let x = w.x * 32u + b;
  for (var row = l >> 5u; row < 16u; row += 8u) {
    let y = y0 + row;
    if (y >= u.rows) { continue; }
    let i = (u.y0 + y) * W + x;
    var both = TOLD;
    var either = 0u;
    let pair = masks[i] >> 8u;
    for (var s = 0u; s < 2u; s++) {
      if (((u.side >> s) & 1u) != 0u) {
        let m = pair >> (8u * s);
        if ((m & TOLD_RAN) == 0u) { atomicAdd(&hcount, 1u); }
        both &= m;
        either |= m;
      }
    }
    masks[i] = SENT;
    if ((either & 3u) == 1u && both != 0u) { atomicOr(&keptWords[row], 1u << b); }
  }
  workgroupBarrier();
  if (l < 16u && y0 + l < u.rows) {
    hold[HOLDS + (u.y0 + y0 + l) * (W / 32u) + w.x] = atomicLoad(&keptWords[l]);
  }
  if (l == 0u) {
    let c = atomicLoad(&hcount);
    if (c != 0u) { atomicAdd(&hres[u.p1 + 7u], c); }
    if (w.x == 0u && w.y == 0u) {
      atomicAdd(&hres[u.p1 + 6u], u.rows);
      hold[TAG] = u.at;
    }
  }
}
