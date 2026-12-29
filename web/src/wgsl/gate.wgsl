// The gate of a moved output (slice 6, steps 4 and 5; tabgate1 design 2.2 (9), (10)): compiled after arithmetic.wgsl and
// render.wgsl, so that a pixel's `shows`, texel(), movedAt(), ranges4() and the plan are the render's own, read right
// after the engine's output of the same plan. Its own buffers follow render.wgsl's bindings (0 to 10).
//
// The mask word, one u32 a pixel: bit 0 bad (evaluate.made_up's `bad`, ev:567), 1 ghost (ev:568), 2 apart (ev:582),
// 3 stuck (ev:585), 4 torn (ev:586), 5 carried (ev:593), 6 bare (render._single), 7 the centre of a block (cli._bare).
// Bad, ghost and bare are borderA's flags where frame n does not show the pixel, elsewhere false.
//
// The follows word, one u32 a pixel of the source frame the outputs are made from (evaluate._follows, ev:325-347), four
// bits a moving track s (the host's order): 4s strict (`follows`), 4s + 1 may (`follows` with `readable`), 4s + 2 lone,
// 4s + 3 held (a neighbour proves the pixel holds still against the track, before ALONE's dilation). Strict and may are
// 0 at the shot's first and last frame (ev:347 gives none there). Kept in `follow` before the host's records
// (src/gate/follows.ts: the holds plane and its tag at HOLDS and TAG, written by src/wgsl/holds.wgsl; the identity's
// positions at IDENT, each source frame's steps, each output's readings and far, each output's CARRY integers).
//
// The results, RESULT_WORDS a output from `gate.at`: [0, 8) the count of mask bit k, [8, 16) the most of mask bit k in any
// 15 x 15 window (zero padding, evaluate._patch) for the bits in BOXED, then the rows each pass covered: 16 the masks,
// 17 the row sums, 18 the windows, 19 stuck and torn, and on the first output of a source frame 20 its follows,
// 21 and 22 the dilation's two halves. A pass cut in bands adds its band's rows there, so the host sees that every row
// ran. 23 counts the bands of gateMasks that found the holds plane tagged other than the output expects (must be 0).
// 24 the rows of detail gateDetail covered (step 7: DETAIL_ROWS, src/gate/drag.ts). 25 the bare block's depth,
// 26 the rows gateBlockDepth covered.
//
// Bindings (one layout, 8 storage buffers, WebGPU's limit): 0 store, 1 table, 2 colour, 3 plan, 7 moved, 8 sideV
// (render's), 11 mask, 12 results, 13 sums, 14 gate (a uniform at a dynamic offset: one entry a band), 15 follow.
//   gateMasks:       store, table, colour, plan, moved, sideV, mask (w), sums (w), follow, results (w), gate
//   gateFollows:     store, table, colour, plan, follow (w), results (w), gate
//   gateHeldRows:    follow, sums (w), results (w), gate
//   gateHeldColumns: sums, follow (w), results (w), gate
//   gateStuck:       store, table, colour, plan, moved, sideV, mask (w), follow, results (w), gate
//   gateRows:        mask, sums (w), results (w), gate
//   gateWindows:     sums, mask (w), results (w), gate
//   gateBlockDepth:  mask, results (w), gate
//   gatePatches:     fourMasks (the same binding as mask), results (w), gate
//   gateDetail:      plan, moved, sideV, results (w), gate, sums (w)
// The three detail maps follow the first W * H words of sums. Reversal passes bind only the maps.

// before, after: the layers of frames n - 1 and n + 1 (NONE past the shot); moving: the moving tracks; records: the
// offset in `follow` of this frame's or this output's records; interior: 0 < n < count - 1; holds: the tag of the plane
// this output's carried reads (NONE: the reference reads no proof here, carried is all false); carry: the offset of the
// lead's CARRY integers (NONE: decided per pixel by carry2, CARRY ** 2, the lead not separable); detail: the offset
// (floats) in the detail ring, NONE when the mask pass has no detail to write.
// In gateMasks, selective 1 marks possible failures for a later comparison.
// With 2 the sole track's full flags are ready from the lighting proof.
// gateFollowsShift uses carry for the lead's saved comparison index, or NONE.
struct Gate {
  y0: u32, rows: u32, at: u32, layerA: u32, layerB: u32, moving: u32, records: u32, before: u32,
  after: u32, interior: u32, holds: u32, carry: u32, detail: u32, selective: u32, carry2: f32, strictOnly: u32,
}

@group(0) @binding(11) var<storage, read_write> mask: array<u32>;
@group(0) @binding(11) var<storage, read_write> fourMasks: array<vec4u>;
@group(0) @binding(12) var<storage, read_write> results: array<atomic<u32>>;
// per pixel, the 15 pixels of its row around it summed for each mask bit k in BOXED, in bits 4k to 4k + 3 (15 at most);
// between a source frame's follows and its outputs, the held bits of the 13 pixels of its row around it (the dilation)
@group(0) @binding(13) var<storage, read_write> sums: array<u32>;
@group(0) @binding(14) var<uniform> gate: Gate;
@group(0) @binding(15) var<storage, read_write> follow: array<u32>;

const M_BAD: u32 = 1u;
const M_GHOST: u32 = 2u;
const M_APART: u32 = 4u;
const M_STUCK: u32 = 8u;
const M_TORN: u32 = 16u;
const M_CARRIED: u32 = 32u;
const M_BARE: u32 = 64u;
const M_CENTRE: u32 = 128u;
const BLOCK_DEPTH: u32 = 25u;
const BLOCK_DONE: u32 = 26u;
const MOST: u32 = 8u;
const DONE: u32 = 16u;
const HALF: i32 = 7;
const NONE: u32 = 0xffffffffu;
// evaluate.ALONE, REACH ** 2
const ALONE: i32 = 6;
const REACH2: f32 = 4.0;
const STRICT_BITS: u32 = 0x11111111u;
const ONE_BITS: u32 = 0x44444444u;
const HELD_BITS: u32 = 0x88888888u;
// follows.ts RECORD (4 + a Move's 36 words); a follows record also holds its positions, a stuck record far's integers
const RECORD: u32 = 40u;
// the mask bits whose window maxima are made (bad, ghost, stuck, torn, carried, bare)
override BOXED: u32 = 123u;
// follows.ts HOLDS, TAG, IDENT: the holds plane, its tag, the identity's positions in `follow`
override HOLDS: u32;
override TAG: u32;
override IDENT: u32;

fn shiftPixel(x: i32, y: i32) -> vec3f { return src[u32(cy(y)) * W + u32(cx(x))].rgb; }
fn shiftX(j: u32) -> f32 { return plan.lead.wx[j]; }
fn shiftY(j: u32) -> f32 { return plan.lead.wy[j]; }

@compute @workgroup_size(16, 16)
fn gateDiagonal(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  let base = vec2i(w.xy * 16u) + vec2i(plan.lead.baseX, plan.lead.baseY);
  shiftRows(base, false, l, plan.zero);
  if (g.x >= W || g.y >= H) { return; }
  dst[g.y * W + g.x] = vec4f(shiftColumn(l, false, plan.zero), 0.0);
}

var<workgroup> gcount: array<atomic<u32>, 7>;
var<workgroup> gmost: array<atomic<u32>, 8>;
var<workgroup> scount: array<atomic<u32>, 2>;

fn most3(v: vec3f) -> f32 { return max(max(v.r, v.g), v.b); }

// The output as render.at makes it (before the guard): the moved frame clamped where frame n shows the pixel, the
// border's image (sideV) else.
fn imageOf(i: u32, x: i32, y: i32) -> vec3f {
  if (shows(plan.lead, x, y)) { return clamp(moved[i].rgb, vec3f(0.0), vec3f(1.0)); }
  return sideV[i].rgb;
}

// Stuck, torn and carried judge frame n's pixel where the output is made up or a ghost, the output elsewhere.
// The gate stops after borderA. Only display and packed outputs run borderB to finish sideN.
fn judged(i: u32, x: i32, y: i32, bits: u32, src: vec3f) -> vec3f {
  if ((bits & (M_BAD | M_GHOST)) != 0u) { return src; }
  return imageOf(i, x, y);
}

// How far the lead alone would change frame n's pixel, also where the output keeps a graphic in place (render.wgsl `keep`).
fn leadChange(i: u32, src: vec3f) -> f32 {
  if (abs(moved[i].a) >= 1.0) { return padd(abs(moved[i].a), -1.0, plan.zero); }
  return most3(abs(moved[i].rgb - src));
}

fn displacement2(d: vec2f, z: f32) -> f32 {
  return prod(d.x, d.x, z) + prod(d.y, d.y, z);
}

// Carried (evaluate.carried, ev:423-433, on the same judged image): frame n's proof holds the pixel (the plane, tagged
// gate.holds), the lead shows it and moved it CARRY px or more (3, or live Auto's: the host's integers at gate.carry, else float32 per
// pixel), and the judged image lies over NEAR from frame n's pixel. gate.holds NONE: no proof is read, none carried.
// The source colour is already in hand here. A bad pixel or ghost is judged at its source colour.
fn carriedAt(i: u32, x: i32, y: i32, bits: u32, error: f32) -> bool {
  if (gate.holds == NONE || (bits & (M_BAD | M_GHOST)) != 0u || !(error > plan.near)) { return false; }
  if (((follow[HOLDS + (i >> 5u)] >> (i & 31u)) & 1u) == 0u || !shows(plan.lead, x, y)) { return false; }
  if (gate.carry != NONE) {
    return follow[gate.carry + u32(x)] >= follow[gate.carry + W + u32(y)];
  }
  let z = plan.zero;
  let d = displaced(plan.lead.e, x, y, z);
  return displacement2(d, z) >= gate.carry2;
}

// The mask word of rows [y0, y0 + rows) and the counts of bad, ghost, apart, bare and carried. A pixel that `keep` doubts is a ghost.
// apart (ev:580-582): over tau from both frames around t, floor(t) and floor(t) + 1 within the shot, in float32.
@compute @workgroup_size(16, 16)
fn gateMasks(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  let y = gate.y0 + g.y;
  let x = i32(g.x);
  let i = y * W + g.x;
  let lid = g.xy % 16u;
  let merged = gate.detail != NONE && gate.y0 + w.y * 16u < DETAIL_ROWS;
  var image = vec3f(0.0);
  if (g.x < W && y < H) { image = imageOf(i, x, i32(y)); }
  if (merged) {
    lum[(lid.y + 4u) * 24u + lid.x + 4u] = channelMean(image);
    // Eight rows of 24 above and below, then eight columns on the sides.
    if (l < 192u) { loadChannel(w, l % 24u, l / 24u + select(0u, 16u, l >= 96u)); }
    if (l < 128u) { loadChannel(w, l % 8u + select(0u, 16u, l % 8u >= 4u), 4u + l / 8u); }
  }
  if (g.x < W && g.y < gate.rows) {
    var bits = 0u;
    if (!shows(plan.lead, x, i32(y))) {
      let flags = bitcast<u32>(sideV[i].a);
      if ((flags & BAD) != 0u) { bits |= M_BAD; }
      if ((flags & GHOST) != 0u) { bits |= M_GHOST; }
      if ((flags & BARE) != 0u) { bits |= M_BARE; atomicAdd(&gcount[6], 1u); }
    } else if (moved[i].a <= -1.0) { bits |= M_GHOST; }
    let later = gate.layerB == plan.layer;
    let src = texel(select(gate.layerA, gate.layerB, later), x, i32(y));
    let error = most3(abs(image - src));
    if (carriedAt(i, x, i32(y), bits, error)) {
      bits |= M_CARRIED;
      atomicAdd(&gcount[5], 1u);
    }
    if (gate.selective != 0u) {
      // With one moving lead every strict match also sets may. Both stuck and torn
      // require a judged pixel near its source and a large change before clamping.
      let near = error <= plan.tau || (bits & (M_BAD | M_GHOST)) != 0u;
      let change = leadChange(i, src);
      let stuck = near && change > 2.0 * plan.tau;
      let torn = near && change > plan.near && shows(plan.lead, x, i32(y));
      if (gate.selective == 1u) {
        sums[i] = select(0u, M_STUCK, stuck) | select(0u, M_TORN, torn);
      } else if (stuck || torn) {
        // With a single moving lead, strict implies may. Both failures
        // require a displacement of at least REACH at this very pixel.
        let word = follow[i];
        if ((word & (STRICT_BITS | ONE_BITS)) != 0u) {
          let o = gate.records;
          var far: bool;
          if (follow[o + 1u] == 1u) {
            far = follow[follow[o + 2u] + g.x] >= follow[follow[o + 3u] + y];
          } else {
            let z = plan.zero;
            let d = displaced(moveAt(o + 4u).e, x, i32(y), z);
            far = displacement2(d, z) >= REACH2;
          }
          if (far && stuck && (word & STRICT_BITS) != 0u) {
            bits |= M_STUCK;
            atomicAdd(&gcount[3], 1u);
          }
          if (far && torn && (word & ONE_BITS) != 0u && isolated(x, i32(y), word)) {
            bits |= M_TORN;
            atomicAdd(&gcount[4], 1u);
          }
        }
      }
    }
    // A match to the nearest drawing rules out a difference from both.
    if (error > plan.tau) {
      let other = select(gate.layerB, gate.layerA, later);
      if (most3(abs(image - texel(other, x, i32(y)))) > plan.tau) { bits |= M_APART; }
    }
    mask[i] = bits;
    for (var k = 0u; k < 3u; k++) { if (((bits >> k) & 1u) != 0u) { atomicAdd(&gcount[k], 1u); } }
  }
  workgroupBarrier();
  if (merged) { storeDetail(g, lid, l, w); }
  if (l < 7u) {
    let c = atomicLoad(&gcount[l]);
    if (c != 0u) { atomicAdd(&results[gate.at + l], c); }
  }
  if (l == 0u && w.x == 0u && w.y == 0u) {
    atomicAdd(&results[gate.at + DONE], gate.rows);
    if (gate.selective == 2u) { atomicAdd(&results[gate.at + DONE + 3u], gate.rows); }
    if (gate.holds != NONE && follow[TAG] != gate.holds) { atomicAdd(&results[gate.at + DONE + 7u], 1u); }
  }
}

// ---- the follows of a source frame (evaluate._follows, ev:325-347)

fn fl(o: u32) -> f32 { return bitcast<f32>(follow[o]); }

// a Move (render.wgsl) from its 36 words in `follow` (follows.ts, render/index.ts writeMove)
fn moveAt(o: u32) -> Move {
  var m: Move;
  m.kind = follow[o];
  m.wholeY = follow[o + 1u];
  m.wholeX = follow[o + 2u];
  m.known = follow[o + 3u];
  m.baseY = bitcast<i32>(follow[o + 4u]);
  m.baseX = bitcast<i32>(follow[o + 5u]);
  m.x0 = bitcast<i32>(follow[o + 6u]);
  m.x1 = bitcast<i32>(follow[o + 7u]);
  m.y0 = bitcast<i32>(follow[o + 8u]);
  m.y1 = bitcast<i32>(follow[o + 9u]);
  m.inner = follow[o + 10u];
  for (var k = 0u; k < 8u; k++) {
    m.wy[k] = fl(o + 12u + k);
    m.wx[k] = fl(o + 20u + k);
    m.e[k] = fl(o + 28u + k);
  }
  return m;
}

struct Told { off: f32, valid: bool }

// geometry.interval_residual at one pixel: how far `a` lies outside frame `layer`'s 3 x 3 range read bilinear where the
// move maps the pixel, and whether that lies inside the frame. Separable: the host's positions at `pos` (grid_sample's,
// as render.wgsl missOf reads a reading's); else per pixel from the move and its low parts.
fn residualOf(layer: u32, separable: bool, pos: u32, m: Move, x: i32, y: i32, a: vec3f) -> Told {
  var ix: f32;
  var iy: f32;
  var valid: bool;
  if (separable) {
    ix = fl(pos + u32(x));
    iy = fl(pos + W + u32(y));
    valid = ix >= 0.0 && iy >= 0.0;
  } else {
    let p = readPosition(m, x, y);
    valid = p.valid;
    ix = p.x;
    iy = p.y;
  }
  if (!valid) { return Told(0.0, false); }
  return Told(followResidual(layer, ix, iy, a, false, vec2i(0)), true);
}

fn frameRecord() -> u32 { return RECORD + W + H; }
fn outputRecord() -> u32 { return RECORD + W + H; }

// Compare each track on the same clamped samples as movedAt, in the
// same order. A tile is reused only after all reads of the last track.
fn followTile(layer: u32, base: vec2i, l: u32) {
  for (var k = l; k < 529u; k += 256u) {
    shiftTile[k] = texel(layer, base.x + i32(k % 23u) - 3, base.y + i32(k / 23u) - 3);
  }
  workgroupBarrier();
}

fn followPixel(m: Move, l: u32) -> vec3f {
  let z = plan.zero;
  for (var k = l; k < 368u; k += 256u) {
    var col = prod3(shiftTile[k], m.wy[0], z);
    for (var j = 1u; j < 8u; j++) {
      col = col + prod3(shiftTile[k + 23u * j], m.wy[j], z);
    }
    shiftCols[k] = col;
  }
  workgroupBarrier();
  let k = l / 16u * 23u + l % 16u;
  var acc = prod3(shiftCols[k], m.wx[0], z);
  for (var j = 1u; j < 8u; j++) {
    acc = acc + prod3(shiftCols[k + j], m.wx[j], z);
  }
  return acc;
}

fn distinguishes(shifted: vec3f, original: vec3f, tau: f32) -> bool {
  return most3(abs(shifted - original)) > 2.0 * tau;
}

fn followResidual(layer: u32, ix: f32, iy: f32, a: vec3f, tiled: bool, base: vec2i) -> f32 {
  let b = bi(ix, iy);
  var corners: Corners;
  if (tiled) { corners = tileCorners(b, base); }
  let bounds = sampledRange(layer, b, plan.zero, corners);
  return most3(max(bounds.lo - a, vec3f(0.0)) + max(a - bounds.hi, vec3f(0.0)));
}

@compute @workgroup_size(16, 16)
fn gateFollows(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  followsCore(g, l, w);
}

var<workgroup> nearbyTear: atomic<u32>;

// Compute the whole group if a possible tear needs any of its held bits.
// The selection covers the entire frame before the first band reads it.
@compute @workgroup_size(16, 16)
fn gateFollowsSelected(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  if (l == 0u) { atomicStore(&nearbyTear, 0u); }
  workgroupBarrier();
  let span = 16u + 2u * u32(ALONE);
  for (var k = l; k < span * span; k += 256u) {
    let x = w.x * 16u + k % span - u32(ALONE);
    let y = gate.y0 + w.y * 16u + k / span - u32(ALONE);
    if (x < W && y < H && (sums[y * W + x] & M_TORN) != 0u) { atomicStore(&nearbyTear, 1u); }
  }
  workgroupBarrier();
  let i = (gate.y0 + g.y) * W + g.x;
  if (g.x < W && g.y < gate.rows && sums[i] == 0u && atomicLoad(&nearbyTear) == 0u) {
    follow[i] = 0u;
    if (l == 0u && w.x == 0u && w.y == 0u) { atomicAdd(&results[gate.at + DONE + 4u], gate.rows); }
    return;
  }
  followsCore(g, l, w);
}

// Both neighbours exist. Each track translates on two fractional axes
// or stands still. A zero step cannot tell movement from stillness.
// Use one nibble per track so the two sides combine without repacking.
@compute @workgroup_size(16, 16)
fn gateFollowsShift(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  if (l == 0u && w.x == 0u && w.y == 0u) { atomicAdd(&results[gate.at + DONE + 4u], gate.rows); }
  let x = min(g.x, W - 1u);
  let y = min(gate.y0 + g.y, H - 1u);
  let origin = vec2i(w.xy * 16u) + vec2i(0, i32(gate.y0));
  // The tile pass binds the prepared drawing at the moved-image slot.
  let a = moved[y * W + x].rgb;
  let tau = plan.tau;
  var sure = vec2u(0u);
  var leaves = vec2u(0u);
  var deny = 0u;
  var held = 0u;
  for (var j = 0u; j < 2u; j++) {
    let layer = select(gate.before, gate.after, j == 1u);
    var unshifted: vec3f;
    var changed = false;
    var info = 0u;
    if (gate.carry == NONE) {
      followTile(layer, origin, l);
      changed = followResidual(layer, fl(IDENT + x), fl(IDENT + W + y), a, true, origin) > tau;
      unshifted = shiftTile[(l / 16u + 3u) * 23u + l % 16u + 3u];
      workgroupBarrier();
    } else if (g.y < gate.rows) {
      info = follow[y * W + x] >> (4u * j);
      changed = (info & 8u) != 0u;
      unshifted = texel(layer, i32(x), i32(y));
    }
    for (var s = 0u; s < gate.moving; s++) {
      var outside = false;
      var tells = false;
      var misses = false;
      if (s == gate.carry) {
        outside = (info & 4u) != 0u;
        tells = (info & 1u) != 0u;
        misses = (info & 2u) != 0u;
      } else {
        let o = gate.records + (j * gate.moving + s) * frameRecord();
        let m = moveAt(o + 4u);
        let base = origin + vec2i(m.baseX, m.baseY);
        followTile(layer, base, l);
        let value = followPixel(m, l);
        if (g.y < gate.rows && m.wholeX == 0u) {
          let pos = follow[o + 2u];
          let ix = fl(pos + x);
          let iy = fl(pos + W + y);
          outside = ix < 0.0 || iy < 0.0;
          tells = distinguishes(value, unshifted, tau);
          if (!outside && tells) { misses = followResidual(layer, ix, iy, a, true, base) > tau; }
        }
        workgroupBarrier();
      }
      let bit = 1u << (4u * s);
      if (outside) {
        if (changed) { leaves[j] |= bit; }
      } else if (tells) {
        if (changed && !misses) { sure[j] |= bit; }
        else {
          deny |= bit;
          if (!changed && misses) { held |= bit; }
        }
      }
    }
  }
  if (g.x >= W || g.y >= gate.rows) { return; }
  let strict = sure.x & sure.y;
  let may = (sure.x | leaves.x) & (sure.y | leaves.y);
  let lone = (sure.x | sure.y) & ~deny;
  let both = strict | (may << 1u);
  let full = both | (lone << 2u) | (held << 3u);
  follow[y * W + x] = select(full, select(0u, both, strict != 0u), gate.strictOnly != 0u);
}

// Frame n's follows word of rows [y0, y0 + rows), before the dilation: per neighbour m (n - 1, n + 1 within the shot),
// `here` and `inside` under the identity, then per moving track its step's `there`, `valid` and `tells` (frame m moved
// by the step against itself, over 2 tau), `sure`; strict and may hold where every neighbour says so, one, deny and held
// where any does (ev:330-345). The lone bit is one and not deny; ALONE's dilation of held takes it off after.
// `tells` costs 64 reads, so it is asked only where it can count: the step alone explains the pixel by either neighbour
// (else nothing is sure, and deny takes nothing away), or the pixel alone holds still by this one.
fn followsCore(g: vec3u, l: u32, w: vec3u) {
  if (l == 0u && w.x == 0u && w.y == 0u) { atomicAdd(&results[gate.at + DONE + 4u], gate.rows); }
  let y = gate.y0 + g.y;
  if (g.x < W && g.y < gate.rows) {
    let x = i32(g.x);
    let yi = i32(y);
    let tau = plan.tau;
    let a = texel(plan.layer, x, yi);
    let layers = vec2u(gate.before, gate.after);
    // a bit a track, by neighbour: the step's place lies inside, the step alone explains, stillness alone, the step leaves
    var valid = vec2u(0u);
    var fits = vec2u(0u);
    var stays = vec2u(0u);
    var leaves = vec2u(0u);
    var none: Move;
    for (var j = 0u; j < 2u; j++) {
      if (layers[j] == NONE) { continue; }
      let id = residualOf(layers[j], true, IDENT, none, x, yi, a);
      // A strict match must beat staying put on both sides. A tear alone
      // needs the pixels which favour a track on only one side.
      if (gate.strictOnly != 0u && !(id.valid && id.off > tau)) {
        follow[y * W + g.x] = 0u;
        return;
      }
      for (var s = 0u; s < gate.moving; s++) {
        let o = gate.records + (j * gate.moving + s) * frameRecord();
        let r = residualOf(layers[j], follow[o + 1u] == 1u, follow[o + 2u], moveAt(o + 4u), x, yi, a);
        let bit = 1u << s;
        let changed = id.valid && id.off > tau;
        if (r.valid) { valid[j] |= bit; }
        if (r.valid && changed && r.off <= tau) { fits[j] |= bit; }
        if (r.valid && id.valid && id.off <= tau && r.off > tau) { stays[j] |= bit; }
        if (!r.valid && changed) { leaves[j] |= bit; }
      }
    }
    if (gate.strictOnly != 0u && (fits.x & fits.y) == 0u) {
      follow[y * W + g.x] = 0u;
      return;
    }
    var strict = 0xffffffffu;
    var may = 0xffffffffu;
    var one = 0u;
    var deny = 0u;
    var held = 0u;
    for (var j = 0u; j < 2u; j++) {
      if (layers[j] == NONE) { continue; }
      var ask = valid[j] & (fits.x | fits.y | stays[j]);
      if (gate.strictOnly != 0u) { ask = fits[j] & (fits[1u - j] | leaves[1u - j]); }
      var tells = 0u;
      for (var s = 0u; s < gate.moving; s++) {
        if (((ask >> s) & 1u) == 0u) { continue; }
        let movedPixel = movedAt(layers[j], moveAt(gate.records + (j * gate.moving + s) * frameRecord() + 4u), x, yi);
        if (distinguishes(movedPixel, texel(layers[j], x, yi), tau)) { tells |= 1u << s; }
      }
      let sure = fits[j] & tells;
      strict &= sure;
      may &= sure | leaves[j];
      one |= sure;
      deny |= tells & ~sure;
      held |= stays[j] & tells;
    }
    if (gate.interior == 0u) {
      strict = 0u;
      may = 0u;
    }
    let lone = select(one & ~deny, 0u, gate.strictOnly != 0u);
    var word = 0u;
    for (var s = 0u; s < gate.moving; s++) {
      word |= (((strict >> s) & 1u) << (4u * s)) | (((may >> s) & 1u) << (4u * s + 1u)) | (((lone >> s) & 1u) << (4u * s + 2u)) | (((held >> s) & 1u) << (4u * s + 3u));
    }
    follow[y * W + g.x] = word;
  }
}

// layers.dilate(held, ALONE) (a 13 x 13 square, max_pool2d's padding adds nothing), its rows: each pixel's held bits of
// the 13 pixels of its row around it, those past the frame left out
@compute @workgroup_size(16, 16)
fn gateHeldRows(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  let y = gate.y0 + g.y;
  if (g.x < W && g.y < gate.rows) {
    var s = 0u;
    for (var dx = -ALONE; dx <= ALONE; dx++) {
      let x = i32(g.x) + dx;
      if (x >= 0 && x < i32(W)) { s |= follow[y * W + u32(x)] & HELD_BITS; }
    }
    sums[y * W + g.x] = s;
  }
  if (l == 0u && w.x == 0u && w.y == 0u) { atomicAdd(&results[gate.at + DONE + 5u], gate.rows); }
}

// its columns: the held bits of the 13 rows around a pixel, over every row's row of 13 (so the band's neighbours'
// rows are read, which the rows half wrote whole before), and the lone bit kept only where none is held (ev:346)
@compute @workgroup_size(16, 16)
fn gateHeldColumns(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  let y = gate.y0 + g.y;
  if (g.x < W && g.y < gate.rows) {
    var near = 0u;
    for (var dy = -ALONE; dy <= ALONE; dy++) {
      let r = i32(y) + dy;
      if (r >= 0 && r < i32(H)) { near |= sums[u32(r) * W + g.x]; }
    }
    let i = y * W + g.x;
    let word = follow[i];
    follow[i] = (word & ~ONE_BITS) | (word & ONE_BITS & ~(near >> 1u));
  }
  if (l == 0u && w.x == 0u && w.y == 0u) { atomicAdd(&results[gate.at + DONE + 6u], gate.rows); }
}

// ---- stuck and torn of an output (evaluate.stuck, ev:350-394, without `still`)

// A candidate is isolated if at least one of its tracks has no held
// neighbour. A held pixel removes only that track from consideration.
fn isolated(x: i32, y: i32, word: u32) -> bool {
  var left = (word & ONE_BITS) << 1u;
  for (var r = max(0, y - ALONE); r <= min(i32(H) - 1, y + ALONE); r++) {
    for (var c = max(0, x - ALONE); c <= min(i32(W) - 1, x + ALONE); c++) {
      left &= ~follow[u32(r) * W + u32(c)];
      if (left == 0u) { return false; }
    }
  }
  return true;
}

// Rows [y0, y0 + rows): on the judged image (`judged`, held), a pixel within tau of frame n's own pixel there is stuck
// where it strictly follows a moving track and every track that may carry it would move it REACH px or more and change
// it over 2 tau; torn where it follows one alone and every moving track would move it REACH px or more inside frame n
// (render.shows) and change it over NEAR. A track's moved frame n: the engine's moved picture for the lead, the store
// read per pixel (movedAt) for another. far: the host's integers where separable, float32 per pixel else (class 2).
@compute @workgroup_size(16, 16)
fn gateStuck(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  if (l < 2u) { atomicStore(&scount[l], 0u); }
  workgroupBarrier();
  let y = gate.y0 + g.y;
  if (g.x < W && g.y < gate.rows) {
    let i = y * W + g.x;
    let fw = follow[i];
    // The mask already holds the border, change and carried flags.
    let strict = (fw & STRICT_BITS) != 0u;
    let lone = (fw & ONE_BITS) != 0u;
    if (strict || lone) {
      let x = i32(g.x);
      let yi = i32(y);
      let z = plan.zero;
      let tau = plan.tau;
      let bits = mask[i];
      let src = texel(plan.layer, x, yi);
      let error = most3(abs(judged(i, x, yi, bits, src) - src));
      let near = error <= tau;
      var stuck = near && strict;
      var torn = near && lone;
      for (var s = 0u; s < gate.moving && (stuck || torn); s++) {
        let may = ((fw >> (4u * s + 1u)) & 1u) != 0u;
        if (!torn && !may) { continue; }
        let o = gate.records + s * outputRecord();
        let m = moveAt(o + 4u);
        var far: bool;
        if (follow[o + 1u] == 1u) {
          far = follow[follow[o + 2u] + g.x] >= follow[follow[o + 3u] + y];
        } else {
          let d = displaced(m.e, x, yi, z);
          far = displacement2(d, z) >= REACH2;
        }
        if (!far) {
          if (may) { stuck = false; }
          torn = false;
          continue;
        }
        var change: f32;
        if (follow[o] == 1u) { change = leadChange(i, src); } else { change = most3(abs(movedAt(plan.layer, m, x, yi) - src)); }
        if (may && !(change > 2.0 * tau)) { stuck = false; }
        if (!(shows(m, x, yi) && change > plan.near)) { torn = false; }
      }
      if (torn && gate.selective != 0u) { torn = isolated(x, yi, fw); }
      mask[i] = bits | select(0u, M_STUCK, stuck) | select(0u, M_TORN, torn);
      if (stuck) { atomicAdd(&scount[0], 1u); }
      if (torn) { atomicAdd(&scount[1], 1u); }
    }
  }
  workgroupBarrier();
  if (l < 2u) {
    let c = atomicLoad(&scount[l]);
    if (c != 0u) { atomicAdd(&results[gate.at + 3u + l], c); }
  }
  if (l == 0u && w.x == 0u && w.y == 0u) {
    atomicAdd(&results[gate.at + DONE + 3u], gate.rows);
  }
}

// ---- the window maxima

// Spread eight mask bits into the low bit of successive nibbles, four, two and one at a time.
fn spread(m: u32) -> u32 {
  let a = (m | (m << 12u)) & 0x000f000fu;
  let b = (a | (a << 6u)) & 0x03030303u;
  return (b | (b << 3u)) & 0x11111111u;
}

// Each pixel's row sums of rows [y0, y0 + rows): the mask bits in BOXED over its 15 columns, those past the frame 0.
@compute @workgroup_size(16, 16)
fn gateRows(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  let y = gate.y0 + g.y;
  if (g.x < W && g.y < gate.rows) {
    var s = 0u;
    for (var dx = -HALF; dx <= HALF; dx++) {
      let x = i32(g.x) + dx;
      if (x >= 0 && x < i32(W)) { s += spread(mask[y * W + u32(x)] & BOXED); }
    }
    sums[y * W + g.x] = s;
  }
  if (l == 0u && w.x == 0u && w.y == 0u) { atomicAdd(&results[gate.at + DONE + 1u], gate.rows); }
}

// The windows centred on rows [y0, y0 + rows): each bit in BOXED summed over the 15 row sums of its column (rows past
// the frame 0), the most of each into results. Two lanes of 8 bits hold the even and the odd bits' sums: 225 at most.
@compute @workgroup_size(16, 16)
fn gateWindows(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  if (l < 8u) { atomicStore(&gmost[l], 0u); }
  workgroupBarrier();
  let y = gate.y0 + g.y;
  if (g.x < W && g.y < gate.rows) {
    var even = 0u;
    var odd = 0u;
    for (var dy = -HALF; dy <= HALF; dy++) {
      let r = i32(y) + dy;
      if (r >= 0 && r < i32(H)) {
        let s = sums[u32(r) * W + g.x];
        even += s & 0x0f0f0f0fu;
        odd += (s >> 4u) & 0x0f0f0f0fu;
      }
    }
    // Bit 6 is the top byte of the even lane. Only the centre's own invocation touches its mask.
    if ((even >> 24u) > 15u) { mask[y * W + g.x] |= M_CENTRE; }
    for (var k = 0u; k < 8u; k++) {
      if (((BOXED >> k) & 1u) != 0u) {
        let lane = select(odd, even, (k & 1u) == 0u);
        let v = (lane >> (8u * (k >> 1u))) & 255u;
        if (v != 0u) { atomicMax(&gmost[k], v); }
      }
    }
  }
  workgroupBarrier();
  if (l < 8u) {
    let v = atomicLoad(&gmost[l]);
    if (v != 0u) { atomicMax(&results[gate.at + MOST + l], v); }
  }
  if (l == 0u && w.x == 0u && w.y == 0u) { atomicAdd(&results[gate.at + DONE + 2u], gate.rows); }
}

// The last band of gateWindows dispatches this over the whole frame. A bare pixel counts towards
// the depth iff one window centred within seven pixels of it contains over 15 bare pixels.
@compute @workgroup_size(16, 16)
fn gateBlockDepth(@builtin(global_invocation_id) g: vec3u) {
  if (g.x >= W || g.y >= H) { return; }
  if (g.x == 0u) { atomicAdd(&results[gate.at + BLOCK_DONE], 1u); }
  if ((mask[g.y * W + g.x] & M_BARE) == 0u) { return; }
  for (var y = max(0, i32(g.y) - HALF); y <= min(i32(H) - 1, i32(g.y) + HALF); y++) {
    for (var x = max(0, i32(g.x) - HALF); x <= min(i32(W) - 1, i32(g.x) + HALF); x++) {
      if ((mask[u32(y) * W + u32(x)] & M_CENTRE) != 0u) {
        let depth = min(min(g.x + 1u, W - g.x), min(g.y + 1u, H - g.y));
        atomicMax(&results[gate.at + BLOCK_DEPTH], depth);
        return;
      }
    }
  }
}

// Live readings need no stored window centres. A bare pixel contributes to the
// depth iff some window containing it has over 15 bare pixels. Take the largest
// bare depth in each such window, then the largest over the windows.
const PATCH_SIDE = 16u + 2u * u32(HALF);
const PATCH_AREA = PATCH_SIDE * PATCH_SIDE;
const PATCH_ROWS = PATCH_SIDE * 16u;
var<workgroup> patchAny: atomic<u32>;
var<workgroup> patchPixels: array<vec2u, PATCH_AREA>;
var<workgroup> patchRows: array<vec2u, PATCH_ROWS>;

@compute @workgroup_size(16, 16)
fn gatePatches(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  var found = 0u;
  // Eight aligned vectors cover the 30 pixels and one unused pixel on either side.
  // The reference width is a multiple of four. Unwritten workgroup slots start at zero.
  if (l < PATCH_SIDE * 8u) {
    let x = w.x * 16u + l % 8u * 4u - 8u;
    let y = gate.y0 + w.y * 16u + l / 8u - u32(HALF);
    if (x < W && y < H) {
      let bits = fourMasks[(y * W + x) / 4u] & vec4u(BOXED);
      for (var j = 0u; j < 4u; j++) {
        let dx = l % 8u * 4u + j - 1u;
        if (dx < PATCH_SIDE && bits[j] != 0u) {
          let depth = min(min(x + j + 1u, W - (x + j)), min(y + 1u, H - y));
          let k = l / 8u * PATCH_SIDE + dx;
          patchPixels[k] = vec2u(spread(bits[j]), select(0u, depth, (bits[j] & M_BARE) != 0u));
          found |= bits[j];
        }
      }
    }
  }
  if (found != 0u) { atomicStore(&patchAny, 1u); }
  workgroupBarrier();
  let occupied = atomicLoad(&patchAny) != 0u;
  if (occupied) {
    for (var k = l; k < PATCH_ROWS; k += 256u) {
      let base = (k / 16u) * PATCH_SIDE + k % 16u;
      var row = vec2u(0u);
      for (var dx = 0u; dx <= 2u * u32(HALF); dx++) {
        let pixel = patchPixels[base + dx];
        row = vec2u(row.x + pixel.x, max(row.y, pixel.y));
      }
      patchRows[k] = row;
    }
  }
  workgroupBarrier();
  if (occupied && g.x < W && g.y < gate.rows) {
    var even = 0u;
    var odd = 0u;
    var deepest = 0u;
    for (var dy = 0u; dy <= 2u * u32(HALF); dy++) {
      let row = patchRows[l + dy * 16u];
      even += row.x & 0x0f0f0f0fu;
      odd += (row.x >> 4u) & 0x0f0f0f0fu;
      deepest = max(deepest, row.y);
    }
    if ((even >> 24u) > 15u) { atomicMax(&gmost[7], deepest); }
    for (var k = 0u; k < 7u; k++) {
      if (((BOXED >> k) & 1u) != 0u) {
        let lane = select(odd, even, (k & 1u) == 0u);
        let v = (lane >> (8u * (k >> 1u))) & 255u;
        if (v != 0u) { atomicMax(&gmost[k], v); }
      }
    }
  }
  workgroupBarrier();
  if (l < 8u) {
    let v = atomicLoad(&gmost[l]);
    if (v != 0u) { atomicMax(&results[gate.at + select(MOST + l, BLOCK_DEPTH, l == 7u)], v); }
  }
  if (l == 0u && w.x == 0u && w.y == 0u) {
    atomicAdd(&results[gate.at + DONE + 1u], gate.rows);
    atomicAdd(&results[gate.at + DONE + 2u], gate.rows);
    atomicAdd(&results[gate.at + BLOCK_DONE], gate.rows);
  }
}

// ---- the detail of an output, for `dragged` (step 7; evaluate._tiles, ev:273-274)

// the rows of detail made (src/gate/drag.ts DETAIL_ROWS: the tiles end there), the word that counts them, 1 / 3 as torch's
// mean over the channels takes it (the sum times float32(1 / 3))
const DETAIL_ROWS: u32 = 1024u;
const DETAIL: u32 = 24u;
const THIRD: f32 = 0.3333333432674408;

fn channelMean(c: vec3f) -> f32 {
  return prod((c.r + c.g) + c.b, THIRD, plan.zero);
}

// the channel means of a 16 x 16 block and the 4 px around it
var<workgroup> lum: array<f32, 576>;

// Rows [y0, y0 + rows) of the output's detail, into the ring's slot at gate.detail: per pixel y = (r + g + b) / 3 of the
// image render.at makes (`imageOf`, before the guard: what made_up hands to dragged, ev:559-563), less the mean of y over
// the 9 x 9 around it inside the frame (avg_pool2d with count_include_pad False: the window's rows in order, each row's
// columns in order, from 0, then one division by the pixels counted).
@compute @workgroup_size(16, 16)
fn gateDetail(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  for (var k = l; k < 576u; k += 256u) { loadChannel(w, k % 24u, k / 24u); }
  workgroupBarrier();
  storeDetail(g, lid.xy, l, w);
}

fn loadChannel(w: vec3u, u: u32, v: u32) {
  let x = i32(w.x * 16u + u) - 4;
  let y = i32(gate.y0 + w.y * 16u + v) - 4;
  var value = 0.0;
  if (x >= 0 && x < i32(W) && y >= 0 && y < i32(H)) {
    let c = imageOf(u32(y) * W + u32(x), x, y);
    value = channelMean(c);
  }
  lum[v * 24u + u] = value;
}

fn storeDetail(g: vec3u, lid: vec2u, l: u32, w: vec3u) {
  let y = gate.y0 + g.y;
  if (g.x < W && g.y < gate.rows && y < DETAIL_ROWS) {
    // The tile already contains zero outside the picture. Preserve the 81
    // additions in raster order and divide only by the valid sample count.
    var s = 0.0;
    for (var dy = 0u; dy < 9u; dy++) {
      let base = (lid.y + dy) * 24u + lid.x;
      s = s + lum[base + 0u];
      s = s + lum[base + 1u];
      s = s + lum[base + 2u];
      s = s + lum[base + 3u];
      s = s + lum[base + 4u];
      s = s + lum[base + 5u];
      s = s + lum[base + 6u];
      s = s + lum[base + 7u];
      s = s + lum[base + 8u];
    }
    let rows = min(i32(y) + 4, i32(H) - 1) - max(i32(y) - 4, 0) + 1;
    let cols = min(i32(g.x) + 4, i32(W) - 1) - max(i32(g.x) - 4, 0) + 1;
    let value = lum[(lid.y + 4u) * 24u + lid.x + 4u] - div(s, f32(rows * cols));
    sums[W * H + gate.detail + y * W + g.x] = bitcast<u32>(value);
  }
  if (l == 0u && w.x == 0u && w.y == 0u) { atomicAdd(&results[gate.at + DETAIL], min(gate.rows, DETAIL_ROWS - gate.y0)); }
}
