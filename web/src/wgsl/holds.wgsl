// The holds proof of a source frame n (slice 6, step 6; evaluate._holds, ev:397-408): the front of layers.evidence with no
// front track (what holds still while the lead moves, ev:403), kept where neither neighbour shows the pixel under the
// lead's step nor under any other moving track's (ev:404-407). Compiled after arithmetic.wgsl and evidence.wgsl, whose
// entries warpRows, warpColumns, cellMedians and pairBits run unchanged (their order goldens hold them to the bit) on
// frames this file copies from the engine's store into fa and fc. Per neighbour m, half 1: holdsFrame (n into fa, m into
// fc), the lead's warp of m, holdsLight, cellMedians, the cells read back and finished on the host (order.ts `finished`);
// half 2, in a later submit: holdsFrame, pairBits, holdsTold; then holdsBits over both neighbours into the holds plane.
//
// A side's word in `masks` goes round: SENT (holdsBits leaves it so) -> pairBits writes its bits (1 proven, 2 follows, 4
// inside, 8 off) -> holdsTold adds TOLD and TOLD_RAN -> holdsBits reads it and writes SENT again. holdsTold counts the
// words still SENT (pairBits did not write them for this frame) and holdsBits those without TOLD_RAN: either fails the
// batch, so a pass that did not run is never read as a pixel that does not hold.
//
// The results, from u.p1 in the gate's results (card.ts HOLD_WORDS): [2 s] holdsLight's rows of side s, [2 s + 1] the
// pixels it counted for the lighting, [4 + s] holdsTold's rows, [6] holdsBits' rows, [7] the faults above.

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
    let rf = rough(pf, a);
    let i = y * W + g.x;
    let nearer = select(warped[i].rgb, texC(x, i32(y)), rf < rb);
    let ok = min(rb, rf) < u.thr4 && pb.inside && pf.inside;
    diff[i] = vec4f(nearer - a, select(0.0, 1.0, ok));
    if (ok) { atomicAdd(&hcount, 1u); }
  }
  workgroupBarrier();
  if (l == 0u) {
    let c = atomicLoad(&hcount);
    if (c != 0u) { atomicAdd(&hres[u.p1 + 2u * u.side + 1u], c); }
    if (w.x == 0u && w.y == 0u) { atomicAdd(&hres[u.p1 + 2u * u.side], u.rows); }
  }
}

// ev:407 against neighbour u.side: TOLD where the interval residual of frame n in it lies over tau under the lead's step
// (u.back) and under every other moving track's (u.p0 records from u.mv), the valid mask not asked
@compute @workgroup_size(16, 16)
fn holdsTold(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  if (l == 0u) { atomicStore(&hcount, 0u); }
  workgroupBarrier();
  let y = g.y + u.y0;
  if (g.x < W && y < H && g.y < u.rows) {
    let x = i32(g.x);
    let a = texA(x, i32(y));
    var told = rough(placeOf(u.back, x, i32(y), 0, 0), a) > u.thr;
    for (var k = 0u; k < u.p0; k++) {
      if (!(rough(placeOf(u.mv + 32u * k, x, i32(y), 0, 0), a) > u.thr)) { told = false; }
    }
    let i = u.side * W * H + y * W + g.x;
    let word = masks[i];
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
