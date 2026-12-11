// The gate of a moved output (slice 6, step 4; tabgate1 design 2.2 (10)): compiled after arithmetic.wgsl and
// render.wgsl, so that a pixel's `shows`, texel() and the plan are the render's own, read right after the engine's
// output of the same plan. Its own buffers follow render.wgsl's bindings (0 to 10).
//
// The mask word, one u32 a pixel: bit 0 bad (evaluate.made_up's `bad`, ev:567), 1 ghost (ev:568), 2 apart (ev:582),
// 3 stuck, 4 torn, 5 carried (steps 5 and 6), 6 to 31 free. In a moved output `bad` and `ghost` can be true only where
// frame n does not show the pixel (design 1.3): there they are borderA's flags, elsewhere false.
//
// The results, RESULT_WORDS a output from `gate.at`: [0, 8) the count of mask bit k, [8, 16) the most of mask bit k in any
// 15 x 15 window (zero padding, evaluate._patch) for the bits in BOXED, then the rows each pass covered: 16 the masks,
// 17 the row sums, 18 the windows. A pass cut in bands adds its band's rows there, so the host sees that every row ran.
//
// Bindings (one layout, 7 storage buffers of WebGPU's 8): 0 store, 1 table, 2 colour, 3 plan, 7 moved, 8 sideV (render's),
// 11 mask, 12 results, 13 sums, 14 gate (a uniform at a dynamic offset: one entry a band).
//   gateMasks:   store, table, colour, plan, moved, sideV, mask (w), results (w), gate
//   gateRows:    mask, sums (w), results (w), gate
//   gateWindows: sums, results (w), gate

struct Gate { y0: u32, rows: u32, at: u32, layerA: u32, layerB: u32, pad0: u32, pad1: u32, pad2: u32 }

@group(0) @binding(11) var<storage, read_write> mask: array<u32>;
@group(0) @binding(12) var<storage, read_write> results: array<atomic<u32>>;
// per pixel, the 15 pixels of its row around it summed for each mask bit k in BOXED, in bits 4k to 4k + 3 (15 at most)
@group(0) @binding(13) var<storage, read_write> sums: array<u32>;
@group(0) @binding(14) var<uniform> gate: Gate;

const M_BAD: u32 = 1u;
const M_GHOST: u32 = 2u;
const M_APART: u32 = 4u;
const MOST: u32 = 8u;
const DONE: u32 = 16u;
const HALF: i32 = 7;
// the mask bits whose window maxima are made (bad and ghost; steps 5 and 6 add theirs)
override BOXED: u32 = 3u;

var<workgroup> gcount: array<atomic<u32>, 3>;
var<workgroup> gmost: array<atomic<u32>, 8>;

// The mask word of rows [y0, y0 + rows) and the counts of bad, ghost and apart. The image is the output as render.at
// makes it (before the guard): the moved frame clamped where frame n shows the pixel, the border's image (sideV) else.
// apart (ev:580-582): over tau from both frames around t, floor(t) and floor(t) + 1 within the shot, in float32.
@compute @workgroup_size(16, 16)
fn gateMasks(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) l: u32, @builtin(workgroup_id) w: vec3u) {
  if (l < 3u) { atomicStore(&gcount[l], 0u); }
  workgroupBarrier();
  let y = gate.y0 + g.y;
  if (g.x < W && g.y < gate.rows) {
    let x = i32(g.x);
    let i = y * W + g.x;
    var bits = 0u;
    var image: vec3f;
    if (shows(plan.lead, x, i32(y))) {
      image = clamp(moved[i].rgb, vec3f(0.0), vec3f(1.0));
    } else {
      let s = sideV[i];
      image = s.rgb;
      let flags = bitcast<u32>(s.a);
      if ((flags & BAD) != 0u) { bits |= M_BAD; }
      if ((flags & GHOST) != 0u) { bits |= M_GHOST; }
    }
    let a = abs(image - texel(gate.layerA, x, i32(y)));
    let b = abs(image - texel(gate.layerB, x, i32(y)));
    if (max(max(a.r, a.g), a.b) > plan.tau && max(max(b.r, b.g), b.b) > plan.tau) { bits |= M_APART; }
    mask[i] = bits;
    for (var k = 0u; k < 3u; k++) { if (((bits >> k) & 1u) != 0u) { atomicAdd(&gcount[k], 1u); } }
  }
  workgroupBarrier();
  if (l < 3u) {
    let c = atomicLoad(&gcount[l]);
    if (c != 0u) { atomicAdd(&results[gate.at + l], c); }
  }
  if (l == 0u && w.x == 0u && w.y == 0u) { atomicAdd(&results[gate.at + DONE], gate.rows); }
}

// bit k of m into bits 4k to 4k + 3
fn spread(m: u32) -> u32 {
  var s = 0u;
  for (var k = 0u; k < 8u; k++) { s |= ((m >> k) & 1u) << (4u * k); }
  return s;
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
