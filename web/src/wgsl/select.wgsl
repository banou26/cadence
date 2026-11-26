// The value at a rank of several lists of non-negative float32 keys at once, exact: a radix select on the bit patterns,
// four rounds of 8 bits, one histogram and one choice of bin a round (out/agents/slice1/www/wgsl/threshold.wgsl).

struct State { prefix: u32, rank: u32, p0: u32, p1: u32 }
struct Lists { len: u32, rank: u32, shift: u32, p0: u32 }   // p0: 1 when the rank comes from the state

@group(0) @binding(0) var<storage, read> keys: array<u32>;             // list * len + sample
@group(0) @binding(1) var<uniform> lists: Lists;                      // rank is 0-based; shift is 24, 16, 8 or 0
@group(0) @binding(2) var<storage, read_write> hist: array<atomic<u32>>;   // list * 256 + bin
@group(0) @binding(3) var<storage, read_write> state: array<State>;

var<workgroup> local: array<atomic<u32>, 256>;

@compute @workgroup_size(256)
fn histogram(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  atomicStore(&local[li], 0u);
  workgroupBarrier();
  let list = g.y;
  let shift = lists.shift;
  let high = select(0u, 0xffffffffu << (shift + 8u), shift < 24u);
  let prefix = select(state[list].prefix, 0u, shift == 24u);
  for (var s = g.x; s < lists.len; s += 256u * 64u) {
    let k = keys[list * lists.len + s];
    if ((k & high) == (prefix & high)) { atomicAdd(&local[(k >> shift) & 255u], 1u); }
  }
  workgroupBarrier();
  let c = atomicLoad(&local[li]);
  if (c > 0u) { atomicAdd(&hist[list * 256u + li], c); }
}

@compute @workgroup_size(1)
fn choose(@builtin(workgroup_id) wg: vec3u) {
  let list = wg.x;
  let shift = lists.shift;
  // p0 = 1: the first round's rank is already in the state (a pass on the card made it)
  let r = select(state[list].rank, lists.rank, shift == 24u && lists.p0 == 0u);
  let prefix = select(state[list].prefix, 0u, shift == 24u);
  var below = 0u;
  var bin = 255u;
  for (var b = 0u; b < 256u; b++) {
    let c = atomicLoad(&hist[list * 256u + b]);
    if (r < below + c) { bin = b; break; }
    below += c;
  }
  state[list].prefix = prefix | (bin << shift);
  state[list].rank = r - below;
  for (var b = 0u; b < 256u; b++) { atomicStore(&hist[list * 256u + b], 0u); }
}
