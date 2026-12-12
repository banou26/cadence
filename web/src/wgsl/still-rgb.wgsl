// episode.still at the identity. Count a pixel once if any channel lies outside the interval.
var<workgroup> changed: atomic<u32>;
@compute @workgroup_size(16, 16)
fn stillCounts(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) li: u32) {
  let y = g.y + u.y0;
  if (g.x < W && y < H && g.y < u.rows) {
    let p = placeOf(0u, i32(g.x), i32(y), 0, 0);
    if (rough(p, codeOf(&fa, g.x, y)) > u.thr) { atomicAdd(&changed, 1u); }
  }
  workgroupBarrier();
  if (li == 0u) { atomicAdd(&counts[u.slot], atomicLoad(&changed)); }
}
