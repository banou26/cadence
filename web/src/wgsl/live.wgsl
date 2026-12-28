// The first eight words and the lead of render.wgsl’s Plan. No compute resources are writable by the fragment.
struct LivePlan { zero: f32, rest: array<u32, 5>, flags: u32, sidesAt: u32, lead: Move }

@group(0) @binding(3) var<storage, read> plan: LivePlan;
@group(0) @binding(0) var<storage, read> moved: array<vec4f>;
@group(0) @binding(4) var<storage, read> sideN: array<vec4f>;

// Read the very same clamped picture and border as the gate's codes pass, on the way to the canvas.
@fragment
fn live(@builtin(position) at: vec4f) -> @location(0) vec4f {
  let x = u32(at.x) + view.x0;
  let y = u32(at.y) + view.y0;
  return displayColour(codes4(written(x, y)), view.colour);
}
