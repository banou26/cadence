// Packed RGB frames of the motion comparison.
fn codeA(x: u32, y: u32) -> vec3f {
  let i = y * W + x;
  if (TAB) { return codeOf(fa[i], 0u); }
  return codeOf(fa[2u * i], fa[2u * i + 1u]);
}
fn codeC(x: u32, y: u32) -> vec3f {
  let i = y * W + x;
  if (TAB) { return codeOf(fc[i], 0u); }
  return codeOf(fc[2u * i], fc[2u * i + 1u]);
}
