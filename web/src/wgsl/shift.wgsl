// A 16 by 16 output needs the same 23 by 23 source samples for its two
// eight-tap filters. Stage the 23 vertical sums of each output row before
// reading them across. Every lane participates even on the final partial band.
var<workgroup> shiftTile: array<vec3f, 529>;
var<workgroup> shiftCols: array<vec3f, 368>;

fn shiftProduct(v: vec3f, w: f32, z: f32) -> vec3f {
  // Keep the same zero sign as the two-pass filter's product with +0.
  return pin3(pin3(v * w, z) + vec3f(z), z);
}

fn shiftRows(base: vec2i, whole: bool, l: u32, z: f32) {
  for (var k = l; k < 529u; k += 256u) {
    shiftTile[k] = shiftPixel(base.x + i32(k % 23u) - 3, base.y + i32(k / 23u) - 3);
  }
  workgroupBarrier();
  for (var k = l; k < 368u; k += 256u) {
    if (whole) {
      shiftCols[k] = shiftTile[k + 23u * 3u];
      continue;
    }
    var v = shiftProduct(shiftTile[k], shiftY(0u), z);
    for (var j = 1u; j < 8u; j++) {
      v = pin3(v + shiftProduct(shiftTile[k + 23u * j], shiftY(j), z), z);
    }
    shiftCols[k] = v;
  }
  workgroupBarrier();
}

fn shiftColumn(l: u32, whole: bool, z: f32) -> vec3f {
  let k = l / 16u * 23u + l % 16u;
  if (whole) { return shiftCols[k + 3u]; }
  var v = shiftProduct(shiftCols[k], shiftX(0u), z);
  for (var j = 1u; j < 8u; j++) {
    v = pin3(v + shiftProduct(shiftCols[k + j], shiftX(j), z), z);
  }
  return v;
}
