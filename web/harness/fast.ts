import type { Power } from '../src/device.ts'

import { bind, dispatch, open, pipeline, read, storage, uniform } from '../src/device.ts'
import { fastOn } from '../src/fast/index.ts'
import { f16bits, H, W } from '../src/host.ts'
import { STEP } from '../src/record/timeline.ts'
import { matrixOf } from '../src/record/track.ts'
import fastWgsl from '../src/wgsl/fast.wgsl?raw'
import { lcg } from './frames.ts'

/** Compare the three optical flow reductions with the ordered float32 sums of the same 25 samples. */
export const flowSums = async (power: Power) => {
  const { device, uncaptured } = await open(power)
  const count = 256, lanes = 32
  try {
    const code = fastWgsl + `
@group(0) @binding(0) var<storage, read> contributions: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> totals: array<f32>;

@compute @workgroup_size(32)
fn testFlowSums(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) li: u32) {
  let v = contributions[32u * id.x + li];
  lkPatch[li] = v;
  reducePatch(li);
  lkMean[li] = v.x;
  reduceMean(li);
  lkResidual[li] = v.yz;
  reduceResidual(li);
  if (li == 0u) {
    let start = 7u * id.x;
    for (var i = 0u; i < 4u; i++) { totals[start + i] = lkPatch[0][i]; }
    totals[start + 4u] = lkMean[0];
    totals[start + 5u] = lkResidual[0].x;
    totals[start + 6u] = lkResidual[0].y;
  }
}
`
    const random = lcg(617492)
    const values = new Float32Array(count * lanes * 4)
    for (let w = 0; w < count; w++) {
      for (let i = 0; i < 25 * 4; i++) {
        values[w * lanes * 4 + i] = w < 25 ? Number((i >> 2) === w) : (random() - 0.5) * 2 ** (Math.floor(random() * 22) - 11)
      }
    }
    const input = storage(device, values)
    const result = storage(device, new Float32Array(count * 7).fill(NaN))
    const p = await pipeline(device, 'flow sums', code, {}, 'testFlowSums')
    dispatch(device, p, bind(device, p, [input, result]), [count])
    const actual = new Float32Array(await read(device, result))
    let differences = 0
    for (let w = 0; w < count; w++) {
      const at = w * lanes * 4
      for (let stride = lanes / 2; stride > 0; stride >>= 1) {
        for (let i = at; i < at + 4 * stride; i++) values[i]! += values[i + 4 * stride]!
      }
      for (let i = 0; i < 7; i++) if (!Object.is(actual[7 * w + i], values[at + i % 4])) differences++
    }
    return { words: actual.length, differences, errors: [...uncaptured] }
  } finally { device.destroy() }
}

// The seed matches the strong points. At x=955 it hits the excluded edge.
// A nine-code spot passes corner detection but cannot support a flow solve.
const flowMarkers = async (device: GPUDevice) => {
  const points = [
    [4, 4, 210, 210], [954, 535, 210, 210], [955, 40, 210, 210],
    [48, 56, 137, 137], [80, 56, 137, 146], [112, 56, 146, 137], [144, 56, 128, 128],
  ] as const
  const usage = GPUTextureUsage.TEXTURE_BINDING
  const flat = device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage }).createView()
  const pyramid = (side: 0 | 1) => {
    const pixels = new Uint8Array(960 * 540 * 4).fill(128)
    for (const [x, y, a, b] of points) pixels[4 * (y * 960 + x + 4 * side)] = side ? b : a
    const size: [number, number] = [960, 540]
    const image = device.createTexture({ size, format: 'rgba8unorm', usage: usage | GPUTextureUsage.COPY_DST })
    device.queue.writeTexture({ texture: image }, pixels, { bytesPerRow: 960 * 4 }, size)
    return [image.createView(), flat, flat, flat]
  }
  const samp = device.createSampler({ magFilter: 'linear', minFilter: 'linear' })
  const slots = points.flatMap(([x, y]) => [x, y, 1, 1])
  slots.push(50, 50, 0, 0)
  const corners = storage(device, new Float32Array(slots))
  const result = storage(device, new Float32Array(slots.length).fill(23))
  const initial = uniform(device, new Float32Array([4, -0, 0, 0]))
  const flow = await pipeline(device, 'fast pyrlkFB', fastWgsl, {}, 'pyrlkFB')
  dispatch(device, flow, bind(device, flow, [...pyramid(0), ...pyramid(1), samp, corners, result, initial]), [slots.length / 4])
  return Array.from(new Float32Array(await read(device, result)))
}

/** A known pan and a featureless shot through the same pyramids, corner buffers and tracker. */
export const fastPan = async (power: Power) => {
  const g = await open(power)
  const inputs: GPUBuffer[] = []
  try {
    const tracker = await fastOn(g)
    try {
      const count = 6
      const span = { frames: [0, count - 1] as [number, number], first: 0, outputs: 15, step: STEP }
      const random = lcg(137)
      const stride = W / 2 + 2 * count
      const noise = Uint32Array.from({ length: stride * H / 2 }, () => f16bits(random()) * 65537)
      const pixels = new Uint32Array(W * H / 2)
      for (let n = 0; n < count; n++) {
        for (let y = 0; y < H; y++) {
          const at = (y >> 1) * stride + 2 * (count - n)
          pixels.set(noise.subarray(at, at + W / 2), y * W / 2)
        }
        inputs.push(storage(g.device, pixels))
      }
      const pan = await tracker.analyze(inputs, span, 0, () => true)
      const { track } = pan
      const path = track ? Array.from({ length: count }, (_, i) => {
        const m = matrixOf(track, i)
        return [m[2], m[5]]
      }) : []
      pixels.fill(0)
      for (const frame of inputs) g.device.queue.writeBuffer(frame, 0, pixels)
      const blank = await tracker.analyze(inputs, span, 0, () => true)
      const markers = await flowMarkers(g.device)
      return { path, model: track?.model, blank: blank.verdict, pairs: pan.pairs, markers, errors: [...g.uncaptured] }
    } finally { tracker.destroy() }
  } finally {
    for (const frame of inputs) frame.destroy()
    g.device.destroy()
  }
}

/** Check the paired 15 by 15 contrast windows against independent pixel sums, including the last unpaired column. */
export const contrastTiles = async (power: Power) => {
  const { device, uncaptured } = await open(power)
  try {
    const width = 67, height = 35
    const size: [number, number] = [width, height]
    const random = lcg(73)
    const pixels = new Uint8Array(width * height * 4)
    for (let i = 0; i < width * height; i++) {
      pixels[i * 4] = (i % width) < 39 ? Math.floor(random() * 256) : 220 + Math.floor(random() * 9)
    }
    const src = device.createTexture({ size, format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST })
    const dst = device.createTexture({ size, format: 'rgba8unorm', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC })
    device.queue.writeTexture({ texture: src }, pixels, { bytesPerRow: width * 4 }, size)
    const p = await pipeline(device, 'contrast tiles', fastWgsl, {}, 'contrastNorm')
    const dimensions = uniform(device, new Uint32Array([...size, ...size]))
    const group = bind(device, p, [src.createView(), dst.createView(), dimensions])
    dispatch(device, p, group, [Math.ceil(width / 32), Math.ceil(height / 16)])
    const bytesPerRow = Math.ceil(width * 4 / 256) * 256
    const buffer = storage(device, bytesPerRow * height)
    const enc = device.createCommandEncoder()
    enc.copyTextureToBuffer({ texture: dst }, { buffer, bytesPerRow }, size)
    device.queue.submit([enc.finish()])
    const actual = new Uint8Array(await read(device, buffer))
    const code = (x: number, y: number) => pixels[4 * (Math.min(height - 1, Math.max(0, y)) * width + Math.min(width - 1, Math.max(0, x)))]!
    let differences = 0
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      let sum = 0, squares = 0
      for (let j = y - 7; j <= y + 7; j++) for (let i = x - 7; i <= x + 7; i++) {
        const v = code(i, j)
        sum += v
        squares += v * v
      }
      const mean = sum / 225
      const sigma = Math.sqrt(Math.max(0, squares / 225 - mean * mean))
      const value = (code(x, y) - mean) / Math.max(sigma, 0.015 * 255) * 0.22 + 0.5
      const expected = Math.round(255 * Math.min(1, Math.max(0, value)))
      const at = y * bytesPerRow + 4 * x
      // The shader accumulates normalized floats. A final code can round either way.
      if (Math.abs(actual[at]! - expected) > 1 || actual[at] !== actual[at + 1] ||
        actual[at] !== actual[at + 2] || actual[at + 3] !== 255) differences++
    }
    return { pixels: width * height, differences, errors: [...uncaptured] }
  } finally { device.destroy() }
}

/** Compare the masks and five counts with direct sums over empty, full, single-pixel and mixed blocks. */
export const gateWords = async (power: Power) => {
  const { device, uncaptured } = await open(power)
  const blocks = 262
  const patterns = new Uint32Array(blocks * 256)
  patterns.fill(63, 256, 512)
  for (let i = 0; i < 256; i++) patterns[512 + i * 257] = 63
  const random = lcg(173)
  for (let i = 258 * 256; i < patterns.length; i++) patterns[i] = Math.floor(random() * 64)
  try {
    const code = fastWgsl + `
@group(0) @binding(0) var<storage, read> patterns: array<u32>;

@compute @workgroup_size(16, 16)
fn testCounts(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  let bits = patterns[256u * id.x + lane];
  storeGate(id.x, lane, bits & 1u, (bits >> 1u) & 1u, (bits >> 2u) & 1u,
    (bits >> 3u) & 1u, (bits >> 4u) & 1u, (bits >> 5u) & 1u);
}

@compute @workgroup_size(16, 16)
fn testNeighbours(@builtin(global_invocation_id) id: vec3u) {
  if (id.x < 956u && id.y < 536u) {
    outBlocks[id.y * 956u + id.x] = nearbyUnsupported(id.x + 2u, id.y + 2u);
  }
}
`
    const group: GPUBuffer[] = [storage(device, patterns)]
    const results = [6, 7, 9].map(index => {
      const buffer = storage(device, blocks * (index === 7 ? 8 : 32))
      group[index] = buffer
      return buffer
    })
    let differences = 0
    const blank = new Uint32Array(blocks * 8).fill(0xa5a5a5a5)
    for (const tiledVotes of [0, 1]) {
      const pipe = await pipeline(device, 'check gate counts', code, { tiledVotes }, 'testCounts')
      for (const buffer of results) device.queue.writeBuffer(buffer, 0, blank.subarray(0, buffer.size / 4))
      dispatch(device, pipe, bind(device, pipe, group), [blocks])
      for (const [kind, buffer] of results.entries()) {
        const actual = new Uint32Array(await read(device, buffer))
        const expected = new Uint32Array(actual.length)
        for (let i = 0; i < patterns.length; i++) {
          const flags = patterns[i]!
          if (kind === 1) {
            const base = (i >> 8) * 2
            expected[base]! += (flags & 1) + ((flags & 2) << 10) + ((flags & 4) << 20)
            expected[base + 1]! += ((flags >> 3) & 1) + ((flags & 16) << 12)
          } else if (flags & (kind === 0 ? 32 : 2)) expected[i >> 5]! |= 1 << (i & 31)
        }
        for (let i = 0; i < actual.length; i++) if (actual[i] !== expected[i]) differences++
      }
    }

    // Expand the set pixels on a flat grid, independent of how the shader reads a neighbourhood.
    const mask = new Uint32Array(60 * 34 * 8)
    const expected = new Uint32Array(956 * 536)
    for (let y = 0; y < 540; y++) {
      for (let x = 0; x < 960; x++) {
        if (random() > 0.04) continue
        const tile = Math.floor(y / 16) * 60 + Math.floor(x / 16)
        const lane = (y % 16) * 16 + x % 16
        mask[tile * 8 + Math.floor(lane / 32)]! |= 1 << (lane % 32)
        for (let j = Math.max(2, y - 1); j <= Math.min(537, y + 1); j++) {
          for (let i = Math.max(2, x - 1); i <= Math.min(957, x + 1); i++) expected[(j - 2) * 956 + i - 2] = 1
        }
      }
    }
    const pipe = await pipeline(device, 'check neighbouring mask bits', code, {}, 'testNeighbours')
    const words: GPUBuffer[] = []
    const result = storage(device, expected.byteLength)
    words[7] = result
    words[8] = storage(device, mask)
    dispatch(device, pipe, bind(device, pipe, words), [60, 34])
    const actual = new Uint32Array(await read(device, result))
    for (let i = 0; i < expected.length; i++) if (actual[i] !== expected[i]) differences++
    return { words: blocks * 36, neighbours: expected.length, differences, errors: [...uncaptured] }
  } finally { device.destroy() }
}

/** Compare both sampling paths across every tile boundary and the short bottom row. */
export const gateTiles = async (power: Power, fade = false) => {
  const { device, uncaptured } = await open(power)
  try {
    const width = 960, height = 540
    const random = lcg(613)
    const input = (code: number) => {
      const pixels = new Uint8Array(4 * width * height)
      for (let i = 0; i < pixels.length; i += 4) pixels[i] = fade ? code : Math.floor(random() * 256)
      const texture = device.createTexture({
        size: [width, height], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      })
      device.queue.writeTexture({ texture }, pixels, { bytesPerRow: width * 4 }, [width, height])
      return texture.createView()
    }
    // Shift the fade's inverse up three pixels so even the last row is valid.
    const warp = new Float32Array([1, 0, fade ? 0 : -15.75, 1, 0, 1, fade ? -3 : 17.25, 2 / 255, 0, 0, 0, 0])
    new Uint32Array(warp.buffer, 32).set([width, height, 1, 0])
    const shared = [input(16), input(208), device.createSampler({ magFilter: 'linear', minFilter: 'linear' }), uniform(device, warp)]
    const maskBytes = 60 * 34 * 32
    const previous = storage(device, Uint32Array.from({ length: maskBytes / 4 }, () => Math.floor(random() * 2 ** 32)))
    const run = async (tiledVotes: number) => {
      const [mean, gate] = await Promise.all(['tileMean540', 'gate540'].map(name =>
        pipeline(device, name, fastWgsl, { tiledVotes }, name)))
      const means = storage(device, 30 * 17 * 24)
      const still = storage(device, maskBytes), counts = storage(device, 60 * 34 * 8), unsupported = storage(device, maskBytes)
      dispatch(device, mean!, bind(device, mean!, [...shared, means]), [30, 17])
      dispatch(device, gate!, bind(device, gate!, [...shared, means, previous, still, counts, previous, unsupported]), [60, 34])
      return Promise.all([means, still, counts, unsupported].map(async b => new Uint32Array(await read(device, b))))
    }
    const direct = await run(0)
    const tiled = await run(1)
    return {
      votes: [direct, tiled].map(words => {
        const counts = words[2]!
        let changed = 0, valid = 0
        for (let i = 1; i < counts.length; i += 2) {
          changed += counts[i]! & 65535
          valid += counts[i]! >>> 16
        }
        return { changed, valid }
      }),
      words: direct.map(v => v.length),
      same: direct.map((v, i) => v.some(x => x !== 0) && v.every((x, k) => x === tiled[i]![k])),
      errors: [...uncaptured],
    }
  } finally { device.destroy() }
}
