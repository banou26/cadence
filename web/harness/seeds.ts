import type { Gpu, Power } from '../src/device.ts'
import type { Job } from '../src/seeds/transform.ts'

import { bind, dispatch, open, pipeline, read, scoped, storage, uniform } from '../src/device.ts'
import type { Matrix, Model, Seed, Six, Slot } from '../src/seeds/host.ts'

import { f32 } from '../src/host.ts'
import { pacer, stamps } from '../src/pace.ts'
import { alignOn, jobData, sixOfJob } from '../src/seeds/align.ts'
import { best, IDENTITY_MATRIX, matrixOf, SCALES, seedsOf, shift, WINDOWS } from '../src/seeds/host.ts'
import { seedsOn } from '../src/seeds/index.ts'
import { permutation, PLACES, radices, SHAPES, transformOn, twiddles } from '../src/seeds/transform.ts'
import { scout } from '../src/scout/index.ts'
import type { Scouted } from '../src/scout/index.ts'
import { submitter, tally as newTally } from '../src/submit.ts'
import normal from '../src/wgsl/normal.wgsl?raw'
import arithmetic from '../src/wgsl/arithmetic.wgsl?raw'
import pairsWgsl from '../src/wgsl/pairs.wgsl?raw'
import fftWgsl from '../src/wgsl/fft.wgsl?raw'
import { golden, goldenBytes, goldenJson } from './golden.ts'

// The seeds against the reference's golden cases (tools/golden.py seeds and smoke), piece by piece: the maps to the bit,
// the transform against one in doubles, the surfaces and the peaks within the specification's bounds (spec 5).

const devices = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!devices.has(power)) devices.set(power, open(power))
  return devices.get(power)!
}
const engines = new Map<Power, Promise<{ t: Awaited<ReturnType<typeof transformOn>>, al: Awaited<ReturnType<typeof alignOn>> }>>()
const engine = async (power: Power) => {
  const g = await gpu(power)
  if (!engines.has(power)) engines.set(power, (async () => ({ t: await transformOn(g.device), al: await alignOn(g.device) }))())
  return { g, ...(await engines.get(power)!) }
}

type Arrays = Record<string, { file: string, shape: number[], type: string }>
export type SeedCase = Record<string, unknown> & { shot: number, n: number, arrays: Arrays, pairs: GoldenPair[], stride: number }
export type GoldenPair = { a: number, b: number, slots: number[][], next: number[], scale: number[][], best: number, start: number[], zoom: number[] }

export const goldenCase = async (shot: number, luma: 'seeds' | 'tab' = 'seeds') =>
  await goldenJson<SeedCase>(`${luma}/${shot}/case.json`)
const array = async (shot: number, c: SeedCase, name: string) => {
  const a = c.arrays[name]
  if (!a) throw new Error(`shot ${shot}: no array ${name}`)
  return new Float32Array(await golden(`seeds/${shot}/${a.file}`))
}
export const frameOf = async (g: Gpu, shot: number, k: number) =>
  storage(g.device, await goldenBytes(`seeds/${shot}/full-${k}.f16`))

const longest = new Map<GPUDevice, number>()
const clocks = new Map<GPUDevice, ReturnType<typeof stamps>>()
/** Runs jobs one a submit, each awaited, timed by timestamp queries: no submit of a check holds more than one job, so
 * none can run long on the AMD part. The longest job's GPU time is kept (`longestJob`). */
export const runJobs = async (device: GPUDevice, jobs: Job[]) => {
  if (!clocks.has(device)) clocks.set(device, stamps(device, 8))
  const clock = clocks.get(device)!
  for (const job of jobs) {
    const slot = await clock.take()
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass({ timestampWrites: slot.writes })
    job(pass)
    pass.end()
    slot.encode(encoder)
    device.queue.submit([encoder.finish()])
    const [begin, end] = await slot.read()
    longest.set(device, Math.max(longest.get(device) ?? 0, Number(end - begin) / 1e6))
  }
}
export const longestJob = (device: GPUDevice) => {
  const ms = longest.get(device) ?? 0
  longest.set(device, 0)
  return ms
}

const bitsDiffer = (want: Float32Array, have: Float32Array) => {
  const a = new Uint32Array(want.buffer, want.byteOffset, want.length), b = new Uint32Array(have.buffer, have.byteOffset, have.length)
  let differing = 0, largest = 0, first = -1
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      differing++
      largest = Math.max(largest, Math.abs(want[i]! - have[i]!))
      if (first < 0) first = i
    }
  }
  return { points: a.length, differing, largest, first, lengths: [want.length, have.length] }
}

/** Compare every entry in the two normal equations with the scalar upper triangle,
 * eight additions per lane and the same binary tree, including a partial and an empty block. */
export const normalSums = async (power: Power) => {
  const g = await gpu(power)
  const { device } = g
  const code = [arithmetic, normal, `
@group(0) @binding(0) var<storage, read> samples: array<f32>;
@group(0) @binding(1) var<storage, read_write> partial: array<f32>;
@group(0) @binding(2) var<uniform> z: f32;

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  var sums: NormalSums;
  for (var k = 0u; k < 8u; k++) {
    let i = ((group.x * 128u + lane) * 8u + k) * 6u;
    if (i >= arrayLength(&samples)) { break; }
    let x = samples[i];
    let y = samples[i + 1u];
    let w = samples[i + 4u];
    let r = samples[i + 5u];
    if (w == 0.0) { continue; }
    if (group.y == 1u) {
      addSimilarity(&sums, x, y, samples[i + 2u], samples[i + 3u], w, r, z);
    } else {
      addTranslation(&sums, x, y, w, r, z);
    }
  }
  writeNormal(sums, lane, (group.y * 3u + group.x) * 20u, z);
}
`].join('\n')
  const pipe = await pipeline(device, 'normal equations', code)
  const samples = Float32Array.from({ length: 6 * 1813 }, (_, i) =>
    i % 6 === 4 ? (i % 11 === 0 ? 0 : (i * 97 % 1021) / 1021) : (i * 4397 % 32749 - 16374) / 16789)
  const expected = new Float32Array(2 * 3 * 20)
  for (const model of [0, 1]) for (let block = 0; block < 3; block++) {
    const lanes = Array.from({ length: 128 }, () => new Float32Array(20))
    for (let i = 0; i < 1024; i++) {
      const start = (block * 1024 + i) * 6
      if (start >= samples.length) break
      const x = samples[start]!, y = samples[start + 1]!, u = samples[start + 2]!, v = samples[start + 3]!
      const w = samples[start + 4]!, r = samples[start + 5]!
      const jacobian = model === 0 ? [x, y, 1] : [x, y, f32(f32(x * u) + f32(y * v)), f32(f32(y * u) - f32(x * v)), 1]
      const sums = lanes[i >> 3]!
      let index = 0
      for (let a = 0; a < jacobian.length; a++) {
        const weighted = f32(jacobian[a]! * w)
        for (let b = a; b < jacobian.length; b++) {
          sums[index] = sums[index]! + f32(weighted * jacobian[b]!)
          index++
        }
        sums[15 + a] = sums[15 + a]! + f32(weighted * r)
      }
    }
    for (let stride = 64; stride; stride >>= 1) for (let a = 0; a < stride; a++) {
      const row = lanes[a]!
      for (let i = 0; i < 20; i++) row[i] = row[i]! + lanes[a + stride]![i]!
    }
    expected.set(lanes[0]!, (model * 3 + block) * 20)
  }
  const values = storage(device, samples), out = storage(device, new Float32Array(expected.length).fill(-1))
  const zero = uniform(device, new Float32Array(4))
  try {
    dispatch(device, pipe, bind(device, pipe, [values, out, zero]), [3, 2])
    const have = new Float32Array(await read(device, out))
    return { ...bitsDiffer(expected, have), uncaptured: [...g.uncaptured] }
  } finally {
    values.destroy()
    out.destroy()
    zero.destroy()
  }
}

/** Every selected index of a union, including the change in stride at 131072 qualifying points. */
export const refinementPoints = async (power: Power) => {
  const { g, al } = await engine(power)
  const { device } = g
  const w = 960, h = 540, pixels = w * h
  const lists = al.lists(), masks = [storage(device, pixels * 4), storage(device, pixels * 4)]
  const source = new Uint32Array(pixels)
  const expected = new Uint32Array(131072)
  const heads: number[][] = []
  let wrong = 0
  try {
    for (const length of [135 * w + 510, 135 * w + 511, 0, pixels, -1]) {
      const union = new Uint8Array(pixels)
      const inputs = masks.map((mask, i) => {
        const label = i === 0 ? 2 : 13
        for (let p = 0; p < pixels; p++) {
          const keep = length < 0 ? (p + i * 7) % (i ? 171 : 389) === 0 || p === pixels - 1 : p < length && p % 2 === i
          source[p] = ((keep ? label : 1) << 28) | p
          if (!keep) continue
          const x = p % w, y = Math.floor(p / w)
          for (let row = Math.max(0, y - 1); row <= Math.min(h - 1, y + 1); row++) {
            union.fill(1, row * w + Math.max(x - 1, 0), row * w + Math.min(w, x + 2))
          }
        }
        device.queue.writeBuffer(mask, 0, source)
        return { mask, bits: 1 << (label - 1) }
      })
      expected.fill(0xdeadbeef)
      device.queue.writeBuffer(lists.points, 0, expected)
      await runJobs(device, [al.union(inputs, lists.marks, lists.rows, lists.points, lists.header)])
      const total = union.reduce((n, v) => n + v, 0)
      const k = Math.max(1, Math.floor(total / 65536))
      let rank = 0, n = 0
      for (const [p, v] of union.entries()) if (v && rank++ % k === 0) expected[n++] = p
      const header = new Uint32Array(await read(device, lists.header))
      heads.push(Array.from(header.subarray(0, 3)))
      if (header[0] !== total || header[1] !== k || header[2] !== n) wrong++
      const points = new Uint32Array(await read(device, lists.points))
      if (points.length !== expected.length) wrong++
      for (let p = 0; p < expected.length; p++) if (points[p] !== expected[p]) wrong++
    }
    return { heads, wrong, uncaptured: [...g.uncaptured] }
  } finally {
    al.release()
    for (const b of [...masks, ...Object.values(lists)]) b.destroy()
  }
}

/** Compare the job weights with a clipped neighbourhood for a pair, then reuse the same list with new masks. */
export const refinementWeights = async (power: Power) => {
  const { g, al } = await engine(power)
  const { device } = g
  const width = 960, height = 540, length = width * height
  const edges = [0, width - 1, length - width, length - 1, 1, width, 2 * width - 1]
  const samples = Uint32Array.from({ length: 1025 }, (_, i) => edges[i] ?? (i * 3919) % length)
  const data = new Uint32Array(length)
  const lists = al.lists()
  const mask = storage(device, data.byteLength)
  const cands = storage(device, new Float32Array(8))
  const indices = storage(device, Uint32Array.of(12 << 16))
  const jobs = storage(device, 32)
  let wrong = 0
  try {
    device.queue.writeBuffer(lists.points, 0, samples)
    device.queue.writeBuffer(lists.marks, samples.byteLength, Uint32Array.of(0xdeadbeef))
    device.queue.writeBuffer(lists.header, 0, Uint32Array.of(samples.length, 1, samples.length, 0))
    for (const phase of ['full', 'sparse', 'reserved', 'empty']) {
      if (phase === 'sparse') {
        data.fill(0)
        for (let j = 0; j < length; j += 23) data[j] = 1 << (j % 13)
        data[width - 2] = 1 << 12
        data[length - 1] = 1 << 12
      } else if (phase === 'full') {
        for (let i = 0; i < length; i++) data[i] = 1 << (i % 13)
      } else if (phase === 'reserved') {
        for (let i = 0; i < length; i++) data[i] = 1 << (13 + i % 2)
      } else data.fill(0)
      const packed = data.map((v, i) => ((32 - Math.clz32(v)) << 28) | (i & 0x03ffffff))
      device.queue.writeBuffer(mask, 0, packed)
      await runJobs(device, [al.loadJobs(cands, indices, jobs, 1, mask, lists, samples.length)])
      const have = new Uint32Array(await read(device, lists.marks, samples.byteLength + 4))
      if (have[samples.length] !== 0xdeadbeef) wrong++
      for (const [i, p] of samples.entries()) {
        const x = p % width, y = Math.floor(p / width)
        let bits = 0
        for (let r = Math.max(0, y - 1); r <= Math.min(height - 1, y + 1); r++) {
          for (let c = Math.max(0, x - 1); c <= Math.min(width - 1, x + 1); c++) bits |= data[r * width + c]!
        }
        if (have[i] !== (((p << 13) | (bits & 0x1fff)) >>> 0)) wrong++
      }
    }
    return { wrong, uncaptured: [...g.uncaptured] }
  } finally {
    al.release()
    for (const b of [mask, cands, indices, jobs, ...Object.values(lists)]) b.destroy()
  }
}

/** Compare both neighbourhood tables against clipped raster-order reads. Exercise half subnormals,
 * ties, full and packed luma, and a final partial workgroup in each dimension. */
export const seedsAround = async (power: Power) => {
  const g = await gpu(power)
  const { device } = g
  const W = 194, H = 83, n = W * H
  const bits = Uint16Array.from({ length: n }, (_, i) => i % 11 < 3 ? i % 3 : (i * 937) % 0x3c01)
  const values = new Float16Array(bits.buffer)
  const ranges = new Uint32Array(n), means = new Float32Array(n)
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let lo = Infinity, hi = 0, sum = 0, count = 0
    for (let r = Math.max(0, y - 1); r <= Math.min(H - 1, y + 1); r++) {
      for (let c = Math.max(0, x - 1); c <= Math.min(W - 1, x + 1); c++) {
        const i = r * W + c
        lo = Math.min(lo, bits[i]!)
        hi = Math.max(hi, bits[i]!)
        sum = f32(sum + values[i]!)
        count++
      }
    }
    ranges[y * W + x] = lo | (hi << 16)
    means[y * W + x] = sum / count
  }
  let wrong = 0
  // (pin1 step 5) pairs.wgsl's Pair, for its zero (byte 40): the bits of +0
  const pair = uniform(device, new Uint8Array(64))
  for (const full of [false, true]) {
    const frame = storage(device, full ? Float32Array.from(values) : bits)
    try {
      for (const entry of ['prepRange', 'prepAround']) {
        const pipe = await pipeline(device, entry, arithmetic + '\n' + pairsWgsl, { W, H, FULL_LUMA: Number(full) }, entry)
        const table = storage(device, n * 4)
        try {
          dispatch(device, pipe, bind(device, pipe, [pair, undefined, frame, undefined, undefined, table]), [Math.ceil(W / 32), Math.ceil(H / 16)])
          const raw = await read(device, table)
          if (entry === 'prepRange') {
            const words = new Uint32Array(raw)
            for (let i = 0; i < n; i++) if (ranges[i] !== words[i]) wrong++
          } else wrong += bitsDiffer(means, new Float32Array(raw)).differing
        } finally {
          table.destroy()
        }
      }
    } finally {
      frame.destroy()
    }
  }
  pair.destroy()
  return { wrong, uncaptured: [...g.uncaptured] }
}

/** Step 2: the class 1 maps of a smoke pair against the reference's, bit for bit. */
export const seedsMaps = async (shot: number, q: number, power: Power) => {
  const { g, t } = await engine(power)
  const { device } = g
  return scoped(device, 'seeds maps', async () => {
    const c = await goldenCase(shot)
    const pair = c.pairs[q]!
    const fa = await frameOf(g, shot, pair.a), fb = await frameOf(g, shot, pair.b)
    const la = t.levels(fa), lb = t.levels(fb)
    const mean = storage(device, 1920 * 1080 * 4)
    const moved = storage(device, 41 * 129600 * 4)
    await runJobs(device, [la.job, lb.job, t.means3(fb, mean), t.zoomed(lb.buffers.highQ, moved)])
    const out: Record<string, ReturnType<typeof bitsDiffer>> = {}
    const check = async (name: string, buffer: GPUBuffer) => { out[name] = bitsDiffer(await array(shot, c, `${name}-${q}`), new Float32Array(await read(device, buffer))) }
    await check('half-a', la.buffers.half)
    await check('half-b', lb.buffers.half)
    await check('quarter-a', la.buffers.quarter)
    await check('quarter-b', lb.buffers.quarter)
    await check('high-a', la.buffers.highH)
    await check('high-b', lb.buffers.highH)
    await check('qhigh-a', la.buffers.highQ)
    await check('qhigh-b', lb.buffers.highQ)
    await check('mean3', mean)
    await check('moved', moved)
    for (const b of [fa, fb, mean, moved, ...Object.values(la.buffers), ...Object.values(lb.buffers)]) b.destroy()
    return { shot, pair: q, power, info: g.info, maps: out, uncaptured: [...g.uncaptured] }
  })
}

// a line's transform in doubles, by the sum
const dft = (re: Float64Array, im: Float64Array, inverse: boolean) => {
  const n = re.length
  const or = new Float64Array(n), oi = new Float64Array(n)
  for (let k = 0; k < n; k++) {
    let sr = 0, si = 0
    for (let j = 0; j < n; j++) {
      const a = (inverse ? 2 : -2) * Math.PI * ((j * k) % n) / n
      const c = Math.cos(a), s = Math.sin(a)
      sr += re[j]! * c - im[j]! * s
      si += re[j]! * s + im[j]! * c
    }
    or[k] = sr
    oi[k] = si
  }
  return [or, oi] as const
}

// A double-precision DFT checks the transform, but misses a reordered sum in a butterfly.
// Compare each pass separately to the specified float32 operations on exactly the same input.
const differentBins = (input: Float32Array, actual: Float32Array, n: number, inverse: boolean) => {
  type Complex = [number, number]
  const perm = permutation(n), tw = twiddles(n)
  const multiply = ([x, y]: Complex, k: number): Complex => {
    const r = tw[2 * k]!, i = inverse ? -tw[2 * k + 1]! : tw[2 * k + 1]!
    return [f32(f32(x * r) - f32(y * i)), f32(f32(x * i) + f32(y * r))]
  }
  let different = 0
  for (let base = 0; base < input.length; base += 2 * n) {
    const line = Array.from(perm, (j): Complex => [input[base + 2 * j]!, input[base + 2 * j + 1]!])
    let m = 1
    for (const p of radices(n)) {
      const step = n / (m * p)
      for (let block = 0; block < n; block += m * p) {
        for (let j = 0; j < m; j++) {
          const at = block + j
          const t = Array.from({ length: p }, (_, q) => multiply(line[at + q * m]!, q * j * step))
          for (let r = 0; r < p; r++) {
            let [x, y] = t[0]!
            for (let q = 1; q < p; q++) {
              const [a, b] = multiply(t[q]!, (r * q % p) * (n / p))
              x = f32(x + a)
              y = f32(y + b)
            }
            line[at + r * m] = [x, y]
          }
        }
      }
      m *= p
    }
    line.forEach(([x, y], i) => {
      if (x !== actual[base + 2 * i] || y !== actual[base + 2 * i + 1]) different++
    })
  }
  return different
}

// The drag check's lines of 256 points, for which the search has neither a pipeline nor tables: laid as `lines` takes them.
const tileLines = async (device: GPUDevice, count: number, data: GPUBuffer, inverse: boolean) => {
  const p = await pipeline(device, 'cols 256', arithmetic + '\n' + fftWgsl, { N: 256 }, 'cols')
  const u = uniform(device, new Uint32Array([256, 2, 2, 0, Number(inverse), 0, 0, 0]))
  const list = storage(device, new Uint32Array(Array.from({ length: count }, (_, i) => [0, 0, 0, 0, 0, 0, i, 0]).flat()))
  const perm = storage(device, permutation(256)), tw = storage(device, twiddles(256))
  try {
    dispatch(device, p, bind(device, p, [u, list, perm, tw, undefined, undefined, undefined, undefined, data]), [1, count])
  } finally {
    for (const b of [u, list, perm, tw]) b.destroy()
  }
}

/** Compare each line in both directions with the float32 transform, the forward result with a
 * direct DFT in doubles, and the round trip with the input. */
export const fftLines = async (power: Power, count = 4) => {
  const { g, t } = await engine(power)
  const { device } = g
  return scoped(device, 'fft lines', async () => {
    const rows = []
    let seed = 20261126
    const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff - 0.5
    for (const n of [960, 540, 480, 270, 240, 135, 256]) {
      const data = new Float32Array(2 * n * count).map(() => rnd())
      // fft.wgsl takes the lines two by two, point by point beside each other
      const place = (l: number, i: number) => 2 * (((l >> 1) * n + i) * 2 + (l & 1))
      const laid = new Float32Array(data.length)
      for (let l = 0; l < count; l++) for (let i = 0; i < n; i++) laid.set(data.subarray(2 * (l * n + i), 2 * (l * n + i) + 2), place(l, i))
      const buffer = storage(device, laid)
      const transformed = async (inverse: boolean) => {
        await (n === 256 ? tileLines(device, count / 2, buffer, inverse) : runJobs(device, [t.lines(n, count / 2, buffer, inverse)]))
        const got = new Float32Array(await read(device, buffer)), out = new Float32Array(data.length)
        for (let l = 0; l < count; l++) for (let i = 0; i < n; i++) out.set(got.subarray(place(l, i), place(l, i) + 2), 2 * (l * n + i))
        return out
      }
      const forward = await transformed(false)
      const back = await transformed(true)
      buffer.destroy()
      let forwardError = 0, largest = 0, roundTrip = 0
      for (let l = 0; l < count; l++) {
        const re = Float64Array.from({ length: n }, (_, i) => data[2 * (l * n + i)]!)
        const im = Float64Array.from({ length: n }, (_, i) => data[2 * (l * n + i) + 1]!)
        const [wr, wi] = dft(re, im, false)
        for (let k = 0; k < n; k++) {
          largest = Math.max(largest, Math.hypot(wr[k]!, wi[k]!))
          forwardError = Math.max(forwardError, Math.hypot(forward[2 * (l * n + k)]! - wr[k]!, forward[2 * (l * n + k) + 1]! - wi[k]!))
          roundTrip = Math.max(roundTrip, Math.hypot(back[2 * (l * n + k)]! / n - re[k]!, back[2 * (l * n + k) + 1]! / n - im[k]!))
        }
      }
      rows.push({ n, forward: forwardError / largest, roundTrip,
        forwardDifferent: differentBins(data, forward, n, false), inverseDifferent: differentBins(forward, back, n, true) })
    }
    return { power, info: g.info, rows, uncaptured: [...g.uncaptured] }
  })
}

/** Compare a single peak with the first of two, including ties across tiles and the -1 sentinel. */
export const peakEdges = async (power: Power) => {
  const { g, t } = await engine(power)
  const { device } = g
  const w = 128, h = 64, size = w * h
  const surfaces = [
    new Float32Array(size),
    new Float32Array(size),
    new Float32Array(size),
    new Float32Array(size).fill(-2),
    Float32Array.from({ length: size }, (_, i) => -1.25 - (i % 7) / 8),
  ]
  surfaces[0]![5] = surfaces[0]![17 * w + 5] = 1
  surfaces[1]![size - 1] = 1
  surfaces[1]![0] = 0.5
  surfaces[2]![w / 2] = 1
  const n = surfaces.length
  const input = storage(device, Float32Array.from(surfaces.flatMap((s) => [...s])))
  const list = storage(device, new Uint32Array(surfaces.flatMap((_, i) => [i, 2 * i, 0, 0])))
  const best = storage(device, n * Math.ceil(size / 2048) * 4 * 8)
  const slots = storage(device, n * 2 * 16)
  const peaks = async (count: number) => {
    await runJobs(device, t.peakJobs(h, w, count, list, n, input, best, slots))
    const values = new Float32Array(await read(device, slots))
    return surfaces.map((_, i) => [...values.subarray(8 * i, 8 * i + 3)])
  }
  try {
    return { one: await peaks(1), two: await peaks(2), uncaptured: [...g.uncaptured] }
  } finally {
    for (const b of [input, list, best, slots]) b.destroy()
  }
}

/** Step 3: the 24 surfaces and the 41 of the scale search of a smoke pair against the reference's made in doubles:
 * the largest |r - r64| of each window against max(1e-6, 8 d), d the reference's own distance there (spec 5.1). */
export const seedsSurfaces = async (shot: number, q: number, power: Power) => {
  const { g, t } = await engine(power)
  const { device } = g
  return scoped(device, 'seeds surfaces', async () => {
    const c = await goldenCase(shot)
    const pair = c.pairs[q]!
    const fa = await frameOf(g, shot, pair.a), fb = await frameOf(g, shot, pair.b)
    const a = t.frame(fa), b = t.frame(fb)
    const s = t.surfaces()
    await runJobs(device, [...a.jobs, ...b.jobs, ...t.pair(a.frame, b.frame, s)])
    const shapes = await Promise.all(s.surfaces.map(async (buf) => new Float32Array(await read(device, buf))))
    const zoom = new Float32Array(await read(device, s.zoom))
    const windows = []
    for (let w = 0; w < WINDOWS.length; w++) {
      const { shape, slot } = PLACES[w]!
      const size = SHAPES[shape]!.h * SHAPES[shape]!.w
      const have = shapes[shape]!.subarray(slot * size, (slot + 1) * size)
      const r32 = await array(shot, c, `r32-${q}-${w}`), r64 = await array(shot, c, `r64-${q}-${w}`)
      windows.push(distance(have, r32, r64))
    }
    const scales = []
    const z32 = await array(shot, c, `zr32-${q}`), z64 = await array(shot, c, `zr64-${q}`)
    for (let j = 0; j < 41; j++) {
      const at = (x: Float32Array) => x.subarray(j * 129600, (j + 1) * 129600)
      scales.push(distance(at(zoom), at(z32), at(z64)))
    }
    for (const x of [fa, fb, ...Object.values(a.frame).flat(), ...Object.values(b.frame).flat(), ...s.surfaces, s.zoom, s.slots]) (x as GPUBuffer).destroy()
    return { shot, pair: q, power, info: g.info, windows, scales, uncaptured: [...g.uncaptured] }
  })
}

const distance = (have: Float32Array, r32: Float32Array, r64: Float32Array) => {
  let mine = 0, theirs = 0, top = 0
  for (let i = 0; i < r64.length; i++) {
    mine = Math.max(mine, Math.abs(have[i]! - r64[i]!))
    theirs = Math.max(theirs, Math.abs(r32[i]! - r64[i]!))
    top = Math.max(top, r64[i]!)
  }
  return { mine, theirs, bound: Math.max(1e-6, 8 * theirs), top }
}

/** Step 4: the 64 slots and the 41 peaks of the scale search of every linked pair of a golden shot against the
 * reference's (spec 5.2): a slot not at risk within 2e-5 in height and 0.002 px in shift; the same slots pass their least;
 * the same best scale unless the second lies within 1e-4 of the first. At risk: a height within 1e-4 of its window's
 * least, of the next top the window left out or of another kept peak of its window; a shift within 0.002 px of a third
 * of the window. */
export const seedsPeaks = async (shot: number, power: Power, first = 0, count = Infinity) => {
  const { g, t } = await engine(power)
  const { device } = g
  return scoped(device, 'seeds peaks', async () => {
    const c = await goldenCase(shot)
    const out = { pairs: 0, slots: 0, atRisk: 0, height: 0, shift: 0, far: [] as string[], passing: [] as string[], scaleHeight: 0, scaleShift: 0,
      bestAtRisk: 0, bestOff: [] as string[], start: 0 }
    const s = t.surfaces()
    const kept = new Map<number, ReturnType<typeof t.frame>>()
    const made = async (k: number) => {
      if (!kept.has(k)) {
        const luma = await frameOf(g, shot, k)
        const m = t.frame(luma)
        await runJobs(device, m.jobs)
        luma.destroy()
        kept.set(k, m)
      }
      return kept.get(k)!
    }
    const drop = (m: ReturnType<typeof t.frame>) => { for (const x of [m.frame.half, m.frame.quarter, m.frame.highH, m.frame.highQ, m.frame.means, ...m.frame.specs]) x.destroy() }
    const least = WINDOWS.flatMap((w) => Array.from({ length: w.count }, () => w.least))
    const windowOf = WINDOWS.flatMap((w, i) => Array.from({ length: w.count }, () => i))
    const pairs = c.pairs.slice(first, first + Math.min(count, c.pairs.length))
    for (const [i, pair] of pairs.entries()) {
      const q = first + i
      const a = await made(pair.a)
      const b = await made(pair.b)
      await runJobs(device, t.pair(a.frame, b.frame, s))
      for (const [k, m] of kept) {
        if (k < pair.b) {
          drop(m)
          kept.delete(k)
        }
      }
      const slots = new Float32Array(await read(device, s.slots))
      out.pairs++
      for (let k = 0; k < 64; k++) {
        const [dx, dy, h] = [slots[4 * k]!, slots[4 * k + 1]!, slots[4 * k + 2]!]
        const [wdx, wdy, wh] = pair.slots[k]! as [number, number, number]
        const w = WINDOWS[windowOf[k]!]!
        const kin = pair.slots.filter((_, j) => windowOf[j] === windowOf[k] && j !== k).map((x) => x[2]!)
        // a slot with no peak (-1) is at no risk from another without one: both are held to be -1 here too
        const risk = Math.abs(wh - least[k]!) < 1e-4 || (wh !== -1 && (Math.abs(wh - pair.next[windowOf[k]!]!) < 1e-4 || kin.some((v) => Math.abs(v - wh) < 1e-4)))
          || Math.abs(Math.abs(wdx) - w.w / 3) < 0.002 || Math.abs(Math.abs(wdy) - w.h / 3) < 0.002
        out.slots++
        if (risk) { out.atRisk++; continue }
        if ((wh >= least[k]!) !== (h >= least[k]!)) out.passing.push(`${q}:${k}`)
        if (wh === -1 || h === -1) {
          if (wh !== h && Math.max(wh, h) >= 0.02) out.far.push(`${q}:${k} ${wh} ${h}`)
          continue
        }
        out.height = Math.max(out.height, Math.abs(h - wh))
        out.shift = Math.max(out.shift, Math.abs(dx - wdx), Math.abs(dy - wdy))
      }
      const heights = Array.from({ length: 41 }, (_, j) => slots[4 * (64 + j) + 2]!)
      const want = pair.scale.map((x) => x[2]!)
      for (let j = 0; j < 41; j++) {
        out.scaleHeight = Math.max(out.scaleHeight, Math.abs(heights[j]! - want[j]!))
        if (want[j]! > 0) out.scaleShift = Math.max(out.scaleShift, Math.abs(slots[4 * (64 + j)]! - pair.scale[j]![0]!), Math.abs(slots[4 * (64 + j) + 1]! - pair.scale[j]![1]!))
      }
      const sorted = [...want].sort((x, y) => y - x)
      if (sorted[0]! - sorted[1]! < 1e-4) out.bestAtRisk++
      else if (best(heights) !== pair.best) out.bestOff.push(`${q}: ${best(heights)} for ${pair.best}`)
      else {
        const k = SCALES[pair.best]!
        const sx = slots[4 * (64 + pair.best)]!, sy = slots[4 * (64 + pair.best) + 1]!
        out.start = Math.max(out.start, Math.abs(CXQ - k * CXQ + k * sx - pair.start[2]!), Math.abs(CYQ - k * CYQ + k * sy - pair.start[5]!))
      }
    }
    for (const m of kept.values()) drop(m)
    for (const x of [...s.surfaces, s.zoom, s.slots]) x.destroy()
    return { shot, power, info: g.info, ...out, longestJob: longestJob(device), uncaptured: [...g.uncaptured] }
  })
}
const CXQ = 239.5, CYQ = 134.5

/** The largest distance in full resolution pixels between where two motions put the frame's four corners. */
export const apart = (m1: Matrix, m2: Matrix) => {
  const a = shift(m1), b = shift(m2)
  let d = 0
  for (let c = 0; c < 4; c++) d = Math.max(d, Math.hypot(a[2 * c]! - b[2 * c]!, a[2 * c + 1]! - b[2 * c + 1]!))
  return d
}

// six numbers of a matrix of quarter resolution pixels (the reference's start)
const sixOfQuarter = (m: number[]): Six => {
  const [a, b, x, c, d, y] = m as [number, number, number, number, number, number]
  return [a, b, (x - CXQ + CXQ * a + CYQ * b) / 240, c, d, (y - CYQ + CXQ * c + CYQ * d) / 240].map(f32) as Six
}

/** Two zoom fits, same matrix and pictures. Only one job still holds the brightness offset from the coarser fit. */
export const zoomOffset = async (power: Power) => {
  const { g, al } = await engine(power)
  const { device } = g
  return scoped(device, 'zoom offset', async () => {
    const image = Float32Array.from({ length: 960 * 540 }, (_, i) => 0.35 + (i * 499 % 227) / 1024)
    const a = storage(device, image)
    const b = storage(device, image.map((x, i) => x + (i % 960 < 480 ? 0.04 : 0.01)))
    const six: Six = [1, 0, 0, 0, 1, 0]
    const data = jobData([{ six }, { six }])
    data[14] = 0.18
    const jobs = storage(device, data)
    try {
      const steps = al.everywhere('H', a, b, jobs, 2, 7, 2 / 255)
      const results = []
      for (const part of [steps.slice(0, 1), steps.slice(1)]) {
        await runJobs(device, part)
        const got = new Float32Array(await read(device, jobs))
        results.push({ clean: [...got.subarray(0, 7)], reused: [...got.subarray(8, 15)] })
      }
      return { results, uncaptured: [...g.uncaptured] }
    } finally {
      al.release()
      for (const x of [a, b, jobs]) x.destroy()
    }
  })
}

/** Step 5: the zoom seed of every linked pair refined from the reference's own start (at quarter resolution on every
 * point, then at half resolution on every 7th), against the reference's zoom (spec 5.2: within 0.05 px at the corners);
 * and the seeds made with it from the reference's slots, against the reference's seeds. After the quarter stage the two
 * agree within 2e-4 px; a half stage that moves the zoom a pixel or more (a weak correlation, a long path) carries the
 * float32 places' rounding further: those pairs are counted apart (`overMoving`), not held to 0.05 px; nor is a zoom the
 * seeds drop (within 0.6 px of one kept), which never leaves _seeds (`overDropped`). */
export const seedsZooms = async (shot: number, power: Power, first = 0, count = Infinity, quarterOnly = false) => {
  const { g, t, al } = await engine(power)
  const { device } = g
  return scoped(device, 'seeds zooms', async () => {
    const c = await goldenCase(shot)
    const pairs = c.pairs.slice(first, first + Math.min(count, c.pairs.length))
    const distances: number[] = []
    const zooms: Matrix[] = []
    const moves: number[] = []
    const kept: boolean[] = []
    const seedsOff: string[] = []
    let translations = 0
    const jobs = storage(device, 32)
    for (const [i, pair] of pairs.entries()) {
      const fa = await frameOf(g, shot, pair.a), fb = await frameOf(g, shot, pair.b)
      const la = t.levels(fa), lb = t.levels(fb)
      device.queue.writeBuffer(jobs, 0, jobData([{ six: sixOfQuarter(pair.start) }]))
      await runJobs(device, [la.job, lb.job, ...al.everywhere('Q', la.buffers.quarter, lb.buffers.quarter, jobs, 1, 1, 2 / 255)])
      const quarter = matrixOf(sixOfJob(new Float32Array(await read(device, jobs)), 0))
      if (!quarterOnly) await runJobs(device, al.everywhere('H', la.buffers.half, lb.buffers.half, jobs, 1, 7, 2 / 255))
      const zoom = matrixOf(sixOfJob(new Float32Array(await read(device, jobs)), 0))
      moves.push(apart(zoom, quarter))
      al.release()
      for (const x of [fa, fb, ...Object.values(la.buffers), ...Object.values(lb.buffers)]) x.destroy()
      distances.push(apart(zoom, pair.zoom))
      zooms.push(zoom)
      const slots = pair.slots.map((x) => [x[0]!, x[1]!, x[2]!] as Slot)
      const have = seedsOf(slots, zoom), want = seedsOf(slots, pair.zoom)
      const golden = (c.pairs[first + i] as unknown as { seeds: [string, number[]][] }).seeds
      if (JSON.stringify(want.map((x) => [x.model, x.matrix])) !== JSON.stringify(golden)) seedsOff.push(`${first + i}: the host's seeds from the reference's zoom differ`)
      if (have.map((x) => x.model).join() !== want.map((x) => x.model).join()) seedsOff.push(`${first + i}: ${have.map((x) => x.model).join()} for ${want.map((x) => x.model).join()}`)
      translations += want.filter((x) => x.model === 'translation').length
      kept.push(want.at(-1)!.model === 'similarity')
    }
    jobs.destroy()
    const sorted = [...distances].sort((x, y) => x - y)
    return { shot, power, info: g.info, pairs: pairs.length, largest: sorted.at(-1) ?? 0, median: sorted[sorted.length >> 1] ?? 0,
      over: distances.filter((d, i) => d > 0.05 && moves[i]! < 1 && kept[i]).length,
      overMoving: distances.filter((d, i) => d > 0.05 && moves[i]! >= 1 && kept[i]).length,
      overDropped: distances.filter((d, i) => d > 0.05 && !kept[i]).length,
      moving: moves.filter((m) => m >= 1).length, distances, moves, zooms, seedsOff, translations, longestJob: longestJob(device), uncaptured: [...g.uncaptured] }
  })
}

const scouts = new Map<Power, ReturnType<typeof scout>>()
const scoutOf = async (power: Power) => {
  const g = await gpu(power)
  if (!scouts.has(power)) scouts.set(power, scout(g))
  return { g, s: await scouts.get(power)! }
}

type GoldenFinal = { models: string[], matrices: number[][], supports: number[] }
type GoldenSeeds = SeedCase & { tau: string, stepped: boolean, stride: number, reach: string, picks: { p: number, moves: boolean, gain: number }[],
  pairs: (GoldenPair & { final: GoldenFinal, B: number, seeds: [string, number[]][] })[] }

/** Steps 7 to 9: a golden shot through the whole scout with its seeds, on the luma the case holds (the reference's,
 * uploaded; or the tab's), against the reference's decision level: tau, stepped and the stride; every pair's final
 * candidates and supports; the reach and the verdict (spec 5.5). `runs` > 1 times the shot (the first a warm-up). */
export const seedsShot = async (shot: number, power: Power, runs = 1, luma: 'seeds' | 'tab' = 'seeds', stop?: number) => {
  const { g, s } = await scoutOf(power)
  const { device } = g
  const c = await goldenCase(shot, luma) as GoldenSeeds
  const frames: GPUBuffer[] = []
  for (let k = 0; k < c.n; k++) frames.push(storage(device, await goldenBytes(`${luma}/${shot}/full-${k}.f16`)))
  await device.queue.onSubmittedWorkDone()
  const results: Scouted[] = []
  const debug: Record<string, unknown>[] = []
  for (let i = 0; i < runs; i++) results.push(await s.run(frames, undefined, { seeds: true, stop, debug: i === runs - 1 ? debug : undefined }))
  for (const f of frames) f.destroy()
  const r = results.at(-1)!
  const tau = Number(c.tau)
  const pairs = (r.pairs ?? []).map((p, q) => {
    const want = c.pairs[q]!.final
    const have = p.candidates
    const strongest = (models: string[], supports: number[], matrices: number[][]) => {
      if (supports.length < 2) return undefined
      let b = 1
      for (let k = 2; k < supports.length; k++) if (supports[k]! > supports[b]!) b = k
      return { model: models[b]!, support: supports[b]!, matrix: matrices[b]! }
    }
    const ws = strongest(want.models, want.supports, want.matrices)
    const hs = strongest(have.map((x) => x.model), have.map((x) => x.support), have.map((x) => x.matrix))
    return {
      q, skipped: p.skipped, B: [p.B, c.pairs[q]!.B], models: [have.map((x) => x.model).join(), want.models.join()],
      supports: [have.map((x) => x.support), want.supports],
      strongest: ws && hs ? { same: ws.model === hs.model, apart: ws.model === hs.model ? apart(hs.matrix, ws.matrix) : Infinity, support: [hs.support, ws.support] } : { one: !!ws !== !!hs },
    }
  })
  const both = pairs.filter((p) => 'same' in p.strongest)
  return {
    shot, power, info: g.info, n: c.n, kind: c.kind, luma,
    verdict: r.verdict, tau: [r.noise?.tau, tau], tauRatio: (r.noise?.tau ?? NaN) / tau, tauExact: r.noise?.tau === tau,
    skippedOff: (r.pairs ?? []).filter((p, q) => p.skipped !== (c.pairs[q]!.B < 1037)).length, stepped: [r.noise?.stepped, c.stepped], stride: [r.stride, c.stride],
    allows: [r.allows, Number(c.reach)], reachRatio: (r.allows ?? NaN) / Number(c.reach),
    picks: { moves: [r.noise?.moves, c.picks.map((p) => p.moves)], gains: [r.noise?.gains, c.picks.map((p) => p.gain)] },
    pairs: pairs.length, B: pairs.filter((p) => p.B[0] !== p.B[1]).length,
    strongest: { both: both.length, sameModel: both.filter((p) => (p.strongest as { same: boolean }).same).length,
      within005: both.filter((p) => (p.strongest as { apart: number }).apart <= 0.05).length, within025: both.filter((p) => (p.strongest as { apart: number }).apart <= 0.25).length,
      oneSide: pairs.filter((p) => 'one' in p.strongest && p.strongest.one).length,
      // its support within max(40 points, 1%) of the reference's (spec 5.4)
      support: both.filter((p) => { const [h, w] = (p.strongest as { support: number[] }).support; return Math.abs(h! - w!) <= Math.max(40, 0.01 * w!) }).length },
    sameModels: pairs.filter((p) => p.models[0] === p.models[1]).length,
    // (link1) the pairs left with the identity alone on both sides: its support, the points within tau
    alone: (() => {
      const both = pairs.map((p) => ({ q: p.q, have: p.supports[0]!, want: p.supports[1]! })).filter((p) => p.have.length === 1 && p.want.length === 1)
      return { pairs: both.length, off: both.filter((p) => p.have[0] !== p.want[0]).map((p) => ({ q: p.q, have: p.have[0], want: p.want[0] })) }
    })(),
    detail: pairs,
    unions: debug.filter((d) => 'union' in d).map((d) => {
      const want = (c as unknown as { chunks: { first: number, pass: number, model: string, union: number, k: number }[] }).chunks
        .find((x) => x.first === d.first && x.pass === d.pass && x.model === d.model)
      return { ...d, want: want && [want.union, want.k] }
    }),
    walls: results.map((x) => x.ms.wall), gpu: results.map((x) => x.ms.gpu), longestByKind: r.ms.longest, waits: r.waits, submits: results.map((x) => x.submits),
    longestSubmit: Math.max(...results.map((x) => x.longestSubmit)), longestGpu: Math.max(0, ...results.map((x) => x.longestGpu ?? 0)),
    longestJob: Math.max(0, ...results.map((x) => x.longestJob ?? 0)),
    uncaptured: [...g.uncaptured],
  }
}

const seedEngines = new Map<Power, ReturnType<typeof seedsOn>>()
type GoldenPass = { into: number, cover: [number, number][], keep: number[], prunes: number[][], models: Model[], refined?: Record<string, number[]> }
type PassLog = { q: number, into: number, cover: [number, number][], keep: number[], prunes: number[][] }

/** Steps 6 and 7 of the specification: one pass of _pairs fed the reference's own candidates into it (its seeds into
 * pass 0; what it kept and refined into the passes after) and its tau, with no refinement: the cover's steps (which
 * candidate, its gain as a count), what the cover keeps and the supports of every pruning, against the reference's.
 * The identity reads to the bit and a moving candidate at float32 places within 2e-4 px of the reference's, so a count
 * moves by a point here and there, or by a cell's 16 (`gain`, `support`: the most one moved). */
export const seedsPass = async (shot: number, power: Power, pass: number) => {
  const g = await gpu(power)
  const { device } = g
  if (!seedEngines.has(power)) seedEngines.set(power, seedsOn(g))
  const engine = await seedEngines.get(power)!
  const sub = submitter(g, pacer())
  const c = await goldenCase(shot) as unknown as { n: number, tau: string, pairs: { a: number, b: number, seeds: [Model, number[]][], passes: GoldenPass[] }[] }
  const frames: GPUBuffer[] = []
  for (let k = 0; k < c.n; k++) frames.push(storage(device, await goldenBytes(`seeds/${shot}/full-${k}.f16`)))
  await device.queue.onSubmittedWorkDone()
  const into = c.pairs.map((p): Seed[] => {
    if (pass === 0) return p.seeds.map(([model, matrix]) => ({ model, matrix }))
    const before = p.passes[pass - 1]!
    return before.models.map((model, k) => ({ model, matrix: k === 0 ? IDENTITY_MATRIX : before.refined![String(k)]! }))
  })
  const debug: Record<string, unknown>[] = []
  const tally = newTally()
  await scoped(device, 'seeds pass', () => engine.pairsPasses(frames, into, c.pairs.map((p): [number, number] => [p.a, p.b]), Number(c.tau), false, sub, tally, debug, 0))
  const settled = await sub.settle(tally)
  for (const f of frames) f.destroy()
  const out = { judged: 0, moving: 0, gains: 0, supports: 0, gain: 0, support: 0, gainsMoved: 0, supportsMoved: 0, stepsOff: [] as string[], keepOff: [] as string[], prunesOff: [] as string[] }
  for (const d of debug as unknown as PassLog[]) {
    const want = c.pairs[d.q]!.passes[pass]!
    out.judged++
    if (d.into !== want.into) {
      out.stepsOff.push(`${d.q}: ${d.into} candidates for ${want.into}`)
      continue
    }
    // the cover's steps while the reference's gains anything: a step that gains nothing takes any candidate
    for (const [i, [taken, gain]] of want.cover.entries()) {
      if (gain === 0) break
      const have = d.cover[i]!
      if (have[0] !== taken) {
        out.stepsOff.push(`${d.q}: step ${i} takes ${have[0]} (${have[1]}) for ${taken} (${gain})`)
        break
      }
      out.gains++
      if (have[1] !== gain) out.gainsMoved++
      out.gain = Math.max(out.gain, Math.abs(have[1] - gain))
    }
    if (d.keep.join() !== want.keep.join()) {
      out.keepOff.push(`${d.q}: keeps ${d.keep.join()} for ${want.keep.join()}`)
      continue
    }
    // the reference judges a pair once more when only the identity is left; the tab does not
    const prunes = want.prunes.filter((supports) => supports.length > 1)
    if (prunes.length) out.moving++
    if (d.prunes.length !== prunes.length) {
      out.prunesOff.push(`${d.q}: ${d.prunes.length} prunings for ${prunes.length}`)
      continue
    }
    for (const [i, supports] of prunes.entries()) {
      for (const [k, count] of supports.entries()) {
        out.supports++
        if (d.prunes[i]![k] !== count) out.supportsMoved++
        out.support = Math.max(out.support, Math.abs(d.prunes[i]![k]! - count))
      }
    }
  }
  return { shot, power, info: g.info, pass, pairs: c.pairs.length, ...out, waits: tally.waits, longestGpu: settled.longestGpu ?? 0, longestJob: settled.longestJob, uncaptured: [...g.uncaptured] }
}

/** torch.quantile's two ranks of 0.995 among n values as the card makes them (pairs.wgsl `ranks`), for each count given:
 * [low, high], 0-based. */
export const seedsRanks = async (power: Power, counts: number[]) => {
  const g = await gpu(power)
  const { device } = g
  return scoped(device, 'seeds ranks', async () => {
    const pipe = await pipeline(device, 'ranks', arithmetic + '\n' + pairsWgsl, {}, 'ranks')
    const count = storage(device, 16)
    const state = storage(device, 32)
    const ranks: [number, number][] = []
    for (const n of counts) {
      device.queue.writeBuffer(count, 0, new Uint32Array([n, 0, 0, 0]))
      await runJobs(device, [(pass) => {
        pass.setPipeline(pipe)
        pass.setBindGroup(0, bind(device, pipe, [undefined, undefined, undefined, undefined, undefined, undefined, undefined, count, undefined, undefined, undefined, state]))
        pass.dispatchWorkgroups(1)
      }])
      const words = new Uint32Array(await read(device, state))
      ranks.push([words[1]!, words[5]!])
    }
    for (const b of [count, state]) b.destroy()
    return { power, info: g.info, ranks, uncaptured: [...g.uncaptured] }
  })
}
