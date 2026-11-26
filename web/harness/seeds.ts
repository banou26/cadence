import type { Gpu, Power } from '../src/device.ts'
import type { Job } from '../src/seeds/transform.ts'

import { open, scoped, storage } from '../src/device.ts'
import { PLACES, SHAPES, transformOn } from '../src/seeds/transform.ts'
import { WINDOWS } from '../src/seeds/host.ts'

// The seeds against the reference's golden cases (tools/golden.py seeds and smoke), piece by piece: the maps to the bit,
// the transform against one in doubles, the surfaces and the peaks within the specification's bounds (spec 5).

const devices = new Map<Power, Promise<Gpu>>()
const gpu = (power: Power) => {
  if (!devices.has(power)) devices.set(power, open(power))
  return devices.get(power)!
}
const engines = new Map<Power, ReturnType<typeof transformOn>>()
const engine = async (power: Power) => {
  const g = await gpu(power)
  if (!engines.has(power)) engines.set(power, transformOn(g.device))
  return { g, t: await engines.get(power)! }
}

const fetchBytes = async (url: string) => {
  const response = await fetch(url)
  if (!response.ok) throw new Error(`${url}: ${response.status} ${await response.text()}`)
  return response.arrayBuffer()
}

type Arrays = Record<string, { file: string, shape: number[], type: string }>
export type SeedCase = Record<string, unknown> & { shot: number, n: number, arrays: Arrays, pairs: GoldenPair[], stride: number }
export type GoldenPair = { a: number, b: number, slots: number[][], next: number[], scale: number[][], best: number, start: number[], zoom: number[] }

export const goldenCase = async (shot: number, luma: 'seeds' | 'tab' = 'seeds') =>
  await (await fetch(`/golden/${luma}/${shot}/case.json`)).json() as SeedCase
const array = async (shot: number, c: SeedCase, name: string) => {
  const a = c.arrays[name]
  if (!a) throw new Error(`shot ${shot}: no array ${name}`)
  return new Float32Array(await fetchBytes(`/golden/seeds/${shot}/${a.file}`))
}
export const frameOf = async (g: Gpu, shot: number, k: number) =>
  storage(g.device, new Uint16Array(await fetchBytes(`/golden/seeds/${shot}/full-${k}.f16`)))

/** Encodes jobs into one compute pass a job, one submit for all, and waits for them. */
export const runJobs = async (device: GPUDevice, jobs: Job[]) => {
  const encoder = device.createCommandEncoder()
  for (const job of jobs) {
    const pass = encoder.beginComputePass()
    job(pass)
    pass.end()
  }
  device.queue.submit([encoder.finish()])
  await device.queue.onSubmittedWorkDone()
}

export const readBuffer = async (device: GPUDevice, buffer: GPUBuffer, size = buffer.size) => {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const encoder = device.createCommandEncoder()
  encoder.copyBufferToBuffer(buffer, 0, staging, 0, size)
  device.queue.submit([encoder.finish()])
  await staging.mapAsync(GPUMapMode.READ)
  const out = staging.getMappedRange().slice(0)
  staging.unmap()
  staging.destroy()
  return out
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
    const check = async (name: string, buffer: GPUBuffer) => { out[name] = bitsDiffer(await array(shot, c, `${name}-${q}`), new Float32Array(await readBuffer(device, buffer))) }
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

/** Step 3: each of the six lengths on random lines against a transform in doubles: the forward error over the largest
 * bin, and the round trip (forward, inverse, over n) against the line. */
export const fftLines = async (power: Power, count = 4) => {
  const { g, t } = await engine(power)
  const { device } = g
  return scoped(device, 'fft lines', async () => {
    const rows = []
    let seed = 20261126
    const rnd = () => (seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff - 0.5
    for (const n of [960, 540, 480, 270, 240, 135]) {
      const data = new Float32Array(2 * n * count).map(() => rnd())
      const buffer = storage(device, data)
      await runJobs(device, [t.lines(n, count, buffer, false)])
      const forward = new Float32Array(await readBuffer(device, buffer))
      await runJobs(device, [t.lines(n, count, buffer, true)])
      const back = new Float32Array(await readBuffer(device, buffer))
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
      rows.push({ n, forward: forwardError / largest, roundTrip })
    }
    return { power, info: g.info, rows, uncaptured: [...g.uncaptured] }
  })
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
    const shapes = await Promise.all(s.surfaces.map(async (buf) => new Float32Array(await readBuffer(device, buf))))
    const zoom = new Float32Array(await readBuffer(device, s.zoom))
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
