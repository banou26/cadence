import type { CadenceMode } from '../../src/stream/messages.ts'
import type { Gpu } from '../../src/device.ts'
import { setImmediate as nextTurn } from 'node:timers/promises'
import { afterEach, expect, it, vi } from 'vite-plus/test'
import { pipeline } from '../../src/device.ts'
import { fastOn, fastPipes } from '../../src/fast/index.ts'
import { outputsIn } from '../../src/record/index.ts'
import { checkedAt, stepAt, timeOf } from '../../src/record/timeline.ts'
import { matrixOf, runs, sample } from '../../src/record/track.ts'
import { displayChoice, selectShot } from '../../src/stream/selection.ts'

vi.mock('../../src/stream/engine.ts', () => ({ fastScan: true }))

vi.mock('../../src/device.ts', async original => ({
  ...await original<typeof import('../../src/device.ts')>(),
  pipeline: vi.fn(async (_: unknown, label: string) => label),
  storage: (_: unknown, size: number) => ({ size, destroy() {} }),
  uniform: () => ({ destroy() {} }),
  bind: (_: unknown, _pipe: unknown, resources: unknown[]) => resources,
}))

afterEach(() => vi.unstubAllGlobals())

it.for([
  ['amd', 'rdna-2', 1], ['amd', 'rdna-3', 1], ['amd', '', 0],
  ['nvidia', 'blackwell', 0], ['apple', 'apple', 0], ['', '', 0],
] as const)('selects the measured quality programs for %s %s', async ([vendor, architecture, tiledVotes]) => {
  const build = vi.mocked(pipeline)
  build.mockClear()
  const device = {} as GPUDevice
  await fastPipes({ device, adapter: { info: { vendor, architecture } } } as Gpu)
  const steps = build.mock.calls.filter(([, , , , entry]) => entry === 'tileMean540' || entry === 'gate540')
  expect(steps).toHaveLength(2)
  for (const args of steps) {
    expect(args[0]).toBe(device)
    expect(args[3]).toEqual({ tiledVotes })
  }
})

// A command trace can check both dependencies without requiring an adapter.
// Distinct gate readings exercise offsets at the first join and final flush.
type Overlap = 'same' | 'changed' | 'shifted' | 'tail' | 'diverged'
type Grid = {
  rate: 30 | 36 | 40 | 48 | 60 | 120, offset: number,
  motion: 'pan' | 'redraw' | 'jump' | 'opposed' | 'zoom' | 'turn' | 'cut' | 'secondary' | 'stationary' | 'drag' | 'blob' | 'mixed',
}
type Trial = {
  steps?: number[]
  changedAt?: number
  contrast?: { primary: number, retry: number, total?: number }
  zeroSupport?: number
  sliding?: number
  pause?: 'stepped' | 'continuous' | 'before' | 'after'
  stop?: number
  stopAfterGates?: number
  fail?: number
  retry?: boolean | 'contrast' | 'redraw' | 'zoom'
  overlap?: Overlap
  sample?: 'plain' | 'graphic' | 'rest' | 'layer'
  full?: number[]
  detected?: number
  shifts?: ReadonlyMap<number, [number, number]>
  hits?: number
  hitSlot?: number
  grid?: Grid
  area?: number
  small?: boolean
  priority?: (sent: string[][], reading: boolean) => Promise<void> | undefined
  live?: () => boolean
}
const run = async (count: number, {
  stop = Infinity, stopAfterGates = Infinity, fail = Infinity, retry = false, overlap, grid, area, small = false,
  sample, full, detected, shifts, hits = 2000, hitSlot, priority, live = () => true, pause, steps, changedAt, contrast,
  zeroSupport, sliding,
}: Trial = {}) => {
  vi.stubGlobal('GPUBufferUsage', { UNIFORM: 1, COPY_DST: 2, COPY_SRC: 4, STORAGE: 8, MAP_READ: 16 })
  vi.stubGlobal('GPUTextureUsage', { TEXTURE_BINDING: 1, STORAGE_BINDING: 2 })
  vi.stubGlobal('GPUMapMode', { READ: 1 })
  type Copy = { size: number, bytes: ArrayBuffer, mapped: boolean }
  const submissions: string[][] = []
  const mapped: number[] = []
  const buffers: Copy[] = []
  const thresholds: number[] = []
  const inverses: Float32Array[] = []
  const seeds: number[][] = []
  let readOutputs = false
  let flows = 0
  let second = false
  let gates = 0
  let pair = -1
  const marked = (i: number) => (i === 5 && pause !== 'after') || (i === 6 && pause !== 'before')
  const device = {
    createTexture: () => ({ createView() { return {} }, destroy() {} }),
    createSampler: () => ({}),
    createBuffer: ({ size }: { size: number }) => {
      let view: ArrayBuffer | undefined
      const b = {
        size, bytes: new ArrayBuffer(size), mapped: false, destroy() {},
        async mapAsync(_mode: number, offset = 0, length = size) {
          if (offset !== 0 || length > size) throw new Error('Invalid mapping')
          if (b.mapped) throw new Error('Mapped twice')
          view = b.bytes.slice(0, length)
          b.mapped = true
          mapped.push(length)
        },
        getMappedRange(offset = 0, length = size) {
          if (!view || offset !== 0 || length !== view.byteLength) throw new Error('Invalid read range')
          if (!b.mapped || mapped.length === fail) throw new Error('Read failed')
          return view
        },
        unmap() {
          b.mapped = false
          view?.transfer()
          view = undefined
        },
      }
      buffers.push(b)
      return b
    },
    queue: {
      writeBuffer(_dest: Copy, _start: number, data: ArrayBufferView | ArrayBuffer) {
        if (data instanceof Float32Array) seeds.push(Array.from(data.slice(0, 2)))
        if (data instanceof ArrayBuffer && data.byteLength === 48) {
          const row = new Float32Array(data)
          thresholds.push(row[7]!)
          inverses.push(row.slice(0, 7))
        }
      },
      submit: (commands: string[][]) => submissions.push(commands.flat()),
    },
    createCommandEncoder: () => {
      const labels: string[] = []
      let motion: Copy | undefined, votes: Copy | undefined, tiles: Copy | undefined
      return {
        beginComputePass: () => ({
          setPipeline(label: string) { labels.push(label) },
          setBindGroup(_group: number, resources: Copy[]) {
            if (labels.at(-1) === 'fast pyrlkFB') motion = resources[10]
            if (labels.at(-1) === 'fast gate540') {
              tiles = resources[4]
              votes = resources[7]
            }
          },
          dispatchWorkgroups() {}, end() {},
        }),
        clearBuffer() {},
        copyBufferToBuffer(source: Copy, start: number, dest: Copy, at: number, size: number) {
          if (dest.mapped || at + size > dest.size || at % 4 || start + size > source.size) throw new Error('Invalid transfer')
          const word = new Float32Array(dest.bytes, at, size / 4)
          word.fill(0)
          if (source === motion) {
            if (at !== 0 || size !== 1020 * 16) throw new Error('Wrong flow range')
            if (!labels.includes('fast contrastNorm')) pair++
            const flag = pause && marked(pair) ? 'blob' : pair === 3 ? grid?.motion : undefined
            const lost = flag === 'cut' || retry && retry !== 'redraw' && retry !== 'zoom' &&
              (retry === 'contrast' ? [1, 3, 6] : [2, 3]).includes(++flows)
            const scattered = retry === 'redraw' && pair === 3
            for (let n = 0; n < (scattered ? 22 : 1020); n++) {
              // One disputed jump in a run of holds, then a real pan of one pixel per frame.
              const dx = steps ? steps[pair]! / 2
                : pause ? flag === 'blob' && n % 20 < 9 ? 3 : pause !== 'continuous' && pair === 6 ? 0 : 6
                : retry === 'redraw' ? scattered ? 7 * (n + 1) : pair >= 7 ? 0.5 : 0
                : retry === 'zoom' ? 0.5
                : flag === 'jump' ? 80
                : flag === 'secondary' && n % 16 === 0 ? 1
                : flag === 'drag' && n % 5 < 2 ? 0
                : flag === 'blob' && n % 20 < 9 ? 5
                : flag === 'mixed' && n % 20 < 9 ? 0
                : grid?.motion === 'opposed' ? n % 16 ? 6 : -1
                : sample === 'rest' ? 0
                : second && overlap === 'diverged' ? 8 : retry === true ? 7 : 2
              const x = 35 + n % 28 * 30, y = 35 + Math.floor(n / 28) * 12
              const zoom = grid?.motion === 'zoom', turn = grid?.motion === 'turn'
              word[n * 4] = zoom ? (x - 479.5) / 128 : turn ? (269.5 - y) / 128 : dx
              word[n * 4 + 1] = zoom ? (y - 269.5) / 128 : turn ? (x - 479.5) / 128 : 0
              word[n * 4 + 2] = x
              word[n * 4 + 3] = lost ? 0 : y
              if (zeroSupport !== undefined) {
                const primary = labels.includes('fast harrisBuckets')
                word[n * 4] = primary ? 24 : n < zeroSupport ? 4 : 10 + 2 * (n % 11)
                if (n >= 120) word[n * 4 + 2] = 0
                if (n >= (primary ? 54 : 60)) word[n * 4 + 3] = 0
              }
              if (contrast) {
                const normalized = labels.includes('fast contrastNorm')
                const support = normalized ? contrast.retry : contrast.primary
                const matched = normalized ? 240 : contrast.total ?? 160
                // Normalization finds more corners, including independent redraws.
                word[n * 4] = n >= support ? (n % 19) * 2 - 17 : normalized ? 20 : 24 + (n % 2 ? 0.3125 : -0.3125)
                if (n >= matched) word[n * 4 + 2] = word[n * 4 + 3] = 0
              }
              if (retry === 'zoom' && pair === 3) {
                // A fifth of the points agree on a zoom. The rest
                // move across it by different amounts.
                const scale = 0.02 + (n * 73 % 101) / 500
                word[n * 4] = n % 5 ? -(y - 270) * scale : (x - 480) / 32
                word[n * 4 + 1] = n % 5 ? (x - 480) * scale : (y - 270) / 32
              }
              if (detected !== undefined && n >= 54) {
                word[n * 4] = 15
                if (n >= detected) word[n * 4 + 2] = -0
                else word[n * 4 + 3] = -0
              }
            }
          } else if (source === tiles) {
            if (start !== 510 * 16 || size !== 510 * 8 || at !== 1020 * 16 + 60 * 34 * 8) throw new Error('Wrong noise fields')
            word[0] = 4 + gates
            word[1] = 1024
          } else if (source === votes) {
            if (at !== 1020 * 16 || size !== 60 * 34 * 8) throw new Error('Wrong vote range')
            const block = new Uint32Array(60 * 34 * 5)
            gates++
            block[3] = steps ? Number(changedAt === gates - 1) : overlap ? 9 : gates
            block[4] = 100
            if (sliding) {
              for (let b = 0; b < 60 * 34; b++) block.set([0, 0, 0, 64, 256], b * 5)
              if (gates <= sliding) {
                for (const b of [0, 1, 60, 61]) block.set([0, 100, gates > 1 ? 40 : 0, 120], b * 5)
              }
            }
            if (sample === 'layer') block[2] = 2
            if ((full || sample === 'plain' || sample === 'graphic') && gates === 2) {
              for (let b = 0; b < 60 * 34; b++) block[b * 5 + 4] = 256
              if (full) {
                for (const b of full) block.set([256, 256, 256], b * 5)
              } else {
                block.set([256, 256, 7], 3 * 5)
                for (const b of [1978, 1979, 2038, 2039]) block.set([25, 32, 16], b * 5)
              }
            }
            if (area && gates >= 9) block.set([0, area, area, 150, 200])
            if (grid && (pause ? marked(gates - 1) : gates === 4)) {
              const motion = pause ? 'blob' : grid.motion
              if (motion === 'cut') block[3] = 40
              if (motion === 'secondary' || motion === 'drag') block.set([0, 125, motion === 'secondary' ? 4 : 0, 100, 200])
              if (motion === 'blob' || motion === 'mixed') {
                // 200 unsupported pixels among 20000, with a large patch and weak support for the camera.
                block.set([0, 200, 200, 100])
                for (let i = 0; i < 100; i++) block[i * 5 + 4] = 200
              }
              if (motion === 'stationary' || motion === 'mixed') {
                block[0] = 101
                block[4] = 200
              }
            }
            if (retry === 'redraw') {
              block[1] = gates === 4 ? 6 : 0
              block[3] = [1, 4, 7].includes(gates) ? 14 : 0
            }
            if (retry === 'zoom') {
              block[1] = gates === 4 ? 6 : 1
              block[3] = gates === 4 ? 14 : 0
            }
            const packed = new Uint32Array(dest.bytes, at, size / 4)
            for (let b = 0; b < 60 * 34; b++) {
              const i = b * 5
              packed[2 * b] = block[i]! | (block[i + 1]! << 11) | (block[i + 2]! << 22)
              packed[2 * b + 1] = block[i + 3]! | (block[i + 4]! << 16)
            }
          } else if (sample === 'graphic' && size === 258 * 4) {
            // The expanded zone reaches block 3 only at bit 31 of its second row.
            const counts = new Uint32Array(dest.bytes, at, 258)
            counts[0] = 2001
            const mark = 2 * 120 + 8
            counts[2 + (mark >> 5)] = 1 << (mark & 31)
          } else if (size === 32 && labels.includes('fast still1080')) {
            const last = labels.filter(s => s === 'fast still1080').length - 1
            new Uint32Array(dest.bytes, at, 8)[hitSlot ?? last] = hits
          }
        },
        finish: () => labels,
      }
    },
  }
  const fast = await fastOn({ device } as unknown as Gpu, () => priority?.(submissions, buffers.some(b => b.mapped)))
  const luma = Array.from({ length: overlap ? 84 : count }, () => ({} as GPUBuffer))
  const pass = (samples: GPUBuffer[], a: number, core: [number, number]) => {
    const b = a + samples.length - 1, offset = grid?.offset ?? 0, step = checkedAt(stepAt(grid?.rate ?? 60))
    const span = outputsIn(a + offset, b + offset, Infinity, step)
    return fast.analyze(samples, {
      frames: [a, b], first: span.first, step,
      get outputs() { readOutputs = true; return span.outputs },
    }, offset, () => live() && submissions.length < stop && gates < stopAfterGates, small, core, shifts)
  }
  try {
    if (overlap) {
      await pass(luma.slice(0, 48), 0, [0, 35])
      second = true
      submissions.length = 0
      mapped.length = 0
      if (overlap === 'changed') luma[43] = {} as GPUBuffer
    }
    const from = overlap === 'shifted' ? 26 : overlap ? 24 : 0
    const r = await pass(luma.slice(overlap ? 24 : 0, (overlap ? 24 : 0) + count), from,
      overlap ? [from + 12, from + (overlap === 'tail' ? count - 1 : 47)] : [0, count - 1])
    return { r, submissions, mapped, gates, thresholds, inverses, readOutputs, seeds }
  } finally {
    expect(buffers.every(b => !b.mapped)).toBe(true)
    fast.destroy()
  }
}

it('keeps a long rest on the last drawing before a fast turn despite subpixel tracking noise', async () => {
  const rest = [0.004, -0.004, 0.004, -0.004, 0.004, 0]
  for (const reverse of [false, true]) {
    const steps = [...rest, 12, -10, 8, 6, 4, 4]
    if (reverse) steps.reverse()
    const { r } = await run(steps.length + 1, { steps })
    expect(r.verdict).toBe('moved')
    const track = r.shot!.moved!.tracks[0]!
    expect(runs(track)).toContainEqual(reverse ? [6, 12] : [0, 6])
    expect(sample(track, 6)).toEqual(matrixOf(track, 6))
    expect(sample(track, reverse ? 6.4 : 5.6)).toEqual(matrixOf(track, 6))
    expect(Math.abs(sample(track, reverse ? 5.6 : 6.4)[2]! - matrixOf(track, 6)[2]!)).toBeGreaterThan(1)
  }
})

it('keeps the timing of a step to or from another repeated drawing', async () => {
  for (const reverse of [false, true]) {
    const steps = [1 / 128, -1 / 128, 1 / 128, 0, 12, 0, 0, -10, 4, 8]
    if (reverse) steps.reverse()
    const { r } = await run(steps.length + 1, { steps })
    const track = r.track!
    expect(runs(track)).toContainEqual(reverse ? [6, 7] : [3, 4])
    expect(runs(track)).toContainEqual(reverse ? [3, 5] : [5, 7])
    const t = reverse ? 6 : 4
    expect(Math.abs(sample(track, t)[2]! - matrixOf(track, t)[2]!)).toBeLessThan(1.3)
  }
})

it('preserves short holds, accumulated drift, redrawn detail and gradual departures', async () => {
  for (const [rest, departure, changedAt] of [
    [[0.004, -0.004, 0], 12, undefined],
    [[0.012, 0.012, 0.012, 0.012, 0.012, 0], 12, undefined],
    [[0.004, -0.004, 0.004, -0.004, 0.004, 0], 12, 3],
    [[0.004, -0.004, 0.004, -0.004, 0.004, 0], 1, undefined],
  ] as const) {
    const steps = [...rest, departure, 6, 6, 6, 6]
    const { r } = await run(steps.length + 1, { steps, changedAt })
    expect(runs(r.track!)).toContainEqual([rest.length - 1, rest.length])
    expect(matrixOf(r.track!, 1)[2]).toBeCloseTo(rest[0], 4)
  }
})

it.for([30, 36, 40, 48, 60, 120] as const)('checks a whole pose between two source copies at %i fps', async rate => {
  for (const offset of [0, 1, 2]) {
    const grid = { rate, offset, motion: 'pan' as const }
    for (const pause of ['stepped', 'continuous'] as const) {
      const { r } = await run(17, { grid, pause })
      expect(r.verdict).toBe('moved')
      const checked = r.shot!
      const auto = selectShot(checked, offset, 'auto')!
      const shown = displayChoice(auto, checked, offset, 'auto', stepAt(rate)).shot!
      const centre = (6 + offset) * rate / 24
      const near = shown.moved!.held!.map(h => shown.first + h.k)
      expect(near).toContain(Math.ceil(centre) - 1)
      expect(near).toContain(Math.floor(centre) + 1)
      expect(near.includes(centre)).toBe(pause === 'stepped' && Number.isInteger(centre))
      expect(near).toEqual([...new Set(near)].sort((a, b) => a - b))
      expect(selectShot(checked, offset, 'keep')?.moved?.held).toEqual([])
    }
  }
})

it.for([60, 120] as const)('follows a step back beyond the first held neighbour at %i fps', async rate => {
  for (const pause of ['before', 'after'] as const) {
    const { r } = await run(17, { grid: { rate, motion: 'pan', offset: 0 }, pause })
    const auto = selectShot(r.shot!, 0, 'auto')!
    const custom = selectShot(r.shot!, 0, {})!
    const held = auto.moved!.held!.map(h => h.k)
    expect(held).toEqual(custom.moved!.held!.map(h => h.k))
    if (pause === 'before') {
      expect(held).toEqual(rate === 60 ? [13, 14, 15, 16] : [26, 27, 28, 29, 30, 31, 32])
    }
    expect(selectShot(r.shot!, 0, 'keep')!.moved!.held).toEqual([])
  }
})

it('counts fractional holds on the selected core even when the check and display rates agree', async () => {
  const { r } = await run(17)
  const checked = r.shot!
  const plan = selectShot(checked, 0, 'auto')!
  const core = (ks: number[]) => ({ ...plan, first: 5, outputs: 10, moved: { ...plan.moved!,
    held: ks.map(k => ({ k, t: timeOf(k + 5), why: 'pair' })) } })
  const half = core([0, 1, 2, 5, 6, 7])
  const over = core([0, 1, 2, 5, 6, 7, 8])
  expect(displayChoice(half, checked, 0, 'auto', stepAt(60)).shot).toBe(half)
  expect(displayChoice(over, checked, 0, 'auto', stepAt(60)).reason).toContain('5 of its 8')
  expect(displayChoice(over, checked, 0, { fallback: false }, stepAt(60)).shot).toBe(over)
})

it.for(['plain', 'graphic'] as const)('keeps the final block window and masks only stationary counts (%s)', async kind => {
  const { r } = await run(8, { sample: kind })
  const valid = 60 * 34 * 256
  const st3 = kind === 'graphic' ? 100 : 256
  expect(r.shot?.moved?.readings?.outputs[3]).toEqual([[71 / valid, 2 / valid, 64 * 4, 0, 0, st3 * 4, 0]])
  expect(r.stats.heldPairs).toBe(kind === 'graphic' ? 0 : 1)
})

it('distinguishes missing corners from rejected motion even with stale fields and signed zero', async () => {
  // Exactly 54 matches out of 120 avoid both thresholds for a contrast retry.
  for (const detected of [119, 120, 123]) {
    const { r, submissions } = await run(8, { detected })
    expect(submissions.filter(s => s.includes('fast contrastNorm'))).toHaveLength(detected === 120 ? 0 : 7)
    expect(r.track?.matrices?.at(-7)).toBe(28)
  }
})

it('keeps all 1024 votes at every corner and never joins the ends of adjacent rows', async () => {
  const valid = 60 * 34 * 256
  for (const at of [0, 58, 1920, 1978, 59]) {
    const full = [at, at + 1, at + 60, at + 61]
    const { r } = await run(8, { full })
    const peak = at === 59 ? 512 : 1024
    expect(r.shot?.moved?.readings?.outputs[3]).toEqual([[1024 / valid, 2 / valid, peak * 4, 0, 0, peak * 4, 0]])
    expect(r.stats.heldPairs).toBe(1)
  }
})

it.for(['same', 'tail', 'changed', 'shifted', 'diverged'] as const)('only reuses a verified overlap (%s)', async kind => {
  const count = kind === 'tail' ? 24 : 60
  const { r, submissions } = await run(count, { overlap: kind })
  const saved = kind === 'same' ? 20 : kind === 'tail' ? 19 : 0
  expect(submissions.filter(s => s.includes('fast pyrlkFB'))).toHaveLength(count - 1 - saved)
  expect(r.pairs).toBe(count - 1)
  expect(r.diag?.maxChangedShare).toBe(0.09)
  expect(r.track?.matrices?.at(-7)).toBe((count - 1) * (kind === 'diverged' ? 16 : 4))
})

it('prepares per-output readings only for an attempt the player can select', async () => {
  const still = await run(8, { sample: 'rest' })
  expect(still.r.why).toBe('still camera')
  expect(still.r.pairs).toBe(7)
  expect(still.r.shot).toBeUndefined()
  expect(still.readOutputs).toBe(false)
  const layer = await run(8, { sample: 'layer' })
  expect(layer.r.verdict).toBe('repeat')
  expect(layer.r.autoRefusal).toMatch(/layers are switched off/)
  expect(layer.readOutputs).toBe(true)
  expect(layer.r.shot?.moved?.readings?.outputs).toHaveLength(outputsIn(0, 7, Infinity).outputs)
})

it('keeps two to four drawings without scheduling a motion search', async () => {
  for (const count of [2, 3, 4]) {
    const { r, submissions } = await run(count)
    expect(r.why).toBe('short')
    expect(r.independentShare).toBeUndefined()
    expect(r.pairs).toBe(0)
    expect(submissions).toHaveLength(0)
  }
  expect((await run(3, { stop: 0 })).r.why).toBe('already playing')
})

it('uses the unrounded peak of all eight samples before searching the next pair', async () => {
  const low = await run(12, { hits: 103 })
  expect(low.submissions).toHaveLength(1)
  expect(low.submissions[0]!.filter(p => p === 'fast still1080')).toHaveLength(8)
  expect(low.gates).toBe(0)
  expect(low.r.why).toBe('the sampled colours show too little motion')
  expect(low.r.shot).toBeUndefined()
  expect(low.r.independentShare).toBeUndefined()
  expect(low.r.pairs).toBe(0)
  const high = await run(12, { hits: 104 })
  expect(high.r.pairs).toBe(11)
  expect(high.gates).toBe(11)
  expect(high.r.verdict).toBe('moved')
  expect(high.submissions.slice(1).flat()).not.toContain('fast still1080')
  const interior = await run(12, { hits: 104, hitSlot: 3 })
  expect(interior.r.pairs).toBe(11)
  expect(interior.gates).toBe(11)
  expect(interior.r.verdict).toBe('moved')
  const stopped = await run(12, { stop: 1, hits: 103 })
  expect(stopped.r.why).toBe('already playing')
  await expect(run(12, { fail: 1 })).rejects.toThrow('Read failed')
})

it('reads each gate with the following flow and flushes the last one exactly once', async () => {
  const { r, submissions, mapped, gates } = await run(8)
  expect(gates).toBe(7)
  expect(r.diag?.maxChangedShare).toBe(0.07)
  expect(r.pairs).toBe(7)
  const flows = submissions.filter(s => s.includes('fast pyrlkFB'))
  expect(flows).toHaveLength(7)
  expect(flows[0]).not.toContain('fast gate540')
  for (const pass of flows.slice(1)) {
    expect(pass).toContain('fast gate540')
    expect(pass.indexOf('fast gate540')).toBeLessThan(pass.indexOf('fast lumaTo540'))
  }
  expect(mapped.length).toBe(submissions.length)
  const flow = 1020 * 16
  const gate = 60 * 34 * 8 + 510 * 8
  expect(mapped.slice(0, 8)).toEqual([flow + 32, ...Array(7).fill(flow + gate)])
})

it('retries from zero and then normalizes without reading the preceding gate twice', async () => {
  const { r, submissions, thresholds, mapped } = await run(5, { retry: true })
  expect(mapped.slice(2, 4)).toEqual([1020 * 16, 1020 * 16])
  expect(submissions.filter(s => s.includes('fast pyrlkFB'))).toHaveLength(6)
  expect(submissions.filter(s => s.includes('fast harrisBuckets'))).toHaveLength(5)
  expect(submissions[2]).not.toContain('fast harrisBuckets')
  expect(submissions[3]).toContain('fast harrisBuckets')
  expect(r.stats.fadeFallbacks).toBe(1)
  expect(r.diag?.maxChangedShare).toBe(0.04)
  expect(thresholds).toEqual([1.5 / 255, 5 * 2.5 / 1024, 6 * 2.5 / 1024, 7 * 2.5 / 1024].map(Math.fround))
})

it('seeds a fast pan in the correct direction without treating the cut shift as a fit', async () => {
  const shifts = new Map<number, [number, number]>([[1, [21, -1]], [3, [-6, -10]], [4, [0, 0]]])
  const { seeds, r } = await run(5, { shifts, grid: { rate: 60, offset: 1, motion: 'pan' } })
  expect(seeds).toEqual([[-4, 84], [0, 0], [-40, -24], [0, 0]])
  expect(r.track?.matrices?.at(-7)).toBe(16)
})

it('avoids contrast work for a well-supported pan close to the independent phase reading', async () => {
  const contrast = { primary: 120, retry: 80 }
  const shifts = new Map<number, [number, number]>([1, 2, 3, 4].map(n => [n, [0, 6]]))
  const { r, submissions } = await run(5, { contrast, shifts })
  expect(submissions.flat()).not.toContain('fast contrastNorm')
  expect(r.track!.matrices!.at(-7)).toBeCloseTo(192)
  for (const peak of [[0, 0], [0, -6], [0, 8]] as const) {
    const other = new Map<number, [number, number]>([1, 2, 3, 4].map(n => [n, [...peak]]))
    const trial = await run(5, { contrast, shifts: other })
    expect(trial.r.stats.fadeFallbacks).toBe(4)
  }
  const dim = await run(5, { shifts, contrast: { primary: 90, retry: 70, total: 110 } })
  expect(dim.r.stats.fadeFallbacks).toBe(4)
})

it('counts agreeing corners before replacing a plausible phase match with a contrast fit', async () => {
  const shifts = new Map<number, [number, number]>([1, 2, 3, 4].map(n => [n, [0, 6]]))
  for (const retry of [80, 100]) {
    const { r, submissions } = await run(5, { shifts, contrast: { primary: 100, retry } })
    expect(submissions.filter(s => s.includes('fast contrastNorm'))).toHaveLength(4)
    expect(r.stats.fadeFallbacks).toBe(retry < 100 ? 0 : 4)
    expect(r.track!.matrices!.at(-7)).toBeCloseTo(retry < 100 ? 192 : 160)
  }
})

it('compares agreeing corners before replacing a confirmed pan on the zero-offset retry', async () => {
  const shifts = new Map<number, [number, number]>([1, 2, 3, 4].map(n => [n, [0, 6]]))
  for (const zeroSupport of [40, 54, 60]) {
    const { r, submissions } = await run(5, { shifts, zeroSupport })
    expect(submissions.filter(s => s.includes('fast pyrlkFB'))).toHaveLength(8)
    expect(submissions.flat()).not.toContain('fast contrastNorm')
    expect(r.track?.matrices?.at(-7)).toBe(zeroSupport < 54 ? 192 : 32)
  }
  const away = new Map<number, [number, number]>([1, 2, 3, 4].map(n => [n, [0, -6]]))
  expect((await run(5, { shifts: away, zeroSupport: 40 })).r.track?.matrices?.at(-7)).toBe(32)
})

it.for([60, 120] as const)('applies dense local warnings to the displayed interval at %i fps', async rate => {
  const { r } = await run(13, { steps: Array(12).fill(80), sliding: 7, grid: { rate, offset: 0, motion: 'pan' } })
  expect(r.stats.heldPairs).toBe(7)
  expect(r.shot).toBeDefined()
  const checked = r.shot!
  const auto = selectShot(checked, 0, 'auto')!
  expect(displayChoice(auto, checked, 0, 'auto', stepAt(rate)).reason).toContain('held')
  const clear = { ...auto, first: rate === 60 ? 20 : 40, outputs: rate === 60 ? 10 : 20,
    moved: { ...auto.moved!, held: [] } }
  expect(displayChoice(clear, checked, 0, 'auto', stepAt(rate)).shot).toEqual(clear)
  for (const mode of ['keep', { blob: 'keep', fallback: false }] as const) {
    const selected = selectShot(checked, 0, mode)!
    expect(selected).toBeDefined()
    for (const fps of [rate, 60, 30] as const) {
      expect(displayChoice(selected, checked, 0, mode, stepAt(fps)).shot?.moved?.held).toEqual([])
    }
  }
  expect(selectShot(checked, 0, 'strict')).toBeUndefined()
  expect(selectShot(checked, 0, { blob: 'shot' })).toBeUndefined()
})

it('tries zero after a poor phase match but keeps the cut estimate for contrast recovery', async () => {
  const { seeds } = await run(5, { shifts: new Map([[2, [-7, -9]]]), retry: true })
  expect(seeds).toEqual([[0, 0], [-36, -28], [0, 0], [-36, -28], [7, 0], [7, 0]])
})

it('keeps a precise preceding fit when the new peak lies within two cut cells', async () => {
  const grid = { motion: 'jump', rate: 60, offset: 0 } as const
  const close = await run(6, { grid, shifts: new Map([[5, [0, 21]]]) })
  const far = await run(6, { grid, shifts: new Map([[5, [0, 22]]]) })
  expect(close.seeds[4]).toEqual([80, 0])
  expect(far.seeds[4]).toEqual([88, 0])
})

it('reuses a normalized drawing only on consecutive contrast searches', async () => {
  const { r, submissions } = await run(5, { retry: 'contrast' })
  const counts = submissions.map(s => s.filter(p => p === 'fast contrastNorm').length)
  expect(counts.filter(Boolean)).toEqual([2, 1, 2])
  expect(r.stats.fadeFallbacks).toBe(3)
  expect(r.pairs).toBe(4)
})

it('stops after the last requested flow without submitting its unused gate', async () => {
  const { r, submissions, mapped } = await run(5, { stop: 2 })
  expect(r.why).toBe('already playing')
  expect(r.independentShare).toBeUndefined()
  expect(submissions.filter(s => s.includes('fast gate540'))).toHaveLength(1)
  expect(mapped).toHaveLength(2)
})

it('unmaps the shared result even after an unexpected read failure', async () => {
  await expect(run(5, { fail: 2 })).rejects.toThrow('Read failed')
})

it('keeps a weak redraw on its original drawing while recovering the surrounding pan', async () => {
  const { r, gates, submissions } = await run(13, { retry: 'redraw' })
  expect(r.verdict).toBe('moved')
  expect(r.pairs).toBe(12)
  expect(r.track?.matrices?.at(-7)).toBe(5)
  expect(r.shot?.moved?.held?.map(h => h.k)).toEqual([8, 9])
  expect(r.shot?.moved?.held?.every(h => h.required)).toBe(true)
  expect(gates).toBe(16)
  expect(submissions.filter(s => s.includes('fast pyrlkFB'))).toHaveLength(13)
})

it('removes a rejected zoom from both the track and its similarity count', async () => {
  const before = await run(13, { retry: 'zoom' })
  expect(before.r.why).toBe('no moving track was found')
  expect(before.r.stats.simPairs).toBe(1)
  const { r } = await run(13, { retry: 'zoom', shifts: new Map([[4, [0, 0]]]) })
  expect(r.verdict).toBe('moved')
  expect(r.shot?.moved?.held?.filter(h => h.required).map(h => h.k)).toEqual([8, 9])
  expect(r.stats.simPairs).toBe(0)
  expect(r.track?.model).toBe('translation')
  expect(r.diag?.simFrac).toBe(0)
})

it('stops a redraw check after rebuilding its preceding mask and releases a failed read', async () => {
  const { r, gates } = await run(13, { stopAfterGates: 13, retry: 'redraw' })
  expect(r.pairs).toBe(12)
  expect(r.why).toBe('already playing')
  expect(r.shot).toBeUndefined()
  expect(gates).toBe(13)
  await expect(run(13, { fail: 16, retry: 'redraw' })).rejects.toThrow('Read failed')
})

it.for([258 * 4, 64])('unmaps a failed %i-byte quality read on the redraw retry', async size => {
  const { mapped } = await run(13, { retry: 'redraw' })
  expect(mapped.slice(-2)).toEqual([258 * 4, 64])
  const last = mapped.lastIndexOf(size)
  await expect(run(13, { fail: last + 1, retry: 'redraw' })).rejects.toThrow('Read failed')
})

const measured = async (motion: Grid['motion'], offset: number, rate: Grid['rate']) => {
  const { r } = await run(motion === 'cut' ? 15 : 13, { retry: motion === 'redraw' && 'redraw', grid: { motion, offset, rate } })
  expect(r.verdict).toBe(motion === 'opposed' ? 'repeat' : 'moved')
  return { ...r.shot!, independentShare: r.independentShare, autoRefusal: r.autoRefusal }
}

it.for(['pan', 'redraw', 'jump'] as const)('matches a direct 60 check on the even movie poses of a fast %s', async motion => {
  for (const offset of [1, 3]) {
    const fine = await measured(motion, offset, 120), direct = await measured(motion, offset, 60)
    expect(fine.first % 2).toBe(1)
    expect(fine.moved!.held).toHaveLength(motion === 'pan' ? 0 : 4)
    expect(fine.moved!.held!.filter(h => h.required)).toHaveLength(motion === 'redraw' ? 4 : 0)
    expect(!!selectShot(fine, offset, 'strict')).toBe(motion === 'pan')
    for (const mode of ['auto', 'keep'] as const) {
      const plan = selectShot(fine, offset, mode)!
      for (const [requested, rate] of [[120, 60], [40, 30]] as const) {
        expect(displayChoice(plan, fine, offset, mode, stepAt(requested)).shot?.step).toEqual(stepAt(requested))
        const step = stepAt(rate)
        const shown = displayChoice(plan, fine, offset, mode, step).shot!
        const native = displayChoice(selectShot(direct, offset, mode)!, direct, offset, mode, step).shot!
        const hold = motion === 'redraw' || motion === 'jump' && mode === 'auto'
        expect(shown?.step).toEqual(step)
        expect([shown.first, shown.outputs]).toEqual([native.first, native.outputs])
        expect(shown.moved!.held).toHaveLength(hold ? rate === 60 ? 2 : 1 : 0)
        expect(shown.moved!.held).toEqual(native.moved!.held!.map(({ k, t, why }) => ({ k, t, why })))
      }
    }
  }
})

it.for([60, 120] as const)('honors each direct warning in Custom on a %i check and its subsets', async rate => {
  const rates = rate === 120 ? [120, 60, 40, 30] as const : [60, 30] as const
  const held = rate === 120 ? [4, 2, 2, 1] : [2, 1], clear = rates.map(() => 0)
  const counts = (entry: Awaited<ReturnType<typeof measured>>, mode: CadenceMode) => {
    const plan = selectShot(entry, 1, mode)
    return plan && rates.map(fps => displayChoice(plan, entry, 1, mode, stepAt(fps)).shot?.moved?.held?.length)
  }
  const relax = { edge: 'keep', blob: 'keep', stuck: 'keep', torn: 'keep', carried: 'keep', dragged: 'keep' } as const
  for (const motion of ['jump', 'secondary', 'cut', 'redraw', 'drag', 'stationary', 'blob', 'mixed'] as const) {
    const entry = await measured(motion, 1, rate)
    for (const mode of ['auto', {}, { independentPercent: 3 }, { heldPercent: 0, fallback: false }] as const) {
      expect(counts(entry, mode)).toEqual(held)
    }
    expect(counts(entry, { heldPercent: 0 })).toBeUndefined()
    expect(counts(entry, 'strict')).toBeUndefined()
    expect(counts(entry, 'keep')).toEqual(motion === 'cut' || motion === 'redraw' ? held : clear)
    if (motion === 'jump' || motion === 'secondary' || motion === 'cut' || motion === 'redraw') {
      expect(counts(entry, relax)).toEqual(held)
      continue
    }
    expect(counts(entry, relax)).toEqual(clear)
    const checks = motion === 'mixed' ? ['dragged', 'carried', 'blob'] as const
      : [motion === 'drag' ? 'dragged' : motion === 'stationary' ? 'carried' : 'blob'] as const
    for (const check of checks) {
      expect(counts(entry, { ...relax, [check]: 'skip' })).toEqual(held)
      expect(counts(entry, { ...relax, [check]: 'shot' })).toBeUndefined()
    }
    if (motion === 'blob') {
      expect(counts(entry, { frameErrorPercent: 1 })).toEqual(clear)
      expect(counts(entry, { frameErrorPercent: 0.99 })).toEqual(held)
    }
  }
})

it('refuses a fast fallback with opposed motion or a faulty pair outside the retained grid', async () => {
  const opposed = await measured('opposed', 1, 120)
  expect(opposed.autoRefusal).toBe('foreground moves against the camera')
  expect(selectShot(opposed, 1, 'auto')).toBeUndefined()
  const pan = await measured('pan', 1, 120)
  const plan = selectShot(pan, 1, 'keep')!
  pan.moved!.readings!.faults = [[0, 'bad pair', 'pair']]
  for (const rate of [60, 30] as const) {
    expect(displayChoice(selectShot(opposed, 1, 'keep')!, opposed, 1, 'auto', stepAt(rate)).reason).toBe(opposed.autoRefusal)
    expect(displayChoice(plan, pan, 1, 'keep', stepAt(rate)).reason).toBe('incomplete motion check')
  }
})

it.for([false, true, 'contrast', 'redraw'] as const)('offers display priority before every submission, including retries (%s)', async retry => {
  const visits: number[] = [], reads: number[] = []
  const { submissions, mapped } = await run(13, { retry, priority: (sent, reading) => {
    if (reading) reads.push(sent.length)
    else visits.push(sent.length)
    return undefined
  } })
  expect(visits).toEqual(submissions.map((_, k) => k))
  expect(reads).toHaveLength(mapped.length)
  expect(reads[0]).toBe(1)
  expect(reads.at(-1)).toBe(submissions.length)
})

it('releases the map when display interrupts a completed transfer before the CPU read', async () => {
  const wait = Promise.withResolvers<void>()
  let waiting = false
  const result = run(6, { fail: 1, priority: (_sent, reading) => {
    if (!reading) return
    waiting = true
    return wait.promise
  } }).catch((error: unknown) => error)
  await nextTurn()
  if (waiting) wait.reject(new Error('display stopped'))
  else wait.resolve()
  expect(await result).toMatchObject({ message: 'display stopped' })
})

it.for(['resume', 'expired'])('waits for display after a flow, then checks the deadline (%s)', async action => {
  const display = Promise.withResolvers<void>()
  let sent: string[][] | undefined
  let expired = false
  const pass = run(8, { live: () => !expired, priority: (submissions, reading) => {
    if (reading || submissions.length !== 1) return
    sent = submissions
    return display.promise
  } })
  try {
    await nextTurn()
    expect(sent).toHaveLength(1)
    expired = action === 'expired'
  } finally { display.resolve() }
  const { submissions, r } = await pass
  if (expired) {
    expect(submissions).toHaveLength(1)
    expect(r.why).toBe('already playing')
  } else {
    expect(submissions.length).toBeGreaterThan(1)
    expect(r.pairs).toBe(7)
  }
})

it.for(['zoom', 'turn'] as const)('keeps the same fixed point in the gate and full-size %s', async motion => {
  const { r, inverses } = await run(8, { grid: { motion, offset: 0, rate: 60 } })
  expect(r.stats.simPairs).toBe(7)
  expect(inverses).toHaveLength(7)
  // The texture centre is half a pixel above the integer centre of the source grid.
  for (const m of inverses) {
    expect(m[0]! * 480 + m[1]! * 270 + m[2]!).toBeCloseTo(480, 4)
    expect(m[4]! * 480 + m[5]! * 270 + m[6]!).toBeCloseTo(270, 4)
  }
  const m = r.track!.matrices!
  for (let i = 9; i < 8 * 9; i += 9) {
    expect(m[i]! * 959.5 + m[i + 1]! * 539.5 + m[i + 2]!).toBeCloseTo(959.5, 7)
    expect(m[i + 3]! * 959.5 + m[i + 4]! * 539.5 + m[i + 5]!).toBeCloseTo(539.5, 7)
  }
})

it.for([false, true])('keeps the checked attempt when only the area limit refused it (small source %s)', async small => {
  const grid = { rate: 60, motion: 'pan', offset: 1 } as const
  const area = small ? 3 : 18
  const { r, submissions } = await run(13, { grid, area, small })
  expect(r.verdict).toBe('repeat')
  expect(r.autoRefusal).toBe('layers are switched off: motion outside the camera track')
  expect(r.independentShare).toBeCloseTo(small ? 0.005 : 0.03, 9)
  expect(submissions.flat()).toContain('fast periodic1080')
  const entry = { ...r.shot!, autoRefusal: r.autoRefusal, independentShare: r.independentShare }
  expect(selectShot(entry, 1, 'auto')).toBeUndefined()
  expect(selectShot(entry, 1, 'keep')).toBeDefined()
  const mode = { independentPercent: small ? 0.5 : 3, shotErrorPercent: 100 }
  expect(selectShot(entry, 1, mode)).toBeDefined()
  expect(selectShot(entry, 1, { ...mode, independentPercent: mode.independentPercent - 0.01 })).toBeUndefined()
})
