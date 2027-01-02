import type { CadenceMode } from '../../src/stream/messages.ts'
import type { Gpu } from '../../src/device.ts'
import { setImmediate as nextTurn } from 'node:timers/promises'
import { afterEach, expect, it, vi } from 'vite-plus/test'
import { pipeline } from '../../src/device.ts'
import { fastOn, fastPipes } from '../../src/fast/index.ts'
import { outputsIn } from '../../src/record/index.ts'
import { stepAt } from '../../src/record/timeline.ts'
import { displayChoice, selectShot } from '../../src/stream/selection.ts'

vi.mock('../../src/device.ts', async original => ({
  ...await original<typeof import('../../src/device.ts')>(),
  pipeline: vi.fn(async (_: unknown, label: string) => label),
  storage: (_: unknown, size: number) => ({ size, destroy() {} }),
  uniform: () => ({ destroy() {} }),
  bind: () => ({}),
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
  rate: 60 | 120, offset: number,
  motion: 'pan' | 'redraw' | 'jump' | 'opposed' | 'zoom' | 'turn' | 'cut' | 'secondary' | 'stationary' | 'drag' | 'blob' | 'mixed',
}
type Trial = {
  stop?: number
  stopAfterGates?: number
  fail?: number
  retry?: boolean | 'contrast' | 'redraw'
  overlap?: Overlap
  grid?: Grid
  area?: number
  small?: boolean
  priority?: (sent: string[][], reading: boolean) => Promise<void> | undefined
  live?: () => boolean
}
const run = async (count: number, {
  stop = Infinity, stopAfterGates = Infinity, fail = Infinity, retry = false, overlap, grid, area, small = false, priority, live = () => true,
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
  let flows = 0
  let second = false
  let gates = 0
  let pair = -1
  const device = {
    createTexture: () => ({ createView() { return {} }, destroy() {} }),
    createSampler: () => ({}),
    createBuffer: ({ size }: { size: number }) => {
      const b = {
        size, bytes: new ArrayBuffer(size), mapped: false, destroy() {},
        async mapAsync() {
          if (b.mapped) throw new Error('Mapped twice')
          b.mapped = true
          mapped.push(size)
        },
        getMappedRange() {
          if (!b.mapped || mapped.length === fail) throw new Error('Read failed')
          return b.bytes
        },
        unmap() {
          b.mapped = false
          b.bytes = b.bytes.transfer()
        },
      }
      buffers.push(b)
      return b
    },
    queue: {
      writeBuffer(_dest: Copy, _start: number, data: ArrayBufferView | ArrayBuffer) {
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
      return {
        beginComputePass: () => ({
          setPipeline(label: string) { labels.push(label) },
          setBindGroup() {}, dispatchWorkgroups() {}, end() {},
        }),
        clearBuffer() {},
        copyBufferToBuffer(source: Copy, _start: number, dest: Copy, at: number, size: number) {
          if (dest.mapped || at + size > dest.size || at % 4 || size > source.size) throw new Error('Invalid transfer')
          const word = new Float32Array(dest.bytes, at, size / 4)
          word.fill(0)
          if (size === 1020 * 16 && labels.includes('fast pyrlkFB')) {
            // There are two equal buffers, one for the points and one for their displacements.
            const flow = labels.includes('corners copied')
            if (flow && retry && retry !== 'redraw' && (retry === 'contrast' ? [1, 3, 6] : [2, 3]).includes(++flows)) return
            if (!flow && !labels.includes('fast contrastNorm')) pair++
            const flag = pair === 3 ? grid?.motion : undefined
            if (flow && flag === 'cut') return
            const scattered = retry === 'redraw' && pair === 3
            for (let n = 0; n < (scattered ? 22 : 1020); n++) {
              // One disputed jump in a run of holds, then a real pan of one pixel per frame.
              const dx = retry === 'redraw' ? scattered ? 7 * (n + 1) : pair >= 7 ? 0.5 : 0
                : flag === 'jump' ? 80
                : flag === 'secondary' && n % 16 === 0 ? 1
                : flag === 'drag' && n % 5 < 2 ? 0
                : flag === 'blob' && n % 20 < 9 ? 5
                : flag === 'mixed' && n % 20 < 9 ? 0
                : grid?.motion === 'opposed' ? n % 16 ? 6 : -1
                : second && overlap === 'diverged' ? 8 : retry === true ? 7 : 2
              const x = 35 + n % 28 * 30, y = 35 + Math.floor(n / 28) * 12
              const zoom = grid?.motion === 'zoom', turn = grid?.motion === 'turn'
              word[n * 4] = !flow ? x : zoom ? (x - 479.5) / 128 : turn ? (269.5 - y) / 128 : dx
              word[n * 4 + 1] = !flow ? y : zoom ? (y - 269.5) / 128 : turn ? (x - 479.5) / 128 : 0
              word[n * 4 + 3] = 1
            }
            if (!flow) labels.push('corners copied')
          } else if (size === 510 * 32 && labels.includes('fast gate540')) {
            word[4] = 4 + gates
            word[5] = 1024
          }
          if (size === 60 * 34 * 32) {
            const block = new Uint32Array(dest.bytes, at, size / 4)
            gates++
            block[3] = overlap ? 9 : gates
            block[4] = 100
            if (area && gates >= 9) block.set([0, area, area, 150, 200])
            if (gates === 4 && grid) {
              const { motion } = grid
              if (motion === 'cut') block[3] = 40
              if (motion === 'secondary' || motion === 'drag') block.set([0, 125, motion === 'secondary' ? 4 : 0, 100, 200])
              if (motion === 'blob' || motion === 'mixed') {
                // 200 unsupported pixels among 20000, with a large patch and weak support for the camera.
                block.set([0, 200, 200, 100])
                for (let i = 0; i < 100; i++) block[i * 8 + 4] = 200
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
          } else if ((grid || retry === 'redraw') && size === 32 && labels.includes('fast still1080')) {
            new Uint32Array(dest.bytes, at, 8)[0] = 2000
          }
        },
        finish: () => labels,
      }
    },
  }
  const fast = await fastOn({ device } as unknown as Gpu, () => priority?.(submissions, buffers.some(b => b.mapped)))
  const luma = Array.from({ length: overlap ? 84 : count }, () => ({} as GPUBuffer))
  const pass = (samples: GPUBuffer[], a: number, core: [number, number]) => {
    const b = a + samples.length - 1, offset = grid?.offset ?? 0, step = stepAt(grid?.rate ?? 60)
    const span = outputsIn(a + offset, b + offset, Infinity, step)
    return fast.analyze(samples, { frames: [a, b], ...span, step }, offset, () => live() && submissions.length < stop && gates < stopAfterGates, small, core)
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
    return { r, submissions, mapped, gates, thresholds, inverses }
  } finally {
    expect(buffers.every(b => !b.mapped)).toBe(true)
    fast.destroy()
  }
}

it.for(['same', 'tail', 'changed', 'shifted', 'diverged'] as const)('only reuses a verified overlap (%s)', async kind => {
  const count = kind === 'tail' ? 24 : 60
  const { r, submissions } = await run(count, { overlap: kind })
  const saved = kind === 'same' ? 20 : kind === 'tail' ? 19 : 0
  expect(submissions.filter(s => s.includes('fast pyrlkFB'))).toHaveLength(count - 1 - saved)
  expect(r.pairs).toBe(count - 1)
  expect(r.diag?.maxChangedShare).toBe(0.09)
  expect(r.track?.matrices?.at(-7)).toBe((count - 1) * (kind === 'diverged' ? 16 : 4))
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
})

it('retries from zero and then normalizes without reading the preceding gate twice', async () => {
  const { r, submissions, thresholds } = await run(5, { retry: true })
  expect(submissions.filter(s => s.includes('fast pyrlkFB'))).toHaveLength(6)
  expect(submissions.filter(s => s.includes('fast harrisBuckets'))).toHaveLength(5)
  expect(submissions[2]).not.toContain('fast harrisBuckets')
  expect(submissions[3]).toContain('fast harrisBuckets')
  expect(r.stats.fadeFallbacks).toBe(1)
  expect(r.diag?.maxChangedShare).toBe(0.04)
  expect(thresholds).toEqual([1.5 / 255, 5 * 2.5 / 1024, 6 * 2.5 / 1024, 7 * 2.5 / 1024].map(Math.fround))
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
  expect(submissions.filter(s => s.includes('fast gate540'))).toHaveLength(1)
  expect(mapped).toHaveLength(2)
})

it('unmaps the shared result even after an unexpected read failure', async () => {
  await expect(run(4, { fail: 2 })).rejects.toThrow('Read failed')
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
