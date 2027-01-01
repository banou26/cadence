import type { Gpu } from '../../src/device.ts'
import { afterEach, expect, it, vi } from 'vite-plus/test'
import { pipeline } from '../../src/device.ts'
import { fastOn, fastPipes } from '../../src/fast/index.ts'

vi.mock('../../src/device.ts', () => ({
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
const run = async (count: number, stop = Infinity, fail = Infinity, retry: boolean | 'contrast' = false, overlap?: Overlap) => {
  vi.stubGlobal('GPUBufferUsage', { UNIFORM: 1, COPY_DST: 2, COPY_SRC: 4, STORAGE: 8, MAP_READ: 16 })
  vi.stubGlobal('GPUTextureUsage', { TEXTURE_BINDING: 1, STORAGE_BINDING: 2 })
  vi.stubGlobal('GPUMapMode', { READ: 1 })
  type Copy = { size: number, bytes: ArrayBuffer, mapped: boolean }
  const submissions: string[][] = []
  const mapped: number[] = []
  const buffers: Copy[] = []
  const thresholds: number[] = []
  let flows = 0
  let second = false
  let gates = 0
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
        if (data instanceof ArrayBuffer && data.byteLength === 48) thresholds.push(new Float32Array(data)[7]!)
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
            // There are two equal buffers. Shift all verified points right.
            const flow = labels.includes('corners copied')
            if (flow && retry && (retry === 'contrast' ? [1, 3, 6] : [2, 3]).includes(++flows)) return
            for (let n = 0; n < 1020; n++) {
              const dx = second && overlap === 'diverged' ? 8 : retry === true ? 7 : 2
              word[n * 4] = flow ? dx : 35 + n % 28 * 30
              word[n * 4 + 1] = flow ? 0 : 35 + Math.floor(n / 28) * 12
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
          }
        },
        finish: () => labels,
      }
    },
  }
  const fast = await fastOn({ device } as unknown as Gpu)
  let calls = 0
  const luma = Array.from({ length: overlap ? 84 : count }, () => ({} as GPUBuffer))
  const pass = (samples: GPUBuffer[], a: number, core: [number, number]) =>
    fast.analyze(samples, { frames: [a, a + samples.length - 1], first: a * 2.5,
      outputs: Math.ceil(samples.length * 2.5), step: [2, 5] }, 0, () => ++calls <= stop, false, core)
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
    return { r, submissions, mapped, gates, thresholds }
  } finally {
    expect(buffers.every(b => !b.mapped)).toBe(true)
    fast.destroy()
  }
}

it.for(['same', 'tail', 'changed', 'shifted', 'diverged'] as const)('only reuses a verified overlap (%s)', async kind => {
  const count = kind === 'tail' ? 24 : 60
  const { r, submissions } = await run(count, Infinity, Infinity, false, kind)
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
  const { r, submissions, thresholds } = await run(5, Infinity, Infinity, true)
  expect(submissions.filter(s => s.includes('fast pyrlkFB'))).toHaveLength(6)
  expect(submissions.filter(s => s.includes('fast harrisBuckets'))).toHaveLength(5)
  expect(submissions[2]).not.toContain('fast harrisBuckets')
  expect(submissions[3]).toContain('fast harrisBuckets')
  expect(r.stats.fadeFallbacks).toBe(1)
  expect(r.diag?.maxChangedShare).toBe(0.04)
  expect(thresholds).toEqual([1.5 / 255, 5 * 2.5 / 1024, 6 * 2.5 / 1024, 7 * 2.5 / 1024].map(Math.fround))
})

it('reuses a normalized drawing only on consecutive contrast searches', async () => {
  const { r, submissions } = await run(5, Infinity, Infinity, 'contrast')
  const counts = submissions.map(s => s.filter(p => p === 'fast contrastNorm').length)
  expect(counts.filter(Boolean)).toEqual([2, 1, 2])
  expect(r.stats.fadeFallbacks).toBe(3)
  expect(r.pairs).toBe(4)
})

it('stops after the last requested flow without submitting its unused gate', async () => {
  const { r, submissions, mapped } = await run(5, 2)
  expect(r.why).toBe('already playing')
  expect(submissions.filter(s => s.includes('fast gate540'))).toHaveLength(1)
  expect(mapped).toHaveLength(2)
})

it('unmaps the shared result even after an unexpected read failure', async () => {
  await expect(run(4, Infinity, 2)).rejects.toThrow('Read failed')
})
