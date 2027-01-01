import type { Gpu } from '../../src/device.ts'
import { afterEach, expect, it, vi } from 'vite-plus/test'
import { fastOn } from '../../src/fast/index.ts'

vi.mock('../../src/device.ts', () => ({
  pipeline: async (_: unknown, label: string) => label,
  storage: (_: unknown, size: number) => ({ size, destroy() {} }),
  uniform: () => ({ destroy() {} }),
  bind: () => ({}),
}))

afterEach(() => vi.unstubAllGlobals())

// A command trace can check both dependencies without requiring an adapter.
// Distinct gate readings exercise offsets at the first join and final flush.
const run = async (count: number, stop = Infinity, fail = Infinity, retry = false) => {
  vi.stubGlobal('GPUBufferUsage', { UNIFORM: 1, COPY_DST: 2, COPY_SRC: 4, STORAGE: 8, MAP_READ: 16 })
  vi.stubGlobal('GPUTextureUsage', { TEXTURE_BINDING: 1, STORAGE_BINDING: 2 })
  vi.stubGlobal('GPUMapMode', { READ: 1 })
  type Copy = { size: number, bytes: ArrayBuffer, mapped: boolean }
  const submissions: string[][] = []
  const mapped: number[] = []
  const buffers: Copy[] = []
  const thresholds: number[] = []
  let flows = 0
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
            if (flow && retry && [2, 3].includes(++flows)) return
            for (let n = 0; n < 1020; n++) {
              word[n * 4] = flow ? (retry ? 7 : 2) : 35 + n % 28 * 30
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
            block[3] = ++gates
            block[4] = 100
          }
        },
        finish: () => labels,
      }
    },
  }
  const fast = await fastOn({ device } as unknown as Gpu)
  let calls = 0
  const luma = Array.from({ length: count }, () => ({} as GPUBuffer))
  try {
    const r = await fast.analyze(luma, { frames: [0, count - 1], first: 0, outputs: Math.ceil(count * 2.5), step: [2, 5] }, 0, () => ++calls <= stop)
    return { r, submissions, mapped, gates, thresholds }
  } finally {
    expect(buffers.every(b => !b.mapped)).toBe(true)
    fast.destroy()
  }
}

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
  expect(r.stats.fadeFallbacks).toBe(1)
  expect(r.diag?.maxChangedShare).toBe(0.04)
  expect(thresholds).toEqual([1.5 / 255, 5 * 2.5 / 1024, 6 * 2.5 / 1024, 7 * 2.5 / 1024].map(Math.fround))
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
