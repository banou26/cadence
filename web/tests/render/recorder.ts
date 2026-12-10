import type { Gpu } from '../../src/device.ts'
import type { Weighted } from '../../src/submit.ts'

// A made-up card for the engine's unit tests: every call the engine makes on the device, its queue and its encoders, one
// line each in order, objects by the number of their creation, the bytes written by a hash. It keeps what was made and
// what was destroyed, by number, and fails nothing: the card's own checks are the browser's (tests/render.gpu.test.ts).

const fnv = (bytes: Uint8Array) => {
  let h = 0x811c9dc5
  for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i]!, 0x01000193) >>> 0
  return h.toString(16).padStart(8, '0')
}

/** The bytes a writeBuffer gives, as WebGPU reads its arguments: elements of a typed array, bytes of an ArrayBuffer. */
const bytesOf = (data: BufferSource, offset = 0, size?: number) => {
  if (ArrayBuffer.isView(data)) {
    const per = 'BYTES_PER_ELEMENT' in data ? (data as unknown as { BYTES_PER_ELEMENT: number }).BYTES_PER_ELEMENT : 1
    const count = size ?? data.byteLength / per - offset
    return new Uint8Array(data.buffer, data.byteOffset + offset * per, count * per)
  }
  return new Uint8Array(data, offset, size ?? data.byteLength - offset)
}

type Made = { id: number, kind: 'buffer' | 'texture', bytes: number, destroyed: boolean }

export const recorder = () => {
  const calls: string[] = []
  const made: Made[] = []
  let ids = 0
  const idOf = (x: unknown) => (x as { id?: number } | undefined)?.id ?? '-'
  const resource = (r: unknown): string => {
    const b = (r as { buffer?: unknown }).buffer
    return b ? `buffer #${idOf(b)}` : `#${idOf(r)}`
  }
  const object = (line: string, extra: object = {}) => {
    const id = ++ids
    calls.push(`${line.replace('#', `#${id}`)}`)
    return { id, ...extra }
  }

  const pass = () => ({
    setPipeline: (p: unknown) => void calls.push(`  setPipeline #${idOf(p)}`),
    setBindGroup: (i: number, b: unknown) => void calls.push(`  setBindGroup ${i} #${idOf(b)}`),
    dispatchWorkgroups: (...g: number[]) => void calls.push(`  dispatchWorkgroups ${g.join(' ')}`),
    end: () => void calls.push('  end'),
  })

  const device = {
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => object(`createBindGroupLayout # ${JSON.stringify(d.entries)}`),
    createShaderModule: (d: GPUShaderModuleDescriptor) => {
      const m = object(`createShaderModule # ${d.label} ${fnv(new TextEncoder().encode(d.code))}`)
      return { ...m, getCompilationInfo: async () => { calls.push(`getCompilationInfo #${m.id}`); return { messages: [] } } }
    },
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => object(`createPipelineLayout # ${[...d.bindGroupLayouts].map((l) => `#${idOf(l)}`).join(' ')}`),
    createComputePipelineAsync: async (d: GPUComputePipelineDescriptor) =>
      object(`createComputePipelineAsync # ${d.label} layout #${idOf(d.layout)} module #${idOf(d.compute.module)} ${d.compute.entryPoint} ${JSON.stringify(d.compute.constants)}`),
    createTexture: (d: GPUTextureDescriptor) => {
      const size = d.size as number[]
      const per = d.format === 'rgba16uint' ? 8 : 4
      const t = object(`createTexture # ${size.join('x')} ${d.format} ${d.usage}`)
      const m: Made = { id: t.id, kind: 'texture', bytes: size[0]! * size[1]! * size[2]! * per, destroyed: false }
      made.push(m)
      return {
        ...t,
        createView: (v: GPUTextureViewDescriptor) => object(`createView # of #${t.id} ${JSON.stringify(v)}`),
        destroy: () => { calls.push(`destroy #${t.id}`); m.destroyed = true },
      }
    },
    createBuffer: (d: GPUBufferDescriptor) => {
      const b = object(`createBuffer # ${d.size} ${d.usage}`)
      const m: Made = { id: b.id, kind: 'buffer', bytes: d.size, destroyed: false }
      made.push(m)
      return { ...b, size: d.size, usage: d.usage, destroy: () => { calls.push(`destroy #${b.id}`); m.destroyed = true } }
    },
    createBindGroup: (d: GPUBindGroupDescriptor) =>
      object(`createBindGroup # layout #${idOf(d.layout)} ${[...d.entries].map((e) => `${e.binding}:${resource(e.resource)}`).join(' ')}`),
    createCommandEncoder: () => {
      const e = object('createCommandEncoder #')
      return {
        ...e,
        beginComputePass: () => { calls.push(`beginComputePass of #${e.id}`); return pass() },
        copyBufferToTexture: (s: GPUTexelCopyBufferInfo, d: GPUTexelCopyTextureInfo, size: number[]) =>
          void calls.push(`copyBufferToTexture #${idOf(s.buffer)} ${s.offset ?? 0} ${s.bytesPerRow} ${s.rowsPerImage} to #${idOf(d.texture)} ${JSON.stringify(d.origin)} ${size.join('x')}`),
        finish: () => object(`finish # of #${e.id}`),
      }
    },
    queue: {
      writeBuffer: (b: unknown, at: number, data: BufferSource, offset?: number, size?: number) => {
        const bytes = bytesOf(data, offset, size)
        calls.push(`writeBuffer #${idOf(b)} ${at} ${bytes.length} ${fnv(bytes)}`)
      },
      writeTexture: (d: GPUTexelCopyTextureInfo, data: BufferSource, layout: GPUTexelCopyBufferLayout, size: number[]) => {
        const bytes = bytesOf(data)
        calls.push(`writeTexture #${idOf(d.texture)} ${JSON.stringify(d.origin)} ${bytes.length} ${fnv(bytes)} ${layout.bytesPerRow} ${layout.rowsPerImage} ${size.join('x')}`)
      },
      submit: (c: unknown[]) => void calls.push(`submit ${c.map((x) => `#${idOf(x)}`).join(' ')}`),
    },
  }
  const g = { device, uncaptured: [] as string[] } as unknown as Gpu
  return { g, device, calls, made }
}

/** Jobs as src/submit.ts runs them: encoded into one compute pass of one submit, at once. */
export const encode = (g: Gpu, ...jobs: Weighted[]) => {
  const encoder = g.device.createCommandEncoder()
  const pass = encoder.beginComputePass()
  for (const job of jobs) (typeof job === 'function' ? job : job[0])(pass)
  pass.end()
  g.device.queue.submit([encoder.finish()])
}
