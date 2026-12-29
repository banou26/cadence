import type { Gpu } from '../../src/device.ts'
import type { Weighted } from '../../src/submit.ts'

// A made-up card for the engine's unit tests: every call the engine makes on the device, its queue and its encoders, one
// line each in order, objects by the number of their creation, the bytes written by a hash. It keeps what was made and
// what was destroyed, by number, and fails nothing: the card's own checks are the browser's (tests/render.gpu.test.ts).
// `stale` names the submits that still used a destroyed buffer, which a real card refuses.
// (speed-ev) It also plays what the order's evidence needs (src/gate/evidence.ts): a submit runs its encoders' copies,
// timestamps and query resolves on a made-up clock (`rate`: ns a workgroup of a pipeline, by its label; `gap`: ns between
// two passes, outside their stamps), a buffer maps to its bytes, and `timestamps` says whether the adapter has them.
// `step`: every stamp cut down to a multiple of it, ns, as Chrome gives them without --enable-webgpu-developer-features
// (65,536 ns on both adapters here, src/pace.ts STEP); none, the exact ns.

export const fnv = (bytes: Uint8Array) => {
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

// Node has no WebGPU: the constants src/device.ts and the evidence read, and a GPUBuffer that `bind`'s instanceof knows
const g0 = globalThis as Record<string, unknown>
g0.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8, INDEX: 16, VERTEX: 32, UNIFORM: 64, STORAGE: 128, INDIRECT: 256, QUERY_RESOLVE: 512 }
g0.GPUMapMode ??= { READ: 1, WRITE: 2 }
g0.GPUBuffer ??= class { static [Symbol.hasInstance] (x: unknown) { return typeof (x as { mapAsync?: unknown } | undefined)?.mapAsync === 'function' } }

type Made = { id: number, kind: 'buffer' | 'texture', bytes: number, destroyed: boolean }
type Op = () => void

export const recorder = (o: { rate?: (label: string, groups: number) => number, gap?: number, timestamps?: boolean, step?: number } = {}) => {
  const calls: string[] = []
  const offsets = new Map<number, number>()
  const made: Made[] = []
  const stale: string[] = []
  let ids = 0
  // the made-up card's clock, ns
  let ns = 0
  const backing = new Map<number, Uint8Array>()
  const bytesFor = (b: { id: number, size: number }) => {
    if (!backing.has(b.id)) backing.set(b.id, new Uint8Array(b.size))
    return backing.get(b.id)!
  }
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

  // the buffers of each bind group
  const buffers = new Map<unknown, unknown[]>()
  const pass = (ops: Op[], uses: unknown[], writes?: GPUComputePassTimestampWrites) => {
    type Q = { values: BigUint64Array }
    const stamp = (i: number | undefined) => { if (writes && i !== undefined) ops.push(() => { (writes.querySet as unknown as Q).values[i] = BigInt(o.step ? Math.floor(ns / o.step) * o.step : Math.round(ns)) }) }
    ops.push(() => { ns += o.gap ?? 0 })
    stamp(writes?.beginningOfPassWriteIndex)
    let label = ''
    return {
      setPipeline: (p: unknown) => {
        calls.push(`  setPipeline #${idOf(p)}`)
        ops.push(() => { label = (p as { label?: string }).label ?? '' })
      },
      setBindGroup: (i: number, b: unknown, dynamic?: readonly number[]) => {
        if (dynamic?.length === 1) offsets.set(calls.length, dynamic[0]!)
        calls.push(`  setBindGroup ${i} #${idOf(b)}`)
        uses.push(...buffers.get(b) ?? [])
      },
      dispatchWorkgroups: (...g: number[]) => {
        calls.push(`  dispatchWorkgroups ${g.join(' ')}`)
        const groups = g.reduce((s, x) => s * x, 1)
        ops.push(() => { ns += groups * (o.rate?.(label, groups) ?? 0) })
      },
      end: () => {
        calls.push('  end')
        stamp(writes?.endOfPassWriteIndex)
      },
    }
  }

  const device = {
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => object(`createBindGroupLayout # ${JSON.stringify(d.entries)}`),
    createShaderModule: (d: GPUShaderModuleDescriptor) => {
      const m = object(`createShaderModule # ${d.label} ${fnv(new TextEncoder().encode(d.code))}`)
      return { ...m, getCompilationInfo: async () => { calls.push(`getCompilationInfo #${m.id}`); return { messages: [] } } }
    },
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => object(`createPipelineLayout # ${[...d.bindGroupLayouts].map((l) => `#${idOf(l)}`).join(' ')}`),
    createComputePipelineAsync: async (d: GPUComputePipelineDescriptor) => {
      const p = object(`createComputePipelineAsync # ${d.label} layout #${idOf(d.layout)} module #${idOf(d.compute.module)} ${d.compute.entryPoint} ${JSON.stringify(d.compute.constants)}`, { label: d.label })
      const layouts = new Map<number, unknown>()
      return { ...p, getBindGroupLayout: (i: number) => layouts.get(i) ?? layouts.set(i, object(`getBindGroupLayout # of #${p.id} ${i}`)).get(i) }
    },
    pushErrorScope: (filter: string) => void calls.push(`pushErrorScope ${filter}`),
    popErrorScope: async () => { calls.push('popErrorScope'); return null },
    createQuerySet: (d: GPUQuerySetDescriptor) => {
      const q = object(`createQuerySet # ${d.type} ${d.count}`)
      return { ...q, values: new BigUint64Array(d.count), destroy: () => void calls.push(`destroy #${q.id}`) }
    },
    createTexture: (d: GPUTextureDescriptor) => {
      const size = d.size as number[]
      const per = d.format === 'rgba16uint' || d.format === 'rg32uint' ? 8 : 4
      const t = object(`createTexture # ${size.join('x')} ${d.format} ${d.usage}`)
      const m: Made = { id: t.id, kind: 'texture', bytes: size[0]! * size[1]! * (size[2] ?? 1) * per, destroyed: false }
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
      const buffer = {
        ...b, size: d.size, usage: d.usage,
        destroy: () => { calls.push(`destroy #${b.id}`); m.destroyed = true },
        mapAsync: async (mode: number) => void calls.push(`mapAsync #${b.id} ${mode}`),
        getMappedRange: () => { calls.push(`getMappedRange #${b.id}`); return bytesFor(buffer).buffer },
        unmap: () => void calls.push(`unmap #${b.id}`),
      }
      return buffer
    },
    createBindGroup: (d: GPUBindGroupDescriptor) => {
      const group = object(`createBindGroup # layout #${idOf(d.layout)} ${[...d.entries].map((e) => `${e.binding}:${resource(e.resource)}`).join(' ')}`)
      buffers.set(group, [...d.entries].map((e) => (e.resource as Partial<GPUBufferBinding>).buffer))
      return group
    },
    createCommandEncoder: () => {
      const e = object('createCommandEncoder #')
      const ops: Op[] = [], uses: unknown[] = []
      return {
        ...e,
        beginComputePass: (d?: GPUComputePassDescriptor) => {
          const w = d?.timestampWrites
          calls.push(`beginComputePass of #${e.id}${w ? ` stamps #${idOf(w.querySet)} ${w.beginningOfPassWriteIndex ?? '-'} ${w.endOfPassWriteIndex ?? '-'}` : ''}`)
          return pass(ops, uses, w)
        },
        // recorded only: a test may have put words in the buffer's bytes that its copies should carry (the gate's)
        clearBuffer: (b: { id: number }, at = 0, size?: number) => void calls.push(`clearBuffer #${b.id} ${at} ${size ?? '-'}`),
        copyBufferToTexture: (s: GPUTexelCopyBufferInfo, d: GPUTexelCopyTextureInfo, size: number[]) =>
          void calls.push(`copyBufferToTexture #${idOf(s.buffer)} ${s.offset ?? 0} ${s.bytesPerRow} ${s.rowsPerImage} to #${idOf(d.texture)} ${JSON.stringify(d.origin)} ${size.join('x')}`),
        copyBufferToBuffer: (s: { id: number, size: number }, so: number, d: { id: number, size: number }, to: number, size: number) => {
          calls.push(`copyBufferToBuffer #${s.id} ${so} to #${d.id} ${to} ${size}`)
          uses.push(s, d)
          ops.push(() => bytesFor(d).set(bytesFor(s).subarray(so, so + size), to))
        },
        resolveQuerySet: (q: { id: number, values: BigUint64Array }, first: number, count: number, d: { id: number, size: number }, at: number) => {
          calls.push(`resolveQuerySet #${q.id} ${first} ${count} to #${d.id} ${at}`)
          ops.push(() => bytesFor(d).set(new Uint8Array(q.values.slice(first, first + count).buffer), at))
        },
        finish: () => object(`finish # of #${e.id}`, { ops, uses }),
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
      submit: (c: unknown[]) => {
        calls.push(`submit ${c.map((x) => `#${idOf(x)}`).join(' ')}`)
        const gone = new Set(made.filter((m) => m.destroyed).map((m) => m.id))
        for (const x of c as { ops?: Op[], uses?: unknown[] }[]) {
          for (const id of new Set(x.uses?.map(idOf))) if (gone.has(id as number)) stale.push(`submit #${idOf(x)}: #${id}`)
          for (const op of x.ops ?? []) op()
        }
      },
      onSubmittedWorkDone: async () => void calls.push('onSubmittedWorkDone'),
    },
  }
  const g = { device, uncaptured: [] as string[], timestamps: o.timestamps ?? false } as unknown as Gpu
  /** the made-up card's clock in ms, for a test's performance.now */
  const now = () => ns / 1e6
  return { g, device, calls, made, stale, now, offsets }
}

/** Snapshot the plan words the queue receives before the engine reuses its host buffer. */
export const planWords = ({ queue }: ReturnType<typeof recorder>['device']) => {
  const words: Uint32Array[] = []
  const write = queue.writeBuffer
  queue.writeBuffer = (b, at, data, offset, size) => {
    if (!at && data instanceof ArrayBuffer) words.push(new Uint32Array(bytesOf(data, offset, size).slice().buffer))
    write(b, at, data, offset, size)
  }
  return words
}

/** The ms of work that each wait from now on found queued. */
export const queuedMs = ({ calls, now }: ReturnType<typeof recorder>) => {
  const out: number[] = [], push = calls.push.bind(calls)
  let from = now()
  calls.push = (...lines) => {
    for (const line of lines) if (/^(mapAsync|onSubmittedWorkDone)/.test(line)) { out.push(now() - from); from = now() }
    return push(...lines)
  }
  return out
}

/** Let every chunk of alignments (src/link/measure.ts) choose `count` points, or as many as what it gives back was last
 * told. To be asked for before `alignOn`. */
export const selectedPoints = (r: ReturnType<typeof recorder>, count = 0) => {
  const create = r.device.createBuffer
  let head: Uint32Array = new Uint32Array(4)
  const choose = (points: number) => { head[2] = points }
  r.device.createBuffer = (desc) => {
    const buf = create(desc)
    if (desc.size === 16 && (desc.usage & GPUBufferUsage.STORAGE)) {
      head = new Uint32Array(buf.getMappedRange())
      choose(count)
    }
    return buf
  }
  return choose
}

/** Every dispatch that has a buffer at `binding`, from the `from`th call on: its pipeline's label, its workgroups across and
 * down, and the words that buffer was last given before it was bound. For a group with one dynamic binding,
 * pass true to read that binding's words at each selected offset. Install before the engine makes its buffers. */
export const watch = ({ calls, device, offsets }: ReturnType<typeof recorder>, binding: number, dynamic = false) => {
  const words = new Map<unknown, Uint32Array>(), bound = new Map<number, Uint32Array>()
  const write = device.queue.writeBuffer, make = device.createBindGroup
  device.queue.writeBuffer = (b, at, data, offset, size) => {
    if (!at) words.set(b, new Uint32Array(bytesOf(data, offset, size).slice(0, dynamic ? undefined : 16).buffer))
    write(b, at, data, offset, size)
  }
  device.createBindGroup = (d) => {
    const group = make(d)
    const given = words.get(([...d.entries].find((e) => e.binding === binding)?.resource as GPUBufferBinding | undefined)?.buffer)
    if (given) bound.set(group.id, given)
    return group
  }
  return (from = 0) => {
    const labels = new Map(calls.flatMap((line) => {
      const [, id, label] = /^createComputePipelineAsync (#\d+) (.+) layout #/.exec(line) ?? []
      return id ? [[id, label!] as const] : []
    }))
    const sent: { label: string, words: Uint32Array, across: number, down: number }[] = []
    let group = 0, label = '', word = 0
    for (let i = from; i < calls.length; i++) {
      const [what, a, b] = calls[i]!.trim().split(' ')
      if (what === 'setPipeline') label = labels.get(a!)!
      if (what === 'setBindGroup') {
        group = Number(b!.slice(1))
        if (dynamic) word = (offsets.get(i) ?? 0) / 4
      }
      if (what === 'dispatchWorkgroups' && bound.has(group)) sent.push({ label, words: bound.get(group)!.subarray(word, word + 4), across: Number(a), down: Number(b ?? 1) })
    }
    return sent
  }
}

/** Jobs as src/submit.ts runs them: encoded into one compute pass of one submit, at once. */
export const encode = (g: Gpu, ...jobs: Weighted[]) => {
  const encoder = g.device.createCommandEncoder()
  const pass = encoder.beginComputePass()
  for (const job of jobs) (typeof job === 'function' ? job : job[0])(pass)
  pass.end()
  g.device.queue.submit([encoder.finish()])
}
