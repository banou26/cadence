import { mapAsync } from '@banou/ponyfill/webgpu'

export type Power = 'default' | 'low-power'

type Info = Record<string, string | number | boolean | null>

/** An adapter and its device, with what the engine reports beside every number it measures. */
export type Gpu = {
  power: Power
  adapter: GPUAdapter
  device: GPUDevice
  info: Info
  features: string[]
  limits: Record<string, number>
  timestamps: boolean
  /** Errors no scope caught; a run that finds one here has failed, whatever it computed. */
  uncaptured: string[]
}

const own = (object: object) => {
  const out: Record<string, unknown> = {}
  for (const key in object) {
    const value = (object as Record<string, unknown>)[key]
    if (typeof value !== 'function') out[key] = value
  }
  return out
}

export const infoOf = (adapter: GPUAdapter): Info => own(adapter.info) as Info

/** The adapter request completed without a device candidate. */
export class NoAdapter extends Error {}

/** Discover a graphics adapter without creating a device. Null permits a later retry by the scanner. */
export const adapterFor = async (power: Power) =>
  navigator.gpu.requestAdapter(power === 'default' ? {} : { powerPreference: power })

/**
 * Opens the adapter a power preference gives ('default' asks nothing, which is the discrete card here) and a device
 * with `timestamp-query` when the adapter has it. Limits stay at WebGPU's defaults unless one is named in `limits`.
 * A supplied discovery result is consumed once, including a missing adapter.
 * Throws on no adapter and on a fallback adapter: a number measured on one would describe the wrong machine.
 */
export const open = async (power: Power, limits: string[] = [], discovered?: GPUAdapter | null): Promise<Gpu> => {
  const adapter = discovered === undefined ? await adapterFor(power) : discovered
  if (!adapter) throw new NoAdapter(`no adapter for ${power}`)
  const info = infoOf(adapter)
  if (info.isFallbackAdapter) throw new Error(`fallback adapter for ${power}: ${JSON.stringify(info)}`)
  const timestamps = adapter.features.has('timestamp-query')
  const requiredLimits: Record<string, number> = {}
  for (const name of limits) requiredLimits[name] = (adapter.limits as unknown as Record<string, number>)[name]!
  const device = await adapter.requestDevice({ requiredFeatures: timestamps ? ['timestamp-query'] : [], requiredLimits })
  const uncaptured: string[] = []
  device.addEventListener('uncapturederror', (event) => uncaptured.push((event as GPUUncapturedErrorEvent).error.message))
  void device.lost.then((lost) => uncaptured.push(`device lost: ${lost.reason} ${lost.message}`))
  return {
    power,
    adapter,
    device,
    info,
    features: [...adapter.features].sort(),
    limits: own(adapter.limits) as Record<string, number>,
    timestamps,
    uncaptured,
  }
}

/** Pop the three nested scopes before yielding to another user of this device. Results stay innermost first. */
export const popScopes = (device: Pick<GPUDevice, 'popErrorScope'>) =>
  Promise.all([device.popErrorScope(), device.popErrorScope(), device.popErrorScope()])

/** Runs `fn` inside validation, out-of-memory and internal error scopes and throws the first error, labelled. */
export const scoped = async <T>(device: GPUDevice, label: string, fn: () => T | Promise<T>): Promise<T> => {
  device.pushErrorScope('internal')
  device.pushErrorScope('out-of-memory')
  device.pushErrorScope('validation')
  let failure: unknown
  let value: T | undefined
  try {
    value = await fn()
  } catch (error) {
    failure = error
  }
  const errors = await popScopes(device)
  const error = errors.find((e) => e)
  if (error) throw new Error(`${label}: ${error.constructor.name}: ${error.message}`)
  if (failure) throw failure
  return value as T
}

/** (wire3) What a card's work waits on before each of its submits: undefined to go on at once, else a promise (the
 * player's word to hold); it may throw to end the work (a seek or a stop: the shadow's). */
export type Pace = () => Promise<void> | undefined

/** (wire3) `fn` inside internal, out-of-memory and validation scopes, with the device's uncaught errors watched
 * meanwhile (one an earlier submit raised, delivered late; the device's loss): what it gave or threw, and every card
 * error of that time, the scopes' first. The scopes' errors are added to `uncaptured` too. A caller that finds an error
 * here keeps nothing `fn` computed: a read-back after a card error is made of what the card did not write. */
export const caught = async <T>(g: { device: Pick<GPUDevice, 'pushErrorScope' | 'popErrorScope'>, uncaptured: string[] }, fn: () => Promise<T>) => {
  const seen = g.uncaptured.length
  g.device.pushErrorScope('internal')
  g.device.pushErrorScope('out-of-memory')
  g.device.pushErrorScope('validation')
  let value: T | undefined, thrown: unknown
  try {
    value = await fn()
  } catch (error) {
    thrown = error
  }
  const scopes = (await popScopes(g.device)).filter((e): e is GPUError => e !== null).map((e) => e.message)
  const errors = [...scopes, ...g.uncaptured.slice(seen)]
  g.uncaptured.push(...scopes)
  return { value, thrown, errors }
}

/** (wire2) The pipelines made on each device, by their code, entry point and constants: one set for a device's life
 * (the tab's own linking makes its cards again every shot). */
type Shader = {
  source: Promise<GPUShaderModule>
  checked: Promise<GPUShaderModule>
  failure?: { reason: unknown }
  entries: Map<string, Promise<GPUComputePipeline>>
}

const sources = new WeakMap<GPUDevice, Map<string, Shader>>()

// Create in the caller's error scope and share even a synchronous failure.
const create = async (device: GPUDevice, label: string, code: string) => device.createShaderModule({ label, code })

const check = async (module: GPUShaderModule, label: string, owner: Shader) => {
  try {
    const messages = (await module.getCompilationInfo()).messages.filter((m) => m.type !== 'info')
    if (messages.length) {
      throw new Error(`${label}: ${messages.map((m) => `${m.type} ${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`)
    }
    return module
  } catch (reason) {
    // A compiler slot can become free in this very turn.
    owner.failure = { reason }
    throw reason
  }
}

/** Compile and check each source once on this device, even for concurrent entry points.
 * A bad module can be retried. A failed pipeline only drops its own entry. */
const shader = (device: GPUDevice, label: string, code: string) => {
  let cache = sources.get(device)
  if (!cache) {
    cache = new Map()
    sources.set(device, cache)
  }
  const known = cache.get(code)
  if (known) return known
  const source = create(device, label, code)
  const result: Shader = { source, checked: source.then(m => check(m, label, result)), entries: new Map() }
  cache.set(code, result)
  result.checked.catch(() => cache.delete(code))
  return result
}

/** The checked module for a render pipeline or a compute pipeline with an explicit layout. */
export const moduleOf = (device: GPUDevice, label: string, code: string) => shader(device, label, code).checked

/** How many programs are made at once. Each keeps a thread of the processor busy that the page may need for its drawing.
 * After a jump in the video, 130 programs asked for at once cost a busy PC 82 refreshes of the screen in 2.5 s, and
 * 4 at a time cost it 2 in 2.9 s. On 8 threads and on 4 it was much the same. */
const AT_ONCE = 4
const turns = new WeakMap<GPUDevice, { free: number, waiting: (() => void)[] }>()

/** The device's `createComputePipelineAsync`, a few at a time. What goes wrong in making one comes with the promise,
 * never to an error scope. So it needs none, and work beside it keeps its own errors. */
export const compute = async (device: GPUDevice, descriptor: GPUComputePipelineDescriptor, owner?: Shader) => {
  const turn = turns.get(device) ?? { free: AT_ONCE, waiting: [] }
  turns.set(device, turn)
  if (turn.free) turn.free--
  else await new Promise<void>((go) => turn.waiting.push(go))
  try {
    if (owner?.failure) throw owner.failure.reason
    return await device.createComputePipelineAsync(descriptor)
  } finally {
    const next = turn.waiting.shift()
    if (next) next()
    else turn.free++
  }
}

/** A compute pipeline per device, source, entry point and set of override constants. */
export const pipeline = (
  device: GPUDevice,
  label: string,
  code: string,
  constants: Record<string, number> = {},
  entryPoint = 'main',
): Promise<GPUComputePipeline> => {
  const owner = shader(device, label, code)
  const { source, checked, entries } = owner
  const key = `${entryPoint} ${JSON.stringify(constants)}`
  const known = entries.get(key)
  if (known) return known
  // Pipeline creation can run while diagnostics travel back from the GPU
  // process. A module warning or error still disqualifies every entry.
  const made = source.then(module => compute(device, { label, layout: 'auto', compute: { module, entryPoint, constants } }, owner))
  const result = Promise.allSettled([checked, made]).then(([module, built]) => {
    if (module.status === 'rejected') throw module.reason
    if (built.status === 'rejected') throw built.reason
    return built.value
  })
  entries.set(key, result)
  result.catch(() => entries.delete(key))
  return result
}

/** `make`, once for each device and its other arguments. A failure is forgotten, so that the next caller tries again. */
export const oncePerDevice = <A extends unknown[], T>(make: (device: GPUDevice, ...rest: A) => Promise<T>) => {
  const made = new WeakMap<GPUDevice, Map<string, Promise<T>>>()
  return (device: GPUDevice, ...rest: A) => {
    const kept = made.get(device) ?? new Map<string, Promise<T>>(), key = JSON.stringify(rest)
    made.set(device, kept)
    const known = kept.get(key)
    if (known) return known
    const result = make(device, ...rest)
    kept.set(key, result)
    result.catch(() => kept.delete(key))
    return result
  }
}

/** What a named set of promises gives. */
export const allOf = async <T extends Record<string, Promise<unknown>>>(set: T) =>
  Object.fromEntries(await Promise.all(Object.entries(set).map(async ([name, made]) => [name, await made]))) as { [K in keyof T]: Awaited<T[K]> }

/** What `make` gives for each name. */
export const eachOf = <K extends string, T>(names: readonly K[], make: (name: K) => Promise<T>) =>
  allOf(Object.fromEntries(names.map((name) => [name, make(name)])) as Record<K, Promise<T>>)

const firstLayouts = new WeakMap<GPUComputePipeline, GPUBindGroupLayout>()

/** Bind the given resources by index. Only the first layout, fixed for the
 * lifetime of its pipeline, is shared across calls. */
export const bind = (device: GPUDevice, pipe: GPUComputePipeline, resources: (GPUBuffer | GPUBindingResource | undefined)[], group = 0) => {
  let layout = group === 0 ? firstLayouts.get(pipe) : undefined
  if (!layout) {
    layout = pipe.getBindGroupLayout(group)
    if (group === 0) firstLayouts.set(pipe, layout)
  }
  const entries: GPUBindGroupEntry[] = []
  for (let binding = 0; binding < resources.length; binding++) {
    const resource = resources[binding]
    if (resource !== undefined) entries.push({ binding, resource: resource instanceof GPUBuffer ? { buffer: resource } : resource })
  }
  return device.createBindGroup({ layout, entries })
}

// The caller cannot retire a new buffer until its initial write has returned.
const initialise = (device: GPUDevice, buffer: GPUBuffer, data: ArrayBufferView) => {
  try {
    device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength)
    return buffer
  } catch (error) {
    buffer.destroy()
    throw error
  }
}

export const storage = (device: GPUDevice, data: ArrayBufferView | number, usage = 0) => {
  const bytes = typeof data === 'number' ? data : data.byteLength
  const buffer = device.createBuffer({
    size: Math.max(16, Math.ceil(bytes / 4) * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | usage,
  })
  return typeof data === 'number' ? buffer : initialise(device, buffer, data)
}

export const uniform = (device: GPUDevice, data: ArrayBufferView) => {
  const buffer = device.createBuffer({
    size: Math.max(16, Math.ceil(data.byteLength / 16) * 16),
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  })
  return initialise(device, buffer, data)
}

/** Copies `size` bytes of a buffer to the host and waits for them: one read-back the host waits for. */
export const read = async (device: GPUDevice, buffer: GPUBuffer, size = buffer.size, offset = 0): Promise<ArrayBuffer> => {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const encoder = device.createCommandEncoder()
  encoder.copyBufferToBuffer(buffer, offset, staging, 0, size)
  device.queue.submit([encoder.finish()])
  await mapAsync(staging, device.queue, GPUMapMode.READ)
  const copy = staging.getMappedRange().slice(0)
  staging.unmap()
  staging.destroy()
  return copy
}

/** One compute pass of `pipe` over `groups` workgroups, encoded and submitted at once. */
export const dispatch = (device: GPUDevice, pipe: GPUComputePipeline, bindGroup: GPUBindGroup, groups: [number, number?, number?]) => {
  const encoder = device.createCommandEncoder()
  const pass = encoder.beginComputePass()
  pass.setPipeline(pipe)
  pass.setBindGroup(0, bindGroup)
  pass.dispatchWorkgroups(...groups)
  pass.end()
  device.queue.submit([encoder.finish()])
}
