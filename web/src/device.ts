export type Power = 'default' | 'low-power'

export type Info = Record<string, string | number | boolean | null>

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

/**
 * Opens the adapter a power preference gives ('default' asks nothing, which is the discrete card here) and a device
 * with `timestamp-query` when the adapter has it. Limits stay at WebGPU's defaults unless one is named in `limits`.
 * Throws on no adapter and on a fallback adapter: a number measured on one would describe the wrong machine.
 */
export const open = async (power: Power, limits: string[] = []): Promise<Gpu> => {
  const adapter = await navigator.gpu.requestAdapter(power === 'default' ? {} : { powerPreference: power })
  if (!adapter) throw new Error(`no adapter for ${power}`)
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
 * player's word to hold: src/analyse/yield.ts); it may throw to end the work (a seek or a stop: the shadow's). */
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
const made = new WeakMap<GPUDevice, Map<string, Promise<GPUComputePipeline>>>()

/** A compute pipeline from WGSL, made once a device (the same code, entry point and constants give the same pipeline);
 * any error or warning of the compiler throws, with its line. */
export const pipeline = (
  device: GPUDevice,
  label: string,
  code: string,
  constants: Record<string, number> = {},
  entryPoint = 'main',
): Promise<GPUComputePipeline> => {
  if (!made.has(device)) made.set(device, new Map())
  const key = `${entryPoint} ${JSON.stringify(constants)} ${code}`
  const kept = made.get(device)!
  if (!kept.has(key)) {
    const p = makePipeline(device, label, code, constants, entryPoint)
    p.catch(() => kept.delete(key))
    kept.set(key, p)
  }
  return kept.get(key)!
}

const makePipeline = async (device: GPUDevice, label: string, code: string, constants: Record<string, number>, entryPoint: string) => {
  const module = device.createShaderModule({ label, code })
  const messages = (await module.getCompilationInfo()).messages.filter((m) => m.type !== 'info')
  if (messages.length) {
    throw new Error(`${label}: ${messages.map((m) => `${m.type} ${m.lineNum}:${m.linePos} ${m.message}`).join('; ')}`)
  }
  return scoped(device, label, () =>
    device.createComputePipelineAsync({ label, layout: 'auto', compute: { module, entryPoint, constants } }))
}

/** A bind group whose binding i is resources[i]; a hole is a binding the entry point does not use. */
export const bind = (device: GPUDevice, pipe: GPUComputePipeline, resources: (GPUBuffer | GPUBindingResource | undefined)[], group = 0) =>
  device.createBindGroup({
    layout: pipe.getBindGroupLayout(group),
    entries: resources.flatMap((resource, binding) =>
      resource === undefined ? [] : [{ binding, resource: resource instanceof GPUBuffer ? { buffer: resource } : resource }]),
  })

export const storage = (device: GPUDevice, data: ArrayBufferView | number, usage = 0) => {
  const bytes = typeof data === 'number' ? data : data.byteLength
  const buffer = device.createBuffer({
    size: Math.max(16, Math.ceil(bytes / 4) * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC | usage,
  })
  if (typeof data !== 'number') device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength)
  return buffer
}

export const uniform = (device: GPUDevice, data: ArrayBufferView) => {
  const buffer = device.createBuffer({
    size: Math.max(16, Math.ceil(data.byteLength / 16) * 16),
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  })
  device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength)
  return buffer
}

/** Copies `size` bytes of a buffer to the host and waits for them: one read-back the host waits for. */
export const read = async (device: GPUDevice, buffer: GPUBuffer, size: number, offset = 0): Promise<ArrayBuffer> => {
  const staging = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
  const encoder = device.createCommandEncoder()
  encoder.copyBufferToBuffer(buffer, offset, staging, 0, size)
  device.queue.submit([encoder.finish()])
  await staging.mapAsync(GPUMapMode.READ)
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
