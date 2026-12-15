import type { Gpu, Pace as BeforeSubmit } from './device.ts'
import type { Pace, Timed } from './pace.ts'

import { delayedReports, gpuWait } from './completion.ts'
import { clocked, stamps, timeOf } from './pace.ts'

/** A pass of work: dispatches encoded into the submit's one compute pass. */
export type Job = (pass: GPUComputePassEncoder) => void
/** A job and its weight: how many units of its kind it costs (a reading of a pair's K candidates is K). */
export type Weighted = Job | [Job, number]

export type Tally = { submits: Promise<Timed>[], gpu: Promise<{ name: string, ms: number, jobs: number } | undefined>[], awaited: number, waits: number }
export const tally = (): Tally => ({ submits: [], gpu: [], awaited: 0, waits: 0 })

/** Submits on one device, cut by `pace`: a group of jobs of one kind goes out in submits of the size the pace gives, in
 * units of weight (a job alone if it weighs more), each one compute pass with its own timestamps where the device has
 * them: the pace is told the pass's time on the GPU, not the page's. A submit with jobs of the group after it is awaited
 * (the measure the next size needs), the last one is not. A kind's jobs must cost alike per unit: on the GPU's clock a
 * group of one cheap job would found a cost that a group of costly ones then overruns (the scout's bound once mixed a
 * reading and a count as jobs of one kind: 85 ms on the AMD part). */
export const submitter = (g: Gpu, pace: Pace, before?: BeforeSubmit) => {
  const { device } = g
  const submit = clocked(device)
  const stamp = g.timestamps ? stamps(device) : undefined
  // Most seed passes are the last job of their group. Without a bound across groups a long run of
  // them can already be on the card by the time the display asks for its next picture.
  const ahead = delayedReports(device) ? 32 : 4
  const turn = async (t: Tally) => {
    const earlier = t.submits.at(-ahead)
    if (earlier) await earlier
    const wait = before?.()
    if (wait) await wait
  }

  const group = async (name: string, jobs: Weighted[], t: Tally) => {
    const list = jobs.map((j): [Job, number] => (typeof j === 'function' ? [j, 1] : j))
    let left = list.reduce((s, [, w]) => s + w, 0)
    for (let first = 0; first < list.length;) {
      if (before) await turn(t)
      const units = pace.size(name, left)
      let count = 0, weight = 0
      while (first + count < list.length && (count === 0 || weight + list[first + count]![1] <= units)) weight += list[first + count++]![1]
      const slot = await stamp?.take()
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass(slot && { timestampWrites: slot.writes })
      for (const [job] of list.slice(first, first + count)) job(pass)
      pass.end()
      slot?.encode(encoder)
      first += count
      left -= weight
      const wall = submit([encoder.finish()])
      const values = slot?.read()
      const measured = Promise.all([wall, values]).then(([w, v]) => {
        const time = timeOf(v, w)
        if (time) pace.took(name, weight, time.ms, time.clean, time.gpu)
        return v && v[1] >= v[0] ? { name, ms: Number(v[1] - v[0]) / 1e6, jobs: count } : undefined
      })
      t.submits.push(wall)
      t.gpu.push(measured)
      if (first < list.length) {
        t.awaited++
        await measured
      }
    }
  }

  /** A transform always submitted alone cannot change the size of a later batch.
   * Keep the live display check and queue limit. Only diagnostics read its timestamps. */
  const fixed = async (name: string, job: Job, t: Tally) => {
    if (!before) return group(name, [job], t)
    await turn(t)
    const encoder = device.createCommandEncoder()
    const pass = encoder.beginComputePass()
    job(pass)
    pass.end()
    t.submits.push(submit([encoder.finish()]))
  }

  /** Copies buffers' first bytes to the host in one submit and waits for them: one read-back, counted as a wait. */
  const readBack = async (t: Tally, pairs: [GPUBuffer, number][]) => {
    if (before) await turn(t)
    const size = Math.max(4, pairs.reduce((s, [, n]) => s + n, 0))
    const staging = device.createBuffer({ size: Math.ceil(size / 4) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    const encoder = device.createCommandEncoder()
    let offset = 0
    for (const [buffer, n] of pairs) {
      if (n) encoder.copyBufferToBuffer(buffer, 0, staging, offset, n)
      offset += n
    }
    t.submits.push(submit([encoder.finish()]))
    t.waits++
    await gpuWait(device, staging.mapAsync(GPUMapMode.READ))
    const out = staging.getMappedRange().slice(0)
    staging.unmap()
    staging.destroy()
    return out
  }

  /** What a run's submits measured: every submit's wall time, and each kind's passes summed on the GPU's clock. */
  const settle = async (t: Tally) => {
    const submits = await Promise.all(t.submits)
    const passes = (await Promise.all(t.gpu)).filter((p) => p !== undefined)
    const gpu: Record<string, number> = {}
    const longest: Record<string, number> = {}
    for (const p of passes) {
      gpu[p.name] = (gpu[p.name] ?? 0) + p.ms
      longest[p.name] = Math.max(longest[p.name] ?? 0, p.ms)
    }
    return {
      gpu, longest, submits: submits.length, awaited: t.awaited, waits: t.waits,
      longestSubmit: submits.length ? Math.max(...submits.map((s) => s.ms)) : 0,
      longestGpu: passes.length ? Math.max(...passes.map((p) => p.ms)) : undefined,
      // the longest submit that held one job: what the pace cannot cut
      longestJob: Math.max(0, ...passes.filter((p) => p.jobs === 1).map((p) => p.ms)),
    }
  }

  /** How many units of kind `name` fit one submit as the pace knows it now (1 while unmeasured): what a job made of
   * pieces may hold, so that a fast device gets few large dispatches and a slow one small ones. */
  const fits = (name: string) => pace.size(name, Number.MAX_SAFE_INTEGER)

  return { group, fixed, readBack, settle, submit, fits }
}
export type Submitter = ReturnType<typeof submitter>
