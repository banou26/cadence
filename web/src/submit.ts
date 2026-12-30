import type { Gpu, Pace as BeforeSubmit } from './device.ts'
import type { Pace, Slot, Timed, Way } from './pace.ts'

import { mapAsync } from '@banou/ponyfill/webgpu'
import { delayedReports } from './completion.ts'
import { clocked, stamps, timeOf } from './pace.ts'

/** A pass of work: dispatches encoded into the submit's one compute pass. */
export type Job = (pass: GPUComputePassEncoder) => void
/** A job and its weight: how many units of its kind it costs (a reading of a pair's K candidates is K). */
export type Weighted = Job | [Job, number]

type Series = [name: string, jobs: Weighted[], way?: Way]

export type Tally = { submits: Promise<Timed>[], gpu: Promise<{ name: string, ms: number, jobs: number, span?: number } | undefined>[], awaited: number, waits: number }
export const tally = (): Tally => ({ submits: [], gpu: [], awaited: 0, waits: 0 })

// A failed read can end the shot before settle. Observe every deferred result
// immediately, keeping the original promise so a later await still reports the failure.
const observed = <T>(result: Promise<T>) => {
  void result.catch(() => {})
  return result
}

/** Submits on one device, cut by `pace`: a group of jobs of one kind goes out in submits of the size the pace gives, in
 * units of weight (a job alone if it weighs more), each one compute pass with its own timestamps where the device has
 * them: the pace is told the pass's time on the GPU, not the page's. A submit with jobs of the group after it is awaited
 * (the measure the next size needs), the last one is not. A kind's jobs must cost alike per unit: on the GPU's clock a
 * group of one cheap job would found a cost that a group of costly ones then overruns (the scout's bound once mixed a
 * reading and a count as jobs of one kind: 85 ms on the AMD part). A group sent one of two ways tells its `way` the
 * card's ms for one unit of all its work. A live fit can put several timed passes in one submit. */
export const submitter = (g: Gpu, pace: Pace, before?: BeforeSubmit) => {
  const { device } = g
  const clock = clocked(device)
  const submit = (buffers: GPUCommandBuffer[]) => observed(clock(buffers))
  // Most seed passes are the last job of their group. Without a bound across groups a long run of
  // them can already be on the card by the time the display asks for its next picture.
  const delayed = delayedReports(device)
  const maxPasses = before && !delayed ? 3 : 1
  const stamp = g.timestamps ? stamps(device, 64, maxPasses) : undefined
  const ahead = delayed ? 32 : 4
  const turn = async (t: Tally) => {
    const earlier = t.submits.at(-ahead)
    if (earlier) await earlier
    const wait = before?.()
    if (wait) await wait
  }

  const send = async (name: string, jobs: Weighted[], t: Tally, way?: Way, ready = false, reserved?: Slot) => {
    const list = jobs.map((j): [Job, number] => (typeof j === 'function' ? [j, 1] : j))
    const all = list.reduce((s, [, w]) => s + w, 0)
    let left = all, read = 0, spent = 0
    for (let first = 0; first < list.length;) {
      if (before && (!ready || first > 0)) await turn(t)
      let slot = first === 0 && reserved ? reserved : stamp?.takeNow()
      if (stamp && !slot) {
        slot = await stamp.take()
        if (before) await turn(t)
      }
      const units = pace.size(name, left)
      let count = 0, weight = 0
      while (first + count < list.length && (count === 0 || weight + list[first + count]![1] <= units)) weight += list[first + count++]![1]
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass(slot && { timestampWrites: slot.writes })
      for (const [job] of list.slice(first, first + count)) job(pass)
      pass.end()
      slot?.encode(encoder)
      first += count
      left -= weight
      const wall = clock([encoder.finish()])
      const values = slot?.read()
      const measured = Promise.all([wall, values]).then(([w, v]) => {
        const time = timeOf(v, w)
        if (time) pace.took(name, weight, time.ms, time.clean, time.gpu)
        if (!v || v[1] < v[0]) return
        const ms = Number(v[1] - v[0]) / 1e6
        spent += ms
        read += count
        if (read === list.length && way?.took(spent / all)) pace.forget(name)
        return { name, ms, jobs: count }
      })
      t.submits.push(wall)
      t.gpu.push(observed(measured))
      if (first < list.length) {
        t.awaited++
        await measured
      }
    }
  }

  const group = (name: string, jobs: Weighted[], t: Tally, way?: Way) => send(name, jobs, t, way)

  /** Submit a fit beside its level preparation only when their measured costs together use
   * at most a quarter of the budget. Keep each pass's own timestamps and charge the whole
   * span to the longest submission. Recheck prices after waiting for a queue slot. */
  const series = async (parts: Series[], t: Tally) => {
    const list = parts.filter(([, jobs]) => jobs.length)
    if (!list.length) return
    const weights = list.map(([, jobs]) => jobs.reduce((s, j) => s + (typeof j === 'function' ? 1 : j[1]), 0))
    const ready = !!before && !!stamp && list.length >= 2 && list.length <= maxPasses
    if (ready) await turn(t)
    // An unpriced pass has capacity one, even when it has fractional weight.
    const share = list.reduce((s, [name], i) => s + Math.max(1, weights[i]!) / fits(name), 0)
    const slots: Slot[] = []
    if (ready && share <= 0.25) {
      for (let i = 0; i < list.length; i++) {
        const slot = stamp.takeNow()
        if (!slot) break
        slots.push(slot)
      }
    }
    if (!stamp || slots.length !== list.length) {
      for (const [i, [name, jobs, way]] of list.entries()) await send(name, jobs, t, way, ready && i === 0, slots[i])
      return
    }
    const e = device.createCommandEncoder()
    for (const [i, [, jobs]] of list.entries()) {
      const pass = e.beginComputePass({ timestampWrites: slots[i]!.writes })
      for (const j of jobs) (typeof j === 'function' ? j : j[0])(pass)
      pass.end()
    }
    const readTimes = stamp.together(e, slots)
    const wall = clock([e.finish()])
    t.submits.push(wall)
    const values = Promise.all([wall, readTimes()]).then(([w, all]) => {
      const ordered = all.every(([start, end], i) => start <= end && (!i || all[i - 1]![1] <= start))
      const span = ordered ? Number(all.at(-1)![1] - all[0]![0]) / 1e6 : undefined
      return { w, all, span }
    })
    for (const [i, [name, jobs, way]] of list.entries()) {
      const measured = values.then(({ w, all, span }) => {
        const v = all[i]!
        const time = timeOf(v, w)
        if (!time) return
        const weight = weights[i]!
        pace.took(name, weight, time.ms, time.clean, time.gpu)
        const ms = Number(v[1] - v[0]) / 1e6
        if (way?.took(ms / weight)) pace.forget(name)
        return { name, ms, jobs: jobs.length, span }
      })
      t.gpu.push(observed(measured))
    }
  }

  // Include queueing and notification time. The clock used for adaptive
  // jobs subtracts earlier work and can report zero for a busy queue.
  const quick = new Map<string, number>()
  /** Group up to three adjacent transforms after each has finished within
   * 3 ms three times on its own. Keep the longer queue on single transforms. */
  const fixed = async (jobs: readonly [string, Job][], t: Tally) => {
    if (!before) {
      for (const [name, job] of jobs) await group(name, [job], t)
      return
    }
    for (let first = 0; first < jobs.length;) {
      await turn(t)
      let end = first
      while (!delayed && end < jobs.length && end - first < 3 && quick.get(jobs[end]![0]) === 3) end++
      const batch = jobs.slice(first, Math.max(end, first + 1))
      const encoder = device.createCommandEncoder()
      const pass = encoder.beginComputePass()
      for (const [, job] of batch) job(pass)
      pass.end()
      const commands = encoder.finish()
      const start = performance.now()
      const measured = clock([commands]).then((result) => {
        const elapsed = performance.now() - start
        if (!(elapsed > 0 && elapsed <= 3 * batch.length)) {
          for (const [name] of batch) quick.delete(name)
        } else if (batch.length === 1) {
          const name = batch[0]![0]
          quick.set(name, Math.min(3, (quick.get(name) ?? 0) + 1))
        }
        return result
      })
      t.submits.push(observed(measured))
      first += batch.length
    }
  }

  /** Copies buffers' first bytes to the host in one submit and waits for them: one read-back, counted as a wait. */
  const readBack = async (t: Tally, pairs: [GPUBuffer, number][]) => {
    if (before) await turn(t)
    const size = Math.max(4, pairs.reduce((s, [, n]) => s + n, 0))
    const staging = device.createBuffer({ size: Math.ceil(size / 4) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST })
    try {
      const encoder = device.createCommandEncoder()
      let offset = 0
      for (const [buffer, n] of pairs) {
        if (n) encoder.copyBufferToBuffer(buffer, 0, staging, offset, n)
        offset += n
      }
      t.submits.push(submit([encoder.finish()]))
      t.waits++
      await mapAsync(staging, device.queue, GPUMapMode.READ)
      const out = staging.getMappedRange().slice(0)
      staging.unmap()
      return out
    } finally {
      staging.destroy()
    }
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
      longestGpu: passes.length ? Math.max(...passes.map((p) => Math.max(p.ms, p.span ?? 0))) : undefined,
      // The longest pass with a single job, which the pace cannot split.
      longestJob: Math.max(0, ...passes.filter((p) => p.jobs === 1).map((p) => p.ms)),
    }
  }

  /** How many units of kind `name` fit one submit as the pace knows it now (1 while unmeasured): what a job made of
   * pieces may hold, so that a fast device gets few large dispatches and a slow one small ones. */
  const fits = (name: string) => pace.size(name, Number.MAX_SAFE_INTEGER)

  return { group, fixed, readBack, settle, submit, fits, series, destroy: stamp?.destroy }
}
export type Submitter = ReturnType<typeof submitter>
